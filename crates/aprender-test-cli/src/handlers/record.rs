//! Node-free pure-Rust CDP stepped-frame walkthrough recorder (`probador record --walkthrough`).
//!
//! Launches headless Chromium via `jugar_probar::Browser`, steps a deterministic
//! keyframe script frame-by-frame, pipes PNG frames directly into `ffmpeg` (`libx264`),
//! and tracks per-frame FNV-1a hashes to detect duplicate-frame freezes.

use crate::commands::RecordArgs;
use crate::error::{CliError, CliResult};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// Single keyframe action executed at a specific frame index during `--walkthrough`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct WalkthroughKeyframe {
    /// Zero-based frame index at which to evaluate `eval`.
    pub frame: u32,
    /// JavaScript expression evaluated in the page context.
    pub eval: String,
}

/// Summary receipt returned by a walkthrough capture run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkthroughReceipt {
    pub frames_written: u32,
    pub duplicate_consecutive_frames: u32,
    pub max_freeze_run: u32,
}

/// Parse an optional JSON keyframe script (`[{ "frame": 0, "eval": "..." }]`).
pub fn load_keyframes(script_path: Option<&Path>) -> CliResult<HashMap<u32, Vec<String>>> {
    let mut map: HashMap<u32, Vec<String>> = HashMap::new();
    let Some(path) = script_path else {
        return Ok(map);
    };
    let raw = std::fs::read_to_string(path).map_err(|e| {
        CliError::config(format!(
            "failed to read walkthrough script {}: {e}",
            path.display()
        ))
    })?;
    let items: Vec<WalkthroughKeyframe> = serde_json::from_str(&raw).map_err(|e| {
        CliError::config(format!(
            "invalid walkthrough script JSON {}: {e}",
            path.display()
        ))
    })?;
    for item in items {
        map.entry(item.frame).or_default().push(item.eval);
    }
    Ok(map)
}

/// Deterministic 64-bit FNV-1a hash of raw frame bytes for freeze detection.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Build `ffmpeg` CLI arguments for deterministic H.264/AVC MP4 encoding from PNG stdin pipe.
#[must_use]
pub fn build_ffmpeg_pipe_args(fps: u8, out_path: &Path) -> Vec<String> {
    vec![
        "-y".to_string(),
        "-f".to_string(),
        "image2pipe".to_string(),
        "-vcodec".to_string(),
        "png".to_string(),
        "-framerate".to_string(),
        fps.max(1).to_string(),
        "-i".to_string(),
        "-".to_string(),
        "-c:v".to_string(),
        "libx264".to_string(),
        "-preset".to_string(),
        "medium".to_string(),
        "-crf".to_string(),
        "18".to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
        "-movflags".to_string(),
        "+faststart".to_string(),
        out_path.to_string_lossy().into_owned(),
    ]
}

/// Execute `probador record` (either legacy config print or Node-free `--walkthrough` CDP capture).
pub fn execute_record(args: &RecordArgs) -> CliResult<()> {
    if !args.walkthrough {
        println!("Recording test: {}", args.test);
        println!("Format: {:?}", args.format);
        println!("FPS: {}", args.fps);
        println!("Quality: {}", args.quality);
        println!("Recording configuration ready. Run test with --record flag to capture.");
        return Ok(());
    }

    #[cfg(feature = "browser")]
    {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| CliError::recording(format!("tokio runtime error: {e}")))?;
        let receipt = rt.block_on(run_walkthrough_async(args))?;
        println!(
            "Walkthrough recorded: {} frames, {} duplicate consecutive, max_freeze_run={}",
            receipt.frames_written, receipt.duplicate_consecutive_frames, receipt.max_freeze_run
        );
        Ok(())
    }

    #[cfg(not(feature = "browser"))]
    {
        let _ = args;
        Err(CliError::config(
            "probador record --walkthrough requires the `browser` feature",
        ))
    }
}

#[cfg(feature = "browser")]
async fn run_walkthrough_async(args: &RecordArgs) -> CliResult<WalkthroughReceipt> {
    use jugar_probar::{Browser, BrowserConfig};
    use std::io::Write;
    use std::process::{Command, Stdio};

    let out_path = args
        .output
        .clone()
        .unwrap_or_else(|| std::path::PathBuf::from("walkthrough-1080p60.mp4"));
    let keyframes = load_keyframes(args.script.as_deref())?;
    let fps = args.fps.max(1);
    let total_frames = u32::from(fps).saturating_mul(args.duration.max(1));

    let config = BrowserConfig::default().with_viewport(args.width, args.height);
    let browser = Browser::launch(config)
        .await
        .map_err(|e| CliError::recording(format!("CDP browser launch failed: {e}")))?;
    let mut page = browser
        .new_page()
        .await
        .map_err(|e| CliError::recording(format!("CDP new_page failed: {e}")))?;
    page.goto(&args.test)
        .await
        .map_err(|e| CliError::recording(format!("CDP goto {} failed: {e}", args.test)))?;

    let ff_args = build_ffmpeg_pipe_args(fps, &out_path);
    let mut ff = Command::new("ffmpeg")
        .args(&ff_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| CliError::recording(format!("failed to spawn ffmpeg: {e}")))?;
    let mut stdin = ff
        .stdin
        .take()
        .ok_or_else(|| CliError::recording("ffmpeg stdin unavailable"))?;

    let mut last_hash: Option<u64> = None;
    let mut dup_count = 0u32;
    let mut cur_freeze = 0u32;
    let mut max_freeze = 0u32;

    for frame in 0..total_frames {
        if let Some(actions) = keyframes.get(&frame) {
            for js in actions {
                page.evaluate(js)
                    .await
                    .map_err(|e| CliError::recording(format!("frame {frame} eval failed: {e}")))?;
            }
        }
        let pct = (f64::from(frame + 1) / f64::from(total_frames.max(1))) * 100.0;
        let step_js = format!(
            "if (window.__dir && window.__dir.stepFrame) window.__dir.stepFrame({pct:.4}, 0.008);"
        );
        let _ = page.evaluate(&step_js).await;

        let png = page
            .screenshot()
            .await
            .map_err(|e| CliError::recording(format!("frame {frame} screenshot failed: {e}")))?;
        let h = fnv1a_64(&png);
        if last_hash == Some(h) {
            dup_count += 1;
            cur_freeze += 1;
            max_freeze = max_freeze.max(cur_freeze);
        } else {
            cur_freeze = 0;
            last_hash = Some(h);
        }
        stdin
            .write_all(&png)
            .map_err(|e| CliError::recording(format!("ffmpeg pipe write failed: {e}")))?;
    }
    drop(stdin);
    let status = ff
        .wait()
        .map_err(|e| CliError::recording(format!("ffmpeg wait failed: {e}")))?;
    if !status.success() {
        return Err(CliError::recording(format!(
            "ffmpeg exited with status {status}"
        )));
    }
    Ok(WalkthroughReceipt {
        frames_written: total_frames,
        duplicate_consecutive_frames: dup_count,
        max_freeze_run: max_freeze,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_distinguishes_frames_and_is_deterministic() {
        let a = fnv1a_64(b"frame-0001");
        let b = fnv1a_64(b"frame-0002");
        assert_eq!(a, fnv1a_64(b"frame-0001"));
        assert_ne!(a, b);
    }

    #[test]
    fn ffmpeg_pipe_args_enforce_h264_yuv420p_faststart() {
        let args = build_ffmpeg_pipe_args(60, Path::new("/tmp/out.mp4"));
        assert!(args.contains(&"60".to_string()));
        assert!(args.contains(&"libx264".to_string()));
        assert!(args.contains(&"yuv420p".to_string()));
        assert!(args.contains(&"+faststart".to_string()));
        assert_eq!(args.last().map(String::as_str), Some("/tmp/out.mp4"));
    }

    #[test]
    fn load_keyframes_parses_json_and_rejects_bad_json() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let good = tmp.path().join("kf.json");
        std::fs::write(
            &good,
            r#"[{"frame":0,"eval":"1+1"},{"frame":60,"eval":"2+2"}]"#,
        )
        .expect("write");
        let parsed = load_keyframes(Some(&good)).expect("parse");
        assert_eq!(parsed.get(&0).map(Vec::len), Some(1));
        assert_eq!(parsed.get(&60).map(Vec::len), Some(1));

        let bad = tmp.path().join("bad.json");
        std::fs::write(&bad, "not-json").expect("write bad");
        assert!(load_keyframes(Some(&bad)).is_err());
    }
}
