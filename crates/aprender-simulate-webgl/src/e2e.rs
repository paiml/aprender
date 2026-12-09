//! Pure-Rust E2E test harness helpers: HTML fixture generation, RGBA pixel
//! buffer verification, and WASM bundle gzip-budget validation.
//!
//! All functions in this module compile and unit-test natively on Linux with
//! zero browser dependency, and are reused by `tests/probar_webgl_e2e.rs`.

use std::collections::{HashMap, HashSet};

use crate::boot::boot_js;
use crate::controller::Preset;

/// Total gzipped byte budget (`SIM_ENVELOPE`) for `sim_web.js` + `sim_web_bg.wasm` + `sim_boot.js`.
pub const SIM_ENVELOPE_GZ_BYTES: u64 = 65_000;

/// Minimum number of non-background pixels required for a frame to be
/// considered genuinely rendered (prevents a single corrupt pixel from passing).
pub const MIN_NON_BACKGROUND_PIXELS: usize = 16;

/// Required artifact filenames in a built WASM distribution directory.
pub const REQUIRED_BUNDLE_FILES: [&str; 3] = ["sim_web.js", "sim_web_bg.wasm", "sim_boot.js"];

/// Headless Chrome CLI flags enabling SwiftShader software WebGL2 rendering.
pub const SWIFTSHADER_CHROME_ARGS: [&str; 4] = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
];

/// Headless Chrome CLI flags disabling WebGL/WebGL2 to exercise poster fallback.
pub const NO_WEBGL_CHROME_ARGS: [&str; 2] = ["--disable-webgl", "--disable-webgl2"];

/// Build a minimal, self-contained HTML fixture page for browser E2E tests.
///
/// Validates `boot_filename` using [`boot_js`] (ensuring strict ASCII filename
/// hygiene and zero hand-written inline JS). The page loads `./<boot_filename>`
/// as an ES module and mounts `[data-sim-root]`, `[data-sim-canvas]`,
/// `[data-sim-poster]`, sibling playback/zoom/speed/preset controls, and scalar
/// readouts.
pub fn build_e2e_html(boot_filename: &str, preset: Preset) -> Result<String, String> {
    // Reuse boot_js strict filename validation so unsafe filenames are rejected.
    let _ = boot_js(boot_filename)?;
    let preset_name = preset.as_str();

    Ok(format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>aprender-simulate-webgl e2e</title>
  <style>
    body {{ margin: 0; background: #080a14; color: #e2e8f0; font-family: sans-serif; }}
    [data-sim-root] {{ position: relative; width: 320px; height: 240px; }}
    [data-sim-canvas] {{ display: block; width: 320px; height: 240px; }}
    [data-sim-poster] {{ position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }}
  </style>
</head>
<body>
  <section data-sim-root>
    <canvas data-sim-canvas data-sim-preset="{preset_name}" width="320" height="240" aria-label="Interactive 3D orbital mechanics simulation"></canvas>
    <div data-sim-poster role="status" aria-label="Static orbital simulation fallback">Static orbital preview</div>
    <div class="controls">
      <button type="button" data-sim-action="toggle-play">Pause</button>
      <button type="button" data-sim-action="reset">Reset</button>
      <button type="button" data-sim-action="zoom-in">Zoom In</button>
      <button type="button" data-sim-action="zoom-out">Zoom Out</button>
      <button type="button" data-sim-speed="12">1x</button>
      <button type="button" data-sim-speed="24">2x</button>
      <select data-sim-action="preset" aria-label="Preset">
        <option value="earth_sun">Earth-Sun</option>
        <option value="inner_planets">Inner Planets</option>
        <option value="lagrange">Lagrange L4</option>
        <option value="hohmann">Hohmann Transfer</option>
        <option value="halley_comet">Halley Comet</option>
        <option value="binary_star">Binary Star</option>
        <option value="earth_moon">Earth-Moon</option>
        <option value="trojan_swarm">Trojan Swarm</option>
      </select>
      <select data-sim-action="speed" aria-label="Speed">
        <option value="12">1x</option>
        <option value="24">2x</option>
      </select>
      <span data-sim-readout="energy-drift">0</span>
      <span data-sim-readout="angular-momentum-drift">0</span>
      <span data-sim-readout="guard">OK</span>
      <span data-sim-readout="emc-id">{emc_id}</span>
      <span data-sim-readout="sim-days">0.0</span>
    </div>
  </section>
  <script type="module" src="./{boot_filename}"></script>
</body>
</html>
"#,
        emc_id = preset.emc_id()
    ))
}

/// Summary statistics computed from a tightly packed RGBA8 pixel buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelStats {
    /// Total number of pixels (`rgba.len() / 4`).
    pub pixel_count: usize,
    /// Number of distinct packed RGBA8 values observed.
    pub distinct_colors: usize,
    /// Number of pixels with at least one RGB channel > 0 and alpha > 0.
    pub non_black_pixels: usize,
    /// Number of pixels whose packed RGBA8 differs from the dominant
    /// (most frequent / background clear) color.
    pub non_background_pixels: usize,
    /// Minimum Rec.709 normalized luminance in `[0.0, 1.0]`.
    pub min_luma: f64,
    /// Maximum Rec.709 normalized luminance in `[0.0, 1.0]`.
    pub max_luma: f64,
    /// Population variance of Rec.709 normalized luminance across all pixels.
    pub luma_variance: f64,
}

impl PixelStats {
    /// Whether the frame contains genuine non-blank visual structure (at least
    /// 2 distinct colors, at least [`MIN_NON_BACKGROUND_PIXELS`] foreground
    /// pixels differing from the dominant clear color, and non-trivial
    /// luminance variance).
    #[must_use]
    pub const fn is_non_blank(&self) -> bool {
        self.pixel_count > 0
            && self.distinct_colors >= 2
            && self.non_background_pixels >= MIN_NON_BACKGROUND_PIXELS
            && self.luma_variance > 1e-6
    }
}

/// Analyze a packed RGBA8 pixel buffer (`[r, g, b, a, ...]`).
///
/// Refuses empty buffers or buffers whose byte length is not a multiple of 4.
pub fn analyze_rgba_pixels(rgba: &[u8]) -> Result<PixelStats, String> {
    if rgba.is_empty() {
        return Err("pixel buffer is empty".to_string());
    }
    if !rgba.len().is_multiple_of(4) {
        return Err(format!(
            "pixel buffer length {} is not a multiple of 4 (RGBA8)",
            rgba.len()
        ));
    }

    let pixel_count = rgba.len() / 4;
    let mut color_counts: HashMap<u32, usize> = HashMap::new();
    let mut non_black_pixels = 0_usize;
    let mut min_luma = f64::INFINITY;
    let mut max_luma = f64::NEG_INFINITY;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;

    for (idx, px) in rgba.chunks_exact(4).enumerate() {
        let packed = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
        *color_counts.entry(packed).or_insert(0) += 1;

        if px[3] > 0 && (px[0] > 0 || px[1] > 0 || px[2] > 0) {
            non_black_pixels += 1;
        }

        let r = f64::from(px[0]) / 255.0;
        let g = f64::from(px[1]) / 255.0;
        let b = f64::from(px[2]) / 255.0;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        if luma < min_luma {
            min_luma = luma;
        }
        if luma > max_luma {
            max_luma = luma;
        }

        // Welford's online algorithm for numerically stable variance.
        let count = (idx + 1) as f64;
        let delta = luma - mean;
        mean += delta / count;
        let delta2 = luma - mean;
        m2 += delta * delta2;
    }

    let dominant_count = color_counts.values().copied().max().unwrap_or(0);
    let non_background_pixels = pixel_count.saturating_sub(dominant_count);

    Ok(PixelStats {
        pixel_count,
        distinct_colors: color_counts.len(),
        non_black_pixels,
        non_background_pixels,
        min_luma,
        max_luma,
        luma_variance: m2 / (pixel_count as f64),
    })
}

/// Convenience check returning `true` iff `rgba` is a valid non-blank RGBA8 frame.
#[must_use]
pub fn has_non_blank_pixels(rgba: &[u8]) -> bool {
    analyze_rgba_pixels(rgba).is_ok_and(|stats| stats.is_non_blank())
}

/// Measured raw and gzipped byte size for one WASM bundle file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleFileMetric {
    /// Filename relative to `dist/` (e.g. `"sim_web_bg.wasm"`).
    pub name: String,
    /// Uncompressed file size in bytes.
    pub raw_bytes: u64,
    /// `gzip -9n` compressed size in bytes.
    pub gz_bytes: u64,
}

/// Aggregated WASM bundle budget verification report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleBudgetReport {
    /// Total uncompressed bytes across all bundle files.
    pub total_raw_bytes: u64,
    /// Total `gzip -9n` bytes across all bundle files.
    pub total_gz_bytes: u64,
    /// Configured budget ceiling in gzipped bytes.
    pub budget_gz_bytes: u64,
    /// Remaining headroom (`budget_gz_bytes - total_gz_bytes`).
    pub headroom_gz_bytes: u64,
}

fn validate_bundle_filename(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!(
            "invalid bundle filename {name:?}: must be a bare non-empty filename"
        ));
    }
    Ok(())
}

fn validate_single_entry<'a>(
    file: &'a BundleFileMetric,
    seen: &mut HashSet<&'a str>,
) -> Result<(u64, u64), String> {
    validate_bundle_filename(&file.name)?;
    if !seen.insert(file.name.as_str()) {
        return Err(format!("duplicate bundle file entry {:?}", file.name));
    }
    if file.raw_bytes == 0 || file.gz_bytes == 0 {
        return Err(format!(
            "anti-vacuity failure: bundle file {:?} has zero bytes",
            file.name
        ));
    }
    Ok((file.raw_bytes, file.gz_bytes))
}

fn validate_bundle_entries(files: &[BundleFileMetric]) -> Result<(u64, u64), String> {
    let mut seen = HashSet::with_capacity(files.len());
    let mut total_raw_bytes = 0_u64;
    let mut total_gz_bytes = 0_u64;

    for file in files {
        let (raw, gz) = validate_single_entry(file, &mut seen)?;
        total_raw_bytes = total_raw_bytes.saturating_add(raw);
        total_gz_bytes = total_gz_bytes.saturating_add(gz);
    }

    for required in REQUIRED_BUNDLE_FILES {
        if !seen.contains(required) {
            return Err(format!(
                "anti-vacuity failure: missing required bundle file {required:?}"
            ));
        }
    }

    Ok((total_raw_bytes, total_gz_bytes))
}

/// Validate a WASM bundle against anti-vacuity rules and `budget_gz_bytes`.
///
/// Fails loudly if:
/// - `budget_gz_bytes == 0`
/// - `files` is empty, contains duplicates, or has empty/path-like filenames
/// - any file has `raw_bytes == 0` or `gz_bytes == 0`
/// - any of [`REQUIRED_BUNDLE_FILES`] is missing
/// - `total_gz_bytes > budget_gz_bytes`
pub fn check_bundle_budget(
    files: &[BundleFileMetric],
    budget_gz_bytes: u64,
) -> Result<BundleBudgetReport, String> {
    if budget_gz_bytes == 0 {
        return Err("budget_gz_bytes must be greater than zero".to_string());
    }
    if files.is_empty() {
        return Err("anti-vacuity failure: bundle contains zero files".to_string());
    }

    let (total_raw_bytes, total_gz_bytes) = validate_bundle_entries(files)?;

    if total_gz_bytes > budget_gz_bytes {
        return Err(format!(
            "bundle gzipped size {total_gz_bytes} bytes exceeds budget {budget_gz_bytes} bytes"
        ));
    }

    Ok(BundleBudgetReport {
        total_raw_bytes,
        total_gz_bytes,
        budget_gz_bytes,
        headroom_gz_bytes: budget_gz_bytes - total_gz_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_e2e_html_mounts_required_dom_and_rejects_bad_boot_name() {
        let html = build_e2e_html("sim_boot.js", Preset::InnerPlanets)
            .expect("valid boot filename must build HTML");
        assert!(html.contains("<meta name=\"viewport\""));
        assert!(html.contains("data-sim-root"));
        assert!(html.contains("data-sim-canvas"));
        assert!(html.contains("data-sim-preset=\"inner_planets\""));
        assert!(html.contains("data-sim-poster"));
        assert!(html.contains("data-sim-action=\"toggle-play\""));
        assert!(html.contains("data-sim-action=\"reset\""));
        assert!(html.contains("data-sim-action=\"zoom-in\""));
        assert!(html.contains("data-sim-action=\"zoom-out\""));
        assert!(html.contains("data-sim-speed=\"12\""));
        assert!(html.contains("src=\"./sim_boot.js\""));
        assert!(html.contains("physics/n_body_gravitational"));

        assert!(build_e2e_html("../evil.js", Preset::EarthSun).is_err());
        assert!(build_e2e_html("", Preset::EarthSun).is_err());
    }

    #[test]
    fn pixel_analysis_distinguishes_blank_corrupt_and_rendered_frames() {
        // Uniform dark background -> blank (1 distinct color, 0 non-background).
        let uniform = [8_u8, 10, 20, 255].repeat(64);
        let stats = analyze_rgba_pixels(&uniform).expect("valid RGBA");
        assert_eq!(stats.pixel_count, 64);
        assert_eq!(stats.distinct_colors, 1);
        assert_eq!(stats.non_background_pixels, 0);
        assert!(!stats.is_non_blank());
        assert!(!has_non_blank_pixels(&uniform));

        // Single corrupt bright pixel must NOT pass (non_background_pixels == 1 < 16).
        let mut single_corrupt = uniform.clone();
        single_corrupt[0..4].copy_from_slice(&[255, 255, 255, 255]);
        let corrupt_stats = analyze_rgba_pixels(&single_corrupt).expect("valid RGBA");
        assert_eq!(corrupt_stats.non_background_pixels, 1);
        assert!(!corrupt_stats.is_non_blank());

        // Background + >= 16 bright Sun/planet pixels -> genuinely non-blank.
        let mut rendered = uniform;
        for px in 0..MIN_NON_BACKGROUND_PIXELS {
            let off = px * 4;
            rendered[off..off + 4].copy_from_slice(&[255, 216, 90, 255]);
        }
        let stats2 = analyze_rgba_pixels(&rendered).expect("valid RGBA");
        assert_eq!(stats2.distinct_colors, 2);
        assert_eq!(stats2.non_background_pixels, MIN_NON_BACKGROUND_PIXELS);
        assert_eq!(stats2.non_black_pixels, 64);
        assert!(stats2.max_luma > stats2.min_luma);
        assert!(stats2.luma_variance > 1e-4);
        assert!(stats2.is_non_blank());
        assert!(has_non_blank_pixels(&rendered));
    }

    #[test]
    fn pixel_analysis_refuses_empty_and_unaligned_buffers() {
        assert!(analyze_rgba_pixels(&[]).is_err());
        assert!(analyze_rgba_pixels(&[1, 2, 3]).is_err());
        assert!(!has_non_blank_pixels(&[]));
    }

    #[test]
    fn bundle_budget_enforces_anti_vacuity_duplicates_and_envelope() {
        let valid = vec![
            BundleFileMetric {
                name: "sim_web.js".to_string(),
                raw_bytes: 12_000,
                gz_bytes: 4_000,
            },
            BundleFileMetric {
                name: "sim_web_bg.wasm".to_string(),
                raw_bytes: 120_000,
                gz_bytes: 48_000,
            },
            BundleFileMetric {
                name: "sim_boot.js".to_string(),
                raw_bytes: 120,
                gz_bytes: 100,
            },
        ];

        let report = check_bundle_budget(&valid, SIM_ENVELOPE_GZ_BYTES).expect("within budget");
        assert_eq!(report.total_raw_bytes, 132_120);
        assert_eq!(report.total_gz_bytes, 52_100);
        assert_eq!(report.headroom_gz_bytes, 12_900);

        // Over budget, zero budget, empty list, missing required file must fail.
        assert!(check_bundle_budget(&valid, 50_000).is_err());
        assert!(check_bundle_budget(&valid, 0).is_err());
        assert!(check_bundle_budget(&[], SIM_ENVELOPE_GZ_BYTES).is_err());
        assert!(check_bundle_budget(&valid[..2], SIM_ENVELOPE_GZ_BYTES).is_err());

        // Duplicate filename must fail.
        let mut dup = valid.clone();
        dup.push(valid[0].clone());
        assert!(check_bundle_budget(&dup, SIM_ENVELOPE_GZ_BYTES).is_err());

        // Empty or path-like filename must fail.
        for bad_name in ["", "sub/sim_web.js", "sub\\sim_web.js", "../sim_web.js"] {
            let mut bad = valid.clone();
            bad.push(BundleFileMetric {
                name: bad_name.to_string(),
                raw_bytes: 10,
                gz_bytes: 10,
            });
            assert!(
                check_bundle_budget(&bad, SIM_ENVELOPE_GZ_BYTES).is_err(),
                "expected bad name {bad_name:?} to fail"
            );
        }

        // Zero-byte artifact must fail.
        let mut zero_file = valid;
        zero_file[2].raw_bytes = 0;
        assert!(check_bundle_budget(&zero_file, SIM_ENVELOPE_GZ_BYTES).is_err());
    }
}
