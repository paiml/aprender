//! Integration tests for `aprender-present score --format svg`.

use std::process::Command;

#[test]
fn score_format_svg_emits_pure_svg_even_with_badge_flag() {
    let dir = std::env::temp_dir().join(format!("apr-score-svg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let manifest = dir.join("presentar.yaml");
    std::fs::write(
        &manifest,
        "presentar: \"1.0\"\nname: \"Test\"\nversion: \"1.0.0\"\nlayout:\n  type: stack\n  sections: []\n",
    )
    .expect("write manifest");
    let badge = dir.join("badge.svg");

    let out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args(["score", manifest.to_str().expect("utf8"), "--format", "svg"])
        .output()
        .expect("run score --format svg");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let svg = String::from_utf8(out.stdout).expect("utf8");
    let stderr = String::from_utf8(out.stderr).expect("utf8");
    let trimmed = svg.trim();
    assert!(
        trimmed.starts_with(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="100.00" height="24.00" viewBox="0 0 100.00 24.00">"#
        ),
        "got: {trimmed}"
    );
    assert!(trimmed.ends_with("</svg>"), "got: {trimmed}");
    let expected_digest = format!(
        "fnv1a={:016x}",
        presentar_core::svg::SvgCanvas::fnv1a_64(trimmed.as_bytes())
    );
    assert!(
        stderr.contains(&expected_digest),
        "expected {expected_digest} in stderr: {stderr}"
    );
    let text_start = trimmed.find("<text ").expect("text element");
    let label = trimmed[text_start..]
        .split('>')
        .nth(1)
        .and_then(|s| s.strip_suffix("</text></svg>"))
        .expect("score label");
    let score_str = label.split("/100 (").next().expect("score prefix");
    let score_val: f64 = score_str.parse().expect("numeric score");
    assert!(score_val > 0.0 && score_val <= 100.0, "score: {score_val}");
    let expected_bar =
        format!(r#"width="{score_val:.2}" height="24.00" fill="rgba(0,255,0,1.000)""#);
    assert!(
        trimmed.contains(&expected_bar),
        "expected bar {expected_bar} in {trimmed}"
    );

    let out_badge = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "svg",
            "--badge",
            badge.to_str().expect("utf8"),
        ])
        .output()
        .expect("run score --format svg --badge");
    assert!(
        out_badge.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_badge.stderr)
    );
    let svg_badge = String::from_utf8(out_badge.stdout).expect("utf8");
    let trimmed_badge = svg_badge.trim();
    assert!(trimmed_badge.starts_with("<svg "), "got: {trimmed_badge}");
    assert!(trimmed_badge.ends_with("</svg>"), "got: {trimmed_badge}");
    assert!(
        !trimmed_badge.contains("Badge written"),
        "stdout corrupted: {trimmed_badge}"
    );
    assert_eq!(trimmed_badge, trimmed);
    let badge_contents = std::fs::read_to_string(&badge).expect("read badge");
    assert!(badge_contents.contains("<svg"), "badge: {badge_contents}");

    let _ = std::fs::remove_dir_all(&dir);
}
