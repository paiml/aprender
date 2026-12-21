//! `aprender-present bundle` through the real binary, with a fake `wasm-pack` first on PATH
//! (aprender#6893). The fake records the `--out-dir` it was given and writes the glue there,
//! or writes nothing. So reverting how `bundle()` builds that directory, or deleting its
//! missing-glue refusal, turns a test here red, with no wasm toolchain installed.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("present-bundle-cli-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// A `wasm-pack` that logs its `--out-dir` and, when `FAKE_GLUE=1`, writes the two glue files.
fn fake_wasm_pack(dir: &Path) {
    let script = "#!/bin/sh\n\
        out=\n\
        while [ $# -gt 0 ]; do\n\
          if [ \"$1\" = --out-dir ]; then out=$2; fi\n\
          shift\n\
        done\n\
        printf '%s' \"$out\" > \"$FAKE_LOG\"\n\
        if [ \"$FAKE_GLUE\" = 1 ]; then\n\
          mkdir -p \"$out\"\n\
          echo 'export default 0;' > \"$out/presentar.js\"\n\
          printf '\\0' > \"$out/presentar_bg.wasm\"\n\
        fi\n";
    let path = dir.join("wasm-pack");
    fs::write(&path, script).expect("fake wasm-pack");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod");
}

fn bundle(cwd: &Path, output: &str, glue: bool) -> (Output, String) {
    let bin = cwd.join("bin");
    fs::create_dir_all(&bin).expect("bin");
    fake_wasm_pack(&bin);
    let log = cwd.join("out-dir.log");
    let path = format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args(["bundle", "--no-optimize", "--output", output])
        .current_dir(cwd)
        .env("PATH", path)
        .env("FAKE_LOG", &log)
        .env("FAKE_GLUE", if glue { "1" } else { "0" })
        .output()
        .expect("run bundle");
    let given = fs::read_to_string(&log).unwrap_or_default();
    (out, given)
}

/// FALSIFY-PRESENT_PAGE_NO_SCRIPT-009: a relative `-o` reaches the build tool as an absolute
/// glue directory inside that output, and the bundle is whole.
#[test]
fn relative_output_hands_the_build_tool_an_absolute_glue_dir() {
    let cwd = scratch("relative");
    let (out, given) = bundle(&cwd, "dist", true);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        Path::new(&given),
        cwd.join("dist/pkg"),
        "out-dir given to wasm-pack"
    );
    assert!(cwd.join("dist/index.html").is_file());
    assert!(cwd.join("dist/pkg/boot.js").is_file());
    let _ = fs::remove_dir_all(&cwd);
}

/// An absolute `-o` is kept as given, not prefixed (it used to land under `crates/`).
#[test]
fn absolute_output_is_kept_as_given() {
    let cwd = scratch("absolute");
    let target = scratch("absolute-target");
    let (out, given) = bundle(&cwd, target.to_str().expect("utf8"), true);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(Path::new(&given), target.join("pkg"));
    assert!(target.join("pkg/presentar_bg.wasm").is_file());
    let _ = fs::remove_dir_all(&cwd);
    let _ = fs::remove_dir_all(&target);
}

/// FALSIFY-PRESENT_PAGE_NO_SCRIPT-010: a build tool that succeeds but leaves no glue makes
/// `bundle` exit non-zero, name each missing file, and write no page.
#[test]
fn a_bundle_without_glue_is_refused_naming_each_file() {
    let cwd = scratch("noglue");
    let (out, _) = bundle(&cwd, "dist", false);
    assert!(!out.status.success(), "{out:?}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("pkg/presentar.js is missing"), "{err}");
    assert!(err.contains("pkg/presentar_bg.wasm is missing"), "{err}");
    assert!(!cwd.join("dist/index.html").exists());
    let _ = fs::remove_dir_all(&cwd);
}

/// FALSIFY-PRESENT_PAGE_NO_SCRIPT-004 through the verb: a project page with script is refused,
/// the verb exits non-zero, and no `index.html` is written.
#[test]
fn a_project_page_with_script_makes_the_verb_fail() {
    let cwd = scratch("refused");
    fs::create_dir_all(cwd.join("www")).expect("www");
    fs::write(
        cwd.join("www/index.html"),
        "<html><script>x()</script></html>",
    )
    .expect("page");
    let (out, _) = bundle(&cwd, "dist", true);
    assert!(!out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("refused"));
    assert!(!cwd.join("dist/index.html").exists());
    let _ = fs::remove_dir_all(&cwd);
}

/// A refused page must not leave an index.html from an earlier run beside the fresh glue.
#[test]
fn a_refused_page_removes_a_stale_index_html() {
    let cwd = scratch("stale");
    fs::create_dir_all(cwd.join("www")).expect("www");
    fs::create_dir_all(cwd.join("dist")).expect("dist");
    fs::write(cwd.join("dist/index.html"), "<script>old()</script>").expect("stale");
    fs::write(
        cwd.join("www/index.html"),
        "<html><script>x()</script></html>",
    )
    .expect("page");
    let (out, _) = bundle(&cwd, "dist", true);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(!cwd.join("dist/index.html").exists());
    let _ = fs::remove_dir_all(&cwd);
}

/// An unreadable (here non-UTF-8) project page is an error with a message, not a silent fallback.
#[test]
fn an_unreadable_project_page_makes_the_verb_fail() {
    let cwd = scratch("nonutf8");
    fs::create_dir_all(cwd.join("www")).expect("www");
    fs::write(cwd.join("www/index.html"), [0xff, 0xfe, 0x80]).expect("page");
    let (out, _) = bundle(&cwd, "dist", true);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read www/index.html"));
    assert!(!cwd.join("dist/index.html").exists());
    let _ = fs::remove_dir_all(&cwd);
}

const SOURCE_PAGE: &str = "<html><body>my own page</body></html>";

/// Lay out a project whose source page is `www/index.html`, bundle into `output`, and require a
/// refusal that leaves the source page byte-for-byte alone.
fn assert_source_page_survives(name: &str, output: &str, setup: impl Fn(&Path)) {
    let cwd = scratch(name);
    fs::create_dir_all(cwd.join("www")).expect("www");
    fs::write(cwd.join("www/index.html"), SOURCE_PAGE).expect("page");
    setup(&cwd);
    let (out, _) = bundle(&cwd, output, true);
    assert_ne!(out.status.code(), Some(0), "{out:?}");
    assert_eq!(
        fs::read_to_string(cwd.join("www/index.html")).expect("source page must still exist"),
        SOURCE_PAGE
    );
    let _ = fs::remove_dir_all(&cwd);
}

/// `-o www` would make the output page the source page: refuse, delete nothing.
#[test]
fn output_dir_equal_to_www_is_refused_and_keeps_the_source_page() {
    assert_source_page_survives("same-www", "www", |_| {});
}

#[test]
fn output_dir_dot_slash_www_is_refused_and_keeps_the_source_page() {
    assert_source_page_survives("same-dotwww", "./www", |_| {});
}

#[test]
fn output_dir_www_dotdot_www_is_refused_and_keeps_the_source_page() {
    assert_source_page_survives("same-dotdot", "www/../www", |_| {});
}

#[test]
fn output_dir_symlink_to_www_is_refused_and_keeps_the_source_page() {
    assert_source_page_survives("same-symlink", "dist", |cwd| {
        std::os::unix::fs::symlink(cwd.join("www"), cwd.join("dist")).expect("symlink");
    });
}

/// A refused page also removes a stale pkg/boot.js.
#[test]
fn a_refused_page_removes_a_stale_boot_js() {
    let cwd = scratch("stale-boot");
    fs::create_dir_all(cwd.join("www")).expect("www");
    fs::create_dir_all(cwd.join("dist/pkg")).expect("pkg");
    let boot = cwd.join("dist/pkg").join("boot.js");
    fs::write(&boot, "old()").expect("stale boot");
    fs::write(
        cwd.join("www/index.html"),
        "<html><script>x()</script></html>",
    )
    .expect("page");
    let (out, _) = bundle(&cwd, "dist", true);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(!boot.exists());
    let _ = fs::remove_dir_all(&cwd);
}

/// A removal that fails for a reason other than NotFound is an error naming the path.
#[test]
fn an_unremovable_stale_index_html_makes_the_verb_fail() {
    let cwd = scratch("unremovable");
    fs::create_dir_all(cwd.join("www")).expect("www");
    fs::create_dir_all(cwd.join("dist/index.html")).expect("index.html as a directory");
    fs::write(cwd.join("dist/index.html/keep"), "x").expect("keep");
    fs::write(cwd.join("www/index.html"), SOURCE_PAGE).expect("page");
    let (out, _) = bundle(&cwd, "dist", true);
    assert_ne!(out.status.code(), Some(0), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("index.html"));
    let _ = fs::remove_dir_all(&cwd);
}

#[test]
fn score_format_svg_emits_pure_svg_even_with_badge_flag() {
    let dir = scratch("score-svg");
    let manifest = dir.join("presentar.yaml");
    fs::write(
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
        .and_then(|s| s.strip_suffix("</text"))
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
    let badge_contents = fs::read_to_string(&badge).expect("read badge");
    assert!(badge_contents.contains("<svg"), "badge: {badge_contents}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn check_command_runs_subscription_refresh_schedule() {
    let cwd = scratch("check-refresh");
    let manifest = cwd.join("app.yaml");
    fs::write(
        &manifest,
        "presentar: \"0.1\"\nname: demo\nversion: \"1.0.0\"\nlayout:\n  type: dashboard\n  sections: []\n",
    )
    .expect("manifest");
    let out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args(["check", manifest.to_str().expect("utf8")])
        .output()
        .expect("run check");
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Refresh ticks/s: 1"),
        "expected refresh ticks in stdout: {stdout}"
    );
    let mvu_a = stdout
        .lines()
        .find_map(|l| l.strip_prefix("  Refresh MVU: ticks=2 seq=2 hash="))
        .expect("expected Refresh MVU line for 0-source manifest");
    assert_eq!(
        mvu_a,
        "fda89232c16e2d6f94d23bd55b9a6c6c241c1eb2631a27ff5cc50ee01a14d432"
    );

    let with_data = cwd.join("with_data.yaml");
    fs::write(
        &with_data,
        "presentar: \"0.1\"\nname: demo\nversion: \"1.0.0\"\ndata:\n  metrics:\n    source: file://metrics.csv\nlayout:\n  type: dashboard\n  sections: []\n",
    )
    .expect("manifest with data");
    let out_data = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args(["check", with_data.to_str().expect("utf8")])
        .output()
        .expect("run check with data");
    assert!(out_data.status.success(), "{out_data:?}");
    let stdout_data = String::from_utf8_lossy(&out_data.stdout);
    assert!(
        stdout_data.contains("Refresh ticks/s: 4"),
        "expected 4 refresh ticks/s for data manifest: {stdout_data}"
    );
    let mvu_b = stdout_data
        .lines()
        .find_map(|l| l.strip_prefix("  Refresh MVU: ticks=5 seq=5 hash="))
        .expect("expected Refresh MVU line for 1-source manifest");
    assert_eq!(
        mvu_b,
        "372e6f975223ad296fc2b80cdc7f7bf3a4fc65f65240c5e5111a26f2b6ba2a7d"
    );
    assert_ne!(
        mvu_a, mvu_b,
        "distinct MVU schedules must produce distinct digests"
    );
    assert!(
        stdout_data.contains("  Unique sections: 0 (rev 0)\n"),
        "expected 0 unique sections in stdout: {stdout_data}"
    );

    let with_sections = cwd.join("with_sections.yaml");
    fs::write(
        &with_sections,
        "presentar: \"0.1\"\nname: demo\nversion: \"1.0.0\"\nlayout:\n  type: dashboard\n  sections:\n    - id: hero\n      widgets: []\n    - id: \"  hero  \"\n      widgets: []\n    - id: \"   \"\n      widgets: []\n    - id: charts\n      widgets: []\n",
    )
    .expect("manifest with sections");
    let out_sec = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args(["check", with_sections.to_str().expect("utf8")])
        .output()
        .expect("run check with sections");
    assert!(out_sec.status.success(), "{out_sec:?}");
    let stdout_sec = String::from_utf8_lossy(&out_sec.stdout);
    assert!(
        stdout_sec.contains("  Sections: 4\n"),
        "expected 4 sections in stdout: {stdout_sec}"
    );
    assert!(
        stdout_sec.contains("  Unique sections: 2 (rev 2)\n"),
        "expected 2 unique sections (rev 2) in stdout: {stdout_sec}"
    );
    let _ = fs::remove_dir_all(&cwd);
}

#[test]
fn score_format_ppm_emits_pure_ppm_even_with_badge_flag() {
    let dir = scratch("score-ppm");
    let manifest = dir.join("presentar.yaml");
    fs::write(
        &manifest,
        "presentar: \"1.0\"\nname: \"Test\"\nversion: \"1.0.0\"\nlayout:\n  type: stack\n  sections: []\n",
    )
    .expect("write manifest");
    let badge = dir.join("badge.svg");

    let out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args(["score", manifest.to_str().expect("utf8"), "--format", "ppm"])
        .output()
        .expect("run score --format ppm");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ppm = String::from_utf8(out.stdout).expect("utf8");
    let lines: Vec<&str> = ppm.lines().collect();
    assert_eq!(lines[0], "P3");
    assert_eq!(lines[1], "100 24");
    assert_eq!(lines[2], "255");
    assert_eq!(lines.len(), 3 + 100 * 24);
    assert!(lines[3..].iter().any(|&l| l == "0 255 0"));
    assert!(lines[3..].iter().any(|&l| l == "255 255 255"));

    let out_badge = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "ppm",
            "--badge",
            badge.to_str().expect("utf8"),
        ])
        .output()
        .expect("run score --format ppm --badge");
    assert!(out_badge.status.success());
    let ppm_badge = String::from_utf8(out_badge.stdout).expect("utf8");
    assert!(!ppm_badge.contains("Badge written"));
    assert_eq!(ppm_badge, ppm);
    let badge_contents = fs::read_to_string(&badge).expect("read badge");
    assert!(badge_contents.contains("<svg"), "badge: {badge_contents}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn score_command_scene3d_svg_format_renders_projected_hud_and_digest() {
    let dir = scratch("score-scene3d-svg");
    let manifest = dir.join("app.yaml");
    fs::write(
        &manifest,
        "presentar: \"0.1\"\nname: demo\nversion: \"1.0.0\"\ndescription: demo\nlayout:\n  type: dashboard\n  sections: []\n",
    )
    .expect("write manifest");
    let badge = dir.join("badge.svg");

    let out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "scene3d-svg",
        ])
        .output()
        .expect("run score --format scene3d-svg");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let svg = String::from_utf8(out.stdout).expect("utf8");
    const EXPECTED_SVG: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"320.00\" height=\"180.00\" viewBox=\"0 0 320.00 180.00\"><circle cx=\"240.74\" cy=\"134.87\" r=\"10.00\" fill=\"rgba(0,255,0,1.000)\"/><text x=\"222.74\" y=\"138.87\" font-size=\"16.00\" fill=\"rgba(0,0,0,1.000)\">Perf</text><circle cx=\"160.00\" cy=\"53.92\" r=\"7.66\" fill=\"rgba(0,255,0,1.000)\"/><text x=\"131.50\" y=\"57.92\" font-size=\"16.00\" fill=\"rgba(0,0,0,1.000)\">Overall</text><circle cx=\"107.25\" cy=\"91.81\" r=\"5.68\" fill=\"rgba(0,255,0,1.000)\"/><text x=\"82.25\" y=\"95.81\" font-size=\"16.00\" fill=\"rgba(0,0,0,1.000)\">Struct</text></svg>\n";
    assert_eq!(svg, EXPECTED_SVG);
    let stderr = String::from_utf8_lossy(&out.stderr);
    // Leading-zero digest (< 2^60) kills reverting scene3d-svg stderr to unpadded {d:x}.
    let digest = presentar_core::svg::SvgCanvas::fnv1a_64(svg.trim().as_bytes());
    assert_eq!(digest, 0x0904_80fa_2f83_4097);
    assert_eq!(stderr, "fnv1a=090480fa2f834097\n", "stderr: {stderr:?}");

    // Also pin a leading-zero digest (< 2^60) and trailing newline through the --format svg arm.
    let svg_manifest = dir.join("svg_leading_zero.yaml");
    fs::write(
        &svg_manifest,
        "presentar: \"0.1\"\nname: demo\nversion: \"1.0.0\"\ndescription: demo\ndata:\n  metrics:\n    source: file://metrics.csv\nlayout:\n  type: dashboard\n  sections: []\n",
    )
    .expect("write svg manifest");
    let out_svg = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            svg_manifest.to_str().expect("utf8"),
            "--format",
            "svg",
        ])
        .output()
        .expect("run score --format svg");
    assert!(out_svg.status.success());
    assert!(
        String::from_utf8_lossy(&out_svg.stdout).ends_with("</svg>\n"),
        "expected trailing newline on --format svg stdout"
    );
    assert_eq!(
        String::from_utf8_lossy(&out_svg.stderr),
        "fnv1a=047fd81c82b79440\n"
    );

    let out_badge = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "scene3d-svg",
            "--badge",
            badge.to_str().expect("utf8"),
        ])
        .output()
        .expect("run score --format scene3d-svg --badge");
    assert!(out_badge.status.success());
    let svg_badge = String::from_utf8(out_badge.stdout).expect("utf8");
    assert!(!svg_badge.contains("Badge written"));
    assert_eq!(svg_badge, svg);
    let badge_contents = fs::read_to_string(&badge).expect("read badge");
    assert!(badge_contents.contains("<svg"), "badge: {badge_contents}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn score_format_trace_json_emits_mvu_trace_and_digest() {
    let dir = scratch("score-trace-json");
    let manifest = dir.join("presentar.yaml");
    fs::write(
        &manifest,
        "presentar: \"1.0\"\nname: \"TraceDemo\"\nversion: \"1.0.0\"\ndata:\n  gpu:\n    source: file://gpu.csv\nlayout:\n  type: stack\n  sections:\n    - id: s1\n      widgets: []\n    - id: s2\n      widgets: []\n",
    )
    .expect("write manifest");

    let out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "trace-json",
        ])
        .output()
        .expect("run score --format trace-json");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    assert_eq!(
        stdout,
        "{\"frames\":[{\"brick_name\":\"TraceDemo\",\"brick_ms\":61.866665,\"alloc_count\":2,\"h2d_count\":1,\"sync_count\":1,\"tok_s\":20.0}],\"paused\":false,\"selected_brick\":0,\"capacity\":256}\n"
    );

    let stderr = String::from_utf8(out.stderr).expect("utf8 stderr");
    assert_eq!(
        stderr,
        "trace_digest=712c992d49ff0d01da39538af9d1b66aad0ecf9df17e2c64865d2ff175aaa406 frames=1 paused=false selected=Some(0)\n"
    );

    // --badge must not corrupt pure JSON stdout.
    let badge = dir.join("badge.svg");
    let out_badge = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "trace-json",
            "--badge",
            badge.to_str().expect("utf8"),
        ])
        .output()
        .expect("run score --format trace-json --badge");
    assert!(out_badge.status.success());
    let stdout_badge = String::from_utf8(out_badge.stdout).expect("utf8 badge stdout");
    assert!(!stdout_badge.contains("Badge written"));
    assert_eq!(stdout_badge, stdout);
    let badge_contents = fs::read_to_string(&badge).expect("read badge");
    assert!(badge_contents.contains("<svg"), "badge: {badge_contents}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn score_format_cockpit_svg_emits_left_padded_svg_and_digest() {
    let dir = scratch("score-cockpit-svg");
    let manifest = dir.join("presentar.yaml");
    fs::write(
        &manifest,
        "presentar: \"1.0\"\nname: \"TraceDemo\"\nversion: \"1.0.0\"\ndata:\n  gpu:\n    source: file://gpu.csv\nlayout:\n  type: stack\n  sections:\n    - id: s1\n      widgets: []\n    - id: s2\n      widgets: []\n",
    )
    .expect("write manifest");

    let out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "cockpit-svg",
        ])
        .output()
        .expect("run score --format cockpit-svg");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    assert!(stdout.ends_with("</svg>\n"), "expected trailing newline");
    let trimmed = stdout.trim();
    assert!(
        trimmed.starts_with(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="640.00" height="240.00" viewBox="0 0 640.00 240.00">"#
        ),
        "got: {trimmed}"
    );
    assert!(trimmed.ends_with("</svg>"));
    assert!(trimmed.contains(r#"x="12.00" y="22.00""#));
    assert!(trimmed.contains("tier:canvas2d (cli-svg) | LIVE"));
    assert!(trimmed.contains("apr:20.0 llama:20.0 (1.00x MATCH)"));
    assert!(trimmed.contains("selected: TraceDemo (61.9ms)"));
    assert!(trimmed.contains("tok/s:20.0 alloc:2 h2d:1 sync:1"));

    let stderr = String::from_utf8(out.stderr).expect("utf8 stderr");
    let expected_digest = format!(
        "fnv1a={:016x}\n",
        presentar_core::svg::SvgCanvas::fnv1a_64(trimmed.as_bytes())
    );
    assert_eq!(stderr, expected_digest);

    let badge = dir.join("badge.svg");
    let out_badge = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            manifest.to_str().expect("utf8"),
            "--format",
            "cockpit-svg",
            "--badge",
            badge.to_str().expect("utf8"),
        ])
        .output()
        .expect("run score --format cockpit-svg --badge");
    assert!(out_badge.status.success());
    let stdout_badge = String::from_utf8(out_badge.stdout).expect("utf8 badge stdout");
    assert!(!stdout_badge.contains("Badge written"));
    assert_eq!(stdout_badge, stdout);
    assert!(fs::read_to_string(&badge)
        .expect("read badge")
        .contains("<svg"));

    // Control char in manifest name must return clean exit code 1 (not panic 101).
    let bad_manifest = dir.join("bad.yaml");
    fs::write(
        &bad_manifest,
        "presentar: \"1.0\"\nname: \"Bad\\u0001Name\"\nversion: \"1.0.0\"\nlayout:\n  type: stack\n  sections: []\n",
    )
    .expect("write bad manifest");
    let bad_out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            bad_manifest.to_str().expect("utf8"),
            "--format",
            "cockpit-svg",
        ])
        .output()
        .expect("run bad cockpit-svg");
    assert_eq!(bad_out.status.code(), Some(1));
    let bad_err = String::from_utf8(bad_out.stderr).expect("utf8 bad stderr");
    assert_eq!(bad_err, "Cockpit SVG error: invalid SVG control-char\n");

    // Low-score manifest (< 50.0) must emit DIVERGE in CLI cockpit-svg output.
    let low_manifest = dir.join("low.yaml");
    fs::write(
        &low_manifest,
        "presentar: \"1.0\"\nname: \"Low\"\nversion: \"1.0.0\"\nlayout:\n  type: stack\n  sections: []\n",
    )
    .expect("write low manifest");
    let low_out = Command::new(env!("CARGO_BIN_EXE_aprender-present"))
        .args([
            "score",
            low_manifest.to_str().expect("utf8"),
            "--format",
            "cockpit-svg",
        ])
        .output()
        .expect("run low cockpit-svg");
    assert!(low_out.status.success());
    let low_svg = String::from_utf8(low_out.stdout).expect("utf8 low svg");
    assert!(low_svg.contains("apr:20.0 llama:20.0 (1.00x DIVERGE)"));

    let _ = fs::remove_dir_all(&dir);
}
