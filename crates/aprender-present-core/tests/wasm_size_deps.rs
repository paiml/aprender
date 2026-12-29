//! Regression test ensuring `aprender-present-core`'s default feature set stays
//! free of heavy browser/3D dependencies (`web-time`, `aprender-present-scene3d`)
//! so pure-WASM consumers stay within their size budget.

fn section_lines<'a>(manifest: &'a str, header: &str) -> Vec<&'a str> {
    let mut in_section = false;
    let mut out = Vec::new();
    for raw in manifest.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_section = line == header;
            continue;
        }
        if in_section && !line.is_empty() && !line.starts_with('#') {
            out.push(line);
        }
    }
    out
}

#[test]
fn web_time_and_scene3d_are_optional_and_not_in_default_features() {
    let manifest = include_str!("../Cargo.toml");
    let deps = section_lines(manifest, "[dependencies]");
    let features = section_lines(manifest, "[features]");

    for dep in ["web-time", "aprender-present-scene3d"] {
        let line = deps
            .iter()
            .copied()
            .find(|l| l.starts_with(dep) && l[dep.len()..].trim_start().starts_with('='))
            .unwrap_or_else(|| panic!("expected `{dep}` in [dependencies]"));
        assert!(
            line.contains("optional = true"),
            "`{dep}` must be optional in aprender-present-core/Cargo.toml so pure-WASM builds do not pull it in: {line}"
        );
    }

    let default_line = features
        .iter()
        .copied()
        .find(|l| l.starts_with("default") && l["default".len()..].trim_start().starts_with('='))
        .expect("expected `default = [...]` in [features]");
    for forbidden in [
        "browser-time",
        "web-time",
        "scene3d",
        "aprender-present-scene3d",
    ] {
        assert!(
            !default_line.contains(forbidden),
            "`default` features must not enable `{forbidden}`: {default_line}"
        );
    }

    assert!(
        features
            .iter()
            .any(|l| l.starts_with("browser-time") && l.contains("dep:web-time")),
        "expected `browser-time = [\"dep:web-time\"]` feature"
    );
    assert!(
        features
            .iter()
            .any(|l| l.starts_with("scene3d") && l.contains("dep:aprender-present-scene3d")),
        "expected `scene3d = [\"dep:aprender-present-scene3d\"]` feature"
    );
}
