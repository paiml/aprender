//! Regression tests ensuring `aprender-present-core` keeps `web-time` and
//! `aprender-present-scene3d` optional (so `default-features = false` pure-WASM
//! consumers stay within their size budget) while preserving `0.83` default
//! feature compatibility for external consumers, and never invents a synthetic
//! stand-in clock on bare `wasm32`.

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
fn web_time_and_scene3d_are_optional_with_semver_safe_defaults() {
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
            "`{dep}` must be optional in aprender-present-core/Cargo.toml so `default-features = false` pure-WASM builds do not pull it in: {line}"
        );
    }

    let default_line = features
        .iter()
        .copied()
        .find(|l| l.starts_with("default") && l["default".len()..].trim_start().starts_with('='))
        .expect("expected `default = [...]` in [features]");
    for required in ["browser-time", "scene3d"] {
        assert!(
            default_line.contains(required),
            "`default` features must keep `{required}` enabled for 0.83 patch semver compatibility: {default_line}"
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

#[test]
fn gesture_does_not_invent_fake_wasm_instant() {
    let gesture_src = include_str!("../src/gesture.rs");
    assert!(
        !gesture_src.contains("pub struct Instant"),
        "gesture.rs must not define a fake stand-in Instant clock on bare wasm32"
    );
    assert!(
        !gesture_src.contains("static TICKS"),
        "gesture.rs must not invent synthetic tick timestamps on bare wasm32"
    );
}

#[test]
fn two_taps_1000ms_apart_are_not_double_tap() {
    use presentar_core::{Event, GestureRecognizer, Point, TouchId};
    use std::time::Duration;

    let mut recognizer = GestureRecognizer::new();
    let pos = Point::new(100.0, 200.0);

    let tap = |rec: &mut GestureRecognizer, id: u32, start_ms: u64, end_ms: u64| {
        assert!(rec
            .process_at(
                &Event::TouchStart {
                    id: TouchId::new(id),
                    position: pos,
                    pressure: 0.5,
                },
                Duration::from_millis(start_ms),
            )
            .is_none());
        rec.process_at(
            &Event::TouchEnd {
                id: TouchId::new(id),
                position: pos,
            },
            Duration::from_millis(end_ms),
        )
    };

    // First tap at t = 0..50 ms -> count == 1
    let first = tap(&mut recognizer, 1, 0, 50);
    assert!(
        matches!(first, Some(Event::GestureTap { count: 1, .. })),
        "expected first tap count=1, got {first:?}"
    );

    // Second tap 1,000 ms later (t = 1050..1100 ms > double_tap_ms=300) -> NOT a double tap
    let second = tap(&mut recognizer, 2, 1050, 1100);
    assert!(
        matches!(second, Some(Event::GestureTap { count: 1, .. })),
        "two taps 1,000 ms apart must not be a double tap; got {second:?}"
    );

    // Third tap 100 ms after second (t = 1200..1220 ms < double_tap_ms=300) -> double tap
    let third = tap(&mut recognizer, 3, 1200, 1220);
    assert!(
        matches!(third, Some(Event::GestureTap { count: 2, .. })),
        "two taps 100 ms apart should be a double tap; got {third:?}"
    );
}

#[test]
fn long_press_at_explicit_timestamps() {
    use presentar_core::{Event, GestureRecognizer, Point, TouchId};
    use std::time::Duration;

    let mut recognizer = GestureRecognizer::new();
    let pos = Point::new(50.0, 60.0);

    recognizer.process_at(
        &Event::TouchStart {
            id: TouchId::new(1),
            position: pos,
            pressure: 0.5,
        },
        Duration::from_millis(100),
    );

    // 499 ms elapsed (< 500 ms threshold) -> no long press
    assert!(recognizer
        .check_long_press_at(Duration::from_millis(599))
        .is_none());

    // 500 ms elapsed -> long press fires
    let lp = recognizer.check_long_press_at(Duration::from_millis(600));
    assert!(matches!(lp, Some(Event::GestureLongPress { .. })));
}
