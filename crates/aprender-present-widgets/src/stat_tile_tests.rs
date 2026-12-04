use super::*;
use presentar_core::draw::DrawCommand;
use presentar_core::{Point, RecordingCanvas};

// ===== Construction and accessors =====

#[test]
fn test_new_keeps_label_and_value() {
    let tile = StatTile::new("Latency", 12.5);
    assert_eq!(tile.label(), "Latency");
    assert_eq!(tile.get_value(), Some(12.5));
    assert_eq!(tile.get_delta(), None);
}

#[test]
fn test_value_text_uses_precision() {
    let tile = StatTile::new("x", 3.14159);
    assert_eq!(tile.value_text(), "3.14");
    assert_eq!(tile.clone().precision(0).value_text(), "3");
    assert_eq!(tile.precision(4).value_text(), "3.1416");
}

#[test]
fn test_non_finite_value_is_absent() {
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let tile = StatTile::new("x", v);
        assert_eq!(tile.get_value(), None);
        assert_eq!(tile.value_text(), "n/a");
    }
}

#[test]
fn test_delta_text_carries_sign() {
    let up = StatTile::new("x", 1.0).delta(0.5);
    assert_eq!(up.delta_text().as_deref(), Some("+0.50"));
    let down = StatTile::new("x", 1.0).delta(-0.25);
    assert_eq!(down.delta_text().as_deref(), Some("-0.25"));
    let flat = StatTile::new("x", 1.0).delta(0.0);
    assert_eq!(flat.delta_text().as_deref(), Some("+0.00"));
}

#[test]
fn test_non_finite_delta_is_absent() {
    let tile = StatTile::new("x", 1.0).delta(f64::NAN);
    assert_eq!(tile.get_delta(), None);
    assert_eq!(tile.delta_text(), None);
}

#[test]
fn test_delta_text_follows_precision() {
    let tile = StatTile::new("x", 1.0).delta(0.5).precision(1);
    assert_eq!(tile.delta_text().as_deref(), Some("+0.5"));
}

// Review N4: an absurd precision must clamp, not panic or exhaust memory

#[test]
fn test_precision_is_clamped_to_max() {
    let tile = StatTile::new("x", 1.0).precision(usize::MAX);
    assert_eq!(tile.get_precision(), MAX_PRECISION);
    let shown = StatTile::new("x", f64::MAX).precision(usize::MAX);
    assert!(shown.value_text().len() <= 400);
    let change = StatTile::new("x", 1.0)
        .delta(-f64::MAX)
        .precision(usize::MAX);
    assert!(change.delta_text().expect("delta").len() <= 400);
}

#[test]
fn test_precision_at_max_matches_clamped_output() {
    let huge = StatTile::new("x", 1.5).precision(usize::MAX);
    let capped = StatTile::new("x", 1.5).precision(MAX_PRECISION);
    assert_eq!(huge.value_text(), capped.value_text());
}

// ===== Widget trait =====

#[test]
fn test_type_id_is_stat_tile() {
    let tile = StatTile::new("x", 1.0);
    assert_eq!(Widget::type_id(&tile), TypeId::of::<StatTile>());
}

#[test]
fn test_measure_uses_preferred_size_under_loose_constraints() {
    let tile = StatTile::new("x", 1.0);
    let size = tile.measure(Constraints::loose(Size::new(400.0, 300.0)));
    assert_eq!(size, Size::new(120.0, 64.0));
}

#[test]
fn test_measure_clamps_to_tight_constraints() {
    let tile = StatTile::new("x", 1.0);
    let size = tile.measure(Constraints::loose(Size::new(50.0, 30.0)));
    assert_eq!(size, Size::new(50.0, 30.0));
}

#[test]
fn test_layout_returns_bounds_size() {
    let mut tile = StatTile::new("x", 1.0);
    let result = tile.layout(Rect::new(0.0, 0.0, 200.0, 80.0));
    assert_eq!(result.size, Size::new(200.0, 80.0));
}

#[test]
fn test_paint_draws_background_label_and_value() {
    let mut tile = StatTile::new("Latency", 12.5);
    tile.layout(Rect::new(0.0, 0.0, 120.0, 64.0));
    let mut canvas = RecordingCanvas::new();
    tile.paint(&mut canvas);
    // background rect, label text, value text: no delta
    assert_eq!(canvas.command_count(), 3);
    match &canvas.commands()[0] {
        DrawCommand::Rect { bounds, style, .. } => {
            assert_eq!(bounds.width, 120.0);
            assert_eq!(bounds.height, 64.0);
            assert!(style.fill.is_some());
        }
        _ => panic!("Expected background Rect first"),
    }
}

#[test]
fn test_paint_adds_delta_when_present() {
    let mut tile = StatTile::new("Latency", 12.5).delta(-1.0);
    tile.layout(Rect::new(0.0, 0.0, 120.0, 64.0));
    let mut canvas = RecordingCanvas::new();
    tile.paint(&mut canvas);
    assert_eq!(canvas.command_count(), 4);
}

#[test]
fn test_paint_before_layout_still_records_without_panic() {
    let tile = StatTile::new("x", 1.0);
    let mut canvas = RecordingCanvas::new();
    tile.paint(&mut canvas);
    assert_eq!(canvas.command_count(), 3);
}

#[test]
fn test_event_is_not_consumed() {
    let mut tile = StatTile::new("x", 1.0);
    let event = Event::MouseMove {
        position: Point::new(1.0, 1.0),
    };
    assert!(tile.event(&event).is_none());
}

#[test]
fn test_tile_is_static_and_has_no_children() {
    let mut tile = StatTile::new("x", 1.0);
    assert!(!tile.is_interactive());
    assert!(!tile.is_focusable());
    assert!(tile.children().is_empty());
    assert!(tile.children_mut().is_empty());
    assert_eq!(tile.accessible_role(), AccessibleRole::Generic);
}

#[test]
fn test_accessible_name_and_test_id() {
    let tile = StatTile::new("x", 1.0)
        .accessible_name("Latency tile")
        .test_id("latency-tile");
    assert_eq!(Widget::accessible_name(&tile), Some("Latency tile"));
    assert_eq!(Widget::test_id(&tile), Some("latency-tile"));
    let bare = StatTile::new("x", 1.0);
    assert_eq!(Widget::accessible_name(&bare), None);
    assert_eq!(Widget::test_id(&bare), None);
}

// ===== Brick contract =====

#[test]
fn test_brick_contract() {
    let tile = StatTile::new("x", 1.0).test_id("latency-tile");
    assert_eq!(tile.brick_name(), "StatTile");
    assert_eq!(tile.assertions().len(), 1);
    assert_eq!(tile.budget(), BrickBudget::uniform(16));
    assert!(tile.verify().failed.is_empty());
    assert!(tile.to_html().contains("brick-stattile"));
    assert!(tile.to_css().contains(".brick-stattile"));
    assert_eq!(Brick::test_id(&tile), Some("latency-tile"));
}

// ===== Review FAIL d061993631: deserialize must clamp precision (N4) =====

#[test]
fn test_deserialize_clamps_precision_to_max() {
    let json = serde_json::to_string(&StatTile::new("x", 1.0)).expect("serialize");
    let forged = json.replace("\"precision\":2", "\"precision\":1000");
    assert_ne!(forged, json, "fixture must carry the precision field");
    let tile: StatTile = serde_json::from_str(&forged).expect("deserialize");
    assert_eq!(tile.get_precision(), MAX_PRECISION);
}
