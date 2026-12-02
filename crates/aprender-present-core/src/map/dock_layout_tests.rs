//! Tests for the dock layout (MAP-7). Each test names the mutation that turns it red.

use super::*;

fn rect(min: (f64, f64), max: (f64, f64)) -> Bounds {
    Bounds::new(min, max).expect("valid rect")
}

#[test]
fn dock_layout_moves_dock_to_bottom_sheet() {
    // Mutation: the wide branch places the dock as a bottom sheet, or the narrow branch places
    // it as a column -> the split axis flips and both literal layouts fail.
    let wide = dock_layout(1200.0, 800.0).expect("wide layout");
    assert_eq!(wide.0, rect((0.0, 0.0), (880.0, 800.0)));
    assert_eq!(wide.1, rect((880.0, 0.0), (1200.0, 800.0)));

    let narrow = dock_layout(400.0, 800.0).expect("narrow layout");
    assert_eq!(narrow.0, rect((0.0, 0.0), (400.0, 480.0)));
    assert_eq!(narrow.1, rect((0.0, 480.0), (400.0, 800.0)));
}

#[test]
fn dock_layout_switches_at_the_600_px_boundary() {
    // Mutation: `width > NARROW_MAX_WIDTH` becomes `>=` -> the 600 px case takes the column
    // branch and the first assertion fails. Mutation: the threshold drops to 599 -> same.
    let at = dock_layout(600.0, 500.0).expect("boundary");
    assert_eq!(at.1, rect((0.0, 300.0), (600.0, 500.0)));

    // Mutation: the threshold rises to 601 -> 600.5 px takes the sheet branch and fails.
    let just_above = dock_layout(600.5, 500.0).expect("just above");
    assert_eq!(just_above.1, rect((280.5, 0.0), (600.5, 500.0)));
}

#[test]
fn dock_layout_refuses_non_finite_and_non_positive_sizes() {
    // Mutation: dropping the finite check on either argument -> NaN returns Ok, not an error.
    assert_eq!(
        dock_layout(f64::NAN, 800.0),
        Err(MapError::NonFinite("width"))
    );
    assert_eq!(
        dock_layout(800.0, f64::NAN),
        Err(MapError::NonFinite("height"))
    );
    // Mutation: dropping the positivity check -> zero or negative sizes return Ok.
    assert_eq!(dock_layout(0.0, 800.0), Err(MapError::NonPositive("width")));
    assert_eq!(
        dock_layout(-1.0, 800.0),
        Err(MapError::NonPositive("width"))
    );
    assert_eq!(
        dock_layout(400.0, 0.0),
        Err(MapError::NonPositive("height"))
    );
}
