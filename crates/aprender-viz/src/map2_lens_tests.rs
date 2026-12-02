//! Tests for the MAP-8 active-lens pixel check (APR-MAP-001 row MAP-8, PMAT-7782).
//!
//! Each delta goes through the real client mirror (`LiveColumns::apply_batch`) and the real
//! scheduler (`Layers`), so the render counts are the ones the lab reports. Each test names the
//! mutation that turns it red.

use super::*;
use presentar_core::map::live::LiveColumns;
use presentar_core::map::{Camera2D, Layers, LensId};

const ACTIVE: LensId = 1;
const COLS: u32 = 4;
const CELLS: u32 = 12;
/// Cell whose start value is 1.0, so a delta to 1.5 clamps to the same colour.
const SATURATED: u32 = 11;

fn cam() -> Camera2D {
    Camera2D::new((0.0, 0.0), 10.0, (800.0, 600.0)).expect("valid camera")
}

/// A 4 by 3 active lens with a non-trivial start, applied as seq 1 so the delta under test is
/// seq 2. Cell `SATURATED` starts at 1.0, the others at `i / 12`.
fn start() -> (LiveColumns, Layers, Framebuffer) {
    let mut live = LiveColumns::default();
    live.register(ACTIVE, CELLS as usize).expect("fresh lens");
    let (mut cache, _) = Layers::new(cam(), Some(ACTIVE));
    let init: Vec<(u32, f32)> =
        (0..CELLS).map(|i| (i, if i == SATURATED { 1.0 } else { i as f32 / 12.0 })).collect();
    live.apply_batch(&mut cache, ACTIVE, 1, &init).expect("seq 1 applies");
    let fb = paint_lens_column(live.values(ACTIVE).expect("registered"), COLS).expect("paints");
    (live, cache, fb)
}

fn renders_of(base: u32, lens: u32, overlay: u32) -> Renders {
    Renders { base, lens, overlay }
}

/// Applies `delta` as seq 2 and checks the frame painted from the mirror after it.
/// `repaint` replaces that paint, to plant a broken one.
fn run(delta: &[(u32, f32)], repaint: Option<Framebuffer>) -> DeltaCheck {
    let (mut live, mut cache, before) = start();
    let before_vals = live.values(ACTIVE).expect("registered").to_vec();
    let outcome = live.apply_batch(&mut cache, ACTIVE, 2, delta).expect("seq 2 applies");
    let after_vals = live.values(ACTIVE).expect("registered").to_vec();
    let changed: Vec<u32> = (0..CELLS)
        .filter(|&i| before_vals[i as usize].to_bits() != after_vals[i as usize].to_bits())
        .collect();
    let after = repaint.unwrap_or_else(|| paint_lens_column(&after_vals, COLS).expect("paints"));
    check_active_delta(&before, &after, COLS, &changed, outcome.renders)
}

#[test]
fn active_delta_changes_only_the_changed_cell_pixels() {
    // Cell 5 goes from 5/12 to 1.0: its pixels change, every other cell stays byte-identical.
    let check = run(&[(5, 1.0)], None);
    assert!(check.is_green(), "expected green, got {:?}", check.failures);
}

#[test]
fn changed_cell_pixels_really_differ() {
    let (mut live, mut cache, before) = start();
    live.apply_batch(&mut cache, ACTIVE, 2, &[(5, 1.0)]).expect("seq 2 applies");
    let after = paint_lens_column(live.values(ACTIVE).expect("registered"), COLS).expect("paints");
    let (x, y) = ((5 % COLS) * LENS_CELL_PX, (5 / COLS) * LENS_CELL_PX);
    assert_ne!(before.get_pixel(x, y), after.get_pixel(x, y));
}

#[test]
fn planted_same_colour_delta_turns_the_check_red() {
    // The value changes from 1.0 to 1.5, which clamps to the same colour: no pixel changes, so
    // the check must report the changed cell as red.
    let (mut live, mut cache, before) = start();
    let outcome =
        live.apply_batch(&mut cache, ACTIVE, 2, &[(SATURATED, 1.5)]).expect("seq 2 applies");
    let after_vals = live.values(ACTIVE).expect("registered").to_vec();
    assert_eq!(after_vals[SATURATED as usize], 1.5);
    let after = paint_lens_column(&after_vals, COLS).expect("paints");
    let check = check_active_delta(&before, &after, COLS, &[SATURATED], outcome.renders);
    assert_eq!(check.failures, vec![format!("changed cell {SATURATED}: pixels unchanged")]);
}

#[test]
fn planted_no_op_paint_turns_the_check_red() {
    // The delta is applied, but the repaint is a copy of the start frame.
    let (_, _, before) = start();
    let check = run(&[(5, 1.0)], Some(before));
    assert!(!check.is_green());
    assert_eq!(check.failures, vec!["changed cell 5: pixels unchanged".to_string()]);
}

#[test]
fn stray_write_to_an_unchanged_cell_turns_the_check_red() {
    let (mut live, mut cache, before) = start();
    let outcome = live.apply_batch(&mut cache, ACTIVE, 2, &[(5, 1.0)]).expect("seq 2 applies");
    let mut after =
        paint_lens_column(live.values(ACTIVE).expect("registered"), COLS).expect("paints");
    // Cell 0 is unchanged; one of its pixels is overwritten.
    after.set_pixel(0, 0, LENS_HIGH);
    let check = check_active_delta(&before, &after, COLS, &[5], outcome.renders);
    assert_eq!(check.failures, vec!["unchanged cell 0: pixels changed".to_string()]);
}

#[test]
fn render_counts_other_than_one_lens_are_red() {
    let (mut live, mut cache, before) = start();
    live.apply_batch(&mut cache, ACTIVE, 2, &[(5, 1.0)]).expect("seq 2 applies");
    let after = paint_lens_column(live.values(ACTIVE).expect("registered"), COLS).expect("paints");
    let check = check_active_delta(&before, &after, COLS, &[5], renders_of(1, 1, 0));
    assert_eq!(
        check.failures,
        vec!["renders Renders { base: 1, lens: 1, overlay: 0 }, \
             want Renders { base: 0, lens: 1, overlay: 0 }"
            .to_string()]
    );
}

#[test]
fn paint_refuses_a_ragged_or_empty_column() {
    assert!(paint_lens_column(&[0.0; 5], 4).is_err());
    assert!(paint_lens_column(&[0.0; 4], 0).is_err());
    assert!(paint_lens_column(&[], 4).is_err());
}

#[test]
fn lens_colour_clamps_to_the_ramp_ends() {
    assert_eq!(lens_colour(0.0), LENS_BACKGROUND);
    assert_eq!(lens_colour(1.0), LENS_HIGH);
    assert_eq!(lens_colour(7.0), LENS_HIGH);
    assert_eq!(lens_colour(-3.0), LENS_BACKGROUND);
}
