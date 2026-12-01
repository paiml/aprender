//! Tests for the map lab cell painter (#7763). Each test names the mutation that turns it red.

use super::*;
use crate::draw::{BoxStyle, DrawCommand};
use crate::{Color, CornerRadius, Rect};

/// The fill colour of a painted cell. Every command this module emits is a filled rect.
fn fill_of(cmd: &DrawCommand) -> Color {
    match cmd {
        DrawCommand::Rect {
            style: BoxStyle {
                fill: Some(colour), ..
            },
            ..
        } => *colour,
        other => panic!("expected a filled rect, got {other:?}"),
    }
}

fn bounds_of(cmd: &DrawCommand) -> Rect {
    match cmd {
        DrawCommand::Rect { bounds, .. } => *bounds,
        other => panic!("expected a rect, got {other:?}"),
    }
}

fn radius_of(cmd: &DrawCommand) -> CornerRadius {
    match cmd {
        DrawCommand::Rect { radius, .. } => *radius,
        other => panic!("expected a rect, got {other:?}"),
    }
}

fn cells_of(n: usize) -> Vec<Rect> {
    grid_cells(n, 2, 10.0).expect("valid grid")
}

#[test]
fn grid_lays_cells_row_major_with_square_sides() {
    let cells = grid_cells(5, 2, 10.0).expect("valid grid");
    let want = [
        Rect::new(0.0, 0.0, 10.0, 10.0),
        Rect::new(10.0, 0.0, 10.0, 10.0),
        Rect::new(0.0, 10.0, 10.0, 10.0),
        Rect::new(10.0, 10.0, 10.0, 10.0),
        Rect::new(0.0, 20.0, 10.0, 10.0),
    ];
    assert_eq!(cells, want);
}

#[test]
fn grid_of_zero_cells_is_empty() {
    assert!(grid_cells(0, 4, 8.0).expect("valid grid").is_empty());
}

#[test]
fn grid_refuses_zero_columns_and_bad_side() {
    assert_eq!(grid_cells(3, 0, 8.0), Err(MapError::NonPositive("columns")));
    assert_eq!(
        grid_cells(3, 2, 0.0),
        Err(MapError::NonPositive("cell side"))
    );
    assert_eq!(
        grid_cells(3, 2, -1.0),
        Err(MapError::NonPositive("cell side"))
    );
    assert_eq!(
        grid_cells(3, 2, f32::NAN),
        Err(MapError::NonFinite("cell side"))
    );
}

#[test]
fn paint_emits_one_filled_square_rect_per_cell_at_its_bounds() {
    let cells = cells_of(3);
    let cmds = paint_cells(&cells, &[0.0, 0.5, 1.0], 0.0, 1.0).expect("valid paint");
    assert_eq!(cmds.len(), 3);
    for (cmd, cell) in cmds.iter().zip(&cells) {
        assert_eq!(bounds_of(cmd), *cell);
        assert_eq!(radius_of(cmd), CornerRadius::ZERO);
    }
}

#[test]
fn paint_of_no_cells_is_empty() {
    assert!(paint_cells(&[], &[], 0.0, 1.0)
        .expect("valid paint")
        .is_empty());
}

#[test]
fn ramp_endpoints_map_to_low_and_high_colours() {
    let cells = cells_of(2);
    let cmds = paint_cells(&cells, &[0.0, 1.0], 0.0, 1.0).expect("valid paint");
    let low = fill_of(&cmds[0]);
    let high = fill_of(&cmds[1]);
    assert_ne!(low, high, "the ramp must move with the value");
    // Low end is blue-ish, high end is yellow-ish: red rises and blue falls along the ramp.
    assert!(low.r < high.r);
    assert!(low.b > high.b);
}

#[test]
fn ramp_midpoint_lies_between_its_endpoints() {
    let cells = cells_of(3);
    let cmds = paint_cells(&cells, &[0.0, 0.5, 1.0], 0.0, 1.0).expect("valid paint");
    let low = fill_of(&cmds[0]);
    let mid = fill_of(&cmds[1]);
    let high = fill_of(&cmds[2]);
    assert!(low.r < mid.r && mid.r < high.r);
    assert!(high.b < mid.b && mid.b < low.b);
}

#[test]
fn values_outside_the_domain_clamp_to_the_endpoints() {
    let cells = cells_of(2);
    let clamped = paint_cells(&cells, &[-5.0, 9.0], 0.0, 1.0).expect("valid paint");
    let ends = paint_cells(&cells, &[0.0, 1.0], 0.0, 1.0).expect("valid paint");
    assert_eq!(fill_of(&clamped[0]), fill_of(&ends[0]));
    assert_eq!(fill_of(&clamped[1]), fill_of(&ends[1]));
}

#[test]
fn nan_and_infinite_values_paint_the_same_no_data_colour() {
    let cells = cells_of(3);
    let cmds = paint_cells(
        &cells,
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        0.0,
        1.0,
    )
    .expect("valid paint");
    let first = fill_of(&cmds[0]);
    assert_eq!(first, fill_of(&cmds[1]));
    assert_eq!(first, fill_of(&cmds[2]));
    // The no-data colour is neither endpoint of the ramp.
    let ends = paint_cells(&cells[..2], &[0.0, 1.0], 0.0, 1.0).expect("valid paint");
    assert_ne!(first, fill_of(&ends[0]));
    assert_ne!(first, fill_of(&ends[1]));
}

#[test]
fn unchanged_value_gives_an_identical_command_and_changed_value_does_not() {
    let cells = cells_of(2);
    let before = paint_cells(&cells, &[0.2, 0.7], 0.0, 1.0).expect("valid paint");
    let after = paint_cells(&cells, &[0.2, 0.9], 0.0, 1.0).expect("valid paint");
    assert_eq!(
        before[0], after[0],
        "unchanged cell must repaint identically"
    );
    assert_ne!(before[1], after[1], "changed cell must repaint differently");
}

#[test]
fn a_huge_domain_stays_finite() {
    // The span max - min overflows f32; the ramp must still produce finite colours.
    let cells = cells_of(2);
    let cmds = paint_cells(&cells, &[0.0, 3.0e38], -3.0e38, 3.0e38).expect("valid paint");
    for cmd in &cmds {
        let c = fill_of(cmd);
        assert!(c.r.is_finite() && c.g.is_finite() && c.b.is_finite());
    }
    assert_ne!(fill_of(&cmds[0]), fill_of(&cmds[1]));
}

#[test]
fn length_mismatch_is_refused() {
    let cells = cells_of(2);
    assert_eq!(
        paint_cells(&cells, &[0.0], 0.0, 1.0),
        Err(MapError::LengthMismatch)
    );
}

#[test]
fn empty_or_inverted_ramp_is_refused() {
    let cells = cells_of(1);
    assert_eq!(
        paint_cells(&cells, &[0.5], 1.0, 1.0),
        Err(MapError::OutOfRange("ramp"))
    );
    assert_eq!(
        paint_cells(&cells, &[0.5], 2.0, 1.0),
        Err(MapError::OutOfRange("ramp"))
    );
}

#[test]
fn non_finite_ramp_bounds_are_refused() {
    let cells = cells_of(1);
    assert_eq!(
        paint_cells(&cells, &[0.5], f32::NAN, 1.0),
        Err(MapError::NonFinite("ramp minimum"))
    );
    assert_eq!(
        paint_cells(&cells, &[0.5], 0.0, f32::INFINITY),
        Err(MapError::NonFinite("ramp maximum"))
    );
}
