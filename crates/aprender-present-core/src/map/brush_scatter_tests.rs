//! Tests for the scatter and legend brush helpers (PMAT-7770). Each test names the mutation that
//! turns it red.

use std::collections::BTreeSet;

use super::*;
use crate::map::HISTOGRAM_BINS;

fn ids(values: &[EntityId]) -> BTreeSet<EntityId> {
    values.iter().copied().collect()
}

#[test]
fn scatter_point_puts_x_right_and_value_up() {
    // Mutation: y is not flipped -> the (0.5, 0.25) row reads 25, not 150.
    // Mutation: x is scaled by height -> the first assertion reads 200, not 50.
    assert_eq!(scatter_point(0.5, 0.25, (100.0, 200.0)), Ok((50.0, 150.0)));
    assert_eq!(scatter_point(0.0, 0.0, (100.0, 200.0)), Ok((0.0, 200.0)));
    assert_eq!(scatter_point(1.0, 1.0, (100.0, 200.0)), Ok((100.0, 0.0)));
}

#[test]
fn scatter_point_refuses_bad_values_and_sizes() {
    // Mutation: the finite check is dropped -> NaN comes back as a point.
    assert_eq!(
        scatter_point(f32::NAN, 0.0, (10.0, 10.0)),
        Err(MapError::NonFinite("value"))
    );
    assert_eq!(
        scatter_point(0.5, 0.5, (0.0, 10.0)),
        Err(MapError::NonPositive("width"))
    );
}

#[test]
fn rect_cells_selects_the_points_inside_the_box() {
    // Cells on a 100 x 100 scatter: 0 at (0,100), 1 at (50,50), 2 at (100,100), 3 at (50,100).
    // Mutation: the corners are not ordered -> the reversed box selects nothing.
    // Mutation: the edges are exclusive -> the full-box case loses cells 0 and 2 on the edges.
    let xs = [0.0, 0.5, 1.0, 0.5];
    let ys = [0.0, 0.5, 0.0, 0.0];
    let size = (100.0, 100.0);
    assert_eq!(
        rect_cells(&xs, &ys, size, (40.0, 40.0), (60.0, 60.0)),
        Ok(ids(&[1]))
    );
    assert_eq!(
        rect_cells(&xs, &ys, size, (60.0, 60.0), (40.0, 40.0)),
        Ok(ids(&[1]))
    );
    assert_eq!(
        rect_cells(&xs, &ys, size, (0.0, 0.0), (100.0, 100.0)),
        Ok(ids(&[0, 1, 2, 3]))
    );
}

#[test]
fn rect_cells_refuses_mismatched_columns_and_bad_corners() {
    // Mutation: the length check is dropped -> the zip silently truncates.
    // Mutation: the corner check is dropped -> NaN corners select nothing and succeed.
    assert_eq!(
        rect_cells(&[0.5], &[0.5, 0.5], (10.0, 10.0), (0.0, 0.0), (1.0, 1.0)),
        Err(MapError::LengthMismatch)
    );
    assert_eq!(
        rect_cells(&[0.5], &[0.5], (10.0, 10.0), (f64::NAN, 0.0), (1.0, 1.0)),
        Err(MapError::NonFinite("brush start"))
    );
}

#[test]
fn legend_range_maps_pixels_onto_the_domain() {
    // Mutation: the pixel is not divided by the width -> 64 maps to 64, not 0.25.
    // Mutation: the ends are swapped on reversed arguments -> lo exceeds hi.
    assert_eq!(legend_range(256.0, 64.0, 128.0), Ok((0.25, 0.5)));
    assert_eq!(legend_range(256.0, 128.0, 64.0), Ok((0.25, 0.5)));
    // Mutation: no clamp -> positions past the legend escape the domain.
    assert_eq!(legend_range(256.0, -50.0, 512.0), Ok((0.0, 1.0)));
    assert_eq!(
        legend_range(0.0, 0.0, 1.0),
        Err(MapError::NonPositive("legend width"))
    );
}

#[test]
fn range_cells_includes_both_bounds_and_never_nan() {
    // Mutation: the upper bound is exclusive -> the 0.5 cell is lost.
    // Mutation: NaN is selected -> cell 4 joins the set.
    let values = [0.1, 0.25, 0.5, 0.7, f32::NAN];
    assert_eq!(range_cells(&values, 0.25, 0.5), Ok(ids(&[1, 2])));
    assert_eq!(
        range_cells(&values, 0.5, 0.25),
        Err(MapError::InvertedBounds)
    );
}

#[test]
fn scatter_commands_has_one_mark_per_cell() {
    // Mutation: one mark per lit cell only -> the count drops below xs.len() for the empty set.
    // Mutation: the length check is dropped -> the short ys column is accepted.
    let xs = [0.0, 0.5, 1.0];
    let ys = [0.0, 0.5, 1.0];
    assert_eq!(
        scatter_commands(&xs, &ys, (10.0, 10.0), &ids(&[1])).map(|c| c.len()),
        Ok(3)
    );
    assert_eq!(
        scatter_commands(&xs, &ys, (10.0, 10.0), &BTreeSet::new()).map(|c| c.len()),
        Ok(3)
    );
    assert_eq!(
        scatter_commands(&xs, &[0.0], (10.0, 10.0), &BTreeSet::new()),
        Err(MapError::LengthMismatch)
    );
}

#[test]
fn legend_commands_has_one_bar_per_bin() {
    // Mutation: bars are built per value, not per bin -> the count is not HISTOGRAM_BINS.
    // Mutation: the size check is dropped -> a zero height is accepted.
    let values = [0.0, 0.5, 0.5, 1.0];
    assert_eq!(
        legend_commands(&values, (256.0, 32.0)).map(|c| c.len()),
        Ok(HISTOGRAM_BINS)
    );
    assert_eq!(
        legend_commands(&values, (256.0, 0.0)),
        Err(MapError::NonPositive("legend height"))
    );
}
