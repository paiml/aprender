//! Tests for the hover tooltip. The literal model in the first test is written out by hand from
//! the grid and the column values, so it shares no code with `Tooltip::for_cell`.

use super::*;
use crate::map::camera::Camera2D;
use crate::map::hex::HexGrid;
use crate::map::pick::pick;

fn grid() -> HexGrid {
    HexGrid::new(4, 3, 1.0).expect("grid")
}

fn elevation() -> Vec<f64> {
    (0..12).map(|i| f64::from(i) * 0.5).collect()
}

fn population() -> Vec<f64> {
    (0..12).map(|i| f64::from(i) * 10.0).collect()
}

#[test]
fn tooltip_for_a_picked_cell_matches_the_literal_model() {
    let grid = grid();
    let cam = Camera2D::new((0.0, 0.0), 40.0, (800.0, 600.0)).expect("camera");
    let screen = cam.screen_at(grid.centre(5).expect("centre of cell 5"));
    let picked = pick(&grid, &cam, screen)
        .expect("pick")
        .expect("the centre of cell 5 is on the grid");
    assert_eq!(picked, 5);

    let elevation = elevation();
    let population = population();
    let columns = [
        Column {
            name: "elevation",
            values: &elevation,
        },
        Column {
            name: "pop",
            values: &population,
        },
    ];
    let tip = Tooltip::for_cell(&grid, picked, "Cell five", &columns).expect("tooltip");
    assert_eq!(
        tip,
        Tooltip {
            cell: 5,
            col: 1,
            row: 1,
            label: "Cell five".to_owned(),
            rows: vec![
                ("elevation".to_owned(), "2.5".to_owned()),
                ("pop".to_owned(), "50".to_owned()),
            ],
        }
    );
}

#[test]
fn tooltip_shows_no_data_for_nan_and_infinite_values() {
    let grid = grid();
    let mut values = vec![1.0; 12];
    values[0] = f64::NAN;
    values[1] = f64::INFINITY;
    values[2] = f64::NEG_INFINITY;
    let columns = [Column {
        name: "rain",
        values: &values,
    }];
    let texts: Vec<String> = (0..3)
        .map(|id| {
            Tooltip::for_cell(&grid, id, "c", &columns)
                .expect("tooltip")
                .rows[0]
                .1
                .clone()
        })
        .collect();
    assert_eq!(texts, ["no data", "no data", "no data"]);
    let finite = Tooltip::for_cell(&grid, 3, "c", &columns).expect("tooltip");
    assert_eq!(finite.rows, vec![("rain".to_owned(), "1".to_owned())]);
}

#[test]
fn tooltip_refuses_an_id_the_grid_does_not_have() {
    let grid = grid();
    let values = elevation();
    let columns = [Column {
        name: "elevation",
        values: &values,
    }];
    assert_eq!(
        Tooltip::for_cell(&grid, grid.cell_count(), "gone", &columns),
        Err(MapError::OutOfRange("cell"))
    );
    assert_eq!(
        Tooltip::for_cell(&grid, u32::MAX, "gone", &columns),
        Err(MapError::OutOfRange("cell"))
    );
}

#[test]
fn tooltip_refuses_a_column_shorter_than_the_cell_count() {
    let grid = grid();
    let short = vec![1.0; 11];
    let columns = [Column {
        name: "short",
        values: &short,
    }];
    assert_eq!(
        Tooltip::for_cell(&grid, 0, "c", &columns),
        Err(MapError::OutOfRange("column values"))
    );
}

#[test]
fn tooltip_with_zero_columns_has_empty_rows() {
    let grid = grid();
    let tip = Tooltip::for_cell(&grid, 7, "bare", &[]).expect("tooltip");
    assert!(tip.rows.is_empty());
    assert_eq!((tip.cell, tip.col, tip.row), (7, 3, 1));
    assert_eq!(tip.label, "bare");
}
