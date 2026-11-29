//! A point layer drops any row whose x or y is missing, and keeps the other rows in order.

use super::{Aes, DataFrame, GGPlot, Geom};

fn point_layout(data: DataFrame) -> super::build::BuiltLayout {
    GGPlot::new()
        .data(data)
        .aes(Aes::new().x("x").y("y"))
        .geom(Geom::point())
        .build()
        .expect("builds")
        .layout()
        .expect("lays out")
}

#[test]
fn a_point_with_a_missing_y_is_dropped_and_the_rest_keep_their_order() {
    // y has two values for three rows, so the third row's y is missing.
    let mut data = DataFrame::from_xy(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]);
    data.add_column_f32("y", &[10.0, 30.0]);
    let layout = point_layout(data);
    assert_eq!(layout.layers[0].x, vec![1.0, 2.0]);
    assert_eq!(layout.layers[0].y, vec![10.0, 30.0]);
}

#[test]
fn a_point_with_a_nan_y_is_dropped_and_the_rest_keep_their_order() {
    let layout = point_layout(DataFrame::from_xy(&[1.0, 2.0, 3.0], &[10.0, f32::NAN, 30.0]));
    assert_eq!(layout.layers[0].x, vec![1.0, 3.0]);
    assert_eq!(layout.layers[0].y, vec![10.0, 30.0]);
}
