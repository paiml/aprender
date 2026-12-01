//! Tests for the overlay set: toggling isolates one overlay's draw entries, and every refused
//! mutation leaves the set unchanged.

use super::*;

fn sample() -> OverlaySet {
    let mut set = OverlaySet::new();
    set.add("a", Geometry::Points(vec![(1.0, 2.0), (3.0, 4.0)]))
        .expect("a");
    set.add("b", Geometry::Points(vec![(5.0, 6.0)])).expect("b");
    set.add("l", Geometry::Line(vec![(0.0, 0.0), (1.0, 1.0)]))
        .expect("l");
    set
}

fn point(overlay: &str, x: f64, y: f64) -> Draw {
    Draw::Point {
        overlay: overlay.to_string(),
        at: (x, y),
    }
}

fn line(overlay: &str, path: Vec<(f64, f64)>) -> Draw {
    Draw::Line {
        overlay: overlay.to_string(),
        path,
    }
}

#[test]
fn toggling_a_point_overlay_changes_only_its_entries() {
    let mut set = sample();
    let before = set.draw_list();
    assert_eq!(
        before,
        vec![
            point("a", 1.0, 2.0),
            point("a", 3.0, 4.0),
            point("b", 5.0, 6.0),
            line("l", vec![(0.0, 0.0), (1.0, 1.0)]),
        ]
    );
    assert_eq!(set.toggle("a"), Ok(false));
    assert_eq!(
        set.draw_list(),
        vec![
            point("b", 5.0, 6.0),
            line("l", vec![(0.0, 0.0), (1.0, 1.0)]),
        ]
    );
}

#[test]
fn toggling_a_line_overlay_changes_only_its_entries() {
    let mut set = sample();
    assert_eq!(set.toggle("l"), Ok(false));
    assert_eq!(
        set.draw_list(),
        vec![
            point("a", 1.0, 2.0),
            point("a", 3.0, 4.0),
            point("b", 5.0, 6.0),
        ]
    );
}

#[test]
fn toggling_back_restores_the_exact_original_list() {
    let mut set = sample();
    let before = set.draw_list();
    assert_eq!(set.toggle("a"), Ok(false));
    assert_eq!(set.toggle("a"), Ok(true));
    assert_eq!(set.is_visible("a"), Some(true));
    assert_eq!(set.draw_list(), before);
}

#[test]
fn new_overlays_start_visible_and_unknown_names_have_no_visibility() {
    let set = sample();
    assert_eq!(set.is_visible("a"), Some(true));
    assert_eq!(set.is_visible("l"), Some(true));
    assert_eq!(set.is_visible("missing"), None);
}

#[test]
fn an_empty_point_overlay_draws_nothing_and_keeps_its_name() {
    let mut set = OverlaySet::new();
    set.add("none", Geometry::Points(Vec::new()))
        .expect("empty");
    assert_eq!(set.is_visible("none"), Some(true));
    assert!(set.draw_list().is_empty());
}

#[test]
fn refused_add_of_a_duplicate_name_leaves_the_set_unchanged() {
    let mut set = sample();
    let before = set.clone();
    let err = set.add("a", Geometry::Points(vec![(9.0, 9.0)]));
    assert_eq!(err, Err(MapError::Malformed("overlay name (duplicate)")));
    assert_eq!(set, before);
}

#[test]
fn refused_add_of_an_empty_name_leaves_the_set_unchanged() {
    let mut set = sample();
    let before = set.clone();
    let err = set.add("", Geometry::Points(vec![(9.0, 9.0)]));
    assert_eq!(err, Err(MapError::Malformed("overlay name")));
    assert_eq!(set, before);
}

#[test]
fn refused_add_of_a_nan_coordinate_leaves_the_set_unchanged() {
    let mut set = sample();
    let before = set.clone();
    let err = set.add("n", Geometry::Points(vec![(0.0, 1.0), (f64::NAN, 0.0)]));
    assert_eq!(err, Err(MapError::NonFinite("overlay point")));
    assert_eq!(set, before);
}

#[test]
fn refused_add_of_a_short_line_leaves_the_set_unchanged() {
    let mut set = sample();
    let before = set.clone();
    let one = set.add("s", Geometry::Line(vec![(0.0, 0.0)]));
    assert_eq!(one, Err(MapError::OutOfRange("overlay line point count")));
    let none = set.add("s", Geometry::Line(Vec::new()));
    assert_eq!(none, Err(MapError::OutOfRange("overlay line point count")));
    assert_eq!(set, before);
}

#[test]
fn refused_toggle_of_an_unknown_name_leaves_the_set_unchanged() {
    let mut set = sample();
    let before = set.clone();
    assert_eq!(
        set.toggle("missing"),
        Err(MapError::Malformed("overlay name (unknown)"))
    );
    assert_eq!(set, before);
}
