//! Tests for `DataTable` sorting: rows are reordered, selection follows its row,
//! numeric order is total with missing values last, and clearing restores order.

use super::*;
use presentar_core::{BoxStyle, DrawCommand, RecordingCanvas};
use proptest::prelude::*;
use std::cmp::Ordering;

/// Row with an id and a keyed value (column `k`).
fn keyed(id: &str, value: impl Into<CellValue>) -> TableRow {
    TableRow::new().cell("id", id).cell("k", value)
}

/// Row with an id and no value in column `k`.
fn unkeyed(id: &str) -> TableRow {
    TableRow::new().cell("id", id)
}

/// Table with an id column and a sortable value column `k`.
fn table_with(rows: Vec<TableRow>) -> DataTable {
    DataTable::new()
        .column(TableColumn::new("id", "ID").sortable())
        .column(TableColumn::new("k", "K").sortable())
        .rows(rows)
}

/// Row ids in current row order.
fn ids(table: &DataTable) -> Vec<String> {
    table
        .get_rows()
        .iter()
        .map(|r| r.get("id").map(CellValue::display).unwrap_or_default())
        .collect()
}

#[test]
fn sort_text_ascending_reorders_rows() {
    let mut t = table_with(vec![
        keyed("b", "pear"),
        keyed("a", "apple"),
        keyed("c", "cherry"),
    ]);
    t.set_sort("k", SortDirection::Ascending);
    assert_eq!(ids(&t), vec!["a", "c", "b"]);
}

#[test]
fn sort_text_descending_reorders_rows() {
    let mut t = table_with(vec![
        keyed("b", "pear"),
        keyed("a", "apple"),
        keyed("c", "cherry"),
    ]);
    t.set_sort("k", SortDirection::Descending);
    assert_eq!(ids(&t), vec!["b", "c", "a"]);
}

#[test]
fn sort_numbers_numerically_not_lexically() {
    let mut t = table_with(vec![keyed("a", 10), keyed("b", 9), keyed("c", 100)]);
    t.set_sort("k", SortDirection::Ascending);
    assert_eq!(ids(&t), vec!["b", "a", "c"]);
}

#[test]
fn sort_numbers_descending() {
    let mut t = table_with(vec![keyed("a", 10), keyed("b", 9), keyed("c", 100)]);
    t.set_sort("k", SortDirection::Descending);
    assert_eq!(ids(&t), vec!["c", "a", "b"]);
}

#[test]
fn nan_and_missing_are_last_ascending() {
    let mut t = table_with(vec![
        keyed("a", f64::NAN),
        keyed("b", CellValue::Empty),
        keyed("c", 2.0),
        unkeyed("d"),
        keyed("e", -1.0),
    ]);
    t.set_sort("k", SortDirection::Ascending);
    assert_eq!(ids(&t), vec!["e", "c", "a", "b", "d"]);
}

#[test]
fn nan_and_missing_are_last_descending() {
    let mut t = table_with(vec![
        keyed("a", f64::NAN),
        keyed("b", CellValue::Empty),
        keyed("c", 2.0),
        unkeyed("d"),
        keyed("e", -1.0),
    ]);
    t.set_sort("k", SortDirection::Descending);
    assert_eq!(ids(&t), vec!["c", "e", "a", "b", "d"]);
}

#[test]
fn ties_keep_original_order_ascending() {
    let mut t = table_with(vec![
        keyed("a", 1),
        keyed("b", 0),
        keyed("c", 1),
        keyed("d", 0),
    ]);
    t.set_sort("k", SortDirection::Ascending);
    assert_eq!(ids(&t), vec!["b", "d", "a", "c"]);
}

#[test]
fn ties_keep_original_order_descending() {
    let mut t = table_with(vec![
        keyed("a", 1),
        keyed("b", 0),
        keyed("c", 1),
        keyed("d", 0),
    ]);
    t.set_sort("k", SortDirection::Descending);
    assert_eq!(ids(&t), vec!["a", "c", "b", "d"]);
}

#[test]
fn signed_zero_is_a_tie() {
    let mut t = table_with(vec![keyed("a", 0.0), keyed("b", -0.0), keyed("c", -1.0)]);
    t.set_sort("k", SortDirection::Ascending);
    assert_eq!(ids(&t), vec!["c", "a", "b"]);
}

#[test]
fn mixed_kinds_order_bool_then_number_then_text() {
    let mut t = table_with(vec![
        keyed("t", "x"),
        keyed("n", 1),
        keyed("f", false),
        keyed("tr", true),
        keyed("n0", 0),
        keyed("t2", "a"),
    ]);
    t.set_sort("k", SortDirection::Ascending);
    assert_eq!(ids(&t), vec!["f", "tr", "n0", "n", "t2", "t"]);
    t.set_sort("k", SortDirection::Descending);
    assert_eq!(ids(&t), vec!["t", "t2", "n", "n0", "tr", "f"]);
}

#[test]
fn unknown_sort_column_keeps_original_order() {
    let mut t = table_with(vec![keyed("b", 2), keyed("a", 1)]);
    t.set_sort("nope", SortDirection::Ascending);
    assert_eq!(ids(&t), vec!["b", "a"]);
}

#[test]
fn clear_sort_restores_original_order() {
    let mut t = table_with(vec![keyed("b", 2), keyed("a", 3), keyed("c", 1)]);
    t.set_sort("k", SortDirection::Descending);
    assert_eq!(ids(&t), vec!["a", "b", "c"]);
    t.clear_sort();
    assert_eq!(ids(&t), vec!["b", "a", "c"]);
    assert!(t.get_sort_column().is_none());
}

#[test]
fn selection_follows_the_selected_row() {
    let mut t = table_with(vec![keyed("a", 3), keyed("b", 1), keyed("c", 2)]);
    t.select_row(Some(0));
    t.set_sort("k", SortDirection::Ascending);
    let selected = t.get_selected_row().expect("selection kept");
    assert_eq!(selected, 2);
    assert_eq!(ids(&t)[selected], "a");
}

#[test]
fn selection_follows_the_row_back_when_sort_cleared() {
    let mut t = table_with(vec![keyed("a", 3), keyed("b", 1), keyed("c", 2)]);
    t.select_row(Some(0));
    t.set_sort("k", SortDirection::Ascending);
    t.clear_sort();
    assert_eq!(t.get_selected_row(), Some(0));
    assert_eq!(ids(&t)[0], "a");
}

#[test]
fn no_selection_stays_none_after_sort() {
    let mut t = table_with(vec![keyed("a", 3), keyed("b", 1)]);
    t.set_sort("k", SortDirection::Ascending);
    assert!(t.get_selected_row().is_none());
}

#[test]
fn rows_added_after_sort_are_placed_in_sorted_order() {
    let mut t = table_with(vec![keyed("a", 2), keyed("b", 1)]);
    t.set_sort("k", SortDirection::Ascending);
    let t = t.row(keyed("c", 0));
    assert_eq!(ids(&t), vec!["c", "b", "a"]);
}

#[test]
fn rows_extended_after_sort_are_sorted() {
    let mut t = table_with(vec![keyed("a", 2)]);
    t.set_sort("k", SortDirection::Ascending);
    let t = t.rows(vec![keyed("b", 5), keyed("c", 1)]);
    assert_eq!(ids(&t), vec!["c", "a", "b"]);
}

#[test]
fn rows_after_clear_follow_the_sort_still_set() {
    let mut t = table_with(vec![keyed("a", 2), keyed("b", 1)]);
    t.set_sort("k", SortDirection::Ascending);
    t.clear();
    let t = t.rows(vec![keyed("x", 9), keyed("y", 4)]);
    assert_eq!(ids(&t), vec!["y", "x"]);
}

#[test]
fn paint_draws_rows_in_sorted_order() {
    let mut t = table_with(vec![keyed("a", 3), keyed("b", 1), keyed("c", 2)]);
    t.set_sort("k", SortDirection::Ascending);
    t.bounds = Rect::new(0.0, 0.0, 300.0, 300.0);
    let mut canvas = RecordingCanvas::new();
    t.paint(&mut canvas);
    let texts: Vec<String> = canvas
        .commands()
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Text { content, .. } => Some(content.clone()),
            _ => None,
        })
        .collect();
    // Two header texts ("ID", "K") come first, then the body.
    let body: Vec<&str> = texts.iter().skip(2).map(String::as_str).collect();
    assert_eq!(body, vec!["b", "1", "c", "2", "a", "3"]);
}

#[test]
fn paint_highlights_the_selected_row_at_its_sorted_position() {
    let mut t = table_with(vec![keyed("a", 3), keyed("b", 1), keyed("c", 2)]).selectable(true);
    t.select_row(Some(0));
    t.set_sort("k", SortDirection::Ascending);
    t.bounds = Rect::new(0.0, 0.0, 300.0, 300.0);
    let mut canvas = RecordingCanvas::new();
    t.paint(&mut canvas);
    let highlighted: Vec<f32> = canvas
        .commands()
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Rect { bounds, style, .. } if *style == BoxStyle::fill(t.selected_bg) => {
                Some(bounds.y)
            }
            _ => None,
        })
        .collect();
    assert_eq!(highlighted, vec![t.row_y(2)]);
}

#[test]
fn sort_on_empty_table_is_a_no_op() {
    let mut t = table_with(vec![]);
    t.set_sort("k", SortDirection::Ascending);
    assert!(t.get_rows().is_empty());
}

#[test]
fn deserialized_table_without_sequence_still_sorts() {
    let t = table_with(vec![keyed("a", 2), keyed("b", 1)]);
    let mut value = serde_json::to_value(&t).expect("serialize");
    value.as_object_mut().expect("object").remove("row_seq");
    let mut back: DataTable = serde_json::from_value(value).expect("deserialize");
    back.set_sort("k", SortDirection::Ascending);
    assert_eq!(ids(&back), vec!["b", "a"]);
    back.clear_sort();
    assert_eq!(ids(&back), vec!["a", "b"]);
}

#[test]
fn round_trip_keeps_original_order_for_clear_sort() {
    let mut t = table_with(vec![keyed("a", 2), keyed("b", 1)]);
    t.set_sort("k", SortDirection::Ascending);
    let json = serde_json::to_string(&t).expect("serialize");
    let mut back: DataTable = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(ids(&back), vec!["b", "a"]);
    back.clear_sort();
    assert_eq!(ids(&back), vec!["a", "b"]);
}

#[test]
fn row_inserts_at_sorted_position_with_sort_set() {
    let mut t = table_with(vec![keyed("a", 3), keyed("b", 1)]);
    t.set_sort("k", SortDirection::Ascending);
    let t = t.row(keyed("c", 2)).row(keyed("d", 0)).row(keyed("e", 9));
    assert_eq!(ids(&t), vec!["d", "b", "c", "a", "e"]);
}

#[test]
fn row_ties_go_after_equal_rows_in_sorted_order() {
    let mut t = table_with(vec![keyed("a", 1), keyed("x", 0)]);
    t.set_sort("k", SortDirection::Ascending);
    let t = t.row(keyed("c", 1)).row(keyed("d", 1));
    assert_eq!(ids(&t), vec!["x", "a", "c", "d"]);
}

#[test]
fn row_missing_value_goes_last_with_sort_set() {
    let mut t = table_with(vec![keyed("a", 1), keyed("b", 2)]);
    t.set_sort("k", SortDirection::Descending);
    let t = t.row(unkeyed("m")).row(keyed("c", 3));
    assert_eq!(ids(&t), vec!["c", "b", "a", "m"]);
}

#[test]
fn row_keeps_selection_on_its_row_when_inserted_before_it() {
    let mut t = table_with(vec![keyed("a", 3), keyed("b", 1)]);
    t.set_sort("k", SortDirection::Ascending);
    // Sorted order is b (1), a (3): index 0 is b.
    t.select_row(Some(0));
    let t = t.row(keyed("z", 0));
    let selected = t.get_selected_row().expect("selection kept");
    assert_eq!(ids(&t)[selected], "b");
}

#[test]
fn row_loop_with_sort_set_stays_sorted() {
    let mut t = table_with(vec![]);
    t.set_sort("k", SortDirection::Ascending);
    for i in 0..5000_i32 {
        t = t.row(keyed(&i.to_string(), (i * 7919) % 5000));
    }
    let keys: Vec<f64> = t
        .get_rows()
        .iter()
        .map(|r| match r.get("k") {
            Some(CellValue::Number(n)) => *n,
            _ => f64::NAN,
        })
        .collect();
    assert_eq!(keys.len(), 5000);
    assert!(keys.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn deserialized_table_with_sort_set_is_drawn_sorted() {
    let t = table_with(vec![keyed("a", 2), keyed("b", 1)]);
    let mut value = serde_json::to_value(&t).expect("serialize");
    let obj = value.as_object_mut().expect("object");
    obj.insert("sort_column".into(), serde_json::json!("k"));
    obj.insert("sort_direction".into(), serde_json::json!("Ascending"));
    let mut back: DataTable = serde_json::from_value(value).expect("deserialize");
    assert_eq!(ids(&back), vec!["b", "a"]);
    back.bounds = Rect::new(0.0, 0.0, 300.0, 300.0);
    let mut canvas = RecordingCanvas::new();
    back.paint(&mut canvas);
    let texts: Vec<String> = canvas
        .commands()
        .iter()
        .filter_map(|c| match c {
            DrawCommand::Text { content, .. } => Some(content.clone()),
            _ => None,
        })
        .collect();
    let body: Vec<&str> = texts.iter().skip(2).map(String::as_str).collect();
    assert_eq!(body, vec!["b", "1", "a", "2"]);
}

#[test]
fn compare_keys_orders_a_missing_value_after_a_present_one() {
    use std::cmp::Ordering;
    assert_eq!(
        compare_keys(None, None, SortDirection::Ascending),
        Ordering::Equal
    );
    assert_eq!(
        compare_keys(None, Some(SortKey::Number(1.0)), SortDirection::Ascending),
        Ordering::Greater
    );
    assert_eq!(
        compare_keys(Some(SortKey::Number(1.0)), None, SortDirection::Ascending),
        Ordering::Less
    );
}

#[test]
fn get_columns_returns_the_declared_columns() {
    assert_eq!(table_with(vec![]).get_columns().len(), 2);
}

/// Random cell for the sort column: numbers (including both zeros and NaN),
/// text, bool, empty, or no cell at all.
fn sort_cell() -> impl Strategy<Value = Option<CellValue>> {
    prop_oneof![
        Just(None),
        Just(Some(CellValue::Empty)),
        prop_oneof![
            Just(-0.0f64),
            Just(0.0),
            Just(-2.0),
            Just(1.5),
            Just(3.0),
            Just(f64::NAN),
            Just(f64::INFINITY),
        ]
        .prop_map(|n| Some(CellValue::Number(n))),
        prop_oneof![Just("a"), Just("B"), Just(""), Just("10"), Just("9")]
            .prop_map(|s| Some(CellValue::Text(s.to_string()))),
        any::<bool>().prop_map(|b| Some(CellValue::Bool(b))),
    ]
}

/// Reference rule, written independently of `compare_keys`: a missing value
/// (no cell, empty, or NaN) sorts last in both directions; present values sort
/// bool < number < text; numbers compare numerically (-0.0 ties with 0.0); text
/// compares bytewise; descending reverses only present-vs-present order.
fn reference_cmp(a: &Option<CellValue>, b: &Option<CellValue>, descending: bool) -> Ordering {
    fn present(c: &Option<CellValue>) -> Option<&CellValue> {
        match c {
            None | Some(CellValue::Empty) => None,
            Some(CellValue::Number(n)) if n.is_nan() => None,
            Some(v) => Some(v),
        }
    }
    fn rank(v: &CellValue) -> u8 {
        match v {
            CellValue::Bool(_) => 0,
            CellValue::Number(_) => 1,
            _ => 2,
        }
    }
    match (present(a), present(b)) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(x), Some(y)) => {
            let ord = match (x, y) {
                (CellValue::Bool(p), CellValue::Bool(q)) => p.cmp(q),
                // NaN is filtered out above, so partial_cmp always answers.
                (CellValue::Number(p), CellValue::Number(q)) => {
                    p.partial_cmp(q).unwrap_or(Ordering::Equal)
                }
                (CellValue::Text(p), CellValue::Text(q)) => p.cmp(q),
                _ => rank(x).cmp(&rank(y)),
            };
            if descending {
                ord.reverse()
            } else {
                ord
            }
        }
    }
}

proptest! {
    #[test]
    fn sort_reorders_rows_like_a_stable_reference_sort(
        cells in prop::collection::vec(sort_cell(), 0..40),
        descending in any::<bool>(),
    ) {
        let rows: Vec<TableRow> = cells
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let row = TableRow::new().cell("id", format!("r{i}"));
                match cell {
                    Some(value) => row.cell("k", value.clone()),
                    None => row,
                }
            })
            .collect();
        let mut table = table_with(rows);
        let direction = if descending {
            SortDirection::Descending
        } else {
            SortDirection::Ascending
        };
        table.set_sort("k", direction);

        let mut reference: Vec<usize> = (0..cells.len()).collect();
        reference.sort_by(|&a, &b| reference_cmp(&cells[a], &cells[b], descending));
        let expected: Vec<String> = reference.iter().map(|i| format!("r{i}")).collect();
        prop_assert_eq!(ids(&table), expected);
    }
}
