//! learned-position-embedding-v1: a position past the table is an error, not a silent skip.

use super::add_learned_positions;

/// Three positions, two features.
const TABLE: [f32; 6] = [0.0, 1.0, 10.0, 11.0, 20.0, 21.0];

#[test]
fn falsify_pos_004_rows_are_added_from_the_given_position() {
    let mut hidden = [0.5, 0.25, 0.5, 0.25];
    add_learned_positions(&mut hidden, &TABLE, 2, 1).expect("both rows are in the table");
    assert_eq!(hidden, [10.5, 11.25, 20.5, 21.25]);
}

#[test]
fn falsify_pos_005_a_position_past_the_table_is_an_error() {
    // One row past the end, two rows of which the last is past it, and a product that overflows
    for (rows, position) in [(1, 3), (2, 2), (1, usize::MAX)] {
        let mut hidden = vec![0.5; rows * 2];
        let result = add_learned_positions(&mut hidden, &TABLE, 2, position);
        assert!(result.is_err(), "{rows} rows from {position}");
        assert!(hidden.iter().all(|&h| h == 0.5), "nothing is changed");
    }
}
