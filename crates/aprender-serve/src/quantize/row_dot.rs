//! Dot products of several rows with one vector, for weights that have no fused kernel.

/// Rows [`add_row_dots`] sums side by side.
pub(crate) const ROW_GROUP: usize = 8;

/// `sums[r] += dot(rows[r], x)` for the first `x.len()` columns, at most `COLS`.
///
/// Every row is summed one element after the other from the first column to the last, so each
/// result has the bits of a loop over that row alone. Such a sum waits for its own last addition;
/// the other rows fill that wait. The columns are turned into rows of a small square first, so
/// that one vector register holds the same column of all eight rows
/// (IQMV-EQ-001 in `contracts/iq-matvec-row-groups-v1.yaml`).
///
/// # Panics
/// If `x` is longer than `COLS`.
pub(crate) fn add_row_dots<const COLS: usize>(
    rows: &[[f32; COLS]; ROW_GROUP],
    x: &[f32],
    sums: &mut [f32; ROW_GROUP],
) {
    let (squares, tail) = x.as_chunks::<ROW_GROUP>();
    for (s, x) in squares.iter().enumerate() {
        let mut columns = [[0.0f32; ROW_GROUP]; ROW_GROUP];
        for (r, row) in rows.iter().enumerate() {
            let row = &row[s * ROW_GROUP..(s + 1) * ROW_GROUP];
            for (column, &w) in columns.iter_mut().zip(row) {
                column[r] = w;
            }
        }
        for (column, &x) in columns.iter().zip(x) {
            for (sum, w) in sums.iter_mut().zip(column) {
                *sum += w * x;
            }
        }
    }
    for (j, &x) in tail.iter().enumerate() {
        let column = squares.len() * ROW_GROUP + j;
        for (sum, row) in sums.iter_mut().zip(rows) {
            *sum += row[column] * x;
        }
    }
}
