//! Hover tooltip for a picked hex cell (APR-MAP-001 MAP-6).
//!
//! A tooltip is a plain value: the cell id, its grid position, a label, and one
//! `(name, value text)` row per data column, in column order. Target-neutral plain Rust.

use super::{hex::HexGrid, MapError};

/// One data column: a name and one value per cell, indexed by cell id.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Column<'a> {
    pub name: &'a str,
    pub values: &'a [f64],
}

/// The content of a hover tooltip for one cell.
#[derive(Debug, Clone, PartialEq)]
pub struct Tooltip {
    pub cell: u32,
    pub col: u32,
    pub row: u32,
    pub label: String,
    pub rows: Vec<(String, String)>,
}

impl Tooltip {
    /// Builds the tooltip of `cell`. Refuses an id the grid does not have
    /// (`OutOfRange("cell")`) and a column whose values are shorter than the cell count
    /// (`OutOfRange("column values")`).
    pub fn for_cell(
        grid: &HexGrid,
        cell: u32,
        label: &str,
        columns: &[Column],
    ) -> Result<Tooltip, MapError> {
        let (col, row) = grid.coords_of(cell).ok_or(MapError::OutOfRange("cell"))?;
        let cells = grid.cell_count() as usize;
        if columns.iter().any(|c| c.values.len() < cells) {
            return Err(MapError::OutOfRange("column values"));
        }
        let rows = columns
            .iter()
            .map(|c| {
                let value = c.values.get(cell as usize).copied().unwrap_or(f64::NAN);
                (c.name.to_owned(), value_text(value))
            })
            .collect();
        Ok(Tooltip {
            cell,
            col,
            row,
            label: label.to_owned(),
            rows,
        })
    }
}

/// Text shown for a value: `format!("{v}")` when finite, `no data` otherwise.
fn value_text(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "no data".to_owned()
    }
}

#[cfg(test)]
#[path = "tooltip_tests.rs"]
mod tests;
