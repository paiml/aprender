//! Per-region sums of cell values for the map runtime (MAP-8, #7653).
//!
//! Cells with no value (`None`) are skipped, and a region with no values has no entry. A value
//! that is NaN or infinite is refused, and so is a pair of slices of unequal length. The sum is a
//! plain fold in cell order, so it is reproducible bit for bit.

use std::collections::BTreeMap;

use super::{check_finite, MapError};

/// Sums the present values of each region.
///
/// `values[i]` belongs to region `region[i]`. Returns one entry per region that has at least one
/// present value. Refuses a non-finite value and slices of unequal length.
pub fn sum_by_region(
    values: &[Option<f64>],
    region: &[u32],
) -> Result<BTreeMap<u32, f64>, MapError> {
    if values.len() != region.len() {
        return Err(MapError::LengthMismatch);
    }
    let mut sums: BTreeMap<u32, f64> = BTreeMap::new();
    for (value, &r) in values.iter().zip(region) {
        let Some(v) = *value else {
            continue;
        };
        check_finite(v, "value")?;
        *sums.entry(r).or_insert(0.0) += v;
    }
    Ok(sums)
}

#[cfg(test)]
#[path = "aggregate_tests.rs"]
mod tests;
