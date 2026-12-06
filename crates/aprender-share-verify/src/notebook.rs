use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::manifest::{sha256_hex, to_canonical_json_bytes};

/// Validated metadata for a single executed Jupyter notebook code cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotebookCellInfo {
    pub index: usize,
    pub execution_count: u64,
    pub cell_id: String,
    pub output_sha256: String,
}

/// Complete verification summary for an `.ipynb` notebook artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotebookInspection {
    pub cells: Vec<NotebookCellInfo>,
    pub canonical_output_sha256: String,
}

/// Recursively canonicalize JSON object key order (`BTreeMap`) for reproducible SHA-256 hashing.
#[must_use]
pub fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json(v));
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Validate Jupyter `.ipynb` JSON structure, monotonic `1..=N` code cell execution counts,
/// and compute canonical cell-output `SHA-256`.
///
/// # Errors
///
/// Returns `Err` if JSON is invalid, has zero code cells, contains unexecuted (`null`) cells,
/// or breaks strict `1..=N` `execution_count` monotonicity.
pub fn verify_notebook_bytes(bytes: &[u8]) -> Result<NotebookInspection, String> {
    let root: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("invalid .ipynb JSON: {e}"))?;
    let cells_arr = root
        .get("cells")
        .and_then(Value::as_array)
        .ok_or_else(|| "notebook missing `cells` array".to_string())?;

    let mut code_cells = Vec::new();
    let mut canonical_all_outputs = Vec::new();
    let mut expected_count = 1u64;

    for (raw_idx, cell) in cells_arr.iter().enumerate() {
        let cell_type = cell
            .get("cell_type")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("notebook cell {raw_idx} missing `cell_type`"))?;
        if cell_type != "code" {
            continue;
        }
        let exec = cell
            .get("execution_count")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                format!(
                    "notebook code cell #{expected_count} has null or non-integer `execution_count`"
                )
            })?;
        if exec != expected_count {
            return Err(format!(
                "notebook code cell `execution_count` out of order: expected {expected_count}, found {exec}"
            ));
        }

        let outputs = match cell.get("outputs") {
            Some(o) => o.clone(),
            None => Value::Array(Vec::new()),
        };
        let canonical_outputs = canonicalize_json(&outputs);
        let cell_bytes = to_canonical_json_bytes(&canonical_outputs)?;
        let output_sha256 = sha256_hex(&cell_bytes);

        let cell_id = match cell.get("id").and_then(Value::as_str) {
            Some(id) if !id.is_empty() => id.to_string(),
            _ => format!("cell-{expected_count}"),
        };

        canonical_all_outputs.push(canonical_outputs);
        code_cells.push(NotebookCellInfo {
            index: code_cells.len(),
            execution_count: exec,
            cell_id,
            output_sha256,
        });
        expected_count += 1;
    }

    if code_cells.is_empty() {
        return Err("notebook contains 0 code cells".to_string());
    }

    let all_bytes = to_canonical_json_bytes(&Value::Array(canonical_all_outputs))?;
    let canonical_output_sha256 = sha256_hex(&all_bytes);

    Ok(NotebookInspection {
        cells: code_cells,
        canonical_output_sha256,
    })
}

/// Convenience helper returning just the canonical cell-output `SHA-256` hex string.
///
/// # Errors
///
/// Propagates [`verify_notebook_bytes`] validation errors.
pub fn canonical_notebook_output_sha256(bytes: &[u8]) -> Result<String, String> {
    verify_notebook_bytes(bytes).map(|info| info.canonical_output_sha256)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_nb(counts: &[Option<u64>]) -> Vec<u8> {
        let mut cell_jsons =
            vec![r##"{"cell_type":"markdown","source":["# Header"]}"##.to_string()];
        for (idx, c) in counts.iter().enumerate() {
            let count_str = match c {
                Some(n) => n.to_string(),
                None => "null".to_string(),
            };
            cell_jsons.push(format!(
                r#"{{"cell_type":"code","execution_count":{count_str},"outputs":[{{"z":{idx},"a":"ok"}}]}}"#
            ));
        }
        format!(r#"{{"cells":[{}],"nbformat":4}}"#, cell_jsons.join(",")).into_bytes()
    }

    #[test]
    fn valid_monotonic_notebook_hashes_deterministically() {
        let b1 = sample_nb(&[Some(1), Some(2)]);
        let info = verify_notebook_bytes(&b1).expect("valid nb");
        assert_eq!(info.cells.len(), 2);
        assert_eq!(info.cells[0].cell_id, "cell-1");
        assert_eq!(info.cells[1].execution_count, 2);

        let b_reordered_keys = br##"{
            "nbformat": 4,
            "cells": [
                {"cell_type": "markdown", "source": ["# Header"]},
                {"cell_type": "code", "id": "custom-1", "execution_count": 1, "outputs": [{"a": "ok", "z": 0}]},
                {"cell_type": "code", "execution_count": 2, "outputs": [{"a": "ok", "z": 1}]}
            ]
        }"##;
        assert_eq!(
            canonical_notebook_output_sha256(&b1).expect("h1"),
            canonical_notebook_output_sha256(b_reordered_keys).expect("h2")
        );
    }

    #[test]
    fn rejects_null_out_of_order_and_empty_notebooks() {
        assert!(verify_notebook_bytes(b"{").is_err());
        assert!(verify_notebook_bytes(b"{}").is_err());
        assert!(verify_notebook_bytes(b"{\"cells\":[{}]}").is_err());
        assert!(verify_notebook_bytes(b"{\"cells\":[{\"cell_type\":\"markdown\"}]}").is_err());
        assert!(verify_notebook_bytes(&sample_nb(&[Some(1), None])).is_err());
        assert!(verify_notebook_bytes(&sample_nb(&[Some(1), Some(3), Some(2)])).is_err());

        let no_outputs_nb = br#"{"nbformat":4,"cells":[{"cell_type":"code","execution_count":1}]}"#;
        let insp = verify_notebook_bytes(no_outputs_nb).expect("missing outputs defaults to []");
        assert_eq!(insp.cells.len(), 1);
    }
}
