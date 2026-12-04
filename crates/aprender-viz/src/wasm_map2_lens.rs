//! MAP-8 browser lab export: the active-lens delta check (APR-MAP-001 row MAP-8, PMAT-7782).
//!
//! `map2_lens_check` runs the canned scenario from `map2_lens` and returns its verdict as JSON.
//! `scripts/lab/map2_lens_smoke.sh` loads the page that calls it and reads the verdict from the
//! dumped DOM. The logic lives in `map2_lens`; this is a thin wrapper.

use wasm_bindgen::prelude::*;

use crate::map2_lens::run_active_delta_scenario;

/// Runs the active-lens delta scenario and returns the verdict as a JSON object.
///
/// With `plant_no_op` the repaint is a no-op, so the returned `verdict` must be `"red"`.
///
/// # Errors
///
/// Returns a JS error if the scenario refuses to run.
#[wasm_bindgen]
pub fn map2_lens_check(plant_no_op: bool) -> Result<String, JsValue> {
    let s =
        run_active_delta_scenario(plant_no_op).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let verdict = if s.check.is_green() { "green" } else { "red" };
    let failures: Vec<String> = s.check.failures.iter().map(|f| format!("{f:?}")).collect();
    Ok(format!(
        "{{\"verdict\":\"{verdict}\",\"failures\":[{}],\"before_len\":{},\"after_len\":{},\"before_hash\":\"{:016x}\",\"after_hash\":\"{:016x}\"}}",
        failures.join(","),
        s.before_len,
        s.after_len,
        s.before_hash,
        s.after_hash
    ))
}
