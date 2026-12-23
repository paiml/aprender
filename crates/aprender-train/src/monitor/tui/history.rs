//! The history of a run, `training_log.jsonl`: one line for each step, only appended.

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Result, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const LOG: &str = "training_log.jsonl";

/// One step of a run; `None` is a value that was not measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryPoint {
    pub step: u64,
    pub loss: Option<f32>,
    pub lr: Option<f32>,
    pub grad_norm: Option<f32>,
    pub timestamp: u64,
}
/// Append one whole line; non-finite values and a zero grad_norm are written as null.
pub fn append_history(dir: &Path, step: u64, loss: f32, lr: f32, grad_norm: f32) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut f = OpenOptions::new().create(true).append(true).read(true).open(dir.join(LOG))?;
    let mut b = [b'\n'];
    let _ = f.seek(SeekFrom::End(-1)).and_then(|_| f.read_exact(&mut b));
    let nl = if b[0] == b'\n' { "" } else { "\n" };
    let o = |v: f32| v.is_finite().then_some(v);
    let gn = (grad_norm.is_finite() && grad_norm != 0.0).then_some(grad_norm);
    let timestamp = super::state::now_ms();
    let p = HistoryPoint { step, loss: o(loss), lr: o(lr), grad_norm: gn, timestamp };
    let j = serde_json::to_string(&p).map_err(io::Error::other)?;
    let rest = j.strip_prefix('{').unwrap_or(&j);
    f.write_all(format!("{nl}{{\"type\":\"step\",{rest}\n").as_bytes())
}
/// `append_history` for a training loop: a failure warns once and never stops the run.
pub(crate) fn record(dir: &Path, step: u64, loss: f32, lr: f32, grad_norm: f32) {
    if let Err(e) = append_history(dir, step, loss, lr, grad_norm) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!("Warning: failed to append {LOG}: {e}");
        }
    }
}
/// Every complete step line; a line still being written is not there yet.
pub fn read_history(dir: &Path) -> Result<Vec<HistoryPoint>> {
    let bytes = match fs::read(dir.join(LOG)) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let end = bytes.iter().rposition(|&b| b == b'\n').unwrap_or(0);
    Ok(bytes[..end]
        .split(|&b| b == b'\n')
        .filter_map(|l| serde_json::from_slice::<serde_json::Value>(l).ok())
        .filter(|v| v.get("type").and_then(serde_json::Value::as_str) == Some("step"))
        .filter_map(|v| serde_json::from_value::<HistoryPoint>(v).ok())
        // The CUDA loop writes its own lines: a zero norm is not a measured one there either.
        .map(|p| HistoryPoint { grad_norm: p.grad_norm.filter(|g| *g != 0.0), ..p })
        .collect())
}

#[cfg(test)]
#[path = "history_tests.rs"]
mod tests;
