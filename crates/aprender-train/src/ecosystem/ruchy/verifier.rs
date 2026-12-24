//! Stdio JSON-RPC verifier bridge to `ruchy` (APR-AUDIT-06, #9639).
use super::error::RuchyBridgeError;
use serde::{Deserialize, Serialize};
use std::{
    io::{BufRead, BufReader, Read, Write},
    path::PathBuf,
    process::{Child, ChildStdout, Command, ExitStatus, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

/// Maximum single-line JSON-RPC response size accepted from `ruchy` (64 KiB).
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024;
/// Default wall-clock timeout for a single stdio JSON-RPC verification call.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
type Res<T> = Result<T, RuchyBridgeError>;
fn err(msg: impl Into<String>) -> RuchyBridgeError {
    RuchyBridgeError::ConversionError(msg.into())
}
/// Single-line JSON-RPC verification request sent to `ruchy`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifierRequest {
    pub id: u64,
    pub method: String,
    pub prompt: String,
    pub candidate: String,
}

/// Structured verification response returned by `ruchy` over stdio JSON-RPC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifierResponse {
    pub id: u64,
    pub ok: bool,
    pub reward: f64,
    pub parity_4way: bool,
    pub is_non_constant: bool,
    pub hidden_passed: u32,
    pub hidden_total: u32,
    pub obligations_proved: u32,
    pub obligations_total: u32,
    pub sorry_free: bool,
    pub rattle_tier: u8,
    #[serde(default)]
    pub error: Option<String>,
}
struct ChildGuard(Option<Child>);
impl ChildGuard {
    fn reap(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
    fn wait_with_timeout(&mut self, deadline: Instant) -> Res<ExitStatus> {
        while let Some(c) = self.0.as_mut() {
            if let Some(st) = c.try_wait().map_err(|e| err(format!("wait verifier: {e}")))? {
                self.0 = None;
                return Ok(st);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(err("verifier timed out waiting for exit"));
            }
            thread::sleep(Duration::from_millis(5).min(rem));
        }
        Err(err("verifier already reaped"))
    }
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.reap();
    }
}
fn read_bounded_line(stdout: ChildStdout, limit: usize) -> Res<String> {
    let mut line = String::new();
    let mut r = BufReader::new(stdout).take((limit + 1) as u64);
    r.read_line(&mut line).map_err(|e| err(format!("read response: {e}")))?;
    if line.len() > limit {
        return Err(err(format!("verifier response exceeded {limit} bytes")));
    }
    Ok(line)
}

/// Stdio JSON-RPC bridge invoking a `ruchy` binary to score RLVR candidates.
#[derive(Debug, Clone)]
pub struct RuchyVerifierBridge {
    ruchy_bin: PathBuf,
    min_hidden_cases: u32,
    timeout: Duration,
}
impl RuchyVerifierBridge {
    /// Create a bridge targeting `ruchy_bin` with default `K >= 8` and `DEFAULT_TIMEOUT`.
    #[must_use]
    pub fn new(ruchy_bin: PathBuf) -> Self {
        Self { ruchy_bin, min_hidden_cases: 8, timeout: DEFAULT_TIMEOUT }
    }
    /// Override the minimum required hidden-case count (clamped to `>= 1`).
    #[must_use]
    pub const fn with_min_hidden_cases(mut self, min_hidden_cases: u32) -> Self {
        self.min_hidden_cases = if min_hidden_cases == 0 { 1 } else { min_hidden_cases };
        self
    }
    /// Override the wall-clock timeout (clamped to `>= 1ms`).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = if timeout.is_zero() { Duration::from_millis(1) } else { timeout };
        self
    }
    /// Path to the configured `ruchy` binary.
    #[must_use]
    pub fn binary_path(&self) -> &std::path::Path {
        &self.ruchy_bin
    }
    /// Serialize a verification request as a single JSON line.
    pub fn format_request_line(req: &VerifierRequest) -> Res<String> {
        serde_json::to_string(req).map_err(|e| err(format!("serialize request: {e}")))
    }
    /// Parse a single JSON-RPC response line (fail-closed on non-finite or out-of-range reward).
    pub fn parse_response_line(line: &str) -> Res<VerifierResponse> {
        let resp: VerifierResponse = serde_json::from_str(line.trim())
            .map_err(|e| err(format!("invalid verifier json: {e}")))?;
        if !resp.reward.is_finite() || !(0.0..=1.0).contains(&resp.reward) {
            return Err(err(format!("out-of-range verifier reward: {}", resp.reward)));
        }
        Ok(resp)
    }
    /// Recompute the deterministic multiplicative RLVR reward from `resp`.
    #[must_use]
    pub fn verified_reward(&self, resp: &VerifierResponse) -> f64 {
        if !resp.ok
            || !resp.parity_4way
            || !resp.is_non_constant
            || resp.hidden_total < self.min_hidden_cases.max(1)
            || resp.hidden_passed != resp.hidden_total
        {
            return 0.0;
        }
        let denom = f64::from(resp.obligations_total.max(1));
        let proved = f64::from(resp.obligations_proved.min(resp.obligations_total));
        let proof = if resp.sorry_free { 0.35 * (proved / denom) } else { 0.0 };
        let rattle = if resp.rattle_tier >= 3 { 0.05 } else { 0.0 };
        (0.50 + proof + rattle).clamp(0.0, 1.0)
    }
    /// Execute one stdio JSON-RPC request against `self.ruchy_bin` with `args`.
    pub fn verify_via_stdio(&self, args: &[&str], req: &VerifierRequest) -> Res<VerifierResponse> {
        let line = Self::format_request_line(req)?;
        let deadline = Instant::now() + self.timeout;
        let child = Command::new(&self.ruchy_bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| err(format!("spawn ruchy verifier: {e}")))?;
        let mut guard = ChildGuard(Some(child));
        let c = guard.0.as_mut().expect("child");
        if let Some(mut stdin) = c.stdin.take() {
            writeln!(stdin, "{line}").map_err(|e| err(format!("write request: {e}")))?;
        }
        let stdout = c.stdout.take().ok_or_else(|| err("missing verifier stdout"))?;
        let (tx, rx) = mpsc::channel();
        let reader = thread::spawn(move || {
            let _ = tx.send(read_bounded_line(stdout, MAX_RESPONSE_BYTES));
        });
        let rem = deadline.saturating_duration_since(Instant::now());
        let resp_line = match rx.recv_timeout(rem) {
            Ok(res) => {
                let _ = reader.join();
                res?
            }
            Err(_) => {
                guard.reap();
                if rx.recv_timeout(Duration::from_millis(50)).is_ok() {
                    let _ = reader.join();
                }
                return Err(err("verifier timed out reading response"));
            }
        };
        let status = guard.wait_with_timeout(deadline)?;
        if !status.success() {
            return Err(err(format!("verifier exited with {status}")));
        }
        let resp = Self::parse_response_line(&resp_line)?;
        if resp.id != req.id {
            return Err(err(format!("response id mismatch: {} != {}", req.id, resp.id)));
        }
        Ok(resp)
    }
}

#[cfg(test)]
#[path = "verifier_tests.rs"]
mod tests;
