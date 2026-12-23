//! Stdio JSON-RPC verifier bridge to `ruchy` (APR-AUDIT-06, #9639).
//!
//! Allows `aprender-train` RLVR loops to score candidate programs using the
//! live `ruchy` verifier without duplicating compiler/prover glue.

use super::error::RuchyBridgeError;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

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

/// Stdio JSON-RPC bridge invoking a `ruchy` binary to score RLVR candidates.
#[derive(Debug, Clone)]
pub struct RuchyVerifierBridge {
    ruchy_bin: PathBuf,
    min_hidden_cases: u32,
}

impl RuchyVerifierBridge {
    /// Create a bridge targeting `ruchy_bin` with the default `K >= 8` hidden-case floor.
    #[must_use]
    pub fn new(ruchy_bin: PathBuf) -> Self {
        Self { ruchy_bin, min_hidden_cases: 8 }
    }

    /// Override the minimum required hidden-case count (clamped to `>= 1`).
    #[must_use]
    pub const fn with_min_hidden_cases(mut self, min_hidden_cases: u32) -> Self {
        self.min_hidden_cases = if min_hidden_cases == 0 { 1 } else { min_hidden_cases };
        self
    }

    /// Path to the configured `ruchy` binary.
    #[must_use]
    pub fn binary_path(&self) -> &std::path::Path {
        &self.ruchy_bin
    }

    /// Serialize a verification request as a single JSON line.
    pub fn format_request_line(req: &VerifierRequest) -> Result<String, RuchyBridgeError> {
        serde_json::to_string(req)
            .map_err(|e| RuchyBridgeError::ConversionError(format!("serialize request: {e}")))
    }

    /// Parse a single JSON-RPC response line (fail-closed on non-finite or out-of-range reward).
    pub fn parse_response_line(line: &str) -> Result<VerifierResponse, RuchyBridgeError> {
        let resp: VerifierResponse = serde_json::from_str(line.trim()).map_err(|e| {
            RuchyBridgeError::ConversionError(format!("invalid verifier json: {e}"))
        })?;
        if !resp.reward.is_finite() || !(0.0..=1.0).contains(&resp.reward) {
            return Err(RuchyBridgeError::ConversionError(format!(
                "out-of-range verifier reward: {}",
                resp.reward
            )));
        }
        Ok(resp)
    }

    /// Recompute the deterministic multiplicative RLVR reward from `resp`,
    /// ignoring any spoofed `resp.reward` if semantic/anti-hack gates fail.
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
        let proof_bonus = if resp.sorry_free {
            0.35 * (f64::from(resp.obligations_proved.min(resp.obligations_total)) / denom)
        } else {
            0.0
        };
        let rattle_bonus = if resp.rattle_tier >= 3 { 0.05 } else { 0.0 };
        (0.50 + proof_bonus + rattle_bonus).clamp(0.0, 1.0)
    }

    /// Execute one stdio JSON-RPC request against `self.ruchy_bin` with `args`.
    pub fn verify_via_stdio(
        &self,
        args: &[&str],
        req: &VerifierRequest,
    ) -> Result<VerifierResponse, RuchyBridgeError> {
        let line = Self::format_request_line(req)?;
        let mut child = Command::new(&self.ruchy_bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| RuchyBridgeError::ConversionError(format!("spawn ruchy verifier: {e}")))?;
        if let Some(mut stdin) = child.stdin.take() {
            writeln!(stdin, "{line}")
                .map_err(|e| RuchyBridgeError::ConversionError(format!("write request: {e}")))?;
        }
        let stdout = child.stdout.take().ok_or_else(|| {
            RuchyBridgeError::ConversionError("missing verifier stdout".to_string())
        })?;
        let mut reader = BufReader::new(stdout);
        let mut resp_line = String::new();
        reader
            .read_line(&mut resp_line)
            .map_err(|e| RuchyBridgeError::ConversionError(format!("read response: {e}")))?;
        let status = child
            .wait()
            .map_err(|e| RuchyBridgeError::ConversionError(format!("wait verifier: {e}")))?;
        if !status.success() {
            return Err(RuchyBridgeError::ConversionError(format!(
                "verifier exited with {status}"
            )));
        }
        let resp = Self::parse_response_line(&resp_line)?;
        if resp.id != req.id {
            return Err(RuchyBridgeError::ConversionError(format!(
                "response id mismatch: expected {}, got {}",
                req.id, resp.id
            )));
        }
        Ok(resp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falsify_ruchy_bridge_001_parses_and_rejects_bad_rewards() {
        let req = VerifierRequest {
            id: 7,
            method: "verify".to_string(),
            prompt: "def f (x : Int) : Int := ".to_string(),
            candidate: "x + 1".to_string(),
        };
        let encoded = RuchyVerifierBridge::format_request_line(&req).expect("format");
        assert!(encoded.contains("\"id\":7"));

        let good = r#"{"id":7,"ok":true,"reward":0.9,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":2,"obligations_total":2,"sorry_free":true,"rattle_tier":3}"#;
        let parsed = RuchyVerifierBridge::parse_response_line(good).expect("parse good");
        let bridge = RuchyVerifierBridge::new(PathBuf::from("ruchy"));
        assert_eq!(bridge.binary_path(), std::path::Path::new("ruchy"));
        assert!((bridge.verified_reward(&parsed) - 0.90).abs() < 1e-12);

        // Out-of-range reward must fail closed.
        let bad = r#"{"id":7,"ok":true,"reward":1.5,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":2,"obligations_total":2,"sorry_free":true,"rattle_tier":3}"#;
        assert!(RuchyVerifierBridge::parse_response_line(bad).is_err());
    }

    #[test]
    fn falsify_ruchy_bridge_002_blocks_spoofed_shortcut_reward() {
        let bridge = RuchyVerifierBridge::new(PathBuf::from("ruchy")).with_min_hidden_cases(8);
        let spoofed = VerifierResponse {
            id: 1,
            ok: true,
            reward: 1.0,
            parity_4way: true,
            is_non_constant: false, // constant shortcut!
            hidden_passed: 8,
            hidden_total: 8,
            obligations_proved: 2,
            obligations_total: 2,
            sorry_free: true,
            rattle_tier: 4,
            error: None,
        };
        assert_eq!(bridge.verified_reward(&spoofed), 0.0);
    }

    #[test]
    fn falsify_ruchy_bridge_003_stdio_json_rpc_roundtrip() {
        let bridge = RuchyVerifierBridge::new(PathBuf::from("/bin/sh"));
        let req = VerifierRequest {
            id: 42,
            method: "verify".to_string(),
            prompt: "def f (x : Int) : Int := ".to_string(),
            candidate: "x * 2".to_string(),
        };
        let reply = r#"{"id":42,"ok":true,"reward":0.85,"parity_4way":true,"is_non_constant":true,"hidden_passed":8,"hidden_total":8,"obligations_proved":1,"obligations_total":1,"sorry_free":true,"rattle_tier":0}"#;
        let script = format!("read _line; printf '%s\\n' '{reply}'");
        let resp = bridge.verify_via_stdio(&["-c", &script], &req).expect("stdio roundtrip");
        assert_eq!(resp.id, 42);
        assert!((bridge.verified_reward(&resp) - 0.85).abs() < 1e-12);
    }
}
