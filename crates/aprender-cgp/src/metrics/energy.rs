//! Decode-only energy windowing and pure-Rust RAPL / `nvidia-smi` power parsers.
//!
//! Strictly excludes prefill and idle samples outside `[decode_start_ms, decode_end_ms]`
//! so reported Joules/token reflects decode energy alone.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Default Linux Intel/AMD RAPL package-0 energy counter path (microjoules).
pub const RAPL_PKG0_PATH: &str = "/sys/class/powercap/intel-rapl:0/energy_uj";

/// A timestamped instantaneous power measurement in Watts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PowerSample {
    pub timestamp_ms: u64,
    pub watts: f64,
}

/// Decode-only power measurement window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyWindow {
    pub decode_start_ms: u64,
    pub decode_end_ms: u64,
    pub samples: Vec<PowerSample>,
    pub tokens_generated: u64,
}

/// Aggregated decode-only energy metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergySummary {
    pub joules_total: f64,
    pub joules_per_token: f64,
    pub mean_watts: f64,
    pub sample_count: usize,
    pub duration_s: f64,
}

impl EnergyWindow {
    /// Summarize decode-only energy, strictly excluding samples outside
    /// `[decode_start_ms, decode_end_ms]`.
    pub fn summarize(&self) -> Result<EnergySummary> {
        if self.decode_end_ms <= self.decode_start_ms {
            bail!(
                "invalid decode window: end ({}) <= start ({})",
                self.decode_end_ms,
                self.decode_start_ms
            );
        }
        if self.tokens_generated == 0 {
            bail!("tokens_generated must be > 0");
        }

        let in_window: Vec<f64> = self
            .samples
            .iter()
            .filter(|s| {
                s.timestamp_ms >= self.decode_start_ms
                    && s.timestamp_ms <= self.decode_end_ms
                    && s.watts.is_finite()
                    && s.watts >= 0.0
            })
            .map(|s| s.watts)
            .collect();

        if in_window.is_empty() {
            bail!(
                "no valid power samples inside decode window [{}..={}]",
                self.decode_start_ms,
                self.decode_end_ms
            );
        }

        let mean_watts = in_window.iter().sum::<f64>() / (in_window.len() as f64);
        let duration_s = (self.decode_end_ms - self.decode_start_ms) as f64 / 1000.0;
        let joules_total = mean_watts * duration_s;
        let joules_per_token = joules_total / (self.tokens_generated as f64);

        Ok(EnergySummary {
            joules_total,
            joules_per_token,
            mean_watts,
            sample_count: in_window.len(),
            duration_s,
        })
    }
}

/// Parse a Linux RAPL `energy_uj` counter string into microjoules.
pub fn parse_rapl_energy_uj(content: &str) -> Result<u64> {
    content
        .trim()
        .parse::<u64>()
        .context("failed to parse RAPL energy_uj counter")
}

/// Read the live RAPL package-0 energy counter if readable without root.
pub fn read_rapl_energy_uj(path: &Path) -> Option<u64> {
    let raw = std::fs::read_to_string(path).ok()?;
    parse_rapl_energy_uj(&raw).ok()
}

/// Convert two RAPL microjoule readings separated by `dt_ms` into average Watts.
pub fn rapl_delta_watts(start_uj: u64, end_uj: u64, dt_ms: u64) -> Result<f64> {
    if dt_ms == 0 {
        bail!("dt_ms must be > 0");
    }
    if end_uj < start_uj {
        bail!("RAPL counter wrapped or regressed ({end_uj} < {start_uj})");
    }
    let joules = (end_uj - start_uj) as f64 / 1_000_000.0;
    Ok(joules / (dt_ms as f64 / 1000.0))
}

/// Parse `nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits` output.
/// Sums power across all reported GPUs.
pub fn parse_nvidia_smi_power_w(output: &str) -> Result<f64> {
    let mut total_w = 0.0;
    let mut count = 0usize;
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: f64 = trimmed
            .parse()
            .with_context(|| format!("invalid nvidia-smi power.draw value '{trimmed}'"))?;
        if !val.is_finite() || val < 0.0 {
            bail!("non-finite or negative GPU power reading: {val}");
        }
        total_w += val;
        count += 1;
    }
    if count == 0 {
        bail!("empty nvidia-smi power.draw output");
    }
    Ok(total_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_window_strictly_excludes_prefill_and_idle() {
        let win = EnergyWindow {
            decode_start_ms: 1000,
            decode_end_ms: 3000, // 2.0 s decode
            samples: vec![
                PowerSample {
                    timestamp_ms: 500,
                    watts: 450.0,
                }, // prefill spike (excluded)
                PowerSample {
                    timestamp_ms: 999,
                    watts: 400.0,
                }, // prefill tail (excluded)
                PowerSample {
                    timestamp_ms: 1000,
                    watts: 100.0,
                }, // in-window
                PowerSample {
                    timestamp_ms: 2000,
                    watts: 120.0,
                }, // in-window
                PowerSample {
                    timestamp_ms: 3000,
                    watts: 110.0,
                }, // in-window
                PowerSample {
                    timestamp_ms: 3001,
                    watts: 20.0,
                }, // idle tail (excluded)
                PowerSample {
                    timestamp_ms: 5000,
                    watts: 15.0,
                }, // idle (excluded)
            ],
            tokens_generated: 110,
        };
        let summary = win.summarize().unwrap();
        assert_eq!(summary.sample_count, 3);
        assert!((summary.mean_watts - 110.0).abs() < 1e-9);
        assert!((summary.joules_total - 220.0).abs() < 1e-9);
        assert!((summary.joules_per_token - 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_decode_window_rejects_empty_or_invalid() {
        let empty = EnergyWindow {
            decode_start_ms: 1000,
            decode_end_ms: 2000,
            samples: vec![PowerSample {
                timestamp_ms: 500,
                watts: 100.0,
            }],
            tokens_generated: 10,
        };
        assert!(empty.summarize().is_err());

        let zero_tok = EnergyWindow {
            decode_start_ms: 1000,
            decode_end_ms: 2000,
            samples: vec![PowerSample {
                timestamp_ms: 1500,
                watts: 100.0,
            }],
            tokens_generated: 0,
        };
        assert!(zero_tok.summarize().is_err());
    }

    #[test]
    fn test_rapl_and_nvidia_power_parsers() {
        let u0 = parse_rapl_energy_uj("10000000\n").unwrap();
        let u1 = parse_rapl_energy_uj("55000000\n").unwrap();
        let watts = rapl_delta_watts(u0, u1, 500).unwrap();
        assert!((watts - 90.0).abs() < 1e-9);
        assert!(rapl_delta_watts(u1, u0, 500).is_err());

        let gpu_w = parse_nvidia_smi_power_w("215.40\n210.60\n").unwrap();
        assert!((gpu_w - 426.0).abs() < 1e-9);
        assert!(parse_nvidia_smi_power_w("[N/A]\n").is_err());
    }
}
