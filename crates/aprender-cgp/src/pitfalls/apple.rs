//! Pure-Rust Apple Silicon unified memory wired-limit probe.
//!
//! Parses `sysctl iogpu.wired_limit_mb` to detect default Metal wired memory
//! caps on macOS hosts. Gracefully returns empty findings on non-macOS hosts.

use super::{PitfallFinding, Severity};

/// Parse `sysctl -n iogpu.wired_limit_mb` (or `iogpu.wired_limit_mb: <N>`).
pub fn parse_wired_limit_mb(output: &str, total_ram_mb: u64) -> PitfallFinding {
    let raw = output.trim();
    let val_str = raw.rsplit(':').next().unwrap_or(raw).trim();
    let limit_mb = val_str.parse::<u64>().unwrap_or(0);
    let recommended_mb = (total_ram_mb * 3) / 4;

    if limit_mb == 0 {
        PitfallFinding::new(
            "apple-iogpu-wired-limit",
            Severity::Warn,
            "gpu-memory",
            "iogpu.wired_limit_mb is 0 (macOS default ~67-75% wired cap)",
            "Raise wired limit with `sudo sysctl iogpu.wired_limit_mb=<MB>` for large UMA models.",
            Some("0 MiB (default)".to_string()),
        )
    } else if total_ram_mb > 0 && limit_mb < recommended_mb {
        PitfallFinding::new(
            "apple-iogpu-wired-limit",
            Severity::Warn,
            "gpu-memory",
            format!(
                "iogpu.wired_limit_mb={limit_mb} MiB is below 75% of RAM ({recommended_mb} MiB)"
            ),
            "Increase `iogpu.wired_limit_mb` to utilize more unified memory.",
            Some(format!("{limit_mb} MiB / {total_ram_mb} MiB")),
        )
    } else {
        PitfallFinding::new(
            "apple-iogpu-wired-limit",
            Severity::Ok,
            "gpu-memory",
            format!("iogpu.wired_limit_mb={limit_mb} MiB configured for UMA workloads"),
            "No action required.",
            Some(format!("{limit_mb} MiB")),
        )
    }
}

/// Collect live Apple `sysctl` findings (empty on non-macOS hosts).
pub fn collect() -> Vec<PitfallFinding> {
    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        let Ok(out) = Command::new("sysctl")
            .args(["-n", "iogpu.wired_limit_mb"])
            .output()
        else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let total_ram_mb = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0);
        vec![parse_wired_limit_mb(
            &String::from_utf8_lossy(&out.stdout),
            total_ram_mb,
        )]
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_wired_limit_default_and_custom() {
        let def = parse_wired_limit_mb("0\n", 131_072);
        assert_eq!(def.severity, Severity::Warn);

        let low = parse_wired_limit_mb("iogpu.wired_limit_mb: 65536", 131_072);
        assert_eq!(low.severity, Severity::Warn);

        let ok = parse_wired_limit_mb("114688", 131_072);
        assert_eq!(ok.severity, Severity::Ok);
    }
}
