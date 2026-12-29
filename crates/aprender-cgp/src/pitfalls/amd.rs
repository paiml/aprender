//! Pure-Rust AMD GPU/APU sysfs & hwmon pitfall probes.
//!
//! Inspects `/sys/module/amdgpu/parameters/gttsize`,
//! `/sys/module/ttm/parameters/pages_limit`, and AMD `hwmon` temperatures.
//! Gracefully returns empty findings on non-AMD hosts.

use super::{PitfallFinding, Severity};

/// Parse AMD GTT size (MiB) and TTM `pages_limit` (4 KiB pages) against total host RAM.
pub fn parse_gtt_and_ttm(
    gttsize_mb: Option<&str>,
    ttm_pages: Option<&str>,
    total_ram_mb: u64,
) -> Vec<PitfallFinding> {
    let mut findings = Vec::new();
    let target_mb = (total_ram_mb * 3) / 4;

    if let Some(raw) = gttsize_mb {
        if let Ok(val) = raw.trim().parse::<i64>() {
            if val > 0 && (val as u64) < target_mb {
                findings.push(PitfallFinding::new(
                    "amd-gtt-limit",
                    Severity::Warn,
                    "gpu-memory",
                    format!("amdgpu gttsize={val} MiB is below 75% of RAM ({target_mb} MiB)"),
                    "Set kernel parameter amdgpu.gttsize=-1 or increase GTT cap for large models.",
                    Some(format!("{val} MiB")),
                ));
            }
        }
    }

    if let Some(raw) = ttm_pages {
        if let Ok(pages) = raw.trim().parse::<u64>() {
            let ttm_mb = (pages.saturating_mul(4)) / 1024;
            if ttm_mb > 0 && ttm_mb < target_mb {
                findings.push(PitfallFinding::new(
                    "amd-ttm-pages-limit",
                    Severity::Warn,
                    "gpu-memory",
                    format!("TTM pages_limit caps GPU-accessible RAM at {ttm_mb} MiB"),
                    "Set kernel parameter ttm.pages_limit for unified memory workloads.",
                    Some(format!("{ttm_mb} MiB ({pages} pages)")),
                ));
            }
        }
    }

    findings
}

/// Parse AMD hwmon temperature inputs (millidegrees Celsius).
pub fn parse_amd_hwmon(
    edge_mc: Option<&str>,
    junction_mc: Option<&str>,
    mem_mc: Option<&str>,
) -> Vec<PitfallFinding> {
    let mut findings = Vec::new();
    let edge_c = edge_mc
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|v| v / 1000.0);
    let junc_c = junction_mc
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|v| v / 1000.0);
    let mem_c = mem_mc
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|v| v / 1000.0);

    if junc_c.is_some_and(|t| t >= 95.0)
        || edge_c.is_some_and(|t| t >= 85.0)
        || mem_c.is_some_and(|t| t >= 95.0)
    {
        let sev = if junc_c.is_some_and(|t| t >= 105.0) {
            Severity::Critical
        } else {
            Severity::Warn
        };
        let measured = format!(
            "edge={:.1}C junction={:.1}C mem={:.1}C",
            edge_c.unwrap_or(0.0),
            junc_c.unwrap_or(0.0),
            mem_c.unwrap_or(0.0)
        );
        findings.push(PitfallFinding::new(
            "amd-hwmon-thermal",
            sev,
            "gpu-thermal",
            format!("AMD GPU thermal threshold exceeded ({measured})"),
            "Check cooling/fan profile to prevent frequency throttling.",
            Some(measured),
        ));
    }

    findings
}

/// Collect live AMD sysfs findings (graceful no-op on non-AMD hosts).
pub fn collect() -> Vec<PitfallFinding> {
    let gtt = std::fs::read_to_string("/sys/module/amdgpu/parameters/gttsize").ok();
    let ttm = std::fs::read_to_string("/sys/module/ttm/parameters/pages_limit").ok();
    if gtt.is_none() && ttm.is_none() {
        return Vec::new();
    }
    let total_ram_mb = read_total_ram_mb().unwrap_or(0);
    parse_gtt_and_ttm(gtt.as_deref(), ttm.as_deref(), total_ram_mb)
}

fn read_total_ram_mb() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_gtt_and_ttm_warns_when_capped() {
        // 128 GiB host, 32 GiB GTT cap, 16 GiB TTM cap (4_194_304 4K pages)
        let findings = parse_gtt_and_ttm(Some("32768\n"), Some("4194304\n"), 131_072);
        assert_eq!(findings.len(), 2);
        assert_eq!(findings[0].id, "amd-gtt-limit");
        assert_eq!(findings[1].id, "amd-ttm-pages-limit");
    }

    #[test]
    fn test_parse_gtt_default_unlimited_is_clean() {
        let findings = parse_gtt_and_ttm(Some("-1\n"), None, 131_072);
        assert!(findings.is_empty());
    }

    #[test]
    fn test_parse_amd_hwmon_thermal() {
        let ok = parse_amd_hwmon(Some("62000"), Some("74000"), Some("70000"));
        assert!(ok.is_empty());

        let crit = parse_amd_hwmon(Some("88000"), Some("108000"), Some("96000"));
        assert_eq!(crit.len(), 1);
        assert_eq!(crit[0].severity, Severity::Critical);
    }
}
