//! Zero-root Linux sysfs/procfs pitfall probes: swap pressure, CPU governor,
//! PCIe link downgrade, and Resizable BAR (ReBAR) sizing.

use super::{PitfallFinding, Severity};

/// Parse `/proc/meminfo` (and optional `VmSwap` line) for swap pressure.
pub fn parse_meminfo_swap(content: &str) -> Vec<PitfallFinding> {
    let (mut swap_total_kb, mut swap_free_kb, mut vm_swap_kb) = (None, None, None);
    for line in content.lines() {
        if let Some(v) = parse_kb_field(line, "SwapTotal:") {
            swap_total_kb = Some(v);
        } else if let Some(v) = parse_kb_field(line, "SwapFree:") {
            swap_free_kb = Some(v);
        } else if let Some(v) = parse_kb_field(line, "VmSwap:") {
            vm_swap_kb = Some(v);
        }
    }

    let mut findings = Vec::new();
    if let (Some(total), Some(free)) = (swap_total_kb, swap_free_kb) {
        let used_mb = total.saturating_sub(free) / 1024;
        let (sev, msg) = if used_mb >= 4096 {
            (
                Severity::Critical,
                format!("Heavy swap usage ({used_mb} MiB active)"),
            )
        } else if used_mb >= 512 {
            (
                Severity::Warn,
                format!("System swap active ({used_mb} MiB used)"),
            )
        } else {
            (
                Severity::Ok,
                format!("Swap usage nominal ({used_mb} MiB used)"),
            )
        };
        findings.push(PitfallFinding::new(
            "linux-swap-usage",
            sev,
            "memory",
            msg,
            "Reduce resident memory or disable swap for latency-sensitive inference.",
            Some(format!("{used_mb} MiB / {} MiB", total / 1024)),
        ));
    }
    if let Some(vm_kb) = vm_swap_kb.filter(|&v| v > 0) {
        findings.push(PitfallFinding::new(
            "linux-proc-vmswap",
            Severity::Warn,
            "memory",
            format!("Process pages swapped out (VmSwap={vm_kb} kB)"),
            "Lock working set or increase available RAM to avoid swap-in stalls.",
            Some(format!("{} MiB ({vm_kb} kB)", vm_kb / 1024)),
        ));
    }
    findings
}

/// Parse `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`.
pub fn parse_cpu_governor(content: &str) -> PitfallFinding {
    let gov = content.trim();
    let (sev, summary, fix) = match gov {
        "performance" => (
            Severity::Ok,
            "CPU scaling governor is set to performance".to_string(),
            "No action required.",
        ),
        "powersave" => (
            Severity::Warn,
            "CPU scaling governor is 'powersave' — may throttle host dispatch".to_string(),
            "Set governor to performance: cpupower frequency-set -g performance",
        ),
        other => (
            Severity::Warn,
            format!("Non-performance CPU scaling governor '{other}'"),
            "Switch to 'performance' governor for reproducible benchmarking.",
        ),
    };
    PitfallFinding::new(
        "linux-cpu-governor",
        sev,
        "cpu",
        summary,
        fix,
        Some(gov.to_string()),
    )
}

/// Parse PCIe `current_link_speed`, `max_link_speed`, `current_link_width`, `max_link_width`.
pub fn parse_pcie_link(
    cur_speed: &str,
    max_speed: &str,
    cur_width: &str,
    max_width: &str,
) -> PitfallFinding {
    let speed_down = matches!(
        (parse_leading_f64(cur_speed), parse_leading_f64(max_speed)),
        (Some(c), Some(m)) if c + 0.1 < m
    );
    let width_down = matches!(
        (cur_width.trim().parse::<u32>().ok(), max_width.trim().parse::<u32>().ok()),
        (Some(c), Some(m)) if c < m
    );
    let measured = format!(
        "{} x{} (max {} x{})",
        cur_speed.trim(),
        cur_width.trim(),
        max_speed.trim(),
        max_width.trim()
    );
    if speed_down || width_down {
        PitfallFinding::new(
            "linux-pcie-link",
            Severity::Warn,
            "pcie",
            format!("PCIe link downgraded: {measured}"),
            "Check BIOS PCIe slot bifurcation, riser cable, or ASPM power saving.",
            Some(measured),
        )
    } else {
        PitfallFinding::new(
            "linux-pcie-link",
            Severity::Ok,
            "pcie",
            format!("PCIe link at full capability: {measured}"),
            "No action required.",
            Some(measured),
        )
    }
}

/// Parse sysfs PCI `resource` file BAR sizes to detect disabled Resizable BAR (ReBAR).
pub fn parse_rebar_resource(resource_content: &str) -> Option<PitfallFinding> {
    let max_bar_mb = resource_content
        .lines()
        .filter_map(parse_bar_size_bytes)
        .max()?
        / (1024 * 1024);
    let (sev, summary, fix) = if max_bar_mb <= 256 {
        (
            Severity::Warn,
            format!("Largest GPU BAR is {max_bar_mb} MiB — Resizable BAR appears disabled"),
            "Enable Above 4G Decoding and Resizable BAR in BIOS/UEFI.",
        )
    } else {
        (
            Severity::Ok,
            format!("Resizable BAR active (max BAR {max_bar_mb} MiB)"),
            "No action required.",
        )
    };
    Some(PitfallFinding::new(
        "linux-pcie-rebar",
        sev,
        "pcie",
        summary,
        fix,
        Some(format!("{max_bar_mb} MiB")),
    ))
}

fn parse_bar_size_bytes(line: &str) -> Option<u64> {
    let mut parts = line.split_whitespace();
    let start = u64::from_str_radix(parts.next()?.trim_start_matches("0x"), 16).ok()?;
    let end = u64::from_str_radix(parts.next()?.trim_start_matches("0x"), 16).ok()?;
    (end > start).then_some(end - start + 1)
}

fn parse_kb_field(line: &str, key: &str) -> Option<u64> {
    line.strip_prefix(key)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn parse_leading_f64(s: &str) -> Option<f64> {
    s.split_whitespace().next()?.parse().ok()
}

/// Collect live Linux sysfs/procfs findings (graceful no-op on non-Linux or missing files).
pub fn collect() -> Vec<PitfallFinding> {
    let mut findings = Vec::new();
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        findings.extend(parse_meminfo_swap(&format!("{meminfo}\n{status}")));
    }
    if let Ok(gov) =
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    {
        findings.push(parse_cpu_governor(&gov));
    }
    findings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_meminfo_swap_nominal_and_active() {
        let ok_sample = "SwapTotal:      16777216 kB\nSwapFree:       16777216 kB\nVmSwap:                0 kB\n";
        let ok_res = parse_meminfo_swap(ok_sample);
        assert_eq!(ok_res.len(), 1);
        assert_eq!(ok_res[0].severity, Severity::Ok);

        let warn_sample = "SwapTotal:      16777216 kB\nSwapFree:       14680064 kB\nVmSwap:           131072 kB\n";
        let warn_res = parse_meminfo_swap(warn_sample);
        assert_eq!(warn_res.len(), 2);
        assert_eq!(warn_res[0].severity, Severity::Warn);
        assert_eq!(warn_res[1].id, "linux-proc-vmswap");
    }

    #[test]
    fn test_parse_cpu_governor() {
        assert_eq!(parse_cpu_governor("performance\n").severity, Severity::Ok);
        assert_eq!(parse_cpu_governor("powersave\n").severity, Severity::Warn);
        assert_eq!(parse_cpu_governor("schedutil\n").severity, Severity::Warn);
    }

    #[test]
    fn test_parse_pcie_link_downgrade() {
        let ok = parse_pcie_link("16.0 GT/s PCIe", "16.0 GT/s PCIe", "16", "16");
        assert_eq!(ok.severity, Severity::Ok);

        let down = parse_pcie_link("8.0 GT/s PCIe", "16.0 GT/s PCIe", "8", "16");
        assert_eq!(down.severity, Severity::Warn);
    }

    #[test]
    fn test_parse_rebar_resource() {
        let bar_256m = "0x00000000e0000000 0x00000000efffffff 0x000000000014220c\n";
        let f_warn = parse_rebar_resource(bar_256m).unwrap();
        assert_eq!(f_warn.severity, Severity::Warn);

        let bar_16g = "0x0000004000000000 0x00000043ffffffff 0x000000000014220c\n";
        let f_ok = parse_rebar_resource(bar_16g).unwrap();
        assert_eq!(f_ok.severity, Severity::Ok);
    }
}
