//! Pure-Rust NVIDIA pitfall probes via `nvidia-smi` CSV output.
//!
//! Detects P2 memory clock clamp, software power-cap throttling, hardware
//! thermal/junction slowdown, and PCIe link gen/width downgrades.
//! Gracefully returns empty findings when `nvidia-smi` is absent (`FALSIFY-CGP-012`).

use super::{PitfallFinding, Severity};
use std::process::Command;

/// Exact `nvidia-smi --query-gpu` fields requested by [`collect`].
pub const NVIDIA_SMI_QUERY: &str = "pstate,clocks.mem,clocks.max.mem,\
clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_thermal_slowdown,\
temperature.gpu,temperature.memory,pcie.link.gen.current,pcie.link.gen.max,\
pcie.link.width.current,pcie.link.width.max";

/// Parse CSV output from `nvidia-smi --query-gpu=<NVIDIA_SMI_QUERY> --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(output: &str) -> Vec<PitfallFinding> {
    let mut findings = Vec::new();
    for (idx, raw_line) in output.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 11 {
            continue;
        }
        check_p2_clamp(idx, cols[0], cols[1], cols[2], &mut findings);
        check_power_and_thermal(idx, cols[3], cols[4], cols[5], cols[6], &mut findings);
        check_pcie_downgrade(idx, cols[7], cols[8], cols[9], cols[10], &mut findings);
    }
    findings
}

fn check_p2_clamp(
    gpu: usize,
    pstate: &str,
    mem_mhz: &str,
    max_mem_mhz: &str,
    out: &mut Vec<PitfallFinding>,
) {
    let cur = mem_mhz.parse::<u64>().ok();
    let max = max_mem_mhz.parse::<u64>().ok();
    if pstate.eq_ignore_ascii_case("P2") {
        if let (Some(c), Some(m)) = (cur, max) {
            if m > 0 && c < m {
                let pct = (c as f64 / m as f64) * 100.0;
                out.push(PitfallFinding::new(
                    format!("nvidia-gpu{gpu}-p2-mem-clamp"),
                    Severity::Warn,
                    "gpu-clocks",
                    format!(
                        "GPU {gpu} in P2 state with clamped memory clock ({c}/{m} MHz, {pct:.1}%)"
                    ),
                    "Disable Force P2 state (nvidia-smi -ac / driver profile) to recover full DRAM bandwidth.",
                    Some(format!("{pstate} {c}/{m} MHz")),
                ));
            }
        }
    }
}

fn check_power_and_thermal(
    gpu: usize,
    sw_power_cap: &str,
    hw_thermal: &str,
    temp_gpu: &str,
    temp_mem: &str,
    out: &mut Vec<PitfallFinding>,
) {
    if sw_power_cap.eq_ignore_ascii_case("Active") {
        out.push(PitfallFinding::new(
            format!("nvidia-gpu{gpu}-sw-power-cap"),
            Severity::Warn,
            "gpu-power",
            format!("GPU {gpu} hitting software power cap throttle"),
            "Raise power limit (nvidia-smi -pl) or check PSU/chassis cooling.",
            Some("sw_power_cap=Active".to_string()),
        ));
    }

    let thermal_active = hw_thermal.eq_ignore_ascii_case("Active");
    let gpu_c = temp_gpu.parse::<f64>().ok();
    let mem_c = temp_mem.parse::<f64>().ok();

    if thermal_active || gpu_c.is_some_and(|t| t >= 83.0) || mem_c.is_some_and(|t| t >= 95.0) {
        let sev = if thermal_active || mem_c.is_some_and(|t| t >= 100.0) {
            Severity::Critical
        } else {
            Severity::Warn
        };
        out.push(PitfallFinding::new(
            format!("nvidia-gpu{gpu}-thermal"),
            sev,
            "gpu-thermal",
            format!(
                "GPU {gpu} thermal pressure (gpu={temp_gpu}C, mem={temp_mem}C, hw_slowdown={hw_thermal})"
            ),
            "Improve airflow, fan curve, or thermal paste before benchmarking.",
            Some(format!("gpu={temp_gpu}C mem={temp_mem}C")),
        ));
    }
}

fn check_pcie_downgrade(
    gpu: usize,
    cur_gen: &str,
    max_gen: &str,
    cur_width: &str,
    max_width: &str,
    out: &mut Vec<PitfallFinding>,
) {
    let cg = cur_gen.parse::<u32>().ok();
    let mg = max_gen.parse::<u32>().ok();
    let cw = cur_width.parse::<u32>().ok();
    let mw = max_width.parse::<u32>().ok();

    let gen_down = matches!((cg, mg), (Some(c), Some(m)) if c < m);
    let width_down = matches!((cw, mw), (Some(c), Some(m)) if c < m);

    if gen_down || width_down {
        let measured = format!("Gen{cur_gen} x{cur_width} (max Gen{max_gen} x{max_width})");
        out.push(PitfallFinding::new(
            format!("nvidia-gpu{gpu}-pcie-downgrade"),
            Severity::Warn,
            "pcie",
            format!("GPU {gpu} PCIe link downgraded: {measured}"),
            "Check physical PCIe slot, BIOS bifurcation, or riser link stability.",
            Some(measured),
        ));
    }
}

/// Invoke `nvidia-smi` and parse pitfalls; returns empty `Vec` if absent (`FALSIFY-CGP-012`).
pub fn collect() -> Vec<PitfallFinding> {
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            &format!("--query-gpu={NVIDIA_SMI_QUERY}"),
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_smi_csv(&stdout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_nvidia_p2_thermal_and_pcie_pitfalls() {
        let csv = "P2, 9501, 10501, Active, Not Active, 85, 98, 3, 4, 8, 16\n";
        let findings = parse_nvidia_smi_csv(csv);
        let ids: Vec<&str> = findings.iter().map(|f| f.id.as_str()).collect();
        assert!(ids.contains(&"nvidia-gpu0-p2-mem-clamp"));
        assert!(ids.contains(&"nvidia-gpu0-sw-power-cap"));
        assert!(ids.contains(&"nvidia-gpu0-thermal"));
        assert!(ids.contains(&"nvidia-gpu0-pcie-downgrade"));
    }

    #[test]
    fn test_parse_nvidia_healthy_emits_no_warnings() {
        let csv = "P0, 10501, 10501, Not Active, Not Active, 52, [N/A], 4, 4, 16, 16\n";
        let findings = parse_nvidia_smi_csv(csv);
        assert!(findings.is_empty());
    }

    #[test]
    fn test_parse_nvidia_hw_thermal_critical() {
        let csv = "P0, 10501, 10501, Not Active, Active, 90, 102, 4, 4, 16, 16\n";
        let findings = parse_nvidia_smi_csv(csv);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].severity, Severity::Critical);
    }
}
