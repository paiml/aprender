#![allow(clippy::disallowed_methods, clippy::float_cmp)]
//! TUI Compute Monitor Falsification Tests (TRUENO-SPEC-020)
//!
//! Implementation of the 100-point Popperian Falsification Suite.
//! Section 1: Hardware Detection (H001-H010)

use std::process::Command;

/// H003: CPU core count matches process-usable reality (affinity + cgroup quota)
/// Hypothesis: "CPU core count matches the logical CPUs available to this process"
/// Test: "Compare num_cpus::get() with Linux process affinity and cgroup CPU quota"
/// Falsification: "Count mismatch against sched_getaffinity / cgroup quota"
#[cfg(target_os = "linux")]
fn parse_cpu_list(list: &str) -> Option<usize> {
    let trimmed = list.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut total = 0usize;
    for part in trimmed.split(',') {
        let part = part.trim();
        if let Some((start_s, end_s)) = part.split_once('-') {
            let start: usize = start_s.trim().parse().ok()?;
            let end: usize = end_s.trim().parse().ok()?;
            if end < start {
                return None;
            }
            total = total.checked_add(end - start + 1)?;
        } else {
            let _cpu: usize = part.parse().ok()?;
            total = total.checked_add(1)?;
        }
    }
    (total > 0).then_some(total)
}

#[cfg(target_os = "linux")]
fn affinity_cpu_count() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return parse_cpu_list(rest);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn parse_cgroup_v2_cpu_max(content: &str) -> Option<usize> {
    let first = content.lines().next()?;
    let mut parts = first.split_whitespace();
    let quota_str = parts.next()?;
    if quota_str == "max" {
        return None;
    }
    let period_str = parts.next()?;
    let quota: usize = quota_str.parse().ok()?;
    let period: usize = period_str.parse().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }
    Some(quota.div_ceil(period))
}

#[cfg(target_os = "linux")]
fn parse_cgroup_v1_quota(quota_str: &str, period_str: &str) -> Option<usize> {
    let quota: i64 = quota_str.trim().parse().ok()?;
    let period: u64 = period_str.trim().parse().ok()?;
    if quota <= 0 || period == 0 {
        return None;
    }
    Some((quota as usize).div_ceil(period as usize))
}

#[cfg(target_os = "linux")]
fn parse_cgroup_subsys(cgroup_text: &str) -> Option<(bool, String)> {
    let mut v2_path: Option<String> = None;
    for line in cgroup_text.lines() {
        let mut parts = line.splitn(3, ':');
        let (_id, controllers, path) = (parts.next()?, parts.next()?, parts.next()?);
        if controllers.split(',').any(|c| c == "cpu") {
            return Some((true, path.to_string()));
        }
        if controllers.is_empty() && v2_path.is_none() {
            v2_path = Some(path.to_string());
        }
    }
    v2_path.map(|p| (false, p))
}

#[cfg(target_os = "linux")]
fn parse_mountinfo_line(line: &str, is_v1: bool, subsys_path: &str) -> Option<std::path::PathBuf> {
    let (pre, post) = line.split_once(" - ")?;
    let mut pre_fields = pre.split(' ');
    let mnt_root = pre_fields.nth(3)?;
    let mnt_point = pre_fields.next()?;
    let mut post_fields = post.split(' ');
    let fs_type = post_fields.next()?;
    let super_opts = post_fields.nth(1).unwrap_or("");
    let matches = if is_v1 {
        fs_type == "cgroup" && super_opts.split(',').any(|o| o == "cpu")
    } else {
        fs_type == "cgroup2"
    };
    if !matches {
        return None;
    }
    let rel = std::path::Path::new(subsys_path).strip_prefix(mnt_root).ok()?;
    Some(std::path::Path::new(mnt_point).join(rel))
}

#[cfg(target_os = "linux")]
fn cgroup_cpu_quota() -> Option<usize> {
    let cgroup_text = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let (is_v1, subsys_path) = parse_cgroup_subsys(&cgroup_text)?;
    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    let dir = mountinfo.lines().find_map(|line| parse_mountinfo_line(line, is_v1, &subsys_path))?;
    if is_v1 {
        let q = std::fs::read_to_string(dir.join("cpu.cfs_quota_us")).ok()?;
        let p = std::fs::read_to_string(dir.join("cpu.cfs_period_us")).ok()?;
        parse_cgroup_v1_quota(&q, &p)
    } else {
        let max = std::fs::read_to_string(dir.join("cpu.max")).ok()?;
        parse_cgroup_v2_cpu_max(&max)
    }
}

#[test]
fn test_h003_cpu_core_count() {
    let detected_cores = num_cpus::get();

    // Linux-specific verification against process affinity + cgroup CPU quota
    #[cfg(target_os = "linux")]
    {
        let output = Command::new("grep")
            .args(["-c", "^processor", "/proc/cpuinfo"])
            .output()
            .expect("Failed to execute grep");

        let proc_string = String::from_utf8(output.stdout).expect("Invalid UTF-8");
        let proc_cores: usize = proc_string.trim().parse().expect("Failed to parse core count");

        let affinity = affinity_cpu_count();
        let quota = cgroup_cpu_quota();
        let affinity_cores = affinity.unwrap_or(proc_cores);
        let expected_cores = match quota {
            Some(q) if q > 0 => affinity_cores.min(q),
            _ => affinity_cores,
        };

        assert!(
            detected_cores >= 1 && detected_cores <= proc_cores,
            "H003 FALSIFIED: num_cpus ({detected_cores}) out of [1, {proc_cores}]"
        );
        assert_eq!(
            detected_cores, expected_cores,
            "H003 FALSIFIED: num_cpus ({detected_cores}) != usable CPUs ({expected_cores}; affinity={affinity:?}, cgroup_quota={quota:?}, /proc/cpuinfo={proc_cores})"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn test_h003_cpu_limit_parsers() {
    assert_eq!(parse_cpu_list("0"), Some(1));
    assert_eq!(parse_cpu_list("0-15"), Some(16));
    assert_eq!(parse_cpu_list("8-23,32-47\n"), Some(32));
    assert_eq!(parse_cpu_list("0,2,4-7"), Some(6));
    assert_eq!(parse_cpu_list(""), None);
    assert_eq!(parse_cpu_list("5-3"), None);

    assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
    assert_eq!(parse_cgroup_v2_cpu_max("1600000 100000\n"), Some(16));
    assert_eq!(parse_cgroup_v2_cpu_max("150000 100000"), Some(2));
    assert_eq!(parse_cgroup_v2_cpu_max("0 100000"), None);
    assert_eq!(parse_cgroup_v2_cpu_max("100000 0"), None);

    assert_eq!(parse_cgroup_v1_quota("-1\n", "100000\n"), None);
    assert_eq!(parse_cgroup_v1_quota("0", "100000"), None);
    assert_eq!(parse_cgroup_v1_quota("1600000\n", "100000\n"), Some(16));
    assert_eq!(parse_cgroup_v1_quota("250000", "100000"), Some(3));
    assert_eq!(parse_cgroup_v1_quota("100000", "0"), None);
}

/// H009: Unified device trait works for all backends (Mocked for CI)
/// Hypothesis: "Unified device trait works for all backends"
/// Test: "Call all ComputeDevice methods on CPU/NVIDIA/AMD"
#[test]
fn test_h009_unified_device_trait_structure() {
    // This test verifies the trait definition exists and is implementable
    // We define a MockDevice to prove the trait is sound

    use anyhow::Result;
    use trueno::monitor::{ComputeDevice, DeviceId, DeviceType};

    struct MockCpu;
    impl ComputeDevice for MockCpu {
        fn device_id(&self) -> DeviceId {
            DeviceId(0)
        }
        fn device_name(&self) -> &'static str {
            "Mock CPU"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }

        fn compute_utilization(&self) -> Result<f64> {
            Ok(0.5)
        }
        fn compute_clock_mhz(&self) -> Result<u32> {
            Ok(3000)
        }
        fn compute_temperature_c(&self) -> Result<f64> {
            Ok(45.0)
        }
        fn compute_power_watts(&self) -> Result<f64> {
            Ok(65.0)
        }
        fn compute_power_limit_watts(&self) -> Result<f64> {
            Ok(105.0)
        }

        fn memory_used_bytes(&self) -> Result<u64> {
            Ok(1024)
        }
        fn memory_total_bytes(&self) -> Result<u64> {
            Ok(2048)
        }
        fn memory_bandwidth_gbps(&self) -> Result<f64> {
            Ok(50.0)
        }

        fn sm_count(&self) -> u32 {
            8
        }
        fn active_sm_count(&self) -> Result<u32> {
            Ok(4)
        }

        fn pcie_tx_bytes_per_sec(&self) -> Result<u64> {
            Ok(0)
        }
        fn pcie_rx_bytes_per_sec(&self) -> Result<u64> {
            Ok(0)
        }
        fn pcie_generation(&self) -> u8 {
            0
        }
        fn pcie_width(&self) -> u8 {
            0
        }
    }

    let device = MockCpu;
    assert_eq!(device.device_name(), "Mock CPU");
    assert!(device.compute_utilization().is_ok());
}
