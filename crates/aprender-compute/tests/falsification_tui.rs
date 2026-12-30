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
fn parse_cpu_list(list: &str) -> Option<std::collections::BTreeSet<usize>> {
    let trimmed = list.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut cpus = std::collections::BTreeSet::new();
    for part in trimmed.split(',') {
        let part = part.trim();
        if let Some((start_s, end_s)) = part.split_once('-') {
            let start: usize = start_s.trim().parse().ok()?;
            let end: usize = end_s.trim().parse().ok()?;
            if end < start || end - start > 65_535 {
                return None;
            }
            cpus.extend(start..=end);
        } else {
            let cpu: usize = part.parse().ok()?;
            cpus.insert(cpu);
        }
    }
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(target_os = "linux")]
fn usable_affinity_count(allowed_list: &str, online_list: Option<&str>) -> Option<usize> {
    let allowed = parse_cpu_list(allowed_list)?;
    let count = match online_list.and_then(parse_cpu_list) {
        Some(online) => allowed.intersection(&online).count(),
        None => allowed.len(),
    };
    (count > 0).then_some(count)
}

#[cfg(target_os = "linux")]
fn affinity_cpu_count() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let allowed = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online").ok();
    usable_affinity_count(allowed, online.as_deref())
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
    let quota: u64 = quota_str.parse().ok()?;
    let period: u64 = period_str.parse().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }
    usize::try_from(quota.div_ceil(period)).ok()
}

#[cfg(target_os = "linux")]
fn parse_cgroup_v1_quota(quota_str: &str, period_str: &str) -> Option<usize> {
    let quota: i64 = quota_str.trim().parse().ok()?;
    let period: u64 = period_str.trim().parse().ok()?;
    if quota <= 0 || period == 0 {
        return None;
    }
    usize::try_from((quota as u64).div_ceil(period)).ok()
}

#[cfg(target_os = "linux")]
fn parse_cgroup_subsys(cgroup_text: &str) -> Option<(bool, String)> {
    let mut v2_path: Option<String> = None;
    for line in cgroup_text.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(_id), Some(controllers), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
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
fn parse_mountinfo_line(line: &str, is_v1: bool) -> Option<(String, String)> {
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
    matches.then(|| (mnt_root.to_string(), mnt_point.to_string()))
}

#[cfg(target_os = "linux")]
fn resolve_cgroup_dir(
    mountinfo: &str,
    is_v1: bool,
    subsys_path: &str,
) -> Option<std::path::PathBuf> {
    // Match num_cpus::MountInfo::load_cpu + Cgroup::translate: inspect only the first matching mount.
    let (mnt_root, mnt_point) =
        mountinfo.lines().find_map(|line| parse_mountinfo_line(line, is_v1))?;
    let rel = std::path::Path::new(subsys_path).strip_prefix(&mnt_root).ok()?;
    Some(std::path::Path::new(&mnt_point).join(rel))
}

#[cfg(target_os = "linux")]
fn cgroup_cpu_quota() -> Option<usize> {
    let cgroup_text = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let (is_v1, subsys_path) = parse_cgroup_subsys(&cgroup_text)?;
    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    let dir = resolve_cgroup_dir(&mountinfo, is_v1, &subsys_path)?;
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
        let affinity_cores = affinity.unwrap_or(proc_cores).min(proc_cores);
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
    assert_eq!(usable_affinity_count("0", None), Some(1));
    assert_eq!(usable_affinity_count("0-15", None), Some(16));
    assert_eq!(usable_affinity_count("8-23,32-47\n", None), Some(32));
    assert_eq!(usable_affinity_count("0,2,4-7", None), Some(6));
    assert_eq!(usable_affinity_count("0-31", Some("0-15\n")), Some(16));
    assert_eq!(usable_affinity_count("0-7", Some("0-3,8-11")), Some(4));
    assert_eq!(usable_affinity_count("", None), None);
    assert_eq!(usable_affinity_count("5-3", None), None);
    assert_eq!(usable_affinity_count(&format!("0-{}", usize::MAX), None), None);

    assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
    assert_eq!(parse_cgroup_v2_cpu_max("1600000 100000\n"), Some(16));
    assert_eq!(parse_cgroup_v2_cpu_max("150000 100000"), Some(2));
    assert_eq!(parse_cgroup_v2_cpu_max("50000 100000"), Some(1));
    assert_eq!(parse_cgroup_v2_cpu_max("0 100000"), None);
    assert_eq!(parse_cgroup_v2_cpu_max("100000 0"), None);

    assert_eq!(parse_cgroup_v1_quota("-1\n", "100000\n"), None);
    assert_eq!(parse_cgroup_v1_quota("0", "100000"), None);
    assert_eq!(parse_cgroup_v1_quota("1600000\n", "100000\n"), Some(16));
    assert_eq!(parse_cgroup_v1_quota("250000", "100000"), Some(3));
    assert_eq!(parse_cgroup_v1_quota("50000", "100000"), Some(1));
    assert_eq!(parse_cgroup_v1_quota("100000", "4294967296"), Some(1));
    assert_eq!(parse_cgroup_v1_quota("100000", "0"), None);

    let hybrid = "\nmalformed\n0::/user.slice\n4:cpu,cpuacct:/docker/abc\n";
    assert_eq!(parse_cgroup_subsys(hybrid), Some((true, "/docker/abc".into())));
    assert_eq!(parse_cgroup_subsys("0::/user.slice\n"), Some((false, "/user.slice".into())));

    let m_v1 = "32 25 0:28 /docker /sys/fs/cgroup/cpu rw,nosuid - cgroup cgroup rw,cpu,cpuacct\n";
    assert_eq!(
        resolve_cgroup_dir(m_v1, true, "/docker/abc"),
        Some(std::path::PathBuf::from("/sys/fs/cgroup/cpu/abc"))
    );
    let m_v2_first_mismatch = concat!(
        "30 25 0:26 /other /mnt/cg2 rw shared:1 master:2 - cgroup2 cgroup2 rw\n",
        "31 25 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
    );
    assert_eq!(resolve_cgroup_dir(m_v2_first_mismatch, false, "/user.slice"), None);
    let m_v2_ok = "31 25 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
    assert_eq!(
        resolve_cgroup_dir(m_v2_ok, false, "/user.slice"),
        Some(std::path::PathBuf::from("/sys/fs/cgroup/user.slice"))
    );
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
