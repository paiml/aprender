//! MHW-ROCM-01 unit tests: Wave32/64 classification, HSACO cache key, and zero-SDK soname probe.

use super::{probe_rocm_sonames, RocmHsacoCacheKey, RocmRuntimeProbe, RocmWavefront};
use std::path::Path;

#[test]
fn mhw_rocm_01_wavefront_classification_cdna_vs_rdna() {
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx90a:sramecc+:xnack-").unwrap(),
        RocmWavefront::Wave64
    );
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx942").unwrap(),
        RocmWavefront::Wave64
    );
    assert_eq!(RocmWavefront::Wave64.lanes(), 64);

    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx1030").unwrap(),
        RocmWavefront::Wave32
    );
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx1100").unwrap(),
        RocmWavefront::Wave32
    );
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx1201").unwrap(),
        RocmWavefront::Wave32
    );
    assert_eq!(RocmWavefront::Wave32.lanes(), 32);

    assert!(RocmWavefront::for_gcn_arch("sm_89").is_err());
    assert!(RocmWavefront::for_gcn_arch("").is_err());
}

#[test]
fn mhw_rocm_01_hsaco_cache_key_and_offload_arch() {
    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let key = RocmHsacoCacheKey::new("gfx1100:xnack-", 60241133, sha).unwrap();
    assert_eq!(key.offload_arch_flag(), "--offload-arch=gfx1100");
    assert_eq!(
        key.cache_path(Path::new("/cache")),
        Path::new("/cache/gfx1100-hip60241133-0123456789abcdef.hsaco")
    );
    // Reject bad sha or non-positive runtime version
    assert!(RocmHsacoCacheKey::new("gfx1100", 0, sha).is_err());
    assert!(RocmHsacoCacheKey::new("gfx1100", 60241133, "short").is_err());
}

#[test]
fn mhw_rocm_01_soname_probe_prefers_v6_over_v5_and_fails_closed_when_absent() {
    let empty_dir = std::env::temp_dir().join("mhw-rocm-01-absent-dir");
    assert!(matches!(
        probe_rocm_sonames(&[empty_dir.as_path()]),
        RocmRuntimeProbe::NotAvailable { .. }
    ));

    let tmp = std::env::temp_dir().join(format!("mhw-rocm-01-probe-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("libamdhip64.so.5"), b"").unwrap();
    std::fs::write(tmp.join("libamdhip64.so.6"), b"").unwrap();
    std::fs::write(tmp.join("libhiprtc.so.5"), b"").unwrap();

    let probe = probe_rocm_sonames(&[tmp.as_path()]);
    let _ = std::fs::remove_dir_all(&tmp);
    match probe {
        RocmRuntimeProbe::Available {
            hip_lib,
            hiprtc_lib,
        } => {
            assert!(hip_lib.ends_with("libamdhip64.so.6"));
            assert!(hiprtc_lib.ends_with("libhiprtc.so.5"));
        }
        other => panic!("expected Available, got {other:?}"),
    }
}
