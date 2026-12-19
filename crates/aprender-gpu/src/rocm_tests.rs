//! MHW-ROCM-01 unit tests: Wave32/64 classification, HSACO cache key, and zero-SDK soname probe.

use super::{probe_rocm_sonames, RocmHsacoCacheKey, RocmRuntimeProbe, RocmWavefront};
use std::path::Path;

#[test]
fn mhw_rocm_01_wavefront_classification_cdna_vs_rdna() {
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx90a:sramecc+:xnack-").expect("gfx90a"),
        RocmWavefront::Wave64
    );
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx942").expect("gfx942"),
        RocmWavefront::Wave64
    );
    assert_eq!(RocmWavefront::Wave64.lanes(), 64);

    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx1030").expect("gfx1030"),
        RocmWavefront::Wave32
    );
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx1100").expect("gfx1100"),
        RocmWavefront::Wave32
    );
    assert_eq!(
        RocmWavefront::for_gcn_arch("gfx1201").expect("gfx1201"),
        RocmWavefront::Wave32
    );
    assert_eq!(RocmWavefront::Wave32.lanes(), 32);

    assert!(RocmWavefront::for_gcn_arch("sm_89").is_err());
    assert!(RocmWavefront::for_gcn_arch("gfx1").is_err());
    assert!(RocmWavefront::for_gcn_arch("gfx13").is_err());
    assert!(RocmWavefront::for_gcn_arch("").is_err());
    // Path traversal attempts must fail closed
    assert!(RocmWavefront::for_gcn_arch("gfx9/../../evil").is_err());
    assert!(RocmWavefront::for_gcn_arch("gfx1100\\..\\evil").is_err());
}

#[test]
fn mhw_rocm_01_hsaco_cache_key_and_offload_arch() {
    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let key = RocmHsacoCacheKey::new(" gfx1100 :xnack-", 60_241_133, sha).expect("valid key");
    assert_eq!(key.gcn_arch(), "gfx1100");
    assert_eq!(key.hip_runtime_version(), 60_241_133);
    assert_eq!(key.source_sha256(), sha);
    assert_eq!(key.offload_arch_flag(), "--offload-arch=gfx1100");
    assert_eq!(
        key.cache_path(Path::new("/cache")),
        Path::new("/cache/gfx1100-hip60241133-0123456789abcdef.hsaco")
    );
    assert!(RocmHsacoCacheKey::new("gfx1100", 1, sha).is_ok());
    assert!(RocmHsacoCacheKey::new("gfx1100", 0, sha).is_err());
    assert!(RocmHsacoCacheKey::new("gfx1100", -1, sha).is_err());
    assert!(RocmHsacoCacheKey::new("gfx1100", 60_241_133, &sha[..63]).is_err());
    let sha65 = format!("{sha}a");
    assert!(RocmHsacoCacheKey::new("gfx1100", 60_241_133, &sha65).is_err());
    let non_hex = format!("g{}", &sha[1..]);
    assert!(RocmHsacoCacheKey::new("gfx1100", 60_241_133, &non_hex).is_err());
    let upper = "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef";
    assert!(RocmHsacoCacheKey::new("gfx1100", 60_241_133, upper).is_err());
    assert!(RocmHsacoCacheKey::new("gfx9/../../evil", 60_241_133, sha).is_err());
}

#[test]
fn mhw_rocm_01_soname_probe_prefers_v6_over_v5_and_fails_closed_when_absent() {
    let empty_dir = std::env::temp_dir().join("mhw-rocm-01-absent-dir");
    assert!(matches!(
        probe_rocm_sonames(&[empty_dir.as_path()]),
        RocmRuntimeProbe::NotAvailable { .. }
    ));

    let tmp = std::env::temp_dir().join(format!("mhw-rocm-01-probe-{}", std::process::id()));
    let tmp2 = std::env::temp_dir().join(format!("mhw-rocm-01-probe2-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("create probe dir");
    std::fs::create_dir_all(&tmp2).expect("create probe dir 2");
    std::fs::write(tmp.join("libamdhip64.so.5"), b"").expect("write hip5");
    std::fs::write(tmp2.join("libamdhip64.so.6"), b"").expect("write hip6");
    std::fs::write(tmp2.join("libhiprtc.so.5"), b"").expect("write hiprtc5");

    let probe = probe_rocm_sonames(&[tmp.as_path(), tmp2.as_path()]);
    // Directory with soname must NOT count as a regular file (kills is_file() -> exists())
    let dir_fake = std::env::temp_dir().join(format!("mhw-rocm-01-dirfake-{}", std::process::id()));
    std::fs::create_dir_all(dir_fake.join("libamdhip64.so.6")).expect("mkdir fake hip");
    std::fs::create_dir_all(dir_fake.join("libhiprtc.so.6")).expect("mkdir fake hiprtc");
    assert!(matches!(
        probe_rocm_sonames(&[dir_fake.as_path()]),
        RocmRuntimeProbe::NotAvailable { .. }
    ));
    let _ = std::fs::remove_dir_all(&dir_fake);
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&tmp2);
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
