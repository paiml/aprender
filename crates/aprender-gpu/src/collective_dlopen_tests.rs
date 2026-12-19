//! MHW-DIST-03 unit tests: zero-SDK NCCL/RCCL soname probe & Ring AllReduce byte accounting.

use super::{
    probe_collective_library, ring_allreduce_bytes_per_rank, CollectiveProbe, CollectiveVendor,
};

#[test]
fn mhw_dist_03_probes_nccl_and_rccl_in_preference_order() {
    let absent = std::env::temp_dir().join("mhw-dist-03-absent");
    assert!(matches!(
        probe_collective_library(&[absent.as_path()], true),
        CollectiveProbe::NotAvailable { .. }
    ));

    let tmp = std::env::temp_dir().join(format!("mhw-dist-03-probe-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("create probe dir");
    std::fs::write(tmp.join("libnccl.so.2"), b"").expect("write nccl");
    std::fs::write(tmp.join("librccl.so.1"), b"").expect("write rccl");

    let nccl = probe_collective_library(&[tmp.as_path()], true);
    let rccl = probe_collective_library(&[tmp.as_path()], false);
    // Fallback to second vendor when preferred soname is absent
    let only_rccl = std::env::temp_dir().join(format!("mhw-dist-03-rccl-{}", std::process::id()));
    std::fs::create_dir_all(&only_rccl).expect("create rccl dir");
    std::fs::write(only_rccl.join("librccl.so"), b"").expect("write librccl.so");
    let fallback_rccl = probe_collective_library(&[only_rccl.as_path()], true);
    // Directory named libnccl.so.2 must NOT match (kills is_file() -> exists())
    let dir_fake = std::env::temp_dir().join(format!("mhw-dist-03-dirfake-{}", std::process::id()));
    std::fs::create_dir_all(dir_fake.join("libnccl.so.2")).expect("mkdir fake nccl");
    assert!(matches!(
        probe_collective_library(&[dir_fake.as_path()], true),
        CollectiveProbe::NotAvailable { .. }
    ));
    let _ = std::fs::remove_dir_all(&dir_fake);
    let _ = std::fs::remove_dir_all(&only_rccl);
    let _ = std::fs::remove_dir_all(&tmp);

    assert!(matches!(
        fallback_rccl,
        CollectiveProbe::Available {
            vendor: CollectiveVendor::Rccl,
            ..
        }
    ));

    match nccl {
        CollectiveProbe::Available { vendor, lib_path } => {
            assert_eq!(vendor, CollectiveVendor::Nccl);
            assert!(lib_path.ends_with("libnccl.so.2"));
        }
        other => panic!("expected Nccl, got {other:?}"),
    }
    match rccl {
        CollectiveProbe::Available { vendor, lib_path } => {
            assert_eq!(vendor, CollectiveVendor::Rccl);
            assert!(lib_path.ends_with("librccl.so.1"));
        }
        other => panic!("expected Rccl, got {other:?}"),
    }
}

#[test]
fn mhw_dist_03_ring_allreduce_bytes_formula() {
    // 2 GPUs, 8 KiB bf16 activation -> 2 * (1/2) * 8192 = 8192 B/rank
    assert_eq!(
        ring_allreduce_bytes_per_rank(2, 8192).expect("2 GPUs"),
        8192
    );
    // 4 GPUs, 8 KiB -> 2 * (3/4) * 8192 = 12288 B/rank
    assert_eq!(
        ring_allreduce_bytes_per_rank(4, 8192).expect("4 GPUs"),
        12288
    );
    assert!(ring_allreduce_bytes_per_rank(1, 8192).is_err());
    assert!(ring_allreduce_bytes_per_rank(2, 0).is_err());
    // 2 * (3/4) * u64::MAX > u64::MAX -> must fail closed on overflow
    assert!(ring_allreduce_bytes_per_rank(4, u64::MAX).is_err());
}
