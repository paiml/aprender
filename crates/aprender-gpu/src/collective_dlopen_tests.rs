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
    std::fs::write(tmp.join("libnccl.so"), b"").expect("write unversioned nccl");
    std::fs::write(tmp.join("librccl.so.1"), b"").expect("write rccl");
    std::fs::write(tmp.join("librccl.so"), b"").expect("write unversioned rccl");

    let nccl = probe_collective_library(&[absent.as_path(), tmp.as_path()], true);
    let nccl_first = probe_collective_library(&[tmp.as_path(), absent.as_path()], true);
    let rccl = probe_collective_library(&[absent.as_path(), tmp.as_path()], false);
    // Fallback to second vendor when preferred soname is absent
    let only_rccl = std::env::temp_dir().join(format!("mhw-dist-03-rccl-{}", std::process::id()));
    std::fs::create_dir_all(&only_rccl).expect("create rccl dir");
    std::fs::write(only_rccl.join("librccl.so"), b"").expect("write librccl.so");
    let fallback_rccl = probe_collective_library(&[only_rccl.as_path()], true);
    // Unversioned libnccl.so fallback when libnccl.so.2 is absent
    let only_nccl = std::env::temp_dir().join(format!("mhw-dist-03-nccl-{}", std::process::id()));
    std::fs::create_dir_all(&only_nccl).expect("create nccl dir");
    std::fs::write(only_nccl.join("libnccl.so"), b"").expect("write libnccl.so");
    let unversioned_nccl = probe_collective_library(&[only_nccl.as_path()], true);
    // Directory named libnccl.so.2 must NOT match (kills is_file() -> exists())
    let dir_fake = std::env::temp_dir().join(format!("mhw-dist-03-dirfake-{}", std::process::id()));
    std::fs::create_dir_all(dir_fake.join("libnccl.so.2")).expect("mkdir fake nccl");
    assert!(matches!(
        probe_collective_library(&[dir_fake.as_path()], true),
        CollectiveProbe::NotAvailable { .. }
    ));
    let _ = std::fs::remove_dir_all(&dir_fake);
    let _ = std::fs::remove_dir_all(&only_nccl);
    let _ = std::fs::remove_dir_all(&only_rccl);
    let _ = std::fs::remove_dir_all(&tmp);

    assert!(matches!(
        unversioned_nccl,
        CollectiveProbe::Available {
            vendor: CollectiveVendor::Nccl,
            ref lib_path,
        } if lib_path.ends_with("libnccl.so")
    ));

    assert!(matches!(
        fallback_rccl,
        CollectiveProbe::Available {
            vendor: CollectiveVendor::Rccl,
            ..
        }
    ));

    assert_eq!(nccl_first, nccl);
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
    // Non-divisible sizes: floor(2 * 2 * 10 / 3) = 13 and floor(2 * 1 * 1 / 2) = 1
    // (kills div-before-mul truncation and u128 arithmetic regressions)
    assert_eq!(
        ring_allreduce_bytes_per_rank(3, 10).expect("3 GPUs, 10B"),
        13
    );
    assert_eq!(ring_allreduce_bytes_per_rank(2, 1).expect("2 GPUs, 1B"), 1);
    assert!(ring_allreduce_bytes_per_rank(1, 8192).is_err());
    assert!(ring_allreduce_bytes_per_rank(2, 0).is_err());
    // 2 * (3/4) * u64::MAX > u64::MAX and (usize::MAX, u64::MAX) overflow checked_mul -> Err
    assert!(ring_allreduce_bytes_per_rank(4, u64::MAX).is_err());
    assert!(ring_allreduce_bytes_per_rank(usize::MAX, u64::MAX).is_err());
}
