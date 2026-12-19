//! MHW-ROCM-03 unit tests: atomic HSACO disk cache & Wave32/Wave64 decode graph plan validation.

use std::path::PathBuf;

use super::{HsacoDiskCache, RocmDecodeGraphPlan, RocmGraphKernelNode};
use crate::rocm::{RocmHsacoCacheKey, RocmWavefront};

#[test]
fn mhw_rocm_03_hsaco_disk_cache_miss_hit_empty_and_traversal_guards() {
    // Reject empty and parent-dir traversal cache_dir
    assert!(HsacoDiskCache::new(PathBuf::new()).is_err());
    assert!(HsacoDiskCache::new(PathBuf::from("/tmp/rocm/../evil")).is_err());

    let dir = std::env::temp_dir().join(format!("mhw-rocm-03-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = HsacoDiskCache::new(dir.clone()).expect("valid cache dir");
    assert_eq!(cache.cache_dir(), dir.as_path());

    let sha = "a".repeat(64);
    let key = RocmHsacoCacheKey::new("gfx1100", 60200, &sha).expect("valid key");

    // Empty compiler output fails closed without writing a cache file
    assert!(cache.load_or_compile(&key, || Ok(Vec::new())).is_err());
    assert!(!key.cache_path(&dir).exists());

    // First compile -> cache miss (hit=false), writes atomic HSACO file
    let payload = b"\x7fELFhsaco-gfx1100-payload".to_vec();
    let (got1, hit1) = cache
        .load_or_compile(&key, || Ok(payload.clone()))
        .expect("miss compile");
    assert!(!hit1);
    assert_eq!(got1, payload);
    assert!(key.cache_path(&dir).is_file());

    // Second call -> cache hit (hit=true), compiler closure MUST NOT run
    let (got2, hit2) = cache
        .load_or_compile(&key, || Err("compiler must not run on cache hit".into()))
        .expect("cache hit");
    assert!(hit2);
    assert_eq!(got2, payload);

    // Zero-byte corrupted cache file triggers recompile instead of returning empty bytes
    std::fs::write(key.cache_path(&dir), b"").expect("truncate cache file");
    let (got3, hit3) = cache
        .load_or_compile(&key, || Ok(payload.clone()))
        .expect("recompile after zero-byte cache");
    assert!(!hit3);
    assert_eq!(got3, payload);

    // Pin PID-qualified unique per-call temp paths (kills pid/seq removal)
    let tmp1 = cache.temp_path(&key);
    let tmp2 = cache.temp_path(&key);
    assert_ne!(tmp1, tmp2);
    assert!(tmp1
        .to_string_lossy()
        .contains(&format!(".tmp.{}.", std::process::id())));

    // Two concurrent threads compiling the same key must both succeed with full payload
    let key_race = RocmHsacoCacheKey::new("gfx1100", 60201, &sha).expect("key_race");
    let c1 = cache.clone();
    let k1 = key_race.clone();
    let p1 = payload.clone();
    let t1 = std::thread::spawn(move || c1.load_or_compile(&k1, || Ok(p1)));
    let (r2, _) = cache
        .load_or_compile(&key_race, || Ok(payload.clone()))
        .expect("thread 2 compile");
    let (r1, _) = t1.join().expect("thread 1 join").expect("thread 1 compile");
    assert_eq!(r1, payload);
    assert_eq!(r2, payload);

    // Blocking final path with a directory fails closed on std::fs::read (EISDIR at any UID incl. root,
    // killing unwrap_or_default on read) without leaving orphan tmp
    let key_ren = RocmHsacoCacheKey::new("gfx1100", 60202, &sha).expect("key_ren");
    std::fs::create_dir_all(key_ren.cache_path(&dir)).expect("mkdir blocking final");
    let rd_err = cache
        .load_or_compile(&key_ren, || Ok(payload.clone()))
        .expect_err("dir at cache path must fail read");
    assert!(rd_err.contains("read failed"), "got: {rd_err}");
    let has_tmp = std::fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
    assert!(!has_tmp, "orphan tmp file left after read failure");

    // Blocking tmp path with a directory fails closed without creating final file (kills direct fs::write)
    let key_tmp = RocmHsacoCacheKey::new("gfx1100", 60203, &sha).expect("key_tmp");
    let blocking_tmp = dir.join("blocking-tmp-dir");
    std::fs::create_dir_all(&blocking_tmp).expect("mkdir blocking tmp");
    assert!(cache
        .load_or_compile_with_tmp(&key_tmp, &blocking_tmp, || Ok(payload.clone()))
        .is_err());
    assert!(!key_tmp.cache_path(&dir).exists());

    // Create final dir inside compile() so read check passes (miss) and rename fails closed + cleans tmp
    let key_ren2 = RocmHsacoCacheKey::new("gfx1100", 60204, &sha).expect("key_ren2");
    let ren_path = key_ren2.cache_path(&dir);
    let ren_err = cache
        .load_or_compile(&key_ren2, || {
            std::fs::create_dir_all(&ren_path).expect("mkdir race dir");
            Ok(payload.clone())
        })
        .expect_err("dir created before rename must fail atomic rename");
    assert!(ren_err.contains("atomic rename failed"), "got: {ren_err}");
    let has_tmp2 = std::fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
    assert!(!has_tmp2, "orphan tmp file left after rename failure");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mhw_rocm_03_decode_graph_plan_enforces_wave32_wave64_and_nonzero_dims() {
    let valid_nodes = vec![
        RocmGraphKernelNode {
            symbol: "apr_rms_norm_hip",
            grid: (1, 1, 1),
            block: (64, 1, 1),
        },
        RocmGraphKernelNode {
            symbol: "apr_q4k_gemv_hip",
            grid: (64, 1, 1),
            block: (256, 1, 1),
        },
    ];
    let g64 = RocmDecodeGraphPlan::build(RocmWavefront::Wave64, valid_nodes.clone())
        .expect("wave64 valid graph");
    assert_eq!(g64.wavefront(), RocmWavefront::Wave64);
    assert_eq!(g64.nodes(), valid_nodes.as_slice());

    // Wave32 accepts block_x = 32; Wave64 rejects block_x = 32
    let w32_node = vec![RocmGraphKernelNode {
        symbol: "apr_swiglu_hip",
        grid: (4, 1, 1),
        block: (32, 1, 1),
    }];
    assert!(RocmDecodeGraphPlan::build(RocmWavefront::Wave32, w32_node.clone()).is_ok());
    assert!(RocmDecodeGraphPlan::build(RocmWavefront::Wave64, w32_node).is_err());

    // Fail-closed: empty nodes, empty symbol, and every zero grid/block dim
    assert!(RocmDecodeGraphPlan::build(RocmWavefront::Wave32, Vec::new()).is_err());
    for bad in [
        RocmGraphKernelNode {
            symbol: "",
            grid: (1, 1, 1),
            block: (32, 1, 1),
        },
        RocmGraphKernelNode {
            symbol: "k",
            grid: (0, 1, 1),
            block: (32, 1, 1),
        },
        RocmGraphKernelNode {
            symbol: "k",
            grid: (1, 0, 1),
            block: (32, 1, 1),
        },
        RocmGraphKernelNode {
            symbol: "k",
            grid: (1, 1, 0),
            block: (32, 1, 1),
        },
        RocmGraphKernelNode {
            symbol: "k",
            grid: (1, 1, 1),
            block: (0, 1, 1),
        },
        RocmGraphKernelNode {
            symbol: "k",
            grid: (1, 1, 1),
            block: (32, 0, 1),
        },
        RocmGraphKernelNode {
            symbol: "k",
            grid: (1, 1, 1),
            block: (32, 1, 0),
        },
    ] {
        assert!(RocmDecodeGraphPlan::build(RocmWavefront::Wave32, vec![bad]).is_err());
    }
}
