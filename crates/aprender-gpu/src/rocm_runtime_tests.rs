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

    // Pin PID-qualified temp path (kills pid removal from tmp name)
    let tmp_for_key = cache.temp_path(&key);
    assert!(tmp_for_key
        .to_string_lossy()
        .ends_with(&format!(".tmp.{}", std::process::id())));

    // Blocking tmp path with a directory must fail closed without creating final file (kills direct fs::write)
    let key_tmp = RocmHsacoCacheKey::new("gfx1100", 60201, &sha).expect("key_tmp");
    std::fs::create_dir_all(cache.temp_path(&key_tmp)).expect("mkdir blocking tmp");
    assert!(cache
        .load_or_compile(&key_tmp, || Ok(payload.clone()))
        .is_err());
    assert!(!key_tmp.cache_path(&dir).exists());

    // Blocking final path with a directory must fail closed on rename (kills dropped rename Result)
    let key_ren = RocmHsacoCacheKey::new("gfx1100", 60202, &sha).expect("key_ren");
    std::fs::create_dir_all(key_ren.cache_path(&dir)).expect("mkdir blocking final");
    assert!(cache
        .load_or_compile(&key_ren, || Ok(payload.clone()))
        .is_err());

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
