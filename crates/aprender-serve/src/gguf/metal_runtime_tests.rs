//! MHW-METAL-03 unit tests: MSL manifest completeness, SIMD-32 alignment & command batch validation.

use super::{
    metal_kernel_manifest, validate_metal_manifest, MetalCommandBatch, MetalDispatchOp,
    MetalKernelEntry, APPLE_SIMD_WIDTH,
};

#[test]
fn mhw_metal_03_manifest_validates_all_7_msl_kernels_and_rejects_bad_entries() {
    let manifest = metal_kernel_manifest();
    assert_eq!(manifest.len(), 7);
    assert_eq!(APPLE_SIMD_WIDTH, 32);
    validate_metal_manifest(&manifest).expect("built-in 7-kernel MSL manifest must validate");

    // Verify all 7 distinct kernel symbols are present
    let symbols: Vec<&str> = manifest.iter().map(|e| e.symbol).collect();
    assert_eq!(
        symbols,
        vec![
            "q4k_gemv_simd",
            "q8_0_gemv_simd",
            "rms_norm_simd",
            "rope_apply",
            "swiglu_mul",
            "gdn_recurrent_step",
            "moe_weighted_accum",
        ]
    );

    // Fail-closed: empty manifest, empty symbol, missing declaration, zero or unaligned tg_x
    assert!(validate_metal_manifest(&[]).is_err());
    assert!(validate_metal_manifest(&[MetalKernelEntry {
        symbol: "",
        source: "kernel void x()",
        threads_per_tg_x: 32,
    }])
    .is_err());
    assert!(validate_metal_manifest(&[MetalKernelEntry {
        symbol: "missing_fn",
        source: "kernel void other()",
        threads_per_tg_x: 32,
    }])
    .is_err());
    assert!(validate_metal_manifest(&[MetalKernelEntry {
        symbol: "x",
        source: "kernel void x()",
        threads_per_tg_x: 0,
    }])
    .is_err());
    assert!(validate_metal_manifest(&[MetalKernelEntry {
        symbol: "x",
        source: "kernel void x()",
        threads_per_tg_x: 48,
    }])
    .is_err());
    // Exact symbol token boundary: prefix match `foo_kernel_extra` must NOT match `foo_kernel`.
    assert!(validate_metal_manifest(&[MetalKernelEntry {
        symbol: "foo_kernel",
        source: "kernel void foo_kernel_extra(device float* a [[buffer(0)]]) {}",
        threads_per_tg_x: 32,
    }])
    .is_err());
    // Second occurrence after a prefix match must still validate cleanly.
    validate_metal_manifest(&[MetalKernelEntry {
        symbol: "foo_kernel",
        source: "kernel void foo_kernel_extra() {}\nkernel void foo_kernel(device float* a) {}",
        threads_per_tg_x: 32,
    }])
    .expect("exact symbol after prefix match must validate");
    // Preceding identifier byte (`xkernel`, UTF-8 >= 0x80), comments (`//`, `/* */`, spliced `// \`, `/\\\n/`), and string literals must fail.
    for bad_src in [
        "xkernel void rope_apply(device float* a) {}",
        "\u{00e9}kernel void rope_apply(device float* a) {}",
        "// kernel void rope_apply(device float* a) {}",
        "/* kernel void rope_apply(device float* a) {} */",
        "// note \\\nkernel void rope_apply(device float* a) {}",
        "// note \\ \nkernel void rope_apply(device float* a) {}",
        "/\\\n/ kernel void rope_apply(device float* a) {}",
        "constant char* s = \"kernel void rope_apply(device float* a)\";",
    ] {
        assert!(
            validate_metal_manifest(&[MetalKernelEntry {
                symbol: "rope_apply",
                source: bad_src,
                threads_per_tg_x: 32,
            }])
            .is_err(),
            "{bad_src:?} must be rejected"
        );
    }
    // Char literal containing `"` must NOT eat a following valid kernel declaration,
    // and a commented/missing symbol after `char a = '"';` must still be Err.
    validate_metal_manifest(&[MetalKernelEntry {
        symbol: "rope_apply",
        source: "constant char q = '\"'; kernel void rope_apply(device float* a) {}",
        threads_per_tg_x: 32,
    }])
    .expect("char literal quote must not break valid kernel declaration");
    assert!(validate_metal_manifest(&[MetalKernelEntry {
        symbol: "fake",
        source: "char a = '\"';\n// kernel void fake(device float* a) {}",
        threads_per_tg_x: 32,
    }])
    .is_err());

    // Unclosed apostrophe in `#warning don't` must end at newline and NOT close inside a comment.
    assert!(validate_metal_manifest(&[MetalKernelEntry {
        symbol: "rope_apply",
        source: "#warning don't\n// ' kernel void rope_apply(device float* a) {}",
        threads_per_tg_x: 32,
    }])
    .is_err());
    validate_metal_manifest(&[MetalKernelEntry {
        symbol: "rope_apply",
        source: "#warning don't\n// '\nkernel void rope_apply(device float* a) {}",
        threads_per_tg_x: 32,
    }])
    .expect("apostrophe on previous line must terminate at newline");
}

#[test]
fn mhw_metal_03_command_batch_validates_dims_and_simd32_alignment() {
    let valid = vec![
        MetalDispatchOp {
            symbol: "rms_norm_simd",
            threadgroups: (1, 1, 1),
            threads_per_tg: (256, 1, 1),
        },
        MetalDispatchOp {
            symbol: "gdn_recurrent_step",
            threadgroups: (2, 16, 1),
            threads_per_tg: (64, 1, 1),
        },
    ];
    let batch = MetalCommandBatch::build(valid.clone()).expect("valid batch");
    assert_eq!(batch.ops(), valid.as_slice());

    // Fail-closed: empty batch, empty symbol, every zero grid/tg dim, and unaligned tg_x
    assert!(MetalCommandBatch::build(Vec::new()).is_err());
    for bad in [
        MetalDispatchOp {
            symbol: "",
            threadgroups: (1, 1, 1),
            threads_per_tg: (32, 1, 1),
        },
        MetalDispatchOp {
            symbol: "k",
            threadgroups: (0, 1, 1),
            threads_per_tg: (32, 1, 1),
        },
        MetalDispatchOp {
            symbol: "k",
            threadgroups: (1, 0, 1),
            threads_per_tg: (32, 1, 1),
        },
        MetalDispatchOp {
            symbol: "k",
            threadgroups: (1, 1, 0),
            threads_per_tg: (32, 1, 1),
        },
        MetalDispatchOp {
            symbol: "k",
            threadgroups: (1, 1, 1),
            threads_per_tg: (0, 1, 1),
        },
        MetalDispatchOp {
            symbol: "k",
            threadgroups: (1, 1, 1),
            threads_per_tg: (32, 0, 1),
        },
        MetalDispatchOp {
            symbol: "k",
            threadgroups: (1, 1, 1),
            threads_per_tg: (32, 1, 0),
        },
        MetalDispatchOp {
            symbol: "k",
            threadgroups: (1, 1, 1),
            threads_per_tg: (48, 1, 1),
        },
    ] {
        assert!(MetalCommandBatch::build(vec![bad]).is_err());
    }
}
