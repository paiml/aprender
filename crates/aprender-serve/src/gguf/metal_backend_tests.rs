//! MHW-METAL-01 unit tests: 16 KiB page alignment, unified-memory budget, exact-fit boundaries, and overflow checks.

use super::{MetalMmapPlan, MetalTensorSlice, OwnedQuantizedModelMetal, APPLE_SILICON_PAGE_BYTES};
use crate::gguf::{ArchConstraints, GGUFConfig, OwnedQuantizedModel, OwnedQuantizedTensor};

#[test]
fn mhw_metal_01_align_up_16k_boundaries_and_overflow() {
    assert_eq!(MetalMmapPlan::align_up_16k(0), Some(0));
    assert_eq!(
        MetalMmapPlan::align_up_16k(1),
        Some(APPLE_SILICON_PAGE_BYTES)
    );
    assert_eq!(
        MetalMmapPlan::align_up_16k(APPLE_SILICON_PAGE_BYTES),
        Some(APPLE_SILICON_PAGE_BYTES)
    );
    assert_eq!(
        MetalMmapPlan::align_up_16k(APPLE_SILICON_PAGE_BYTES + 1),
        Some(2 * APPLE_SILICON_PAGE_BYTES)
    );
    // Overflow must return None, never wrap to 0
    assert_eq!(MetalMmapPlan::align_up_16k(usize::MAX), None);
    assert_eq!(MetalMmapPlan::align_up_16k(usize::MAX - 1), None);
}

#[test]
fn mhw_metal_01_valid_and_exact_fit_boundaries() {
    let slices = vec![
        MetalTensorSlice {
            name: "blk.0.attn_q.weight".into(),
            byte_offset: 0,
            byte_len: APPLE_SILICON_PAGE_BYTES,
        },
        MetalTensorSlice {
            name: "blk.0.attn_k.weight".into(),
            byte_offset: APPLE_SILICON_PAGE_BYTES,
            byte_len: APPLE_SILICON_PAGE_BYTES,
        },
    ];
    let exact_bytes = 2 * APPLE_SILICON_PAGE_BYTES;
    // Exact fit: aligned_buffer_bytes == recommended_max_working_set_bytes AND slice end == file_bytes
    let plan = MetalMmapPlan::build(0x1_0000_0000, exact_bytes, exact_bytes, slices)
        .expect("exact-fit Metal mmap plan must succeed");
    assert_eq!(plan.aligned_buffer_bytes, exact_bytes);
    assert_eq!(plan.page_count(), 2);
    assert_eq!(plan.slices.len(), 2);

    // file_bytes < aligned_buffer_bytes < working_set pins all 3 distinct fields
    let partial = MetalMmapPlan::build(0x4000, 10_000, 2 * APPLE_SILICON_PAGE_BYTES, vec![])
        .expect("partial page plan must succeed");
    assert_eq!(partial.file_bytes, 10_000);
    assert_eq!(partial.aligned_buffer_bytes, APPLE_SILICON_PAGE_BYTES);
    assert_eq!(
        partial.recommended_max_working_set_bytes,
        2 * APPLE_SILICON_PAGE_BYTES
    );

    // 1 byte over working set must fail closed
    assert!(MetalMmapPlan::build(0x1_0000_0000, exact_bytes + 1, exact_bytes, vec![]).is_err());
    // 1 byte over file_bytes on slice must fail closed
    let oob_by_one = vec![MetalTensorSlice {
        name: "oob".into(),
        byte_offset: exact_bytes,
        byte_len: 1,
    }];
    assert!(MetalMmapPlan::build(0x1_0000_0000, exact_bytes, exact_bytes, oob_by_one).is_err());
}

#[test]
fn mhw_metal_01_refuses_unaligned_overflow_and_oom() {
    assert!(MetalMmapPlan::build(0x1000, 65536, 1024 * 1024, vec![]).is_err());
    assert!(MetalMmapPlan::build(0x4000, 0, 1024 * 1024, vec![]).is_err());
    assert!(MetalMmapPlan::build(0x4000, usize::MAX - 1, 1024 * 1024, vec![]).is_err());
    assert!(MetalMmapPlan::build(0x4000, 20 * 1024 * 1024, 16 * 1024 * 1024, vec![]).is_err());
    // Budget must compare aligned_buffer_bytes (16384), not file_bytes (10000)
    assert!(MetalMmapPlan::build(0x4000, 10_000, 12_000, vec![]).is_err());
    // Slice bound must compare against file_bytes (10000), not aligned_buffer_bytes (16384)
    let past_file = vec![MetalTensorSlice {
        name: "past_file".into(),
        byte_offset: 0,
        byte_len: 12_000,
    }];
    assert!(MetalMmapPlan::build(0x4000, 10_000, APPLE_SILICON_PAGE_BYTES, past_file).is_err());
    // Slice offset + len overflow must fail closed (never wrap to 0)
    let ov_slice = vec![MetalTensorSlice {
        name: "ov".into(),
        byte_offset: usize::MAX - 1,
        byte_len: 2,
    }];
    assert!(MetalMmapPlan::build(0x4000, 65536, 1024 * 1024, ov_slice).is_err());
}

#[test]
fn mhw_metal_01_new_enforces_macos_guard() {
    let config = GGUFConfig {
        architecture: "test".to_string(),
        constraints: ArchConstraints::from_architecture("test"),
        hidden_dim: 64,
        intermediate_dim: 256,
        num_layers: 1,
        num_heads: 4,
        num_kv_heads: 4,
        vocab_size: 100,
        context_length: 2048,
        eps: 1e-5,
        rope_type: 0,
        rope_theta: 10000.0,
        explicit_head_dim: None,
        query_pre_attn_scalar: None,
        bos_token_id: None,
        eos_token_id: None,
    };
    let model = OwnedQuantizedModel {
        config,
        token_embedding: vec![],
        position_embedding: None,
        layers: vec![],
        encoder_layers: vec![],
        encoder_output_norm_weight: None,
        encoder_output_norm_bias: None,
        output_norm_weight: vec![],
        output_norm_bias: None,
        lm_head_weight: OwnedQuantizedTensor {
            data: vec![],
            in_dim: 64,
            out_dim: 100,
            qtype: 0,
        },
        lm_head_bias: None,
        #[cfg(feature = "cuda")]
        cuda_executor: None,
        #[cfg(feature = "cuda")]
        cuda_kernel_count: std::sync::atomic::AtomicU64::new(0),
        #[cfg(feature = "cuda")]
        cached_weight_names: std::sync::Mutex::new(std::collections::HashSet::new()),
    };
    let res = OwnedQuantizedModelMetal::new(model);
    #[cfg(not(target_os = "macos"))]
    assert!(
        res.is_err(),
        "OwnedQuantizedModelMetal::new must fail closed on non-macOS"
    );
    #[cfg(target_os = "macos")]
    assert!(
        res.is_ok(),
        "OwnedQuantizedModelMetal::new must succeed on macOS"
    );

    // Second slice OOB must fail closed (kills slices.iter().take(1) mutant)
    let second_oob = vec![
        MetalTensorSlice {
            name: "ok".into(),
            byte_offset: 0,
            byte_len: APPLE_SILICON_PAGE_BYTES,
        },
        MetalTensorSlice {
            name: "oob2".into(),
            byte_offset: APPLE_SILICON_PAGE_BYTES,
            byte_len: 2 * APPLE_SILICON_PAGE_BYTES,
        },
    ];
    assert!(MetalMmapPlan::build(
        0x4000,
        2 * APPLE_SILICON_PAGE_BYTES,
        2 * APPLE_SILICON_PAGE_BYTES,
        second_oob,
    )
    .is_err());

    // from_plan must preserve exact plan contents including slices (kills zeroed-plan mutant)
    let kept_slices = vec![MetalTensorSlice {
        name: "blk.0.attn_q.weight".into(),
        byte_offset: 0,
        byte_len: APPLE_SILICON_PAGE_BYTES,
    }];
    let plan = MetalMmapPlan::build(
        0x4000,
        APPLE_SILICON_PAGE_BYTES,
        APPLE_SILICON_PAGE_BYTES,
        kept_slices,
    )
    .expect("valid plan");
    let expected_plan = plan.clone();
    let model2 = OwnedQuantizedModel {
        config: GGUFConfig {
            architecture: "test".to_string(),
            constraints: ArchConstraints::from_architecture("test"),
            hidden_dim: 64,
            intermediate_dim: 256,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            vocab_size: 100,
            context_length: 2048,
            eps: 1e-5,
            rope_type: 0,
            rope_theta: 10000.0,
            explicit_head_dim: None,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        },
        token_embedding: vec![],
        position_embedding: None,
        layers: vec![],
        encoder_layers: vec![],
        encoder_output_norm_weight: None,
        encoder_output_norm_bias: None,
        output_norm_weight: vec![],
        output_norm_bias: None,
        lm_head_weight: OwnedQuantizedTensor {
            data: vec![],
            in_dim: 64,
            out_dim: 100,
            qtype: 0,
        },
        lm_head_bias: None,
        #[cfg(feature = "cuda")]
        cuda_executor: None,
        #[cfg(feature = "cuda")]
        cuda_kernel_count: std::sync::atomic::AtomicU64::new(0),
        #[cfg(feature = "cuda")]
        cached_weight_names: std::sync::Mutex::new(std::collections::HashSet::new()),
    };
    let wrapped = OwnedQuantizedModelMetal::from_plan(model2, plan);
    assert_eq!(wrapped.mmap_plan(), Some(&expected_plan));
}
