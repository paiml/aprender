use super::*;
use crate::gguf::GGUFValue::{self, Array, Float32, String as GStr, UInt32};
use crate::qwen4_cpu_model::Qwen4CpuModelConfig;
use std::collections::HashMap;

fn shape_32k(max_ctx: usize) -> Qwen4StateShape {
    Qwen4StateShape {
        layer_kinds: vec![LayerStateKind::Gdn, LayerStateKind::Qsa],
        max_ctx,
        gdn_num_v_heads: 2,
        gdn_key_dim: 4,
        gdn_val_dim: 4,
        gdn_conv_dim: 4,
        gdn_conv_kernel: 3,
        qsa_num_kv_heads: 1,
        qsa_head_dim: 4,
        hc_streams: 2,
        hidden_dim: 8,
        ngram_config: None,
        ple_conv_kernel: 0,
        ple_conv_dilation: 0,
        ple_dim: 0,
    }
}

fn minimal_qwen4_metadata() -> HashMap<String, GGUFValue> {
    let mut md = HashMap::from([
        ("general.architecture".into(), GStr("qwen4exp".into())),
        ("qwen4exp.rope.freq_base".into(), Float32(1e7)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            Float32(1e-6),
        ),
        (
            "qwen4exp.attention.compress_ratios".into(),
            Array(vec![UInt32(0), UInt32(4)]),
        ),
    ]);
    let keys = "block_count=4 embedding_length=32 attention.head_count=2 \
        attention.head_count_kv=1 attention.key_length=8 attention.value_length=8 \
        rope.dimension_count=4 expert_count=4 expert_used_count=2 ssm.conv_kernel=4 \
        expert_feed_forward_length=8 expert_shared_feed_forward_length=8 ssm.inner_size=16 \
        ssm.state_size=4 ssm.time_step_rank=4 ssm.group_count=2 hyper_connection.count=4 \
        hyper_connection.low_rank=16 attention.indexer.head_count=2 \
        attention.indexer.key_length=4 attention.indexer.top_k=16";
    for pair in keys.split_whitespace() {
        let (k, v) = pair.split_once('=').expect("kv pair");
        let num: u32 = v.parse().expect("u32 value");
        md.insert(format!("qwen4exp.{k}"), UInt32(num));
    }
    md
}

#[test]
fn p4a_32k_state_initializes_lazily_with_zero_kv_allocation() {
    let mut state = Qwen4RequestState::new_32k(shape_32k(QWEN4_MAX_CTX_32K))
        .expect("32K request state must initialize");
    assert_eq!(state.shape().max_ctx, QWEN4_MAX_CTX_32K);
    assert!(state.is_cold_clean());

    let qsa = state.qsa_mut(1).expect("QSA layer 1");
    assert_eq!(qsa.len(), 0);
    assert!(qsa.is_empty());
    assert_eq!(
        qsa.allocated_floats(),
        0,
        "QSA KV cache must allocate lazily rather than reserving 32K rows upfront"
    );
}

#[test]
fn p4a_32k_append_up_to_32768_succeeds_and_overflow_refuses_and_reset_clears() {
    let mut state = Qwen4RequestState::new_32k(shape_32k(QWEN4_MAX_CTX_32K))
        .expect("32K request state must initialize");
    let k = [0.25_f32, -0.5, 0.75, 1.0];
    let v = [1.0_f32, 0.5, -0.25, 0.125];

    {
        let qsa = state.qsa_mut(1).expect("QSA layer 1");
        for expected_pos in 0..QWEN4_MAX_CTX_32K {
            let pos = qsa.append(&k, &v).expect("append within 32K must succeed");
            assert_eq!(pos, expected_pos);
        }
        assert_eq!(qsa.len(), QWEN4_MAX_CTX_32K);
        assert_eq!(
            qsa.append(&k, &v),
            Err(StateError::ContextLimitExceeded {
                pos: QWEN4_MAX_CTX_32K,
                max_ctx: QWEN4_MAX_CTX_32K,
            })
        );
    }

    for expected_pos in 0..QWEN4_MAX_CTX_32K {
        let pos = state
            .advance_token(i64::try_from(expected_pos).expect("pos fits i64"))
            .expect("advance_token within 32K must succeed");
        assert_eq!(pos, expected_pos);
    }
    assert_eq!(
        state.advance_token(0),
        Err(StateError::ContextLimitExceeded {
            pos: QWEN4_MAX_CTX_32K,
            max_ctx: QWEN4_MAX_CTX_32K,
        })
    );

    state.reset();
    assert!(state.is_cold_clean());
    assert_eq!(state.position(), 0);
    let qsa = state.qsa_mut(1).expect("QSA layer 1 after reset");
    assert_eq!(qsa.len(), 0);
    assert!(qsa.is_empty());
}

#[test]
fn p4a_32k_bounds_and_pool_and_cpu_model_config() {
    // State bounds: 0 and 32769 refused; max_allowed_ctx bounds enforced.
    assert!(matches!(
        Qwen4RequestState::new_32k(shape_32k(0)),
        Err(StateError::InvalidConfig(_))
    ));
    assert!(matches!(
        Qwen4RequestState::new_32k(shape_32k(QWEN4_MAX_CTX_32K + 1)),
        Err(StateError::InvalidConfig(_))
    ));
    assert!(matches!(
        Qwen4RequestState::new_with_ctx_limit(shape_32k(16), 0),
        Err(StateError::InvalidConfig(_))
    ));
    assert!(matches!(
        Qwen4RequestState::new_with_ctx_limit(shape_32k(16), QWEN4_MAX_CTX_32K + 1),
        Err(StateError::InvalidConfig(_))
    ));

    // Pool supports 32K independent slots.
    let pool = Qwen4StatePool::new_32k(shape_32k(QWEN4_MAX_CTX_32K), 2)
        .expect("32K state pool must initialize");
    assert_eq!(pool.num_slots(), 2);
    assert_eq!(
        pool.slot(0).expect("slot 0").shape().max_ctx,
        QWEN4_MAX_CTX_32K
    );

    // Qwen4CpuModelConfig accepts 32K via from_metadata_with_ctx_limit and refuses out-of-range.
    let md = minimal_qwen4_metadata();
    let cfg = Qwen4CpuModelConfig::from_metadata_with_ctx_limit(
        &md,
        Some(&[64, 32]),
        QWEN4_MAX_CTX_32K,
        QWEN4_MAX_CTX_32K,
    )
    .expect("32K CPU model config must succeed");
    assert_eq!(cfg.max_ctx, QWEN4_MAX_CTX_32K);

    let err_over = Qwen4CpuModelConfig::from_metadata_with_ctx_limit(
        &md,
        Some(&[64, 32]),
        QWEN4_MAX_CTX_32K + 1,
        QWEN4_MAX_CTX_32K,
    )
    .err()
    .expect("32769 must be refused");
    assert!(err_over.contains("max_ctx"), "{err_over}");

    let err_limit = Qwen4CpuModelConfig::from_metadata_with_ctx_limit(
        &md,
        Some(&[64, 32]),
        16,
        QWEN4_MAX_CTX_32K + 1,
    )
    .err()
    .expect("max_allowed_ctx > 32768 must be refused");
    assert!(err_limit.contains("max_allowed_ctx"), "{err_limit}");
}
