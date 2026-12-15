use realizar::qwen4_exp_attn::{AttentionParams, AttentionShape, IndexerParams, IndexerShape};
use realizar::qwen4_layer_cpu::{
    GdnDims, HcWeights, LayerConfig, LayerState, LayerWeights, Mixer, MoeWeights,
};
use realizar::qwen4_mtp_block_cpu::{mtp_block_step, MtpBlockWeights};
use realizar::qwen4_mtp_cpu::{MtpConfig, MtpError};

fn make_configs() -> (MtpConfig, LayerConfig) {
    let mtp_cfg = MtpConfig {
        hidden_dim: 2,
        vocab_size: 2,
        rms_norm_eps: 1e-6,
    };
    let layer_cfg = LayerConfig {
        attn: AttentionShape {
            n_heads: 1,
            n_kv: 1,
            head_dim: 2,
            indexer: IndexerShape {
                hidden: 2,
                n_heads: 1,
                head_dim: 2,
                ratio: 1,
                budget: 1,
                eps: 1e-6,
            },
        },
        gdn: GdnDims {
            num_k_heads: 1,
            num_v_heads: 1,
            head_k_dim: 2,
            head_v_dim: 2,
            conv_kernel: 2,
        },
        hc_count: 2,
        hc_lowrank: 1,
        rope_dim: 2,
        rope_theta: 10000.0,
        num_experts: 1,
        top_k: 1,
        expert_ffn: 1,
    };
    (mtp_cfg, layer_cfg)
}

struct OwnedWeights {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Vec<f32>,
    hc_norm: Vec<f32>,
    hc_down_inject: Vec<f32>,
    hc_up: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_qk: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
    router: Vec<f32>,
    exp_gate: Vec<f32>,
    exp_up: Vec<f32>,
    exp_down: Vec<f32>,
    sh_gate: Vec<f32>,
    sh_up: Vec<f32>,
    sh_down: Vec<f32>,
    sh_inp: Vec<f32>,
    hc_head_norm: Vec<f32>,
    hc_head_down: Vec<f32>,
    hc_head_up: Vec<f32>,
    lm_head: Vec<f32>,
}

impl OwnedWeights {
    fn new() -> Self {
        Self {
            enorm: vec![1.0, 1.0],
            hnorm: vec![1.0, 1.0, 1.0, 1.0],
            // [2, 4] row-major:
            // row 0: [1, 0, 2, 0] -> e[0] + 2*h_s[0]
            // row 1: [0, 1, 0, 2] -> e[1] + 2*h_s[1]
            eh_proj: vec![1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 2.0],
            hc_norm: vec![1.0; 4],
            hc_down_inject: vec![0.0; (1 + 2) * 4],
            hc_up: vec![0.0; 4],
            q_proj: vec![0.0; 4 * 2],
            k_proj: vec![0.0; 2 * 2],
            v_proj: vec![0.0; 2 * 2],
            o_proj: vec![0.0; 2 * 2],
            q_norm: vec![1.0; 2],
            k_norm: vec![1.0; 2],
            idx_qk: vec![0.0; 4 * 2],
            idx_q_norm: vec![1.0; 2],
            idx_k_norm: vec![1.0; 2],
            router: vec![0.0; 2],
            exp_gate: vec![0.0; 2],
            exp_up: vec![0.0; 2],
            exp_down: vec![0.0; 2],
            sh_gate: vec![0.0; 2],
            sh_up: vec![0.0; 2],
            sh_down: vec![0.0; 2],
            sh_inp: vec![0.0; 2],
            hc_head_norm: vec![1.0; 4],
            hc_head_down: vec![0.0; 4],
            hc_head_up: vec![0.0; 4],
            // [2, 2]: row 0 = [1, 0], row 1 = [0, 1]
            lm_head: vec![1.0, 0.0, 0.0, 1.0],
        }
    }

    fn as_weights(&self) -> MtpBlockWeights<'_> {
        MtpBlockWeights {
            enorm: &self.enorm,
            hnorm: &self.hnorm,
            eh_proj: &self.eh_proj,
            layer: LayerWeights {
                hc_attn: HcWeights {
                    norm: &self.hc_norm,
                    down_inject: &self.hc_down_inject,
                    up: &self.hc_up,
                },
                mixer: Mixer::Qsa(AttentionParams {
                    q_proj: &self.q_proj,
                    k_proj: &self.k_proj,
                    v_proj: &self.v_proj,
                    o_proj: &self.o_proj,
                    q_norm: &self.q_norm,
                    k_norm: &self.k_norm,
                    indexer: IndexerParams {
                        qk_proj: &self.idx_qk,
                        q_norm: &self.idx_q_norm,
                        k_norm: &self.idx_k_norm,
                    },
                }),
                hc_ffn: HcWeights {
                    norm: &self.hc_norm,
                    down_inject: &self.hc_down_inject,
                    up: &self.hc_up,
                },
                moe: MoeWeights {
                    router: &self.router,
                    experts: [&self.exp_gate, &self.exp_up, &self.exp_down],
                    shared: [&self.sh_gate, &self.sh_up, &self.sh_down],
                    shared_gate: &self.sh_inp,
                },
                has_ple: false,
            },
            hc_head_norm: &self.hc_head_norm,
            hc_head_down: &self.hc_head_down,
            hc_head_up: &self.hc_head_up,
            lm_head: &self.lm_head,
        }
    }
}

#[test]
fn mtp_block_step_matches_hand_computed_values() {
    let (mtp_cfg, layer_cfg) = make_configs();
    let ow = OwnedWeights::new();
    let w = ow.as_weights();
    let mut state = LayerState::cold(&layer_cfg, &w.layer.mixer);

    // token_emb = [3, 4] -> rms = sqrt((9+16)/2) = sqrt(12.5)
    // h = [1, 0, 0, 1] -> rms over all 4 = sqrt((1+0+0+1)/4) = sqrt(0.5)
    let token_emb = [3.0_f32, 4.0];
    let streams = [1.0_f32, 0.0, 0.0, 1.0];

    let (logits, out_streams) =
        mtp_block_step(&mtp_cfg, &layer_cfg, &w, &mut state, &token_emb, &streams)
            .expect("mtp_block_step should succeed");

    let e_rms = (12.5_f32 + 1e-6).sqrt();
    let h_rms = (0.5_f32 + 1e-6).sqrt();
    let e0 = 3.0 / e_rms;
    let e1 = 4.0 / e_rms;
    let h00 = 1.0 / h_rms;
    let h11 = 1.0 / h_rms;

    let expected_streams = [e0 + 2.0 * h00, e1, e0, e1 + 2.0 * h11];
    assert_eq!(out_streams.len(), 4);
    for (got, want) in out_streams.iter().zip(expected_streams.iter()) {
        assert!((got - want).abs() < 1e-4, "stream got {got}, want {want}");
    }
    assert_eq!(logits.len(), 2);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn mtp_block_step_errors_leave_state_unchanged() {
    let (mtp_cfg, layer_cfg) = make_configs();
    let ow = OwnedWeights::new();
    let w = ow.as_weights();
    let mut state = LayerState::cold(&layer_cfg, &w.layer.mixer);
    let token_emb = [1.0_f32, 2.0];
    let streams = [1.0_f32, 0.0, 0.0, 1.0];

    let cache_len = |s: &LayerState| match s {
        LayerState::Qsa(c) => c.len(layer_cfg.attn.indexer.head_dim),
        LayerState::Gdn { .. } => 0,
    };

    // Zero hidden_dim
    let mut bad_cfg = mtp_cfg;
    bad_cfg.hidden_dim = 0;
    assert_eq!(
        mtp_block_step(&bad_cfg, &layer_cfg, &w, &mut state, &token_emb, &streams),
        Err(MtpError::InvalidConfig("hidden_dim must be > 0"))
    );
    assert_eq!(cache_len(&state), 0);

    // Bad eps
    let mut bad_eps = mtp_cfg;
    bad_eps.rms_norm_eps = -1.0;
    assert_eq!(
        mtp_block_step(&bad_eps, &layer_cfg, &w, &mut state, &token_emb, &streams),
        Err(MtpError::InvalidConfig("eps must be finite and > 0"))
    );
    assert_eq!(cache_len(&state), 0);

    // Shape mismatch
    assert_eq!(
        mtp_block_step(&mtp_cfg, &layer_cfg, &w, &mut state, &[1.0], &streams),
        Err(MtpError::ShapeMismatch("token_emb"))
    );
    assert_eq!(cache_len(&state), 0);

    // Non-finite input
    assert_eq!(
        mtp_block_step(
            &mtp_cfg,
            &layer_cfg,
            &w,
            &mut state,
            &[f32::NAN, 1.0],
            &streams
        ),
        Err(MtpError::NonFinite("token_emb"))
    );
    assert_eq!(cache_len(&state), 0);
}

#[test]
fn mtp_block_step_refuses_subnormal_eps_underflow_to_zero() {
    let (mut mtp_cfg, layer_cfg) = make_configs();
    mtp_cfg.rms_norm_eps = 1e-50;
    let ow = OwnedWeights::new();
    let w = ow.as_weights();
    let mut state = LayerState::cold(&layer_cfg, &w.layer.mixer);
    let token_emb = [0.0_f32, 0.0];
    let streams = [1.0_f32, 0.0, 0.0, 1.0];

    let err = mtp_block_step(&mtp_cfg, &layer_cfg, &w, &mut state, &token_emb, &streams)
        .expect_err("1e-50 underflows f32 to 0.0 and must be refused");
    assert_eq!(
        err,
        MtpError::InvalidConfig("rms_norm_eps does not fit in finite positive f32")
    );
    let cache_len = match &state {
        LayerState::Qsa(c) => c.len(layer_cfg.attn.indexer.head_dim),
        LayerState::Gdn { .. } => 0,
    };
    assert_eq!(cache_len, 0);
}

#[test]
fn mtp_block_step_refuses_non_finite_logits_and_output_streams() {
    let (mtp_cfg, layer_cfg) = make_configs();
    let token_emb = [2.0_f32, 2.0];
    let streams = [1.0_f32, 1.0, 1.0, 1.0];

    // Finite weights that overflow logits to +inf -> hits check_finite(&logits, "logits")
    let mut ow_logits = OwnedWeights::new();
    ow_logits.hc_head_norm = vec![10.0; 4];
    ow_logits.lm_head = vec![f32::MAX, f32::MAX, 0.0, 1.0];
    let w_logits = ow_logits.as_weights();
    let mut state_l = LayerState::cold(&layer_cfg, &w_logits.layer.mixer);
    assert_eq!(
        mtp_block_step(
            &mtp_cfg,
            &layer_cfg,
            &w_logits,
            &mut state_l,
            &token_emb,
            &streams
        ),
        Err(MtpError::NonFinite("logits"))
    );

    // Finite weights that overflow proj_streams/output_streams -> refused before returning
    let mut ow_streams = OwnedWeights::new();
    ow_streams.enorm = vec![4.0; 2];
    ow_streams.eh_proj = vec![f32::MAX; 8];
    let w_streams = ow_streams.as_weights();
    let mut state_s = LayerState::cold(&layer_cfg, &w_streams.layer.mixer);
    assert!(
        mtp_block_step(
            &mtp_cfg,
            &layer_cfg,
            &w_streams,
            &mut state_s,
            &token_emb,
            &streams
        )
        .is_err(),
        "overflowing proj_streams must never return Ok with non-finite output_streams"
    );
}
