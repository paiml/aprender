use super::*;

fn prod_cfg() -> QsaConfig {
    QsaConfig {
        num_q_heads: 16,
        num_kv_heads: 2,
        head_dim: 256,
        partial_rotary_factor: 0.25,
        rope_theta: 1e7,
        block_size: 4,
        top_blocks: 8,
    }
}

#[test]
fn validate_qsa_cuda_layout_accepts_production_and_refuses_invalid() {
    let cfg = prod_cfg();
    let lay = validate_qsa_cuda_layout(&cfg, 2048, 1e-6).unwrap();
    assert_eq!(
        lay,
        QsaCudaLayout {
            n_heads: 16,
            n_kv: 2,
            head_dim: 256,
            rotary_dim: 64,
            max_seq: 2048,
            block_size: 4,
            top_blocks: 8,
        }
    );
    assert_eq!(
        validate_qsa_cuda_layout(&cfg, 2048, 0.0).unwrap_err(),
        "QSA eps must be finite and > 0"
    );
    assert_eq!(
        validate_qsa_cuda_layout(&cfg, 0, 1e-6).unwrap_err(),
        "QSA max_seq must be > 0"
    );
    let mut bad_hd = cfg;
    bad_hd.head_dim = 96;
    assert_eq!(
        validate_qsa_cuda_layout(&bad_hd, 64, 1e-6).unwrap_err(),
        "QSA head_dim must be pow2 in 32..=512"
    );
    assert_eq!(
        validate_qsa_cuda_layout(&cfg, usize::MAX / 2, 1e-6).unwrap_err(),
        "QSA max_seq exceeds u32"
    );
    assert_eq!(
        validate_qsa_cuda_layout(&cfg, 10_000_000, 1e-6).unwrap_err(),
        "QSA KV cache size overflows u32"
    );
}

#[test]
fn rope_tables_and_causal_top_k_block_selection_match_spec() {
    let (cos_t, sin_t) = build_qsa_rope_tables(4, 64, 1e7);
    assert_eq!(cos_t.len(), 256);
    assert_eq!(sin_t.len(), 256);
    // pos=0: cos=1, sin=0 everywhere
    for i in 0..64 {
        assert_eq!(cos_t[i], 1.0);
        assert_eq!(sin_t[i], 0.0);
    }
    // pos=3: half-split mirroring cos[d] == cos[d + half]
    for i in 0..32 {
        assert_eq!(cos_t[3 * 64 + i], cos_t[3 * 64 + 32 + i]);
        assert_eq!(sin_t[3 * 64 + i], sin_t[3 * 64 + 32 + i]);
    }
    // pos=17, block_size=4 -> 4 complete blocks (0..4), tail = [16, 17]
    let toks = select_causal_qsa_tokens(&[0.1, 0.9, 0.2, 0.8], 17, 4, 2).unwrap();
    assert_eq!(toks, vec![4, 5, 6, 7, 12, 13, 14, 15, 16, 17]);
    assert_eq!(
        select_causal_qsa_tokens(&[0.1, 0.2], 17, 4, 2).unwrap_err(),
        "QSA block_scores shorter than complete causal blocks"
    );
    let lay = validate_qsa_cuda_layout(&prod_cfg(), 64, 1e-6).unwrap();
    let ok_lens = [
        4 * 16 * 256,
        4 * 2 * 256,
        4 * 2 * 256,
        4 * 16 * 256,
        256,
        256,
    ];
    assert_eq!(
        validate_qsa_step_shapes(&lay, 0, 4, ok_lens, None).unwrap(),
        0
    );
    assert_eq!(
        validate_qsa_step_shapes(&lay, 0, 4, ok_lens, Some(16)).unwrap(),
        4
    );
    assert_eq!(
        validate_qsa_step_shapes(&lay, 61, 4, ok_lens, None).unwrap_err(),
        "QSA CUDA step shape or capacity mismatch"
    );
    assert_eq!(
        validate_qsa_step_shapes(&lay, 0, 4, ok_lens, Some(3)).unwrap_err(),
        "QSA block_scores shape mismatch"
    );
}
