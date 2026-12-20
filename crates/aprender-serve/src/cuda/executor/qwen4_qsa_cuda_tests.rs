use super::*;
use crate::gguf::ops::rms_norm;
use crate::qwen4_qsa_ref::{qsa_block_sparse_forward, qsa_dense_forward};

fn norm_heads(x: &[f32], w: &[f32], hd: usize, eps: f32) -> Vec<f32> {
    x.chunks_exact(hd)
        .flat_map(|g| rms_norm(g, w, eps))
        .collect()
}

/// F-CCG-102b: Production-shape QSA CUDA parity (num_q_heads=16, num_kv_heads=2, head_dim=256,
/// rotary_dim=64, block_size=4, top_blocks=4, seq in {1, 17, 64}) vs CPU `qwen4_qsa_ref`
/// for BOTH dense and block-sparse eviction within <= 1e-5 fp32.
#[test]
#[ignore = "requires CUDA GPU"]
fn f_ccg_102b_qsa_cuda_kv_cache_matches_cpu_production_shape() {
    let exec = CudaExecutor::new(0)
        .expect("F-CCG-102b requires a CUDA GPU when built with --features cuda");
    let cfg = QsaConfig {
        num_q_heads: 16,
        num_kv_heads: 2,
        head_dim: 256,
        partial_rotary_factor: 0.25,
        rope_theta: 1e7,
        block_size: 4,
        top_blocks: 4,
    };
    let eps = 1e-6f32;
    let (nh, nkv, hd) = (cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim);
    let qn: Vec<f32> = (0..hd).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let kn: Vec<f32> = (0..hd).map(|i| 1.1 - (i % 5) as f32 * 0.05).collect();

    let mut cache = QsaLayerKvCache::new(&exec.context, &cfg, 128, eps).unwrap();
    for seq in [1usize, 17, 64] {
        let q_raw: Vec<f32> = (0..seq * nh * hd)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.04)
            .collect();
        let k_raw: Vec<f32> = (0..seq * nkv * hd)
            .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let v_raw: Vec<f32> = (0..seq * nkv * hd)
            .map(|i| (((i * 13 + 1) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let gate: Vec<f32> = (0..seq * nh * hd)
            .map(|i| (((i * 5 + 7) % 15) as f32 - 7.0) * 0.1)
            .collect();
        let q_n = norm_heads(&q_raw, &qn, hd, eps);
        let k_n = norm_heads(&k_raw, &kn, hd, eps);

        // 1. Dense parity
        cache.reset().unwrap();
        let want_dense = qsa_dense_forward(&cfg, seq, &q_n, &k_n, &v_raw, &gate).unwrap();
        let got_dense = cache
            .step_tokens(&exec, seq, &q_raw, &k_raw, &v_raw, &gate, &qn, &kn, None)
            .unwrap();
        assert_eq!(cache.pos(), seq as u32);
        let err_dense = got_dense
            .iter()
            .zip(&want_dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        // 2. Block-sparse parity (evicts 12/16 blocks at seq=64)
        let n_blocks = seq.div_ceil(cfg.block_size);
        let scores: Vec<f32> = (0..seq * n_blocks)
            .map(|i| ((i * 29 + 7) % 97) as f32 * 0.01)
            .collect();
        cache.reset().unwrap();
        let want_sp =
            qsa_block_sparse_forward(&cfg, seq, &q_n, &k_n, &v_raw, &gate, &scores).unwrap();
        let got_sp = cache
            .step_tokens(
                &exec,
                seq,
                &q_raw,
                &k_raw,
                &v_raw,
                &gate,
                &qn,
                &kn,
                Some(&scores),
            )
            .unwrap();
        let err_sp = got_sp
            .iter()
            .zip(&want_sp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        println!("F-CCG-102b QsaLayerKvCache parity seq={seq} nh={nh} nkv={nkv} hd={hd}: dense={err_dense:e} sparse={err_sp:e}");
        assert!(
            err_dense <= 1e-5,
            "dense parity failed seq={seq}: {err_dense:e}"
        );
        assert!(err_sp <= 1e-5, "sparse parity failed seq={seq}: {err_sp:e}");
    }

    // Error must not advance pos
    let before = cache.pos();
    assert!(cache
        .step_tokens(
            &exec,
            1,
            &vec![f32::NAN; nh * hd],
            &vec![0.0; nkv * hd],
            &vec![0.0; nkv * hd],
            &vec![0.0; nh * hd],
            &qn,
            &kn,
            None
        )
        .is_err());
    assert_eq!(cache.pos(), before);
}
