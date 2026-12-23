//! The rule of `ProvableContracts.Claims.invFreq_spec` on the real `RoPE::new`
//! (contract `apr-architecture-schema-v1`, FALSIFY-ARCH-012).

use super::RoPE;
use crate::gguf::test_helpers::create_test_model_with_config;
use crate::gguf::{ArchConstraints, GGUFConfig};

/// Half as many frequencies as the head size, the first one 1, all positive, each smaller than
/// the one before, and each close to `base^(-2i/dim)`.
#[test]
fn rope_inverse_frequencies_count_positive_and_falling() {
    for base in [10_000.0f32, 500_000.0, 1_000_000.0] {
        for dim in (2..=512usize).step_by(2) {
            let rope = RoPE::new(dim, base).expect("an even head size is accepted");
            let f = rope.inv_freq();
            assert_eq!(2 * f.len(), dim, "dim {dim}: number of frequencies");
            assert_eq!(
                f[0], 1.0,
                "dim {dim}: the first pair turns by the position itself"
            );
            assert!(
                f.iter().all(|&x| x > 0.0),
                "dim {dim} base {base}: a frequency is not positive"
            );
            assert!(
                f.windows(2).all(|w| w[1] < w[0]),
                "dim {dim} base {base}: the frequencies do not fall"
            );
            for (i, &x) in f.iter().enumerate() {
                let want = f64::from(base).powf(-2.0 * i as f64 / dim as f64);
                assert!(
                    (f64::from(x) / want - 1.0).abs() < 1e-5,
                    "dim {dim} base {base} pair {i}: {x} instead of {want}"
                );
            }
        }
    }
}

/// Only 0 and the odd sizes are refused (`invFreq_refuses`).
#[test]
fn rope_inverse_frequencies_refuse_zero_and_odd_sizes() {
    for dim in 0..=129usize {
        let refused = RoPE::new(dim, 10_000.0).is_err();
        assert_eq!(refused, dim == 0 || dim % 2 == 1, "dim {dim}");
    }
}

/// The engine's own `apply_rope` turns pair `i` at position 1 by `base^(-2i/dim)`
/// (`invFreq_engine`, FALSIFY-ARCH-013).
#[test]
fn rope_inverse_frequencies_of_the_engine_are_the_same() {
    for (dim, base) in [(64usize, 10_000.0f32), (128, 1_000_000.0), (256, 10_000.0)] {
        let model = create_test_model_with_config(&GGUFConfig {
            architecture: "llama".to_string(),
            constraints: ArchConstraints::from_architecture("llama"),
            hidden_dim: dim,
            intermediate_dim: 256,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            vocab_size: 8,
            context_length: 16,
            eps: 1e-5,
            rope_type: 0,
            rope_theta: base,
            explicit_head_dim: None,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        });
        let mut x = [1.0f32, 0.0].repeat(dim / 2);
        model.apply_rope(&mut x, 1, 1);
        for (i, pair) in x.chunks(2).enumerate() {
            let turned = f64::from(pair[1].atan2(pair[0]));
            let want = f64::from(base).powf(-2.0 * i as f64 / dim as f64);
            assert!(
                (turned / want - 1.0).abs() < 1e-5,
                "dim {dim} pair {i}: turned by {turned} instead of {want}"
            );
        }
    }
}
