//! What `ProvableContracts.Claims.generate_at_most` and `generate_exact` prove of the loop, checked
//! on the code: the answer is the prompt and then `min(max_tokens, context_length - prompt)` tokens.

use crate::gguf::dense_session::{DenseForward, DenseSession};
use crate::gguf::test_helpers::create_test_model_with_config;
use crate::gguf::{ArchConstraints, GGUFConfig, QuantizedGenerateConfig};
use std::sync::Arc;

const WINDOW: usize = 8;

fn config() -> GGUFConfig {
    GGUFConfig {
        architecture: "test".to_string(),
        constraints: ArchConstraints::from_architecture("test"),
        hidden_dim: 64,
        intermediate_dim: 128,
        num_heads: 4,
        num_kv_heads: 4,
        num_layers: 1,
        vocab_size: 100,
        rope_theta: 10000.0,
        context_length: WINDOW,
        eps: 1e-5,
        rope_type: 0,
        explicit_head_dim: None,
        query_pre_attn_scalar: None,
        bos_token_id: None,
        eos_token_id: None,
    }
}

#[test]
fn falsify_srv_013_at_most_max_tokens_and_window() {
    let model = create_test_model_with_config(&config());
    for prompt_len in 1..=WINDOW {
        let prompt: Vec<u32> = (1..=prompt_len as u32).collect();
        for asked in [0, 1, 2, 5, 7, 10_000] {
            let c = QuantizedGenerateConfig::deterministic(asked);
            let new = asked.min(WINDOW - prompt_len);
            let mut streamed = Vec::new();
            let runs = [
                ("generate", model.generate(&prompt, &c)),
                ("cached", model.generate_with_cache(&prompt, &c)),
                (
                    "streaming",
                    model.generate_with_cache_streaming(&prompt, &c, |t| {
                        streamed.push(t);
                        true
                    }),
                ),
            ];
            for (name, run) in runs {
                let out = run.unwrap_or_else(|e| panic!("{name} {prompt_len}+{asked}: {e}"));
                assert_eq!(
                    out[..prompt_len],
                    prompt[..],
                    "{name}: the prompt comes first"
                );
                assert_eq!(out.len() - prompt_len, new, "{name} {prompt_len}+{asked}");
            }
            assert_eq!(streamed.len(), new, "one callback for each new token");
        }
    }
}

/// `Session::generate`, the loop of `apr run` and of the chat routes. It also refuses a prompt that
/// fills the window.
#[test]
fn falsify_srv_013_session_keeps_the_same_bound() {
    let model = Arc::new(create_test_model_with_config(&config()));
    for prompt_len in 1..=WINDOW {
        let prompt: Vec<u32> = (1..=prompt_len as u32).collect();
        for asked in [0, 1, 2, 5, 7, 10_000] {
            let mut session = DenseSession::new(DenseForward::cpu(Arc::clone(&model)));
            let c = QuantizedGenerateConfig::deterministic(asked);
            let turn = session.generate(&prompt, &c, &mut |_| true);
            if prompt_len == WINDOW {
                assert!(turn.is_err(), "no room for an answer");
                continue;
            }
            let out = turn
                .unwrap_or_else(|e| panic!("{prompt_len}+{asked}: {e}"))
                .tokens;
            assert_eq!(out[..prompt_len], prompt[..], "the prompt comes first");
            let new = asked.min(WINDOW - prompt_len);
            assert_eq!(out.len() - prompt_len, new, "{prompt_len}+{asked}");
        }
    }
}

#[test]
fn falsify_srv_014_prompt_over_the_window_is_refused() {
    let model = create_test_model_with_config(&config());
    let prompt = vec![1; WINDOW + 1];
    let c = QuantizedGenerateConfig::deterministic(1);
    assert!(model.generate_with_cache(&prompt, &c).is_err());
}
