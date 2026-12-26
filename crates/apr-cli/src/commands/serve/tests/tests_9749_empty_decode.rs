//! Regression tests for #9749 (PR 1): sound HTTP 500 refusal for missing tokenizer,
//! decode errors, and empty non-special decodes without false positives on valid empty completions.

use super::{
    decode_safetensors_tokens, safetensors_chat_completions_handler, safetensors_generate_handler,
    safetensors_ollama_chat_handler, safetensors_ollama_generate_handler, SafeTensorsState,
    SafeTensorsTokenizerInfo,
};
use axum::extract::State;
use axum::http::StatusCode;
use realizar::apr_transformer::{AprTransformer, AprTransformerConfig, AprTransformerLayer};
use std::sync::{Arc, Mutex};

fn tiny_biased_transformer(target_token: usize) -> AprTransformer {
    let (hidden_dim, intermediate_dim, vocab_size) = (8, 16, 12);
    let config = AprTransformerConfig {
        architecture: "safetensors-test".to_string(),
        hidden_dim,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 2,
        vocab_size,
        intermediate_dim,
        context_length: 64,
        rope_theta: 10000.0,
        eps: 1e-5,
        ..Default::default()
    };
    let mut lm_head_weight = vec![0.01; hidden_dim * vocab_size];
    for h in 0..hidden_dim {
        lm_head_weight[h * vocab_size + target_token] = 5.0;
        lm_head_weight[target_token * hidden_dim + h] = 5.0;
    }
    AprTransformer {
        token_embedding: vec![0.01; vocab_size * hidden_dim],
        layers: vec![AprTransformerLayer::empty(hidden_dim, intermediate_dim)],
        output_norm_weight: vec![1.0; hidden_dim],
        output_norm_bias: None,
        lm_head_weight,
        lm_head_bias: None,
        lm_head_tied: false,
        q4k_layers: None,
        lm_head_weight_q6k: None,
        lm_head_weight_q4k: None,
        config,
    }
}

#[tokio::test]
async fn missing_tokenizer_and_decode_err_return_500_including_ollama_routes() {
    let no_tok_state = SafeTensorsState {
        transformer: Some(Arc::new(Mutex::new(tiny_biased_transformer(2)))),
        tokenizer_info: None,
        model_path: "tiny.safetensors".to_string(),
    };
    let chat_resp = safetensors_chat_completions_handler(
        State(no_tok_state.clone()),
        axum::Json(serde_json::json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3
        })),
    )
    .await;
    assert_eq!(chat_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let gen_resp = safetensors_generate_handler(
        State(no_tok_state.clone()),
        axum::Json(serde_json::json!({"prompt": "hi", "max_tokens": 3})),
    )
    .await;
    assert_eq!(gen_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let o_chat: super::super::ollama::OllamaChatRequest = serde_json::from_value(
        serde_json::json!({"model":"tiny","messages":[{"role":"user","content":"hi"}],"stream":false}),
    )
    .unwrap();
    let o_chat_resp =
        safetensors_ollama_chat_handler(State(no_tok_state.clone()), axum::Json(o_chat)).await;
    assert_eq!(o_chat_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let o_gen: super::super::ollama::OllamaGenerateRequest =
        serde_json::from_value(serde_json::json!({"model":"tiny","prompt":"hi","stream":false}))
            .unwrap();
    let o_gen_resp =
        safetensors_ollama_generate_handler(State(no_tok_state), axum::Json(o_gen)).await;
    assert_eq!(o_gen_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let vocab = vec!["<unk>".to_string(), "hi".to_string()];
    let tok = realizar::tokenizer::BPETokenizer::new(vocab.clone(), vec![], Some("<unk>"))
        .expect("tokenizer");
    let info = SafeTensorsTokenizerInfo {
        tokenizer: Arc::new(tok),
        vocab: vocab.into(),
        bos_token_id: None,
        eos_token_id: None,
    };
    let oob = decode_safetensors_tokens(Some(&info), &[9999]);
    assert_eq!(oob.unwrap_err().status(), StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn empty_vocab_returns_500_but_valid_special_or_stop_split_returns_200() {
    let empty_vocab: Vec<String> = std::iter::once("<unk>".to_string())
        .chain(std::iter::repeat_n(String::new(), 11))
        .collect();
    let tok = realizar::tokenizer::BPETokenizer::new(empty_vocab.clone(), vec![], Some("<unk>"))
        .expect("tokenizer");
    let bad_state = SafeTensorsState {
        transformer: Some(Arc::new(Mutex::new(tiny_biased_transformer(2)))),
        tokenizer_info: Some(SafeTensorsTokenizerInfo {
            tokenizer: Arc::new(tok),
            vocab: empty_vocab.into(),
            bos_token_id: None,
            eos_token_id: None,
        }),
        model_path: "tiny.safetensors".to_string(),
    };
    let resp = safetensors_chat_completions_handler(
        State(bad_state),
        axum::Json(serde_json::json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3
        })),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let mut special_vocab: Vec<String> = vec!["<unk>".to_string(); 12];
    special_vocab[2] = "</s>".to_string();
    let tok2 = realizar::tokenizer::BPETokenizer::new(special_vocab.clone(), vec![], Some("<unk>"))
        .expect("tokenizer");
    let ok_state = SafeTensorsState {
        transformer: Some(Arc::new(Mutex::new(tiny_biased_transformer(2)))),
        tokenizer_info: Some(SafeTensorsTokenizerInfo {
            tokenizer: Arc::new(tok2),
            vocab: special_vocab.into(),
            bos_token_id: None,
            eos_token_id: None,
        }),
        model_path: "tiny.safetensors".to_string(),
    };
    let ok_chat = safetensors_chat_completions_handler(
        State(ok_state),
        axum::Json(serde_json::json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        })),
    )
    .await;
    assert_eq!(ok_chat.status(), StatusCode::OK);

    let mut stop_vocab: Vec<String> = vec!["<unk>".to_string(); 12];
    stop_vocab[2] = "<|im_end|>".to_string();
    let tok3 = realizar::tokenizer::BPETokenizer::new(stop_vocab.clone(), vec![], Some("<unk>"))
        .expect("tokenizer");
    let split_state = SafeTensorsState {
        transformer: Some(Arc::new(Mutex::new(tiny_biased_transformer(2)))),
        tokenizer_info: Some(SafeTensorsTokenizerInfo {
            tokenizer: Arc::new(tok3),
            vocab: stop_vocab.into(),
            bos_token_id: None,
            eos_token_id: None,
        }),
        model_path: "tiny.safetensors".to_string(),
    };
    let split_chat = safetensors_chat_completions_handler(
        State(split_state),
        axum::Json(serde_json::json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        })),
    )
    .await;
    assert_eq!(split_chat.status(), StatusCode::OK);
}
