//! #4265: the APR CPU serve path stops at the model's EOS / chat-turn end and
//! honours the request's `top_p`, the same as every other serve backend.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use std::collections::HashMap;

fn state_with(
    embedded: Option<realizar::apr::BpeTokenizer>,
    eos_from_tokenizer_json: Option<u32>,
) -> AprServerState {
    let tokenizer = eos_from_tokenizer_json.map(tokenizer_json);
    let stop_tokens = derive_apr_cpu_stop_tokens(embedded.as_ref(), tokenizer.as_ref());
    AprServerState {
        transformer: None,
        model_type: "test".to_string(),
        architecture: "test".to_string(),
        is_transformer: false,
        tokenizer,
        embedded_tokenizer: embedded.map(|bpe| Arc::new(EmbeddedTokenizer::new(bpe))),
        model_name: "apr".to_string(),
        demo_scripted_tokens: None,
        stop_tokens,
    }
}

/// A sibling tokenizer.json with `eos` and an empty vocab.
fn tokenizer_json(eos: u32) -> SafeTensorsTokenizerInfo {
    SafeTensorsTokenizerInfo {
        tokenizer: std::sync::Arc::new(
            realizar::tokenizer::BPETokenizer::new(vec!["<unk>".to_string()], vec![], "<unk>")
                .expect("tiny tokenizer"),
        ),
        vocab: Arc::from([]),
        bos_token_id: None,
        eos_token_id: Some(eos),
    }
}

fn embedded(eos: Option<u32>, specials: &[(&str, u32)]) -> realizar::apr::BpeTokenizer {
    realizar::apr::BpeTokenizer {
        token_to_id: HashMap::new(),
        id_to_token: vec![],
        merge_rules: vec![],
        bos_id: None,
        eos_id: eos,
        special_tokens: specials
            .iter()
            .map(|(s, i)| ((*s).to_string(), *i))
            .collect(),
    }
}

#[test]
fn stop_set_holds_embedded_eos_and_chat_turn_end() {
    // A Qwen-shaped GGUF import: EOS <|endoftext|> = 151643, turn end <|im_end|> = 151645.
    let s = state_with(
        Some(embedded(
            Some(151_643),
            &[("<|im_end|>", 151_645), ("<|im_start|>", 151_644)],
        )),
        None,
    );
    let mut stop = apr_cpu_stop_tokens(&s);
    stop.sort_unstable();
    assert_eq!(
        stop,
        vec![151_643, 151_645],
        "<|im_start|> is not a stop token"
    );
}

#[test]
fn stop_set_holds_sibling_tokenizer_json_eos() {
    let s = state_with(None, Some(2));
    assert_eq!(apr_cpu_stop_tokens(&s), vec![2]);
}

#[test]
fn no_tokenizer_means_no_invented_stop_ids() {
    assert!(apr_cpu_stop_tokens(&state_with(None, None)).is_empty());
}

#[test]
fn config_carries_the_stop_set_and_the_requests_top_p() {
    let c = apr_cpu_generate_config(16, 0.7, Some(0.5), vec![151_645]);
    // PMAT-4269: token 0 joins the set — Session has no implicit token-0 rule.
    assert_eq!(c.stop_tokens, vec![151_645, 0]);
    assert!(
        (c.top_p - 0.5).abs() < f32::EPSILON,
        "request top_p ignored: {}",
        c.top_p
    );
}

#[test]
fn absent_top_p_takes_the_other_backends_default() {
    let want = realizar::gguf::QuantizedGenerateConfig::default().top_p;
    let c = apr_cpu_generate_config(16, 0.7, None, vec![]);
    assert!(
        (c.top_p - want).abs() < f32::EPSILON,
        "top_p {} != default {want}",
        c.top_p
    );
}

#[test]
fn reply_drops_the_stop_id_the_loop_ended_on() {
    let stop = [151_645, 0];
    assert_eq!(apr_cpu_reply_tokens(&[9, 8, 151_645], &stop), &[9, 8]);
    // Token 0 ends the loop even when no tokenizer named it (is_eos_token).
    assert_eq!(apr_cpu_reply_tokens(&[9, 8, 0], &stop), &[9, 8]);
}

#[test]
fn reply_keeps_a_budget_cut_and_an_inner_stop_id() {
    let stop = [151_645, 0];
    assert_eq!(apr_cpu_reply_tokens(&[9, 8, 7], &stop), &[9, 8, 7]);
    assert_eq!(apr_cpu_reply_tokens(&[151_645, 8], &stop), &[151_645, 8]);
    assert!(apr_cpu_reply_tokens(&[], &stop).is_empty());
}

#[test]
fn stop_set_holds_sibling_tokenizer_json_turn_end_by_vocab_index() {
    let mut tok = tokenizer_json(2);
    tok.vocab = ["a", "<|im_start|>", "b", "<|im_end|>"]
        .iter()
        .map(|t| (*t).to_string())
        .collect();
    // <|im_end|> sits at index 3; <|im_start|> (index 1) is not a stop.
    assert_eq!(&*derive_apr_cpu_stop_tokens(None, Some(&tok)), &[2, 3]);
}

/// #4295: a request reads the set derived at load; it never walks the vocab
/// again. The tokenizer changes after the state is built and the request's
/// stop set does not.
#[test]
fn a_request_reads_the_stop_set_derived_at_load() {
    let mut s = state_with(None, Some(2));
    if let Some(tok) = s.tokenizer.as_mut() {
        tok.vocab = Arc::from(["<|im_end|>".to_string()]);
        tok.eos_token_id = Some(7);
    }
    assert_eq!(apr_cpu_stop_tokens(&s), vec![2]);
}

/// Each request clones the state, once under the lock that all requests share. The clone
/// must point at the same tables, not hold its own copy of every token and merge rule.
#[test]
fn a_cloned_state_shares_the_tokenizer_tables() {
    let mut s = state_with(Some(embedded(Some(1), &[("<|im_end|>", 1)])), None);
    let mut sibling = tokenizer_json(2);
    sibling.vocab = Arc::from(["a".to_string(), "b".to_string()]);
    s.tokenizer = Some(sibling);
    let request = s.clone();

    let tables = |s: &AprServerState| {
        let embedded = s.embedded_tokenizer.as_ref().expect("embedded");
        let sibling = s.tokenizer.as_ref().expect("sibling");
        (
            std::ptr::from_ref::<realizar::apr::BpeTokenizer>(embedded),
            sibling.vocab.as_ptr(),
            Arc::as_ptr(&sibling.tokenizer),
        )
    };
    assert_eq!(tables(&s), tables(&request));
}

/// The logprobs endpoint reads the embedded vocabulary through a second tokenizer type. It
/// is built once per model, whichever clone of the state asks first, and is the one a fresh
/// build gives.
#[test]
fn falsify_ptc_003_the_logprobs_tokenizer_is_built_once_and_equals_a_fresh_one() {
    let words = ["<unk>", "a", "\u{120}b", "\u{c3}\u{a9}"];
    let ids: Vec<String> = words.iter().map(|w| (*w).to_string()).collect();
    let mut bpe = embedded(None, &[]);
    bpe.id_to_token.clone_from(&ids);
    let s = state_with(Some(bpe), None);
    let request = s.clone();

    let of = |s: &AprServerState| {
        let embedded = s.embedded_tokenizer.as_ref().expect("embedded");
        embedded.logprobs_tokenizer().expect("builds")
    };
    assert!(Arc::ptr_eq(&of(&request), &of(&s)));

    let fresh = realizar::tokenizer::BPETokenizer::new(ids, vec![], "<unk>").expect("builds");
    for tokens in [&[0u32][..], &[1], &[2], &[3], &[1, 2, 3, 1]] {
        assert_eq!(
            of(&s).decode(tokens).expect("decodes"),
            fresh.decode(tokens).expect("decodes")
        );
    }

    // A vocabulary the type refuses stays refused, with the same words.
    let empty = state_with(Some(embedded(None, &[])), None);
    let refused = realizar::tokenizer::BPETokenizer::new(vec![], vec![], "<unk>");
    let again = |s: &AprServerState| {
        let embedded = s.embedded_tokenizer.as_ref().expect("embedded");
        embedded.logprobs_tokenizer().err()
    };
    assert_eq!(again(&empty), refused.err().map(|e| e.to_string()));
    assert_eq!(again(&empty.clone()), again(&empty));
}
