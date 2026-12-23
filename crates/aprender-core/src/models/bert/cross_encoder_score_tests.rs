use super::*;

#[test]
fn cross_encoder_score_leaves_autograd_tape_empty() {
    let config = BertConfig {
        hidden_dim: 8,
        num_layers: 1,
        num_heads: 2,
        intermediate_dim: 16,
        vocab_size: 32,
        max_position_embeddings: 16,
        type_vocab_size: 2,
        ..BertConfig::minilm_l6()
    };
    let model = CrossEncoder::new(&config, 1, true);
    let input_ids = [1u32, 5, 2, 7, 2];
    let token_type_ids = [0u32, 0, 0, 1, 1];

    crate::autograd::clear_graph();
    let score = model.score(&input_ids, &token_type_ids);
    assert!(score.is_finite());
    assert_eq!(
        crate::autograd::graph_tape_len(),
        0,
        "CrossEncoder::score must run inside no_grad and leave the tape empty"
    );

    // Control: forward() stays outside no_grad so training retains gradients.
    let _ = model.forward(&input_ids, &token_type_ids);
    assert!(
        crate::autograd::graph_tape_len() > 0,
        "CrossEncoder::forward must still record on the tape"
    );
    crate::autograd::clear_graph();
}
