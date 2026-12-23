use super::*;

#[test]
fn classify_and_embed_leave_autograd_tape_empty() {
    // Building a model records the cached weight transposes, once per build.
    // Writing and loading an artifact builds two models and encodes the
    // probes, and the probes must add nothing.
    crate::autograd::clear_graph();
    drop(fixture_encoder_model());
    let one_build = crate::autograd::graph_tape_len();
    crate::autograd::clear_graph();
    let model = fixture_verified_model();
    assert_eq!(
        crate::autograd::graph_tape_len(),
        2 * one_build,
        "the probe encodes must leave nothing on the tape"
    );
    crate::autograd::clear_graph();

    let _ = model
        .classify(&ClassifyRequestDocument::new(["ok", "the quick brown fox"]))
        .expect("the fixture classifies");
    assert_eq!(
        crate::autograd::graph_tape_len(),
        0,
        "classify must run inside no_grad and leave the tape empty"
    );

    let _ = model
        .embed(&["ok".to_string(), "the quick brown fox".to_string()])
        .expect("the fixture embeds");
    assert_eq!(
        crate::autograd::graph_tape_len(),
        0,
        "embed must run inside no_grad and leave the tape empty"
    );

    // Control: direct encode_texts stays outside no_grad so training retains gradients.
    let _ = model
        .model()
        .encode_texts(&["ok"])
        .expect("direct encode_texts runs");
    assert!(
        crate::autograd::graph_tape_len() > 0,
        "direct encode_texts must still record on the tape for training"
    );
    crate::autograd::clear_graph();
}
