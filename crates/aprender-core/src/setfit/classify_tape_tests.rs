use super::*;

#[test]
fn write_and_load_setfit_apr_leave_autograd_tape_empty() {
    // Control: building an encoder directly outside no_grad records its cached
    // weight transposes, so the zero assertions below are non-vacuous.
    crate::autograd::clear_graph();
    drop(fixture_encoder_model());
    assert!(
        crate::autograd::graph_tape_len() > 0,
        "direct from_bundle_parts outside no_grad must record on the tape"
    );

    crate::autograd::clear_graph();
    let view = crate::setfit::artifact::fixture::fixture_view_full_pin_shape();
    let bytes =
        crate::setfit::artifact::write_setfit_apr(&view).expect("the fixture view is writable");
    assert_eq!(
        crate::autograd::graph_tape_len(),
        0,
        "write_setfit_apr must leave the autograd tape empty"
    );

    let _model =
        crate::setfit::artifact::load_setfit_apr(&bytes).expect("the fixture artifact verifies");
    assert_eq!(
        crate::autograd::graph_tape_len(),
        0,
        "load_setfit_apr must leave the autograd tape empty"
    );
}

#[test]
fn classify_and_embed_leave_autograd_tape_empty() {
    crate::autograd::clear_graph();
    let model = fixture_verified_model();
    assert_eq!(
        crate::autograd::graph_tape_len(),
        0,
        "writing and loading the verified model must leave nothing on the tape"
    );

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
