use presentar_core::state_hash::StateHashError;
use presentar_core::{
    BrickTraceFrame, MvuController, MvuError, TraceMonitorApp, TraceMsg, MAX_TRACE_FRAMES,
};

fn sample(name: &str, ms: f32) -> BrickTraceFrame {
    BrickTraceFrame {
        brick_name: name.to_string(),
        brick_ms: ms,
        alloc_count: 10,
        h2d_count: 3,
        sync_count: 2,
        tok_s: 42.5,
    }
}

#[test]
fn trace_monitor_ring_buffer_pause_select_reset_and_export() {
    assert_eq!(MAX_TRACE_FRAMES, 256);

    // Capacity 0 clamps to 1.
    let mut cap0 = MvuController::new(TraceMonitorApp::new(0));
    cap0.dispatch(TraceMsg::Sample(sample("a", 1.0)))
        .expect("a");
    cap0.dispatch(TraceMsg::Sample(sample("b", 2.0)))
        .expect("b");
    assert_eq!(cap0.app().frames().len(), 1);
    assert_eq!(cap0.app().frames()[0].brick_name, "b");

    // Capacity 2 retains newest 2 frames in FIFO order.
    let mut ctrl = MvuController::new(TraceMonitorApp::new(2));
    assert!(!ctrl.app().paused());
    assert_eq!(ctrl.app().selected_brick(), None);

    ctrl.dispatch(TraceMsg::Sample(sample("rms", 0.5)))
        .expect("rms");
    ctrl.dispatch(TraceMsg::Sample(sample("attn", 1.5)))
        .expect("attn");
    ctrl.dispatch(TraceMsg::Sample(sample("ffn", 2.5)))
        .expect("ffn");
    assert_eq!(ctrl.app().frames().len(), 2);
    assert_eq!(ctrl.app().frames()[0].brick_name, "attn");
    assert_eq!(ctrl.app().frames()[1].brick_name, "ffn");

    // SelectBrick boundary: len - 1 valid, len out of bounds -> None.
    let d_before_sel = ctrl.digest().expect("before sel");
    ctrl.dispatch(TraceMsg::SelectBrick(1)).expect("sel 1");
    assert_eq!(ctrl.app().selected_brick(), Some(1));
    assert_ne!(ctrl.digest().expect("after sel 1"), d_before_sel);

    ctrl.dispatch(TraceMsg::SelectBrick(2)).expect("sel oob");
    assert_eq!(ctrl.app().selected_brick(), None);
    ctrl.dispatch(TraceMsg::SelectBrick(0)).expect("sel 0");
    assert_eq!(ctrl.app().selected_brick(), Some(0));

    // TogglePause ignores incoming samples until unpaused.
    let d_unpaused = ctrl.digest().expect("unpaused");
    ctrl.dispatch(TraceMsg::TogglePause).expect("pause");
    assert!(ctrl.app().paused());
    assert_ne!(ctrl.digest().expect("paused"), d_unpaused);
    ctrl.dispatch(TraceMsg::Sample(sample("dropped", 9.0)))
        .expect("dropped while paused");
    assert_eq!(ctrl.app().frames().len(), 2);
    assert_eq!(ctrl.app().frames()[1].brick_name, "ffn");

    ctrl.dispatch(TraceMsg::TogglePause).expect("resume");
    assert!(!ctrl.app().paused());
    ctrl.dispatch(TraceMsg::Sample(sample("kv", 0.8)))
        .expect("kv");
    assert_eq!(ctrl.app().frames()[1].brick_name, "kv");

    // export_json round-trips cleanly.
    let json = ctrl.app().export_json().expect("export json");
    let decoded: TraceMonitorApp = serde_json::from_str(&json).expect("decode json");
    assert_eq!(&decoded, ctrl.app());

    // Reset clears both frames and selected_brick.
    ctrl.dispatch(TraceMsg::Reset).expect("reset");
    assert!(ctrl.app().frames().is_empty());
    assert_eq!(ctrl.app().selected_brick(), None);
}

#[test]
fn trace_monitor_state_digest_tracks_all_fields_and_rejects_non_finite() {
    // Distinct capacity changes digest.
    let d_cap2 = MvuController::new(TraceMonitorApp::new(2))
        .digest()
        .expect("cap2");
    let d_cap3 = MvuController::new(TraceMonitorApp::new(3))
        .digest()
        .expect("cap3");
    assert_ne!(d_cap2, d_cap3);

    // Every BrickTraceFrame field affects StateDigest.
    let base_frame = sample("q4k", 1.25);
    let mut base_ctrl = MvuController::new(TraceMonitorApp::new(4));
    base_ctrl
        .dispatch(TraceMsg::Sample(base_frame.clone()))
        .expect("base");
    let base_d = base_ctrl.digest().expect("base digest");

    let mutations: Vec<BrickTraceFrame> = vec![
        BrickTraceFrame {
            brick_name: "q6k".into(),
            ..base_frame.clone()
        },
        BrickTraceFrame {
            brick_ms: 2.25,
            ..base_frame.clone()
        },
        BrickTraceFrame {
            alloc_count: 11,
            ..base_frame.clone()
        },
        BrickTraceFrame {
            h2d_count: 4,
            ..base_frame.clone()
        },
        BrickTraceFrame {
            sync_count: 3,
            ..base_frame.clone()
        },
        BrickTraceFrame {
            tok_s: 43.5,
            ..base_frame
        },
    ];
    for mutated in mutations {
        let mut c = MvuController::new(TraceMonitorApp::new(4));
        c.dispatch(TraceMsg::Sample(mutated)).expect("mutated");
        assert_ne!(c.digest().expect("mut digest"), base_d);
    }

    // Non-finite brick_ms or tok_s fails closed with exact field & path.
    let mut nan_ms = MvuController::new(TraceMonitorApp::new(4));
    let err_ms = nan_ms
        .dispatch(TraceMsg::Sample(sample("bad", f32::NAN)))
        .expect_err("NaN brick_ms must fail");
    assert!(matches!(
        err_ms,
        MvuError::StateHash(StateHashError::NonFiniteFloat {
            field: "x",
            ref path
        }) if path == "root/0"
    ));

    let mut inf_tok = MvuController::new(TraceMonitorApp::new(4));
    let mut bad_tok = sample("bad", 1.0);
    bad_tok.tok_s = f32::INFINITY;
    let err_tok = inf_tok
        .dispatch(TraceMsg::Sample(bad_tok))
        .expect_err("Inf tok_s must fail");
    assert!(matches!(
        err_tok,
        MvuError::StateHash(StateHashError::NonFiniteFloat {
            field: "y",
            ref path
        }) if path == "root/0"
    ));
}
