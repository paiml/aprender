use presentar_core::parity_soak::{snapshot_from_mvu, verify_cross_target_parity, ParityLayoutBox};
use presentar_core::state_hash::{StateHashError, StateNode};
use presentar_core::{MvuApp, MvuController, MvuError, Subscription, MAX_MVU_REENTRY};

#[derive(Debug, Clone, PartialEq, Eq)]
enum TestMsg {
    Push(char),
    Branch,
    Chain(usize),
    FanOut,
    SetNaNWithFollowUp,
    ClearNaN,
    Tick(u64),
}

struct TraceApp {
    log: String,
    x: f32,
    interval_ms: u64,
}

impl TraceApp {
    fn new(interval_ms: u64) -> Self {
        Self {
            log: String::new(),
            x: 0.0,
            interval_ms,
        }
    }
}

impl MvuApp for TraceApp {
    type Msg = TestMsg;

    fn update(&mut self, msg: Self::Msg) -> Vec<Self::Msg> {
        match msg {
            TestMsg::Push(c) => {
                self.log.push(c);
                if c == 'A' {
                    vec![TestMsg::Push('C')]
                } else {
                    Vec::new()
                }
            }
            TestMsg::Branch => {
                self.log.push('S');
                vec![TestMsg::Push('A'), TestMsg::Push('B')]
            }
            TestMsg::Chain(rem) => {
                self.log.push('.');
                if rem > 0 {
                    vec![TestMsg::Chain(rem - 1)]
                } else {
                    Vec::new()
                }
            }
            TestMsg::FanOut => {
                self.log.push('F');
                vec![TestMsg::FanOut, TestMsg::Push('S')]
            }
            TestMsg::SetNaNWithFollowUp => {
                self.x = f32::NAN;
                vec![TestMsg::Push('L')]
            }
            TestMsg::ClearNaN => {
                self.x = 0.0;
                self.log.push('R');
                Vec::new()
            }
            TestMsg::Tick(t) => {
                self.log.push_str(&format!("[{t}]"));
                Vec::new()
            }
        }
    }

    fn subscriptions(&self) -> Subscription<Self::Msg> {
        if self.interval_ms == 0 {
            Subscription::None
        } else {
            Subscription::EveryMs {
                interval_ms: self.interval_ms,
                on_tick: TestMsg::Tick,
            }
        }
    }

    fn state_node(&self) -> StateNode {
        StateNode {
            x: self.x,
            y: 0.0,
            width: 10.0,
            height: 10.0,
            visible: true,
            dirty: false,
            label: self.log.clone(),
            children: Vec::new(),
        }
    }
}

#[test]
fn mvu_controller_enforces_fifo_reentry_and_sequence_numbers() {
    let mut ctrl = MvuController::new(TraceApp::new(0));
    assert_eq!(ctrl.seq(), 0);
    let d0 = ctrl.digest().expect("initial digest");

    // Branch -> enqueues [A, B]; A enqueues C at the BACK of the FIFO queue -> S, A, B, C.
    let steps = ctrl.dispatch(TestMsg::Branch).expect("fifo drain");
    assert_eq!(ctrl.app().log, "SABC");
    assert_eq!(ctrl.seq(), 4);
    assert_eq!(steps.len(), 4);
    assert_eq!(
        steps.iter().map(|s| s.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        steps.iter().map(|s| s.msg.clone()).collect::<Vec<_>>(),
        vec![
            TestMsg::Branch,
            TestMsg::Push('A'),
            TestMsg::Push('B'),
            TestMsg::Push('C'),
        ]
    );
    assert_ne!(steps[0].digest, d0);
    assert_ne!(steps[0].digest, steps[1].digest);
    assert_eq!(steps[3].digest, ctrl.digest().expect("final digest"));
}

#[test]
fn mvu_controller_reentry_cap_exact_boundary_and_queue_reset() {
    // Exactly MAX_MVU_REENTRY steps (initial + 63 follow-ups) succeeds; +1 fails closed.
    let mut ok_ctrl = MvuController::new(TraceApp::new(0));
    let steps = ok_ctrl
        .dispatch(TestMsg::Chain(MAX_MVU_REENTRY - 1))
        .expect("exact limit succeeds");
    assert_eq!(steps.len(), MAX_MVU_REENTRY);
    assert_eq!(ok_ctrl.seq(), MAX_MVU_REENTRY as u64);

    let mut boundary_err = MvuController::new(TraceApp::new(0));
    assert_eq!(
        boundary_err.dispatch(TestMsg::Chain(MAX_MVU_REENTRY)),
        Err(MvuError::ReentryLimitExceeded {
            limit: MAX_MVU_REENTRY
        })
    );
    assert_eq!(
        boundary_err.app().log.len(),
        MAX_MVU_REENTRY,
        "re-entry cap must reject before executing step 65"
    );

    // FanOut enqueues two siblings per step so queued entries remain at step 64;
    // hitting the cap MUST fail closed AND clear all leftover siblings.
    let mut err_ctrl = MvuController::new(TraceApp::new(0));
    let err = err_ctrl
        .dispatch(TestMsg::FanOut)
        .expect_err("fan-out must hit re-entry cap");
    assert_eq!(
        err,
        MvuError::ReentryLimitExceeded {
            limit: MAX_MVU_REENTRY
        }
    );
    assert!(err.to_string().contains("64"));

    // Subsequent dispatch runs cleanly with zero leftover FanOut/Push('S') siblings.
    let after = err_ctrl
        .dispatch(TestMsg::Push('Z'))
        .expect("queue cleared after limit error");
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].msg, TestMsg::Push('Z'));
}

#[test]
fn mvu_controller_fails_closed_on_non_finite_state_and_ticks_deterministically() {
    let mut nan_ctrl = MvuController::new(TraceApp::new(0));
    let err = nan_ctrl
        .dispatch(TestMsg::SetNaNWithFollowUp)
        .expect_err("NaN must fail closed");
    assert!(matches!(
        err,
        MvuError::StateHash(StateHashError::NonFiniteFloat { field: "x", .. })
    ));
    assert!(err.to_string().contains("non-finite"));
    assert_eq!(nan_ctrl.seq(), 0);
    let snap_err = snapshot_from_mvu(&nan_ctrl, Vec::new())
        .expect_err("snapshot_from_mvu must fail closed on NaN state");
    assert!(matches!(
        snap_err,
        MvuError::StateHash(StateHashError::NonFiniteFloat { field: "x", .. })
    ));

    // StateHash error MUST also clear queued follow-ups ('L' must not run after recovery).
    let recovered = nan_ctrl
        .dispatch(TestMsg::ClearNaN)
        .expect("queue cleared after state_hash error");
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].msg, TestMsg::ClearNaN);
    assert_eq!(nan_ctrl.app().log, "R");

    // Virtual-clock ticks produce byte-identical TargetRenderSnapshots.
    let mut a = MvuController::new(TraceApp::new(250));
    let mut b = MvuController::new(TraceApp::new(250));
    assert!(a.tick(0.0).expect("t0").is_empty());
    assert!(b.tick(0.0).expect("t0").is_empty());
    let sa = a.tick(500.0).expect("t500");
    let sb = b.tick(500.0).expect("t500");
    assert_eq!(sa.len(), 2);
    assert_eq!(sa, sb);
    assert_eq!(a.app().log, "[250][500]");

    let boxes = vec![ParityLayoutBox {
        id: "root".into(),
        x: 0,
        y: 0,
        w: 10,
        h: 10,
    }];
    let snap_a = snapshot_from_mvu(&a, boxes.clone()).expect("snap a");
    let snap_b = snapshot_from_mvu(&b, boxes.clone()).expect("snap b");
    assert_eq!(snap_a.boxes, boxes);
    assert_eq!(snap_b.boxes, boxes);
    verify_cross_target_parity(&snap_a, &snap_b).expect("parity must hold");

    // Diverging one controller breaks parity.
    b.dispatch(TestMsg::Push('X')).expect("diverge b");
    let snap_b2 = snapshot_from_mvu(&b, boxes).expect("snap b2");
    assert!(verify_cross_target_parity(&snap_a, &snap_b2).is_err());
}

struct DefaultSubApp(u32);

impl MvuApp for DefaultSubApp {
    type Msg = u32;
    fn update(&mut self, msg: Self::Msg) -> Vec<Self::Msg> {
        self.0 += msg;
        Vec::new()
    }
    fn state_node(&self) -> StateNode {
        StateNode {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            visible: true,
            dirty: false,
            label: self.0.to_string(),
            children: Vec::new(),
        }
    }
}

#[test]
fn mvu_app_default_subscriptions_emits_no_ticks() {
    assert!(matches!(
        DefaultSubApp(0).subscriptions(),
        Subscription::None
    ));
    let mut ctrl = MvuController::new(DefaultSubApp(0));
    for t in [0.0, 1_000.0, 2_000.0, 3_000.0] {
        assert!(ctrl.tick(t).expect("tick").is_empty());
    }
    assert_eq!(ctrl.seq(), 0);
    assert_eq!(ctrl.app().0, 0);
}
