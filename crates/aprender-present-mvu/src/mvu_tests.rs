use super::*;

struct UnitApp;

impl MvuApp for UnitApp {
    type Msg = ();

    fn update(&mut self, (): ()) -> Vec<()> {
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
            label: "u".into(),
            children: Vec::new(),
        }
    }
}

#[test]
fn seq_saturates_at_u64_max() {
    let mut ctrl = MvuController::new(UnitApp);
    ctrl.seq = u64::MAX;
    let steps = ctrl.dispatch(()).expect("saturating dispatch");
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].seq, u64::MAX);
    assert_eq!(ctrl.seq(), u64::MAX);
}

/// Appends its message and sends the next smaller one.
struct Countdown(Vec<u32>);

impl MvuApp for Countdown {
    type Msg = u32;

    fn update(&mut self, msg: u32) -> Vec<u32> {
        self.0.push(msg);
        msg.checked_sub(1).into_iter().collect()
    }

    fn state_node(&self) -> StateNode {
        UnitApp.state_node()
    }
}

/// Runs without the feature `digest` too, unlike the tests of `aprender-present-core`.
#[test]
fn messages_run_in_order_until_the_limit() {
    let mut ctrl = MvuController::new(Countdown(Vec::new()));
    let steps = ctrl.dispatch(3).expect("below the limit");
    let seen: Vec<_> = steps.iter().map(|s| (s.seq, s.msg)).collect();
    assert_eq!(seen, [(1, 3), (2, 2), (3, 1), (4, 0)]);
    assert_eq!(ctrl.app().0, [3, 2, 1, 0]);
    let limit = MAX_MVU_REENTRY;
    let err = ctrl.dispatch(1000).expect_err("beyond the limit");
    assert_eq!(err, MvuError::ReentryLimitExceeded { limit });
    assert_eq!(
        err.to_string(),
        "MVU re-entry queue exceeded limit of 64 steps"
    );
    assert_eq!(ctrl.tick(0.0), Ok(vec![]), "nothing is left over");
}
