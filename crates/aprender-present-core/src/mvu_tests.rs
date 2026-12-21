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
