//! MHW-HYBRID-02 unit tests: cold-expert CPU SwiGLU, in-place accumulation, and hot-expert ranking.

use super::{accumulate_expert_in_place, execute_cold_expert_swiglu, HotExpertTracker};

#[test]
fn mhw_hybrid_02_hot_expert_tracker_ranks_deterministically() {
    let mut tr = HotExpertTracker::new();
    tr.record(0, 5);
    tr.record(0, 2);
    tr.record(0, 2);
    tr.record(1, 0);
    tr.record(1, 0);
    tr.record(0, 9);
    assert_eq!(tr.count(0, 2), 2);
    assert_eq!(tr.count(9, 9), 0);
    assert_eq!(tr.top_hot_experts(0), Vec::<(usize, usize)>::new());
    // (0,2) and (1,0) tie at count=2 -> (0,2) precedes (1,0); (0,5) precedes (0,9) at count=1
    assert_eq!(tr.top_hot_experts(3), vec![(0, 2), (1, 0), (0, 5)]);

    // 32 fresh HashMap seeds with 6 tied entries kill dropping tie-break then_with
    let tied = [(2, 3), (0, 9), (1, 1), (0, 2), (2, 0), (1, 4)];
    let expected = vec![(0, 2), (0, 9), (1, 1), (1, 4), (2, 0), (2, 3)];
    for _ in 0..32 {
        let mut t = HotExpertTracker::new();
        for &(l, e) in &tied {
            t.record(l, e);
        }
        assert_eq!(t.top_hot_experts(6), expected);
    }
}

#[test]
fn mhw_hybrid_02_cold_expert_swiglu_matches_closed_form_and_guards_shapes() {
    // hidden=2, inter=2; x = [1.0, 2.0]
    // W_gate = [[1, 0], [0, 1]] -> g = [1.0, 2.0]
    // W_up   = [[2, 1], [1, -1]] -> u = [4.0, -1.0]
    // W_down = [[1, 2], [3, -1]]
    let x = [1.0f32, 2.0];
    let w_gate = [1.0f32, 0.0, 0.0, 1.0];
    let w_up = [2.0f32, 1.0, 1.0, -1.0];
    let w_down = [1.0f32, 2.0, 3.0, -1.0];
    let out = execute_cold_expert_swiglu(&x, &w_gate, &w_up, &w_down, 2, 2)
        .expect("valid cold expert swiglu");
    let h0 = (1.0f32 / (1.0 + (-1.0f32).exp())) * 4.0;
    let h1 = (2.0f32 / (1.0 + (-2.0f32).exp())) * (-1.0);
    let want0 = h0 + 2.0 * h1;
    let want1 = 3.0 * h0 - h1;
    assert!(
        (out[0] - want0).abs() < 1e-5,
        "out[0]={} want={want0}",
        out[0]
    );
    assert!(
        (out[1] - want1).abs() < 1e-5,
        "out[1]={} want={want1}",
        out[1]
    );

    // Rectangular hidden_dim=3, inter_dim=2 kills all hidden/inter dimension swaps
    let rx = [1.0f32, 2.0, -1.0];
    let r_gate = [1.0f32, 0.0, 1.0, 0.0, 1.0, -1.0]; // g = [0.0, 3.0]
    let r_up = [2.0f32, 1.0, 0.0, 1.0, 0.0, 2.0]; // u = [4.0, -1.0]
    let r_down = [1.0f32, 2.0, 3.0, -1.0, -2.0, 4.0]; // 3x2
    let rout = execute_cold_expert_swiglu(&rx, &r_gate, &r_up, &r_down, 3, 2)
        .expect("rectangular 3x2 cold expert");
    let rh1 = (3.0f32 / (1.0 + (-3.0f32).exp())) * (-1.0);
    assert!((rout[0] - (2.0 * rh1)).abs() < 1e-5);
    assert!((rout[1] - (-rh1)).abs() < 1e-5);
    assert!((rout[2] - (4.0 * rh1)).abs() < 1e-5);

    // Fail-closed guards: zero dims, w_gate/w_up/w_down length mismatch, NaN/Inf weight
    assert!(execute_cold_expert_swiglu(&x, &w_gate, &w_up, &w_down, 0, 2).is_err());
    assert!(execute_cold_expert_swiglu(&x, &w_gate, &w_up, &w_down, 2, 0).is_err());
    assert!(execute_cold_expert_swiglu(&[1.0], &w_gate, &w_up, &w_down, 2, 2).is_err());
    assert!(execute_cold_expert_swiglu(&x, &w_gate[..3], &w_up, &w_down, 2, 2).is_err());
    assert!(execute_cold_expert_swiglu(&x, &w_gate, &w_up[..3], &w_down, 2, 2).is_err());
    assert!(execute_cold_expert_swiglu(&x, &w_gate, &w_up, &w_down[..3], 2, 2).is_err());

    let mut acc = vec![0.5f32, -0.5];
    accumulate_expert_in_place(&mut acc, &out, 0.25).expect("accumulate in place");
    assert!((acc[0] - (0.5 + 0.25 * want0)).abs() < 1e-5);
    assert!((acc[1] - (-0.5 + 0.25 * want1)).abs() < 1e-5);
    assert!(accumulate_expert_in_place(&mut acc, &out, f32::NAN).is_err());
    assert!(accumulate_expert_in_place(&mut acc, &out, f32::INFINITY).is_err());
    assert!(accumulate_expert_in_place(&mut acc, &out, f32::NEG_INFINITY).is_err());
    assert!(accumulate_expert_in_place(&mut acc, &[1.0], 0.5).is_err());
}
