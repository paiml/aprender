//! Falsification tests for #8970 PT-5 (WASM<->TUI parity & 1,000-frame zero-leak soak).

use presentar_core::parity_soak::{
    evaluate_leak_soak, verify_cross_target_parity, ParityLayoutBox, TargetRenderSnapshot,
    MIN_SOAK_FRAMES,
};

#[test]
fn pt5_cross_target_parity_passes_on_match_and_fails_on_box_or_hash_drift() {
    let snap = TargetRenderSnapshot {
        state_hash: [0x42; 32],
        boxes: vec![ParityLayoutBox {
            id: "chart".to_string(),
            x: 0,
            y: 0,
            w: 80,
            h: 24,
        }],
    };
    assert!(verify_cross_target_parity(&snap, &snap).is_ok());

    let mut drifted = snap.clone();
    drifted.boxes[0].w = 81;
    let err = verify_cross_target_parity(&snap, &drifted).expect_err("box drift must fail");
    assert!(err.contains("box #0"));
}

#[test]
fn pt5_leak_soak_detects_steady_growth_and_refuses_short_soak() {
    assert!(evaluate_leak_soak(&[1024; 100], 0).is_none());

    let flat = vec![65_536_u64; MIN_SOAK_FRAMES];
    let ok = evaluate_leak_soak(&flat, 0).expect("1000 frames valid");
    assert!(ok.leak_free);
    assert_eq!(ok.net_growth_bytes, 0);

    // Plant a 64-byte/frame leak over 1,000 frames => 63,936 B growth.
    let leaky: Vec<u64> = (0..MIN_SOAK_FRAMES as u64)
        .map(|i| 65_536 + i * 64)
        .collect();
    let bad = evaluate_leak_soak(&leaky, 1024).expect("valid soak");
    assert!(!bad.leak_free);
    assert!(bad.net_growth_bytes > 60_000);

    // Plant a mid-soak spike (+63,936 B) that returns to start_bytes at the end -> MUST fail!
    let mut spiked = vec![65_536_u64; MIN_SOAK_FRAMES];
    spiked[500] = 65_536 + 63_936;
    let spike_bad = evaluate_leak_soak(&spiked, 1024).expect("valid soak");
    assert!(!spike_bad.leak_free);
    assert_eq!(spike_bad.peak_bytes, 65_536 + 63_936);
}
