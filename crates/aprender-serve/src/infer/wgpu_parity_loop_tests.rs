//! MHW-WGPU-01 unit tests: parity predicate (>= 0.999 + top-1) and early-stop probe loop.

use super::{
    wgpu_check_step_parity, wgpu_format_fallback_log, wgpu_gate_accepts, wgpu_guarded_generate,
    wgpu_parity_passes, wgpu_parse_parity_steps, wgpu_run_parity_loop,
};

#[test]
fn mhw_wgpu_01_parity_predicate_requires_0999_and_top1_match() {
    assert!(!wgpu_parity_passes(0.99, 42, 42));
    assert!(!wgpu_parity_passes(0.9989, 42, 42));
    assert!(wgpu_parity_passes(0.999, 42, 42));
    assert!(!wgpu_parity_passes(0.9999, 42, 43));
    assert!(!wgpu_parity_passes(f32::NAN, 42, 42));
    assert!(!wgpu_parity_passes(f32::INFINITY, 42, 42));
    assert!(!wgpu_parity_passes(f32::NEG_INFINITY, 42, 42));
    assert_eq!(wgpu_gate_accepts(Ok(())), Some(()));
    assert_eq!(wgpu_gate_accepts(Err("parity failed".into())), None);
    assert_eq!(wgpu_parse_parity_steps(None), 3);
    assert_eq!(wgpu_parse_parity_steps(Some("1")), 1);
    assert_eq!(wgpu_parse_parity_steps(Some("16")), 16);
    assert_eq!(wgpu_parse_parity_steps(Some("0")), 3);
    assert_eq!(wgpu_parse_parity_steps(Some("17")), 3);
    let log_line = wgpu_format_fallback_log("step 2/3");
    assert!(
        log_line.contains("attempting fallback: step 2/3"),
        "got: {log_line}"
    );

    // wgpu_guarded_generate must abort before decode when probe fails (kills dropping `?`)
    let mut decoded = false;
    let guard_err = wgpu_guarded_generate(
        || Err("cosine=0.884 < 0.999".into()),
        |s| s,
        || {
            decoded = true;
            Ok(42u32)
        },
    )
    .expect_err("failed probe must block decode");
    assert!(!decoded, "decode must not run when parity probe fails");
    assert!(guard_err.contains("0.884"));
    assert_eq!(
        wgpu_guarded_generate(|| Ok(()), |s: String| s, || Ok(42u32)),
        Ok(42)
    );
    assert!(wgpu_check_step_parity(0.999, 7, 7, 0, 3).is_ok());
    assert!(wgpu_check_step_parity(0.99, 7, 7, 0, 3).is_err());
    let step2_err = wgpu_check_step_parity(0.9999, 7, 8, 1, 3)
        .expect_err("top1 mismatch at step 1/0-indexed must fail");
    assert!(step2_err.contains("step 2/3"), "got: {step2_err}");

    // Early-return loop must stop at step 2 (1-indexed) and never execute step 3
    let mut ran = 0usize;
    let loop_err = wgpu_run_parity_loop(3, |step| {
        ran += 1;
        Ok(if step == 1 {
            (0.9999, 7, 8)
        } else {
            (0.9999, 5, 5)
        })
    })
    .expect_err("step 2 mismatch must stop loop early");
    assert_eq!(ran, 2);
    assert!(loop_err.contains("step 2/3"), "got: {loop_err}");
    // Step 3/3 failure kills `0..steps -> 0..steps-1`
    let step3_err = wgpu_run_parity_loop(3, |step| {
        Ok(if step == 2 {
            (0.9999, 7, 8)
        } else {
            (0.9999, 5, 5)
        })
    })
    .expect_err("step 3 mismatch must fail");
    assert!(step3_err.contains("step 3/3"), "got: {step3_err}");
    assert!(wgpu_run_parity_loop(3, |_| Ok((0.9995, 5, 5))).is_ok());
}
