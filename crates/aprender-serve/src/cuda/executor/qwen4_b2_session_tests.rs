use super::*;
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};

#[test]
#[ignore = "requires CUDA GPU"]
fn test_qwen4_b2_gpu_session_multilayer_accept_and_lossless_rollback() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (h, nk, dk, nv, dv, vocab) = (64usize, 2usize, 8usize, 4usize, 32usize, 128usize);
    let cfg = Qwen4B2Config::new(
        h as u32,
        32,
        4,
        2,
        4,
        32,
        nk as u32,
        dk as u32,
        nv as u32,
        dv as u32,
        vocab as u32,
        1e-6,
    )
    .expect("cfg");
    let mut session = Qwen4B2GpuSession::new(&ctx, cfg, 2, 1, 64, true).expect("session");
    assert_eq!(session.gdn_states().len(), 2);
    assert!(session.telemetry().mtp_enabled);
    assert!(session.telemetry().ple_layer_ran);

    // GDN inputs
    let q0 = GpuBuffer::from_host(&ctx, &vec![0.3f32; nk * dk]).expect("q0");
    let k0 = GpuBuffer::from_host(&ctx, &vec![0.4f32; nk * dk]).expect("k0");
    let v0 = GpuBuffer::from_host(&ctx, &vec![0.5f32; nv * dv]).expect("v0");
    let al0 = GpuBuffer::from_host(&ctx, &vec![0.1f32; nv]).expect("al0");
    let br0 = GpuBuffer::from_host(&ctx, &vec![0.2f32; nv]).expect("br0");
    let q1 = GpuBuffer::from_host(&ctx, &vec![0.25f32; nk * dk]).expect("q1");
    let k1 = GpuBuffer::from_host(&ctx, &vec![0.35f32; nk * dk]).expect("k1");
    let v1 = GpuBuffer::from_host(&ctx, &vec![0.45f32; nv * dv]).expect("v1");
    let al1 = GpuBuffer::from_host(&ctx, &vec![-0.1f32; nv]).expect("al1");
    let br1 = GpuBuffer::from_host(&ctx, &vec![0.3f32; nv]).expect("br1");
    let dt = GpuBuffer::from_host(&ctx, &vec![0.05f32; nv]).expect("dt");
    let ssm_a = GpuBuffer::from_host(&ctx, &vec![-0.4f32; nv]).expect("a");
    let mut o0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("o0");
    let mut o1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("o1");

    // LM-head weights picking tok0=17 for x_pos and tok1=91 for x_neg
    let mut w_lm = vec![0u16; vocab * h];
    for c in 0..h {
        w_lm[17 * h + c] = (1.0f32.to_bits() >> 16) as u16;
        w_lm[91 * h + c] = ((-1.0f32).to_bits() >> 16) as u16;
    }
    let dw_lm = GpuBuffer::from_host(&ctx, &w_lm).expect("w_lm");
    let dx_pos = GpuBuffer::from_host(&ctx, &vec![1.0f32; h]).expect("x_pos");
    let dx_neg = GpuBuffer::from_host(&ctx, &vec![-1.0f32; h]).expect("x_neg");
    let mut d_logits = GpuBuffer::from_host(&ctx, &vec![0.0f32; vocab]).expect("logits");
    let mut d_id = GpuBuffer::from_host(&ctx, &[0u32]).expect("id");

    // Step 1: ACCEPT path (draft_tok=17 == tok0=17) -> pos 0 -> 2, updated GDN states kept!
    assert_eq!(session.begin_b2_step(&stream).expect("begin 1"), 0);
    for layer in 0..2 {
        session
            .step_b2_gdn_layer(
                layer, &stream, &q0, &k0, &v0, &al0, &br0, &q1, &k1, &v1, &al1, &br1, &dt, &ssm_a,
                &mut o0, &mut o1,
            )
            .expect("gdn step 1");
    }
    let out1 = session
        .verify_and_finalize_b2_step(
            &stream,
            &dx_pos,
            &dx_neg,
            &dw_lm,
            &mut d_logits,
            &mut d_id,
            17,
        )
        .expect("verify 1");
    assert_eq!(
        out1,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 17,
            tok1: 91,
            next_pos: 2,
        }
    );
    assert_eq!(session.cur_pos(), 2);

    // Record accepted GDN states on both layers
    let st_len = nv * dv * dk;
    let mut after_accept = [vec![0.0f32; st_len], vec![0.0f32; st_len]];
    for layer in 0..2 {
        session.gdn_states()[layer]
            .copy_to_host(&mut after_accept[layer])
            .expect("read st");
        assert!(
            after_accept[layer].iter().any(|&v| v.abs() > 1e-4),
            "layer {layer} state must be non-zero after accept"
        );
    }

    // Step 2: REJECT path (draft_tok=5 != tok0=17) -> pos 2 -> 3, GDN states restored bit-for-bit!
    assert_eq!(session.begin_b2_step(&stream).expect("begin 2"), 2);
    for layer in 0..2 {
        session
            .step_b2_gdn_layer(
                layer, &stream, &q0, &k0, &v0, &al0, &br0, &q1, &k1, &v1, &al1, &br1, &dt, &ssm_a,
                &mut o0, &mut o1,
            )
            .expect("gdn step 2");
    }
    let out2 = session
        .verify_and_finalize_b2_step(
            &stream,
            &dx_pos,
            &dx_neg,
            &dw_lm,
            &mut d_logits,
            &mut d_id,
            5,
        )
        .expect("verify 2");
    assert_eq!(
        out2,
        Qwen4MtpVerifyOutcome::RejectedDraft {
            tok0: 17,
            next_pos: 3,
        }
    );
    assert_eq!(session.cur_pos(), 3);
    assert_eq!(session.telemetry().accepted, 1);
    assert_eq!(session.telemetry().rollbacks, 1);

    let mut after_rollback = vec![0.0f32; st_len];
    for layer in 0..2 {
        session.gdn_states()[layer]
            .copy_to_host(&mut after_rollback)
            .expect("read st after rollback");
        assert_eq!(
            after_rollback, after_accept[layer],
            "layer {layer} GDN state must match pre-step snapshot bit-for-bit after rollback"
        );
    }

    // Step 3: NaN fail-closed -> Err without mutating cursor or telemetry
    let dx_nan = GpuBuffer::from_host(&ctx, &vec![f32::NAN; h]).expect("x_nan");
    let err = session
        .verify_and_finalize_b2_step(
            &stream,
            &dx_nan,
            &dx_neg,
            &dw_lm,
            &mut d_logits,
            &mut d_id,
            17,
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("NaN sentinel"), "unexpected err: {err}");
    assert_eq!(session.cur_pos(), 3);
    assert_eq!(session.telemetry().steps, 2);
}
