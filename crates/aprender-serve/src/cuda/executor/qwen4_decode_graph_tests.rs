use super::{Qwen4DecodeGraphRunner, Qwen4MoeGraphBuffers, Qwen4SlotCursor};
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};

fn make_q8_0_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let n_blocks = (rows * cols) / 32;
    let mut bytes = Vec::with_capacity(n_blocks * 34);
    for b in 0..n_blocks {
        // f16 0.03125 = 0x2800
        bytes.extend_from_slice(&0x2800u16.to_le_bytes());
        for i in 0..32 {
            let q = (((b * 7 + seed * 13 + i * 5) % 15) as i8) - 7;
            bytes.push(q as u8);
        }
    }
    bytes
}

fn build_buffers(
    ctx: &CudaContext,
    n_embd: usize,
    n_ff: usize,
    n_exp: usize,
    top_k: usize,
) -> Qwen4MoeGraphBuffers {
    let x: Vec<f32> = (0..n_embd)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let shexp_h: Vec<f32> = (0..n_ff).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
    Qwen4MoeGraphBuffers {
        x: GpuBuffer::from_host(ctx, &x).expect("x"),
        gate_exps: GpuBuffer::from_host(ctx, &make_q8_0_matrix(n_exp * n_ff, n_embd, 1))
            .expect("g"),
        up_exps: GpuBuffer::from_host(ctx, &make_q8_0_matrix(n_exp * n_ff, n_embd, 2)).expect("u"),
        down_exps: GpuBuffer::from_host(ctx, &make_q8_0_matrix(n_exp * n_embd, n_ff, 3))
            .expect("d"),
        top_ids: GpuBuffer::from_host(ctx, &[0u32, 2u32, u32::MAX][..top_k]).expect("ids"),
        top_weights: GpuBuffer::from_host(ctx, &[0.6f32, 0.4, 0.0][..top_k]).expect("wts"),
        hidden_mid: GpuBuffer::new(ctx, top_k * n_ff).expect("mid"),
        shexp_hidden: GpuBuffer::from_host(ctx, &shexp_h).expect("sh"),
        down_shexp: GpuBuffer::from_host(ctx, &make_q8_0_matrix(n_embd, n_ff, 4)).expect("sd"),
        shexp_gate: GpuBuffer::from_host(ctx, &[0.75f32]).expect("sg"),
        out: GpuBuffer::new(ctx, n_embd).expect("out"),
    }
}

#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_decode_graph_capture_replay_matches_eager_and_supports_inplace_routing() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (n_embd, n_ff, n_exp, top_k) = (64usize, 32usize, 4usize, 3usize);
    let mut bufs = build_buffers(&ctx, n_embd, n_ff, n_exp, top_k);
    let mut runner = Qwen4DecodeGraphRunner::new(
        &ctx,
        n_embd as u32,
        n_ff as u32,
        n_exp as u32,
        top_k as u32,
        128,
    )
    .expect("runner");

    // Fail-closed before capture and on undersized buffers (soundness check).
    assert!(runner.replay(&stream).is_err());
    let mut bad_bufs = build_buffers(&ctx, n_embd, n_ff, n_exp, top_k);
    bad_bufs.top_ids = GpuBuffer::from_host(&ctx, &[0u32]).expect("short ids");
    assert!(runner.launch_eager(&stream, &bad_bufs, false).is_err());
    assert!(runner.capture(&stream, bad_bufs, false).is_err());

    // 1. Eager reference output for routing [0, 2, sentinel] (launch_eager syncs internally).
    runner.launch_eager(&stream, &bufs, true).expect("eager1");
    let mut eager1 = vec![0.0f32; n_embd];
    bufs.out.copy_to_host(&mut eager1).expect("d2h eager1");

    // 2. Transfer ownership of buffers into capture + replay -> exact bit parity.
    bufs.out
        .copy_from_host(&vec![0.0f32; n_embd])
        .expect("zero");
    runner.capture(&stream, bufs, true).expect("capture");
    runner.replay(&stream).expect("replay1");
    stream.synchronize().expect("sync2");
    let mut graph1 = vec![0.0f32; n_embd];
    runner
        .buffers()
        .expect("owned bufs")
        .out
        .copy_to_host(&mut graph1)
        .expect("d2h graph1");
    assert_eq!(
        graph1, eager1,
        "captured graph replay must match eager bit-for-bit"
    );
    assert!(runner.telemetry.graph_captured);
    assert!(runner.telemetry.ple_layer_ran);
    assert_eq!(runner.telemetry.replay_count, 1);
    assert_eq!(runner.telemetry.total_launches(), 4);

    // 3. Reject out-of-range routing id, then mutate valid [1, 3, 0] in place and replay WITHOUT re-capture.
    assert!(runner
        .update_routing(&[4u32, 0u32, 0u32], &[0.5f32, 0.3, 0.2])
        .is_err());
    runner
        .update_routing(&[1u32, 3u32, 0u32], &[0.5f32, 0.3, 0.2])
        .expect("update_routing");
    runner.replay(&stream).expect("replay2");
    stream.synchronize().expect("sync3");
    let mut graph2 = vec![0.0f32; n_embd];
    runner
        .buffers()
        .expect("owned bufs")
        .out
        .copy_to_host(&mut graph2)
        .expect("d2h graph2");

    let mut bufs2 = build_buffers(&ctx, n_embd, n_ff, n_exp, top_k);
    bufs2
        .top_ids
        .copy_from_host(&[1u32, 3u32, 0u32])
        .expect("ids2b");
    bufs2
        .top_weights
        .copy_from_host(&[0.5f32, 0.3, 0.2])
        .expect("wts2b");
    runner.launch_eager(&stream, &bufs2, true).expect("eager2");
    stream.synchronize().expect("sync4");
    let mut eager2 = vec![0.0f32; n_embd];
    bufs2.out.copy_to_host(&mut eager2).expect("d2h eager2");
    assert_eq!(
        graph2, eager2,
        "in-place indirect routing replay must match eager"
    );
    assert_ne!(graph2, graph1, "routing change must change output");
}

#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_slot_cursor_and_mtp_verify_accept_and_rollback_on_device() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    assert!(Qwen4SlotCursor::new(&ctx, 0).is_err());

    let mut runner = Qwen4DecodeGraphRunner::new(&ctx, 64, 32, 4, 2, 16).expect("runner");
    assert_eq!(runner.cursor.pos(), 0);
    assert_eq!(runner.cursor.read_device_pos().expect("read0"), 0);
    assert_ne!(runner.cursor.device_ptr(), 0);

    // Speculate + accept: advances device pos by +2.
    runner.cursor.begin_mtp_speculation();
    assert!(runner.verify_mtp_step(42, 42).expect("accept"));
    assert_eq!(runner.cursor.pos(), 2);
    assert_eq!(runner.cursor.read_device_pos().expect("read2"), 2);
    assert_eq!(runner.telemetry.mtp_drafts_proposed, 1);
    assert_eq!(runner.telemetry.mtp_drafts_accepted, 1);
    assert_eq!(runner.telemetry.mtp_rollbacks, 0);

    // Speculate + advance provisionally + reject: rolls back to checkpoint + 1 (3).
    runner.cursor.begin_mtp_speculation();
    runner.cursor.advance(2).expect("provisional");
    assert_eq!(runner.cursor.read_device_pos().expect("read4"), 4);
    assert!(!runner.verify_mtp_step(99, 7).expect("reject"));
    assert_eq!(runner.cursor.pos(), 3);
    assert_eq!(runner.cursor.read_device_pos().expect("read3"), 3);
    assert_eq!(runner.telemetry.mtp_drafts_proposed, 2);
    assert_eq!(runner.telemetry.mtp_drafts_accepted, 1);
    assert_eq!(runner.telemetry.mtp_rollbacks, 1);

    // Reject/commit without checkpoint fail closed; exact max_seq boundary accepted, +1 refused.
    assert!(runner.cursor.rollback_mtp_reject().is_err());
    assert!(runner.cursor.commit_mtp_accept(2).is_err());
    assert_eq!(runner.cursor.advance(13).expect("at max_seq=16"), 16);
    assert!(runner.cursor.advance(1).is_err());
}

#[test]
fn check_buffer_lens_refuses_overflow_unaligned_and_undersized() {
    let huge = 1usize << 31;
    let err_ovf = Qwen4DecodeGraphRunner::check_buffer_lens(huge, huge, huge, 1, [0; 11])
        .expect_err("must refuse usize product overflow");
    assert!(err_ovf.to_string().contains("size overflow"), "{err_ovf}");

    let err_align = Qwen4DecodeGraphRunner::check_buffer_lens(64, 33, 4, 2, [usize::MAX; 11])
        .expect_err("must refuse non-multiple-of-32 n_ff");
    assert!(
        err_align.to_string().contains("multiples of 32"),
        "{err_align}"
    );
    for (ne, nf, nx, tk, needle) in [
        (65, 32, 4, 2, "multiples of 32"),
        (0, 32, 4, 2, "multiples of 32"),
        (64, 0, 4, 2, "multiples of 32"),
        (64, 32, 1, usize::MAX, "size overflow"),
    ] {
        let e = Qwen4DecodeGraphRunner::check_buffer_lens(ne, nf, nx, tk, [usize::MAX; 11])
            .expect_err("must refuse");
        assert!(e.to_string().contains(needle), "expected {needle} in {e}");
    }

    // Routing ID guard (pure CPU): num_experts-1 and u32::MAX allowed, == num_experts refused.
    Qwen4DecodeGraphRunner::check_routing_ids(&[0, 3, u32::MAX], 4).expect("valid routing ids");
    let e_oob = Qwen4DecodeGraphRunner::check_routing_ids(&[4, 0], 4).expect_err("oob");
    assert!(e_oob.to_string().contains("out of range"), "{e_oob}");

    // combine_launch_sync preserves both launch and sync errors when both fail.
    let mk = |s: &str| trueno_gpu::GpuError::InvalidLaunchConfig(s.into());
    assert!(Qwen4DecodeGraphRunner::combine_launch_sync(Ok(()), Ok(())).is_ok());
    let e_l = Qwen4DecodeGraphRunner::combine_launch_sync(Err(mk("launch err")), Ok(()))
        .expect_err("launch");
    assert!(e_l.to_string().contains("launch err"), "{e_l}");
    let e_s =
        Qwen4DecodeGraphRunner::combine_launch_sync(Ok(()), Err(mk("sync err"))).expect_err("sync");
    assert!(e_s.to_string().contains("sync err"), "{e_s}");
    let e_both =
        Qwen4DecodeGraphRunner::combine_launch_sync(Err(mk("launch err")), Err(mk("sync err")))
            .expect_err("both");
    let msg = e_both.to_string();
    assert!(
        msg.contains("launch err")
            && msg.contains("stream sync also failed")
            && msg.contains("sync err"),
        "{msg}"
    );

    let mut ok = [
        64,
        64,
        4 * 32 * 2 * 34,
        4 * 32 * 2 * 34,
        4 * 64 * 34,
        2,
        2,
        64,
        32,
        64 * 34,
        1,
    ];
    Qwen4DecodeGraphRunner::check_buffer_lens(64, 32, 4, 2, ok).expect("exact lens pass");
    ok[5] = 1;
    let err_short = Qwen4DecodeGraphRunner::check_buffer_lens(64, 32, 4, 2, ok)
        .expect_err("must refuse short top_ids");
    assert!(err_short.to_string().contains("too small"), "{err_short}");

    assert_eq!(
        Qwen4SlotCursor::checked_next(14, 2, 16).expect("exact boundary"),
        16
    );
    let e_seq = Qwen4SlotCursor::checked_next(15, 2, 16).expect_err("exceeds max_seq");
    assert!(e_seq.to_string().contains("exceeds max_seq"), "{e_seq}");
    let e_u32 = Qwen4SlotCursor::checked_next(u32::MAX, 1, u32::MAX).expect_err("u32 overflow");
    assert!(e_u32.to_string().contains("exceeds max_seq"), "{e_u32}");
}
