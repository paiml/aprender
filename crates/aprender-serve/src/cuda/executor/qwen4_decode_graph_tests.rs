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
fn qwen4_decode_graph_capture_replay_matches_eager_and_supports_inplace_routing() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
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

    // Fail-closed before capture.
    assert!(runner.replay(&stream).is_err());

    // 1. Eager reference output for routing [0, 2, sentinel].
    runner.launch_eager(&stream, &bufs, true).expect("eager1");
    stream.synchronize().expect("sync1");
    let mut eager1 = vec![0.0f32; n_embd];
    bufs.out.copy_to_host(&mut eager1).expect("d2h eager1");

    // 2. Capture graph + replay without re-capturing -> exact bit parity.
    bufs.out
        .copy_from_host(&vec![0.0f32; n_embd])
        .expect("zero");
    runner.capture(&stream, &bufs, true).expect("capture");
    runner.replay(&stream).expect("replay1");
    stream.synchronize().expect("sync2");
    let mut graph1 = vec![0.0f32; n_embd];
    bufs.out.copy_to_host(&mut graph1).expect("d2h graph1");
    assert_eq!(
        graph1, eager1,
        "captured graph replay must match eager bit-for-bit"
    );
    assert!(runner.telemetry.graph_captured);
    assert!(runner.telemetry.ple_layer_ran);
    assert_eq!(runner.telemetry.replay_count, 1);
    assert_eq!(runner.telemetry.total_launches(), 4);

    // 3. Mutate device-side indirect routing [1, 3, 0] and replay WITHOUT re-capture.
    bufs.top_ids
        .copy_from_host(&[1u32, 3u32, 0u32])
        .expect("ids2");
    bufs.top_weights
        .copy_from_host(&[0.5f32, 0.3, 0.2])
        .expect("wts2");
    runner.replay(&stream).expect("replay2");
    stream.synchronize().expect("sync3");
    let mut graph2 = vec![0.0f32; n_embd];
    bufs.out.copy_to_host(&mut graph2).expect("d2h graph2");

    bufs.out
        .copy_from_host(&vec![0.0f32; n_embd])
        .expect("zero2");
    runner.launch_eager(&stream, &bufs, true).expect("eager2");
    stream.synchronize().expect("sync4");
    let mut eager2 = vec![0.0f32; n_embd];
    bufs.out.copy_to_host(&mut eager2).expect("d2h eager2");
    assert_eq!(
        graph2, eager2,
        "in-place indirect routing replay must match eager"
    );
    assert_ne!(graph2, graph1, "routing change must change output");
}

#[test]
fn qwen4_slot_cursor_and_mtp_verify_accept_and_rollback_on_device() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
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

    // Reject without checkpoint fails closed; overflow max_seq fails closed.
    assert!(runner.cursor.rollback_mtp_reject().is_err());
    assert!(runner.cursor.advance(100).is_err());
}
