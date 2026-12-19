use super::*;
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};

#[test]
#[ignore = "requires CUDA GPU"]
fn test_qwen4_b4_graph_driver_capture_replay_k3_mtp_accept_and_rollback() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (ne, nf, nx, tk, vc) = (32u32, 32u32, 4u32, 2u32, 64u32);
    let mut drv = Qwen4B4GraphDriver::new(&ctx, ne, nf, nx, tk, vc, 16).expect("driver new");

    let gu_b = (nx * nf * (ne / 32) * 34) as usize;
    let dn_b = (nx * ne * (nf / 32) * 34) as usize;
    let sh_b = (ne * (nf / 32) * 34) as usize;
    let make_q8 = |len: usize| -> Vec<u8> {
        let mut v = vec![0u8; len];
        for blk in v.chunks_exact_mut(34) {
            blk[0] = 0x00;
            blk[1] = 0x3C; // f16 1.0
            for (j, b) in blk[2..].iter_mut().enumerate() {
                *b = ((j % 5) as u8) + 1;
            }
        }
        v
    };
    let mut w_lm = vec![0u16; (vc * ne) as usize];
    // Make vocab row 7 strongly positive so argmax is deterministically 7 for all 4 slots!
    for col in 0..ne as usize {
        w_lm[7 * ne as usize + col] = 0x3F80; // bf16 1.0
    }
    let bufs = Qwen4B4GraphBuffers {
        xs: std::array::from_fn(|s| {
            GpuBuffer::from_host_device(&ctx, &vec![0.1f32 * (s as f32 + 1.0); ne as usize])
                .unwrap()
        }),
        gate_exps: GpuBuffer::from_host_device(&ctx, &make_q8(gu_b)).unwrap(),
        up_exps: GpuBuffer::from_host_device(&ctx, &make_q8(gu_b)).unwrap(),
        down_exps: GpuBuffer::from_host_device(&ctx, &make_q8(dn_b)).unwrap(),
        down_shexp: GpuBuffer::from_host_device(&ctx, &make_q8(sh_b)).unwrap(),
        top_ids: GpuBuffer::from_host_device(&ctx, &[0u32, 1]).unwrap(),
        top_weights: GpuBuffer::from_host_device(&ctx, &[0.6f32, 0.4]).unwrap(),
        shexp_gate: GpuBuffer::from_host_device(&ctx, &[0.5f32]).unwrap(),
        hids: std::array::from_fn(|_| {
            GpuBuffer::from_host_device(&ctx, &vec![0.0f32; (tk * nf) as usize]).unwrap()
        }),
        sh_hids: std::array::from_fn(|_| {
            GpuBuffer::from_host_device(&ctx, &vec![0.1f32; nf as usize]).unwrap()
        }),
        outs: std::array::from_fn(|_| {
            GpuBuffer::from_host_device(&ctx, &vec![0.0f32; ne as usize]).unwrap()
        }),
        w_lm: GpuBuffer::from_host_device(&ctx, &w_lm).unwrap(),
        logits: std::array::from_fn(|_| {
            GpuBuffer::from_host_device(&ctx, &vec![0.0f32; vc as usize]).unwrap()
        }),
        out_ids: std::array::from_fn(|_| GpuBuffer::from_host_device(&ctx, &[0u32]).unwrap()),
    };
    drv.capture(&stream, bufs).expect("capture B=4 graph");

    // Step 1: all 3 drafts match target argmax=7 -> 3 accepted, 4 committed, no rollback!
    let o1 = drv.step_b4_mtp_graph(&stream, [7, 7, 7]).expect("step 1");
    assert_eq!(o1.accepted_count, 3);
    assert_eq!(o1.committed_len, 4);
    assert_eq!(o1.committed_tokens, [7, 7, 7, 7]);
    assert!(!o1.rolled_back);
    assert_eq!(o1.next_pos, 4);

    // Step 2: draft[1] mismatches (9 != 7) -> 1 accepted, 2 committed, rollback!
    let o2 = drv.step_b4_mtp_graph(&stream, [7, 9, 7]).expect("step 2");
    assert_eq!(o2.accepted_count, 1);
    assert_eq!(o2.committed_len, 2);
    assert_eq!(&o2.committed_tokens[..2], &[7, 7]);
    assert!(o2.rolled_back);
    assert_eq!(o2.next_pos, 6);

    let rep = drv.report();
    assert!(rep.graph_captured);
    assert_eq!(rep.replay_count, 2);
    assert_eq!(rep.drafted, 6);
    assert_eq!(rep.accepted, 4);
    assert_eq!(rep.rollbacks, 1);
    assert_eq!(rep.committed_tokens, 6);
    assert!(
        rep.elapsed_ms > 0.0,
        "must record real Instant::now() replay latency"
    );
    assert!(rep.effective_tok_s > 0.0);
}
