use super::*;
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn cpu_gdn_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    al: &[f32],
    br: &[f32],
    dt: &[f32],
    a: &[f32],
    state: &mut [f32],
    nk: usize,
    dk: usize,
    nv: usize,
    dv: usize,
) {
    for h in 0..nv {
        let kh = h % nk;
        let g = (softplus(al[h] + dt[h]) * a[h]).exp();
        let beta = 1.0 / (1.0 + (-br[h]).exp());
        for j in 0..dv {
            let st_off = (h * dv + j) * dk;
            let mut pred = 0.0f32;
            for i in 0..dk {
                state[st_off + i] *= g;
                pred += state[st_off + i] * k[kh * dk + i];
            }
            let delta = (v[h * dv + j] - pred) * beta;
            for i in 0..dk {
                state[st_off + i] += delta * k[kh * dk + i];
            }
        }
    }
}

fn make_q8_const_block(rows: usize, cols: usize, qval: i8) -> Vec<u8> {
    let blocks_per_row = cols / 32;
    let mut out = vec![0u8; rows * blocks_per_row * 34];
    let d_f16: u16 = 0x3C00; // 1.0 in f16
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * 34;
            out[off] = (d_f16 & 0xFF) as u8;
            out[off + 1] = (d_f16 >> 8) as u8;
            for i in 0..32 {
                out[off + 2 + i] = qval as u8;
            }
        }
    }
    out
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_qwen4_b2_graph_capture_replay_accept_reject_and_nan_restore() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (h, nf, nx, tk, nk, dk, nv, dv, vocab) = (
        64usize, 32usize, 4usize, 2usize, 2usize, 32usize, 4usize, 32usize, 128usize,
    );
    let cfg = Qwen4B2Config::new(
        h as u32,
        nf as u32,
        nx as u32,
        tk as u32,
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
    let mut driver = Qwen4B2GraphDriver::new(&ctx, cfg, 64, true).expect("driver");
    assert_eq!(
        driver.step_graph_mtp(&stream, 0).unwrap_err().to_string(),
        "Invalid launch config: b2 graph not captured"
    );

    // GDN inputs
    let q0_h = vec![0.3f32; nk * dk];
    let k0_h = vec![0.4f32; nk * dk];
    let v0_h = vec![0.5f32; nv * dv];
    let al0_h = vec![0.1f32; nv];
    let br0_h = vec![0.2f32; nv];
    let q1_h = vec![0.25f32; nk * dk];
    let k1_h = vec![0.35f32; nk * dk];
    let v1_h = vec![0.45f32; nv * dv];
    let al1_h = vec![-0.1f32; nv];
    let br1_h = vec![0.3f32; nv];
    let dt_h = vec![0.05f32; nv];
    let a_h = vec![-0.4f32; nv];

    // Constant Q8_0 MoE weights so positive x0 -> positive out0 -> LM picks tok0=17,
    // and negative x1 -> negative/smaller out1 -> LM picks tok1=91 (via LM weights below).
    let gate_exps = make_q8_const_block(nx * nf, h, 1);
    let up_exps = make_q8_const_block(nx * nf, h, 1);
    let down_exps = make_q8_const_block(nx * h, nf, 1);
    let sh_gate = make_q8_const_block(nf, h, 1);
    let sh_up = make_q8_const_block(nf, h, 1);
    let sh_down = make_q8_const_block(h, nf, 1);

    // LM-head weights: row 17 = +1.0 (selected for positive out0), row 91 = -1.0
    let mut w_lm = vec![0u16; vocab * h];
    for c in 0..h {
        w_lm[17 * h + c] = (1.0f32.to_bits() >> 16) as u16;
        w_lm[91 * h + c] = ((-1.0f32).to_bits() >> 16) as u16;
    }

    let bufs = Qwen4B2GraphOwnedBuffers {
        q0: GpuBuffer::from_host(&ctx, &q0_h).expect("q0"),
        k0: GpuBuffer::from_host(&ctx, &k0_h).expect("k0"),
        v0: GpuBuffer::from_host(&ctx, &v0_h).expect("v0"),
        al0: GpuBuffer::from_host(&ctx, &al0_h).expect("al0"),
        br0: GpuBuffer::from_host(&ctx, &br0_h).expect("br0"),
        q1: GpuBuffer::from_host(&ctx, &q1_h).expect("q1"),
        k1: GpuBuffer::from_host(&ctx, &k1_h).expect("k1"),
        v1: GpuBuffer::from_host(&ctx, &v1_h).expect("v1"),
        al1: GpuBuffer::from_host(&ctx, &al1_h).expect("al1"),
        br1: GpuBuffer::from_host(&ctx, &br1_h).expect("br1"),
        dt_bias: GpuBuffer::from_host(&ctx, &dt_h).expect("dt"),
        ssm_a: GpuBuffer::from_host(&ctx, &a_h).expect("a"),
        gdn_o0: GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("go0"),
        gdn_o1: GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("go1"),
        x0: GpuBuffer::from_host(&ctx, &vec![0.25f32; h]).expect("x0"),
        x1: GpuBuffer::from_host(&ctx, &vec![0.25f32; h]).expect("x1"),
        gate_exps: GpuBuffer::from_host(&ctx, &gate_exps).expect("ge"),
        up_exps: GpuBuffer::from_host(&ctx, &up_exps).expect("ue"),
        down_exps: GpuBuffer::from_host(&ctx, &down_exps).expect("de"),
        sh_gate: GpuBuffer::from_host(&ctx, &sh_gate).expect("sg"),
        sh_up: GpuBuffer::from_host(&ctx, &sh_up).expect("su"),
        sh_down: GpuBuffer::from_host(&ctx, &sh_down).expect("sd"),
        top_ids: GpuBuffer::from_host(&ctx, &[0u32, 1]).expect("ids"),
        top_weights: GpuBuffer::from_host(&ctx, &[0.6f32, 0.4]).expect("wts"),
        shexp_gate: GpuBuffer::from_host(&ctx, &[1.0f32]).expect("sgate"),
        hid0: GpuBuffer::from_host(&ctx, &vec![0.0f32; tk * nf]).expect("h0"),
        hid1: GpuBuffer::from_host(&ctx, &vec![0.0f32; tk * nf]).expect("h1"),
        sh_hid0: GpuBuffer::from_host(&ctx, &vec![0.0f32; nf]).expect("sh0"),
        sh_hid1: GpuBuffer::from_host(&ctx, &vec![0.0f32; nf]).expect("sh1"),
        out0: GpuBuffer::from_host(&ctx, &vec![0.0f32; h]).expect("o0"),
        out1: GpuBuffer::from_host(&ctx, &vec![0.0f32; h]).expect("o1"),
        w_lm: GpuBuffer::from_host(&ctx, &w_lm).expect("w_lm"),
        logits0: GpuBuffer::from_host(&ctx, &vec![0.0f32; vocab]).expect("l0"),
        logits1: GpuBuffer::from_host(&ctx, &vec![0.0f32; vocab]).expect("l1"),
        out_id0: GpuBuffer::from_host(&ctx, &[0u32]).expect("id0"),
        out_id1: GpuBuffer::from_host(&ctx, &[0u32]).expect("id1"),
    };

    // Capture all 8 B=2 kernels into one CudaGraphExec!
    driver.capture(&stream, bufs).expect("capture");

    // In-place validation guards (atomic on error, never re-allocates!)
    assert!(driver
        .update_routing(&stream, &[4, 0], &[0.5, 0.5])
        .is_err());
    assert!(driver
        .update_moe_inputs(&stream, &[0.0f32; 4], &vec![0.0f32; h])
        .is_err());
    driver
        .update_routing(&stream, &[1, 2], &[0.5, 0.5])
        .expect("valid routing");

    // Replay 1: ACCEPT (draft_tok=17 == tok0=17 -> pos 0 -> 2, state = S_2)
    let out1 = driver.step_graph_mtp(&stream, 17).expect("replay 1 accept");
    assert_eq!(
        out1,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 17,
            tok1: 17,
            next_pos: 2
        }
    );
    assert_eq!(driver.session().cur_pos(), 2);

    // Replay 2: REJECT (draft_tok=5 != tok0=17 -> pos 2 -> 3, state = S_3 via slot-0 replay!)
    let out2 = driver.step_graph_mtp(&stream, 5).expect("replay 2 reject");
    assert_eq!(
        out2,
        Qwen4MtpVerifyOutcome::RejectedDraft {
            tok0: 17,
            next_pos: 3
        }
    );
    assert_eq!(driver.session().cur_pos(), 3);

    // Verify GPU GDN state matches exact CPU S_0 -> S_1 -> S_2 -> S_3 (< 1e-4)
    let mut cpu_st = vec![0.0f32; nv * dv * dk];
    cpu_gdn_step(
        &q0_h,
        &k0_h,
        &v0_h,
        &al0_h,
        &br0_h,
        &dt_h,
        &a_h,
        &mut cpu_st,
        nk,
        dk,
        nv,
        dv,
    );
    cpu_gdn_step(
        &q1_h,
        &k1_h,
        &v1_h,
        &al1_h,
        &br1_h,
        &dt_h,
        &a_h,
        &mut cpu_st,
        nk,
        dk,
        nv,
        dv,
    );
    cpu_gdn_step(
        &q0_h,
        &k0_h,
        &v0_h,
        &al0_h,
        &br0_h,
        &dt_h,
        &a_h,
        &mut cpu_st,
        nk,
        dk,
        nv,
        dv,
    );
    let mut gpu_s3 = vec![0.0f32; nv * dv * dk];
    driver.session().gdn_states()[0]
        .copy_to_host(&mut gpu_s3)
        .expect("d2h s3");
    let max_diff = gpu_s3
        .iter()
        .zip(cpu_st.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "graph reject S_3 drift: {max_diff}");

    // Replay 3: Inject NaN in-place without re-capture -> Err("NaN sentinel") + bit-for-bit S_3 restore!
    driver
        .update_moe_inputs(&stream, &vec![f32::NAN; h], &vec![0.25f32; h])
        .expect("inject nan");
    let err = driver.step_graph_mtp(&stream, 17).unwrap_err();
    assert!(err.to_string().contains("NaN sentinel"), "got: {err}");
    assert_eq!(driver.session().cur_pos(), 3);
    let mut gpu_after_err = vec![0.0f32; nv * dv * dk];
    driver.session().gdn_states()[0]
        .copy_to_host(&mut gpu_after_err)
        .expect("d2h after err");
    assert_eq!(
        gpu_after_err, gpu_s3,
        "NaN error must restore S_3 bit-for-bit"
    );

    // Verify honest report counters with real Instant-measured wall-clock replay time
    let r = driver.report();
    assert_eq!(r.backend, "cuda_graph");
    assert!(r.graph_captured);
    assert_eq!(r.replay_count, 3);
    assert_eq!(r.tokens_emitted, 3);
    assert!(
        r.elapsed_ms > 0.0,
        "expected measured elapsed_ms > 0, got {}",
        r.elapsed_ms
    );
    assert!(r.effective_tok_s() > 0.0);
}
