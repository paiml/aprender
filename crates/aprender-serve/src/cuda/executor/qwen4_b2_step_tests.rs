use super::*;
use crate::qwen4_b2_plan::Qwen4B2Config;
use crate::qwen4_b2_step_plan::{verify_mtp_b2_step, Qwen4MtpTelemetry, Qwen4MtpVerifyOutcome};
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};

fn f32_to_f16_bits(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

fn quantize_q8_0_row(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(vals.len() % 32, 0);
    let mut raw = Vec::with_capacity((vals.len() / 32) * 34);
    let mut deq = Vec::with_capacity(vals.len());
    for blk in vals.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let d_bits = f32_to_f16_bits(d);
        let d_f16 = half::f16::from_bits(d_bits).to_f32();
        raw.extend_from_slice(&d_bits.to_le_bytes());
        for &x in blk {
            let q = if d_f16 == 0.0 {
                0i8
            } else {
                (x / d_f16).round().clamp(-127.0, 127.0) as i8
            };
            raw.push(q as u8);
            deq.push(f32::from(q) * d_f16);
        }
    }
    (raw, deq)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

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
) -> Vec<f32> {
    let scale = 1.0f32 / (dk as f32).sqrt();
    let mut out = vec![0.0f32; nv * dv];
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
            let mut acc = 0.0f32;
            for i in 0..dk {
                state[st_off + i] += delta * k[kh * dk + i];
                acc += state[st_off + i] * q[kh * dk + i];
            }
            out[h * dv + j] = acc * scale;
        }
    }
    out
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_qwen4_b2_gdn_and_moe_and_mtp_gpu_parity() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (h, nf, nx, tk, nk, dk, nv, dv, vocab) = (
        64usize, 32usize, 4usize, 2usize, 2usize, 8usize, 4usize, 32usize, 128usize,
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
    let mut kernels = Qwen4B2FastKernels::compile(&ctx, cfg).expect("compile");

    // 1. Real GPU parity for run_gdn_decode2 (2 sequential tokens vs CPU recurrence)
    let q0: Vec<f32> = (0..nk * dk)
        .map(|i| ((i as f32) * 0.13).sin() * 0.4)
        .collect();
    let k0: Vec<f32> = (0..nk * dk)
        .map(|i| ((i as f32) * 0.17).cos() * 0.3)
        .collect();
    let v0: Vec<f32> = (0..nv * dv)
        .map(|i| ((i as f32) * 0.09).sin() * 0.5)
        .collect();
    let al0 = vec![-0.3f32, 0.2, 0.8, -1.1];
    let br0 = vec![0.4f32, -0.5, 0.9, -0.2];
    let q1: Vec<f32> = (0..nk * dk)
        .map(|i| ((i as f32) * 0.21).cos() * 0.4)
        .collect();
    let k1: Vec<f32> = (0..nk * dk)
        .map(|i| ((i as f32) * 0.11).sin() * 0.3)
        .collect();
    let v1: Vec<f32> = (0..nv * dv)
        .map(|i| ((i as f32) * 0.07).cos() * 0.5)
        .collect();
    let al1 = vec![0.5f32, -0.4, 0.1, 1.2];
    let br1 = vec![-0.2f32, 0.6, -0.7, 0.3];
    let dt = vec![0.1f32, -0.2, 0.3, -0.1];
    let ssm_a = vec![-0.5f32, -0.8, -0.3, -0.6];
    let init_st: Vec<f32> = (0..nv * dv * dk)
        .map(|i| ((i as f32) * 0.03).sin() * 0.1)
        .collect();

    let mut cpu_st = init_st.clone();
    let cpu_o0 = cpu_gdn_step(
        &q0,
        &k0,
        &v0,
        &al0,
        &br0,
        &dt,
        &ssm_a,
        &mut cpu_st,
        nk,
        dk,
        nv,
        dv,
    );
    let cpu_o1 = cpu_gdn_step(
        &q1,
        &k1,
        &v1,
        &al1,
        &br1,
        &dt,
        &ssm_a,
        &mut cpu_st,
        nk,
        dk,
        nv,
        dv,
    );

    let dq0 = GpuBuffer::from_host(&ctx, &q0).expect("q0");
    let dk0 = GpuBuffer::from_host(&ctx, &k0).expect("k0");
    let dv0 = GpuBuffer::from_host(&ctx, &v0).expect("v0");
    let dal0 = GpuBuffer::from_host(&ctx, &al0).expect("al0");
    let dbr0 = GpuBuffer::from_host(&ctx, &br0).expect("br0");
    let dq1 = GpuBuffer::from_host(&ctx, &q1).expect("q1");
    let dk1 = GpuBuffer::from_host(&ctx, &k1).expect("k1");
    let dv1 = GpuBuffer::from_host(&ctx, &v1).expect("v1");
    let dal1 = GpuBuffer::from_host(&ctx, &al1).expect("al1");
    let dbr1 = GpuBuffer::from_host(&ctx, &br1).expect("br1");
    let ddt = GpuBuffer::from_host(&ctx, &dt).expect("dt");
    let da = GpuBuffer::from_host(&ctx, &ssm_a).expect("a");
    let mut dst = GpuBuffer::from_host(&ctx, &init_st).expect("st");
    let mut do0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("o0");
    let mut do1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("o1");

    let mut gdn_bufs = Qwen4B2GdnBuffers {
        q0: &dq0,
        k0: &dk0,
        v0: &dv0,
        al0: &dal0,
        br0: &dbr0,
        q1: &dq1,
        k1: &dk1,
        v1: &dv1,
        al1: &dal1,
        br1: &dbr1,
        dt_bias: &ddt,
        ssm_a: &da,
        state: &mut dst,
        o0: &mut do0,
        o1: &mut do1,
    };
    run_gdn_decode2(&mut kernels, &stream, &mut gdn_bufs).expect("run_gdn_decode2");
    let (mut go0, mut go1, mut gst) = (
        vec![0.0f32; nv * dv],
        vec![0.0f32; nv * dv],
        vec![0.0f32; nv * dv * dk],
    );
    do0.copy_to_host(&mut go0).expect("copy o0");
    do1.copy_to_host(&mut go1).expect("copy o1");
    dst.copy_to_host(&mut gst).expect("copy st");
    for i in 0..nv * dv {
        assert!(
            (go0[i] - cpu_o0[i]).abs() < 1e-4,
            "gdn o0[{i}] gpu={} cpu={}",
            go0[i],
            cpu_o0[i]
        );
        assert!(
            (go1[i] - cpu_o1[i]).abs() < 1e-4,
            "gdn o1[{i}] gpu={} cpu={}",
            go1[i],
            cpu_o1[i]
        );
    }
    for i in 0..nv * dv * dk {
        assert!(
            (gst[i] - cpu_st[i]).abs() < 1e-4,
            "gdn st[{i}] gpu={} cpu={}",
            gst[i],
            cpu_st[i]
        );
    }

    // 2. Real GPU parity for run_moe_b2_fused (shexp + routed gate+up + down+shared)
    let x0: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
    let x1: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
    let make_mat = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let mut raw = Vec::new();
        let mut deq = Vec::new();
        for r in 0..rows {
            let row: Vec<f32> = (0..cols)
                .map(|c| (((r * 7 + c * 3 + seed) % 23) as f32 - 11.0) * 0.04)
                .collect();
            let (rb, rd) = quantize_q8_0_row(&row);
            raw.extend_from_slice(&rb);
            deq.extend_from_slice(&rd);
        }
        (raw, deq)
    };
    let (mut ge_raw, mut ge_deq, mut ue_raw, mut ue_deq, mut de_raw, mut de_deq) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for e in 0..nx {
        let (r, d) = make_mat(nf, h, 10 + e * 5);
        ge_raw.extend(r);
        ge_deq.extend(d);
        let (r, d) = make_mat(nf, h, 30 + e * 5);
        ue_raw.extend(r);
        ue_deq.extend(d);
        let (r, d) = make_mat(h, nf, 50 + e * 5);
        de_raw.extend(r);
        de_deq.extend(d);
    }
    let (shg_raw, shg_deq) = make_mat(nf, h, 91);
    let (shu_raw, shu_deq) = make_mat(nf, h, 97);
    let (shd_raw, shd_deq) = make_mat(h, nf, 103);
    let top_ids = [2u32, 0u32];
    let top_wts = [0.65f32, 0.35f32];
    let shexp_gate = [0.8f32];

    let cpu_moe = |x: &[f32]| -> Vec<f32> {
        let sh_hid: Vec<f32> = (0..nf)
            .map(|r| {
                let g: f32 = (0..h).map(|c| shg_deq[r * h + c] * x[c]).sum();
                let u: f32 = (0..h).map(|c| shu_deq[r * h + c] * x[c]).sum();
                silu(g) * u
            })
            .collect();
        let mut out = vec![0.0f32; h];
        for (slot, &eid) in top_ids.iter().enumerate() {
            let e = eid as usize;
            let hid: Vec<f32> = (0..nf)
                .map(|r| {
                    let g: f32 = (0..h).map(|c| ge_deq[(e * nf + r) * h + c] * x[c]).sum();
                    let u: f32 = (0..h).map(|c| ue_deq[(e * nf + r) * h + c] * x[c]).sum();
                    silu(g) * u
                })
                .collect();
            for row in 0..h {
                let d: f32 = (0..nf)
                    .map(|c| de_deq[(e * h + row) * nf + c] * hid[c])
                    .sum();
                out[row] += d * top_wts[slot];
            }
        }
        for row in 0..h {
            let sd: f32 = (0..nf).map(|c| shd_deq[row * nf + c] * sh_hid[c]).sum();
            out[row] += sd * shexp_gate[0];
        }
        out
    };
    let (cpu_m0, cpu_m1) = (cpu_moe(&x0), cpu_moe(&x1));

    let dx0 = GpuBuffer::from_host(&ctx, &x0).expect("x0");
    let dx1 = GpuBuffer::from_host(&ctx, &x1).expect("x1");
    let dge = GpuBuffer::from_host(&ctx, &ge_raw).expect("ge");
    let due = GpuBuffer::from_host(&ctx, &ue_raw).expect("ue");
    let dde = GpuBuffer::from_host(&ctx, &de_raw).expect("de");
    let dshg = GpuBuffer::from_host(&ctx, &shg_raw).expect("shg");
    let dshu = GpuBuffer::from_host(&ctx, &shu_raw).expect("shu");
    let dshd = GpuBuffer::from_host(&ctx, &shd_raw).expect("shd");
    let dids = GpuBuffer::from_host(&ctx, &top_ids).expect("ids");
    let dwts = GpuBuffer::from_host(&ctx, &top_wts).expect("wts");
    let dsg = GpuBuffer::from_host(&ctx, &shexp_gate).expect("sg");
    let mut dhid0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; tk * nf]).expect("hid0");
    let mut dhid1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; tk * nf]).expect("hid1");
    let mut dsh0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nf]).expect("sh0");
    let mut dsh1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nf]).expect("sh1");
    let mut dm0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; h]).expect("m0");
    let mut dm1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; h]).expect("m1");

    let mut moe_bufs = Qwen4B2MoeBuffers {
        x0: &dx0,
        x1: &dx1,
        gate_exps: &dge,
        up_exps: &due,
        down_exps: &dde,
        sh_gate: &dshg,
        sh_up: &dshu,
        sh_down: &dshd,
        top_ids: &dids,
        top_weights: &dwts,
        shexp_gate: &dsg,
        hid0: &mut dhid0,
        hid1: &mut dhid1,
        sh_hid0: &mut dsh0,
        sh_hid1: &mut dsh1,
        out0: &mut dm0,
        out1: &mut dm1,
    };
    run_moe_b2_fused(&mut kernels, &stream, &mut moe_bufs).expect("run_moe_b2_fused");
    let (mut gm0, mut gm1) = (vec![0.0f32; h], vec![0.0f32; h]);
    dm0.copy_to_host(&mut gm0).expect("copy m0");
    dm1.copy_to_host(&mut gm1).expect("copy m1");
    for i in 0..h {
        assert!(
            (gm0[i] - cpu_m0[i]).abs() < 1e-3,
            "moe o0[{i}] gpu={} cpu={}",
            gm0[i],
            cpu_m0[i]
        );
        assert!(
            (gm1[i] - cpu_m1[i]).abs() < 1e-3,
            "moe o1[{i}] gpu={} cpu={}",
            gm1[i],
            cpu_m1[i]
        );
    }

    // 2b. Fail-closed routing validation: top_ids >= num_experts and non-finite top_weights must return Err
    let d_bad_ids = GpuBuffer::from_host(&ctx, &[nx as u32, 0u32]).expect("bad ids");
    let mut bad_id_bufs = Qwen4B2MoeBuffers {
        x0: &dx0,
        x1: &dx1,
        gate_exps: &dge,
        up_exps: &due,
        down_exps: &dde,
        sh_gate: &dshg,
        sh_up: &dshu,
        sh_down: &dshd,
        top_ids: &d_bad_ids,
        top_weights: &dwts,
        shexp_gate: &dsg,
        hid0: &mut dhid0,
        hid1: &mut dhid1,
        sh_hid0: &mut dsh0,
        sh_hid1: &mut dsh1,
        out0: &mut dm0,
        out1: &mut dm1,
    };
    let err_id = run_moe_b2_fused(&mut kernels, &stream, &mut bad_id_bufs)
        .unwrap_err()
        .to_string();
    assert!(
        err_id.contains("routing expert id out of range"),
        "unexpected err: {err_id}"
    );
    let d_bad_wts = GpuBuffer::from_host(&ctx, &[f32::NAN, 0.5f32]).expect("bad wts");
    let mut bad_wt_bufs = Qwen4B2MoeBuffers {
        x0: &dx0,
        x1: &dx1,
        gate_exps: &dge,
        up_exps: &due,
        down_exps: &dde,
        sh_gate: &dshg,
        sh_up: &dshu,
        sh_down: &dshd,
        top_ids: &dids,
        top_weights: &d_bad_wts,
        shexp_gate: &dsg,
        hid0: &mut dhid0,
        hid1: &mut dhid1,
        sh_hid0: &mut dsh0,
        sh_hid1: &mut dsh1,
        out0: &mut dm0,
        out1: &mut dm1,
    };
    let err_wt = run_moe_b2_fused(&mut kernels, &stream, &mut bad_wt_bufs)
        .unwrap_err()
        .to_string();
    assert!(
        err_wt.contains("routing weights must be finite"),
        "unexpected err: {err_wt}"
    );

    // 3. End-to-end B=2 LM-head + 4B device argmax -> verify_mtp_b2_step (accept + rollback)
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
    let tok0 = kernels
        .run_lm_head_argmax(&stream, &dx_pos, &dw_lm, &mut d_logits, &mut d_id)
        .expect("tok0");
    let tok1 = kernels
        .run_lm_head_argmax(&stream, &dx_neg, &dw_lm, &mut d_logits, &mut d_id)
        .expect("tok1");
    assert_eq!((tok0, tok1), (17, 91));
    let mut tel = Qwen4MtpTelemetry {
        mtp_enabled: true,
        ple_layer_ran: true,
        ..Default::default()
    };
    assert_eq!(
        verify_mtp_b2_step(17, tok0, tok1, vocab as u32, 0, &mut tel).expect("accept"),
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 17,
            tok1: 91,
            next_pos: 2
        }
    );
    assert_eq!(
        verify_mtp_b2_step(5, tok0, tok1, vocab as u32, 2, &mut tel).expect("reject"),
        Qwen4MtpVerifyOutcome::RejectedDraft {
            tok0: 17,
            next_pos: 3
        }
    );
    assert_eq!((tel.steps, tel.accepted, tel.rollbacks), (2, 1, 1));
}
