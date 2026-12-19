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

#[test]
#[ignore = "requires CUDA GPU"]
fn test_qwen4_b2_gpu_session_multilayer_accept_and_lossless_rollback() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (h, nk, dk, nv, dv, vocab) = (64usize, 2usize, 32usize, 4usize, 32usize, 128usize);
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

    let q0 = GpuBuffer::from_host(&ctx, &q0_h).expect("q0");
    let k0 = GpuBuffer::from_host(&ctx, &k0_h).expect("k0");
    let v0 = GpuBuffer::from_host(&ctx, &v0_h).expect("v0");
    let al0 = GpuBuffer::from_host(&ctx, &al0_h).expect("al0");
    let br0 = GpuBuffer::from_host(&ctx, &br0_h).expect("br0");
    let q1 = GpuBuffer::from_host(&ctx, &q1_h).expect("q1");
    let k1 = GpuBuffer::from_host(&ctx, &k1_h).expect("k1");
    let v1 = GpuBuffer::from_host(&ctx, &v1_h).expect("v1");
    let al1 = GpuBuffer::from_host(&ctx, &al1_h).expect("al1");
    let br1 = GpuBuffer::from_host(&ctx, &br1_h).expect("br1");
    let dt = GpuBuffer::from_host(&ctx, &dt_h).expect("dt");
    let ssm_a = GpuBuffer::from_host(&ctx, &a_h).expect("a");
    let mut o0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("o0");
    let mut o1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("o1");
    let mut r_o0 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("r_o0");
    let mut r_o1 = GpuBuffer::from_host(&ctx, &vec![0.0f32; nv * dv]).expect("r_o1");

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

    // Step 1: ACCEPT path (draft_tok=17 == tok0=17) -> pos 0 -> 2, updated GDN states S_2 kept!
    assert_eq!(session.begin_b2_step(&stream).expect("begin 1"), 0);
    for layer in 0..2 {
        session
            .step_b2_gdn_layer(
                layer, &stream, &q0, &k0, &v0, &al0, &br0, &q1, &k1, &v1, &al1, &br1, &dt, &ssm_a,
                &mut o0, &mut o1,
            )
            .expect("gdn step 1");
    }
    let out1 = {
        let mut replay = [
            Qwen4B2GdnSlot0Buffers {
                q0: &q0,
                k0: &k0,
                v0: &v0,
                al0: &al0,
                br0: &br0,
                dt_bias: &dt,
                ssm_a: &ssm_a,
                o0: &mut r_o0,
            },
            Qwen4B2GdnSlot0Buffers {
                q0: &q0,
                k0: &k0,
                v0: &v0,
                al0: &al0,
                br0: &br0,
                dt_bias: &dt,
                ssm_a: &ssm_a,
                o0: &mut r_o1,
            },
        ];
        session
            .verify_and_finalize_b2_step(
                &stream,
                &dx_pos,
                &dx_neg,
                &dw_lm,
                &mut d_logits,
                &mut d_id,
                17,
                &mut replay,
            )
            .expect("verify 1")
    };
    assert_eq!(
        out1,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 17,
            tok1: 91,
            next_pos: 2,
        }
    );
    assert_eq!(session.cur_pos(), 2);

    // Record accepted GDN state S_2 on both layers and compute expected S_3 = cpu_gdn_step(S_2, slot0)
    let st_len = nv * dv * dk;
    let mut expected_s3 = [vec![0.0f32; st_len], vec![0.0f32; st_len]];
    for layer in 0..2 {
        session.gdn_states()[layer]
            .copy_to_host(&mut expected_s3[layer])
            .expect("read st");
        assert!(
            expected_s3[layer].iter().any(|&v| v.abs() > 1e-4),
            "layer {layer} state must be non-zero after accept"
        );
        cpu_gdn_step(
            &q0_h,
            &k0_h,
            &v0_h,
            &al0_h,
            &br0_h,
            &dt_h,
            &a_h,
            &mut expected_s3[layer],
            nk,
            dk,
            nv,
            dv,
        );
    }

    // Step 2: REJECT path (draft_tok=5 != tok0=17) -> pos 2 -> 3, GDN states restored to S_2 + slot0 replayed -> exact S_3!
    assert_eq!(session.begin_b2_step(&stream).expect("begin 2"), 2);
    for layer in 0..2 {
        session
            .step_b2_gdn_layer(
                layer, &stream, &q0, &k0, &v0, &al0, &br0, &q1, &k1, &v1, &al1, &br1, &dt, &ssm_a,
                &mut o0, &mut o1,
            )
            .expect("gdn step 2");
    }
    let out2 = {
        let mut replay = [
            Qwen4B2GdnSlot0Buffers {
                q0: &q0,
                k0: &k0,
                v0: &v0,
                al0: &al0,
                br0: &br0,
                dt_bias: &dt,
                ssm_a: &ssm_a,
                o0: &mut r_o0,
            },
            Qwen4B2GdnSlot0Buffers {
                q0: &q0,
                k0: &k0,
                v0: &v0,
                al0: &al0,
                br0: &br0,
                dt_bias: &dt,
                ssm_a: &ssm_a,
                o0: &mut r_o1,
            },
        ];
        session
            .verify_and_finalize_b2_step(
                &stream,
                &dx_pos,
                &dx_neg,
                &dw_lm,
                &mut d_logits,
                &mut d_id,
                5,
                &mut replay,
            )
            .expect("verify 2")
    };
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

    // Verify BOTH layers' GPU GDN state matches exact S_3 (post-slot-0 autoregressive state) < 1e-4!
    let mut gpu_s3 = vec![0.0f32; st_len];
    for layer in 0..2 {
        session.gdn_states()[layer]
            .copy_to_host(&mut gpu_s3)
            .expect("read st after rollback+replay");
        for i in 0..st_len {
            assert!(
                (gpu_s3[i] - expected_s3[layer][i]).abs() < 1e-4,
                "layer {layer} S_3[{i}] gpu={} cpu={}",
                gpu_s3[i],
                expected_s3[layer][i]
            );
        }
    }

    // Step 3: NaN fail-closed after advancing GDN layers -> restores S_3 bit-for-bit without mutating cursor or telemetry
    let mut pre_nan_s3 = [vec![0.0f32; st_len], vec![0.0f32; st_len]];
    for layer in 0..2 {
        session.gdn_states()[layer]
            .copy_to_host(&mut pre_nan_s3[layer])
            .expect("read pre-nan S_3");
    }
    assert_eq!(session.begin_b2_step(&stream).expect("begin 3"), 3);
    for layer in 0..2 {
        session
            .step_b2_gdn_layer(
                layer, &stream, &q0, &k0, &v0, &al0, &br0, &q1, &k1, &v1, &al1, &br1, &dt, &ssm_a,
                &mut o0, &mut o1,
            )
            .expect("gdn step 3 before nan");
    }
    let dx_nan = GpuBuffer::from_host(&ctx, &vec![f32::NAN; h]).expect("x_nan");
    let mut replay = [
        Qwen4B2GdnSlot0Buffers {
            q0: &q0,
            k0: &k0,
            v0: &v0,
            al0: &al0,
            br0: &br0,
            dt_bias: &dt,
            ssm_a: &ssm_a,
            o0: &mut r_o0,
        },
        Qwen4B2GdnSlot0Buffers {
            q0: &q0,
            k0: &k0,
            v0: &v0,
            al0: &al0,
            br0: &br0,
            dt_bias: &dt,
            ssm_a: &ssm_a,
            o0: &mut r_o1,
        },
    ];
    let err = session
        .verify_and_finalize_b2_step(
            &stream,
            &dx_nan,
            &dx_neg,
            &dw_lm,
            &mut d_logits,
            &mut d_id,
            17,
            &mut replay,
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("NaN sentinel"), "unexpected err: {err}");
    assert_eq!(session.cur_pos(), 3);
    assert_eq!(session.telemetry().steps, 2);
    let mut post_nan = vec![0.0f32; st_len];
    for layer in 0..2 {
        session.gdn_states()[layer]
            .copy_to_host(&mut post_nan)
            .expect("read post-nan");
        assert_eq!(
            post_nan, pre_nan_s3[layer],
            "layer {layer} GDN state must be restored bit-for-bit to S_3 on NaN error"
        );
    }
}
