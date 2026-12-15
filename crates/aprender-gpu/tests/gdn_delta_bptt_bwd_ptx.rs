#![cfg(feature = "cuda")]
//! PTX emission and CUDA finite-difference tests for `DeltaRuleBpttBwdKernel`.

use trueno_gpu::kernels::gdn::DeltaRuleBpttBwdKernel;
use trueno_gpu::kernels::Kernel;

#[test]
fn delta_bptt_bwd_emits_valid_ptx_and_loop() {
    let kernel = DeltaRuleBpttBwdKernel::new(16, 128);
    let ptx = kernel.emit_ptx();

    assert!(!ptx.is_empty(), "PTX must be non-empty");
    assert!(
        ptx.contains(".entry gdn_delta_bptt_bwd_s16_d128"),
        "missing .entry: {ptx}"
    );
    assert!(
        ptx.contains("sub.u32") || ptx.contains("sub.s32"),
        "expected reverse-time sub instruction in PTX: {ptx}"
    );
    assert!(
        ptx.contains("@%p") && ptx.contains("bra bptt_bwd_loop"),
        "expected conditional branch_if loop in PTX: {ptx}"
    );
    assert!(
        ptx.contains("atom.global.add.f32"),
        "expected atomic f32 accumulation in PTX: {ptx}"
    );

    for param in ["d_q_ptr", "d_k_ptr", "d_v_ptr", "d_g_ptr", "d_beta_ptr"] {
        assert!(ptx.contains(param), "missing gradient param {param}: {ptx}");
    }
}

#[test]
fn delta_bptt_bwd_distinct_names_across_configs() {
    let k1 = DeltaRuleBpttBwdKernel::new(8, 64);
    let k2 = DeltaRuleBpttBwdKernel::new(16, 64);
    let k3 = DeltaRuleBpttBwdKernel::new(16, 128);

    assert_ne!(k1.name(), k2.name());
    assert_ne!(k2.name(), k3.name());
    assert_ne!(k1.name(), k3.name());
}

#[cfg(feature = "cuda")]
fn assert_close_rel(actual: &[f32], expected: &[f32], rel_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let denom = e.abs().max(1.0);
        let diff = (a - e).abs();
        assert!(
            diff <= rel_tol * denom,
            "{label}[{idx}]: actual={a}, expected={e}, diff={diff}, rel={}",
            diff / denom
        );
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cpu_matrix_forward_loss(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    s0: &[f32],
    d_out: &[f32],
    bh: usize,
    seq_len: usize,
    d: usize,
) -> (f32, Vec<f32>) {
    let scale = 1.0 / (d as f32).sqrt();
    let mut states_in = vec![0.0f32; bh * seq_len * d * d];
    let mut loss = 0.0f32;

    for b in 0..bh {
        let mut s = s0[b * d * d..(b + 1) * d * d].to_vec();
        for t in 0..seq_len {
            let s_idx = b * seq_len + t;
            let st_off = s_idx * d * d;
            states_in[st_off..st_off + d * d].copy_from_slice(&s);

            let decay = g[s_idx].exp();
            let bt = beta[s_idx];
            let tok = s_idx * d;

            for j in 0..d {
                let mut retrieved = 0.0f32;
                for i in 0..d {
                    s[j * d + i] *= decay;
                    retrieved += s[j * d + i] * k[tok + i];
                }
                let delta = bt * (v[tok + j] - retrieved);
                let mut out_j = 0.0f32;
                for i in 0..d {
                    s[j * d + i] += k[tok + i] * delta;
                    out_j += s[j * d + i] * q[tok + i];
                }
                loss += out_j * scale * d_out[tok + j];
            }
        }
    }
    (loss, states_in)
}

#[cfg(feature = "cuda")]
#[test]
fn delta_bptt_bwd_cuda_matches_finite_differences() {
    use std::ffi::c_void;
    use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};

    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");

    let bh = 2usize;
    let seq_len = 3usize;
    let d = 4usize;
    let n_vec = bh * seq_len * d;
    let n_sca = bh * seq_len;

    let mut q: Vec<f32> = (0..n_vec).map(|i| 0.1 * ((i % 7) as f32 + 1.0)).collect();
    let mut k: Vec<f32> = (0..n_vec).map(|i| 0.12 * ((i % 5) as f32 + 1.0)).collect();
    let mut v: Vec<f32> = (0..n_vec).map(|i| 0.2 * ((i % 6) as f32 - 2.0)).collect();
    let mut g: Vec<f32> = (0..n_sca).map(|i| -0.1 * ((i % 4) as f32 + 1.0)).collect();
    let mut beta: Vec<f32> = (0..n_sca).map(|i| 0.25 + 0.1 * (i % 3) as f32).collect();
    // Non-diagonal initial state S0[bh, d, d].
    let s0: Vec<f32> = (0..bh * d * d)
        .map(|i| 0.05 * ((i % 11) as f32 - 4.0))
        .collect();
    let d_out: Vec<f32> = (0..n_vec).map(|i| 0.1 * ((i % 4) as f32 + 1.0)).collect();

    let (_, states_in) =
        cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);

    let eps = 1e-3f32;
    let mut fd_dq = vec![0.0f32; n_vec];
    let mut fd_dk = vec![0.0f32; n_vec];
    let mut fd_dv = vec![0.0f32; n_vec];
    let mut fd_dg = vec![0.0f32; n_sca];
    let mut fd_dbeta = vec![0.0f32; n_sca];

    for idx in 0..n_vec {
        let orig = q[idx];
        q[idx] = orig + eps;
        let (lp, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        q[idx] = orig - eps;
        let (lm, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        q[idx] = orig;
        fd_dq[idx] = (lp - lm) / (2.0 * eps);

        let orig = k[idx];
        k[idx] = orig + eps;
        let (lp, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        k[idx] = orig - eps;
        let (lm, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        k[idx] = orig;
        fd_dk[idx] = (lp - lm) / (2.0 * eps);

        let orig = v[idx];
        v[idx] = orig + eps;
        let (lp, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        v[idx] = orig - eps;
        let (lm, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        v[idx] = orig;
        fd_dv[idx] = (lp - lm) / (2.0 * eps);
    }
    for idx in 0..n_sca {
        let orig = g[idx];
        g[idx] = orig + eps;
        let (lp, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        g[idx] = orig - eps;
        let (lm, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        g[idx] = orig;
        fd_dg[idx] = (lp - lm) / (2.0 * eps);

        let orig = beta[idx];
        beta[idx] = orig + eps;
        let (lp, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        beta[idx] = orig - eps;
        let (lm, _) = cpu_matrix_forward_loss(&q, &k, &v, &g, &beta, &s0, &d_out, bh, seq_len, d);
        beta[idx] = orig;
        fd_dbeta[idx] = (lp - lm) / (2.0 * eps);
    }

    let d_q_in = GpuBuffer::from_host(&ctx, &q).expect("q");
    let d_k_in = GpuBuffer::from_host(&ctx, &k).expect("k");
    let d_v_in = GpuBuffer::from_host(&ctx, &v).expect("v");
    let d_g_in = GpuBuffer::from_host(&ctx, &g).expect("g");
    let d_beta_in = GpuBuffer::from_host(&ctx, &beta).expect("beta");
    let d_states_in = GpuBuffer::from_host(&ctx, &states_in).expect("states_in");
    let d_out_buf = GpuBuffer::from_host(&ctx, &d_out).expect("d_out");

    let d_dq = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_vec]).expect("dq");
    let d_dk = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_vec]).expect("dk");
    let d_dv = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_vec]).expect("dv");
    let d_dg = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_sca]).expect("dg");
    let d_dbeta = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_sca]).expect("dbeta");

    let kernel = DeltaRuleBpttBwdKernel::new(seq_len as u32, d as u32);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("ptx");

    let mut p_q = d_q_in.as_ptr();
    let mut p_k = d_k_in.as_ptr();
    let mut p_v = d_v_in.as_ptr();
    let mut p_g = d_g_in.as_ptr();
    let mut p_beta = d_beta_in.as_ptr();
    let mut p_states = d_states_in.as_ptr();
    let mut p_dout = d_out_buf.as_ptr();
    let mut p_dq = d_dq.as_ptr();
    let mut p_dk = d_dk.as_ptr();
    let mut p_dv = d_dv.as_ptr();
    let mut p_dg = d_dg.as_ptr();
    let mut p_dbeta = d_dbeta.as_ptr();

    let mut args: [*mut c_void; 12] = [
        (&raw mut p_q).cast(),
        (&raw mut p_k).cast(),
        (&raw mut p_v).cast(),
        (&raw mut p_g).cast(),
        (&raw mut p_beta).cast(),
        (&raw mut p_states).cast(),
        (&raw mut p_dout).cast(),
        (&raw mut p_dq).cast(),
        (&raw mut p_dk).cast(),
        (&raw mut p_dv).cast(),
        (&raw mut p_dg).cast(),
        (&raw mut p_dbeta).cast(),
    ];

    let cfg = LaunchConfig {
        grid: (bh as u32, 1, 1),
        block: (d as u32, 1, 1),
        shared_mem: 0,
    };
    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
            .expect("launch");
    }
    stream.synchronize().expect("sync");

    let mut got_dq = vec![0.0f32; n_vec];
    let mut got_dk = vec![0.0f32; n_vec];
    let mut got_dv = vec![0.0f32; n_vec];
    let mut got_dg = vec![0.0f32; n_sca];
    let mut got_dbeta = vec![0.0f32; n_sca];
    d_dq.copy_to_host(&mut got_dq).expect("copy dq");
    d_dk.copy_to_host(&mut got_dk).expect("copy dk");
    d_dv.copy_to_host(&mut got_dv).expect("copy dv");
    d_dg.copy_to_host(&mut got_dg).expect("copy dg");
    d_dbeta.copy_to_host(&mut got_dbeta).expect("copy dbeta");

    assert_close_rel(&got_dq, &fd_dq, 1e-2, "d_q");
    assert_close_rel(&got_dk, &fd_dk, 1e-2, "d_k");
    assert_close_rel(&got_dv, &fd_dv, 1e-2, "d_v");
    assert_close_rel(&got_dg, &fd_dg, 1e-2, "d_g");
    assert_close_rel(&got_dbeta, &fd_dbeta, 1e-2, "d_beta");
}
