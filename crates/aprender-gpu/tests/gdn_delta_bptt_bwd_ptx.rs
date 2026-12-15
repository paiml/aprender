//! PTX emission tests for `DeltaRuleBpttBwdKernel`.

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
#[test]
fn delta_bptt_bwd_cuda_matches_cpu_reference() {
    use std::ffi::c_void;
    use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};

    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");

    let bh = 2usize;
    let seq_len = 4usize;
    let d = 4usize;
    let n_vec = bh * seq_len * d;
    let n_sca = bh * seq_len;

    let q: Vec<f32> = (0..n_vec)
        .map(|i| 0.1 * (((i / d) % 7) as f32 + 1.0))
        .collect();
    let k: Vec<f32> = (0..n_vec)
        .map(|i| 0.15 * (((i / d) % 5) as f32 + 1.0))
        .collect();
    let v: Vec<f32> = (0..n_vec)
        .map(|i| 0.2 * (((i / d) % 6) as f32 - 2.0))
        .collect();
    let g: Vec<f32> = (0..n_sca).map(|i| -0.1 * ((i % 4) as f32 + 1.0)).collect();
    let beta: Vec<f32> = (0..n_sca).map(|i| 0.25 + 0.1 * (i % 3) as f32).collect();
    let states_in: Vec<f32> = (0..n_vec)
        .map(|i| 0.05 * (((i / d) % 9) as f32 - 3.0))
        .collect();
    let d_out: Vec<f32> = (0..n_vec)
        .map(|i| 0.1 * (((i / d) % 4) as f32 + 1.0))
        .collect();

    let scale = 1.0 / (d as f32).sqrt();
    let mut ref_dq = vec![0.0f32; n_vec];
    let mut ref_dk = vec![0.0f32; n_vec];
    let mut ref_dv = vec![0.0f32; n_vec];
    let mut ref_dg = vec![0.0f32; n_sca];
    let mut ref_dbeta = vec![0.0f32; n_sca];

    for b in 0..bh {
        for j in 0..d {
            let mut ds = 0.0f32;
            for t in (0..seq_len).rev() {
                let s_idx = b * seq_len + t;
                let v_idx = s_idx * d + j;
                let decay = g[s_idx].exp();
                let s_decayed = states_in[v_idx] * decay;
                let retrieved = s_decayed * k[v_idx];
                let kv_diff = v[v_idx] - retrieved;
                let delta = kv_diff * beta[s_idx];
                let s_new = k[v_idx] * delta + s_decayed;

                let d_out_scaled = d_out[v_idx] * scale;
                ref_dq[v_idx] = d_out_scaled * s_new;
                let ds_cur = d_out_scaled * q[v_idx] + ds;
                ref_dbeta[s_idx] = ds_cur * k[v_idx] * kv_diff;
                let bk = beta[s_idx] * k[v_idx];
                ref_dv[v_idx] = ds_cur * bk;
                ref_dk[v_idx] = ds_cur * (delta - beta[s_idx] * retrieved);
                let ds_decayed = ds_cur * (1.0 - bk * k[v_idx]);
                ref_dg[s_idx] = ds_decayed * s_decayed;
                ds = ds_decayed * decay;
            }
        }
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

    assert_close_rel(&got_dq, &ref_dq, 1e-3, "d_q");
    assert_close_rel(&got_dk, &ref_dk, 1e-3, "d_k");
    assert_close_rel(&got_dv, &ref_dv, 1e-3, "d_v");
    assert_close_rel(&got_dg, &ref_dg, 1e-3, "d_g");
    assert_close_rel(&got_dbeta, &ref_dbeta, 1e-3, "d_beta");
}
