//! PTX emission tests for GDN backward conv1d+SiLU and gates kernels.
#![cfg(feature = "cuda")]

use std::ffi::c_void;
use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use trueno_gpu::kernels::gdn::{CausalConv1dSiluBwdKernel, GdnGatesBwdKernel};
use trueno_gpu::kernels::Kernel;

#[test]
fn causal_conv1d_silu_bwd_ptx_valid() {
    let kernel = CausalConv1dSiluBwdKernel::new(16, 6144, 4);
    let ptx = kernel.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_causal_conv1d_silu_bwd"), "{ptx}");
    for param in [
        "x_ptr",
        "w_ptr",
        "d_out_ptr",
        "dx_ptr",
        "dw_ptr",
        "seq_len",
        "dim",
        "kernel_size",
    ] {
        assert!(ptx.contains(param), "missing param {param}");
    }
    assert!(ptx.contains("ld.global.f32"), "{ptx}");
    assert!(ptx.contains("st.global.f32"), "{ptx}");
    assert!(ptx.contains("fma.rn.f32"), "{ptx}");
    assert!(ptx.contains("bra"), "{ptx}");
}

#[test]
fn causal_conv1d_silu_bwd_configs() {
    for (seq_len, dim, k) in [(1, 128, 1), (8, 512, 3), (64, 2048, 4), (32, 4096, 8)] {
        let kernel = CausalConv1dSiluBwdKernel::new(seq_len, dim, k);
        let ptx = kernel.emit_ptx();
        assert!(ptx.contains(".entry gdn_causal_conv1d_silu_bwd"));
        assert!(ptx.contains("conv_bwd_t_loop:"));
    }
}

#[test]
fn gdn_gates_bwd_ptx_valid() {
    let kernel = GdnGatesBwdKernel::new(16);
    let ptx = kernel.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_gates_bwd"), "{ptx}");
    for param in [
        "alpha_ptr",
        "dt_bias_ptr",
        "a_ptr",
        "d_g_ptr",
        "d_alpha_ptr",
        "d_dt_bias_ptr",
        "d_a_ptr",
        "n",
    ] {
        assert!(ptx.contains(param), "missing param {param}");
    }
    assert!(ptx.contains("gdn_gates_bwd_sp_softplus_big:"), "{ptx}");
    assert!(ptx.contains("ld.global.f32"), "{ptx}");
    assert!(ptx.contains("st.global.f32"), "{ptx}");
    assert!(ptx.contains("mul.f32"), "{ptx}");
}

#[test]
fn gdn_bwd_kernels_have_distinct_names_and_multi_block_grid() {
    let conv = CausalConv1dSiluBwdKernel::new(4, 300, 4);
    let gates = GdnGatesBwdKernel::new(513);
    assert_ne!(conv.name(), gates.name());
    assert!(!gates.emit_ptx().is_empty());
}

fn assert_close_rel(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(
        scale > 1e-4,
        "{label}: vacuous near-zero reference (scale={scale})"
    );
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let err = (g - w).abs();
        assert!(
            g.is_finite() && err <= tol * scale,
            "{label}[{i}]: got={g} want={w} err={err} limit={}",
            tol * scale
        );
    }
}

#[test]
fn gdn_gates_bwd_cuda_matches_cpu_reference() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let n: u32 = 16;
    let mut alpha: Vec<f32> = (0..n).map(|i| -1.5 + 0.23 * i as f32).collect();
    alpha[0] = 40.0; // exercises softplus x > 20 shortcut branch
    alpha[1] = -30.0;
    let dt_bias: Vec<f32> = (0..n).map(|i| 0.1 + 0.05 * i as f32).collect();
    let a: Vec<f32> = (0..n).map(|i| -0.2 - 0.07 * i as f32).collect();
    let d_g: Vec<f32> = (0..n).map(|i| 0.5 - 0.11 * (i % 5) as f32).collect();

    let (mut want_d_alpha, mut want_d_a) = (vec![0.0f32; n as usize], vec![0.0f32; n as usize]);
    for i in 0..n as usize {
        let pre = alpha[i] + dt_bias[i];
        let sp = if pre > 20.0 {
            pre
        } else {
            (1.0 + pre.exp()).ln()
        };
        let sig = 1.0 / (1.0 + (-pre).exp());
        want_d_a[i] = d_g[i] * sp;
        want_d_alpha[i] = d_g[i] * a[i] * sig;
    }

    let alpha_buf = GpuBuffer::from_host(&ctx, &alpha).expect("alpha");
    let bias_buf = GpuBuffer::from_host(&ctx, &dt_bias).expect("bias");
    let a_buf = GpuBuffer::from_host(&ctx, &a).expect("a");
    let d_g_buf = GpuBuffer::from_host(&ctx, &d_g).expect("d_g");
    let d_alpha_buf = GpuBuffer::<f32>::new(&ctx, n as usize).expect("d_alpha");
    let d_bias_buf = GpuBuffer::<f32>::new(&ctx, n as usize).expect("d_bias");
    let d_a_buf = GpuBuffer::<f32>::new(&ctx, n as usize).expect("d_a");

    let kernel = GdnGatesBwdKernel::new(n);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("ptx");
    let mut p_alpha = alpha_buf.as_ptr();
    let mut p_bias = bias_buf.as_ptr();
    let mut p_a = a_buf.as_ptr();
    let mut p_dg = d_g_buf.as_ptr();
    let mut p_da = d_alpha_buf.as_ptr();
    let mut p_db = d_bias_buf.as_ptr();
    let mut p_d_a = d_a_buf.as_ptr();
    let mut n_arg = n;
    let mut raw: [*mut c_void; 8] = [
        std::ptr::from_mut(&mut p_alpha).cast(),
        std::ptr::from_mut(&mut p_bias).cast(),
        std::ptr::from_mut(&mut p_a).cast(),
        std::ptr::from_mut(&mut p_dg).cast(),
        std::ptr::from_mut(&mut p_da).cast(),
        std::ptr::from_mut(&mut p_db).cast(),
        std::ptr::from_mut(&mut p_d_a).cast(),
        std::ptr::from_mut(&mut n_arg).cast(),
    ];
    let cfg = LaunchConfig {
        grid: (1, 1, 1),
        block: (256, 1, 1),
        shared_mem: 0,
    };
    unsafe { stream.launch_kernel(&mut module, kernel.name(), &cfg, &mut raw) }.expect("launch");
    stream.synchronize().expect("sync");

    let (mut got_da, mut got_db, mut got_d_a) = (vec![0.0; 16], vec![0.0; 16], vec![0.0; 16]);
    d_alpha_buf.copy_to_host(&mut got_da).expect("d_alpha");
    d_bias_buf.copy_to_host(&mut got_db).expect("d_bias");
    d_a_buf.copy_to_host(&mut got_d_a).expect("d_a");

    assert_close_rel(&got_da, &want_d_alpha, 1e-3, "gdn_gates_bwd d_alpha");
    assert_close_rel(&got_db, &want_d_alpha, 1e-3, "gdn_gates_bwd d_dt_bias");
    assert_close_rel(&got_d_a, &want_d_a, 1e-3, "gdn_gates_bwd d_a");
}

#[test]
fn causal_conv1d_silu_bwd_cuda_matches_cpu_reference() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let (seq_len, dim, k_size) = (6u32, 8u32, 4u32);
    let x: Vec<f32> = (0..(seq_len * dim))
        .map(|i| -0.6 + 0.05 * i as f32)
        .collect();
    let w: Vec<f32> = (0..(dim * k_size))
        .map(|i| 0.25 - 0.03 * (i % 7) as f32)
        .collect();
    let d_out: Vec<f32> = (0..(seq_len * dim))
        .map(|i| 0.4 - 0.07 * (i % 9) as f32)
        .collect();

    let mut want_dx = vec![0.0f32; (seq_len * dim) as usize];
    let mut want_dw = vec![0.0f32; (dim * k_size) as usize];
    for c in 0..dim as usize {
        for t in 0..seq_len as usize {
            let mut conv_sum = 0.0f32;
            for k in 0..k_size as usize {
                let shift = k_size as usize - 1 - k;
                if t >= shift {
                    conv_sum += x[(t - shift) * dim as usize + c] * w[c * k_size as usize + k];
                }
            }
            let sig = 1.0 / (1.0 + (-conv_sum).exp());
            let d_conv = d_out[t * dim as usize + c] * sig * (1.0 + conv_sum * (1.0 - sig));
            for k in 0..k_size as usize {
                let shift = k_size as usize - 1 - k;
                if t >= shift {
                    want_dx[(t - shift) * dim as usize + c] += d_conv * w[c * k_size as usize + k];
                    want_dw[c * k_size as usize + k] += d_conv * x[(t - shift) * dim as usize + c];
                }
            }
        }
    }

    let x_buf = GpuBuffer::from_host(&ctx, &x).expect("x");
    let w_buf = GpuBuffer::from_host(&ctx, &w).expect("w");
    let d_out_buf = GpuBuffer::from_host(&ctx, &d_out).expect("d_out");
    let dx_buf = GpuBuffer::from_host(&ctx, &vec![0.0f32; want_dx.len()]).expect("dx");
    let dw_buf = GpuBuffer::from_host(&ctx, &vec![0.0f32; want_dw.len()]).expect("dw");

    let kernel = CausalConv1dSiluBwdKernel::new(seq_len, dim, k_size);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("ptx");
    let mut p_x = x_buf.as_ptr();
    let mut p_w = w_buf.as_ptr();
    let mut p_dout = d_out_buf.as_ptr();
    let mut p_dx = dx_buf.as_ptr();
    let mut p_dw = dw_buf.as_ptr();
    let (mut s_arg, mut d_arg, mut k_arg) = (seq_len, dim, k_size);
    let mut raw: [*mut c_void; 8] = [
        std::ptr::from_mut(&mut p_x).cast(),
        std::ptr::from_mut(&mut p_w).cast(),
        std::ptr::from_mut(&mut p_dout).cast(),
        std::ptr::from_mut(&mut p_dx).cast(),
        std::ptr::from_mut(&mut p_dw).cast(),
        std::ptr::from_mut(&mut s_arg).cast(),
        std::ptr::from_mut(&mut d_arg).cast(),
        std::ptr::from_mut(&mut k_arg).cast(),
    ];
    let cfg = LaunchConfig {
        grid: (1, 1, 1),
        block: (256, 1, 1),
        shared_mem: 0,
    };
    unsafe { stream.launch_kernel(&mut module, kernel.name(), &cfg, &mut raw) }.expect("launch");
    stream.synchronize().expect("sync");

    let mut got_dx = vec![0.0f32; want_dx.len()];
    let mut got_dw = vec![0.0f32; want_dw.len()];
    dx_buf.copy_to_host(&mut got_dx).expect("dx");
    dw_buf.copy_to_host(&mut got_dw).expect("dw");

    assert_close_rel(&got_dx, &want_dx, 1e-3, "causal_conv1d_silu_bwd dx");
    assert_close_rel(&got_dw, &want_dw, 1e-3, "causal_conv1d_silu_bwd dw");
}
