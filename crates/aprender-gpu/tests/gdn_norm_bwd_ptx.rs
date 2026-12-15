#![cfg(feature = "cuda")]

use std::ffi::c_void;
use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use trueno_gpu::kernels::gdn::{GatedRmsNormBwdKernel, L2NormBwdKernel};
use trueno_gpu::kernels::Kernel;

fn assert_close_rel(got: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] is not finite: {g}");
        let denom = e.abs().max(1e-6);
        let rel = (g - e).abs() / denom;
        assert!(
            rel <= tol,
            "{label}[{i}] mismatch: got={g}, expected={e}, rel={rel} > tol={tol}"
        );
    }
}

#[test]
fn l2_norm_bwd_emits_valid_ptx_and_distinct_names() {
    let k64 = L2NormBwdKernel::new(64, 8, 1e-6);
    let k128 = L2NormBwdKernel::new(128, 16, 1e-6);

    assert_ne!(k64.name(), k128.name());
    assert_eq!(k128.grid(), (16, 1, 1));
    assert_eq!(k128.block(), (32, 1, 1));

    let ptx = k128.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_l2_norm_bwd_128"), "{ptx}");
    assert!(ptx.contains("x_ptr"), "{ptx}");
    assert!(ptx.contains("d_out_ptr"), "{ptx}");
    assert!(ptx.contains("d_x_ptr"), "{ptx}");
    assert!(ptx.contains("rsqrt.approx.f32"), "{ptx}");
    assert!(ptx.contains("shfl.sync.down"), "{ptx}");
    assert!(ptx.contains("fma.rn.f32"), "{ptx}");
    assert!(!ptx.contains("div.rn.f32"), "{ptx}");
}

#[test]
fn gated_rmsnorm_bwd_emits_valid_ptx_and_distinct_names() {
    let k64 = GatedRmsNormBwdKernel::new(64, 8, 1e-6);
    let k128 = GatedRmsNormBwdKernel::new(128, 16, 1e-6);

    assert_ne!(k64.name(), k128.name());
    assert_eq!(k128.grid(), (16, 1, 1));
    assert_eq!(k128.block(), (32, 1, 1));

    let ptx = k128.emit_ptx();
    assert!(!ptx.is_empty());
    assert!(ptx.contains(".entry gdn_gated_rmsnorm_bwd_128"), "{ptx}");
    for param in [
        "o_ptr",
        "z_ptr",
        "w_ptr",
        "d_out_ptr",
        "d_o_ptr",
        "d_z_ptr",
        "d_w_ptr",
    ] {
        assert!(ptx.contains(param), "missing param {param}:\n{ptx}");
    }
    assert!(ptx.contains("rsqrt.approx.f32"), "{ptx}");
    assert!(ptx.contains("shfl.sync.down"), "{ptx}");
    assert!(ptx.contains("ex2.approx.f32"), "{ptx}");
    assert!(ptx.contains("div.rn.f32"), "{ptx}");
}

#[test]
fn l2_norm_bwd_cuda_matches_cpu() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let (head_dim, num_heads, eps) = (64usize, 4usize, 1e-6f32);
    let n = head_dim * num_heads;

    let x: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.37).sin()) * 1.7 + 0.15)
        .collect();
    let d_out: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.53).cos()) * 1.3 - 0.2)
        .collect();

    let mut expected_dx = vec![0.0f32; n];
    for h in 0..num_heads {
        let base = h * head_dim;
        let x_h = &x[base..base + head_dim];
        let do_h = &d_out[base..base + head_dim];
        let sq: f32 = x_h.iter().map(|&v| v * v).sum();
        let dot: f32 = x_h.iter().zip(do_h).map(|(&xv, &dv)| xv * dv).sum();
        let scale = (sq + eps).sqrt().recip();
        let coeff = scale * scale * dot;
        for i in 0..head_dim {
            expected_dx[base + i] = scale * (do_h[i] - coeff * x_h[i]);
        }
    }

    let kernel = L2NormBwdKernel::new(head_dim as u32, num_heads as u32, eps);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("ptx");

    let mut x_buf = GpuBuffer::new(&ctx, n).expect("x_buf");
    let mut do_buf = GpuBuffer::new(&ctx, n).expect("do_buf");
    let dx_buf = GpuBuffer::new(&ctx, n).expect("dx_buf");
    x_buf.copy_from_host(&x).expect("copy x");
    do_buf.copy_from_host(&d_out).expect("copy d_out");

    let cfg = LaunchConfig {
        grid: kernel.grid(),
        block: kernel.block(),
        shared_mem: 0,
    };
    let mut args: [*mut c_void; 3] = [
        x_buf.as_kernel_arg(),
        do_buf.as_kernel_arg(),
        dx_buf.as_kernel_arg(),
    ];
    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
            .expect("launch");
    }
    stream.synchronize().expect("sync");

    let mut got_dx = vec![0.0f32; n];
    dx_buf.copy_to_host(&mut got_dx).expect("copy dx");
    assert_close_rel(&got_dx, &expected_dx, 1e-3, "l2_norm_bwd_dx");
}

#[test]
fn gated_rmsnorm_bwd_cuda_matches_cpu() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let (dim, num_heads, eps) = (64usize, 4usize, 1e-6f32);
    let n = dim * num_heads;

    let o: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.31).sin()) * 1.5 + 0.1)
        .collect();
    let z: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.43).cos()) * 1.8 - 0.1)
        .collect();
    let w: Vec<f32> = (0..dim)
        .map(|i| ((i as f32 * 0.29).sin()) * 0.8 + 0.9)
        .collect();
    let d_out: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.61).sin()) * 1.2 + 0.05)
        .collect();

    let mut expected_do = vec![0.0f32; n];
    let mut expected_dz = vec![0.0f32; n];
    let mut expected_dw = vec![0.0f32; n];
    for h in 0..num_heads {
        let base = h * dim;
        let sq: f32 = o[base..base + dim].iter().map(|&v| v * v).sum();
        let rms = (sq / dim as f32 + eps).sqrt().recip();
        let mut dot = 0.0f32;
        for i in 0..dim {
            let zi = z[base + i];
            let sig = 1.0f32 / (1.0f32 + (-zi).exp());
            let silu = zi * sig;
            let dnorm = d_out[base + i] * w[i] * silu;
            dot += dnorm * o[base + i];
        }
        let coeff = rms * rms * (dot / dim as f32);
        for i in 0..dim {
            let oi = o[base + i];
            let zi = z[base + i];
            let wi = w[i];
            let doi = d_out[base + i];
            let sig = 1.0f32 / (1.0f32 + (-zi).exp());
            let silu = zi * sig;
            let d_silu = sig * (1.0f32 + zi * (1.0f32 - sig));
            let normed = oi * rms;
            let dnorm = doi * wi * silu;
            expected_do[base + i] = rms * (dnorm - coeff * oi);
            expected_dz[base + i] = doi * (normed * wi) * d_silu;
            expected_dw[base + i] = doi * normed * silu;
        }
    }

    let kernel = GatedRmsNormBwdKernel::new(dim as u32, num_heads as u32, eps);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("ptx");

    let mut o_buf = GpuBuffer::new(&ctx, n).expect("o_buf");
    let mut z_buf = GpuBuffer::new(&ctx, n).expect("z_buf");
    let mut w_buf = GpuBuffer::new(&ctx, dim).expect("w_buf");
    let mut dout_buf = GpuBuffer::new(&ctx, n).expect("dout_buf");
    let do_buf = GpuBuffer::new(&ctx, n).expect("do_buf");
    let dz_buf = GpuBuffer::new(&ctx, n).expect("dz_buf");
    let dw_buf = GpuBuffer::new(&ctx, n).expect("dw_buf");

    o_buf.copy_from_host(&o).expect("copy o");
    z_buf.copy_from_host(&z).expect("copy z");
    w_buf.copy_from_host(&w).expect("copy w");
    dout_buf.copy_from_host(&d_out).expect("copy d_out");

    let cfg = LaunchConfig {
        grid: kernel.grid(),
        block: kernel.block(),
        shared_mem: 0,
    };
    let mut args: [*mut c_void; 7] = [
        o_buf.as_kernel_arg(),
        z_buf.as_kernel_arg(),
        w_buf.as_kernel_arg(),
        dout_buf.as_kernel_arg(),
        do_buf.as_kernel_arg(),
        dz_buf.as_kernel_arg(),
        dw_buf.as_kernel_arg(),
    ];
    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
            .expect("launch");
    }
    stream.synchronize().expect("sync");

    let mut got_do = vec![0.0f32; n];
    let mut got_dz = vec![0.0f32; n];
    let mut got_dw = vec![0.0f32; n];
    do_buf.copy_to_host(&mut got_do).expect("copy do");
    dz_buf.copy_to_host(&mut got_dz).expect("copy dz");
    dw_buf.copy_to_host(&mut got_dw).expect("copy dw");

    assert_close_rel(&got_do, &expected_do, 1e-3, "gated_rmsnorm_bwd_do");
    assert_close_rel(&got_dz, &expected_dz, 1e-3, "gated_rmsnorm_bwd_dz");
    assert_close_rel(&got_dw, &expected_dw, 1e-3, "gated_rmsnorm_bwd_dw");
}
