#![cfg(feature = "cuda")]
use trueno_gpu::kernels::gdn::MoeSharedGateBwdKernel;
use trueno_gpu::kernels::Kernel;

#[test]
fn moe_shared_gate_bwd_emits_valid_ptx_with_expected_params() {
    let kernel = MoeSharedGateBwdKernel::new(16, 2048);
    let ptx = kernel.emit_ptx();

    assert!(!ptx.is_empty(), "PTX output must not be empty");
    assert!(
        ptx.contains(".entry moe_shared_gate_bwd_16_2048"),
        "missing .entry: {ptx}"
    );
    for param in ["g", "s", "d_y", "d_s", "d_g"] {
        assert!(
            ptx.contains(&format!(".param .u64 {param}")),
            "missing param {param} in PTX:\n{ptx}"
        );
    }
    assert!(ptx.contains("ex2.approx.f32"), "expected sigmoid ex2");
    assert!(ptx.contains("st.global.f32"), "expected global stores");
    assert_eq!(kernel.grid(), (1, 1, 1));
    assert_eq!(kernel.block(), (256, 1, 1));
}

#[test]
fn moe_shared_gate_bwd_distinct_names_across_configs() {
    let k1 = MoeSharedGateBwdKernel::new(8, 1024);
    let k2 = MoeSharedGateBwdKernel::new(8, 2048);
    let k3 = MoeSharedGateBwdKernel::new(32, 1024);

    assert_ne!(k1.name(), k2.name());
    assert_ne!(k1.name(), k3.name());
    assert_ne!(k2.name(), k3.name());

    let ptx2 = k2.emit_ptx();
    let ptx3 = k3.emit_ptx();
    assert!(ptx2.contains(".entry moe_shared_gate_bwd_8_2048"));
    assert!(ptx3.contains(".entry moe_shared_gate_bwd_32_1024"));
}

#[cfg(feature = "cuda")]
fn assert_close_rel(actual: &[f32], expected: &[f32], rel_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let denom = e.abs().max(1e-6);
        let rel = diff / denom;
        assert!(
            rel <= rel_tol,
            "{label}[{i}]: actual={a}, expected={e}, rel_err={rel} > {rel_tol}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn moe_shared_gate_bwd_cuda_matches_cpu_reference() {
    use std::ffi::c_void;
    use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};

    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            println!("CUDA context unavailable ({e}); skipping");
            return;
        }
    };
    let stream = CudaStream::new(&ctx).expect("create CUDA stream");

    let seq_len: u32 = 17;
    let hidden_dim: u32 = 64;
    let n_elem = (seq_len * hidden_dim) as usize;

    // Non-zero gate values so sig_deriv = sig * (1 - sig) is strictly exercised.
    let g: Vec<f32> = (0..seq_len).map(|t| -1.8 + 0.25 * (t as f32)).collect();
    let s: Vec<f32> = (0..n_elem)
        .map(|i| ((i as f32) * 0.13).sin() * 1.5 + 0.4)
        .collect();
    let d_y: Vec<f32> = (0..n_elem)
        .map(|i| ((i as f32) * 0.07).cos() * 1.2 - 0.3)
        .collect();

    let mut expected_ds = vec![0.0f32; n_elem];
    let mut expected_dg = vec![0.0f32; seq_len as usize];
    for t in 0..seq_len as usize {
        let sig = 1.0f32 / (1.0f32 + (-g[t]).exp());
        let sig_deriv = sig * (1.0f32 - sig);
        let mut acc = 0.0f32;
        for d in 0..hidden_dim as usize {
            let idx = t * hidden_dim as usize + d;
            expected_ds[idx] = d_y[idx] * sig;
            acc += d_y[idx] * s[idx] * sig_deriv;
        }
        expected_dg[t] = acc;
    }

    let kernel = MoeSharedGateBwdKernel::new(seq_len, hidden_dim);
    let ptx = kernel.emit_ptx();
    let mut module = CudaModule::from_ptx(&ctx, &ptx).expect("load PTX module");

    let mut g_buf: GpuBuffer<f32> = GpuBuffer::new(&ctx, seq_len as usize).unwrap();
    let mut s_buf: GpuBuffer<f32> = GpuBuffer::new(&ctx, n_elem).unwrap();
    let mut dy_buf: GpuBuffer<f32> = GpuBuffer::new(&ctx, n_elem).unwrap();
    let ds_buf: GpuBuffer<f32> = GpuBuffer::new(&ctx, n_elem).unwrap();
    let dg_buf: GpuBuffer<f32> = GpuBuffer::new(&ctx, seq_len as usize).unwrap();

    g_buf.copy_from_host(&g).unwrap();
    s_buf.copy_from_host(&s).unwrap();
    dy_buf.copy_from_host(&d_y).unwrap();

    let config = LaunchConfig {
        grid: kernel.grid(),
        block: kernel.block(),
        shared_mem: 0,
    };
    let mut args: [*mut c_void; 5] = [
        g_buf.as_kernel_arg(),
        s_buf.as_kernel_arg(),
        dy_buf.as_kernel_arg(),
        ds_buf.as_kernel_arg(),
        dg_buf.as_kernel_arg(),
    ];

    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &config, &mut args)
            .expect("launch kernel");
    }
    stream.synchronize().expect("synchronize stream");

    let mut actual_ds = vec![0.0f32; n_elem];
    let mut actual_dg = vec![0.0f32; seq_len as usize];
    ds_buf.copy_to_host(&mut actual_ds).unwrap();
    dg_buf.copy_to_host(&mut actual_dg).unwrap();

    assert_close_rel(&actual_ds, &expected_ds, 1e-3, "d_s");
    assert_close_rel(&actual_dg, &expected_dg, 1e-3, "d_g");
}
