use super::*;
use crate::kernels::Kernel;

#[test]
fn qwen4_fused_adamw_emits_valid_ptx_and_grid() {
    let k = Qwen4FusedAdamwStepKernel::new(1000);
    assert_eq!(k.name(), "qwen4_fused_adamw_step");
    assert_eq!(k.grid(), (4, 1, 1));
    assert_eq!(k.block(), (256, 1, 1));
    let ptx = k.emit_ptx();
    assert!(ptx.contains(".visible .entry qwen4_fused_adamw_step"));
    assert!(ptx.contains("param_ptr"));
    assert!(ptx.contains("grad_ptr"));
    assert!(ptx.contains("m_ptr"));
    assert!(ptx.contains("v_ptr"));
    assert!(ptx.contains("inv_bc1"));
    assert!(ptx.contains("inv_bc2"));
    assert!(ptx.contains("sqrt"));
}

#[test]
#[should_panic(expected = "n must be positive")]
fn qwen4_fused_adamw_refuses_zero_n() {
    let _ = Qwen4FusedAdamwStepKernel::new(0);
}

#[test]
#[should_panic(expected = "step must be >= 1")]
fn qwen4_fused_adamw_refuses_step_zero() {
    let _ = Qwen4FusedAdamwStepKernel::bias_correction_inverses(0.9, 0.999, 0);
}

#[test]
#[should_panic(expected = "betas must lie in [0, 1)")]
fn qwen4_fused_adamw_refuses_invalid_beta() {
    let _ = Qwen4FusedAdamwStepKernel::bias_correction_inverses(1.0, 0.999, 1);
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_fused_adamw_matches_cpu_reference_over_5_steps_on_cuda() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let n = 1000usize; // non-multiple of 256 to exercise tail guard
    let (lr, beta1, beta2, eps, wd) = (2e-4f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);

    let mut cpu_p: Vec<f32> = (0..n)
        .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let mut cpu_m = vec![0.0f32; n];
    let mut cpu_v = vec![0.0f32; n];

    let d_p = GpuBuffer::from_host(&ctx, &cpu_p).expect("d_p");
    let d_m = GpuBuffer::from_host(&ctx, &cpu_m).expect("d_m");
    let d_v = GpuBuffer::from_host(&ctx, &cpu_v).expect("d_v");

    let kernel = Qwen4FusedAdamwStepKernel::new(n as u32);
    let ptx = kernel.emit_ptx();
    let mut module = CudaModule::from_ptx(&ctx, &ptx).expect("compile ptx");
    let cfg = LaunchConfig {
        grid: kernel.grid(),
        block: kernel.block(),
        shared_mem: 0,
    };

    for step in 1..=5u32 {
        let grad: Vec<f32> = (0..n)
            .map(|i| (((i * 11 + step as usize * 5) % 23) as f32 - 11.0) * 0.02)
            .collect();
        let (inv_bc1, inv_bc2) =
            Qwen4FusedAdamwStepKernel::bias_correction_inverses(beta1, beta2, step);

        for i in 0..n {
            cpu_m[i] = beta1 * cpu_m[i] + (1.0 - beta1) * grad[i];
            cpu_v[i] = beta2 * cpu_v[i] + (1.0 - beta2) * grad[i] * grad[i];
            let m_hat = cpu_m[i] * inv_bc1;
            let v_hat = cpu_v[i] * inv_bc2;
            cpu_p[i] = cpu_p[i] * (1.0 - lr * wd) - lr * (m_hat / (v_hat.sqrt() + eps));
        }

        let d_g = GpuBuffer::from_host(&ctx, &grad).expect("d_g");
        let mut p_p = d_p.as_ptr();
        let mut p_g = d_g.as_ptr();
        let mut p_m = d_m.as_ptr();
        let mut p_v = d_v.as_ptr();
        let mut p_lr = lr;
        let mut p_b1 = beta1;
        let mut p_b2 = beta2;
        let mut p_eps = eps;
        let mut p_wd = wd;
        let mut p_bc1 = inv_bc1;
        let mut p_bc2 = inv_bc2;
        let mut args: [*mut std::ffi::c_void; 11] = [
            std::ptr::addr_of_mut!(p_p).cast(),
            std::ptr::addr_of_mut!(p_g).cast(),
            std::ptr::addr_of_mut!(p_m).cast(),
            std::ptr::addr_of_mut!(p_v).cast(),
            std::ptr::addr_of_mut!(p_lr).cast(),
            std::ptr::addr_of_mut!(p_b1).cast(),
            std::ptr::addr_of_mut!(p_b2).cast(),
            std::ptr::addr_of_mut!(p_eps).cast(),
            std::ptr::addr_of_mut!(p_wd).cast(),
            std::ptr::addr_of_mut!(p_bc1).cast(),
            std::ptr::addr_of_mut!(p_bc2).cast(),
        ];
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
                .expect("launch");
        }
    }
    stream.synchronize().expect("sync");

    let mut gpu_p = vec![0.0f32; n];
    let mut gpu_m = vec![0.0f32; n];
    let mut gpu_v = vec![0.0f32; n];
    d_p.copy_to_host(&mut gpu_p).expect("copy p");
    d_m.copy_to_host(&mut gpu_m).expect("copy m");
    d_v.copy_to_host(&mut gpu_v).expect("copy v");

    for (label, got, exp) in [
        ("param", &gpu_p, &cpu_p),
        ("m", &gpu_m, &cpu_m),
        ("v", &gpu_v, &cpu_v),
    ] {
        let max_err = got
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "{label} max_err={max_err} >= 1e-5");
    }
}
