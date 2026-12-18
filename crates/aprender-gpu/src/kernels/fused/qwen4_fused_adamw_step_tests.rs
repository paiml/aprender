use super::*;
use crate::kernels::Kernel;

#[test]
fn qwen4_fused_adamw_emits_valid_ptx_and_grid() {
    let k = Qwen4FusedAdamwStepKernel::new(1000);
    assert_eq!(k.n(), 1000);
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
fn qwen4_fused_adamw_bias_correction_and_formula_hand_computed() {
    assert!(Qwen4FusedAdamwStepKernel::bias_correction_inverses(0.9, 0.999, 0).is_err());
    assert!(Qwen4FusedAdamwStepKernel::bias_correction_inverses(0.9, 0.999, u32::MAX).is_err());
    assert!(Qwen4FusedAdamwStepKernel::bias_correction_inverses(1.0, 0.999, 1).is_err());
    assert!(Qwen4FusedAdamwStepKernel::bias_correction_inverses(-0.1, 0.999, 1).is_err());

    // Hand-computed: t=1 => 1/(1-0.9)=10.0, 1/(1-0.999_f32)=1000.0129 (f32 repr of 0.999)
    let (bc1_1, bc2_1) =
        Qwen4FusedAdamwStepKernel::bias_correction_inverses(0.9, 0.999, 1).expect("t=1");
    assert!((bc1_1 - 10.0).abs() / 10.0 < 1e-4, "bc1_1={bc1_1}");
    assert!((bc2_1 - 1000.0).abs() / 1000.0 < 1e-4, "bc2_1={bc2_1}");

    // Hand-computed: t=2 => 1/(1-0.81)=5.263158, 1/(1-0.998001)=500.2501
    let (bc1_2, bc2_2) =
        Qwen4FusedAdamwStepKernel::bias_correction_inverses(0.9, 0.999, 2).expect("t=2");
    assert!(
        (bc1_2 - 5.263_158).abs() / 5.263_158 < 1e-4,
        "bc1_2={bc1_2}"
    );
    assert!(
        (bc2_2 - 500.250_1).abs() / 500.250_1 < 1e-4,
        "bc2_2={bc2_2}"
    );

    // Hand-computed: t=10 => 1/(1-0.9^10)=1.5353407, 1/(1-0.999^10)=100.45136
    let (bc1_10, bc2_10) =
        Qwen4FusedAdamwStepKernel::bias_correction_inverses(0.9, 0.999, 10).expect("t=10");
    assert!(
        (bc1_10 - 1.535_340_7).abs() / 1.535_340_7 < 1e-4,
        "bc1_10={bc1_10}"
    );
    assert!(
        (bc2_10 - 100.451_36).abs() / 100.451_36 < 1e-4,
        "bc2_10={bc2_10}"
    );

    // Verify decoupled AdamW step at t=1 from p=1.0, g=0.5, m=0, v=0, lr=2e-4, wd=0.01, eps=1e-8:
    // m_hat = g = 0.5, v_hat = g^2 = 0.25, sqrt(v_hat) = 0.5, step ~= 2e-4 * (0.5 / 0.5) = 2e-4,
    // decay = 1 - 2e-6 => p_new = 0.999998 - 0.0002 = 0.999798
    let (lr, b1, b2, eps, wd) = (2e-4f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);
    let m1 = (1.0 - b1) * 0.5;
    let v1 = (1.0 - b2) * 0.25;
    let p1 = 1.0 * (1.0 - lr * wd) - lr * ((m1 * bc1_1) / ((v1 * bc2_1).sqrt() + eps));
    assert!((p1 - 0.999_798).abs() < 1e-6, "p1={p1}");
}

#[cfg(feature = "cuda")]
#[ignore = "requires CUDA GPU"]
#[test]
fn qwen4_fused_adamw_matches_cpu_reference_over_5_steps_on_cuda() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    let ctx = CudaContext::new(0).expect("CUDA device 0 required");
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
            Qwen4FusedAdamwStepKernel::bias_correction_inverses(beta1, beta2, step)
                .expect("valid bias correction");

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
