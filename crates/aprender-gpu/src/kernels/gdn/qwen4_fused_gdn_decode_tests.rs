use super::*;
use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use crate::kernels::Kernel;

#[test]
fn fused_gdn_decode_emits_valid_ptx_and_shapes() {
    let k = Qwen4FusedGdnDecodeKernel::new(16, 128, 32, 128);
    assert_eq!(k.name(), "qwen4_fused_gdn_decode");
    assert_eq!(k.grid(), (32, 1, 1));
    assert_eq!(k.block(), (128, 1, 1));
    assert_eq!(k.shared_mem_bytes(), 1024);
    let ptx = k.emit_ptx();
    assert!(ptx.contains(".visible .entry qwen4_fused_gdn_decode"));
    assert!(ptx.contains("bar.sync"));
    assert!(ptx.contains("st.shared.f32"));
    assert!(ptx.contains("ld.shared.f32"));
    assert!(ptx.contains("ex2.approx.f32"));
}

#[test]
#[should_panic(expected = "head counts must be positive")]
fn fused_gdn_decode_refuses_zero_heads() {
    let _ = Qwen4FusedGdnDecodeKernel::new(0, 128, 32, 128);
}

#[test]
#[should_panic(expected = "head dims must be positive and equal")]
fn fused_gdn_decode_refuses_mismatched_dims() {
    let _ = Qwen4FusedGdnDecodeKernel::new(16, 64, 32, 128);
}

fn cpu_fused_gdn_step(
    nk: usize,
    dk: usize,
    nv: usize,
    dv: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    beta_raw: &[f32],
    state: &mut [f32],
) -> Vec<f32> {
    let scale = 1.0_f32 / (dk as f32).sqrt();
    let mut out = vec![0.0_f32; nv * dv];
    for h in 0..nv {
        let kh = h % nk;
        let pre = alpha[h] + dt_bias[h];
        let sp = if pre > 20.0 {
            pre
        } else {
            (1.0 + pre.exp()).ln()
        };
        let decay = (sp * a[h]).exp();
        let beta = 1.0 / (1.0 + (-beta_raw[h]).exp());
        for j in 0..dv {
            let row = (h * dv + j) * dk;
            let mut sk = 0.0_f32;
            for i in 0..dk {
                state[row + i] *= decay;
                sk += state[row + i] * k[kh * dk + i];
            }
            let delta = (v[h * dv + j] - sk) * beta;
            let mut acc = 0.0_f32;
            for i in 0..dk {
                state[row + i] += k[kh * dk + i] * delta;
                acc += state[row + i] * q[kh * dk + i];
            }
            out[h * dv + j] = acc * scale;
        }
    }
    out
}

#[test]
fn fused_gdn_decode_matches_cpu_reference_on_cuda_qwen4_35b_dims() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    // Exact Qwen4-35B-A3B GDN dimensions: 16 k-heads, 32 v-heads, Dk=Dv=128.
    let (nk, dk, nv, dv) = (16usize, 128usize, 32usize, 128usize);
    let q: Vec<f32> = (0..nk * dk)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03)
        .collect();
    let k: Vec<f32> = (0..nk * dk)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.03)
        .collect();
    let v: Vec<f32> = (0..nv * dv)
        .map(|i| (((i * 13 + 1) % 23) as f32 - 11.0) * 0.04)
        .collect();
    let alpha: Vec<f32> = (0..nv).map(|h| (h as f32 - 16.0) * 0.05).collect();
    let dt_bias: Vec<f32> = (0..nv).map(|h| 0.1 + (h % 5) as f32 * 0.02).collect();
    let a: Vec<f32> = (0..nv).map(|h| -0.4 - (h % 7) as f32 * 0.05).collect();
    let beta_raw: Vec<f32> = (0..nv).map(|h| (h as f32 - 12.0) * 0.08).collect();
    let init_state: Vec<f32> = (0..nv * dv * dk)
        .map(|i| (((i * 5 + 2) % 13) as f32 - 6.0) * 0.02)
        .collect();

    let mut cpu_state = init_state.clone();
    let cpu_out = cpu_fused_gdn_step(
        nk,
        dk,
        nv,
        dv,
        &q,
        &k,
        &v,
        &alpha,
        &dt_bias,
        &a,
        &beta_raw,
        &mut cpu_state,
    );

    let d_q = GpuBuffer::from_host(&ctx, &q).expect("q");
    let d_k = GpuBuffer::from_host(&ctx, &k).expect("k");
    let d_v = GpuBuffer::from_host(&ctx, &v).expect("v");
    let d_alpha = GpuBuffer::from_host(&ctx, &alpha).expect("alpha");
    let d_bias = GpuBuffer::from_host(&ctx, &dt_bias).expect("bias");
    let d_a = GpuBuffer::from_host(&ctx, &a).expect("a");
    let d_braw = GpuBuffer::from_host(&ctx, &beta_raw).expect("braw");
    let d_state = GpuBuffer::from_host(&ctx, &init_state).expect("state");
    let d_out = GpuBuffer::<f32>::new(&ctx, nv * dv).expect("out");

    let kernel = Qwen4FusedGdnDecodeKernel::new(nk as u32, dk as u32, nv as u32, dv as u32);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("compile ptx");
    let mut args: [*mut std::ffi::c_void; 9] = [
        &mut d_q.as_ptr() as *mut _ as *mut _,
        &mut d_k.as_ptr() as *mut _ as *mut _,
        &mut d_v.as_ptr() as *mut _ as *mut _,
        &mut d_alpha.as_ptr() as *mut _ as *mut _,
        &mut d_bias.as_ptr() as *mut _ as *mut _,
        &mut d_a.as_ptr() as *mut _ as *mut _,
        &mut d_braw.as_ptr() as *mut _ as *mut _,
        &mut d_state.as_ptr() as *mut _ as *mut _,
        &mut d_out.as_ptr() as *mut _ as *mut _,
    ];
    let cfg = LaunchConfig {
        grid: kernel.grid(),
        block: kernel.block(),
        shared_mem: kernel.shared_mem_bytes(),
    };
    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
            .expect("launch fused gdn");
    }
    stream.synchronize().expect("sync");

    let mut gpu_state = vec![0.0_f32; nv * dv * dk];
    let mut gpu_out = vec![0.0_f32; nv * dv];
    d_state.copy_to_host(&mut gpu_state).expect("d2h state");
    d_out.copy_to_host(&mut gpu_out).expect("d2h out");

    let max_out_err = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    let max_state_err = gpu_state
        .iter()
        .zip(&cpu_state)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_out_err < 1e-4, "max_out_err={max_out_err}");
    assert!(max_state_err < 1e-4, "max_state_err={max_state_err}");
}
