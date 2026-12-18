use super::*;
use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use crate::kernels::Kernel;

#[test]
fn chunked_gdn_prefill_enforces_fable_p1_3_memory_bounds_and_emits_ptx() {
    let k = Qwen4ChunkedGdnPrefillKernel::new(16, 128, 32, 128, QWEN4_GDN_PREFILL_CHUNK_SIZE);
    assert_eq!(k.name(), "qwen4_chunked_gdn_prefill");
    assert_eq!((k.grid(), k.block()), ((32, 1, 1), (128, 1, 1)));
    assert_eq!(k.shared_mem_bytes(), 1024);
    // Fable 5.2 P1-3 bound: <= 16 MiB per layer, <= 480 MiB across 30 GDN layers.
    let per_layer = k.per_layer_workspace_bytes();
    assert!(per_layer <= 16 * 1024 * 1024, "per_layer={per_layer}");
    assert!(
        per_layer * 30 <= 480 * 1024 * 1024,
        "30-layer={}",
        per_layer * 30
    );
    let ptx = k.emit_ptx();
    assert!(ptx.contains(".visible .entry qwen4_chunked_gdn_prefill"));
    assert!(
        ptx.contains("bar.sync") && ptx.contains("st.shared.f32") && ptx.contains("ex2.approx.f32")
    );
}

#[test]
#[should_panic(expected = "max_chunk_len must be in 1..=64")]
fn chunked_gdn_prefill_refuses_chunk_above_64() {
    let _ = Qwen4ChunkedGdnPrefillKernel::new(16, 128, 32, 128, 65);
}

fn cpu_sequential_gdn(
    nk: usize,
    dk: usize,
    nv: usize,
    dv: usize,
    seq_len: usize,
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
    let mut out = vec![0.0_f32; seq_len * nv * dv];
    for t in 0..seq_len {
        for h in 0..nv {
            let kh = h % nk;
            let pre = alpha[t * nv + h] + dt_bias[h];
            let sp = if pre > 20.0 {
                pre
            } else {
                (1.0 + pre.exp()).ln()
            };
            let decay = (sp * a[h]).exp();
            let beta = 1.0 / (1.0 + (-beta_raw[t * nv + h]).exp());
            for j in 0..dv {
                let row = (h * dv + j) * dk;
                let mut sk = 0.0_f32;
                for i in 0..dk {
                    state[row + i] *= decay;
                    sk += state[row + i] * k[t * nk * dk + kh * dk + i];
                }
                let delta = (v[t * nv * dv + h * dv + j] - sk) * beta;
                let mut acc = 0.0_f32;
                for i in 0..dk {
                    state[row + i] += k[t * nk * dk + kh * dk + i] * delta;
                    acc += state[row + i] * q[t * nk * dk + kh * dk + i];
                }
                out[t * nv * dv + h * dv + j] = acc * scale;
            }
        }
    }
    out
}

#[test]
fn chunked_gdn_prefill_matches_130_sequential_steps_across_3_chunks_on_cuda() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    // 130 tokens = 3 chunks (64 + 64 + 2), exercising multi-chunk state handoff + tail chunk!
    let (nk, dk, nv, dv, seq_len) = (4usize, 32usize, 8usize, 32usize, 130usize);
    let q: Vec<f32> = (0..seq_len * nk * dk)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03)
        .collect();
    let k: Vec<f32> = (0..seq_len * nk * dk)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.03)
        .collect();
    let v: Vec<f32> = (0..seq_len * nv * dv)
        .map(|i| (((i * 13 + 1) % 23) as f32 - 11.0) * 0.04)
        .collect();
    let alpha: Vec<f32> = (0..seq_len * nv)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let dt_bias: Vec<f32> = (0..nv).map(|h| 0.1 + (h % 4) as f32 * 0.03).collect();
    let a: Vec<f32> = (0..nv).map(|h| -0.35 - (h % 5) as f32 * 0.05).collect();
    let beta_raw: Vec<f32> = (0..seq_len * nv)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.08)
        .collect();
    let init_state: Vec<f32> = (0..nv * dv * dk)
        .map(|i| (((i * 5 + 2) % 13) as f32 - 6.0) * 0.02)
        .collect();

    let mut cpu_state = init_state.clone();
    let cpu_out = cpu_sequential_gdn(
        nk,
        dk,
        nv,
        dv,
        seq_len,
        &q,
        &k,
        &v,
        &alpha,
        &dt_bias,
        &a,
        &beta_raw,
        &mut cpu_state,
    );

    let d_bias = GpuBuffer::from_host(&ctx, &dt_bias).expect("bias");
    let d_a = GpuBuffer::from_host(&ctx, &a).expect("a");
    let d_state = GpuBuffer::from_host(&ctx, &init_state).expect("state");
    let kernel = Qwen4ChunkedGdnPrefillKernel::new(
        nk as u32,
        dk as u32,
        nv as u32,
        dv as u32,
        QWEN4_GDN_PREFILL_CHUNK_SIZE,
    );
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("compile ptx");
    let cfg = LaunchConfig {
        grid: kernel.grid(),
        block: kernel.block(),
        shared_mem: kernel.shared_mem_bytes(),
    };

    let mut gpu_out = vec![0.0_f32; seq_len * nv * dv];
    let mut offset = 0usize;
    while offset < seq_len {
        let clen = (seq_len - offset).min(QWEN4_GDN_PREFILL_CHUNK_SIZE as usize);
        let d_q =
            GpuBuffer::from_host(&ctx, &q[offset * nk * dk..(offset + clen) * nk * dk]).expect("q");
        let d_k =
            GpuBuffer::from_host(&ctx, &k[offset * nk * dk..(offset + clen) * nk * dk]).expect("k");
        let d_v =
            GpuBuffer::from_host(&ctx, &v[offset * nv * dv..(offset + clen) * nv * dv]).expect("v");
        let d_al =
            GpuBuffer::from_host(&ctx, &alpha[offset * nv..(offset + clen) * nv]).expect("al");
        let d_br =
            GpuBuffer::from_host(&ctx, &beta_raw[offset * nv..(offset + clen) * nv]).expect("br");
        let d_o = GpuBuffer::<f32>::new(&ctx, clen * nv * dv).expect("o");
        let mut clen_u32 = clen as u32;
        let mut args: [*mut std::ffi::c_void; 10] = [
            &mut d_q.as_ptr() as *mut _ as *mut _,
            &mut d_k.as_ptr() as *mut _ as *mut _,
            &mut d_v.as_ptr() as *mut _ as *mut _,
            &mut d_al.as_ptr() as *mut _ as *mut _,
            &mut d_bias.as_ptr() as *mut _ as *mut _,
            &mut d_a.as_ptr() as *mut _ as *mut _,
            &mut d_br.as_ptr() as *mut _ as *mut _,
            &mut d_state.as_ptr() as *mut _ as *mut _,
            &mut d_o.as_ptr() as *mut _ as *mut _,
            &mut clen_u32 as *mut _ as *mut _,
        ];
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
                .expect("launch chunk");
        }
        stream.synchronize().expect("sync");
        d_o.copy_to_host(&mut gpu_out[offset * nv * dv..(offset + clen) * nv * dv])
            .expect("d2h o");
        offset += clen;
    }

    let mut gpu_state = vec![0.0_f32; nv * dv * dk];
    d_state.copy_to_host(&mut gpu_state).expect("d2h state");
    let max_o = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    let max_s = gpu_state
        .iter()
        .zip(&cpu_state)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_o < 1e-4, "max_o={max_o}");
    assert!(max_s < 1e-4, "max_s={max_s}");
}
