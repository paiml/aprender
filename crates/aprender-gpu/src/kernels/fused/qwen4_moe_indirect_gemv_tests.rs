use super::*;
use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use crate::kernels::Kernel;

#[test]
fn gate_up_swiglu_emits_valid_ptx_and_fixed_grid() {
    let k = Qwen4MoeIndirectGateUpSwigluKernel::new(2048, 512, 256, 8);
    assert_eq!(k.name(), "qwen4_moe_indirect_gate_up_swiglu_q8_0");
    assert_eq!(k.grid(), (512, 8, 1));
    assert_eq!(k.block(), (32, 1, 1));
    let ptx = k.emit_ptx();
    assert!(ptx.contains(".visible .entry qwen4_moe_indirect_gate_up_swiglu_q8_0"));
    assert!(ptx.contains("top_ids_ptr"));
    assert!(ptx.contains("gate_exps_ptr"));
    assert!(ptx.contains("up_exps_ptr"));
    assert!(ptx.contains("shfl.sync.down.b32"));
    assert!(ptx.contains("ex2.approx.f32"));
    assert!(ptx.contains("store_zero:"));
}

#[test]
fn down_shared_emits_valid_ptx_and_fixed_grid() {
    let k = Qwen4MoeIndirectDownSharedKernel::new(2048, 512, 256, 8);
    assert_eq!(k.name(), "qwen4_moe_indirect_down_shared_q8_0");
    assert_eq!(k.grid(), (2048, 1, 1));
    assert_eq!(k.block(), (32, 1, 1));
    let ptx = k.emit_ptx();
    assert!(ptx.contains(".visible .entry qwen4_moe_indirect_down_shared_q8_0"));
    assert!(ptx.contains("top_ids_ptr"));
    assert!(ptx.contains("top_weights_ptr"));
    assert!(ptx.contains("down_shexp_ptr"));
    assert!(ptx.contains("shexp_gate_ptr"));
    assert!(ptx.contains("shfl.sync.down.b32"));
    assert!(ptx.contains("shexp_start:"));
}

#[test]
#[should_panic(expected = "multiple of 32")]
fn gate_up_refuses_unaligned_n_embd() {
    let _ = Qwen4MoeIndirectGateUpSwigluKernel::new(30, 512, 256, 8);
}

#[test]
#[should_panic(expected = "multiple of 32")]
fn down_shared_refuses_unaligned_n_ff() {
    let _ = Qwen4MoeIndirectDownSharedKernel::new(2048, 30, 256, 8);
}

#[test]
#[should_panic(expected = "dims must be positive")]
fn gate_up_refuses_zero_top_k() {
    let _ = Qwen4MoeIndirectGateUpSwigluKernel::new(64, 32, 8, 0);
}

/// Encode `[rows, cols]` f32 slice (cols % 32 == 0) into Q8_0 bytes using exact f16 power-of-two scale.
fn quantize_q8_0_ref(src: &[f32]) -> (Vec<u8>, Vec<f32>) {
    // 0.0625 = 2^-4 -> IEEE 754 binary16 = (15 - 4) << 10 = 11 << 10 = 0x2C00.
    const SCALE_F16: u16 = 0x2C00;
    const SCALE_F32: f32 = 0.0625;
    let mut bytes = Vec::with_capacity((src.len() / 32) * 34);
    let mut deq = Vec::with_capacity(src.len());
    for blk in src.chunks_exact(32) {
        bytes.extend_from_slice(&SCALE_F16.to_le_bytes());
        for &v in blk {
            let q = (v / SCALE_F32).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
            deq.push(SCALE_F32 * f32::from(q));
        }
    }
    (bytes, deq)
}

#[test]
fn indirect_gate_up_swiglu_and_down_shared_match_cpu_reference_on_cuda() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let (n_embd, n_ff, num_experts, top_k) = (64usize, 32usize, 4usize, 3usize);
    let x: Vec<f32> = (0..n_embd).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let mk_mat = |len: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let raw: Vec<f32> = (0..len)
            .map(|i| (((i * 11 + seed * 5) % 19) as f32 - 9.0) * 0.05)
            .collect();
        quantize_q8_0_ref(&raw)
    };
    let (g_q8, g_f32) = mk_mat(num_experts * n_ff * n_embd, 1);
    let (u_q8, u_f32) = mk_mat(num_experts * n_ff * n_embd, 2);
    let (d_q8, d_f32) = mk_mat(num_experts * n_embd * n_ff, 3);
    let (sh_d_q8, sh_d_f32) = mk_mat(n_embd * n_ff, 4);
    let sh_hid: Vec<f32> = (0..n_ff).map(|i| (i as f32 - 15.0) * 0.1).collect();
    // Include u32::MAX sentinel in slot 2 to prove unfilled expert skips cleanly without OOB.
    let top_ids: [u32; 3] = [2, 0, u32::MAX];
    let top_wts: [f32; 3] = [0.65, 0.35, 0.0];
    let sh_gate: [f32; 1] = [0.42];

    let mut cpu_hid = vec![0.0f32; top_k * n_ff];
    for (slot, &eid) in top_ids.iter().enumerate() {
        if (eid as usize) >= num_experts {
            continue;
        }
        for r in 0..n_ff {
            let base = (eid as usize) * n_ff * n_embd + r * n_embd;
            let gv: f32 = (0..n_embd).map(|k| g_f32[base + k] * x[k]).sum();
            let uv: f32 = (0..n_embd).map(|k| u_f32[base + k] * x[k]).sum();
            cpu_hid[slot * n_ff + r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
    }
    let mut cpu_out = vec![0.0f32; n_embd];
    for r in 0..n_embd {
        let mut acc = 0.0f32;
        for (slot, &eid) in top_ids.iter().enumerate() {
            if (eid as usize) >= num_experts {
                continue;
            }
            let base = (eid as usize) * n_embd * n_ff + r * n_ff;
            let dot: f32 = (0..n_ff)
                .map(|k| d_f32[base + k] * cpu_hid[slot * n_ff + k])
                .sum();
            acc += dot * top_wts[slot];
        }
        let sh_dot: f32 = (0..n_ff).map(|k| sh_d_f32[r * n_ff + k] * sh_hid[k]).sum();
        cpu_out[r] = acc + sh_dot * sh_gate[0];
    }

    let d_x = GpuBuffer::from_host(&ctx, &x).expect("x");
    let d_g = GpuBuffer::from_host(&ctx, &g_q8).expect("g");
    let d_u = GpuBuffer::from_host(&ctx, &u_q8).expect("u");
    let d_d = GpuBuffer::from_host(&ctx, &d_q8).expect("d");
    let d_sh_d = GpuBuffer::from_host(&ctx, &sh_d_q8).expect("sh_d");
    let d_sh_h = GpuBuffer::from_host(&ctx, &sh_hid).expect("sh_h");
    let d_ids = GpuBuffer::from_host(&ctx, &top_ids).expect("ids");
    let d_wts = GpuBuffer::from_host(&ctx, &top_wts).expect("wts");
    let d_sh_g = GpuBuffer::from_host(&ctx, &sh_gate).expect("sh_g");
    let mut d_hid = GpuBuffer::<f32>::new(&ctx, top_k * n_ff).expect("hid");
    let mut d_out = GpuBuffer::<f32>::new(&ctx, n_embd).expect("out");

    let k1 = Qwen4MoeIndirectGateUpSwigluKernel::new(
        n_embd as u32,
        n_ff as u32,
        num_experts as u32,
        top_k as u32,
    );
    let mut m1 = CudaModule::from_ptx(&ctx, &k1.emit_ptx()).expect("compile k1");
    let mut args1: [*mut std::ffi::c_void; 5] = [
        &mut d_x.as_ptr() as *mut _ as *mut _,
        &mut d_g.as_ptr() as *mut _ as *mut _,
        &mut d_u.as_ptr() as *mut _ as *mut _,
        &mut d_ids.as_ptr() as *mut _ as *mut _,
        &mut d_hid.as_ptr() as *mut _ as *mut _,
    ];
    let cfg1 = LaunchConfig {
        grid: k1.grid(),
        block: k1.block(),
        shared_mem: 0,
    };
    unsafe {
        stream
            .launch_kernel(&mut m1, k1.name(), &cfg1, &mut args1)
            .expect("launch k1");
    }

    let k2 = Qwen4MoeIndirectDownSharedKernel::new(
        n_embd as u32,
        n_ff as u32,
        num_experts as u32,
        top_k as u32,
    );
    let mut m2 = CudaModule::from_ptx(&ctx, &k2.emit_ptx()).expect("compile k2");
    let mut args2: [*mut std::ffi::c_void; 8] = [
        &mut d_hid.as_ptr() as *mut _ as *mut _,
        &mut d_d.as_ptr() as *mut _ as *mut _,
        &mut d_ids.as_ptr() as *mut _ as *mut _,
        &mut d_wts.as_ptr() as *mut _ as *mut _,
        &mut d_sh_h.as_ptr() as *mut _ as *mut _,
        &mut d_sh_d.as_ptr() as *mut _ as *mut _,
        &mut d_sh_g.as_ptr() as *mut _ as *mut _,
        &mut d_out.as_ptr() as *mut _ as *mut _,
    ];
    let cfg2 = LaunchConfig {
        grid: k2.grid(),
        block: k2.block(),
        shared_mem: 0,
    };
    unsafe {
        stream
            .launch_kernel(&mut m2, k2.name(), &cfg2, &mut args2)
            .expect("launch k2");
    }
    stream.synchronize().expect("sync");

    let mut gpu_hid = vec![0.0f32; top_k * n_ff];
    let mut gpu_out = vec![0.0f32; n_embd];
    d_hid.copy_to_host(&mut gpu_hid).expect("d2h hid");
    d_out.copy_to_host(&mut gpu_out).expect("d2h out");
    for (i, (&g, &c)) in gpu_hid.iter().zip(&cpu_hid).enumerate() {
        assert!((g - c).abs() < 1e-4, "hid[{i}]: gpu={g} cpu={c}");
    }
    for (i, (&g, &c)) in gpu_out.iter().zip(&cpu_out).enumerate() {
        assert!((g - c).abs() < 1e-4, "out[{i}]: gpu={g} cpu={c}");
    }
}
