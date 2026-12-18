use super::*;
use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use crate::kernels::Kernel;

#[test]
fn q4k_gate_up_and_down_shared_emit_valid_ptx_and_fixed_grids() {
    let k1 = Qwen4MoeIndirectGateUpSwigluQ4kKernel::new(2048, 512, 256, 8);
    assert_eq!(k1.name(), "qwen4_moe_indirect_gate_up_swiglu_q4k");
    assert_eq!((k1.grid(), k1.block()), ((512, 8, 1), (32, 1, 1)));
    let p1 = k1.emit_ptx();
    assert!(p1.contains(".visible .entry qwen4_moe_indirect_gate_up_swiglu_q4k"));
    assert!(p1.contains("shfl.sync.down.b32") && p1.contains("store_zero:"));

    let k2 = Qwen4MoeIndirectDownSharedQ4kKernel::new(2048, 512, 256, 8);
    assert_eq!(k2.name(), "qwen4_moe_indirect_down_shared_q4k");
    assert_eq!((k2.grid(), k2.block()), ((2048, 1, 1), (32, 1, 1)));
    let p2 = k2.emit_ptx();
    assert!(p2.contains(".visible .entry qwen4_moe_indirect_down_shared_q4k"));
    assert!(p2.contains("shexp_start:") && p2.contains("shexp_gate_ptr"));
}

#[test]
#[should_panic(expected = "multiple of 256")]
fn q4k_gate_up_refuses_unaligned_n_embd() {
    let _ = Qwen4MoeIndirectGateUpSwigluQ4kKernel::new(128, 512, 256, 8);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn q4k_down_shared_refuses_topk_above_experts() {
    let _ = Qwen4MoeIndirectDownSharedQ4kKernel::new(2048, 256, 4, 5);
}

fn unpack_q4k_scale_min(sc: &[u8; 12], j: usize) -> (f32, f32) {
    if j < 4 {
        ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
    } else {
        (
            ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)) as f32,
            ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32,
        )
    }
}

fn dequant_q4k_superblock(d: f32, dmin: f32, sc: &[u8; 12], qs: &[u8; 128], out: &mut Vec<f32>) {
    for j in 0..8usize {
        let (s_u, m_u) = unpack_q4k_scale_min(sc, j);
        let chunk = (j / 2) * 32;
        for l in 0..32usize {
            let q = if j % 2 == 0 {
                qs[chunk + l] & 0xF
            } else {
                qs[chunk + l] >> 4
            };
            out.push(d * s_u * f32::from(q) - dmin * m_u);
        }
    }
}

/// Build deterministic valid Q4_K super-blocks (144 B / 256 weights) and their exact f32 dequant.
fn make_q4k_matrix(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(cols % 256, 0);
    // Exact power-of-2 f16 scales: d = 2^-8 (0x1C00), dmin = 2^-9 (0x1800) for O(1) weights.
    const D_F16: u16 = 0x1C00;
    const D_F32: f32 = 0.00390625;
    const DM_F16: u16 = 0x1800;
    const DM_F32: f32 = 0.001953125;
    let n_sb = (rows * cols) / 256;
    let mut bytes = Vec::with_capacity(n_sb * 144);
    let mut deq = Vec::with_capacity(rows * cols);
    for sb in 0..n_sb {
        bytes.extend_from_slice(&D_F16.to_le_bytes());
        bytes.extend_from_slice(&DM_F16.to_le_bytes());
        let mut sc = [0u8; 12];
        for (i, slot) in sc.iter_mut().enumerate() {
            *slot = (((sb * 13 + seed * 7 + i * 5) % 63) + 1) as u8;
        }
        bytes.extend_from_slice(&sc);
        let mut qs = [0u8; 128];
        for (i, slot) in qs.iter_mut().enumerate() {
            let lo = ((sb * 3 + seed + i * 7) % 16) as u8;
            let hi = ((sb * 5 + seed * 3 + i * 11) % 16) as u8;
            *slot = lo | (hi << 4);
        }
        bytes.extend_from_slice(&qs);
        dequant_q4k_superblock(D_F32, DM_F32, &sc, &qs, &mut deq);
    }
    (bytes, deq)
}

#[test]
fn q4k_indirect_moe_swiglu_and_down_shared_match_cpu_reference_on_cuda() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let (n_embd, n_ff, num_experts, top_k) = (256usize, 256usize, 4usize, 3usize);
    let x: Vec<f32> = (0..n_embd)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.04)
        .collect();
    let (g_q4, g_f32) = make_q4k_matrix(num_experts * n_ff, n_embd, 1);
    let (u_q4, u_f32) = make_q4k_matrix(num_experts * n_ff, n_embd, 2);
    let (d_q4, d_f32) = make_q4k_matrix(num_experts * n_embd, n_ff, 3);
    let (sh_d_q4, sh_d_f32) = make_q4k_matrix(n_embd, n_ff, 4);
    let sh_hid: Vec<f32> = (0..n_ff).map(|i| ((i % 9) as f32 - 4.0) * 0.05).collect();
    let top_ids: [u32; 3] = [3, 1, u32::MAX];
    let top_wts: [f32; 3] = [0.6, 0.4, 0.0];
    let sh_gate: [f32; 1] = [0.35];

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
    let d_g = GpuBuffer::from_host(&ctx, &g_q4).expect("g");
    let d_u = GpuBuffer::from_host(&ctx, &u_q4).expect("u");
    let d_d = GpuBuffer::from_host(&ctx, &d_q4).expect("d");
    let d_sh_d = GpuBuffer::from_host(&ctx, &sh_d_q4).expect("sh_d");
    let d_sh_h = GpuBuffer::from_host(&ctx, &sh_hid).expect("sh_h");
    let d_ids = GpuBuffer::from_host(&ctx, &top_ids).expect("ids");
    let d_wts = GpuBuffer::from_host(&ctx, &top_wts).expect("wts");
    let d_sh_g = GpuBuffer::from_host(&ctx, &sh_gate).expect("sh_g");
    let d_hid = GpuBuffer::<f32>::new(&ctx, top_k * n_ff).expect("hid");
    let d_out = GpuBuffer::<f32>::new(&ctx, n_embd).expect("out");

    let k1 = Qwen4MoeIndirectGateUpSwigluQ4kKernel::new(
        n_embd as u32,
        n_ff as u32,
        num_experts as u32,
        top_k as u32,
    );
    let mut m1 = CudaModule::from_ptx(&ctx, &k1.emit_ptx()).expect("compile k1");
    let mut a1: [*mut std::ffi::c_void; 5] = [
        &mut d_x.as_ptr() as *mut _ as *mut _,
        &mut d_g.as_ptr() as *mut _ as *mut _,
        &mut d_u.as_ptr() as *mut _ as *mut _,
        &mut d_ids.as_ptr() as *mut _ as *mut _,
        &mut d_hid.as_ptr() as *mut _ as *mut _,
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut m1,
                k1.name(),
                &LaunchConfig {
                    grid: k1.grid(),
                    block: k1.block(),
                    shared_mem: 0,
                },
                &mut a1,
            )
            .expect("k1");
    }

    let k2 = Qwen4MoeIndirectDownSharedQ4kKernel::new(
        n_embd as u32,
        n_ff as u32,
        num_experts as u32,
        top_k as u32,
    );
    let mut m2 = CudaModule::from_ptx(&ctx, &k2.emit_ptx()).expect("compile k2");
    let mut a2: [*mut std::ffi::c_void; 8] = [
        &mut d_hid.as_ptr() as *mut _ as *mut _,
        &mut d_d.as_ptr() as *mut _ as *mut _,
        &mut d_ids.as_ptr() as *mut _ as *mut _,
        &mut d_wts.as_ptr() as *mut _ as *mut _,
        &mut d_sh_h.as_ptr() as *mut _ as *mut _,
        &mut d_sh_d.as_ptr() as *mut _ as *mut _,
        &mut d_sh_g.as_ptr() as *mut _ as *mut _,
        &mut d_out.as_ptr() as *mut _ as *mut _,
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut m2,
                k2.name(),
                &LaunchConfig {
                    grid: k2.grid(),
                    block: k2.block(),
                    shared_mem: 0,
                },
                &mut a2,
            )
            .expect("k2");
    }
    stream.synchronize().expect("sync");

    let (mut gpu_hid, mut gpu_out) = (vec![0.0f32; top_k * n_ff], vec![0.0f32; n_embd]);
    d_hid.copy_to_host(&mut gpu_hid).expect("d2h hid");
    d_out.copy_to_host(&mut gpu_out).expect("d2h out");
    let max_h = gpu_hid
        .iter()
        .zip(&cpu_hid)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0f32, f32::max);
    let max_o = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0f32, f32::max);
    assert!(max_h < 1e-4, "max_h={max_h}");
    assert!(max_o < 1e-4, "max_o={max_o}");
    assert!(
        gpu_hid[2 * n_ff..3 * n_ff].iter().all(|&v| v == 0.0),
        "UNFILLED_EXPERT sentinel slot must be exact 0.0"
    );
}
