use super::*;
use crate::kernels::{
    Qwen4MoeIndirectDownShared2Kernel as ReExportDown2,
    Qwen4MoeIndirectGateUpSwiglu2Kernel as ReExportGateUp2,
};

#[test]
fn qwen4_moe_b2_ptx_and_grid_contract() {
    let g = ReExportGateUp2::new(2048, 513, 256, 8);
    assert_eq!(g.name(), "qwen4_moe_indirect_gate_up_swiglu2_q8_0");
    assert_eq!(g.grid(), (129, 8, 1));
    assert_eq!(g.block(), (128, 1, 1));
    let pg = g.emit_ptx();
    assert!(pg.contains(".entry qwen4_moe_indirect_gate_up_swiglu2_q8_0"));
    assert!(
        pg.contains("setp.ge.u32") && pg.contains("bra store_zero;"),
        "expert-id guard missing"
    );
    assert!(
        pg.contains("store_zero:") && pg.matches("st.global.f32").count() == 4,
        "must store 2 outputs + 2 zeros"
    );
    assert!(
        pg.contains("add.u32") && pg.contains(", 4;"),
        "block stride +4 missing"
    );
    assert!(
        pg.contains("and.b32") && pg.contains("255;"),
        "0xFF byte mask missing"
    );
    assert!(
        pg.matches("bra exit;").count() >= 4,
        "row/slot/lane OOB guards missing"
    );

    let d = ReExportDown2::new(2049, 512, 256, 8);
    assert_eq!(d.name(), "qwen4_moe_indirect_down_shared2_q8_0");
    assert_eq!(d.grid(), (513, 1, 1));
    assert_eq!(d.block(), (128, 1, 1));
    let pd = d.emit_ptx();
    assert!(pd.contains(".entry qwen4_moe_indirect_down_shared2_q8_0"));
    assert!(
        pd.contains("bra slot_next;"),
        "sentinel slot_next skip missing"
    );
    assert!(pd.contains("slot_next:") && pd.contains("shexp_start:"));
    assert!(pd.contains("top_weights_ptr") && pd.contains("shexp_gate_ptr"));
    assert_eq!(
        pd.matches("st.global.f32").count(),
        2,
        "must store out0 and out1"
    );
    assert!(
        pd.matches("fma.rn.f32").count() >= 18,
        "routing weight & shared gate FMAs missing"
    );

    // Exact boundary acceptance (top_k == 65535 ok!)
    let g_max = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(32, 1, 1, 65535);
    assert_eq!(g_max.grid(), (1, 65535, 1));
}

#[test]
#[should_panic(expected = "n_embd must be positive multiple of 32")]
fn gate_up2_refuses_bad_n_embd() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(48, 32, 4, 2);
}

#[test]
#[should_panic(expected = "n_embd must be positive multiple of 32")]
fn gate_up2_refuses_zero_n_embd() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(0, 32, 4, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gate_up2_refuses_top_k_over_grid_y() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(64, 32, 4, 65536);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gate_up2_refuses_zero_n_ff() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(64, 0, 4, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gate_up2_refuses_zero_experts() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(64, 32, 0, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gate_up2_refuses_zero_top_k() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(64, 32, 4, 0);
}

#[test]
#[should_panic(expected = "n_ff must be positive multiple of 32")]
fn down_shared2_refuses_bad_n_ff() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(64, 48, 4, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn down_shared2_refuses_zero_n_embd() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(0, 32, 4, 2);
}

#[test]
#[should_panic(expected = "top_k * n_ff overflow")]
fn gate_up2_refuses_slot_overflow() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(32, 1 << 20, 4, 4097);
}

#[test]
#[should_panic(expected = "top_k * n_ff overflow")]
fn down_shared2_refuses_slot_overflow() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(32, 1 << 20, 4, 4097);
}

#[test]
#[should_panic(expected = "expert_bytes overflow")]
fn gate_up2_refuses_expert_bytes_overflow() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(126_322_592, 32, 4, 2);
}

#[test]
#[should_panic(expected = "expert_bytes overflow")]
fn down_shared2_refuses_expert_bytes_overflow() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(32, 126_322_592, 4, 2);
}

#[cfg(feature = "cuda")]
fn make_test_q8(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    let n_blk = (rows * cols) / 32;
    let mut b = Vec::with_capacity(n_blk * 34);
    let mut f = Vec::with_capacity(rows * cols);
    for bl in 0..n_blk {
        b.extend_from_slice(&0x2800u16.to_le_bytes()); // f16 0.03125
        for i in 0..32 {
            let q = match (bl + i + seed) % 19 {
                0 => -128i8,
                1 => 127i8,
                _ => (((bl * 7 + seed * 13 + i * 5) % 15) as i8) - 7,
            };
            b.push(q as u8);
            f.push(f32::from(q) * 0.03125);
        }
    }
    (b, f)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cpu_moe_ref(
    ne: usize,
    nf: usize,
    nx: usize,
    gf: &[f32],
    uf: &[f32],
    df: &[f32],
    sdf: &[f32],
    ids: &[u32],
    wts: &[f32],
    sg: f32,
    x: &[f32],
    sh: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; ne];
    for (&eid, &wt) in ids.iter().zip(wts) {
        if (eid as usize) >= nx {
            continue;
        }
        let e = eid as usize;
        let hid: Vec<f32> = (0..nf)
            .map(|r| {
                let gd: f32 = (0..ne).map(|c| gf[(e * nf + r) * ne + c] * x[c]).sum();
                let ud: f32 = (0..ne).map(|c| uf[(e * nf + r) * ne + c] * x[c]).sum();
                (gd / (1.0 + (-gd).exp())) * ud
            })
            .collect();
        for r in 0..ne {
            let dd: f32 = (0..nf).map(|c| df[(e * ne + r) * nf + c] * hid[c]).sum();
            out[r] += wt * dd;
        }
    }
    for r in 0..ne {
        let sd: f32 = (0..nf).map(|c| sdf[r * nf + c] * sh[c]).sum();
        out[r] += sg * sd;
    }
    out
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_moe_indirect_b2_matches_cpu_reference() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (ne, nf, nx, tk) = (64usize, 32usize, 4usize, 3usize);
    let (gb, gf) = make_test_q8(nx * nf, ne, 1);
    let (ub, uf) = make_test_q8(nx * nf, ne, 2);
    let (db, df) = make_test_q8(nx * ne, nf, 3);
    let (sdb, sdf) = make_test_q8(ne, nf, 4);
    let x0: Vec<f32> = (0..ne).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let x1: Vec<f32> = (0..ne).map(|i| ((i % 9) as f32 - 4.0) * 0.07).collect();
    let sh0: Vec<f32> = (0..nf).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect();
    let sh1: Vec<f32> = (0..nf).map(|i| ((i % 5) as f32 - 2.0) * 0.06).collect();
    let (ids, wts, sg) = ([1u32, 3u32, u32::MAX], [0.6f32, 0.4f32, 9.9f32], 0.75f32);
    let ref0 = cpu_moe_ref(ne, nf, nx, &gf, &uf, &df, &sdf, &ids, &wts, sg, &x0, &sh0);
    let ref1 = cpu_moe_ref(ne, nf, nx, &gf, &uf, &df, &sdf, &ids, &wts, sg, &x1, &sh1);

    let (dx0, dx1, dg, du, dd, dsd) = (
        GpuBuffer::from_host_device(&ctx, &x0).unwrap(),
        GpuBuffer::from_host_device(&ctx, &x1).unwrap(),
        GpuBuffer::from_host_device(&ctx, &gb).unwrap(),
        GpuBuffer::from_host_device(&ctx, &ub).unwrap(),
        GpuBuffer::from_host_device(&ctx, &db).unwrap(),
        GpuBuffer::from_host_device(&ctx, &sdb).unwrap(),
    );
    let (dids, dwts, dsh0, dsh1, dsg) = (
        GpuBuffer::from_host_device(&ctx, &ids).unwrap(),
        GpuBuffer::from_host_device(&ctx, &wts).unwrap(),
        GpuBuffer::from_host_device(&ctx, &sh0).unwrap(),
        GpuBuffer::from_host_device(&ctx, &sh1).unwrap(),
        GpuBuffer::from_host_device(&ctx, &[sg]).unwrap(),
    );
    let (dm0, dm1, do0, do1) = (
        GpuBuffer::<f32>::new_device(&ctx, tk * nf).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, tk * nf).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, ne).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, ne).unwrap(),
    );

    let gu = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(ne as u32, nf as u32, nx as u32, tk as u32);
    let dn = Qwen4MoeIndirectDownShared2Kernel::new(ne as u32, nf as u32, nx as u32, tk as u32);
    let mut m_gu = CudaModule::from_ptx(&ctx, &gu.emit_ptx()).unwrap();
    let mut m_dn = CudaModule::from_ptx(&ctx, &dn.emit_ptx()).unwrap();
    let (mut p_x0, mut p_x1, mut p_g, mut p_u, mut p_ids, mut p_m0, mut p_m1) = (
        dx0.as_ptr(),
        dx1.as_ptr(),
        dg.as_ptr(),
        du.as_ptr(),
        dids.as_ptr(),
        dm0.as_ptr(),
        dm1.as_ptr(),
    );
    let mut a_gu: [*mut c_void; 7] = [
        (&mut p_x0 as *mut u64).cast(),
        (&mut p_x1 as *mut u64).cast(),
        (&mut p_g as *mut u64).cast(),
        (&mut p_u as *mut u64).cast(),
        (&mut p_ids as *mut u64).cast(),
        (&mut p_m0 as *mut u64).cast(),
        (&mut p_m1 as *mut u64).cast(),
    ];
    let (mut p_d, mut p_wts, mut p_sh0, mut p_sh1, mut p_dsd, mut p_sg, mut p_o0, mut p_o1) = (
        dd.as_ptr(),
        dwts.as_ptr(),
        dsh0.as_ptr(),
        dsh1.as_ptr(),
        dsd.as_ptr(),
        dsg.as_ptr(),
        do0.as_ptr(),
        do1.as_ptr(),
    );
    let mut a_dn: [*mut c_void; 11] = [
        (&mut p_m0 as *mut u64).cast(),
        (&mut p_m1 as *mut u64).cast(),
        (&mut p_d as *mut u64).cast(),
        (&mut p_ids as *mut u64).cast(),
        (&mut p_wts as *mut u64).cast(),
        (&mut p_sh0 as *mut u64).cast(),
        (&mut p_sh1 as *mut u64).cast(),
        (&mut p_dsd as *mut u64).cast(),
        (&mut p_sg as *mut u64).cast(),
        (&mut p_o0 as *mut u64).cast(),
        (&mut p_o1 as *mut u64).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut m_gu,
                gu.name(),
                &LaunchConfig {
                    grid: gu.grid(),
                    block: gu.block(),
                    shared_mem: 0,
                },
                &mut a_gu,
            )
            .unwrap();
        stream
            .launch_kernel(
                &mut m_dn,
                dn.name(),
                &LaunchConfig {
                    grid: dn.grid(),
                    block: dn.block(),
                    shared_mem: 0,
                },
                &mut a_dn,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let (mut mid0, mut out0, mut out1) =
        (vec![0.0f32; tk * nf], vec![0.0f32; ne], vec![0.0f32; ne]);
    dm0.copy_to_host(&mut mid0).unwrap();
    do0.copy_to_host(&mut out0).unwrap();
    do1.copy_to_host(&mut out1).unwrap();
    assert!(
        mid0[2 * nf..3 * nf].iter().all(|&v| v == 0.0),
        "sentinel slot not zeroed"
    );
    let e0 = out0
        .iter()
        .zip(&ref0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let e1 = out1
        .iter()
        .zip(&ref1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(e0 < 1e-3 && e1 < 1e-3, "moe b2 mismatch: e0={e0} e1={e1}");
}
