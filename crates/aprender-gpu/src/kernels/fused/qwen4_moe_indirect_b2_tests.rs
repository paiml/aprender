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

    // Exact boundary & accept-at-1 pairs (top_k==65535, top_k*n_ff==u32::MAX, top_k=1, experts=1, n_embd=1)
    let g_max = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(32, 1, 1, 65535);
    assert_eq!(g_max.grid(), (1, 65535, 1));
    assert_eq!(
        Qwen4MoeIndirectGateUpSwiglu2Kernel::new(32, 65537, 1, 65535).grid(),
        (16385, 65535, 1)
    );
    assert_eq!(
        Qwen4MoeIndirectGateUpSwiglu2Kernel::new(64, 32, 4, 1).grid(),
        (8, 1, 1)
    );
    assert_eq!(
        Qwen4MoeIndirectDownShared2Kernel::new(64, 32, 4, 1).grid(),
        (16, 1, 1)
    );
    assert_eq!(
        Qwen4MoeIndirectDownShared2Kernel::new(64, 32, 1, 2).grid(),
        (16, 1, 1)
    );
    assert_eq!(
        Qwen4MoeIndirectDownShared2Kernel::new(1, 32, 4, 2).grid(),
        (1, 1, 1)
    );
    // Largest valid multiple-of-32 down slot product (134_217_727 * 32 = 4_294_967_264 <= u32::MAX)
    assert_eq!(
        Qwen4MoeIndirectDownShared2Kernel::new(1, 32, 1, 134_217_727).grid(),
        (1, 1, 1)
    );
    // Paired accepted near-miss for checked_expert_bytes(n_embd, n_ff) operand-swap kill (30 * 142_606_336 <= u32::MAX)
    assert_eq!(
        Qwen4MoeIndirectDownShared2Kernel::new(30, 134_217_728, 1, 1).grid(),
        (8, 1, 1)
    );
    assert_eq!(pg, EXPECTED_GATE_UP2_PTX, "GateUp2 exact PTX mismatch");
    assert_eq!(
        pd, EXPECTED_DOWN_SHARED2_PTX,
        "DownShared2 exact PTX mismatch"
    );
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
#[should_panic(expected = "n_ff must be positive multiple of 32")]
fn down_shared2_refuses_zero_n_ff() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(64, 0, 4, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn down_shared2_refuses_zero_n_embd() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(0, 32, 4, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn down_shared2_refuses_zero_experts() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(64, 32, 0, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn down_shared2_refuses_zero_top_k() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(64, 32, 4, 0);
}

#[test]
#[should_panic(expected = "top_k * n_ff overflow")]
fn gate_up2_refuses_slot_overflow() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(32, 1 << 31, 4, 2);
}

#[test]
#[should_panic(expected = "top_k * n_ff overflow")]
fn down_shared2_refuses_slot_overflow() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(32, 1 << 31, 4, 2);
}

#[test]
#[should_panic(expected = "top_k * n_ff overflow")]
fn down_shared2_refuses_first_slot_overflow() {
    // 134_217_728 * 32 == 2^32 (exact first overflow; both (top_k-1)*n_ff and top_k*(n_ff-1) fit in u32)
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(1, 32, 1, 134_217_728);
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

#[test]
#[should_panic(expected = "expert_bytes overflow")]
fn down_shared2_refuses_expert_bytes_operand_swap() {
    // 31 * (134_217_728 / 32 * 34) = 4_420_796_416 > u32::MAX; swapped (134_217_728, 31) gives 0 and accepts
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(31, 134_217_728, 1, 1);
}

#[test]
#[should_panic(expected = "row_bytes overflow")]
fn gate_up2_refuses_row_bytes_overflow() {
    let _ = Qwen4MoeIndirectGateUpSwiglu2Kernel::new(4_160_749_568, 32, 4, 2);
}

#[test]
#[should_panic(expected = "row_bytes overflow")]
fn down_shared2_refuses_row_bytes_overflow() {
    let _ = Qwen4MoeIndirectDownShared2Kernel::new(32, 4_160_749_568, 4, 1);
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

#[rustfmt::skip]
const EXPECTED_GATE_UP2_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_moe_indirect_gate_up_swiglu2_q8_0(
    .param .u64 x0_ptr,
    .param .u64 x1_ptr,
    .param .u64 gate_exps_ptr,
    .param .u64 up_exps_ptr,
    .param .u64 top_ids_ptr,
    .param .u64 out0_ptr,
    .param .u64 out1_ptr
) {
    .reg .f32  %f<103>;
    .reg .f16  %h<2>;
    .reg .pred  %p<7>;
    .reg .u32  %r<67>;
    .reg .u64  %rd<35>;
    .reg .u16  %rh<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %tid.x;
    shr.b32 %r3, %r2, 5;
    mov.u32 %r4, 31;
    and.b32 %r5, %r2, %r4;
    shl.b32 %r6, %r0, 2;
    add.u32 %r7, %r6, %r3;
    mov.u32 %r8, 513;
    setp.ge.u32 %p0, %r7, %r8;
    @%p0 bra exit;
    mov.u32 %r9, 8;
    setp.ge.u32 %p1, %r1, %r9;
    @%p1 bra exit;
    ld.param.u64 %rd0, [out0_ptr];
    ld.param.u64 %rd1, [out1_ptr];
    mul.lo.u32 %r10, %r1, 513;
    add.u32 %r11, %r10, %r7;
    mul.wide.u32 %rd2, %r11, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.param.u64 %rd5, [top_ids_ptr];
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.u32 %r12, [%rd7];
    mov.u32 %r13, 256;
    setp.ge.u32 %p2, %r12, %r13;
    @%p2 bra store_zero;
    ld.param.u64 %rd8, [x0_ptr];
    ld.param.u64 %rd9, [x1_ptr];
    ld.param.u64 %rd10, [gate_exps_ptr];
    ld.param.u64 %rd11, [up_exps_ptr];
    mul.wide.u32 %rd12, %r12, 1116288;
    mul.wide.u32 %rd13, %r7, 2176;
    add.u64 %rd14, %rd12, %rd13;
    add.u64 %rd15, %rd10, %rd14;
    add.u64 %rd16, %rd11, %rd14;
    mov.u32 %r14, 0;
    mov.u32 %r15, 64;
    shr.b32 %r16, %r5, 3;
    mov.u32 %r17, 7;
    and.b32 %r18, %r5, %r17;
    shl.b32 %r19, %r18, 2;
    add.u32 %r20, %r19, 2;
    cvt.u64.u32 %rd17, %r20;
    mov.u64 %rd18, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    add.u32 %r21, %r16, 0;
g_loop:
    setp.ge.u32 %p3, %r21, %r15;
    @%p3 bra g_done;
    mul.wide.u32 %rd19, %r21, 34;
    add.u64 %rd20, %rd15, %rd19;
    ld.global.b16 %h0, [%rd20];
    cvt.f32.f16 %f3, %h0;
    add.u64 %rd21, %rd20, %rd17;
    add.u64 %rd22, %rd21, %rd18;
    ld.global.u16 %rh0, [%rd21];
    ld.global.u16 %rh1, [%rd22];
    cvt.u32.u16 %r22, %rh0;
    cvt.u32.u16 %r23, %rh1;
    add.u32 %r24, %r22, 128;
    mov.u32 %r25, 255;
    and.b32 %r26, %r24, %r25;
    shr.b32 %r27, %r22, 8;
    add.u32 %r28, %r27, 128;
    mov.u32 %r29, 255;
    and.b32 %r30, %r28, %r29;
    add.u32 %r31, %r23, 128;
    mov.u32 %r32, 255;
    and.b32 %r33, %r31, %r32;
    shr.b32 %r34, %r23, 8;
    add.u32 %r35, %r34, 128;
    mov.u32 %r36, 255;
    and.b32 %r37, %r35, %r36;
    cvt.rn.f32.u32 %f4, %r26;
    cvt.rn.f32.u32 %f5, %r30;
    cvt.rn.f32.u32 %f6, %r33;
    cvt.rn.f32.u32 %f7, %r37;
    sub.f32 %f8, %f4, %f0;
    sub.f32 %f9, %f5, %f0;
    sub.f32 %f10, %f6, %f0;
    sub.f32 %f11, %f7, %f0;
    shl.b32 %r38, %r21, 5;
    add.u32 %r39, %r38, %r19;
    add.u32 %r40, %r14, %r39;
    mul.wide.u32 %rd23, %r40, 4;
    add.u64 %rd24, %rd8, %rd23;
    add.u64 %rd25, %rd9, %rd23;
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24];
    ld.global.v4.f32 {%f16, %f17, %f18, %f19}, [%rd25];
    mul.f32 %f20, %f8, %f12;
    fma.rn.f32 %f20, %f9, %f13, %f20;
    fma.rn.f32 %f20, %f10, %f14, %f20;
    fma.rn.f32 %f20, %f11, %f15, %f20;
    fma.rn.f32 %f1, %f20, %f3, %f1;
    mul.f32 %f21, %f8, %f16;
    fma.rn.f32 %f21, %f9, %f17, %f21;
    fma.rn.f32 %f21, %f10, %f18, %f21;
    fma.rn.f32 %f21, %f11, %f19, %f21;
    fma.rn.f32 %f2, %f21, %f3, %f2;
    add.u32 %r21, %r21, 4;
    bra g_loop;
g_done:
    shr.b32 %r41, %r5, 3;
    mov.u32 %r42, 7;
    and.b32 %r43, %r5, %r42;
    shl.b32 %r44, %r43, 2;
    add.u32 %r45, %r44, 2;
    cvt.u64.u32 %rd26, %r45;
    mov.u64 %rd27, 2;
    mov.f32 %f22, 0F43000000;
    mov.f32 %f23, 0F00000000;
    mov.f32 %f24, 0F00000000;
    add.u32 %r46, %r41, 0;
u_loop:
    setp.ge.u32 %p4, %r46, %r15;
    @%p4 bra u_done;
    mul.wide.u32 %rd28, %r46, 34;
    add.u64 %rd29, %rd16, %rd28;
    ld.global.b16 %h1, [%rd29];
    cvt.f32.f16 %f25, %h1;
    add.u64 %rd30, %rd29, %rd26;
    add.u64 %rd31, %rd30, %rd27;
    ld.global.u16 %rh2, [%rd30];
    ld.global.u16 %rh3, [%rd31];
    cvt.u32.u16 %r47, %rh2;
    cvt.u32.u16 %r48, %rh3;
    add.u32 %r49, %r47, 128;
    mov.u32 %r50, 255;
    and.b32 %r51, %r49, %r50;
    shr.b32 %r52, %r47, 8;
    add.u32 %r53, %r52, 128;
    mov.u32 %r54, 255;
    and.b32 %r55, %r53, %r54;
    add.u32 %r56, %r48, 128;
    mov.u32 %r57, 255;
    and.b32 %r58, %r56, %r57;
    shr.b32 %r59, %r48, 8;
    add.u32 %r60, %r59, 128;
    mov.u32 %r61, 255;
    and.b32 %r62, %r60, %r61;
    cvt.rn.f32.u32 %f26, %r51;
    cvt.rn.f32.u32 %f27, %r55;
    cvt.rn.f32.u32 %f28, %r58;
    cvt.rn.f32.u32 %f29, %r62;
    sub.f32 %f30, %f26, %f22;
    sub.f32 %f31, %f27, %f22;
    sub.f32 %f32, %f28, %f22;
    sub.f32 %f33, %f29, %f22;
    shl.b32 %r63, %r46, 5;
    add.u32 %r64, %r63, %r44;
    add.u32 %r65, %r14, %r64;
    mul.wide.u32 %rd32, %r65, 4;
    add.u64 %rd33, %rd8, %rd32;
    add.u64 %rd34, %rd9, %rd32;
    ld.global.v4.f32 {%f34, %f35, %f36, %f37}, [%rd33];
    ld.global.v4.f32 {%f38, %f39, %f40, %f41}, [%rd34];
    mul.f32 %f42, %f30, %f34;
    fma.rn.f32 %f42, %f31, %f35, %f42;
    fma.rn.f32 %f42, %f32, %f36, %f42;
    fma.rn.f32 %f42, %f33, %f37, %f42;
    fma.rn.f32 %f23, %f42, %f25, %f23;
    mul.f32 %f43, %f30, %f38;
    fma.rn.f32 %f43, %f31, %f39, %f43;
    fma.rn.f32 %f43, %f32, %f40, %f43;
    fma.rn.f32 %f43, %f33, %f41, %f43;
    fma.rn.f32 %f24, %f43, %f25, %f24;
    add.u32 %r46, %r46, 4;
    bra u_loop;
u_done:
    shfl.sync.down.b32 %f44, %f1, 16, 31, 4294967295;
    add.f32 %f45, %f1, %f44;
    shfl.sync.down.b32 %f46, %f45, 8, 31, 4294967295;
    add.f32 %f47, %f45, %f46;
    shfl.sync.down.b32 %f48, %f47, 4, 31, 4294967295;
    add.f32 %f49, %f47, %f48;
    shfl.sync.down.b32 %f50, %f49, 2, 31, 4294967295;
    add.f32 %f51, %f49, %f50;
    shfl.sync.down.b32 %f52, %f51, 1, 31, 4294967295;
    add.f32 %f53, %f51, %f52;
    shfl.sync.down.b32 %f54, %f2, 16, 31, 4294967295;
    add.f32 %f55, %f2, %f54;
    shfl.sync.down.b32 %f56, %f55, 8, 31, 4294967295;
    add.f32 %f57, %f55, %f56;
    shfl.sync.down.b32 %f58, %f57, 4, 31, 4294967295;
    add.f32 %f59, %f57, %f58;
    shfl.sync.down.b32 %f60, %f59, 2, 31, 4294967295;
    add.f32 %f61, %f59, %f60;
    shfl.sync.down.b32 %f62, %f61, 1, 31, 4294967295;
    add.f32 %f63, %f61, %f62;
    shfl.sync.down.b32 %f64, %f23, 16, 31, 4294967295;
    add.f32 %f65, %f23, %f64;
    shfl.sync.down.b32 %f66, %f65, 8, 31, 4294967295;
    add.f32 %f67, %f65, %f66;
    shfl.sync.down.b32 %f68, %f67, 4, 31, 4294967295;
    add.f32 %f69, %f67, %f68;
    shfl.sync.down.b32 %f70, %f69, 2, 31, 4294967295;
    add.f32 %f71, %f69, %f70;
    shfl.sync.down.b32 %f72, %f71, 1, 31, 4294967295;
    add.f32 %f73, %f71, %f72;
    shfl.sync.down.b32 %f74, %f24, 16, 31, 4294967295;
    add.f32 %f75, %f24, %f74;
    shfl.sync.down.b32 %f76, %f75, 8, 31, 4294967295;
    add.f32 %f77, %f75, %f76;
    shfl.sync.down.b32 %f78, %f77, 4, 31, 4294967295;
    add.f32 %f79, %f77, %f78;
    shfl.sync.down.b32 %f80, %f79, 2, 31, 4294967295;
    add.f32 %f81, %f79, %f80;
    shfl.sync.down.b32 %f82, %f81, 1, 31, 4294967295;
    add.f32 %f83, %f81, %f82;
    setp.ne.u32 %p5, %r5, %r14;
    @%p5 bra exit;
    neg.f32 %f84, %f53;
    mov.f32 %f85, 0F3FB8AA3B;
    mul.f32 %f86, %f84, %f85;
    ex2.approx.f32 %f87, %f86;
    mov.f32 %f88, 0F3F800000;
    add.f32 %f89, %f88, %f87;
    div.rn.f32 %f90, %f88, %f89;
    mul.f32 %f91, %f53, %f90;
    mul.f32 %f92, %f91, %f73;
    neg.f32 %f93, %f63;
    mov.f32 %f94, 0F3FB8AA3B;
    mul.f32 %f95, %f93, %f94;
    ex2.approx.f32 %f96, %f95;
    mov.f32 %f97, 0F3F800000;
    add.f32 %f98, %f97, %f96;
    div.rn.f32 %f99, %f97, %f98;
    mul.f32 %f100, %f63, %f99;
    mul.f32 %f101, %f100, %f83;
    st.global.f32 [%rd3], %f92;
    st.global.f32 [%rd4], %f101;
    bra exit;
store_zero:
    mov.u32 %r66, 0;
    setp.ne.u32 %p6, %r5, %r66;
    @%p6 bra exit;
    mov.f32 %f102, 0F00000000;
    st.global.f32 [%rd3], %f102;
    st.global.f32 [%rd4], %f102;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_DOWN_SHARED2_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_moe_indirect_down_shared2_q8_0(
    .param .u64 hid0_ptr,
    .param .u64 hid1_ptr,
    .param .u64 down_exps_ptr,
    .param .u64 top_ids_ptr,
    .param .u64 top_weights_ptr,
    .param .u64 shexp_hid0_ptr,
    .param .u64 shexp_hid1_ptr,
    .param .u64 down_shexp_ptr,
    .param .u64 shexp_gate_ptr,
    .param .u64 out0_ptr,
    .param .u64 out1_ptr
) {
    .reg .f32  %f<68>;
    .reg .f16  %h<2>;
    .reg .pred  %p<6>;
    .reg .u32  %r<65>;
    .reg .u64  %rd<40>;
    .reg .u16  %rh<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    shr.b32 %r2, %r1, 5;
    mov.u32 %r3, 31;
    and.b32 %r4, %r1, %r3;
    shl.b32 %r5, %r0, 2;
    add.u32 %r6, %r5, %r2;
    mov.u32 %r7, 2049;
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra exit;
    ld.param.u64 %rd0, [hid0_ptr];
    ld.param.u64 %rd1, [hid1_ptr];
    ld.param.u64 %rd2, [down_exps_ptr];
    ld.param.u64 %rd3, [top_ids_ptr];
    ld.param.u64 %rd4, [top_weights_ptr];
    mul.wide.u32 %rd5, %r6, 544;
    mov.f32 %f0, 0F00000000;
    mov.f32 %f1, 0F00000000;
    mov.u32 %r8, 0;
    mov.u32 %r9, 8;
    mov.u32 %r10, 256;
    mov.u32 %r11, 16;
slot_loop:
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra shexp_start;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd7, %rd3, %rd6;
    add.u64 %rd8, %rd4, %rd6;
    ld.global.u32 %r12, [%rd7];
    setp.ge.u32 %p2, %r12, %r10;
    @%p2 bra slot_next;
    ld.global.f32 %f2, [%rd8];
    mul.wide.u32 %rd9, %r12, 1114656;
    add.u64 %rd10, %rd9, %rd5;
    add.u64 %rd11, %rd2, %rd10;
    mul.lo.u32 %r13, %r8, 512;
    shr.b32 %r14, %r4, 3;
    mov.u32 %r15, 7;
    and.b32 %r16, %r4, %r15;
    shl.b32 %r17, %r16, 2;
    add.u32 %r18, %r17, 2;
    cvt.u64.u32 %rd12, %r18;
    mov.u64 %rd13, 2;
    mov.f32 %f3, 0F43000000;
    mov.f32 %f4, 0F00000000;
    mov.f32 %f5, 0F00000000;
    add.u32 %r19, %r14, 0;
d_loop:
    setp.ge.u32 %p3, %r19, %r11;
    @%p3 bra d_done;
    mul.wide.u32 %rd14, %r19, 34;
    add.u64 %rd15, %rd11, %rd14;
    ld.global.b16 %h0, [%rd15];
    cvt.f32.f16 %f6, %h0;
    add.u64 %rd16, %rd15, %rd12;
    add.u64 %rd17, %rd16, %rd13;
    ld.global.u16 %rh0, [%rd16];
    ld.global.u16 %rh1, [%rd17];
    cvt.u32.u16 %r20, %rh0;
    cvt.u32.u16 %r21, %rh1;
    add.u32 %r22, %r20, 128;
    mov.u32 %r23, 255;
    and.b32 %r24, %r22, %r23;
    shr.b32 %r25, %r20, 8;
    add.u32 %r26, %r25, 128;
    mov.u32 %r27, 255;
    and.b32 %r28, %r26, %r27;
    add.u32 %r29, %r21, 128;
    mov.u32 %r30, 255;
    and.b32 %r31, %r29, %r30;
    shr.b32 %r32, %r21, 8;
    add.u32 %r33, %r32, 128;
    mov.u32 %r34, 255;
    and.b32 %r35, %r33, %r34;
    cvt.rn.f32.u32 %f7, %r24;
    cvt.rn.f32.u32 %f8, %r28;
    cvt.rn.f32.u32 %f9, %r31;
    cvt.rn.f32.u32 %f10, %r35;
    sub.f32 %f11, %f7, %f3;
    sub.f32 %f12, %f8, %f3;
    sub.f32 %f13, %f9, %f3;
    sub.f32 %f14, %f10, %f3;
    shl.b32 %r36, %r19, 5;
    add.u32 %r37, %r36, %r17;
    add.u32 %r38, %r13, %r37;
    mul.wide.u32 %rd18, %r38, 4;
    add.u64 %rd19, %rd0, %rd18;
    add.u64 %rd20, %rd1, %rd18;
    ld.global.v4.f32 {%f15, %f16, %f17, %f18}, [%rd19];
    ld.global.v4.f32 {%f19, %f20, %f21, %f22}, [%rd20];
    mul.f32 %f23, %f11, %f15;
    fma.rn.f32 %f23, %f12, %f16, %f23;
    fma.rn.f32 %f23, %f13, %f17, %f23;
    fma.rn.f32 %f23, %f14, %f18, %f23;
    fma.rn.f32 %f4, %f23, %f6, %f4;
    mul.f32 %f24, %f11, %f19;
    fma.rn.f32 %f24, %f12, %f20, %f24;
    fma.rn.f32 %f24, %f13, %f21, %f24;
    fma.rn.f32 %f24, %f14, %f22, %f24;
    fma.rn.f32 %f5, %f24, %f6, %f5;
    add.u32 %r19, %r19, 4;
    bra d_loop;
d_done:
    fma.rn.f32 %f0, %f4, %f2, %f0;
    fma.rn.f32 %f1, %f5, %f2, %f1;
slot_next:
    add.u32 %r8, %r8, 1;
    bra slot_loop;
shexp_start:
    ld.param.u64 %rd21, [shexp_hid0_ptr];
    ld.param.u64 %rd22, [shexp_hid1_ptr];
    ld.param.u64 %rd23, [down_shexp_ptr];
    ld.param.u64 %rd24, [shexp_gate_ptr];
    ld.global.f32 %f25, [%rd24];
    add.u64 %rd25, %rd23, %rd5;
    mov.u32 %r39, 0;
    shr.b32 %r40, %r4, 3;
    mov.u32 %r41, 7;
    and.b32 %r42, %r4, %r41;
    shl.b32 %r43, %r42, 2;
    add.u32 %r44, %r43, 2;
    cvt.u64.u32 %rd26, %r44;
    mov.u64 %rd27, 2;
    mov.f32 %f26, 0F43000000;
    mov.f32 %f27, 0F00000000;
    mov.f32 %f28, 0F00000000;
    add.u32 %r45, %r40, 0;
sh_loop:
    setp.ge.u32 %p4, %r45, %r11;
    @%p4 bra sh_done;
    mul.wide.u32 %rd28, %r45, 34;
    add.u64 %rd29, %rd25, %rd28;
    ld.global.b16 %h1, [%rd29];
    cvt.f32.f16 %f29, %h1;
    add.u64 %rd30, %rd29, %rd26;
    add.u64 %rd31, %rd30, %rd27;
    ld.global.u16 %rh2, [%rd30];
    ld.global.u16 %rh3, [%rd31];
    cvt.u32.u16 %r46, %rh2;
    cvt.u32.u16 %r47, %rh3;
    add.u32 %r48, %r46, 128;
    mov.u32 %r49, 255;
    and.b32 %r50, %r48, %r49;
    shr.b32 %r51, %r46, 8;
    add.u32 %r52, %r51, 128;
    mov.u32 %r53, 255;
    and.b32 %r54, %r52, %r53;
    add.u32 %r55, %r47, 128;
    mov.u32 %r56, 255;
    and.b32 %r57, %r55, %r56;
    shr.b32 %r58, %r47, 8;
    add.u32 %r59, %r58, 128;
    mov.u32 %r60, 255;
    and.b32 %r61, %r59, %r60;
    cvt.rn.f32.u32 %f30, %r50;
    cvt.rn.f32.u32 %f31, %r54;
    cvt.rn.f32.u32 %f32, %r57;
    cvt.rn.f32.u32 %f33, %r61;
    sub.f32 %f34, %f30, %f26;
    sub.f32 %f35, %f31, %f26;
    sub.f32 %f36, %f32, %f26;
    sub.f32 %f37, %f33, %f26;
    shl.b32 %r62, %r45, 5;
    add.u32 %r63, %r62, %r43;
    add.u32 %r64, %r39, %r63;
    mul.wide.u32 %rd32, %r64, 4;
    add.u64 %rd33, %rd21, %rd32;
    add.u64 %rd34, %rd22, %rd32;
    ld.global.v4.f32 {%f38, %f39, %f40, %f41}, [%rd33];
    ld.global.v4.f32 {%f42, %f43, %f44, %f45}, [%rd34];
    mul.f32 %f46, %f34, %f38;
    fma.rn.f32 %f46, %f35, %f39, %f46;
    fma.rn.f32 %f46, %f36, %f40, %f46;
    fma.rn.f32 %f46, %f37, %f41, %f46;
    fma.rn.f32 %f27, %f46, %f29, %f27;
    mul.f32 %f47, %f34, %f42;
    fma.rn.f32 %f47, %f35, %f43, %f47;
    fma.rn.f32 %f47, %f36, %f44, %f47;
    fma.rn.f32 %f47, %f37, %f45, %f47;
    fma.rn.f32 %f28, %f47, %f29, %f28;
    add.u32 %r45, %r45, 4;
    bra sh_loop;
sh_done:
    fma.rn.f32 %f0, %f27, %f25, %f0;
    fma.rn.f32 %f1, %f28, %f25, %f1;
    shfl.sync.down.b32 %f48, %f0, 16, 31, 4294967295;
    add.f32 %f49, %f0, %f48;
    shfl.sync.down.b32 %f50, %f49, 8, 31, 4294967295;
    add.f32 %f51, %f49, %f50;
    shfl.sync.down.b32 %f52, %f51, 4, 31, 4294967295;
    add.f32 %f53, %f51, %f52;
    shfl.sync.down.b32 %f54, %f53, 2, 31, 4294967295;
    add.f32 %f55, %f53, %f54;
    shfl.sync.down.b32 %f56, %f55, 1, 31, 4294967295;
    add.f32 %f57, %f55, %f56;
    shfl.sync.down.b32 %f58, %f1, 16, 31, 4294967295;
    add.f32 %f59, %f1, %f58;
    shfl.sync.down.b32 %f60, %f59, 8, 31, 4294967295;
    add.f32 %f61, %f59, %f60;
    shfl.sync.down.b32 %f62, %f61, 4, 31, 4294967295;
    add.f32 %f63, %f61, %f62;
    shfl.sync.down.b32 %f64, %f63, 2, 31, 4294967295;
    add.f32 %f65, %f63, %f64;
    shfl.sync.down.b32 %f66, %f65, 1, 31, 4294967295;
    add.f32 %f67, %f65, %f66;
    setp.ne.u32 %p5, %r4, %r39;
    @%p5 bra exit;
    ld.param.u64 %rd35, [out0_ptr];
    ld.param.u64 %rd36, [out1_ptr];
    mul.wide.u32 %rd37, %r6, 4;
    add.u64 %rd38, %rd35, %rd37;
    add.u64 %rd39, %rd36, %rd37;
    st.global.f32 [%rd38], %f57;
    st.global.f32 [%rd39], %f67;
exit:
    ret;
}

"##;
