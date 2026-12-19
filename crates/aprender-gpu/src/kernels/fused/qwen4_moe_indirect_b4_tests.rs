use super::*;
use crate::kernels::{
    Qwen4MoeIndirectDownShared4Kernel as ReExportDown4,
    Qwen4MoeIndirectGateUpSwiglu4Kernel as ReExportGateUp4,
};

#[test]
fn qwen4_moe_indirect_b4_ptx_and_grid_contract() {
    let kgu = ReExportGateUp4::new(256, 64, 8, 2);
    assert_eq!(kgu.name(), "qwen4_moe_indirect_gate_up_swiglu4_q8_0");
    assert_eq!(kgu.grid(), (16, 2, 1));
    assert_eq!(kgu.block(), (128, 1, 1));
    assert_eq!(
        kgu.emit_ptx(),
        EXPECTED_MOEGU4_PTX.trim_start_matches('\n'),
        "GateUp4 exact PTX mismatch"
    );

    let kdn = ReExportDown4::new(256, 64, 8, 2);
    assert_eq!(kdn.name(), "qwen4_moe_indirect_down_shared4_q8_0");
    assert_eq!(kdn.grid(), (64, 1, 1));
    assert_eq!(kdn.block(), (128, 1, 1));
    assert_eq!(
        kdn.emit_ptx(),
        EXPECTED_MOEDN4_PTX.trim_start_matches('\n'),
        "DownShared4 exact PTX mismatch"
    );
}

#[test]
fn qwen4_moe_indirect_b4_exact_boundaries() {
    let kgu_tk = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(32, 5, 4, 65535);
    assert_eq!(kgu_tk.grid(), (2, 65535, 1));
    assert_eq!(kgu_tk.block(), (128, 1, 1));
    assert_eq!(
        Qwen4MoeIndirectGateUpSwiglu4Kernel::new(32, 262_145, 4, 1).grid(),
        (65537, 1, 1)
    );
    assert_eq!(
        Qwen4MoeIndirectDownShared4Kernel::new(5, 32, 4, 1).grid(),
        (2, 1, 1)
    );
    assert_eq!(
        Qwen4MoeIndirectDownShared4Kernel::new(262_145, 32, 4, 1).grid(),
        (65537, 1, 1)
    );
    assert_eq!(
        Qwen4MoeIndirectDownShared4Kernel::new(126_322_567, 32, 4, 1).grid(),
        (31_580_642, 1, 1)
    );
}

#[test]
#[should_panic(expected = "n_embd must be positive multiple of 32")]
fn gu4_rejects_zero_n_embd() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(0, 32, 4, 2);
}

#[test]
#[should_panic(expected = "n_embd must be positive multiple of 32")]
fn gu4_rejects_unaligned_n_embd() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(31, 32, 4, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gu4_rejects_zero_n_ff() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(32, 0, 4, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gu4_rejects_zero_experts() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(32, 32, 0, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gu4_rejects_zero_top_k() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(32, 32, 4, 0);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn gu4_rejects_top_k_over_65535() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(32, 32, 4, 65536);
}

#[test]
#[should_panic(expected = "top_k * n_ff overflow")]
fn gu4_rejects_top_k_mul_overflow() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(32, 100_000, 4, 50_000);
}

#[test]
#[should_panic(expected = "qwen4 moe b4 row_bytes overflow")]
fn gu4_rejects_row_bytes_overflow() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(4_042_322_176, 1, 4, 1);
}

#[test]
#[should_panic(expected = "qwen4 moe b4 expert_bytes overflow")]
fn gu4_rejects_expert_bytes_overflow() {
    let _ = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(65536, 65536, 4, 1);
}

#[test]
#[should_panic(expected = "n_ff must be positive multiple of 32")]
fn dn4_rejects_zero_n_ff() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(32, 0, 4, 2);
}

#[test]
#[should_panic(expected = "n_ff must be positive multiple of 32")]
fn dn4_rejects_unaligned_n_ff() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(32, 33, 4, 1);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn dn4_rejects_zero_experts() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(32, 32, 0, 2);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn dn4_rejects_zero_top_k() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(32, 32, 4, 0);
}

#[test]
#[should_panic(expected = "qwen4 moe b4 row_bytes overflow")]
fn dn4_rejects_row_bytes_overflow() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(1, 4_042_322_176, 4, 1);
}

#[test]
#[should_panic(expected = "invalid MoE dims")]
fn dn4_rejects_zero_n_embd() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(0, 32, 4, 2);
}

#[test]
#[should_panic(expected = "top_k * n_ff overflow")]
fn dn4_rejects_top_k_mul_overflow() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(32, 100_000, 4, 50_000);
}

#[test]
#[should_panic(expected = "qwen4 moe b4 expert_bytes overflow")]
fn dn4_rejects_expert_bytes_overflow() {
    let _ = Qwen4MoeIndirectDownShared4Kernel::new(65536, 65536, 4, 1);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_moe_indirect_b4_gpu_parity_vs_b2() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use crate::kernels::{Qwen4MoeIndirectDownShared2Kernel, Qwen4MoeIndirectGateUpSwiglu2Kernel};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let (h, nf, nx, tk) = (64u32, 32u32, 4u32, 2u32);
    let gu_rb = (h as usize / 32) * 34;
    let dn_rb = (nf as usize / 32) * 34;
    let w_gu = vec![0x3Cu8; nx as usize * nf as usize * gu_rb];
    let w_dn = vec![0x3Cu8; nx as usize * h as usize * dn_rb];
    let w_sh = vec![0x3Cu8; h as usize * dn_rb];
    let d_ge = GpuBuffer::from_host(&ctx, &w_gu).expect("ge");
    let d_ue = GpuBuffer::from_host(&ctx, &w_gu).expect("ue");
    let d_de = GpuBuffer::from_host(&ctx, &w_dn).expect("de");
    let d_sd = GpuBuffer::from_host(&ctx, &w_sh).expect("sd");
    let d_ids = GpuBuffer::from_host(&ctx, &[1u32, 3]).expect("ids");
    let d_wts = GpuBuffer::from_host(&ctx, &[0.6f32, 0.4]).expect("wts");
    let d_sg = GpuBuffer::from_host(&ctx, &[0.5f32]).expect("sg");
    let dxs: [GpuBuffer<f32>; 4] = std::array::from_fn(|s| {
        GpuBuffer::from_host(&ctx, &vec![0.1f32 * (s as f32 + 1.0); h as usize]).expect("x")
    });
    let dms: [GpuBuffer<f32>; 4] = std::array::from_fn(|_| {
        GpuBuffer::from_host(&ctx, &vec![0.0f32; (tk * nf) as usize]).expect("m")
    });
    let dshs: [GpuBuffer<f32>; 4] = std::array::from_fn(|s| {
        GpuBuffer::from_host(&ctx, &vec![0.05f32 * (s as f32 + 1.0); nf as usize]).expect("sh")
    });
    let dos2: [GpuBuffer<f32>; 2] =
        std::array::from_fn(|_| GpuBuffer::from_host(&ctx, &vec![0.0f32; h as usize]).expect("o2"));
    let dos4: [GpuBuffer<f32>; 4] =
        std::array::from_fn(|_| GpuBuffer::from_host(&ctx, &vec![0.0f32; h as usize]).expect("o4"));

    let (kgu2, kdn2) = (
        Qwen4MoeIndirectGateUpSwiglu2Kernel::new(h, nf, nx, tk),
        Qwen4MoeIndirectDownShared2Kernel::new(h, nf, nx, tk),
    );
    let (mut mgu2, mut mdn2) = (
        CudaModule::from_ptx(&ctx, &kgu2.emit_ptx()).expect("mgu2"),
        CudaModule::from_ptx(&ctx, &kdn2.emit_ptx()).expect("mdn2"),
    );
    let (kgu4, kdn4) = (
        Qwen4MoeIndirectGateUpSwiglu4Kernel::new(h, nf, nx, tk),
        Qwen4MoeIndirectDownShared4Kernel::new(h, nf, nx, tk),
    );
    let (mut mgu4, mut mdn4) = (
        CudaModule::from_ptx(&ctx, &kgu4.emit_ptx()).expect("mgu4"),
        CudaModule::from_ptx(&ctx, &kdn4.emit_ptx()).expect("mdn4"),
    );

    let (mut px0, mut px1, mut px2, mut px3) = (
        dxs[0].as_ptr(),
        dxs[1].as_ptr(),
        dxs[2].as_ptr(),
        dxs[3].as_ptr(),
    );
    let (mut pge, mut pue, mut pde, mut psd, mut pids, mut pwts, mut psg) = (
        d_ge.as_ptr(),
        d_ue.as_ptr(),
        d_de.as_ptr(),
        d_sd.as_ptr(),
        d_ids.as_ptr(),
        d_wts.as_ptr(),
        d_sg.as_ptr(),
    );
    let (mut pm0, mut pm1, mut pm2, mut pm3) = (
        dms[0].as_ptr(),
        dms[1].as_ptr(),
        dms[2].as_ptr(),
        dms[3].as_ptr(),
    );
    let (mut psh0, mut psh1, mut psh2, mut psh3) = (
        dshs[0].as_ptr(),
        dshs[1].as_ptr(),
        dshs[2].as_ptr(),
        dshs[3].as_ptr(),
    );
    let (mut po20, mut po21) = (dos2[0].as_ptr(), dos2[1].as_ptr());
    let (mut po40, mut po41, mut po42, mut po43) = (
        dos4[0].as_ptr(),
        dos4[1].as_ptr(),
        dos4[2].as_ptr(),
        dos4[3].as_ptr(),
    );
    let mut agu2: [*mut c_void; 7] = [
        (&raw mut px0).cast(),
        (&raw mut px1).cast(),
        (&raw mut pge).cast(),
        (&raw mut pue).cast(),
        (&raw mut pids).cast(),
        (&raw mut pm0).cast(),
        (&raw mut pm1).cast(),
    ];
    let mut adn2: [*mut c_void; 11] = [
        (&raw mut pm0).cast(),
        (&raw mut pm1).cast(),
        (&raw mut pde).cast(),
        (&raw mut pids).cast(),
        (&raw mut pwts).cast(),
        (&raw mut psh0).cast(),
        (&raw mut psh1).cast(),
        (&raw mut psd).cast(),
        (&raw mut psg).cast(),
        (&raw mut po20).cast(),
        (&raw mut po21).cast(),
    ];
    let mut agu4: [*mut c_void; 11] = [
        (&raw mut px0).cast(),
        (&raw mut px1).cast(),
        (&raw mut px2).cast(),
        (&raw mut px3).cast(),
        (&raw mut pge).cast(),
        (&raw mut pue).cast(),
        (&raw mut pids).cast(),
        (&raw mut pm0).cast(),
        (&raw mut pm1).cast(),
        (&raw mut pm2).cast(),
        (&raw mut pm3).cast(),
    ];
    let mut adn4: [*mut c_void; 17] = [
        (&raw mut pm0).cast(),
        (&raw mut pm1).cast(),
        (&raw mut pm2).cast(),
        (&raw mut pm3).cast(),
        (&raw mut pde).cast(),
        (&raw mut pids).cast(),
        (&raw mut pwts).cast(),
        (&raw mut psh0).cast(),
        (&raw mut psh1).cast(),
        (&raw mut psh2).cast(),
        (&raw mut psh3).cast(),
        (&raw mut psd).cast(),
        (&raw mut psg).cast(),
        (&raw mut po40).cast(),
        (&raw mut po41).cast(),
        (&raw mut po42).cast(),
        (&raw mut po43).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut mgu2,
                kgu2.name(),
                &LaunchConfig {
                    grid: kgu2.grid(),
                    block: kgu2.block(),
                    shared_mem: 0,
                },
                &mut agu2,
            )
            .expect("gu2");
        stream
            .launch_kernel(
                &mut mdn2,
                kdn2.name(),
                &LaunchConfig {
                    grid: kdn2.grid(),
                    block: kdn2.block(),
                    shared_mem: 0,
                },
                &mut adn2,
            )
            .expect("dn2");
        stream
            .launch_kernel(
                &mut mgu4,
                kgu4.name(),
                &LaunchConfig {
                    grid: kgu4.grid(),
                    block: kgu4.block(),
                    shared_mem: 0,
                },
                &mut agu4,
            )
            .expect("gu4");
        stream
            .launch_kernel(
                &mut mdn4,
                kdn4.name(),
                &LaunchConfig {
                    grid: kdn4.grid(),
                    block: kdn4.block(),
                    shared_mem: 0,
                },
                &mut adn4,
            )
            .expect("dn4");
    }
    stream.synchronize().expect("sync");
    for s in 0..2 {
        let (mut h2, mut h4) = (vec![0.0f32; h as usize], vec![0.0f32; h as usize]);
        dos2[s].copy_to_host(&mut h2).expect("d2h2");
        dos4[s].copy_to_host(&mut h4).expect("d2h4");
        let max_d = h2
            .iter()
            .zip(&h4)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "slot {s} drift {max_d}");
    }
}
const EXPECTED_MOEGU4_PTX: &str = r#"
// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_moe_indirect_gate_up_swiglu4_q8_0(
    .param .u64 x0_ptr,
    .param .u64 x1_ptr,
    .param .u64 x2_ptr,
    .param .u64 x3_ptr,
    .param .u64 gate_exps_ptr,
    .param .u64 up_exps_ptr,
    .param .u64 top_ids_ptr,
    .param .u64 out0_ptr,
    .param .u64 out1_ptr,
    .param .u64 out2_ptr,
    .param .u64 out3_ptr
) {
    .reg .f32  %f<184>;
    .reg .f16  %h<2>;
    .reg .pred  %p<5>;
    .reg .u32  %r<65>;
    .reg .u64  %rd<45>;
    .reg .u16  %rh<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %tid.x;
    shr.b32 %r3, %r2, 5;
    mov.u32 %r4, 31;
    and.b32 %r5, %r2, %r4;
    shl.b32 %r6, %r0, 2;
    add.u32 %r7, %r6, %r3;
    mov.u32 %r8, 64;
    setp.ge.u32 %p0, %r7, %r8;
    @%p0 bra exit;
    ld.param.u64 %rd0, [top_ids_ptr];
    mul.wide.u32 %rd1, %r1, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.u32 %r9, [%rd2];
    mov.u32 %r10, 8;
    setp.ge.u32 %p1, %r9, %r10;
    @%p1 bra exit;
    ld.param.u64 %rd3, [x0_ptr];
    ld.param.u64 %rd4, [x1_ptr];
    ld.param.u64 %rd5, [x2_ptr];
    ld.param.u64 %rd6, [x3_ptr];
    ld.param.u64 %rd7, [gate_exps_ptr];
    ld.param.u64 %rd8, [up_exps_ptr];
    mul.wide.u32 %rd9, %r9, 17408;
    mul.wide.u32 %rd10, %r7, 272;
    add.u64 %rd11, %rd9, %rd10;
    add.u64 %rd12, %rd7, %rd11;
    add.u64 %rd13, %rd8, %rd11;
    mov.u32 %r11, 0;
    mov.u32 %r12, 8;
    shr.b32 %r13, %r5, 3;
    mov.u32 %r14, 7;
    and.b32 %r15, %r5, %r14;
    shl.b32 %r16, %r15, 2;
    add.u32 %r17, %r16, 2;
    cvt.u64.u32 %rd14, %r17;
    mov.u64 %rd15, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    mov.f32 %f3, 0F00000000;
    mov.f32 %f4, 0F00000000;
    add.u32 %r18, %r13, 0;
g_loop:
    setp.ge.u32 %p2, %r18, %r12;
    @%p2 bra g_done;
    mul.wide.u32 %rd16, %r18, 34;
    add.u64 %rd17, %rd12, %rd16;
    ld.global.b16 %h0, [%rd17];
    cvt.f32.f16 %f5, %h0;
    add.u64 %rd18, %rd17, %rd14;
    add.u64 %rd19, %rd18, %rd15;
    ld.global.u16 %rh0, [%rd18];
    ld.global.u16 %rh1, [%rd19];
    cvt.u32.u16 %r19, %rh0;
    cvt.u32.u16 %r20, %rh1;
    add.u32 %r21, %r19, 128;
    mov.u32 %r22, 255;
    and.b32 %r23, %r21, %r22;
    shr.b32 %r24, %r19, 8;
    add.u32 %r25, %r24, 128;
    mov.u32 %r26, 255;
    and.b32 %r27, %r25, %r26;
    add.u32 %r28, %r20, 128;
    mov.u32 %r29, 255;
    and.b32 %r30, %r28, %r29;
    shr.b32 %r31, %r20, 8;
    add.u32 %r32, %r31, 128;
    mov.u32 %r33, 255;
    and.b32 %r34, %r32, %r33;
    cvt.rn.f32.u32 %f6, %r23;
    cvt.rn.f32.u32 %f7, %r27;
    cvt.rn.f32.u32 %f8, %r30;
    cvt.rn.f32.u32 %f9, %r34;
    sub.f32 %f10, %f6, %f0;
    sub.f32 %f11, %f7, %f0;
    sub.f32 %f12, %f8, %f0;
    sub.f32 %f13, %f9, %f0;
    shl.b32 %r35, %r18, 5;
    add.u32 %r36, %r35, %r16;
    add.u32 %r37, %r11, %r36;
    mul.wide.u32 %rd20, %r37, 4;
    add.u64 %rd21, %rd3, %rd20;
    ld.global.v4.f32 {%f14, %f15, %f16, %f17}, [%rd21];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f1, %f18, %f5, %f1;
    add.u64 %rd22, %rd4, %rd20;
    ld.global.v4.f32 {%f19, %f20, %f21, %f22}, [%rd22];
    mul.f32 %f23, %f10, %f19;
    fma.rn.f32 %f23, %f11, %f20, %f23;
    fma.rn.f32 %f23, %f12, %f21, %f23;
    fma.rn.f32 %f23, %f13, %f22, %f23;
    fma.rn.f32 %f2, %f23, %f5, %f2;
    add.u64 %rd23, %rd5, %rd20;
    ld.global.v4.f32 {%f24, %f25, %f26, %f27}, [%rd23];
    mul.f32 %f28, %f10, %f24;
    fma.rn.f32 %f28, %f11, %f25, %f28;
    fma.rn.f32 %f28, %f12, %f26, %f28;
    fma.rn.f32 %f28, %f13, %f27, %f28;
    fma.rn.f32 %f3, %f28, %f5, %f3;
    add.u64 %rd24, %rd6, %rd20;
    ld.global.v4.f32 {%f29, %f30, %f31, %f32}, [%rd24];
    mul.f32 %f33, %f10, %f29;
    fma.rn.f32 %f33, %f11, %f30, %f33;
    fma.rn.f32 %f33, %f12, %f31, %f33;
    fma.rn.f32 %f33, %f13, %f32, %f33;
    fma.rn.f32 %f4, %f33, %f5, %f4;
    add.u32 %r18, %r18, 4;
    bra g_loop;
g_done:
    shr.b32 %r38, %r5, 3;
    mov.u32 %r39, 7;
    and.b32 %r40, %r5, %r39;
    shl.b32 %r41, %r40, 2;
    add.u32 %r42, %r41, 2;
    cvt.u64.u32 %rd25, %r42;
    mov.u64 %rd26, 2;
    mov.f32 %f34, 0F43000000;
    mov.f32 %f35, 0F00000000;
    mov.f32 %f36, 0F00000000;
    mov.f32 %f37, 0F00000000;
    mov.f32 %f38, 0F00000000;
    add.u32 %r43, %r38, 0;
u_loop:
    setp.ge.u32 %p3, %r43, %r12;
    @%p3 bra u_done;
    mul.wide.u32 %rd27, %r43, 34;
    add.u64 %rd28, %rd13, %rd27;
    ld.global.b16 %h1, [%rd28];
    cvt.f32.f16 %f39, %h1;
    add.u64 %rd29, %rd28, %rd25;
    add.u64 %rd30, %rd29, %rd26;
    ld.global.u16 %rh2, [%rd29];
    ld.global.u16 %rh3, [%rd30];
    cvt.u32.u16 %r44, %rh2;
    cvt.u32.u16 %r45, %rh3;
    add.u32 %r46, %r44, 128;
    mov.u32 %r47, 255;
    and.b32 %r48, %r46, %r47;
    shr.b32 %r49, %r44, 8;
    add.u32 %r50, %r49, 128;
    mov.u32 %r51, 255;
    and.b32 %r52, %r50, %r51;
    add.u32 %r53, %r45, 128;
    mov.u32 %r54, 255;
    and.b32 %r55, %r53, %r54;
    shr.b32 %r56, %r45, 8;
    add.u32 %r57, %r56, 128;
    mov.u32 %r58, 255;
    and.b32 %r59, %r57, %r58;
    cvt.rn.f32.u32 %f40, %r48;
    cvt.rn.f32.u32 %f41, %r52;
    cvt.rn.f32.u32 %f42, %r55;
    cvt.rn.f32.u32 %f43, %r59;
    sub.f32 %f44, %f40, %f34;
    sub.f32 %f45, %f41, %f34;
    sub.f32 %f46, %f42, %f34;
    sub.f32 %f47, %f43, %f34;
    shl.b32 %r60, %r43, 5;
    add.u32 %r61, %r60, %r41;
    add.u32 %r62, %r11, %r61;
    mul.wide.u32 %rd31, %r62, 4;
    add.u64 %rd32, %rd3, %rd31;
    ld.global.v4.f32 {%f48, %f49, %f50, %f51}, [%rd32];
    mul.f32 %f52, %f44, %f48;
    fma.rn.f32 %f52, %f45, %f49, %f52;
    fma.rn.f32 %f52, %f46, %f50, %f52;
    fma.rn.f32 %f52, %f47, %f51, %f52;
    fma.rn.f32 %f35, %f52, %f39, %f35;
    add.u64 %rd33, %rd4, %rd31;
    ld.global.v4.f32 {%f53, %f54, %f55, %f56}, [%rd33];
    mul.f32 %f57, %f44, %f53;
    fma.rn.f32 %f57, %f45, %f54, %f57;
    fma.rn.f32 %f57, %f46, %f55, %f57;
    fma.rn.f32 %f57, %f47, %f56, %f57;
    fma.rn.f32 %f36, %f57, %f39, %f36;
    add.u64 %rd34, %rd5, %rd31;
    ld.global.v4.f32 {%f58, %f59, %f60, %f61}, [%rd34];
    mul.f32 %f62, %f44, %f58;
    fma.rn.f32 %f62, %f45, %f59, %f62;
    fma.rn.f32 %f62, %f46, %f60, %f62;
    fma.rn.f32 %f62, %f47, %f61, %f62;
    fma.rn.f32 %f37, %f62, %f39, %f37;
    add.u64 %rd35, %rd6, %rd31;
    ld.global.v4.f32 {%f63, %f64, %f65, %f66}, [%rd35];
    mul.f32 %f67, %f44, %f63;
    fma.rn.f32 %f67, %f45, %f64, %f67;
    fma.rn.f32 %f67, %f46, %f65, %f67;
    fma.rn.f32 %f67, %f47, %f66, %f67;
    fma.rn.f32 %f38, %f67, %f39, %f38;
    add.u32 %r43, %r43, 4;
    bra u_loop;
u_done:
    shfl.sync.down.b32 %f68, %f1, 16, 31, 4294967295;
    add.f32 %f69, %f1, %f68;
    shfl.sync.down.b32 %f70, %f69, 8, 31, 4294967295;
    add.f32 %f71, %f69, %f70;
    shfl.sync.down.b32 %f72, %f71, 4, 31, 4294967295;
    add.f32 %f73, %f71, %f72;
    shfl.sync.down.b32 %f74, %f73, 2, 31, 4294967295;
    add.f32 %f75, %f73, %f74;
    shfl.sync.down.b32 %f76, %f75, 1, 31, 4294967295;
    add.f32 %f77, %f75, %f76;
    shfl.sync.down.b32 %f78, %f2, 16, 31, 4294967295;
    add.f32 %f79, %f2, %f78;
    shfl.sync.down.b32 %f80, %f79, 8, 31, 4294967295;
    add.f32 %f81, %f79, %f80;
    shfl.sync.down.b32 %f82, %f81, 4, 31, 4294967295;
    add.f32 %f83, %f81, %f82;
    shfl.sync.down.b32 %f84, %f83, 2, 31, 4294967295;
    add.f32 %f85, %f83, %f84;
    shfl.sync.down.b32 %f86, %f85, 1, 31, 4294967295;
    add.f32 %f87, %f85, %f86;
    shfl.sync.down.b32 %f88, %f3, 16, 31, 4294967295;
    add.f32 %f89, %f3, %f88;
    shfl.sync.down.b32 %f90, %f89, 8, 31, 4294967295;
    add.f32 %f91, %f89, %f90;
    shfl.sync.down.b32 %f92, %f91, 4, 31, 4294967295;
    add.f32 %f93, %f91, %f92;
    shfl.sync.down.b32 %f94, %f93, 2, 31, 4294967295;
    add.f32 %f95, %f93, %f94;
    shfl.sync.down.b32 %f96, %f95, 1, 31, 4294967295;
    add.f32 %f97, %f95, %f96;
    shfl.sync.down.b32 %f98, %f4, 16, 31, 4294967295;
    add.f32 %f99, %f4, %f98;
    shfl.sync.down.b32 %f100, %f99, 8, 31, 4294967295;
    add.f32 %f101, %f99, %f100;
    shfl.sync.down.b32 %f102, %f101, 4, 31, 4294967295;
    add.f32 %f103, %f101, %f102;
    shfl.sync.down.b32 %f104, %f103, 2, 31, 4294967295;
    add.f32 %f105, %f103, %f104;
    shfl.sync.down.b32 %f106, %f105, 1, 31, 4294967295;
    add.f32 %f107, %f105, %f106;
    shfl.sync.down.b32 %f108, %f35, 16, 31, 4294967295;
    add.f32 %f109, %f35, %f108;
    shfl.sync.down.b32 %f110, %f109, 8, 31, 4294967295;
    add.f32 %f111, %f109, %f110;
    shfl.sync.down.b32 %f112, %f111, 4, 31, 4294967295;
    add.f32 %f113, %f111, %f112;
    shfl.sync.down.b32 %f114, %f113, 2, 31, 4294967295;
    add.f32 %f115, %f113, %f114;
    shfl.sync.down.b32 %f116, %f115, 1, 31, 4294967295;
    add.f32 %f117, %f115, %f116;
    shfl.sync.down.b32 %f118, %f36, 16, 31, 4294967295;
    add.f32 %f119, %f36, %f118;
    shfl.sync.down.b32 %f120, %f119, 8, 31, 4294967295;
    add.f32 %f121, %f119, %f120;
    shfl.sync.down.b32 %f122, %f121, 4, 31, 4294967295;
    add.f32 %f123, %f121, %f122;
    shfl.sync.down.b32 %f124, %f123, 2, 31, 4294967295;
    add.f32 %f125, %f123, %f124;
    shfl.sync.down.b32 %f126, %f125, 1, 31, 4294967295;
    add.f32 %f127, %f125, %f126;
    shfl.sync.down.b32 %f128, %f37, 16, 31, 4294967295;
    add.f32 %f129, %f37, %f128;
    shfl.sync.down.b32 %f130, %f129, 8, 31, 4294967295;
    add.f32 %f131, %f129, %f130;
    shfl.sync.down.b32 %f132, %f131, 4, 31, 4294967295;
    add.f32 %f133, %f131, %f132;
    shfl.sync.down.b32 %f134, %f133, 2, 31, 4294967295;
    add.f32 %f135, %f133, %f134;
    shfl.sync.down.b32 %f136, %f135, 1, 31, 4294967295;
    add.f32 %f137, %f135, %f136;
    shfl.sync.down.b32 %f138, %f38, 16, 31, 4294967295;
    add.f32 %f139, %f38, %f138;
    shfl.sync.down.b32 %f140, %f139, 8, 31, 4294967295;
    add.f32 %f141, %f139, %f140;
    shfl.sync.down.b32 %f142, %f141, 4, 31, 4294967295;
    add.f32 %f143, %f141, %f142;
    shfl.sync.down.b32 %f144, %f143, 2, 31, 4294967295;
    add.f32 %f145, %f143, %f144;
    shfl.sync.down.b32 %f146, %f145, 1, 31, 4294967295;
    add.f32 %f147, %f145, %f146;
    setp.ne.u32 %p4, %r5, %r11;
    @%p4 bra exit;
    ld.param.u64 %rd36, [out0_ptr];
    ld.param.u64 %rd37, [out1_ptr];
    ld.param.u64 %rd38, [out2_ptr];
    ld.param.u64 %rd39, [out3_ptr];
    mul.lo.u32 %r63, %r1, 64;
    add.u32 %r64, %r63, %r7;
    mul.wide.u32 %rd40, %r64, 4;
    neg.f32 %f148, %f77;
    mov.f32 %f149, 0F3FB8AA3B;
    mul.f32 %f150, %f148, %f149;
    ex2.approx.f32 %f151, %f150;
    mov.f32 %f152, 0F3F800000;
    add.f32 %f153, %f152, %f151;
    div.rn.f32 %f154, %f152, %f153;
    mul.f32 %f155, %f77, %f154;
    mul.f32 %f156, %f155, %f117;
    add.u64 %rd41, %rd36, %rd40;
    st.global.f32 [%rd41], %f156;
    neg.f32 %f157, %f87;
    mov.f32 %f158, 0F3FB8AA3B;
    mul.f32 %f159, %f157, %f158;
    ex2.approx.f32 %f160, %f159;
    mov.f32 %f161, 0F3F800000;
    add.f32 %f162, %f161, %f160;
    div.rn.f32 %f163, %f161, %f162;
    mul.f32 %f164, %f87, %f163;
    mul.f32 %f165, %f164, %f127;
    add.u64 %rd42, %rd37, %rd40;
    st.global.f32 [%rd42], %f165;
    neg.f32 %f166, %f97;
    mov.f32 %f167, 0F3FB8AA3B;
    mul.f32 %f168, %f166, %f167;
    ex2.approx.f32 %f169, %f168;
    mov.f32 %f170, 0F3F800000;
    add.f32 %f171, %f170, %f169;
    div.rn.f32 %f172, %f170, %f171;
    mul.f32 %f173, %f97, %f172;
    mul.f32 %f174, %f173, %f137;
    add.u64 %rd43, %rd38, %rd40;
    st.global.f32 [%rd43], %f174;
    neg.f32 %f175, %f107;
    mov.f32 %f176, 0F3FB8AA3B;
    mul.f32 %f177, %f175, %f176;
    ex2.approx.f32 %f178, %f177;
    mov.f32 %f179, 0F3F800000;
    add.f32 %f180, %f179, %f178;
    div.rn.f32 %f181, %f179, %f180;
    mul.f32 %f182, %f107, %f181;
    mul.f32 %f183, %f182, %f147;
    add.u64 %rd44, %rd39, %rd40;
    st.global.f32 [%rd44], %f183;
exit:
    ret;
}

"#;
const EXPECTED_MOEDN4_PTX: &str = r#"
// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_moe_indirect_down_shared4_q8_0(
    .param .u64 hid0_ptr,
    .param .u64 hid1_ptr,
    .param .u64 hid2_ptr,
    .param .u64 hid3_ptr,
    .param .u64 down_exps_ptr,
    .param .u64 top_ids_ptr,
    .param .u64 top_weights_ptr,
    .param .u64 shexp_hid0_ptr,
    .param .u64 shexp_hid1_ptr,
    .param .u64 shexp_hid2_ptr,
    .param .u64 shexp_hid3_ptr,
    .param .u64 down_shexp_ptr,
    .param .u64 shexp_gate_ptr,
    .param .u64 out0_ptr,
    .param .u64 out1_ptr,
    .param .u64 out2_ptr,
    .param .u64 out3_ptr
) {
    .reg .f32  %f<114>;
    .reg .f16  %h<2>;
    .reg .pred  %p<6>;
    .reg .u32  %r<65>;
    .reg .u64  %rd<52>;
    .reg .u16  %rh<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    shr.b32 %r2, %r1, 5;
    mov.u32 %r3, 31;
    and.b32 %r4, %r1, %r3;
    shl.b32 %r5, %r0, 2;
    add.u32 %r6, %r5, %r2;
    mov.u32 %r7, 256;
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra exit;
    ld.param.u64 %rd0, [hid0_ptr];
    ld.param.u64 %rd1, [hid1_ptr];
    ld.param.u64 %rd2, [hid2_ptr];
    ld.param.u64 %rd3, [hid3_ptr];
    ld.param.u64 %rd4, [down_exps_ptr];
    ld.param.u64 %rd5, [top_ids_ptr];
    ld.param.u64 %rd6, [top_weights_ptr];
    mul.wide.u32 %rd7, %r6, 68;
    mov.f32 %f0, 0F00000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    mov.f32 %f3, 0F00000000;
    mov.u32 %r8, 0;
    mov.u32 %r9, 2;
    mov.u32 %r10, 8;
    mov.u32 %r11, 2;
slot_loop:
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra shexp_start;
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd9, %rd5, %rd8;
    add.u64 %rd10, %rd6, %rd8;
    ld.global.u32 %r12, [%rd9];
    setp.ge.u32 %p2, %r12, %r10;
    @%p2 bra slot_next;
    ld.global.f32 %f4, [%rd10];
    mul.wide.u32 %rd11, %r12, 17408;
    add.u64 %rd12, %rd11, %rd7;
    add.u64 %rd13, %rd4, %rd12;
    mul.lo.u32 %r13, %r8, 64;
    shr.b32 %r14, %r4, 3;
    mov.u32 %r15, 7;
    and.b32 %r16, %r4, %r15;
    shl.b32 %r17, %r16, 2;
    add.u32 %r18, %r17, 2;
    cvt.u64.u32 %rd14, %r18;
    mov.u64 %rd15, 2;
    mov.f32 %f5, 0F43000000;
    mov.f32 %f6, 0F00000000;
    mov.f32 %f7, 0F00000000;
    mov.f32 %f8, 0F00000000;
    mov.f32 %f9, 0F00000000;
    add.u32 %r19, %r14, 0;
d_loop:
    setp.ge.u32 %p3, %r19, %r11;
    @%p3 bra d_done;
    mul.wide.u32 %rd16, %r19, 34;
    add.u64 %rd17, %rd13, %rd16;
    ld.global.b16 %h0, [%rd17];
    cvt.f32.f16 %f10, %h0;
    add.u64 %rd18, %rd17, %rd14;
    add.u64 %rd19, %rd18, %rd15;
    ld.global.u16 %rh0, [%rd18];
    ld.global.u16 %rh1, [%rd19];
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
    cvt.rn.f32.u32 %f11, %r24;
    cvt.rn.f32.u32 %f12, %r28;
    cvt.rn.f32.u32 %f13, %r31;
    cvt.rn.f32.u32 %f14, %r35;
    sub.f32 %f15, %f11, %f5;
    sub.f32 %f16, %f12, %f5;
    sub.f32 %f17, %f13, %f5;
    sub.f32 %f18, %f14, %f5;
    shl.b32 %r36, %r19, 5;
    add.u32 %r37, %r36, %r17;
    add.u32 %r38, %r13, %r37;
    mul.wide.u32 %rd20, %r38, 4;
    add.u64 %rd21, %rd0, %rd20;
    ld.global.v4.f32 {%f19, %f20, %f21, %f22}, [%rd21];
    mul.f32 %f23, %f15, %f19;
    fma.rn.f32 %f23, %f16, %f20, %f23;
    fma.rn.f32 %f23, %f17, %f21, %f23;
    fma.rn.f32 %f23, %f18, %f22, %f23;
    fma.rn.f32 %f6, %f23, %f10, %f6;
    add.u64 %rd22, %rd1, %rd20;
    ld.global.v4.f32 {%f24, %f25, %f26, %f27}, [%rd22];
    mul.f32 %f28, %f15, %f24;
    fma.rn.f32 %f28, %f16, %f25, %f28;
    fma.rn.f32 %f28, %f17, %f26, %f28;
    fma.rn.f32 %f28, %f18, %f27, %f28;
    fma.rn.f32 %f7, %f28, %f10, %f7;
    add.u64 %rd23, %rd2, %rd20;
    ld.global.v4.f32 {%f29, %f30, %f31, %f32}, [%rd23];
    mul.f32 %f33, %f15, %f29;
    fma.rn.f32 %f33, %f16, %f30, %f33;
    fma.rn.f32 %f33, %f17, %f31, %f33;
    fma.rn.f32 %f33, %f18, %f32, %f33;
    fma.rn.f32 %f8, %f33, %f10, %f8;
    add.u64 %rd24, %rd3, %rd20;
    ld.global.v4.f32 {%f34, %f35, %f36, %f37}, [%rd24];
    mul.f32 %f38, %f15, %f34;
    fma.rn.f32 %f38, %f16, %f35, %f38;
    fma.rn.f32 %f38, %f17, %f36, %f38;
    fma.rn.f32 %f38, %f18, %f37, %f38;
    fma.rn.f32 %f9, %f38, %f10, %f9;
    add.u32 %r19, %r19, 4;
    bra d_loop;
d_done:
    fma.rn.f32 %f0, %f6, %f4, %f0;
    fma.rn.f32 %f1, %f7, %f4, %f1;
    fma.rn.f32 %f2, %f8, %f4, %f2;
    fma.rn.f32 %f3, %f9, %f4, %f3;
slot_next:
    add.u32 %r8, %r8, 1;
    bra slot_loop;
shexp_start:
    ld.param.u64 %rd25, [shexp_hid0_ptr];
    ld.param.u64 %rd26, [shexp_hid1_ptr];
    ld.param.u64 %rd27, [shexp_hid2_ptr];
    ld.param.u64 %rd28, [shexp_hid3_ptr];
    ld.param.u64 %rd29, [down_shexp_ptr];
    ld.param.u64 %rd30, [shexp_gate_ptr];
    ld.global.f32 %f39, [%rd30];
    add.u64 %rd31, %rd29, %rd7;
    mov.u32 %r39, 0;
    shr.b32 %r40, %r4, 3;
    mov.u32 %r41, 7;
    and.b32 %r42, %r4, %r41;
    shl.b32 %r43, %r42, 2;
    add.u32 %r44, %r43, 2;
    cvt.u64.u32 %rd32, %r44;
    mov.u64 %rd33, 2;
    mov.f32 %f40, 0F43000000;
    mov.f32 %f41, 0F00000000;
    mov.f32 %f42, 0F00000000;
    mov.f32 %f43, 0F00000000;
    mov.f32 %f44, 0F00000000;
    add.u32 %r45, %r40, 0;
sh_loop:
    setp.ge.u32 %p4, %r45, %r11;
    @%p4 bra sh_done;
    mul.wide.u32 %rd34, %r45, 34;
    add.u64 %rd35, %rd31, %rd34;
    ld.global.b16 %h1, [%rd35];
    cvt.f32.f16 %f45, %h1;
    add.u64 %rd36, %rd35, %rd32;
    add.u64 %rd37, %rd36, %rd33;
    ld.global.u16 %rh2, [%rd36];
    ld.global.u16 %rh3, [%rd37];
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
    cvt.rn.f32.u32 %f46, %r50;
    cvt.rn.f32.u32 %f47, %r54;
    cvt.rn.f32.u32 %f48, %r57;
    cvt.rn.f32.u32 %f49, %r61;
    sub.f32 %f50, %f46, %f40;
    sub.f32 %f51, %f47, %f40;
    sub.f32 %f52, %f48, %f40;
    sub.f32 %f53, %f49, %f40;
    shl.b32 %r62, %r45, 5;
    add.u32 %r63, %r62, %r43;
    add.u32 %r64, %r39, %r63;
    mul.wide.u32 %rd38, %r64, 4;
    add.u64 %rd39, %rd25, %rd38;
    ld.global.v4.f32 {%f54, %f55, %f56, %f57}, [%rd39];
    mul.f32 %f58, %f50, %f54;
    fma.rn.f32 %f58, %f51, %f55, %f58;
    fma.rn.f32 %f58, %f52, %f56, %f58;
    fma.rn.f32 %f58, %f53, %f57, %f58;
    fma.rn.f32 %f41, %f58, %f45, %f41;
    add.u64 %rd40, %rd26, %rd38;
    ld.global.v4.f32 {%f59, %f60, %f61, %f62}, [%rd40];
    mul.f32 %f63, %f50, %f59;
    fma.rn.f32 %f63, %f51, %f60, %f63;
    fma.rn.f32 %f63, %f52, %f61, %f63;
    fma.rn.f32 %f63, %f53, %f62, %f63;
    fma.rn.f32 %f42, %f63, %f45, %f42;
    add.u64 %rd41, %rd27, %rd38;
    ld.global.v4.f32 {%f64, %f65, %f66, %f67}, [%rd41];
    mul.f32 %f68, %f50, %f64;
    fma.rn.f32 %f68, %f51, %f65, %f68;
    fma.rn.f32 %f68, %f52, %f66, %f68;
    fma.rn.f32 %f68, %f53, %f67, %f68;
    fma.rn.f32 %f43, %f68, %f45, %f43;
    add.u64 %rd42, %rd28, %rd38;
    ld.global.v4.f32 {%f69, %f70, %f71, %f72}, [%rd42];
    mul.f32 %f73, %f50, %f69;
    fma.rn.f32 %f73, %f51, %f70, %f73;
    fma.rn.f32 %f73, %f52, %f71, %f73;
    fma.rn.f32 %f73, %f53, %f72, %f73;
    fma.rn.f32 %f44, %f73, %f45, %f44;
    add.u32 %r45, %r45, 4;
    bra sh_loop;
sh_done:
    fma.rn.f32 %f0, %f41, %f39, %f0;
    fma.rn.f32 %f1, %f42, %f39, %f1;
    fma.rn.f32 %f2, %f43, %f39, %f2;
    fma.rn.f32 %f3, %f44, %f39, %f3;
    shfl.sync.down.b32 %f74, %f0, 16, 31, 4294967295;
    add.f32 %f75, %f0, %f74;
    shfl.sync.down.b32 %f76, %f75, 8, 31, 4294967295;
    add.f32 %f77, %f75, %f76;
    shfl.sync.down.b32 %f78, %f77, 4, 31, 4294967295;
    add.f32 %f79, %f77, %f78;
    shfl.sync.down.b32 %f80, %f79, 2, 31, 4294967295;
    add.f32 %f81, %f79, %f80;
    shfl.sync.down.b32 %f82, %f81, 1, 31, 4294967295;
    add.f32 %f83, %f81, %f82;
    shfl.sync.down.b32 %f84, %f1, 16, 31, 4294967295;
    add.f32 %f85, %f1, %f84;
    shfl.sync.down.b32 %f86, %f85, 8, 31, 4294967295;
    add.f32 %f87, %f85, %f86;
    shfl.sync.down.b32 %f88, %f87, 4, 31, 4294967295;
    add.f32 %f89, %f87, %f88;
    shfl.sync.down.b32 %f90, %f89, 2, 31, 4294967295;
    add.f32 %f91, %f89, %f90;
    shfl.sync.down.b32 %f92, %f91, 1, 31, 4294967295;
    add.f32 %f93, %f91, %f92;
    shfl.sync.down.b32 %f94, %f2, 16, 31, 4294967295;
    add.f32 %f95, %f2, %f94;
    shfl.sync.down.b32 %f96, %f95, 8, 31, 4294967295;
    add.f32 %f97, %f95, %f96;
    shfl.sync.down.b32 %f98, %f97, 4, 31, 4294967295;
    add.f32 %f99, %f97, %f98;
    shfl.sync.down.b32 %f100, %f99, 2, 31, 4294967295;
    add.f32 %f101, %f99, %f100;
    shfl.sync.down.b32 %f102, %f101, 1, 31, 4294967295;
    add.f32 %f103, %f101, %f102;
    shfl.sync.down.b32 %f104, %f3, 16, 31, 4294967295;
    add.f32 %f105, %f3, %f104;
    shfl.sync.down.b32 %f106, %f105, 8, 31, 4294967295;
    add.f32 %f107, %f105, %f106;
    shfl.sync.down.b32 %f108, %f107, 4, 31, 4294967295;
    add.f32 %f109, %f107, %f108;
    shfl.sync.down.b32 %f110, %f109, 2, 31, 4294967295;
    add.f32 %f111, %f109, %f110;
    shfl.sync.down.b32 %f112, %f111, 1, 31, 4294967295;
    add.f32 %f113, %f111, %f112;
    setp.ne.u32 %p5, %r4, %r39;
    @%p5 bra exit;
    ld.param.u64 %rd43, [out0_ptr];
    ld.param.u64 %rd44, [out1_ptr];
    ld.param.u64 %rd45, [out2_ptr];
    ld.param.u64 %rd46, [out3_ptr];
    mul.wide.u32 %rd47, %r6, 4;
    add.u64 %rd48, %rd43, %rd47;
    st.global.f32 [%rd48], %f83;
    add.u64 %rd49, %rd44, %rd47;
    st.global.f32 [%rd49], %f93;
    add.u64 %rd50, %rd45, %rd47;
    st.global.f32 [%rd50], %f103;
    add.u64 %rd51, %rd46, %rd47;
    st.global.f32 [%rd51], %f113;
exit:
    ret;
}

"#;
