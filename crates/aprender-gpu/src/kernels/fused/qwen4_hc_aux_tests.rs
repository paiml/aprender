use super::*;
use crate::kernels::{
    Qwen4HcPostDownKernel as ReExportPostDown, Qwen4HcStreamMixSumKernel as ReExportMixSum,
    Qwen4PerStreamRmsNormKernel as ReExportRms, Qwen4SwigluVecKernel as ReExportSwiglu,
};

#[test]
fn qwen4_hc_aux_ptx_and_grid_contract() {
    let r = ReExportRms::new(4, 2048, 1e-6);
    assert_eq!(r.name(), "qwen4_per_stream_rms_norm");
    assert_eq!(r.grid(), (4, 1, 1));
    assert_eq!(r.block(), (256, 1, 1));
    assert_eq!(r.shared_mem_bytes(), 32);
    let pr = r.emit_ptx();
    assert!(pr.contains(".entry qwen4_per_stream_rms_norm"));
    assert_eq!(
        pr.matches("bar.sync").count(),
        2,
        "2 block barriers required"
    );
    assert!(pr.contains("rsqrt.approx.f32") && pr.contains("st.global.f32"));

    let p = ReExportPostDown::new(256, 4);
    assert_eq!(p.name(), "qwen4_hc_post_down");
    assert_eq!(p.grid(), (2, 1, 1));
    assert_eq!(p.block(), (256, 1, 1));
    let pp = p.emit_ptx();
    assert!(pp.contains(".entry qwen4_hc_post_down"));
    assert!(pp.contains("is_inj:") && pp.matches("st.global.f32").count() == 2);

    let m = ReExportMixSum::new(4, 2048);
    assert_eq!(m.name(), "qwen4_hc_stream_mix_sum");
    assert_eq!(m.grid(), (8, 1, 1));
    assert_eq!(m.block(), (256, 1, 1));
    assert_eq!(ReExportMixSum::new(4, 256).grid(), (1, 1, 1));
    assert_eq!(ReExportMixSum::new(4, 257).grid(), (2, 1, 1));
    assert_eq!(ReExportMixSum::new(4, 300).grid(), (2, 1, 1));
    let pm = m.emit_ptx();
    assert!(pm.contains(".entry qwen4_hc_stream_mix_sum"));
    assert!(pm.contains("s_loop:") && pm.contains("fma.rn.f32") && pm.contains("st.global.f32"));

    let s = ReExportSwiglu::new(513);
    assert_eq!(s.name(), "qwen4_swiglu_vec");
    assert_eq!(s.grid(), (3, 1, 1));
    assert_eq!(s.block(), (256, 1, 1));
    let ps = s.emit_ptx();
    assert!(ps.contains(".entry qwen4_swiglu_vec"));
    assert!(ps.contains("ex2.approx.f32") && ps.contains("st.global.f32"));

    // Exact eps == 0.0 & accept-at-1 & u32::MAX boundary pairs
    let r_zero_eps = Qwen4PerStreamRmsNormKernel::new(1, 1, 0.0);
    assert_eq!(r_zero_eps.grid(), (1, 1, 1));
    assert_eq!(r_zero_eps.block(), (256, 1, 1));
    assert_eq!(r_zero_eps.shared_mem_bytes(), 32);
    let _ = Qwen4PerStreamRmsNormKernel::new(65535, 65537, 0.0);
    assert_eq!(Qwen4HcPostDownKernel::new(1, 1).grid(), (1, 1, 1));
    assert_eq!(Qwen4HcPostDownKernel::new(255, 255).grid(), (2, 1, 1));
    assert_eq!(Qwen4HcPostDownKernel::new(256, 1).grid(), (2, 1, 1));
    assert_eq!(Qwen4HcPostDownKernel::new(1, 256).grid(), (2, 1, 1));
    assert_eq!(Qwen4HcStreamMixSumKernel::new(2, 256).grid(), (1, 1, 1));
    assert_eq!(
        Qwen4PerStreamRmsNormKernel::new(3, 5, 1e-6).grid(),
        (3, 1, 1)
    );
    assert_eq!(
        Qwen4PerStreamRmsNormKernel::new(65536, 1, 1e-6).grid(),
        (65536, 1, 1)
    );
    assert_eq!(
        Qwen4PerStreamRmsNormKernel::new(u32::MAX, 1, 1e-6).grid(),
        (u32::MAX, 1, 1)
    );
    assert_eq!(
        Qwen4PerStreamRmsNormKernel::new(1, u32::MAX - 255, 1e-6).grid(),
        (1, 1, 1)
    );
    assert_eq!(
        Qwen4PerStreamRmsNormKernel::new(1, u32::MAX - 256, 1e-6).grid(),
        (1, 1, 1)
    );
    assert_eq!(
        Qwen4HcPostDownKernel::new(u32::MAX - 1, 1).grid(),
        (16_777_216, 1, 1)
    );
    assert_eq!(
        Qwen4HcStreamMixSumKernel::new(1, u32::MAX).grid(),
        (16_777_216, 1, 1)
    );
    assert_eq!(
        Qwen4HcStreamMixSumKernel::new(1, 16_777_217).grid(),
        (65537, 1, 1)
    );
    assert_eq!(
        Qwen4SwigluVecKernel::new(u32::MAX).grid(),
        (16_777_216, 1, 1)
    );
    assert_eq!(Qwen4HcStreamMixSumKernel::new(1, 1).grid(), (1, 1, 1));
    assert_eq!(Qwen4SwigluVecKernel::new(1).grid(), (1, 1, 1));
    assert_eq!(pr, EXPECTED_RMS_PTX, "PerStreamRmsNorm exact PTX mismatch");
    assert_eq!(pp, EXPECTED_POST_DOWN_PTX, "HcPostDown exact PTX mismatch");
    assert_eq!(
        pm, EXPECTED_MIX_SUM_PTX,
        "HcStreamMixSum exact PTX mismatch"
    );
    assert_eq!(ps, EXPECTED_SWIGLU_PTX, "SwigluVec exact PTX mismatch");
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn rms_refuses_zero_c() {
    let _ = Qwen4PerStreamRmsNormKernel::new(0, 64, 1e-6);
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn rms_refuses_zero_h() {
    let _ = Qwen4PerStreamRmsNormKernel::new(4, 0, 1e-6);
}

#[test]
#[should_panic(expected = "eps must be non-negative")]
fn rms_refuses_negative_eps() {
    let _ = Qwen4PerStreamRmsNormKernel::new(4, 64, -1e-6);
}

#[test]
#[should_panic(expected = "eps must be non-negative")]
fn rms_refuses_nan_eps() {
    let _ = Qwen4PerStreamRmsNormKernel::new(4, 64, f32::NAN);
}

#[test]
#[should_panic(expected = "h exceeds stride-256 loop bound")]
fn rms_refuses_first_h_stride_wrap() {
    let _ = Qwen4PerStreamRmsNormKernel::new(1, u32::MAX - 254, 1e-6);
}

#[test]
#[should_panic(expected = "h exceeds stride-256 loop bound")]
fn rms_refuses_u32_max_h() {
    let _ = Qwen4PerStreamRmsNormKernel::new(1, u32::MAX, 1e-6);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn rms_refuses_overflow_small_c() {
    let _ = Qwen4PerStreamRmsNormKernel::new(2, 1 << 31, 1e-6);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn rms_refuses_overflow_large_c() {
    let _ = Qwen4PerStreamRmsNormKernel::new(1 << 31, 2, 1e-6);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn rms_refuses_nonzero_wrap_overflow() {
    let _ = Qwen4PerStreamRmsNormKernel::new(65536, 65537, 1e-6);
}

#[test]
#[should_panic(expected = "eps must be non-negative")]
fn rms_negative_eps_precedes_overflow() {
    let _ = Qwen4PerStreamRmsNormKernel::new(2, 1 << 31, -1.0);
}

#[test]
#[should_panic(expected = "lr and c must be positive")]
fn post_down_refuses_zero_lr() {
    let _ = Qwen4HcPostDownKernel::new(0, 4);
}

#[test]
#[should_panic(expected = "lr and c must be positive")]
fn post_down_refuses_zero_c() {
    let _ = Qwen4HcPostDownKernel::new(16, 0);
}

#[test]
#[should_panic(expected = "lr + c overflow")]
fn post_down_refuses_overflow() {
    let _ = Qwen4HcPostDownKernel::new(u32::MAX - 1, 2);
}

#[test]
#[should_panic(expected = "lr + c overflow")]
fn post_down_refuses_overflow_swapped() {
    let _ = Qwen4HcPostDownKernel::new(2, u32::MAX - 1);
}

#[test]
#[should_panic(expected = "lr + c overflow")]
fn post_down_refuses_nonzero_wrap_overflow() {
    let _ = Qwen4HcPostDownKernel::new(u32::MAX, 2);
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn stream_mix_refuses_zero_c() {
    let _ = Qwen4HcStreamMixSumKernel::new(0, 64);
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn stream_mix_refuses_zero_h() {
    let _ = Qwen4HcStreamMixSumKernel::new(4, 0);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn stream_mix_refuses_overflow_small_c() {
    let _ = Qwen4HcStreamMixSumKernel::new(2, 1 << 31);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn stream_mix_refuses_overflow_large_c() {
    let _ = Qwen4HcStreamMixSumKernel::new(1 << 31, 2);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn stream_mix_refuses_nonzero_wrap_overflow() {
    let _ = Qwen4HcStreamMixSumKernel::new(65536, 65537);
}

#[test]
#[should_panic(expected = "n must be positive")]
fn swiglu_refuses_zero_n() {
    let _ = Qwen4SwigluVecKernel::new(0);
}

#[test]
fn hc_aux_ptx_preserves_u32_dims_above_u16_max() {
    // Kill u16-truncation mutants on every u32 dimension and f32 reciprocal (1.0 / dim) in PTX.
    let inv_65537 = format!("0F{:08X}", (1.0f32 / 65537.0f32).to_bits());
    let inv_65536 = format!("0F{:08X}", (1.0f32 / 65536.0f32).to_bits());
    let inv_65538 = format!("0F{:08X}", (1.0f32 / 65538.0f32).to_bits());
    assert_eq!(inv_65537, "0F377FFF00");
    assert_eq!(inv_65536, "0F37800000");

    let rms_65537 = Qwen4PerStreamRmsNormKernel::new(1, 65537, 1e-6).emit_ptx();
    assert!(rms_65537.contains("mov.u32 %r2, 65537;"));
    assert!(rms_65537.contains(&inv_65537));
    let rms_65536 = Qwen4PerStreamRmsNormKernel::new(1, 65536, 1e-6).emit_ptx();
    assert!(rms_65536.contains("mov.u32 %r2, 65536;"));
    assert!(rms_65536.contains(&inv_65536));
    let rms_max = Qwen4PerStreamRmsNormKernel::new(1, u32::MAX - 255, 1e-6).emit_ptx();
    assert!(rms_max.contains("mov.u32 %r2, 4294967040;"));
    assert!(rms_max.contains("0F2F800001"));
    let rms_zero_eps = Qwen4PerStreamRmsNormKernel::new(1, 4, 0.0).emit_ptx();
    assert!(!rms_zero_eps.contains("0F358637BD"));

    let pd_both = Qwen4HcPostDownKernel::new(65537, 65538).emit_ptx();
    assert!(pd_both.contains("mov.u32 %r4, 131075;"));
    assert!(pd_both.contains("mov.u32 %r5, 65537;"));
    assert!(pd_both.contains(&inv_65538));
    let pd_c = Qwen4HcPostDownKernel::new(1, 65537).emit_ptx();
    assert!(pd_c.contains("mov.u32 %r4, 65538;"));
    assert!(pd_c.contains("mov.u32 %r5, 1;"));
    assert!(pd_c.contains(&inv_65537));
    let pd_max = Qwen4HcPostDownKernel::new(u32::MAX - 1, 1).emit_ptx();
    assert!(pd_max.contains("mov.u32 %r4, 4294967295;"));
    assert!(pd_max.contains("mov.u32 %r5, 4294967294;"));
    let pd_max_c = Qwen4HcPostDownKernel::new(1, u32::MAX - 1).emit_ptx();
    assert!(pd_max_c.contains("0F2F800000"));

    let ms_c = Qwen4HcStreamMixSumKernel::new(65537, 1).emit_ptx();
    assert!(ms_c.contains("mov.u32 %r4, 1;"));
    assert!(ms_c.contains("mov.u32 %r6, 65537;"));
    assert!(ms_c.contains(&inv_65537));
    let ms_both = Qwen4HcStreamMixSumKernel::new(65536, 65535).emit_ptx();
    assert!(ms_both.contains("mov.u32 %r4, 65535;"));
    assert!(ms_both.contains("mov.u32 %r6, 65536;"));
    assert!(ms_both.contains(&inv_65536));
    let ms_max = Qwen4HcStreamMixSumKernel::new(1, u32::MAX).emit_ptx();
    assert!(ms_max.contains("mov.u32 %r4, 4294967295;"));
    assert!(ms_max.contains("mov.u32 %r6, 1;"));
    let ms_max_c = Qwen4HcStreamMixSumKernel::new(u32::MAX, 1).emit_ptx();
    assert!(ms_max_c.contains("0F2F800000"));

    assert!(Qwen4SwigluVecKernel::new(65537)
        .emit_ptx()
        .contains("mov.u32 %r4, 65537;"));
    assert!(Qwen4SwigluVecKernel::new(65536)
        .emit_ptx()
        .contains("mov.u32 %r4, 65536;"));
    assert!(Qwen4SwigluVecKernel::new(u32::MAX)
        .emit_ptx()
        .contains("mov.u32 %r4, 4294967295;"));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_hc_aux_kernels_match_cpu_reference() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");
    let sig = |v: f32| 1.0f32 / (1.0 + (-v).exp());

    // 1. PerStreamRmsNorm (c=4, h=300 non-multiple of 256)
    let (c, h, eps) = (4usize, 300usize, 1e-6f32);
    let x: Vec<f32> = (0..c * h).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
    let w: Vec<f32> = (0..c * h).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let mut r_ref = vec![0.0f32; c * h];
    for s in 0..c {
        let sl = &x[s * h..(s + 1) * h];
        let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt();
        for j in 0..h {
            r_ref[s * h + j] = sl[j] * inv * w[s * h + j];
        }
    }
    let (dx, dw, do_r) = (
        GpuBuffer::from_host_device(&ctx, &x).unwrap(),
        GpuBuffer::from_host_device(&ctx, &w).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, c * h).unwrap(),
    );
    let rk = Qwen4PerStreamRmsNormKernel::new(c as u32, h as u32, eps);
    let mut rm = CudaModule::from_ptx(&ctx, &rk.emit_ptx()).unwrap();
    let (mut px, mut pw, mut po) = (dx.as_ptr(), dw.as_ptr(), do_r.as_ptr());
    let mut ra: [*mut c_void; 3] = [
        (&mut px as *mut u64).cast(),
        (&mut pw as *mut u64).cast(),
        (&mut po as *mut u64).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut rm,
                rk.name(),
                &LaunchConfig {
                    grid: rk.grid(),
                    block: rk.block(),
                    shared_mem: rk.shared_mem_bytes(),
                },
                &mut ra,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut r_gpu = vec![0.0f32; c * h];
    do_r.copy_to_host(&mut r_gpu).unwrap();
    let err_r = r_gpu
        .iter()
        .zip(&r_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_r < 1e-4, "per_stream_rms err={err_r}");

    // 2. HcPostDown (lr=12, c=4)
    let lr = 12usize;
    let di: Vec<f32> = (0..lr + c).map(|i| (i as f32 - 8.0) * 0.5).collect();
    let (ddi, dlow, dinj) = (
        GpuBuffer::from_host_device(&ctx, &di).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, lr).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, c).unwrap(),
    );
    let pk = Qwen4HcPostDownKernel::new(lr as u32, c as u32);
    let mut pm = CudaModule::from_ptx(&ctx, &pk.emit_ptx()).unwrap();
    let (mut pdi, mut plow, mut pinj) = (ddi.as_ptr(), dlow.as_ptr(), dinj.as_ptr());
    let mut pa: [*mut c_void; 3] = [
        (&mut pdi as *mut u64).cast(),
        (&mut plow as *mut u64).cast(),
        (&mut pinj as *mut u64).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut pm,
                pk.name(),
                &LaunchConfig {
                    grid: pk.grid(),
                    block: pk.block(),
                    shared_mem: 0,
                },
                &mut pa,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let (mut low_g, mut inj_g) = (vec![0.0f32; lr], vec![0.0f32; c]);
    dlow.copy_to_host(&mut low_g).unwrap();
    dinj.copy_to_host(&mut inj_g).unwrap();
    for i in 0..lr {
        let sc = di[i] / c as f32;
        assert!((low_g[i] - sc * sig(sc)).abs() < 1e-5);
    }
    for s in 0..c {
        let sc = di[lr + s] / c as f32;
        assert!((inj_g[s] - 2.0 * sig(sc)).abs() < 1e-5);
    }

    // 3. HcStreamMixSum + SwigluVec
    let mix: Vec<f32> = (0..c * h).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
    let (dmix, dmo, dso) = (
        GpuBuffer::from_host_device(&ctx, &mix).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, h).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, h).unwrap(),
    );
    let mk = Qwen4HcStreamMixSumKernel::new(c as u32, h as u32);
    let mut mm = CudaModule::from_ptx(&ctx, &mk.emit_ptx()).unwrap();
    let (mut pmix, mut pxn, mut pmo) = (dmix.as_ptr(), do_r.as_ptr(), dmo.as_ptr());
    let mut ma: [*mut c_void; 3] = [
        (&mut pmix as *mut u64).cast(),
        (&mut pxn as *mut u64).cast(),
        (&mut pmo as *mut u64).cast(),
    ];
    let sk = Qwen4SwigluVecKernel::new(h as u32);
    let mut sm = CudaModule::from_ptx(&ctx, &sk.emit_ptx()).unwrap();
    let (mut pg, mut pu, mut pso) = (dmo.as_ptr(), dx.as_ptr(), dso.as_ptr());
    let mut sa: [*mut c_void; 3] = [
        (&mut pg as *mut u64).cast(),
        (&mut pu as *mut u64).cast(),
        (&mut pso as *mut u64).cast(),
    ];
    unsafe {
        stream
            .launch_kernel(
                &mut mm,
                mk.name(),
                &LaunchConfig {
                    grid: mk.grid(),
                    block: mk.block(),
                    shared_mem: 0,
                },
                &mut ma,
            )
            .unwrap();
        stream
            .launch_kernel(
                &mut sm,
                sk.name(),
                &LaunchConfig {
                    grid: sk.grid(),
                    block: sk.block(),
                    shared_mem: 0,
                },
                &mut sa,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let (mut m_gpu, mut s_gpu) = (vec![0.0f32; h], vec![0.0f32; h]);
    dmo.copy_to_host(&mut m_gpu).unwrap();
    dso.copy_to_host(&mut s_gpu).unwrap();
    for j in 0..h {
        let mref = (0..c)
            .map(|s| sig(mix[s * h + j]) * r_ref[s * h + j])
            .sum::<f32>()
            / c as f32;
        assert!((m_gpu[j] - mref).abs() < 1e-4, "mix[{j}] mismatch");
        let sref = mref * sig(mref) * x[j];
        assert!((s_gpu[j] - sref).abs() < 1e-4, "swiglu[{j}] mismatch");
    }
}

#[rustfmt::skip]
const EXPECTED_RMS_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_per_stream_rms_norm(
    .param .u64 x_ptr,
    .param .u64 w_ptr,
    .param .u64 out_ptr
) {
    .reg .f32  %f<22>;
    .reg .pred  %p<5>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<14>;
    .shared .align 16 .b8 smem[32];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd0, [x_ptr];
    ld.param.u64 %rd1, [w_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mov.u32 %r2, 2048;
    mul.wide.u32 %rd3, %r0, %r2;
    mul.lo.u64 %rd4, %rd3, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd4;
    mov.f32 %f0, 0F00000000;
    add.u32 %r3, %r1, 0;
sq_loop:
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra sq_end;
    mul.wide.u32 %rd8, %r3, 4;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.f32 %f1, [%rd9];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r3, %r3, 256;
    bra sq_loop;
sq_end:
    shfl.sync.down.b32 %f2, %f0, 16, 31, 4294967295;
    add.f32 %f0, %f0, %f2;
    shfl.sync.down.b32 %f3, %f0, 8, 31, 4294967295;
    add.f32 %f0, %f0, %f3;
    shfl.sync.down.b32 %f4, %f0, 4, 31, 4294967295;
    add.f32 %f0, %f0, %f4;
    shfl.sync.down.b32 %f5, %f0, 2, 31, 4294967295;
    add.f32 %f0, %f0, %f5;
    shfl.sync.down.b32 %f6, %f0, 1, 31, 4294967295;
    add.f32 %f0, %f0, %f6;
    shr.b32 %r4, %r1, 5;
    mov.u32 %r5, 31;
    and.b32 %r6, %r1, %r5;
    mov.u32 %r7, 1;
    setp.lt.u32 %p1, %r6, %r7;
    @!%p1 bra skip_smem_st;
    mul.lo.u32 %r8, %r4, 4;
    st.shared.f32 [%r8], %f0;
skip_smem_st:
    bar.sync 0;
    mov.u32 %r9, 8;
    setp.lt.u32 %p2, %r1, %r9;
    mov.f32 %f7, 0F00000000;
    @!%p2 bra skip_smem_ld;
    mul.lo.u32 %r10, %r1, 4;
    ld.shared.f32 %f8, [%r10];
    mov.f32 %f7, %f8;
skip_smem_ld:
    shfl.sync.down.b32 %f9, %f7, 4, 31, 4294967295;
    add.f32 %f7, %f7, %f9;
    shfl.sync.down.b32 %f10, %f7, 2, 31, 4294967295;
    add.f32 %f7, %f7, %f10;
    shfl.sync.down.b32 %f11, %f7, 1, 31, 4294967295;
    add.f32 %f7, %f7, %f11;
    setp.lt.u32 %p3, %r1, %r7;
    @!%p3 bra skip_bcast;
    mov.f32 %f12, 0F3A000000;
    mov.f32 %f13, 0F358637BD;
    mul.f32 %f14, %f7, %f12;
    add.f32 %f15, %f14, %f13;
    rsqrt.approx.f32 %f16, %f15;
    mov.u32 %r11, 0;
    st.shared.f32 [%r11], %f16;
skip_bcast:
    bar.sync 0;
    mov.u32 %r12, 0;
    ld.shared.f32 %f17, [%r12];
    add.u32 %r13, %r1, 0;
norm_loop:
    setp.ge.u32 %p4, %r13, %r2;
    @%p4 bra exit;
    mul.wide.u32 %rd10, %r13, 4;
    add.u64 %rd11, %rd5, %rd10;
    add.u64 %rd12, %rd6, %rd10;
    add.u64 %rd13, %rd7, %rd10;
    ld.global.f32 %f18, [%rd11];
    ld.global.f32 %f19, [%rd12];
    mul.f32 %f20, %f18, %f17;
    mul.f32 %f21, %f20, %f19;
    st.global.f32 [%rd13], %f21;
    add.u32 %r13, %r13, 256;
    bra norm_loop;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_POST_DOWN_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_hc_post_down(
    .param .u64 di_ptr,
    .param .u64 low_ptr,
    .param .u64 inj_ptr
) {
    .reg .f32  %f<13>;
    .reg .pred  %p<2>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.lo.u32 %r2, %r0, 256;
    add.u32 %r3, %r2, %r1;
    mov.u32 %r4, 260;
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra exit;
    ld.param.u64 %rd0, [di_ptr];
    ld.param.u64 %rd1, [low_ptr];
    ld.param.u64 %rd2, [inj_ptr];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    mov.f32 %f1, 0F3E800000;
    mul.f32 %f2, %f0, %f1;
    neg.f32 %f3, %f2;
    mov.f32 %f4, 0F3FB8AA3B;
    mul.f32 %f5, %f3, %f4;
    ex2.approx.f32 %f6, %f5;
    mov.f32 %f7, 0F3F800000;
    add.f32 %f8, %f7, %f6;
    div.rn.f32 %f9, %f7, %f8;
    mov.u32 %r5, 256;
    setp.lt.u32 %p1, %r3, %r5;
    @!%p1 bra is_inj;
    mul.f32 %f10, %f2, %f9;
    add.u64 %rd5, %rd1, %rd3;
    st.global.f32 [%rd5], %f10;
    bra exit;
is_inj:
    mov.f32 %f11, 0F40000000;
    mul.f32 %f12, %f11, %f9;
    sub.u32 %r6, %r3, %r5;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd2, %rd6;
    st.global.f32 [%rd7], %f12;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_MIX_SUM_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_hc_stream_mix_sum(
    .param .u64 mix_ptr,
    .param .u64 xn_ptr,
    .param .u64 out_ptr
) {
    .reg .f32  %f<12>;
    .reg .pred  %p<2>;
    .reg .u32  %r<9>;
    .reg .u64  %rd<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.lo.u32 %r2, %r0, 256;
    add.u32 %r3, %r2, %r1;
    mov.u32 %r4, 2048;
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra exit;
    ld.param.u64 %rd0, [mix_ptr];
    ld.param.u64 %rd1, [xn_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mov.f32 %f0, 0F00000000;
    mov.f32 %f1, 0F3E800000;
    mov.u32 %r5, 0;
    mov.u32 %r6, 4;
s_loop:
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra s_end;
    mul.lo.u32 %r7, %r5, %r4;
    add.u32 %r8, %r7, %r3;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    neg.f32 %f4, %f2;
    mov.f32 %f5, 0F3FB8AA3B;
    mul.f32 %f6, %f4, %f5;
    ex2.approx.f32 %f7, %f6;
    mov.f32 %f8, 0F3F800000;
    add.f32 %f9, %f8, %f7;
    div.rn.f32 %f10, %f8, %f9;
    fma.rn.f32 %f0, %f10, %f3, %f0;
    add.u32 %r5, %r5, 1;
    bra s_loop;
s_end:
    mul.f32 %f11, %f0, %f1;
    mul.wide.u32 %rd6, %r3, 4;
    add.u64 %rd7, %rd2, %rd6;
    st.global.f32 [%rd7], %f11;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_SWIGLU_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_swiglu_vec(
    .param .u64 g_ptr,
    .param .u64 u_ptr,
    .param .u64 out_ptr
) {
    .reg .f32  %f<11>;
    .reg .pred  %p<1>;
    .reg .u32  %r<5>;
    .reg .u64  %rd<7>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.lo.u32 %r2, %r0, 256;
    add.u32 %r3, %r2, %r1;
    mov.u32 %r4, 513;
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra exit;
    ld.param.u64 %rd0, [g_ptr];
    ld.param.u64 %rd1, [u_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    neg.f32 %f2, %f0;
    mov.f32 %f3, 0F3FB8AA3B;
    mul.f32 %f4, %f2, %f3;
    ex2.approx.f32 %f5, %f4;
    mov.f32 %f6, 0F3F800000;
    add.f32 %f7, %f6, %f5;
    div.rn.f32 %f8, %f6, %f7;
    mul.f32 %f9, %f0, %f8;
    mul.f32 %f10, %f9, %f1;
    st.global.f32 [%rd6], %f10;
exit:
    ret;
}

"##;
