use super::*;
use crate::kernels::{
    Qwen4InitStreamsKernel as ReExportInit, Qwen4SharedExpGateUpSwiglu2Kernel as ReExportShexp2,
};

#[test]
fn qwen4_shexp_b2_and_init_streams_ptx_contract() {
    let s = ReExportShexp2::new(2048, 512);
    assert_eq!(s.name(), "qwen4_shexp_gate_up_swiglu2_q8_0");
    assert_eq!(s.grid(), (512, 1, 1));
    assert_eq!(s.block(), (32, 1, 1));
    let ps = s.emit_ptx();
    assert!(ps.contains(".entry qwen4_shexp_gate_up_swiglu2_q8_0"));
    assert!(
        ps.contains("setp.ge.u32") && ps.contains("bra exit;"),
        "row OOB guard missing"
    );
    assert!(
        ps.contains("and.b32") && ps.contains("255;"),
        "0xFF byte mask missing"
    );
    assert!(
        ps.contains("add.u32") && ps.contains(", 2;"),
        "qs_off +2 missing"
    );
    assert!(
        ps.contains("add.u32") && ps.contains(", 4;"),
        "block stride +4 missing"
    );
    for off in [16, 8, 4, 2, 1] {
        assert!(
            ps.contains(&format!(", {off},")),
            "shuffle offset {off} missing"
        );
    }
    assert_eq!(
        ps.matches("shfl.sync.down.b32").count(),
        20,
        "20 warp shuffles (5 x 4 accs) required"
    );
    assert!(
        ps.contains("mov.u32") && ps.contains(", 1;") && ps.contains("setp.lt.u32"),
        "lane < 1 guard missing"
    );
    assert_eq!(
        ps.matches("st.global.f32").count(),
        2,
        "must store o0 and o1"
    );
    assert!(
        ps.contains("ex2.approx.f32") && ps.contains("div.rn.f32"),
        "sigmoid missing"
    );

    // Kills k%32 -> k%64, n.min(65535), and (k/32) removal on row_bytes guard
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(32, 1);
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(96, 1);
    assert_eq!(
        Qwen4SharedExpGateUpSwiglu2Kernel::new(64, 65536).grid(),
        (65536, 1, 1)
    );
    let max_k = (u32::MAX / Q8_0_BLOCK_BYTES) * Q8_0_BLOCK_SIZE;
    assert_eq!(max_k, 4_042_322_144);
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(max_k, 1);

    // Non-multiple-of-256 (c=4, h=73 -> 292 -> grid.x == 2) + exact 256/257/513 + u32::MAX product boundary
    assert_eq!(ReExportInit::new(1, 1).grid(), (1, 1, 1));
    assert_eq!(ReExportInit::new(1, 256).grid(), (1, 1, 1));
    assert_eq!(ReExportInit::new(1, 257).grid(), (2, 1, 1));
    assert_eq!(ReExportInit::new(1, 513).grid(), (3, 1, 1));
    assert_eq!(ReExportInit::new(65535, 65537).grid(), (16_777_216, 1, 1)); // u32::MAX.div_ceil(256)
    let i = ReExportInit::new(4, 73);
    assert_eq!(i.name(), "qwen4_init_streams");
    assert_eq!(i.grid(), (2, 1, 1));
    assert_eq!(i.block(), (256, 1, 1));
    let pi = i.emit_ptx();
    assert!(pi.contains(".entry qwen4_init_streams"));
    assert!(
        pi.contains("mul.lo.u32") && pi.contains(", 256;"),
        "cta * 256 stride missing"
    );
    assert!(
        pi.contains("setp.ge.u32") && pi.contains("bra exit;"),
        "idx OOB guard missing"
    );
    assert!(pi.contains("rem.u32"), "mod h stream index missing");
    assert_eq!(
        pi.matches("st.global.f32").count(),
        1,
        "must store 1 stream element"
    );
    assert_eq!(
        ps, EXPECTED_SHEXP2_PTX,
        "SharedExpGateUpSwiglu2 exact PTX mismatch"
    );
    assert_eq!(
        pi, EXPECTED_INIT_STREAMS_PTX,
        "InitStreams exact PTX mismatch"
    );
}

#[test]
#[should_panic(expected = "k must be positive multiple of 32")]
fn shexp2_refuses_zero_k() {
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(0, 16);
}

#[test]
#[should_panic(expected = "k must be positive multiple of 32")]
fn shexp2_refuses_bad_k() {
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(48, 16);
}

#[test]
#[should_panic(expected = "n must be positive")]
fn shexp2_refuses_zero_n() {
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(64, 0);
}

#[test]
#[should_panic(expected = "row_bytes overflow")]
fn shexp2_refuses_row_bytes_overflow() {
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(4_042_322_176, 1);
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn init_streams_refuses_zero_c() {
    let _ = Qwen4InitStreamsKernel::new(0, 64);
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn init_streams_refuses_zero_h() {
    let _ = Qwen4InitStreamsKernel::new(4, 0);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn init_streams_refuses_overflow() {
    let _ = Qwen4InitStreamsKernel::new(65537, 65537); // wraps to 131073 != 0
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn init_streams_refuses_overflow_small_c() {
    let _ = Qwen4InitStreamsKernel::new(2, 1 << 31);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn init_streams_refuses_overflow_large_c() {
    let _ = Qwen4InitStreamsKernel::new(1 << 31, 2);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_shexp_b2_and_init_streams_match_cpu_reference() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");

    let (k, n) = (160usize, 17usize);
    let mk_q8 = |seed: usize| -> (Vec<u8>, Vec<f32>) {
        let n_blk = (n * k) / 32;
        let mut b = Vec::with_capacity(n_blk * 34);
        let mut f = Vec::with_capacity(n * k);
        for bl in 0..n_blk {
            b.extend_from_slice(&0x3000u16.to_le_bytes()); // f16 0.125
            for i in 0..32 {
                let q = (((bl * 5 + seed * 11 + i * 3) % 17) as i8) - 8;
                b.push(q as u8);
                f.push(f32::from(q) * 0.125);
            }
        }
        (b, f)
    };
    let (gb, gf) = mk_q8(1);
    let (ub, uf) = mk_q8(2);
    let x0: Vec<f32> = (0..k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let x1: Vec<f32> = (0..k).map(|i| ((i % 7) as f32 - 3.0) * 0.12).collect();
    let swiglu = |x: &[f32]| -> Vec<f32> {
        (0..n)
            .map(|r| {
                let g: f32 = (0..k).map(|c| gf[r * k + c] * x[c]).sum();
                let u: f32 = (0..k).map(|c| uf[r * k + c] * x[c]).sum();
                (g / (1.0 + (-g).exp())) * u
            })
            .collect()
    };
    let (r0, r1) = (swiglu(&x0), swiglu(&x1));

    let (dg, du, dx0, dx1, do0, do1) = (
        GpuBuffer::from_host_device(&ctx, &gb).unwrap(),
        GpuBuffer::from_host_device(&ctx, &ub).unwrap(),
        GpuBuffer::from_host_device(&ctx, &x0).unwrap(),
        GpuBuffer::from_host_device(&ctx, &x1).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, n).unwrap(),
        GpuBuffer::<f32>::new_device(&ctx, n).unwrap(),
    );
    let sk = Qwen4SharedExpGateUpSwiglu2Kernel::new(k as u32, n as u32);
    let mut sm = CudaModule::from_ptx(&ctx, &sk.emit_ptx()).unwrap();
    let (mut pg, mut pu, mut px0, mut px1, mut po0, mut po1, mut kd, mut nd) = (
        dg.as_ptr(),
        du.as_ptr(),
        dx0.as_ptr(),
        dx1.as_ptr(),
        do0.as_ptr(),
        do1.as_ptr(),
        k as u32,
        n as u32,
    );
    let mut sa: [*mut c_void; 8] = [
        (&mut pg as *mut u64).cast(),
        (&mut pu as *mut u64).cast(),
        (&mut px0 as *mut u64).cast(),
        (&mut px1 as *mut u64).cast(),
        (&mut po0 as *mut u64).cast(),
        (&mut po1 as *mut u64).cast(),
        (&mut kd as *mut u32).cast(),
        (&mut nd as *mut u32).cast(),
    ];
    unsafe {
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
    let (mut g0, mut g1) = (vec![0.0f32; n], vec![0.0f32; n]);
    do0.copy_to_host(&mut g0).unwrap();
    do1.copy_to_host(&mut g1).unwrap();
    let e0 = g0
        .iter()
        .zip(&r0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let e1 = g1
        .iter()
        .zip(&r1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(e0 < 1e-4 && e1 < 1e-4, "shexp2 err: e0={e0} e1={e1}");

    let (c, h) = (4usize, 73usize);
    let emb: Vec<f32> = (0..h).map(|i| (i as f32) * 0.25 - 5.0).collect();
    let demb = GpuBuffer::from_host_device(&ctx, &emb).unwrap();
    let dst = GpuBuffer::<f32>::new_device(&ctx, c * h).unwrap();
    let ik = Qwen4InitStreamsKernel::new(c as u32, h as u32);
    let mut im = CudaModule::from_ptx(&ctx, &ik.emit_ptx()).unwrap();
    let (mut pe, mut ps) = (demb.as_ptr(), dst.as_ptr());
    let mut ia: [*mut c_void; 2] = [(&mut pe as *mut u64).cast(), (&mut ps as *mut u64).cast()];
    unsafe {
        stream
            .launch_kernel(
                &mut im,
                ik.name(),
                &LaunchConfig {
                    grid: ik.grid(),
                    block: ik.block(),
                    shared_mem: 0,
                },
                &mut ia,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut st = vec![0.0f32; c * h];
    dst.copy_to_host(&mut st).unwrap();
    for s in 0..c {
        assert_eq!(&st[s * h..(s + 1) * h], &emb[..], "stream {s} mismatch");
    }
}

#[rustfmt::skip]
const EXPECTED_SHEXP2_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_shexp_gate_up_swiglu2_q8_0(
    .param .u64 wg_ptr,
    .param .u64 wu_ptr,
    .param .u64 x0_ptr,
    .param .u64 x1_ptr,
    .param .u64 o0_ptr,
    .param .u64 o1_ptr,
    .param .u32 k_dim,
    .param .u32 n_dim
) {
    .reg .f32  %f<73>;
    .reg .f16  %h<2>;
    .reg .pred  %p<3>;
    .reg .u32  %r<48>;
    .reg .u64  %rd<24>;
    .reg .u16  %rh<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [n_dim];
    setp.ge.u32 %p0, %r0, %r2;
    @%p0 bra exit;
    ld.param.u32 %r3, [k_dim];
    ld.param.u64 %rd0, [wg_ptr];
    ld.param.u64 %rd1, [wu_ptr];
    ld.param.u64 %rd2, [x0_ptr];
    ld.param.u64 %rd3, [x1_ptr];
    ld.param.u64 %rd4, [o0_ptr];
    ld.param.u64 %rd5, [o1_ptr];
    shr.b32 %r4, %r3, 5;
    mov.u32 %r5, 34;
    mul.lo.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd6, %r0, %r6;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    shr.b32 %r7, %r1, 3;
    mov.u32 %r8, 7;
    and.b32 %r9, %r1, %r8;
    shl.b32 %r10, %r9, 2;
    add.u32 %r11, %r10, 2;
    cvt.u64.u32 %rd9, %r11;
    mov.u64 %rd10, 2;
    mov.f32 %f0, 0F43000000;
    mov.f32 %f1, 0F00000000;
    mov.f32 %f2, 0F00000000;
    mov.f32 %f3, 0F00000000;
    mov.f32 %f4, 0F00000000;
    add.u32 %r12, %r7, 0;
blk_loop:
    setp.ge.u32 %p1, %r12, %r4;
    @%p1 bra blk_end;
    mul.wide.u32 %rd11, %r12, 34;
    shl.b32 %r13, %r12, 5;
    add.u32 %r14, %r13, %r10;
    mul.wide.u32 %rd12, %r14, 4;
    add.u64 %rd13, %rd2, %rd12;
    add.u64 %rd14, %rd3, %rd12;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd14];
    add.u64 %rd15, %rd7, %rd11;
    ld.global.b16 %h0, [%rd15];
    cvt.f32.f16 %f13, %h0;
    add.u64 %rd16, %rd15, %rd9;
    add.u64 %rd17, %rd16, %rd10;
    ld.global.u16 %rh0, [%rd16];
    ld.global.u16 %rh1, [%rd17];
    cvt.u32.u16 %r15, %rh0;
    cvt.u32.u16 %r16, %rh1;
    add.u32 %r17, %r15, 128;
    mov.u32 %r18, 255;
    and.b32 %r19, %r17, %r18;
    shr.b32 %r20, %r15, 8;
    add.u32 %r21, %r20, 128;
    mov.u32 %r22, 255;
    and.b32 %r23, %r21, %r22;
    add.u32 %r24, %r16, 128;
    mov.u32 %r25, 255;
    and.b32 %r26, %r24, %r25;
    shr.b32 %r27, %r16, 8;
    add.u32 %r28, %r27, 128;
    mov.u32 %r29, 255;
    and.b32 %r30, %r28, %r29;
    cvt.rn.f32.u32 %f14, %r19;
    cvt.rn.f32.u32 %f15, %r23;
    cvt.rn.f32.u32 %f16, %r26;
    cvt.rn.f32.u32 %f17, %r30;
    sub.f32 %f18, %f14, %f0;
    sub.f32 %f19, %f15, %f0;
    sub.f32 %f20, %f16, %f0;
    sub.f32 %f21, %f17, %f0;
    mul.f32 %f22, %f18, %f5;
    fma.rn.f32 %f22, %f19, %f6, %f22;
    fma.rn.f32 %f22, %f20, %f7, %f22;
    fma.rn.f32 %f22, %f21, %f8, %f22;
    fma.rn.f32 %f1, %f22, %f13, %f1;
    mul.f32 %f23, %f18, %f9;
    fma.rn.f32 %f23, %f19, %f10, %f23;
    fma.rn.f32 %f23, %f20, %f11, %f23;
    fma.rn.f32 %f23, %f21, %f12, %f23;
    fma.rn.f32 %f2, %f23, %f13, %f2;
    add.u64 %rd18, %rd8, %rd11;
    ld.global.b16 %h1, [%rd18];
    cvt.f32.f16 %f24, %h1;
    add.u64 %rd19, %rd18, %rd9;
    add.u64 %rd20, %rd19, %rd10;
    ld.global.u16 %rh2, [%rd19];
    ld.global.u16 %rh3, [%rd20];
    cvt.u32.u16 %r31, %rh2;
    cvt.u32.u16 %r32, %rh3;
    add.u32 %r33, %r31, 128;
    mov.u32 %r34, 255;
    and.b32 %r35, %r33, %r34;
    shr.b32 %r36, %r31, 8;
    add.u32 %r37, %r36, 128;
    mov.u32 %r38, 255;
    and.b32 %r39, %r37, %r38;
    add.u32 %r40, %r32, 128;
    mov.u32 %r41, 255;
    and.b32 %r42, %r40, %r41;
    shr.b32 %r43, %r32, 8;
    add.u32 %r44, %r43, 128;
    mov.u32 %r45, 255;
    and.b32 %r46, %r44, %r45;
    cvt.rn.f32.u32 %f25, %r35;
    cvt.rn.f32.u32 %f26, %r39;
    cvt.rn.f32.u32 %f27, %r42;
    cvt.rn.f32.u32 %f28, %r46;
    sub.f32 %f29, %f25, %f0;
    sub.f32 %f30, %f26, %f0;
    sub.f32 %f31, %f27, %f0;
    sub.f32 %f32, %f28, %f0;
    mul.f32 %f33, %f29, %f5;
    fma.rn.f32 %f33, %f30, %f6, %f33;
    fma.rn.f32 %f33, %f31, %f7, %f33;
    fma.rn.f32 %f33, %f32, %f8, %f33;
    fma.rn.f32 %f3, %f33, %f24, %f3;
    mul.f32 %f34, %f29, %f9;
    fma.rn.f32 %f34, %f30, %f10, %f34;
    fma.rn.f32 %f34, %f31, %f11, %f34;
    fma.rn.f32 %f34, %f32, %f12, %f34;
    fma.rn.f32 %f4, %f34, %f24, %f4;
    add.u32 %r12, %r12, 4;
    bra blk_loop;
blk_end:
    shfl.sync.down.b32 %f35, %f1, 16, 31, 4294967295;
    add.f32 %f1, %f1, %f35;
    shfl.sync.down.b32 %f36, %f2, 16, 31, 4294967295;
    add.f32 %f2, %f2, %f36;
    shfl.sync.down.b32 %f37, %f3, 16, 31, 4294967295;
    add.f32 %f3, %f3, %f37;
    shfl.sync.down.b32 %f38, %f4, 16, 31, 4294967295;
    add.f32 %f4, %f4, %f38;
    shfl.sync.down.b32 %f39, %f1, 8, 31, 4294967295;
    add.f32 %f1, %f1, %f39;
    shfl.sync.down.b32 %f40, %f2, 8, 31, 4294967295;
    add.f32 %f2, %f2, %f40;
    shfl.sync.down.b32 %f41, %f3, 8, 31, 4294967295;
    add.f32 %f3, %f3, %f41;
    shfl.sync.down.b32 %f42, %f4, 8, 31, 4294967295;
    add.f32 %f4, %f4, %f42;
    shfl.sync.down.b32 %f43, %f1, 4, 31, 4294967295;
    add.f32 %f1, %f1, %f43;
    shfl.sync.down.b32 %f44, %f2, 4, 31, 4294967295;
    add.f32 %f2, %f2, %f44;
    shfl.sync.down.b32 %f45, %f3, 4, 31, 4294967295;
    add.f32 %f3, %f3, %f45;
    shfl.sync.down.b32 %f46, %f4, 4, 31, 4294967295;
    add.f32 %f4, %f4, %f46;
    shfl.sync.down.b32 %f47, %f1, 2, 31, 4294967295;
    add.f32 %f1, %f1, %f47;
    shfl.sync.down.b32 %f48, %f2, 2, 31, 4294967295;
    add.f32 %f2, %f2, %f48;
    shfl.sync.down.b32 %f49, %f3, 2, 31, 4294967295;
    add.f32 %f3, %f3, %f49;
    shfl.sync.down.b32 %f50, %f4, 2, 31, 4294967295;
    add.f32 %f4, %f4, %f50;
    shfl.sync.down.b32 %f51, %f1, 1, 31, 4294967295;
    add.f32 %f1, %f1, %f51;
    shfl.sync.down.b32 %f52, %f2, 1, 31, 4294967295;
    add.f32 %f2, %f2, %f52;
    shfl.sync.down.b32 %f53, %f3, 1, 31, 4294967295;
    add.f32 %f3, %f3, %f53;
    shfl.sync.down.b32 %f54, %f4, 1, 31, 4294967295;
    add.f32 %f4, %f4, %f54;
    mov.u32 %r47, 1;
    setp.lt.u32 %p2, %r1, %r47;
    @!%p2 bra exit;
    neg.f32 %f55, %f1;
    mov.f32 %f56, 0F3FB8AA3B;
    mul.f32 %f57, %f55, %f56;
    ex2.approx.f32 %f58, %f57;
    mov.f32 %f59, 0F3F800000;
    add.f32 %f60, %f59, %f58;
    div.rn.f32 %f61, %f59, %f60;
    mul.f32 %f62, %f1, %f61;
    mul.f32 %f63, %f62, %f3;
    neg.f32 %f64, %f2;
    mov.f32 %f65, 0F3FB8AA3B;
    mul.f32 %f66, %f64, %f65;
    ex2.approx.f32 %f67, %f66;
    mov.f32 %f68, 0F3F800000;
    add.f32 %f69, %f68, %f67;
    div.rn.f32 %f70, %f68, %f69;
    mul.f32 %f71, %f2, %f70;
    mul.f32 %f72, %f71, %f4;
    mul.wide.u32 %rd21, %r0, 4;
    add.u64 %rd22, %rd4, %rd21;
    add.u64 %rd23, %rd5, %rd21;
    st.global.f32 [%rd22], %f63;
    st.global.f32 [%rd23], %f72;
exit:
    ret;
}

"##;

#[rustfmt::skip]
const EXPECTED_INIT_STREAMS_PTX: &str = r##"// Generated by trueno-gpu
// Pure Rust PTX generation - no external dependencies

.version 8.0
.target sm_70
.address_size 64

.visible .entry qwen4_init_streams(
    .param .u64 emb_ptr,
    .param .u64 streams_ptr
) {
    .reg .f32  %f<1>;
    .reg .pred  %p<1>;
    .reg .u32  %r<7>;
    .reg .u64  %rd<6>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.lo.u32 %r2, %r0, 256;
    add.u32 %r3, %r2, %r1;
    mov.u32 %r4, 292;
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra exit;
    mov.u32 %r5, 73;
    rem.u32 %r6, %r3, %r5;
    ld.param.u64 %rd0, [emb_ptr];
    ld.param.u64 %rd1, [streams_ptr];
    mul.wide.u32 %rd2, %r6, 4;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd2;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    st.global.f32 [%rd5], %f0;
exit:
    ret;
}

"##;
