use super::*;

#[test]
fn qwen4_shexp_b2_and_init_streams_ptx_contract() {
    let s = Qwen4SharedExpGateUpSwiglu2Kernel::new(2048, 512);
    assert_eq!(s.name(), "qwen4_shexp_gate_up_swiglu2_q8_0");
    assert_eq!(s.grid(), (512, 1, 1));
    assert_eq!(s.block(), (32, 1, 1));
    assert!(s
        .emit_ptx()
        .contains(".entry qwen4_shexp_gate_up_swiglu2_q8_0"));

    let i = Qwen4InitStreamsKernel::new(4, 2048);
    assert_eq!(i.name(), "qwen4_init_streams");
    assert_eq!(i.grid(), (32, 1, 1));
    assert_eq!(i.block(), (256, 1, 1));
    assert!(i.emit_ptx().contains(".entry qwen4_init_streams"));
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
    let _ = Qwen4SharedExpGateUpSwiglu2Kernel::new(4_042_322_208, 1);
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn init_streams_refuses_zero_c() {
    let _ = Qwen4InitStreamsKernel::new(0, 64);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn init_streams_refuses_overflow() {
    let _ = Qwen4InitStreamsKernel::new(1 << 17, 1 << 16);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU"]
fn qwen4_shexp_b2_and_init_streams_match_cpu_reference() {
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use std::ffi::c_void;

    let ctx = CudaContext::new(0).expect("CUDA GPU required");
    let stream = CudaStream::new(&ctx).expect("stream");

    // 1. Qwen4SharedExpGateUpSwiglu2Kernel parity (k=160 non-multiple-of-128, n=17 odd)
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

    // 2. Qwen4InitStreamsKernel parity (c=4, h=73 -> non-multiple of 256)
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
