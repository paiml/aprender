//! Each GPU kernel against a simple version on the CPU, with odd sizes, empty input
//! and NaN. Needs a CUDA GPU:
//!
//! ```text
//! cargo test -p aprender-gpu --features cuda --test kernel_reference_gpu -- --ignored
//! ```
//!
//! Every input stands before a run of NaN, so a read past the end shows in the
//! output; every output stands before guard values, so a write past the end shows.
//! A failure prints the case, the element, and both outputs.
//!
//! The kernels this file covers are named in the `covers:` lines; `kernel_inventory`
//! (aprender-contracts) reads them.
#![cfg(feature = "cuda")]
#![allow(clippy::unwrap_used)]

use std::ffi::c_void;
use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use trueno_gpu::kernels::*;
use trueno_gpu::memory::resident::GpuResidentTensor;

const GUARD: usize = 64;
const SENTINEL: f32 = 12345.5;

enum Arg<'a> {
    In(&'a [f32]),
    Bytes(&'a [u8]),
    Out(usize),
    U32(u32),
    F32(f32),
}

/// Launch the kernel once and give back each `Out` argument, `len` elements long.
fn run(
    k: &dyn Kernel,
    grid: (u32, u32),
    block: (u32, u32),
    shared_mem: u32,
    args: &[Arg<'_>],
) -> Result<Vec<Vec<f32>>, String> {
    let e = |what: &str, err: &dyn std::fmt::Display| format!("{what}: {err}");
    let ctx = CudaContext::new(0).map_err(|x| e("context", &x))?;
    let stream = CudaStream::new(&ctx).map_err(|x| e("stream", &x))?;
    let mut module = CudaModule::from_ptx(&ctx, &k.emit_ptx()).map_err(|x| e("PTX", &x))?;

    let mut floats = Vec::new();
    let mut bytes = Vec::new();
    let mut outs = Vec::new();
    // Each argument is eight bytes here; the kernel reads as many as its type has.
    let mut values = Vec::with_capacity(args.len());
    for arg in args {
        values.push(match arg {
            Arg::In(data) => {
                let mut padded = data.to_vec();
                padded.resize(data.len() + GUARD, f32::NAN);
                let buf = GpuBuffer::from_host(&ctx, &padded).map_err(|x| e("input", &x))?;
                let ptr = buf.as_ptr();
                floats.push(buf);
                ptr
            }
            Arg::Bytes(data) => {
                let mut padded = data.to_vec();
                padded.resize(data.len() + GUARD, 0);
                let buf = GpuBuffer::from_host(&ctx, &padded).map_err(|x| e("weights", &x))?;
                let ptr = buf.as_ptr();
                bytes.push(buf);
                ptr
            }
            Arg::Out(len) => {
                let buf = GpuBuffer::from_host(&ctx, &vec![SENTINEL; len + GUARD])
                    .map_err(|x| e("output", &x))?;
                let ptr = buf.as_ptr();
                outs.push((buf, *len));
                ptr
            }
            Arg::U32(v) => u64::from(*v),
            Arg::F32(v) => u64::from(v.to_bits()),
        });
    }
    let mut pointers: Vec<*mut c_void> = values
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let config = LaunchConfig {
        grid: (grid.0.max(1), grid.1.max(1), 1),
        block: (block.0, block.1, 1),
        shared_mem,
    };
    // SAFETY: the pointers and values live until `synchronize`, and match the parameters.
    unsafe { stream.launch_kernel(&mut module, k.name(), &config, &mut pointers) }
        .map_err(|x| e("launch", &x))?;
    stream.synchronize().map_err(|x| e("synchronize", &x))?;

    let mut results = Vec::new();
    for (buf, len) in outs {
        let mut host = vec![0.0f32; len + GUARD];
        buf.copy_to_host(&mut host)
            .map_err(|x| e("copy back", &x))?;
        if let Some(i) = host[len..].iter().position(|&v| v != SENTINEL) {
            return Err(format!("wrote past the end: element {} of {len}", len + i));
        }
        host.truncate(len);
        results.push(host);
    }
    Ok(results)
}

/// The failed cases of one test.
#[derive(Default)]
struct Report {
    cases: usize,
    failed: Vec<String>,
}

impl Report {
    /// `tol` is relative to the larger of 1 and the simple value. NaN must meet NaN.
    fn check(&mut self, case: &str, got: Result<Vec<f32>, String>, want: &[f32], tol: f32) {
        self.cases += 1;
        let got = match got {
            Ok(got) => got,
            Err(err) => return self.failed.push(format!("{case}: {err}")),
        };
        if got.len() != want.len() {
            return self.failed.push(format!(
                "{case}: {} elements, simple version {}",
                got.len(),
                want.len()
            ));
        }
        let differs = |(g, w): (&f32, &f32)| {
            !(g.to_bits() == w.to_bits()
                || (g.is_nan() && w.is_nan())
                || (g - w).abs() <= tol * w.abs().max(1.0))
        };
        let bad: Vec<usize> = (0..got.len())
            .filter(|&i| differs((&got[i], &want[i])))
            .collect();
        if let Some(&i) = bad.first() {
            self.failed.push(format!(
                "{case}: element {i}: simple version {}, kernel {} ({} of {} differ)",
                want[i],
                got[i],
                bad.len(),
                got.len()
            ));
        }
    }

    fn done(self) {
        assert!(self.cases > 0, "no case ran");
        assert!(
            self.failed.is_empty(),
            "{} of {} cases differ:\n{}",
            self.failed.len(),
            self.cases,
            self.failed[..self.failed.len().min(12)].join("\n")
        );
    }
}

/// Plain values in [-4, 4], no zero, the same for every run.
fn plain(n: usize, salt: u64) -> Vec<f32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ salt;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = (s % 8000) as f32 / 1000.0 - 4.0;
            if v == 0.0 {
                0.5
            } else {
                v
            }
        })
        .collect()
}

/// The plain input, then a NaN at the first, a middle and the last place, then only NaN.
fn inputs(n: usize, salt: u64) -> Vec<(String, Vec<f32>)> {
    let mut all = vec![("plain".to_string(), plain(n, salt))];
    if n == 0 {
        return all;
    }
    let mut places = vec![0, n / 2, n - 1];
    places.dedup();
    for at in places {
        let mut v = plain(n, salt);
        v[at] = f32::NAN;
        all.push((format!("NaN at {at}"), v));
    }
    all.push(("all NaN".to_string(), vec![f32::NAN; n]));
    all
}

/// Each input of `inputs` in `a` once and in `b` once.
fn pairs(n: usize, m: usize) -> Vec<(String, Vec<f32>, Vec<f32>)> {
    let (pa, pb) = (plain(n, 1), plain(m, 2));
    let mut all: Vec<_> = inputs(n, 1)
        .into_iter()
        .map(|(w, a)| (format!("a {w}"), a, pb.clone()))
        .collect();
    all.extend(
        inputs(m, 2)
            .into_iter()
            .map(|(w, b)| (format!("b {w}"), pa.clone(), b)),
    );
    all
}

const SIZES: &[usize] = &[0, 1, 3, 31, 33, 255, 257, 1023];

fn one(out: Result<Vec<Vec<f32>>, String>) -> Result<Vec<f32>, String> {
    out.map(|mut v| v.swap_remove(0))
}

// ---- element by element: block 256, one thread for each element ----

fn unary_kernel(make: impl Fn(u32) -> Box<dyn Kernel>, simple: fn(f32) -> f32, tol: f32) {
    let mut r = Report::default();
    for &n in SIZES {
        for (what, x) in inputs(n, 1) {
            let want: Vec<f32> = x.iter().map(|&v| simple(v)).collect();
            let got = run(
                make(n as u32).as_ref(),
                (n.div_ceil(256) as u32, 1),
                (256, 1),
                0,
                &[Arg::In(&x), Arg::Out(n), Arg::U32(n as u32)],
            );
            r.check(&format!("n={n}, {what}"), one(got), &want, tol);
        }
    }
    r.done();
}

/// `rows` sequences of `n` elements; 1 means the kernel without a batch.
fn binary_kernel(
    make: impl Fn(u32, u32) -> Box<dyn Kernel>,
    rows: usize,
    simple: fn(f32, f32) -> f32,
    tol: f32,
) {
    let mut r = Report::default();
    for &n in SIZES {
        let len = n * rows;
        for (what, a, b) in pairs(len, len) {
            let want: Vec<f32> = a.iter().zip(&b).map(|(&a, &b)| simple(a, b)).collect();
            let got = run(
                make(n as u32, rows as u32).as_ref(),
                (n.div_ceil(256) as u32, rows as u32),
                (256, 1),
                0,
                &[Arg::In(&a), Arg::In(&b), Arg::Out(len), Arg::U32(n as u32)],
            );
            r.check(&format!("rows={rows}, n={n}, {what}"), one(got), &want, tol);
        }
    }
    r.done();
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// covers: ptx: ResidualAddKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn residual_add() {
    binary_kernel(
        |n, _| Box::new(ResidualAddKernel::new(n)),
        1,
        |a, b| a + b,
        0.0,
    );
}

// covers: ptx: BatchedResidualAddKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn batched_residual_add() {
    binary_kernel(
        |n, m| Box::new(BatchedResidualAddKernel::new(n, m)),
        3,
        |a, b| a + b,
        0.0,
    );
}

// covers: ptx: ElementwiseMulKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn elementwise_mul() {
    binary_kernel(
        |n, _| Box::new(ElementwiseMulKernel::new(n)),
        1,
        |a, b| a * b,
        0.0,
    );
}

// covers: ptx: FusedSwigluKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn fused_swiglu() {
    binary_kernel(
        |n, _| Box::new(FusedSwigluKernel::new(n)),
        1,
        |gate, up| silu(gate) * up,
        1e-5,
    );
}

// covers: ptx: BatchedSwigluKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn batched_swiglu() {
    binary_kernel(
        |n, m| Box::new(BatchedSwigluKernel::new(n, m)),
        3,
        |gate, up| silu(gate) * up,
        1e-5,
    );
}

// covers: ptx: ReluKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn relu() {
    // As the scalar CPU kernel does it: NaN is not above zero, so it becomes 0.
    unary_kernel(
        |n| Box::new(ReluKernel::new(n)),
        |x| if x > 0.0 { x } else { 0.0 },
        0.0,
    );
}

// covers: ptx: SiluKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn silu_kernel() {
    unary_kernel(|n| Box::new(SiluKernel::new(n)), silu, 1e-5);
}

// covers: ptx: GeluKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn gelu() {
    let tanh_form = |x: f32| 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh());
    unary_kernel(|n| Box::new(GeluKernel::new(n)), tanh_form, 1e-5);
}

// covers: ptx: ScaleKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn scale() {
    let mut r = Report::default();
    for &n in SIZES {
        for (what, x) in inputs(n, 1) {
            for s in [1.5f32, f32::NAN] {
                let want: Vec<f32> = x.iter().map(|&v| v * s).collect();
                let got = run(
                    &ScaleKernel::new(n as u32),
                    (n.div_ceil(256) as u32, 1),
                    (256, 1),
                    0,
                    &[Arg::In(&x), Arg::Out(n), Arg::F32(s), Arg::U32(n as u32)],
                );
                r.check(&format!("n={n}, {what}, scale {s}"), one(got), &want, 0.0);
            }
        }
    }
    r.done();
}

// ---- softmax: one block for each row ----

fn softmax_rows(x: &[f32], len: usize) -> Vec<f32> {
    x.chunks(len.max(1))
        .flat_map(|row| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
            row.iter().map(move |v| (v - max).exp() / sum)
        })
        .collect()
}

/// The softmax kernels differ in the block size and in whether they take a row count.
fn softmax_kernel(
    make: impl Fn(u32, u32) -> Box<dyn Kernel>,
    threads: u32,
    takes_rows: bool,
    shapes: &[(usize, usize)],
) {
    let mut r = Report::default();
    for &(rows, len) in shapes {
        for (what, x) in inputs(rows * len, 1) {
            let mut args = vec![Arg::In(&x), Arg::Out(rows * len)];
            if takes_rows {
                args.push(Arg::U32(rows as u32));
            }
            args.push(Arg::U32(len as u32));
            let got = run(
                make(rows as u32, len as u32).as_ref(),
                (rows as u32, 1),
                (threads, 1),
                72,
                &args,
            );
            let case = format!("rows={rows}, length={len}, {what}");
            r.check(&case, one(got), &softmax_rows(&x, len), 1e-5);
        }
    }
    r.done();
}

// covers: ptx: SoftmaxKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn softmax_one_warp() {
    // The kernel says a row fits in one warp: lengths up to 32.
    softmax_kernel(
        |_, len| Box::new(SoftmaxKernel::new(len)),
        32,
        false,
        &[(1, 0), (3, 1), (3, 3), (3, 17), (3, 31), (3, 32)],
    );
}

const LONG_SHAPES: &[(usize, usize)] = &[
    (0, 33),
    (1, 0),
    (3, 1),
    (3, 3),
    (3, 31),
    (3, 33),
    (3, 255),
    (3, 257),
    (2, 1001),
];

// covers: ptx: BatchedSoftmaxKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn batched_softmax() {
    softmax_kernel(
        |rows, len| Box::new(BatchedSoftmaxKernel::new(rows, len)),
        32,
        true,
        LONG_SHAPES,
    );
}

// covers: ptx: LongRowSoftmaxKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn long_row_softmax() {
    softmax_kernel(
        |_, len| Box::new(LongRowSoftmaxKernel::new(len)),
        256,
        false,
        // It takes no row count, so "no rows" cannot be asked of it.
        &LONG_SHAPES[1..],
    );
}

// ---- RMSNorm of one row ----

fn rmsnorm_row(x: &[f32], gamma: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + 1e-5).sqrt();
    x.iter().zip(gamma).map(|(v, g)| v * inv * g).collect()
}

fn rmsnorm_kernel(make: impl Fn(u32) -> Box<dyn Kernel>, threads: u32, shared: u32) {
    let mut r = Report::default();
    for &n in SIZES {
        for (what, x, gamma) in pairs(n, n) {
            let got = run(
                make(n as u32).as_ref(),
                (1, 1),
                (threads, 1),
                shared,
                &[Arg::In(&x), Arg::Out(n), Arg::In(&gamma)],
            );
            r.check(
                &format!("n={n}, {what}"),
                one(got),
                &rmsnorm_row(&x, &gamma),
                1e-4,
            );
        }
    }
    r.done();
}

// covers: ptx: RmsNormKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn rmsnorm() {
    rmsnorm_kernel(|n| Box::new(RmsNormKernel::new(n)), 32, 0);
}

// covers: ptx: VectorizedRmsNormKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn vectorized_rmsnorm() {
    rmsnorm_kernel(|n| Box::new(VectorizedRmsNormKernel::new(n)), 256, 32);
}

// ---- matrix times vector ----

/// `a` holds `n` rows of `k`.
fn gemv_rows(a: &[f32], x: &[f32], k: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (0..k).map(|j| a[i * k + j] * x[j]).sum())
        .collect()
}

/// `a` holds `k` rows of `n`; the vector picks the rows.
fn gemv_columns(a: &[f32], x: &[f32], k: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|j| (0..k).map(|i| x[i] * a[i * n + j]).sum())
        .collect()
}

fn gemv_kernel(
    make: impl Fn(u32, u32) -> Box<dyn Kernel>,
    simple: fn(&[f32], &[f32], usize, usize) -> Vec<f32>,
    grid: fn(usize) -> usize,
    threads: u32,
    shared: u32,
    shapes: &[(usize, usize)],
) {
    let mut r = Report::default();
    for &(k, n) in shapes {
        for (what, x, a) in pairs(k, k * n) {
            let got = run(
                make(k as u32, n as u32).as_ref(),
                (grid(n) as u32, 1),
                (threads, 1),
                shared,
                &[
                    Arg::Out(n),
                    Arg::In(&a),
                    Arg::In(&x),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                ],
            );
            let case = format!(
                "k={k}, n={n}, {}",
                what.replace("a ", "x ").replace("b ", "A ")
            );
            r.check(&case, one(got), &simple(&a, &x, k, n), 1e-4);
        }
    }
    r.done();
}

// covers: ptx: GemvKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn gemv() {
    gemv_kernel(
        |k, n| Box::new(GemvKernel::new(k, n)),
        gemv_rows,
        |n| n,
        32,
        0,
        &[
            (0, 3),
            (3, 0),
            (1, 1),
            (3, 5),
            (31, 3),
            (33, 17),
            (257, 3),
            (1001, 5),
        ],
    );
}

// covers: ptx: CoalescedGemvKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn coalesced_gemv() {
    gemv_kernel(
        |k, n| Box::new(CoalescedGemvKernel::new(k, n)),
        gemv_columns,
        |n| n.div_ceil(256),
        256,
        1024,
        &[
            (0, 3),
            (3, 0),
            (1, 1),
            (3, 5),
            (31, 3),
            (33, 257),
            (257, 3),
            (1001, 255),
        ],
    );
}

// ---- matrix times matrix ----

fn product(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    c
}

fn gemm_kernel(make: impl Fn(u32, u32, u32) -> GemmKernel, shared: u32) {
    let mut r = Report::default();
    // (m, n, k)
    for (m, n, k) in [
        (0, 3, 3),
        (3, 0, 3),
        (3, 3, 0),
        (1, 1, 1),
        (3, 5, 7),
        (17, 31, 33),
        (33, 17, 5),
    ] {
        for (what, a, b) in pairs(m * k, k * n) {
            let got = run(
                &make(m as u32, n as u32, k as u32),
                (n.div_ceil(16) as u32, m.div_ceil(16) as u32),
                (16, 16),
                shared,
                &[
                    Arg::In(&a),
                    Arg::In(&b),
                    Arg::Out(m * n),
                    Arg::U32(m as u32),
                    Arg::U32(n as u32),
                    Arg::U32(k as u32),
                ],
            );
            let case = format!("m={m}, n={n}, k={k}, {what}");
            r.check(&case, one(got), &product(&a, &b, m, n, k), 1e-4);
        }
    }
    r.done();
}

// `GemmKernel` has one type for five variants. The three with f32 arithmetic run here;
// the half-precision one runs through the public `matmul` below.
// covers: ptx: GemmKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn gemm_naive() {
    gemm_kernel(GemmKernel::naive, 0);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn gemm_tiled() {
    gemm_kernel(|m, n, k| GemmKernel::tiled(m, n, k, 16), 16 * 16 * 4 * 2);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn gemm_tiled_unrolled() {
    gemm_kernel(
        |m, n, k| GemmKernel::tiled_unrolled(m, n, k, 16),
        16 * 16 * 4 * 2,
    );
}

/// The public product. From 64 in every dimension it takes the half-precision kernel,
/// which is written for multiples of 16.
#[test]
#[ignore = "requires CUDA GPU"]
fn resident_matmul() {
    let ctx = CudaContext::new(0).expect("CUDA GPU");
    let mut r = Report::default();
    for (m, n, k) in [
        (64, 64, 64),
        (64, 64, 80),
        (65, 64, 64),
        (64, 65, 64),
        (64, 64, 65),
    ] {
        for (what, a, b) in pairs(m * k, k * n) {
            let got = (|| {
                let ga = GpuResidentTensor::from_host(&ctx, &a)?;
                let gb = GpuResidentTensor::from_host(&ctx, &b)?;
                ga.matmul(&ctx, &gb, m as u32, n as u32, k as u32)?
                    .to_host()
            })();
            let got = got.map_err(|x| x.to_string());
            let case = format!("m={m}, n={n}, k={k}, {what}");
            r.check(&case, got, &product(&a, &b, m, n, k), 1e-2);
        }
    }
    r.done();
}

// ---- 4-bit matrix times vector (GGUF Q4_K) ----

/// Blocks of 144 bytes: two f16 (step and minimum), 12 scale bytes, 128 bytes of nibbles.
/// `nan_block` gets a NaN step.
fn q4k_weights(blocks: usize, nan_block: Option<usize>) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks * 144);
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    for block in 0..blocks {
        // f16: 2^-8 and 2^-6; 0x7E00 is NaN.
        let step: u16 = if nan_block == Some(block) {
            0x7E00
        } else {
            0x1C00
        };
        out.extend_from_slice(&step.to_le_bytes());
        out.extend_from_slice(&0x2400u16.to_le_bytes());
        for _ in 0..140 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push((s >> 24) as u8);
        }
    }
    out
}

fn half(bits: u16) -> f32 {
    match bits {
        0x1C00 => 1.0 / 256.0,
        0x2400 => 1.0 / 64.0,
        _ => f32::NAN,
    }
}

/// The 256 values of one block, as llama.cpp's `dequantize_row_q4_K` computes them.
fn q4k_values(block: &[u8]) -> [f32; 256] {
    let step = half(u16::from_le_bytes([block[0], block[1]]));
    let min = half(u16::from_le_bytes([block[2], block[3]]));
    let q = &block[4..16];
    let scale_min = |j: usize| {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    };
    let mut out = [0.0f32; 256];
    for pair in 0..4 {
        let nibbles = &block[16 + 32 * pair..48 + 32 * pair];
        for half_block in 0..2 {
            let (sc, m) = scale_min(2 * pair + half_block);
            for l in 0..32 {
                let v = (nibbles[l] >> (4 * half_block)) & 0xF;
                out[64 * pair + 32 * half_block + l] =
                    step * f32::from(sc) * f32::from(v) - min * f32::from(m);
            }
        }
    }
    out
}

/// The launches are those of the serving code: `n` blocks of 32 threads for the basic
/// kernel, `ceil(n / 4)` blocks of 128 for the tiled ones. `k` is a multiple of 256.
fn q4k_kernel(make: impl Fn(u32, u32) -> Box<dyn Kernel>, per_block: usize, threads: u32) {
    let mut r = Report::default();
    for (k, n) in [(256, 0), (256, 1), (256, 3), (256, 5), (768, 7), (512, 33)] {
        let supers = k / 256;
        let mut cases: Vec<_> = inputs(k, 1)
            .into_iter()
            .map(|(w, x)| (format!("x {w}"), x, None))
            .collect();
        if n > 0 {
            let last = supers * n - 1;
            cases.push(("NaN step in the last block".into(), plain(k, 1), Some(last)));
        }
        for (what, x, nan_block) in cases {
            let w = q4k_weights(supers * n, nan_block);
            let dense: Vec<f32> = w.chunks(144).flat_map(q4k_values).collect();
            let got = run(
                make(k as u32, n as u32).as_ref(),
                (n.div_ceil(per_block) as u32, 1),
                (threads, 1),
                0,
                &[
                    Arg::Out(n),
                    Arg::Bytes(&w),
                    Arg::In(&x),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                ],
            );
            let case = format!("k={k}, n={n}, {what}");
            r.check(&case, one(got), &gemv_rows(&dense, &x, k, n), 1e-3);
        }
    }
    r.done();
}

// covers: ptx: Q4KGemvKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn q4k_gemv() {
    q4k_kernel(|k, n| Box::new(Q4KGemvKernel::new(k, n)), 1, 32);
}

// covers: ptx: TiledQ4KGemvKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn tiled_q4k_gemv() {
    q4k_kernel(
        |k, n| Box::new(TiledQ4KGemvKernel::new(k, n).with_outputs_per_block(4)),
        4,
        128,
    );
}

// covers: ptx: ChunkedTiledQ4KGemvKernel
#[test]
#[ignore = "requires CUDA GPU"]
fn chunked_tiled_q4k_gemv() {
    q4k_kernel(
        |k, n| Box::new(ChunkedTiledQ4KGemvKernel::new(k, n).with_outputs_per_block(4)),
        4,
        128,
    );
}
