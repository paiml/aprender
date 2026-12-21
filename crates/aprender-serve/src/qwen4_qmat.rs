//! Matrix-vector products over stored GGUF tensor bytes (QWEN4-001, #8079 S3a).
//!
//! A [`QMat`] borrows the bytes of one matrix exactly as
//! [`crate::gguf::qwen4_split_reader`] describes and reads them, and multiplies
//! it by an `f32` vector without dequantizing the whole tensor: at most one row
//! per worker is decoded at a time. A [`QExperts`] borrows a merged 3-D expert
//! tensor and hands out one expert's matrix by byte offset, without a copy.
//!
//! Layout is row-major (LAYOUT-001): dims are outermost first, so a matrix is
//! `[rows, cols]` and merged experts are `[experts, rows, cols]`. Storage is
//! `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL` or `IQ4_XS`;
//! every other ggml type is refused by name.
//! The decoding and the `Q4_K` product are the existing kernels of
//! [`crate::quantize`] and [`crate::inference`]. Activations stay `f32`.

use crate::gguf::ggml_type_table;
use crate::gguf::qwen4_split_reader::tensor_byte_len;
use crate::inference::simd_bf16_to_f32;
use crate::quantize::dequant::{dequantize_q4_k_into, dequantize_q8_0_into};
use crate::quantize::iq4_nl::dequantize_iq4_nl;
use crate::quantize::{
    dequantize_f16, dequantize_iq4_xs, dequantize_q5_k, dequantize_q6_k,
    fused_q4k_parallel_matvec_f32_into, fused_q5k_parallel_matvec_into,
    fused_q6k_parallel_matvec_into,
};
use crate::qwen4_exp_attn::OpResult;
use rayon::prelude::*;
use std::ops::Range;

/// Zero-allocation SIMD dot product matching `trueno::Vector::from_slice(a).dot(&Vector::from_slice(b))`.
/// Caller must pass `backend = trueno::select_best_available_backend()`.
fn dot_f32_simd(name: &str, backend: trueno::Backend, a: &[f32], b: &[f32]) -> OpResult<f32> {
    use trueno::backends::{scalar::ScalarBackend, VectorBackend};
    if a.len() != b.len() {
        return Err(format!(
            "{name}: dot length mismatch: {} vs {}",
            a.len(),
            b.len()
        ));
    }
    // SAFETY: `backend` is returned by `trueno::select_best_available_backend()` (CPU feature
    // checked) and `a.len() == b.len()` is checked above.
    Ok(unsafe {
        match backend {
            #[cfg(target_arch = "x86_64")]
            trueno::Backend::AVX512 => trueno::backends::avx512::Avx512Backend::dot(a, b),
            #[cfg(target_arch = "x86_64")]
            trueno::Backend::AVX2 => trueno::backends::avx2::Avx2Backend::dot(a, b),
            #[cfg(target_arch = "x86_64")]
            trueno::Backend::SSE2 | trueno::Backend::AVX => {
                trueno::backends::sse2::Sse2Backend::dot(a, b)
            },
            #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
            trueno::Backend::NEON => trueno::backends::neon::NeonBackend::dot(a, b),
            #[cfg(target_arch = "wasm32")]
            trueno::Backend::WasmSIMD => trueno::backends::wasm::WasmBackend::dot(a, b),
            _ => ScalarBackend::dot(a, b),
        }
    })
}

/// The storage types a [`QMat`] can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dtype {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    Iq4Xs,
}

impl Dtype {
    fn from_ggml(name: &str, qtype: u32) -> OpResult<Self> {
        let Some(traits) = ggml_type_table::traits(qtype) else {
            return Err(format!("{name}: unknown ggml type id {qtype}"));
        };
        match traits.name {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "Q8_0" => Ok(Self::Q8_0),
            "Q4_K" => Ok(Self::Q4K),
            "Q5_K" => Ok(Self::Q5K),
            "Q6_K" => Ok(Self::Q6K),
            "IQ4_NL" => Ok(Self::Iq4Nl),
            "IQ4_XS" => Ok(Self::Iq4Xs),
            other => Err(format!(
                "{name}: dtype {other} is not one of F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS"
            )),
        }
    }

    /// Decode one stored row into `out`, whose length is the row's columns.
    fn decode(self, name: &str, row: &[u8], out: &mut [f32]) -> OpResult<()> {
        let copy_vec = |vals: Vec<f32>, dst: &mut [f32]| -> OpResult<()> {
            if vals.len() != dst.len() {
                return Err(format!(
                    "{name}: decoded {} values, expected {}",
                    vals.len(),
                    dst.len()
                ));
            }
            dst.copy_from_slice(&vals);
            Ok(())
        };
        match self {
            Self::F32 => {
                for (o, b) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*b);
                }
            },
            Self::F16 => copy_vec(
                dequantize_f16(row).map_err(|e| format!("{name}: {e}"))?,
                out,
            )?,
            Self::Bf16 => copy_vec(simd_bf16_to_f32(row), out)?,
            Self::Q8_0 => dequantize_q8_0_into(row, out).map_err(|e| format!("{name}: {e}"))?,
            Self::Q4K => dequantize_q4_k_into(row, out).map_err(|e| format!("{name}: {e}"))?,
            Self::Q5K => copy_vec(
                dequantize_q5_k(row).map_err(|e| format!("{name}: {e}"))?,
                out,
            )?,
            Self::Q6K => copy_vec(
                dequantize_q6_k(row).map_err(|e| format!("{name}: {e}"))?,
                out,
            )?,
            Self::Iq4Nl => {
                copy_vec(
                    dequantize_iq4_nl(row).map_err(|e| format!("{name}: {e}"))?,
                    out,
                )?;
            },
            Self::Iq4Xs => {
                copy_vec(
                    dequantize_iq4_xs(row).map_err(|e| format!("{name}: {e}"))?,
                    out,
                )?;
            },
        }
        Ok(())
    }
}

fn to_usize(name: &str, dim: u64) -> OpResult<usize> {
    usize::try_from(dim).map_err(|_| format!("{name}: dim {dim} exceeds usize"))
}

/// A row-major matrix over borrowed, still-encoded tensor bytes.
#[derive(Debug, Clone, Copy)]
pub struct QMat<'a> {
    name: &'a str,
    dtype: Dtype,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    bytes: &'a [u8],
}

impl<'a> QMat<'a> {
    /// A matrix over `bytes`, with dims `[rows, cols]`, or `[cols]` for one row.
    /// `name` is the tensor name every refusal carries.
    ///
    /// # Errors
    /// Refuses a dtype other than `F32`/`BF16`/`Q8_0`/`Q4_K`, any other number of
    /// dims, a zero dim, a `cols` that is not whole blocks, and a byte length
    /// other than exactly what the dims need.
    pub fn new(name: &'a str, qtype: u32, dims: &[u64], bytes: &'a [u8]) -> OpResult<Self> {
        let dtype = Dtype::from_ggml(name, qtype)?;
        let (rows, cols) = match *dims {
            [cols] => (1, cols),
            [rows, cols] => (rows, cols),
            _ => return Err(format!("{name}: dims {dims:?} are not [rows, cols]")),
        };
        // Refuses a zero dim, a row that is not whole blocks, and overflow.
        let want = tensor_byte_len(qtype, dims).map_err(|e| format!("{name}: {e}"))?;
        if u64::try_from(bytes.len()) != Ok(want) {
            return Err(format!(
                "{name}: {} bytes given, dims {dims:?} of {dtype:?} need {want}",
                bytes.len()
            ));
        }
        let (rows, cols) = (to_usize(name, rows)?, to_usize(name, cols)?);
        Ok(Self {
            name,
            dtype,
            rows,
            cols,
            row_bytes: bytes.len() / rows,
            bytes,
        })
    }

    /// Rows: the length of a [`Self::matvec`] output.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns: the length of a [`Self::matvec`] input and of a [`Self::row`].
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The rows in `range` as their own matrix, without a copy.
    ///
    /// # Errors
    /// Refuses an empty range and one that ends past the last row.
    pub fn rows_range(&self, range: Range<usize>) -> OpResult<Self> {
        if range.start >= range.end || range.end > self.rows {
            return Err(format!(
                "{}: rows {range:?} are not inside 0..{}",
                self.name, self.rows
            ));
        }
        Ok(Self {
            rows: range.end - range.start,
            bytes: &self.bytes[range.start * self.row_bytes..range.end * self.row_bytes],
            ..*self
        })
    }

    /// Row `index`, decoded: an embedding lookup.
    ///
    /// # Errors
    /// Refuses an `index` past the last row.
    pub fn row(&self, index: usize) -> OpResult<Vec<f32>> {
        if index >= self.rows {
            return Err(format!(
                "{}: row {index} is not inside 0..{}",
                self.name, self.rows
            ));
        }
        let mut out = vec![0.0; self.cols];
        self.decode_row(index, &mut out).map(|()| out)
    }

    /// Alias for [`Self::row`]: dequantizes a single row `row < self.rows()` to `Vec<f32>`.
    ///
    /// # Errors
    /// Refuses a `row` past the last row.
    pub fn row_f32(&self, row: usize) -> OpResult<Vec<f32>> {
        self.row(row)
    }

    /// `self * x`, one value per row, rows in parallel.
    ///
    /// # Errors
    /// Refuses an `x` that is not [`Self::cols`] long.
    pub fn matvec(&self, x: &[f32]) -> OpResult<Vec<f32>> {
        if x.len() != self.cols {
            return Err(format!(
                "{}: vector of {} values, matrix has {} columns",
                self.name,
                x.len(),
                self.cols
            ));
        }
        let mut out = vec![0.0; self.rows];
        #[cfg(any(
            test,
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let run_earlier = true;
        #[cfg(test)]
        let run_earlier = run_earlier && !SKIP_WASM_IN_TEST.with(core::cell::Cell::get);
        #[cfg(any(test, target_arch = "aarch64"))]
        if run_earlier && Self::neon_iq4_enabled() {
            if let Some(res) = self.matvec_neon_iq4(x, &mut out) {
                return res.map(|()| out);
            }
        }
        if self.dtype == Dtype::Q4K {
            fused_q4k_parallel_matvec_f32_into(self.bytes, x, self.cols, self.rows, &mut out)
                .map_err(|e| format!("{}: {e}", self.name))?;
            return Ok(out);
        }
        #[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
        if run_earlier {
            if let Some(res) = self.matvec_wasm(x, &mut out) {
                return res.map(|()| out);
            }
        }
        if let Some(res) = self.matvec_fused_q5k_q6k(x, &mut out) {
            return res.map(|()| out);
        }
        let backend = trueno::select_best_available_backend();
        out.par_iter_mut()
            .with_min_len(16)
            .enumerate()
            .try_for_each_init(
                || vec![0.0; self.cols],
                |buf, (index, o)| {
                    self.decode_row(index, buf)?;
                    *o = dot_f32_simd(self.name, backend, x, buf)?;
                    Ok::<(), String>(())
                },
            )?;
        Ok(out)
    }

    /// Decode row `index`, which the caller has checked, into `out`.
    fn decode_row(&self, index: usize, out: &mut [f32]) -> OpResult<()> {
        let start = index * self.row_bytes;
        let row = &self.bytes[start..start + self.row_bytes];
        self.dtype.decode(self.name, row, out)
    }

    #[cfg(target_arch = "aarch64")]
    const fn neon_iq4_enabled() -> bool {
        true
    }
    #[cfg(all(test, not(target_arch = "aarch64")))]
    fn neon_iq4_enabled() -> bool {
        crate::quantize::neon_iq4xs_matvec4::tests::force_neon_iq4()
    }
    #[cfg(any(test, target_arch = "aarch64"))]
    pub(crate) const NEON_PAR_TILE_ROWS: usize = 64;

    #[cfg(any(test, target_arch = "aarch64"))]
    pub(crate) fn matvec_neon_tile(
        &self,
        bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> OpResult<()> {
        use crate::quantize::{
            neon_bf16_matvec4 as bf, neon_f16_matvec4 as f16n, neon_f32_matvec4 as f32n,
            neon_iq4nl_matvec4 as nl, neon_iq4xs_matvec4 as xs, neon_q4k_matvec4 as q4k,
            neon_q5k_matvec4 as q5k, neon_q6k_matvec4 as q6k, neon_q80_matvec4 as q80,
        };
        let d = (self.cols, out.len());
        let r = match self.dtype {
            Dtype::Bf16 => bf::bf16_f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::F16 => f16n::f16_f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::F32 => f32n::f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::Q8_0 => q80::q80_f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::Q4K => q4k::q4k_f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::Q5K => q5k::q5k_f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::Q6K => q6k::q6k_f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::Iq4Nl => nl::iq4nl_f32_matvec4_neon_into(bytes, x, d, out),
            Dtype::Iq4Xs => xs::iq4xs_f32_matvec4_neon_into(bytes, x, d, out),
        };
        r.map_err(|e| format!("{}: {e}", self.name))
    }

    #[cfg(any(test, target_arch = "aarch64"))]
    pub(crate) fn matvec_neon_iq4(&self, x: &[f32], out: &mut [f32]) -> Option<OpResult<()>> {
        self.matvec_neon_iq4_counted(x, out, None)
    }

    #[cfg(any(test, target_arch = "aarch64"))]
    pub(crate) fn matvec_neon_iq4_counted(
        &self,
        x: &[f32],
        out: &mut [f32],
        tile_counter: Option<&std::sync::atomic::AtomicUsize>,
    ) -> Option<OpResult<()>> {
        if self.rows <= Self::NEON_PAR_TILE_ROWS {
            return Some(self.matvec_neon_tile(self.bytes, x, out));
        }
        let tile_bytes = Self::NEON_PAR_TILE_ROWS * self.row_bytes;
        let res = out
            .par_chunks_mut(Self::NEON_PAR_TILE_ROWS)
            .enumerate()
            .try_for_each(|(ti, chunk)| {
                let start = ti * tile_bytes;
                let end = start + chunk.len() * self.row_bytes;
                if let Some(c) = tile_counter {
                    c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.matvec_neon_tile(&self.bytes[start..end], x, chunk)
            });
        Some(res)
    }

    pub(crate) fn matvec_fused_q5k_q6k(&self, x: &[f32], out: &mut [f32]) -> Option<OpResult<()>> {
        let r = match self.dtype {
            Dtype::Q5K => fused_q5k_parallel_matvec_into(self.bytes, x, self.cols, self.rows, out),
            Dtype::Q6K => fused_q6k_parallel_matvec_into(self.bytes, x, self.cols, self.rows, out),
            _ => return None,
        };
        #[cfg(test)]
        FUSED_K_CALLS.with(|c| c.set(c.get() + 1));
        Some(r.map_err(|e| format!("{}: {e}", self.name)))
    }

    #[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
    fn matvec_wasm(&self, x: &[f32], out: &mut [f32]) -> Option<OpResult<()>> {
        use crate::quantize as q;
        let (b, d) = (self.bytes, (self.cols, self.rows));
        let r = match self.dtype {
            Dtype::Bf16 => q::wasm_simd_bf16_matvec4::bf16_f32_matvec4_into(b, x, d, out),
            Dtype::F32 => q::wasm_simd_f32_matvec4::f32_matvec4_into(b, x, d, out),
            Dtype::F16 => q::wasm_simd_f16_matvec4::f16_f32_matvec4_into(b, x, d, out),
            Dtype::Q8_0 => q::wasm_simd_q80_f32_matvec4::q80_f32_matvec4_into(b, x, d, out),
            Dtype::Q5K => q::wasm_simd_q5k_matvec4::q5k_f32_matvec4_simd_into(b, x, d, out),
            Dtype::Q6K => q::wasm_simd_q6k_matvec4::q6k_f32_matvec4_simd_into(b, x, d, out),
            Dtype::Iq4Nl => q::wasm_simd_iq4nl_matvec4::iq4nl_f32_matvec4_into(b, x, d, out),
            Dtype::Iq4Xs => q::wasm_simd_iq4xs_matvec4::iq4xs_f32_matvec4_into(b, x, d, out),
            _ => return None,
        };
        Some(r.map_err(|e| format!("{}: {e}", self.name)))
    }
}

/// The matrices of a merged expert tensor `[experts, rows, cols]`.
#[derive(Debug, Clone, Copy)]
pub struct QExperts<'a> {
    all: QMat<'a>,
    experts: usize,
}

impl<'a> QExperts<'a> {
    /// The experts in `bytes`, with dims `[experts, rows, cols]`.
    ///
    /// # Errors
    /// As [`QMat::new`], but for anything other than three dims.
    pub fn new(name: &'a str, qtype: u32, dims: &[u64], bytes: &'a [u8]) -> OpResult<Self> {
        let [experts, rows, cols] = *dims else {
            return Err(format!(
                "{name}: dims {dims:?} are not [experts, rows, cols]"
            ));
        };
        let total_rows = experts
            .checked_mul(rows)
            .ok_or_else(|| format!("{name}: QExperts row count overflow ({experts} * {rows})"))?;
        let all = QMat::new(name, qtype, &[total_rows, cols], bytes)?;
        Ok(Self {
            all,
            experts: to_usize(name, experts)?,
        })
    }

    /// How many experts the tensor holds.
    #[must_use]
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Expert `id`'s `[rows, cols]` matrix, without a copy.
    ///
    /// # Errors
    /// Refuses an `id` past the last expert.
    pub fn expert(&self, id: usize) -> OpResult<QMat<'a>> {
        if id >= self.experts {
            return Err(format!(
                "{}: expert {id} is not inside 0..{}",
                self.all.name, self.experts
            ));
        }
        let rows = self.all.rows / self.experts;
        self.all.rows_range(id * rows..(id + 1) * rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::qwen4_split_reader::Qwen4SplitReader;

    const F32: u32 = 0;
    const F16: u32 = 1;
    const Q8_0: u32 = 8;
    const Q4_K: u32 = 12;
    const BF16: u32 = 30;
    /// Each dtype with a column count: two or three blocks, or an odd scalar count.
    const CASES: [(u32, usize); 4] = [(F32, 7), (BF16, 7), (Q8_0, 96), (Q4_K, 512)];

    /// A tensor written out by hand: its stored bytes, and the values the
    /// format's definition gives them. No kernel of this crate is involved.
    struct Fixture {
        bytes: Vec<u8>,
        values: Vec<f32>,
    }

    /// Stored f16 bits and the value they mean: 0.5, 0.25 and 2.0.
    const F16S: [([u8; 2], f32); 3] = [
        ([0x00, 0x38], 0.5),
        ([0x00, 0x34], 0.25),
        ([0x00, 0x40], 2.0),
    ];

    fn q8_0_block(f: &mut Fixture, s: usize) {
        let (bits, scale) = F16S[s % 3];
        f.bytes.extend(bits);
        for i in 0..32 {
            let q = ((s * 5 + i * 7) % 23) as i8 - 11;
            f.bytes.push(q as u8);
            f.values.push(scale * f32::from(q));
        }
    }

    fn q4_k_block(f: &mut Fixture, s: usize) {
        let ((d_bits, d), (m_bits, dmin)) = (F16S[s % 2], F16S[(s + 1) % 2]);
        // Eight 6-bit scales and mins; 4..8 carry their top two bits elsewhere.
        let scales: [u8; 8] = std::array::from_fn(|k| ((s + k * 9 + 1) % 64) as u8);
        let mins: [u8; 8] = std::array::from_fn(|k| ((s * 3 + k * 11 + 2) % 64) as u8);
        f.bytes.extend(d_bits);
        f.bytes.extend(m_bits);
        for six in [&scales, &mins] {
            f.bytes
                .extend((0..4).map(|k| six[k] | ((six[k + 4] >> 4) << 6)));
        }
        f.bytes
            .extend((4..8).map(|k| (scales[k] & 15) | ((mins[k] & 15) << 4)));
        let q: [u8; 256] = std::array::from_fn(|i| ((s + i * 5 + i / 32) % 16) as u8);
        // 64 values at a time: 32 low nibbles, then the same bytes' high ones.
        for g in q.chunks(64) {
            f.bytes.extend((0..32).map(|i| g[i] | (g[i + 32] << 4)));
        }
        for (i, &q) in q.iter().enumerate() {
            let k = i / 32;
            f.values
                .push(d * f32::from(scales[k]) * f32::from(q) - dmin * f32::from(mins[k]));
        }
    }

    /// `rows * cols` values of `qtype`; `seed` makes two fixtures differ.
    fn fixture(qtype: u32, seed: usize, rows: usize, cols: usize) -> Fixture {
        let mut f = Fixture {
            bytes: vec![],
            values: vec![],
        };
        match qtype {
            Q8_0 => (0..rows * cols / 32).for_each(|b| q8_0_block(&mut f, seed + b)),
            Q4_K => (0..rows * cols / 256).for_each(|b| q4_k_block(&mut f, seed + b)),
            _ => {
                for i in 0..rows * cols {
                    let v = ((seed + i * 13) % 59) as f32 * 0.25 - 7.0;
                    // BF16 is the top half of the f32; little-endian, the last two bytes.
                    let skip = if qtype == BF16 { 2 } else { 0 };
                    f.bytes.extend(&v.to_bits().to_le_bytes()[skip..]);
                    f.values.push(v);
                }
            },
        }
        f
    }

    fn vector(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 7) % 13) as f32 - 5.0).collect()
    }

    /// The definition of a row-major product. Every fixture's terms are small
    /// multiples of 1/4, so `f32` sums are exact in any order.
    fn product(values: &[f32], x: &[f32]) -> Vec<f32> {
        values
            .chunks(x.len())
            .map(|row| row.iter().zip(x).map(|(w, x)| w * x).sum())
            .collect()
    }

    #[test]
    fn matvec_is_dequant_times_vector_for_every_dtype() {
        // 70 rows: more than one parallel chunk of every path.
        for (qtype, cols) in CASES {
            let f = fixture(qtype, 3, 70, cols);
            // One byte in, so the F32 bytes are not 4-aligned.
            let shifted = [&[0xAB], &f.bytes[..]].concat();
            let m = QMat::new("t", qtype, &[70, cols as u64], &shifted[1..]).unwrap();
            assert_eq!((m.rows(), m.cols()), (70, cols));
            let x = vector(cols);
            let want = product(&f.values, &x);
            assert!(want.windows(2).any(|w| w[0] != w[1]), "rows must differ");
            assert_eq!(m.matvec(&x).unwrap(), want, "ggml type {qtype}");
        }
    }

    #[test]
    fn one_f16_ulp_on_one_rows_scale_moves_that_row_only() {
        for (qtype, cols, row_bytes) in [(Q8_0, 96, 102), (Q4_K, 512, 288)] {
            let f = fixture(qtype, 3, 5, cols);
            let x = vector(cols);
            let dims = [5, cols as u64];
            let want = product(&f.values, &x);
            let mut bytes = f.bytes.clone();
            bytes[2 * row_bytes] += 1; // low byte of row 2's first f16 scale
            let got = QMat::new("t", qtype, &dims, &bytes)
                .unwrap()
                .matvec(&x)
                .unwrap();
            let moved: Vec<usize> = (0..5).filter(|&r| got[r] != want[r]).collect();
            assert_eq!(moved, [2], "ggml type {qtype}");
        }
    }

    #[test]
    fn row_is_the_stored_row_for_every_dtype() {
        for (qtype, cols) in CASES {
            let f = fixture(qtype, 11, 5, cols);
            let m = QMat::new("t", qtype, &[5, cols as u64], &f.bytes).unwrap();
            for r in 0..5 {
                assert_eq!(m.row(r).unwrap(), f.values[r * cols..(r + 1) * cols]);
            }
            assert_eq!(m.row(5).unwrap_err(), "t: row 5 is not inside 0..5");
        }
    }

    #[test]
    fn one_dim_is_one_row() {
        let f = fixture(Q8_0, 0, 1, 64);
        let m = QMat::new("t", Q8_0, &[64], &f.bytes).unwrap();
        assert_eq!((m.rows(), m.cols()), (1, 64));
        assert_eq!(
            m.matvec(&vector(64)).unwrap(),
            product(&f.values, &vector(64))
        );
    }

    #[test]
    fn rows_range_is_those_rows() {
        for (qtype, cols) in CASES {
            let f = fixture(qtype, 2, 5, cols);
            let m = QMat::new("t", qtype, &[5, cols as u64], &f.bytes).unwrap();
            let x = vector(cols);
            let part = m.rows_range(1..4).unwrap();
            assert_eq!(part.rows(), 3);
            assert_eq!(part.matvec(&x).unwrap(), product(&f.values, &x)[1..4]);
            assert_eq!(part.row(0).unwrap(), f.values[cols..2 * cols]);
        }
        let f = fixture(F32, 0, 5, 7);
        let m = QMat::new("t", F32, &[5, 7], &f.bytes).unwrap();
        for (bad, text) in [(3..3, "3..3"), (4..6, "4..6")] {
            let e = m.rows_range(bad).unwrap_err();
            assert_eq!(e, format!("t: rows {text} are not inside 0..5"));
        }
    }

    #[test]
    fn each_expert_is_its_own_matrix_without_a_copy() {
        for (qtype, cols) in CASES {
            let each: Vec<Fixture> = (0..3)
                .map(|e| fixture(qtype, 1 + 17 * e, 5, cols))
                .collect();
            let bytes: Vec<u8> = each.iter().flat_map(|f| f.bytes.clone()).collect();
            let all = QExperts::new("t", qtype, &[3, 5, cols as u64], &bytes).unwrap();
            assert_eq!(all.experts(), 3);
            let x = vector(cols);
            for (id, f) in each.iter().enumerate() {
                let m = all.expert(id).unwrap();
                assert_eq!((m.rows(), m.cols()), (5, cols));
                assert_eq!(
                    m.matvec(&x).unwrap(),
                    product(&f.values, &x),
                    "{qtype}/{id}"
                );
                assert_eq!(m.bytes.as_ptr(), bytes[id * f.bytes.len()..].as_ptr());
            }
            assert_ne!(product(&each[0].values, &x), product(&each[1].values, &x));
            assert_eq!(all.expert(3).unwrap_err(), "t: expert 3 is not inside 0..3");
        }
    }

    #[test]
    fn bad_inputs_are_refused_by_name() {
        let b = vec![0u8; 4096];
        let err =
            |qtype, dims: &[u64], n: usize| QMat::new("blk.0.w", qtype, dims, &b[..n]).unwrap_err();
        assert_eq!(err(99, &[2, 32], 68), "blk.0.w: unknown ggml type id 99");
        assert_eq!(
            err(10, &[2, 256], 168),
            "blk.0.w: dtype Q2_K is not one of F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS"
        );
        for n in [67, 69] {
            assert_eq!(
                err(Q8_0, &[2, 32], n),
                format!("blk.0.w: {n} bytes given, dims [2, 32] of Q8_0 need 68")
            );
        }
        for (qtype, cols, block) in [
            (Q8_0, 33, "32-element Q8_0"),
            (Q4_K, 128, "256-element Q4_K"),
        ] {
            let e = err(qtype, &[2, cols], 68);
            assert!(e.starts_with("blk.0.w: ") && e.contains(block), "{e}");
        }
        assert!(err(F32, &[2, 0], 0).contains("zero dimension"));
        assert_eq!(
            err(F32, &[2, 3, 4], 96),
            "blk.0.w: dims [2, 3, 4] are not [rows, cols]"
        );
        assert_eq!(
            QExperts::new("e", F32, &[3, 4], &b[..48]).unwrap_err(),
            "e: dims [3, 4] are not [experts, rows, cols]"
        );
        assert_eq!(
            QExperts::new("e", F32, &[2, 3, 4], &b[..92]).unwrap_err(),
            "e: 92 bytes given, dims [6, 4] of F32 need 96"
        );
        for (qtype, cols) in CASES {
            let f = fixture(qtype, 0, 2, cols);
            let m = QMat::new("t", qtype, &[2, cols as u64], &f.bytes).unwrap();
            for n in [cols - 1, cols + 1] {
                assert_eq!(
                    m.matvec(&vec![1.0; n]).unwrap_err(),
                    format!("t: vector of {n} values, matrix has {cols} columns")
                );
            }
        }
    }

    /// A one-shard GGUF file holding one tensor, with `ne` as on disk: `ne0` first.
    fn gguf(name: &str, qtype: u32, ne: &[u64], payload: &[u8]) -> Vec<u8> {
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let mut f = b"GGUF".to_vec();
        f.extend(3u32.to_le_bytes());
        f.extend(1u64.to_le_bytes()); // tensors
        f.extend(3u64.to_le_bytes()); // metadata entries
        for (key, value) in [("split.no", 0u16), ("split.count", 1)] {
            f.extend(text(key));
            f.extend(2u32.to_le_bytes()); // u16
            f.extend(value.to_le_bytes());
        }
        f.extend(text("split.tensors.count"));
        f.extend(5u32.to_le_bytes()); // i32
        f.extend(1i32.to_le_bytes());
        f.extend(text(name));
        f.extend((ne.len() as u32).to_le_bytes());
        ne.iter().for_each(|n| f.extend(n.to_le_bytes()));
        f.extend(qtype.to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.resize(f.len().next_multiple_of(32), 0);
        f.extend(payload);
        f
    }

    #[test]
    fn a_tensor_read_by_the_split_reader_fits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m-00001-of-00001.gguf");
        let f = fixture(Q8_0, 4, 6, 64);
        let x = vector(64);
        let want = product(&f.values, &x);

        std::fs::write(&path, gguf("e", Q8_0, &[64, 2, 3], &f.bytes)).unwrap();
        let reader = Qwen4SplitReader::open(&[&path]).unwrap();
        let (loc, bytes) = (
            reader.locate("e").unwrap(),
            reader.read_tensor_bytes("e").unwrap(),
        );
        let experts = QExperts::new(&loc.name, loc.qtype, &loc.dims, &bytes).unwrap();
        assert_eq!(experts.experts(), 3);
        assert_eq!(experts.expert(1).unwrap().matvec(&x).unwrap(), want[2..4]);

        std::fs::write(&path, gguf("w", Q8_0, &[64, 6], &f.bytes)).unwrap();
        let reader = Qwen4SplitReader::open(&[&path]).unwrap();
        let (loc, bytes) = (
            reader.locate("w").unwrap(),
            reader.read_tensor_bytes("w").unwrap(),
        );
        let m = QMat::new(&loc.name, loc.qtype, &loc.dims, &bytes).unwrap();
        assert_eq!(m.matvec(&x).unwrap(), want);
    }

    #[test]
    fn matvec_fallback_dot_f32_simd_is_bit_exact_with_trueno_vector_dot() {
        struct ResetGuard(bool);
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                SKIP_WASM_IN_TEST.with(|c| c.set(self.0));
            }
        }
        let _guard = ResetGuard(SKIP_WASM_IN_TEST.with(|c| c.replace(true)));
        let non_dyadic = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (i as f32 + 1.0) / (i as f32 + 3.0) - 0.5)
                .collect()
        };
        let f32_b: Vec<u8> = (0..74)
            .flat_map(|i| ((i as f32 + 1.0) / (i as f32 + 7.0) - 0.3).to_le_bytes())
            .collect();
        let f16_b: Vec<u8> = (0..64).flat_map(|i| [0x11 + (i as u8 & 7), 0x38]).collect();
        let mk_blk = |n: u8, m: u8, pay: u8| -> Vec<u8> {
            (0..n)
                .flat_map(|b| {
                    [0x00, 0x38]
                        .into_iter()
                        .chain((0..pay).map(move |i| b.wrapping_mul(m).wrapping_add(i)))
                })
                .collect()
        };
        let raw_cases: [(u32, usize, usize, Vec<u8>); 6] = [
            (F32, 2, 37, f32_b),
            (1, 2, 32, f16_b),
            (BF16, 2, 37, fixture(BF16, 3, 2, 37).bytes),
            (Q8_0, 2, 64, fixture(Q8_0, 7, 2, 64).bytes),
            (20, 2, 64, mk_blk(4, 11, 16)),
            (23, 2, 256, mk_blk(2, 13, 134)),
        ];
        for (qtype, rows, cols, bytes) in raw_cases {
            let m = QMat::new("dot_test", qtype, &[rows as u64, cols as u64], &bytes).unwrap();
            let x = non_dyadic(cols);
            let got = m.matvec(&x).unwrap();
            let xv = trueno::Vector::from_slice(&x);
            for r in 0..rows {
                let row = m.row(r).unwrap();
                let want = xv.dot(&trueno::Vector::from_slice(&row)).unwrap();
                assert_eq!(got[r].to_bits(), want.to_bits(), "qtype={qtype} row={r}");
            }
        }
        let b = trueno::select_best_available_backend();
        let ref_dot = |bk: trueno::Backend, a: &[f32], c: &[f32]| {
            trueno::Vector::from_slice_with_backend(a, bk)
                .dot(&trueno::Vector::from_slice_with_backend(c, bk))
                .unwrap()
                .to_bits()
        };
        assert_eq!(dot_f32_simd("t", b, &[], &[]).unwrap().to_bits(), 0);
        let (za, zb) = ([-0.0f32, 0.0], [1.0f32, -1.0]);
        assert_eq!(
            dot_f32_simd("t", b, &za, &zb).unwrap().to_bits(),
            ref_dot(b, &za, &zb)
        );
        // Scalar ((a0+a1)+(a2+a3)=0.3) vs SSE2 ((v0+v2)+(v1+v3)=0.0) separator.
        let (a_sc, ones4) = ([1e7f32, -1e7, 0.3, 0.0], [1.0f32; 4]);
        let sc_bits = dot_f32_simd("t", trueno::Backend::Scalar, &a_sc, &ones4)
            .unwrap()
            .to_bits();
        assert_eq!(sc_bits, ref_dot(trueno::Backend::Scalar, &a_sc, &ones4));
        // 16-elem SSE2 (~4.2) vs AVX2 (~3.6) separator.
        let a_16 = [
            1e7f32, 0.3, 0.3, 0.3, -1e7, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3,
        ];
        assert_eq!(
            dot_f32_simd("t", b, &a_16, &[1.0; 16]).unwrap().to_bits(),
            ref_dot(b, &a_16, &[1.0; 16])
        );
        #[cfg(target_arch = "x86_64")]
        {
            let sse_sc = dot_f32_simd("t", trueno::Backend::SSE2, &a_sc, &ones4)
                .unwrap()
                .to_bits();
            assert_eq!(sse_sc, ref_dot(trueno::Backend::SSE2, &a_sc, &ones4));
            assert_ne!(sc_bits, sse_sc, "Scalar and SSE2 must differ on a_sc");
            assert_eq!(
                dot_f32_simd("t", trueno::Backend::AVX, &a_sc, &ones4)
                    .unwrap()
                    .to_bits(),
                sse_sc
            );
            if std::is_x86_feature_detected!("avx2") {
                let sse16 = dot_f32_simd("t", trueno::Backend::SSE2, &a_16, &[1.0; 16])
                    .unwrap()
                    .to_bits();
                let avx16 = dot_f32_simd("t", trueno::Backend::AVX2, &a_16, &[1.0; 16])
                    .unwrap()
                    .to_bits();
                assert_eq!(avx16, ref_dot(trueno::Backend::AVX2, &a_16, &[1.0; 16]));
                assert_ne!(sse16, avx16, "SSE2 and AVX2 must differ on a_16");
            }
            if std::is_x86_feature_detected!("avx512f") {
                let mut a_32 = [0.0f32; 32];
                (a_32[0], a_32[8], a_32[16]) = (1e7, -1e7, 0.3);
                let avx512 = dot_f32_simd("t", trueno::Backend::AVX512, &a_32, &[1.0; 32])
                    .unwrap()
                    .to_bits();
                assert_eq!(avx512, ref_dot(trueno::Backend::AVX512, &a_32, &[1.0; 32]));
                assert_ne!(
                    avx512,
                    ref_dot(trueno::Backend::AVX2, &a_32, &[1.0; 32]),
                    "AVX512 and AVX2 must differ on a_32"
                );
            }
        }
        assert_eq!(
            dot_f32_simd("t", b, &[1.0], &[1.0, 2.0]).unwrap_err(),
            "t: dot length mismatch: 1 vs 2"
        );
        assert_eq!(
            dot_f32_simd("t", b, &[1.0, 2.0], &[1.0]).unwrap_err(),
            "t: dot length mismatch: 2 vs 1"
        );
    }
}

#[cfg(test)]
#[path = "qwen4_qmat_dtypes_tests.rs"]
mod dtypes_tests;

#[cfg(test)]
#[path = "qwen4_qmat_neon_par_tests.rs"]
mod neon_par_tests;

#[cfg(test)]
thread_local! {
    pub(crate) static SKIP_WASM_IN_TEST: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    pub(crate) static FUSED_K_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "qwen4_qmat_fused_k_tests.rs"]
mod fused_k_tests;
