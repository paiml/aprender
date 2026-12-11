//! QWEN4-001 S4-1a (#8079): Layer-1 PLE GGUF tensor adapters over [`Qwen4SplitReader`].
//!
//! Lazily gathers individual rows of `per_layer_token_embd.weight` via `read_tensor_range` +
//! `dequantize_ple_row` (never loading the 21.7 GB table) and decodes `blk.1.ple_conv1d.weight`
//! (`[channels, kernel]` row-major / `[kernel, channels]` ggml) from `F16` or `F32`.

use crate::gguf::ggml_type_table;
use crate::gguf::qwen4_ple_dequant::{dequantize_ple_row, PleTableLayout};
use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
use crate::gguf::{GGUF_TYPE_F16, GGUF_TYPE_F32};
use crate::quantize::dequant::dequantize_f16;
use crate::qwen4_exp_attn::{ensure, ensure_finite, OpResult};

/// Lazily gathers and dequantizes one row from a split-GGUF PLE table (never loads full table).
///
/// Refuses missing tensors, non-2D shapes, unsupported qtypes, negative or out-of-range row
/// indices, byte-offset overflow, and non-finite decoded values.
pub fn gather_ple_row(r: &Qwen4SplitReader, t: &str, row: i64) -> OpResult<Vec<f32>> {
    let loc = r.locate(t).ok_or_else(|| format!("missing {t}"))?;
    let [rows, w64] = *loc.dims.as_slice() else {
        return Err(format!("{t}: non-2D dims {:?}", loc.dims));
    };
    let width = usize::try_from(w64).map_err(|_| format!("{t}: width overflow"))?;
    let lay = PleTableLayout::new(0, rows, width, loc.qtype).map_err(|e| e.to_string())?;
    if row < 0 || row as u64 >= rows {
        return Err(format!("{t}: row {row} out of range 0..{rows}"));
    }
    let off = (row as u64)
        .checked_mul(lay.row_bytes as u64)
        .ok_or("PLE offset overflow")?;
    let raw = r
        .read_tensor_range(t, off, lay.row_bytes)
        .map_err(|e| e.to_string())?;
    let vals = dequantize_ple_row(loc.qtype, width, &raw).map_err(|e| e.to_string())?;
    ensure_finite(t, &vals)?;
    Ok(vals)
}

/// Decodes `blk.1.ple_conv1d.weight` (`[ch, k]` row-major) from `F16` or `F32`.
///
/// Refuses zero/overflowing dimensions, missing tensors, mismatched shapes, dtypes other than
/// `F16`/`F32` (named via [`ggml_type_table`]), and any `NaN`/`Inf` values.
pub fn decode_ple_conv1d(r: &Qwen4SplitReader, t: &str, ch: usize, k: usize) -> OpResult<Vec<f32>> {
    let n = ch
        .checked_mul(k)
        .filter(|&v| v > 0)
        .ok_or("bad conv shape")?;
    let loc = r.locate(t).ok_or_else(|| format!("missing {t}"))?;
    if loc.dims != [ch as u64, k as u64] {
        return Err(format!("{t}: dims {:?} != [{ch}, {k}]", loc.dims));
    }
    if loc.qtype != GGUF_TYPE_F16 && loc.qtype != GGUF_TYPE_F32 {
        let dt = ggml_type_table::traits(loc.qtype).map_or("unknown", |x| x.name);
        return Err(format!("{t}: dtype {dt} is not F16 or F32"));
    }
    let raw = r.read_tensor_bytes(t).map_err(|e| e.to_string())?;
    let vals = if loc.qtype == GGUF_TYPE_F16 {
        dequantize_f16(&raw).map_err(|e| e.to_string())?
    } else {
        raw.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    ensure(t, vals.len(), n)?;
    ensure_finite(t, &vals)?;
    Ok(vals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::qwen4exp_load::ENGRAM_TENSOR;
    use crate::gguf::GGUF_TYPE_Q8_0;
    use half::f16;

    fn q8(vs: &[i8], scale: f32) -> Vec<u8> {
        let mut out = Vec::new();
        for ch in vs.chunks_exact(32) {
            out.extend(f16::from_f32(scale).to_le_bytes());
            out.extend(ch.iter().map(|&v| v as u8));
        }
        out
    }

    fn shard(p: &std::path::Path, no: u32, tot: u32, ts: &[(&str, u32, &[u64], &[u8])]) {
        let mut b = b"GGUF".to_vec();
        let ps = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend((ts.len() as u64).to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for (k, v) in [
            ("split.no", no),
            ("split.count", 2),
            ("split.tensors.count", tot),
        ] {
            ps(&mut b, k);
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        let (mut off, mut offs) = (0usize, Vec::new());
        for &(n, qt, dims, d) in ts {
            off = off.div_ceil(32) * 32;
            offs.push(off);
            ps(&mut b, n);
            b.extend((dims.len() as u32).to_le_bytes());
            for &x in dims {
                b.extend(x.to_le_bytes());
            }
            b.extend(qt.to_le_bytes());
            b.extend((off as u64).to_le_bytes());
            off += d.len();
        }
        let st = b.len().div_ceil(32) * 32;
        for (&(_, _, _, d), o) in ts.iter().zip(offs) {
            b.resize(st + o, 0);
            b.extend(d);
        }
        std::fs::write(p, b).unwrap();
    }

    #[test]
    fn two_shard_ple_gather_and_conv1d_decode_parity_and_refusals() {
        let (ch, k, rows, rw) = (8usize, 4usize, 16usize, 32usize);
        let cw: Vec<f32> = (0..ch * k)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.125)
            .collect();
        let cw16: Vec<u8> = cw
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect();
        let cw32: Vec<u8> = cw.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let (mut nan16, mut inf16) = (cw16.clone(), cw16.clone());
        nan16[..2].copy_from_slice(&0x7E00u16.to_le_bytes());
        inf16[2..4].copy_from_slice(&0x7C00u16.to_le_bytes());
        let ti: Vec<i8> = (0..rows * rw)
            .map(|i| ((i * 7 + 3) % 19) as i8 - 9)
            .collect();
        let mut q8_nan = q8(&[1; 32], 0.5);
        q8_nan[..2].copy_from_slice(&0x7E00u16.to_le_bytes());
        let dir = std::env::temp_dir().join(format!("qwen4-ple-s41a-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let (p0, p1) = (dir.join("s0.gguf"), dir.join("s1.gguf"));
        let (dc, dt, tb) = (
            [k as u64, ch as u64],
            [rw as u64, rows as u64],
            q8(&ti, 0.0625),
        );
        shard(
            &p0,
            0,
            7,
            &[
                ("blk.1.ple_conv1d.weight", GGUF_TYPE_F16, &dc, &cw16),
                ("conv.f32", GGUF_TYPE_F32, &dc, &cw32),
                ("bad.q8", GGUF_TYPE_Q8_0, &[32, 1], &q8_nan),
                ("bad.nan", GGUF_TYPE_F16, &dc, &nan16),
                ("bad.inf", GGUF_TYPE_F16, &dc, &inf16),
                ("bad.1d", GGUF_TYPE_Q8_0, &[32], &q8_nan),
            ],
        );
        shard(&p1, 1, 7, &[(ENGRAM_TENSOR, GGUF_TYPE_Q8_0, &dt, &tb)]);
        let r = Qwen4SplitReader::open(&[&p0, &p1]).unwrap();
        assert_eq!(
            decode_ple_conv1d(&r, "blk.1.ple_conv1d.weight", ch, k).unwrap(),
            cw
        );
        assert_eq!(decode_ple_conv1d(&r, "conv.f32", ch, k).unwrap(), cw);
        for row in [0i64, 5, (rows - 1) as i64] {
            let got = gather_ple_row(&r, ENGRAM_TENSOR, row).unwrap();
            let sl = &ti[row as usize * rw..(row as usize + 1) * rw];
            let err = got
                .iter()
                .zip(sl)
                .map(|(&a, &b)| (a as f64 - b as f64 * 0.0625).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-6, "row={row} err={err}");
        }
        for bad in [
            decode_ple_conv1d(&r, "blk.1.ple_conv1d.weight", ch + 1, k),
            decode_ple_conv1d(&r, "blk.1.ple_conv1d.weight", 0, k),
            decode_ple_conv1d(&r, "bad.q8", 1, 32),
            decode_ple_conv1d(&r, "bad.nan", ch, k),
            decode_ple_conv1d(&r, "bad.inf", ch, k),
            decode_ple_conv1d(&r, "missing", ch, k),
            gather_ple_row(&r, ENGRAM_TENSOR, -1),
            gather_ple_row(&r, ENGRAM_TENSOR, rows as i64),
            gather_ple_row(&r, "bad.q8", 0),
            gather_ple_row(&r, "bad.1d", 0),
            gather_ple_row(&r, "missing", 0),
        ] {
            assert!(bad.is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
