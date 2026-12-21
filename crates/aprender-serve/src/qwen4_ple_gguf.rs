//! QWEN4-001 S4-1a (#8079): Layer-1 PLE GGUF tensor adapters over [`Qwen4SplitReader`].
//!
//! Lazily gathers individual rows of `per_layer_token_embd.weight` via `read_tensor_range` +
//! `dequantize_ple_row` (never loading the 21.7 GB table) and decodes `blk.1.ple_conv1d.weight`
//! (`[channels, kernel]` row-major / `[kernel, channels]` ggml) from `F16` or `F32`.

use crate::gguf::ggml_type_table;
use crate::gguf::qwen4_ple_dequant::{dequantize_ple_row, PleTableLayout};
use crate::gguf::qwen4_split_reader::Qwen4SplitReader;
use crate::gguf::{forward_qwen35::silu, ops::rms_norm_into, qwen4exp_load::ENGRAM_TENSOR};
use crate::gguf::{GGUF_TYPE_F16, GGUF_TYPE_F32};
use crate::quantize::dequant::dequantize_f16;
use crate::qwen4_exp_attn::{ensure, ensure_finite, sigmoid, OpResult};
use crate::qwen4_exp_embed::{NgramConfig, NgramState, PleHashTables};
use crate::qwen4_qmat::QMat;

/// Layer-1 PLE GGUF weights: `[key, value]` `QMat` projections, folded `1+w` norms, decoded conv1d.
pub struct PleGgufWeights<'a> {
    /// N-gram config (`ngram_size` is also the conv dilation).
    pub ngram: &'a NgramConfig,
    /// `(hc_count, hidden_size, kernel)`.
    pub shape: (usize, usize, usize),
    /// RMSNorm epsilon.
    pub eps: f32,
    /// `[blk.1.ple_key.weight ([C*H, E]), blk.1.ple_value.weight ([H, E])]`.
    pub projs: [QMat<'a>; 2],
    /// Folded GGUF norms `[ple_norm_key, ple_norm_query, ple_norm_conv]`, each `[C*H]`.
    pub norms: [&'a [f32]; 3],
    /// Decoded `blk.1.ple_conv1d.weight` `[C*H, kernel]`.
    pub conv_w: &'a [f32],
}

/// Max decoded PLE table rows cached per sequence in [`PleGgufState`].
const PLE_ROW_CACHE_MAX_ROWS: usize = 512;

/// Returns `true` when `PleGgufState::row_cache` still has capacity for another row.
#[must_use]
const fn can_cache_ple_row(current_len: usize) -> bool {
    current_len < PLE_ROW_CACHE_MAX_ROWS
}

/// Minimum free host RAM headroom (8 GiB) kept untouched when preloading the PLE table.
pub(crate) const PLE_RESIDENT_HEADROOM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Parses `MemAvailable: <N> kB` from Linux `/proc/meminfo` text into bytes.
pub(crate) fn parse_meminfo_available_bytes(content: &str) -> OpResult<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let mut parts = rest.split_whitespace();
            let kb: u64 = parts
                .next()
                .ok_or("MemAvailable missing value")?
                .parse()
                .map_err(|_| "MemAvailable non-numeric".to_string())?;
            if parts.next() != Some("kB") {
                return Err("MemAvailable expected kB unit".into());
            }
            return kb
                .checked_mul(1024)
                .ok_or_else(|| "MemAvailable bytes overflow".to_string());
        }
    }
    Err("MemAvailable not found in meminfo".into())
}

/// Reads available host RAM in bytes from a `/proc/meminfo`-formatted file.
pub(crate) fn host_available_ram_bytes_from(path: &std::path::Path) -> OpResult<u64> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_meminfo_available_bytes(&text)
}

/// Returns `true` iff `table_bytes > 0` and `avail_ram_bytes >= table_bytes + 8 GiB`.
#[must_use]
pub(crate) fn should_preload_ple_table(table_bytes: u64, avail_ram_bytes: Option<u64>) -> bool {
    avail_ram_bytes.is_some_and(|avail| {
        table_bytes > 0
            && table_bytes
                .checked_add(PLE_RESIDENT_HEADROOM_BYTES)
                .is_some_and(|need| avail >= need)
    })
}

/// Decode/prefill PLE state carrying n-gram history and dilated causal conv history.
#[derive(Debug, Clone)]
pub struct PleGgufState {
    ngram: NgramState,
    conv: Vec<f32>,
    layout: (usize, usize, usize, usize),
    cfg: NgramConfig,
    tables: Option<PleHashTables>,
    eps: f32,
    row_cache: std::collections::HashMap<i64, Vec<f32>>,
    resident_table: Option<std::sync::Arc<[u8]>>,
}

fn grouped_rms(x: &[f32], w: &[f32], h: usize, eps: f32) -> Vec<f32> {
    if h == 0 || w.len() < h {
        return Vec::new();
    }
    let mut out = vec![0.0; x.len() - x.len() % h];
    for ((g, wg), dst) in x
        .chunks_exact(h)
        .zip(w.chunks_exact(h).cycle())
        .zip(out.chunks_exact_mut(h))
    {
        rms_norm_into(g, wg, eps, dst);
    }
    out
}

fn gate_val(key: &[f32], qry: &[f32], val: &[f32], c: usize, h: usize) -> Vec<f32> {
    let (ch, sc, mut gv) = (c * h, (h as f32).sqrt(), Vec::with_capacity(key.len()));
    for (t, vr) in val.chunks_exact(h).enumerate() {
        for s in 0..c {
            let b = t * ch + s * h;
            let r = crate::qwen4_hc_attn_wasm::dot_f32_fast(&key[b..b + h], &qry[b..b + h]) / sc;
            let g = sigmoid(r.abs().max(1e-6).sqrt() * if r == 0.0 { 0.0 } else { r.signum() });
            gv.extend(vr.iter().map(|v| g * v));
        }
    }
    gv
}

impl PleGgufState {
    /// Fresh zero-initialized PLE state for `(hc_count, hidden_size, kernel)` and `eps`.
    pub fn new(ng: &NgramConfig, c: usize, h: usize, k: usize, eps: f32) -> OpResult<Self> {
        ng.validate().map_err(|e| e.to_string())?;
        if !(eps.is_finite() && eps > 0.0) {
            return Err("PLE eps must be finite and > 0".into());
        }
        let ch = c.checked_mul(h).filter(|&v| v > 0 && k > 0);
        let hist = ch.and_then(|n| (k - 1).checked_mul(ng.ngram_size)?.checked_mul(n));
        let conv = vec![0.0; hist.filter(|&v| v <= 1 << 26).ok_or("bad PLE shape")?];
        Ok(Self {
            ngram: NgramState::new(ng),
            conv,
            layout: (c, h, k, ng.ngram_size),
            cfg: ng.clone(),
            tables: None,
            eps,
            row_cache: std::collections::HashMap::new(),
            resident_table: None,
        })
    }

    /// Returns `true` when `per_layer_token_embd.weight` is preloaded in host RAM.
    #[must_use]
    pub fn has_resident_table(&self) -> bool {
        self.resident_table.is_some()
    }

    /// Preloads `per_layer_token_embd.weight` into RAM when `avail_ram_bytes` fits
    /// `table_bytes + 8 GiB` headroom, avoiding per-token file `pread` amplification.
    pub fn preload_resident_if_fits(
        &mut self,
        r: &Qwen4SplitReader,
        avail_ram_bytes: Option<u64>,
    ) -> OpResult<bool> {
        let Some(loc) = r.locate(ENGRAM_TENSOR) else {
            return Ok(false);
        };
        if !should_preload_ple_table(loc.byte_len, avail_ram_bytes) {
            return Ok(false);
        }
        let bytes = r
            .read_tensor_bytes(ENGRAM_TENSOR)
            .map_err(|e| e.to_string())?;
        self.resident_table = Some(std::sync::Arc::from(bytes));
        Ok(true)
    }

    /// Fresh zero-initialized PLE state using explicit GGUF hash tables (`qwen4exp.ple.*`).
    #[rustfmt::skip]
    pub fn new_with_tables(ng: &NgramConfig, tables: PleHashTables, c: usize, h: usize, k: usize, eps: f32) -> OpResult<Self> {
        tables.validate(ng).map_err(|e| e.to_string())?;
        Ok(Self { tables: Some(tables), ..Self::new(ng, c, h, k, eps)? })
    }

    /// Resets carried n-gram context and conv history to cold zeros while preserving config and tables.
    pub fn reset(&mut self) {
        self.ngram = NgramState::new(&self.cfg);
        self.conv.fill(0.0);
        self.row_cache.clear();
    }

    fn gather_rows_cached(
        &self,
        r: &Qwen4SplitReader,
        hashed: &[i64],
        rw: usize,
    ) -> OpResult<(Vec<f32>, Vec<(i64, Vec<f32>)>)> {
        let mut emb = Vec::with_capacity(hashed.len() * rw);
        let mut fetched: Vec<(i64, Vec<f32>)> = Vec::new();
        for &row in hashed {
            let cached = self
                .row_cache
                .get(&row)
                .or_else(|| fetched.iter().find(|(k, _)| *k == row).map(|(_, v)| v));
            if let Some(rv) = cached {
                ensure("ple_row", rv.len(), rw)?;
                emb.extend_from_slice(rv);
            } else {
                let rv =
                    gather_ple_row_with(r, ENGRAM_TENSOR, row, self.resident_table.as_deref())?;
                ensure("ple_row", rv.len(), rw)?;
                emb.extend_from_slice(&rv);
                if can_cache_ple_row(self.row_cache.len() + fetched.len()) {
                    fetched.push((row, rv));
                }
            }
        }
        Ok((emb, fetched))
    }

    fn commit_fetched_rows(&mut self, fetched: Vec<(i64, Vec<f32>)>) {
        for (row, rv) in fetched {
            if can_cache_ple_row(self.row_cache.len()) {
                self.row_cache.insert(row, rv);
            }
        }
    }

    /// Runs GGUF layer-1 PLE (`ple_out-1` with folded `1+w` norms and `+ hidden` residual).
    ///
    /// Contract: `w` and `r` must be the same, unmodified, for every step of a sequence.
    /// Only shapes, config and `eps` (pinned at [`Self::new`]) are verified; the weight
    /// values and the reader are caller-owned and borrowed, not hashed. Token ids must be
    /// in `0..vocab_size` (refused before any mutation); row ids are checked by
    /// [`gather_ple_row`]. The projs dtype is not pinned: `QMat` has no dtype accessor.
    pub fn step(
        &mut self,
        r: &Qwen4SplitReader,
        w: &PleGgufWeights<'_>,
        hid: &[f32],
        ids: &[i64],
    ) -> OpResult<Vec<f32>> {
        let [kp, vp] = &w.projs;
        self.step_with(
            r,
            w.ngram,
            w.shape,
            w.eps,
            w.norms,
            w.conv_w,
            [(kp.rows(), kp.cols()), (vp.rows(), vp.cols())],
            hid,
            ids,
            |tok| kp.matvec(tok),
            |tok| vp.matvec(tok),
        )
    }

    /// Runs one PLE step with caller-supplied `ple_key`/`ple_value` matvec closures (no raw weight copy).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with(
        &mut self,
        r: &Qwen4SplitReader,
        ngram: &NgramConfig,
        shape: (usize, usize, usize),
        eps: f32,
        norms: [&[f32]; 3],
        conv_w: &[f32],
        proj_dims: [(usize, usize); 2],
        hid: &[f32],
        ids: &[i64],
        mut proj_key: impl FnMut(&[f32]) -> OpResult<Vec<f32>>,
        mut proj_val: impl FnMut(&[f32]) -> OpResult<Vec<f32>>,
    ) -> OpResult<Vec<f32>> {
        let ((c, h, k), dil, e) = (shape, ngram.ngram_size, ngram.embed_dim);
        let ch = c.checked_mul(h).ok_or("PLE shape overflow")?;
        if self.layout != (c, h, k, dil)
            || eps.to_bits() != self.eps.to_bits()
            || ids.iter().any(|&t| !u64::try_from(t).is_ok_and(|u| u < ngram.vocab_size))
            || ngram.validate().is_err()
            // Debug covers every field, so a seed/eos/heads/vocab change mid-sequence is refused.
            || format!("{:?}", self.cfg) != format!("{:?}", ngram)
            || ids.len().checked_mul(ch) != Some(hid.len())
            || ch.checked_mul(k) != Some(conv_w.len())
            || proj_dims != [(ch, e), (h, e)]
            || norms.iter().any(|nm| nm.len() != ch)
        {
            return Err("PLE shape or eps mismatch".into());
        }
        for s in [hid, conv_w, norms[0], norms[1], norms[2]] {
            ensure_finite("ple", s)?;
        }
        let mut ng = self.ngram.clone();
        let hashed = match &self.tables {
            Some(t) => ng.ids_with_tables(ngram, ids, t),
            None => ng.ids(ngram, ids),
        }
        .map_err(|err| err.to_string())?;
        let rw = e / ngram.head_count().map_err(|err| err.to_string())?;
        let (emb, fetched) = self.gather_rows_cached(r, &hashed, rw)?;
        let (mut key, mut val) = (Vec::new(), Vec::new());
        for tok in emb.chunks_exact(e) {
            let kr = proj_key(tok)?;
            let vr = proj_val(tok)?;
            ensure("ple_key", kr.len(), ch)?;
            ensure("ple_value", vr.len(), h)?;
            key.extend(kr);
            val.extend(vr);
        }
        ensure_finite("ple_key", &key)?;
        ensure_finite("ple_value", &val)?;
        let key = grouped_rms(&key, norms[0], h, eps);
        let qry = grouped_rms(hid, norms[1], h, eps);
        #[cfg(feature = "cuda")]
        #[rustfmt::skip]
        let gv = match crate::cuda::qwen4_ple_cuda::try_gate_val_cuda(&key, &qry, &val, c, h, ids.len())? { Some(v) => v, None => gate_val(&key, &qry, &val, c, h) };
        #[cfg(not(feature = "cuda"))]
        let gv = gate_val(&key, &qry, &val, c, h);
        let mut ext = self.conv.clone();
        ext.extend(grouped_rms(&gv, norms[2], h, eps));
        let (skip, mut out) = (self.conv.len(), vec![0.0; hid.len()]);
        for t in 0..ids.len() {
            let base = skip / ch + t;
            for ci in 0..ch {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += conv_w[ci * k + j] * ext[(base - (k - 1 - j) * dil) * ch + ci];
                }
                out[t * ch + ci] = hid[t * ch + ci] + gv[t * ch + ci] + silu(acc);
            }
        }
        ensure_finite("ple_out", &out)?;
        self.ngram = ng;
        self.conv.copy_from_slice(&ext[ext.len() - skip..]);
        self.commit_fetched_rows(fetched);
        Ok(out)
    }
}

/// Lazily gathers and dequantizes one row from a split-GGUF PLE table (never loads full table).
///
/// Refuses missing tensors, non-2D shapes, unsupported qtypes, negative or out-of-range row
/// indices, byte-offset overflow, and non-finite decoded values.
pub fn gather_ple_row(r: &Qwen4SplitReader, t: &str, row: i64) -> OpResult<Vec<f32>> {
    gather_ple_row_with(r, t, row, None)
}

/// Gathers and dequantizes one PLE row, slicing `resident` when preloaded or reading via `r`.
pub(crate) fn gather_ple_row_with(
    r: &Qwen4SplitReader,
    t: &str,
    row: i64,
    resident: Option<&[u8]>,
) -> OpResult<Vec<f32>> {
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
    let vals = if let Some(buf) = resident {
        let start = usize::try_from(off).map_err(|_| "PLE offset overflows usize".to_string())?;
        let end = start
            .checked_add(lay.row_bytes)
            .ok_or("PLE end offset overflow")?;
        if end > buf.len() {
            return Err(format!(
                "{t}: resident buffer too short ({} < {end})",
                buf.len()
            ));
        }
        dequantize_ple_row(loc.qtype, width, &buf[start..end]).map_err(|e| e.to_string())?
    } else {
        let raw = r
            .read_tensor_range(t, off, lay.row_bytes)
            .map_err(|e| e.to_string())?;
        dequantize_ple_row(loc.qtype, width, &raw).map_err(|e| e.to_string())?
    };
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
    use crate::qwen4_exp_embed::{ple_forward, PleParams};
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

    #[test]
    fn ple_gguf_two_shard_parity_and_hostile_refusals() {
        let (c, h, k, ch, rows, rw, e, eps) = (2, 4, 3, 8, 32usize, 32usize, 64usize, 1e-6f32);
        let cfg = NgramConfig {
            vocab_size: 100,
            ngram_size: 2,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 10,
            seed: 1234,
            eos_token_id: 0,
            embed_dim: e,
            ple_layer_index: 0,
        };
        let ti: Vec<_> = (0..rows * rw).map(|i| (i % 17) as i8 - 8).collect();
        let ki: Vec<_> = (0..ch * e).map(|i| (i % 13) as i8 - 6).collect();
        let vi: Vec<_> = (0..h * e).map(|i| (i % 11) as i8 - 5).collect();
        let cw = [0.25f32, -0.5, 0.75, -0.25, 0.5, -0.75].repeat(4);
        let to16 = |v: f32| f16::from_f32(v).to_le_bytes();
        let cw16: Vec<u8> = cw.iter().copied().flat_map(to16).collect();
        let dir = std::env::temp_dir().join(format!("qwen4-s41b-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let (p0, p1) = (dir.join("s0.gguf"), dir.join("s1.gguf"));
        let (t_c, tb) = ("blk.1.ple_conv1d.weight", q8(&ti, 0.0625));
        let (dc, dt) = ([k as u64, ch as u64], [rw as u64, rows as u64]);
        shard(&p0, 0, 2, &[(t_c, GGUF_TYPE_F16, &dc, &cw16)]);
        shard(&p1, 1, 2, &[(ENGRAM_TENSOR, GGUF_TYPE_Q8_0, &dt, &tb)]);
        let r = Qwen4SplitReader::open(&[&p0, &p1]).unwrap();
        let dec = decode_ple_conv1d(&r, t_c, ch, k).unwrap();
        let nk: Vec<_> = (0..ch).map(|i| 0.7 + (i % 4) as f32 * 0.1).collect();
        let nq: Vec<_> = (0..ch).map(|i| 1.2 - (i % 4) as f32 * 0.1).collect();
        let nc: Vec<_> = (0..ch).map(|i| 0.9 + (i % 4) as f32 * 0.1).collect();
        let (kb, vb) = (q8(&ki, 0.0625), q8(&vi, 0.0625));
        let qm = |n, r, b| QMat::new(n, GGUF_TYPE_Q8_0, &[r as u64, e as u64], b).unwrap();
        let mut w = PleGgufWeights {
            ngram: &cfg,
            shape: (c, h, k),
            eps,
            projs: [qm("k", ch, &kb), qm("v", h, &vb)],
            norms: [&nk, &nq, &nc],
            conv_w: &dec,
        };
        let ids = [3i64, 7, 11, 5];
        let hid: Vec<_> = (0..32).map(|i| (i % 7) as f32 * 0.2 - 0.5).collect();
        assert!(PleGgufState::new(&cfg, c, h, 0, eps).is_err());
        assert!(PleGgufState::new(&cfg, c, h, k, f32::NAN).is_err());
        let mut st = PleGgufState::new(&cfg, c, h, k, eps).unwrap();
        assert!(st.step(&r, &w, &[f32::NAN; 8], &[3]).is_err());
        assert!(st.step(&r, &w, &hid[..ch - 1], &[3]).is_err());
        let mut got = Vec::new();
        for i in 0..4 {
            got.extend(st.step(&r, &w, &hid[i * ch..][..ch], &ids[i..=i]).unwrap());
        }
        // Refused before any mutation, state byte-identical: bad dims, bad heads, and
        // configs changed mid-sequence (seed, eos). Must refuse, not panic.
        let before = format!("{st:?}");
        let bad = [
            NgramConfig {
                embed_dim: 97,
                ..cfg
            },
            NgramConfig {
                heads_per_ngram: 0,
                ..cfg
            },
            NgramConfig { seed: 999, ..cfg },
            NgramConfig {
                eos_token_id: 1,
                ..cfg
            },
        ];
        for b in &bad {
            w.ngram = b;
            assert!(st.step(&r, &w, &hid[..ch], &[3]).is_err());
            assert_eq!(format!("{st:?}"), before);
        }
        // Token ids outside 0..vocab_size, then eps changed (1e-1 after 1e-6): refused, state unchanged.
        w.ngram = &cfg;
        for id in [-1, 100, i64::from(i32::MAX)] {
            assert!(st.step(&r, &w, &hid[..ch], &[id]).is_err());
            assert_eq!(format!("{st:?}"), before);
        }
        w.eps = 1e-1;
        assert!(st.step(&r, &w, &hid[..ch], &[3]).is_err());
        assert_eq!(format!("{st:?}"), before);
        w.eps = eps;
        for id in [0, 99] {
            assert!(st.step(&r, &w, &hid[..ch], &[id]).is_ok());
        }
        // First overflows c*h; second overflows ch*k (empty input passes the length check).
        for (hc, hh) in [(usize::MAX, 2), (2, usize::MAX / 2)] {
            st.layout = (hc, hh, k, cfg.ngram_size);
            w.shape = (hc, hh, k);
            assert!(st.step(&r, &w, &[], &[]).is_err());
        }
        let f32s = |xs: &[i8]| xs.iter().map(|&v| v as f32 * 0.0625).collect::<Vec<_>>();
        let s1 = |xs: &[f32]| xs.iter().map(|&v| v - 1.0).collect::<Vec<_>>();
        let (tf, kf, vf, hk, hq, hc) = (f32s(&ti), f32s(&ki), f32s(&vi), s1(&nk), s1(&nq), s1(&nc));
        let pp = PleParams {
            ngram: &cfg,
            hidden_size: h,
            hc_count: c,
            kernel: k,
            eps,
            table: &tf,
            key_proj: &kf,
            value_proj: &vf,
            norm_key: &hk,
            norm_query: &hq,
            norm_conv: &hc,
            conv_w: &cw,
        };
        let dlt = ple_forward(&pp, &hid, &ids).unwrap();
        for ((&a, &x), &d) in got.iter().zip(&hid).zip(&dlt) {
            assert!((a - (x + d)).abs() < 1e-5, "got={a} want={}", x + d);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_row_cache_hits_on_repeated_ngrams_clears_on_reset_and_caps_size() {
        assert_eq!(PLE_ROW_CACHE_MAX_ROWS, 512);
        assert!(can_cache_ple_row(0));
        assert!(can_cache_ple_row(511));
        assert!(!can_cache_ple_row(512));

        let (c, h, k, ch, rows, rw, e, eps) = (2, 4, 3, 8, 32usize, 32usize, 64usize, 1e-6f32);
        let cfg = NgramConfig {
            vocab_size: 100,
            ngram_size: 2,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 10,
            seed: 42,
            eos_token_id: 0,
            embed_dim: e,
            ple_layer_index: 0,
        };
        let ti: Vec<_> = (0..rows * rw).map(|i| (i % 17) as i8 - 8).collect();
        let ki: Vec<_> = (0..ch * e).map(|i| (i % 13) as i8 - 6).collect();
        let vi: Vec<_> = (0..h * e).map(|i| (i % 11) as i8 - 5).collect();
        let cw = [0.25f32, -0.5, 0.75, -0.25, 0.5, -0.75].repeat(4);
        let cw16: Vec<u8> = cw
            .iter()
            .copied()
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect();
        let dir = std::env::temp_dir().join(format!("qwen4-ple-rowcache-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let (p0, p1) = (dir.join("s0.gguf"), dir.join("s1.gguf"));
        let (t_c, tb) = ("blk.1.ple_conv1d.weight", q8(&ti, 0.0625));
        let (dc, dt) = ([k as u64, ch as u64], [rw as u64, rows as u64]);
        shard(&p0, 0, 2, &[(t_c, GGUF_TYPE_F16, &dc, &cw16)]);
        shard(&p1, 1, 2, &[(ENGRAM_TENSOR, GGUF_TYPE_Q8_0, &dt, &tb)]);
        let r = Qwen4SplitReader::open(&[&p0, &p1]).unwrap();
        let dec = decode_ple_conv1d(&r, t_c, ch, k).unwrap();
        let nk = vec![1.0f32; ch];
        let (kb, vb) = (q8(&ki, 0.0625), q8(&vi, 0.0625));
        let qm = |n, r, b| QMat::new(n, GGUF_TYPE_Q8_0, &[r as u64, e as u64], b).unwrap();
        let w = PleGgufWeights {
            ngram: &cfg,
            shape: (c, h, k),
            eps,
            projs: [qm("k", ch, &kb), qm("v", h, &vb)],
            norms: [&nk, &nk, &nk],
            conv_w: &dec,
        };
        let mut st = PleGgufState::new(&cfg, c, h, k, eps).unwrap();
        let hid1 = vec![0.1f32; ch];
        // Failed step (NaN hid) must not populate row_cache.
        assert!(st.step(&r, &w, &vec![f32::NAN; ch], &[5]).is_err());
        assert!(st.row_cache.is_empty());
        // Failed step AFTER gather (finite inputs, huge norms[2]*conv_w -> Inf ple_out) MUST NOT
        // populate row_cache (kills moving commit_fetched_rows above ensure_finite("ple_out")).
        let (huge_n, huge_cw) = (vec![1e38f32; ch], vec![1e38f32; ch * k]);
        let w_inf = PleGgufWeights {
            ngram: &cfg,
            shape: (c, h, k),
            eps,
            projs: [qm("k", ch, &kb), qm("v", h, &vb)],
            norms: [&nk, &nk, &huge_n],
            conv_w: &huge_cw,
        };
        let err_inf = st
            .step(&r, &w_inf, &hid1, &[5])
            .expect_err("Inf ple_out must fail ensure_finite after gather");
        assert!(err_inf.contains("ple_out"), "{err_inf}");
        assert!(st.row_cache.is_empty());

        // Step [5, 5] caches both (eos, 5) and (5, 5) rows and populates conv/ngram state.
        st.step(&r, &w, &vec![0.1f32; 2 * ch], &[5, 5]).unwrap();
        assert!(!st.row_cache.is_empty());

        // Failing step AFTER gather on non-empty state (new token [7] + huge norms[2]*conv_w -> Inf)
        // must leave row_cache, conv, and ngram completely unchanged.
        let before_inf = format!("{st:?}");
        let err_inf2 = st
            .step(&r, &w_inf, &hid1, &[7])
            .expect_err("post-gather Inf ple_out on warm state must fail");
        assert!(err_inf2.contains("ple_out"), "{err_inf2}");
        assert_eq!(format!("{st:?}"), before_inf);

        // Compute fresh uncached reference output for [5] before truncating shard 1.
        let mut ref_st = PleGgufState::new(&cfg, c, h, k, eps).unwrap();
        ref_st.step(&r, &w, &vec![0.1f32; 2 * ch], &[5, 5]).unwrap();
        ref_st.row_cache.clear();
        let ref_out = ref_st.step(&r, &w, &hid1, &[5]).unwrap();
        assert!(ref_out.iter().any(|&v| v.abs() > 1e-6));

        // Truncate shard 1 in-place: next step [5] hashes (5, 5) again and MUST hit row_cache
        // with exact value parity against the uncached reference (kills storing zeroed rows).
        std::fs::write(&p1, b"").unwrap();
        let cached_out = st
            .step(&r, &w, &hid1, &[5])
            .expect("repeated (5,5) n-gram must hit in-memory row_cache");
        assert_eq!(cached_out, ref_out);

        // Driving commit_fetched_rows past 512 enforces the live 512-row cap (kills removing cap check).
        let extra: Vec<(i64, Vec<f32>)> = (1000..1600).map(|id| (id, vec![0.0; rw])).collect();
        st.commit_fetched_rows(extra);
        assert_eq!(st.row_cache.len(), 512);

        // reset() clears row_cache so subsequent step against truncated shard fails cleanly.
        st.reset();
        assert!(st.row_cache.is_empty());
        assert!(st.step(&r, &w, &hid1, &[5]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn grouped_rms_inplace_and_gate_val_dot_match_reference_values() {
        let w = [1.0f32, 2.0, 2.0, 1.0];
        let gr = grouped_rms(
            &[3.0, 0.0, 0.0, 4.0, -1.0, 0.0, 0.0, 0.0, 99.0],
            &w,
            2,
            1e-6,
        );
        assert_eq!(gr.len(), 8);
        assert!((gr[0] - 1.414_213_4).abs() < 3e-7 && gr[1] == 0.0);
        assert!(gr[2] == 0.0 && (gr[3] - 1.414_213_5).abs() < 3e-7);
        // Negative cycled group 2 kills .cycle() removal and abs()/negation; group 3 kills eps=0.
        assert!((gr[4] + 1.414_212_2).abs() < 3e-7 && gr[5] == 0.0);
        assert_eq!(&gr[6..8], &[0.0, 0.0]);
        // Small-norm group makes eps=1e-6 load-bearing (kills eps 1e-6 -> 5e-6 shift by ~0.39).
        let gr_eps = grouped_rms(&[1e-3, 0.0], &[1.0, 1.0], 2, 1e-6);
        assert_eq!(gr_eps.len(), 2);
        assert!((gr_eps[0] - 0.816_496_6).abs() < 1e-6 && gr_eps[1] == 0.0);
        assert!(grouped_rms(&[1.0, 2.0, 3.0, 4.0], &[], 2, 1e-6).is_empty());
        assert!(grouped_rms(&[1.0, 2.0], &[1.0, 2.0], 0, 1e-6).is_empty());

        // Covers r=4 (kills dropping .sqrt()), r=0.5e-8 (kills .max(1e-6) mutants), r=0, r=-1.
        let key = [
            4.0f32, 0.0, 0.0, 0.0, 1e-8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0,
        ];
        let qry = [
            2.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 0.0, 0.0, 0.0,
        ];
        let gv = gate_val(&key, &qry, &[10.0, -2.0, 0.0, 4.0], 4, 4);
        assert_eq!(gv.len(), 16);
        assert!((gv[0] - 8.807_971).abs() < 1e-5 && (gv[1] + 1.761_594_2).abs() < 1e-5);
        assert!((gv[4] - 5.002_5).abs() < 1e-5 && (gv[5] + 1.000_5).abs() < 1e-5);
        assert!((gv[8] - 5.0).abs() < 1e-6 && (gv[9] + 1.0).abs() < 1e-6);
        assert!((gv[12] - 2.689_414_3).abs() < 1e-5 && (gv[13] + 0.537_882_86).abs() < 1e-5);

        // Two-row c=2, h=4 (ch=8) with non-zero entries only at indices 11 and 14 kills
        // t*ch -> t, t*ch -> t*h, and t*ch -> 0 stride mutants.
        let mut k2 = [0.0f32; 16];
        let mut q2 = [0.0f32; 16];
        (k2[11], q2[11], k2[14], q2[14]) = (4.0, 2.0, -2.0, 1.0);
        let gv2 = gate_val(&k2, &q2, &[10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0], 2, 4);
        assert_eq!(gv2.len(), 16);
        assert!((gv2[0] - 5.0).abs() < 1e-6 && (gv2[4] - 5.0).abs() < 1e-6);
        assert!((gv2[8] - 8.807_971).abs() < 1e-5 && (gv2[12] - 2.689_414_3).abs() < 1e-5);

        // Odd length h=5 verifies non-multiple-of-4 gate_val dot on host scalar dot_f32_fast.
        let gv5 = gate_val(
            &[1.0, 1.0, 1.0, 1.0, 5.0],
            &[1.0, 0.0, 0.0, 0.0, 1.0],
            &[10.0, 0.0, 0.0, 0.0, 1.0],
            1,
            5,
        );
        assert_eq!(gv5.len(), 5);
        assert!((gv5[0] - 8.372_726).abs() < 1e-5 && (gv5[4] - 0.837_272_6).abs() < 1e-5);
    }

    #[test]
    fn resident_ple_preload_parser_budget_and_row_bounds() {
        // 1. parse_meminfo_available_bytes: valid, missing, non-numeric, wrong unit, overflow.
        assert_eq!(
            parse_meminfo_available_bytes("MemTotal: 1000 kB\nMemAvailable: 2048 kB\n")
                .expect("valid meminfo"),
            2048 * 1024
        );
        assert!(parse_meminfo_available_bytes("MemTotal: 1000 kB\n").is_err());
        assert!(parse_meminfo_available_bytes("MemAvailable: abc kB\n").is_err());
        assert!(parse_meminfo_available_bytes("MemAvailable: 2048 MB\n").is_err());
        assert!(parse_meminfo_available_bytes("MemAvailable: 18446744073709551615 kB\n").is_err());

        // 2. host_available_ram_bytes_from: temp file + nonexistent file (never reads host /proc).
        let dir = std::env::temp_dir().join(format!("apr-ple-meminfo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let mf = dir.join("meminfo");
        std::fs::write(&mf, "MemAvailable: 1024 kB\n").expect("write meminfo");
        assert_eq!(
            host_available_ram_bytes_from(&mf).expect("read meminfo"),
            1024 * 1024
        );
        assert!(host_available_ram_bytes_from(&dir.join("missing")).is_err());

        // 3. should_preload_ple_table exact boundaries (0, None, need - 1, need, overflow).
        let tbl = 1024u64;
        let need = tbl + PLE_RESIDENT_HEADROOM_BYTES;
        assert!(!should_preload_ple_table(0, Some(need)));
        assert!(!should_preload_ple_table(tbl, None));
        assert!(!should_preload_ple_table(tbl, Some(need - 1)));
        assert!(should_preload_ple_table(tbl, Some(need)));
        assert!(!should_preload_ple_table(u64::MAX, Some(u64::MAX)));

        // 4. gather_ple_row_with exact boundaries on resident buffer (last row, == rows, short buf).
        let gguf = dir.join("ple_res.gguf");
        let rows = 4u64;
        let width = 8usize;
        let data: Vec<f32> = (0..(rows as usize * width))
            .map(|i| (i as f32 + 1.0) * 0.25)
            .collect();
        let bytes = crate::gguf::format_factory::GGUFBuilder::new()
            .add_u32("split.no", 0)
            .add_u32("split.count", 1)
            .add_u32("split.tensors.count", 1)
            .add_f32_tensor(ENGRAM_TENSOR, &[rows, width as u64], &data)
            .build();
        std::fs::write(&gguf, bytes).expect("write gguf");
        let r = Qwen4SplitReader::open_from_shard(&gguf).expect("open");
        let raw = r.read_tensor_bytes(ENGRAM_TENSOR).expect("read raw");
        let disk_last = gather_ple_row(&r, ENGRAM_TENSOR, (rows - 1) as i64).expect("disk last");
        let res_last = gather_ple_row_with(&r, ENGRAM_TENSOR, (rows - 1) as i64, Some(&raw))
            .expect("res last");
        assert_eq!(res_last, disk_last);
        assert!(gather_ple_row_with(&r, ENGRAM_TENSOR, rows as i64, Some(&raw)).is_err());
        assert!(gather_ple_row_with(&r, ENGRAM_TENSOR, -1, Some(&raw)).is_err());
        assert!(gather_ple_row_with(
            &r,
            ENGRAM_TENSOR,
            (rows - 1) as i64,
            Some(&raw[..raw.len() - 1])
        )
        .is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
