//! `qwen4_exp` gated RMSNorm, n-gram hashed embedding and per-layer embedding
//! (PLE) with its dilated causal conv (#7175, master #7169).
//!
//! Pure fp32 CPU reference ops on row-major slices, validated against the
//! transformers goldens in `tests/fixtures/qwen4_exp/goldens/` by
//! `tests/qwen4_exp_embed_parity.rs`. Decode (#7332): [`NgramState`] carries
//! the n-gram context and [`PleState`] the dilated-conv history. Reference:
//! `modeling_qwen4_exp.py` @ transformers 36e937ae7 (`RMSNormGated` :170,
//! `NGramEmbedding` :1037-1178, `PLELayer` :1180-1253).

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;
/// Largest prime index `head_tables` walks to (`ple_layer_index * heads + heads`).
const MAX_PRIME_INDEX: usize = 1024;
/// Largest conv history in f32 values (`(kernel - 1) * ngram_size * C * H`) (#8502).
const MAX_CONV_HISTORY: usize = 1 << 26;

/// Activation applied to the gate in [`gated_rms_norm`] (`output_gate_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateAct {
    /// `output_gate_type = "sigmoid"` (Qwen 4).
    Sigmoid,
    /// `output_gate_type = "silu"` (Qwen 3.5).
    Silu,
}

/// N-gram hashed embedding hyperparameters (one PLE layer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramConfig {
    /// Unigram vocabulary size (divisor bound of the multipliers).
    pub vocab_size: u64,
    /// `ngram_size` (n-grams 2..=ngram_size are hashed).
    pub ngram_size: usize,
    /// Hash heads per n-gram order.
    pub heads_per_ngram: usize,
    /// `ngram_vocab_size_base` (head vocab = nth prime after `base - 1`).
    pub ngram_vocab_size_base: u64,
    /// `config.seed` (default 1234; read it from the checkpoint config).
    pub seed: u64,
    /// EOS id; resets n-gram segments.
    pub eos_token_id: i64,
    /// `ple_embed_dim` (output width of the embedding).
    pub embed_dim: usize,
    /// Position of this layer in `ple_layer_ids`.
    pub ple_layer_index: usize,
}

/// Explicit GGUF PLE n-gram hash tables (`qwen4exp.ple.{layer_multipliers,head_vocab_sizes,head_offsets}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHashTables {
    /// Per-order positive hash multipliers (`len == ngram_size`).
    pub multipliers: Vec<u64>,
    /// Per-head `(vocab_size, offset)` pairs (`len == (ngram_size - 1) * heads_per_ngram`).
    pub heads: Vec<(u64, u64)>,
}

impl PleHashTables {
    /// Validates table lengths and `i32` row-index bounds against `cfg` (`llama.cpp` `qwen4exp.cpp`).
    #[rustfmt::skip]
    pub fn validate(&self, cfg: &NgramConfig) -> Result<(), NgramError> {
        cfg.validate()?;
        let max = i32::MAX as u64;
        if self.multipliers.len() != cfg.ngram_size || self.multipliers.contains(&0) {
            return Err(NgramError::Config { field: "ple.layer_multipliers", reason: "invalid" });
        }
        if self.heads.len() != cfg.head_count()? || !self.heads.iter().all(|&(s, o)| s > 0 && s <= max && o <= max && o.checked_add(s).is_some_and(|e| e <= max)) {
            return Err(NgramError::Config { field: "ple.head_offsets", reason: "invalid head table" });
        }
        Ok(())
    }
}

/// PLE parameters (borrowed row-major slices in torch layouts).
pub struct PleParams<'a> {
    /// N-gram embedding config; the conv dilation equals `ngram.ngram_size`.
    pub ngram: &'a NgramConfig,
    /// Model hidden size `H`.
    pub hidden_size: usize,
    /// Hyper-connection stream count `C`.
    pub hc_count: usize,
    /// `ple_conv_kernel_size`.
    pub kernel: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// N-gram embedding table `[rows, embed_dim / ngram_heads]`.
    pub table: &'a [f32],
    /// `key_proj.weight` `[C*H, embed_dim]`.
    pub key_proj: &'a [f32],
    /// `value_proj.weight` `[H, embed_dim]`.
    pub value_proj: &'a [f32],
    /// `norm_key.weight` `[C*H]` (offset form, scale is `1 + w`).
    pub norm_key: &'a [f32],
    /// `norm_query.weight` `[C*H]`.
    pub norm_query: &'a [f32],
    /// `norm_conv.weight` `[C*H]`.
    pub norm_conv: &'a [f32],
    /// `conv1d.weight` `[C*H, 1, kernel]`.
    pub conv_w: &'a [f32],
}

/// Refusals from the n-gram / PLE functions (#8458): named, never silent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NgramError {
    /// A config field is zero or breaks a shape invariant.
    Config {
        /// Offending config field.
        field: &'static str,
        /// Why it is refused.
        reason: &'static str,
    },
    /// A hashed row index falls outside the embedding table.
    RowOutOfRange {
        /// The hashed row index that was refused.
        row: i64,
        /// Rows the table actually holds.
        rows: usize,
    },
    /// Output length differs from `ids * embed_dim`.
    Length {
        /// Values produced.
        got: usize,
        /// Values expected.
        want: usize,
    },
}

impl std::fmt::Display for NgramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config { field, reason } => write!(f, "invalid n-gram config: {field} {reason}"),
            Self::RowOutOfRange { row, rows } => {
                write!(f, "n-gram row {row} out of range for table of {rows} rows")
            },
            Self::Length { got, want } => {
                write!(f, "n-gram embedding has {got} values, expected {want}")
            },
        }
    }
}

impl std::error::Error for NgramError {}

impl NgramConfig {
    /// Hash heads over all n-gram orders, `(ngram_size - 1) * heads_per_ngram`,
    /// computed with checked arithmetic: an overflow is refused by name (#8458).
    pub fn head_count(&self) -> Result<usize, NgramError> {
        self.ngram_size
            .checked_sub(1)
            .and_then(|orders| orders.checked_mul(self.heads_per_ngram))
            .ok_or(NgramError::Config {
                field: "heads_per_ngram",
                reason: "overflows the n-gram head count",
            })
    }

    /// Refuses a config the hashing and lookup cannot represent (#8458).
    pub fn validate(&self) -> Result<(), NgramError> {
        let bad = |field, reason| Err(NgramError::Config { field, reason });
        if self.vocab_size == 0 {
            return bad("vocab_size", "must be > 0");
        }
        if !(2..=64).contains(&self.ngram_size) {
            return bad("ngram_size", "must be in 2..=64");
        }
        if self.heads_per_ngram == 0 {
            return bad("heads_per_ngram", "must be > 0");
        }
        if !(1..=1 << 32).contains(&self.ngram_vocab_size_base) {
            return bad("ngram_vocab_size_base", "must be in 1..=2^32");
        }
        if !(1..=1 << 20).contains(&self.embed_dim) {
            return bad("embed_dim", "must be in 1..=2^20");
        }
        let heads = self.head_count()?;
        if self.embed_dim % heads != 0 {
            return bad("embed_dim", "must be divisible by the n-gram head count");
        }
        // Largest prime index `head_tables` reaches: ple_layer_index * heads + heads.
        let top = self
            .ple_layer_index
            .checked_mul(heads)
            .and_then(|p| p.checked_add(heads))
            .ok_or(NgramError::Config {
                field: "ple_layer_index",
                reason: "overflows the n-gram prime index",
            })?;
        // Capped: 30000 over base 2^32 took ~53 s per call (#8514).
        if top > MAX_PRIME_INDEX {
            return bad("ple_layer_index", "prime index must be <= 1024");
        }
        Ok(())
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Gated RMSNorm (`Qwen4ExpTextRMSNormGated`): `w * rmsnorm(x) * act(gate)`,
/// per row of `weight.len()`. The weight is plain `w`, not `1 + w`.
pub fn gated_rms_norm(x: &[f32], gate: &[f32], weight: &[f32], eps: f32, act: GateAct) -> Vec<f32> {
    let d = weight.len();
    if d == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(x.len().min(gate.len()));
    for (xr, zr) in x.chunks(d).zip(gate.chunks(d)) {
        let ms = crate::qwen4_hc_attn_wasm::dot_f32_fast(xr, xr) / xr.len() as f32;
        let inv = (ms + eps).sqrt().recip();
        match act {
            GateAct::Sigmoid => out.extend(
                xr.iter()
                    .zip(zr)
                    .zip(weight)
                    .map(|((&v, &z), &w)| w * (v * inv) * sigmoid(z)),
            ),
            GateAct::Silu => out.extend(
                xr.iter()
                    .zip(zr)
                    .zip(weight)
                    .map(|((&v, &z), &w)| w * (v * inv) * silu(z)),
            ),
        }
    }
    out
}

fn splitmix64(value: u64) -> u64 {
    let v = value.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    let v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// Per-layer hash multipliers (`_build_layer_multipliers`).
pub fn layer_multipliers(cfg: &NgramConfig) -> Vec<i64> {
    let half = ((i64::MAX as u64) / cfg.vocab_size.max(1) / 2).max(1);
    let base = cfg
        .seed
        .wrapping_add(PRIME_1.wrapping_mul(cfg.ple_layer_index as u64));
    (0..cfg.ngram_size as u64)
        .map(|i| {
            let s = base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1));
            (2 * (splitmix64(s) % half) + 1) as i64
        })
        .collect()
}

fn is_prime(v: u64) -> bool {
    if v < 2 || (v % 2 == 0 && v != 2) {
        return v == 2;
    }
    (3..)
        .step_by(2)
        .take_while(|d| d * d <= v)
        .all(|d| v % d != 0)
}

fn nth_prime_after(start: u64, count: usize) -> Option<u64> {
    let mut p = start;
    for _ in 0..count {
        p = p.checked_add(1)?;
        while !is_prime(p) {
            p = p.checked_add(1)?;
        }
    }
    Some(p)
}

/// Per-head `(vocab_size, offset)` pairs for the n-gram table.
pub fn head_tables(cfg: &NgramConfig) -> Result<Vec<(u64, u64)>, NgramError> {
    cfg.validate()?;
    let heads = cfg.head_count()?;
    let prime_err = || NgramError::Config {
        field: "ngram_vocab_size_base",
        reason: "overflows the n-gram prime search",
    };
    // One walk (#8514): head h is the prime after head h-1, so the search is
    // linear in the head count instead of re-walking from the base per head.
    let mut p = nth_prime_after(cfg.ngram_vocab_size_base - 1, cfg.ple_layer_index * heads)
        .ok_or_else(prime_err)?;
    let mut off: u64 = 0;
    (0..heads)
        .map(|_| -> Result<(u64, u64), NgramError> {
            p = nth_prime_after(p, 1).ok_or_else(prime_err)?;
            let pair = (p, off);
            off = off
                .checked_add(p)
                .filter(|&s| i64::try_from(s).is_ok())
                .ok_or(NgramError::Config {
                    field: "ngram_vocab_size_base",
                    reason: "overflows the summed n-gram table offsets",
                })?;
            Ok(pair)
        })
        .collect()
}

/// `_shift_right_ignore_eos` for one sequence: positions that cross an EOS
/// boundary or fall before the start become EOS.
fn shift_ignore_eos(hist: &[i64], shift: usize, eos: i64) -> Vec<i64> {
    let mut seg_start = 0usize;
    let mut out = Vec::with_capacity(hist.len());
    for (p, &tok) in hist.iter().enumerate() {
        let valid = p >= shift && p - seg_start >= shift;
        out.push(if shift == 0 {
            tok
        } else if valid {
            hist[p - shift]
        } else {
            eos
        });
        if tok == eos {
            seg_start = p + 1;
        }
    }
    out
}

/// Hashed n-gram table ids for one sequence: `[len(ids), ngram_heads]`
/// row-major. `ctx` is the previous `ngram_size - 1` tokens (default EOS).
pub fn ngram_ids(
    cfg: &NgramConfig,
    ids: &[i64],
    ctx: Option<&[i64]>,
) -> Result<Vec<i64>, NgramError> {
    cfg.validate()?;
    let ctx_len = cfg.ngram_size - 1;
    let mut hist: Vec<i64> = match ctx {
        Some(c) => c.to_vec(),
        None => vec![cfg.eos_token_id; ctx_len],
    };
    hist.extend_from_slice(ids);
    let shifted: Vec<Vec<i64>> = (0..cfg.ngram_size)
        .map(|k| shift_ignore_eos(&hist, k, cfg.eos_token_id))
        .collect();
    let mult = layer_multipliers(cfg);
    let heads = head_tables(cfg)?;
    let first = hist.len() - ids.len();
    let mut out = Vec::with_capacity(ids.len() * heads.len());
    for p in first..hist.len() {
        for n in 2..=cfg.ngram_size {
            let mixed = (0..n).fold(0i64, |acc, j| {
                let t = shifted[j][p].wrapping_mul(mult[j]);
                if j == 0 {
                    t
                } else {
                    acc ^ t
                }
            });
            let lo = (n - 2) * cfg.heads_per_ngram;
            for &(size, off) in &heads[lo..lo + cfg.heads_per_ngram] {
                out.push(mixed.rem_euclid(size as i64) + off as i64);
            }
        }
    }
    Ok(out)
}

/// Hashed n-gram table ids using explicit GGUF hash tables (`llama.cpp@0a59041a37`).
pub fn ngram_ids_with_tables(
    cfg: &NgramConfig,
    ids: &[i64],
    ctx: Option<&[i64]>,
    tables: &PleHashTables,
) -> Result<Vec<i64>, NgramError> {
    tables.validate(cfg)?;
    let mut hist = ctx.map_or_else(|| vec![cfg.eos_token_id; cfg.ngram_size - 1], Vec::from);
    hist.extend_from_slice(ids);
    let sh: Vec<_> = (0..cfg.ngram_size)
        .map(|k| shift_ignore_eos(&hist, k, cfg.eos_token_id))
        .collect();
    let mut out = Vec::with_capacity(ids.len() * tables.heads.len());
    for p in (hist.len() - ids.len())..hist.len() {
        for n in 2..=cfg.ngram_size {
            let mixed = (0..n).fold(0u64, |acc, j| {
                acc ^ (sh[j][p] as u64).wrapping_mul(tables.multipliers[j])
            });
            let lo = (n - 2) * cfg.heads_per_ngram;
            for &(size, off) in &tables.heads[lo..lo + cfg.heads_per_ngram] {
                out.push((mixed % size + off) as i64);
            }
        }
    }
    Ok(out)
}

/// Table lookup of hashed ids `[tokens, ngram_heads]` -> `[tokens, embed_dim]`.
/// A row outside the table is refused by name, never dropped (#8458).
fn lookup(cfg: &NgramConfig, table: &[f32], hashed: &[i64]) -> Result<Vec<f32>, NgramError> {
    cfg.validate()?;
    let heads = cfg.head_count()?;
    let w = cfg.embed_dim / heads;
    let mut out = Vec::with_capacity(hashed.len() * w);
    for &row in hashed {
        let slice = usize::try_from(row).ok().and_then(|r| {
            let s = r.checked_mul(w)?;
            table.get(s..s.checked_add(w)?)
        });
        match slice {
            Some(r) => out.extend_from_slice(r),
            None => {
                return Err(NgramError::RowOutOfRange {
                    row,
                    rows: table.len() / w,
                })
            },
        }
    }
    let want = hashed.len() / heads * cfg.embed_dim;
    if out.len() != want {
        return Err(NgramError::Length {
            got: out.len(),
            want,
        });
    }
    Ok(out)
}

/// N-gram hashed embedding for one sequence: `[len(ids), embed_dim]`.
pub fn ngram_embed(cfg: &NgramConfig, table: &[f32], ids: &[i64]) -> Result<Vec<f32>, NgramError> {
    lookup(cfg, table, &ngram_ids(cfg, ids, None)?)
}

/// Decode-time n-gram context carry-over (#7332): the last `ngram_size - 1`
/// token ids of the sequence so far (EOS before the first token).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramState {
    ctx: Vec<i64>,
}

impl NgramState {
    /// Fresh state for a new sequence.
    pub fn new(cfg: &NgramConfig) -> Self {
        Self {
            ctx: vec![cfg.eos_token_id; cfg.ngram_size.saturating_sub(1)],
        }
    }

    /// The carried context.
    pub fn context(&self) -> &[i64] {
        &self.ctx
    }

    /// Hashed ids for the next chunk `ids` and the context they leave behind.
    /// Nothing is committed here, so a refusal later leaves `self` untouched.
    fn plan(&self, cfg: &NgramConfig, ids: &[i64]) -> Result<(Vec<i64>, Vec<i64>), NgramError> {
        let out = ngram_ids(cfg, ids, Some(&self.ctx))?;
        let keep = self.ctx.len();
        let mut hist = self.ctx.clone();
        hist.extend_from_slice(ids);
        let next = hist.split_off(hist.len() - keep);
        Ok((out, next))
    }

    /// Hashed ids for the next chunk `ids`, then carries its tail forward.
    pub fn ids(&mut self, cfg: &NgramConfig, ids: &[i64]) -> Result<Vec<i64>, NgramError> {
        let (out, next) = self.plan(cfg, ids)?;
        self.ctx = next;
        Ok(out)
    }

    /// Hashed ids for `ids` using explicit GGUF hash tables, then carries tail forward.
    #[rustfmt::skip]
    pub fn ids_with_tables(&mut self, cfg: &NgramConfig, ids: &[i64], tables: &PleHashTables) -> Result<Vec<i64>, NgramError> {
        let out = ngram_ids_with_tables(cfg, ids, Some(&self.ctx), tables)?;
        let keep = self.ctx.len(); self.ctx.extend_from_slice(ids); self.ctx.drain(..self.ctx.len() - keep);
        Ok(out)
    }

    /// Embedding of the next chunk `ids` (`[len(ids), embed_dim]`). The context
    /// advances only after the lookup succeeds (#8458).
    pub fn embed(
        &mut self,
        cfg: &NgramConfig,
        table: &[f32],
        ids: &[i64],
    ) -> Result<Vec<f32>, NgramError> {
        let (hashed, next) = self.plan(cfg, ids)?;
        let out = lookup(cfg, table, &hashed)?;
        self.ctx = next;
        Ok(out)
    }
}

/// `y = x @ w^T` with `w` as `[out, inp]`, `x` as `[rows, inp]`.
fn linear(x: &[f32], w: &[f32], inp: usize, out: usize) -> Vec<f32> {
    x.chunks(inp)
        .flat_map(|row| {
            w.chunks(inp)
                .take(out)
                .map(|wr| row.iter().zip(wr).map(|(a, b)| a * b).sum::<f32>())
        })
        .collect()
}

/// Grouped RMSNorm with `(1 + w)` scale; `x` rows are `weight.len()` wide and
/// are split into groups of `group` normalised independently.
fn grouped_rms_norm(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let d = weight.len();
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        for (gi, g) in row.chunks(group).enumerate() {
            let ms = g.iter().map(|v| v * v).sum::<f32>() / g.len() as f32;
            let inv = (ms + eps).sqrt().recip();
            let base = gi * group;
            out.extend(
                g.iter()
                    .enumerate()
                    .map(|(i, v)| v * inv * (1.0 + weight[base + i])),
            );
        }
    }
    out
}

/// Depthwise dilated causal conv + SiLU over `x: [seq, ch]`; `w: [ch, kernel]`.
fn dilated_causal_conv_silu(
    x: &[f32],
    w: &[f32],
    ch: usize,
    kernel: usize,
    dil: usize,
) -> Vec<f32> {
    let seq = x.len() / ch.max(1);
    let mut out = vec![0.0f32; seq * ch];
    for s in 0..seq {
        for c in 0..ch {
            let acc: f32 = (0..kernel)
                .filter_map(|j| {
                    let back = (kernel - 1 - j) * dil;
                    s.checked_sub(back)
                        .map(|t| w[c * kernel + j] * x[t * ch + c])
                })
                .sum();
            out[s * ch + c] = silu(acc);
        }
    }
    out
}

/// Per-stream signed-sqrt sigmoid gate, applied to `value` (`[seq, H]`),
/// returning `gated_value` `[seq, C*H]`.
fn gate_value(key: &[f32], query: &[f32], value: &[f32], h: usize, c: usize) -> Vec<f32> {
    let scale = (h as f32).sqrt();
    let mut out = Vec::with_capacity(key.len());
    for ((kr, qr), vr) in key
        .chunks(c * h)
        .zip(query.chunks(c * h))
        .zip(value.chunks(h))
    {
        for (kc, qc) in kr.chunks(h).zip(qr.chunks(h)) {
            let raw = kc.iter().zip(qc).map(|(a, b)| a * b).sum::<f32>() / scale;
            let g = raw.abs().max(1e-6).sqrt()
                * if raw < 0.0 {
                    -1.0
                } else if raw > 0.0 {
                    1.0
                } else {
                    0.0
                };
            out.extend(vr.iter().map(|v| sigmoid(g) * v));
        }
    }
    out
}

impl PleParams<'_> {
    /// Refuses zero or overflowing dimensions before the conv history is sized
    /// (#8502). Returns `(C*H, conv history length)`; kernel 0 has an empty
    /// history. Cold states built with placeholder weights need only this much.
    fn history_len(&self) -> Result<(usize, usize), NgramError> {
        let cfg_err = |field, reason| NgramError::Config { field, reason };
        for (field, v) in [
            ("hidden_size", self.hidden_size),
            ("hc_count", self.hc_count),
        ] {
            if v == 0 {
                return Err(cfg_err(field, "must be > 0"));
            }
        }
        let ch = self
            .hc_count
            .checked_mul(self.hidden_size)
            .ok_or_else(|| cfg_err("hc_count", "times hidden_size overflows"))?;
        let hist = self
            .kernel
            .saturating_sub(1)
            .checked_mul(self.ngram.ngram_size)
            .and_then(|r| r.checked_mul(ch))
            .filter(|&n| n <= MAX_CONV_HISTORY)
            .ok_or_else(|| cfg_err("kernel", "conv history overflows or exceeds the cap"))?;
        Ok((ch, hist))
    }

    /// Refuses weight slices the forward pass cannot index or chunk, before any
    /// of them is touched (#8502). Returns `C*H`.
    fn shape(&self) -> Result<usize, NgramError> {
        let (ch, _) = self.history_len()?;
        let e = self.ngram.embed_dim;
        // `value_proj` is `[H, e]`, not `[C*H, e]`: `step` computes
        // `value = linear(&emb, p.value_proj, e, h)`, which emits H values per
        // token. Only `key_proj`, the norms and `conv_w` span C*H.
        let expect = [
            ("key_proj", self.key_proj.len(), ch.checked_mul(e)),
            (
                "value_proj",
                self.value_proj.len(),
                self.hidden_size.checked_mul(e),
            ),
            ("norm_key", self.norm_key.len(), Some(ch)),
            ("norm_query", self.norm_query.len(), Some(ch)),
            ("norm_conv", self.norm_conv.len(), Some(ch)),
            ("conv_w", self.conv_w.len(), ch.checked_mul(self.kernel)),
        ];
        if let Some((field, _, _)) = expect.iter().find(|(_, got, want)| Some(*got) != *want) {
            return Err(NgramError::Config {
                field,
                reason: "does not match its shape",
            });
        }
        Ok(ch)
    }
}

/// PLE for one sequence: `hidden: [seq, C*H]`, `ids: [seq]` -> `[seq, C*H]`.
pub fn ple_forward(p: &PleParams<'_>, hidden: &[f32], ids: &[i64]) -> Result<Vec<f32>, NgramError> {
    PleState::new(p)?.step(p, hidden, ids)
}

/// Decode-time PLE state for one sequence (#7332): the n-gram context and the
/// last `(kernel - 1) * dilation` rows of the conv input (normed gated value,
/// `[rows, C*H]`, zeros before the first token).
#[derive(Debug, Clone)]
pub struct PleState {
    ngram: NgramState,
    conv: Vec<f32>,
    /// `(hc_count, hidden_size, kernel, ngram_size)` the history was built for:
    /// a same-length history under another C/H split is a different layout.
    layout: (usize, usize, usize, usize),
}

impl PleState {
    /// Fresh state for a new sequence.
    pub fn new(p: &PleParams<'_>) -> Result<Self, NgramError> {
        p.ngram.validate()?;
        let (_, conv_len) = p.history_len()?;
        Ok(Self {
            ngram: NgramState::new(p.ngram),
            conv: vec![0.0; conv_len],
            layout: Self::layout_of(p),
        })
    }

    fn layout_of(p: &PleParams<'_>) -> (usize, usize, usize, usize) {
        (p.hc_count, p.hidden_size, p.kernel, p.ngram.ngram_size)
    }

    /// Carried n-gram context.
    pub fn ngram(&self) -> &NgramState {
        &self.ngram
    }

    /// True when the conv history is bit-exact `0.0`, i.e. no chunk has been
    /// stepped since the state was built or reset.
    pub fn is_cold(&self) -> bool {
        self.conv.iter().all(|v| v.to_bits() == 0)
    }

    pub(crate) fn conv(&self) -> &[f32] {
        &self.conv
    }

    pub(crate) fn ngram_mut(&mut self) -> &mut NgramState {
        &mut self.ngram
    }

    /// PLE of the next chunk: `hidden: [n, C*H]`, `ids: [n]` -> `[n, C*H]`.
    pub fn step(
        &mut self,
        p: &PleParams<'_>,
        hidden: &[f32],
        ids: &[i64],
    ) -> Result<Vec<f32>, NgramError> {
        let ch = p.shape()?;
        if ids.len().checked_mul(ch) != Some(hidden.len()) {
            return Err(NgramError::Config {
                field: "hidden",
                reason: "does not match ids x hc_count * hidden_size",
            });
        }
        if self.layout != Self::layout_of(p) || self.conv.len() != p.history_len()?.1 {
            return Err(NgramError::Config {
                field: "conv",
                reason: "state history does not match params",
            });
        }
        let (h, c, e) = (p.hidden_size, p.hc_count, p.ngram.embed_dim);
        let emb = self.ngram.embed(p.ngram, p.table, ids)?;
        let key = grouped_rms_norm(&linear(&emb, p.key_proj, e, c * h), p.norm_key, h, p.eps);
        let value = linear(&emb, p.value_proj, e, h);
        let query = grouped_rms_norm(hidden, p.norm_query, h, p.eps);
        let gv = gate_value(&key, &query, &value, h, c);
        let normed = grouped_rms_norm(&gv, p.norm_conv, h, p.eps);
        let skip = self.conv.len();
        let mut ext = std::mem::take(&mut self.conv);
        ext.extend_from_slice(&normed);
        let conv = dilated_causal_conv_silu(&ext, p.conv_w, c * h, p.kernel, p.ngram.ngram_size);
        self.conv = ext[ext.len() - skip..].to_vec();
        Ok(gv.iter().zip(&conv[skip..]).map(|(a, b)| a + b).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(ngram_size: usize, heads_per_ngram: usize, embed_dim: usize) -> NgramConfig {
        NgramConfig {
            vocab_size: 100,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base: 50,
            seed: 1234,
            eos_token_id: 0,
            embed_dim,
            ple_layer_index: 0,
        }
    }

    #[test]
    fn ngram_embed_short_table_is_refused_by_row() {
        // Empty table: every hashed row is out of range and must be named.
        let c = cfg(3, 1, 8);
        match ngram_embed(&c, &[], &[1i64, 2, 3]) {
            Err(NgramError::RowOutOfRange { row, rows }) => {
                assert!(row >= 0);
                assert_eq!(rows, 0);
            },
            other => panic!("expected RowOutOfRange, got {other:?}"),
        }
    }

    #[test]
    fn ngram_embed_full_table_has_exact_length() {
        let c = cfg(3, 1, 8);
        let table = vec![0.5f32; 10_000];
        let ids = [1i64, 2, 3];
        let got = ngram_embed(&c, &table, &ids).expect("table covers every row");
        assert_eq!(got.len(), ids.len() * c.embed_dim);
    }

    #[test]
    fn ngram_embed_non_divisible_embed_dim_is_refused() {
        // embed_dim 7 over 2 heads cannot give whole rows: refused, not floored to 6.
        let c = cfg(3, 1, 7);
        let table = vec![0.5f32; 1000];
        assert_eq!(
            ngram_embed(&c, &table, &[1i64, 2]),
            Err(NgramError::Config {
                field: "embed_dim",
                reason: "must be divisible by the n-gram head count",
            })
        );
    }

    #[test]
    fn zero_config_is_refused_not_underflow() {
        let mut base_zero = cfg(3, 1, 8);
        base_zero.ngram_vocab_size_base = 0;
        for c in [cfg(0, 1, 8), cfg(1, 1, 8), cfg(3, 0, 8), base_zero] {
            assert!(
                matches!(ngram_ids(&c, &[1, 2], None), Err(NgramError::Config { .. })),
                "ngram_ids accepted {c:?}"
            );
            assert!(
                matches!(head_tables(&c), Err(NgramError::Config { .. })),
                "head_tables accepted {c:?}"
            );
        }
    }

    #[test]
    fn refused_state_embed_leaves_context_untouched() {
        // A row refusal must not advance the carried n-gram context (#8458).
        let c = cfg(3, 1, 8);
        let mut st = NgramState::new(&c);
        let before = st.context().to_vec();
        assert!(matches!(
            st.embed(&c, &[], &[1i64]),
            Err(NgramError::RowOutOfRange { .. })
        ));
        assert_eq!(st.context(), before.as_slice());
    }

    struct PleVecs {
        table: Vec<f32>,
        key: Vec<f32>,
        value: Vec<f32>,
        norm: Vec<f32>,
        conv: Vec<f32>,
    }

    /// Correctly shaped PLE weights for H=2, C=1, kernel=2, embed_dim=8, one head.
    fn ple_vecs() -> PleVecs {
        PleVecs {
            table: vec![0.5; 8000],
            key: vec![0.1; 16],
            value: vec![0.1; 16],
            norm: vec![0.0; 2],
            conv: vec![0.1; 4],
        }
    }

    fn ple_params<'a>(c: &'a NgramConfig, v: &'a PleVecs) -> PleParams<'a> {
        PleParams {
            ngram: c,
            hidden_size: 2,
            hc_count: 1,
            kernel: 2,
            eps: 1e-6,
            table: &v.table,
            key_proj: &v.key,
            value_proj: &v.value,
            norm_key: &v.norm,
            norm_query: &v.norm,
            norm_conv: &v.norm,
            conv_w: &v.conv,
        }
    }

    #[test]
    fn ple_correct_shapes_still_run() {
        // Guards the refusals below against vacuity: the baseline must pass.
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        assert!(ple_forward(&ple_params(&c, &v), &[0.0; 2], &[1]).is_ok());
    }

    #[test]
    fn usize_max_kernel_is_refused_not_overflowed() {
        // kernel usize::MAX with ngram_size 2 overflowed `(kernel - 1) * ngram_size` (#8502).
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        let p = PleParams {
            kernel: usize::MAX,
            ..ple_params(&c, &v)
        };
        assert!(matches!(
            PleState::new(&p),
            Err(NgramError::Config {
                field: "kernel",
                ..
            })
        ));
    }

    #[test]
    fn zero_hc_or_hidden_is_refused_by_name_not_panicked() {
        // A zero-width chunk panicked in `chunks(0)` in the norm (hidden=0) or the gate (hc=0) (#8502).
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        for (hc, h) in [(0usize, 2usize), (1, 0)] {
            let p = PleParams {
                hc_count: hc,
                hidden_size: h,
                ..ple_params(&c, &v)
            };
            assert!(
                matches!(
                    ple_forward(&p, &[0.0; 2], &[1]),
                    Err(NgramError::Config { .. })
                ),
                "hc={hc} hidden={h} was accepted"
            );
        }
    }

    #[test]
    fn hc_times_hidden_overflow_is_refused_not_wrapped() {
        // usize::MAX streams x 2 hidden wraps `C*H` if multiplied unchecked (#8502).
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        let p = PleParams {
            hc_count: usize::MAX,
            ..ple_params(&c, &v)
        };
        assert!(matches!(
            ple_forward(&p, &[0.0; 2], &[1]),
            Err(NgramError::Config {
                field: "hc_count",
                ..
            })
        ));
    }

    #[test]
    fn empty_conv_w_is_refused_before_indexing() {
        // An empty conv weight indexed `w[c * kernel + j]` out of bounds (#8502).
        let c = cfg(2, 1, 8);
        let mut v = ple_vecs();
        v.conv.clear();
        assert!(matches!(
            ple_forward(&ple_params(&c, &v), &[0.0; 2], &[1]),
            Err(NgramError::Config {
                field: "conv_w",
                ..
            })
        ));
    }

    #[test]
    fn conv_history_cap_is_exact() {
        // ch = 2, ngram 2: history = 4 * (kernel - 1) against MAX_CONV_HISTORY (#8502).
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        let at = |kernel| {
            PleParams {
                kernel,
                ..ple_params(&c, &v)
            }
            .history_len()
        };
        assert_eq!(at(MAX_CONV_HISTORY / 4 + 1).unwrap().1, MAX_CONV_HISTORY);
        assert!(matches!(
            at(MAX_CONV_HISTORY / 4 + 2),
            Err(NgramError::Config {
                field: "kernel",
                ..
            })
        ));
    }

    #[test]
    fn ple_hidden_length_must_match_ids() {
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        assert!(matches!(
            ple_forward(&ple_params(&c, &v), &[0.0; 3], &[1]),
            Err(NgramError::Config {
                field: "hidden",
                ..
            })
        ));
    }

    #[test]
    fn ple_state_from_other_params_is_refused() {
        // State built for kernel 3 (history 8) must not step under kernel 2 (history 4) (#8502).
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        let conv3 = vec![0.1; 6];
        let p1 = PleParams {
            kernel: 3,
            conv_w: &conv3,
            ..ple_params(&c, &v)
        };
        let mut st = PleState::new(&p1).unwrap();
        let p2 = ple_params(&c, &v);
        assert!(matches!(
            st.step(&p2, &[0.0; 2], &[1]),
            Err(NgramError::Config { field: "conv", .. })
        ));
    }

    #[test]
    fn zero_kernel_has_empty_history_and_steps() {
        // Kernel 0 was accepted with an empty history before #8502; it must not panic.
        let c = cfg(2, 1, 8);
        let v = ple_vecs();
        let p = PleParams {
            kernel: 0,
            conv_w: &[],
            ..ple_params(&c, &v)
        };
        let mut st = PleState::new(&p).unwrap();
        assert!(st.step(&p, &[0.0; 2], &[1]).is_ok());
    }

    #[test]
    fn ple_state_from_other_ngram_size_is_refused() {
        // kernel 1 has an empty history, so only the stored layout tells ngram sizes apart (#8502).
        let v = ple_vecs();
        for (from, to) in [(2usize, 3usize), (3, 2)] {
            let (c1, c2) = (cfg(from, 1, 8), cfg(to, 1, 8));
            let p1 = PleParams {
                kernel: 1,
                conv_w: &v.conv[..2],
                ..ple_params(&c1, &v)
            };
            let p2 = PleParams {
                kernel: 1,
                conv_w: &v.conv[..2],
                ..ple_params(&c2, &v)
            };
            let mut st = PleState::new(&p1).unwrap();
            assert!(
                matches!(
                    st.step(&p2, &[0.0; 2], &[1]),
                    Err(NgramError::Config { field: "conv", .. })
                ),
                "ngram {from}->{to} accepted"
            );
        }
    }

    #[test]
    fn ple_state_refuses_other_c_h_split_of_equal_history() {
        // C=2,H=2 and C=1,H=4 both have 8 history floats (kernel 2, ngram 2): only
        // the recorded layout tells them apart, in both directions.
        let c = cfg(2, 1, 4);
        let (table, kp, n, cw) = (
            vec![0.5f32; 8000],
            vec![0.1; 16],
            vec![0.0; 4],
            vec![0.1; 8],
        );
        let (v_c2, v_c1) = (vec![0.1f32; 8], vec![0.1f32; 16]);
        let c2 = PleParams {
            ngram: &c,
            hidden_size: 2,
            hc_count: 2,
            kernel: 2,
            eps: 1e-6,
            table: &table,
            key_proj: &kp,
            value_proj: &v_c2,
            norm_key: &n,
            norm_query: &n,
            norm_conv: &n,
            conv_w: &cw,
        };
        let c1 = PleParams {
            hidden_size: 4,
            hc_count: 1,
            value_proj: &v_c1,
            ..c2
        };
        let mut st2 = PleState::new(&c2).expect("C=2 state");
        assert!(matches!(
            st2.step(&c1, &[0.0; 4], &[1]),
            Err(NgramError::Config { field: "conv", .. })
        ));
        let mut st1 = PleState::new(&c1).expect("C=1 state");
        assert!(matches!(
            st1.step(&c2, &[0.0; 4], &[1]),
            Err(NgramError::Config { field: "conv", .. })
        ));
    }

    #[test]
    fn overflowing_head_count_is_refused_not_wrapped() {
        // (2^32 + 1 - 1) * 2^32 = 2^64 wraps to 0 in release, panics in debug.
        let c = NgramConfig {
            ngram_size: 4_294_967_297,
            heads_per_ngram: 4_294_967_296,
            ..cfg(3, 1, 8)
        };
        assert!(
            matches!(c.validate(), Err(NgramError::Config { .. })),
            "validate accepted {c:?}"
        );
        assert!(matches!(
            ngram_ids(&c, &[1, 2], None),
            Err(NgramError::Config { .. })
        ));
        assert!(matches!(
            ngram_embed(&c, &[], &[1i64]),
            Err(NgramError::Config { .. })
        ));
    }

    #[test]
    fn ple_prime_bound_at_1024_is_accepted() {
        // top = 63 * 16 + 16 = 1024 is the last index the bound allows (#8514).
        let c = NgramConfig {
            heads_per_ngram: 16,
            embed_dim: 16,
            ple_layer_index: 63,
            ..cfg(2, 16, 16)
        };
        assert_eq!(c.validate(), Ok(()));
        assert!(head_tables(&c).is_ok());
    }

    #[test]
    fn ple_prime_bound_at_1025_is_refused_by_name() {
        // top = 204 * 5 + 5 = 1025 is one past the bound (#8514).
        let c = NgramConfig {
            heads_per_ngram: 5,
            embed_dim: 5,
            ple_layer_index: 204,
            ..cfg(2, 5, 5)
        };
        assert_eq!(
            c.validate(),
            Err(NgramError::Config {
                field: "ple_layer_index",
                reason: "prime index must be <= 1024",
            })
        );
    }

    #[test]
    fn overflowing_ple_layer_index_is_refused_not_wrapped() {
        // g = usize::MAX * 1 + 0 + 1 overflows: must be refused by name.
        let c = NgramConfig {
            ngram_size: 2,
            heads_per_ngram: 1,
            ngram_vocab_size_base: 2,
            ple_layer_index: usize::MAX,
            ..cfg(2, 1, 8)
        };
        assert_eq!(
            head_tables(&c),
            Err(NgramError::Config {
                field: "ple_layer_index",
                reason: "overflows the n-gram prime index",
            })
        );
        assert!(matches!(
            ngram_ids(&c, &[1, 2], None),
            Err(NgramError::Config {
                field: "ple_layer_index",
                ..
            })
        ));
    }

    #[test]
    fn prime_search_past_u64_max_is_refused_not_wrapped() {
        // base = 2^64 - 60: the prime search would run past u64::MAX (#8478 review).
        let c = NgramConfig {
            ngram_vocab_size_base: 18_446_744_073_709_551_556,
            ..cfg(3, 1, 8)
        };
        assert!(
            matches!(head_tables(&c), Err(NgramError::Config { .. })),
            "head_tables accepted {c:?}"
        );
        assert!(matches!(
            ngram_ids(&c, &[1, 2], None),
            Err(NgramError::Config { .. })
        ));
    }

    #[test]
    fn ple_state_refuses_usize_max_ngram_size_before_alloc() {
        // ngram_size usize::MAX: `vec![eos; ngram_size - 1]` must never run (#8478 review).
        let c = NgramConfig {
            ngram_size: usize::MAX,
            ..cfg(3, 1, 8)
        };
        let p = PleParams {
            ngram: &c,
            hidden_size: 1,
            hc_count: 2,
            kernel: 2,
            eps: 1e-6,
            table: &[],
            key_proj: &[],
            value_proj: &[],
            norm_key: &[],
            norm_query: &[],
            norm_conv: &[],
            conv_w: &[],
        };
        assert!(matches!(
            ple_forward(&p, &[0.0; 2], &[1]),
            Err(NgramError::Config {
                field: "ngram_size",
                ..
            })
        ));
    }

    #[test]
    fn huge_base_with_two_heads_is_refused_before_prime_search() {
        // base 2^62-1, 2 heads: the old code summed primes past i64::MAX and panicked (#8478 review).
        let c = NgramConfig {
            vocab_size: 1,
            ngram_size: 2,
            heads_per_ngram: 2,
            ngram_vocab_size_base: (1 << 62) - 1,
            embed_dim: 8,
            ..cfg(2, 2, 8)
        };
        assert!(matches!(
            ngram_ids(&c, &[-4_759_416_429_975_025_699], None),
            Err(NgramError::Config { .. })
        ));
    }

    #[test]
    fn huge_embed_dim_is_refused_before_allocation() {
        // embed_dim usize::MAX: `hashed.len() * w` must not overflow into Vec::with_capacity (#8478 review).
        let c = NgramConfig {
            embed_dim: usize::MAX,
            ..cfg(2, 1, 8)
        };
        assert!(matches!(
            ngram_embed(&c, &[], &[1i64, 2]),
            Err(NgramError::Config {
                field: "embed_dim",
                ..
            })
        ));
    }

    #[test]
    fn ple_layer_index_past_cap_is_refused_before_prime_search() {
        // ple_layer_index 30000 over base 2^32 ran ~53 s per call before the cap (#8514).
        let c = NgramConfig {
            ple_layer_index: 30_000,
            ngram_vocab_size_base: 1 << 32,
            ..cfg(2, 1, 8)
        };
        let t = std::time::Instant::now();
        assert_eq!(
            head_tables(&c),
            Err(NgramError::Config {
                field: "ple_layer_index",
                reason: "prime index must be <= 1024",
            })
        );
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }

    #[test]
    fn head_tables_single_walk_matches_prime_index() {
        // Head h takes the (ple_layer_index * heads + h + 1)-th prime after base - 1 (#8514).
        let c = NgramConfig {
            ple_layer_index: 3,
            ngram_vocab_size_base: 1000,
            ..cfg(3, 2, 8)
        };
        let mut primes = (1000u64..).filter(|&v| is_prime(v)).skip(3 * 4);
        let mut off = 0u64;
        let want: Vec<(u64, u64)> = (0..4)
            .map(|_| {
                let size = primes.next().expect("infinite prime sequence");
                let pair = (size, off);
                off += size;
                pair
            })
            .collect();
        assert_eq!(head_tables(&c), Ok(want));
    }

    #[test]
    fn heads_per_ngram_256_at_base_2_32_returns_fast() {
        // 256 heads at base 2^32 took ~42 s when each head re-walked from the base (#8514).
        let c = NgramConfig {
            ngram_vocab_size_base: 1 << 32,
            ..cfg(2, 256, 256)
        };
        let t = std::time::Instant::now();
        assert_eq!(head_tables(&c).map(|t| t.len()), Ok(256));
        let budget = if cfg!(debug_assertions) {
            std::time::Duration::from_secs(5)
        } else {
            std::time::Duration::from_secs(1)
        };
        let elapsed = t.elapsed();
        assert!(
            elapsed < budget,
            "head_tables took {elapsed:?} (budget {budget:?})"
        );
    }

    #[test]
    fn overflowing_head_offset_sum_is_refused_not_wrapped() {
        // 4 heads of size >= 2^62 sum past u64::MAX (#8478 review).
        let c = NgramConfig {
            ngram_vocab_size_base: 1 << 62,
            ..cfg(2, 4, 8)
        };
        assert!(
            matches!(head_tables(&c), Err(NgramError::Config { .. })),
            "head_tables accepted {c:?}"
        );
    }

    /// Correctly shaped PLE weights for H=2, C=2, kernel=2, embed_dim=8, one
    /// head: `key_proj`/`norm_*`/`conv_w` span C*H = 4, `value_proj` stays H.
    fn ple_c2_vecs() -> PleVecs {
        PleVecs {
            table: vec![0.5; 8000],
            key: vec![0.1; 32],
            value: vec![0.1; 16],
            norm: vec![0.0; 4],
            conv: vec![0.1; 8],
        }
    }

    fn ple_c2_params<'a>(c: &'a NgramConfig, v: &'a PleVecs) -> PleParams<'a> {
        PleParams {
            ngram: c,
            hidden_size: 2,
            hc_count: 2,
            kernel: 2,
            eps: 1e-6,
            table: &v.table,
            key_proj: &v.key,
            value_proj: &v.value,
            norm_key: &v.norm,
            norm_query: &v.norm,
            norm_conv: &v.norm,
            conv_w: &v.conv,
        }
    }

    #[test]
    fn ple_c2_correct_shapes_are_accepted() {
        // C=2 baseline: every C-dependent weight at C*H must run (guard against vacuity).
        let c = cfg(2, 1, 8);
        let v = ple_c2_vecs();
        let out = ple_forward(&ple_c2_params(&c, &v), &[0.0; 4], &[1]).expect("C=2 shapes run");
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn ple_c2_value_proj_sized_for_streams_is_refused() {
        // value_proj is H-wide; a C*H-sized one is refused by name.
        let c = cfg(2, 1, 8);
        let mut v = ple_c2_vecs();
        v.value = vec![0.1; 32];
        assert!(matches!(
            ple_forward(&ple_c2_params(&c, &v), &[0.0; 4], &[1]),
            Err(NgramError::Config {
                field: "value_proj",
                ..
            })
        ));
    }

    #[test]
    fn ple_c2_key_and_conv_sized_for_one_stream_are_refused() {
        // key_proj and conv_w span C*H; their C=1 sizes are refused by name.
        let c = cfg(2, 1, 8);
        let mut v = ple_c2_vecs();
        v.key = vec![0.1; 16];
        assert!(matches!(
            ple_forward(&ple_c2_params(&c, &v), &[0.0; 4], &[1]),
            Err(NgramError::Config {
                field: "key_proj",
                ..
            })
        ));
        let mut v = ple_c2_vecs();
        v.conv = vec![0.1; 4];
        assert!(matches!(
            ple_forward(&ple_c2_params(&c, &v), &[0.0; 4], &[1]),
            Err(NgramError::Config {
                field: "conv_w",
                ..
            })
        ));
    }

    #[test]
    fn ple_c2_norms_sized_for_one_stream_are_refused() {
        // norm_key, norm_query and norm_conv each span C*H; an H-wide weight is refused by name.
        let c = cfg(2, 1, 8);
        let v = ple_c2_vecs();
        let short: &[f32] = &[0.0; 2];
        for name in ["norm_key", "norm_query", "norm_conv"] {
            let mut p = ple_c2_params(&c, &v);
            match name {
                "norm_key" => p.norm_key = short,
                "norm_query" => p.norm_query = short,
                _ => p.norm_conv = short,
            }
            assert!(
                matches!(
                    ple_forward(&p, &[0.0; 4], &[1]),
                    Err(NgramError::Config { field, .. }) if field == name
                ),
                "{name} sized for one stream was not refused by name"
            );
        }
    }

    #[test]
    fn ple_c2_conv_history_is_pinned_to_c_times_h() {
        // H=4, C=2, e=3, kernel=2, ngram 2: history = (kernel-1) * ngram * C*H = 1*2*8 = 16.
        // A C=1 state (history 1*2*4 = 8) must be refused by step, not stepped.
        let c = cfg(2, 1, 3);
        let table = vec![0.5f32; 8000];
        let (kp, vp, n, cw) = (vec![0.1; 24], vec![0.1; 12], vec![0.0; 8], vec![0.1; 16]);
        let base = |hc: usize| PleParams {
            ngram: &c,
            hidden_size: 4,
            hc_count: hc,
            kernel: 2,
            eps: 1e-6,
            table: &table,
            key_proj: &kp,
            value_proj: &vp,
            norm_key: &n,
            norm_query: &n,
            norm_conv: &n,
            conv_w: &cw,
        };
        let p2 = base(2);
        let st = PleState::new(&p2).expect("C=2 state");
        assert_eq!(
            st.conv.len(),
            16,
            "conv history must be C*H*(kernel-1)*ngram"
        );
        let mut st1 = PleState::new(&base(1)).expect("C=1 state");
        assert_eq!(st1.conv.len(), 8);
        assert!(matches!(
            st1.step(&p2, &[0.0; 8], &[1]),
            Err(NgramError::Config { field: "conv", .. })
        ));
    }

    #[test]
    fn gated_rms_norm_reference_values_and_boundaries() {
        let (x, g, w, eps) = (
            [3.0, -4.0, 0.0, 2.0],
            [0.0, -2.0, 1.0, 2.0],
            [2.0, -0.5],
            1e-6,
        );
        let sig = gated_rms_norm(&x, &g, &w, eps, GateAct::Sigmoid);
        let sil = gated_rms_norm(&x, &g, &w, eps, GateAct::Silu);
        let (inv0, inv1) = (
            (12.5f32 + eps).sqrt().recip(),
            (2.0f32 + eps).sqrt().recip(),
        );
        let exp_sig = [
            3.0 * inv0,
            2.0 * inv0 * sigmoid(-2.0),
            0.0,
            -inv1 * sigmoid(2.0),
        ];
        let exp_sil = [0.0, 2.0 * inv0 * silu(-2.0), 0.0, -inv1 * silu(2.0)];
        for ((&got, &want), (&g2, &w2)) in sig.iter().zip(&exp_sig).zip(sil.iter().zip(&exp_sil)) {
            assert!((got - want).abs() < 1e-6, "sigmoid {got} vs {want}");
            assert!((g2 - w2).abs() < 1e-6, "silu {g2} vs {w2}");
        }
        assert!(gated_rms_norm(&x, &g, &[], eps, GateAct::Sigmoid).is_empty());
        assert_eq!(
            gated_rms_norm(&[-2.0], &[0.0], &[3.0], 0.0, GateAct::Sigmoid),
            vec![-1.5]
        );
        assert_eq!(
            gated_rms_norm(&[0.0, 0.0], &[1.0, 1.0], &[1.0, 1.0], eps, GateAct::Sigmoid),
            vec![0.0, 0.0]
        );
        let small = gated_rms_norm(
            &[1e-3, 0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            eps,
            GateAct::Sigmoid,
        );
        assert!((small[0] - 0.5 * 1e-3 * (5e-7f32 + eps).sqrt().recip()).abs() < 1e-6);
        assert_eq!(
            gated_rms_norm(&x, &g[..2], &w, eps, GateAct::Sigmoid),
            sig[..2]
        );
        let partial = gated_rms_norm(
            &[3.0, -4.0, 2.0],
            &[0.0, -2.0, 1.0],
            &w,
            eps,
            GateAct::Sigmoid,
        );
        let inv_p = (4.0f32 + eps).sqrt().recip();
        assert!((partial[2] - 4.0 * inv_p * sigmoid(1.0)).abs() < 1e-6);
        let ragged = gated_rms_norm(
            &[3.0, -4.0, 2.0, 1.0],
            &[0.0, -2.0, 1.0],
            &w,
            eps,
            GateAct::Sigmoid,
        );
        assert_eq!(ragged.len(), 3);
        let inv_r = (2.5f32 + eps).sqrt().recip();
        assert!((ragged[2] - 4.0 * inv_r * sigmoid(1.0)).abs() < 1e-6);
        // Odd-tail length (d=5): exercises odd-tail length on host scalar dot_f32_fast.
        let (xo, go, wo) = (
            [1.0, -2.0, 3.0, -4.0, 5.0],
            [0.5, -0.5, 1.0, -1.0, 0.25],
            [1.0, 0.5, -1.0, 2.0, 0.25],
        );
        let odd = gated_rms_norm(&xo, &go, &wo, eps, GateAct::Silu);
        let invo = (55.0f32 / 5.0 + eps).sqrt().recip();
        for i in 0..5 {
            assert!((odd[i] - wo[i] * (xo[i] * invo) * silu(go[i])).abs() < 1e-6);
        }
        let nan_out = gated_rms_norm(
            &[f32::NAN, 1.0, 0.0, 2.0],
            &[0.0; 4],
            &[1.0, 1.0],
            eps,
            GateAct::Sigmoid,
        );
        assert!(nan_out[0].is_nan() && nan_out[1].is_nan());
        assert!((nan_out[3] - inv1).abs() < 1e-6);
    }
}
