//! `qwen4_gdn_cpu` — pure fp32 CPU reference for the Qwen 4 Gated `DeltaNet`
//! (GDN) recurrence (QWEN4-001 rev 4 §3 P1, §4 falsifiers; #8269, parent #8079).
//!
//! Three entry points compute the same layer:
//!
//! * [`gdn_recurrent_step`]: one token, the decode path.
//! * [`gdn_prefill_token_by_token`]: the reference, the step applied in order.
//! * [`gdn_prefill_chunkwise`]: the exact chunkwise (WY / UT-transform) form used
//!   for prefill. It must agree with the reference to `max_abs <= 1e-4`.
//!
//! [`gdn_batched_prefill_padded`] runs a padded batch of mixed lengths and proves
//! padding is inert: every active token matches its batch-1 run.
//! [`causal_conv1d_silu`] is the depthwise causal conv that precedes GDN.
//!
//! # Recurrence
//!
//! For value head `h` with key head `kh = h / (num_v_heads / num_k_heads)`
//! (grouped-query repeat), per token:
//!
//! ```text
//! q̂ = q[kh] / sqrt(|q[kh]|² + 1e-6)          k̂ = k[kh] / sqrt(|k[kh]|² + 1e-6)
//! α  = exp(decay[h])                           decay[h] <= 0   (log-decay)
//! S  ← α S                                     S: key_dim × val_dim, row-major
//! pred = Sᵀ k̂                                 (length val_dim)
//! δ    = β[h] (v[h] − pred)                   β[h] ∈ [0, 1]
//! S  ← S + k̂ δᵀ
//! o[h] = Sᵀ q̂
//! ```
//!
//! Equivalently `S_t = α (I − β k̂ k̂ᵀ) S_{t−1} + β k̂ vᵀ`.
//!
//! # Chunkwise form
//!
//! Within a chunk with start state `S₀`, let `L_t = Σ_{r≤t} decay_r` (chunk-local)
//! and `G_t = exp(L_t)`. Solving the unit lower-triangular system `(I + M) p = R`
//! with `R_t = v_t − G_t S₀ᵀ k̂_t` and `M_ts = β_s exp(L_t − L_s) (k̂_t·k̂_s)` for `s < t`:
//!
//! ```text
//! o_t     = G_t S₀ᵀ q̂_t + Σ_{s≤t} exp(L_t − L_s) β_s (q̂_t·k̂_s) p_s
//! S_end   = G_C S₀ + Σ_{s<C} exp(L_C − L_s) β_s k̂_s p_sᵀ
//! ```
//!
//! Every exponent is `≤ 0`, so no `1/G` is ever formed and long chunks cannot
//! overflow.

/// Epsilon of the L2 normalisation of `q` and `k`.
const L2_EPS: f64 = 1e-6;

/// Errors from the GDN reference ops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GdnError {
    /// A configuration or argument is out of range.
    #[error("invalid GDN configuration: {0}")]
    InvalidConfig(&'static str),
    /// A buffer has the wrong number of elements.
    #[error("length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Required element count.
        expected: usize,
        /// Element count supplied.
        actual: usize,
    },
    /// An input value is NaN or infinite.
    #[error("non-finite input value")]
    NonFiniteInput,
}

/// Shape and head layout of one GDN layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnConfig {
    /// Number of key/query heads (Qwen 4: 16).
    pub num_k_heads: usize,
    /// Number of value heads; a positive multiple of `num_k_heads` (Qwen 4: 32).
    pub num_v_heads: usize,
    /// Key/query dimension per head (Qwen 4: 128).
    pub key_dim: usize,
    /// Value dimension per head (Qwen 4: 128).
    pub val_dim: usize,
    /// Depthwise causal conv kernel width (Qwen 4: 4); at least 1.
    pub conv_kernel: usize,
}

impl GdnConfig {
    /// Checks the head layout and dimensions.
    ///
    /// # Errors
    /// [`GdnError::InvalidConfig`] when a count or dimension is zero, or when
    /// `num_v_heads` is not a multiple of `num_k_heads`.
    pub fn validate(&self) -> Result<(), GdnError> {
        if self.num_k_heads == 0 || self.num_v_heads == 0 {
            return Err(GdnError::InvalidConfig("head counts must be positive"));
        }
        if !self.num_v_heads.is_multiple_of(self.num_k_heads) {
            return Err(GdnError::InvalidConfig(
                "num_v_heads must be a multiple of num_k_heads",
            ));
        }
        if self.key_dim == 0 || self.val_dim == 0 {
            return Err(GdnError::InvalidConfig(
                "key_dim and val_dim must be positive",
            ));
        }
        if self.conv_kernel == 0 {
            return Err(GdnError::InvalidConfig("conv_kernel must be >= 1"));
        }
        Ok(())
    }

    fn rep(&self) -> usize {
        self.num_v_heads / self.num_k_heads
    }

    fn q_len(&self) -> usize {
        self.num_k_heads * self.key_dim
    }

    fn v_len(&self) -> usize {
        self.num_v_heads * self.val_dim
    }

    fn state_len(&self) -> usize {
        self.num_v_heads * self.key_dim * self.val_dim
    }
}

/// Recurrent state: `num_v_heads` matrices of `key_dim × val_dim`, row-major per head.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnState {
    /// Flattened state, `num_v_heads * key_dim * val_dim` values.
    pub recurrent: Vec<f32>,
}

impl GdnState {
    /// Zero state sized for `cfg`.
    ///
    /// # Errors
    /// Propagates [`GdnConfig::validate`].
    pub fn new(cfg: &GdnConfig) -> Result<Self, GdnError> {
        cfg.validate()?;
        Ok(Self {
            recurrent: vec![0.0; cfg.state_len()],
        })
    }

    /// Zeroes the recurrent state in place (cold start).
    pub fn reset(&mut self) {
        self.recurrent.fill(0.0);
    }
}

fn check_len(expected: usize, actual: usize) -> Result<(), GdnError> {
    if expected == actual {
        Ok(())
    } else {
        Err(GdnError::LengthMismatch { expected, actual })
    }
}

fn check_finite(xs: &[f32]) -> Result<(), GdnError> {
    if xs.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(GdnError::NonFiniteInput)
    }
}

fn check_gates(decay: &[f32], beta: &[f32]) -> Result<(), GdnError> {
    if decay.iter().any(|&d| d > 0.0) {
        return Err(GdnError::InvalidConfig("decay must be a log-decay <= 0"));
    }
    if beta.iter().any(|&b| !(0.0..=1.0).contains(&b)) {
        return Err(GdnError::InvalidConfig("beta must lie in [0, 1]"));
    }
    Ok(())
}

fn checked_product(a: usize, b: usize) -> Result<usize, GdnError> {
    a.checked_mul(b)
        .ok_or(GdnError::InvalidConfig("tensor shape overflow"))
}

/// Shape, finiteness and gate checks for `seq_len` tokens of input.
fn validate_inputs(
    cfg: &GdnConfig,
    seq_len: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
) -> Result<(), GdnError> {
    cfg.validate()?;
    check_len(checked_product(seq_len, cfg.q_len())?, q.len())?;
    check_len(checked_product(seq_len, cfg.q_len())?, k.len())?;
    check_len(checked_product(seq_len, cfg.v_len())?, v.len())?;
    check_len(checked_product(seq_len, cfg.num_v_heads)?, decay.len())?;
    check_len(checked_product(seq_len, cfg.num_v_heads)?, beta.len())?;
    check_finite(q)?;
    check_finite(k)?;
    check_finite(v)?;
    check_finite(decay)?;
    check_finite(beta)?;
    check_gates(decay, beta)
}

/// L2-normalises each `head_dim`-sized head of `x` with `ε = 1e-6` inside the root.
fn normalize_heads(x: &[f32], head_dim: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for head in x.chunks(head_dim) {
        let ss: f64 = head.iter().map(|&a| f64::from(a) * f64::from(a)).sum();
        let inv = (ss + L2_EPS).sqrt().recip();
        out.extend(head.iter().map(|&a| f64::from(a) * inv));
    }
    out
}

/// `Σ_i s[i, j] * x[i]` for an `dk × dv` row-major matrix `s`.
fn state_t_dot(s: &[f64], dv: usize, x: &[f64], j: usize) -> f64 {
    x.iter()
        .enumerate()
        .map(|(i, &xi)| s[i * dv + j] * xi)
        .sum()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// One value head of the token-by-token step. `s` is the f32 state slice,
/// written back after the f64 update. Returns the head output `o`.
fn step_head(
    dv: usize,
    s: &mut [f32],
    qh: &[f64],
    kh: &[f64],
    vh: &[f32],
    alpha: f64,
    beta: f64,
) -> Vec<f64> {
    // 1. decay: S <- alpha * S
    let mut m: Vec<f64> = s.iter().map(|&x| f64::from(x) * alpha).collect();
    // 2. pred = S^T k
    let mut pred = vec![0.0; dv];
    for (row, &ki) in m.chunks(dv).zip(kh) {
        for (p, &x) in pred.iter_mut().zip(row) {
            *p += x * ki;
        }
    }
    // 3. delta = beta (v - pred)
    let delta: Vec<f64> = vh
        .iter()
        .zip(&pred)
        .map(|(&v, &p)| beta * (f64::from(v) - p))
        .collect();
    // 4. S <- S + k delta^T
    for (row, &ki) in m.chunks_mut(dv).zip(kh) {
        for (x, &d) in row.iter_mut().zip(&delta) {
            *x += ki * d;
        }
    }
    // 5. o = S^T q
    let mut o = vec![0.0; dv];
    for (row, &qi) in m.chunks(dv).zip(qh) {
        for (oj, &x) in o.iter_mut().zip(row) {
            *oj += x * qi;
        }
    }
    for (dst, &src) in s.iter_mut().zip(&m) {
        *dst = src as f32;
    }
    o
}

/// Single-token Gated DeltaNet update (decode path).
///
/// Shapes: `q`, `k` `[num_k_heads * key_dim]`; `v` `[num_v_heads * val_dim]`;
/// `decay`, `beta` `[num_v_heads]`. `decay[h] <= 0` is the log-decay, so the
/// multiplicative gate is `alpha_h = exp(decay[h])`; `beta[h] ∈ [0, 1]`.
/// Returns `o` `[num_v_heads * val_dim]`. The state is updated in place.
///
/// # Errors
/// Shape mismatches, non-finite inputs, `decay > 0`, `beta ∉ [0, 1]`, or an
/// invalid config.
pub fn gdn_recurrent_step(
    cfg: &GdnConfig,
    state: &mut GdnState,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
) -> Result<Vec<f32>, GdnError> {
    validate_inputs(cfg, 1, q, k, v, decay, beta)?;
    check_len(cfg.state_len(), state.recurrent.len())?;
    let (dk, dv, rep) = (cfg.key_dim, cfg.val_dim, cfg.rep());
    let qn = normalize_heads(q, dk);
    let kn = normalize_heads(k, dk);
    let hs = dk * dv;
    let mut out = Vec::with_capacity(cfg.v_len());
    for vh in 0..cfg.num_v_heads {
        let kh = vh / rep;
        let o = step_head(
            dv,
            &mut state.recurrent[vh * hs..(vh + 1) * hs],
            &qn[kh * dk..(kh + 1) * dk],
            &kn[kh * dk..(kh + 1) * dk],
            &v[vh * dv..(vh + 1) * dv],
            f64::from(decay[vh]).exp(),
            f64::from(beta[vh]),
        );
        out.extend(o.into_iter().map(|x| x as f32));
    }
    Ok(out)
}

/// Reference prefill: [`gdn_recurrent_step`] applied to each token in order.
///
/// Inputs are `[seq_len, …]` row-major with the per-token shapes of
/// [`gdn_recurrent_step`]. Returns `[seq_len, num_v_heads * val_dim]`.
///
/// # Errors
/// As [`gdn_recurrent_step`], for the whole sequence.
pub fn gdn_prefill_token_by_token(
    cfg: &GdnConfig,
    state: &mut GdnState,
    seq_len: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
) -> Result<Vec<f32>, GdnError> {
    validate_inputs(cfg, seq_len, q, k, v, decay, beta)?;
    check_len(cfg.state_len(), state.recurrent.len())?;
    let (ql, vl, nv) = (cfg.q_len(), cfg.v_len(), cfg.num_v_heads);
    let mut out = Vec::with_capacity(seq_len * vl);
    for t in 0..seq_len {
        let o = gdn_recurrent_step(
            cfg,
            state,
            &q[t * ql..(t + 1) * ql],
            &k[t * ql..(t + 1) * ql],
            &v[t * vl..(t + 1) * vl],
            &decay[t * nv..(t + 1) * nv],
            &beta[t * nv..(t + 1) * nv],
        )?;
        out.extend_from_slice(&o);
    }
    Ok(out)
}

/// One head's per-token inputs over the whole sequence, already in f64 and
/// with the key head gathered for this value head.
struct HeadSeq {
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    decay: Vec<f64>,
    beta: Vec<f64>,
}

/// Gathers `head` of a `[seq_len, per_token]` buffer into `[seq_len, head_dim]`.
fn gather(x: &[f64], seq_len: usize, per_token: usize, head: usize, head_dim: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(seq_len * head_dim);
    for t in 0..seq_len {
        let base = t * per_token + head * head_dim;
        out.extend_from_slice(&x[base..base + head_dim]);
    }
    out
}

/// Borrowed per-token inputs of one head over one chunk.
struct Chunk<'a> {
    q: &'a [f64],
    k: &'a [f64],
    v: &'a [f64],
    decay: &'a [f64],
    beta: &'a [f64],
}

/// Exact chunkwise update of one head over one chunk (see the module docs).
/// `s` is the f64 state at the chunk start and is replaced by the state at its end.
fn chunk_head(dk: usize, dv: usize, s: &mut [f64], ch: &Chunk<'_>) -> Vec<f64> {
    let (q, k, v, decay, beta) = (ch.q, ch.k, ch.v, ch.decay, ch.beta);
    let c = decay.len();
    if c == 0 {
        return Vec::new();
    }
    // Chunk-local cumulative log-decay: L_t = sum_{r<=t} decay_r (all <= 0).
    let mut lg = Vec::with_capacity(c);
    let mut acc = 0.0;
    for &d in decay {
        acc += d;
        lg.push(acc);
    }
    // Solve (I + M) p = R by forward substitution.
    let mut p = vec![0.0; c * dv];
    for t in 0..c {
        let kt = &k[t * dk..(t + 1) * dk];
        let gt = lg[t].exp();
        let mut r: Vec<f64> = (0..dv)
            .map(|j| v[t * dv + j] - gt * state_t_dot(s, dv, kt, j))
            .collect();
        for u in 0..t {
            let ku = &k[u * dk..(u + 1) * dk];
            let m = beta[u] * (lg[t] - lg[u]).exp() * dot(kt, ku);
            for (rj, &pj) in r.iter_mut().zip(&p[u * dv..(u + 1) * dv]) {
                *rj -= m * pj;
            }
        }
        p[t * dv..(t + 1) * dv].copy_from_slice(&r);
    }
    // Outputs: o_t = G_t S0^T q_t + sum_{u<=t} exp(L_t - L_u) beta_u (q_t·k_u) p_u.
    let mut o = vec![0.0; c * dv];
    for t in 0..c {
        let qt = &q[t * dk..(t + 1) * dk];
        let gt = lg[t].exp();
        for (j, oj) in o[t * dv..(t + 1) * dv].iter_mut().enumerate() {
            *oj = gt * state_t_dot(s, dv, qt, j);
        }
        for u in 0..=t {
            let ku = &k[u * dk..(u + 1) * dk];
            let w = beta[u] * (lg[t] - lg[u]).exp() * dot(qt, ku);
            for (oj, &pj) in o[t * dv..(t + 1) * dv]
                .iter_mut()
                .zip(&p[u * dv..(u + 1) * dv])
            {
                *oj += w * pj;
            }
        }
    }
    // End state: S_C = G_C S0 + sum_u exp(L_C - L_u) beta_u k_u p_uᵀ.
    let last = lg[c - 1];
    let mut new_s: Vec<f64> = s.iter().map(|&x| last.exp() * x).collect();
    for u in 0..c {
        let w = (last - lg[u]).exp() * beta[u];
        let ku = &k[u * dk..(u + 1) * dk];
        let pu = &p[u * dv..(u + 1) * dv];
        for (row, &ki) in new_s.chunks_mut(dv).zip(ku) {
            for (x, &pj) in row.iter_mut().zip(pu) {
                *x += w * ki * pj;
            }
        }
    }
    s.copy_from_slice(&new_s);
    o
}

/// Runs [`chunk_head`] over consecutive chunks of at most `chunk_size` tokens.
fn run_head_chunked(
    dk: usize,
    dv: usize,
    chunk_size: usize,
    seq_len: usize,
    s: &mut [f64],
    h: &HeadSeq,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(seq_len * dv);
    let mut start = 0;
    while start < seq_len {
        let end = start + chunk_size.min(seq_len - start);
        let ch = Chunk {
            q: &h.q[start * dk..end * dk],
            k: &h.k[start * dk..end * dk],
            v: &h.v[start * dv..end * dv],
            decay: &h.decay[start..end],
            beta: &h.beta[start..end],
        };
        let o = chunk_head(dk, dv, s, &ch);
        out.extend_from_slice(&o);
        start = end;
    }
    out
}

/// Exact chunkwise prefill (WY / UT-transform form; see the module docs).
///
/// Same inputs and output as [`gdn_prefill_token_by_token`], processed in
/// chunks of `chunk_size` tokens. `seq_len` need not be a multiple of
/// `chunk_size`; the last chunk is shorter. The final state is written back to
/// `state`.
///
/// # Errors
/// As [`gdn_prefill_token_by_token`], plus `InvalidConfig` for `chunk_size == 0`.
pub fn gdn_prefill_chunkwise(
    cfg: &GdnConfig,
    state: &mut GdnState,
    seq_len: usize,
    chunk_size: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
) -> Result<Vec<f32>, GdnError> {
    validate_inputs(cfg, seq_len, q, k, v, decay, beta)?;
    if chunk_size == 0 {
        return Err(GdnError::InvalidConfig("chunk_size must be >= 1"));
    }
    check_len(cfg.state_len(), state.recurrent.len())?;
    let (dk, dv, nk, nv) = (cfg.key_dim, cfg.val_dim, cfg.q_len(), cfg.num_v_heads);
    let vl = cfg.v_len();
    let qn = normalize_heads(q, dk);
    let kn = normalize_heads(k, dk);
    let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
    let d64: Vec<f64> = decay.iter().map(|&x| f64::from(x)).collect();
    let b64: Vec<f64> = beta.iter().map(|&x| f64::from(x)).collect();
    let rep = cfg.rep();
    let hs = dk * dv;
    let mut out = vec![0.0f32; seq_len * vl];
    for vh in 0..nv {
        let kh = vh / rep;
        let h = HeadSeq {
            q: gather(&qn, seq_len, nk, kh, dk),
            k: gather(&kn, seq_len, nk, kh, dk),
            v: gather(&v64, seq_len, vl, vh, dv),
            decay: gather(&d64, seq_len, nv, vh, 1),
            beta: gather(&b64, seq_len, nv, vh, 1),
        };
        let s_slice = &mut state.recurrent[vh * hs..(vh + 1) * hs];
        let mut s: Vec<f64> = s_slice.iter().map(|&x| f64::from(x)).collect();
        let o = run_head_chunked(dk, dv, chunk_size, seq_len, &mut s, &h);
        for t in 0..seq_len {
            let base = t * vl + vh * dv;
            for (dst, &src) in out[base..base + dv]
                .iter_mut()
                .zip(&o[t * dv..(t + 1) * dv])
            {
                *dst = src as f32;
            }
        }
        for (dst, &src) in s_slice.iter_mut().zip(&s) {
            *dst = src as f32;
        }
    }
    Ok(out)
}

/// Padded-batch chunkwise prefill with masking.
///
/// Buffers are `[batch_size, max_seq_len, …]` row-major. Sequence `b` has
/// `lengths[b]` active tokens; positions `t >= lengths[b]` are never read
/// (padding may hold any value, including NaN), the state starts cold for each
/// sequence and is never touched past its length, and padded outputs are zero.
/// Active tokens therefore match a batch-1 run of the same sequence.
///
/// # Errors
/// `LengthMismatch` for buffer or `lengths` sizes, `InvalidConfig` for
/// `lengths[b] > max_seq_len` or `chunk_size == 0`, plus the per-sequence
/// errors of [`gdn_prefill_chunkwise`] on active tokens.
pub fn gdn_batched_prefill_padded(
    cfg: &GdnConfig,
    batch_size: usize,
    max_seq_len: usize,
    lengths: &[usize],
    chunk_size: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
) -> Result<Vec<f32>, GdnError> {
    cfg.validate()?;
    if chunk_size == 0 {
        return Err(GdnError::InvalidConfig("chunk_size must be >= 1"));
    }
    check_len(batch_size, lengths.len())?;
    if lengths.iter().any(|&l| l > max_seq_len) {
        return Err(GdnError::InvalidConfig("lengths[b] exceeds max_seq_len"));
    }
    let (ql, vl, nv) = (cfg.q_len(), cfg.v_len(), cfg.num_v_heads);
    let tokens = checked_product(batch_size, max_seq_len)?;
    check_len(checked_product(tokens, ql)?, q.len())?;
    check_len(checked_product(tokens, ql)?, k.len())?;
    check_len(checked_product(tokens, vl)?, v.len())?;
    check_len(checked_product(tokens, nv)?, decay.len())?;
    check_len(checked_product(tokens, nv)?, beta.len())?;
    let mut out = vec![0.0f32; tokens * vl];
    for (b, &len) in lengths.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let mut state = GdnState::new(cfg)?;
        let (qo, vo, go) = (
            b * max_seq_len * ql,
            b * max_seq_len * vl,
            b * max_seq_len * nv,
        );
        let o = gdn_prefill_chunkwise(
            cfg,
            &mut state,
            len,
            chunk_size,
            &q[qo..qo + len * ql],
            &k[qo..qo + len * ql],
            &v[vo..vo + len * vl],
            &decay[go..go + len * nv],
            &beta[go..go + len * nv],
        )?;
        out[vo..vo + len * vl].copy_from_slice(&o);
    }
    Ok(out)
}

/// Depthwise causal 1D convolution followed by SiLU.
///
/// `x` is `[seq_len, channels]` row-major, `weight` is `[channels, kernel]`.
/// Output `y[t, c] = silu(Σ_j w[c, j] · x[t + j + 1 − kernel, c])`, where taps
/// before the start of the sequence are zero (left padding of `kernel − 1`).
/// `silu(y) = y / (1 + exp(−y))`.
///
/// # Errors
/// `InvalidConfig` for zero `channels` or `kernel`, `LengthMismatch` for
/// buffer sizes, `NonFiniteInput` for NaN or infinite values.
pub fn causal_conv1d_silu(
    x: &[f32],
    weight: &[f32],
    seq_len: usize,
    channels: usize,
    kernel: usize,
) -> Result<Vec<f32>, GdnError> {
    if channels == 0 {
        return Err(GdnError::InvalidConfig("channels must be positive"));
    }
    if kernel == 0 {
        return Err(GdnError::InvalidConfig("kernel must be >= 1"));
    }
    check_len(checked_product(seq_len, channels)?, x.len())?;
    check_len(checked_product(channels, kernel)?, weight.len())?;
    check_finite(x)?;
    check_finite(weight)?;
    let mut y = vec![0.0f32; seq_len * channels];
    for t in 0..seq_len {
        for c in 0..channels {
            let mut acc = 0.0f64;
            for j in 0..kernel {
                // Taps reaching before the sequence start are zero padding.
                let Some(ti) = (t + j + 1).checked_sub(kernel) else {
                    continue;
                };
                acc += f64::from(weight[c * kernel + j]) * f64::from(x[ti * channels + c]);
            }
            y[t * channels + c] = (acc / (1.0 + (-acc).exp())) as f32;
        }
    }
    Ok(y)
}

/// Convenience wrapper for [`causal_conv1d_silu`] using `cfg.conv_kernel` after
/// validating `cfg`, ensuring the layer config and conv kernel width stay in sync.
///
/// # Errors
/// Propagates [`GdnConfig::validate`] and [`causal_conv1d_silu`].
pub fn causal_conv1d_silu_for_config(
    cfg: &GdnConfig,
    x: &[f32],
    weight: &[f32],
    seq_len: usize,
    channels: usize,
) -> Result<Vec<f32>, GdnError> {
    cfg.validate()?;
    causal_conv1d_silu(x, weight, seq_len, channels, cfg.conv_kernel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_fill(n: usize, seed: &mut u64, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (*seed >> 40) as f32 / (1u64 << 24) as f32;
                lo + (hi - lo) * u
            })
            .collect()
    }

    /// (cosine similarity, max absolute difference) of two equal-length slices.
    fn cos_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (mut dot, mut na, mut nb, mut mx) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (f64::from(x), f64::from(y));
            dot += x * y;
            na += x * x;
            nb += y * y;
            mx = mx.max((x - y).abs());
        }
        let denom = (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE);
        (dot / denom, mx)
    }

    fn cfg() -> GdnConfig {
        GdnConfig {
            num_k_heads: 2,
            num_v_heads: 4,
            key_dim: 8,
            val_dim: 12,
            conv_kernel: 4,
        }
    }

    #[test]
    fn chunkwise_matches_token_by_token_on_513_tokens() {
        let cfg = cfg();
        let t = 513;
        let mut seed = 0x5EED_u64;
        let q = lcg_fill(t * cfg.q_len(), &mut seed, -1.0, 1.0);
        let k = lcg_fill(t * cfg.q_len(), &mut seed, -1.0, 1.0);
        let v = lcg_fill(t * cfg.v_len(), &mut seed, -1.0, 1.0);
        let decay = lcg_fill(t * cfg.num_v_heads, &mut seed, -1.0, 0.0);
        let beta = lcg_fill(t * cfg.num_v_heads, &mut seed, 0.05, 0.95);
        let mut ref_state = GdnState::new(&cfg).expect("cfg");
        let ref_out =
            gdn_prefill_token_by_token(&cfg, &mut ref_state, t, &q, &k, &v, &decay, &beta)
                .expect("reference");
        for chunk in [64usize, 128] {
            let mut st = GdnState::new(&cfg).expect("cfg");
            let out = gdn_prefill_chunkwise(&cfg, &mut st, t, chunk, &q, &k, &v, &decay, &beta)
                .expect("chunkwise");
            let (cos, mx) = cos_and_max_abs(&out, &ref_out);
            assert!(cos >= 0.9999, "chunk {chunk}: cos {cos}");
            assert!(mx <= 1e-4, "chunk {chunk}: max_abs {mx}");
            let (scos, smx) = cos_and_max_abs(&st.recurrent, &ref_state.recurrent);
            assert!(scos >= 0.9999, "chunk {chunk}: state cos {scos}");
            assert!(smx <= 1e-4, "chunk {chunk}: state max_abs {smx}");
        }
    }

    #[test]
    fn batch1_vs_batch4_padded_within_1e_4_falsifies_8025() {
        let cfg = cfg();
        let lens = [17usize, 65, 33, 9];
        let (batch, max) = (4usize, 65usize);
        let (ql, vl, nv) = (cfg.q_len(), cfg.v_len(), cfg.num_v_heads);
        let mut seed = 0xB4_u64;
        let mut q = lcg_fill(batch * max * ql, &mut seed, -1.0, 1.0);
        let mut k = lcg_fill(batch * max * ql, &mut seed, -1.0, 1.0);
        let mut v = lcg_fill(batch * max * vl, &mut seed, -1.0, 1.0);
        let mut decay = lcg_fill(batch * max * nv, &mut seed, -1.0, 0.0);
        let mut beta = lcg_fill(batch * max * nv, &mut seed, 0.05, 0.95);
        // Padding is poisoned with NaN: it must never be read.
        for (b, &len) in lens.iter().enumerate() {
            for t in len..max {
                let at = b * max + t;
                q[at * ql..(at + 1) * ql].fill(f32::NAN);
                k[at * ql..(at + 1) * ql].fill(f32::NAN);
                v[at * vl..(at + 1) * vl].fill(f32::NAN);
                decay[at * nv..(at + 1) * nv].fill(f32::NAN);
                beta[at * nv..(at + 1) * nv].fill(f32::NAN);
            }
        }
        let out =
            gdn_batched_prefill_padded(&cfg, batch, max, &lens, 16, &q, &k, &v, &decay, &beta)
                .expect("batched");
        for (b, &len) in lens.iter().enumerate() {
            let (qo, vo, go) = (b * max * ql, b * max * vl, b * max * nv);
            let solo = gdn_batched_prefill_padded(
                &cfg,
                1,
                len,
                &[len],
                16,
                &q[qo..qo + len * ql],
                &k[qo..qo + len * ql],
                &v[vo..vo + len * vl],
                &decay[go..go + len * nv],
                &beta[go..go + len * nv],
            )
            .expect("batch-1");
            let active = &out[vo..vo + len * vl];
            let (cos, mx) = cos_and_max_abs(active, &solo);
            assert!(cos >= 0.9999, "seq {b}: cos {cos}");
            assert!(mx <= 1e-4, "seq {b}: batch4 vs batch1 max_abs {mx}");
            // Also compare directly against the independent token-by-token reference.
            let mut ref_state = GdnState::new(&cfg).expect("cfg");
            let ref_out = gdn_prefill_token_by_token(
                &cfg,
                &mut ref_state,
                len,
                &q[qo..qo + len * ql],
                &k[qo..qo + len * ql],
                &v[vo..vo + len * vl],
                &decay[go..go + len * nv],
                &beta[go..go + len * nv],
            )
            .expect("token-by-token ref");
            let (rcos, rmx) = cos_and_max_abs(active, &ref_out);
            assert!(rcos >= 0.9999, "seq {b}: vs token-by-token cos {rcos}");
            assert!(rmx <= 1e-4, "seq {b}: vs token-by-token max_abs {rmx}");
            assert!(
                out[vo + len * vl..vo + max * vl].iter().all(|&x| x == 0.0),
                "seq {b}: padded outputs must be zero"
            );
        }
    }

    #[test]
    fn causal_conv1d_silu_is_strictly_causal() {
        let (t, ch, kern) = (12usize, 5usize, 4usize);
        let mut seed = 7u64;
        let x = lcg_fill(t * ch, &mut seed, -1.0, 1.0);
        let w = lcg_fill(ch * kern, &mut seed, -1.0, 1.0);
        let base = causal_conv1d_silu(&x, &w, t, ch, kern).expect("conv");
        for t0 in 0..t - 1 {
            let mut x2 = x.clone();
            for c in 0..ch {
                x2[(t0 + 1) * ch + c] += 10.0;
            }
            let y2 = causal_conv1d_silu(&x2, &w, t, ch, kern).expect("conv");
            for pos in 0..=t0 {
                for c in 0..ch {
                    assert_eq!(
                        base[pos * ch + c].to_bits(),
                        y2[pos * ch + c].to_bits(),
                        "future token {} leaked into output {pos}",
                        t0 + 1
                    );
                }
            }
        }
    }

    #[test]
    fn state_reset_restores_cold_output() {
        let cfg = cfg();
        let mut seed = 99u64;
        let (ta, tb) = (20usize, 15usize);
        let qa = lcg_fill(ta * cfg.q_len(), &mut seed, -1.0, 1.0);
        let ka = lcg_fill(ta * cfg.q_len(), &mut seed, -1.0, 1.0);
        let va = lcg_fill(ta * cfg.v_len(), &mut seed, -1.0, 1.0);
        let da = lcg_fill(ta * cfg.num_v_heads, &mut seed, -1.0, 0.0);
        let ba = lcg_fill(ta * cfg.num_v_heads, &mut seed, 0.05, 0.95);
        let qb = lcg_fill(tb * cfg.q_len(), &mut seed, -1.0, 1.0);
        let kb = lcg_fill(tb * cfg.q_len(), &mut seed, -1.0, 1.0);
        let vb = lcg_fill(tb * cfg.v_len(), &mut seed, -1.0, 1.0);
        let db = lcg_fill(tb * cfg.num_v_heads, &mut seed, -1.0, 0.0);
        let bb = lcg_fill(tb * cfg.num_v_heads, &mut seed, 0.05, 0.95);
        let mut warm = GdnState::new(&cfg).expect("cfg");
        gdn_prefill_chunkwise(&cfg, &mut warm, ta, 8, &qa, &ka, &va, &da, &ba).expect("seq A");
        warm.reset();
        let warm_out =
            gdn_prefill_chunkwise(&cfg, &mut warm, tb, 8, &qb, &kb, &vb, &db, &bb).expect("seq B");
        let mut cold = GdnState::new(&cfg).expect("cfg");
        let cold_out =
            gdn_prefill_chunkwise(&cfg, &mut cold, tb, 8, &qb, &kb, &vb, &db, &bb).expect("seq B");
        assert!(
            warm_out
                .iter()
                .zip(&cold_out)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "output after reset must be bit-identical to cold start"
        );
        assert!(
            warm.recurrent
                .iter()
                .zip(&cold.recurrent)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "state after reset must be bit-identical to cold start"
        );
    }

    #[test]
    fn single_token_from_zero_state_matches_closed_form() {
        // S0 = 0 gives o_h = beta_h (q̂·k̂) v_h, with the GQA head repeat.
        let cfg = cfg();
        let mut seed = 3u64;
        let q = lcg_fill(cfg.q_len(), &mut seed, -1.0, 1.0);
        let k = lcg_fill(cfg.q_len(), &mut seed, -1.0, 1.0);
        let v = lcg_fill(cfg.v_len(), &mut seed, -1.0, 1.0);
        let decay = lcg_fill(cfg.num_v_heads, &mut seed, -1.0, 0.0);
        let beta = lcg_fill(cfg.num_v_heads, &mut seed, 0.05, 0.95);
        let mut st = GdnState::new(&cfg).expect("cfg");
        let o = gdn_recurrent_step(&cfg, &mut st, &q, &k, &v, &decay, &beta).expect("step");
        let norm = |x: &[f32]| -> Vec<f64> {
            let n = x.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>() + L2_EPS;
            x.iter().map(|&a| f64::from(a) / n.sqrt()).collect()
        };
        for vh in 0..cfg.num_v_heads {
            let kh = vh / cfg.rep();
            let qh = norm(&q[kh * cfg.key_dim..(kh + 1) * cfg.key_dim]);
            let kk = norm(&k[kh * cfg.key_dim..(kh + 1) * cfg.key_dim]);
            let w = f64::from(beta[vh]) * dot(&qh, &kk);
            for j in 0..cfg.val_dim {
                let want = w * f64::from(v[vh * cfg.val_dim + j]);
                let got = f64::from(o[vh * cfg.val_dim + j]);
                assert!(
                    (want - got).abs() <= 1e-5,
                    "head {vh} dim {j}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn refuses_invalid_head_layout_and_dims() {
        let bad_ratio = GdnConfig {
            num_k_heads: 2,
            num_v_heads: 3,
            ..cfg()
        };
        assert!(matches!(
            bad_ratio.validate(),
            Err(GdnError::InvalidConfig(_))
        ));
        let zero_heads = GdnConfig {
            num_k_heads: 0,
            ..cfg()
        };
        assert!(matches!(
            zero_heads.validate(),
            Err(GdnError::InvalidConfig(_))
        ));
        let zero_kernel = GdnConfig {
            conv_kernel: 0,
            ..cfg()
        };
        assert!(matches!(
            GdnState::new(&zero_kernel),
            Err(GdnError::InvalidConfig(_))
        ));
    }

    #[test]
    fn refuses_zero_chunk_size() {
        let cfg = cfg();
        let mut st = GdnState::new(&cfg).expect("cfg");
        let z = vec![0.0f32; 4 * cfg.q_len()];
        let zv = vec![0.0f32; 4 * cfg.v_len()];
        let zg = vec![0.0f32; 4 * cfg.num_v_heads];
        let err = gdn_prefill_chunkwise(&cfg, &mut st, 4, 0, &z, &z, &zv, &zg, &zg);
        assert!(matches!(err, Err(GdnError::InvalidConfig(_))));
        let batched = gdn_batched_prefill_padded(&cfg, 1, 4, &[4], 0, &z, &z, &zv, &zg, &zg);
        assert!(matches!(batched, Err(GdnError::InvalidConfig(_))));
    }

    #[test]
    fn refuses_length_mismatch() {
        let err = causal_conv1d_silu(&[0.0; 19], &[0.0; 20], 20, 1, 1);
        assert_eq!(
            err,
            Err(GdnError::LengthMismatch {
                expected: 20,
                actual: 19
            })
        );
        let cfg = cfg();
        let mut st = GdnState::new(&cfg).expect("cfg");
        let short_q = vec![0.0f32; cfg.q_len() + 1];
        let z = vec![0.0f32; cfg.q_len()];
        let zv = vec![0.0f32; cfg.v_len()];
        let zg = vec![0.0f32; cfg.num_v_heads];
        let r = gdn_recurrent_step(&cfg, &mut st, &short_q, &z, &zv, &zg, &zg);
        assert!(matches!(r, Err(GdnError::LengthMismatch { .. })));
    }

    #[test]
    fn refuses_lengths_beyond_max_seq_len() {
        let cfg = cfg();
        let z = vec![0.0f32; 2 * 4 * cfg.q_len()];
        let zv = vec![0.0f32; 2 * 4 * cfg.v_len()];
        let zg = vec![0.0f32; 2 * 4 * cfg.num_v_heads];
        let r = gdn_batched_prefill_padded(&cfg, 2, 4, &[5, 2], 2, &z, &z, &zv, &zg, &zg);
        assert!(matches!(r, Err(GdnError::InvalidConfig(_))));
    }

    #[test]
    fn refuses_non_finite_and_positive_decay() {
        let cfg = cfg();
        let mut st = GdnState::new(&cfg).expect("cfg");
        let mut q = vec![0.1f32; 3 * cfg.q_len()];
        let k = vec![0.1f32; 3 * cfg.q_len()];
        let mut v = vec![0.1f32; 3 * cfg.v_len()];
        let g = vec![-0.1f32; 3 * cfg.num_v_heads];
        let b = vec![0.5f32; 3 * cfg.num_v_heads];
        q[3] = f32::NAN;
        let r = gdn_prefill_chunkwise(&cfg, &mut st, 3, 2, &q, &k, &v, &g, &b);
        assert_eq!(r, Err(GdnError::NonFiniteInput));
        q[3] = 0.1;
        v[5] = f32::INFINITY;
        let r = gdn_prefill_chunkwise(&cfg, &mut st, 3, 2, &q, &k, &v, &g, &b);
        assert_eq!(r, Err(GdnError::NonFiniteInput));
        v[5] = 0.1;
        let mut pos = g.clone();
        pos[0] = 0.5;
        let r = gdn_prefill_chunkwise(&cfg, &mut st, 3, 2, &q, &k, &v, &pos, &b);
        assert!(matches!(r, Err(GdnError::InvalidConfig(_))));
    }

    #[test]
    fn causal_conv1d_silu_matches_hand_computed_taps_and_padding() {
        // Non-symmetric taps [1.0, -2.0, 3.0, 0.5] discriminate tap order and left zero-padding.
        let cfg = cfg(); // conv_kernel = 4
        let x = [1.0f32, 2.0, -1.0, 4.0, 0.5]; // seq_len = 5, channels = 1
        let w = [1.0f32, -2.0, 3.0, 0.5];
        let got = causal_conv1d_silu_for_config(&cfg, &x, &w, 5, 1).expect("conv");
        let silu = |z: f64| (z / (1.0 + (-z).exp())) as f32;
        // t=0: [0, 0, 0, 1.0] . w = 0.5
        // t=1: [0, 0, 1.0, 2.0] . w = 3.0 + 1.0 = 4.0
        // t=2: [0, 1.0, 2.0, -1.0] . w = -2.0 + 6.0 - 0.5 = 3.5
        // t=3: [1.0, 2.0, -1.0, 4.0] . w = 1.0 - 4.0 - 3.0 + 2.0 = -4.0
        // t=4: [2.0, -1.0, 4.0, 0.5] . w = 2.0 + 2.0 + 12.0 + 0.25 = 16.25
        let want = [silu(0.5), silu(4.0), silu(3.5), silu(-4.0), silu(16.25)];
        for (t, (&g, &e)) in got.iter().zip(&want).enumerate() {
            assert!((g - e).abs() <= 1e-5, "t={t}: got {g} vs want {e}");
        }
        // Reversed taps must disagree significantly (non-tautological tap-order check).
        let w_rev = [0.5f32, 3.0, -2.0, 1.0];
        let rev = causal_conv1d_silu(&x, &w_rev, 5, 1, 4).expect("rev");
        let (_, diff) = cos_and_max_abs(&got, &rev);
        assert!(diff > 0.5, "reversed taps did not differ: {diff}");
    }

    #[test]
    fn refuses_overflow_beta_range_zero_dims_and_bad_state_len() {
        let cfg = cfg();
        let mut st = GdnState::new(&cfg).expect("cfg");
        // Overflow in checked_product
        let ov = gdn_prefill_chunkwise(&cfg, &mut st, usize::MAX, 1, &[], &[], &[], &[], &[]);
        assert!(matches!(ov, Err(GdnError::InvalidConfig(_))));
        let ov_conv = causal_conv1d_silu(&[], &[], usize::MAX, 2, 1);
        assert!(matches!(ov_conv, Err(GdnError::InvalidConfig(_))));
        // key_dim == 0, val_dim == 0
        assert!(matches!(
            GdnConfig { key_dim: 0, ..cfg }.validate(),
            Err(GdnError::InvalidConfig(_))
        ));
        assert!(matches!(
            GdnConfig { val_dim: 0, ..cfg }.validate(),
            Err(GdnError::InvalidConfig(_))
        ));
        // beta out of [0, 1]
        let q = vec![0.1f32; cfg.q_len()];
        let v = vec![0.1f32; cfg.v_len()];
        let g = vec![-0.1f32; cfg.num_v_heads];
        let neg_b = vec![-0.01f32; cfg.num_v_heads];
        let big_b = vec![1.01f32; cfg.num_v_heads];
        assert!(matches!(
            gdn_recurrent_step(&cfg, &mut st, &q, &q, &v, &g, &neg_b),
            Err(GdnError::InvalidConfig(_))
        ));
        assert!(matches!(
            gdn_recurrent_step(&cfg, &mut st, &q, &q, &v, &g, &big_b),
            Err(GdnError::InvalidConfig(_))
        ));
        // Bad state length even when seq_len == 0
        let mut bad_st = GdnState {
            recurrent: vec![0.0; 1],
        };
        assert!(matches!(
            gdn_prefill_token_by_token(&cfg, &mut bad_st, 0, &[], &[], &[], &[], &[]),
            Err(GdnError::LengthMismatch { .. })
        ));
        // causal_conv1d_silu refusals: channels == 0, kernel == 0, non-finite weight
        assert!(matches!(
            causal_conv1d_silu(&[], &[], 1, 0, 1),
            Err(GdnError::InvalidConfig(_))
        ));
        assert!(matches!(
            causal_conv1d_silu(&[], &[], 1, 1, 0),
            Err(GdnError::InvalidConfig(_))
        ));
        assert_eq!(
            causal_conv1d_silu(&[1.0], &[f32::NAN], 1, 1, 1),
            Err(GdnError::NonFiniteInput)
        );
    }
}
