//! QWEN4-001 P1 (#8265): unified per-request decode state for Qwen4-35B-A3B
//! (and the parameterised `qwen35moe` shape, R323d).
//!
//! One [`Qwen4RequestState`] holds everything a single request mutates while
//! decoding: GDN recurrent state `S_t` and causal conv1d ring, a dense QSA KV
//! cache bounded by [`MVP1_STATE_MAX_CTX`], the n-gram / PLE decode state, and
//! the hyper-connection residual scratch. [`Qwen4RequestState::reset`] returns
//! every byte to the cold state, so a slot reused after EOS cannot leak the
//! previous request into the next one. [`Qwen4StatePool`] keeps independent
//! slots so that mutating one request never alters another.

use crate::qwen4_exp_embed::{NgramConfig, NgramError, NgramState, PleParams, PleState};
use thiserror::Error;

/// Largest context a request state may hold in the MVP-1 scope.
pub const MVP1_STATE_MAX_CTX: usize = 2048;

/// Refusals raised by the per-request state manager.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StateError {
    /// The shape cannot describe a valid request state.
    #[error("invalid state config: {0}")]
    InvalidConfig(&'static str),
    /// The request already holds `max_ctx` tokens or KV rows.
    #[error("context limit exceeded: position {pos} >= max_ctx {max_ctx}")]
    ContextLimitExceeded {
        /// Position that was requested.
        pos: usize,
        /// Configured context limit.
        max_ctx: usize,
    },
    /// The layer index is not in the shape.
    #[error("layer {layer} out of bounds (num_layers {num_layers})")]
    LayerIndexOutOfBounds {
        /// Requested layer.
        layer: usize,
        /// Number of layers in the shape.
        num_layers: usize,
    },
    /// The layer exists but is of the other kind.
    #[error("layer {layer} is not a {expected} layer")]
    LayerKindMismatch {
        /// Requested layer.
        layer: usize,
        /// Kind the caller asked for.
        expected: &'static str,
    },
    /// The slot index is not in the pool.
    #[error("slot {slot} out of bounds (num_slots {num_slots})")]
    SlotOutOfBounds {
        /// Requested slot.
        slot: usize,
        /// Number of slots in the pool.
        num_slots: usize,
    },
    /// A buffer has the wrong length.
    #[error("length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Required length.
        expected: usize,
        /// Length that was supplied.
        actual: usize,
    },
    /// A NaN or infinite value was supplied where only finite values are allowed.
    #[error("non-finite input")]
    NonFiniteInput,
    /// The n-gram / PLE stage refused the token or config (#8458).
    #[error(transparent)]
    Ngram(#[from] NgramError),
}

/// Kind of state a layer carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerStateKind {
    /// Gated DeltaNet layer: recurrent state plus conv1d ring.
    Gdn,
    /// Quadratic/softmax attention layer: dense KV cache.
    Qsa,
}

/// Dimensions that fix the state layout of one request.
#[derive(Debug, Clone)]
pub struct Qwen4StateShape {
    /// Kind of each layer, in model order.
    pub layer_kinds: Vec<LayerStateKind>,
    /// Maximum tokens per request, `1..=MVP1_STATE_MAX_CTX`.
    pub max_ctx: usize,
    /// GDN value heads.
    pub gdn_num_v_heads: usize,
    /// GDN key dimension.
    pub gdn_key_dim: usize,
    /// GDN value dimension.
    pub gdn_val_dim: usize,
    /// Causal conv1d channel count.
    pub gdn_conv_dim: usize,
    /// Causal conv1d kernel size (the ring holds `kernel - 1` rows).
    pub gdn_conv_kernel: usize,
    /// QSA KV heads.
    pub qsa_num_kv_heads: usize,
    /// QSA head dimension.
    pub qsa_head_dim: usize,
    /// Hyper-connection stream count.
    pub hc_streams: usize,
    /// Model hidden size.
    pub hidden_dim: usize,
    /// N-gram config (`Some` for Qwen4, `None` for qwen35moe).
    pub ngram_config: Option<NgramConfig>,
    /// PLE conv kernel size.
    pub ple_conv_kernel: usize,
    /// PLE conv dilation; must equal `ngram_config.ngram_size` when present.
    pub ple_conv_dilation: usize,
    /// PLE embedding width.
    pub ple_dim: usize,
}

/// GDN recurrent state and causal conv1d history for one layer.
#[derive(Debug, Clone)]
pub struct GdnLayerState {
    /// Recurrent state `S_t`, `num_v_heads * key_dim * val_dim` floats.
    pub recurrent: Vec<f32>,
    /// Conv1d history, `conv_dim * (conv_kernel - 1)` floats, oldest row first.
    pub conv_ring: Vec<f32>,
    conv_dim: usize,
}

impl GdnLayerState {
    fn new(s: &Qwen4StateShape) -> Self {
        Self {
            recurrent: vec![0.0; s.gdn_num_v_heads * s.gdn_key_dim * s.gdn_val_dim],
            conv_ring: vec![0.0; s.gdn_conv_dim * (s.gdn_conv_kernel - 1)],
            conv_dim: s.gdn_conv_dim,
        }
    }

    /// Pushes one conv input row into the ring (dropping the oldest) and
    /// replaces the recurrent state. Inputs are validated before any mutation.
    pub fn update_conv_and_recurrent(
        &mut self,
        conv_input: &[f32],
        recurrent: &[f32],
    ) -> Result<(), StateError> {
        check_len(conv_input.len(), self.conv_dim)?;
        check_len(recurrent.len(), self.recurrent.len())?;
        check_finite(conv_input)?;
        check_finite(recurrent)?;
        let n = self.conv_ring.len();
        if n > 0 {
            let d = self.conv_dim;
            self.conv_ring.copy_within(d.., 0);
            self.conv_ring[n - d..].copy_from_slice(conv_input);
        }
        self.recurrent.copy_from_slice(recurrent);
        Ok(())
    }

    /// Zeroes the recurrent state and the conv ring.
    pub fn reset(&mut self) {
        self.recurrent.fill(0.0);
        self.conv_ring.fill(0.0);
    }
}

/// Dense KV cache for one QSA layer.
#[derive(Debug, Clone)]
pub struct QsaLayerKvCache {
    /// Keys, `len * kv_stride` floats.
    pub keys: Vec<f32>,
    /// Values, `len * kv_stride` floats.
    pub values: Vec<f32>,
    /// Number of cached rows.
    pub len: usize,
    /// Maximum rows.
    pub max_ctx: usize,
    /// Floats per row (`num_kv_heads * head_dim`).
    pub kv_stride: usize,
}

impl QsaLayerKvCache {
    fn new(s: &Qwen4StateShape) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            len: 0,
            max_ctx: s.max_ctx,
            kv_stride: s.qsa_num_kv_heads * s.qsa_head_dim,
        }
    }

    /// Appends one key/value row and returns its row index.
    pub fn append(&mut self, k: &[f32], v: &[f32]) -> Result<usize, StateError> {
        check_len(k.len(), self.kv_stride)?;
        check_len(v.len(), self.kv_stride)?;
        check_finite(k)?;
        check_finite(v)?;
        if self.len >= self.max_ctx {
            return Err(StateError::ContextLimitExceeded {
                pos: self.len,
                max_ctx: self.max_ctx,
            });
        }
        let idx = self.len;
        self.keys.extend_from_slice(k);
        self.values.extend_from_slice(v);
        self.len += 1;
        Ok(idx)
    }

    /// Zeroes and drops every cached row.
    pub fn reset(&mut self) {
        self.keys.fill(0.0);
        self.values.fill(0.0);
        self.keys.clear();
        self.values.clear();
        self.len = 0;
    }
}

/// State of one layer.
#[derive(Debug, Clone)]
pub enum LayerState {
    /// GDN layer state.
    Gdn(GdnLayerState),
    /// QSA layer KV cache.
    Qsa(QsaLayerKvCache),
}

/// Everything one request mutates while decoding.
#[derive(Debug, Clone)]
pub struct Qwen4RequestState {
    shape: Qwen4StateShape,
    position: usize,
    layers: Vec<LayerState>,
    ngram: Option<NgramState>,
    ple: Option<PleState>,
    hc_residual: Vec<f32>,
}

fn fresh_ngram(shape: &Qwen4StateShape) -> Option<NgramState> {
    shape.ngram_config.as_ref().map(NgramState::new)
}

fn fresh_ple(shape: &Qwen4StateShape) -> Option<PleState> {
    let ngram = shape.ngram_config.as_ref()?;
    let params = PleParams {
        ngram,
        hidden_size: shape.hidden_dim,
        hc_count: shape.hc_streams,
        kernel: shape.ple_conv_kernel,
        eps: 0.0,
        table: &[],
        key_proj: &[],
        value_proj: &[],
        norm_key: &[],
        norm_query: &[],
        norm_conv: &[],
        conv_w: &[],
    };
    PleState::new(&params).ok()
}

impl Qwen4RequestState {
    /// Cold state for `shape`. Refuses shapes outside the MVP-1 scope.
    pub fn new(shape: Qwen4StateShape) -> Result<Self, StateError> {
        validate_shape(&shape)?;
        let layers: Vec<LayerState> = shape
            .layer_kinds
            .iter()
            .map(|kind| match kind {
                LayerStateKind::Gdn => LayerState::Gdn(GdnLayerState::new(&shape)),
                LayerStateKind::Qsa => LayerState::Qsa(QsaLayerKvCache::new(&shape)),
            })
            .collect();
        Ok(Self {
            position: 0,
            layers,
            ngram: fresh_ngram(&shape),
            ple: fresh_ple(&shape),
            hc_residual: vec![0.0; shape.hc_streams * shape.hidden_dim],
            shape,
        })
    }

    /// The shape this state was built for.
    pub fn shape(&self) -> &Qwen4StateShape {
        &self.shape
    }

    /// Tokens advanced since the last reset.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Advances by one token, feeding the n-gram context when present.
    /// Returns the position the token occupied (the value before the increment).
    pub fn advance_token(&mut self, token_id: i64) -> Result<usize, StateError> {
        if self.position >= self.shape.max_ctx {
            return Err(StateError::ContextLimitExceeded {
                pos: self.position,
                max_ctx: self.shape.max_ctx,
            });
        }
        if let (Some(ngram), Some(cfg)) = (self.ngram.as_mut(), self.shape.ngram_config.as_ref()) {
            ngram.ids(cfg, &[token_id])?;
        }
        let idx = self.position;
        self.position += 1;
        Ok(idx)
    }

    /// Mutable GDN state of `layer`.
    pub fn gdn_mut(&mut self, layer: usize) -> Result<&mut GdnLayerState, StateError> {
        let num_layers = self.layers.len();
        match self.layers.get_mut(layer) {
            None => Err(StateError::LayerIndexOutOfBounds { layer, num_layers }),
            Some(LayerState::Gdn(s)) => Ok(s),
            Some(LayerState::Qsa(_)) => Err(StateError::LayerKindMismatch {
                layer,
                expected: "Gdn",
            }),
        }
    }

    /// Mutable QSA KV cache of `layer`.
    pub fn qsa_mut(&mut self, layer: usize) -> Result<&mut QsaLayerKvCache, StateError> {
        let num_layers = self.layers.len();
        match self.layers.get_mut(layer) {
            None => Err(StateError::LayerIndexOutOfBounds { layer, num_layers }),
            Some(LayerState::Qsa(s)) => Ok(s),
            Some(LayerState::Gdn(_)) => Err(StateError::LayerKindMismatch {
                layer,
                expected: "Qsa",
            }),
        }
    }

    /// Hyper-connection residual scratch.
    pub fn hc_residual(&self) -> &[f32] {
        &self.hc_residual
    }

    /// Mutable hyper-connection residual scratch.
    pub fn hc_residual_mut(&mut self) -> &mut [f32] {
        &mut self.hc_residual
    }

    /// Returns every buffer, the position, and the n-gram/PLE state to cold.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            match layer {
                LayerState::Gdn(g) => g.reset(),
                LayerState::Qsa(q) => q.reset(),
            }
        }
        self.hc_residual.fill(0.0);
        self.position = 0;
        self.ngram = fresh_ngram(&self.shape);
        self.ple = fresh_ple(&self.shape);
    }

    /// True when the position is 0 and every buffer is bit-exact `0.0`.
    pub fn is_cold_clean(&self) -> bool {
        self.position == 0
            && all_bits_zero(&self.hc_residual)
            && self.layers.iter().all(layer_is_cold)
            && self.ngram_is_fresh()
            && self.ple_is_fresh()
    }

    fn ngram_is_fresh(&self) -> bool {
        match (&self.ngram, &self.shape.ngram_config) {
            (Some(n), Some(cfg)) => *n == NgramState::new(cfg),
            (None, None) => true,
            _ => false,
        }
    }

    fn ple_is_fresh(&self) -> bool {
        match (&self.ple, &self.shape.ngram_config) {
            (Some(p), Some(cfg)) => *p.ngram() == NgramState::new(cfg) && p.is_cold(),
            (None, None) => true,
            _ => false,
        }
    }

    /// Largest absolute difference over position, GDN state, QSA active KV and
    /// the HC residual. Length gaps in QSA caches and position gaps count as
    /// differences, so a missing `reset()` shows up as a non-zero result.
    pub fn max_abs_diff(&self, other: &Self) -> Result<f32, StateError> {
        check_compatible(self, other)?;
        let mut m = self.position.abs_diff(other.position) as f32;
        m = fold_max(m, slices_diff(&self.hc_residual, &other.hc_residual));
        for (a, b) in self.layers.iter().zip(&other.layers) {
            m = fold_max(m, layer_diff(a, b));
        }
        Ok(m)
    }

    /// Copy of the complete state.
    #[must_use]
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    /// Replaces this state with `snap`. Refuses a snapshot of another shape.
    pub fn restore(&mut self, snap: &Self) -> Result<(), StateError> {
        check_compatible(self, snap)?;
        *self = snap.clone();
        Ok(())
    }
}

/// `num_slots` independent request states.
#[derive(Debug, Clone)]
pub struct Qwen4StatePool {
    slots: Vec<Qwen4RequestState>,
}

impl Qwen4StatePool {
    /// Pool of `num_slots` cold states built from `shape`.
    pub fn new(shape: Qwen4StateShape, num_slots: usize) -> Result<Self, StateError> {
        if num_slots == 0 {
            return Err(StateError::InvalidConfig("num_slots must be >= 1"));
        }
        let proto = Qwen4RequestState::new(shape)?;
        Ok(Self {
            slots: vec![proto; num_slots],
        })
    }

    /// Number of slots.
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    /// Shared access to slot `i`.
    pub fn slot(&self, i: usize) -> Result<&Qwen4RequestState, StateError> {
        let num_slots = self.slots.len();
        self.slots
            .get(i)
            .ok_or(StateError::SlotOutOfBounds { slot: i, num_slots })
    }

    /// Mutable access to slot `i`.
    pub fn slot_mut(&mut self, i: usize) -> Result<&mut Qwen4RequestState, StateError> {
        let num_slots = self.slots.len();
        self.slots
            .get_mut(i)
            .ok_or(StateError::SlotOutOfBounds { slot: i, num_slots })
    }

    /// Resets slot `i` only.
    pub fn reset_slot(&mut self, i: usize) -> Result<(), StateError> {
        self.slot_mut(i)?.reset();
        Ok(())
    }
}

fn check_len(actual: usize, expected: usize) -> Result<(), StateError> {
    if actual == expected {
        Ok(())
    } else {
        Err(StateError::LengthMismatch { expected, actual })
    }
}

fn check_finite(xs: &[f32]) -> Result<(), StateError> {
    if xs.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(StateError::NonFiniteInput)
    }
}

fn all_bits_zero(xs: &[f32]) -> bool {
    xs.iter().all(|x| x.to_bits() == 0)
}

fn layer_is_cold(layer: &LayerState) -> bool {
    match layer {
        LayerState::Gdn(g) => all_bits_zero(&g.recurrent) && all_bits_zero(&g.conv_ring),
        LayerState::Qsa(q) => q.len == 0 && all_bits_zero(&q.keys) && all_bits_zero(&q.values),
    }
}

fn fold_max(acc: f32, d: f32) -> f32 {
    if d.is_nan() || d > acc {
        d
    } else {
        acc
    }
}

fn slices_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, fold_max)
}

fn layer_diff(a: &LayerState, b: &LayerState) -> f32 {
    match (a, b) {
        (LayerState::Gdn(x), LayerState::Gdn(y)) => fold_max(
            slices_diff(&x.recurrent, &y.recurrent),
            slices_diff(&x.conv_ring, &y.conv_ring),
        ),
        (LayerState::Qsa(x), LayerState::Qsa(y)) => {
            let n = x.len.min(y.len) * x.kv_stride;
            let len_gap = x.len.abs_diff(y.len) as f32;
            let k = slices_diff(
                x.keys.get(..n).unwrap_or(&[]),
                y.keys.get(..n).unwrap_or(&[]),
            );
            let v = slices_diff(
                x.values.get(..n).unwrap_or(&[]),
                y.values.get(..n).unwrap_or(&[]),
            );
            fold_max(len_gap, fold_max(k, v))
        },
        _ => f32::INFINITY,
    }
}

fn check_compatible(a: &Qwen4RequestState, b: &Qwen4RequestState) -> Result<(), StateError> {
    if a.shape.max_ctx != b.shape.max_ctx {
        return Err(StateError::InvalidConfig("max_ctx differs"));
    }
    if a.shape.hc_streams != b.shape.hc_streams || a.shape.hidden_dim != b.shape.hidden_dim {
        return Err(StateError::InvalidConfig("hc shape differs"));
    }
    if a.shape.ngram_config.is_some() != b.shape.ngram_config.is_some() {
        return Err(StateError::InvalidConfig("ngram presence differs"));
    }
    check_len(b.layers.len(), a.layers.len())?;
    for (i, (x, y)) in a.layers.iter().zip(&b.layers).enumerate() {
        match (x, y) {
            (LayerState::Gdn(x), LayerState::Gdn(y)) => {
                check_len(y.recurrent.len(), x.recurrent.len())?;
                check_len(y.conv_ring.len(), x.conv_ring.len())?;
            },
            (LayerState::Qsa(x), LayerState::Qsa(y)) => {
                check_len(y.kv_stride, x.kv_stride)?;
                check_len(y.max_ctx, x.max_ctx)?;
            },
            (LayerState::Gdn(_), _) => {
                return Err(StateError::LayerKindMismatch {
                    layer: i,
                    expected: "Gdn",
                })
            },
            (LayerState::Qsa(_), _) => {
                return Err(StateError::LayerKindMismatch {
                    layer: i,
                    expected: "Qsa",
                })
            },
        }
    }
    Ok(())
}

fn validate_shape(s: &Qwen4StateShape) -> Result<(), StateError> {
    if s.layer_kinds.is_empty() {
        return Err(StateError::InvalidConfig("layer_kinds is empty"));
    }
    if s.max_ctx == 0 || s.max_ctx > MVP1_STATE_MAX_CTX {
        return Err(StateError::InvalidConfig("max_ctx must be in 1..=2048"));
    }
    if s.hc_streams == 0 || s.hidden_dim == 0 {
        return Err(StateError::InvalidConfig(
            "hc_streams and hidden_dim must be > 0",
        ));
    }
    let has = |k: LayerStateKind| s.layer_kinds.contains(&k);
    let gdn_dims = [
        s.gdn_num_v_heads,
        s.gdn_key_dim,
        s.gdn_val_dim,
        s.gdn_conv_dim,
        s.gdn_conv_kernel,
    ];
    if has(LayerStateKind::Gdn) && gdn_dims.contains(&0) {
        return Err(StateError::InvalidConfig("gdn dims must be > 0"));
    }
    let qsa_dims = [s.qsa_num_kv_heads, s.qsa_head_dim];
    if has(LayerStateKind::Qsa) && qsa_dims.contains(&0) {
        return Err(StateError::InvalidConfig("qsa dims must be > 0"));
    }
    if let Some(cfg) = &s.ngram_config {
        validate_ngram(s, cfg)?;
    }
    Ok(())
}

fn validate_ngram(s: &Qwen4StateShape, cfg: &NgramConfig) -> Result<(), StateError> {
    if cfg.ngram_size < 2
        || cfg.heads_per_ngram == 0
        || cfg.ngram_vocab_size_base == 0
        || cfg.vocab_size == 0
        || cfg.embed_dim == 0
    {
        return Err(StateError::InvalidConfig(
            "ngram_size >= 2 and all ngram dims must be > 0",
        ));
    }
    if s.ple_conv_kernel == 0 {
        return Err(StateError::InvalidConfig("ple_conv_kernel must be > 0"));
    }
    if s.ple_conv_dilation != cfg.ngram_size {
        return Err(StateError::InvalidConfig(
            "ple_conv_dilation must equal ngram_size",
        ));
    }
    cfg.validate()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use LayerStateKind::{Gdn, Qsa};

    fn ngram_cfg() -> NgramConfig {
        NgramConfig {
            vocab_size: 100,
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 50,
            seed: 1234,
            eos_token_id: 0,
            embed_dim: 8,
            ple_layer_index: 0,
        }
    }

    fn shape_with(ngram: Option<NgramConfig>) -> Qwen4StateShape {
        Qwen4StateShape {
            layer_kinds: vec![Gdn, Gdn, Gdn, Qsa],
            max_ctx: 16,
            gdn_num_v_heads: 2,
            gdn_key_dim: 3,
            gdn_val_dim: 2,
            gdn_conv_dim: 4,
            gdn_conv_kernel: 3,
            qsa_num_kv_heads: 1,
            qsa_head_dim: 2,
            hc_streams: 2,
            hidden_dim: 4,
            ngram_config: ngram,
            ple_conv_kernel: 3,
            ple_conv_dilation: 3,
            ple_dim: 8,
        }
    }

    fn qwen4_shape() -> Qwen4StateShape {
        shape_with(Some(ngram_cfg()))
    }

    #[test]
    fn zero_ple_kernel_fresh_state_is_cold_clean() {
        // PleState::new accepted kernel 0 with an empty history before #8502.
        let mut shape = qwen4_shape();
        shape.ple_conv_kernel = 0;
        let st = Qwen4RequestState {
            ple: fresh_ple(&shape),
            ngram: fresh_ngram(&shape),
            hc_residual: vec![0.0; shape.hc_streams * shape.hidden_dim],
            layers: Vec::new(),
            position: 0,
            shape,
        };
        assert!(st.ple.is_some());
        assert!(st.is_cold_clean());
    }

    fn qwen35_shape() -> Qwen4StateShape {
        shape_with(None)
    }

    #[test]
    fn dirty_ple_conv_history_is_not_cold_clean() {
        // EOS is token 0 here (ngram_cfg().eos_token_id). Feeding EOS into an
        // all-EOS context leaves the n-gram context unchanged, so the only thing
        // that differs after step() is the PLE conv history. Asserted below.
        let mut st = Qwen4RequestState::new(qwen4_shape()).expect("valid shape");
        assert!(st.is_cold_clean());
        let cfg = ngram_cfg();
        let table = vec![0.5f32; 1000];
        let key_proj = vec![0.1f32; 64];
        let value_proj = vec![0.1f32; 32];
        let norm = vec![0.0f32; 8];
        let conv_w = vec![0.1f32; 24];
        let params = PleParams {
            ngram: &cfg,
            hidden_size: 4,
            hc_count: 2,
            kernel: 3,
            eps: 1e-6,
            table: &table,
            key_proj: &key_proj,
            value_proj: &value_proj,
            norm_key: &norm,
            norm_query: &norm,
            norm_conv: &norm,
            conv_w: &conv_w,
        };
        let hidden = vec![1.0f32; 8];
        st.ple
            .as_mut()
            .expect("qwen4 shape carries PLE")
            .step(&params, &hidden, &[0])
            .expect("step accepts synthetic params");
        // Isolation: the PLE n-gram (the one step() advances) must still equal a
        // fresh one, so only the conv history can make the state dirty. Without
        // this, the assertion below could pass via the n-gram check alone.
        assert!(
            *st.ple.as_ref().expect("qwen4 shape carries PLE").ngram() == NgramState::new(&cfg),
            "feeding EOS must leave the PLE n-gram context fresh"
        );
        assert!(
            !st.ple.as_ref().expect("qwen4 shape carries PLE").is_cold(),
            "step must write the conv history"
        );
        assert!(!st.is_cold_clean(), "dirty conv history must not read cold");
    }

    /// Deterministic synthetic decode: one GDN update per GDN layer and one KV
    /// row per QSA layer per token, plus an HC residual write.
    fn run_request(
        st: &mut Qwen4RequestState,
        tokens: &[i64],
        seed: f32,
    ) -> Result<(), StateError> {
        let kinds = st.shape().layer_kinds.clone();
        let conv_dim = st.shape().gdn_conv_dim;
        let rec_len = st.shape().gdn_num_v_heads * st.shape().gdn_key_dim * st.shape().gdn_val_dim;
        let kv = st.shape().qsa_num_kv_heads * st.shape().qsa_head_dim;
        for &t in tokens {
            let pos = st.advance_token(t)?;
            let base = seed + t as f32 * 0.01 + pos as f32 * 0.001;
            for (l, kind) in kinds.iter().enumerate() {
                match kind {
                    LayerStateKind::Gdn => {
                        let conv: Vec<f32> = (0..conv_dim).map(|i| base + i as f32 * 0.1).collect();
                        let rec: Vec<f32> =
                            (0..rec_len).map(|i| base * 0.5 - i as f32 * 0.01).collect();
                        st.gdn_mut(l)?.update_conv_and_recurrent(&conv, &rec)?;
                    },
                    LayerStateKind::Qsa => {
                        let k: Vec<f32> = (0..kv).map(|i| base + i as f32).collect();
                        let v: Vec<f32> = (0..kv).map(|i| base - i as f32).collect();
                        st.qsa_mut(l)?.append(&k, &v)?;
                    },
                }
            }
            for (i, x) in st.hc_residual_mut().iter_mut().enumerate() {
                *x = base + i as f32;
            }
        }
        Ok(())
    }

    #[test]
    fn req_b_after_a_with_eos_reset_matches_cold_within_1e_6() -> Result<(), StateError> {
        let mut st = Qwen4RequestState::new(qwen4_shape())?;
        run_request(&mut st, &[5, 0, 7], 1.0)?;
        assert!(!st.is_cold_clean());
        st.reset();
        assert!(st.is_cold_clean());
        run_request(&mut st, &[9, 10], 2.0)?;
        let mut cold = Qwen4RequestState::new(qwen4_shape())?;
        run_request(&mut cold, &[9, 10], 2.0)?;
        let d = st.max_abs_diff(&cold)?;
        assert!(d <= 1e-6, "diff after reset = {d}");
        Ok(())
    }

    #[test]
    fn req_b_after_a_without_reset_diverges_from_cold() -> Result<(), StateError> {
        let mut st = Qwen4RequestState::new(qwen4_shape())?;
        run_request(&mut st, &[5, 0, 7], 1.0)?;
        run_request(&mut st, &[9, 10], 2.0)?;
        let mut cold = Qwen4RequestState::new(qwen4_shape())?;
        run_request(&mut cold, &[9, 10], 2.0)?;
        let d = st.max_abs_diff(&cold)?;
        assert!(d > 1e-3, "missing reset must be caught, diff = {d}");
        Ok(())
    }

    #[test]
    fn snapshot_and_restore_preserves_prefix_state() -> Result<(), StateError> {
        let prefix = [1, 2, 3];
        let mut st = Qwen4RequestState::new(qwen4_shape())?;
        run_request(&mut st, &prefix, 1.0)?;
        let snap = st.snapshot();
        run_request(&mut st, &[4, 5], 3.0)?;
        st.restore(&snap)?;
        run_request(&mut st, &[6, 7], 4.0)?;
        let mut fresh = Qwen4RequestState::new(qwen4_shape())?;
        run_request(&mut fresh, &prefix, 1.0)?;
        run_request(&mut fresh, &[6, 7], 4.0)?;
        assert_eq!(st.position(), 5);
        assert_eq!(st.max_abs_diff(&fresh)?, 0.0);
        Ok(())
    }

    #[test]
    fn pool_per_slot_isolation() -> Result<(), StateError> {
        let mut pool = Qwen4StatePool::new(qwen4_shape(), 2)?;
        assert_eq!(pool.num_slots(), 2);
        run_request(pool.slot_mut(0)?, &[1, 2, 3], 1.0)?;
        assert!(!pool.slot(0)?.is_cold_clean());
        assert!(pool.slot(1)?.is_cold_clean());
        let cold = Qwen4RequestState::new(qwen4_shape())?;
        assert_eq!(pool.slot(1)?.max_abs_diff(&cold)?, 0.0);
        pool.reset_slot(0)?;
        assert!(pool.slot(0)?.is_cold_clean());
        Ok(())
    }

    #[test]
    fn qwen35moe_shape_without_ngram_and_ple_works() -> Result<(), StateError> {
        let mut st = Qwen4RequestState::new(qwen35_shape())?;
        assert!(st.ngram.is_none() && st.ple.is_none());
        run_request(&mut st, &[1, 2, 3], 1.0)?;
        assert_eq!(st.position(), 3);
        st.reset();
        assert!(st.is_cold_clean());
        Ok(())
    }

    #[test]
    fn gdn_conv_ring_shifts_oldest_out() -> Result<(), StateError> {
        let mut st = Qwen4RequestState::new(qwen4_shape())?;
        let g = st.gdn_mut(0)?;
        g.update_conv_and_recurrent(&[1.0; 4], &[0.0; 12])?;
        assert_eq!(g.conv_ring, [vec![0.0; 4], vec![1.0; 4]].concat());
        g.update_conv_and_recurrent(&[2.0; 4], &[0.0; 12])?;
        assert_eq!(g.conv_ring, [vec![1.0; 4], vec![2.0; 4]].concat());
        Ok(())
    }

    #[test]
    fn gdn_update_refuses_bad_input_without_mutating() -> Result<(), StateError> {
        let mut st = Qwen4RequestState::new(qwen4_shape())?;
        let g = st.gdn_mut(0)?;
        assert_eq!(
            g.update_conv_and_recurrent(&[1.0; 3], &[0.0; 12]),
            Err(StateError::LengthMismatch {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(
            g.update_conv_and_recurrent(&[1.0; 4], &[0.0; 5]),
            Err(StateError::LengthMismatch {
                expected: 12,
                actual: 5
            })
        );
        assert_eq!(
            g.update_conv_and_recurrent(&[f32::NAN; 4], &[0.0; 12]),
            Err(StateError::NonFiniteInput)
        );
        assert_eq!(
            g.update_conv_and_recurrent(&[1.0; 4], &[f32::INFINITY; 12]),
            Err(StateError::NonFiniteInput)
        );
        assert!(g.recurrent.iter().all(|x| x.to_bits() == 0));
        assert!(g.conv_ring.iter().all(|x| x.to_bits() == 0));
        Ok(())
    }

    #[test]
    fn qsa_append_refusals_and_limit() -> Result<(), StateError> {
        let mut s = qwen4_shape();
        s.max_ctx = 2;
        let mut st = Qwen4RequestState::new(s)?;
        let q = st.qsa_mut(3)?;
        assert_eq!(q.append(&[1.0, 2.0], &[3.0, 4.0])?, 0);
        assert_eq!(
            q.append(&[1.0], &[1.0, 2.0]),
            Err(StateError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            q.append(&[1.0, 2.0], &[1.0]),
            Err(StateError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            q.append(&[f32::NAN, 0.0], &[0.0, 0.0]),
            Err(StateError::NonFiniteInput)
        );
        assert_eq!(q.append(&[1.0, 2.0], &[3.0, 4.0])?, 1);
        assert_eq!(
            q.append(&[1.0, 2.0], &[3.0, 4.0]),
            Err(StateError::ContextLimitExceeded { pos: 2, max_ctx: 2 })
        );
        assert_eq!(q.len, 2);
        assert_eq!(q.keys.len(), 4);
        q.reset();
        assert_eq!(q.len, 0);
        assert!(q.keys.is_empty() && q.values.is_empty());
        Ok(())
    }

    #[test]
    fn advance_refuses_past_max_ctx() -> Result<(), StateError> {
        let mut s = qwen4_shape();
        s.max_ctx = 2;
        let mut st = Qwen4RequestState::new(s)?;
        assert_eq!(st.advance_token(5)?, 0);
        assert_eq!(st.advance_token(6)?, 1);
        assert_eq!(
            st.advance_token(7),
            Err(StateError::ContextLimitExceeded { pos: 2, max_ctx: 2 })
        );
        assert_eq!(st.position(), 2);
        Ok(())
    }

    #[test]
    fn layer_kind_and_index_refusals() -> Result<(), StateError> {
        let mut st = Qwen4RequestState::new(qwen4_shape())?;
        assert_eq!(
            st.gdn_mut(3).map(|_| ()),
            Err(StateError::LayerKindMismatch {
                layer: 3,
                expected: "Gdn"
            })
        );
        assert_eq!(
            st.qsa_mut(0).map(|_| ()),
            Err(StateError::LayerKindMismatch {
                layer: 0,
                expected: "Qsa"
            })
        );
        assert_eq!(
            st.gdn_mut(4).map(|_| ()),
            Err(StateError::LayerIndexOutOfBounds {
                layer: 4,
                num_layers: 4
            })
        );
        assert_eq!(
            st.qsa_mut(9).map(|_| ()),
            Err(StateError::LayerIndexOutOfBounds {
                layer: 9,
                num_layers: 4
            })
        );
        Ok(())
    }

    #[test]
    fn slot_out_of_bounds_refusals() -> Result<(), StateError> {
        let mut pool = Qwen4StatePool::new(qwen4_shape(), 2)?;
        assert_eq!(
            pool.slot(2).map(|_| ()),
            Err(StateError::SlotOutOfBounds {
                slot: 2,
                num_slots: 2
            })
        );
        assert_eq!(
            pool.slot_mut(5).map(|_| ()),
            Err(StateError::SlotOutOfBounds {
                slot: 5,
                num_slots: 2
            })
        );
        assert_eq!(
            pool.reset_slot(7),
            Err(StateError::SlotOutOfBounds {
                slot: 7,
                num_slots: 2
            })
        );
        assert_eq!(
            Qwen4StatePool::new(qwen4_shape(), 0).map(|_| ()),
            Err(StateError::InvalidConfig("num_slots must be >= 1"))
        );
        Ok(())
    }

    #[test]
    fn invalid_shapes_are_refused() {
        let refused = |s: Qwen4StateShape| {
            matches!(Qwen4RequestState::new(s), Err(StateError::InvalidConfig(_)))
        };
        let mut s = qwen4_shape();
        s.max_ctx = 0;
        assert!(refused(s));
        let mut s = qwen4_shape();
        s.max_ctx = MVP1_STATE_MAX_CTX + 1;
        assert!(refused(s));
        let mut s = qwen4_shape();
        s.layer_kinds.clear();
        assert!(refused(s));
        let mut s = qwen4_shape();
        s.hidden_dim = 0;
        assert!(refused(s));
        let mut s = qwen4_shape();
        s.gdn_conv_kernel = 0;
        assert!(refused(s));
        let mut s = qwen4_shape();
        s.qsa_head_dim = 0;
        assert!(refused(s));
        let mut s = qwen4_shape();
        s.ple_conv_kernel = 0;
        assert!(refused(s));
        let mut s = qwen4_shape();
        s.ple_conv_dilation = 2;
        assert!(refused(s));
        let mut s = qwen4_shape();
        if let Some(c) = s.ngram_config.as_mut() {
            c.ngram_size = 1;
        }
        assert!(refused(s));
        let mut s = qwen35_shape();
        s.layer_kinds = vec![Qsa];
        s.qsa_num_kv_heads = 0;
        assert!(refused(s));
        let mut s = qwen35_shape();
        s.layer_kinds = vec![Gdn];
        s.gdn_val_dim = 0;
        assert!(refused(s));
    }

    #[test]
    fn ngram_config_refused_by_validate_is_refused_here() {
        // embed_dim 7 over 2 heads: NgramConfig::validate refuses it, so must the state.
        let mut s = qwen4_shape();
        if let Some(c) = s.ngram_config.as_mut() {
            c.embed_dim = 7;
        }
        assert!(matches!(
            Qwen4RequestState::new(s),
            Err(StateError::Ngram(NgramError::Config { .. }))
        ));
    }

    #[test]
    fn max_ctx_boundary_is_accepted() -> Result<(), StateError> {
        let mut s = qwen4_shape();
        s.max_ctx = MVP1_STATE_MAX_CTX;
        assert_eq!(
            Qwen4RequestState::new(s)?.shape().max_ctx,
            MVP1_STATE_MAX_CTX
        );
        Ok(())
    }

    #[test]
    fn restore_and_diff_refuse_incompatible_shapes() -> Result<(), StateError> {
        let mut a = Qwen4RequestState::new(qwen4_shape())?;
        let b = Qwen4RequestState::new(qwen35_shape())?;
        assert!(matches!(a.restore(&b), Err(StateError::InvalidConfig(_))));
        assert!(matches!(
            a.max_abs_diff(&b),
            Err(StateError::InvalidConfig(_))
        ));
        let mut s = qwen4_shape();
        s.layer_kinds = vec![Gdn, Gdn, Gdn, Gdn];
        let c = Qwen4RequestState::new(s)?;
        assert_eq!(
            a.max_abs_diff(&c),
            Err(StateError::LayerKindMismatch {
                layer: 3,
                expected: "Qsa"
            })
        );
        Ok(())
    }

    #[test]
    fn hc_residual_difference_is_reported() -> Result<(), StateError> {
        let mut a = Qwen4RequestState::new(qwen4_shape())?;
        let b = Qwen4RequestState::new(qwen4_shape())?;
        a.hc_residual_mut()[0] = 0.25;
        assert_eq!(a.max_abs_diff(&b)?, 0.25);
        assert!(!a.is_cold_clean());
        Ok(())
    }
}
