//! Engine-side phase durations.
//!
//! Always compiled: the CUDA engine records these with `server` off, so the
//! type cannot live in the `server`-gated `api` module. Its wire conversions
//! stay in `api`, which re-exports the type.

/// What an engine measured for one request, on its way to the handler.
///
/// `api::Timings` is the wire shape and needs token COUNTS the handler owns; this
/// is the DURATION half, which only the engine can measure. Kept out of the
/// `cuda` feature gate on purpose: the handler that receives it compiles in
/// every build, so the channel type has to as well.
///
/// Every field is `Option`: an engine that timed prefill but not decode
/// reports exactly that.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhaseTimings {
    /// Wall-clock milliseconds spent in prefill.
    pub prefill_ms: Option<f64>,
    /// Wall-clock milliseconds spent decoding.
    pub decode_ms: Option<f64>,
    /// When prefill started (#4954): the handler's anchor for `load_ms`.
    pub prefill_started: Option<std::time::Instant>,
    /// When prefill had chosen the first token (#4954): the handler's anchor
    /// for `first_token_ms`.
    pub prefill_ended: Option<std::time::Instant>,
    /// Prompt tokens the engine reused instead of prefilling them.
    pub reused: Option<usize>,
}
