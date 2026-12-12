//! Core `AprScene` trait, `SceneKind`, `ContractStatus`, `Keyframe`, and `SceneSnapshot`.

use alloc::vec::Vec;
use core::fmt;

use crate::color::ResolvedTheme;
use crate::packet::{ScenePacketArena, ScenePacketRef};
use crate::tape::EventTape;
use crate::time::{CueAnchor, Easing, Rational, TimeError};

/// Domain classification for an `AprScene` implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SceneKind {
    /// Physics / numerical simulation (`kind-sim`).
    Sim,
    /// Terminal / TUI telemetry showcase (`kind-term`).
    Term,
    /// Geospatial / map visualization (`kind-map`).
    Map,
    /// 2D procedural / vector graphics (`kind-gfx2d`).
    Gfx2d,
    /// 3D PBR scene (`kind-gfx3d`).
    Gfx3d,
    /// Interactive game loop (`kind-game`).
    Game,
}

/// Monotonic simulation tick index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SimTick(pub u64);

/// Deterministic per-tick input snapshot (keyboard/pointer/scroll).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SceneInput {
    /// Normalized or pixel pointer X coordinate.
    pub pointer_x: f32,
    /// Normalized or pixel pointer Y coordinate.
    pub pointer_y: f32,
    /// Whether primary pointer button is pressed.
    pub pointer_down: bool,
    /// Bitmask of pressed control keys.
    pub key_mask: u64,
    /// Scroll wheel delta for this tick.
    pub scroll_delta: f32,
}

/// Outcome returned by `AprScene::step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// Simulation continues normally.
    Continue,
    /// Simulation reached its terminal condition cleanly.
    Completed,
    /// Simulation halted early with a deterministic reason code.
    Halted {
        /// Domain-specific halt code.
        reason_code: u16,
    },
}

/// Copy-only contract invariant status (a `Copy` value; producing it needs no allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContractStatus {
    /// All scene invariants hold.
    Ok,
    /// Invariant `rule_id` was falsified with quantitative `residual`.
    Falsified {
        /// Stable contract rule identifier.
        rule_id: u16,
        /// Magnitude of invariant violation.
        residual: f64,
    },
}

impl ContractStatus {
    /// Returns `true` if the scene satisfies all contracts.
    pub const fn is_ok(self) -> bool {
        matches!(self, Self::Ok)
    }

    /// Returns `true` if any contract rule is falsified.
    pub const fn is_falsified(self) -> bool {
        !self.is_ok()
    }
}

/// Errors returned by `AprScene` control, keyframe, and checkpoint operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneError {
    /// Live parameter ID does not exist in this scene.
    UnknownParam(u16),
    /// Supplied numeric value was `NaN` or infinite.
    NonFiniteValue,
    /// Supplied value fell outside valid domain bounds.
    OutOfRange,
    /// Keyframe target or timing was invalid.
    InvalidKeyframe,
    /// Checkpoint payload failed integrity or decoding checks.
    SnapshotCorrupt,
    /// Checkpoint schema version does not match the scene.
    SnapshotVersionMismatch,
    /// Operation exceeded a hard scene budget cap.
    BudgetExceeded,
    /// Contract repair did not restore `ContractStatus::Ok` (rule id of the failing invariant).
    ContractUnrepairable(u16),
    /// Exact frame-clock arithmetic failed (for example a frame index that overflows `u64`).
    Time(TimeError),
}

impl From<TimeError> for SceneError {
    fn from(e: TimeError) -> Self {
        Self::Time(e)
    }
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Time(e) => write!(f, "timeline error: {e:?}"),
            Self::UnknownParam(id) => write!(f, "unknown param id {id}"),
            Self::NonFiniteValue => f.write_str("non-finite value"),
            Self::OutOfRange => f.write_str("value out of range"),
            Self::InvalidKeyframe => f.write_str("invalid keyframe"),
            Self::SnapshotCorrupt => f.write_str("snapshot corrupt"),
            Self::SnapshotVersionMismatch => f.write_str("snapshot version mismatch"),
            Self::BudgetExceeded => f.write_str("scene budget exceeded"),
            Self::ContractUnrepairable(rule) => write!(f, "contract rule {rule} unrepairable"),
        }
    }
}

/// Deterministic checkpoint snapshot for Two-Phase Render Farm boundary resumption.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneSnapshot {
    /// Snapshot binary schema version.
    pub version: u32,
    /// Simulation tick at which the snapshot was captured.
    pub tick: u64,
    /// Initial deterministic seed.
    pub seed: u64,
    /// Canonical 32-byte state hash at capture time.
    pub state_hash: [u8; 32],
    /// Opaque canonical scene state bytes (including full PRNG state).
    pub payload: Vec<u8>,
}

/// Target controlled by a `Keyframe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyframeTarget {
    /// Live scene parameter identified by `param_id`.
    Param(u16),
    /// Camera yaw angle (radians).
    CameraYaw,
    /// Camera pitch angle (radians).
    CameraPitch,
    /// Camera zoom multiplier (`> 0.0`; checked by [`Keyframe::validate`]).
    CameraZoom,
    /// Stage A HDR exposure EV.
    Exposure,
}

/// Deterministic timeline keyframe with rational `CueAnchor` and `Easing`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keyframe {
    /// Rational timeline anchor.
    pub anchor: CueAnchor,
    /// Parameter or camera property targeted by this keyframe.
    pub target: KeyframeTarget,
    /// Target value; [`Keyframe::validate`] requires it finite (and `> 0.0` for zoom).
    pub value: f64,
    /// Interpolation curve leading into this keyframe.
    pub easing: Easing,
}

impl Keyframe {
    /// Check the target-independent keyframe rules.
    ///
    /// # Errors
    ///
    /// - [`SceneError::NonFiniteValue`] if `value` is `NaN` or infinite;
    /// - [`SceneError::OutOfRange`] if a [`KeyframeTarget::CameraZoom`] value is not `> 0.0`;
    /// - [`SceneError::InvalidKeyframe`] if a [`CueAnchor::Rational`] anchor has `den == 0` or a
    ///   cubic Bezier control point is non-finite.
    pub fn validate(&self) -> Result<(), SceneError> {
        if !self.value.is_finite() {
            return Err(SceneError::NonFiniteValue);
        }
        if matches!(self.target, KeyframeTarget::CameraZoom) && self.value <= 0.0 {
            return Err(SceneError::OutOfRange);
        }
        if let CueAnchor::Rational { den: 0, .. } = self.anchor {
            return Err(SceneError::InvalidKeyframe);
        }
        if let Easing::CubicBezier { x1, y1, x2, y2 } = self.easing {
            if ![x1, y1, x2, y2].iter().all(|v| v.is_finite()) {
                return Err(SceneError::InvalidKeyframe);
            }
        }
        Ok(())
    }
}

/// Unified deterministic scene interface decoupled from all rendering backends.
pub trait AprScene {
    /// Return the static domain kind of this scene.
    fn kind(&self) -> SceneKind;

    /// Reset all simulation and PRNG state deterministically from `seed`.
    fn reset(&mut self, seed: u64);

    /// Update a live parameter without resetting simulation continuity.
    fn set_param_live(&mut self, param_id: u16, value: f64) -> Result<(), SceneError>;

    /// Apply a timeline keyframe update. Implementations must reject a keyframe that fails
    /// [`Keyframe::validate`].
    fn apply_keyframe(&mut self, kf: &Keyframe) -> Result<(), SceneError>;

    /// Advance the simulation to frame `frame_index` of the exact rate `fps`, seeded by `seed`,
    /// applying the `tape` events recorded on that frame (an empty tape means no inputs).
    ///
    /// The clock is integer rational: frame `n` starts at `n * den / num` seconds, with no float
    /// anywhere. The same inputs must give the same state, so the same `state_hash`.
    ///
    /// # Errors
    ///
    /// [`SceneError::Time`] if the frame's start time does not fit the integer clock, or any
    /// error a tape event raises through the scene's own rules.
    fn step(
        &mut self,
        frame_index: u64,
        fps: Rational,
        seed: u64,
        tape: &EventTape,
    ) -> Result<StepOutcome, SceneError>;

    /// Evaluate scene invariant contracts. Implementations should not allocate here.
    fn contract_status(&self) -> ContractStatus;

    /// Attempt deterministic self-repair.
    ///
    /// Implementor requirements (this crate cannot enforce them): at most 8 repair passes, and
    /// on `Ok(())` a following `contract_status()` returns `ContractStatus::Ok`. On failure,
    /// return the id of the rule that is still falsified.
    fn repair(&mut self) -> Result<(), u16>;

    /// Capture a complete deterministic checkpoint (including PRNG state).
    fn checkpoint(&self) -> Result<SceneSnapshot, SceneError>;

    /// Restore simulation state bit-identically from a prior checkpoint.
    fn restore(&mut self, snap: &SceneSnapshot) -> Result<(), SceneError>;

    /// Compute a deterministic 32-byte canonical state digest.
    fn state_hash(&self) -> [u8; 32];

    /// Extract an immutable `ScenePacketRef` into the caller-provided reusable arena.
    fn extract_scene<'a>(
        &self,
        theme: &ResolvedTheme,
        arena: &'a mut ScenePacketArena,
    ) -> ScenePacketRef<'a>;
}
