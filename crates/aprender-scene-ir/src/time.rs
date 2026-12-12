//! Rational A/V timeline math, `CueAnchor`, `Easing`, and 180-degree shutter sub-stepping.

/// MPEG-TS / MP4 presentation timestamp clock (90 kHz).
pub const PTS_TIMEBASE_HZ: u64 = 90_000;
/// Broadcast audio sample clock (48 kHz).
pub const AUDIO_SAMPLE_RATE_HZ: u64 = 48_000;
/// Nanoseconds per second.
pub const NS_PER_SEC: u64 = 1_000_000_000;

/// Errors returned by rational timeline conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeError {
    /// Denominator was zero.
    ZeroDenominator,
    /// Frame rate numerator or denominator was zero.
    ZeroFps,
    /// Requested SRT cue timestamp was not supplied.
    MissingSrtCueTime,
    /// Resulting timestamp would be negative.
    NegativeTimestamp,
    /// Integer arithmetic overflowed `u64`.
    Overflow,
    /// Sub-step count was zero.
    InvalidSubsteps,
}

/// Rational timeline anchor decoupled from floating-point drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CueAnchor {
    /// Exact frame index in the scene timeline.
    Frame(u64),
    /// Exact rational timestamp in seconds (`num / den`).
    Rational {
        /// Numerator in seconds.
        num: u64,
        /// Denominator (must be `> 0`).
        den: u64,
    },
    /// Subtitle cue anchor (`id`) plus signed millisecond offset.
    SrtCue {
        /// 1-based SRT cue identifier.
        id: u32,
        /// Signed offset in milliseconds from cue start.
        offset_ms: i64,
    },
}

impl CueAnchor {
    /// Resolve this anchor to a rational timestamp `(num, den)` in seconds.
    pub fn to_rational_sec(
        self,
        fps_num: u64,
        fps_den: u64,
        srt_cue_ms: Option<u64>,
    ) -> Result<(u64, u64), TimeError> {
        match self {
            Self::Frame(frame) => {
                if fps_num == 0 || fps_den == 0 {
                    return Err(TimeError::ZeroFps);
                }
                let num = frame.checked_mul(fps_den).ok_or(TimeError::Overflow)?;
                Ok((num, fps_num))
            }
            Self::Rational { num, den } => {
                if den == 0 {
                    return Err(TimeError::ZeroDenominator);
                }
                Ok((num, den))
            }
            Self::SrtCue { offset_ms, .. } => {
                let base_ms = srt_cue_ms.ok_or(TimeError::MissingSrtCueTime)?;
                let shifted = i128::from(base_ms) + i128::from(offset_ms);
                if shifted < 0 {
                    return Err(TimeError::NegativeTimestamp);
                }
                let ms = u64::try_from(shifted).map_err(|_| TimeError::Overflow)?;
                Ok((ms, 1000))
            }
        }
    }

    /// Convert this anchor to an exact 90 kHz PTS tick (half-up rounded).
    pub fn pts_90k(
        self,
        fps_num: u64,
        fps_den: u64,
        srt_cue_ms: Option<u64>,
    ) -> Result<u64, TimeError> {
        let (num, den) = self.to_rational_sec(fps_num, fps_den, srt_cue_ms)?;
        rational_to_pts_90k(num, den)
    }

    /// Convert this anchor to an exact 48 kHz audio sample index (half-up rounded).
    pub fn audio_sample_48k(
        self,
        fps_num: u64,
        fps_den: u64,
        srt_cue_ms: Option<u64>,
    ) -> Result<u64, TimeError> {
        let (num, den) = self.to_rational_sec(fps_num, fps_den, srt_cue_ms)?;
        rational_to_sample_48k(num, den)
    }
}

/// Exact frame rate `num / den` in frames per second: the scene clock (`AprScene::step`).
///
/// Both fields are private and non-zero, so a zero rate is refused once, at construction, and
/// cannot reach a simulation step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rational {
    num: u64,
    den: u64,
}

impl Rational {
    /// Build a frame rate `num / den`.
    ///
    /// # Errors
    ///
    /// [`TimeError::ZeroFps`] if `num` or `den` is zero.
    pub const fn new(num: u64, den: u64) -> Result<Self, TimeError> {
        if num == 0 || den == 0 {
            return Err(TimeError::ZeroFps);
        }
        Ok(Self { num, den })
    }

    /// Frames-per-second numerator.
    pub const fn num(self) -> u64 {
        self.num
    }

    /// Frames-per-second denominator.
    pub const fn den(self) -> u64 {
        self.den
    }

    /// Exact `(num, den)` seconds at which frame `frame_index` starts (`frame * den / num`).
    ///
    /// # Errors
    ///
    /// [`TimeError::Overflow`] if `frame_index * den` does not fit `u64`.
    pub fn frame_start_sec(self, frame_index: u64) -> Result<(u64, u64), TimeError> {
        CueAnchor::Frame(frame_index).to_rational_sec(self.num, self.den, None)
    }
}

/// Convert a rational timestamp `(num / den)` seconds to 90 kHz PTS ticks.
pub fn rational_to_pts_90k(num: u64, den: u64) -> Result<u64, TimeError> {
    scale_rational_round(num, den, PTS_TIMEBASE_HZ)
}

/// Convert a rational timestamp `(num / den)` seconds to 48 kHz audio sample index.
pub fn rational_to_sample_48k(num: u64, den: u64) -> Result<u64, TimeError> {
    scale_rational_round(num, den, AUDIO_SAMPLE_RATE_HZ)
}

fn scale_rational_round(num: u64, den: u64, rate_hz: u64) -> Result<u64, TimeError> {
    if den == 0 {
        return Err(TimeError::ZeroDenominator);
    }
    let den128 = u128::from(den);
    let scaled = u128::from(num)
        .checked_mul(u128::from(rate_hz))
        .ok_or(TimeError::Overflow)?;
    let rounded = scaled.checked_add(den128 / 2).ok_or(TimeError::Overflow)? / den128;
    u64::try_from(rounded).map_err(|_| TimeError::Overflow)
}

/// Signed A/V sync drift in microseconds (`video_us - audio_us`), each side rounded half-up
/// to whole microseconds.
///
/// # Errors
///
/// [`TimeError::Overflow`] if the drift does not fit `i64` (possible only when the two clocks
/// are more than about 292,000 years apart).
pub fn av_sync_drift_us(pts_90k: u64, sample_48k: u64) -> Result<i64, TimeError> {
    // u64::MAX * 1e6 < 2^84, so neither product overflows i128.
    let video_us = (i128::from(pts_90k) * 1_000_000 + 45_000) / i128::from(PTS_TIMEBASE_HZ);
    let audio_us = (i128::from(sample_48k) * 1_000_000 + 24_000) / i128::from(AUDIO_SAMPLE_RATE_HZ);
    i64::try_from(video_us - audio_us).map_err(|_| TimeError::Overflow)
}

/// Compute nanosecond sub-step duration for a 180-degree motion-blur shutter window.
///
/// A 180-degree shutter integrates over exactly half of the frame interval (`frame_ns / 2`),
/// subdivided evenly across `substeps` temporal samples.
pub fn shutter_180_substep_ns(fps_num: u64, fps_den: u64, substeps: u32) -> Result<u64, TimeError> {
    if fps_num == 0 || fps_den == 0 {
        return Err(TimeError::ZeroFps);
    }
    if substeps == 0 {
        return Err(TimeError::InvalidSubsteps);
    }
    let denom = u128::from(fps_num)
        .checked_mul(2)
        .and_then(|v| v.checked_mul(u128::from(substeps)))
        .ok_or(TimeError::Overflow)?;
    let numer = u128::from(fps_den)
        .checked_mul(u128::from(NS_PER_SEC))
        .ok_or(TimeError::Overflow)?;
    let ns = (numer + denom / 2) / denom;
    u64::try_from(ns).map_err(|_| TimeError::Overflow)
}

/// Keyframe interpolation curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Easing {
    /// Constant velocity `f(t) = t`.
    Linear,
    /// Step function (`0.0` for `t < 1.0`, `1.0` for `t >= 1.0`).
    Step,
    /// CSS-compatible cubic Bezier curve with endpoints `(0, 0)` and `(1, 1)`.
    ///
    /// `x1` and `x2` are clamped to `[0.0, 1.0]` when evaluated (as CSS requires), which keeps
    /// the curve's X monotonic. If any control point is non-finite the curve evaluates as
    /// [`Easing::Linear`].
    CubicBezier {
        /// First control point X in `[0.0, 1.0]`.
        x1: f32,
        /// First control point Y.
        y1: f32,
        /// Second control point X in `[0.0, 1.0]`.
        x2: f32,
        /// Second control point Y.
        y2: f32,
    },
}

impl Easing {
    /// Evaluate the easing curve at normalized time `t`, clamped to `[0.0, 1.0]`: `-inf`
    /// evaluates as `0.0` and `+inf` as `1.0`, like every other out-of-range `t`. `NaN`
    /// evaluates as `0.0`.
    pub fn eval(self, t: f32) -> f32 {
        if t.is_nan() || t <= 0.0 {
            return 0.0;
        }
        if t >= 1.0 {
            return 1.0;
        }
        match self {
            Self::Linear => t,
            Self::Step => 0.0,
            Self::CubicBezier { x1, y1, x2, y2 } => {
                if ![x1, y1, x2, y2].iter().all(|v| v.is_finite()) {
                    return t;
                }
                let cx1 = x1.clamp(0.0, 1.0);
                let cx2 = x2.clamp(0.0, 1.0);
                // Solve B_x(u) = t via 16-step binary search (monotonic for x1, x2 in [0, 1]).
                let mut lo = 0.0_f32;
                let mut hi = 1.0_f32;
                for _ in 0..16 {
                    let mid = (lo + hi) * 0.5;
                    if cubic_bezier_1d(cx1, cx2, mid) < t {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let u = (lo + hi) * 0.5;
                cubic_bezier_1d(y1, y2, u)
            }
        }
    }
}

#[inline]
fn cubic_bezier_1d(p1: f32, p2: f32, u: f32) -> f32 {
    let inv = 1.0 - u;
    3.0 * inv * inv * u * p1 + 3.0 * inv * u * u * p2 + u * u * u
}
