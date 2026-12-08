//! Lexical asset-path checks and hard schema budget caps.

use alloc::string::{String, ToString};

/// Maximum scene YAML document size (1 MiB).
pub const MAX_YAML_BYTES: usize = 1024 * 1024;
/// Maximum horizontal render resolution (4K UHD).
pub const MAX_RESOLUTION_WIDTH: u32 = 3840;
/// Maximum vertical render resolution (4K UHD).
pub const MAX_RESOLUTION_HEIGHT: u32 = 2160;
/// Maximum framebuffer allocation in bytes: one 4K linear `f32` RGBA frame (16 bytes/pixel).
pub const MAX_FRAMEBUFFER_BYTES: u64 =
    MAX_RESOLUTION_WIDTH as u64 * MAX_RESOLUTION_HEIGHT as u64 * 16;
/// Minimum allowed frame rate (1 fps).
pub const MIN_FPS: u32 = 1;
/// Maximum allowed frame rate (240 fps).
pub const MAX_FPS: u32 = 240;
/// Maximum allowed scene duration in seconds (1 hour).
pub const MAX_DURATION_SEC: f64 = 3600.0;
/// Maximum physics/simulation bodies per scene.
pub const MAX_BODIES: usize = 256;
/// Maximum active collision pairs per tick.
pub const MAX_COLLISIONS: usize = 1024;
/// Maximum discrete events per tick.
pub const MAX_EVENTS: usize = 64;
/// Maximum live parameters per scene.
pub const MAX_PARAMS: usize = 128;

/// Errors returned when validating an untrusted asset path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetPathError {
    /// Path string is empty.
    Empty,
    /// Path contains a NUL (`\0`) byte.
    NulByte,
    /// Path contains a Windows-style backslash (`\`).
    Backslash,
    /// Path is absolute (leading `/` or drive prefix).
    AbsolutePath,
    /// Path attempts directory traversal (`..`).
    ParentTraversal,
    /// Path contains an empty or `.` segment.
    InvalidSegment,
}

/// A relative asset path whose *string form* cannot name a location outside `scene_root`.
///
/// Forbids absolute paths, `..`, `\`, NUL bytes, empty segments, and `.` segments.
///
/// This is a lexical check only. It does not touch the filesystem, so it cannot see a
/// symlink under `scene_root` that points elsewhere. A loader that opens the path must
/// still resolve it (for example with `canonicalize`) and confirm the result is under
/// the canonical `scene_root` before reading.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SafeAssetPath(String);

impl SafeAssetPath {
    /// Validate and construct a `SafeAssetPath`.
    pub fn parse(raw: &str) -> Result<Self, AssetPathError> {
        check_forbidden_chars(raw)?;
        check_not_absolute(raw)?;
        check_segments(raw)?;
        Ok(Self(raw.to_string()))
    }

    /// Borrow the validated relative path.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn check_forbidden_chars(raw: &str) -> Result<(), AssetPathError> {
    if raw.is_empty() {
        return Err(AssetPathError::Empty);
    }
    if raw.as_bytes().contains(&0) {
        return Err(AssetPathError::NulByte);
    }
    if raw.contains('\\') {
        return Err(AssetPathError::Backslash);
    }
    Ok(())
}

fn check_not_absolute(raw: &str) -> Result<(), AssetPathError> {
    if raw.starts_with('/') {
        return Err(AssetPathError::AbsolutePath);
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(AssetPathError::AbsolutePath);
    }
    Ok(())
}

fn check_segments(raw: &str) -> Result<(), AssetPathError> {
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." {
            return Err(AssetPathError::InvalidSegment);
        }
        if segment == ".." {
            return Err(AssetPathError::ParentTraversal);
        }
    }
    Ok(())
}

/// Errors returned when validating hard scene schema caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    /// YAML payload exceeds `MAX_YAML_BYTES` (1 MiB).
    YamlTooLarge,
    /// Width or height is zero.
    ZeroDimension,
    /// Resolution exceeds `MAX_RESOLUTION_WIDTH x MAX_RESOLUTION_HEIGHT`.
    ResolutionExceeded,
    /// Checked framebuffer size exceeds `MAX_FRAMEBUFFER_BYTES`.
    FramebufferTooLarge,
    /// Broadcast safe zones need a 16:9 frame (`width * 9 == height * 16`).
    NotSixteenByNine,
    /// Frame too small for a whole-pixel title-safe rectangle strictly inside action-safe.
    SafeZoneDegenerate,
    /// Frame rate outside `[MIN_FPS, MAX_FPS]`.
    InvalidFps,
    /// Duration is non-finite, `<= 0.0`, or `> MAX_DURATION_SEC`.
    InvalidDuration,
    /// Camera zoom is non-finite or `<= 0.0`.
    InvalidZoom,
    /// Scene entity cardinality exceeds hard limits.
    CardinalityExceeded,
}

/// Hard schema budget validator using checked `u64` arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneBudget;

impl SceneBudget {
    /// Enforce `bytes <= MAX_YAML_BYTES` (1 MiB).
    pub fn validate_yaml_len(bytes: usize) -> Result<(), BudgetError> {
        if bytes > MAX_YAML_BYTES {
            return Err(BudgetError::YamlTooLarge);
        }
        Ok(())
    }

    /// Enforce resolution bounds and checked `u64` framebuffer byte cap (`<= MAX_FRAMEBUFFER_BYTES`).
    pub fn validate_resolution(
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
    ) -> Result<u64, BudgetError> {
        if width == 0 || height == 0 || bytes_per_pixel == 0 {
            return Err(BudgetError::ZeroDimension);
        }
        if width > MAX_RESOLUTION_WIDTH || height > MAX_RESOLUTION_HEIGHT {
            return Err(BudgetError::ResolutionExceeded);
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(BudgetError::FramebufferTooLarge)?;
        let total_bytes = pixels
            .checked_mul(u64::from(bytes_per_pixel))
            .ok_or(BudgetError::FramebufferTooLarge)?;
        if total_bytes > MAX_FRAMEBUFFER_BYTES {
            return Err(BudgetError::FramebufferTooLarge);
        }
        Ok(total_bytes)
    }

    /// Enforce `1 <= fps <= 240`.
    pub fn validate_fps(fps: u32) -> Result<(), BudgetError> {
        if !(MIN_FPS..=MAX_FPS).contains(&fps) {
            return Err(BudgetError::InvalidFps);
        }
        Ok(())
    }

    /// Enforce finite `0.0 < duration_sec <= 3600.0`.
    pub fn validate_duration_sec(duration_sec: f64) -> Result<(), BudgetError> {
        if !duration_sec.is_finite() || duration_sec <= 0.0 || duration_sec > MAX_DURATION_SEC {
            return Err(BudgetError::InvalidDuration);
        }
        Ok(())
    }

    /// Enforce finite `zoom > 0.0`.
    pub fn validate_zoom(zoom: f64) -> Result<(), BudgetError> {
        if !zoom.is_finite() || zoom <= 0.0 {
            return Err(BudgetError::InvalidZoom);
        }
        Ok(())
    }

    /// Enforce entity cardinality caps (`bodies`, `collisions`, `events`, `params`).
    pub fn validate_cardinality(
        bodies: usize,
        collisions: usize,
        events: usize,
        params: usize,
    ) -> Result<(), BudgetError> {
        if bodies > MAX_BODIES
            || collisions > MAX_COLLISIONS
            || events > MAX_EVENTS
            || params > MAX_PARAMS
        {
            return Err(BudgetError::CardinalityExceeded);
        }
        Ok(())
    }
}
