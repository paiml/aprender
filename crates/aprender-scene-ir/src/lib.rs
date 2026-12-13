//! Sovereign Scene Intermediate Representation (`APR-STUDIO-UNIFIED-001`).
//!
//! `aprender-scene-ir` is a `#![no_std]` + `alloc` leaf crate with `libm` as its only runtime
//! dependency. It separates deterministic simulation (`AprScene`) from rendering through an
//! immutable `ScenePacketRef` IR built in a reusable `ScenePacketArena`, and ships the color,
//! timing, budget and QA primitives the renderers share. No renderer lives in this crate;
//! `SimdSwRaster` is a scalar reference used for QA.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod color;
pub mod hash;
pub mod packet;
pub mod raster;
pub mod safety;
pub mod scene;
pub mod tape;
pub mod time;
pub mod version;

#[cfg(test)]
mod tests;

pub use color::{
    bake_oklab_lut, ign_dither_f32, linear_srgb_to_oklab, linear_to_srgb_u8, oklab_to_linear_srgb,
    oklch_to_linear_srgb_gamut_mapped, pbr_neutral_tonemap, quantize_srgb_dithered_u8, sample_lut,
    srgb_u8_to_linear, BroadcastSafeZones, LutId, ResolvedTheme, SovereignPalette,
    CIVIDIS_ANCHORS_OKLAB, CIVIDIS_ANCHORS_SRGB, CIVIDIS_LUT, OKABE_ITO_ANCHORS_OKLAB,
    OKABE_ITO_ANCHORS_SRGB, OKABE_ITO_LUT, RDBU_ANCHORS_OKLAB, RDBU_ANCHORS_SRGB, RDBU_LUT,
    VIRIDIS_ANCHORS_OKLAB, VIRIDIS_ANCHORS_SRGB, VIRIDIS_LUT,
};
pub use hash::state_hash;
pub use packet::{
    camera_relative_point, camera_relative_transform, AssetDigestEntry, AssetKind, CameraRig,
    HudItem, Instance2d, Instance3d, Light, LightKind, LightingRigId, PacketError, PacketHeader,
    PacketItem, PathBatch, PathOp, Rect2d, RgbaLinear, ScenePacketArena, ScenePacketRef, Shape2d,
    TextRun, MAX_CAMERA_RELATIVE_COORD,
};
pub use raster::{over_linear, roi_ssim, worst_tile_ssim_64, FrameTarget, SimdSwRaster};
pub use safety::{
    AssetPathError, BudgetError, SafeAssetPath, SceneBudget, MAX_BODIES, MAX_COLLISIONS,
    MAX_DURATION_SEC, MAX_EVENTS, MAX_FPS, MAX_FRAMEBUFFER_BYTES, MAX_PARAMS,
    MAX_RESOLUTION_HEIGHT, MAX_RESOLUTION_WIDTH, MAX_YAML_BYTES, MIN_FPS,
};
pub use scene::{
    AprScene, ContractStatus, Keyframe, KeyframeTarget, SceneError, SceneInput, SceneKind,
    SceneSnapshot, SimTick, StepOutcome,
};
pub use tape::{EventTape, TapeEvent};
pub use time::{
    av_sync_drift_us, rational_to_pts_90k, rational_to_sample_48k, shutter_180_substep_ns,
    CueAnchor, Easing, Rational, TimeError, AUDIO_SAMPLE_RATE_HZ, NS_PER_SEC, PTS_TIMEBASE_HZ,
};
pub use version::{scene_ir_version, SceneIrVersion, SCENE_IR_SCHEMA_SPEC, SCENE_IR_SEMVER};
