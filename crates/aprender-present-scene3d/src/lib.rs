//! Zero-dependency `no_std` + `alloc` 3D scene core for Presentar (`contracts/present-scene3d-v1.yaml`).
//!
//! Provides:
//! - [`Camera3D`]: inductive finite-state perspective orbit/pan/zoom camera
//! - [`raycast_node`] and [`node_sphere_radius`]: exact deterministic 3D ray-sphere hit-testing
//! - [`encode_pmatgr3d`] and [`decode_pmatgr3d`]: single bounds-checked `PMATGR3D` v1 wire codec
//! - [`RenderTier`] and [`next_tier`]: total monotone `WebGpu -> WebGl2 -> Canvas2d -> StaticSvg` FSM
//! - [`WGSL_SPHERE_SHADER`], [`WGSL_EDGE_SHADER`], and WebGL2 GLSL ES 3.00 shaders
//! - [`LogRing`]: fixed-capacity 1,024-entry instrumentation ring buffer with zero-dep JSON export

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

extern crate alloc;

pub mod camera;
pub mod codec;
pub mod hud;
pub mod log_ring;
pub mod raycast;
pub mod shaders;
pub mod tier;

pub use camera::Camera3D;
pub use codec::{
    compute_deterministic_3d_layout, decode_pmatgr3d, encode_pmatgr3d, pack_churn_complexity,
    pack_node_meta, CodecError, EdgeGpu, Graph3dBin, NodeGpu, GRAPH_BIN_HEADER_LEN,
    GRAPH_BIN_MAGIC, GRAPH_BIN_VERSION,
};
pub use hud::{project_hud_labels, HudLabel};
pub use log_ring::{LogEvent, LogRing, LOG_RING_CAPACITY};
pub use raycast::{node_sphere_radius, raycast_node, Node3d};
pub use shaders::{
    GLSL_EDGE_FS, GLSL_EDGE_VS, GLSL_NODE_FS, GLSL_NODE_VS, WGSL_EDGE_SHADER, WGSL_SPHERE_SHADER,
};
pub use tier::{next_tier, RenderTier, TierFailure};

#[cfg(feature = "std")]
pub(crate) mod math {
    #[inline]
    pub fn sqrt_f32(x: f32) -> f32 {
        x.sqrt()
    }
    #[inline]
    pub fn sin_f32(x: f32) -> f32 {
        x.sin()
    }
    #[inline]
    pub fn cos_f32(x: f32) -> f32 {
        x.cos()
    }
    #[inline]
    pub fn tan_f32(x: f32) -> f32 {
        x.tan()
    }
}

#[cfg(not(feature = "std"))]
pub(crate) mod math {
    use core::f32::consts::{FRAC_PI_2, PI, TAU};

    #[inline]
    pub fn sqrt_f32(x: f32) -> f32 {
        if x <= 0.0 || !x.is_finite() {
            return if x == 0.0 { 0.0 } else { f32::NAN };
        }
        // Fast IEEE-754 initial guess + 4 Newton-Raphson iterations
        let mut g = f32::from_bits((x.to_bits() >> 1) + (0x3f80_0000 >> 1));
        for _ in 0..4 {
            g = 0.5 * (g + x / g);
        }
        g
    }

    #[inline]
    fn wrap_pi(x: f32) -> f32 {
        if !x.is_finite() {
            return f32::NAN;
        }
        let mut r = x % TAU;
        if r > PI {
            r -= TAU;
        } else if r < -PI {
            r += TAU;
        }
        r
    }

    #[inline]
    pub fn sin_f32(x: f32) -> f32 {
        let mut r = wrap_pi(x);
        if r > FRAC_PI_2 {
            r = PI - r;
        } else if r < -FRAC_PI_2 {
            r = -PI - r;
        }
        let r2 = r * r;
        r * (1.0 - r2 * (1.0 / 6.0 - r2 * (1.0 / 120.0 - r2 * (1.0 / 5040.0))))
    }

    #[inline]
    pub fn cos_f32(x: f32) -> f32 {
        sin_f32(x + FRAC_PI_2)
    }

    #[inline]
    pub fn tan_f32(x: f32) -> f32 {
        sin_f32(x) / cos_f32(x)
    }
}
