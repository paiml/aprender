//! Classic Maya 2D/3D WASM Studio for `aprender-simulate-yaml`.
//!
//! Architecture:
//! - **Pure-Rust Maya core** (`maya_camera`, `gizmo`, `url_codec`, `adapter`):
//!   compiles and tests natively on Linux with zero `web-sys` dependency and
//!   deterministic `libm` math.
//! - **Feature-gated WASM renderers**:
//!   - `render-2d` (`canvas2d`): ultra-lean Canvas2D viewport (`<= 45 KB` gz).
//!   - `render-3d` (`webgl2`): zero-dep lit WebGL2 viewport (`<= 65 KB` gz).
//! - **Zero-hand-written-JS DOM binder** (`dom_studio`): wires `data-sim-*`
//!   playback, Channel Box, Q/W/E/R gizmos, mobile pill, and `#p=&cam=` URLs.

#![deny(unsafe_code)]
#![deny(clippy::imprecise_flops)]

pub mod adapter;
pub mod gizmo;
pub mod maya_camera;
pub mod url_codec;

#[cfg(all(target_arch = "wasm32", feature = "render-2d"))]
pub mod canvas2d;
#[cfg(target_arch = "wasm32")]
pub mod dom_studio;
#[cfg(all(target_arch = "wasm32", feature = "render-3d"))]
pub mod webgl2;

#[cfg(not(target_arch = "wasm32"))]
pub use adapter::StubStudioEngine;
pub use adapter::{
    ContractStatus, ParameterMeta, PrimitiveKind, SceneEntity, SceneSnapshot, SimYamlStudioEngine,
    StudioEngine,
};
pub use gizmo::{
    drag_2d, drag_3d, hit_test_2d, hit_test_3d, ray_axis_closest_t, ray_plane_intersect,
    EditTarget, GizmoAxis, GizmoMode, InteractionMode, Transform3D, UndoEntry, UndoStack,
    UNDO_CAPACITY,
};
pub use maya_camera::{Camera2D, Camera3D, OrthoView, Ray3D};
pub use url_codec::{decode_hash, encode_hash, CameraState, UrlCodecError, UrlPatch};
