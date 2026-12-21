//! Browser runtime for Presentar WASM applications.
//!
//! This module provides the bridge between Presentar's widget system
//! and the browser's rendering APIs (WebGPU, WebGL2, Canvas2D).

// WASM-only modules
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod app;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod audio_source;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod canvas2d;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod entry;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod events;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod map_lab;
#[cfg(target_arch = "wasm32")]
pub mod scene3d;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod showcase;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod video_dom;
#[cfg(target_arch = "wasm32")]
pub mod webgpu_3d;
#[cfg(feature = "full")]
#[cfg(target_arch = "wasm32")]
pub mod websocket;

// Cross-platform modules (work on native for testing)
#[cfg(feature = "full")]
pub mod audio_level;
#[cfg(feature = "full")]
pub mod frame_loop;
#[cfg(feature = "full")]
pub mod mount;
#[cfg(feature = "full")]
pub mod notebook;
#[cfg(feature = "full")]
pub mod router;
#[cfg(feature = "full")]
pub mod shell_autocomplete;
#[cfg(feature = "full")]
pub(crate) mod socket_wiring;
#[cfg(feature = "full")]
pub mod storage;
#[cfg(feature = "full")]
pub mod video_ops;

#[cfg(feature = "full")]
pub use audio_level::bytes_to_samples;
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub use canvas2d::Canvas2DRenderer;
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub use entry::{mount, MessageHandler, MountHandle};
#[cfg(feature = "full")]
pub use frame_loop::{FrameClock, FrameLoop, FrameScheduler};
#[cfg(feature = "full")]
pub use mount::{schedule, Frame, FrameAction, Mounted};
#[cfg(feature = "full")]
pub use router::{BrowserRouter, RouteMatch, RouteMatcher};
#[cfg(target_arch = "wasm32")]
pub use scene3d::{
    draw_hud_labels_3d, HudLabel3d, Scene3dBackend, Scene3dRenderEdge, Scene3dRenderNode,
};
#[cfg(feature = "full")]
pub use shell_autocomplete::ShellAutocomplete;
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub use shell_autocomplete::ShellAutocompleteDemo;
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub use showcase::ShowcaseDemo;
#[cfg(feature = "full")]
pub use storage::{ScopedStorage, Storage, StorageError, StorageType};
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub use video_dom::VideoLayer;
#[cfg(feature = "full")]
pub use video_ops::{reconcile, VideoNode, VideoOp};
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub use websocket::{WebSocketClient, WebSocketError};
#[cfg(all(target_arch = "wasm32", feature = "full"))]
pub use {app::App, audio_source::AudioLevelSource};

// Notebook runtime
#[cfg(feature = "full")]
pub use notebook::{Cell, CellGraph, CellId, CellOutput, NotebookRuntime};
