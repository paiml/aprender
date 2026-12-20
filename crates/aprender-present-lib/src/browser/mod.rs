//! Browser runtime for Presentar WASM applications.
//!
//! This module provides the bridge between Presentar's widget system
//! and the browser's rendering APIs (Canvas2D, WebGPU).

// WASM-only modules
#[cfg(target_arch = "wasm32")]
pub mod app;
#[cfg(target_arch = "wasm32")]
pub mod audio_source;
#[cfg(target_arch = "wasm32")]
pub mod canvas2d;
#[cfg(target_arch = "wasm32")]
pub mod entry;
#[cfg(target_arch = "wasm32")]
pub mod events;
#[cfg(target_arch = "wasm32")]
pub mod map_lab;
#[cfg(target_arch = "wasm32")]
pub mod scene3d;
#[cfg(target_arch = "wasm32")]
pub mod showcase;
#[cfg(target_arch = "wasm32")]
pub mod video_dom;
#[cfg(target_arch = "wasm32")]
pub mod webgpu_3d;
#[cfg(target_arch = "wasm32")]
pub mod websocket;

// Cross-platform modules (work on native for testing)
pub mod audio_level;
pub mod frame_loop;
pub mod mount;
pub mod notebook;
pub mod router;
pub mod shell_autocomplete;
pub(crate) mod socket_wiring;
pub mod storage;
pub mod video_ops;

#[cfg(target_arch = "wasm32")]
pub use app::App;
pub use audio_level::bytes_to_samples;
#[cfg(target_arch = "wasm32")]
pub use audio_source::AudioLevelSource;
#[cfg(target_arch = "wasm32")]
pub use canvas2d::Canvas2DRenderer;
#[cfg(target_arch = "wasm32")]
pub use entry::{mount, MessageHandler, MountHandle};
pub use frame_loop::{FrameClock, FrameLoop, FrameScheduler};
pub use mount::{schedule, Frame, FrameAction, Mounted};
pub use router::{BrowserRouter, RouteMatch, RouteMatcher};
#[cfg(target_arch = "wasm32")]
pub use scene3d::{
    draw_hud_labels_3d, HudLabel3d, Scene3dBackend, Scene3dRenderEdge, Scene3dRenderNode,
};
pub use shell_autocomplete::ShellAutocomplete;
#[cfg(target_arch = "wasm32")]
pub use shell_autocomplete::ShellAutocompleteDemo;
#[cfg(target_arch = "wasm32")]
pub use showcase::ShowcaseDemo;
pub use storage::{ScopedStorage, Storage, StorageError, StorageType};
#[cfg(target_arch = "wasm32")]
pub use video_dom::VideoLayer;
pub use video_ops::{reconcile, VideoNode, VideoOp};
#[cfg(target_arch = "wasm32")]
pub use websocket::{WebSocketClient, WebSocketError};

// Notebook runtime
pub use notebook::{Cell, CellGraph, CellId, CellOutput, NotebookRuntime};
