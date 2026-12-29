//! KKT Convex-Hull Mixed-Precision Surgical Bit Allocator for Stock-GGUF Compilation.

mod config;
mod policy;
mod search;
mod types;

pub use config::{AllocationPlan, AllocatorConfig, SurgicalProfile, TensorDescriptor};
pub use types::{LayerAttentionKind, QuantScheme, TensorRole, DEFAULT_GGUF_HEADER_OVERHEAD_BYTES};
