//! KKT Convex-Hull Mixed-Precision Surgical Bit Allocator for Stock-GGUF Compilation.

mod config;
mod policy;
mod search;
mod solver;
mod types;

#[cfg(test)]
#[path = "allocator_tests.rs"]
mod tests;

pub use config::{AllocationPlan, AllocatorConfig, SurgicalProfile, TensorDescriptor};
pub use solver::allocate_surgical_plan;
pub use types::{LayerAttentionKind, QuantScheme, TensorRole, DEFAULT_GGUF_HEADER_OVERHEAD_BYTES};
