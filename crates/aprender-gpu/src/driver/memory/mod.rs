//! GPU Memory Management
//!
//! Provides safe RAII wrappers for GPU memory allocation and transfer.
//!
//! # Design Philosophy
//!
//! - **RAII**: Memory automatically freed on drop
//! - **Type Safety**: Generic over element type with size tracking
//! - **Async Support**: Both sync and async transfer methods
//!
//! # Citation
//!
//! [4] Oden & Fröning (HiPC 2013) analyzes cudaMalloc latency (1-10ms),
//!     motivating our pool allocator design in memory/pool.rs.

mod buffer;
mod transfer;

#[allow(unused_imports, unreachable_pub)] // Re-exported by driver/mod.rs
pub use buffer::{
    classify_device_memory, device_allocs_total, device_bytes_outstanding, device_memory_exclusive,
    device_to_host_bytes_total, DeviceMemoryClass, DeviceMemoryExclusive, GpuBuffer, GpuBufferView,
};

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod device_alloc_tests;
#[cfg(test)]
mod tests;
