//! MHW-METAL-01: Pure-CPU Apple Metal execution planner + 16 KiB page-aligned mmap
//! `MTLBuffer` layout + Option I concrete wrapper (`OwnedQuantizedModelMetal`).
//!
//! Zero build-time macOS SDK lock-in: the planner and wrapper compile unconditionally
//! on Linux/Windows/macOS; macOS-only `objc2-metal` FFI binds to the same layout.

use crate::error::{RealizarError, Result};
use crate::gguf::OwnedQuantizedModel;

/// Apple Silicon hardware page size required for zero-copy `newBufferWithBytesNoCopy`
/// (`StorageModeShared` unified memory).
pub const APPLE_SILICON_PAGE_BYTES: usize = 16 * 1024;

/// A single tensor slice inside the unified page-aligned GGUF `MTLBuffer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalTensorSlice {
    /// Tensor name in the GGUF file.
    pub name: String,
    /// Byte offset from the page-aligned `MTLBuffer` base.
    pub byte_offset: usize,
    /// Byte length of the tensor payload.
    pub byte_len: usize,
}

/// Pure-CPU plan for wrapping an entire GGUF mmap as one zero-copy `StorageModeShared`
/// `MTLBuffer` with per-tensor byte offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalMmapPlan {
    /// Original mmap byte length.
    pub file_bytes: usize,
    /// Length rounded up to a multiple of [`APPLE_SILICON_PAGE_BYTES`] (16 KiB).
    pub aligned_buffer_bytes: usize,
    /// Recommended working-set budget on the Apple Silicon GPU.
    pub recommended_max_working_set_bytes: usize,
    /// Per-tensor slices validated to fit within `file_bytes`.
    pub slices: Vec<MetalTensorSlice>,
}

impl MetalMmapPlan {
    /// Round `len` up to the nearest 16 KiB Apple Silicon page boundary (checked against overflow).
    #[must_use]
    pub const fn align_up_16k(len: usize) -> Option<usize> {
        let mask = APPLE_SILICON_PAGE_BYTES - 1;
        match len.checked_add(mask) {
            Some(v) => Some(v & !mask),
            None => None,
        }
    }

    /// Build and validate a zero-copy unified-memory Metal mmap plan.
    ///
    /// Fails closed if:
    /// - `base_addr` is not 16 KiB page-aligned,
    /// - `file_bytes == 0` or `aligned_buffer_bytes > recommended_max_working_set_bytes`,
    /// - any tensor slice overflows `file_bytes`.
    pub fn build(
        base_addr: usize,
        file_bytes: usize,
        recommended_max_working_set_bytes: usize,
        slices: Vec<MetalTensorSlice>,
    ) -> Result<Self> {
        if file_bytes == 0 {
            return Err(RealizarError::InvalidConfiguration(
                "metal mmap plan: file_bytes must be > 0".into(),
            ));
        }
        if base_addr % APPLE_SILICON_PAGE_BYTES != 0 {
            return Err(RealizarError::InvalidConfiguration(format!(
                "metal mmap plan: base_addr 0x{base_addr:x} is not 16 KiB page-aligned"
            )));
        }
        let aligned_buffer_bytes = Self::align_up_16k(file_bytes).ok_or_else(|| {
            RealizarError::InvalidConfiguration(
                "metal mmap plan: file_bytes overflow during 16 KiB alignment".into(),
            )
        })?;
        if aligned_buffer_bytes > recommended_max_working_set_bytes {
            return Err(RealizarError::InvalidConfiguration(format!(
                "metal mmap plan: model ({aligned_buffer_bytes} B) exceeds Metal recommendedMaxWorkingSetSize ({recommended_max_working_set_bytes} B); fail-closed"
            )));
        }
        for s in &slices {
            let end = s.byte_offset.checked_add(s.byte_len).ok_or_else(|| {
                RealizarError::InvalidConfiguration(format!(
                    "metal mmap plan: tensor '{}' offset overflow",
                    s.name
                ))
            })?;
            if end > file_bytes {
                return Err(RealizarError::InvalidConfiguration(format!(
                    "metal mmap plan: tensor '{}' [{}..{}] exceeds file_bytes ({file_bytes})",
                    s.name, s.byte_offset, end
                )));
            }
        }
        Ok(Self {
            file_bytes,
            aligned_buffer_bytes,
            recommended_max_working_set_bytes,
            slices,
        })
    }

    /// Number of 16 KiB pages spanned by the unified `MTLBuffer`.
    #[must_use]
    pub const fn page_count(&self) -> usize {
        self.aligned_buffer_bytes / APPLE_SILICON_PAGE_BYTES
    }
}

/// Option I concrete wrapper for native Apple Metal inference (`MHW-METAL-01`).
///
/// Mirrors `OwnedQuantizedModelCuda` and `OwnedQuantizedModelWgpu` without a
/// monolithic backend trait. MSL kernels land in `MHW-METAL-02a..02d`.
pub struct OwnedQuantizedModelMetal {
    pub(crate) model: OwnedQuantizedModel,
    pub(crate) mmap_plan: Option<MetalMmapPlan>,
}

impl OwnedQuantizedModelMetal {
    /// Construct a Metal wrapper around an `OwnedQuantizedModel`.
    /// Fails closed on non-macOS hosts unless constructed for offline planning.
    pub fn new(model: OwnedQuantizedModel) -> Result<Self> {
        if !cfg!(target_os = "macos") {
            return Err(RealizarError::UnsupportedOperation {
                operation: "OwnedQuantizedModelMetal::new".into(),
                reason: "native Metal backend requires macOS Apple Silicon (fail-closed)".into(),
            });
        }
        Ok(Self {
            model,
            mmap_plan: None,
        })
    }

    /// Construct with a pre-validated [`MetalMmapPlan`] (usable on all hosts for planning).
    #[must_use]
    pub fn from_plan(model: OwnedQuantizedModel, plan: MetalMmapPlan) -> Self {
        Self {
            model,
            mmap_plan: Some(plan),
        }
    }

    /// Access the underlying `OwnedQuantizedModel`.
    #[must_use]
    pub const fn model(&self) -> &OwnedQuantizedModel {
        &self.model
    }

    /// Access the validated zero-copy Metal mmap plan, if attached.
    #[must_use]
    pub const fn mmap_plan(&self) -> Option<&MetalMmapPlan> {
        self.mmap_plan.as_ref()
    }
}

#[cfg(test)]
#[path = "metal_backend_tests.rs"]
mod metal_backend_tests;
