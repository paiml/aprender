//! GPU buffer types and core operations
//!
//! Defines `GpuBuffer<T>` (owning) and `GpuBufferView<T>` (non-owning)
//! with allocation, deallocation, and metadata access.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem;
use std::ptr;

use crate::driver::context::{get_driver, CudaContext};
use crate::driver::sys::{CUcontext, CUdeviceptr, CudaDriver, CUDA_SUCCESS};
use crate::GpuError;

// CUDA driver device attribute IDs (cuda.h, CU_DEVICE_ATTRIBUTE_*).
// Local consts keep the buffer module self-contained without growing the
// public sys API.
const CU_DEVICE_ATTRIBUTE_INTEGRATED: i32 = 18;

/// Memory architecture class of a CUDA device.
///
/// Used by [`GpuBuffer::new`] to decide which allocator to dispatch to.
/// See `contracts/trueno-gpu/cuda-unified-memory-allocator-v1.yaml` for
/// the full contract; this enum is the runtime witness of the
/// `device_class_classification` equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMemoryClass {
    /// Integrated GPU sharing the system memory pool (Grace Blackwell GB10,
    /// Tegra Jetson, future NVL-class). Default allocator must use
    /// `cuMemAllocManaged` to access the full unified pool.
    UnifiedMemory,
    /// Classic discrete GPU with its own VRAM partition (Ada, Hopper,
    /// Ampere, Turing, Volta). Default allocator uses `cuMemAlloc` —
    /// no behavior change from pre-PMAT-701.
    ClassicDevice,
}

/// Query the CUDA driver for the device's memory architecture class.
///
/// Reads `CU_DEVICE_ATTRIBUTE_INTEGRATED` via `cuDeviceGetAttribute`:
/// returns `1` for integrated GPUs (Grace, Tegra), `0` for discrete dGPUs.
/// This is the cleanest single-attribute classification — INTEGRATED
/// implies the device has no separate VRAM partition and therefore the
/// distinction between "device memory" and "system memory" collapses.
///
/// # Errors
///
/// Returns `Err(GpuError::CudaDriver)` if the attribute query fails.
pub fn classify_device_memory(ctx: &CudaContext) -> Result<DeviceMemoryClass, GpuError> {
    let driver = get_driver()?;
    let mut integrated: i32 = 0;
    // SAFETY: device handle from CudaContext is valid; out-pointer is on the
    // stack; integrated attribute is a documented driver attribute.
    let result = unsafe {
        (driver.cuDeviceGetAttribute)(
            &mut integrated,
            CU_DEVICE_ATTRIBUTE_INTEGRATED,
            ctx.device(),
        )
    };
    CudaDriver::check(result)?;
    if integrated == 1 {
        Ok(DeviceMemoryClass::UnifiedMemory)
    } else {
        Ok(DeviceMemoryClass::ClassicDevice)
    }
}

/// Allocator-selection decision after consulting env override and device class.
///
/// `MANAGED_MEMORY` env var values:
///   - `"1"`         -> force `cuMemAllocManaged` (legacy opt-in, still honored)
///   - `"0"`         -> force `cuMemAlloc` (new diagnostics escape hatch)
///   - unset / other -> follow `classify_device_memory(ctx)` (PMAT-701 default)
fn should_use_managed_memory(ctx: &CudaContext) -> bool {
    match std::env::var("MANAGED_MEMORY").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => classify_device_memory(ctx)
            .map(|c| c == DeviceMemoryClass::UnifiedMemory)
            .unwrap_or(false),
    }
}

// ============================================================================
// Per-thread device allocation accounting (GPU-ORD-4)
// ============================================================================

thread_local! {
    /// Device bytes this thread has allocated through `GpuBuffer` and not yet
    /// freed.
    static OUTSTANDING_DEVICE_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Device allocations this thread has made through `GpuBuffer`, ever (#4215).
    static DEVICE_ALLOCS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Bytes this thread has copied device→host through `GpuBuffer`, ever (#4215).
    static DEVICE_TO_HOST_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Device allocations the current thread has made through `GpuBuffer` since it
/// started — a monotonic count, so a caller measures a region by differencing
/// two readings (#4215: a steady-state decode token must allocate nothing).
#[must_use]
pub fn device_allocs_total() -> u64 {
    DEVICE_ALLOCS.with(std::cell::Cell::get)
}

/// Bytes the current thread has copied device→host through `GpuBuffer` since
/// it started, monotonic like [`device_allocs_total`] (#4215: a greedy decode
/// token downloads the 4-byte token id, not the logits).
#[must_use]
pub fn device_to_host_bytes_total() -> u64 {
    DEVICE_TO_HOST_BYTES.with(std::cell::Cell::get)
}

/// Record a device→host copy against the current thread.
pub(super) fn record_device_to_host(bytes: usize) {
    DEVICE_TO_HOST_BYTES.with(|c| c.set(c.get().saturating_add(bytes as u64)));
}

/// Device bytes allocated by the current thread through `GpuBuffer` and not
/// yet freed.
///
/// # Why this exists, and what to use it for (GPU-ORD-4)
///
/// The obvious way to check that a buffer released its memory is to bracket
/// the work with `CudaContext::memory_info()` and compare free memory. That
/// number is a property of the **device**, shared by every thread in this
/// process, every other process on the box, and the display server. Assertions
/// built on it are not measuring the code under test:
/// `test_raii_cleanup_single_buffer` once reported `before=20583415808,
/// during=21017526272` — *more* free memory after allocating 100MB, which no
/// leak can explain and only a neighbour freeing memory can.
///
/// This counter is owned by the thread that did the allocating, so nothing
/// else can move it. That makes it exact rather than approximate: RAII
/// assertions can demand the count return to precisely where it started
/// instead of allowing the 10MB–50MB "driver overhead" tolerances that a
/// device-global reading forces, and which were wide enough to hide a real
/// leak.
///
/// A buffer allocated on one thread and dropped on another is debited from the
/// thread that drops it; for the same-thread allocate-and-drop this is written
/// for, the count is exact.
#[must_use]
pub fn device_bytes_outstanding() -> u64 {
    OUTSTANDING_DEVICE_BYTES.with(std::cell::Cell::get)
}

/// Record a successful device allocation against the current thread.
fn record_device_alloc(bytes: usize) {
    OUTSTANDING_DEVICE_BYTES.with(|c| c.set(c.get().saturating_add(bytes as u64)));
    DEVICE_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
}

/// Record a device free against the current thread.
fn record_device_free(bytes: usize) {
    OUTSTANDING_DEVICE_BYTES.with(|c| c.set(c.get().saturating_sub(bytes as u64)));
}

/// Serialises claims on, and mutations of, process/device-wide allocation
/// state.
static DEVICE_MEMORY_EXCLUSIVE: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    /// Whether this thread holds [`device_memory_exclusive`] right now, so its
    /// own allocations pass the claim instead of waiting on it (#4956).
    static HOLDS_DEVICE_MEMORY_EXCLUSIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Exclusive claim on the device's allocation state. See
/// [`device_memory_exclusive`].
pub struct DeviceMemoryExclusive(std::sync::MutexGuard<'static, ()>);

impl Drop for DeviceMemoryExclusive {
    fn drop(&mut self) {
        // Runs before the guard field unlocks the mutex.
        HOLDS_DEVICE_MEMORY_EXCLUSIVE.with(|h| h.set(false));
    }
}

/// Acquire an exclusive claim on the device's allocation state.
///
/// Per-thread accounting ([`device_bytes_outstanding`]) fixes assertions about
/// *this caller's own* allocations. It cannot help two other kinds of
/// statement, which are irreducibly about shared state and therefore need
/// mutual exclusion:
///
/// 1. **Claims on total device capacity** — "allocating 100GB must fail",
///    "2GB must succeed", "allocating until OOM then freeing returns the
///    memory". Two such tests running at once each invalidate the other's
///    premise: `test_cuda_stress_memory_pressure` reported "Memory exhausted
///    after 2 chunks (512MB)" on a 24GB card because `test_oom_resilience` was
///    concurrently holding almost all of it.
///
/// 2. **Mutations of `MANAGED_MEMORY`** — the allocator consults that
///    environment variable on *every* allocation, and the environment is
///    process-wide. While one test had `MANAGED_MEMORY=1` set, an unrelated
///    concurrent allocation routed to `cuMemAllocManaged`, which oversubscribes
///    — which is how `test_alloc_oversize_100gb` came to panic with "CRITICAL:
///    100GB allocation succeeded".
///
/// Both categories must take this lock, because they conflict with each other,
/// not merely within their own category.
///
/// In this crate's own test build every `GpuBuffer` allocation also waits for
/// the claim (see `allocation_claim`), so a test that is not itself making a
/// capacity claim cannot allocate into the window either (#4956).
#[must_use]
pub fn device_memory_exclusive() -> DeviceMemoryExclusive {
    // The lock orders test-scoped claims; it guards no invariant that a panic
    // could leave broken, so recovering from poisoning is correct and stops one
    // unrelated failure from cascading into every later allocation test.
    let guard = DEVICE_MEMORY_EXCLUSIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    HOLDS_DEVICE_MEMORY_EXCLUSIVE.with(|h| h.set(true));
    DeviceMemoryExclusive(guard)
}

/// #4956: the claim a single allocation waits for, in this crate's own tests.
///
/// The claim alone excluded only the tests that took it. Every other test kept
/// allocating while one held it: `test_oom_resilience` filled the card on one
/// thread and `cta64_vs_cta32_vs_cublas_fp16` then failed `from_host` with an
/// OOM on another, and an allocation could read `MANAGED_MEMORY` while an
/// env-override test had it set. So under `cfg(test)` each allocation takes the
/// claim around the driver call and waits while another thread holds it. The
/// holder's own allocations pass straight through. Outside tests this is
/// `None` and costs nothing.
///
/// Not covered: device memory the driver or cuBLAS allocates outside
/// `GpuBuffer` (handle workspaces, module loads).
fn allocation_claim() -> Option<DeviceMemoryExclusive> {
    if cfg!(test) && !HOLDS_DEVICE_MEMORY_EXCLUSIVE.with(std::cell::Cell::get) {
        Some(device_memory_exclusive())
    } else {
        None
    }
}

// ============================================================================
// GPU Buffer
// ============================================================================

/// GPU memory buffer with RAII cleanup
///
/// Allocates device memory and provides safe transfer operations.
/// Memory is automatically freed when dropped.
///
/// # Type Parameter
///
/// * `T` - Element type (must be `Copy` for safe transfer)
///
/// # Example
///
/// ```ignore
/// let ctx = CudaContext::new(0)?;
/// let mut buf: GpuBuffer<f32> = GpuBuffer::new(&ctx, 1024)?;
///
/// // Upload data
/// let host_data: Vec<f32> = vec![1.0; 1024];
/// buf.copy_from_host(&host_data)?;
///
/// // Download data
/// let mut result = vec![0.0f32; 1024];
/// buf.copy_to_host(&mut result)?;
/// ```
pub struct GpuBuffer<T> {
    /// Device pointer
    pub(super) ptr: CUdeviceptr,
    /// Number of elements
    pub(super) len: usize,
    /// PMAT-396: Original host pointer for registered buffers (None = device-allocated)
    host_ptr: Option<*mut c_void>,
    /// PMAT-420: Raw CUDA context handle for thread-safe transfers.
    /// Stored at allocation time so every transfer can call cuCtxSetCurrent
    /// even when the buffer has been sent to a different thread.
    pub(crate) ctx: Option<CUcontext>,
    /// Phantom for type parameter
    pub(super) _marker: PhantomData<T>,
}

// SAFETY: GPU memory is accessible from any thread
unsafe impl<T: Send> Send for GpuBuffer<T> {}
unsafe impl<T: Sync> Sync for GpuBuffer<T> {}

impl<T> GpuBuffer<T> {
    /// PAR-023: Create a non-owning buffer from raw device pointer
    ///
    /// # Safety
    ///
    /// - `ptr` must be a valid CUDA device pointer
    /// - The pointed-to memory must be at least `len * size_of::<T>()` bytes
    /// - The caller is responsible for not freeing this buffer's memory
    ///   (use `std::mem::forget` after use)
    ///
    /// # Use Case
    ///
    /// This is useful for creating temporary buffers from cached device pointers
    /// without triggering the borrow checker.
    #[must_use]
    pub unsafe fn from_raw_parts(ptr: CUdeviceptr, len: usize) -> Self {
        Self {
            ptr,
            len,
            host_ptr: None,
            ctx: None,
            _marker: PhantomData,
        }
    }

    /// Allocate a new GPU buffer
    ///
    /// # Arguments
    ///
    /// * `_ctx` - CUDA context (must be current)
    /// * `len` - Number of elements to allocate
    ///
    /// # Errors
    ///
    /// Returns `Err(GpuError::MemoryAllocation)` if allocation fails.
    /// Returns `Err(GpuError::OutOfMemory)` if insufficient GPU memory.
    pub fn new(ctx: &CudaContext, len: usize) -> Result<Self, GpuError> {
        let ctx_handle = Some(ctx.raw());

        if len == 0 {
            return Ok(Self {
                ptr: 0,
                len: 0,
                host_ptr: None,
                ctx: ctx_handle,
                _marker: PhantomData,
            });
        }

        // #4956: taken before MANAGED_MEMORY is read, not just around cuMemAlloc.
        let _claim = allocation_claim();

        // PMAT-701: Autodetect unified-memory devices (Grace Blackwell) and
        // route to cuMemAllocManaged by default. PMAT-394's env-var opt-in
        // is preserved for forcing/forbidding managed mode explicitly.
        // Contract: contracts/trueno-gpu/cuda-unified-memory-allocator-v1.yaml
        if should_use_managed_memory(ctx) {
            return Self::new_managed(ctx, len);
        }

        Self::new_device(ctx, len)
    }

    /// Q4-CUDA-01b (#8079): Allocate GPU device memory via `cuMemAlloc` directly,
    /// NEVER routing to `cuMemAllocManaged` even on unified-memory hosts (e.g. GB10).
    ///
    /// On NVIDIA GB10 (`sm_121a`), `cuMemAlloc` achieves 241.24 GB/s sustained STREAM
    /// read bandwidth vs 163.37 GB/s for `cuMemAllocManaged` (+47.7%).
    ///
    /// # Errors
    ///
    /// Returns `Err(GpuError::MemoryAllocation)` on byte-size overflow or `cuMemAlloc` failure.
    pub fn new_device(ctx: &CudaContext, len: usize) -> Result<Self, GpuError> {
        let ctx_handle = Some(ctx.raw());

        if len == 0 {
            return Ok(Self {
                ptr: 0,
                len: 0,
                host_ptr: None,
                ctx: ctx_handle,
                _marker: PhantomData,
            });
        }

        let size = len
            .checked_mul(mem::size_of::<T>())
            .ok_or_else(|| GpuError::MemoryAllocation("cuMemAlloc size overflow".to_string()))?;

        // #4956: acquired before cuMemAlloc (returns None if caller already holds the claim).
        let _claim = allocation_claim();
        let driver = get_driver()?;

        let mut ptr: CUdeviceptr = 0;
        // SAFETY: ptr is valid, size is checked against overflow above.
        let result = unsafe { (driver.cuMemAlloc)(&mut ptr, size) };
        CudaDriver::check(result)
            .map_err(|e| GpuError::MemoryAllocation(format!("cuMemAlloc({size} bytes): {e}")))?;
        record_device_alloc(size);

        Ok(Self {
            ptr,
            len,
            host_ptr: None,
            ctx: ctx_handle,
            _marker: PhantomData,
        })
    }

    /// Q4-CUDA-01b (#8079): Allocate via [`Self::new_device`] (`cuMemAlloc`) and copy `data` H2D.
    ///
    /// # Errors
    ///
    /// Returns `Err(GpuError::MemoryAllocation)` on allocation failure or `Err(GpuError::Transfer)` on H2D failure.
    pub fn from_host_device(ctx: &CudaContext, data: &[T]) -> Result<Self, GpuError>
    where
        T: Copy,
    {
        let mut buf = Self::new_device(ctx, data.len())?;
        if !data.is_empty() {
            buf.copy_from_host(data)?;
        }
        Ok(buf)
    }

    /// PMAT-394: Allocate managed (unified) memory for Grace Blackwell.
    /// GPU accesses via NVLink-C2C, no explicit copy needed.
    /// `cuMemFree` works for both managed and device allocations.
    pub fn new_managed(ctx: &CudaContext, len: usize) -> Result<Self, GpuError> {
        let ctx_handle = Some(ctx.raw());

        if len == 0 {
            return Ok(Self {
                ptr: 0,
                len: 0,
                host_ptr: None,
                ctx: ctx_handle,
                _marker: PhantomData,
            });
        }
        // #4956: `None` when reached from `new`, which already holds it.
        let _claim = allocation_claim();
        let driver = get_driver()?;
        let size = len * mem::size_of::<T>();
        let mut ptr: CUdeviceptr = 0;
        const CU_MEM_ATTACH_GLOBAL: u32 = 1;
        let result = unsafe { (driver.cuMemAllocManaged)(&mut ptr, size, CU_MEM_ATTACH_GLOBAL) };
        CudaDriver::check(result).map_err(|e| {
            GpuError::MemoryAllocation(format!("cuMemAllocManaged({} bytes): {}", size, e))
        })?;
        record_device_alloc(size);
        Ok(Self {
            ptr,
            len,
            host_ptr: None,
            ctx: ctx_handle,
            _marker: PhantomData,
        })
    }

    /// PMAT-769: Register host memory for GPU access, or copy into a managed
    /// buffer on unified-memory devices that reject `cuMemHostRegister`.
    ///
    /// Grace-Blackwell (GB10), Grace-Hopper, and Jetson expose a single coherent
    /// physical memory pool. On those parts `cuMemHostRegister` is both
    /// **unnecessary** (host and device pages are already coherent) and
    /// **unsupported** — the driver returns `CUDA_ERROR_UNKNOWN (712)` /
    /// `CUDA_ERROR_INVALID_VALUE (1)`, which previously aborted weight loading and
    /// left `workspace.q8_activation_buf` uninitialized (the cascade that broke
    /// ~21 `cuda::` serve lib tests on gx10).
    ///
    /// Behavior, gated strictly on device class so discrete GPUs are unaffected:
    /// - **Unified memory** (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`): allocate a
    ///   managed buffer via `cuMemAllocManaged` and copy the host bytes in. The
    ///   buffer is device-accessible (plain pointer is valid on the GPU) and is
    ///   freed via `cuMemFree` on drop. `cuMemHostRegister`/`cuMemHostUnregister`
    ///   are skipped entirely.
    /// - **Discrete GPU** (`INTEGRATED == 0`, e.g. RTX 4090): identical to the
    ///   legacy [`from_host_registered`](Self::from_host_registered) — host pages
    ///   are pinned + device-mapped (a real H2D-DMA perf win). No behavior change.
    ///
    /// As a belt-and-suspenders fallback, a `cuMemHostRegister` failure on a
    /// device we classified as discrete is treated as "this host can't pin" and
    /// also degrades to the managed-copy path rather than failing the load.
    ///
    /// # Safety
    /// `host_ptr` must be valid for reads of `len * size_of::<T>()` bytes for the
    /// duration of this call. On the discrete path it must additionally be
    /// page-aligned and outlive the buffer (Drop does NOT free host memory); on
    /// the unified path the bytes are copied, so the host allocation may be freed
    /// independently afterward.
    pub unsafe fn from_host_registered_or_managed(
        ctx: &CudaContext,
        host_ptr: *mut T,
        len: usize,
    ) -> Result<Self, GpuError>
    where
        T: Copy,
    {
        if len == 0 {
            return Ok(Self {
                ptr: 0,
                len: 0,
                host_ptr: None,
                ctx: Some(ctx.raw()),
                _marker: PhantomData,
            });
        }

        // Unified-memory devices reject cuMemHostRegister — skip pinning and use
        // a coherent managed allocation instead. Discrete GPUs keep pinning.
        let is_unified = classify_device_memory(ctx)
            .map(|c| c == DeviceMemoryClass::UnifiedMemory)
            .unwrap_or(false);

        if !is_unified {
            // SAFETY: caller upholds from_host_registered's contract on the
            // discrete path (page-aligned, valid, outlives buffer).
            match unsafe { Self::from_host_registered(host_ptr, len) } {
                Ok(buf) => return Ok(buf),
                // Belt-and-suspenders: a host that reports discrete but still
                // refuses to pin (ambiguous hardware) degrades to managed copy
                // rather than failing the model load.
                Err(GpuError::MemoryAllocation(_)) => {}
                Err(e) => return Err(e),
            }
        }

        // Unified (or pin-refusing) path: managed buffer + host copy.
        // SAFETY: host_ptr is valid for len elements per the caller's contract.
        let host_slice = unsafe { std::slice::from_raw_parts(host_ptr as *const T, len) };
        let mut buf = Self::new_managed(ctx, len)?;
        buf.copy_from_host(host_slice)?;
        Ok(buf)
    }

    /// PMAT-396: Register existing host memory for GPU access (zero-copy).
    /// On Grace Blackwell, GPU accesses same physical pages via NVLink-C2C.
    ///
    /// NOTE: On unified-memory parts (GB10/Jetson) `cuMemHostRegister` is
    /// unsupported; prefer [`from_host_registered_or_managed`](Self::from_host_registered_or_managed)
    /// which auto-detects and falls back. This raw entry point is retained for
    /// discrete GPUs and existing callers.
    ///
    /// # Safety
    /// `host_ptr` must be page-aligned, valid for `len * size_of::<T>()`,
    /// and must outlive this buffer. Drop does NOT free the host memory.
    pub unsafe fn from_host_registered(host_ptr: *mut T, len: usize) -> Result<Self, GpuError> {
        if len == 0 {
            return Ok(Self {
                ptr: 0,
                len: 0,
                host_ptr: None,
                ctx: None,
                _marker: PhantomData,
            });
        }
        let driver = get_driver()?;
        let size = len * mem::size_of::<T>();
        const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 0x02;
        // SAFETY: cuMemHostRegister/cuMemHostGetDevicePointer are FFI calls.
        // host_ptr is a valid allocation provided by the caller.
        let result = unsafe {
            (driver.cuMemHostRegister)(host_ptr as *mut c_void, size, CU_MEMHOSTREGISTER_DEVICEMAP)
        };
        CudaDriver::check(result).map_err(|e| {
            GpuError::MemoryAllocation(format!("cuMemHostRegister({} bytes): {}", size, e))
        })?;
        let mut dev_ptr: CUdeviceptr = 0;
        let result =
            unsafe { (driver.cuMemHostGetDevicePointer)(&mut dev_ptr, host_ptr as *mut c_void, 0) };
        CudaDriver::check(result)
            .map_err(|e| GpuError::MemoryAllocation(format!("cuMemHostGetDevicePointer: {}", e)))?;
        Ok(Self {
            ptr: dev_ptr,
            len,
            host_ptr: Some(host_ptr as *mut c_void),
            ctx: None,
            _marker: PhantomData,
        })
    }

    /// Zero buffer on GPU asynchronously (no PCIe transfer).
    pub fn zero_async(&mut self, stream: &crate::driver::CudaStream) -> Result<(), GpuError> {
        if self.len == 0 {
            return Ok(());
        }
        self.ensure_context()?;
        let driver = get_driver()?;
        let result = unsafe { (driver.cuMemsetD32Async)(self.ptr, 0, self.len, stream.raw()) };
        if result != CUDA_SUCCESS {
            return Err(GpuError::Transfer(format!(
                "cuMemsetD32Async failed: {result}"
            )));
        }
        Ok(())
    }

    /// Get device pointer as raw u64
    #[must_use]
    pub fn as_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Get number of elements
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if buffer is empty
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// PMAT-420: Set the CUDA context for thread-safe transfers.
    ///
    /// Normally the context is captured automatically at allocation time.
    /// Use this only for buffers created via `from_raw_parts` or
    /// `from_host_registered` where no `CudaContext` was available.
    pub fn set_context(&mut self, ctx: &CudaContext) {
        self.ctx = Some(ctx.raw());
    }

    /// PMAT-420: Ensure the CUDA context stored at allocation time is current
    /// on the calling thread before any driver API call (memcpy, kernel launch).
    ///
    /// cuMemcpyHtoD / cuMemcpyDtoH silently produce zeros when the context
    /// is not current, which is the root cause of paiml/trueno#232.
    pub(crate) fn ensure_context(&self) -> Result<(), GpuError> {
        if let Some(ctx_handle) = self.ctx {
            let driver = get_driver()?;
            // SAFETY: ctx_handle was obtained from CudaContext::raw() which
            // returns a primary-context handle that remains valid for the
            // lifetime of the process (ref-counted by cuDevicePrimaryCtxRetain).
            let result = unsafe { (driver.cuCtxSetCurrent)(ctx_handle) };
            if result != CUDA_SUCCESS {
                return Err(GpuError::DeviceInit(format!(
                    "PMAT-420: cuCtxSetCurrent failed with code {} — \
                     context may have been destroyed",
                    result
                )));
            }
        }
        Ok(())
    }

    /// Get size in bytes
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.len * mem::size_of::<T>()
    }

    /// PAR-023: Create a non-owning clone of the buffer metadata
    ///
    /// Creates a new GpuBuffer that points to the same device memory but
    /// does NOT own it. The returned buffer will NOT free the memory when dropped.
    ///
    /// # Safety
    ///
    /// The caller MUST ensure the original buffer outlives any clones.
    /// The returned buffer should typically be wrapped with `ManuallyDrop` or
    /// `std::mem::forget` to prevent the Drop impl from running.
    ///
    /// # Use Case
    ///
    /// This is useful for passing cached GPU buffers to functions that take
    /// `&GpuBuffer<T>` while avoiding borrow checker conflicts.
    #[must_use]
    pub fn clone_metadata(&self) -> GpuBufferView<T> {
        GpuBufferView {
            ptr: self.ptr,
            len: self.len,
            _marker: PhantomData,
        }
    }
}

// ============================================================================
// GPU Buffer View (non-owning)
// ============================================================================

/// PAR-023: Non-owning view of a GPU buffer
///
/// This struct points to GPU memory but does NOT free it when dropped.
/// Use this for temporary references to cached GPU buffers.
pub struct GpuBufferView<T> {
    ptr: CUdeviceptr,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> GpuBufferView<T> {
    /// Get device pointer as raw u64
    #[must_use]
    pub fn as_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Get number of elements
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if buffer is empty
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get size in bytes
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
}

// ============================================================================
// Drop + Kernel Arg
// ============================================================================

impl<T> Drop for GpuBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(driver) = get_driver() {
                unsafe {
                    if let Some(host_ptr) = self.host_ptr {
                        // PMAT-396: Unregister host memory (don't free it)
                        let _ = (driver.cuMemHostUnregister)(host_ptr);
                    } else {
                        // Standard device/managed memory
                        let _ = (driver.cuMemFree)(self.ptr);
                        record_device_free(self.len * mem::size_of::<T>());
                    }
                }
            }
        }
    }
}

impl<T> GpuBuffer<T> {
    /// Get pointer to device pointer for kernel arguments
    ///
    /// Returns a pointer that can be passed to kernel launch.
    ///
    /// # Safety
    ///
    /// The returned pointer is only valid while this buffer is alive.
    #[must_use]
    pub fn as_kernel_arg(&self) -> *mut c_void {
        // The kernel expects a pointer to the device pointer
        ptr::addr_of!(self.ptr) as *mut c_void
    }
}
