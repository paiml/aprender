//! Allocation-count regression test for `QMat::matvec_cpu_fallback` (#8079).
//!
//! Uses a standalone `#[global_allocator]` wrapper so per-row heap allocations
//! (both row-sized `cols * 4` bytes and arbitrary-sized scratch allocations)
//! fail deterministically across host architectures.
//!
//! Scope note: `.with_min_len(16)` in `matvec_cpu_fallback` is pre-existing from
//! `origin/main` (moved unchanged from `QMat::matvec`); increasing that Rayon
//! chunk-size heuristic (`16 -> 32/64`) only reduces leaf count and stays inside
//! the `2..=5` row-buffer bound by design.

use realizar::qwen4_qmat::QMat;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use trueno::Vector;

const COLS: usize = 43;
const ROWS: usize = 64;
const ROW_BYTES: usize = COLS * std::mem::size_of::<f32>(); // 172 bytes (prime * 4)

static ALLOCS_ROW_SIZE: AtomicUsize = AtomicUsize::new(0);
static ALLOCS_TOTAL: AtomicUsize = AtomicUsize::new(0);

struct CountingAlloc;

// SAFETY: delegates directly to `std::alloc::System` while counting allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS_TOTAL.fetch_add(1, Ordering::Relaxed);
        if layout.size() == ROW_BYTES {
            ALLOCS_ROW_SIZE.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

#[test]
fn matvec_cpu_fallback_allocates_at_most_one_row_buffer_per_worker() {
    // Explicit 8-thread pool (host-independent) warmed up before counting.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let warm_bytes = [0u8; 16];
    let warm_m = QMat::new("warm", 0, &[1, 4], &warm_bytes).unwrap();
    let mut warm_out = [0.0f32; 1];
    pool.install(|| {
        warm_m
            .matvec_cpu_fallback(&[1.0; 4], &mut warm_out)
            .unwrap()
    });

    let f32_bytes: Vec<u8> = (0..ROWS * COLS)
        .flat_map(|i| ((i as f32 + 1.0) / (i as f32 + 7.0) - 0.3).to_le_bytes())
        .collect();
    let x: Vec<f32> = (0..COLS)
        .map(|i| (i as f32 + 1.0) / (i as f32 + 3.0) - 0.5)
        .collect();
    let m = QMat::new("alloc_test", 0, &[ROWS as u64, COLS as u64], &f32_bytes).unwrap();
    let mut out = vec![0.0f32; ROWS];

    ALLOCS_ROW_SIZE.store(0, Ordering::SeqCst);
    ALLOCS_TOTAL.store(0, Ordering::SeqCst);
    pool.install(|| m.matvec_cpu_fallback(&x, &mut out).unwrap());
    let row_allocs = ALLOCS_ROW_SIZE.load(Ordering::SeqCst);
    let total_allocs = ALLOCS_TOTAL.load(Ordering::SeqCst);

    // 1 allocation for `Vector::from_slice(x)` + 1..=4 per-worker `Vector::from_vec`
    // buffers (`with_min_len(16)` over 64 rows caps rayon leaves at 4 even on 8 threads).
    assert!(
        (2..=5).contains(&row_allocs),
        "expected 2..=5 allocations of {ROW_BYTES}B (1 x + 1..=4 workers), got {row_allocs}"
    );
    // Tight ceiling on total allocations of any size (1 x + 1..=4 workers + tiny rayon overhead).
    assert!(
        total_allocs <= 12,
        "expected <= 12 total allocations across {ROWS} rows, got {total_allocs}"
    );

    let xv = Vector::from_slice(&x);
    for (r, &got) in out.iter().enumerate() {
        let row = m.row_f32(r).unwrap();
        let want = xv.dot(&Vector::from_slice(&row)).unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "row={r}");
    }

    // Pin dot length-mismatch error formatting (`map_err` tensor-name prefix).
    assert_eq!(
        m.matvec_cpu_fallback(&[0.0; COLS - 1], &mut out)
            .unwrap_err(),
        "alloc_test: Size mismatch: expected 42, got 43"
    );
}
