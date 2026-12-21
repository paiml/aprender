//! Allocation-count regression test for `QMat::matvec_cpu_fallback` (#8079).
//!
//! Uses a standalone `#[global_allocator]` wrapper so any mutant that reintroduces a
//! per-row `Vector`/`Vec` allocation of `cols * 4` bytes inside the fallback loop fails
//! deterministically on every host architecture.

use realizar::qwen4_qmat::QMat;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use trueno::Vector;

const COLS: usize = 43;
const ROWS: usize = 64;
const ROW_BYTES: usize = COLS * std::mem::size_of::<f32>(); // 172 bytes (prime * 4)

static ALLOCS_ROW_SIZE: AtomicUsize = AtomicUsize::new(0);

struct CountingAlloc;

// SAFETY: delegates directly to `std::alloc::System` while counting `ROW_BYTES` allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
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
    // Warm up Rayon's thread pool before counting.
    let warm_bytes = [0u8; 16];
    let warm_m = QMat::new("warm", 0, &[1, 4], &warm_bytes).unwrap();
    let mut warm_out = [0.0f32; 1];
    warm_m
        .matvec_cpu_fallback(&[1.0; 4], &mut warm_out)
        .unwrap();

    let f32_bytes: Vec<u8> = (0..ROWS * COLS)
        .flat_map(|i| ((i as f32 + 1.0) / (i as f32 + 7.0) - 0.3).to_le_bytes())
        .collect();
    let x: Vec<f32> = (0..COLS)
        .map(|i| (i as f32 + 1.0) / (i as f32 + 3.0) - 0.5)
        .collect();
    let m = QMat::new("alloc_test", 0, &[ROWS as u64, COLS as u64], &f32_bytes).unwrap();
    let mut out = vec![0.0f32; ROWS];

    ALLOCS_ROW_SIZE.store(0, Ordering::SeqCst);
    m.matvec_cpu_fallback(&x, &mut out).unwrap();
    let allocs = ALLOCS_ROW_SIZE.load(Ordering::SeqCst);

    // 1 allocation for `Vector::from_slice(x)` + 1..=4 per-worker `Vector::from_vec`
    // buffers (`with_min_len(16)` over 64 rows caps rayon leaves at 4).
    assert!(
        (2..=5).contains(&allocs),
        "expected 2..=5 allocations of {ROW_BYTES}B (1 x + 1..=4 workers), got {allocs}"
    );

    let xv = Vector::from_slice(&x);
    for (r, &got) in out.iter().enumerate() {
        let row = m.row_f32(r).unwrap();
        let want = xv.dot(&Vector::from_slice(&row)).unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "row={r}");
    }
}
