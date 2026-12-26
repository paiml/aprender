//! Obligation AFD-INV-002 of `contracts/avx2-fma-dot-v1.yaml`: a dot product allocates nothing.
//!
//! A file of its own, because the counting allocator is the one of the whole test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use trueno::{Backend, Vector};

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

// SAFETY: every call goes to `System` unchanged; the counter is a `Cell` without a destructor.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get() + 1));
        // SAFETY: the caller upholds the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn allocations<T>(f: impl FnOnce() -> T) -> (usize, T) {
    let before = ALLOCS.with(Cell::get);
    let out = f();
    (ALLOCS.with(Cell::get) - before, out)
}

#[test]
fn falsify_dot_avx2_allocates_nothing() {
    #[cfg(target_arch = "x86_64")]
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        eprintln!("Skipping: CPU does not support AVX2+FMA");
        return;
    }
    // The counter does count.
    assert_eq!(allocations(|| std::hint::black_box(vec![1u8; 100])).0, 1);

    // The lengths reach the 32-wide loop, the 8-wide loop and the tail, and the decoder widths.
    for n in [0, 1, 7, 8, 31, 32, 45, 384, 1536, 2047] {
        let data: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
        let a = Vector::from_slice_with_backend(&data, Backend::AVX2);
        let b = Vector::from_slice_with_backend(&data, Backend::AVX2);
        let want: f32 = data.iter().map(|x| x * x).sum();
        let (count, got) = allocations(|| std::hint::black_box(&a).dot(std::hint::black_box(&b)));
        assert_eq!(count, 0, "n={n}");
        assert_eq!(got.expect("equal lengths"), want, "n={n}");
    }
}
