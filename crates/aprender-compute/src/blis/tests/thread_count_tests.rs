//! The rules of `ProvableContracts.Claims.gemmThreads_range` and `gemmThreads_mono` on the real
//! `gemm_blis_parallel` (contract `blis-thread-cap-v1`, FT-THREADCAP-003 and -004).
//!
//! The cap stands inside `gemm_blis_parallel` and is not returned. It shows in the last bits of
//! the result: each thread gets a piece of the rows, and rows left over from a group of 8 are
//! added without fused multiply-add. 100 rows cut for 1, 2, 3, 4 or 8 threads leave different
//! rows over, so the result is bit for bit that of one number of pieces only.
#![cfg(all(feature = "parallel", target_arch = "x86_64"))]

use super::super::parallel::gemm_should_run_serial;
use super::super::*;

const ROWS: usize = 100;

/// `gemmThreads` of the proof, for a 64-bit `usize`.
fn threads(m: usize, n: usize, k: usize, phys: usize, pool: usize) -> usize {
    let flops = m * n * k;
    if flops < 8_000_000 || (flops < 64_000_000 && n < 192) {
        return 1;
    }
    let cap = match flops {
        0..=63_999_999 => 2.min(phys),
        64_000_000..=511_999_999 => 4.min(phys),
        512_000_000..=3_999_999_999 => 8.min(phys),
        _ => (phys / 2).max(8).min(phys),
    };
    cap.min(pool)
}

fn numbers(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 16_777_216.0 - 0.5
        })
        .collect()
}

/// The product computed as `count` threads would cut it, one piece after the other.
fn in_pieces(count: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; ROWS * n];
    let scheduler = HeijunkaScheduler { num_threads: count, variance_threshold: 0.05 };
    let pieces = scheduler.partition_m(ROWS, MR.max(ROWS / count));
    assert!(pieces.len() <= count, "{count} threads get {} pieces", pieces.len());
    for r in pieces {
        let (rows, out) = (&a[r.start * k..r.end * k], &mut c[r.start * n..r.end * n]);
        gemm_blis(r.len(), n, k, rows, b, out, None).expect("one piece");
    }
    c
}

/// Runs the real product in pools of 16 and of 3 threads and compares it with the pieces of the
/// number of threads that the proof is about.
#[test]
fn gemm_thread_count_is_the_one_of_the_proof() {
    let phys = num_cpus::get_physical();
    // (n, k): thin 16M, then 10M, 92M and 655M multiply-adds.
    for (n, k) in [(160, 1000), (320, 320), (960, 960), (2560, 2560)] {
        let (a, b) = (numbers(ROWS * k, 7), numbers(k * n, 11));
        for size in [16, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(size).build().expect("pool");
            let mut c = vec![0.0f32; ROWS * n];
            pool.install(|| gemm_blis_parallel(ROWS, n, k, &a, &b, &mut c)).expect("product");
            let want = threads(ROWS, n, k, phys, size);
            assert!((1..=phys.min(size)).contains(&want));
            assert!(
                c == in_pieces(want, n, k, &a, &b),
                "{n} x {k}, pool {size}: not {want} threads"
            );
            // The probe can tell: one thread more or less gives other bits.
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let other = if want == 1 { 2 } else { want - 1 };
                assert!(c != in_pieces(other, n, k, &a, &b), "{n} x {k}: the probe is blind");
            }
        }
    }
}

/// A product that is larger in every direction is not sent back to one thread, and its number of
/// threads does not fall.
#[test]
fn gemm_thread_count_does_not_fall_with_the_size() {
    let sizes = [1, 64, 128, 191, 192, 200, 256, 400, 512, 800, 1024, 1588, 2048];
    for &m in &sizes {
        for &n in &sizes {
            for &k in &sizes {
                let serial = gemm_should_run_serial(m, n, k);
                assert_eq!(serial, threads(m, n, k, 24, 48) == 1, "{m} x {k} times {k} x {n}");
                for (m2, n2, k2) in [(m + 1, n, k), (m, n + 1, k), (m, n, k + 1)] {
                    assert!(serial || !gemm_should_run_serial(m2, n2, k2), "{m2} {n2} {k2}");
                    assert!(threads(m, n, k, 24, 48) <= threads(m2, n2, k2, 24, 48));
                }
            }
        }
    }
}
