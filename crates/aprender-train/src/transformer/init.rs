//! Weight initialization utilities (C-INIT-001).
//!
//! Provides `rand_normal_seeded` for proper random normal initialization,
//! matching HuggingFace LLaMA's `normal(0, initializer_range)`.
//!
//! Replaces the legacy sinusoidal `sin(i * const) * scale` placeholder
//! that caused a 16x convergence gap vs PyTorch (entrenar#309).
//!
//! References:
//! - Touvron et al. (2023) LLaMA: arxiv 2302.13971
//! - He et al. (2015) Kaiming init: arxiv 1502.01852
//! - HuggingFace LlamaPreTrainedModel._init_weights

use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};
use rayon::prelude::*;
use std::cell::Cell;

/// Default initializer range matching HuggingFace LLaMA config.
pub const INITIALIZER_RANGE: f32 = 0.02;

/// Threshold / chunk length (even) above which `rand_normal_seeded` switches to
/// deterministic parallel Box-Muller pair chunks. Tensors up to `INIT_CHUNK_LEN`
/// keep the exact serial stream so small/medium unit tests remain bit-identical.
const INIT_CHUNK_LEN: usize = 1_048_576;

/// Golden-ratio stride for per-chunk seed derivation.
const CHUNK_SEED_STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;

thread_local! {
    /// True while `with_zero_init` runs on this thread.
    static ZERO_INIT: Cell<bool> = const { Cell::new(false) };
}

/// Run `f` with `rand_normal_seeded` returning zeros on the calling thread.
///
/// For a model whose weights are never read: every parameter is about to be
/// overwritten from a checkpoint, or only names and lengths are looked at. A
/// 0.5B model draws about 500M normals otherwise. Zeros come from the
/// allocator, so pages nobody reads are never even mapped.
///
/// Seeds are derived per tensor and no generator state is shared, so skipping
/// the draws here does not change any model built afterwards.
pub(crate) fn with_zero_init<R>(f: impl FnOnce() -> R) -> R {
    /// Puts the previous value back on return and on unwind.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ZERO_INIT.set(self.0);
        }
    }
    let _restore = Restore(ZERO_INIT.replace(true));
    f()
}

/// Fill `chunk` with `N(0, INITIALIZER_RANGE^2)` samples using Box-Muller pairs.
fn fill_normal_chunk(chunk: &mut [f32], chunk_seed: u64) {
    const INV_24: f32 = 1.0 / ((1u32 << 24) as f32);
    let mut rng = SmallRng::seed_from_u64(chunk_seed);

    for pair in chunk.chunks_mut(2) {
        let bits = rng.next_u64();
        // Extract the top 24 bits of each 32-bit half (matching rand::StandardUniform
        // for f32 and avoiding Xoshiro256++'s lower-order linear-complexity bits).
        let u1 = (((bits >> 40) as u32) as f32 * INV_24).max(1e-7);
        let u2 = (((bits >> 8) & 0x00ff_ffff) as u32) as f32 * INV_24;
        let r = (-2.0 * u1.ln()).sqrt() * INITIALIZER_RANGE;
        let (sin_t, cos_t) = (std::f32::consts::TAU * u2).sin_cos();
        pair[0] = r * cos_t;
        if let Some(second) = pair.get_mut(1) {
            *second = r * sin_t;
        }
    }
}

/// Generate `n` random normal values with mean=0 and std=`INITIALIZER_RANGE`.
///
/// Uses a deterministic seed derived from `base_seed` and `name` for
/// reproducibility (C-INIT-001, FALSIFY-INIT-003). Large tensors
/// (`n > 1_048_576`) are filled in fixed-size chunks in parallel with per-chunk
/// derived seeds, so output is bit-for-bit identical regardless of thread count.
///
/// # Contract (C-INIT-001)
///
/// - `E[result[i]] ≈ 0`
/// - `Var[result[i]] ≈ INITIALIZER_RANGE^2`
/// - Same `(base_seed, name)` → identical output
/// - Different `(base_seed, name)` → different output
///
/// Returns zeros inside `with_zero_init`. The flag is read here, on the
/// calling thread, before any work goes to rayon.
pub fn rand_normal_seeded(n: usize, base_seed: u64, name: &str) -> Vec<f32> {
    if ZERO_INIT.get() {
        return vec![0.0; n];
    }
    let seed = base_seed.wrapping_add(hash_name(name));
    if n <= INIT_CHUNK_LEN {
        let mut rng = SmallRng::seed_from_u64(seed);
        return (0..n)
            .map(|_| {
                let u1: f32 = rand::Rng::random::<f32>(&mut rng).max(1e-7);
                let u2: f32 = rand::Rng::random::<f32>(&mut rng);
                ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos())
                    * INITIALIZER_RANGE
            })
            .collect();
    }
    let mut out = vec![0.0_f32; n];
    out.par_chunks_mut(INIT_CHUNK_LEN).enumerate().for_each(|(idx, chunk)| {
        let chunk_seed = seed.wrapping_add((idx as u64).wrapping_mul(CHUNK_SEED_STRIDE));
        fill_normal_chunk(chunk, chunk_seed);
    });
    out
}

/// Simple string hash for name-based seed derivation.
fn hash_name(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a offset basis
    for byte in name.bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3); // FNV-1a prime
    }
    h
}

/// Global seed for weight initialization (set from training config).
///
/// Defaults to 42. Set via `set_init_seed()` before `Transformer::new()`.
static INIT_SEED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(42);

/// Mutex held across a (set_init_seed, read-during-construction) critical
/// section so parallel callers cannot clobber each other's seed between
/// `set_init_seed` and the subsequent `rand_normal_seeded` calls inside
/// `Transformer::new`. Required for GATE-TRAIN-006 seed reproducibility
/// when tests run concurrently.
static INIT_SEED_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Set the global initialization seed (called from training config).
pub fn set_init_seed(seed: u64) {
    INIT_SEED.store(seed, std::sync::atomic::Ordering::SeqCst);
}

/// Get the current initialization seed.
pub fn get_init_seed() -> u64 {
    INIT_SEED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Lock the init-seed critical section and set the seed atomically.
///
/// Returns a `MutexGuard` that MUST be held for the full lifetime of
/// the weight-init work (i.e., the entire `Transformer::new` call).
/// Dropping the guard before init completes reopens the race window.
///
/// Poisoned mutexes are recovered transparently — a poisoned seed
/// lock does not mean the seed value is corrupt (seed is a simple
/// `u64` atomic), only that a prior holder panicked.
#[must_use = "the returned guard must be held until weight init finishes"]
pub fn lock_init_seed(seed: u64) -> std::sync::MutexGuard<'static, ()> {
    let guard = INIT_SEED_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    set_init_seed(seed);
    guard
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rand_normal_seeded_deterministic() {
        let a = rand_normal_seeded(100, 42, "test");
        let b = rand_normal_seeded(100, 42, "test");
        assert_eq!(a, b, "Same seed+name must produce identical output");
    }

    #[test]
    fn test_rand_normal_seeded_different_seeds() {
        let a = rand_normal_seeded(100, 42, "test");
        let b = rand_normal_seeded(100, 123, "test");
        assert_ne!(a, b, "Different seeds must produce different output");
    }

    #[test]
    fn test_rand_normal_seeded_different_names() {
        let a = rand_normal_seeded(100, 42, "w_q");
        let b = rand_normal_seeded(100, 42, "w_k");
        assert_ne!(a, b, "Different names must produce different output");
    }

    #[test]
    fn test_rand_normal_seeded_statistics() {
        let data = rand_normal_seeded(10000, 42, "stats_test");
        let mean: f32 = data.iter().sum::<f32>() / data.len() as f32;
        let variance: f32 =
            data.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / data.len() as f32;
        let std = variance.sqrt();

        assert!(mean.abs() < 0.005, "Mean should be near 0, got {mean}");
        assert!(
            (std - INITIALIZER_RANGE).abs() < 0.005,
            "Std should be near {INITIALIZER_RANGE}, got {std}"
        );
    }

    #[test]
    fn test_rand_normal_seeded_no_sinusoidal_pattern() {
        // FALSIFY-INIT-001: autocorrelation at lag 1 should be < 0.1
        let data = rand_normal_seeded(1000, 42, "autocorr_test");
        let mean: f32 = data.iter().sum::<f32>() / data.len() as f32;
        let var: f32 = data.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / data.len() as f32;
        let autocorr: f32 = data.windows(2).map(|w| (w[0] - mean) * (w[1] - mean)).sum::<f32>()
            / (data.len() as f32 * var);
        assert!(
            autocorr.abs() < 0.1,
            "Autocorrelation should be < 0.1 (no sinusoidal pattern), got {autocorr}"
        );
    }

    #[test]
    fn test_rand_normal_seeded_boundaries_and_multichunk() {
        assert!(rand_normal_seeded(0, 42, "empty").is_empty());
        for len in [1usize, 3, INIT_CHUNK_LEN + 1] {
            let a = rand_normal_seeded(len, 42, "edge");
            let b = rand_normal_seeded(len, 42, "edge");
            assert_eq!(a.len(), len);
            assert_eq!(a, b);
            assert!(a.iter().all(|v| v.is_finite()));
        }
        let multi = rand_normal_seeded(INIT_CHUNK_LEN + 64, 7, "multi");
        assert_ne!(
            &multi[..16],
            &multi[INIT_CHUNK_LEN..INIT_CHUNK_LEN + 16],
            "adjacent chunks must use distinct derived seeds"
        );
    }

    #[test]
    fn test_with_zero_init_is_scoped_to_the_closure() {
        let before = rand_normal_seeded(100, 42, "scoped");
        let (small, large) = with_zero_init(|| {
            (
                rand_normal_seeded(100, 42, "scoped"),
                rand_normal_seeded(INIT_CHUNK_LEN + 1, 42, "scoped"),
            )
        });
        assert_eq!(small, vec![0.0; 100]);
        assert_eq!(large.len(), INIT_CHUNK_LEN + 1);
        assert!(large.iter().all(|&v| v == 0.0));
        assert_eq!(rand_normal_seeded(100, 42, "scoped"), before, "random init must come back");
    }

    #[test]
    fn test_with_zero_init_ends_on_panic() {
        let result =
            std::panic::catch_unwind(|| with_zero_init::<()>(|| panic!("inside the guard")));
        assert!(result.is_err());
        assert!(
            rand_normal_seeded(100, 42, "unwind").iter().any(|&v| v != 0.0),
            "a panic inside the guard must not leave this thread on zero init"
        );
    }
}
