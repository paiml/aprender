//! The one token sampler every format shares (#3760).
//!
//! The GGUF decode loops drew from the temperature-scaled, top-k/top-p-filtered
//! distribution. `AprTransformer`'s sampler took the ARGMAX of those survivors
//! instead, which is the greedy token for every parameter value, and the
//! SafeTensors `apr run` loop never looked at the sampling parameters at all. So
//! `--temperature`, `--top-k`, `--top-p` and `--seed` did nothing on those formats.
//! Every sampled path now draws through [`draw`], so the formats cannot drift again.
//!
//! A greedy step takes [`argmax`] and every loop ends on [`is_stop`] (#4266); both
//! replaced private copies. The decode loops that fuse the argmax into their
//! LM-head matmul (and keep the FIRST maximum) stay inline, so greedy output
//! stays byte-identical. [`is_greedy`] picks between greedy and [`draw`].

use rand::rngs::StdRng;
use rand::Rng;

/// The seed a sampled generation uses when its caller names none (#3760).
///
/// Only a sampled step reads it; greedy decoding never touches the RNG.
pub const DEFAULT_SEED: u64 = 42;

/// Whether a generation picks greedily: temperature 0, or a top-k of exactly 1.
///
/// `top_k == 0` means the filter is OFF (llama.cpp, Ollama), which samples.
#[must_use]
pub fn is_greedy(temperature: f32, top_k: usize) -> bool {
    temperature == 0.0 || top_k == 1
}

/// The greedy token: the index of the largest logit, 0 when `logits` is empty.
///
/// On an exact tie the LAST maximum wins (`Iterator::max_by`), the convention of
/// every copy this replaced. A NaN compares equal to everything.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    crate::inference::wasm_simd_bookend::argmax_f32_wasm_simd128(logits)
}

/// The greedy token: the index of the largest logit, 0 when `logits` is empty.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(0, |(i, _)| i as u32)
}

/// Whether `token` ends a generation: it is one of the caller's stop tokens.
///
/// The list comes from the model (tokenizer EOS, config); a loop never
/// hardcodes an id.
#[must_use]
pub fn is_stop(token: u32, stop_tokens: &[u32]) -> bool {
    stop_tokens.contains(&token)
}

/// The RNG a decode loop outside this crate hands to [`draw_seeded`] (#8079).
#[must_use]
pub fn seeded_rng(seed: u64) -> StdRng {
    <StdRng as rand::SeedableRng>::seed_from_u64(seed)
}

/// One draw from the seeded RNG: the draw every sampled decode step makes.
///
/// The same `(logits, temperature, top_k, top_p)` and the same RNG state give
/// the same token, so a seed fully determines a sampled generation.
pub fn draw_seeded(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut StdRng,
) -> u32 {
    let r: f32 = rng.random();
    draw(logits, temperature, top_k, top_p, r)
}

/// Selecting the best `top_k` pays up to this fraction (1/4) of the vocabulary. Closer to the
/// whole of it the selection drops little, and its two-key comparison is the slower sort.
const TOP_K_SELECT_MAX_SHARE: usize = 4;

/// Largest value first. A NaN has no place in this order: `partial_cmp` calls it equal to
/// everything, which is no order at all, and a sort that notices panics.
fn by_value(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
}

/// [`by_value`], equal values in index order: one entry always stands before the other.
fn best_first(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
    by_value(a, b).then(a.0.cmp(&b.0))
}

/// Sort `(index, value)` by value, largest first, equal values in index order — or only
/// find and sort the best `top_k` when the caller will cut most of the list away, instead of
/// ordering a whole vocabulary to keep 40 entries of it.
///
/// `entries` comes in index order and without a NaN, so a stable sort by value is the order
/// of [`best_first`], which the selection compares directly.
fn sort_best_first(entries: &mut Vec<(usize, f32)>, top_k: usize) {
    if top_k > 0 && top_k < entries.len() / TOP_K_SELECT_MAX_SHARE {
        entries.select_nth_unstable_by(top_k, best_first);
        entries.truncate(top_k);
        entries.sort_unstable_by(best_first);
    } else {
        entries.sort_by(by_value);
    }
}

/// `logits / temperature`: the values whose softmax a sampled step draws from.
///
/// Below a temperature of about 1e-37 the largest quotient does not fit an f32. It becomes infinite,
/// and infinity minus infinity in the softmax is NaN. Only then the largest logit is taken off
/// first, which leaves the distribution as it is: softmax((x - m) / T) = softmax(x / T), proved in
/// `ProvableContracts/Theorems/Sampling/TinyTemperature.lean`. A largest quotient of `f32::MIN`
/// itself counts as one that does not fit, or it would be equal to those raised to `f32::MIN`. In
/// every other case the shift is 0, and each quotient that fits keeps its bits, as does -infinity
/// for a masked logit.
///
/// A finite logit gives a finite value: a quotient below the smallest f32 is set to `f32::MIN`, and
/// so is a masked logit where the shift is taken. The softmax over tensors demands finite values in
/// a debug build, and the weight stays 0, as for -infinity. `clamp` leaves a NaN as it is.
///
/// A logit of +infinity still makes every probability NaN, and [`draw`] then takes the last
/// candidate: such logits have to be refused where they are made. [`draw`] drops a NaN logit.
pub(crate) fn scaled(logits: &[f32], temperature: f32) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let q = max / temperature;
    let overflows = max.is_finite() && !(q.is_finite() && q > f32::MIN);
    let shift = if overflows { max } else { 0.0 };
    let quotient = |&x: &f32| {
        let q = (x - shift) / temperature;
        if overflows || x.is_finite() {
            q.clamp(f32::MIN, f32::MAX)
        } else {
            q
        }
    };
    logits.iter().map(quotient).collect()
}

/// Draw a token from the temperature-scaled, top-k/top-p-filtered categorical
/// distribution, using the caller's uniform sample `r ∈ [0, 1)`.
///
/// Pure: `r` is the only randomness, so a seeded RNG fully determines the token.
/// `top_k == 0` disables the top-k filter; `top_p` outside `(0, 1)` disables the
/// nucleus filter (a bit-exact no-op at the default 1.0).
///
/// A token whose logit is NaN has no probability and is never drawn; the others keep
/// theirs. The result is 0 when no token is left.
#[must_use]
pub fn draw(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, r: f32) -> u32 {
    // Apply temperature
    let mut indexed: Vec<(usize, f32)> = scaled(logits, temperature)
        .into_iter()
        .enumerate()
        .collect();
    indexed.retain(|(_, v)| !v.is_nan());
    // Get top-k indices
    sort_best_first(&mut indexed, top_k);
    // `top_k == 0` means "disabled" in llama.cpp and Ollama, and both the
    // Ollama-compat and OpenAI-compat surfaces pass it straight through. An
    // unguarded `truncate(0)` empties `indexed`, so `probs` is empty and the
    // inverse-CDF loop below falls through to `probs.last().map_or(0, ..)` —
    // returning token 0 on EVERY step (`!!!!!!`).
    if top_k > 0 && top_k < indexed.len() {
        indexed.truncate(top_k);
    }

    // Top-p (nucleus): keep the smallest prefix whose cumulative softmax mass
    // reaches `top_p`. The dense path accepted `top_p` in
    // QuantizedGenerateConfig and then silently discarded it, so
    // `--top-p 0.001` was byte-identical to `--top-p 1.0` on every
    // /v1/chat/completions, /api/chat, /api/generate and `apr run` request.
    //
    // The `top_p > 0.0 && top_p < 1.0` guard is what keeps this a BIT-EXACT
    // no-op at the default 1.0: the branch is not entered at all, so the
    // candidate set and the inverse-CDF draw below are unchanged. That
    // matters because the default config sets top_p = 1.0 (runtime.rs:51) —
    // every existing caller must keep its current output token-for-token.
    if top_p > 0.0 && top_p < 1.0 {
        let max_val = indexed.first().map_or(0.0, |(_, v)| *v);
        let exp_vals: Vec<f32> = indexed.iter().map(|(_, v)| (v - max_val).exp()).collect();
        // Sums over a whole vocabulary are in f64: an f32 sum loses digits at each step.
        let total: f64 = exp_vals.iter().map(|&e| f64::from(e)).sum();
        if total > 0.0 {
            let mut cumulative = 0.0f64;
            let mut cutoff = indexed.len();
            for (i, &ev) in exp_vals.iter().enumerate() {
                cumulative += f64::from(ev) / total;
                if cumulative >= f64::from(top_p) {
                    cutoff = i + 1;
                    break;
                }
            }
            indexed.truncate(cutoff);
        }
    }

    // Softmax over the filtered set
    let max_val = indexed.first().map_or(0.0, |(_, v)| *v);
    let weight = |v: f32| f64::from((v - max_val).exp());
    let exp_sum: f64 = indexed.iter().map(|&(_, v)| weight(v)).sum();
    let probs: Vec<(usize, f64)> = indexed
        .iter()
        .map(|&(i, v)| (i, weight(v) / exp_sum))
        .collect();

    // Inverse-CDF draw from the categorical distribution
    let mut cumulative = 0.0f64;
    for &(idx, prob) in &probs {
        cumulative += prob;
        if cumulative >= f64::from(r) {
            return idx as u32;
        }
    }

    probs.last().map_or(0, |(idx, _)| *idx as u32)
}

#[cfg(test)]
#[path = "sampling_seeded_draw_tests.rs"]
mod seeded_draw_tests;

#[cfg(test)]
#[path = "sampling_tiny_temperature_tests.rs"]
mod tiny_temperature_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn argmax_case_table() {
        assert_eq!(argmax(&[]), 0, "empty");
        assert_eq!(argmax(&[0.5]), 0);
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1, "all negative");
        assert_eq!(argmax(&[2.0, 1.0, 2.0]), 2, "a tie keeps the LAST maximum");
    }

    #[test]
    fn is_stop_case_table() {
        assert!(is_stop(151_645, &[151_643, 151_645]));
        assert!(!is_stop(7, &[151_643, 151_645]));
        assert!(!is_stop(0, &[]), "no stop list, nothing stops");
    }

    #[test]
    fn is_greedy_case_table() {
        assert!(is_greedy(0.0, 0));
        assert!(is_greedy(0.0, 40));
        assert!(is_greedy(0.8, 1));
        assert!(
            !is_greedy(0.8, 0),
            "top_k 0 disables the filter and samples"
        );
        assert!(!is_greedy(0.8, 40));
    }

    /// `r` walks the CDF: the first survivor at r = 0, the last near 1.
    #[test]
    fn draw_walks_the_cdf_of_the_filtered_distribution() {
        let logits = [0.0_f32, 3.0, 1.0, 2.0];
        assert_eq!(
            draw(&logits, 1.0, 0, 1.0, 0.0),
            1,
            "r = 0 takes the top logit"
        );
        assert_eq!(
            draw(&logits, 1.0, 0, 1.0, 0.999_999),
            0,
            "r -> 1 reaches the tail"
        );
        assert_eq!(
            draw(&logits, 1.0, 2, 1.0, 0.999_999),
            3,
            "top_k 2 cuts the tail"
        );
    }

    #[test]
    fn draw_seeded_is_reproducible_and_seed_sensitive() {
        let logits = [1.0_f32, 0.9, 1.1, 0.95, 1.05];
        let run = |seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            (0..32)
                .map(|_| draw_seeded(&logits, 1.0, 0, 1.0, &mut rng))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(3), run(3));
        assert_ne!(run(3), run(4));
    }

    /// What [`draw`] did before it selected the best `top_k`: sort everything, then cut.
    fn sort_all_then_cut(logits: &[f32], temperature: f32, top_k: usize) -> Vec<(usize, f32)> {
        let scaled: Vec<f32> = logits.iter().map(|&x| x / temperature).collect();
        let mut indexed: Vec<(usize, f32)> = scaled.iter().copied().enumerate().collect();
        indexed.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        if top_k > 0 && top_k < indexed.len() {
            indexed.truncate(top_k);
        }
        indexed
    }

    #[test]
    fn selecting_the_top_k_equals_sorting_everything() {
        let mut rng = StdRng::seed_from_u64(7);
        let specials = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            f32::MAX,
        ];
        for case in 0..600_usize {
            let len: usize = [0, 1, 2, 3, 39, 40, 41, 500][case % 8];
            // Few distinct values, so most of the cut falls inside a run of ties.
            let distinct = [1, 3, 1000][case / 8 % 3];
            let mut logits: Vec<f32> = (0..len)
                .map(|_| match rng.random_range(0..12) {
                    0 if case % 5 != 0 => specials[rng.random_range(0..specials.len())],
                    _ => rng.random_range(0..distinct) as f32 * 0.25 - 2.0,
                })
                .collect();
            match case % 7 {
                0 => logits.sort_by(f32::total_cmp),
                1 => logits.sort_by(|a, b| b.total_cmp(a)),
                _ => {},
            }
            for temperature in [0.7, 1.0, -1.0] {
                let quarter = len / TOP_K_SELECT_MAX_SHARE;
                let (below, all_but_one) = (quarter.saturating_sub(1), len.saturating_sub(1));
                for top_k in [0, 1, 2, 40, below, quarter, all_but_one, len, len + 1] {
                    let want = sort_all_then_cut(&logits, temperature, top_k);
                    let mut got: Vec<(usize, f32)> = logits
                        .iter()
                        .map(|&x| x / temperature)
                        .enumerate()
                        .collect();
                    sort_best_first(&mut got, top_k);
                    if top_k > 0 {
                        got.truncate(top_k); // as `draw` does
                    }
                    let bits = |v: &[(usize, f32)]| -> Vec<(usize, u32)> {
                        v.iter().map(|(i, x)| (*i, x.to_bits())).collect()
                    };
                    assert_eq!(bits(&got), bits(&want), "len {len} top_k {top_k}");
                }
            }
        }
    }

    /// A NaN logit used to be "equal" to every other: the sort panicked on long lists
    /// ("does not correctly implement a total order") and could return a NaN token on
    /// short ones. Now the draw is the one from the same logits without those tokens.
    #[test]
    fn falsify_sa_015_draws_as_if_the_nan_tokens_were_not_there() {
        let mut rng = StdRng::seed_from_u64(26);
        for case in 0..2000_usize {
            let len: usize = [1, 2, 3, 15, 40, 60, 500, 3000][case % 8];
            let share = [0.01, 0.1, 0.5][case % 3];
            let logits: Vec<f32> = (0..len)
                .map(|_| {
                    if rng.random::<f32>() < share {
                        f32::NAN
                    } else {
                        // Coarse, so that values repeat.
                        rng.random_range(0..200) as f32 * 0.05
                    }
                })
                .collect();
            let kept: Vec<usize> = (0..len).filter(|&i| !logits[i].is_nan()).collect();
            let without: Vec<f32> = kept.iter().map(|&i| logits[i]).collect();
            for (top_k, top_p) in [(0, 1.0), (1, 1.0), (40, 1.0), (40, 0.9), (0, 0.5)] {
                let r = rng.random();
                let got = draw(&logits, 0.7, top_k, top_p, r) as usize;
                let want = draw(&without, 0.7, top_k, top_p, r) as usize;
                assert_eq!(
                    got,
                    kept.get(want).copied().unwrap_or(0),
                    "len {len} k {top_k}"
                );
            }
        }
        assert_eq!(draw(&[f32::NAN; 5], 1.0, 0, 1.0, 0.5), 0);
        // `[NaN, 1, 2]` used to keep the NaN in front of the list.
        assert_eq!(draw(&[f32::NAN, 1.0, 2.0], 1.0, 1, 1.0, 0.5), 2);
    }
}
