//! FALSIFY-SA-012: `draw` is the function `ProvableContracts/Theorems/Sampling/SeededDraw.lean`
//! speaks about. The model is written out here in 64 bits and compared with it.
use super::{draw, sort_best_first};
use crate::lean_cases::rows;

/// Where the 32-bit sums of `draw` and the model may differ, the test does not look.
const CLOSE: f64 = 1e-4;

/// The temperature, `top_k` and `top_p` of a draw.
type Options = (f32, usize, f32);

/// `probs` of the Lean file. The largest logit is taken off first, which changes no probability.
fn probs(temperature: f32, tokens: &[(u32, f64)]) -> Vec<(u32, f64)> {
    let weight = |x: f64| ((x - tokens[0].1) / f64::from(temperature)).exp();
    let sum: f64 = tokens.iter().map(|t| weight(t.1)).sum();
    tokens.iter().map(|t| (t.0, weight(t.1) / sum)).collect()
}

/// `cut`: how many tokens top-p keeps. `None` if rounding decides it.
fn cut(probs: &[(u32, f64)], top_p: f64) -> Option<usize> {
    let mut sum = 0.0;
    for (i, prob) in probs.iter().enumerate() {
        sum += prob.1;
        if (sum - top_p).abs() < CLOSE {
            return None;
        }
        if sum > top_p {
            return Some(i + 1);
        }
    }
    Some(probs.len())
}

/// `kept`: top-k, then top-p.
fn kept(logits: &[f32], (temperature, top_k, top_p): Options) -> Option<Vec<(u32, f64)>> {
    let mut tokens: Vec<(u32, f64)> = (0..).zip(logits.iter().map(|&x| f64::from(x))).collect();
    tokens.sort_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 {
        tokens.truncate(top_k);
    }
    if top_p > 0.0 && top_p < 1.0 {
        let count = cut(&probs(temperature, &tokens), f64::from(top_p))?;
        tokens.truncate(count);
    }
    Some(tokens)
}

/// Both ends and the middle of the part of each kept token draw that token. How many draws it took.
fn check(logits: &[f32], options: Options, tokens: &[(u32, f64)]) -> usize {
    let (temperature, top_k, top_p) = options;
    let at = |r: f64| draw(logits, temperature, top_k, top_p, r as f32);
    assert_eq!(at(0.0), tokens[0].0, "r = 0 draws the first token");
    let last = tokens[tokens.len() - 1].0;
    assert_eq!(at(2.0), last, "past the end the last token");
    let (mut start, mut draws) = (0.0, 0);
    for (token, prob) in probs(temperature, tokens) {
        let end = start + prob;
        if prob > 3.0 * CLOSE {
            for r in [start + CLOSE, (start + end) / 2.0, end - CLOSE] {
                assert_eq!(at(r), token, "{logits:?} {options:?} r {r}");
                draws += 1;
            }
        }
        start = end;
    }
    assert!((start - 1.0).abs() < 1e-9, "the parts fill the line");
    draws
}

/// Every temperature with every top-k and every top-p, for a list of `size` logits.
fn options(size: usize) -> Vec<Options> {
    let top = |t: f32, k: usize| [0.0_f32, 0.05, 0.5, 0.9, 1.0].map(|p| (t, k, p));
    let ks = |t: f32| [0, 1, 3, size, size + 5].map(|k| top(t, k)).concat();
    [0.3_f32, 1.0, 2.5].map(ks).concat()
}

/// A token is drawn exactly when `r` lies in its part of the line, and its part is as long as its
/// probability among the kept tokens.
#[test]
fn falsify_sa_012_a_token_is_drawn_in_its_own_part_of_the_line() {
    let mut state = 12_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let (mut cases, mut draws) = (0, 0);
    // `draw` sorts everything, or selects first where top_k is below a quarter of the size: 1 and 3
    // are, from sizes 8 and 16 on. Steps of a quarter of a logit: ties at the edge are common.
    for size in (1..=24_usize).chain([64, 200]) {
        let logits: Vec<f32> = (0..size)
            .map(|_| (next() % 40) as f32 / 4.0 - 5.0)
            .collect();
        for options in options(size) {
            if let Some(tokens) = kept(&logits, options) {
                cases += 1;
                draws += check(&logits, options, &tokens);
            }
        }
    }
    assert!(
        cases > 1900 && draws > 20_000,
        "{cases} cases, {draws} draws"
    );
}

/// Where the probabilities reach `top_p` exactly, no further token is kept. A share of a half, a
/// quarter or an eighth is exact in 32 bits.
#[test]
fn falsify_sa_012_top_p_keeps_nothing_beyond_its_exact_border() {
    for (size, top_p, kept) in [
        (2, 0.5, 1),
        (4, 0.25, 1),
        (4, 0.5, 2),
        (4, 0.75, 3),
        (8, 0.5, 4),
    ] {
        let last = draw(&vec![0.0; size], 1.0, 0, top_p, 0.99);
        assert_eq!(last + 1, kept, "{size} equal logits, top_p {top_p}");
    }
}

const DRAW: &str = include_str!(
    "../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Sampling/SeededDraw.lean"
);
const SELECT: &str = include_str!(
    "../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Sampling/TopKSelect.lean"
);

/// Each row gives the weights `exp(logit / T)`, because Lean cannot compute an exponential. The
/// logits are `T` times their logarithms, so every temperature has to draw the same token.
#[test]
fn falsify_sa_012_draw_gives_the_rows_of_the_lean_table() {
    type Row = (usize, f32, f32, Vec<(usize, f32)>, u32);
    for (top_k, top_p, r, weights, token) in rows::<Row>(DRAW, "drawCases") {
        for temperature in [0.3_f32, 1.0, 2.5] {
            let mut logits = vec![f32::NAN; weights.len()];
            for &(i, weight) in &weights {
                logits[i] = temperature * weight.ln();
            }
            let drawn = draw(&logits, temperature, top_k, top_p / 100.0, r / 100.0);
            let row = format!("{top_k} {top_p} {r} {weights:?} T {temperature}");
            assert_eq!(drawn, token, "{row}");
        }
    }
}

/// The list `draw` works on, for the rows of the table of the full sort.
#[test]
fn falsify_sa_014_the_selection_gives_the_rows_of_the_lean_table() {
    type Row = (Vec<f32>, usize, Vec<usize>);
    let mut selected = 0;
    for (logits, top_k, tokens) in rows::<Row>(SELECT, "cases") {
        let mut entries: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        sort_best_first(&mut entries, top_k);
        selected += usize::from(entries.len() < logits.len());
        entries.truncate(top_k);
        let found: Vec<usize> = entries.iter().map(|e| e.0).collect();
        assert_eq!(found, tokens, "{logits:?} top_k {top_k}");
    }
    assert!(
        selected > 2,
        "only {selected} rows go through the selection"
    );
}

/// 100000 equal logits: the token drawn at `r` is the one whose share of the row holds `r`, and
/// top-p keeps its share of them. An f32 running sum drifts by many tokens over such a row.
#[test]
fn falsify_sa_017_a_draw_from_a_long_row_lands_where_r_says() {
    const N: u32 = 100_000;
    let logits = vec![0.1f32; N as usize];
    for r in [0.25f32, 0.5, 0.9, 0.99] {
        let expected = (f64::from(r) * f64::from(N)).ceil() as u32 - 1;
        let drawn = draw(&logits, 1.0, 0, 1.0, r);
        assert!(
            drawn.abs_diff(expected) <= 1,
            "r {r}: {drawn}, not {expected}"
        );
        // r next to 1: the last token top-p keeps
        let last = draw(&logits, 1.0, 0, r, 1.0 - f32::EPSILON);
        assert!(
            last.abs_diff(expected) <= 1,
            "top_p {r}: {last}, not {expected}"
        );
    }
}

/// FALSIFY-SA-007: with top-k and top-p off the draw is that of the temperature alone.
#[test]
fn falsify_sa_007_neutral_settings_change_no_draw() {
    let logits: Vec<f32> = (0..300).map(|i| ((i * 7919) % 300) as f32 * 0.02).collect();
    let n = logits.len();
    for temperature in [0.3_f32, 1.0, 2.5] {
        for step in 0..100 {
            let r = step as f32 / 100.0;
            let alone = draw(&logits, temperature, 0, 1.0, r);
            for top_k in [0, n, n + 1, usize::MAX] {
                for top_p in [0.0_f32, -1.0, 1.0, 1.5] {
                    let got = draw(&logits, temperature, top_k, top_p, r);
                    assert_eq!(got, alone, "FALSIFIED SA-007: k {top_k}, p {top_p}, r {r}");
                }
            }
        }
    }
}
