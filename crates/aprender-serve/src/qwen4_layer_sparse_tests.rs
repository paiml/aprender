//! QSA with more tokens than the indexer budget, so blocks are dropped. Expected
//! values: hand-derived rows, and `Ref::keep`, an `f64` reading of `build_qsa_sel` in
//! llama.cpp @ 0a59041a37 that calls none of the ops under test.

use super::*;
use crate::qwen4_exp_attn::indexer_select;

impl Ref<'_> {
    /// Tokens query `t` may attend to, and the score gap between the worst kept and
    /// the best dropped block (infinite when nothing is dropped).
    pub(super) fn keep(&self, xs: &[Vec<f64>], t: usize) -> (Vec<bool>, f64) {
        let (s, bug) = (self.0.cfg.attn.indexer, self.1);
        let (d, r, nb) = (s.head_dim, s.ratio, (t + 1) / s.ratio);
        let rows = |j: usize| lin(self.w("iqk"), &xs[j]);
        let q: Vec<Vec<f64>> = (0..s.n_heads)
            .map(|hd| {
                let mut v = rms(&rows(t)[hd * d..(hd + 1) * d], self.w("iqn"));
                self.rope(&mut v, t);
                v
            })
            .collect();
        let score = |b: usize| -> f64 {
            let n = if bug == "first_key" { 1 } else { r };
            let keys: Vec<Vec<f64>> = (b * r..b * r + n)
                .map(|j| rows(j)[s.n_heads * d..].to_vec())
                .collect();
            let mean: Vec<f64> = (0..d)
                .map(|i| keys.iter().map(|k| k[i]).sum::<f64>() / n as f64)
                .collect();
            let mut k = rms(&mean, self.w("ikn"));
            self.rope(&mut k, b * r + if bug == "last_pos" { r - 1 } else { 0 });
            q.iter()
                .map(|q| q.iter().zip(&k).map(|(a, b)| a * b).sum::<f64>())
                .map(|v| if bug == "no_rectify" { v } else { v.max(0.0) })
                .sum::<f64>()
                / (d as f64).sqrt()
        };
        let mut blocks: Vec<(f64, usize)> = (0..nb).map(|b| (score(b), b)).collect();
        blocks.sort_by(|a, b| b.0.total_cmp(&a.0));
        if bug == "lowest" {
            blocks.reverse();
        }
        let n = if bug == "dense" { nb } else { s.budget / r }.min(nb);
        let gap = if n < nb {
            blocks[n - 1].0 - blocks[n].0
        } else {
            f64::INFINITY
        };
        let keep = |j: usize| {
            let tail = j >= nb * r && (bug != "no_tail" || j == t);
            tail || blocks[..n].iter().any(|b| b.1 == j / r)
        };
        ((0..=t).map(keep).collect(), gap)
    }
}

/// 32 tokens against a budget of 8 in blocks of 4.
fn sparse() -> (Fx, Vec<Vec<f32>>) {
    let mut cfg = config(4, [2, 4, 3, 2, 3], [2, 1, 6, 4]);
    (cfg.attn.indexer.budget, cfg.attn.indexer.ratio) = (8, 4);
    // The seed is searched for, from the reference alone: every dropped block loses by
    // a clear margin (most seeds have blocks that all score 0, an ambiguous tie).
    let seed = |t: u64| (6484 * 32 + t + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = |t| lcg(8, &mut seed(t), 0.2, 1.0);
    (Fx::new(cfg, 1.0), (0..32).map(x).collect())
}

fn step_all(fx: &Fx, xs: &[Vec<f32>]) -> Vec<f32> {
    let w = fx.weights(true);
    let mut st = LayerState::cold(&fx.cfg, &w.mixer);
    let step = |x: &Vec<f32>| layer_step(&fx.cfg, &w, &mut st, x).expect("step");
    xs.iter().flat_map(step).collect()
}

#[test]
fn qwen4_layer_sparse_selection_matches_the_graph_reading() {
    let (fx, xs) = sparse();
    let (r, got) = (Ref(&fx, ""), step_all(&fx, &xs));
    // The fixture really drops blocks, and no drop is a near tie.
    let mixed: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| x.iter().map(|v| f64::from(*v)).collect::<Vec<_>>())
        .map(|x| r.mix(["a_norm", "a_di", "a_up"], &x).0)
        .collect();
    let rows: Vec<_> = (0..xs.len()).map(|t| r.keep(&mixed, t)).collect();
    let dropping = rows.iter().filter(|(k, _)| k.contains(&false)).count();
    assert_eq!(dropping, 21, "every query from token 11 on drops a block");
    assert!(rows.iter().all(|(_, gap)| *gap > 0.1), "near tie");
    assert!(
        rows.iter().any(|(k, _)| k.last() == Some(&false)),
        "some query drops its own block"
    );

    let want = r.run_on(true, &xs);
    let p = evaluate_per_op_parity(&[("qsa", &want, &got)], &QWEN4_CPU_OP_VS_GOLDEN);
    let p = p.expect("finite");
    assert!(p.passed(), "{p:?}");
    for bug in [
        "dense",
        "lowest",
        "no_tail",
        "first_key",
        "last_pos",
        "no_rectify",
    ] {
        let m = compute_layer_parity(&Ref(&fx, bug).run_on(true, &xs), &got).expect("finite");
        assert!(m.rel_l2 > 1e-2, "{bug} passed unseen: {m:?}");
    }
}

/// Identity weights and no rotation: a block's score is sqrt(2) * max(0, cos(angle
/// between the query token and the block's mean)). Blocks of 2, budget 4 = two blocks.
#[test]
fn qwen4_layer_sparse_selection_matches_hand_derived_rows() {
    let hidden: Vec<f32> = [
        [5.0, 0.0],
        [-3.0, 4.0], // block A, mean (1, 2)
        [3.0, 0.0],
        [-1.0, 2.0], // block B, mean (1, 1)
        [-3.0, 0.0],
        [-3.0, 0.0], // block C, mean (-3, 0)
        [2.0, 0.0],
        [2.0, 2.0], // block D, mean (2, 1)
        [1.0, 0.0], // tail
    ]
    .concat();
    let p = IndexerParams {
        qk_proj: &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        q_norm: &[0.0; 2],
        k_norm: &[0.0; 2],
    };
    let s = IndexerShape {
        hidden: 2,
        n_heads: 1,
        head_dim: 2,
        budget: 4,
        ratio: 2,
        eps: 1e-6,
    };
    let visible: Vec<bool> = (0..81).map(|i| i % 9 <= i / 9).collect();
    let mask = indexer_select(&p, &s, &hidden, &[1.0; 18], &[0.0; 18], &visible).expect("mask");
    for (t, want) in [
        (4, "AABBx...."), // two blocks fit the budget; token 4 is the tail
        (5, "AA..CC..."), // C faces the query; A and B both score 0: exact tie, A wins
        (6, "AABB..x.."), // cos A 0.447, B 0.707, C 0; token 6 is the tail
        (7, "AABB....."), // B 1; A and D both 0.949: exact tie, A wins, own block dropped
        (8, "..BB..DDx"), // D 0.894, B 0.707, A 0.447, C 0; tail kept beyond the budget
    ] {
        let got: Vec<bool> = mask[t * 9..(t + 1) * 9].to_vec();
        let want: Vec<bool> = want.chars().map(|c| c != '.').collect();
        assert_eq!(got, want, "query {t}");
    }
}
