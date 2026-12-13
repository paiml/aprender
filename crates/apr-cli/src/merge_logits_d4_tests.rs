//! Issue #8635 D4: merged LoRA logits must equal unmerged adapter logits.
//!
//! The CLI merge (`apr finetune --merge`) folds each adapter pair into its base
//! tensor with `entrenar_lora::MergeEngine::merge`. Training keeps the adapter
//! live and computes `W x + scale * B (A x)` in `entrenar::lora::LoRALayer`.
//! This harness runs both paths on one small two-projection model built here
//! and compares the logits. It does not write an `.apr` file or run realizar,
//! so it does not cover the writer or the inference engine.

use entrenar::lora::LoRALayer;
use entrenar::Tensor;
use entrenar_lora::MergeEngine;

const D_IN: usize = 8;
const D_HIDDEN: usize = 6;
const VOCAB: usize = 5;
const RANK: usize = 2;
const ALPHA: f32 = 4.0;
const PROMPTS: usize = 3;

/// Tolerance factor in units of `f32::EPSILON`, scaled by `1 + max|logit|`.
///
/// This is an a-priori bound, not a measured value. The unmerged path sums
/// `D_IN` products for `W x` and `RANK` products for `B (A x)`. The merged path
/// rounds each merged weight once, so it differs from the unmerged sums only by
/// reassociation and one rounding per weight. For these magnitudes (weights and
/// adapter factors below 1, inputs below 1) that error is a few times
/// `(D_IN + RANK + D_HIDDEN) * EPSILON` per output, and it passes through two
/// stacked projections. 64 is a generous constant for that count. The test
/// prints the observed difference so the margin can be checked.
const TOLERANCE_FACTOR: f32 = 64.0;

/// Smallest adapter effect that counts as "the adapter changed the output".
/// Without this floor, a zero adapter would pass the equality check trivially.
const MIN_ADAPTER_EFFECT: f32 = 1e-3;

/// One frozen projection plus its adapter, in the PEFT row-major layout:
/// `base` is `[d_out, d_in]`, `lora_a` is `[rank, d_in]`, `lora_b` is `[d_out, rank]`.
struct Projection {
    d_out: usize,
    d_in: usize,
    base: Vec<f32>,
    lora_a: Vec<f32>,
    lora_b: Vec<f32>,
}

impl Projection {
    fn new(d_out: usize, d_in: usize, seed: usize) -> Self {
        let base = (0..d_out * d_in)
            .map(|i| (((i * seed + 3) % 13) as f32 - 6.0) * 0.05)
            .collect();
        let lora_a = (0..RANK * d_in)
            .map(|i| (((i * seed + 1) % 5) as f32 - 2.0) * 0.1)
            .collect();
        let lora_b = (0..d_out * RANK)
            .map(|i| (((i * seed + 2) % 7) as f32 - 3.0) * 0.2)
            .collect();
        Self {
            d_out,
            d_in,
            base,
            lora_a,
            lora_b,
        }
    }

    /// Training-side layer with the adapter live (`with_adapter`), or disabled
    /// by leaving B at its zero initialisation so the output is the base alone.
    fn live(&self, with_adapter: bool) -> LoRALayer {
        let base = Tensor::from_vec(self.base.clone(), false);
        let mut layer = LoRALayer::new(base, self.d_out, self.d_in, RANK, ALPHA);
        if with_adapter {
            load(layer.lora_a_mut(), &self.lora_a);
            load(layer.lora_b_mut(), &self.lora_b);
        }
        layer
    }

    /// Frozen layer whose base is the weight the CLI merge produces.
    fn merged(&self) -> LoRALayer {
        let engine = MergeEngine::new();
        let w = engine.merge(&self.base, &self.lora_a, &self.lora_b, ALPHA, RANK as u32);
        LoRALayer::new(
            Tensor::from_vec(w, false),
            self.d_out,
            self.d_in,
            RANK,
            ALPHA,
        )
    }
}

/// Copy `src` into an existing tensor element by element.
fn load(dst: &mut Tensor, src: &[f32]) {
    for (d, s) in dst.data_mut().iter_mut().zip(src) {
        *d = *s;
    }
}

/// Deterministic prompt `p`: a fixed-length vector of bounded values.
fn prompt(p: usize) -> Vec<f32> {
    (0..D_IN)
        .map(|j| ((p * D_IN + j) as f32 * 0.37).sin() * 0.5)
        .collect()
}

/// Run the projections in sequence (linear, so no activation is needed) and
/// return the output of the last one as logits.
fn logits(layers: &[LoRALayer], x: &[f32]) -> Vec<f32> {
    let mut h = Tensor::from_vec(x.to_vec(), false);
    for layer in layers {
        h = layer.forward(&h);
    }
    h.data().iter().copied().collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn merged_logits_equal_unmerged_adapter_logits() {
    let model = [
        Projection::new(D_HIDDEN, D_IN, 3),
        Projection::new(VOCAB, D_HIDDEN, 5),
    ];
    let unmerged: Vec<LoRALayer> = model.iter().map(|p| p.live(true)).collect();
    let base_only: Vec<LoRALayer> = model.iter().map(|p| p.live(false)).collect();
    let merged: Vec<LoRALayer> = model.iter().map(Projection::merged).collect();
    // In-process `LoRALayer::merge()` as well, so the training-side merge is checked too.
    let in_place: Vec<LoRALayer> = model
        .iter()
        .map(|p| {
            let mut layer = p.live(true);
            layer.merge();
            layer
        })
        .collect();

    for p in 0..PROMPTS {
        let x = prompt(p);
        let u = logits(&unmerged, &x);
        let base = logits(&base_only, &x);
        let m = logits(&merged, &x);
        let ip = logits(&in_place, &x);

        let mag = u.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
        let tol = TOLERANCE_FACTOR * f32::EPSILON * (1.0 + mag);
        let merge_diff = max_abs_diff(&u, &m).max(max_abs_diff(&u, &ip));
        let effect = max_abs_diff(&u, &base);

        println!(
            "D4 prompt {p}: max|merged - unmerged| = {merge_diff:.3e} (tol {tol:.3e}), \
             max|unmerged - base| = {effect:.3e}"
        );
        assert!(
            effect > MIN_ADAPTER_EFFECT,
            "prompt {p}: adapter did not change the logits (effect {effect:.3e}); \
             the equality check would be vacuous"
        );
        assert!(
            merge_diff <= tol,
            "prompt {p}: merged logits differ from unmerged by {merge_diff:.3e} > tol {tol:.3e}"
        );
    }
}
