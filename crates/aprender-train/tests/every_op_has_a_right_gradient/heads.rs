//! Rows: LoRA, classification heads, fake quantisation and the losses.

use super::*;

pub(super) fn rows(rows: &mut Vec<Row>) {
    let d = data;
    // ---- LoRA family
    rows.push(row(
        "LoRALayer::forward",
        &["lora/layer/core.rs::LoRALayer::forward"],
        vec![("x", d(4, 1.0)), ("a", d(8, 2.0)), ("b", d(6, 3.0))],
        |t| lora((&t[1], &t[2]), 3, 4).forward(&t[0]),
    ));
    rows.push(row(
        "QLoRALayer::forward",
        &["lora/qlora.rs::QLoRALayer::forward"],
        vec![("x", d(4, 1.0)), ("a", d(8, 2.0)), ("b", d(6, 3.0))],
        |t| {
            let mut q = QLoRALayer::new(Tensor::from_vec(data(12, 9.0), false), 3, 4, 2, 2.0);
            *q.lora_a_mut() = t[1].clone();
            *q.lora_b_mut() = t[2].clone();
            q.forward(&t[0])
        },
    ));
    rows.push(row(
        "DoRALayer::forward",
        &["lora/dora.rs::DoRALayer::forward"],
        vec![("x", d(4, 1.0)), ("magnitude", d(3, 2.0)), ("a", d(8, 3.0)), ("b", d(6, 4.0))],
        |t| {
            let mut l = DoRALayer::new(
                Tensor::from_vec(data(12, 9.0), false),
                3,
                4,
                2,
                2.0,
                LoRAScaling::Standard,
            );
            for (p, v) in l.trainable_params().into_iter().zip(&t[1..]) {
                *p = v.clone();
            }
            l.forward(&t[0])
        },
    ));

    // ---- finetune heads and losses
    let head_in = || vec![("hidden", d(12, 1.0)), ("weight", d(12, 2.0)), ("bias", d(3, 3.0))];
    let head = |t: &[Tensor]| {
        let mut h = ClassificationHead::new(4, 3);
        for (p, v) in h.parameters_mut().into_iter().zip(&t[1..]) {
            *p = v.clone();
        }
        h
    };
    use entrenar::finetune::classification::PoolingStrategy as P;
    rows.push(row(
        "ClassificationHead::forward",
        &["finetune/classification.rs::ClassificationHead::forward"],
        head_in(),
        move |t| head(t).forward(&t[0], 3),
    ));
    rows.push(row(
        "ClassificationHead::forward_with_pooling",
        &["finetune/classification.rs::ClassificationHead::forward_with_pooling"],
        head_in(),
        move |t| head(t).forward_with_pooling(&t[0], 3, P::Mean),
    ));
    rows.push(row(
        "ClassificationHead::mean_pool",
        &[
            "finetune/classification.rs::ClassificationHead::mean_pool",
            "finetune/classification.rs::ClassificationHead::pool",
        ],
        vec![("hidden", d(12, 1.0))],
        |t| ClassificationHead::new(4, 3).pool(&t[0], 3, P::Mean),
    ));
    rows.push(row(
        "ClassificationHead::cls_pool",
        &["finetune/classification.rs::ClassificationHead::cls_pool"],
        vec![("hidden", d(12, 1.0))],
        |t| ClassificationHead::new(4, 3).cls_pool(&t[0]),
    ));
    rows.push(row(
        "ClassificationHead::last_token_pool",
        &["finetune/classification.rs::ClassificationHead::last_token_pool"],
        vec![("hidden", d(12, 1.0))],
        |t| ClassificationHead::new(4, 3).last_token_pool(&t[0], 3),
    ));
    rows.push(row(
        "finetune::cross_entropy_loss",
        &["finetune/classification.rs::cross_entropy_loss"],
        vec![("logits", d(3, 1.0))],
        |t| cross_entropy_loss(&t[0], 1, 3),
    ));
    rows.push(row(
        "finetune::bce_with_logits_loss",
        &["finetune/classification.rs::bce_with_logits_loss"],
        vec![("logits", d(3, 1.0))],
        |t| bce_with_logits_loss(&t[0], &[1.0, 0.0, 1.0], 3),
    ));
    rows.push(row(
        "LinearProbe::forward",
        &["finetune/linear_probe.rs::LinearProbe::forward"],
        vec![("embedding", d(4, 1.0))],
        |t| LinearProbe::new(4, 3).forward(&t[0]),
    ));

    // ---- quantisation-aware
    rows.push(row(
        "fake_quantize (8 bit, straight-through)",
        &["quant/fake_quantize/ops.rs::fake_quantize"],
        vec![("x", d(6, 1.0))],
        |t| ste_checked(&t[0], fake_quantize(&t[0], 8, true)),
    ));
    rows.push(row(
        "FakeQuantize::forward",
        &[
            "quant/fake_quantize/quantize.rs::FakeQuantize::forward",
            "quant/fake_quantize/quantize.rs::FakeQuantize::forward_with_calibration",
        ],
        vec![("x", d(6, 1.0))],
        |t| ste_checked(&t[0], FakeQuantize::new(FakeQuantConfig::symmetric(8)).forward(&t[0])),
    ));

    // ---- losses (LossFn impls)
    let tg = || Tensor::from_vec(vec![0.9, -0.8, 0.7, 0.1, -0.9, 0.3], false);
    macro_rules! loss {
        ($n:expr, $c:expr, $l:expr) => {
            rows.push(row($n, &$c, vec![("pred", d(6, 1.0))], move |t| $l.forward(&t[0], &tg())))
        };
    }
    loss!("MSELoss", ["LossFn MSELoss"], MSELoss);
    loss!("L1Loss", ["LossFn L1Loss"], L1Loss);
    loss!("HuberLoss", ["LossFn HuberLoss"], HuberLoss::new(0.5));
    loss!("SmoothL1Loss", [], SmoothL1Loss::default());
    loss!("WeightedLoss", ["LossFn WeightedLoss"], WeightedLoss::new(Box::new(MSELoss), 0.3));
    rows.push(row(
        "SampleWeightedLoss::forward_weighted",
        &[
            "train/loss/weighted.rs::SampleWeightedLoss::forward_weighted",
            "LossFn SampleWeightedLoss",
        ],
        vec![("pred", d(6, 1.0))],
        move |t| {
            SampleWeightedLoss::new(Box::new(MSELoss)).forward_weighted(
                &t[0],
                &tg(),
                &[2.5, 0.4, 1.0, 0.1, 3.0, 0.7],
            )
        },
    ));
    rows.push(row(
        "CrossEntropyLoss",
        &["LossFn CrossEntropyLoss"],
        vec![("logits", d(4, 1.0))],
        |t| CrossEntropyLoss.forward(&t[0], &Tensor::from_vec(vec![0.0, 1.0, 0.0, 0.0], false)),
    ));
    rows.push(row(
        "BCEWithLogitsLoss",
        &["LossFn BCEWithLogitsLoss"],
        vec![("logits", d(4, 1.0))],
        |t| BCEWithLogitsLoss.forward(&t[0], &Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], false)),
    ));
    rows.push(row("CausalLMLoss", &["LossFn CausalLMLoss"], vec![("logits", d(15, 1.0))], |t| {
        CausalLMLoss::new(5).forward(&t[0], &Tensor::from_vec(vec![1.0, 4.0, 2.0], false))
    }));

    // a loss inside a larger expression: the gradient must carry the factor
    rows.push(row("0.1 * MSELoss", &[], vec![("pred", d(6, 1.0))], move |t| {
        scale(&MSELoss.forward(&t[0], &tg()), 0.1)
    }));
    rows.push(row("MSELoss + 0.01 * L1Loss", &[], vec![("pred", d(6, 1.0))], move |t| {
        add(&MSELoss.forward(&t[0], &tg()), &scale(&L1Loss.forward(&t[0], &tg()), 0.01))
    }));
}

/// Straight-through estimator: the promised gradient is the identity, so the finite difference
/// must be taken of the identity, not of the staircase. `x + (q - x).detach()`.
fn ste_checked(x: &Tensor, q: Tensor) -> Tensor {
    let mut out = q;
    let smooth: Vec<f32> = x.data().to_vec();
    // keep the library's graph node, replace only the values that the finite difference sees
    out.data_mut().assign(&Array1::from(smooth));
    out
}
