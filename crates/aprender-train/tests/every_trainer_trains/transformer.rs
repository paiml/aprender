//! Rows: `TransformerTrainer`, with and without LoRA.

use super::*;

// ---------------------------------------------------------------- TransformerTrainer

pub(super) fn tiny(layers: usize) -> TransformerConfig {
    let mut c = TransformerConfig::tiny();
    c.hidden_size = 16;
    c.num_attention_heads = 2;
    c.num_kv_heads = 2;
    c.intermediate_size = 32;
    c.num_hidden_layers = layers;
    c.vocab_size = 24;
    c.max_position_embeddings = 32;
    c
}
pub(super) fn base_cfg() -> TransformerTrainConfig {
    TransformerTrainConfig::new(tiny(2)).with_lr(0.01).with_use_cuda(false)
}
fn lm(seqs: &[&[u32]]) -> LMBatch {
    let v: Vec<Vec<u32>> = seqs.iter().map(|s| s.to_vec()).collect();
    LMBatch::from_sequences(&v, 0, 1)
}
pub(super) fn one() -> LMBatch {
    lm(&[&[2, 3, 4, 5, 6, 7], &[8, 9, 10, 11, 12, 13]])
}
fn weights(tr: &TransformerTrainer) -> Vec<(String, Vec<f32>)> {
    tr.model().named_parameters().into_iter().map(|(n, p)| (n, data(p))).collect()
}
fn loss_of(tr: &TransformerTrainer) -> f32 {
    tr.forward_single(&[2, 3, 4, 5, 6], &[3, 4, 5, 6, 7]).0
}

fn full_run(cfg: TransformerTrainConfig) -> (f32, f32, Vec<String>, Vec<String>) {
    let mut tr = TransformerTrainer::new(cfg);
    let before = weights(&tr);
    let l0 = loss_of(&tr);
    for _ in 0..15 {
        tr.train_batch(&one());
    }
    let l1 = loss_of(&tr);
    let (mut changed, mut same) = (vec![], vec![]);
    for ((n, a), (_, b)) in before.iter().zip(weights(&tr)) {
        if *a == b {
            same.push(n.clone());
        } else {
            changed.push(n.clone());
        }
    }
    (l0, l1, changed, same)
}

pub(super) fn transformer_full_finetune_trains_every_weight() {
    for (name, cfg) in [("plain", base_cfg()), ("checkpointing", base_cfg().with_checkpointing(2))]
    {
        let (l0, l1, changed, same) = full_run(cfg);
        println!("{name}: loss {l0} -> {l1}; changed {} unchanged {same:?}", changed.len());
        assert!(l1 < l0 * 0.5, "{name}: loss {l0} -> {l1}");
        assert!(same.is_empty(), "{name}: untrained {same:?}");
    }
}

pub(super) fn transformer_warmup_reaches_the_optimizer() {
    // warmup over 1000 steps: the first step's lr is 0, so nothing may move much
    let mut tr = TransformerTrainer::new(base_cfg().with_warmup_steps(1_000_000));
    let before = weights(&tr);
    println!("current_lr() before step = {}", tr.current_lr());
    tr.train_batch(&one());
    let moved = before
        .iter()
        .zip(weights(&tr))
        .flat_map(|((_, a), (_, b))| {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect::<Vec<_>>()
        })
        .fold(0.0_f32, f32::max);
    println!("current_lr() after step = {}; largest weight move {moved}", tr.current_lr());
    assert!(moved < 1e-4, "warmup ignored: a weight moved {moved} while lr is reported ~1e-8");
}

pub(super) fn transformer_weight_decay_and_beta2_are_used() {
    let run = |cfg: TransformerTrainConfig| {
        let mut tr = TransformerTrainer::new(cfg);
        for _ in 0..3 {
            tr.train_batch(&one());
        }
        weights(&tr)
    };
    let base = run(base_cfg());
    let wd = run(base_cfg().with_weight_decay(10.0));
    let b2 = run(base_cfg().with_beta2(0.5));
    println!(
        "weight_decay 0.01 vs 10 identical: {}; beta2 0.999 vs 0.5 identical: {}",
        base == wd,
        base == b2
    );
    assert!(base != wd, "with_weight_decay changes nothing");
    assert!(base != b2, "with_beta2 changes nothing");
}

pub(super) fn transformer_accumulation_applies_the_last_partial_window() {
    let mut tr = TransformerTrainer::new(base_cfg().with_accumulation_steps(4));
    let before = weights(&tr);
    let batches = vec![one(), one(), one()];
    let loss = tr.train_epoch(&batches);
    let changed = before != weights(&tr);
    println!("epoch of 3 batches, accumulation 4: loss {loss}, optimizer steps {}, weights changed {changed}", tr.step());
    assert!(changed, "the epoch reported loss {loss} and trained nothing");
}

pub(super) fn transformer_accumulation_equals_one_big_batch() {
    let a = lm(&[&[2, 3, 4, 5, 6, 7]]);
    let b = lm(&[&[8, 9, 10, 11, 12, 13]]);
    let mut big = TransformerTrainer::new(base_cfg());
    big.train_batch(&one());
    let mut acc = TransformerTrainer::new(base_cfg().with_accumulation_steps(2));
    acc.train_batch(&a);
    acc.train_batch(&b);
    let worst = weights(&big)
        .iter()
        .zip(weights(&acc))
        .flat_map(|((_, x), (_, y))| {
            x.iter().zip(y).map(|(p, q)| (p - q).abs()).collect::<Vec<_>>()
        })
        .fold(0.0_f32, f32::max);
    println!("accumulated vs big batch, largest weight difference {worst}");
    assert!(worst < 1e-5);
}

fn lora_cfg(targets: &[&str]) -> TransformerTrainConfig {
    base_cfg().with_lora(4, 8.0, targets.iter().map(|s| (*s).to_string()).collect())
}

pub(super) fn lora_trains_adapters_and_leaves_frozen_weights() {
    for targets in [&["q_proj", "v_proj"][..], &["attention"], &["all_linear"]] {
        let mut tr = TransformerTrainer::new(lora_cfg(targets));
        let before = weights(&tr);
        let b0: Vec<_> = tr.lora_layers().unwrap().iter().map(|l| data(l.lora_b())).collect();
        let a0: Vec<_> = tr.lora_layers().unwrap().iter().map(|l| data(l.lora_a())).collect();
        let l0 = loss_of(&tr);
        for _ in 0..15 {
            tr.train_batch(&one());
        }
        let l1 = loss_of(&tr);
        let moved: Vec<String> = before
            .iter()
            .zip(weights(&tr))
            .filter(|((_, a), (_, b))| a != b)
            .map(|((n, _), _)| n.clone())
            .collect();
        let stuck = tr
            .lora_layers()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(i, l)| data(l.lora_b()) == b0[*i] || data(l.lora_a()) == a0[*i])
            .count();
        println!("{targets:?}: loss {l0} -> {l1}; base moved {moved:?}; adapters stuck {stuck}");
        assert!(l1 < l0);
        assert_eq!(stuck, 0);
        assert!(moved.iter().all(|n| n.contains("norm")), "frozen weights moved: {moved:?}");
    }
}

/// The adapter file holds A and B only. Base model + those adapters must be the
/// model that was trained.
pub(super) fn lora_adapter_holds_everything_that_was_trained() {
    let mut tr = TransformerTrainer::new(lora_cfg(&["q_proj", "v_proj"]));
    let base = weights(&tr);
    for _ in 0..15 {
        tr.train_batch(&one());
    }
    let trained = loss_of(&tr);
    let moved: Vec<String> = base
        .iter()
        .zip(weights(&tr))
        .filter(|((_, a), (_, b))| a != b)
        .map(|((n, _), _)| n.clone())
        .collect();
    // what a user rebuilds: the base weights + the saved adapters
    let mut fresh = TransformerTrainer::new(lora_cfg(&["q_proj", "v_proj"]));
    let src = tr.lora_layers().unwrap();
    for (d, s) in fresh.lora_layers_mut().unwrap().iter_mut().zip(src) {
        *d.lora_a_mut() = s.lora_a().clone();
        *d.lora_b_mut() = s.lora_b().clone();
    }
    let rebuilt = loss_of(&fresh);
    println!("trained loss {trained}; base + saved adapters loss {rebuilt}; base weights changed: {moved:?}");
    assert!(
        (trained - rebuilt).abs() < 1e-4,
        "adapter does not reproduce the trained model: {trained} vs {rebuilt}"
    );
}

/// A single LoRA target must adapt that projection, not another one.
pub(super) fn lora_single_target_adapts_the_named_projection() {
    let mut wrong = Vec::new();
    for target in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        let mut tr = TransformerTrainer::new(lora_cfg(&[target]));
        for _ in 0..10 {
            tr.train_batch(&one());
        }
        let ids = [2_u32, 3, 4, 5, 6];
        let lora_logits = data(&tr.model().forward_with_lora(&ids, tr.lora_layers().unwrap()));
        // merge B*A*scale into each named projection by hand, then plain forward
        let diff = |name: &str| {
            let mut m = TransformerTrainer::new(lora_cfg(&[target]));
            for (p, (_, w)) in m
                .model_mut()
                .parameters_mut()
                .into_iter()
                .zip(tr.model().parameters().iter().map(|p| (String::new(), data(p))))
            {
                p.data_mut().assign(&ndarray::Array1::from(w));
            }
            for (i, l) in tr.lora_layers().unwrap().iter().enumerate() {
                let attn = &mut m.model_mut().layers[i].self_attn;
                let w = match name {
                    "q_proj" => &mut attn.w_q,
                    "k_proj" => &mut attn.w_k,
                    "v_proj" => &mut attn.w_v,
                    _ => &mut attn.w_o,
                };
                let (a, b, r) = (data(l.lora_a()), data(l.lora_b()), l.rank());
                let d_in = a.len() / r;
                let d_out = b.len() / r;
                let wd = w.data_mut();
                for o in 0..d_out {
                    for j in 0..d_in {
                        let s: f32 = (0..r).map(|k| b[o * r + k] * a[k * d_in + j]).sum();
                        wd[o * d_in + j] += l.scale() * s;
                    }
                }
            }
            data(&m.model().forward(&ids))
                .iter()
                .zip(&lora_logits)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };
        let all: Vec<(&str, f32)> =
            ["q_proj", "k_proj", "v_proj", "o_proj"].iter().map(|n| (*n, diff(n))).collect();
        println!("target {target}: max logit difference when merged into {all:?}");
        let named = all.iter().find(|(n, _)| *n == target).unwrap().1;
        if named >= 1e-3 {
            wrong.push(target);
        }
    }
    assert!(wrong.is_empty(), "adapter not applied to the projection asked for: {wrong:?}");
}

// ---------------------------------------------------------------- reported loss

/// The loss an epoch reports (and `apr train` prints with its perplexity) is the
/// loss of the data, whatever the accumulation.
pub(super) fn transformer_reported_loss_does_not_depend_on_accumulation() {
    let batches = vec![one(), one(), one(), one()];
    let report = |accum: usize| {
        let mut tr =
            TransformerTrainer::new(base_cfg().with_lr(1e-9).with_accumulation_steps(accum));
        tr.train_epoch(&batches)
    };
    let (a, b) = (report(1), report(4));
    println!("train_epoch loss: accumulation 1 -> {a}; accumulation 4 -> {b}");
    assert!((a - b).abs() < 1e-3, "reported loss {b} with accumulation 4, {a} without");
}
