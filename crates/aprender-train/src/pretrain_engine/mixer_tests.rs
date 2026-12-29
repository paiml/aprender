use std::collections::BTreeMap;

use tempfile::TempDir;

use super::super::aprtok::{AprtokShard, TokenDtype};
use super::super::aprtok_writer::write_aprtok;
use super::*;

#[test]
fn pv_pretrain_001_mixer_stop_resume_bitwise_identical() {
    let dir = TempDir::new().unwrap();
    let vh = *blake3::hash(b"vocab-v1").as_bytes();
    let web_path = dir.path().join("web.aprtok");
    let code_path = dir.path().join("code.aprtok");
    let web_toks: Vec<u32> = (0..128).map(|i| 10 + i).collect();
    let code_toks: Vec<u32> = (0..96).map(|i| 500 + i).collect();
    write_aprtok(&web_path, TokenDtype::U16, vh, &web_toks, &[0, 40, 80]).unwrap();
    write_aprtok(&code_path, TokenDtype::U16, vh, &code_toks, &[0, 48]).unwrap();

    let make_loader = || {
        let mut mix = BTreeMap::new();
        mix.insert("web".into(), 0.6);
        mix.insert("code".into(), 0.4);
        let stage = StageSpec { name: "s1".into(), tokens: 1000, mixture: mix };
        StageMixerLoader::new(
            vec![
                DomainShardSet {
                    domain: "web".into(),
                    shards: vec![AprtokShard::open(&web_path).unwrap()],
                },
                DomainShardSet {
                    domain: "code".into(),
                    shards: vec![AprtokShard::open(&code_path).unwrap()],
                },
            ],
            vec![stage],
            8,
            16,
            1337,
        )
        .unwrap()
    };

    let mut continuous = make_loader();
    let mut split = make_loader();
    for _ in 0..3 {
        assert_eq!(continuous.next_batch().unwrap(), split.next_batch().unwrap());
    }
    let saved_cursor = split.cursor();
    let mut resumed = make_loader();
    resumed.seek_cursor(saved_cursor).unwrap();
    for _ in 0..5 {
        assert_eq!(continuous.next_batch().unwrap(), resumed.next_batch().unwrap());
    }
}

fn masked_self_attention_loss_at(x: &[Vec<f64>], doc_ids: &[u32], target_t: usize) -> f64 {
    let seq_len = x.len();
    let d = x[0].len();
    let mut scores = vec![f64::NEG_INFINITY; seq_len];
    let mut max_s = f64::NEG_INFINITY;
    for k in 0..seq_len {
        if can_attend(doc_ids, target_t, k) {
            let dot: f64 = (0..d).map(|j| x[target_t][j] * x[k][j]).sum();
            let s = dot / (d as f64).sqrt();
            scores[k] = s;
            if s > max_s {
                max_s = s;
            }
        }
    }
    let exps: Vec<f64> =
        scores.iter().map(|&s| if s.is_finite() { (s - max_s).exp() } else { 0.0 }).collect();
    let denom: f64 = exps.iter().sum();
    let mut out = vec![0.0_f64; d];
    for k in 0..seq_len {
        let w = exps[k] / denom;
        for j in 0..d {
            out[j] += w * x[k][j];
        }
    }
    out.iter().map(|v| v * v).sum()
}

#[test]
fn pv_pretrain_002_causal_and_cross_doc_zero_gradient_leakage() {
    let doc_ids = [0u32, 0, 0, 1, 1, 1];
    let base_x: Vec<Vec<f64>> =
        (0..6).map(|t| (0..4).map(|j| ((t * 7 + j * 3 + 1) as f64) * 0.13).collect()).collect();
    let eps = 1.0e-5;
    for q in 0..doc_ids.len() {
        let base_loss = masked_self_attention_loss_at(&base_x, &doc_ids, q);
        for k in 0..doc_ids.len() {
            if !can_attend(&doc_ids, q, k) {
                let mut perturbed = base_x.clone();
                perturbed[k][0] += eps;
                let diff = (masked_self_attention_loss_at(&perturbed, &doc_ids, q) - base_loss)
                    .abs()
                    / eps;
                assert_eq!(diff, 0.0, "non-zero leakage from k={k} to q={q}");
            }
        }
    }
}

#[test]
fn rejects_duplicate_domains_and_marks_cross_doc_targets() {
    let dir = TempDir::new().unwrap();
    let vh = *blake3::hash(b"vocab-v2").as_bytes();
    let p1 = dir.path().join("s1.aprtok");
    write_aprtok(&p1, TokenDtype::U16, vh, &(0..32).collect::<Vec<u32>>(), &[0, 4, 8, 16]).unwrap();

    let mut mix = BTreeMap::new();
    mix.insert("web".into(), 1.0);
    let stage = StageSpec { name: "s1".into(), tokens: 100, mixture: mix };

    let dup = StageMixerLoader::new(
        vec![
            DomainShardSet { domain: "web".into(), shards: vec![AprtokShard::open(&p1).unwrap()] },
            DomainShardSet { domain: "web".into(), shards: vec![AprtokShard::open(&p1).unwrap()] },
        ],
        vec![stage.clone()],
        8,
        8,
        1,
    );
    assert!(dup.is_err());

    let mut loader = StageMixerLoader::new(
        vec![DomainShardSet {
            domain: "web".into(),
            shards: vec![AprtokShard::open(&p1).unwrap()],
        }],
        vec![stage],
        8,
        8,
        1,
    )
    .unwrap();
    let batch = loader.next_batch().unwrap();
    assert!(!batch.target_valid[3]);
    assert!(batch.target_valid[0]);
}

#[test]
fn cumulative_stage_budget_wrap_around_doc_id_and_empty_mixture_rejected() {
    let dir = TempDir::new().unwrap();
    let vh = *blake3::hash(b"vocab-v3").as_bytes();
    let p = dir.path().join("single_doc.aprtok");
    write_aprtok(&p, TokenDtype::U16, vh, &(0..10).collect::<Vec<u32>>(), &[0]).unwrap();

    // Empty stage mixture rejected
    let bad_stage = StageSpec { name: "empty".into(), tokens: 16, mixture: BTreeMap::new() };
    assert!(StageMixerLoader::new(
        vec![DomainShardSet { domain: "w".into(), shards: vec![AprtokShard::open(&p).unwrap()] }],
        vec![bad_stage],
        8,
        8,
        1,
    )
    .is_err());

    // 3-stage curriculum: stage 0 = 16, stage 1 = 16, stage 2 = 16
    let mut mix = BTreeMap::new();
    mix.insert("w".into(), 1.0);
    let stages = vec![
        StageSpec { name: "s0".into(), tokens: 16, mixture: mix.clone() },
        StageSpec { name: "s1".into(), tokens: 16, mixture: mix.clone() },
        StageSpec { name: "s2".into(), tokens: 16, mixture: mix },
    ];
    let mut loader = StageMixerLoader::new(
        vec![DomainShardSet { domain: "w".into(), shards: vec![AprtokShard::open(&p).unwrap()] }],
        stages,
        8,
        8,
        1,
    )
    .unwrap();
    assert_eq!(loader.next_batch().unwrap().cursor_after.stage_idx, 0);
    let b2 = loader.next_batch().unwrap();
    assert_eq!(b2.cursor_after.stage_idx, 1);
    // Batch 2 started at linear=8 on usable=9, so offset 0 is idx=8 and offset 1 wraps to idx=0
    assert_ne!(b2.doc_ids[0], b2.doc_ids[1]);
    // Batch 3 is inside stage 1 (linear=24 < 32), must NOT skip straight to stage 2!
    assert_eq!(loader.next_batch().unwrap().cursor_after.stage_idx, 1);
    // Batch 4 reaches linear=32 -> advances to stage 2
    assert_eq!(loader.next_batch().unwrap().cursor_after.stage_idx, 2);
}
