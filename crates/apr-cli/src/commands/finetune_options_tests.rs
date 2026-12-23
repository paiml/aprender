//! `apr finetune` uses the options it is given, or refuses them by name (#6532).

use super::{resolve_run_config, run, FinetuneMethod, Method};
use crate::error::Result;
use clap::Parser;
use std::path::{Path, PathBuf};

/// A one-layer llama APR with a sibling character tokenizer.
fn tiny_model(dir: &Path) -> PathBuf {
    let mut w = aprender::serialization::apr::AprWriter::new();
    for (key, value) in [
        ("hidden_size", 32),
        ("num_layers", 1),
        ("num_hidden_layers", 1),
        ("num_heads", 4),
        ("num_attention_heads", 4),
        ("num_kv_heads", 4),
        ("num_key_value_heads", 4),
        ("vocab_size", 128),
        ("intermediate_size", 64),
        ("max_position_embeddings", 128),
    ] {
        w.set_metadata(key, serde_json::json!(value));
    }
    w.set_metadata("architecture", serde_json::json!("llama"));
    w.set_metadata("model_type", serde_json::json!("llama"));
    let mut add = |name: &str, shape: Vec<usize>| {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0)
            .collect();
        w.add_tensor_f32(name, shape, &data);
    };
    add("model.embed_tokens.weight", vec![128, 32]);
    add("lm_head.weight", vec![128, 32]);
    add("model.norm.weight", vec![32]);
    for (name, shape) in [
        ("self_attn.q_proj", vec![32, 32]),
        ("self_attn.k_proj", vec![32, 32]),
        ("self_attn.v_proj", vec![32, 32]),
        ("self_attn.o_proj", vec![32, 32]),
        ("mlp.gate_proj", vec![64, 32]),
        ("mlp.up_proj", vec![64, 32]),
        ("mlp.down_proj", vec![32, 64]),
        ("input_layernorm", vec![32]),
        ("post_attention_layernorm", vec![32]),
    ] {
        add(&format!("model.layers.0.{name}.weight"), shape);
    }
    let path = dir.join("m.apr");
    std::fs::write(&path, w.to_bytes().expect("apr bytes")).expect("write model");
    let chars = (' '..='~')
        .map(String::from)
        .chain(["\u{120}".into(), "\u{10a}".into()]);
    let vocab: serde_json::Map<String, serde_json::Value> = chars
        .enumerate()
        .map(|(id, c)| (c, serde_json::json!(id)))
        .collect();
    let tok = serde_json::json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": []});
    std::fs::write(dir.join("m.tokenizer.json"), tok.to_string()).expect("tokenizer");
    path
}

/// A minimal runnable APR base and LoRA adapter pair for `--merge` tests.
fn tiny_merge_pair(dir: &Path) -> (PathBuf, PathBuf) {
    let mut bw = aprender::serialization::apr::AprWriter::new();
    for (k, v) in [
        ("model_type", serde_json::json!("test")),
        ("architecture", serde_json::json!("qwen2")),
        ("hidden_size", serde_json::json!(8)),
        ("num_layers", serde_json::json!(1)),
        ("num_heads", serde_json::json!(2)),
        ("num_kv_heads", serde_json::json!(1)),
        ("intermediate_size", serde_json::json!(8)),
        ("vocab_size", serde_json::json!(4)),
        (
            "tokenizer.vocabulary",
            serde_json::json!(["a", "b", "c", "d"]),
        ),
        ("tokenizer.merges", serde_json::json!(["a b"])),
    ] {
        bw.set_metadata(k, v);
    }
    bw.add_tensor_f32(
        "model.layers.0.self_attn.q_proj.weight",
        vec![8, 8],
        &vec![1.0; 64],
    );
    bw.add_tensor_f32("model.norm.weight", vec![8], &vec![1.0; 8]);
    let base = dir.join("base.apr");
    std::fs::write(&base, bw.to_bytes().expect("base bytes")).expect("write base");

    let mut aw = aprender::serialization::apr::AprWriter::new();
    aw.set_metadata("lora_rank", serde_json::json!(4));
    aw.set_metadata("lora_alpha", serde_json::json!(8.0));
    aw.add_tensor_f32(
        "model.layers.0.self_attn.q_proj.weight.lora_a",
        vec![4, 8],
        &vec![0.1; 32],
    );
    aw.add_tensor_f32(
        "model.layers.0.self_attn.q_proj.weight.lora_b",
        vec![8, 4],
        &vec![0.05; 32],
    );
    let adapter = dir.join("adapter.apr");
    std::fs::write(&adapter, aw.to_bytes().expect("adapter bytes")).expect("write adapter");
    (base, adapter)
}

struct Opts {
    method: &'static str,
    rank: Option<u32>,
    plan_only: bool,
    task: Option<&'static str>,
    num_classes: usize,
    checkpoint_format: &'static str,
    oversample: bool,
    epochs: u32,
    lr: Option<f64>,
    max_seq_len: Option<usize>,
    nf4: bool,
    alpha: Option<f32>,
    targets: Option<&'static str>,
    gpu_backend: &'static str,
    role: Option<&'static str>,
    with_adapter: bool,
}

fn classify() -> Opts {
    Opts {
        task: Some("classify"),
        ..instruct("auto")
    }
}

fn instruct(method: &'static str) -> Opts {
    Opts {
        method,
        rank: None,
        plan_only: false,
        task: None,
        num_classes: 2,
        checkpoint_format: "auto",
        oversample: false,
        epochs: 1,
        lr: Some(0.01),
        max_seq_len: None,
        nf4: false,
        alpha: None,
        targets: None,
        gpu_backend: "auto",
        role: None,
        with_adapter: false,
    }
}

/// Run `apr finetune` on a fresh tiny model; the output directory is `<dir>/out`.
fn finetune(dir: &Path, o: &Opts) -> (Result<()>, PathBuf) {
    let model = tiny_model(dir);
    let data = dir.join("data.jsonl");
    let lines: Vec<String> = (0..10)
        .map(|i| match o.task {
            Some("classify") => format!(r#"{{"input":"echo {i}","label":{}}}"#, usize::from(i > 7)),
            _ => format!(r#"{{"instruction":"say {i}","response":"word {i}"}}"#),
        })
        .collect();
    std::fs::write(&data, lines.join("\n")).expect("write data");
    let out = dir.join("out");
    let dummy_adapter = o.with_adapter.then(|| dir.join("a.apr"));
    let result = run(
        Some(&model),
        o.method,
        o.rank,
        16.0,
        o.plan_only,
        Some(&data),
        Some(&out),
        dummy_adapter.as_deref(),
        false,
        o.epochs,
        o.lr,
        None,
        o.task,
        o.num_classes,
        o.checkpoint_format,
        o.oversample,
        o.max_seq_len,
        o.nf4,
        None,
        o.gpu_backend,
        o.role,
        None,
        None,
        None,
        0,
        &[],
        None,
        true,
        false,
        0,
        o.alpha,
        None,
        o.targets,
    );
    (result, out)
}

fn refused(o: &Opts, names: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let (result, out) = finetune(dir.path(), o);
    let err = result.expect_err(names).to_string();
    assert!(err.contains(names), "{names}: {err}");
    assert!(
        !out.exists(),
        "{names}: a refused run wrote {}",
        out.display()
    );
}

/// Run a successful finetune and return `(TempDir, out_dir, adapter_bytes)`.
fn trained(o: &Opts, file: &str) -> (tempfile::TempDir, PathBuf, Vec<u8>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let (result, out) = finetune(dir.path(), o);
    result.expect("run");
    let bytes = std::fs::read(out.join(file)).expect("adapter");
    (dir, out, bytes)
}

#[test]
fn full_fine_tuning_is_refused_and_rank_zero_too() {
    refused(&instruct("full"), "-m full");
    refused(
        &Opts {
            plan_only: true,
            ..instruct("full")
        },
        "-m full",
    );
    refused(
        &Opts {
            rank: Some(0),
            ..instruct("lora")
        },
        "--rank 0",
    );
}

#[test]
fn auto_trains_adapters_where_the_planner_picks_full() {
    let planned = resolve_run_config(100_000, 16.0, FinetuneMethod::Auto, None).expect("plan");
    assert_eq!(planned.method, Method::LoRA);
    assert!(planned.rank > 0, "auto must pick a positive LoRA rank");

    let (_dir, out, bytes) = trained(&instruct("auto"), "checkpoints/best/model.safetensors");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("valid safetensors");
    for name in [
        "lora.0.q_proj.lora_a",
        "lora.0.q_proj.lora_b",
        "lora.0.v_proj.lora_a",
        "lora.0.v_proj.lora_b",
    ] {
        assert!(st.tensor(name).is_ok(), "missing tensor {name}");
    }
    let b_view = st.tensor("lora.0.q_proj.lora_b").expect("lora_b");
    let trained_nonzero = b_view
        .data()
        .chunks_exact(4)
        .any(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs() > 0.0);
    assert!(trained_nonzero, "lora_b remained all zeros after training");

    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("checkpoints/best/metadata.json"))
            .expect("metadata.json"),
    )
    .expect("metadata json");
    assert!(
        meta["lora_rank"].as_u64().expect("lora_rank") > 0,
        "metadata lora_rank must be positive: {meta}"
    );
}

#[test]
fn data_without_a_scorable_token_is_an_error_and_writes_no_model() {
    let o = Opts {
        rank: Some(4),
        max_seq_len: Some(2),
        ..instruct("lora")
    };
    refused(&o, "nothing to learn from");
}

#[test]
fn classify_refuses_what_it_cannot_do() {
    refused(
        &Opts {
            method: "full",
            ..classify()
        },
        "-m full",
    );
    refused(
        &Opts {
            method: "qlora",
            ..classify()
        },
        "-m qlora",
    );
    refused(
        &Opts {
            nf4: true,
            ..classify()
        },
        "--quantize-nf4",
    );
    refused(
        &Opts {
            targets: Some("all-linear"),
            ..classify()
        },
        "--target-modules",
    );
    refused(
        &Opts {
            alpha: Some(-4.0),
            ..classify()
        },
        "--lora-alpha",
    );
    refused(
        &Opts {
            num_classes: 1,
            ..classify()
        },
        "--num-classes",
    );
    refused(
        &Opts {
            oversample: true,
            ..instruct("lora")
        },
        "--oversample",
    );
}

#[test]
fn classify_trains_with_the_given_lora_alpha_and_oversampling() {
    let file = "best/model.safetensors";
    let (_d1, out_plain, plain) = trained(&classify(), file);
    let (_d2, _, plain_repeat) = trained(&classify(), file);
    assert_eq!(plain, plain_repeat, "the run is deterministic");

    let (_d3, out_alpha, with_alpha) = trained(
        &Opts {
            alpha: Some(100.0),
            ..classify()
        },
        file,
    );
    assert_ne!(
        plain, with_alpha,
        "--lora-alpha must affect trained weights"
    );
    let plain_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_plain.join("best/adapter_config.json"))
            .expect("plain adapter_config"),
    )
    .expect("plain json");
    let alpha_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_alpha.join("best/adapter_config.json"))
            .expect("alpha adapter_config"),
    )
    .expect("alpha json");
    assert_eq!(plain_cfg["lora_alpha"].as_f64(), Some(16.0));
    assert_eq!(alpha_cfg["lora_alpha"].as_f64(), Some(100.0));

    let (_d4, _, with_oversample) = trained(
        &Opts {
            oversample: true,
            ..classify()
        },
        file,
    );
    assert_ne!(
        plain, with_oversample,
        "--oversample must affect trained weights"
    );
}

#[test]
fn next_door_dropped_options_are_refused_by_name() {
    refused(
        &Opts {
            task: Some("bogus"),
            ..instruct("lora")
        },
        "bogus",
    );
    refused(
        &Opts {
            nf4: true,
            ..instruct("lora")
        },
        "--quantize-nf4",
    );
    refused(
        &Opts {
            nf4: true,
            ..instruct("auto")
        },
        "--quantize-nf4",
    );
    refused(
        &Opts {
            epochs: 0,
            ..classify()
        },
        "--epochs",
    );
    refused(
        &Opts {
            lr: Some(0.0),
            ..instruct("lora")
        },
        "--learning-rate",
    );
    refused(
        &Opts {
            lr: Some(-0.01),
            ..instruct("lora")
        },
        "--learning-rate",
    );
    refused(
        &Opts {
            max_seq_len: Some(0),
            ..classify()
        },
        "--max-seq-len",
    );
    refused(
        &Opts {
            with_adapter: true,
            ..instruct("lora")
        },
        "--adapter",
    );
    refused(
        &Opts {
            role: Some("coordinator"),
            ..instruct("lora")
        },
        "--role",
    );
    refused(
        &Opts {
            gpu_backend: "metal",
            ..instruct("lora")
        },
        "metal",
    );
    refused(
        &Opts {
            gpu_backend: "metal",
            ..classify()
        },
        "--gpu-backend",
    );
    #[cfg(not(feature = "wgpu"))]
    refused(
        &Opts {
            gpu_backend: "wgpu",
            ..instruct("lora")
        },
        "--gpu-backend wgpu",
    );
}

#[test]
fn merge_refuses_training_options_and_still_merges_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (base, adapter) = tiny_merge_pair(dir.path());
    let data = dir.path().join("d.jsonl");
    std::fs::write(&data, "{}\n").expect("write data");

    // Positive control: plain `--merge` succeeds and writes merged.apr.
    let ok_out = dir.path().join("merged.apr");
    run(
        Some(&base),
        "auto",
        None,
        16.0,
        false,
        None,
        Some(&ok_out),
        Some(&adapter),
        true,
        3,
        None,
        None,
        None,
        5,
        "auto",
        false,
        None,
        false,
        None,
        "auto",
        None,
        None,
        None,
        None,
        0,
        &[],
        None,
        true,
        false,
        50,
        None,
        None,
        None,
    )
    .expect("plain --merge must succeed");
    assert!(ok_out.is_file(), "plain --merge must write merged.apr");

    let merge_defaults = || Opts {
        method: "auto",
        rank: None,
        plan_only: false,
        task: None,
        num_classes: 5,
        checkpoint_format: "auto",
        oversample: false,
        epochs: 3,
        lr: None,
        max_seq_len: None,
        nf4: false,
        alpha: None,
        targets: None,
        gpu_backend: "auto",
        role: None,
        with_adapter: false,
    };

    // Training flags beside `--merge` are refused by name and write nothing.
    let check_refused = |label: &str, o: Opts, dp: Option<&Path>| {
        let out = dir
            .path()
            .join(format!("refused-{}.apr", label.replace('/', "_")));
        let err = run(
            Some(&base),
            o.method,
            o.rank,
            16.0,
            o.plan_only,
            dp,
            Some(&out),
            Some(&adapter),
            true,
            o.epochs,
            o.lr,
            None,
            o.task,
            o.num_classes,
            o.checkpoint_format,
            o.oversample,
            o.max_seq_len,
            o.nf4,
            None,
            o.gpu_backend,
            o.role,
            None,
            None,
            None,
            0,
            &[],
            None,
            true,
            false,
            50,
            o.alpha,
            None,
            o.targets,
        )
        .expect_err(label)
        .to_string();
        assert!(err.contains(label), "{label}: {err}");
        assert!(
            !out.exists(),
            "{label}: refused merge wrote {}",
            out.display()
        );
    };
    check_refused(
        "-m/--method",
        Opts {
            method: "lora",
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--rank",
        Opts {
            rank: Some(4),
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--plan",
        Opts {
            plan_only: true,
            ..merge_defaults()
        },
        None,
    );
    check_refused("--data", merge_defaults(), Some(data.as_path()));
    check_refused(
        "--learning-rate",
        Opts {
            lr: Some(1e-4),
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--task",
        Opts {
            task: Some("classify"),
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--checkpoint-format",
        Opts {
            checkpoint_format: "apr",
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--oversample",
        Opts {
            oversample: true,
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--max-seq-len",
        Opts {
            max_seq_len: Some(64),
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--quantize-nf4",
        Opts {
            nf4: true,
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--lora-alpha",
        Opts {
            alpha: Some(8.0),
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--target-modules",
        Opts {
            targets: Some("q_proj"),
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--gpu-backend",
        Opts {
            gpu_backend: "cuda",
            ..merge_defaults()
        },
        None,
    );
    check_refused(
        "--role",
        Opts {
            role: Some("coordinator"),
            ..merge_defaults()
        },
        None,
    );
}

#[test]
fn num_classes_without_classify_is_refused_at_cli() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let cli = crate::Cli::try_parse_from([
                "apr",
                "finetune",
                "--num-classes",
                "2",
                "--model-size",
                "1B",
                "--plan",
                "--json",
            ])
            .expect("parse");
            let err = crate::execute_command(&cli)
                .expect_err("--num-classes without --task classify must fail")
                .to_string();
            assert!(err.contains("--num-classes"), "{err}");
        })
        .expect("spawn")
        .join()
        .expect("join");
}
