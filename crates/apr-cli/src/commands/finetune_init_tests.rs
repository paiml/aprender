use super::*;
use std::collections::BTreeSet;

#[test]
fn auto_split_groups_nfkc_duplicates_and_emits_content_addressed_splits() {
    let dir = tempfile::tempdir().expect("tempdir");
    let raw_data = dir.path().join("raw.jsonl");
    let base_model = dir.path().join("base.safetensors");
    fs::write(&base_model, b"dummy").expect("base");
    let rows = [
        r#"{"instruction":"  ＦＯＯ  bar ","output":"one"}"#,
        r#"{"instruction":"foo bar","output":"one"}"#,
        r#"{"instruction":"alpha beta","output":"two"}"#,
        r#"{"instruction":"gamma delta","output":"three"}"#,
        r#"{"instruction":"epsilon zeta","output":"four"}"#,
    ];
    fs::write(&raw_data, format!("{}\n", rows.join("\n"))).expect("raw");

    let out_recipe = dir.path().join("run.yaml");
    let res = run_finetune_init(&FinetuneInitArgs {
        preset: "qwen3-1.5b".to_string(),
        base: base_model,
        train_input: raw_data,
        heldout: None,
        auto_split: Some(0.25),
        seed: 42,
        vram_gb: Some(24.0),
        out_recipe: out_recipe.clone(),
        force: false,
    })
    .expect("init");

    assert!(res.recipe_path.is_file());
    assert!(res.train_path.is_file());
    assert!(res.heldout_path.is_file());
    assert_eq!(res.train_rows + res.heldout_rows, 5);
    assert!(res
        .train_path
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .contains(&res.train_sha256[..16]));

    let train_lines: Vec<String> = fs::read_to_string(&res.train_path)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    let heldout_lines: Vec<String> = fs::read_to_string(&res.heldout_path)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    let train_hashes: BTreeSet<String> = train_lines
        .iter()
        .enumerate()
        .map(|(i, l)| canonicalize_jsonl_row(l, i + 1).unwrap().sha256)
        .collect();
    for (i, l) in heldout_lines.iter().enumerate() {
        let h = canonicalize_jsonl_row(l, i + 1).unwrap().sha256;
        assert!(!train_hashes.contains(&h), "duplicate straddled split!");
    }

    let loaded = TrainRecipe::load(&out_recipe).expect("load");
    assert_eq!(
        loaded.data_sha256_pin.as_deref(),
        Some(res.train_sha256.as_str())
    );
    assert_eq!(
        loaded.eval_sha256_pin.as_deref(),
        Some(res.heldout_sha256.as_str())
    );
    loaded.require_inputs().expect("require_inputs");
}

#[test]
fn explicit_heldout_rejects_13gram_contamination_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let train_p = dir.path().join("train.jsonl");
    let heldout_p = dir.path().join("heldout.jsonl");
    let base_p = dir.path().join("base.safetensors");
    fs::write(&base_p, b"dummy").expect("base");
    fs::write(
        &train_p,
        "{\"text\":\"prefix one two three four five six seven eight nine ten eleven twelve thirteen suffix\"}\n",
    )
    .expect("train");
    fs::write(
        &heldout_p,
        "{\"text\":\"one two three four five six seven eight nine ten eleven twelve thirteen\"}\n",
    )
    .expect("heldout");

    let err = run_finetune_init(&FinetuneInitArgs {
        preset: "qwen3-1.5b".to_string(),
        base: base_p,
        train_input: train_p,
        heldout: Some(heldout_p),
        auto_split: None,
        seed: 42,
        vram_gb: Some(24.0),
        out_recipe: dir.path().join("contaminated.yaml"),
        force: false,
    })
    .unwrap_err();
    assert!(err.to_string().contains("contamination detected"));
}

#[test]
fn refuses_input_output_collision_even_with_force() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data.jsonl");
    let base = dir.path().join("base.safetensors");
    fs::write(&base, b"dummy").expect("base");
    fs::write(&data, "{\"text\":\"a\"}\n{\"text\":\"b\"}\n").expect("data");

    let err = run_finetune_init(&FinetuneInitArgs {
        preset: "qwen3-1.5b".to_string(),
        base,
        train_input: data.clone(),
        heldout: None,
        auto_split: Some(0.25),
        seed: 42,
        vram_gb: Some(24.0),
        out_recipe: data,
        force: true,
    })
    .unwrap_err();
    assert!(err.to_string().contains("refusing to overwrite input"));
}

#[cfg(unix)]
#[test]
fn rejects_fifo_without_blocking() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fifo = dir.path().join("pipe.jsonl");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo");
    assert!(status.success(), "mkfifo failed");

    let err = read_regular_file_nofollow(&fifo).unwrap_err();
    assert!(
        err.to_string().contains("not a regular file"),
        "expected regular-file rejection, got: {err}"
    );
}

#[cfg(unix)]
#[test]
fn rejects_symlink_input_nofollow() {
    let dir = tempfile::tempdir().expect("tempdir");
    let real = dir.path().join("real.jsonl");
    let link = dir.path().join("link.jsonl");
    fs::write(&real, "{\"text\":\"a\"}\n{\"text\":\"b\"}\n").expect("real");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");

    let err = read_regular_file_nofollow(&link).unwrap_err();
    assert!(
        err.to_string().contains("O_NOFOLLOW"),
        "expected O_NOFOLLOW rejection, got: {err}"
    );
}

#[test]
fn rejects_non_finite_and_out_of_range_auto_split() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data.jsonl");
    fs::write(&data, "{\"text\":\"a\"}\n{\"text\":\"b\"}\n").expect("data");
    for bad in [f64::NAN, f64::INFINITY, -0.1, 0.0, 0.5, 1.0] {
        let err = deterministic_grouped_split(&data, bad, 42).unwrap_err();
        assert!(
            err.to_string().contains("invalid --auto-split fraction"),
            "frac={bad}: {err}"
        );
    }
}
