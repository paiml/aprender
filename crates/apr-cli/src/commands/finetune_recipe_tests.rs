//! `apr finetune --recipe` (CRUX-001, PMAT-5316; contracts/apr-recipe-v1.yaml).

use super::*;
use crate::commands::train_recipe::{sha256_bytes, RecipeMethod};
use std::path::PathBuf;

const VALID: &str = "\
recipe: apr-recipe-v1
name: qwen-lora-demo
base: models/base.apr
method: qlora
data:
  train: data/train.jsonl
eval:
  heldout: data/heldout.jsonl
seed: 42
training:
  rank: 8
  epochs: 1
";

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("apr-ft-recipe-{tag}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn write_recipe(dir: &Path, body: &str) -> PathBuf {
    let path = dir.join("r.yaml");
    std::fs::write(&path, body).expect("write recipe");
    path
}

fn flags(plan_only: bool) -> RecipeRunFlags<'static> {
    RecipeRunFlags {
        vram_gb: 16.0,
        plan_only,
        output_path: None,
        model_size: Some("1B"),
        checkpoint_format: "auto",
        gpus: None,
        gpu_backend: "auto",
        wait_gpu: 0,
        json_output: true,
        experimental_mps: false,
        gpu_share: 50,
    }
}

/// FALSIFY-APR-RECIPE-001 at the verb: no `eval` block → refused, the text
/// names the field, and the refusal is the recipe's, not a model loader's
/// (the base does not exist, so reaching the loader would say so instead).
#[test]
fn recipe_without_eval_is_refused_before_any_model_is_touched() {
    let dir = scratch("noeval");
    let body = VALID.replace("eval:\n  heldout: data/heldout.jsonl\n", "");
    let path = write_recipe(&dir, &body);
    for plan_only in [true, false] {
        let msg = run_from_recipe(&path, &flags(plan_only))
            .expect_err("a recipe with no eval must be refused")
            .to_string();
        assert!(msg.contains("field `eval` is required"), "{msg}");
        assert!(!msg.contains("base.apr"), "the model was reached: {msg}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The positive control: the same recipe WITH its eval block plans cleanly.
#[test]
fn valid_recipe_plans() {
    let dir = scratch("plan");
    let path = write_recipe(&dir, VALID);
    run_from_recipe(&path, &flags(true)).expect("a valid recipe must plan");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn preflight_resolves_the_recipe_and_builds_the_receipt() {
    let dir = scratch("preflight");
    let path = write_recipe(&dir, VALID);
    let (recipe, receipt) = preflight_recipe(&path, true).expect("plan preflight");
    assert_eq!(recipe.method, RecipeMethod::Qlora);
    assert_eq!(recipe.rank, Some(8));
    assert_eq!(recipe.base, dir.join("models/base.apr"));
    assert_eq!(receipt.recipe_sha256, sha256_bytes(VALID.as_bytes()));
    assert_eq!(receipt.data_sha256, None, "the data file is absent");
    // Plan mode still hashes the files that exist.
    std::fs::create_dir_all(dir.join("data")).expect("data dir");
    std::fs::write(dir.join("data/train.jsonl"), b"abc").expect("train file");
    let (_, receipt) = preflight_recipe(&path, true).expect("plan preflight");
    assert_eq!(receipt.data_sha256, Some(sha256_bytes(b"abc")));
    assert_eq!(receipt.eval_sha256, None, "the eval file is absent");
    assert!(
        receipt.validated_not_applied.is_empty(),
        "the eval is applied by the trainer: nothing is validated-only"
    );
    assert_eq!(receipt.engines.len(), 1);
    assert!(receipt.overrides.is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

/// A real run (not `--plan`) refuses missing inputs by recipe field, before
/// the model loader can fail on the base.
#[test]
fn real_run_refuses_missing_inputs_by_field() {
    let dir = scratch("inputs");
    let path = write_recipe(&dir, VALID);
    let msg = run_from_recipe(&path, &flags(false))
        .expect_err("inputs are absent")
        .to_string();
    for field in ["`base`", "`data.train`", "`eval.heldout`"] {
        assert!(
            msg.contains(&format!("field {field}: no such file")),
            "{msg}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `model_size` in the recipe plans without `--model-size` and without the
/// base on disk; the flag wins when both are given; a bad size names the field.
#[test]
fn recipe_model_size_drives_the_plan() {
    let dir = scratch("size");
    let sized = VALID.replace("method: qlora", "model_size: 0.8B\nmethod: qlora");
    let path = write_recipe(&dir, &sized);
    let mut f = flags(true);
    f.model_size = None;
    run_from_recipe(&path, &f).expect("the recipe's own size plans");

    // Without either size the planner needs the base file, which is absent.
    let path = write_recipe(&dir, VALID);
    assert!(run_from_recipe(&path, &f).is_err());

    let path = write_recipe(&dir, &sized.replace("0.8B", "huge"));
    let msg = run_from_recipe(&path, &flags(true))
        .expect_err("a bad size is refused")
        .to_string();
    assert!(
        msg.contains("field `model_size` is not a model size"),
        "{msg}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// PMAT-5316 review: a size that is not a positive finite number is refused
/// by field name instead of saturating to 0 or u64::MAX.
#[test]
fn recipe_model_size_must_be_positive_and_finite() {
    let dir = scratch("size-bad");
    for bad in ["0B", "-1B", "NaNB", "infB", "0M"] {
        let body = VALID.replace(
            "method: qlora",
            &format!("model_size: {bad}\nmethod: qlora"),
        );
        let path = write_recipe(&dir, &body);
        let msg = run_from_recipe(&path, &flags(true))
            .expect_err(bad)
            .to_string();
        assert!(msg.contains("field `model_size`"), "{bad}: {msg}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The `--model-size` flag wins over the recipe's `model_size`.
#[test]
fn model_size_flag_wins_over_the_recipe() {
    let dir = scratch("size-win");
    let sized = VALID.replace("method: qlora", "model_size: 0.8B\nmethod: qlora");
    let (recipe, _) = preflight_recipe(&write_recipe(&dir, &sized), true).expect("valid");
    let mut f = flags(true);
    f.model_size = Some("7B");
    assert_eq!(recipe_model_size(&f, &recipe), Some("7B"));
    f.model_size = None;
    assert_eq!(recipe_model_size(&f, &recipe), Some("0.8B"));
    std::fs::remove_dir_all(&dir).ok();
}

/// Review of a6934d3da: `--model-size` and `--output` win over the recipe, so
/// the receipt must say so. A flag that fills a value the recipe does not
/// carry is not an override.
#[test]
fn a_flag_that_replaces_a_recipe_value_is_recorded_in_the_receipt() {
    let dir = scratch("overrides");
    let carried =
        VALID.replace("method: qlora", "model_size: 0.8B\nmethod: qlora") + "output:\n  dir: out\n";
    let path = write_recipe(&dir, &carried);
    let mut f = flags(true);
    f.model_size = Some("7B");
    f.output_path = Some(Path::new("/tmp/a.apr"));
    let (_, receipt) = recipe_receipt_for_run(&path, &f).expect("valid");
    assert_eq!(
        receipt.overrides,
        vec![
            "model_size: 0.8B -> 7B (--model-size)".to_string(),
            format!(
                "output.dir: {} -> /tmp/a.apr (--output)",
                dir.join("out").display()
            ),
        ]
    );

    f.output_path = None;
    let (_, receipt) = recipe_receipt_for_run(&path, &f).expect("valid");
    assert_eq!(
        receipt.overrides,
        vec!["model_size: 0.8B -> 7B (--model-size)"]
    );
    f.model_size = None;
    f.output_path = Some(Path::new("/tmp/a.apr"));
    let (_, receipt) = recipe_receipt_for_run(&path, &f).expect("valid");
    assert_eq!(receipt.overrides.len(), 1, "{:?}", receipt.overrides);
    assert!(receipt.overrides[0].starts_with("output.dir: "));
    f.output_path = None;
    let (_, receipt) = recipe_receipt_for_run(&path, &f).expect("valid");
    assert!(receipt.overrides.is_empty(), "no flag, no override");

    // The recipe carries neither value: the flags fill gaps and replace nothing.
    let bare = write_recipe(&dir, VALID);
    f.model_size = Some("7B");
    f.output_path = Some(Path::new("/tmp/a.apr"));
    let (_, receipt) = recipe_receipt_for_run(&bare, &f).expect("valid");
    assert!(receipt.overrides.is_empty(), "{:?}", receipt.overrides);
    std::fs::remove_dir_all(&dir).ok();
}

/// `output.dir` is a directory: the adapter is written inside it, so the
/// checkpoints (`<adapter parent>/checkpoints`) stay inside it too. An
/// explicit `--output` is a file and is used as given.
#[test]
fn recipe_output_dir_holds_the_adapter_and_its_checkpoints() {
    let dir = scratch("outdir");
    let body = format!("{VALID}output:\n  dir: out/run1\n");
    let (recipe, _) = preflight_recipe(&write_recipe(&dir, &body), true).expect("valid");
    let f = flags(true);
    let out = recipe_output_path(&f, &recipe).expect("an output");
    assert_eq!(out, dir.join("out/run1").join("adapter.apr"));
    assert_eq!(
        out.parent().unwrap().join("checkpoints"),
        dir.join("out/run1/checkpoints")
    );
    let mut f = flags(true);
    let given = Path::new("x/mine.apr");
    f.output_path = Some(given);
    assert_eq!(recipe_output_path(&f, &recipe).as_deref(), Some(given));
    std::fs::remove_dir_all(&dir).ok();
}

/// PMAT-7319: the resolved recipe's `output.dir` is the directory, not `<dir>/adapter.apr`.
#[test]
fn resolved_output_dir_is_the_directory_not_the_adapter_file() {
    let dir = scratch("outshown");
    let body = format!("{VALID}output:\n  dir: out/run1\n");
    let (recipe, _) = preflight_recipe(&write_recipe(&dir, &body), true).expect("valid");
    let mut f = flags(true);
    assert_eq!(recipe_output_shown(&f, &recipe), Some(dir.join("out/run1")));
    let given = Path::new("x/mine.apr");
    f.output_path = Some(given);
    assert_eq!(recipe_output_shown(&f, &recipe).as_deref(), Some(given));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn distill_recipe_is_refused_by_finetune_naming_method() {
    let dir = scratch("distill");
    let body = VALID
        .replace("method: qlora", "method: distill")
        .replace("data:", "teacher:\n  model: models/teacher.apr\ndata:");
    let path = write_recipe(&dir, &body);
    // A real run refuses on the method too, before it looks for the files.
    for plan_only in [true, false] {
        let msg = run_from_recipe(&path, &flags(plan_only))
            .expect_err("apr finetune does not run distill")
            .to_string();
        assert!(msg.contains("field `method` is distill"), "{msg}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn absent_recipe_file_is_named() {
    let msg = run_from_recipe(Path::new("/nonexistent/r.yaml"), &flags(true))
        .expect_err("no such recipe")
        .to_string();
    assert!(
        msg.contains("cannot read recipe /nonexistent/r.yaml"),
        "{msg}"
    );
}

/// The size bounds, at the function: one parameter is the smallest size, a
/// size under one parameter is refused, and so is one that does not fit u64.
#[test]
fn model_size_bounds_are_one_parameter_and_u64() {
    assert_eq!(parse_model_size("0.000001M").expect("one parameter"), 1);
    assert_eq!(parse_model_size("0.5M").expect("half a million"), 500_000);
    assert_eq!(parse_model_size("7b").expect("lower case"), 7_000_000_000);
    // 2^64 parameters is the first size refused; 18446744073B is under it
    // (the nearest f64 to 18446744073e9 is 512 below it).
    assert_eq!(
        parse_model_size("18446744073B").expect("just under 2^64"),
        18_446_744_072_999_999_488
    );
    for bad in [
        "0.0000005M",
        "0B",
        "-1B",
        "NaNB",
        "infB",
        "18446744073.709551616B",
        "1e11B",
        "1e300B",
    ] {
        let msg = parse_model_size(bad).expect_err(bad).to_string();
        assert!(msg.contains("at least 1 parameter"), "{bad}: {msg}");
    }
}

/// What the recipe decides by rule: epochs fall back to 3 when the recipe has
/// none, and only `qlora` asks for the NF4-quantized base.
#[test]
fn recipe_epochs_default_and_nf4_follow_the_method() {
    let dir = scratch("lower");
    let load = |body: &str| {
        let path = write_recipe(&dir, body);
        crate::commands::train_recipe::TrainRecipe::load(&path).expect("valid recipe")
    };
    assert_eq!(recipe_epochs_and_nf4(&load(VALID)), (1, true));
    let lora = VALID.replace("method: qlora", "method: lora");
    assert_eq!(recipe_epochs_and_nf4(&load(&lora)), (1, false));
    let no_epochs = VALID.replace("  epochs: 1\n", "");
    assert_eq!(recipe_epochs_and_nf4(&load(&no_epochs)), (3, true));
    std::fs::remove_dir_all(&dir).ok();
}

/// FALSIFY-APR-RECIPE-007, run path: with a recipe's `lora.alpha: 32` active, the config `run`
/// trains with (`resolve_run_config`, the only config `run` builds) carries alpha 32 and the
/// adapter metadata `run` writes (`write_adapter_metadata`) reads back 32. Without the recipe
/// key the planner's 2 x rank stands, so the test tells the two apart.
#[test]
fn recipe_alpha_reaches_the_config_the_run_trains_and_saves_with() {
    use crate::commands::train_recipe::TrainRecipe;
    let dir = scratch("alpha-run");
    let load = |body: &str| {
        let path = write_recipe(&dir, body);
        TrainRecipe::load(&path).expect("valid recipe")
    };
    let with = load(&format!("{VALID}lora:\n  alpha: 32\n"));
    let without = load(VALID);
    let saved_alpha = |recipe: &TrainRecipe| {
        let _active = crate::commands::train_recipe_lora::activate(&recipe.lora);
        let config =
            resolve_run_config(1_000_000_000, 16.0, FinetuneMethod::LoRA, Some(8)).expect("plans");
        let mut writer = aprender::serialization::apr::AprWriter::new();
        write_adapter_metadata(&mut writer, Path::new("m.apr"), &config, 1, 2e-4, None);
        let bytes = writer.to_bytes().expect("serialises");
        let reader =
            aprender::serialization::apr::AprReader::from_bytes(bytes).expect("reads back");
        let meta = reader.get_metadata("lora_alpha").expect("lora_alpha saved");
        (config.alpha, meta.as_f64().expect("number"))
    };
    assert_eq!(saved_alpha(&with), (32.0, 32.0));
    assert_eq!(saved_alpha(&without), (16.0, 16.0), "rank 8 -> 2 x rank");
    // The guard cleared the recipe: a later run sees no recipe alpha.
    let c = resolve_run_config(1_000_000_000, 16.0, FinetuneMethod::LoRA, Some(8)).expect("plans");
    assert_eq!(c.alpha, 16.0);
    std::fs::remove_dir_all(&dir).ok();
}

/// PMAT-7240: `--dry-run` prints the sequence length the run uses: the value set, else the
/// instruct default (512), on every path (the WGPU path reads it too, PMAT-7239).
#[test]
fn effective_max_seq_len_follows_the_selected_path() {
    assert_eq!(effective_max_seq_len(None, "auto", false), 512);
    assert_eq!(effective_max_seq_len(Some(256), "cuda", true), 256);
    assert_eq!(effective_max_seq_len(Some(256), "auto", false), 256);
    assert_eq!(effective_max_seq_len(Some(256), "wgpu", false), 256);
    assert_eq!(effective_max_seq_len(Some(256), "auto", true), 256);
}

#[test]
fn resolve_run_config_rejects_invalid_vram_budget_and_accepts_boundaries() {
    let exact_overflow_gb = (u64::MAX as f64) / 1e9;
    assert_eq!(exact_overflow_gb * 1e9, u64::MAX as f64);

    for bad_vram in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        0.0,
        -16.0,
        0.5e-9,
        2e10,
        exact_overflow_gb,
    ] {
        let err = resolve_run_config(7_000_000_000, bad_vram, FinetuneMethod::Auto, None)
            .expect_err("bad vram must fail");
        assert_eq!(
            err.to_string(),
            format!(
                "Validation failed: Invalid VRAM budget: {bad_vram} GB (must be finite, >= 1 byte, and < 2^64 bytes)"
            ),
            "bad_vram={bad_vram}"
        );
    }

    assert!(resolve_run_config(7_000_000_000, 1e-9, FinetuneMethod::Auto, None).is_ok());
    assert!(resolve_run_config(7_000_000_000, 1e10, FinetuneMethod::Auto, None).is_ok());
}

#[test]
fn finetune_run_rejects_invalid_vram_in_plan_and_early_dispatch_modes() {
    for (merge_mode, bad_vram) in [
        (false, 0.0),
        (false, f64::NAN),
        (true, -16.0),
        (true, f64::INFINITY),
    ] {
        let err = run(
            None,
            "auto",
            None,
            bad_vram,
            true,
            None,
            None,
            None,
            merge_mode,
            1,
            None,
            Some("7B"),
            None,
            2,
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
            100,
            None,
            None,
            None,
        )
        .expect_err("bad vram must fail");
        assert_eq!(
            err.to_string(),
            format!(
                "Validation failed: Invalid VRAM budget: {bad_vram} GB (must be finite, >= 1 byte, and < 2^64 bytes)"
            ),
            "merge_mode={merge_mode} bad_vram={bad_vram}"
        );
    }
}

#[test]
fn validate_learning_rate_rejects_invalid_and_accepts_f32_boundaries() {
    assert_eq!(validate_learning_rate(None).expect("None"), None);

    for bad_lr in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e40,
        0.0,
        -0.0,
        -1e-4,
        1e-50,
    ] {
        let err = validate_learning_rate(Some(bad_lr)).expect_err("bad lr must fail");
        assert_eq!(
            err.to_string(),
            format!(
                "Validation failed: Invalid --learning-rate: {bad_lr} (must be finite and representable as a positive f32)"
            ),
            "bad_lr={bad_lr}"
        );
    }

    // Non-f32-exact f64 value must be returned un-narrowed (kills `Ok(Some(lr as f32 as f64))`).
    assert_eq!(
        validate_learning_rate(Some(2e-4)).expect("2e-4"),
        Some(2e-4)
    );
    let min_subnormal = f64::from(f32::from_bits(1));
    let max_f32 = f64::from(f32::MAX);
    assert_eq!(
        validate_learning_rate(Some(min_subnormal)).expect("min subnormal f32"),
        Some(min_subnormal)
    );
    assert_eq!(
        validate_learning_rate(Some(max_f32)).expect("f32::MAX"),
        Some(max_f32)
    );

    // Values just outside the f32 range that still round to its edges. Each must be accepted
    // and returned un-narrowed. The guards keep each input on the far side of its boundary,
    // so the test cannot go vacuous if the constants change.
    let just_below_min_subnormal = 1e-45;
    assert!(just_below_min_subnormal < f64::from(f32::from_bits(1)));
    assert_eq!(
        validate_learning_rate(Some(just_below_min_subnormal)).expect("rounds to min subnormal"),
        Some(just_below_min_subnormal)
    );
    let just_above_f32_max = 3.4028235e38;
    assert!(just_above_f32_max > f64::from(f32::MAX));
    assert_eq!(
        validate_learning_rate(Some(just_above_f32_max)).expect("rounds to f32::MAX"),
        Some(just_above_f32_max)
    );
}

#[test]
fn finetune_run_rejects_invalid_learning_rate_and_accepts_valid() {
    for (merge_mode, bad_lr) in [
        (false, 0.0),
        (false, f64::NAN),
        (false, 1e40),
        (false, 1e-50),
        (true, -1e-4),
    ] {
        let err = run(
            None,
            "auto",
            None,
            16.0,
            true,
            None,
            None,
            None,
            merge_mode,
            1,
            Some(bad_lr),
            Some("7B"),
            None,
            2,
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
            100,
            None,
            None,
            None,
        )
        .expect_err("bad lr must fail");
        assert_eq!(
            err.to_string(),
            format!(
                "Validation failed: Invalid --learning-rate: {bad_lr} (must be finite and representable as a positive f32)"
            ),
            "merge_mode={merge_mode} bad_lr={bad_lr}"
        );
    }

    run(
        None,
        "auto",
        None,
        16.0,
        true,
        None,
        None,
        None,
        false,
        1,
        Some(2e-4),
        Some("7B"),
        None,
        2,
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
        100,
        None,
        None,
        None,
    )
    .expect("valid learning rate in plan mode must succeed");
}
