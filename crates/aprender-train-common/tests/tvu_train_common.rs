//! Integration tests for TVU Track A (`recipe_override`, `plan_budget`) and Track B (`wasm_bundle`).

use entrenar_common::plan_budget::{check_vram_budget, estimate_vram_bytes, VramPlanInput};
use entrenar_common::recipe_override::{
    apply_set_overrides, parse_set_override, redact_secrets, SecretValue,
};
use entrenar_common::tape_runner::{run_tape, TapeAction, TapeTarget};
use entrenar_common::wasm_bundle::{assemble_wasm_bundle, build_static_index_html, WasmBundleSpec};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[test]
fn set_overrides_apply_typed_values_and_refuse_invalid_paths_or_non_finite() {
    let mut doc = Value::Object(Map::new());
    apply_set_overrides(
        &mut doc,
        &[
            "train.lr=0.0002".into(),
            "train.epochs=3".into(),
            "train.seed=18446744073709551615".into(),
            "train.fp16=true".into(),
            "model.name=qwen2.5-coder".into(),
        ],
    )
    .expect("apply overrides");
    assert_eq!(doc["train"]["epochs"], Value::from(3));
    assert_eq!(doc["train"]["seed"], Value::from(u64::MAX));
    assert_eq!(doc["train"]["fp16"], Value::from(true));
    assert_eq!(doc["model"]["name"], Value::from("qwen2.5-coder"));

    for bad in [
        "missing_equals",
        "=1",
        "a..b=1",
        "__proto__.x=1",
        "train.lr=NaN",
        "train.lr=inf",
        "train.seed=99999999999999999999999999",
    ] {
        assert!(parse_set_override(bad).is_err(), "expected error for {bad}");
    }

    // Secret redaction never leaks in Debug/Display or output text.
    let secret = SecretValue::new("sk-live-supersecret-999").expect("secret");
    assert_eq!(format!("{secret:?}"), "<redacted>");
    assert_eq!(format!("{secret}"), "<redacted>");
    let redacted = redact_secrets("token=sk-live-supersecret-999 ok", &[&secret]);
    assert!(!redacted.contains("supersecret"));
    assert!(redacted.contains("<redacted>"));
}

#[test]
fn vram_plan_estimate_is_checked_and_fails_closed_when_over_budget() {
    let input = VramPlanInput {
        param_count: 1_500_000_000,
        seq_len: 2048,
        batch_size: 2,
        weight_bytes_per_param: 1,
        optimizer_states: 2,
        lora_rank: Some(16),
        hidden_dim: 1536,
        num_layers: 28,
    };
    let est = estimate_vram_bytes(input).expect("estimate");
    assert!(est.total_bytes > est.weights_bytes);
    check_vram_budget(&est, 24 * 1024 * 1024 * 1024).expect("fits in 24 GiB");
    assert!(check_vram_budget(&est, 512 * 1024 * 1024).is_err());

    // Zero inputs and overflow fail closed.
    let mut bad = input;
    bad.batch_size = 0;
    assert!(estimate_vram_bytes(bad).is_err());
    let mut overflow = input;
    overflow.param_count = u64::MAX;
    overflow.weight_bytes_per_param = 2;
    assert!(estimate_vram_bytes(overflow).is_err());
}

#[test]
fn wasm_bundle_builder_escapes_html_enforces_csp_and_validates_wasm_magic() {
    let spec = WasmBundleSpec {
        app_name: "qlora-studio".into(),
        version: "0.78.0".into(),
        wasm_filename: "studio.wasm".into(),
        title: "QLoRA <Studio> & \"Monitor\"".into(),
        allow_remote_origin: false,
    };
    let html = build_static_index_html(&spec).expect("html");
    assert!(html.contains("&lt;Studio&gt; &amp; &quot;Monitor&quot;"));
    assert!(html.contains("default-src 'self'; connect-src 'self'"));

    let valid_wasm = b"\0asm\x01\0\0\0";
    let files = assemble_wasm_bundle(&spec, valid_wasm).expect("bundle");
    assert_eq!(files.len(), 3);
    assert_eq!(files[0].rel_path, "index.html");
    assert_eq!(files[1].rel_path, "manifest.json");
    assert_eq!(files[2].rel_path, "studio.wasm");

    // Bad magic or traversal refused.
    assert!(assemble_wasm_bundle(&spec, b"not-wasm").is_err());
    let mut bad_spec = spec;
    bad_spec.wasm_filename = "../evil.wasm".into();
    assert!(assemble_wasm_bundle(&bad_spec, valid_wasm).is_err());
}

struct DummySurface {
    tick: u64,
    lr: f64,
}

impl TapeTarget for DummySurface {
    fn apply_param(&mut self, key: &str, value: &Value) -> Result<(), String> {
        if key == "lr" {
            self.lr = value.as_f64().ok_or("lr must be float")?;
            return Ok(());
        }
        Err(format!("unknown param {key}"))
    }
    fn step_once(&mut self) -> Result<(u64, BTreeMap<String, f64>, String), String> {
        self.tick += 1;
        Ok(self.snapshot())
    }
    fn snapshot(&self) -> (u64, BTreeMap<String, f64>, String) {
        let mut m = BTreeMap::new();
        m.insert("loss".into(), 1.0 / (1.0 + self.lr * self.tick as f64));
        (self.tick, m, format!("t{}:lr{:.6}", self.tick, self.lr))
    }
}

#[test]
fn headless_tape_runner_replays_deterministically_and_fails_closed() {
    let actions = vec![
        TapeAction::SetParam {
            key: "lr".into(),
            value: Value::from(0.5),
        },
        TapeAction::Step { steps: 3 },
        TapeAction::AssertMetricRange {
            key: "loss".into(),
            min: 0.1,
            max: 0.6,
        },
    ];
    let mut a = DummySurface { tick: 0, lr: 0.1 };
    let mut b = DummySurface { tick: 0, lr: 0.1 };
    let ta = run_tape("cli", &mut a, &actions).expect("run a");
    let tb = run_tape("wasm", &mut b, &actions).expect("run b");
    assert_eq!(ta.final_state_hash, tb.final_state_hash);
    assert_eq!(ta.records.len(), 3);

    // Zero steps and out-of-range assertion fail closed.
    assert!(run_tape("cli", &mut a, &[TapeAction::Step { steps: 0 }]).is_err());
    assert!(run_tape(
        "cli",
        &mut a,
        &[TapeAction::AssertMetricRange {
            key: "loss".into(),
            min: 0.9,
            max: 1.0,
        }]
    )
    .is_err());
}
