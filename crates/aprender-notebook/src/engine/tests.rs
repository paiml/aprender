// `serde_json::json!` expands to `to_value(..).unwrap()`, which `.clippy.toml` disallows;
// the literals here cannot fail to serialise.
#![allow(clippy::disallowed_methods)]

use super::*;
use crate::hash::sha256_hex;
use crate::manifest::Registry;
use crate::record::{parse_log, verify_chain};
use crate::schema::Record;
use serde_json::json;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

const COPY: &str = r"
primitive: t.copy
binds: t::copy
provider: owned
params:
  src: { type: ref }
outputs:
  out: { kind: blob, compare: bytes }
wasm_replay: exact
contracts: [T-COPY-001]
runtime_checks: [T-NONEMPTY-001]
";

const SCALE: &str = r"
primitive: t.scale
binds: t::scale
provider: owned
params:
  src: { type: ref }
  factor: { type: u32 }
outputs:
  vec: { kind: tensor, compare: float, default_bound: { name: max_abs, value: 1.0e-6 } }
wasm_replay: tolerance
";

const NB: &str = r"
notebook: demo
version: 1
state: draft
inputs:
  - { id: raw, path: raw.bin }
steps:
  - id: intro
    prose: Reverse, then scale.
  - id: rev
    primitive: t.copy
    with: { src: inputs.raw }
    outputs: [ { id: out } ]
  - id: sc
    primitive: t.scale
    with: { src: rev.out, factor: 3 }
    outputs:
      - { id: vec, compare: float, bound: { name: max_abs, value: 1.0e-6 } }
";

/// Reverses its input; appends a byte when `flip` is set (an unseeded source).
struct Copy {
    flip: Arc<AtomicBool>,
}

impl Primitive for Copy {
    fn run(&self, call: &PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError> {
        let src = call
            .input("src")
            .ok_or_else(|| PrimitiveError::new(ExitCode::InputMissing, "no src"))?;
        let mut out: Vec<u8> = src.iter().rev().copied().collect();
        if self.flip.load(Ordering::SeqCst) {
            out.push(0);
        }
        Ok(PrimitiveResult::default()
            .output("out", out)
            .check("T-NONEMPTY-001", !src.is_empty()))
    }
}

/// `f64(byte) * factor + noise`, little-endian; `max_abs` distance.
struct Scale {
    noise: Arc<AtomicU64>,
}

fn decode(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

impl Primitive for Scale {
    fn run(&self, call: &PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError> {
        let src = call.input("src").unwrap_or_default();
        let factor = call.param("factor").and_then(Value::as_f64).unwrap_or(1.0);
        let noise = f64::from_bits(self.noise.load(Ordering::SeqCst));
        let out: Vec<u8> = src
            .iter()
            .flat_map(|b| (f64::from(*b) * factor + noise).to_le_bytes())
            .collect();
        Ok(PrimitiveResult::default().output("vec", out))
    }

    fn distance(&self, _: &str, bound: &Bound, recorded: &[u8], recomputed: &[u8]) -> Option<f64> {
        if bound.name != "max_abs" && bound.name != "eval_loss" {
            return None;
        }
        let (a, b) = (decode(recorded), decode(recomputed));
        if a.len() != b.len() {
            return Some(f64::INFINITY);
        }
        Some(
            a.iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max),
        )
    }
}

fn env(cpu: &str) -> RunEnv {
    RunEnv {
        apr_version: "0.77.0".into(),
        apr_build_sha256: sha256_hex(b"apr"),
        execution_class: ExecutionClass {
            target_triple: "x86_64-unknown-linux-gnu".into(),
            cpu_features: cpu.into(),
            math: "first-party".into(),
            device: "cpu".into(),
            apr_build: sha256_hex(b"apr"),
            engine: None,
        },
        contract_index_sha256: sha256_hex(b"index"),
    }
}

struct Fx {
    _dir: tempfile::TempDir,
    registry: Registry,
    handlers: Handlers,
    store: BlobStore,
    env: RunEnv,
    noise: Arc<AtomicU64>,
    flip: Arc<AtomicBool>,
}

impl Fx {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("tmp");
        let mut registry = Registry::new();
        for text in [COPY, SCALE] {
            registry
                .register(PrimitiveManifest::from_yaml_str(text).expect("manifest"))
                .expect("register");
        }
        let noise = Arc::new(AtomicU64::new(0.0_f64.to_bits()));
        let flip = Arc::new(AtomicBool::new(false));
        let mut handlers = Handlers::new();
        handlers
            .register("t.copy", Copy { flip: flip.clone() })
            .expect("copy");
        handlers
            .register(
                "t.scale",
                Scale {
                    noise: noise.clone(),
                },
            )
            .expect("scale");
        let store = BlobStore::at(dir.path().join("blobs"));
        Self {
            _dir: dir,
            registry,
            handlers,
            store,
            env: env("avx2-fma"),
            noise,
            flip,
        }
    }

    fn engine(&self) -> Engine<'_> {
        self.engine_in(&self.env)
    }

    fn engine_in<'a>(&'a self, env: &'a RunEnv) -> Engine<'a> {
        Engine {
            shapes: CheckContext {
                registry: &self.registry,
                contract_ids: None,
            },
            handlers: &self.handlers,
            store: &self.store,
            env,
        }
    }

    fn set_noise(&self, x: f64) {
        self.noise.store(x.to_bits(), Ordering::SeqCst);
    }
}

fn nb() -> Notebook {
    Notebook::from_yaml_str(NB).expect("notebook")
}

fn inputs(bytes: &[u8]) -> RefBytes {
    BTreeMap::from([("raw".to_string(), bytes.to_vec())])
}

/// Run, pin and round-trip the log through its text form.
fn recorded(fx: &Fx) -> (Notebook, Vec<RecordLine>, RunRecord) {
    let run = fx.engine().run(&nb(), &inputs(b"abc")).expect("run");
    let lines = parse_log(&run.to_jsonl().expect("jsonl")).expect("parse");
    (run.pin(&nb()), lines, run)
}

/// Rebuild a valid chain after editing entries: a forger who re-hashes everything.
fn reforge(
    nb: &Notebook,
    lines: &[RecordLine],
    edit: &dyn Fn(&mut Map<String, Value>),
) -> (Notebook, Vec<RecordLine>) {
    let mut w = ChainWriter::new(&nb.notebook);
    for line in lines {
        let mut e = line.entry.clone();
        e.remove("prev_hash");
        e.remove("seq");
        edit(&mut e);
        w.append(e, line.observed.clone()).expect("append");
    }
    let mut nb = nb.clone();
    nb.record = Some(Record {
        chain_head: Some(w.head().to_string()),
        log_path: None,
    });
    (nb, w.lines().to_vec())
}

#[test]
fn plan_is_file_order_with_deps() {
    let fx = Fx::new();
    let plan = fx.engine().plan(&nb()).expect("plan");
    let ids: Vec<&str> = plan.steps.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, ["intro", "rev", "sc"]);
    assert_eq!(plan.steps[0].kind, StepKind::Prose);
    assert!(plan.steps[0].refs.is_empty());
    assert_eq!(
        plan.steps[1].refs,
        BTreeSet::from(["inputs.raw".to_string()])
    );
    assert!(plan.steps[1].deps.is_empty());
    assert_eq!(plan.steps[2].deps, BTreeSet::from([1]));
}

#[test]
fn plan_refusals_map_to_exit_codes() {
    let fx = Fx::new();
    let mut bare = Handlers::new();
    bare.register(
        "t.copy",
        Copy {
            flip: fx.flip.clone(),
        },
    )
    .expect("copy");
    let mut e = fx.engine();
    e.handlers = &bare;
    let err = e.plan(&nb()).expect_err("no handler");
    assert!(matches!(err, EngineError::NoHandler { .. }), "{err}");
    assert_eq!(err.exit_code(), ExitCode::NotImplemented);

    let unregistered = NB.replace("t.scale", "t.other");
    let err = fx
        .engine()
        .plan(&Notebook::from_yaml_str(&unregistered).expect("nb"))
        .expect_err("shape");
    assert_eq!(err.exit_code(), ExitCode::InputUnusable);
    assert!(err.to_string().contains("NB-PRIM-001"), "{err}");

    let external = "notebook: x\nversion: 1\nstate: draft\nsteps: [{id: e, external: {tool: t}}]\n";
    let err = fx
        .engine()
        .plan(&Notebook::from_yaml_str(external).expect("nb"))
        .expect_err("external");
    assert_eq!(err.exit_code(), ExitCode::NotImplemented);
}

#[test]
fn unregistered_primitive_is_refused_without_shapes() {
    let fx = Fx::new();
    let mut step = nb().steps[1].clone();
    step.primitive = Some("t.none".into());
    let err = fx.engine().manifest(&step).expect_err("unregistered");
    assert!(matches!(err, EngineError::Unregistered { .. }));
    assert_eq!(err.exit_code(), ExitCode::InputUnusable);
    let positions = BTreeMap::from([("rev", 1)]);
    let mut kindless = step.clone();
    kindless.primitive = None;
    assert!(matches!(
        fx.engine().plan_step(0, &kindless, &positions),
        Err(EngineError::Order { .. })
    ));
    let mut dangling = nb().steps[2].clone();
    dangling.params.insert("src".into(), json!("gone.out"));
    assert!(matches!(
        fx.engine().plan_step(2, &dangling, &positions),
        Err(EngineError::Order { .. })
    ));
}

fn node(index: usize, deps: &[usize]) -> PlannedStep {
    PlannedStep {
        index,
        id: format!("s{index}"),
        kind: StepKind::Primitive,
        refs: BTreeSet::new(),
        deps: deps.iter().copied().collect(),
    }
}

#[test]
fn topo_order_sorts_and_refuses_cycles() {
    let order = topo_order(vec![node(0, &[1]), node(1, &[]), node(2, &[0, 1])]).expect("dag");
    let got: Vec<usize> = order.iter().map(|p| p.index).collect();
    assert_eq!(got, [1, 0, 2]);
    let err = topo_order(vec![node(0, &[1]), node(1, &[0]), node(2, &[])]).expect_err("cycle");
    assert!(matches!(err, EngineError::Order { ref step, .. } if step == "s0"));
    assert!(topo_order(vec![node(0, &[0])]).is_err(), "self loop");
}

#[test]
fn step_refs_reads_ref_and_ref_lists_only() {
    let m = PrimitiveManifest::from_yaml_str(
        "primitive: t.many\nbinds: x\nprovider: owned\nwasm_replay: exact\nparams:\n  a: { type: ref }\n  b: { type: list, items: ref }\n  c: { type: string }\n  d: { type: list, items: string }\n",
    )
    .expect("manifest");
    let step = Step {
        params: BTreeMap::from([
            ("a".to_string(), json!("inputs.x")),
            ("b".to_string(), json!(["s.o", "inputs.y"])),
            ("c".to_string(), json!("not.ref")),
            ("d".to_string(), json!(["no.pe"])),
            ("z".to_string(), json!("undeclared.param")),
        ]),
        ..nb().steps[1].clone()
    };
    let refs: Vec<String> = step_refs(&step, &m).into_iter().collect();
    assert_eq!(refs, ["inputs.x", "inputs.y", "s.o"]);
    let mut odd = step;
    odd.params = BTreeMap::from([("a".to_string(), json!(1))]);
    assert!(step_refs(&odd, &m).is_empty());
}

#[test]
fn run_records_every_step_and_fills_the_store() {
    let fx = Fx::new();
    let run = fx.engine().run(&nb(), &inputs(b"abc")).expect("run");
    assert_eq!(run.exit_code(), ExitCode::Pass);
    let lines = run.lines();
    assert_eq!(lines.len(), 3);
    let kinds: Vec<_> = lines.iter().map(|l| l.entry["step_kind"].clone()).collect();
    assert_eq!(
        kinds,
        [json!("prose"), json!("primitive"), json!("primitive")]
    );
    assert!(lines.iter().all(|l| l.observed.is_empty()));
    assert_eq!(
        verify_chain("demo", lines, Some(run.head())),
        Ok(run.head().to_string())
    );

    let rev = &lines[1].entry;
    for key in [
        "manifest_sha256",
        "apr_version",
        "apr_build_sha256",
        "execution_class",
        "input_hashes",
        "output_hashes",
        "compare_rule",
        "contract_verdicts",
        "contract_index_sha256",
    ] {
        assert!(rev.contains_key(key), "{key}");
    }
    assert!(!lines[0].entry.contains_key("manifest_sha256"));
    assert_eq!(rev["input_hashes"]["inputs.raw"], json!(sha256_hex(b"abc")));
    assert_eq!(rev["output_hashes"]["out"], json!(sha256_hex(b"cba")));
    assert_eq!(rev["compare_rule"], json!({"out": "bytes"}));
    assert_eq!(
        rev["contract_verdicts"],
        json!({"T-COPY-001": "build", "T-NONEMPTY-001": "pass"})
    );
    assert_eq!(lines[2].entry["compare_rule"], json!({"vec": "float"}));
    assert_eq!(
        lines[2].entry["input_hashes"]["rev.out"],
        json!(sha256_hex(b"cba"))
    );
    assert!(lines[2].entry["execution_class"].get("engine").is_none());

    assert_eq!(
        fx.store.get(&sha256_hex(b"abc")).expect("input blob"),
        b"abc"
    );
    assert_eq!(
        fx.store.get(&sha256_hex(b"cba")).expect("output blob"),
        b"cba"
    );
    let vec_hash = run.output_hash("sc", "vec").expect("vec");
    assert_eq!(
        decode(&fx.store.get(vec_hash).expect("vec blob")),
        [297.0, 294.0, 291.0]
    );
    assert!(run.output_hash("sc", "nope").is_none());
    assert!(run.output_hash("nope", "vec").is_none());
}

#[test]
fn run_is_byte_deterministic() {
    let a = Fx::new();
    let b = Fx::new();
    let ra = a.engine().run(&nb(), &inputs(b"abc")).expect("a");
    let rb = b.engine().run(&nb(), &inputs(b"abc")).expect("b");
    assert_eq!(ra.to_jsonl().expect("a"), rb.to_jsonl().expect("b"));
    assert_eq!(ra.head(), rb.head());
    let rc = a.engine().run(&nb(), &inputs(b"abd")).expect("c");
    assert_ne!(ra.head(), rc.head());
}

#[test]
fn pin_fills_output_hashes_and_head() {
    let fx = Fx::new();
    let mut base = nb();
    base.record = Some(Record {
        chain_head: None,
        log_path: Some("demo.record.jsonl".into()),
    });
    let run = fx.engine().run(&base, &inputs(b"abc")).expect("run");
    let pinned = run.pin(&base);
    let rec = pinned.record.expect("record");
    assert_eq!(rec.chain_head.as_deref(), Some(run.head()));
    assert_eq!(rec.log_path.as_deref(), Some("demo.record.jsonl"));
    assert_eq!(
        pinned.steps[1].outputs[0].sha256.as_deref(),
        Some(sha256_hex(b"cba").as_str())
    );
}

#[test]
fn verify_round_trip_in_the_same_class() {
    let fx = Fx::new();
    let (pinned, lines, run) = recorded(&fx);
    let report = fx
        .engine()
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect("verify");
    assert_eq!(report.exit_code(), ExitCode::Pass);
    assert_eq!(report.head, run.head());
    let printed: Vec<String> = report.receipts.iter().map(ToString::to_string).collect();
    assert_eq!(printed, ["rev.out: bytes match", "sc.vec: bytes match"]);
    assert!(report.red_contracts.is_empty());
}

#[test]
fn verify_offline_reads_inputs_from_the_store() {
    let fx = Fx::new();
    let (pinned, lines, _) = recorded(&fx);
    let report = fx
        .engine()
        .verify(&pinned, &lines, &RefBytes::new())
        .expect("verify");
    assert_eq!(report.exit_code(), ExitCode::Pass);
    fs_remove(&fx, &sha256_hex(b"abc"));
    let err = fx
        .engine()
        .verify(&pinned, &lines, &RefBytes::new())
        .expect_err("absent");
    assert!(matches!(err, EngineError::InputMissing(_)));
    assert_eq!(err.exit_code(), ExitCode::InputMissing);
}

fn fs_remove(fx: &Fx, hash: &str) {
    std::fs::remove_file(fx.store.path_for(hash).expect("path")).expect("remove");
}

/// NB-CHAIN-001: an edit of the notebook, the record or an input fails before anything runs.
#[test]
fn tampering_is_caught_before_anything_runs() {
    let fx = Fx::new();
    let (pinned, lines, _) = recorded(&fx);
    let calls_before = fx.store.root().read_dir().expect("dir").count();

    let mut prose = pinned.clone();
    prose.steps[0].prose = Some("Edited.".into());
    let mut factor = pinned.clone();
    factor.steps[2].params.insert("factor".into(), json!(4));
    let mut out_pin = pinned.clone();
    out_pin.steps[1].outputs[0].sha256 = Some(sha256_hex(b"other"));
    let mut renamed = pinned.clone();
    renamed.notebook = "other".into();
    let mut short = lines.clone();
    short.pop();
    let mut flipped = lines.clone();
    flipped[1]
        .entry
        .insert("apr_version".into(), json!("0.0.1"));

    let cases: Vec<(&str, &Notebook, &[RecordLine], RefBytes)> = vec![
        ("prose edit", &prose, &lines, inputs(b"abc")),
        ("param edit", &factor, &lines, inputs(b"abc")),
        ("output pin", &out_pin, &lines, inputs(b"abc")),
        ("renamed", &renamed, &lines, inputs(b"abc")),
        ("truncated", &pinned, &short, inputs(b"abc")),
        ("hashed field", &pinned, &flipped, inputs(b"abc")),
        ("input bytes", &pinned, &lines, inputs(b"abd")),
    ];
    for (what, nb, lines, given) in cases {
        let err = fx.engine().verify(nb, lines, &given).expect_err(what);
        assert_eq!(err.exit_code(), ExitCode::GateRejected, "{what}: {err}");
    }
    assert_eq!(
        fx.store.root().read_dir().expect("dir").count(),
        calls_before,
        "nothing new was stored"
    );
}

/// A forger who re-hashes the whole chain is still caught by binding it to the notebook.
#[test]
fn reforged_chains_are_bound_to_the_notebook() {
    let fx = Fx::new();
    let (pinned, lines, _) = recorded(&fx);
    let on = |id: &'static str, f: fn(&mut Map<String, Value>)| {
        move |e: &mut Map<String, Value>| {
            if e["step_id"] == json!(id) {
                f(e);
            }
        }
    };
    let edits: Vec<(&str, Box<dyn Fn(&mut Map<String, Value>)>)> = vec![
        (
            "step id",
            Box::new(on("intro", |e| {
                e.insert("step_id".into(), json!("x"));
            })),
        ),
        (
            "step kind",
            Box::new(on("intro", |e| {
                e.insert("step_kind".into(), json!("inert"));
            })),
        ),
        (
            "manifest",
            Box::new(on("rev", |e| {
                e.insert("manifest_sha256".into(), json!(sha256_hex(b"m")));
            })),
        ),
        (
            "compare rule",
            Box::new(on("sc", |e| {
                e.insert("compare_rule".into(), json!({"vec": "bytes"}));
            })),
        ),
        (
            "class",
            Box::new(on("sc", |e| {
                e.remove("execution_class");
            })),
        ),
        (
            "outputs malformed",
            Box::new(on("rev", |e| {
                e.insert("output_hashes".into(), json!({"out": "x"}));
            })),
        ),
        (
            "outputs keys",
            Box::new(on("rev", |e| {
                e.insert("output_hashes".into(), json!({}));
            })),
        ),
        (
            "output pinned",
            Box::new(on("rev", |e| {
                e.insert("output_hashes".into(), json!({"out": sha256_hex(b"o")}));
            })),
        ),
        (
            "inputs missing",
            Box::new(on("rev", |e| {
                e.remove("input_hashes");
            })),
        ),
        (
            "inputs keys",
            Box::new(on("rev", |e| {
                e.insert("input_hashes".into(), json!({}));
            })),
        ),
        (
            "broken link",
            Box::new(on("sc", |e| {
                e.insert("input_hashes".into(), json!({"rev.out": sha256_hex(b"x")}));
            })),
        ),
        (
            "decl",
            Box::new(on("sc", |e| {
                e.insert("step_decl_sha256".into(), json!(sha256_hex(b"d")));
            })),
        ),
    ];
    for (what, edit) in &edits {
        let (nb, forged) = reforge(&pinned, &lines, edit.as_ref());
        let err = fx
            .engine()
            .verify(&nb, &forged, &inputs(b"abc"))
            .expect_err(what);
        assert!(matches!(err, EngineError::Tamper { .. }), "{what}: {err}");
        assert_eq!(err.exit_code(), ExitCode::GateRejected);
    }
    // An unedited re-forge is the same chain and still verifies.
    let (nb, same) = reforge(&pinned, &lines, &|_| {});
    assert!(fx.engine().verify(&nb, &same, &inputs(b"abc")).is_ok());
}

#[test]
fn bind_reports_entry_count_and_reused_input_hashes() {
    let fx = Fx::new();
    let draft = nb();
    let (_, lines, _) = recorded(&fx);
    let err = fx
        .engine()
        .verify(&draft, &lines[..2], &inputs(b"abc"))
        .expect_err("short");
    assert!(
        matches!(err, EngineError::Tamper { step: None, .. }),
        "{err}"
    );
    assert!(err
        .to_string()
        .starts_with("record does not match the notebook: "));

    let mut links = Links::default();
    links.inputs.insert("inputs.raw".into(), sha256_hex(b"zzz"));
    let plan = fx.engine().plan(&draft).expect("plan");
    let err = bind_inputs(&draft.steps[1], &plan.steps[1], &lines[1].entry, &mut links)
        .expect_err("two hashes");
    assert!(err.to_string().contains("at step rev"), "{err}");
}

/// NB-REPRO-001: an unseeded source is caught by the bytes rule in the same class.
#[test]
fn nondeterminism_in_the_same_class_is_outside() {
    let fx = Fx::new();
    let (pinned, lines, _) = recorded(&fx);
    fx.set_noise(1.0e-9);
    let report = fx
        .engine()
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect("verify");
    assert_eq!(report.exit_code(), ExitCode::GateRejected);
    assert_eq!(report.receipts[1].to_string(), "sc.vec: bytes OUTSIDE");
}

/// NB-FLOAT-001: another class uses the declared bound and prints it.
#[test]
fn another_class_uses_the_bound() {
    let fx = Fx::new();
    let (pinned, lines, _) = recorded(&fx);
    let other = env("scalar");
    let e = fx.engine_in(&other);

    let report = e
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect("same bytes");
    assert_eq!(
        report.receipts[1].to_string(),
        "sc.vec: bound(max_abs, 0.000001, measured 0) match"
    );
    assert_eq!(report.receipts[0].rule, AppliedRule::Bytes);

    fx.set_noise(1.0e-9);
    let report = e.verify(&pinned, &lines, &inputs(b"abc")).expect("within");
    assert_eq!(report.exit_code(), ExitCode::Pass);
    assert_eq!(report.receipts[1].status, OutputStatus::Within);
    assert!(
        matches!(report.receipts[1].rule, AppliedRule::Bound { measured: Some(d), .. } if d > 0.0)
    );

    fx.set_noise(1.0e-3);
    let report = e.verify(&pinned, &lines, &inputs(b"abc")).expect("outside");
    assert_eq!(report.receipts[1].status, OutputStatus::Outside);
    assert_eq!(report.exit_code(), ExitCode::GateRejected);
}

#[test]
fn bytes_within_class_false_uses_the_bound_in_the_same_class() {
    let mut fx = Fx::new();
    let mut registry = Registry::new();
    registry
        .register(PrimitiveManifest::from_yaml_str(COPY).expect("copy"))
        .expect("r");
    let mut scale = PrimitiveManifest::from_yaml_str(SCALE).expect("scale");
    scale.bytes_within_class = false;
    registry.register(scale).expect("r");
    fx.registry = registry;
    let (pinned, lines, _) = recorded(&fx);
    fx.set_noise(1.0e-9);
    let report = fx
        .engine()
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect("verify");
    assert_eq!(report.receipts[1].status, OutputStatus::Within);
}

#[test]
fn absent_blobs_are_not_measured() {
    let fx = Fx::new();
    let (pinned, lines, run) = recorded(&fx);
    let other = env("scalar");
    fx.set_noise(1.0e-9);
    fs_remove(&fx, run.output_hash("sc", "vec").expect("vec"));
    let report = fx
        .engine_in(&other)
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect("verify");
    assert_eq!(report.exit_code(), ExitCode::InputMissing);
    assert!(matches!(
        report.receipts[1].status,
        OutputStatus::NotMeasured(_)
    ));
    let printed = report.receipts[1].to_string();
    assert!(
        printed.starts_with("sc.vec: bound(max_abs, 0.000001, not measured) "),
        "{printed}"
    );

    // An upstream mismatch with no stored blob leaves every later step unmeasured.
    fx.flip.store(true, Ordering::SeqCst);
    fs_remove(&fx, &sha256_hex(b"cba"));
    let report = fx
        .engine()
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect("verify");
    assert_eq!(report.receipts[0].status, OutputStatus::Outside);
    assert_eq!(
        report.receipts[1].status,
        OutputStatus::NotMeasured("input rev.out was not measured".into())
    );
    assert_eq!(report.exit_code(), ExitCode::GateRejected);
}

#[test]
fn a_mismatch_carries_the_recorded_blob_downstream() {
    let fx = Fx::new();
    let (pinned, lines, _) = recorded(&fx);
    fx.flip.store(true, Ordering::SeqCst);
    let report = fx
        .engine()
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect("verify");
    assert_eq!(report.receipts[0].status, OutputStatus::Outside);
    assert_eq!(
        report.receipts[1].status,
        OutputStatus::Match,
        "sc ran on the recorded rev.out"
    );
}

#[test]
fn corrupt_recorded_blob_is_a_gate_rejection() {
    let fx = Fx::new();
    let (pinned, lines, _) = recorded(&fx);
    fx.flip.store(true, Ordering::SeqCst);
    let path = fx.store.path_for(&sha256_hex(b"cba")).expect("p");
    std::fs::write(path, b"tampered").expect("write");
    let err = fx
        .engine()
        .verify(&pinned, &lines, &inputs(b"abc"))
        .expect_err("corrupt");
    assert_eq!(err.exit_code(), ExitCode::GateRejected);
}

#[test]
fn measure_without_a_distance_is_not_measured() {
    let fx = Fx::new();
    let step = &nb().steps[2];
    let rule = AppliedRule::Bound {
        name: "subspace".into(),
        value: 1.0,
        measured: None,
    };
    let (rule, status) = fx.engine().measure(step, "vec", rule, &[], &[]);
    assert!(matches!(status, OutputStatus::NotMeasured(_)));
    assert_eq!(rule.to_string(), "bound(subspace, 1, not measured)");
    let (rule, status) = fx
        .engine()
        .measure(step, "vec", AppliedRule::Bytes, &[], &[]);
    assert_eq!((rule, status), (AppliedRule::Bytes, OutputStatus::Outside));
    assert_eq!(with_measured(AppliedRule::Bytes, 1.0), AppliedRule::Bytes);

    let closure = |_: &PrimitiveCall<'_>| Ok(PrimitiveResult::default());
    let bound = Bound {
        name: "max_abs".into(),
        value: 1.0,
    };
    assert!(Primitive::distance(&closure, "o", &bound, &[], &[]).is_none());
}

#[test]
fn red_runtime_contract_is_recorded_and_exits_5() {
    let fx = Fx::new();
    let run = fx.engine().run(&nb(), &inputs(b"")).expect("run");
    assert_eq!(run.exit_code(), ExitCode::GateRejected);
    assert_eq!(
        run.red_contracts(),
        [("rev".to_string(), "T-NONEMPTY-001".to_string())]
    );
    assert_eq!(
        run.lines()[1].entry["contract_verdicts"]["T-NONEMPTY-001"],
        json!("fail")
    );
    let lines = run.lines().to_vec();
    let report = fx
        .engine()
        .verify(&run.pin(&nb()), &lines, &inputs(b""))
        .expect("verify");
    assert_eq!(report.red_contracts.len(), 1);
    assert_eq!(report.exit_code(), ExitCode::GateRejected);
}

fn run_with(handler: impl Primitive + 'static) -> EngineError {
    let fx = Fx::new();
    let mut handlers = Handlers::new();
    handlers.register("t.copy", handler).expect("copy");
    handlers
        .register(
            "t.scale",
            Scale {
                noise: fx.noise.clone(),
            },
        )
        .expect("scale");
    let mut e = fx.engine();
    e.handlers = &handlers;
    e.run(&nb(), &inputs(b"abc"))
        .expect_err("handler must fail")
}

#[test]
fn handlers_that_break_their_manifest_are_refused() {
    type Make = fn(&PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError>;
    let cases: [(&str, Make); 4] = [
        ("undeclared output", |_| {
            Ok(PrimitiveResult::default()
                .output("out", b"x".to_vec())
                .output("extra", b"y".to_vec())
                .check("T-NONEMPTY-001", true))
        }),
        ("missing output", |_| {
            Ok(PrimitiveResult::default().check("T-NONEMPTY-001", true))
        }),
        ("undeclared check", |_| {
            Ok(PrimitiveResult::default()
                .output("out", b"x".to_vec())
                .check("T-NONEMPTY-001", true)
                .check("T-COPY-001", true))
        }),
        ("missing check", |_| {
            Ok(PrimitiveResult::default().output("out", b"x".to_vec()))
        }),
    ];
    for (what, make) in cases {
        let err = run_with(make);
        assert!(matches!(err, EngineError::Handler { .. }), "{what}: {err}");
        assert_eq!(err.exit_code(), ExitCode::GateRejected);
    }
}

#[test]
fn primitive_errors_keep_their_exit_code() {
    let err =
        run_with(|_: &PrimitiveCall<'_>| Err(PrimitiveError::new(ExitCode::Refused, "refused")));
    assert_eq!(err.exit_code(), ExitCode::Refused);
    assert_eq!(err.to_string(), "step rev: refused");
}

#[test]
fn primitive_call_accessors() {
    let step = nb().steps[1].clone();
    let manifest = PrimitiveManifest::from_yaml_str(COPY).expect("m");
    let refs = BTreeMap::from([("inputs.raw".to_string(), b"abc".to_vec())]);
    let call = PrimitiveCall {
        step: &step,
        manifest: &manifest,
        refs: &refs,
    };
    assert_eq!(call.input("src"), Some(&b"abc"[..]));
    assert_eq!(call.input("nope"), None);
    assert_eq!(call.ref_bytes("inputs.raw"), Some(&b"abc"[..]));
    assert_eq!(call.refs().len(), 1);
    assert_eq!(call.param("src"), Some(&json!("inputs.raw")));
}

#[test]
fn input_staging_errors() {
    let fx = Fx::new();
    let mut extra = inputs(b"abc");
    extra.insert("other".into(), b"x".to_vec());
    let err = fx.engine().run(&nb(), &extra).expect_err("unknown");
    assert!(matches!(err, EngineError::UnknownInput(_)));
    assert_eq!(err.exit_code(), ExitCode::InputUnusable);

    let err = fx
        .engine()
        .run(&nb(), &RefBytes::new())
        .expect_err("missing");
    assert_eq!(err.exit_code(), ExitCode::InputMissing);

    let mut pinned_input = nb();
    pinned_input.inputs[0].sha256 = Some(sha256_hex(b"abc"));
    let err = fx
        .engine()
        .run(&pinned_input, &inputs(b"abd"))
        .expect_err("pin");
    assert!(matches!(err, EngineError::InputHash { .. }), "{err}");
    assert_eq!(err.exit_code(), ExitCode::GateRejected);
    // `--offline`: absent bytes, absent blob, then present blob.
    let err = fx
        .engine()
        .run(&pinned_input, &RefBytes::new())
        .expect_err("offline");
    assert_eq!(err.exit_code(), ExitCode::InputMissing);
    fx.store.put(b"abc").expect("put");
    assert!(fx.engine().run(&pinned_input, &RefBytes::new()).is_ok());
    // A malformed pin is a blob-store refusal, not a panic.
    pinned_input.inputs[0].sha256 = Some("ABC".into());
    let err = fx
        .engine()
        .input_from_store("raw", [Some("ABC"), None])
        .expect_err("bad");
    assert_eq!(err.exit_code(), ExitCode::InputUnusable);
}

#[test]
fn malformed_environment_is_refused() {
    let fx = Fx::new();
    let mut cases = vec![env("x"), env("x"), env("x")];
    cases[0].apr_version.clear();
    cases[1].apr_build_sha256 = "x".into();
    cases[2].contract_index_sha256 = "x".into();
    for bad in &cases {
        let err = fx
            .engine_in(bad)
            .run(&nb(), &inputs(b"abc"))
            .expect_err("env");
        assert!(matches!(err, EngineError::Env(_)));
        assert_eq!(err.exit_code(), ExitCode::InputUnusable);
        assert!(fx
            .engine_in(bad)
            .verify(&nb(), &[], &inputs(b"abc"))
            .is_err());
    }
}

#[test]
fn execution_class_value_includes_engine_only_when_set() {
    let mut class = env("x").execution_class;
    assert_eq!(class.to_value().as_object().map(Map::len), Some(5));
    class.engine = Some("wasm:1".into());
    assert_eq!(class.to_value()["engine"], json!("wasm:1"));
}

#[test]
fn handlers_registry_refuses_duplicates() {
    let fx = Fx::new();
    let mut h = Handlers::new();
    assert!(h.is_empty());
    h.register(
        "t.copy",
        Copy {
            flip: fx.flip.clone(),
        },
    )
    .expect("first");
    let err = h
        .register(
            "t.copy",
            Copy {
                flip: fx.flip.clone(),
            },
        )
        .expect_err("dup");
    assert!(matches!(err, EngineError::DuplicateHandler(_)));
    assert_eq!(err.exit_code(), ExitCode::InputUnusable);
    assert_eq!(h.len(), 1);
    assert!(h.get("t.copy").is_some());
    assert!(h.get("t.none").is_none());
    assert_eq!(format!("{h:?}"), "Handlers { by_name: [\"t.copy\"] }");
}

#[test]
fn verify_report_exit_code_table() {
    let r = |status: OutputStatus| OutputReceipt {
        step: "s".into(),
        output: "o".into(),
        rule: AppliedRule::Bytes,
        status,
    };
    let nm = || OutputStatus::NotMeasured("x".into());
    let cases = [
        (vec![], vec![], ExitCode::Pass),
        (
            vec![r(OutputStatus::Match), r(OutputStatus::Within)],
            vec![],
            ExitCode::Pass,
        ),
        (vec![r(nm())], vec![], ExitCode::InputMissing),
        (
            vec![r(nm()), r(OutputStatus::Outside)],
            vec![],
            ExitCode::GateRejected,
        ),
        (
            vec![r(nm())],
            vec![("s".to_string(), "c".to_string())],
            ExitCode::GateRejected,
        ),
    ];
    for (receipts, red_contracts, want) in cases {
        let report = VerifyReport {
            head: String::new(),
            receipts,
            red_contracts,
        };
        assert_eq!(report.exit_code(), want);
    }
    assert_eq!(r(OutputStatus::Within).to_string(), "s.o: bytes within");
}

#[test]
fn error_exit_codes_and_messages() {
    let chain = EngineError::from(crate::record::ChainError::Seq { index: 1 });
    assert_eq!(chain.exit_code(), ExitCode::GateRejected);
    let record = EngineError::from(RecordError::Field("step_id"));
    assert_eq!(record.exit_code(), ExitCode::InputUnusable);
    let blob = EngineError::from(BlobError::Missing("x".into()));
    assert_eq!(blob.exit_code(), ExitCode::InputMissing);
    let manifest = EngineError::from(ManifestError::Duplicate("x".into()));
    assert_eq!(manifest.exit_code(), ExitCode::InputUnusable);
    let shapes = EngineError::Shapes(ShapeReport::default());
    assert_eq!(shapes.to_string(), "shape check failed: ");
    assert_eq!(Verdict::Build.as_str(), "build");
    assert_eq!(compare_str(CompareClass::Metric), "metric");
}

#[test]
fn p2_metric_output_uses_metric_bound_not_bytes() {
    let mut fx = Fx::new();
    let mut m = PrimitiveManifest::from_yaml_str(SCALE).expect("m");
    (m.primitive, m.bytes_within_class) = ("t.metric".into(), false);
    let spec = m.outputs.get_mut("vec").expect("vec");
    (spec.compare, spec.default_bound) = (CompareClass::Metric, None);
    fx.registry.register(m.clone()).expect("reg");
    let h = Scale {
        noise: fx.noise.clone(),
    };
    fx.handlers.register("t.metric", h).expect("h");
    let nb_yaml = "notebook: m\nversion: 1\nstate: draft\ninputs: [{ id: raw, path: raw.bin }]\nsteps:\n  - { id: t, primitive: t.metric, with: { src: inputs.raw, factor: 1 }, outputs: [{ id: vec, compare: metric, metric: { name: eval_loss, data: inputs.raw, bound: 0.02 } }] }\n";
    let (mut nb, raw) = (Notebook::from_yaml_str(nb_yaml).expect("p"), inputs(b"abc"));
    let run = fx.engine().run(&nb, &raw).expect("run");
    let (pinned, lines) = (run.pin(&nb), run.lines().to_vec());

    fx.set_noise(0.01);
    let r = fx.engine().verify(&pinned, &lines, &raw).expect("v1");
    assert_eq!(r.exit_code(), ExitCode::Pass);
    assert_eq!(r.receipts[0].status, OutputStatus::Within);
    assert!(matches!(&r.receipts[0].rule, AppliedRule::Bound { name, .. } if name == "eval_loss"));

    fx.set_noise(0.05);
    let r = fx.engine().verify(&pinned, &lines, &raw).expect("v2");
    assert_eq!(r.receipts[0].status, OutputStatus::Outside);
    assert!(matches!(r.receipts[0].rule, AppliedRule::Bound { .. }));

    m.bytes_within_class = true;
    let b = Bound {
        name: "eval_loss".into(),
        value: 0.02,
    };
    m.outputs.get_mut("vec").expect("v").default_bound = Some(b);
    (fx.registry, nb.steps[0].outputs[0].metric) = (Registry::new(), None);
    fx.registry.register(m).expect("reg2");
    fx.set_noise(0.0);
    let run2 = fx.engine().run(&nb, &raw).expect("run2");
    let other = env("scalar");
    fx.set_noise(0.01);
    let e2 = fx.engine_in(&other);
    let r2 = e2.verify(&run2.pin(&nb), run2.lines(), &raw).expect("v3");
    assert_eq!(r2.exit_code(), ExitCode::Pass);
    assert_eq!(r2.receipts[0].status, OutputStatus::Within);
}
