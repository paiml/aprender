//! `apr notebook` command dispatch (NB-CLI-001; APR-BIO-NB-001 Phase 1).
//!
//! `lint`, `score`, `comply` and `plan` each take the notebook text and the primitive
//! [`Registry`] and return a [`CommandOutcome`]: the exit code the process exits with and the
//! exact text it prints. Nothing here reads a file, a clock or the environment, and no process
//! is spawned, so two calls with the same inputs return the same bytes.
//!
//! Exit codes (Part II, Section 8):
//!
//! - `0` ([`ExitCode::Pass`]): the command passed;
//! - `4` ([`ExitCode::InputUnusable`]): the file is not a notebook, or a shape is violated;
//! - `12` ([`ExitCode::NotImplemented`]): the only shape violations are `external` steps;
//! - `5` ([`ExitCode::GateRejected`]): a lint error, or a failed `comply` part.
//!
//! `lint`, `score` and `plan` stop at the shape gate and print its report. `comply` runs the
//! shapes as one of its parts, so a shape violation there is reported as a failed part (`5`).
//!
//! Output: [`OutputFormat::Text`] is the report's text form, ending in its `exit` line.
//! [`OutputFormat::Json`] is the RFC 8785 canonical form of the same report, on one line
//! followed by a newline. A report whose strings cannot be canonicalised is refused as
//! [`ExitCode::InputUnusable`] with a one-line JSON error, never printed unhashed.
//!
//! Contract ids are checked (`NB-CONTRACT-001`) whenever the caller passes `Some(ids)` to
//! [`run_comply_with_contracts`] (or `None` to skip contract-id indexing when no contract
//! registry is loaded).

use crate::audit::{comply, lint, score, ComplyConfig, VerifyOutcome};
use crate::engine::{Plan, PlannedStep};
use crate::manifest::{parse_ref, ParamType, Registry};
use crate::record::RecordLine;
use crate::report::Report;
use crate::schema::{Notebook, Step};
use crate::shapes::{check, CheckContext};
use crate::ExitCode;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// How a command prints its report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// The human-readable listing, ending in its `exit` line.
    Text,
    /// The RFC 8785 canonical JSON of the report, on one line.
    Json,
}

/// What a command returns: the process exit code and the exact stdout text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutcome {
    /// The `apr` exit code.
    pub exit_code: ExitCode,
    /// Everything the command prints on stdout.
    pub stdout: String,
}

/// A notebook refused at parse time (exit `4`).
struct ParseFailure {
    message: String,
}

impl Report for ParseFailure {
    fn kind(&self) -> &'static str {
        "error"
    }

    fn exit_code(&self) -> ExitCode {
        ExitCode::InputUnusable
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("error".into(), Value::String(self.message.clone()));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        vec![format!("error: {}", self.message)]
    }
}

/// The one-line JSON error used when a report cannot be canonicalised.
fn error_json(message: &str) -> String {
    let mut m = Map::new();
    m.insert("error".into(), Value::String(message.into()));
    Value::Object(m).to_string()
}

/// Render `report` in `fmt`, with the report's own exit code.
fn render(report: &dyn Report, fmt: OutputFormat) -> CommandOutcome {
    let exit_code = report.exit_code();
    let stdout = match fmt {
        OutputFormat::Text => report.to_text(),
        OutputFormat::Json => match report.to_canonical_json() {
            Ok(json) => format!("{json}\n"),
            Err(refusal) => {
                return CommandOutcome {
                    exit_code: ExitCode::InputUnusable,
                    stdout: format!("{}\n", error_json(&refusal.to_string())),
                };
            }
        },
    };
    CommandOutcome { exit_code, stdout }
}

/// Parse `yaml` as a notebook, or the rendered parse failure.
fn parse(yaml: &str, fmt: OutputFormat) -> Result<Notebook, CommandOutcome> {
    Notebook::from_yaml_str(yaml).map_err(|e| {
        render(
            &ParseFailure {
                message: e.to_string(),
            },
            fmt,
        )
    })
}

/// Parse `yaml`, refuse it at the shape gate, then hand the notebook to `run`.
fn gated(
    yaml: &str,
    registry: &Registry,
    fmt: OutputFormat,
    run: impl FnOnce(&Notebook) -> CommandOutcome,
) -> CommandOutcome {
    let nb = match parse(yaml, fmt) {
        Ok(nb) => nb,
        Err(outcome) => return outcome,
    };
    let shapes = check(
        &nb,
        CheckContext {
            registry,
            contract_ids: None,
        },
    );
    if shapes.is_ok() {
        run(&nb)
    } else {
        render(&shapes, fmt)
    }
}

/// `apr notebook lint`: the Section 8 lint rules over a notebook that passes the shapes.
///
/// Exits `5` on any error-level finding, `0` otherwise (warnings do not fail).
#[must_use]
pub fn run_lint(yaml: &str, registry: &Registry, fmt: OutputFormat) -> CommandOutcome {
    gated(yaml, registry, fmt, |nb| render(&lint(nb, registry), fmt))
}

/// `apr notebook score`: the fixed 0–100 rubric, both the total and the owned score.
///
/// Exits `0` on any notebook that passes the shapes; the record is empty, so the contract
/// component counts only what the declaration alone shows.
#[must_use]
pub fn run_score(yaml: &str, registry: &Registry, fmt: OutputFormat) -> CommandOutcome {
    gated(yaml, registry, fmt, |nb| {
        render(&score(nb, registry, &[], &BTreeMap::new()), fmt)
    })
}

/// `apr notebook comply`: every failing gate part, against `record_lines`, `config` and `verify`.
///
/// Convenience wrapper for [`run_comply_with_contracts`] with `contract_ids = None`.
/// Exits `0` only when every part passes, `5` otherwise.
#[must_use]
pub fn run_comply(
    yaml: &str,
    registry: &Registry,
    record_lines: &[RecordLine],
    config: &ComplyConfig,
    verify: VerifyOutcome<'_>,
    fmt: OutputFormat,
) -> CommandOutcome {
    run_comply_with_contracts(yaml, registry, None, record_lines, config, verify, fmt)
}

/// `apr notebook comply` with an optional known-contract id set (`NB-CONTRACT-001`).
///
/// When `contract_ids` is `Some`, every contract id cited on a step (`step.contracts`) must
/// appear in the set; unknown ids fail the `shapes` part with `NB-CONTRACT-001`.
#[must_use]
pub fn run_comply_with_contracts(
    yaml: &str,
    registry: &Registry,
    contract_ids: Option<&BTreeSet<String>>,
    record_lines: &[RecordLine],
    config: &ComplyConfig,
    verify: VerifyOutcome<'_>,
    fmt: OutputFormat,
) -> CommandOutcome {
    let nb = match parse(yaml, fmt) {
        Ok(nb) => nb,
        Err(outcome) => return outcome,
    };
    let ctx = CheckContext {
        registry,
        contract_ids,
    };
    let report = comply(&nb, ctx, record_lines, verify, config, &BTreeMap::new());
    render(&report, fmt)
}

/// `apr notebook plan`: the steps in the order they run, with what each reads.
///
/// Exits `0` on any notebook that passes the shapes.
#[must_use]
pub fn run_plan(yaml: &str, registry: &Registry, fmt: OutputFormat) -> CommandOutcome {
    gated(yaml, registry, fmt, |nb| {
        render(&plan_of(nb, registry), fmt)
    })
}

/// The plan of a notebook that passed the shapes: file order, which the shapes already make
/// a dependency order, with each step's `ref` and `list` of `ref` parameters and the
/// positions they read.
fn plan_of(nb: &Notebook, registry: &Registry) -> Plan {
    let positions: BTreeMap<&str, usize> = nb
        .steps
        .iter()
        .enumerate()
        .map(|(index, step)| (step.id.as_str(), index))
        .collect();
    let steps = nb
        .steps
        .iter()
        .enumerate()
        .filter_map(|(index, step)| {
            let kind = step.kind()?;
            let refs = read_refs(step, registry);
            let deps = refs
                .iter()
                .filter_map(|r| parse_ref(r))
                .filter(|(scope, _)| *scope != "inputs")
                .filter_map(|(scope, _)| positions.get(scope).copied())
                .collect::<BTreeSet<usize>>();
            Some(PlannedStep {
                index,
                id: step.id.clone(),
                kind,
                refs,
                deps,
            })
        })
        .collect();
    Plan { steps }
}

/// Every reference a step reads through its `ref` and `list` of `ref` parameters.
fn read_refs(step: &Step, registry: &Registry) -> BTreeSet<String> {
    let Some(manifest) = step.primitive.as_deref().and_then(|n| registry.get(n)) else {
        return BTreeSet::new();
    };
    let mut refs = BTreeSet::new();
    for (name, value) in &step.params {
        let Some(spec) = manifest.params.get(name) else {
            continue;
        };
        match (spec.ty, spec.items, value) {
            (ParamType::Ref, _, Value::String(s)) => {
                refs.insert(s.clone());
            }
            (ParamType::List, Some(ParamType::Ref), Value::Array(items)) => {
                refs.extend(items.iter().filter_map(Value::as_str).map(str::to_string));
            }
            _ => {}
        }
    }
    refs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::PrimitiveManifest;
    use crate::VerifyReport;

    const FORMATS: [OutputFormat; 2] = [OutputFormat::Text, OutputFormat::Json];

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
";

    const PROSE: &str = r"
notebook: prose-only
version: 1
state: draft
steps:
  - id: intro
    prose: Reverse the bytes.
";

    const COPY_NB: &str = r"
notebook: copy-demo
version: 1
state: draft
inputs:
  - { id: raw, path: raw.bin }
steps:
  - id: intro
    prose: Copy the raw bytes.
  - id: copy
    primitive: t.copy
    with: { src: inputs.raw }
    outputs: [ { id: out } ]
";

    const INERT: &str = r#"
notebook: imported
version: 1
state: draft
steps:
  - id: cell
    inert: { language: python, source: "print(1)" }
"#;

    const UNKNOWN_PRIMITIVE: &str = r"
notebook: broken
version: 1
state: draft
steps:
  - id: step
    primitive: nope.missing
";

    fn registry() -> Registry {
        let mut registry = Registry::new();
        registry
            .register(PrimitiveManifest::from_yaml_str(COPY).expect("manifest"))
            .expect("register");
        registry
    }

    /// A config whose score floor cannot be the reason a `comply` run fails.
    fn floor_zero() -> ComplyConfig {
        ComplyConfig {
            score_floor: 0,
            ..ComplyConfig::default()
        }
    }

    fn parsed(stdout: &str) -> Value {
        serde_json::from_str(stdout).expect("json")
    }

    #[test]
    fn valid_prose_and_primitive_notebooks_pass_in_both_formats() {
        let registry = registry();
        let verified = VerifyReport {
            head: "h".into(),
            ..VerifyReport::default()
        };
        let config = floor_zero();
        for yaml in [PROSE, COPY_NB] {
            for fmt in FORMATS {
                let outcomes = [
                    run_lint(yaml, &registry, fmt),
                    run_score(yaml, &registry, fmt),
                    run_comply(
                        yaml,
                        &registry,
                        &[],
                        &config,
                        VerifyOutcome::Report(&verified),
                        fmt,
                    ),
                    run_plan(yaml, &registry, fmt),
                ];
                for out in outcomes {
                    assert_eq!(out.exit_code, ExitCode::Pass, "{out:?}");
                    if fmt == OutputFormat::Json {
                        parsed(&out.stdout);
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_calls_are_byte_identical() {
        let registry = registry();
        for fmt in FORMATS {
            assert_eq!(
                run_lint(COPY_NB, &registry, fmt),
                run_lint(COPY_NB, &registry, fmt)
            );
            assert_eq!(
                run_score(COPY_NB, &registry, fmt),
                run_score(COPY_NB, &registry, fmt)
            );
            assert_eq!(
                run_plan(COPY_NB, &registry, fmt),
                run_plan(COPY_NB, &registry, fmt)
            );
        }
    }

    #[test]
    fn json_outputs_parse_and_name_their_report() {
        let registry = registry();
        let out = run_lint(COPY_NB, &registry, OutputFormat::Json);
        let value = parsed(&out.stdout);
        assert_eq!(value["report"], "lint");
        assert_eq!(value["exit"]["code"], 0);
        let score = run_score(COPY_NB, &registry, OutputFormat::Json);
        assert!(parsed(&score.stdout)["total"]["grade"].is_u64());
    }

    #[test]
    fn malformed_yaml_is_input_unusable_with_an_error_line() {
        let registry = registry();
        let verified = VerifyReport::default();
        for yaml in [":::", "notebook: ["] {
            for fmt in FORMATS {
                let outcomes = [
                    run_lint(yaml, &registry, fmt),
                    run_score(yaml, &registry, fmt),
                    run_comply(
                        yaml,
                        &registry,
                        &[],
                        &ComplyConfig::default(),
                        VerifyOutcome::Report(&verified),
                        fmt,
                    ),
                    run_plan(yaml, &registry, fmt),
                ];
                for out in outcomes {
                    assert_eq!(out.exit_code, ExitCode::InputUnusable, "{yaml:?}");
                    assert!(!out.stdout.is_empty());
                }
            }
        }
    }

    #[test]
    fn shape_violation_is_input_unusable_for_lint_score_and_plan() {
        let registry = registry();
        for fmt in FORMATS {
            let outcomes = [
                run_lint(UNKNOWN_PRIMITIVE, &registry, fmt),
                run_score(UNKNOWN_PRIMITIVE, &registry, fmt),
                run_plan(UNKNOWN_PRIMITIVE, &registry, fmt),
            ];
            for out in outcomes {
                assert_eq!(out.exit_code, ExitCode::InputUnusable);
                assert!(out.stdout.contains("NB-PRIM-001"), "{}", out.stdout);
            }
        }
    }

    fn verified_ok() -> VerifyReport {
        VerifyReport {
            head: "h".into(),
            ..VerifyReport::default()
        }
    }

    fn failed_parts(value: &Value) -> BTreeSet<&str> {
        value["failures"]
            .as_array()
            .expect("failures array")
            .iter()
            .map(|f| f["part"].as_str().expect("part string"))
            .collect()
    }

    #[test]
    fn comply_reports_a_shape_violation_as_a_failed_part() {
        let registry = registry();
        let verified = verified_ok();
        let out = run_comply(
            UNKNOWN_PRIMITIVE,
            &registry,
            &[],
            &floor_zero(),
            VerifyOutcome::Report(&verified),
            OutputFormat::Json,
        );
        assert_eq!(out.exit_code, ExitCode::GateRejected);
        let value = parsed(&out.stdout);
        assert_eq!(value["report"], "comply");
        assert_eq!(value["ok"], false);
        let parts = failed_parts(&value);
        assert!(parts.contains("shapes"), "{value}");
        assert!(!parts.contains("verify"), "{value}");
    }

    #[test]
    fn inert_step_fails_lint_and_names_the_rule() {
        let registry = registry();
        for fmt in FORMATS {
            let out = run_lint(INERT, &registry, fmt);
            assert_eq!(out.exit_code, ExitCode::GateRejected);
            if fmt == OutputFormat::Text {
                assert!(out.stdout.contains("NB-LINT-INERT"), "{}", out.stdout);
            }
        }
    }

    #[test]
    fn inert_step_fails_comply_and_names_the_lint_part() {
        let registry = registry();
        let verified = verified_ok();
        let out = run_comply(
            INERT,
            &registry,
            &[],
            &floor_zero(),
            VerifyOutcome::Report(&verified),
            OutputFormat::Json,
        );
        assert_eq!(out.exit_code, ExitCode::GateRejected);
        let value = parsed(&out.stdout);
        let parts = failed_parts(&value);
        assert!(parts.contains("lint"), "{value}");
        assert!(!parts.contains("shapes"), "{value}");
        assert!(!parts.contains("verify"), "{value}");
    }

    #[test]
    fn unverified_comply_names_the_verify_part() {
        let registry = registry();
        let out = run_comply(
            COPY_NB,
            &registry,
            &[],
            &floor_zero(),
            VerifyOutcome::Error("chain head does not match"),
            OutputFormat::Json,
        );
        assert_eq!(out.exit_code, ExitCode::GateRejected);
        let value = parsed(&out.stdout);
        assert_eq!(value["report"], "comply");
        assert_eq!(failed_parts(&value), BTreeSet::from(["verify"]), "{value}");
    }

    #[test]
    fn comply_fails_the_score_part_below_the_floor() {
        let registry = registry();
        let verified = verified_ok();
        let out = run_comply(
            PROSE,
            &registry,
            &[],
            &ComplyConfig::default(),
            VerifyOutcome::Report(&verified),
            OutputFormat::Json,
        );
        assert_eq!(out.exit_code, ExitCode::GateRejected);
        let value = parsed(&out.stdout);
        assert_eq!(failed_parts(&value), BTreeSet::from(["score"]), "{value}");
    }

    #[test]
    fn comply_with_contracts_enforces_nb_contract_001() {
        let registry = registry();
        let verified = verified_ok();
        let cited_nb = r"
notebook: cited
version: 1
state: draft
inputs:
  - { id: raw, path: raw.bin }
steps:
  - id: copy
    primitive: t.copy
    with: { src: inputs.raw }
    outputs: [ { id: out } ]
    contracts: [T-COPY-001]
";
        let empty = BTreeSet::new();
        let failed = run_comply_with_contracts(
            cited_nb,
            &registry,
            Some(&empty),
            &[],
            &floor_zero(),
            VerifyOutcome::Report(&verified),
            OutputFormat::Json,
        );
        assert_eq!(failed.exit_code, ExitCode::GateRejected, "{failed:?}");
        let value = parsed(&failed.stdout);
        assert_eq!(failed_parts(&value), BTreeSet::from(["shapes"]), "{value}");
        assert!(
            failed.stdout.contains("NB-CONTRACT-001"),
            "{}",
            failed.stdout
        );

        let known = BTreeSet::from(["T-COPY-001".to_string()]);
        let ok = run_comply_with_contracts(
            cited_nb,
            &registry,
            Some(&known),
            &[],
            &floor_zero(),
            VerifyOutcome::Report(&verified),
            OutputFormat::Json,
        );
        assert_eq!(ok.exit_code, ExitCode::Pass, "{ok:?}");
    }

    #[test]
    fn external_only_shape_violation_exits_not_implemented() {
        let registry = registry();
        let external_nb = r#"
notebook: ext-demo
version: 1
state: draft
steps:
  - id: ext
    external: { tool: samtools, argv: ["view"], version: "1.20" }
"#;
        for fmt in FORMATS {
            for out in [
                run_lint(external_nb, &registry, fmt),
                run_score(external_nb, &registry, fmt),
                run_plan(external_nb, &registry, fmt),
            ] {
                assert_eq!(out.exit_code, ExitCode::NotImplemented, "{out:?}");
            }
        }
    }

    #[test]
    fn render_refuses_non_nfc_json_with_input_unusable_error_json() {
        let registry = registry();
        // NFD "e\u{0301}" in a step id causes JCS canonicalisation to refuse with NotNfc.
        let nfd_nb = "notebook: nfd-demo\nversion: 1\nstate: draft\nsteps:\n  - id: \"cafe\u{0301}\"\n    prose: hello\n";
        let out = run_plan(nfd_nb, &registry, OutputFormat::Json);
        assert_eq!(out.exit_code, ExitCode::InputUnusable, "{out:?}");
        let value = parsed(&out.stdout);
        assert!(
            value["error"].as_str().is_some_and(|e| e.contains("NFC")),
            "{value}"
        );
    }

    #[test]
    fn plan_records_step_to_step_dependencies_in_json_and_ignores_non_ref_params() {
        let mut reg = registry();
        let copy_with_label = r"
primitive: t.tag
binds: t::tag
provider: owned
params:
  src: { type: ref }
  label: { type: string }
outputs:
  out: { kind: blob, compare: bytes }
wasm_replay: exact
contracts: [T-TAG-001]
";
        reg.register(PrimitiveManifest::from_yaml_str(copy_with_label).expect("manifest"))
            .expect("register");
        let chained = r"
notebook: chain-demo
version: 1
state: draft
inputs:
  - { id: raw, path: raw.bin }
steps:
  - id: intro
    prose: Step zero.
  - id: first
    primitive: t.copy
    with: { src: inputs.raw }
    outputs: [ { id: out } ]
  - id: second
    primitive: t.tag
    with: { src: first.out, label: intro.ignored }
    outputs: [ { id: out } ]
";
        let out = run_plan(chained, &reg, OutputFormat::Json);
        assert_eq!(out.exit_code, ExitCode::Pass, "{out:?}");
        let value = parsed(&out.stdout);
        let steps = value["steps"].as_array().expect("steps array");
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[1]["deps"], serde_json::json!([]));
        assert_eq!(steps[2]["deps"], serde_json::json!([1]));
        assert_eq!(steps[2]["refs"], serde_json::json!(["first.out"]));
    }

    #[test]
    fn plan_lists_steps_in_order_with_their_reads() {
        let registry = registry();
        let out = run_plan(COPY_NB, &registry, OutputFormat::Text);
        assert!(out.stdout.contains("plan: 2 steps"), "{}", out.stdout);
        assert!(
            out.stdout.contains("[1] copy (primitive) reads inputs.raw"),
            "{}",
            out.stdout
        );
    }

    #[test]
    fn comply_finalized_primitive_notebook_passes_default_floor() {
        use crate::record::{parse_log, step_decl_sha256, ChainWriter};

        let registry = registry();
        let h = "1".repeat(64);
        let finalized = format!(
            "notebook: fin-copy\nversion: 1\nstate: finalized\nrequires:\n  apr: \"=0.77.0\"\ninputs:\n  - {{ id: raw, path: raw.bin, sha256: \"{h}\" }}\nsteps:\n  - id: copy\n    primitive: t.copy\n    with: {{ src: inputs.raw }}\n    outputs: [ {{ id: out, sha256: \"{h}\" }} ]\n    contracts: [T-COPY-001]\nrecord:\n  chain_head: \"{h}\"\n"
        );
        let nb = Notebook::from_yaml_str(&finalized).expect("parse");
        let decl = step_decl_sha256(&nb.steps[0], registry.get("t.copy")).expect("decl");
        let mut cw = ChainWriter::new(&nb.notebook);
        let fields = Map::from_iter([
            ("step_id".into(), Value::String("copy".into())),
            ("step_kind".into(), Value::String("primitive".into())),
            ("step_decl_sha256".into(), Value::String(decl)),
            (
                "contract_verdicts".into(),
                serde_json::json!({ "T-COPY-001": "pass" }),
            ),
        ]);
        cw.append(fields, Map::new()).expect("append");
        let lines = parse_log(&cw.to_jsonl().expect("jsonl")).expect("log");

        let verified = verified_ok();
        let empty_fail = run_comply(
            &finalized,
            &registry,
            &[],
            &ComplyConfig::default(),
            VerifyOutcome::Report(&verified),
            OutputFormat::Json,
        );
        assert_eq!(empty_fail.exit_code, ExitCode::GateRejected);
        assert!(empty_fail
            .stdout
            .contains("owned score 80 is below repository floor 85"));

        for fmt in FORMATS {
            let out = run_comply(
                &finalized,
                &registry,
                &lines,
                &ComplyConfig::default(),
                VerifyOutcome::Report(&verified),
                fmt,
            );
            assert_eq!(out.exit_code, ExitCode::Pass, "{out:?}");
            if fmt == OutputFormat::Json {
                assert_eq!(parsed(&out.stdout)["owned_score"], 100);
            }
        }
        let known = BTreeSet::from(["T-COPY-001".to_string()]);
        let with_contracts = run_comply_with_contracts(
            &finalized,
            &registry,
            Some(&known),
            &lines,
            &ComplyConfig::default(),
            VerifyOutcome::Report(&verified),
            OutputFormat::Json,
        );
        assert_eq!(
            with_contracts.exit_code,
            ExitCode::Pass,
            "{with_contracts:?}"
        );
    }

    #[test]
    fn plan_follows_list_of_ref_parameters_matching_engine_plan() {
        use crate::blob::BlobStore;
        use crate::engine::{
            Engine, ExecutionClass, Handlers, Primitive, PrimitiveCall, PrimitiveError,
            PrimitiveResult, RunEnv,
        };

        struct Noop;
        impl Primitive for Noop {
            fn run(&self, _call: &PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError> {
                Ok(PrimitiveResult::default())
            }
        }

        let mut reg = registry();
        let merge_manifest = "primitive: t.merge\nbinds: t::merge\nprovider: owned\nparams:\n  srcs: { type: list, items: ref }\n  tags: { type: list, items: string, optional: true }\noutputs:\n  out: { kind: blob, compare: bytes }\nwasm_replay: exact\ncontracts: [T-MERGE-001]\n";
        reg.register(PrimitiveManifest::from_yaml_str(merge_manifest).expect("manifest"))
            .expect("register");
        let yaml = "notebook: list-ref-demo\nversion: 1\nstate: draft\ninputs:\n  - { id: raw, path: raw.bin }\nsteps:\n  - id: intro\n    prose: Step zero.\n  - id: first\n    primitive: t.copy\n    with: { src: inputs.raw }\n    outputs: [ { id: out } ]\n  - id: merge\n    primitive: t.merge\n    with:\n      srcs: [first.out, inputs.raw]\n      tags: [\"first.out\", \"literal.ignored\"]\n    outputs: [ { id: out } ]\n";
        let out = run_plan(yaml, &reg, OutputFormat::Json);
        assert_eq!(out.exit_code, ExitCode::Pass, "{out:?}");
        let value = parsed(&out.stdout);
        let steps = value["steps"].as_array().expect("steps array");
        assert_eq!(
            steps[2]["refs"],
            serde_json::json!(["first.out", "inputs.raw"])
        );
        assert_eq!(steps[2]["deps"], serde_json::json!([1]));

        let nb = Notebook::from_yaml_str(yaml).expect("parse");
        let dir = tempfile::tempdir().expect("tempdir");
        let store = BlobStore::at(dir.path());
        let mut handlers = Handlers::new();
        handlers.register("t.copy", Noop).expect("copy");
        handlers.register("t.merge", Noop).expect("merge");
        let hex = "a".repeat(64);
        let env = RunEnv {
            apr_version: "0.77.0".into(),
            apr_build_sha256: hex.clone(),
            execution_class: ExecutionClass {
                target_triple: "x86_64-unknown-linux-gnu".into(),
                cpu_features: "scalar".into(),
                math: "first-party".into(),
                device: "cpu".into(),
                apr_build: hex.clone(),
                engine: None,
            },
            contract_index_sha256: hex,
        };
        let engine_plan = Engine {
            shapes: CheckContext {
                registry: &reg,
                contract_ids: None,
            },
            handlers: &handlers,
            store: &store,
            env: &env,
        }
        .plan(&nb)
        .expect("engine plan");
        assert_eq!(plan_of(&nb, &reg), engine_plan);
    }
}
