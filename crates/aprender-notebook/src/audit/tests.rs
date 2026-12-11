use super::*;
use crate::engine::{AppliedRule, OutputReceipt, OutputStatus};
use crate::manifest::PrimitiveManifest;
use crate::record::{ChainWriter, RecordLine};
use crate::report::Report;
use crate::schema::Notebook;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

const HASH_A: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const HASH_B: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const HASH_C: &str = "3333333333333333333333333333333333333333333333333333333333333333";

fn registry_fixture() -> Registry {
    let mut reg = Registry::new();
    let manifests = [
        r"
primitive: bio.validate
binds: aprender_bio::validate
provider: owned
params:
  file: { type: ref, accepts: [vcf] }
  note: { type: string, optional: true }
  extra: { type: list, items: ref, optional: true }
  cfg: { type: config, schema: ValCfg, optional: true }
outputs: {}
wasm_replay: exact
contracts: [BIO-STRICT-001]
",
        r"
primitive: bio.step
binds: aprender_bio::step
provider: owned
params:
  file: { type: ref, accepts: [vcf] }
outputs:
  out: { kind: table, compare: bytes }
wasm_replay: exact
contracts: [BIO-DET-001]
",
        r"
primitive: ml.approx
binds: aprender_ml::approx
provider: owned
params:
  file: { type: ref, accepts: [vcf] }
outputs:
  model: { kind: tensor, compare: metric }
wasm_replay: tolerance
contracts: [ML-APPROX-001]
bytes_within_class: false
",
        r"
primitive: render.figure
binds: aprender_viz::figure
provider: owned
params:
  file: { type: ref, accepts: [vcf] }
  font: { type: ref, accepts: [font], optional: true }
outputs:
  fig: { kind: figure, compare: bytes }
wasm_replay: exact
contracts: [NB-RENDER-001]
",
        r"
primitive: bare.noop
binds: aprender_core::noop
provider: owned
params: {}
outputs: {}
wasm_replay: exact
contracts: []
",
    ];
    for text in manifests {
        reg.register(PrimitiveManifest::from_yaml_str(text).expect("manifest"))
            .expect("register");
    }
    reg
}

fn make_record_line(
    writer: &mut ChainWriter,
    step_id: &str,
    step_kind: &str,
    verdicts: Option<Value>,
    extra: Vec<(&str, Value)>,
) -> RecordLine {
    let mut fields = Map::new();
    fields.insert("step_id".into(), Value::String(step_id.into()));
    fields.insert("step_kind".into(), Value::String(step_kind.into()));
    fields.insert("step_decl_sha256".into(), Value::String(HASH_A.into()));
    if let Some(v) = verdicts {
        fields.insert("contract_verdicts".into(), v);
    }
    for (k, v) in extra {
        fields.insert(k.into(), v);
    }
    writer.append(fields, Map::new()).expect("append").clone()
}

fn pass_verify() -> VerifyReport {
    VerifyReport {
        head: HASH_A.into(),
        receipts: vec![OutputReceipt {
            step: "s1".into(),
            output: "out".into(),
            rule: AppliedRule::Bytes,
            status: OutputStatus::Match,
        }],
        red_contracts: Vec::new(),
    }
}

#[test]
fn config_parses_spec_example_and_comments_and_escapes() {
    let toml = format!(
        r#"
# apr-notebook.toml (repository root)
[score]
floor = 90 # inline comment

[[external.allow]]
tool = "blender-render" # contracts/tools/blender-render.yaml
versions = ">=4.2, <4.3"

[[external.allow]]
tool = "quoted#name\"\\\n\r\t"
versions = "=1.0.0"

[[plugin]]
primitive = "example.method"
path = "plugins/example.wasm"
sha256 = "{HASH_A}"
"#
    );
    let cfg = ComplyConfig::from_toml_str(&toml).expect("parse");
    assert_eq!(cfg.score_floor, 90);
    assert_eq!(cfg.external_allow.len(), 2);
    assert_eq!(cfg.external_allow[0].tool, "blender-render");
    assert_eq!(cfg.external_allow[0].versions, ">=4.2, <4.3");
    assert_eq!(cfg.external_allow[1].tool, "quoted#name\"\\\n\r\t");
    assert_eq!(cfg.plugins.len(), 1);
    assert_eq!(cfg.plugins[0].primitive, "example.method");
    assert_eq!(cfg.plugins[0].path, "plugins/example.wasm");
    assert_eq!(cfg.plugins[0].sha256, HASH_A);

    assert!(cfg.is_external_allowed("blender-render", "4.2"));
    assert!(cfg.is_external_allowed("blender-render", "4.2.5"));
    assert!(!cfg.is_external_allowed("blender-render", "4.1.9"));
    assert!(!cfg.is_external_allowed("blender-render", "4.3.0"));
    assert!(!cfg.is_external_allowed("other", "4.2.0"));

    let def = ComplyConfig::default();
    assert_eq!(def.score_floor, DEFAULT_SCORE_FLOOR);
    assert_eq!(ComplyConfig::from_toml_str("").expect("empty"), def);
}

#[test]
fn config_refuses_every_malformed_or_unknown_input() {
    let cases = [
        // Syntax errors
        ("[score", "unclosed section"),
        ("[score]\nno_equals_here\n", "missing ="),
        ("[score]\n = 10\n", "empty key"),
        ("[score]\nfloor = \n", "empty value"),
        // Unknown / duplicate sections
        ("[extra]\nx = 1\n", "unknown table"),
        ("[[extra]]\nx = 1\n", "unknown array table"),
        ("[score]\nfloor = 80\n[score]\nfloor = 85\n", "dup score"),
        // Unknown / duplicate keys
        ("floor = 85\n", "root key"),
        ("[score]\nceiling = 99\n", "unknown score key"),
        ("[score]\nfloor = 80\nfloor = 85\n", "dup floor"),
        ("[score]\nfloor = 101\n", "floor > 100"),
        ("[score]\nfloor = abc\n", "non-int floor"),
        // External allow validation
        ("[[external.allow]]\nfoo = \"bar\"\n", "unknown ext key"),
        ("[[external.allow]]\ntool = 123\n", "unquoted tool"),
        ("[[external.allow]]\ntool = \"\"\n", "empty tool"),
        (
            "[[external.allow]]\ntool = \"a\" trailing\n",
            "trailing quote",
        ),
        ("[[external.allow]]\ntool = \"unclosed\n", "unclosed str"),
        ("[[external.allow]]\ntool = \"\\q\"\n", "bad escape"),
        (
            "[[external.allow]]\ntool = \"a\"\ntool = \"b\"\nversions = \">=1\"\n",
            "dup tool",
        ),
        (
            "[[external.allow]]\ntool = \"a\"\nversions = \">=1, \"\n",
            "empty version clause",
        ),
        (
            "[[external.allow]]\ntool = \"a\"\nversions = \"bad\"\n",
            "bad version req",
        ),
        ("[[external.allow]]\nversions = \">=1\"\n", "missing tool"),
        ("[[external.allow]]\ntool = \"a\"\n", "missing versions"),
        (
            "[[external.allow]]\ntool = \"a\"\n[score]\nfloor = 80\n",
            "missing versions before next section",
        ),
        (
            "[[external.allow]]\ntool = \"a\"\nversions = 123\n",
            "unquoted versions",
        ),
        // Plugin validation
        ("[[plugin]]\nextra = \"x\"\n", "unknown plugin key"),
        ("[[plugin]]\nprimitive = 123\n", "unquoted primitive"),
        (
            "[[plugin]]\nprimitive = \"a.b\"\npath = 123\n",
            "unquoted path",
        ),
        (
            "[[plugin]]\nprimitive = \"a.b\"\npath = \"p\"\nsha256 = 123\n",
            "unquoted sha256",
        ),
        (
            "[[plugin]]\nprimitive = \"nodot\"\npath = \"p\"\nsha256 = \"1111111111111111111111111111111111111111111111111111111111111111\"\n",
            "bad plugin name",
        ),
        (
            "[[plugin]]\nprimitive = \"Bad.Name\"\npath = \"p\"\nsha256 = \"1111111111111111111111111111111111111111111111111111111111111111\"\n",
            "uppercase plugin name",
        ),
        (
            "[[plugin]]\nprimitive = \"a.b\"\npath = \"\"\nsha256 = \"1111111111111111111111111111111111111111111111111111111111111111\"\n",
            "empty path",
        ),
        (
            "[[plugin]]\nprimitive = \"a.b\"\npath = \"p\"\nsha256 = \"deadbeef\"\n",
            "bad sha256",
        ),
        (
            "[[plugin]]\npath = \"p\"\nsha256 = \"1111111111111111111111111111111111111111111111111111111111111111\"\n",
            "missing primitive",
        ),
        (
            "[[plugin]]\nprimitive = \"a.b\"\nsha256 = \"1111111111111111111111111111111111111111111111111111111111111111\"\n",
            "missing path",
        ),
        (
            "[[plugin]]\nprimitive = \"a.b\"\npath = \"p\"\n",
            "missing sha256",
        ),
    ];
    for (input, label) in cases {
        let err = ComplyConfig::from_toml_str(input).expect_err(&format!("should fail: {label}"));
        assert_eq!(err.exit_code(), ExitCode::InputUnusable, "{label}");
        assert!(!err.to_string().is_empty(), "{label}");
    }
}

#[test]
fn version_matcher_covers_all_comparators_and_invalid_inputs() {
    assert!(version_matches("4.2.1", "4.2.1"));
    assert!(version_matches("4.2.1", "=4.2.1"));
    assert!(version_matches("4", "=4.0.0"));
    assert!(version_matches("4.2", ">=4.2, <=4.2.0"));
    assert!(version_matches("4.2.1", ">4.2.0, <4.3"));
    assert!(!version_matches("4.2.0", ">4.2.0"));
    assert!(!version_matches("4.3.0", "<=4.2.9"));
    assert!(!version_matches("1.2.3.4", ">=1.0.0"));
    assert!(!version_matches("1..0", ">=1.0.0"));
    assert!(!version_matches("1.2.abc", ">=1.0.0"));
    assert!(!version_matches("abc", ">=1.0.0"));
    assert!(!version_matches("1.0.0", "not-a-req"));
}

#[test]
fn lint_detects_all_seven_rules_and_respects_draft_vs_finalized() {
    let reg = registry_fixture();

    // Draft notebook triggering:
    // - UnpinnedVersion (range)
    // - UnusedInput (unused_in; note that `note: "inputs.unused_in"` is a String param so it must NOT count as used!)
    // - ProseRun (4 consecutive scored steps: s1, s2, ext1, inert1)
    // - InertStep (inert1)
    // - ExternalStep (ext1, ext2)
    // - NonBitExactPrimitive (approx)
    // - SystemFontFigure (fig_sys; fig_pinned is clean!)
    let draft_yaml = format!(
        r#"
notebook: lint-demo
version: 1
state: draft
requires:
  apr: ">=0.77.0"
inputs:
  - {{ id: data, path: d.vcf, sha256: "{HASH_A}" }}
  - {{ id: extra_in, path: e.vcf, sha256: "{HASH_A}" }}
  - {{ id: cfg_in, path: c.vcf, sha256: "{HASH_A}" }}
  - {{ id: metric_in, path: m.vcf, sha256: "{HASH_A}" }}
  - {{ id: ext_in, path: x.vcf, sha256: "{HASH_A}" }}
  - {{ id: font, path: f.ttf, sha256: "{HASH_A}" }}
  - {{ id: unused_in, path: u.vcf, sha256: "{HASH_A}" }}
steps:
  - id: s1
    primitive: bio.validate
    with:
      file: inputs.data
      note: "inputs.unused_in"
      extra: [inputs.extra_in, inputs.undeclared]
      undeclared_param: inputs.undeclared
      cfg: {{ nested: inputs.cfg_in, flag: true, count: 3, empty: null }}
  - id: approx
    primitive: ml.approx
    with: {{ file: inputs.data }}
    outputs:
      - {{ id: model, compare: metric, metric: {{ name: loss, data: inputs.metric_in, bound: 0.1 }} }}
  - id: ext1
    external: blender-render
    with: {{ scene: inputs.ext_in }}
  - id: inert1
    inert: {{ language: python, source: "x = 1" }}
  - id: p1
    prose: "Break the run."
  - id: fig_sys
    primitive: render.figure
    with: {{ file: inputs.data }}
  - id: fig_pinned
    primitive: render.figure
    with: {{ file: inputs.data, font: inputs.font }}
  - id: ext2
    external: {{ tool: custom-tool }}
  - id: unreg
    primitive: unknown.op
  - id: malformed
"#
    );
    let nb = Notebook::from_yaml_str(&draft_yaml).expect("parse");
    let report = lint(&nb, &reg);

    assert_eq!(report.error_count(), 3);
    assert_eq!(report.warning_count(), 6);
    assert!(report.has_errors());
    assert_eq!(report.exit_code(), ExitCode::GateRejected);

    let rules: Vec<(LintRule, Option<&str>)> = report
        .findings
        .iter()
        .map(|f| (f.rule, f.step.as_deref()))
        .collect();
    assert!(rules.contains(&(LintRule::UnpinnedVersion, None)));
    assert!(rules.contains(&(LintRule::UnusedInput, None)));
    assert!(rules.contains(&(LintRule::ProseRun, Some("s1"))));
    assert!(rules.contains(&(LintRule::InertStep, Some("inert1"))));
    assert!(rules.contains(&(LintRule::ExternalStep, Some("ext1"))));
    assert!(rules.contains(&(LintRule::ExternalStep, Some("ext2"))));
    assert!(rules.contains(&(LintRule::NonBitExactPrimitive, Some("approx"))));
    assert!(rules.contains(&(LintRule::SystemFontFigure, Some("fig_sys"))));
    assert!(!rules.contains(&(LintRule::SystemFontFigure, Some("fig_pinned"))));

    // Only `unused_in` was flagged as unused; all 6 other inputs were detected via Ref, List(Ref),
    // Config, output.metric, External, and render.figure font.
    let unused_msgs: Vec<&str> = report
        .findings
        .iter()
        .filter(|f| f.rule == LintRule::UnusedInput)
        .map(|f| f.message.as_str())
        .collect();
    assert_eq!(
        unused_msgs,
        vec!["input unused_in is declared but never read"]
    );

    // Verify Display and Report rendering (JSON + text).
    let json = report.to_canonical_json().expect("jcs");
    assert!(json.contains("\"report\":\"lint\""));
    assert!(json.contains("\"errors\":3"));
    assert!(json.contains("\"warnings\":6"));
    let text = report.to_text();
    assert!(text.contains("lint: 3 errors, 6 warnings"));
    assert!(text.contains("error NB-LINT-PROSE step s1:"));
    assert!(text.contains("warning NB-LINT-UNPINNED-VERSION:"));
    assert!(text.ends_with("exit 5 (gate-rejected)\n"));

    // Draft with missing requires.apr triggers UnpinnedVersion; draft with exact version does not.
    let missing_ver = Notebook::from_yaml_str(
        "notebook: a\nversion: 1\nstate: draft\nsteps:\n  - { id: p, prose: hi }\n",
    )
    .expect("parse");
    let rep_missing = lint(&missing_ver, &reg);
    assert_eq!(rep_missing.warning_count(), 1);
    assert_eq!(rep_missing.exit_code(), ExitCode::Pass);

    let exact_draft = Notebook::from_yaml_str(
        "notebook: a\nversion: 1\nstate: draft\nrequires: { apr: \"=0.77.0\" }\nsteps:\n  - { id: p, prose: hi }\n",
    )
    .expect("parse");
    assert_eq!(lint(&exact_draft, &reg).findings.len(), 0);

    // Finalized notebook: UnpinnedVersion and SystemFontFigure are shape violations, NOT lint warnings.
    let fin = Notebook::from_yaml_str(
        r#"
notebook: fin
version: 1
state: finalized
inputs:
  - { id: data, path: d.vcf }
steps:
  - id: fig
    primitive: render.figure
    with: { file: inputs.data }
  - id: s2
    primitive: bio.validate
    with: { file: inputs.data }
  - id: s3
    primitive: bio.validate
    with: { file: inputs.data }
  - id: s4
    primitive: bio.validate
    with: { file: inputs.data }
"#,
    )
    .expect("parse");
    let rep_fin = lint(&fin, &reg);
    assert!(!rep_fin.findings.iter().any(|f| matches!(
        f.rule,
        LintRule::UnpinnedVersion | LintRule::SystemFontFigure
    )));
    assert!(rep_fin
        .findings
        .iter()
        .any(|f| f.rule == LintRule::ProseRun));
}

#[test]
fn score_exact_rational_hundred_on_three_steps_and_prose_only() {
    let reg = registry_fixture();

    // 3 primitive steps (tests 1/3 rational sum -> exact 100, never 99!)
    let yaml = format!(
        r#"
notebook: three-step
version: 1
state: finalized
requires:
  apr: "=0.77.0"
inputs:
  - {{ id: data, path: d.vcf, sha256: "{HASH_A}" }}
steps:
  - id: s1
    primitive: bio.step
    with: {{ file: inputs.data }}
    outputs:
      - {{ id: out, sha256: "{HASH_B}" }}
  - id: s2
    primitive: bio.step
    with: {{ file: inputs.data }}
    outputs:
      - {{ id: out, sha256: "{HASH_B}" }}
  - id: s3
    primitive: bio.step
    with: {{ file: inputs.data }}
    outputs:
      - {{ id: out, sha256: "{HASH_B}" }}
record:
  chain_head: "{HASH_C}"
"#
    );
    let nb = Notebook::from_yaml_str(&yaml).expect("parse");
    let mut cw = ChainWriter::new(&nb.notebook);
    // Two entries for s1 (first failing trial, second closing passing entry -> closing wins!)
    make_record_line(
        &mut cw,
        "s1",
        "primitive",
        Some(json!({ "BIO-DET-001": "fail" })),
        vec![],
    );
    make_record_line(
        &mut cw,
        "s1",
        "primitive",
        Some(json!({ "BIO-DET-001": "pass" })),
        vec![],
    );
    make_record_line(
        &mut cw,
        "s2",
        "primitive",
        Some(json!({ "BIO-DET-001": "build" })),
        vec![],
    );
    make_record_line(
        &mut cw,
        "s3",
        "primitive",
        Some(json!({ "BIO-DET-001": "pass" })),
        vec![],
    );

    let mut lines = cw.lines().to_vec();
    lines.push(RecordLine {
        entry: Map::new(),
        entry_hash: HASH_A.into(),
        observed: Map::new(),
    });
    let rep = score(&nb, &reg, &lines, &BTreeMap::new());
    assert_eq!(rep.exit_code(), ExitCode::Pass);
    assert_eq!(rep.total.grade, 100);
    assert_eq!(rep.owned.grade, 100);

    // Report rendering check
    let j = rep.to_canonical_json().expect("jcs");
    assert!(j.contains("\"report\":\"score\""));
    assert!(j.contains("\"score\":100"));
    assert!(j.contains("\"owned_score\":100"));
    let t = rep.to_text();
    assert!(t.contains("score: 100/100 (owned: 100/100)"));
    assert!(t.ends_with("exit 0 (pass)\n"));

    // Prose-only notebook: takes 75 step points in full + pinning
    let prose_pinned = Notebook::from_yaml_str(
        "notebook: prose\nversion: 1\nstate: finalized\nrequires: { apr: \"=0.77.0\" }\nsteps:\n  - { id: p1, prose: hello }\n",
    )
    .expect("parse");
    let sp = score(&prose_pinned, &reg, &[], &BTreeMap::new());
    assert_eq!(sp.total.grade, 100);
    assert_eq!(sp.owned.grade, 100);

    let prose_unpinned = Notebook::from_yaml_str(
        "notebook: prose\nversion: 1\nstate: draft\nsteps:\n  - { id: p1, prose: hello }\n",
    )
    .expect("parse");
    let su = score(&prose_unpinned, &reg, &[], &BTreeMap::new());
    assert_eq!(su.total.grade, 75);
    assert_eq!(su.owned.grade, 75);
}

#[test]
fn score_handles_external_inert_contracts_and_external_only_zero_owned() {
    let reg = registry_fixture();

    // 1 primitive + 1 external (bytes -> r=0.5) + 1 external (none -> r=0) + 1 inert (r=0)
    // Total S = 4 (run of 4 -> 0 prose points in total; owned S = 2 [s1, inert1] -> 15 prose points in owned!)
    let yaml = format!(
        r#"
notebook: mixed
version: 1
state: draft
requires:
  apr: "=0.77.0"
inputs:
  - {{ id: data, path: d.vcf, sha256: "{HASH_A}" }}
steps:
  - id: s1
    primitive: bio.step
    with: {{ file: inputs.data }}
    outputs:
      - {{ id: out, sha256: "{HASH_B}" }}
  - id: ext_bytes
    external: blender-render
    contracts: [NB-EXT-001]
    outputs:
      - {{ id: frames, sha256: "{HASH_B}" }}
  - id: ext_none
    external: opaque-tool
  - id: inert1
    inert: {{ language: python, source: "pass" }}
  - id: bad
"#
    );
    let nb = Notebook::from_yaml_str(&yaml).expect("parse");
    let mut cw = ChainWriter::new(&nb.notebook);
    make_record_line(
        &mut cw,
        "s1",
        "primitive",
        Some(json!({ "BIO-DET-001": "pass" })),
        vec![],
    );
    make_record_line(
        &mut cw,
        "ext_bytes",
        "external",
        Some(json!({ "NB-EXT-001": "pass" })),
        vec![],
    );

    let mut det = BTreeMap::new();
    det.insert("blender-render".into(), ExternalDeterminism::Bytes);
    det.insert("opaque-tool".into(), ExternalDeterminism::None);

    let rep = score(&nb, &reg, cw.lines(), &det);
    // Total:
    //   r_twice = 2 (s1) + 1 (ext_bytes) + 0 (ext_none) + 0 (inert1) = 3 -> 20*3/4 = 15
    //   pinning = 25 * (1 input + 2 outputs + 1 apr) / (1 + 2 + 1) = 25
    //   contracts = 20 * 2/4 = 10
    //   prose = 15 * 0/4 = 0 (run of 4)
    //   total = 50
    assert_eq!(rep.total.grade, 50);
    // Owned (excludes ext_bytes, ext_none and ext_bytes.frames):
    //   S_owned = [s1, inert1] (len 2)
    //   r_twice = 2 + 0 = 2 -> 20*2/2 = 20
    //   pinning = 25 * (1 + 1 + 1) / (1 + 1 + 1) = 25
    //   contracts = 20 * 1/2 = 10
    //   prose = 15 * 2/2 = 15 (run of 2 <= 3)
    //   owned = 70
    assert_eq!(rep.owned.grade, 70);

    // Contract edge cases: no contracts, missing record, wrong step_kind, missing verdicts obj, failing verdict
    let contract_edge_yaml = format!(
        r#"
notebook: contract-edges
version: 1
state: draft
inputs:
  - {{ id: data, path: d.vcf, sha256: "{HASH_A}" }}
steps:
  - id: nocontract
    primitive: bare.noop
  - id: norec
    primitive: bio.validate
    with: {{ file: inputs.data }}
  - id: wrongkind
    primitive: bio.validate
    with: {{ file: inputs.data }}
  - id: noverdicts
    primitive: bio.validate
    with: {{ file: inputs.data }}
  - id: redverdict
    primitive: bio.validate
    with: {{ file: inputs.data }}
"#
    );
    let edge_nb = Notebook::from_yaml_str(&contract_edge_yaml).expect("parse");
    let mut cw2 = ChainWriter::new(&edge_nb.notebook);
    make_record_line(
        &mut cw2,
        "wrongkind",
        "prose",
        Some(json!({ "BIO-STRICT-001": "pass" })),
        vec![],
    );
    make_record_line(&mut cw2, "noverdicts", "primitive", None, vec![]);
    make_record_line(
        &mut cw2,
        "redverdict",
        "primitive",
        Some(json!({ "BIO-STRICT-001": "fail" })),
        vec![],
    );
    let edge_score = score(&edge_nb, &reg, cw2.lines(), &BTreeMap::new());
    assert_eq!(edge_score.total.contracts, 0.0);

    // External-only notebook (S non-empty, 0 primitives) -> owned score MUST be 0!
    let ext_only = Notebook::from_yaml_str(&format!(
        r#"
notebook: ext-only
version: 1
state: finalized
requires:
  apr: "=0.77.0"
steps:
  - id: ext1
    external: blender-render
    outputs:
      - {{ id: img, sha256: "{HASH_B}" }}
record:
  chain_head: "{HASH_C}"
"#
    ))
    .expect("parse");
    let mut det_m = BTreeMap::new();
    det_m.insert("blender-render".into(), ExternalDeterminism::Metric);
    let ext_score = score(&ext_only, &reg, &[], &det_m);
    assert!(ext_score.total.grade > 0);
    assert_eq!(ext_score.owned.grade, 0);
}

#[test]
fn comply_passes_with_allowlisted_external_step_c19() {
    let reg = registry_fixture();
    let mut contracts = BTreeSet::new();
    contracts.insert("BIO-DET-001".into());
    contracts.insert("NB-EXT-001".into());
    let ctx = CheckContext {
        registry: &reg,
        contract_ids: Some(&contracts),
    };

    // 1 primitive + 1 allow-listed, recorded external step (declared determinism = None):
    // Total score is lowered by the external step (< 85), while owned score is 100 (>= 85).
    let yaml = format!(
        r#"
notebook: c19-ok
version: 1
state: finalized
requires:
  apr: "=0.77.0"
inputs:
  - {{ id: data, path: d.vcf, sha256: "{HASH_A}" }}
steps:
  - id: s1
    primitive: bio.step
    with: {{ file: inputs.data }}
    outputs:
      - {{ id: out, sha256: "{HASH_B}" }}
  - id: render
    external: blender-render
    outputs:
      - {{ id: img, sha256: "{HASH_C}" }}
record:
  chain_head: "{HASH_C}"
"#
    );
    let nb = Notebook::from_yaml_str(&yaml).expect("parse");
    let mut cw = ChainWriter::new(&nb.notebook);
    make_record_line(
        &mut cw,
        "s1",
        "primitive",
        Some(json!({ "BIO-DET-001": "pass" })),
        vec![],
    );
    make_record_line(
        &mut cw,
        "render",
        "external",
        None,
        vec![
            ("tool_name", json!("blender-render")),
            ("tool_version", json!("4.2.3")),
            ("tool_sha256", json!(HASH_A)),
        ],
    );

    let cfg = ComplyConfig::from_toml_str(
        r#"
[score]
floor = 85

[[external.allow]]
tool = "blender-render"
versions = ">=4.2, <4.3"
"#,
    )
    .expect("cfg");
    let vr = pass_verify();
    let rep = comply(
        &nb,
        ctx,
        cw.lines(),
        VerifyOutcome::Report(&vr),
        &cfg,
        &BTreeMap::new(),
    );

    assert!(rep.is_ok(), "unexpected failures: {:?}", rep.failures);
    assert_eq!(rep.exit_code(), ExitCode::Pass);
    assert!(rep.score.total.grade < 85);
    assert_eq!(rep.score.owned.grade, 100);
    assert_eq!(rep.external_steps.len(), 1);
    assert!(rep.external_steps[0].allow_listed);
    assert!(rep.external_steps[0].recorded);

    let json = rep.to_canonical_json().expect("jcs");
    assert!(json.contains("\"report\":\"comply\""));
    assert!(json.contains("\"ok\":true"));
    let text = rep.to_text();
    assert!(text.contains("comply: ok"));
    assert!(
        text.contains("external render: blender-render 4.2.3 (allow_listed=true, recorded=true)")
    );
    assert!(text.ends_with("exit 0 (pass)\n"));

    // Malformed allowlisted external steps (duplicate output id, negative bound) still fail comply.
    let mut dup = nb.clone();
    dup.steps[1].outputs.push(nb.steps[1].outputs[0].clone());
    let mut neg = nb;
    neg.steps[1].outputs[0].bound = Some(crate::schema::Bound {
        name: "err".into(),
        value: -1.0,
    });
    let empty = BTreeMap::new();
    for bad in [dup, neg] {
        let r = comply(
            &bad,
            ctx,
            cw.lines(),
            VerifyOutcome::Report(&vr),
            &cfg,
            &empty,
        );
        assert!(!r.is_ok() && r.failures.iter().any(|f| f.part == "shapes"));
    }
}

#[test]
fn comply_reports_every_failing_part_without_short_circuiting() {
    let reg = registry_fixture();
    let ctx = CheckContext {
        registry: &reg,
        contract_ids: None,
    };

    // Breaks:
    // - shapes (finalized without chain_head and unpinned apr)
    // - lint (InertStep + ProseRun of 4)
    // - verify (VerifyOutcome::Error)
    // - external (unrecorded & unlisted)
    // - score (owned score below floor)
    let yaml = format!(
        r#"
notebook: broken-all
version: 1
state: finalized
inputs:
  - {{ id: data, path: d.vcf, sha256: "{HASH_A}" }}
steps:
  - id: s1
    primitive: bio.validate
    with: {{ file: inputs.data }}
  - id: ext1
    external: rogue-tool
  - id: i1
    inert: {{ language: python, source: "1+1" }}
  - id: i2
    inert: {{ language: python, source: "2+2" }}
"#
    );
    let nb = Notebook::from_yaml_str(&yaml).expect("parse");
    let cfg = ComplyConfig::default();
    let rep = comply(
        &nb,
        ctx,
        &[],
        VerifyOutcome::Error("chain head mismatch"),
        &cfg,
        &BTreeMap::new(),
    );

    assert!(!rep.is_ok());
    assert_eq!(rep.exit_code(), ExitCode::GateRejected);
    let parts: BTreeSet<&str> = rep.failures.iter().map(|f| f.part).collect();
    assert_eq!(
        parts,
        BTreeSet::from(["shapes", "lint", "verify", "external", "score"])
    );

    let fail_json = rep.to_canonical_json().expect("jcs");
    assert!(fail_json.contains("\"ok\":false"));
    assert!(fail_json.contains("\"part\":\"verify\""));
    assert!(fail_json.contains("\"part\":\"external\""));

    let text = rep.to_text();
    assert!(text.contains("comply: FAILED"));
    assert!(text.contains("FAIL shapes:"));
    assert!(text.contains("FAIL lint step i1:"));
    assert!(text.contains("FAIL verify: chain head mismatch"));
    assert!(text.contains("FAIL external step ext1:"));
    assert!(text.contains("FAIL score:"));
    assert!(text.ends_with("exit 5 (gate-rejected)\n"));

    // VerifyReport with NotMeasured (exit 3) MUST also fail comply (C19)!
    let not_measured = VerifyReport {
        head: HASH_A.into(),
        receipts: vec![OutputReceipt {
            step: "s1".into(),
            output: "out".into(),
            rule: AppliedRule::Bytes,
            status: OutputStatus::NotMeasured("tool absent".into()),
        }],
        red_contracts: Vec::new(),
    };
    let rep_nm = comply(
        &nb,
        ctx,
        &[],
        VerifyOutcome::Report(&not_measured),
        &cfg,
        &BTreeMap::new(),
    );
    assert!(rep_nm
        .failures
        .iter()
        .any(|f| f.part == "verify" && f.message.contains("exit 3")));

    // External-only notebook fails comply even when floor is 0!
    let ext_only = Notebook::from_yaml_str(&format!(
        r#"
notebook: ext-only-comply
version: 1
state: finalized
requires:
  apr: "=0.77.0"
steps:
  - id: ext1
    external: blender-render
record:
  chain_head: "{HASH_C}"
"#
    ))
    .expect("parse");
    let mut cw = ChainWriter::new(&ext_only.notebook);
    make_record_line(
        &mut cw,
        "ext1",
        "external",
        None,
        vec![
            ("tool_name", json!("blender-render")),
            ("tool_version", json!("4.2.1")),
            ("tool_sha256", json!(HASH_A)),
        ],
    );
    let cfg_zero = ComplyConfig {
        score_floor: 0,
        external_allow: vec![ExternalAllow {
            tool: "blender-render".into(),
            versions: ">=4.2, <4.3".into(),
        }],
        plugins: Vec::new(),
    };
    let vr = pass_verify();
    let rep_eo = comply(
        &ext_only,
        ctx,
        cw.lines(),
        VerifyOutcome::Report(&vr),
        &cfg_zero,
        &BTreeMap::new(),
    );
    assert!(!rep_eo.is_ok());
    assert!(rep_eo
        .failures
        .iter()
        .any(|f| f.part == "score" && f.message.contains("no primitive step")));
}
