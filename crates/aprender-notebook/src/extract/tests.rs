use super::*;
use crate::audit::{ComplyConfig, ExternalAllow, ExternalDeterminism};
use crate::manifest::{PrimitiveManifest, Registry};
use crate::schema::Notebook;
use serde_json::json;

const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn full_registry() -> Registry {
    let mut reg = Registry::new();
    let manifests = [
        r"
primitive: sim.run
binds: simular::run
provider: owned
params:
  config: { type: config, schema: SimConfig }
  flag: { type: bool, optional: true }
  label: { type: string, optional: true }
  count: { type: u32, optional: true }
  big_u: { type: u64, optional: true }
  big_i: { type: i64, optional: true }
  alpha: { type: f64, optional: true }
  mode: { type: enum, values: [fast, exact], optional: true }
outputs:
  trajectory: { kind: trajectory, compare: float }
wasm_replay: tolerance
contracts: [NB-SIM-001]
bytes_within_class: false
",
        r"
primitive: tune.merge
binds: aprender_train::merge
provider: owned
params:
  models: { type: list, items: ref }
  seed: { type: u64, optional: true }
outputs:
  model: { kind: tensor, compare: metric }
wasm_replay: inspect_only
contracts: [NB-TUNE-001]
",
        r"
primitive: render.figure
binds: aprender_viz::figure
provider: owned
params:
  data: { type: ref }
outputs:
  frames: { kind: frame_set, compare: bytes }
wasm_replay: exact
contracts: [NB-RENDER-001]
",
    ];
    for yaml in manifests {
        reg.register(PrimitiveManifest::from_yaml_str(yaml).expect("manifest"))
            .expect("register");
    }
    reg
}

fn has(g: &ExtractedGraph, s: Subject, p: &str, o: Object) -> bool {
    g.contains(&Triple {
        subject: s,
        predicate: p.to_string(),
        object: o,
    })
}

#[test]
fn extracts_full_notebook_manifests_contracts_and_tools() {
    let nb_yaml = format!(
        r#"
notebook: cohort-1
version: 1
state: finalized
requires:
  apr: "=0.77.0"
inputs:
  - id: base
    path: models/base.apr
    sha256: "{SHA_A}"
  - id: eval
    path: data/eval.jsonl
    sha256: "{SHA_B}"
steps:
  - id: intro
    prose: "Overview"
  - id: orbit
    primitive: sim.run
    with:
      config:
        reproducibility:
          seed: 42
        domains:
          physics:
            integrator:
              integrator_type: yoshida
        simulation:
          name: two-body
      flag: true
      alpha: 0.25
      big_u: 18446744073709551615
      big_i: -7
      label: "hi"
    outputs:
      - id: trajectory
        sha256: "{SHA_A}"
        compare: float
        bound:
          name: max_abs
          value: 1.0e-6
    contracts: [NB-SIM-001]
  - id: merged
    primitive: tune.merge
    with:
      models: [inputs.base, orbit.trajectory]
      seed: 99
    outputs:
      - id: model
        sha256: "{SHA_B}"
        compare: metric
        metric:
          name: eval_loss
          data: inputs.eval
          fps: 24
    contracts: [NB-TUNE-001]
  - id: plot
    primitive: render.figure
    with:
      data: merged.model
    outputs:
      - id: frames
        sha256: "{SHA_A}"
        compare: bytes
  - id: render-ext
    external: blender-render
    with:
      scene: plot.frames
  - id: legacy
    inert:
      language: python
      source: "print(1)"
record:
  chain_head: "{SHA_B}"
"#
    );
    let nb = Notebook::from_yaml_str(&nb_yaml).expect("notebook");
    let reg = full_registry();
    let contracts = BTreeMap::from([
        ("NB-SIM-001".into(), ContractCheck::Runtime),
        ("NB-TUNE-001".into(), ContractCheck::Build),
    ]);
    let tools = vec![
        ToolManifestSummary {
            name: "blender-render".into(),
            determinism: ExternalDeterminism::Bytes,
            versions: ">=4.0, <5.0".into(),
        },
        ToolManifestSummary {
            name: "ffmpeg-encode".into(),
            determinism: ExternalDeterminism::Metric,
            versions: ">=6.0".into(),
        },
        ToolManifestSummary {
            name: "unpinned-tool".into(),
            determinism: ExternalDeterminism::None,
            versions: ">=1.0".into(),
        },
    ];
    let config = ComplyConfig {
        score_floor: 85,
        external_allow: vec![
            ExternalAllow {
                tool: "blender-render".into(),
                versions: ">=4.2, <4.3".into(),
            },
            ExternalAllow {
                tool: "allow-only-tool".into(),
                versions: ">=2.0".into(),
            },
        ],
        plugins: vec![],
    };
    let pinned_configs = BTreeMap::new();
    let g = extract_graph(&ExtractInput {
        notebook: &nb,
        registry: &reg,
        contracts: &contracts,
        tools: &tools,
        config: Some(&config),
        pinned_configs: &pinned_configs,
    });
    assert!(!g.is_empty());
    assert_eq!(g.len(), g.triples().len());

    let nb_iri = format!("{NB_NS}notebook/cohort-1");
    let nb_subj = Subject::Iri(nb_iri.clone());
    assert!(has(
        &g,
        nb_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("Notebook"))
    ));
    assert!(has(
        &g,
        nb_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("FinalizedNotebook"))
    ));
    assert!(has(
        &g,
        nb_subj.clone(),
        &nb_term("name"),
        Object::string("cohort-1")
    ));
    assert!(has(
        &g,
        nb_subj.clone(),
        &nb_term("version"),
        Object::integer(1)
    ));
    assert!(has(
        &g,
        nb_subj.clone(),
        &nb_term("state"),
        Object::string("finalized")
    ));
    assert!(has(
        &g,
        nb_subj.clone(),
        &nb_term("requiresApr"),
        Object::string("=0.77.0")
    ));
    assert!(has(
        &g,
        nb_subj.clone(),
        &nb_term("chainHead"),
        Object::string(SHA_B)
    ));

    // Input node
    let base_iri = format!("{nb_iri}/input/base");
    let eval_iri = format!("{nb_iri}/input/eval");
    assert!(has(
        &g,
        nb_subj.clone(),
        &nb_term("hasInput"),
        Object::iri(base_iri.clone())
    ));
    assert!(has(
        &g,
        Subject::Iri(base_iri.clone()),
        RDF_TYPE,
        Object::iri(nb_term("Input"))
    ));
    assert!(has(
        &g,
        Subject::Iri(base_iri.clone()),
        &nb_term("path"),
        Object::string("models/base.apr")
    ));
    assert!(has(
        &g,
        Subject::Iri(base_iri.clone()),
        &nb_term("sha256"),
        Object::string(SHA_A)
    ));

    // Step classes, families, indices, lifted params
    let intro_subj = Subject::Iri(format!("{nb_iri}/step/intro"));
    assert!(has(
        &g,
        intro_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("ProseStep"))
    ));
    assert!(has(&g, intro_subj, &nb_term("index"), Object::integer(0)));

    let orbit_iri = format!("{nb_iri}/step/orbit");
    let orbit_subj = Subject::Iri(orbit_iri.clone());
    assert!(has(
        &g,
        orbit_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("PrimitiveStep"))
    ));
    assert!(has(
        &g,
        orbit_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("SimStep"))
    ));
    assert!(has(
        &g,
        orbit_subj.clone(),
        &nb_term("seed"),
        Object::integer(42)
    ));
    assert!(has(
        &g,
        orbit_subj.clone(),
        &nb_term("integrator"),
        Object::string("yoshida")
    ));
    assert!(has(
        &g,
        orbit_subj.clone(),
        &nb_term("simKind"),
        Object::string("two-body")
    ));
    assert!(has(
        &g,
        orbit_subj.clone(),
        &nb_term("cites"),
        Object::iri(format!("{NB_NS}contract/NB-SIM-001"))
    ));

    // Float output with bound
    let traj_iri = format!("{orbit_iri}/output/trajectory");
    let traj_subj = Subject::Iri(traj_iri.clone());
    assert!(has(
        &g,
        traj_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("FloatOutput"))
    ));
    assert!(has(
        &g,
        traj_subj.clone(),
        &nb_term("compare"),
        Object::string("float")
    ));
    assert!(has(
        &g,
        traj_subj.clone(),
        &nb_term("boundName"),
        Object::string("max_abs")
    ));
    assert!(has(
        &g,
        traj_subj,
        &nb_term("boundValue"),
        Object::Literal {
            value: "1.0E-6".into(),
            datatype: Some(XSD_DOUBLE.into()),
        },
    ));
    // Orbit `alpha: 0.25` (p_1_0, first key alphabetically) emits canonical XSD double "2.5E-1"
    let alpha_bnode = Subject::Blank("p_1_0".into());
    assert!(has(
        &g,
        alpha_bnode.clone(),
        &nb_term("key"),
        Object::string("alpha")
    ));
    assert!(has(
        &g,
        alpha_bnode,
        &nb_term("value"),
        Object::Literal {
            value: "2.5E-1".into(),
            datatype: Some(XSD_DOUBLE.into()),
        },
    ));

    // Tune step with list of references + MetricOutput with metricData resolved to eval input
    let merged_iri = format!("{nb_iri}/step/merged");
    let merged_subj = Subject::Iri(merged_iri.clone());
    assert!(has(
        &g,
        merged_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("TuneStep"))
    ));
    assert!(has(&g, merged_subj, &nb_term("seed"), Object::integer(99)));
    let model_subj = Subject::Iri(format!("{merged_iri}/output/model"));
    assert!(has(
        &g,
        model_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("MetricOutput"))
    ));
    assert!(has(
        &g,
        model_subj.clone(),
        &nb_term("metricName"),
        Object::string("eval_loss")
    ));
    assert!(has(
        &g,
        model_subj.clone(),
        &nb_term("metricData"),
        Object::iri(eval_iri)
    ));
    assert!(has(&g, model_subj, &nb_term("fps"), Object::integer(24)));

    // List of references produced both nb:reads triples on the models param blank node
    let models_bnode = Subject::Blank("p_2_0".into());
    assert!(has(
        &g,
        models_bnode.clone(),
        RDF_TYPE,
        Object::iri(nb_term("Reference"))
    ));
    assert!(has(
        &g,
        models_bnode.clone(),
        &nb_term("reads"),
        Object::iri(base_iri)
    ));
    assert!(has(
        &g,
        models_bnode,
        &nb_term("reads"),
        Object::iri(traj_iri)
    ));

    // FigureStep + FrameSetOutput
    let plot_iri = format!("{nb_iri}/step/plot");
    assert!(has(
        &g,
        Subject::Iri(plot_iri.clone()),
        RDF_TYPE,
        Object::iri(nb_term("FigureStep"))
    ));
    let frames_subj = Subject::Iri(format!("{plot_iri}/output/frames"));
    assert!(has(
        &g,
        frames_subj,
        RDF_TYPE,
        Object::iri(nb_term("FrameSetOutput"))
    ));

    // ExternalStep + AllowedTool + InertStep
    let ext_subj = Subject::Iri(format!("{nb_iri}/step/render-ext"));
    assert!(has(
        &g,
        ext_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("ExternalStep"))
    ));
    assert!(has(
        &g,
        ext_subj,
        &nb_term("tool"),
        Object::iri(format!("{NB_NS}tool/blender-render"))
    ));
    let blender_subj = Subject::Iri(format!("{NB_NS}tool/blender-render"));
    assert!(has(
        &g,
        blender_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("AllowedTool"))
    ));
    assert!(has(
        &g,
        blender_subj.clone(),
        &nb_term("determinism"),
        Object::string("bytes")
    ));
    // Divergent manifest range vs allow-list range stay distinct predicates
    assert!(has(
        &g,
        blender_subj.clone(),
        &nb_term("versions"),
        Object::string(">=4.0, <5.0"),
    ));
    assert!(has(
        &g,
        blender_subj,
        &nb_term("allowedVersions"),
        Object::string(">=4.2, <4.3"),
    ));
    let allow_only_subj = Subject::Iri(format!("{NB_NS}tool/allow-only-tool"));
    assert!(has(
        &g,
        allow_only_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("Tool")),
    ));
    assert!(has(
        &g,
        allow_only_subj.clone(),
        RDF_TYPE,
        Object::iri(nb_term("AllowedTool")),
    ));
    assert!(has(
        &g,
        allow_only_subj,
        &nb_term("allowedVersions"),
        Object::string(">=2.0"),
    ));
    assert!(has(
        &g,
        Subject::Iri(format!("{NB_NS}tool/ffmpeg-encode")),
        &nb_term("determinism"),
        Object::string("metric"),
    ));
    assert!(has(
        &g,
        Subject::Iri(format!("{NB_NS}tool/unpinned-tool")),
        &nb_term("determinism"),
        Object::string("none"),
    ));
    assert!(has(
        &g,
        Subject::Iri(format!("{nb_iri}/step/legacy")),
        RDF_TYPE,
        Object::iri(nb_term("InertStep")),
    ));

    // Contracts & manifests
    assert!(has(
        &g,
        Subject::Iri(format!("{NB_NS}contract/NB-SIM-001")),
        &nb_term("check"),
        Object::string("runtime"),
    ));
    assert!(has(
        &g,
        Subject::Iri(format!("{NB_NS}contract/NB-TUNE-001")),
        &nb_term("check"),
        Object::string("build"),
    ));
    assert!(has(
        &g,
        Subject::Iri(format!("{NB_NS}primitive/sim.run")),
        &nb_term("bytesWithinClass"),
        Object::boolean(false),
    ));
    assert!(has(
        &g,
        Subject::Iri(format!("{NB_NS}primitive/render.figure")),
        &nb_term("bytesWithinClass"),
        Object::boolean(true),
    ));

    // Deterministic canonical N-Triples output
    let nt1 = g.to_ntriples();
    let nt2 = g.to_ntriples();
    assert_eq!(nt1, nt2);
    assert_eq!(nt1.lines().count(), g.len());
    assert!(nt1.contains("^^<http://www.w3.org/2001/XMLSchema#integer> ."));
    assert!(nt1.contains("^^<http://www.w3.org/2001/XMLSchema#boolean> ."));
    assert!(nt1.contains("^^<http://www.w3.org/2001/XMLSchema#double> ."));
}

#[test]
fn unresolved_references_and_pinned_config_lifting_and_escaping() {
    let nb_yaml = r#"
notebook: "draft nb/1"
version: 1
state: draft
inputs:
  - id: cfg
    path: cfg.yaml
steps:
  - id: s1
    primitive: sim.run
    with:
      config: inputs.cfg
      direct_bad: missing.out
      mixed_refs: [inputs.cfg, ghost.out]
      empty_arr: []
    outputs:
      - id: o1
        metric:
          name: err
          data: missing_step.missing_out
  - id: s2
    primitive: render.figure
    with:
      data: 42
      kind: scatter
  - id: s3
    primitive: tune.merge
    with:
      models: [123, "not_a_ref"]
  - id: s4
    external:
      tool: custom-tool
    with:
      note: "line1\nline2\r\t\"\\ \u0007"
      integrator: rk4
      sim_kind: ode
  - id: s5
    primitive: sim.ode
    with:
      integrator: rk4
      sim_kind: ode
    outputs:
      - id: bad_fps
        metric:
          fps: "fast"
"#;
    let nb = Notebook::from_yaml_str(nb_yaml).expect("draft nb");
    let reg = full_registry();
    let contracts = BTreeMap::new();
    let pinned_configs = BTreeMap::from([(
        "inputs.cfg".to_string(),
        json!({
            "seed": 7,
            "integrator": "verlet",
            "simulation": { "type": "edd_v2_sim" }
        }),
    )]);

    let g = extract_graph(&ExtractInput {
        notebook: &nb,
        registry: &reg,
        contracts: &contracts,
        tools: &[],
        config: None,
        pinned_configs: &pinned_configs,
    });

    // Percent-encoded notebook IRI ("draft nb/1" -> "draft%20nb%2F1")
    let nb_iri = format!("{NB_NS}notebook/draft%20nb%2F1");
    let nb_subj = Subject::Iri(nb_iri.clone());
    assert!(has(
        &g,
        nb_subj.clone(),
        &nb_term("state"),
        Object::string("draft")
    ));
    assert!(!has(
        &g,
        nb_subj,
        RDF_TYPE,
        Object::iri(nb_term("FinalizedNotebook"))
    ));

    // Lifted params from pinned config inputs.cfg
    let s1_subj = Subject::Iri(format!("{nb_iri}/step/s1"));
    assert!(has(
        &g,
        s1_subj.clone(),
        &nb_term("seed"),
        Object::integer(7)
    ));
    assert!(has(
        &g,
        s1_subj.clone(),
        &nb_term("integrator"),
        Object::string("verlet")
    ));
    assert!(has(
        &g,
        s1_subj,
        &nb_term("simKind"),
        Object::string("edd_v2_sim")
    ));

    // Unresolved reference on output metricData
    let o1_subj = Subject::Iri(format!("{nb_iri}/step/s1/output/o1"));
    assert!(has(
        &g,
        o1_subj,
        &nb_term("readsUnresolved"),
        Object::string("missing_step.missing_out"),
    ));

    // Pinned config param (`config: inputs.cfg`, p_0_0) emits nb:Reference + nb:reads
    let cfg_iri = format!("{nb_iri}/input/cfg");
    let p_cfg = Subject::Blank("p_0_0".into());
    assert!(has(
        &g,
        p_cfg.clone(),
        RDF_TYPE,
        Object::iri(nb_term("Reference"))
    ));
    assert!(has(
        &g,
        p_cfg,
        &nb_term("reads"),
        Object::iri(cfg_iri.clone())
    ));

    // Exact predicate assertions for every unresolved reference (never bare substring checks)
    let p_direct_bad = Subject::Blank("p_0_1".into());
    assert!(has(
        &g,
        p_direct_bad,
        &nb_term("readsUnresolved"),
        Object::string("missing.out"),
    ));
    let p_mixed = Subject::Blank("p_0_3".into());
    assert!(has(
        &g,
        p_mixed.clone(),
        &nb_term("reads"),
        Object::iri(cfg_iri)
    ));
    assert!(has(
        &g,
        p_mixed,
        &nb_term("readsUnresolved"),
        Object::string("ghost.out"),
    ));
    let p_s2_data = Subject::Blank("p_1_0".into());
    assert!(has(
        &g,
        p_s2_data,
        &nb_term("readsUnresolved"),
        Object::string("42"),
    ));
    // Non-sim step (`render.figure`) with `kind: scatter` must NOT emit nb:simKind
    let s2_subj = Subject::Iri(format!("{nb_iri}/step/s2"));
    assert!(!has(
        &g,
        s2_subj,
        &nb_term("simKind"),
        Object::string("scatter"),
    ));
    let p_s3_models = Subject::Blank("p_2_0".into());
    assert!(has(
        &g,
        p_s3_models.clone(),
        &nb_term("readsUnresolved"),
        Object::string("123"),
    ));
    assert!(has(
        &g,
        p_s3_models,
        &nb_term("readsUnresolved"),
        Object::string("not_a_ref"),
    ));

    // External object-form `{ tool: custom-tool }` does NOT emit sim-only integrator/simKind
    let s4_subj = Subject::Iri(format!("{nb_iri}/step/s4"));
    assert!(has(
        &g,
        s4_subj.clone(),
        &nb_term("tool"),
        Object::iri(format!("{NB_NS}tool/custom-tool"))
    ));
    assert!(!has(
        &g,
        s4_subj.clone(),
        &nb_term("integrator"),
        Object::string("rk4")
    ));
    assert!(!has(
        &g,
        s4_subj,
        &nb_term("simKind"),
        Object::string("ode")
    ));

    // sim.* step lifts direct integrator/sim_kind, and non-integer fps is preserved as literal
    let s5_subj = Subject::Iri(format!("{nb_iri}/step/s5"));
    assert!(has(
        &g,
        s5_subj.clone(),
        &nb_term("integrator"),
        Object::string("rk4")
    ));
    assert!(has(&g, s5_subj, &nb_term("simKind"), Object::string("ode")));
    let bad_fps_out = Subject::Iri(format!("{nb_iri}/step/s5/output/bad_fps"));
    assert!(has(
        &g,
        bad_fps_out,
        &nb_term("fps"),
        Object::string("fast")
    ));

    // N-Triples literal escaping for \n, \r, \t, \", \\, and control char U+0007
    let nt = g.to_ntriples();
    assert!(
        nt.contains(r#""line1\nline2\r\t\"\\ \u0007""#),
        "nt was:\n{nt}"
    );
}

#[test]
fn lift_inline_string_integrator_and_non_object_config_and_empty_graph() {
    let empty = ExtractedGraph::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.to_ntriples(), "");

    let nb_yaml = r#"
notebook: cfg-shapes
version: 1
state: draft
steps:
  - id: inline-str-integ
    primitive: sim.run
    with:
      config:
        domains:
          physics:
            integrator: yoshida
  - id: non-obj-cfg
    primitive: sim.run
    with:
      config: 12345
  - id: bio-step
    primitive: bio.validate
    outputs:
      - id: summary
        metric:
          fps: 30
  - id: train-step
    primitive: train.apply
  - id: two-kinds
    prose: "both"
    primitive: bio.validate
"#;
    let nb = Notebook::from_yaml_str(nb_yaml).expect("nb");
    let reg = Registry::new();
    let contracts = BTreeMap::new();
    let pinned = BTreeMap::new();
    let g = extract_graph(&ExtractInput {
        notebook: &nb,
        registry: &reg,
        contracts: &contracts,
        tools: &[],
        config: None,
        pinned_configs: &pinned,
    });
    let s0 = Subject::Iri(format!("{NB_NS}notebook/cfg-shapes/step/inline-str-integ"));
    assert!(has(
        &g,
        s0,
        &nb_term("integrator"),
        Object::string("yoshida")
    ));
    // bio.validate has none of SimStep/TuneStep/FigureStep
    let bio_s = Subject::Iri(format!("{NB_NS}notebook/cfg-shapes/step/bio-step"));
    assert!(!has(
        &g,
        bio_s.clone(),
        RDF_TYPE,
        Object::iri(nb_term("SimStep"))
    ));
    assert!(!has(
        &g,
        bio_s.clone(),
        RDF_TYPE,
        Object::iri(nb_term("TuneStep"))
    ));
    assert!(!has(
        &g,
        bio_s,
        RDF_TYPE,
        Object::iri(nb_term("FigureStep"))
    ));
    let bio_out = Subject::Iri(format!(
        "{NB_NS}notebook/cfg-shapes/step/bio-step/output/summary"
    ));
    assert!(has(&g, bio_out, &nb_term("fps"), Object::integer(30)));
    // train.* gets TuneStep
    let train_s = Subject::Iri(format!("{NB_NS}notebook/cfg-shapes/step/train-step"));
    assert!(has(&g, train_s, RDF_TYPE, Object::iri(nb_term("TuneStep"))));
    // Malformed step with two kind keys emits both nb:kindKey values for NB-KIND-001
    let two_s = Subject::Iri(format!("{NB_NS}notebook/cfg-shapes/step/two-kinds"));
    assert!(has(
        &g,
        two_s.clone(),
        &nb_term("kindKey"),
        Object::string("prose")
    ));
    assert!(has(
        &g,
        two_s,
        &nb_term("kindKey"),
        Object::string("primitive")
    ));
}

#[test]
fn xsd_double_canonical_lexical_forms_cover_finite_and_non_finite() {
    let cases: &[(f64, &str)] = &[
        (0.0, "0.0E0"),
        (1.0, "1.0E0"),
        (1.0e-6, "1.0E-6"),
        (0.25, "2.5E-1"),
        (1250.0, "1.25E3"),
        (f64::NAN, "NaN"),
        (f64::INFINITY, "INF"),
        (f64::NEG_INFINITY, "-INF"),
    ];
    for &(input, expected) in cases {
        assert_eq!(
            Object::double(input),
            Object::Literal {
                value: expected.into(),
                datatype: Some(XSD_DOUBLE.into()),
            },
            "xsd:double lexical form mismatch for {input:?}"
        );
    }
}
