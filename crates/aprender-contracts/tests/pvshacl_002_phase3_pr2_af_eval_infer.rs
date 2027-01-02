//! PVSHACL-002 Phase 3 PR-2 — Popperian integration tests for SHACL-AF runtime evaluation,
//! layered EffectiveIndex, strict `sh:expression`, custom targets, `--single-pass` vs `--fixpoint`
//! stratified inference, canonical BLAKE3 DAG blank-node bit-identity, and fail-closed budgets.

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::path::PropertyPath;
use provable_contracts::ontology::rdf::{
    BlankAllocator, Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING,
};
use provable_contracts::ontology::shacl_af::ast::{
    AfDocument, AfRefusalKind, AuthorityPolicy, NodeExpr,
};
use provable_contracts::ontology::shacl_af::compile_af_program;
use provable_contracts::ontology::shacl_af::eval::{
    eval_expression_constraints, eval_node_expr, resolve_all_focus_nodes, AfEvalBudget, AfEvalEnv,
    EffectiveIndex,
};
use provable_contracts::ontology::shacl_af::infer::{run_af_inference, InferMode};
use provable_contracts::ontology::shacl_af::parse::parse_af_document;
use provable_contracts::ontology::shacl_parse_rdf::{parse_rdf_shapes, RdfShapeGraph};
use provable_contracts::ontology::turtle_parse::{read as read_turtle, Source, Texts};

const EX: &str = "https://example.org/ex#";
const DERIVED: &str = "https://paiml.com/ont/derived/";

fn parse_ttl(ttl: &str) -> TripleIndex {
    let mut alloc = BlankAllocator::default();
    let g = read_turtle(
        ttl,
        "fixture.ttl",
        Source::Turtle(Some(EX)),
        Texts::Valid,
        &mut alloc,
    )
    .expect("valid turtle fixture");
    TripleIndex::from_graph(&g)
}

#[test]
fn node_expr_evaluates_all_operators_and_sorts_group_concat() {
    let data = parse_ttl(
        r#"
        @prefix ex: <https://example.org/ex#> .
        ex:root ex:item ex:b , ex:a , ex:c ;
                ex:score 10 , 30 , 20 ;
                ex:tag "zeta" , "alpha" , "mu" ;
                ex:other ex:b .
        "#,
    );
    let eff = EffectiveIndex::new(&data);
    let empty_shapes_idx = TripleIndex::from_graph(&Graph::new());
    let shapes = RdfShapeGraph::default();
    let doc = AfDocument::default();
    let env = AfEvalEnv {
        eff: &eff,
        shapes_idx: &empty_shapes_idx,
        shapes: &shapes,
        doc: &doc,
    };
    let focus = Term::iri(format!("{EX}root"));
    let mut budget = AfEvalBudget::default();

    // Count
    let cnt = eval_node_expr(
        &env,
        &NodeExpr::Count(Box::new(NodeExpr::Path {
            path: PropertyPath::Predicate(format!("{EX}score")),
            nodes: None,
        })),
        &focus,
        &mut budget,
    )
    .expect("count");
    assert_eq!(cnt, vec![Term::typed("3", XSD_INTEGER)]);

    // Sum / Min / Max
    let sum = eval_node_expr(
        &env,
        &NodeExpr::Sum(Box::new(NodeExpr::Path {
            path: PropertyPath::Predicate(format!("{EX}score")),
            nodes: None,
        })),
        &focus,
        &mut budget,
    )
    .expect("sum");
    assert_eq!(sum, vec![Term::typed("60", XSD_INTEGER)]);

    let min = eval_node_expr(
        &env,
        &NodeExpr::Min(Box::new(NodeExpr::Path {
            path: PropertyPath::Predicate(format!("{EX}score")),
            nodes: None,
        })),
        &focus,
        &mut budget,
    )
    .expect("min");
    assert_eq!(min, vec![Term::typed("10", XSD_INTEGER)]);

    let max = eval_node_expr(
        &env,
        &NodeExpr::Max(Box::new(NodeExpr::Path {
            path: PropertyPath::Predicate(format!("{EX}score")),
            nodes: None,
        })),
        &focus,
        &mut budget,
    )
    .expect("max");
    assert_eq!(max, vec![Term::typed("30", XSD_INTEGER)]);

    // GroupConcat MUST sort inputs lexicographically (F9)
    let gc = eval_node_expr(
        &env,
        &NodeExpr::GroupConcat {
            nodes: Box::new(NodeExpr::Path {
                path: PropertyPath::Predicate(format!("{EX}tag")),
                nodes: None,
            }),
            separator: Some(",".to_owned()),
        },
        &focus,
        &mut budget,
    )
    .expect("groupConcat");
    assert_eq!(gc, vec![Term::typed("alpha,mu,zeta", XSD_STRING)]);

    // Minus & Intersection
    let minus = eval_node_expr(
        &env,
        &NodeExpr::Minus {
            left: Box::new(NodeExpr::Path {
                path: PropertyPath::Predicate(format!("{EX}item")),
                nodes: None,
            }),
            right: Box::new(NodeExpr::Path {
                path: PropertyPath::Predicate(format!("{EX}other")),
                nodes: None,
            }),
        },
        &focus,
        &mut budget,
    )
    .expect("minus");
    assert_eq!(
        minus,
        vec![Term::iri(format!("{EX}a")), Term::iri(format!("{EX}c"))]
    );

    // OrderBy desc + Limit + Offset
    let sliced = eval_node_expr(
        &env,
        &NodeExpr::Limit {
            nodes: Box::new(NodeExpr::Offset {
                nodes: Box::new(NodeExpr::OrderBy {
                    nodes: Box::new(NodeExpr::Path {
                        path: PropertyPath::Predicate(format!("{EX}score")),
                        nodes: None,
                    }),
                    expr: Box::new(NodeExpr::This),
                    desc: true,
                }),
                count: 1,
            }),
            count: 1,
        },
        &focus,
        &mut budget,
    )
    .expect("orderBy+offset+limit");
    assert_eq!(sliced, vec![Term::typed("20", XSD_INTEGER)]);

    // Exists + If
    let cond_res = eval_node_expr(
        &env,
        &NodeExpr::If {
            cond: Box::new(NodeExpr::Exists(Box::new(NodeExpr::Path {
                path: PropertyPath::Predicate(format!("{EX}item")),
                nodes: None,
            }))),
            then_branch: Box::new(NodeExpr::Constant(Term::typed("yes", XSD_STRING))),
            else_branch: Box::new(NodeExpr::Constant(Term::typed("no", XSD_STRING))),
        },
        &focus,
        &mut budget,
    )
    .expect("if");
    assert_eq!(cond_res, vec![Term::typed("yes", XSD_STRING)]);
}

#[test]
fn expression_constraint_enforces_strict_boolean_true_and_attaches_annotations() {
    let shapes_ttl = r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:HasEvidenceExpr a sh:NodeShape ;
            sh:targetClass ex:Item ;
            sh:message "Item must have at least one evidence triple" ;
            sh:resultAnnotation [
                sh:annotationProperty ex:code ;
                sh:annotationValue "E-NO-EVIDENCE"
            ] ;
            sh:expression [ sh:exists [ sh:path ex:evidence ] ] .

        ex:NonBoolExpr a sh:NodeShape ;
            sh:targetNode ex:good ;
            sh:message "Non-boolean integer 1 must NOT conform" ;
            sh:expression [ sh:count [ sh:path ex:evidence ] ] .
    "#;
    let shapes_idx = parse_ttl(shapes_ttl);
    let doc = parse_af_document(&shapes_idx).expect("parse AF");
    let data = parse_ttl(
        r#"
        @prefix ex: <https://example.org/ex#> .
        ex:good a ex:Item ; ex:evidence "ok" .
        ex:bad a ex:Item .
        "#,
    );
    // Attach targets via parse_rdf_shapes on core-only target subset (using targetClass/targetNode).
    let mut alloc = BlankAllocator::default();
    let target_g = read_turtle(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:HasEvidenceExpr a sh:NodeShape ; sh:targetClass ex:Item .
        ex:NonBoolExpr a sh:NodeShape ; sh:targetNode ex:good .
        "#,
        "targets.ttl",
        Source::Turtle(Some(EX)),
        Texts::Valid,
        &mut alloc,
    )
    .expect("target ttl");
    let core_shapes = parse_rdf_shapes(&TripleIndex::from_graph(&target_g)).expect("parse targets");

    let eff = EffectiveIndex::new(&data);
    let env = AfEvalEnv {
        eff: &eff,
        shapes_idx: &shapes_idx,
        shapes: &core_shapes,
        doc: &doc,
    };
    let mut budget = AfEvalBudget::default();
    let violations = eval_expression_constraints(&env, &mut budget).expect("eval expressions");
    assert_eq!(
        violations.len(),
        2,
        "expected 2 violations, got {violations:?}"
    );
    let bad_v = violations
        .iter()
        .find(|v| v.focus_node == Term::iri(format!("{EX}bad")))
        .expect("violation on ex:bad");
    assert_eq!(
        bad_v.annotations,
        vec![(
            format!("{EX}code"),
            Term::typed("E-NO-EVIDENCE", XSD_STRING)
        )]
    );
    let non_bool_v = violations
        .iter()
        .find(|v| v.shape_id == Term::iri(format!("{EX}NonBoolExpr")))
        .expect("integer 1 must violate sh:expression");
    assert_eq!(non_bool_v.focus_node, Term::iri(format!("{EX}good")));
}

#[test]
fn single_pass_vs_fixpoint_transitive_closure_and_multi_stratum_bit_identity() {
    let shapes_ttl = r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix ex: <https://example.org/ex#> .
        @prefix derived: <https://paiml.com/ont/derived/> .

        ex:NodeTarget a sh:SPARQLTarget ;
            sh:select "SELECT ?this WHERE { ?this a <https://example.org/ex#Node> }" .

        ex:ReachShape a sh:NodeShape ;
            sh:target ex:NodeTarget ;
            sh:rule [
                a sh:TripleRule ;
                sh:order 1 ;
                sh:subject sh:this ;
                sh:predicate derived:reaches ;
                sh:object [
                    sh:union (
                        [ sh:path ex:edge ]
                        [ sh:path derived:reaches ; sh:nodes [ sh:path ex:edge ] ]
                    )
                ]
            ] ;
            sh:rule [
                a sh:TripleRule ;
                sh:order 2 ;
                sh:subject sh:this ;
                sh:predicate derived:reachCount ;
                sh:object [ sh:count [ sh:path derived:reaches ] ]
            ] ;
            sh:rule [
                a sh:SPARQLRule ;
                sh:order 3 ;
                sh:construct """
                    PREFIX derived: <https://paiml.com/ont/derived/>
                    CONSTRUCT { $this derived:summary _:s . }
                    WHERE { $this derived:reachCount ?c . }
                """
            ] .
    "#;
    let shapes_idx = parse_ttl(shapes_ttl);
    let doc = parse_af_document(&shapes_idx).expect("parse AF");
    let shapes = RdfShapeGraph::default();
    let program = compile_af_program(&shapes_idx, &shapes, &AuthorityPolicy::default())
        .expect("compile multi-stratum AF program");

    // 4-node chain + cycle: n1 -> n2 -> n3 -> n4 -> n2
    let data_a = parse_ttl(
        r#"
        @prefix ex: <https://example.org/ex#> .
        ex:n1 a ex:Node ; ex:edge ex:n2 .
        ex:n2 a ex:Node ; ex:edge ex:n3 .
        ex:n3 a ex:Node ; ex:edge ex:n4 .
        ex:n4 a ex:Node ; ex:edge ex:n2 .
        "#,
    );
    // Shuffled insertion order (F9 bit-identity test)
    let data_b = parse_ttl(
        r#"
        @prefix ex: <https://example.org/ex#> .
        ex:n4 ex:edge ex:n2 ; a ex:Node .
        ex:n2 ex:edge ex:n3 ; a ex:Node .
        ex:n1 ex:edge ex:n2 ; a ex:Node .
        ex:n3 ex:edge ex:n4 ; a ex:Node .
        "#,
    );

    let mut b_sp = AfEvalBudget::default();
    let out_sp = run_af_inference(
        &data_a,
        &shapes_idx,
        &shapes,
        &program,
        &doc,
        InferMode::SinglePass,
        &mut b_sp,
    )
    .expect("single-pass infer");
    assert_eq!(out_sp.receipt.mode, "single-pass");

    let mut b_fp_a = AfEvalBudget::default();
    let out_fp_a = run_af_inference(
        &data_a,
        &shapes_idx,
        &shapes,
        &program,
        &doc,
        InferMode::Fixpoint,
        &mut b_fp_a,
    )
    .expect("fixpoint infer A");

    let mut b_fp_b = AfEvalBudget::default();
    let out_fp_b = run_af_inference(
        &data_b,
        &shapes_idx,
        &shapes,
        &program,
        &doc,
        InferMode::Fixpoint,
        &mut b_fp_b,
    )
    .expect("fixpoint infer B");

    // Fixpoint derives strictly more transitive edges than single-pass!
    assert!(
        out_fp_a.derived_triples.len() > out_sp.derived_triples.len(),
        "fixpoint ({}) must derive more than single-pass ({})",
        out_fp_a.derived_triples.len(),
        out_sp.derived_triples.len()
    );
    // n1 must reach n4 in fixpoint!
    assert!(out_fp_a.derived_triples.iter().any(|t| {
        t.subject == Term::iri(format!("{EX}n1"))
            && t.predicate == format!("{DERIVED}reaches")
            && t.object == Term::iri(format!("{EX}n4"))
    }));
    // Cross-order bit-identity including canonical BLAKE3 blank nodes!
    assert_eq!(out_fp_a.derived_ntriples, out_fp_b.derived_ntriples);
    assert_eq!(
        out_fp_a.receipt.derived_ntriples_sha256,
        out_fp_b.receipt.derived_ntriples_sha256
    );
    assert!(out_fp_a.derived_ntriples.contains("_:af_"));
}

#[test]
fn fail_closed_budgets_refuse_step_string_and_derived_triple_overflows() {
    let data = parse_ttl(
        r#"
        @prefix ex: <https://example.org/ex#> .
        ex:n1 a ex:Node ; ex:tag "aaaaaaaaaa" , "bbbbbbbbbb" .
        "#,
    );
    let eff = EffectiveIndex::new(&data);
    let empty = TripleIndex::from_graph(&Graph::new());
    let shapes = RdfShapeGraph::default();
    let doc = AfDocument::default();
    let env = AfEvalEnv {
        eff: &eff,
        shapes_idx: &empty,
        shapes: &shapes,
        doc: &doc,
    };
    let focus = Term::iri(format!("{EX}n1"));

    // 1. Step budget = 1 exhausted -> BudgetExhausted (exit 3)
    let mut tiny_steps = AfEvalBudget {
        max_steps: 1,
        ..AfEvalBudget::default()
    };
    let err_s = eval_node_expr(
        &env,
        &NodeExpr::Count(Box::new(NodeExpr::Path {
            path: PropertyPath::Predicate(format!("{EX}tag")),
            nodes: None,
        })),
        &focus,
        &mut tiny_steps,
    )
    .expect_err("step budget overflow must fail closed");
    assert_eq!(err_s.kind, AfRefusalKind::BudgetExhausted);
    assert_eq!(err_s.exit_code(), 3);

    // 2. String cap = 8 bytes exhausted on groupConcat -> BudgetExhausted (exit 3)
    let mut tiny_str = AfEvalBudget {
        max_string_bytes: 8,
        ..AfEvalBudget::default()
    };
    let err_str = eval_node_expr(
        &env,
        &NodeExpr::GroupConcat {
            nodes: Box::new(NodeExpr::Path {
                path: PropertyPath::Predicate(format!("{EX}tag")),
                nodes: None,
            }),
            separator: Some(",".to_owned()),
        },
        &focus,
        &mut tiny_str,
    )
    .expect_err("string cap overflow must fail closed");
    assert_eq!(err_str.kind, AfRefusalKind::BudgetExhausted);
    assert_eq!(err_str.exit_code(), 3);

    // 3. Derived triple cap = 0 exhausted during inference -> BudgetExhausted (exit 3)
    let shapes_ttl = r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix ex: <https://example.org/ex#> .
        @prefix derived: <https://paiml.com/ont/derived/> .

        ex:T a sh:SPARQLTarget ;
            sh:select "SELECT ?this WHERE { ?this a <https://example.org/ex#Node> }" .
        ex:S a sh:NodeShape ;
            sh:target ex:T ;
            sh:rule [
                a sh:TripleRule ;
                sh:subject sh:this ;
                sh:predicate derived:marked ;
                sh:object derived:Marked
            ] .
    "#;
    let s_idx = parse_ttl(shapes_ttl);
    let d_af = parse_af_document(&s_idx).expect("parse AF");
    let prog = compile_af_program(&s_idx, &shapes, &AuthorityPolicy::default()).expect("compile");
    let mut zero_derived = AfEvalBudget {
        max_derived_triples: 0,
        ..AfEvalBudget::default()
    };
    let err_d = run_af_inference(
        &data,
        &s_idx,
        &shapes,
        &prog,
        &d_af,
        InferMode::Fixpoint,
        &mut zero_derived,
    )
    .expect_err("derived triple cap overflow must fail closed");
    assert_eq!(err_d.kind, AfRefusalKind::BudgetExhausted);
    assert_eq!(err_d.exit_code(), 3);

    // Verify custom target resolution helper directly
    let mut b_ok = AfEvalBudget::default();
    let env_t = AfEvalEnv {
        eff: &eff,
        shapes_idx: &s_idx,
        shapes: &shapes,
        doc: &d_af,
    };
    let targets =
        resolve_all_focus_nodes(&env_t, &Term::iri(format!("{EX}S")), &mut b_ok).expect("targets");
    assert_eq!(targets.len(), 1);
    assert!(targets.contains(&focus));
    assert_eq!(RDF_TYPE, "http://www.w3.org/1999/02/22-rdf-syntax-ns#type");
    assert_eq!(XSD_BOOLEAN, "http://www.w3.org/2001/XMLSchema#boolean");
}

#[test]
fn validate_sparql_and_bridge_refuse_af_predicates() {
    use provable_contracts::ontology::shacl_bridge::validate_rdf_shapes;
    use provable_contracts::ontology::shacl_core_eval::CoreEvalError;
    use provable_contracts::ontology::shacl_sparql_eval::{validate_sparql, SparqlLimits};

    let af_shapes = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ;
            sh:targetClass ex:C ;
            sh:expression [ sh:exists [ sh:path ex:p ] ] .
        "#,
    );
    let data = parse_ttl("@prefix ex: <https://example.org/ex#> . ex:a a ex:C .");
    let parsed = parse_rdf_shapes(&af_shapes).expect("parse_rdf_shapes accepts AF predicates");

    let sp_err = validate_sparql(&data, &af_shapes, &parsed, SparqlLimits::default())
        .expect_err("validate_sparql must refuse AF predicates with exit 3");
    assert_eq!(sp_err.exit_code(), 3);

    let br_err = validate_rdf_shapes(&data, &af_shapes)
        .expect_err("shacl_bridge::validate_rdf_shapes must refuse AF predicates");
    assert!(matches!(br_err, CoreEvalError::Unsupported(_)));
}
