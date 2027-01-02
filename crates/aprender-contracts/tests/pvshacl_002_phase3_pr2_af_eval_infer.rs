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

#[test]
fn node_conforms_to_shape_charges_inner_core_steps_to_budget() {
    use provable_contracts::ontology::shacl_af::eval::node_conforms_to_shape;

    let shapes_idx = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:CondShape a sh:NodeShape ;
            sh:property [
                sh:path [ sh:oneOrMorePath ex:next ] ;
                sh:minCount 1 ;
            ] .
        "#,
    );
    let data = parse_ttl(
        r#"
        @prefix ex: <https://example.org/ex#> .
        ex:n0 ex:next ex:n1 .
        ex:n1 ex:next ex:n2 .
        ex:n2 ex:next ex:n3 .
        "#,
    );
    let parsed = parse_rdf_shapes(&shapes_idx).expect("parse shapes");
    let doc = parse_af_document(&shapes_idx).expect("parse AF");
    let eff = EffectiveIndex::new(&data);
    let env = AfEvalEnv {
        eff: &eff,
        shapes_idx: &shapes_idx,
        shapes: &parsed,
        doc: &doc,
    };

    let mut budget = AfEvalBudget::default();
    let ok = node_conforms_to_shape(
        &env,
        &Term::iri(format!("{EX}CondShape")),
        &Term::iri(format!("{EX}n0")),
        &mut budget,
    )
    .expect("conforms check succeeds");
    assert!(ok);
    assert!(
        budget.steps_used > 1,
        "expected inner Core/path steps to be charged to AfEvalBudget, got steps_used={}",
        budget.steps_used
    );

    // Exhausted budget must fail closed with exit 3.
    let mut tiny = AfEvalBudget {
        max_steps: 2,
        ..AfEvalBudget::default()
    };
    let err = node_conforms_to_shape(
        &env,
        &Term::iri(format!("{EX}CondShape")),
        &Term::iri(format!("{EX}n0")),
        &mut tiny,
    )
    .expect_err("tiny step budget must fail closed during inner Core/path evaluation");
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn disjoint_af_roles_and_exit_lattice_dominance_in_parse_and_stratify() {
    use provable_contracts::ontology::shacl_af::parse_and_stratify_af;

    // 1. Malformed(2) TripleRule + unrelated orphan AF predicate -> Refused(3) dominates.
    let mal_plus_orphan = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:BadRuleShape a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:rule [
                a sh:TripleRule ;
                sh:subject sh:this ;
                sh:object true ;
            ] .

        ex:Orphan sh:exists [ sh:path ex:p ] .
        "#,
    );
    let err = parse_af_document(&mal_plus_orphan)
        .expect_err("orphan AF predicate must dominate Malformed(2) rule");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 2. Malformed(2) TripleRule + Refused(3) stratification violation (sh:SPARQLTargetType) -> Refused(3).
    let mal_plus_strat = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:TargetTypeShape a sh:NodeShape ;
            sh:target [
                a ex:CustomTargetType ;
                ex:arg "x" ;
            ] .

        ex:BadRuleShape a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:rule [
                a sh:TripleRule ;
                sh:subject sh:this ;
                sh:object true ;
            ] .
        "#,
    );
    let parsed_ms = parse_rdf_shapes(&mal_plus_strat).expect("parse shapes");
    let err = parse_and_stratify_af(&mal_plus_strat, &parsed_ms, &AuthorityPolicy::default())
        .expect_err("Refused(3) stratification must dominate Malformed(2) parse error");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 3. Intra-pillar Malformed(2) rule #1 + Refused(3) cyclic NodeExpr on rule #2 -> Refused(3).
    let intra_pillar = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        @prefix derived: <https://paiml.com/ont/derived/> .

        ex:ShapeA a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:rule [
                a sh:TripleRule ;
                sh:subject sh:this ;
                sh:object true ;
            ] ;
            sh:rule [
                a sh:TripleRule ;
                sh:subject sh:this ;
                sh:predicate derived:loop ;
                sh:object ex:CyclicExpr ;
            ] .

        ex:CyclicExpr sh:exists ex:CyclicExpr .
        "#,
    );
    let err = parse_af_document(&intra_pillar)
        .expect_err("cyclic NodeExpr in rule #2 must dominate Malformed(2) in rule #1");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 4. Same-subject cross-role collision (TripleRule missing sh:predicate + sh:exists) -> Refused(3).
    let same_subj_rule_expr = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:S a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:rule [
                a sh:TripleRule ;
                sh:subject sh:this ;
                sh:object true ;
                sh:exists [ sh:path ex:p ] ;
            ] .
        "#,
    );
    let err = parse_af_document(&same_subj_rule_expr)
        .expect_err("Rule+NodeExpr collision on malformed TripleRule must exit 3");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 5. Same-subject duplicate sh:exists + nested sh:expression -> Refused(3).
    let dup_exists_with_expr = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:S a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:expression [
                sh:exists [ sh:path ex:a ] , [ sh:path ex:b ] ;
                sh:expression [ sh:exists [ sh:path ex:c ] ] ;
            ] .
        "#,
    );
    let err = parse_af_document(&dup_exists_with_expr)
        .expect_err("duplicate sh:exists + sh:expression on same node must exit 3");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 6. Same-subject sh:filterShape missing sh:nodes + co-occurring sh:exists -> Refused(3).
    let cooccurring_node_expr = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:S a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:expression [
                sh:filterShape ex:S ;
                sh:exists [ sh:path ex:p ] ;
            ] .
        "#,
    );
    let err = parse_af_document(&cooccurring_node_expr)
        .expect_err("co-occurring sh:filterShape (missing sh:nodes) + sh:exists must exit 3");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 7. Untyped SPARQLTarget with duplicate sh:select + sh:expression -> Refused(3).
    let dup_select_target_with_expr = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:S a sh:NodeShape ;
            sh:target [
                sh:select "SELECT ?this WHERE { ?this a <https://example.org/ex#A> }" ,
                          "SELECT ?this WHERE { ?this a <https://example.org/ex#B> }" ;
                sh:expression [ sh:exists [ sh:path ex:p ] ] ;
            ] .
        "#,
    );
    let err = parse_af_document(&dup_select_target_with_expr)
        .expect_err("untyped SPARQLTarget with duplicate sh:select + sh:expression must exit 3");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 8. Malformed SPARQLRule (sh:construct 123) carrying misplaced sh:subject -> Refused(3).
    let mixed_sparql_triple_rule = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:S a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:rule [
                a sh:SPARQLRule ;
                sh:construct 123 ;
                sh:subject sh:this ;
            ] .
        "#,
    );
    let err = parse_af_document(&mixed_sparql_triple_rule)
        .expect_err("SPARQLRule mixing sh:subject must exit 3");
    assert_eq!(err.exit_code(), 3, "err={err}");

    // 9. Positive exit-2 preservation: sh:if missing sh:then with valid child NodeExprs -> Malformed(2).
    let malformed_if_only = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:S a sh:NodeShape ;
            sh:targetClass ex:Widget ;
            sh:expression [
                sh:if [ sh:exists [ sh:path ex:a ] ] ;
                sh:else [ sh:count [ sh:path ex:b ] ] ;
            ] .
        "#,
    );
    let err = parse_af_document(&malformed_if_only)
        .expect_err("sh:if missing sh:then must return Malformed(2)");
    assert_eq!(
        err.exit_code(),
        2,
        "sh:if missing sh:then with valid children must stay exit 2 (not falsely escalated); err={err}"
    );
}

#[test]
fn exit_lattice_no_early_short_circuit_across_all_child_parsers() {
    use provable_contracts::ontology::shacl_af::parse_and_stratify_af;

    // F1A: duplicate sh:path + self-loop sh:nodes -> exit 3.
    let f1a = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ; sh:expression ex:SelfLoop .
        ex:SelfLoop sh:path ex:a , ex:b ; sh:nodes ex:SelfLoop .
        "#,
    );
    assert_eq!(parse_af_document(&f1a).expect_err("F1A").exit_code(), 3);

    // F1B: duplicate sh:path + valid sh:nodes child -> exit 2 (not falsely escalated).
    let f1b = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ;
            sh:expression [ sh:path ex:a , ex:b ; sh:nodes [ sh:exists [ sh:path ex:c ] ] ] .
        "#,
    );
    assert_eq!(parse_af_document(&f1b).expect_err("F1B").exit_code(), 2);

    // F2A: malformed sh:if branch + cyclic sh:then branch -> exit 3.
    let f2a = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ; sh:expression ex:IfLoop .
        ex:IfLoop sh:if [ sh:filterShape ex:S ] ; sh:then ex:IfLoop ; sh:else sh:this .
        "#,
    );
    assert_eq!(parse_af_document(&f2a).expect_err("F2A").exit_code(), 3);

    // F2B: malformed sh:if branch + valid sh:then branch -> exit 2.
    let f2b = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ;
            sh:expression [ sh:if [ sh:filterShape ex:S ] ; sh:then [ sh:exists [ sh:path ex:a ] ] ; sh:else sh:this ] .
        "#,
    );
    assert_eq!(parse_af_document(&f2b).expect_err("F2B").exit_code(), 2);

    // F3A: duplicate sh:order + cyclic TripleRule sh:object -> exit 3.
    let f3a = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ;
            sh:rule [ a sh:TripleRule ; sh:order 1 , 2 ; sh:subject sh:this ; sh:predicate ex:p ; sh:object [ sh:path _:cyc ] ] .
        _:cyc sh:inversePath _:cyc .
        "#,
    );
    assert_eq!(parse_af_document(&f3a).expect_err("F3A").exit_code(), 3);

    // F3B: duplicate sh:order + valid TripleRule sh:object -> exit 2.
    let f3b = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ;
            sh:rule [ a sh:TripleRule ; sh:order 1 , 2 ; sh:subject sh:this ; sh:predicate ex:p ; sh:object [ sh:exists [ sh:path ex:q ] ] ] .
        "#,
    );
    assert_eq!(parse_af_document(&f3b).expect_err("F3B").exit_code(), 2);

    // F4A: duplicate sh:returnType + recursive function self-call -> exit 3 via parse_and_stratify_af.
    let f4a = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget .
        ex:fn1 a sh:Function ;
            sh:returnType xsd:boolean , xsd:string ;
            sh:bodyExpression [ ex:fn1 ( sh:this ) ] .
        "#,
    );
    let parsed_f4a = parse_rdf_shapes(&f4a).expect("parse shapes f4a");
    assert_eq!(
        parse_and_stratify_af(&f4a, &parsed_f4a, &AuthorityPolicy::default())
            .expect_err("F4A")
            .exit_code(),
        3
    );

    // F4B: duplicate sh:returnType + valid sh:bodyExpression -> exit 2.
    let f4b = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget .
        ex:fn1 a sh:Function ;
            sh:returnType xsd:boolean , xsd:string ;
            sh:bodyExpression [ sh:exists [ sh:path ex:p ] ] .
        "#,
    );
    assert_eq!(parse_af_document(&f4b).expect_err("F4B").exit_code(), 2);

    // F5A: sh:union with malformed item #1 + cyclic item #2 -> exit 3.
    let f5a = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ; sh:expression ex:UnionLoop .
        ex:UnionLoop sh:union ( [ sh:filterShape ex:S ] ex:UnionLoop ) .
        "#,
    );
    assert_eq!(parse_af_document(&f5a).expect_err("F5A").exit_code(), 3);

    // F5B: sh:union with malformed item #1 + valid item #2 -> exit 2.
    let f5b = parse_ttl(
        r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .
        ex:S a sh:NodeShape ; sh:targetClass ex:Widget ;
            sh:expression [ sh:union ( [ sh:filterShape ex:S ] [ sh:exists [ sh:path ex:a ] ] ) ] .
        "#,
    );
    assert_eq!(parse_af_document(&f5b).expect_err("F5B").exit_code(), 2);
}
