//! PVSHACL-002 Phase 3 PR-1 — Popperian integration tests for SHACL-AF 6-pillar AST,
//! acyclic parser, transitive Function-DAG & shape-polarity stratifier, closed constructive
//! V_s-preserving recursive-SCC allowlist, anti-laundering authority boundary, and canonical
//! BLAKE3 DAG blank-node derivation (F7, F8, F9, F10).

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::path::PropertyPath;
use provable_contracts::ontology::rdf::{
    BlankAllocator, Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING,
};
use provable_contracts::ontology::shacl_af::ast::{
    canonical_dag_bnode, AfDocument, AfRefusalKind, AfRule, AuthorityPolicy, CustomTarget,
    FunctionBody, NodeExpr, RuleBody, ShaclFunction, MAX_AF_EXPR_DEPTH, MAX_AF_EXPR_NODES,
};
use provable_contracts::ontology::shacl_af::compile_af_program;
use provable_contracts::ontology::shacl_af::parse::{
    parse_af_document, parse_node_expr, parse_order_micros,
};
use provable_contracts::ontology::shacl_af::stratify::{
    stratify_af_program, StratifiedAfProgram, StratumKind,
};
use provable_contracts::ontology::shacl_parse_rdf::{CoreConstraint, RdfShape, RdfShapeGraph};
use provable_contracts::ontology::shacl_report::Severity;
use provable_contracts::ontology::shacl_targets::TargetSpec;
use provable_contracts::ontology::shacl_verdict::ShaclVerdict;
use provable_contracts::ontology::turtle_parse::{read as read_turtle, Source, Texts};
use std::collections::BTreeMap;

const DERIVED: &str = "https://paiml.com/ont/derived/";
const EX: &str = "https://example.org/ex#";
const SH: &str = "http://www.w3.org/ns/shacl#";

fn triple_rule(subject: NodeExpr, predicate: NodeExpr, object: NodeExpr) -> RuleBody {
    RuleBody::TripleRule {
        subject: Box::new(subject),
        predicate: Box::new(predicate),
        object: Box::new(object),
    }
}

fn iri(ns: &str, local: &str) -> Term {
    Term::iri(format!("{ns}{local}"))
}

fn make_shape(id: Term, path: Option<PropertyPath>, constraints: Vec<CoreConstraint>) -> RdfShape {
    RdfShape {
        id: id.clone(),
        is_property: path.is_some(),
        path,
        targets: TargetSpec {
            shape_id: id,
            is_implicit_class: false,
            target_nodes: Vec::new(),
            target_classes: Vec::new(),
            target_subjects_of: Vec::new(),
            target_objects_of: Vec::new(),
        },
        deactivated: false,
        severity: Severity::Violation,
        messages: Vec::new(),
        constraints,
        sparql: Vec::new(),
    }
}

fn parse_ttl(ttl: &str) -> TripleIndex {
    let mut alloc = BlankAllocator::default();
    let g = read_turtle(
        ttl,
        "shapes.ttl",
        Source::Turtle(Some("https://example.org/shapes.ttl")),
        Texts::Valid,
        &mut alloc,
    )
    .expect("valid turtle fixture");
    TripleIndex::from_graph(&g)
}

#[test]
fn stratified_program_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<StratifiedAfProgram>();
}

#[test]
fn valid_dag_stratum_allows_full_6_pillar_af_surface() {
    let ttl = r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        @prefix ex: <https://example.org/ex#> .
        @prefix derived: <https://paiml.com/ont/derived/> .

        ex:TargetA a sh:SPARQLTarget ;
            sh:select "SELECT ?this WHERE { ?this <https://example.org/ex#base> ?x }" .

        ex:ScoreFn a sh:Function ;
            sh:bodyExpression [ sh:count [ sh:path ex:evidence ] ] .

        ex:GradShape a sh:NodeShape ;
            sh:target ex:TargetA ;
            sh:expression [ sh:exists [ sh:path ex:evidence ] ] ;
            sh:resultAnnotation [
                sh:annotationProperty ex:reason ;
                sh:annotationVarName "reason"
            ] ;
            sh:rule [
                a sh:TripleRule ;
                sh:order 1 ;
                sh:subject sh:this ;
                sh:predicate derived:score ;
                sh:object [ sh:count [ sh:path ex:evidence ] ]
            ] ;
            sh:rule [
                a sh:TripleRule ;
                sh:order 2 ;
                sh:subject sh:this ;
                sh:predicate rdf:type ;
                sh:object derived:GraduationReady
            ] ;
            sh:rule [
                a sh:SPARQLRule ;
                sh:order 3 ;
                sh:construct """
                    PREFIX derived: <https://paiml.com/ont/derived/>
                    CONSTRUCT { $this derived:witness _:w . }
                    WHERE { $this derived:score ?s . }
                """
            ] .
    "#;
    let idx = parse_ttl(ttl);
    let shapes = RdfShapeGraph::default();
    let prog = compile_af_program(&idx, &shapes, &AuthorityPolicy::default())
        .expect("full 6-pillar DAG stratum must compile");
    assert_eq!(prog.rules.len(), 3);
    assert!(prog.rules.iter().all(|r| r.kind == StratumKind::Dag));
    assert_eq!(prog.function_topo_order.len(), 1);
    assert!(prog.target_read_predicates.contains(&format!("{EX}base")));
}

#[test]
fn valid_recursive_scc_with_constructive_allowlist_passes() {
    let mut shapes = RdfShapeGraph::default();
    let pos_filter = iri(EX, "PositiveNodeFilter");
    let pos_prop = iri(EX, "PositiveProp");
    shapes.shapes.insert(
        pos_prop.clone(),
        make_shape(
            pos_prop.clone(),
            Some(PropertyPath::Predicate(format!("{EX}active"))),
            vec![CoreConstraint::MinCount(1)],
        ),
    );
    shapes.shapes.insert(
        pos_filter.clone(),
        make_shape(
            pos_filter.clone(),
            None,
            vec![CoreConstraint::Property(pos_prop)],
        ),
    );

    let reach = format!("{DERIVED}reaches");
    let doc = AfDocument {
        rules: vec![AfRule {
            id: iri(EX, "ReachTransitive"),
            owning_shape: iri(EX, "GraphShape"),
            order_micros: 0,
            deactivated: false,
            conditions: vec![pos_filter.clone()],
            body: triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(reach.clone())),
                NodeExpr::Union(vec![
                    NodeExpr::Path {
                        path: PropertyPath::Predicate(format!("{EX}edge")),
                        nodes: None,
                    },
                    NodeExpr::FilterShape {
                        shape: pos_filter,
                        nodes: Box::new(NodeExpr::Path {
                            path: PropertyPath::Predicate(reach.clone()),
                            nodes: Some(Box::new(NodeExpr::Path {
                                path: PropertyPath::Predicate(format!("{EX}edge")),
                                nodes: None,
                            })),
                        }),
                    },
                ]),
            ),
        }],
        ..AfDocument::default()
    };

    let prog = stratify_af_program(&doc, &shapes, &AuthorityPolicy::default())
        .expect("constructive allowlist in recursive SCC must pass");
    assert_eq!(prog.rules.len(), 1);
    assert_eq!(prog.rules[0].kind, StratumKind::RecursiveScc);
}

#[test]
fn defect_unstratifiable_negative_cycle_via_condition_sh_not() {
    let p_a = format!("{DERIVED}flagA");
    let mut shapes = RdfShapeGraph::default();
    let prop_a = iri(EX, "HasFlagA");
    let not_a = iri(EX, "NotFlagA");
    shapes.shapes.insert(
        prop_a.clone(),
        make_shape(
            prop_a.clone(),
            Some(PropertyPath::Predicate(p_a.clone())),
            vec![CoreConstraint::MinCount(1)],
        ),
    );
    shapes.shapes.insert(
        not_a.clone(),
        make_shape(not_a.clone(), None, vec![CoreConstraint::Not(prop_a)]),
    );

    let doc = AfDocument {
        rules: vec![AfRule {
            id: iri(EX, "SelfNegCond"),
            owning_shape: iri(EX, "S"),
            order_micros: 0,
            deactivated: false,
            conditions: vec![not_a],
            body: triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(p_a)),
                NodeExpr::Constant(Term::typed("true", XSD_BOOLEAN)),
            ),
        }],
        ..AfDocument::default()
    };

    let err = stratify_af_program(&doc, &shapes, &AuthorityPolicy::default())
        .expect_err("negative cycle via sh:condition sh:not must be refused");
    assert_eq!(err.kind, AfRefusalKind::UnstratifiableNegativeCycle);
    assert_eq!(err.verdict(), ShaclVerdict::Refused);
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn defect_unstratifiable_negative_cycle_via_filter_shape_max_count() {
    let p_a = format!("{DERIVED}tag");
    let mut shapes = RdfShapeGraph::default();
    let zero_tag = iri(EX, "ZeroTagShape");
    shapes.shapes.insert(
        zero_tag.clone(),
        make_shape(
            zero_tag.clone(),
            Some(PropertyPath::Predicate(p_a.clone())),
            vec![CoreConstraint::MaxCount(0)],
        ),
    );

    let doc = AfDocument {
        rules: vec![AfRule {
            id: iri(EX, "FilterMaxCountCycle"),
            owning_shape: iri(EX, "S"),
            order_micros: 0,
            deactivated: false,
            conditions: Vec::new(),
            body: triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(p_a)),
                NodeExpr::FilterShape {
                    shape: zero_tag,
                    nodes: Box::new(NodeExpr::This),
                },
            ),
        }],
        ..AfDocument::default()
    };

    let err = stratify_af_program(&doc, &shapes, &AuthorityPolicy::default())
        .expect_err("negative cycle via sh:filterShape maxCount 0 must be refused");
    assert_eq!(err.kind, AfRefusalKind::UnstratifiableNegativeCycle);
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn defect_unstratifiable_negative_cycle_via_qvs_disjoint_sibling_negation() {
    // F7: sh:qualifiedValueShapesDisjoint true places sibling shapes under negation.
    let p_sib = format!("{DERIVED}sibMark");
    let mut shapes = RdfShapeGraph::default();
    let qvs_primary = iri(EX, "QvsPrimary");
    let qvs_sibling = iri(EX, "QvsSibling");
    let parent_qvs = iri(EX, "DisjointParent");

    shapes.shapes.insert(
        qvs_primary.clone(),
        make_shape(
            qvs_primary.clone(),
            Some(PropertyPath::Predicate(format!("{EX}base"))),
            vec![CoreConstraint::MinCount(1)],
        ),
    );
    shapes.shapes.insert(
        qvs_sibling.clone(),
        make_shape(
            qvs_sibling.clone(),
            Some(PropertyPath::Predicate(p_sib.clone())),
            vec![CoreConstraint::MinCount(1)],
        ),
    );
    shapes.shapes.insert(
        parent_qvs.clone(),
        make_shape(
            parent_qvs.clone(),
            Some(PropertyPath::Predicate(format!("{EX}item"))),
            vec![
                CoreConstraint::QualifiedValueShape {
                    shape: qvs_primary,
                    min: Some(1),
                    max: None,
                    disjoint: true,
                },
                CoreConstraint::QualifiedValueShape {
                    shape: qvs_sibling,
                    min: Some(1),
                    max: None,
                    disjoint: true,
                },
            ],
        ),
    );

    let doc = AfDocument {
        rules: vec![AfRule {
            id: iri(EX, "QvsDisjointCycle"),
            owning_shape: iri(EX, "S"),
            order_micros: 0,
            deactivated: false,
            conditions: vec![parent_qvs],
            body: triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(p_sib)),
                NodeExpr::Constant(Term::typed("1", XSD_INTEGER)),
            ),
        }],
        ..AfDocument::default()
    };

    let err = stratify_af_program(&doc, &shapes, &AuthorityPolicy::default())
        .expect_err("QVS disjoint sibling negation cycle must be refused");
    assert_eq!(err.kind, AfRefusalKind::UnstratifiableNegativeCycle);
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn defect_unstratifiable_negative_cycle_via_transitive_function_body() {
    let p_a = format!("{DERIVED}fnCyclePred");
    let fn_inner = iri(EX, "fnInner");
    let fn_outer = iri(EX, "fnOuter");
    let mut functions = BTreeMap::new();
    functions.insert(
        fn_inner.clone(),
        ShaclFunction {
            id: fn_inner.clone(),
            params: Vec::new(),
            return_type: None,
            body: FunctionBody::BodyExpr(NodeExpr::Count(Box::new(NodeExpr::Path {
                path: PropertyPath::Predicate(p_a.clone()),
                nodes: None,
            }))),
        },
    );
    functions.insert(
        fn_outer.clone(),
        ShaclFunction {
            id: fn_outer.clone(),
            params: Vec::new(),
            return_type: None,
            body: FunctionBody::BodyExpr(NodeExpr::FunctionCall {
                func: fn_inner,
                args: Vec::new(),
            }),
        },
    );

    let doc = AfDocument {
        functions,
        rules: vec![AfRule {
            id: iri(EX, "TransitiveFnCycle"),
            owning_shape: iri(EX, "S"),
            order_micros: 0,
            deactivated: false,
            conditions: Vec::new(),
            body: triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(p_a)),
                NodeExpr::FunctionCall {
                    func: fn_outer,
                    args: Vec::new(),
                },
            ),
        }],
        ..AfDocument::default()
    };

    let err = stratify_af_program(&doc, &RdfShapeGraph::default(), &AuthorityPolicy::default())
        .expect_err("negative cycle through transitive sh:Function body must be refused");
    assert_eq!(err.kind, AfRefusalKind::UnstratifiableNegativeCycle);
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn defect_direct_and_mutual_recursive_function_cycles_refused() {
    let f1 = iri(EX, "f1");
    let f2 = iri(EX, "f2");
    let mut functions = BTreeMap::new();
    functions.insert(
        f1.clone(),
        ShaclFunction {
            id: f1.clone(),
            params: Vec::new(),
            return_type: None,
            body: FunctionBody::BodyExpr(NodeExpr::FunctionCall {
                func: f2.clone(),
                args: Vec::new(),
            }),
        },
    );
    functions.insert(
        f2.clone(),
        ShaclFunction {
            id: f2,
            params: Vec::new(),
            return_type: None,
            body: FunctionBody::BodyExpr(NodeExpr::FunctionCall {
                func: f1,
                args: Vec::new(),
            }),
        },
    );
    let doc = AfDocument {
        functions,
        ..AfDocument::default()
    };
    let err = stratify_af_program(&doc, &RdfShapeGraph::default(), &AuthorityPolicy::default())
        .expect_err("mutual recursive sh:Function cycle must be refused");
    assert_eq!(err.kind, AfRefusalKind::RecursiveFunctionCycle);
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn defect_cyclic_rdf_node_expr_and_depth_node_budgets_refused() {
    // 1. Cyclic NodeExpr graph: _:a sh:distinct _:b . _:b sh:distinct _:a .
    let mut g = Graph::new();
    let a = Term::Blank(1);
    let b = Term::Blank(2);
    g.insert_term(a.clone(), format!("{SH}distinct"), b.clone());
    g.insert_term(b, format!("{SH}distinct"), a.clone());
    let idx = TripleIndex::from_graph(&g);
    let err = parse_node_expr(&idx, &a).expect_err("cyclic NodeExpr must be refused");
    assert_eq!(err.kind, AfRefusalKind::CyclicNodeExpr);
    assert_eq!(err.exit_code(), 3);

    // 2. Depth > MAX_AF_EXPR_DEPTH (32)
    let mut g_deep = Graph::new();
    for i in 0..=(MAX_AF_EXPR_DEPTH + 1) {
        g_deep.insert_term(
            Term::Blank(i as u32),
            format!("{SH}distinct"),
            Term::Blank((i + 1) as u32),
        );
    }
    let idx_deep = TripleIndex::from_graph(&g_deep);
    let err_deep = parse_node_expr(&idx_deep, &Term::Blank(0))
        .expect_err("NodeExpr deeper than 32 must be refused");
    assert_eq!(err_deep.kind, AfRefusalKind::ExprDepthExceeded);
    assert_eq!(err_deep.exit_code(), 3);

    // 3. Node count > MAX_AF_EXPR_NODES (4096) via wide sh:union
    let mut g_wide = Graph::new();
    let root = Term::Blank(0);
    let list_start = Term::Blank(1);
    g_wide.insert_term(root.clone(), format!("{SH}union"), list_start.clone());
    let total = MAX_AF_EXPR_NODES + 5;
    for i in 0..total {
        let cell = Term::Blank((i + 1) as u32);
        let next = if i + 1 < total {
            Term::Blank((i + 2) as u32)
        } else {
            Term::iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#nil")
        };
        g_wide.insert_term(
            cell.clone(),
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#first",
            Term::iri(format!("{SH}this")),
        );
        g_wide.insert_term(
            cell,
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#rest",
            next,
        );
    }
    let idx_wide = TripleIndex::from_graph(&g_wide);
    let err_wide = parse_node_expr(&idx_wide, &root)
        .expect_err("NodeExpr exceeding 4096 nodes must be refused");
    assert_eq!(err_wide.kind, AfRefusalKind::ExprNodeBudgetExceeded);
    assert_eq!(err_wide.exit_code(), 3);
}

#[test]
fn defect_non_allowlisted_constructs_in_recursive_scc_refused() {
    let p_a = format!("{DERIVED}recA");
    let p_b = format!("{DERIVED}recB");
    let fn_id = iri(EX, "helperFn");
    let mut functions = BTreeMap::new();
    functions.insert(
        fn_id.clone(),
        ShaclFunction {
            id: fn_id.clone(),
            params: Vec::new(),
            return_type: None,
            body: FunctionBody::BodyExpr(NodeExpr::This),
        },
    );

    // Base positive cycle: recA <-> recB, where recA tries a forbidden construct.
    let cases: Vec<(&str, RuleBody)> = vec![
        (
            "sh:Function call",
            triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(p_a.clone())),
                NodeExpr::Union(vec![
                    NodeExpr::Path {
                        path: PropertyPath::Predicate(p_b.clone()),
                        nodes: None,
                    },
                    NodeExpr::FunctionCall {
                        func: fn_id,
                        args: Vec::new(),
                    },
                ]),
            ),
        ),
        (
            "sh:distinct",
            triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(p_a.clone())),
                NodeExpr::Distinct(Box::new(NodeExpr::Path {
                    path: PropertyPath::Predicate(p_b.clone()),
                    nodes: None,
                })),
            ),
        ),
        (
            "CONSTRUCT blank node",
            RuleBody::SparqlRule {
                construct: format!(
                    "CONSTRUCT {{ $this <{p_a}> _:b . }} WHERE {{ $this <{p_b}> ?x . }}"
                ),
                prefixes: BTreeMap::new(),
            },
        ),
        (
            "SPARQL CONCAT/BIND",
            RuleBody::SparqlRule {
                construct: format!(
                    "CONSTRUCT {{ $this <{p_a}> ?y . }} WHERE {{ $this <{p_b}> ?x . BIND(CONCAT(?x, \"a\") AS ?y) }}"
                ),
                prefixes: BTreeMap::new(),
            },
        ),
        (
            "SPARQL IRI()",
            RuleBody::SparqlRule {
                construct: format!(
                    "CONSTRUCT {{ $this <{p_a}> ?y . }} WHERE {{ $this <{p_b}> ?x . BIND(IRI(?x) AS ?y) }}"
                ),
                prefixes: BTreeMap::new(),
            },
        ),
        (
            "SPARQL BNODE()",
            RuleBody::SparqlRule {
                construct: format!(
                    "CONSTRUCT {{ $this <{p_a}> ?y . }} WHERE {{ $this <{p_b}> ?x . BIND(BNODE() AS ?y) }}"
                ),
                prefixes: BTreeMap::new(),
            },
        ),
    ];

    for (label, bad_body) in cases {
        let doc = AfDocument {
            functions: functions.clone(),
            rules: vec![
                AfRule {
                    id: iri(EX, "RuleA"),
                    owning_shape: iri(EX, "S"),
                    order_micros: 0,
                    deactivated: false,
                    conditions: Vec::new(),
                    body: bad_body,
                },
                AfRule {
                    id: iri(EX, "RuleB"),
                    owning_shape: iri(EX, "S"),
                    order_micros: 0,
                    deactivated: false,
                    conditions: Vec::new(),
                    body: triple_rule(
                        NodeExpr::This,
                        NodeExpr::Constant(Term::iri(p_b.clone())),
                        NodeExpr::Path {
                            path: PropertyPath::Predicate(p_a.clone()),
                            nodes: None,
                        },
                    ),
                },
            ],
            ..AfDocument::default()
        };
        let err = stratify_af_program(&doc, &RdfShapeGraph::default(), &AuthorityPolicy::default())
            .expect_err(&format!("{label} in recursive SCC must be refused"));
        assert_eq!(
            err.kind,
            AfRefusalKind::NonAllowlistedInRecursiveScc,
            "case {label}"
        );
        assert_eq!(err.exit_code(), 3, "case {label}");
    }
}

#[test]
fn defect_anti_laundering_authority_boundary_refuses_authoritative_heads() {
    let forbidden_heads: Vec<(&str, &str, Option<&str>)> = vec![
        (
            "ont:provedClaim",
            "https://ont.paiml.dev/v1alpha1/provedClaim",
            None,
        ),
        (
            "lean:sorryFree",
            "https://ont.paiml.dev/v1alpha1/lean/sorryFree",
            None,
        ),
        (
            "hf:humanApproved",
            "https://ont.paiml.dev/v1alpha1/hf/humanApproved",
            None,
        ),
        (
            "rdfs:subClassOf",
            "http://www.w3.org/2000/01/rdf-schema#subClassOf",
            None,
        ),
        ("sh:minCount", "http://www.w3.org/ns/shacl#minCount", None),
        (
            "rdf:type ont:Contract",
            RDF_TYPE,
            Some("https://ont.paiml.dev/v1alpha1/Contract"),
        ),
        (
            "rdf:type hf:ApprovedRelease",
            RDF_TYPE,
            Some("https://ont.paiml.dev/v1alpha1/hf/ApprovedRelease"),
        ),
        (
            "unapproved namespace",
            "https://example.org/ex#arbitrary",
            None,
        ),
    ];

    for (label, pred, obj_iri) in forbidden_heads {
        let obj = match obj_iri {
            Some(c) => NodeExpr::Constant(Term::iri(c)),
            None => NodeExpr::Constant(Term::typed("true", XSD_BOOLEAN)),
        };
        let doc = AfDocument {
            rules: vec![AfRule {
                id: iri(EX, "LaunderingRule"),
                owning_shape: iri(EX, "S"),
                order_micros: 0,
                deactivated: false,
                conditions: Vec::new(),
                body: triple_rule(NodeExpr::This, NodeExpr::Constant(Term::iri(pred)), obj),
            }],
            ..AfDocument::default()
        };
        let err = stratify_af_program(&doc, &RdfShapeGraph::default(), &AuthorityPolicy::default())
            .expect_err(&format!("writing {label} must be refused"));
        assert_eq!(
            err.kind,
            AfRefusalKind::UnauthorizedRuleHead,
            "case {label}"
        );
        assert_eq!(err.exit_code(), 3);
    }

    // Writing a predicate read by a target is also refused (TargetPredicateWrite).
    let target_pred = format!("{DERIVED}targetRead");
    let doc_target = AfDocument {
        targets: vec![CustomTarget::NodeExprTarget {
            id: iri(EX, "T"),
            owning_shape: iri(EX, "S"),
            expr: NodeExpr::Path {
                path: PropertyPath::Predicate(target_pred.clone()),
                nodes: None,
            },
        }],
        rules: vec![AfRule {
            id: iri(EX, "WriteTargetPred"),
            owning_shape: iri(EX, "S"),
            order_micros: 0,
            deactivated: false,
            conditions: Vec::new(),
            body: triple_rule(
                NodeExpr::This,
                NodeExpr::Constant(Term::iri(target_pred)),
                NodeExpr::This,
            ),
        }],
        ..AfDocument::default()
    };
    let err_t = stratify_af_program(
        &doc_target,
        &RdfShapeGraph::default(),
        &AuthorityPolicy::default(),
    )
    .expect_err("writing a target-read predicate must be refused");
    assert_eq!(err_t.kind, AfRefusalKind::TargetPredicateWrite);
    assert_eq!(err_t.exit_code(), 3);
}

#[test]
fn defect_dynamic_head_predicate_refused() {
    let doc_triple = AfDocument {
        rules: vec![AfRule {
            id: iri(EX, "DynTripleRule"),
            owning_shape: iri(EX, "S"),
            order_micros: 0,
            deactivated: false,
            conditions: Vec::new(),
            body: triple_rule(
                NodeExpr::This,
                NodeExpr::Path {
                    path: PropertyPath::Predicate(format!("{EX}pred")),
                    nodes: None,
                },
                NodeExpr::This,
            ),
        }],
        ..AfDocument::default()
    };
    let err1 = stratify_af_program(
        &doc_triple,
        &RdfShapeGraph::default(),
        &AuthorityPolicy::default(),
    )
    .expect_err("dynamic sh:predicate must be refused");
    assert_eq!(err1.kind, AfRefusalKind::DynamicHeadPredicate);

    let doc_sparql = AfDocument {
        rules: vec![AfRule {
            id: iri(EX, "DynSparqlRule"),
            owning_shape: iri(EX, "S"),
            order_micros: 0,
            deactivated: false,
            conditions: Vec::new(),
            body: RuleBody::SparqlRule {
                construct: "CONSTRUCT { $this ?p ?o . } WHERE { $this ?p ?o . }".into(),
                prefixes: BTreeMap::new(),
            },
        }],
        ..AfDocument::default()
    };
    let err2 = stratify_af_program(
        &doc_sparql,
        &RdfShapeGraph::default(),
        &AuthorityPolicy::default(),
    )
    .expect_err("CONSTRUCT with variable ?p predicate must be refused");
    assert_eq!(err2.kind, AfRefusalKind::DynamicHeadPredicate);
}

#[test]
fn defect_missing_annotation_property_refused() {
    let ttl = r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <https://example.org/ex#> .

        ex:BadAnnShape a sh:NodeShape ;
            sh:resultAnnotation [
                sh:annotationVarName "v"
            ] .
    "#;
    let idx = parse_ttl(ttl);
    let err = parse_af_document(&idx)
        .expect_err("sh:resultAnnotation missing sh:annotationProperty must be refused");
    assert_eq!(err.kind, AfRefusalKind::MissingAnnotationProperty);
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn defect_forbidden_sparql_constructs_refused() {
    for kw_query in [
        "CONSTRUCT { $this <https://paiml.com/ont/derived/x> ?v . } WHERE { SERVICE <http://remote/ep> { $this <https://example.org/ex#a> ?v . } }",
        "CONSTRUCT { $this <https://paiml.com/ont/derived/x> ?v . } WHERE { SELECT (SAMPLE(?a) AS ?v) WHERE { $this <https://example.org/ex#a> ?a . } }",
        "CONSTRUCT { $this <https://paiml.com/ont/derived/x> ?v . } WHERE { $this <https://example.org/ex#a> ?a . BIND(RAND() AS ?v) }",
    ] {
        let doc = AfDocument {
            rules: vec![AfRule {
                id: iri(EX, "ForbiddenSparql"),
                owning_shape: iri(EX, "S"),
                order_micros: 0,
                deactivated: false,
                conditions: Vec::new(),
                body: RuleBody::SparqlRule {
                    construct: kw_query.into(),
                    prefixes: BTreeMap::new(),
                },
            }],
            ..AfDocument::default()
        };
        let err = stratify_af_program(&doc, &RdfShapeGraph::default(), &AuthorityPolicy::default())
            .expect_err("SERVICE / SAMPLE / RAND must be refused");
        assert_eq!(err.kind, AfRefusalKind::ForbiddenSparqlConstruct);
        assert_eq!(err.exit_code(), 3);
    }
}

#[test]
fn defect_order_stratum_conflict_refused() {
    let p_low = format!("{DERIVED}low");
    let p_high = format!("{DERIVED}high");
    let shape = iri(EX, "ConflictShape");
    let doc = AfDocument {
        rules: vec![
            AfRule {
                id: iri(EX, "RuleLow"),
                owning_shape: shape.clone(),
                order_micros: 2_000_000, // sh:order 2 (higher order)
                deactivated: false,
                conditions: Vec::new(),
                body: triple_rule(
                    NodeExpr::This,
                    NodeExpr::Constant(Term::iri(p_low.clone())),
                    NodeExpr::Path {
                        path: PropertyPath::Predicate(format!("{EX}base")),
                        nodes: None,
                    },
                ),
            },
            AfRule {
                id: iri(EX, "RuleHigh"),
                owning_shape: shape,
                order_micros: 1_000_000, // sh:order 1 (lower order, but depends negatively -> higher stratum!)
                deactivated: false,
                conditions: Vec::new(),
                body: triple_rule(
                    NodeExpr::This,
                    NodeExpr::Constant(Term::iri(p_high)),
                    NodeExpr::Count(Box::new(NodeExpr::Path {
                        path: PropertyPath::Predicate(p_low),
                        nodes: None,
                    })),
                ),
            },
        ],
        ..AfDocument::default()
    };
    let err = stratify_af_program(&doc, &RdfShapeGraph::default(), &AuthorityPolicy::default())
        .expect_err("sh:order contradicting stratum order must be refused");
    assert_eq!(err.kind, AfRefusalKind::OrderStratumConflict);
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn deterministic_rule_ordering_and_canonical_dag_bnode_confluence() {
    // 1. Exact fixed-point sh:order parsing (no floats).
    assert_eq!(
        parse_order_micros(&Term::typed(
            "1.25",
            "http://www.w3.org/2001/XMLSchema#decimal"
        ))
        .expect("decimal order"),
        1_250_000
    );
    assert_eq!(
        parse_order_micros(&Term::typed("-2", XSD_INTEGER)).expect("negative int order"),
        -2_000_000
    );

    // 2. Canonical BLAKE3 blank node is independent of map insertion order (F9).
    let mut m1 = BTreeMap::new();
    m1.insert("b".to_owned(), Term::typed("beta", XSD_STRING));
    m1.insert("a".to_owned(), Term::iri(format!("{EX}alpha")));

    let mut m2 = BTreeMap::new();
    m2.insert("a".to_owned(), Term::iri(format!("{EX}alpha")));
    m2.insert("b".to_owned(), Term::typed("beta", XSD_STRING));

    let bn1 = canonical_dag_bnode("https://example.org/r1", 0, &m1, "slot0");
    let bn2 = canonical_dag_bnode("https://example.org/r1", 0, &m2, "slot0");
    let bn_diff_slot = canonical_dag_bnode("https://example.org/r1", 0, &m1, "slot1");
    assert_eq!(bn1, bn2);
    assert_ne!(bn1, bn_diff_slot);
    assert!(bn1.label.starts_with("af_"));
    assert_eq!(bn1.label.len(), 35);
    assert_eq!(bn1.to_term(), Term::Blank(bn1.id));

    // 3. Deterministic rule sorting by (stratum, order_micros, shape_id, rule_id).
    let p_a = format!("{DERIVED}a");
    let p_b = format!("{DERIVED}b");
    let doc = AfDocument {
        rules: vec![
            AfRule {
                id: iri(EX, "RuleZ"),
                owning_shape: iri(EX, "ShapeA"),
                order_micros: 1_000_000,
                deactivated: false,
                conditions: Vec::new(),
                body: triple_rule(
                    NodeExpr::This,
                    NodeExpr::Constant(Term::iri(p_b)),
                    NodeExpr::This,
                ),
            },
            AfRule {
                id: iri(EX, "RuleA"),
                owning_shape: iri(EX, "ShapeA"),
                order_micros: 0,
                deactivated: false,
                conditions: Vec::new(),
                body: triple_rule(
                    NodeExpr::This,
                    NodeExpr::Constant(Term::iri(p_a)),
                    NodeExpr::This,
                ),
            },
        ],
        ..AfDocument::default()
    };
    let prog = stratify_af_program(&doc, &RdfShapeGraph::default(), &AuthorityPolicy::default())
        .expect("valid rules");
    assert_eq!(prog.rules[0].rule.id, iri(EX, "RuleA"));
    assert_eq!(prog.rules[1].rule.id, iri(EX, "RuleZ"));
}
