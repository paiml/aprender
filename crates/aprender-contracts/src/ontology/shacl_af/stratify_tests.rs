use super::*;

#[test]
fn stratify_recursive_scc_constructive_allowlist_witness() {
    let reach = "https://paiml.com/ont/derived/reaches";
    let edge = "https://example.org/edge";
    let valid_doc = AfDocument {
        rules: vec![AfRule {
            id: Term::iri("https://example.org/ReachTransitive"),
            owning_shape: Term::iri("https://example.org/GraphShape"),
            order_micros: 0,
            deactivated: false,
            conditions: Vec::new(),
            body: RuleBody::TripleRule {
                subject: Box::new(NodeExpr::This),
                predicate: Box::new(NodeExpr::Constant(Term::iri(reach))),
                object: Box::new(NodeExpr::Union(vec![
                    NodeExpr::Path {
                        path: PropertyPath::Predicate(edge.to_string()),
                        nodes: None,
                    },
                    NodeExpr::Path {
                        path: PropertyPath::Predicate(reach.to_string()),
                        nodes: Some(Box::new(NodeExpr::Path {
                            path: PropertyPath::Predicate(edge.to_string()),
                            nodes: None,
                        })),
                    },
                ])),
            },
        }],
        ..AfDocument::default()
    };

    let prog = stratify_af_program(
        &valid_doc,
        &RdfShapeGraph::default(),
        &AuthorityPolicy::default(),
    )
    .expect("constructive allowlist in recursive SCC must pass");
    assert_eq!(prog.rules.len(), 1);
    assert_eq!(prog.rules[0].kind, StratumKind::RecursiveScc);

    let non_monotone_doc = AfDocument {
        rules: vec![AfRule {
            id: Term::iri("https://example.org/ReachCount"),
            owning_shape: Term::iri("https://example.org/GraphShape"),
            order_micros: 0,
            deactivated: false,
            conditions: Vec::new(),
            body: RuleBody::TripleRule {
                subject: Box::new(NodeExpr::This),
                predicate: Box::new(NodeExpr::Constant(Term::iri(reach))),
                object: Box::new(NodeExpr::Count(Box::new(NodeExpr::Path {
                    path: PropertyPath::Predicate(reach.to_string()),
                    nodes: None,
                }))),
            },
        }],
        ..AfDocument::default()
    };

    let err = stratify_af_program(
        &non_monotone_doc,
        &RdfShapeGraph::default(),
        &AuthorityPolicy::default(),
    )
    .expect_err("non-monotone sh:count inside recursive SCC must be refused");
    assert!(matches!(
        err.kind,
        AfRefusalKind::NonAllowlistedInRecursiveScc | AfRefusalKind::UnstratifiableNegativeCycle
    ));
}
