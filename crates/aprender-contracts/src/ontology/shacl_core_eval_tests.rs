use super::*;
use crate::ontology::index::RDFS_SUBCLASS_OF;
use crate::ontology::rdf::{Graph, XSD_INTEGER};

const EX: &str = "http://example.org/";
fn ex(n: &str) -> String {
    format!("{EX}{n}")
}
fn iri(n: &str) -> Term {
    Term::iri(ex(n))
}
fn lang(v: &str, tag: &str) -> Term {
    Term::Literal {
        value: v.into(),
        datatype: RDF_LANG_STRING.into(),
        lang: Some(tag.to_ascii_lowercase()),
    }
}
fn idx(triples: &[(Term, &str, Term)]) -> TripleIndex {
    let mut g = Graph::new();
    for (s, p, o) in triples {
        g.insert_term(s.clone(), (*p).to_string(), o.clone());
    }
    TripleIndex::from_graph(&g)
}
fn nshape(id: &str, target: Option<Term>, cs: Vec<CoreConstraint>) -> CoreShape {
    let mut s = CoreShape::new(iri(id));
    if let Some(t) = target {
        s.targets.target_nodes.push(t);
    }
    s.constraints = cs;
    s
}
fn pshape(id: &str, target: Option<Term>, pred: &str, cs: Vec<CoreConstraint>) -> CoreShape {
    let mut s = nshape(id, target, cs);
    s.path = Some(PropertyPath::Predicate(pred.into()));
    s
}
fn assert_ok(d: &TripleIndex, shapes: &[CoreShape]) {
    let r = validate_core(d, shapes).expect("eval");
    assert!(r.conforms(), "expected conforms, got {:?}", r.results);
}
fn assert_fail(d: &TripleIndex, shapes: &[CoreShape], comp: &str) {
    let r = validate_core(d, shapes).expect("eval");
    let want = format!("{SH_NS}{comp}ConstraintComponent");
    assert!(
        !r.conforms()
            && r.results
                .iter()
                .any(|x| x.source_constraint_component == want),
        "expected {want}, got {:?}",
        r.results
    );
}
fn ok_p(d: &TripleIndex, pred: &str, c: CoreConstraint) {
    assert_ok(d, &[pshape("S", Some(iri("a")), pred, vec![c])]);
}
fn fail_p(d: &TripleIndex, pred: &str, c: CoreConstraint, comp: &str) {
    assert_fail(d, &[pshape("S", Some(iri("a")), pred, vec![c])], comp);
}

#[test]
fn s41_value_type_components() {
    use CoreConstraint as C;
    let (a, b, p) = (iri("a"), iri("b"), ex("p"));
    let d = idx(&[
        (iri("Sub"), RDFS_SUBCLASS_OF, iri("Sup")),
        (b.clone(), RDF_TYPE, iri("Sub")),
        (a.clone(), &p, b),
    ]);
    ok_p(&d, &p, C::Class(iri("Sup")));
    fail_p(&d, &p, C::Class(iri("Other")), "Class");

    let dt = idx(&[
        (a.clone(), &p, Term::integer(42)),
        (a.clone(), &ex("l"), lang("hi", "en")),
    ]);
    ok_p(&dt, &p, C::Datatype(XSD_INTEGER.into()));
    ok_p(&dt, &ex("l"), C::Datatype(RDF_LANG_STRING.into()));
    let bad_int = Term::Literal {
        value: "nan".into(),
        datatype: XSD_INTEGER.into(),
        lang: None,
    };
    fail_p(
        &idx(&[(a.clone(), &p, bad_int)]),
        &p,
        C::Datatype(XSD_INTEGER.into()),
        "Datatype",
    );

    let cases = [
        (CoreNodeKind::BlankNode, Term::blank(1), iri("x")),
        (CoreNodeKind::Iri, iri("x"), Term::string("x")),
        (CoreNodeKind::Literal, Term::string("x"), iri("x")),
        (
            CoreNodeKind::BlankNodeOrIri,
            Term::blank(1),
            Term::string("x"),
        ),
        (
            CoreNodeKind::BlankNodeOrLiteral,
            Term::string("x"),
            iri("x"),
        ),
        (CoreNodeKind::IriOrLiteral, iri("x"), Term::blank(1)),
    ];
    for (nk, good, bad) in cases {
        ok_p(&idx(&[(a.clone(), &p, good)]), &p, C::NodeKind(nk));
        fail_p(
            &idx(&[(a.clone(), &p, bad)]),
            &p,
            C::NodeKind(nk),
            "NodeKind",
        );
    }
}

#[test]
fn s42_cardinality_components() {
    use CoreConstraint as C;
    let (a, p) = (iri("a"), ex("p"));
    let d1 = idx(&[(a.clone(), &p, Term::integer(1))]);
    ok_p(&d1, &p, C::MinCount(1));
    ok_p(&d1, &p, C::MaxCount(1));
    fail_p(&idx(&[]), &p, C::MinCount(1), "MinCount");
    let d2 = idx(&[(a.clone(), &p, Term::integer(1)), (a, &p, Term::integer(2))]);
    fail_p(&d2, &p, C::MaxCount(1), "MaxCount");
}

#[test]
fn s43_value_range_components() {
    use CoreConstraint as C;
    let (a, p) = (iri("a"), ex("p"));
    let d = idx(&[(a.clone(), &p, Term::signed(5))]);
    ok_p(&d, &p, C::MinExclusive(Term::signed(4)));
    ok_p(&d, &p, C::MinInclusive(Term::signed(5)));
    ok_p(&d, &p, C::MaxExclusive(Term::signed(6)));
    ok_p(&d, &p, C::MaxInclusive(Term::signed(5)));
    fail_p(&d, &p, C::MinExclusive(Term::signed(5)), "MinExclusive");
    fail_p(&d, &p, C::MinInclusive(Term::signed(6)), "MinInclusive");
    fail_p(&d, &p, C::MaxExclusive(Term::signed(5)), "MaxExclusive");
    fail_p(&d, &p, C::MaxInclusive(Term::signed(4)), "MaxInclusive");
    let inc = idx(&[(a, &p, Term::string("5"))]);
    fail_p(&inc, &p, C::MinInclusive(Term::signed(1)), "MinInclusive");
}

#[test]
fn s44_string_components() {
    use CoreConstraint as C;
    let (a, p) = (iri("a"), ex("p"));
    let d = idx(&[(a.clone(), &p, Term::string("éé"))]);
    ok_p(&d, &p, C::MinLength(2));
    ok_p(&d, &p, C::MaxLength(2));
    fail_p(&d, &p, C::MinLength(3), "MinLength");
    fail_p(&d, &p, C::MaxLength(1), "MaxLength");
    fail_p(
        &idx(&[(a.clone(), &p, Term::blank(0))]),
        &p,
        C::MinLength(0),
        "MinLength",
    );

    let dp = idx(&[(a.clone(), &p, Term::string("Hello"))]);
    let pat_i = C::Pattern {
        pattern: "^hello$".into(),
        flags: Some("i".into()),
    };
    let pat_s = C::Pattern {
        pattern: "^hello$".into(),
        flags: None,
    };
    ok_p(&dp, &p, pat_i);
    fail_p(&dp, &p, pat_s, "Pattern");

    let dl = idx(&[
        (a.clone(), &p, lang("hi", "en-US")),
        (a.clone(), &p, lang("salut", "fr")),
    ]);
    ok_p(&dl, &p, C::LanguageIn(vec!["en".into(), "fr".into()]));
    ok_p(&dl, &p, C::UniqueLang(true));
    fail_p(
        &idx(&[(a.clone(), &p, Term::string("x"))]),
        &p,
        C::LanguageIn(vec!["en".into()]),
        "LanguageIn",
    );
    let dup = idx(&[(a.clone(), &p, lang("a", "en")), (a, &p, lang("b", "EN"))]);
    fail_p(&dup, &p, C::UniqueLang(true), "UniqueLang");
}

#[test]
fn s45_property_pair_components() {
    use CoreConstraint as C;
    let (a, p, q) = (iri("a"), ex("p"), ex("q"));
    let eq = idx(&[
        (a.clone(), &p, Term::signed(3)),
        (a.clone(), &q, Term::signed(3)),
    ]);
    ok_p(&eq, &p, C::Equals(q.clone()));
    ok_p(&eq, &p, C::LessThanOrEquals(q.clone()));
    fail_p(&eq, &p, C::Disjoint(q.clone()), "Disjoint");
    fail_p(&eq, &p, C::LessThan(q.clone()), "LessThan");

    let lt = idx(&[
        (a.clone(), &p, Term::signed(2)),
        (a.clone(), &q, Term::signed(5)),
    ]);
    ok_p(&lt, &p, C::Disjoint(q.clone()));
    ok_p(&lt, &p, C::LessThan(q.clone()));
    ok_p(&lt, &p, C::LessThanOrEquals(q.clone()));
    fail_p(&lt, &p, C::Equals(q.clone()), "Equals");
    let gt = idx(&[(a.clone(), &p, Term::signed(9)), (a, &q, Term::signed(5))]);
    fail_p(&gt, &p, C::LessThanOrEquals(q), "LessThanOrEquals");
}

#[test]
fn s46_logical_and_nested_depth_on_node_and_property() {
    use CoreConstraint as C;
    let (a, p) = (iri("a"), ex("p"));
    let s_int = nshape("IsInt", None, vec![C::Datatype(XSD_INTEGER.into())]);
    let s_pos = nshape("Pos", None, vec![C::MinExclusive(Term::signed(0))]);
    let s_big = nshape("Big", None, vec![C::MinInclusive(Term::signed(100))]);
    let s_not_big = nshape("NotBig", None, vec![C::Not(iri("Big"))]);
    let s_xone = nshape("Xone", None, vec![C::Xone(vec![iri("Pos"), iri("Big")])]);
    let s_or = nshape("Or", None, vec![C::Or(vec![iri("NotBig"), iri("Xone")])]);
    let base = vec![s_int, s_pos, s_big, s_not_big, s_xone, s_or];

    // Nested and(IsInt, or(not(Big), xone(Pos, Big))) on PropertyShape.
    let mut ps = base.clone();
    ps.push(pshape(
        "RootP",
        Some(a.clone()),
        &p,
        vec![C::And(vec![iri("IsInt"), iri("Or")])],
    ));
    assert_ok(&idx(&[(a.clone(), &p, Term::signed(5))]), &ps);
    assert_fail(&idx(&[(a.clone(), &p, Term::signed(200))]), &ps, "And");

    // Same nested logical on NodeShape (direct targetNode is the literal).
    let mut ns = base;
    ns.push(nshape(
        "RootN",
        Some(Term::signed(5)),
        vec![C::And(vec![iri("IsInt"), iri("Or")])],
    ));
    assert_ok(&idx(&[]), &ns);
    let mut ns_bad = ns;
    ns_bad.last_mut().expect("root").targets.target_nodes = vec![Term::signed(200)];
    assert_fail(&idx(&[]), &ns_bad, "And");

    // Direct falsifiers for Not, Or, Xone.
    let s_str = nshape("Str", None, vec![C::Datatype(XSD_INTEGER.into())]);
    assert_fail(
        &idx(&[]),
        &[
            s_str.clone(),
            nshape("N", Some(Term::signed(1)), vec![C::Not(iri("Str"))]),
        ],
        "Not",
    );
    assert_fail(
        &idx(&[]),
        &[
            s_str.clone(),
            nshape("O", Some(Term::string("x")), vec![C::Or(vec![iri("Str")])]),
        ],
        "Or",
    );
    assert_fail(
        &idx(&[]),
        &[
            s_str.clone(),
            nshape(
                "X",
                Some(Term::signed(1)),
                vec![C::Xone(vec![iri("Str"), iri("Str")])],
            ),
        ],
        "Xone",
    );
}

#[test]
fn s46_cyclic_shape_recursion_guard_returns_error() {
    let s1 = nshape("S1", Some(iri("a")), vec![CoreConstraint::Not(iri("S1"))]);
    let err = validate_core(&idx(&[]), &[s1]).expect_err("must reject cycle");
    assert_eq!(
        err,
        CoreEvalError::RecursionLimit {
            shape: Box::new(iri("S1")),
            focus: Box::new(iri("a")),
        }
    );
}

#[test]
fn s47_node_property_and_qualified_disjoint() {
    use CoreConstraint as C;
    let (a, b, p, q) = (iri("a"), iri("b"), ex("p"), ex("q"));
    let child = nshape("Child", None, vec![C::Class(iri("C"))]);
    let ps_q = pshape("PropQ", None, &q, vec![C::MinCount(1)]);
    let root = nshape(
        "R",
        Some(a.clone()),
        vec![C::Property(iri("PropQ")), C::Node(iri("Child"))],
    );
    let ok_d = idx(&[(a.clone(), RDF_TYPE, iri("C")), (a.clone(), &q, b.clone())]);
    assert_ok(&ok_d, &[child.clone(), ps_q.clone(), root.clone()]);
    assert_fail(
        &idx(&[(a.clone(), &q, b.clone())]),
        &[child.clone(), ps_q.clone(), root.clone()],
        "Node",
    );
    assert_fail(
        &idx(&[(a.clone(), RDF_TYPE, iri("C"))]),
        &[child, ps_q, root],
        "MinCount",
    );

    // sh:qualifiedValueShape with sh:qualifiedValueShapesDisjoint sibling shapes.
    let s_a = nshape("SA", None, vec![C::Class(iri("CA"))]);
    let s_b = nshape("SB", None, vec![C::Class(iri("CB"))]);
    let qvs = C::QualifiedValueShape {
        shape: iri("SA"),
        min_count: Some(1),
        max_count: Some(1),
        disjoint: true,
        siblings: vec![iri("SB")],
    };
    let qs = pshape("QS", Some(a.clone()), &p, vec![qvs]);
    let only_a = idx(&[(a.clone(), &p, b.clone()), (b.clone(), RDF_TYPE, iri("CA"))]);
    assert_ok(&only_a, &[s_a.clone(), s_b.clone(), qs.clone()]);
    let both_ab = idx(&[
        (a.clone(), &p, b.clone()),
        (b.clone(), RDF_TYPE, iri("CA")),
        (b.clone(), RDF_TYPE, iri("CB")),
    ]);
    assert_fail(
        &both_ab,
        &[s_a.clone(), s_b.clone(), qs.clone()],
        "QualifiedMinCount",
    );
    let two_a = idx(&[
        (a.clone(), &p, b.clone()),
        (b, RDF_TYPE, iri("CA")),
        (a, &p, iri("c")),
        (iri("c"), RDF_TYPE, iri("CA")),
    ]);
    assert_fail(&two_a, &[s_a, s_b, qs], "QualifiedMaxCount");
}

#[test]
fn s48_closed_has_value_in_and_shape_metadata() {
    use CoreConstraint as C;
    let (a, p, extra) = (iri("a"), ex("p"), ex("extra"));
    let prop_p = pshape(
        "PP",
        None,
        &p,
        vec![
            C::HasValue(Term::string("ok")),
            C::In(vec![Term::string("ok"), Term::string("v2")]),
        ],
    );
    let closed = nshape(
        "CL",
        Some(a.clone()),
        vec![
            C::Property(iri("PP")),
            C::Closed {
                ignored_properties: vec![RDF_TYPE.into()],
            },
        ],
    );
    let ok_d = idx(&[
        (a.clone(), RDF_TYPE, iri("T")),
        (a.clone(), &p, Term::string("ok")),
    ]);
    assert_ok(&ok_d, &[prop_p.clone(), closed.clone()]);
    let bad_extra = idx(&[
        (a.clone(), &p, Term::string("ok")),
        (a.clone(), &extra, Term::integer(1)),
    ]);
    assert_fail(&bad_extra, &[prop_p.clone(), closed.clone()], "Closed");
    assert_fail(
        &idx(&[(a.clone(), &p, Term::string("v2"))]),
        &[prop_p.clone(), closed.clone()],
        "HasValue",
    );
    assert_fail(
        &idx(&[(a.clone(), &p, Term::string("bad"))]),
        &[prop_p, closed],
        "In",
    );

    // Deactivated shape skipped; Warning severity + message propagated.
    let mut deact = pshape("D", Some(a.clone()), &p, vec![C::MinCount(9)]);
    deact.deactivated = true;
    assert_ok(&idx(&[]), &[deact]);
    let mut warn = pshape("W", Some(a), &p, vec![C::MinCount(1)]);
    warn.severity = Severity::Warning;
    warn.message = Some("missing p".into());
    let rep = validate_core(&idx(&[]), &[warn]).expect("eval");
    assert!(rep.conforms() && rep.results.len() == 1);
    assert_eq!(rep.results[0].severity, Severity::Warning);
    assert_eq!(rep.results[0].message.as_deref(), Some("missing p"));
}

#[test]
fn s45_equals_and_disjoint_use_exact_term_identity() {
    use CoreConstraint as C;
    const XSD_DEC: &str = "http://www.w3.org/2001/XMLSchema#decimal";
    const XSD_DBL: &str = "http://www.w3.org/2001/XMLSchema#double";
    let (a, p, q) = (iri("a"), ex("p"), ex("q"));
    let lit = |v: &str, dt: &str| Term::Literal {
        value: v.into(),
        datatype: dt.into(),
        lang: None,
    };
    let int_vs_dec = idx(&[
        (a.clone(), &p, lit("1", XSD_INTEGER)),
        (a.clone(), &q, lit("1.0", XSD_DEC)),
    ]);
    fail_p(&int_vs_dec, &p, C::Equals(q.clone()), "Equals");
    ok_p(&int_vs_dec, &p, C::Disjoint(q.clone()));

    let nan_vs_nan = idx(&[
        (a.clone(), &p, lit("NaN", XSD_DBL)),
        (a, &q, lit("NaN", XSD_DBL)),
    ]);
    ok_p(&nan_vs_nan, &p, C::Equals(q.clone()));
    fail_p(&nan_vs_nan, &p, C::Disjoint(q), "Disjoint");
}

#[test]
fn s48_has_value_sets_value_only_on_node_shape() {
    use CoreConstraint as C;
    let (a, p) = (iri("a"), ex("p"));
    let ns = nshape("NHV", Some(a.clone()), vec![C::HasValue(Term::string("x"))]);
    let nr = validate_core(&idx(&[]), &[ns]).expect("eval");
    assert_eq!(nr.results.len(), 1);
    assert_eq!(
        nr.results[0].source_constraint_component,
        format!("{SH_NS}HasValueConstraintComponent")
    );
    assert_eq!(nr.results[0].value, Some(a.clone()));

    let ps = pshape("PHV", Some(a), &p, vec![C::HasValue(Term::string("x"))]);
    let pr = validate_core(&idx(&[]), &[ps]).expect("eval");
    assert_eq!(pr.results.len(), 1);
    assert_eq!(pr.results[0].value, None);
}
