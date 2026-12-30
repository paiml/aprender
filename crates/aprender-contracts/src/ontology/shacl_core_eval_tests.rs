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
        datatype: format!("{RDF_LANG_PREFIX}{tag}"),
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
