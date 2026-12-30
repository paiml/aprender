use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::*;
use crate::ontology::rdf::{
    BlankAllocator, Term, XSD_BOOLEAN, XSD_DOUBLE, XSD_INTEGER, XSD_STRING,
};
use crate::ontology::shapes::XSD_NS;

fn lit(v: &str, local: &str) -> Term {
    Term::Literal {
        value: v.to_string(),
        datatype: format!("{XSD_NS}{local}"),
        lang: None,
    }
}

#[test]
fn tribool_kleene_truth_tables_and_filter() {
    use TriBool::{Error as E, False as F, True as T};
    for (a, b, exp_and, exp_or) in [
        (T, T, T, T),
        (T, F, F, T),
        (T, E, E, T),
        (F, T, F, T),
        (F, F, F, F),
        (F, E, F, E),
        (E, T, E, T),
        (E, F, F, E),
        (E, E, E, E),
    ] {
        assert_eq!(a.and(b), exp_and);
        assert_eq!(a.or(b), exp_or);
    }
    assert_eq!((T.not(), F.not(), E.not()), (F, T, E));
    assert_eq!(
        (T.passes_filter(), F.passes_filter(), E.passes_filter()),
        (true, false, false)
    );
    assert_eq!(SparqlCmp::from(Ordering::Less), SparqlCmp::Less);
    assert_eq!(SparqlCmp::from(Ordering::Equal), SparqlCmp::Equal);
    assert_eq!(SparqlCmp::from(Ordering::Greater), SparqlCmp::Greater);
}

#[test]
fn effective_boolean_value_cases() {
    use TriBool::{Error as E, False as F, True as T};
    let cases = [
        (Term::boolean(true), T),
        (Term::boolean(false), F),
        (lit("1", "boolean"), T),
        (lit("0", "boolean"), F),
        (lit("yes", "boolean"), E),
        (Term::string("a"), T),
        (Term::string(" "), T),
        (Term::string(""), F),
        (Term::integer(0), F),
        (Term::signed(-5), T),
        (lit("bad", "integer"), E),
        (Term::double(0.0), F),
        (Term::double(1.5), T),
        (lit("NaN", "double"), F),
        (lit("INF", "float"), T),
        (Term::iri("urn:a"), E),
        (Term::blank(0), E),
        (lit("2024-01-01", "date"), E),
    ];
    for (term, expected) in cases {
        assert_eq!(effective_boolean_value(&term), expected, "{term}");
    }
}

#[test]
fn compare_terms_and_rdf_equal_matrix() {
    use Ordering::{Equal as Eq, Greater as Gt, Less as Lt};
    let dt1 = lit("2024-01-01T12:00:00Z", "dateTime");
    let dt2 = lit("2024-01-01T14:00:00+02:00", "dateTime");
    let big1 = lit("9007199254740993", "integer");
    let big2 = lit("9007199254740992", "integer");
    for (l, r, exp) in [
        (Term::integer(1), lit("1.0", "decimal"), Some(Eq)),
        (big1, big2, Some(Gt)),
        (lit("3", "int"), lit("4", "positiveInteger"), Some(Lt)),
        (lit("NaN", "double"), Term::double(1.0), None),
        (Term::boolean(false), Term::boolean(true), Some(Lt)),
        (Term::string("alpha"), Term::string("beta"), Some(Lt)),
        (
            lit("2024-01-01", "date"),
            lit("2024-01-02", "date"),
            Some(Lt),
        ),
        (dt1, dt2, Some(Eq)),
        (lit("bad-date", "date"), lit("2024-01-01", "date"), None),
        (Term::string("1"), Term::integer(1), None),
    ] {
        assert_eq!(compare_terms(&l, &r), exp, "{l} vs {r}");
    }
    assert!(!same_term(&Term::integer(1), &lit("1.0", "double")));
    let u1 = Term::Literal {
        value: "a".into(),
        datatype: "urn:c".into(),
        lang: None,
    };
    let u2 = Term::Literal {
        value: "b".into(),
        datatype: "urn:c".into(),
        lang: None,
    };
    let huge = lit("9999999999999999999999999999999999999999", "integer");
    for (l, r, exp) in [
        (Term::integer(1), lit("1.0", "double"), TriBool::True),
        (lit("NaN", "double"), lit("NaN", "double"), TriBool::False),
        (huge.clone(), huge, TriBool::True),
        (Term::string("1"), Term::integer(1), TriBool::False),
        (Term::iri("urn:a"), Term::iri("urn:a"), TriBool::True),
        (Term::blank(0), Term::blank(1), TriBool::False),
        (u1.clone(), u1.clone(), TriBool::True),
        (u1, u2, TriBool::Error),
    ] {
        assert_eq!(rdf_equal(&l, &r), exp);
    }
}

#[test]
fn builtins_type_tests_and_accessors() {
    let (iri, blank, s, n) = (
        Term::iri("urn:x"),
        Term::blank(0),
        Term::string("urn:y"),
        Term::integer(7),
    );
    assert_eq!(is_iri(&iri), Term::boolean(true));
    assert_eq!(is_iri(&s), Term::boolean(false));
    assert_eq!(is_blank(&blank), Term::boolean(true));
    assert_eq!(is_literal(&s), Term::boolean(true));
    assert_eq!(is_numeric(&n), Term::boolean(true));
    assert_eq!(is_numeric(&lit("bad", "integer")), Term::boolean(false));
    assert_eq!(str_fn(&iri), Some(Term::string("urn:x")));
    assert_eq!(str_fn(&n), Some(Term::string("7")));
    assert_eq!(str_fn(&blank), None);
    assert_eq!(datatype_fn(&s), Some(Term::iri(XSD_STRING)));
    assert_eq!(datatype_fn(&n), Some(Term::iri(XSD_INTEGER)));
    assert_eq!(
        datatype_fn(&Term::boolean(true)),
        Some(Term::iri(XSD_BOOLEAN))
    );
    assert_eq!(datatype_fn(&Term::double(1.0)), Some(Term::iri(XSD_DOUBLE)));
    assert_eq!(datatype_fn(&iri), None);
    assert_eq!(iri_fn(&iri), Some(iri));
    assert_eq!(iri_fn(&s), Some(Term::iri("urn:y")));
    assert_eq!(iri_fn(&n), None);
    let mut alloc = BlankAllocator::new();
    let mut scoped = BTreeMap::new();
    let b0 = bnode_fn(None, &mut alloc, &mut scoped);
    let b1 = bnode_fn(None, &mut alloc, &mut scoped);
    assert_eq!((b0, b1), (Some(Term::blank(0)), Some(Term::blank(1))));
    let ba1 = bnode_fn(Some(&Term::string("a")), &mut alloc, &mut scoped);
    let ba2 = bnode_fn(Some(&Term::string("a")), &mut alloc, &mut scoped);
    let bb = bnode_fn(Some(&Term::string("b")), &mut alloc, &mut scoped);
    assert_eq!(ba1, ba2);
    assert_ne!(ba1, bb);
    assert_eq!(bnode_fn(Some(&n), &mut alloc, &mut scoped), None);
}

#[test]
fn builtins_strings_numeric_hash_and_control() {
    let (s, ts, ti) = (Term::string("FooBar"), Term::string, Term::integer);
    assert_eq!(strlen(&s), Some(ti(6)));
    assert_eq!(ucase(&s), Some(ts("FOOBAR")));
    assert_eq!(lcase(&s), Some(ts("foobar")));
    assert_eq!(strstarts(&s, &ts("Foo")), Some(Term::boolean(true)));
    assert_eq!(strends(&s, &ts("Bar")), Some(Term::boolean(true)));
    assert_eq!(contains(&s, &ts("oB")), Some(Term::boolean(true)));
    assert_eq!(strbefore(&s, &ts("B")), Some(ts("Foo")));
    assert_eq!(strafter(&s, &ts("B")), Some(ts("ar")));
    assert_eq!(substr(&s, &ti(4), None), Some(ts("Bar")));
    assert_eq!(substr(&s, &ti(2), Some(&ti(3))), Some(ts("ooB")));
    assert_eq!(concat(&[&ts("a"), &ts("b")]), Some(ts("ab")));
    assert_eq!(replace(&s, &ts("o+"), &ts("x"), None), Some(ts("FxBar")));
    assert_eq!(replace(&s, &ts("a*"), &ts("x"), None), None);
    assert_eq!(replace(&s, &ts(""), &ts("x"), None), None);
    assert_eq!(
        regex_match(&s, &ts("foobar"), Some(&ts("i"))),
        Some(Term::boolean(true))
    );
    assert_eq!(
        regex_match(&ts("abc"), &ts("a b c"), Some(&ts("x"))),
        Some(Term::boolean(true))
    );
    assert_eq!(regex_match(&s, &ts("[unclosed"), None), None);
    assert_eq!(regex_match(&s, &ts("foobar"), Some(&ts("q"))), None);
    assert_eq!(substr(&ts("héllo"), &ti(2), Some(&ti(2))), Some(ts("él")));
    assert_eq!(substr(&s, &Term::signed(0), Some(&ti(3))), Some(ts("Fo")));
    assert_eq!(substr(&s, &lit("NaN", "double"), None), Some(ts("")));
    assert_eq!(substr(&s, &lit("-INF", "double"), None), Some(ts("FooBar")));
    assert_eq!(
        substr(&s, &ti(4), Some(&lit("INF", "double"))),
        Some(ts("Bar"))
    );
    assert_eq!(substr(&s, &ti(99), None), Some(ts("")));
    assert_eq!(abs_fn(&Term::signed(-9)), Some(ti(9)));
    assert_eq!(round_fn(&Term::double(2.5)), Some(Term::double(3.0)));
    assert_eq!(round_fn(&Term::double(-2.5)), Some(Term::double(-2.0)));
    assert_eq!(round_fn(&Term::double(-0.5)), Some(Term::double(0.0)));
    assert_eq!(
        round_fn(&Term::double(0.5_f64.next_down())),
        Some(Term::double(0.0))
    );
    assert_eq!(
        round_fn(&Term::double(4_503_599_627_370_497.0)),
        Some(Term::double(4_503_599_627_370_497.0))
    );
    assert_eq!(ceil_fn(&Term::double(2.1)), Some(Term::double(3.0)));
    assert_eq!(floor_fn(&Term::double(2.9)), Some(Term::double(2.0)));
    assert_eq!(abs_fn(&s), None);
    let h = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(sha256_hex(&ts("abc")), Some(ts(h)));
    assert_eq!(bound(Some(&s)), Term::boolean(true));
    assert_eq!(bound(None), Term::boolean(false));
    assert_eq!(coalesce(&[None, Some(ti(2)), Some(ti(3))]), Some(ti(2)));
    assert_eq!(coalesce(&[None]), None);
    assert_eq!(if_fn(TriBool::True, Some(ti(1)), Some(ti(2))), Some(ti(1)));
    assert_eq!(if_fn(TriBool::False, Some(ti(1)), Some(ti(2))), Some(ti(2)));
    assert_eq!(if_fn(TriBool::Error, Some(ti(1)), Some(ti(2))), None);
}
