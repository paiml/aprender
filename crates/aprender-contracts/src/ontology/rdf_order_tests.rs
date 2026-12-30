use proptest::prelude::*;

use super::*;

const LANG_DT: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";

fn assert_pairwise_strict<T: fmt::Debug>(ordered: &[T], cmp: fn(&T, &T) -> Ordering) {
    for (i, a) in ordered.iter().enumerate() {
        for (j, b) in ordered.iter().enumerate() {
            assert_eq!(cmp(a, b), i.cmp(&j), "{a:?} vs {b:?}");
        }
    }
}

fn assert_total_order<T: Eq + fmt::Debug>(
    a: &T,
    b: &T,
    c: &T,
    cmp: fn(&T, &T) -> Ordering,
) -> Result<(), TestCaseError> {
    prop_assert_eq!(cmp(a, a), Ordering::Equal);
    let ab = cmp(a, b);
    prop_assert_eq!(ab, cmp(a, b));
    prop_assert_eq!(ab, cmp(b, a).reverse());
    prop_assert_eq!(ab == Ordering::Equal, a == b);
    let (bc, ac) = (cmp(b, c), cmp(a, c));
    if ab != Ordering::Greater && bc != Ordering::Greater {
        prop_assert_ne!(ac, Ordering::Greater);
        if ab == Ordering::Less || bc == Ordering::Less {
            prop_assert_eq!(ac, Ordering::Less);
        }
    }
    Ok(())
}

#[test]
fn term_cmp_canonical_variant_and_tiebreak_order() {
    let lit = |v: &str, dt: &str| Term::Literal {
        value: v.into(),
        datatype: dt.into(),
    };
    let ordered = [
        Term::iri(""),
        Term::iri("urn:a"),
        Term::iri("urn:z"),
        Term::blank(0),
        Term::blank(2),
        Term::blank(10),
        Term::blank(u32::MAX),
        lit("", XSD_BOOLEAN),
        lit("1", &format!("{LANG_DT}@de")),
        lit("1", &format!("{LANG_DT}@en")),
        lit("1", XSD_BOOLEAN),
        lit("1", XSD_INTEGER),
        lit("1", XSD_STRING),
        lit("2", XSD_BOOLEAN),
    ];
    assert_pairwise_strict(&ordered, Term::cmp_canonical);
}

#[test]
fn triple_cmp_canonical_spo_precedence_and_determinism() {
    let t = |subject: Term, predicate: &str, object: Term| Triple {
        subject,
        predicate: predicate.into(),
        object,
    };
    let ordered = [
        t(Term::iri("urn:a"), "urn:p1", Term::iri("urn:o")),
        t(Term::iri("urn:a"), "urn:p1", Term::blank(0)),
        t(Term::iri("urn:a"), "urn:p1", Term::integer(1)),
        t(Term::iri("urn:a"), "urn:p1", Term::string("1")),
        t(Term::iri("urn:a"), "urn:p2", Term::iri("urn:a")),
        t(Term::iri("urn:b"), "urn:p0", Term::iri("urn:a")),
        t(Term::blank(0), "urn:p0", Term::iri("urn:a")),
    ];
    assert_pairwise_strict(&ordered, Triple::cmp_canonical);
    let mut rev: Vec<Triple> = ordered.iter().rev().cloned().collect();
    rev.sort_by(Triple::cmp_canonical);
    let mut rot = ordered.to_vec();
    rot.rotate_left(3);
    rot.sort_by(Triple::cmp_canonical);
    assert_eq!(rev, ordered);
    assert_eq!(rot, ordered);
}

fn arb_term() -> impl Strategy<Value = Term> {
    let dt = prop_oneof![
        Just(XSD_STRING.to_string()),
        Just(XSD_INTEGER.to_string()),
        Just(XSD_BOOLEAN.to_string()),
        Just(XSD_DOUBLE.to_string()),
        "[a-z]{2,4}".prop_map(|tag| format!("{LANG_DT}@{tag}")),
    ];
    prop_oneof![
        "[a-z0-9:_/.-]{0,12}".prop_map(Term::Iri),
        any::<u32>().prop_map(Term::Blank),
        ("[a-z0-9 ]{0,8}", dt).prop_map(|(value, datatype)| Term::Literal { value, datatype }),
    ]
}

fn arb_triple() -> impl Strategy<Value = Triple> {
    (arb_term(), "[a-z0-9:_/.-]{0,10}", arb_term()).prop_map(|(s, p, o)| Triple {
        subject: s,
        predicate: p,
        object: o,
    })
}

proptest! {
    #[test]
    fn prop_term_cmp_canonical_total_order(a in arb_term(), b in arb_term(), c in arb_term()) {
        assert_total_order(&a, &b, &c, Term::cmp_canonical)?;
    }

    #[test]
    fn prop_triple_cmp_canonical_total_order(a in arb_triple(), b in arb_triple(), c in arb_triple()) {
        assert_total_order(&a, &b, &c, Triple::cmp_canonical)?;
    }

    #[test]
    fn prop_sort_canonical_deterministic(terms in prop::collection::vec(arb_term(), 0..24)) {
        let mut fwd = terms.clone();
        let mut rev: Vec<Term> = terms.into_iter().rev().collect();
        fwd.sort_by(Term::cmp_canonical);
        rev.sort_by(Term::cmp_canonical);
        prop_assert_eq!(&fwd, &rev);
        for pair in fwd.windows(2) {
            prop_assert_ne!(pair[0].cmp_canonical(&pair[1]), Ordering::Greater);
        }
    }
}
