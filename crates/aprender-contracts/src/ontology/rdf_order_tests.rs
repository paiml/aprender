use proptest::prelude::*;

use super::*;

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
    let lit = |v: &str, dt: &str| Term::typed(v, dt);
    let ordered = [
        Term::blank(0),
        Term::blank(2),
        Term::blank(10),
        Term::blank(u32::MAX),
        Term::iri(""),
        Term::iri("urn:a"),
        Term::iri("urn:z"),
        lit("", XSD_BOOLEAN),
        Term::lang_string("1", "de"),
        Term::lang_string("1", "en"),
        Term::lang_string("1", "en-US"),
        lit("1", XSD_BOOLEAN),
        lit("1", XSD_INTEGER),
        lit("1", XSD_STRING),
        lit("2", XSD_BOOLEAN),
    ];
    assert_pairwise_strict(&ordered, Term::cmp_canonical);
    assert_pairwise_strict(&ordered, Ord::cmp);
    let en = Term::lang_string("hello", "en-US");
    assert_eq!(en.lang(), Some("en-US"));
    assert_eq!(en.as_literal(), Some(("hello", RDF_LANG_STRING)));
    assert_eq!(en.to_string(), "\"hello\"@en-US");
    assert_eq!(Term::string("hello").lang(), None);
    assert_eq!(Term::iri("urn:a").lang(), None);
    assert_eq!(Term::blank(0).lang(), None);
}

#[test]
fn triple_cmp_canonical_spo_precedence_and_determinism() {
    let t = |subject: Term, predicate: &str, object: Term| Triple {
        subject,
        predicate: predicate.into(),
        object,
    };
    let ordered = [
        t(Term::blank(0), "urn:p0", Term::iri("urn:a")),
        t(Term::iri("urn:a"), "urn:p1", Term::blank(0)),
        t(Term::iri("urn:a"), "urn:p1", Term::iri("urn:o")),
        t(Term::iri("urn:a"), "urn:p1", Term::integer(1)),
        t(Term::iri("urn:a"), "urn:p1", Term::string("1")),
        t(Term::iri("urn:a"), "urn:p2", Term::iri("urn:a")),
        t(Term::iri("urn:b"), "urn:p0", Term::iri("urn:a")),
    ];
    assert_pairwise_strict(&ordered, Triple::cmp_canonical);
    assert_pairwise_strict(&ordered, Ord::cmp);
    let mut rev: Vec<Triple> = ordered.iter().rev().cloned().collect();
    rev.sort_by(Triple::cmp_canonical);
    let mut rot = ordered.to_vec();
    rot.rotate_left(3);
    rot.sort_by(Triple::cmp_canonical);
    assert_eq!(rev, ordered);
    assert_eq!(rot, ordered);
}

fn arb_term() -> impl Strategy<Value = Term> {
    let typed_dt = prop_oneof![
        Just(XSD_STRING.to_string()),
        Just(XSD_INTEGER.to_string()),
        Just(XSD_BOOLEAN.to_string()),
        Just(XSD_DOUBLE.to_string()),
    ];
    prop_oneof![
        "[a-z0-9:_/.-]{0,12}".prop_map(Term::Iri),
        any::<u32>().prop_map(Term::Blank),
        ("[a-z0-9 ]{0,8}", typed_dt).prop_map(|(value, datatype)| Term::typed(value, datatype)),
        ("[a-z0-9 ]{0,8}", "[a-z]{2,4}").prop_map(|(value, tag)| Term::lang_string(value, tag)),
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
