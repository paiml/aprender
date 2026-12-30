use super::*;
use crate::ontology::rdf::BlankAllocator;

fn iri(name: &str) -> Term {
    Term::iri(format!("urn:ex:{name}"))
}

fn linear_match<'a>(
    triples: &'a [Triple],
    s: Option<&Term>,
    p: Option<&Term>,
    o: Option<&Term>,
) -> Vec<&'a Triple> {
    let p_iri = match p.map(Term::as_iri) {
        Some(None) => return Vec::new(),
        Some(Some(i)) => Some(i),
        None => None,
    };
    triples
        .iter()
        .filter(|t| {
            s.is_none_or(|sv| &t.subject == sv)
                && p_iri.is_none_or(|pv| t.predicate.as_str() == pv)
                && o.is_none_or(|ov| &t.object == ov)
        })
        .collect()
}

fn sample_graph() -> Graph {
    let mut g = Graph::new();
    let b0 = Term::blank(0);
    g.insert("urn:ex:s1", "urn:ex:p1", iri("o1"));
    g.insert("urn:ex:s1", "urn:ex:p1", iri("o2"));
    g.insert("urn:ex:s1", "urn:ex:p2", iri("o1"));
    g.insert("urn:ex:s2", "urn:ex:p1", iri("o1"));
    g.insert("urn:ex:s2", "urn:ex:p2", Term::string("lit"));
    g.insert_term(b0.clone(), "urn:ex:p1", iri("o2"));
    g.insert_term(b0, "urn:ex:p2", iri("o1"));
    g
}

#[test]
fn empty_index_and_non_iri_predicate() {
    let idx = TripleIndex::from_graph(&Graph::new());
    assert!(idx.is_empty());
    assert_eq!(idx.len(), 0);
    assert!(idx.triples().is_empty());
    assert!(idx.match_pattern(None, None, None).is_empty());

    let idx2 = TripleIndex::from_graph(&sample_graph());
    assert!(!idx2.is_empty());
    assert_eq!(idx2.len(), 7);
    assert!(idx2
        .match_pattern(None, Some(&Term::blank(0)), None)
        .is_empty());
    assert!(idx2
        .match_pattern(None, Some(&Term::string("urn:ex:p1")), None)
        .is_empty());
}

#[test]
fn all_eight_pattern_combinations_match_linear_scan() {
    let idx = TripleIndex::from_graph(&sample_graph());
    let ss = [
        None,
        Some(Term::blank(0)),
        Some(iri("s1")),
        Some(iri("s2")),
        Some(iri("missing")),
    ];
    let ps = [None, Some(iri("p1")), Some(iri("p2")), Some(iri("missing"))];
    let os = [
        None,
        Some(iri("o1")),
        Some(iri("o2")),
        Some(Term::string("lit")),
        Some(iri("missing")),
    ];
    for s in &ss {
        for p in &ps {
            for o in &os {
                let got = idx.match_pattern(s.as_ref(), p.as_ref(), o.as_ref());
                let want = linear_match(idx.triples(), s.as_ref(), p.as_ref(), o.as_ref());
                assert_eq!(got, want, "mismatch for ({s:?}, {p:?}, {o:?})");
            }
        }
    }
    assert_eq!(
        idx.objects_of(&iri("s1"), &iri("p1")),
        vec![&iri("o1"), &iri("o2")]
    );
    assert_eq!(
        idx.subjects_of(&iri("p1"), &iri("o2")),
        vec![&Term::blank(0), &iri("s1")]
    );
}

#[test]
fn subclass_closure_chain_diamond_and_cycle() {
    let mut g = Graph::new();
    // Chain: C -> B -> A
    g.insert("urn:ex:C", RDFS_SUBCLASS_OF, iri("B"));
    g.insert("urn:ex:B", RDFS_SUBCLASS_OF, iri("A"));
    // Diamond: D -> L, D -> R, L -> Top, R -> Top
    g.insert("urn:ex:D", RDFS_SUBCLASS_OF, iri("L"));
    g.insert("urn:ex:D", RDFS_SUBCLASS_OF, iri("R"));
    g.insert("urn:ex:L", RDFS_SUBCLASS_OF, iri("Top"));
    g.insert("urn:ex:R", RDFS_SUBCLASS_OF, iri("Top"));
    // Cycle: X -> Y -> X
    g.insert("urn:ex:X", RDFS_SUBCLASS_OF, iri("Y"));
    g.insert("urn:ex:Y", RDFS_SUBCLASS_OF, iri("X"));

    let idx = TripleIndex::from_graph(&g);

    assert_eq!(
        idx.superclasses_of(&iri("C")),
        BTreeSet::from([iri("A"), iri("B"), iri("C")])
    );
    assert_eq!(
        idx.subclasses_of(&iri("A")),
        BTreeSet::from([iri("A"), iri("B"), iri("C")])
    );
    assert_eq!(
        idx.superclasses_of(&iri("D")),
        BTreeSet::from([iri("D"), iri("L"), iri("R"), iri("Top")])
    );
    assert_eq!(
        idx.subclasses_of(&iri("Top")),
        BTreeSet::from([iri("D"), iri("L"), iri("R"), iri("Top")])
    );
    assert_eq!(
        idx.superclasses_of(&iri("X")),
        BTreeSet::from([iri("X"), iri("Y")])
    );
    assert_eq!(
        idx.subclasses_of(&iri("Y")),
        BTreeSet::from([iri("X"), iri("Y")])
    );
    assert_eq!(
        idx.superclasses_of(&iri("Isolated")),
        BTreeSet::from([iri("Isolated")])
    );
}

#[test]
fn rdf_list_valid_and_error_cases() {
    let mut alloc = BlankAllocator::new();
    let (c0, c1, c2) = (alloc.fresh(), alloc.fresh(), alloc.fresh());
    let (cyc0, cyc1) = (alloc.fresh(), alloc.fresh());
    let (no_first, multi_first, no_rest, multi_rest) =
        (alloc.fresh(), alloc.fresh(), alloc.fresh(), alloc.fresh());
    let nil = Term::iri(RDF_NIL);

    let mut g = Graph::new();
    // 3-element list: c0 -> c1 -> c2 -> rdf:nil
    g.insert_term(c0.clone(), RDF_FIRST, iri("e1"));
    g.insert_term(c0.clone(), RDF_REST, c1.clone());
    g.insert_term(c1.clone(), RDF_FIRST, Term::integer(2));
    g.insert_term(c1, RDF_REST, c2.clone());
    g.insert_term(c2.clone(), RDF_FIRST, Term::string("three"));
    g.insert_term(c2, RDF_REST, nil.clone());

    // Cyclic list: cyc0 -> cyc1 -> cyc0
    g.insert_term(cyc0.clone(), RDF_FIRST, iri("a"));
    g.insert_term(cyc0.clone(), RDF_REST, cyc1.clone());
    g.insert_term(cyc1.clone(), RDF_FIRST, iri("b"));
    g.insert_term(cyc1, RDF_REST, cyc0.clone());

    // Malformed cells
    g.insert_term(no_first.clone(), RDF_REST, nil.clone());
    g.insert_term(multi_first.clone(), RDF_FIRST, iri("a"));
    g.insert_term(multi_first.clone(), RDF_FIRST, iri("b"));
    g.insert_term(multi_first.clone(), RDF_REST, nil.clone());
    g.insert_term(no_rest.clone(), RDF_FIRST, iri("a"));
    g.insert_term(multi_rest.clone(), RDF_FIRST, iri("a"));
    g.insert_term(multi_rest.clone(), RDF_REST, nil.clone());
    g.insert_term(multi_rest.clone(), RDF_REST, c0.clone());

    let idx = TripleIndex::from_graph(&g);
    assert_eq!(idx.rdf_list(&nil), Ok(Vec::new()));
    assert_eq!(
        idx.rdf_list(&c0),
        Ok(vec![iri("e1"), Term::integer(2), Term::string("three")])
    );
    assert_eq!(idx.rdf_list(&cyc0), Err(RdfListError::Cycle));
    assert_eq!(idx.rdf_list(&no_first), Err(RdfListError::MissingFirst));
    assert_eq!(idx.rdf_list(&multi_first), Err(RdfListError::MultipleFirst));
    assert_eq!(idx.rdf_list(&no_rest), Err(RdfListError::MissingRest));
    assert_eq!(idx.rdf_list(&multi_rest), Err(RdfListError::MultipleRest));
    assert!(!RdfListError::Cycle.to_string().is_empty());
}
