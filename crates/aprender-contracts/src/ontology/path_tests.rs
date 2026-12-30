use super::*;
use crate::ontology::index::{RDF_NIL, RDF_REST};
use crate::ontology::rdf::{BlankAllocator, Graph};
use PropertyPath as P;

fn iri(name: &str) -> Term {
    Term::iri(format!("urn:ex:{name}"))
}
fn pred(name: &str) -> P {
    P::Predicate(format!("urn:ex:{name}"))
}
fn add_list(g: &mut Graph, alloc: &mut BlankAllocator, items: &[Term]) -> Term {
    let mut head = Term::iri(RDF_NIL);
    for item in items.iter().rev() {
        let cell = alloc.fresh();
        g.insert_term(cell.clone(), RDF_FIRST, item.clone());
        g.insert_term(cell.clone(), RDF_REST, head);
        head = cell;
    }
    head
}

#[test]
fn eval_all_seven_forms_and_arbitrary_nesting() {
    let mut g = Graph::new();
    g.insert("urn:ex:a", "urn:ex:p", iri("b"));
    g.insert("urn:ex:b", "urn:ex:q", iri("c"));
    g.insert("urn:ex:a", "urn:ex:r", iri("d"));
    g.insert("urn:ex:c", "urn:ex:p", iri("e"));
    let idx = TripleIndex::from_graph(&g);
    let ev = |f: &str, p: &P| eval_path(&idx, &iri(f), p, 32);

    assert_eq!(ev("a", &pred("p")), Ok(vec![iri("b")]));
    let seq = P::Sequence(vec![pred("p"), pred("q")]);
    assert_eq!(ev("a", &seq), Ok(vec![iri("c")]));
    let alt = P::Alternative(vec![pred("p"), pred("r")]);
    assert_eq!(ev("a", &alt), Ok(vec![iri("b"), iri("d")]));
    assert_eq!(
        ev("b", &P::Inverse(Box::new(pred("p")))),
        Ok(vec![iri("a")])
    );

    // W3C SHACL §2.3.1.4: Inverse(Sequence([p, q])) evaluates q^-1 then p^-1.
    let inv_seq = P::Inverse(Box::new(seq.clone()));
    assert_eq!(ev("c", &inv_seq), Ok(vec![iri("a")]));
    assert_eq!(eval_inverse(&idx, &iri("c"), &seq, 32), Ok(vec![iri("a")]));

    // Nested closures: ZeroOrMore(Alternative([p, q])) and OneOrMore(Inverse(p)).
    let zom_alt = P::ZeroOrMore(Box::new(P::Alternative(vec![pred("p"), pred("q")])));
    assert_eq!(
        ev("a", &zom_alt),
        Ok(vec![iri("a"), iri("b"), iri("c"), iri("e")])
    );
    let oom_inv = P::OneOrMore(Box::new(P::Inverse(Box::new(pred("p")))));
    assert_eq!(ev("e", &oom_inv), Ok(vec![iri("c")]));

    let zoo = P::ZeroOrOne(Box::new(pred("p")));
    assert_eq!(ev("a", &zoo), Ok(vec![iri("a"), iri("b")]));
    assert_eq!(ev("e", &zoo), Ok(vec![iri("e")]));
}

#[test]
fn eval_cycle_self_loop_and_disconnected_nodes() {
    let mut g = Graph::new();
    g.insert("urn:ex:a", "urn:ex:n", iri("b"));
    g.insert("urn:ex:b", "urn:ex:n", iri("c"));
    g.insert("urn:ex:c", "urn:ex:n", iri("a"));
    g.insert("urn:ex:s", "urn:ex:n", iri("s"));
    let idx = TripleIndex::from_graph(&g);
    let zom = P::ZeroOrMore(Box::new(pred("n")));
    let oom = P::OneOrMore(Box::new(pred("n")));
    let abc = vec![iri("a"), iri("b"), iri("c")];

    assert_eq!(eval_path(&idx, &iri("a"), &zom, 32), Ok(abc.clone()));
    assert_eq!(eval_path(&idx, &iri("a"), &oom, 32), Ok(abc));
    assert_eq!(eval_path(&idx, &iri("s"), &zom, 32), Ok(vec![iri("s")]));
    assert_eq!(eval_path(&idx, &iri("s"), &oom, 32), Ok(vec![iri("s")]));
    assert_eq!(eval_path(&idx, &iri("iso"), &zom, 32), Ok(vec![iri("iso")]));
    assert_eq!(eval_path(&idx, &iri("iso"), &oom, 32), Ok(vec![]));
}

#[test]
fn eval_budget_exhaustion_on_chain() {
    let mut g = Graph::new();
    g.insert("urn:ex:a", "urn:ex:n", iri("b"));
    g.insert("urn:ex:b", "urn:ex:n", iri("c"));
    let idx = TripleIndex::from_graph(&g);
    let zom = P::ZeroOrMore(Box::new(pred("n")));
    let oom = P::OneOrMore(Box::new(pred("n")));

    let ev = |p: &P, m| eval_path(&idx, &iri("a"), p, m);
    assert_eq!(ev(&zom, 0), Err(PathError::BudgetExhausted));
    assert_eq!(ev(&zom, 1), Err(PathError::BudgetExhausted));
    assert_eq!(ev(&oom, 1), Err(PathError::BudgetExhausted));
    assert_eq!(ev(&zom, 3), Ok(vec![iri("a"), iri("b"), iri("c")]));
}

#[test]
fn parse_all_seven_forms_from_triple_index() {
    let mut alloc = BlankAllocator::new();
    let mut g = Graph::new();
    let seq = add_list(&mut g, &mut alloc, &[iri("p"), iri("q")]);
    let alt_list = add_list(&mut g, &mut alloc, &[iri("p"), iri("r")]);
    let (alt, inv, zom, oom, zoo) = (
        alloc.fresh(),
        alloc.fresh(),
        alloc.fresh(),
        alloc.fresh(),
        alloc.fresh(),
    );
    g.insert_term(alt.clone(), SH_ALTERNATIVE_PATH, alt_list);
    g.insert_term(inv.clone(), SH_INVERSE_PATH, seq.clone());
    g.insert_term(zom.clone(), SH_ZERO_OR_MORE_PATH, iri("p"));
    g.insert_term(oom.clone(), SH_ONE_OR_MORE_PATH, iri("p"));
    g.insert_term(zoo.clone(), SH_ZERO_OR_ONE_PATH, iri("p"));
    let idx = TripleIndex::from_graph(&g);
    let pp = |n: &Term| parse_property_path(&idx, n);

    let want_seq = P::Sequence(vec![pred("p"), pred("q")]);
    assert_eq!(pp(&iri("p")), Ok(pred("p")));
    assert_eq!(pp(&seq), Ok(want_seq.clone()));
    assert_eq!(pp(&alt), Ok(P::Alternative(vec![pred("p"), pred("r")])));
    assert_eq!(pp(&inv), Ok(P::Inverse(Box::new(want_seq))));
    assert_eq!(pp(&zom), Ok(P::ZeroOrMore(Box::new(pred("p")))));
    assert_eq!(pp(&oom), Ok(P::OneOrMore(Box::new(pred("p")))));
    assert_eq!(pp(&zoo), Ok(P::ZeroOrOne(Box::new(pred("p")))));
}

#[test]
fn parse_refuses_cycles_short_lists_and_malformed_nodes() {
    let mut alloc = BlankAllocator::new();
    let mut g = Graph::new();
    let (cyc_a, cyc_b) = (alloc.fresh(), alloc.fresh());
    g.insert_term(cyc_a.clone(), SH_INVERSE_PATH, cyc_b.clone());
    g.insert_term(cyc_b, SH_ZERO_OR_MORE_PATH, cyc_a.clone());

    let short_seq = add_list(&mut g, &mut alloc, &[iri("p")]);
    let short_alt_list = add_list(&mut g, &mut alloc, &[iri("p")]);
    let short_alt = alloc.fresh();
    g.insert_term(short_alt.clone(), SH_ALTERNATIVE_PATH, short_alt_list);

    let ambig = alloc.fresh();
    g.insert_term(ambig.clone(), SH_INVERSE_PATH, iri("p"));
    g.insert_term(ambig.clone(), SH_ZERO_OR_ONE_PATH, iri("q"));

    let (empty, list_cyc) = (alloc.fresh(), alloc.fresh());
    g.insert_term(list_cyc.clone(), RDF_FIRST, iri("p"));
    g.insert_term(list_cyc.clone(), RDF_REST, list_cyc.clone());
    let idx = TripleIndex::from_graph(&g);
    let pp = |n: &Term| parse_property_path(&idx, n);

    assert_eq!(pp(&cyc_a), Err(PathError::CyclicPathDefinition));
    assert!(matches!(pp(&short_seq), Err(PathError::MalformedPath(_))));
    assert!(matches!(pp(&short_alt), Err(PathError::MalformedPath(_))));
    assert!(matches!(pp(&ambig), Err(PathError::MalformedPath(_))));
    assert!(matches!(pp(&empty), Err(PathError::MalformedPath(_))));
    assert!(matches!(
        pp(&Term::string("x")),
        Err(PathError::MalformedPath(_))
    ));
    assert_eq!(pp(&list_cyc), Err(PathError::List(RdfListError::Cycle)));
}

#[test]
fn to_sparql_serializes_all_seven_forms() {
    let (p, q) = (P::Predicate("p".into()), P::Predicate("q".into()));
    assert_eq!(p.to_sparql(), "<p>");
    assert_eq!(
        P::Sequence(vec![p.clone(), q.clone()]).to_sparql(),
        "(<p>/<q>)"
    );
    assert_eq!(
        P::Alternative(vec![p.clone(), q.clone()]).to_sparql(),
        "(<p>|<q>)"
    );
    assert_eq!(P::Inverse(Box::new(p.clone())).to_sparql(), "^(<p>)");
    assert_eq!(P::ZeroOrMore(Box::new(p.clone())).to_sparql(), "(<p>)*");
    assert_eq!(P::OneOrMore(Box::new(p.clone())).to_sparql(), "(<p>)+");
    assert_eq!(P::ZeroOrOne(Box::new(p.clone())).to_sparql(), "(<p>)?");
    assert_eq!(
        P::Inverse(Box::new(P::Sequence(vec![p, q]))).to_sparql(),
        "^((<p>/<q>))"
    );
}
