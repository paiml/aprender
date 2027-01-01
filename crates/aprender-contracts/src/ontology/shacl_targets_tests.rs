use super::*;
use crate::ontology::rdf::Graph;

fn ex(local: &str) -> Term {
    Term::iri(format!("urn:ex:{local}"))
}

#[test]
fn target_node_includes_absent_node_and_target_class_follows_subclass_chain() {
    let mut shapes = Graph::new();
    let shape = ex("S1");
    shapes.insert("urn:ex:S1", SH_TARGET_NODE, ex("ghost"));
    shapes.insert("urn:ex:S1", SH_TARGET_NODE, ex("a"));
    shapes.insert("urn:ex:S1", SH_TARGET_CLASS, ex("Base"));

    let s_idx = TripleIndex::from_graph(&shapes);
    let spec = extract_target_spec(&s_idx, &shape);
    assert!(!spec.is_implicit_class);
    assert!(!spec.is_empty());
    assert_eq!(spec.target_nodes, vec![ex("a"), ex("ghost")]);
    assert_eq!(spec.target_classes, vec![ex("Base")]);

    let mut data = Graph::new();
    data.insert("urn:ex:Sub", RDFS_SUBCLASS_OF, ex("Mid"));
    data.insert("urn:ex:Mid", RDFS_SUBCLASS_OF, ex("Base"));
    data.insert("urn:ex:a", RDF_TYPE, ex("Base"));
    data.insert("urn:ex:b", RDF_TYPE, ex("Sub"));
    let d_idx = TripleIndex::from_graph(&data);

    // `ghost` is absent from data_index yet still selected (§2.1.3.1); `a` is deduplicated.
    assert_eq!(
        resolve_targets(&d_idx, &spec),
        vec![ex("a"), ex("b"), ex("ghost")]
    );
}

#[test]
fn implicit_class_targets_rdfs_and_owl_class() {
    let sh_node_shape = Term::iri(format!("{SHACL_NS}NodeShape"));
    let mut shapes = Graph::new();
    // W3C SHACL 1.0 §2.1.3.3: implicit class target requires both sh:NodeShape/sh:PropertyShape
    // AND rdf:type rdfs:Class (or a declared rdfs:subClassOf rdfs:Class).
    shapes.insert("urn:ex:Person", RDF_TYPE, sh_node_shape.clone());
    shapes.insert("urn:ex:Person", RDF_TYPE, Term::iri(RDFS_CLASS));
    shapes.insert("urn:ex:Org", RDF_TYPE, sh_node_shape);
    shapes.insert("urn:ex:Org", RDF_TYPE, Term::iri(OWL_CLASS));
    shapes.insert(OWL_CLASS, RDFS_SUBCLASS_OF, Term::iri(RDFS_CLASS));
    // Bare owl:Class without sh:NodeShape is NOT an implicit class target.
    shapes.insert("urn:ex:BareClass", RDF_TYPE, Term::iri(OWL_CLASS));
    let s_idx = TripleIndex::from_graph(&shapes);

    let p_spec = extract_target_spec(&s_idx, &ex("Person"));
    let o_spec = extract_target_spec(&s_idx, &ex("Org"));
    let bare_spec = extract_target_spec(&s_idx, &ex("BareClass"));
    assert!(p_spec.is_implicit_class);
    assert!(o_spec.is_implicit_class);
    assert!(!bare_spec.is_implicit_class);

    let mut data = Graph::new();
    data.insert("urn:ex:Student", RDFS_SUBCLASS_OF, ex("Person"));
    data.insert("urn:ex:alice", RDF_TYPE, ex("Student"));
    data.insert("urn:ex:acme", RDF_TYPE, ex("Org"));
    let d_idx = TripleIndex::from_graph(&data);

    assert_eq!(resolve_targets(&d_idx, &p_spec), vec![ex("alice")]);
    assert_eq!(resolve_targets(&d_idx, &o_spec), vec![ex("acme")]);
}

#[test]
fn target_subjects_and_objects_of_deduplicate_in_canonical_order() {
    let mut shapes = Graph::new();
    shapes.insert("urn:ex:S2", SH_TARGET_SUBJECTS_OF, ex("knows"));
    shapes.insert("urn:ex:S2", SH_TARGET_OBJECTS_OF, ex("knows"));
    shapes.insert("urn:ex:S2", SH_TARGET_OBJECTS_OF, ex("label"));
    let s_idx = TripleIndex::from_graph(&shapes);

    let spec = extract_target_spec(&s_idx, &ex("S2"));
    assert_eq!(spec.target_subjects_of, vec!["urn:ex:knows"]);
    assert_eq!(spec.target_objects_of, vec!["urn:ex:knows", "urn:ex:label"]);

    let mut data = Graph::new();
    data.insert("urn:ex:bob", "urn:ex:knows", ex("alice"));
    data.insert("urn:ex:alice", "urn:ex:knows", ex("bob"));
    data.insert("urn:ex:alice", "urn:ex:label", Term::string("Alice"));
    data.insert_term(Term::blank(0), "urn:ex:knows", ex("alice"));
    let d_idx = TripleIndex::from_graph(&data);

    assert_eq!(
        resolve_targets(&d_idx, &spec),
        vec![
            Term::blank(0),
            ex("alice"),
            ex("bob"),
            Term::string("Alice"),
        ]
    );
}
