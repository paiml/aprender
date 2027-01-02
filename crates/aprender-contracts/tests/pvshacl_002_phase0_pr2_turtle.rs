//! PVSHACL-002 Phase 0 PR-2: Popperian tests for lossless `shapes::to_turtle` (#4837),
//! IRI `sh:in`, `sh:Info`, `Logic` fields, `ont:allowEmpty`/`ont:resolves`, and round-trip
//! parsing through `parse_rdf_shapes` + `validate_shacl_full`.

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{ont, BlankAllocator, Graph, Term, RDF_TYPE};
use provable_contracts::ontology::shacl_parse_rdf::parse_rdf_shapes;
use provable_contracts::ontology::shacl_sparql_eval::validate_shacl_full;
use provable_contracts::ontology::shapes::{
    parse_shape_with, to_turtle, InEntry, NodeShape, PropertyShape, Severity, TargetMap,
    XSD_STRING_IRI,
};
use provable_contracts::ontology::shapes_logic::Logic;
use provable_contracts::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

fn pv_map() -> TargetMap {
    TargetMap::from([("pv-contract".to_string(), "ont:Contract".to_string())])
}

fn parse_ttl_index(ttl: &str) -> TripleIndex {
    let mut blanks = BlankAllocator::new();
    let g = parse_turtle(
        ttl,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .expect("exported Turtle must parse cleanly");
    TripleIndex::from_graph(&g)
}

/// #4837: YAML `closed: true` (`!logic.strict`) must emit `rdf:type` in `sh:ignoredProperties`
/// so standard W3C SHACL processors do not flag `rdf:type` as an undeclared closed-shape predicate.
#[test]
fn closed_yaml_shape_emits_rdf_type_in_ignored_properties_and_conforms_in_w3c_engine() {
    let yaml = "\
entity: {type: pv-contract}
shape:
  closed: true
  properties:
    - {path: ont:id, minCount: 1, maxCount: 1}
";
    let doc: serde_yaml::Value = serde_yaml::from_str(yaml).expect("test");
    let shape = parse_shape_with("closed_4837", &doc, &pv_map())
        .expect("test")
        .expect("test");
    let ttl = to_turtle(&[shape]);
    assert!(
        ttl.contains(&format!("sh:ignoredProperties ( <{RDF_TYPE}> ) ;")),
        "expected rdf:type in sh:ignoredProperties:\n{ttl}"
    );

    let shapes_idx = parse_ttl_index(&ttl);
    let mut data = Graph::new();
    let focus = "https://ont.paiml.dev/v1alpha1/contract/c1";
    data.insert(focus, RDF_TYPE, Term::iri(ont("Contract")));
    data.insert(focus, ont("id"), Term::string("c1"));
    let data_idx = TripleIndex::from_graph(&data);

    let report = validate_shacl_full(&data_idx, &shapes_idx).expect("validate_shacl_full succeeds");
    assert!(
        report.conforms(),
        "conforming closed-shape focus node with rdf:type must not violate W3C engine: {:?}",
        report.results
    );

    // Negative control: adding an undeclared predicate must still fail closed.
    data.insert(focus, ont("rogue"), Term::string("nope"));
    let bad_idx = TripleIndex::from_graph(&data);
    let bad_report = validate_shacl_full(&bad_idx, &shapes_idx).expect("test");
    assert!(
        !bad_report.conforms(),
        "undeclared predicate must fail sh:closed"
    );
}

/// IRI entries in `sh:in` must emit `<IRI>`, matching `sh:hasValue`, rather than string literals.
#[test]
fn sh_in_emits_iri_terms_and_literals_losslessly() {
    let yaml = "\
entity: {type: pv-contract}
shape:
  properties:
    - {path: ont:status, in: ['ont:Green', 'ont:Yellow', plain_word]}
";
    let doc: serde_yaml::Value = serde_yaml::from_str(yaml).expect("test");
    let shape = parse_shape_with("in_iri", &doc, &pv_map())
        .expect("test")
        .expect("test");
    let ttl = to_turtle(&[shape]);
    assert!(
        ttl.contains(&format!(
            "sh:in ( <{}> <{}> \"plain_word\" ) ;",
            ont("Green"),
            ont("Yellow")
        )),
        "expected IRI terms in sh:in:\n{ttl}"
    );
    let shapes_idx = parse_ttl_index(&ttl);
    let parsed = parse_rdf_shapes(&shapes_idx).expect("parse_rdf_shapes succeeds");
    assert!(!parsed.shapes.is_empty());
}

/// Lossless emission of `sh:Info`, `ont:allowEmpty`, `ont:resolves`, and `Logic` (`sh:and`,
/// `sh:xone`, `sh:disjoint`, `sh:message`, `sh:severity`) without duplicate nested shape blocks.
#[test]
fn lossless_to_turtle_emits_info_logic_and_ont_metadata_without_duplicates() {
    let branch = NodeShape {
        id: "shared_branch".into(),
        target_class: String::new(),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: Vec::new(),
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic::default(),
    };
    let prop = PropertyShape {
        path: ont("code"),
        min_count: Some(1),
        max_count: None,
        datatype: None,
        class: None,
        node_kind: None,
        r#in: Some(vec![InEntry {
            lexical: "ont:Ok".into(),
            datatype: XSD_STRING_IRI.into(),
            lang: None,
        }]),
        pattern: None,
        min_length: None,
        max_length: None,
        node: None,
        less_than: None,
        less_than_or_equals: None,
        equals: None,
        flags: None,
        has_value: None,
        qualified: None,
        min_inclusive: None,
        max_inclusive: None,
        min_exclusive: None,
        max_exclusive: None,
        resolves: Some("receipt".into()),
        severity: Severity::Info,
        logic: Logic {
            disjoint: vec![ont("other")],
            message: Some("custom \"info\"\tmsg".into()),
            ..Logic::default()
        },
    };
    let root = NodeShape {
        id: "lossless_root".into(),
        target_class: ont("Contract"),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: vec![prop],
        or: Vec::new(),
        not: None,
        allow_empty: Some("empty by design".into()),
        logic: Logic {
            and: vec![vec![branch.clone()]],
            xone: vec![vec![branch]],
            severity: Some(Severity::Info),
            message: Some("root note".into()),
            ..Logic::default()
        },
    };

    let ttl = to_turtle(&[root]);
    assert!(ttl.contains("sh:severity sh:Info ;"), "{ttl}");
    assert!(
        ttl.contains("ont:allowEmpty \"empty by design\" ;"),
        "{ttl}"
    );
    assert!(ttl.contains("ont:resolves \"receipt\" ;"), "{ttl}");
    assert!(
        ttl.contains("sh:disjoint <https://ont.paiml.dev/v1alpha1/other> ;"),
        "{ttl}"
    );
    assert!(
        ttl.contains("sh:message \"custom \\\"info\\\"\\tmsg\" ;"),
        "{ttl}"
    );
    assert!(ttl.contains("sh:message \"root note\" ;"), "{ttl}");
    assert!(
        ttl.contains("sh:and ( <https://ont.paiml.dev/v1alpha1/shape/shared_branch> ) ;"),
        "{ttl}"
    );
    assert!(
        ttl.contains("sh:xone ( <https://ont.paiml.dev/v1alpha1/shape/shared_branch> ) ;"),
        "{ttl}"
    );
    // Shared child shape must be emitted exactly once.
    let shared_decl = "<https://ont.paiml.dev/v1alpha1/shape/shared_branch> a sh:NodeShape ;";
    assert_eq!(ttl.matches(shared_decl).count(), 1, "{ttl}");

    // Must parse cleanly back into RdfShapeGraph with zero errors.
    let idx = parse_ttl_index(&ttl);
    let parsed = parse_rdf_shapes(&idx).expect("round-trip parse_rdf_shapes must succeed");
    assert!(parsed.shapes.len() >= 2);
}

/// R1 Defects 1, 2, 3: strict RDF IRI `sh:in` (datatype="") emits `<IRI>`, strict `xsd:string`
/// starting with `http://` stays a quoted literal, `\n` in `sh:pattern` is escaped, and two
/// properties on the same NodeShape with `not:` do not collide on child shape IRIs.
#[test]
fn strict_in_entries_multiline_pattern_and_distinct_property_logic_ids() {
    let mut prop = PropertyShape {
        path: ont("href"),
        min_count: None,
        max_count: None,
        datatype: None,
        class: None,
        node_kind: None,
        r#in: Some(vec![
            InEntry {
                lexical: "http://example.org/RealIri".into(),
                datatype: String::new(),
                lang: None,
            },
            InEntry {
                lexical: "http://example.org/StringLiteral".into(),
                datatype: XSD_STRING_IRI.into(),
                lang: None,
            },
        ]),
        pattern: Some((
            "line1\nline2".into(),
            regex::Regex::new("line1\nline2").expect("re"),
        )),
        min_length: None,
        max_length: None,
        node: None,
        less_than: None,
        less_than_or_equals: None,
        equals: None,
        flags: None,
        has_value: None,
        qualified: None,
        min_inclusive: None,
        max_inclusive: None,
        min_exclusive: None,
        max_exclusive: None,
        resolves: None,
        severity: Severity::Violation,
        logic: Logic {
            strict: true,
            ..Logic::default()
        },
    };
    prop.has_value = Some(InEntry {
        lexical: "http://example.org/StrictStr".into(),
        datatype: XSD_STRING_IRI.into(),
        lang: None,
    });
    let root = NodeShape {
        id: "strict_roundtrip".into(),
        target_class: ont("Contract"),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: vec![prop],
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic {
            strict: true,
            ..Logic::default()
        },
    };
    let ttl = to_turtle(&[root]);
    assert!(
        ttl.contains(
            "sh:in ( <http://example.org/RealIri> \"http://example.org/StringLiteral\" ) ;"
        ),
        "{ttl}"
    );
    assert!(
        ttl.contains("sh:hasValue \"http://example.org/StrictStr\" ;"),
        "{ttl}"
    );
    assert!(ttl.contains("sh:pattern \"line1\\nline2\" ;"), "{ttl}");
    let _ = parse_ttl_index(&ttl);

    // Sequence-path and duplicate-path properties with `not:` must get IRI-safe, distinct child IRIs.
    let yaml = "\
entity: {type: pv-contract}
shape:
  properties:
    - {path: [ont:a, ont:b], not: {in: [bad_a]}}
    - {path: [ont:a, ont:b], not: {in: [bad_b]}}
";
    let doc: serde_yaml::Value = serde_yaml::from_str(yaml).expect("yaml");
    let shape = parse_shape_with("two_not", &doc, &pv_map())
        .expect("parse")
        .expect("shape");
    let ttl2 = to_turtle(&[shape]);
    assert!(ttl2.contains("\"bad_a\""), "{ttl2}");
    assert!(ttl2.contains("\"bad_b\""), "{ttl2}");
    let _ = parse_ttl_index(&ttl2);
}

/// R2 Blocker 1: hostile IRI characters (spaces, `>`, newlines, broken `%`, dot-segments) and
/// invalid `@lang` tags in `shape_iri`, `targetClass`, `targetSubjectsOf`, `sh:disjoint`, datatype
/// IRIs, `sh:in` IRIs, and sequence paths must be escaped/sanitized so they can never inject
/// Turtle triples.
#[test]
fn hostile_iris_and_lang_tags_cannot_inject_turtle_triples() {
    let evil_iri = "http://example.org/x> <http://evil.example/p> <http://evil.example/o> .\n<http://evil.example/s";
    let xsd_int = "http://www.w3.org/2001/XMLSchema#integer";

    // (a) Verify hostile literal datatype IRIs are percent-escaped with zero raw `>` or bare `%`.
    let hostile_dt_prop = PropertyShape {
        path: "http://example.org/p".into(),
        min_count: None,
        max_count: None,
        datatype: None,
        class: None,
        node_kind: None,
        r#in: Some(vec![InEntry {
            lexical: "42".into(),
            datatype: "http://example.org/bad%zz>dt".into(),
            lang: None,
        }]),
        pattern: None,
        min_length: None,
        max_length: None,
        node: None,
        less_than: None,
        less_than_or_equals: None,
        equals: None,
        flags: None,
        has_value: None,
        qualified: None,
        min_inclusive: Some(Term::typed("1", "http://example.org/num>evil")),
        max_inclusive: None,
        min_exclusive: None,
        max_exclusive: None,
        resolves: None,
        severity: Severity::Violation,
        logic: Logic::default(),
    };
    let hostile_dt_ttl = to_turtle(&[NodeShape {
        id: "hostile_dt".into(),
        target_class: "http://example.org/C".into(),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: vec![hostile_dt_prop],
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic::default(),
    }]);
    assert!(
        hostile_dt_ttl.contains("\"42\"^^<http://example.org/bad%25zz%3Edt>"),
        "{hostile_dt_ttl}"
    );
    assert!(
        hostile_dt_ttl.contains("sh:minInclusive \"1\"^^<http://example.org/num%3Eevil>"),
        "{hostile_dt_ttl}"
    );
    assert!(!hostile_dt_ttl.contains("bad%zz>"), "{hostile_dt_ttl}");

    // (b) Full round-trip parse + SHACL shape extraction with hostile IRIs and invalid @lang.
    let prop = PropertyShape {
        path: format!("http://example.org/a>b http://example.org/c\"d"),
        min_count: None,
        max_count: None,
        datatype: Some(format!("http://example.org/dt> ; sh:minCount 99")),
        class: Some("http://example.org/cls\ninjected".into()),
        node_kind: None,
        r#in: Some(vec![
            InEntry {
                lexical: evil_iri.into(),
                datatype: String::new(),
                lang: None,
            },
            InEntry {
                lexical: "bonjour".into(),
                datatype: "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString".into(),
                lang: Some("fr ; sh:closed true".into()),
            },
            InEntry {
                lexical: "hello".into(),
                datatype: "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString".into(),
                lang: Some("en-US".into()),
            },
            InEntry {
                lexical: "42".into(),
                datatype: xsd_int.into(),
                lang: None,
            },
        ]),
        pattern: None,
        min_length: None,
        max_length: None,
        node: None,
        less_than: Some("http://example.org/lt>evil".into()),
        less_than_or_equals: Some("http://example.org/lte evil".into()),
        equals: Some("http://example.org/eq\tevil".into()),
        flags: None,
        has_value: None,
        qualified: None,
        min_inclusive: Some(Term::typed("1", xsd_int)),
        max_inclusive: None,
        min_exclusive: None,
        max_exclusive: None,
        resolves: None,
        severity: Severity::Violation,
        logic: Logic {
            disjoint: vec![evil_iri.into()],
            strict: true,
            ..Logic::default()
        },
    };
    let root = NodeShape {
        id: "evil/../id> .\n<http://evil.example/injected".into(),
        target_class: evil_iri.into(),
        target_subjects_of: Some("http://example.org/sub> .\n<http://evil.example/z".into()),
        closed: false,
        ignored_properties: Vec::new(),
        properties: vec![prop],
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic::default(),
    };

    let ttl = to_turtle(&[root]);
    // Valid BCP-47 tag survives; invalid tag must never be emitted raw.
    assert!(ttl.contains("\"hello\"@en-US"), "{ttl}");
    assert!(!ttl.contains("@fr ; sh:closed true"), "{ttl}");
    assert!(!ttl.contains("<http://evil.example/p>"), "{ttl}");
    assert!(!ttl.contains("<http://evil.example/injected>"), "{ttl}");
    assert!(!ttl.contains("sh:minCount 99"), "{ttl}");
    // Must parse cleanly back into an RDF graph with zero injected triples.
    let idx = parse_ttl_index(&ttl);
    let evil_pred = Term::iri("http://evil.example/p");
    assert!(
        idx.match_pattern(None, Some(&evil_pred), None).is_empty(),
        "injected predicate must not appear in parsed graph"
    );
    let parsed = parse_rdf_shapes(&idx).expect("escaped Turtle must parse as valid SHACL");
    assert!(!parsed.shapes.is_empty());
}

/// R2 Blocker 2: if a child shape with id `X` is emitted before a top-level shape with the same
/// id `X` carrying `targetClass` or `targetSubjectsOf`, dedup must NOT drop the top-level target
/// or constraints.
#[test]
fn duplicate_id_child_does_not_drop_later_top_level_target_class_or_subjects_of() {
    let child_stub = NodeShape {
        id: "shared_target_id".into(),
        target_class: String::new(),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: Vec::new(),
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic::default(),
    };
    let parent_with_child = NodeShape {
        id: "parent_first".into(),
        target_class: ont("OtherClass"),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: Vec::new(),
        or: vec![child_stub.clone()],
        not: Some(Box::new(NodeShape {
            id: "shared_subj_id".into(),
            ..child_stub
        })),
        allow_empty: None,
        logic: Logic::default(),
    };
    let top_with_target_class = NodeShape {
        id: "shared_target_id".into(),
        target_class: ont("Contract"),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: vec![PropertyShape {
            path: ont("mustExist"),
            min_count: Some(1),
            max_count: None,
            datatype: None,
            class: None,
            node_kind: None,
            r#in: None,
            pattern: None,
            min_length: None,
            max_length: None,
            node: None,
            less_than: None,
            less_than_or_equals: None,
            equals: None,
            flags: None,
            has_value: None,
            qualified: None,
            min_inclusive: None,
            max_inclusive: None,
            min_exclusive: None,
            max_exclusive: None,
            resolves: None,
            severity: Severity::Violation,
            logic: Logic::default(),
        }],
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic::default(),
    };
    let top_with_target_subjects = NodeShape {
        id: "shared_subj_id".into(),
        target_class: String::new(),
        target_subjects_of: Some(ont("triggerPred")),
        closed: false,
        ignored_properties: Vec::new(),
        properties: Vec::new(),
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic::default(),
    };

    let ttl = to_turtle(&[
        parent_with_child,
        top_with_target_class,
        top_with_target_subjects,
    ]);
    assert!(
        ttl.contains(&format!("sh:targetClass <{}> ;", ont("Contract"))),
        "top-level targetClass was dropped:\n{ttl}"
    );
    assert!(
        ttl.contains(&format!("sh:targetSubjectsOf <{}> ;", ont("triggerPred"))),
        "top-level targetSubjectsOf was dropped:\n{ttl}"
    );

    // Round-trip through full SHACL engine: a Contract missing ont:mustExist must fail!
    let shapes_idx = parse_ttl_index(&ttl);
    let mut data = Graph::new();
    data.insert(
        "https://ont.paiml.dev/v1alpha1/contract/bad1",
        RDF_TYPE,
        Term::iri(ont("Contract")),
    );
    let data_idx = TripleIndex::from_graph(&data);
    let report = validate_shacl_full(&data_idx, &shapes_idx).expect("validate succeeds");
    assert!(
        !report.conforms(),
        "top-level targetClass constraint must fire after round-trip: {:?}",
        report.results
    );
}
