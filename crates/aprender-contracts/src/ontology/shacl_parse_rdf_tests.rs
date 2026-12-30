use super::*;
use crate::ontology::index::{RDF_FIRST, RDF_REST};
use crate::ontology::rdf::{BlankAllocator, Graph};
use crate::ontology::turtle_parse;

fn ex(local: &str) -> Term {
    Term::iri(format!("http://example.org/{local}"))
}

fn ex_str(local: &str) -> String {
    format!("http://example.org/{local}")
}

fn parse_ttl(ttl: &str) -> RdfShapeGraph {
    let mut alloc = BlankAllocator::new();
    let g = turtle_parse::parse(ttl, "test.ttl", None, &mut alloc).expect("valid turtle");
    parse_rdf_shapes(&TripleIndex::from_graph(&g)).expect("valid shapes")
}

#[test]
fn parse_multi_shape_turtle_graph() {
    let ttl = r#"
        @prefix sh:   <http://www.w3.org/ns/shacl#> .
        @prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
        @prefix ex:   <http://example.org/> .

        ex:PersonShape a sh:NodeShape, rdfs:Class ;
            sh:targetNode ex:alice ; sh:targetClass ex:Human ;
            sh:targetSubjectsOf ex:knows ; sh:targetObjectsOf ex:parent ;
            sh:deactivated true ; sh:severity sh:Warning ; sh:message "bad person" ;
            sh:closed true ; sh:ignoredProperties ( rdf:type ex:extra ) ;
            sh:and ( ex:A ex:B ) ; sh:or ( ex:A ) ; sh:xone ( ex:B ) ; sh:not ex:Banned ;
            sh:property ex:PropShape ;
            sh:sparql [ sh:select "SELECT $this WHERE { $this ?p ?o }" ;
                sh:prefixes ex:Pfx ; sh:message "sparql err" ; sh:deactivated true ] .

        ex:PropShape sh:path ( ex:a [ sh:inversePath [ sh:zeroOrMorePath ex:b ] ] ) ;
            sh:severity sh:Info ; sh:class ex:Thing ; sh:datatype xsd:string ;
            sh:nodeKind sh:IRIOrLiteral ; sh:minCount 1 ; sh:maxCount 5 ;
            sh:minLength 2 ; sh:maxLength 10 ; sh:pattern "^[a-z]+$" ; sh:flags "i" ;
            sh:languageIn ( "en" "fr" ) ; sh:uniqueLang true ;
            sh:equals ex:p1 ; sh:disjoint ex:p2 ; sh:lessThan ex:p3 ; sh:lessThanOrEquals ex:p4 ;
            sh:in ( "x" "y" ) ; sh:hasValue "x" ;
            sh:qualifiedValueShape ex:QShape ; sh:qualifiedMinCount 1 ;
            sh:qualifiedMaxCount 3 ; sh:qualifiedValueShapesDisjoint true .

        ex:MyComp a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:param ; sh:optional true ] ;
            sh:validator ex:Val ; sh:nodeValidator ex:NodeVal ; sh:propertyValidator ex:PropVal .
    "#;

    let g = parse_ttl(ttl);
    for name in ["PersonShape", "PropShape", "A", "B", "Banned", "QShape"] {
        assert!(g.shapes.contains_key(&ex(name)), "missing shape {name}");
    }

    let person = &g.shapes[&ex("PersonShape")];
    assert!(!person.is_property);
    assert!(person.deactivated);
    assert_eq!(person.severity, Severity::Warning);
    assert_eq!(person.messages, vec!["bad person"]);
    assert!(person.targets.is_implicit_class);
    assert_eq!(person.targets.target_nodes, vec![ex("alice")]);
    assert_eq!(person.targets.target_classes, vec![ex("Human")]);
    assert_eq!(person.targets.target_subjects_of, vec![ex_str("knows")]);
    assert_eq!(person.targets.target_objects_of, vec![ex_str("parent")]);
    use CoreConstraint as C;
    for expected in [
        C::Closed {
            ignored: vec![RDF_TYPE.to_string(), ex_str("extra")],
        },
        C::And(vec![ex("A"), ex("B")]),
        C::Or(vec![ex("A")]),
        C::Xone(vec![ex("B")]),
        C::Not(ex("Banned")),
        C::Property(ex("PropShape")),
    ] {
        assert!(
            person.constraints.contains(&expected),
            "missing {expected:?}"
        );
    }
    assert_eq!(person.sparql.len(), 1);
    assert_eq!(
        person.sparql[0].select,
        "SELECT $this WHERE { $this ?p ?o }"
    );
    assert_eq!(person.sparql[0].prefixes, vec![ex("Pfx")]);
    assert_eq!(person.sparql[0].messages, vec!["sparql err"]);
    assert!(person.sparql[0].deactivated);

    let prop = &g.shapes[&ex("PropShape")];
    assert!(prop.is_property);
    assert_eq!(prop.severity, Severity::Info);
    assert_eq!(
        prop.path,
        Some(PropertyPath::Sequence(vec![
            PropertyPath::Predicate(ex_str("a")),
            PropertyPath::Inverse(Box::new(PropertyPath::ZeroOrMore(Box::new(
                PropertyPath::Predicate(ex_str("b"))
            )))),
        ]))
    );
    for expected in [
        C::Class(ex("Thing")),
        C::Datatype(XSD_STRING.to_string()),
        C::NodeKind(NodeKind::IriOrLiteral),
        C::MinCount(1),
        C::MaxCount(5),
        C::MinLength(2),
        C::MaxLength(10),
        C::Pattern {
            pattern: "^[a-z]+$".into(),
            flags: Some("i".into()),
        },
        C::LanguageIn(vec!["en".into(), "fr".into()]),
        C::UniqueLang(true),
        C::Equals(ex_str("p1")),
        C::Disjoint(ex_str("p2")),
        C::LessThan(ex_str("p3")),
        C::LessThanOrEquals(ex_str("p4")),
        C::In(vec![Term::string("x"), Term::string("y")]),
        C::HasValue(Term::string("x")),
        C::QualifiedValueShape {
            shape: ex("QShape"),
            min: Some(1),
            max: Some(3),
            disjoint: true,
        },
    ] {
        assert!(prop.constraints.contains(&expected), "missing {expected:?}");
    }

    let comp = &g.components[&ex("MyComp")];
    assert_eq!(comp.parameters.len(), 1);
    assert_eq!(comp.parameters[0].path, ex_str("param"));
    assert!(comp.parameters[0].optional);
    assert_eq!(comp.validators, vec![ex("Val")]);
    assert_eq!(comp.node_validators, vec![ex("NodeVal")]);
    assert_eq!(comp.property_validators, vec![ex("PropVal")]);
}

#[test]
fn cyclic_shape_references_terminate_cleanly() {
    let ttl = r#"
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix ex: <http://example.org/> .
        ex:S1 a sh:NodeShape ; sh:node ex:S2 .
        ex:S2 a sh:NodeShape ; sh:node ex:S1 .
    "#;
    let g = parse_ttl(ttl);
    assert_eq!(g.shapes.len(), 2);
    assert!(g.shapes[&ex("S1")]
        .constraints
        .contains(&CoreConstraint::Node(ex("S2"))));
    assert!(g.shapes[&ex("S2")]
        .constraints
        .contains(&CoreConstraint::Node(ex("S1"))));
}

#[test]
fn cyclic_sh_in_list_returns_list_cycle_error() {
    let mut g = Graph::new();
    let b0 = Term::blank(0);
    g.insert("http://example.org/S1", RDF_TYPE, sh("NodeShape"));
    g.insert("http://example.org/S1", format!("{SH_NS}in"), b0.clone());
    g.insert_term(b0.clone(), RDF_FIRST, Term::string("a"));
    g.insert_term(b0.clone(), RDF_REST, b0);

    let err = parse_rdf_shapes(&TripleIndex::from_graph(&g)).unwrap_err();
    assert_eq!(err, RdfShapeParseError::List(RdfListError::Cycle));
}

#[test]
fn discovers_sh_shape_and_rdfs_subclasses() {
    let ttl = r#"
        @prefix sh:   <http://www.w3.org/ns/shacl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix ex:   <http://example.org/> .
        ex:CustomProp rdfs:subClassOf sh:PropertyShape .
        ex:CustomComp rdfs:subClassOf sh:ConstraintComponent .
        ex:S1 a sh:Shape .
        ex:P1 a ex:CustomProp .
        ex:C1 a ex:CustomComp ; sh:validator ex:V1 .
    "#;
    let g = parse_ttl(ttl);
    assert!(g.shapes.contains_key(&ex("S1")));
    assert!(!g.shapes[&ex("S1")].is_property);
    assert!(g.shapes[&ex("P1")].is_property);
    assert_eq!(g.components[&ex("C1")].validators, vec![ex("V1")]);
}

#[test]
fn refuses_literal_shape_refs_and_non_string_pattern_or_select() {
    for bad_ttl in [
        r#"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/> .
           ex:S a sh:NodeShape ; sh:node "not-a-shape" ."#,
        r#"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/> .
           ex:S a sh:NodeShape ; sh:class "not-a-class" ."#,
        r#"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/> .
           ex:S a sh:NodeShape ; sh:and ( "not-a-shape" ) ."#,
        r#"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/> .
           ex:S a sh:NodeShape ; sh:qualifiedValueShape "not-a-shape" ."#,
        r#"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/> .
           ex:S a sh:NodeShape ; sh:pattern 42 ."#,
        r#"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/> .
           ex:S a sh:NodeShape ; sh:sparql [ sh:select 42 ] ."#,
    ] {
        let mut alloc = BlankAllocator::new();
        let g = turtle_parse::parse(bad_ttl, "bad.ttl", None, &mut alloc).expect("valid turtle");
        let err = parse_rdf_shapes(&TripleIndex::from_graph(&g)).unwrap_err();
        assert!(
            matches!(err, RdfShapeParseError::Malformed(_)),
            "got {err:?}"
        );
    }

    let mut g = Graph::new();
    g.insert("http://example.org/S", RDF_TYPE, sh("NodeShape"));
    g.insert(
        "http://example.org/S",
        format!("{SH_NS}message"),
        Term::Literal {
            value: "bonjour".into(),
            datatype: RDF_LANG_STRING.into(),
            lang: Some("fr".into()),
        },
    );
    let parsed = parse_rdf_shapes(&TripleIndex::from_graph(&g)).expect("langString message ok");
    assert_eq!(parsed.shapes[&ex("S")].messages, vec!["bonjour"]);
}
