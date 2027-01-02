use super::*;
use crate::ontology::rdf::{BlankAllocator, Term};
use crate::ontology::shacl_report::Severity;
use crate::ontology::turtle_parse;

const EX: &str = "http://example.org/";
const PREFIXES: &str = r#"
@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
@prefix ex:   <http://example.org/> .
"#;

fn parse_ttl(body: &str) -> TripleIndex {
    let mut alloc = BlankAllocator::new();
    let doc = format!("{PREFIXES}\n{body}");
    let g = turtle_parse::parse(&doc, "test.ttl", None, &mut alloc).expect("valid turtle");
    TripleIndex::from_graph(&g)
}

fn ex(local: &str) -> Term {
    Term::iri(format!("{EX}{local}"))
}

#[test]
fn w3c_sparql_node_001_select_violations_and_conforming() {
    let shapes = parse_ttl(
        r#"
        ex:InvalidCountry a sh:NodeShape ;
            sh:targetClass ex:Country ;
            sh:sparql [
                sh:prefixes ex:PrefixSet ;
                sh:message "Country {$this} has mismatched label {?value}" ;
                sh:select """
                    SELECT $this ?value WHERE {
                        $this ex:germanLabel ?value .
                        FILTER (!isLiteral(?value) || !langMatches(lang(?value), "de"))
                    }
                """ ;
            ] .

        ex:PrefixSet sh:declare [
            sh:prefix "ex" ;
            sh:namespace "http://example.org/"^^xsd:anyURI ;
        ] .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:ValidCountry a ex:Country ;
            ex:germanLabel "Spanien"@de .
        ex:BadCountry a ex:Country ;
            ex:germanLabel "Spain"@en .
        "#,
    );

    let parsed = parse_rdf_shapes(&shapes).expect("parse shapes");
    let report = validate_sparql(&data, &shapes, &parsed, SparqlLimits::default()).expect("eval");
    assert!(!report.conforms());
    assert_eq!(report.results.len(), 1);
    let r = &report.results[0];
    assert_eq!(r.focus_node, ex("BadCountry"));
    assert_eq!(r.value, Some(Term::lang_string("Spain", "en")));
    assert_eq!(r.source_shape, ex("InvalidCountry"));
    assert_eq!(
        r.source_constraint_component,
        SH_SPARQL_CONSTRAINT_COMPONENT
    );
    assert_eq!(r.severity, Severity::Violation);
    assert_eq!(
        r.message.as_deref(),
        Some("Country http://example.org/BadCountry has mismatched label Spain")
    );
}

#[test]
fn w3c_sparql_property_001_path_substitution_including_sequence_path() {
    let shapes = parse_ttl(
        r#"
        ex:PersonShape a sh:NodeShape ;
            sh:targetClass ex:Person ;
            sh:property ex:ParentNameProp .

        ex:ParentNameProp a sh:PropertyShape ;
            sh:path ( ex:parent ex:name ) ;
            sh:message "Parent name {$value} on {$this} must start with uppercase" ;
            sh:sparql [
                sh:select """
                    SELECT $this ?value WHERE {
                        $this $PATH ?value .
                        FILTER (!REGEX(STR(?value), "^[A-Z]"))
                    }
                """ ;
            ] .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:alice a ex:Person ; ex:parent ex:bob .
        ex:bob ex:name "Bob" .
        ex:carol a ex:Person ; ex:parent ex:dave .
        ex:dave ex:name "dave" .
        "#,
    );

    let parsed = parse_rdf_shapes(&shapes).expect("parse shapes");
    let report = validate_sparql(&data, &shapes, &parsed, SparqlLimits::default()).expect("eval");
    assert!(!report.conforms());
    assert_eq!(report.results.len(), 1);
    let r = &report.results[0];
    assert_eq!(r.focus_node, ex("carol"));
    assert_eq!(r.value, Some(Term::string("dave")));
    assert!(r.result_path.is_some());
    assert_eq!(r.source_shape, ex("ParentNameProp"));
    assert_eq!(
        r.source_constraint_component,
        SH_SPARQL_CONSTRAINT_COMPONENT
    );
    assert_eq!(
        r.message.as_deref(),
        Some("Parent name dave on http://example.org/carol must start with uppercase")
    );
}

#[test]
fn prefixes_and_message_interpolation_with_path_and_fallback() {
    let shapes = parse_ttl(
        r#"
        ex:PrefixDecl sh:declare [
            sh:prefix "ex" ;
            sh:namespace "http://example.org/"^^xsd:anyURI ;
        ] .

        ex:CodeShape a sh:PropertyShape ;
            sh:targetClass ex:Widget ;
            sh:path ex:code ;
            sh:severity sh:Warning ;
            sh:message "Fallback on {$this} via {$path}: {?value}" ;
            sh:sparql [
                sh:prefixes ex:PrefixDecl ;
                sh:select """
                    SELECT $this ?value WHERE {
                        $this $PATH ?value .
                        FILTER (STRLEN(STR(?value)) < 3)
                    }
                """ ;
            ] .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:w1 a ex:Widget ; ex:code "ab" .
        ex:w2 a ex:Widget ; ex:code "abcd" .
        "#,
    );

    let parsed = parse_rdf_shapes(&shapes).expect("parse shapes");
    let report = validate_sparql(&data, &shapes, &parsed, SparqlLimits::default()).expect("eval");
    // Warning-only report conforms per W3C SHACL §3.6.1.1.
    assert!(report.conforms());
    assert_eq!(report.exit_code(false), 0);
    assert_eq!(report.exit_code(true), 1);
    assert_eq!(report.results.len(), 1);
    let r = &report.results[0];
    assert_eq!(r.focus_node, ex("w1"));
    assert_eq!(r.result_path, Some(ex("code")));
    assert_eq!(r.severity, Severity::Warning);
    assert_eq!(
        r.message.as_deref(),
        Some("Fallback on http://example.org/w1 via http://example.org/code: ab")
    );
}

#[test]
fn deactivated_shape_and_deactivated_sparql_constraint_emit_no_violations() {
    let shapes = parse_ttl(
        r#"
        ex:DeactivatedShape a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:deactivated true ;
            sh:sparql [
                sh:select "SELECT $this WHERE { $this <http://example.org/p> ?v }" ;
            ] .

        ex:ActiveShapeDeactivatedSparql a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:sparql [
                sh:deactivated true ;
                sh:select "SELECT $this WHERE { $this <http://example.org/p> ?v }" ;
            ] .
        "#,
    );
    let data = parse_ttl(r#"ex:x ex:p "bad" ."#);

    let parsed = parse_rdf_shapes(&shapes).expect("parse shapes");
    let report = validate_sparql(&data, &shapes, &parsed, SparqlLimits::default()).expect("eval");
    assert!(report.conforms());
    assert!(report.results.is_empty());
}

#[test]
fn constraint_component_ask_node_property_and_generic_validators() {
    let shapes = parse_ttl(
        r#"
        ex:PrefixComponent a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:reqPrefix ] ;
            sh:validator [
                a sh:SPARQLAskValidator ;
                sh:message "Value {$value} must start with {$reqPrefix}" ;
                sh:ask "ASK { FILTER (isLiteral($value) && STRSTARTS(STR($value), $reqPrefix)) }" ;
            ] .

        ex:SplitComponent a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:minLen ] ;
            sh:nodeValidator [
                a sh:SPARQLSelectValidator ;
                sh:message "Node {$value} IRI shorter than {$minLen}" ;
                sh:select """
                    SELECT $this WHERE {
                        FILTER (STRLEN(STR($this)) < $minLen)
                    }
                """ ;
            ] ;
            sh:propertyValidator [
                a sh:SPARQLSelectValidator ;
                sh:message "Prop {$value} shorter than {$minLen}" ;
                sh:select """
                    SELECT $this ?value WHERE {
                        $this $PATH ?value .
                        FILTER (STRLEN(STR(?value)) < $minLen)
                    }
                """ ;
            ] .

        ex:NodePrefixShape a sh:NodeShape ;
            sh:targetNode "ok-1", "bad-1" ;
            ex:reqPrefix "ok-" .

        ex:NodeSplitShape a sh:NodeShape ;
            sh:targetNode ex:a ;
            ex:minLen 100 .

        ex:PropSplitShape a sh:PropertyShape ;
            sh:targetClass ex:Item ;
            sh:path ex:tag ;
            ex:reqPrefix "v" ;
            ex:minLen 4 .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:i1 a ex:Item ; ex:tag "v123", "x1" .
        "#,
    );

    let parsed = parse_rdf_shapes(&shapes).expect("parse shapes");
    let report = validate_sparql(&data, &shapes, &parsed, SparqlLimits::default()).expect("eval");
    assert!(!report.conforms());
    // 1. NodePrefixShape on "bad-1" (generic sh:validator)
    // 2. NodeSplitShape on ex:a (sh:nodeValidator)
    // 3. PropSplitShape on ex:i1 / "x1" for reqPrefix (generic sh:validator)
    // 4. PropSplitShape on ex:i1 / "x1" for minLen (sh:propertyValidator)
    assert_eq!(report.results.len(), 4);
    assert!(report.results.iter().any(|r| {
        r.source_shape == ex("NodePrefixShape")
            && r.source_constraint_component == format!("{EX}PrefixComponent")
            && r.message.as_deref() == Some("Value bad-1 must start with ok-")
    }));
    assert!(report.results.iter().any(|r| {
        r.source_shape == ex("NodeSplitShape")
            && r.source_constraint_component == format!("{EX}SplitComponent")
            && r.message.as_deref() == Some("Node http://example.org/a IRI shorter than 100")
    }));
    assert!(report.results.iter().any(|r| {
        r.source_shape == ex("PropSplitShape")
            && r.source_constraint_component == format!("{EX}PrefixComponent")
            && r.result_path == Some(ex("tag"))
            && r.value == Some(Term::string("x1"))
    }));
    assert!(report.results.iter().any(|r| {
        r.source_shape == ex("PropSplitShape")
            && r.source_constraint_component == format!("{EX}SplitComponent")
            && r.message.as_deref() == Some("Prop x1 shorter than 4")
    }));
}

#[test]
fn constraint_component_select_validator_with_path_and_params() {
    let shapes = parse_ttl(
        r#"
        ex:MaxLenComponent a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:maxChars ] ;
            sh:propertyValidator [
                a sh:SPARQLSelectValidator ;
                sh:message "Value {$value} exceeds {$maxChars} chars" ;
                sh:select """
                    SELECT $this ?value WHERE {
                        $this $PATH ?value .
                        FILTER (STRLEN(STR(?value)) > $maxChars)
                    }
                """ ;
            ] .

        ex:TitleShape a sh:PropertyShape ;
            sh:targetClass ex:Doc ;
            sh:path ex:title ;
            ex:maxChars 5 .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:d1 a ex:Doc ; ex:title "short" .
        ex:d2 a ex:Doc ; ex:title "too-long" .
        "#,
    );

    let parsed = parse_rdf_shapes(&shapes).expect("parse shapes");
    let report = validate_sparql(&data, &shapes, &parsed, SparqlLimits::default()).expect("eval");
    assert!(!report.conforms());
    assert_eq!(report.results.len(), 1);
    let r = &report.results[0];
    assert_eq!(r.focus_node, ex("d2"));
    assert_eq!(r.result_path, Some(ex("title")));
    assert_eq!(r.value, Some(Term::string("too-long")));
    assert_eq!(
        r.source_constraint_component,
        format!("{EX}MaxLenComponent")
    );
    assert_eq!(r.message.as_deref(), Some("Value too-long exceeds 5 chars"));
}

#[test]
fn fail_closed_safety_refusal_for_service_graph_and_this_rebind() {
    let empty_data = TripleIndex::from_graph(&crate::ontology::rdf::Graph::new());
    for (name, query) in [
        (
            "SERVICE",
            "SELECT $this WHERE { SERVICE <http://example.org/ep> { $this <http://example.org/p> ?x } }",
        ),
        (
            "GRAPH",
            "SELECT $this WHERE { GRAPH <http://example.org/g> { $this <http://example.org/p> ?x } }",
        ),
        (
            "BIND_THIS",
            "SELECT $this WHERE { $this <http://example.org/p> ?x . BIND(?x AS $this) }",
        ),
    ] {
        let shapes = parse_ttl(&format!(
            r#"
            ex:UnsafeShape a sh:NodeShape ;
                sh:targetNode ex:n1 ;
                sh:sparql [ sh:select "{query}" ] .
            "#
        ));
        let parsed = parse_rdf_shapes(&shapes).expect("parse shapes");
        let err = validate_sparql(&empty_data, &shapes, &parsed, SparqlLimits::default())
            .expect_err(name);
        assert_eq!(err.exit_code(), EXIT_REFUSED, "{name}: {err}");
        assert!(
            matches!(err, ShaclSparqlError::Refused { exit_code: EXIT_REFUSED, .. }),
            "{name}: got {err:?}"
        );
    }
}

#[test]
fn validate_shacl_full_combines_core_and_sparql_deterministically() {
    let shapes = parse_ttl(
        r#"
        ex:PrefixSet sh:declare [
            sh:prefix "ex" ;
            sh:namespace "http://example.org/"^^xsd:anyURI ;
        ] .

        ex:AccountShape a sh:NodeShape ;
            sh:targetClass ex:Account ;
            sh:property [
                sh:path ex:balance ;
                sh:minInclusive 0 ;
            ] ;
            sh:sparql [
                sh:prefixes ex:PrefixSet ;
                sh:message "Account {$this} is frozen with balance {?value}" ;
                sh:select """
                    SELECT $this ?value WHERE {
                        $this ex:status "frozen" ;
                              ex:balance ?value .
                        FILTER (?value > 0)
                    }
                """ ;
            ] .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:a1 a ex:Account ; ex:balance -5 ; ex:status "open" .
        ex:a2 a ex:Account ; ex:balance 100 ; ex:status "frozen" .
        ex:a3 a ex:Account ; ex:balance 50 ; ex:status "open" .
        "#,
    );

    let r1 = validate_shacl_full(&data, &shapes).expect("full eval 1");
    let r2 = validate_shacl_full(&data, &shapes).expect("full eval 2");
    assert!(!r1.conforms());
    assert_eq!(r1.results.len(), 2);
    assert!(r1.results.iter().any(|r| {
        r.focus_node == ex("a1")
            && r.source_constraint_component == format!("{SH_NS}MinInclusiveConstraintComponent")
    }));
    assert!(r1.results.iter().any(|r| {
        r.focus_node == ex("a2")
            && r.source_constraint_component == SH_SPARQL_CONSTRAINT_COMPONENT
            && r.message.as_deref()
                == Some("Account http://example.org/a2 is frozen with balance 100")
    }));

    // Deterministic canonical N-Triples & Turtle output across repeated runs.
    let nt1 = r1.to_ntriples();
    let nt2 = r2.to_ntriples();
    assert_eq!(nt1, nt2);
    assert!(nt1.contains("shacl#MinInclusiveConstraintComponent"));
    assert!(nt1.contains("shacl#SPARQLConstraintComponent"));
    assert_eq!(r1.to_turtle(), r2.to_turtle());
}

#[test]
fn sh_node_and_logical_evaluate_sparql_recursively_and_refuse_unsafe_service() {
    let shapes = parse_ttl(
        r#"
        ex:OuterShape a sh:NodeShape ;
            sh:targetClass ex:Wrapper ;
            sh:property [
                sh:path ex:inner ;
                sh:node ex:InnerShape ;
            ] .
        ex:InnerShape a sh:NodeShape ;
            sh:sparql [
                sh:message "Inner {$this} rejected" ;
                sh:select "SELECT $this WHERE { $this <http://example.org/bad> true }" ;
            ] .
        "#,
    );
    let data = parse_ttl(
        r#"
        ex:w1 a ex:Wrapper ; ex:inner ex:i1 .
        ex:i1 ex:bad true .
        "#,
    );
    let rep = validate_shacl_full(&data, &shapes).expect("eval");
    assert!(!rep.conforms());
    // W3C SHACL 1.0 §4.7.1: sh:node reports NodeConstraintComponent on the outer property shape,
    // without leaking the inner SPARQLConstraintComponent result.
    assert!(rep.results.iter().any(|r| {
        r.focus_node == ex("w1")
            && r.result_path == Some(ex("inner"))
            && r.value == Some(ex("i1"))
            && r.source_constraint_component == "http://www.w3.org/ns/shacl#NodeConstraintComponent"
    }));
    assert!(!rep
        .results
        .iter()
        .any(|r| r.source_constraint_component == SH_SPARQL_CONSTRAINT_COMPONENT));

    // Unsafe SERVICE inside sh:node target must fail closed even on empty data graph.
    let unsafe_node = parse_ttl(
        r#"
        ex:OuterUnsafe a sh:NodeShape ;
            sh:targetClass ex:Wrapper ;
            sh:node ex:UnsafeInner .
        ex:UnsafeInner a sh:NodeShape ;
            sh:sparql [
                sh:select "SELECT $this WHERE { SERVICE <http://example.org/ep> { $this <http://example.org/p> ?x } }" ;
            ] .
        "#,
    );
    let empty = TripleIndex::from_graph(&crate::ontology::rdf::Graph::new());
    let err =
        validate_shacl_full(&empty, &unsafe_node).expect_err("must refuse SERVICE in sh:node");
    assert_eq!(err.exit_code(), EXIT_REFUSED);

    // Logical operator (sh:and) referencing a SPARQL shape now evaluates natively.
    let logical_sparql = parse_ttl(
        r#"
        ex:AndOuter a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:and ( ex:InnerSparql ) .
        ex:InnerSparql a sh:NodeShape ;
            sh:sparql [ sh:select "SELECT $this WHERE { $this <http://example.org/p> ?v }" ] .
        "#,
    );
    let ok_rep = validate_shacl_full(&empty, &logical_sparql).expect("conforms on empty data");
    assert!(ok_rep.conforms());
    let bad_data = parse_ttl(r#"ex:x ex:p "violates" ."#);
    let bad_rep = validate_shacl_full(&bad_data, &logical_sparql).expect("violates sh:and");
    assert!(!bad_rep.conforms());
    assert!(bad_rep
        .results
        .iter()
        .any(|r| r.source_constraint_component
            == "http://www.w3.org/ns/shacl#AndConstraintComponent"));
}

#[test]
fn select_failure_flag_row_message_unbound_prop_value_and_shape_message_override() {
    // ?failure = true returns Refused error instead of ValidationResult.
    let fail_shapes = parse_ttl(
        r#"
        ex:FailShape a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:sparql [
                sh:select "SELECT $this ?failure WHERE { BIND(true AS ?failure) }" ;
            ] .
        "#,
    );
    let empty = TripleIndex::from_graph(&crate::ontology::rdf::Graph::new());
    let parsed_fail = parse_rdf_shapes(&fail_shapes).expect("parse");
    let ferr = validate_sparql(&empty, &fail_shapes, &parsed_fail, SparqlLimits::default())
        .expect_err("?failure=true must refuse");
    assert_eq!(ferr.exit_code(), EXIT_REFUSED);

    // PropertyShape with unbound ?value => value is None; ?message bound in SELECT is used.
    let prop_shapes = parse_ttl(
        r#"
        ex:UnboundProp a sh:PropertyShape ;
            sh:targetNode ex:x ;
            sh:path ex:p ;
            sh:sparql [
                sh:select "SELECT $this ?message WHERE { $this $PATH ?v . BIND('Row msg' AS ?message) }" ;
            ] .
        "#,
    );
    let data = parse_ttl(r#"ex:x ex:p "abc" ."#);
    let parsed_prop = parse_rdf_shapes(&prop_shapes).expect("parse");
    let rep =
        validate_sparql(&data, &prop_shapes, &parsed_prop, SparqlLimits::default()).expect("eval");
    assert_eq!(rep.results.len(), 1);
    assert_eq!(rep.results[0].value, None);
    assert_eq!(rep.results[0].result_path, Some(ex("p")));
    assert_eq!(rep.results[0].message.as_deref(), Some("Row msg"));

    // Shape sh:message overrides validator default sh:message.
    let override_shapes = parse_ttl(
        r#"
        ex:TagComp a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:want ] ;
            sh:validator [
                a sh:SPARQLAskValidator ;
                sh:message "Validator default" ;
                sh:ask "ASK { FILTER (STR($value) = $want) }" ;
            ] .
        ex:OverrideShape a sh:NodeShape ;
            sh:targetNode "nope" ;
            sh:message "Shape override for {$value} != {$want}" ;
            ex:want "yes" .
        "#,
    );
    let parsed_ov = parse_rdf_shapes(&override_shapes).expect("parse");
    let orep = validate_sparql(
        &empty,
        &override_shapes,
        &parsed_ov,
        SparqlLimits::default(),
    )
    .expect("eval");
    assert_eq!(orep.results.len(), 1);
    assert_eq!(
        orep.results[0].message.as_deref(),
        Some("Shape override for nope != yes")
    );
}

#[test]
fn component_optional_multi_valued_reserved_params_and_ask_in_node_validator_rejected() {
    // Optional parameter (both present and omitted) + multi-valued mandatory parameter.
    let shapes = parse_ttl(
        r#"
        ex:MatchComp a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:pat ] ;
            sh:parameter [ sh:path ex:flags ; sh:optional true ] ;
            sh:validator [
                a sh:SPARQLAskValidator ;
                sh:ask "ASK { FILTER (IF(BOUND($flags), REGEX(STR($value), $pat, $flags), REGEX(STR($value), $pat))) }" ;
            ] .
        ex:WithFlags a sh:NodeShape ;
            sh:targetNode "ABC" ;
            ex:pat "^abc$" ;
            ex:flags "i" .
        ex:NoFlagsMulti a sh:NodeShape ;
            sh:targetNode "abc" ;
            ex:pat "^a", "^z" .
        "#,
    );
    let empty = TripleIndex::from_graph(&crate::ontology::rdf::Graph::new());
    let parsed = parse_rdf_shapes(&shapes).expect("parse");
    let rep = validate_sparql(&empty, &shapes, &parsed, SparqlLimits::default()).expect("eval");
    // WithFlags conforms; NoFlagsMulti passes "^a" and fails "^z" => 1 violation.
    assert_eq!(rep.results.len(), 1);
    assert_eq!(rep.results[0].source_shape, ex("NoFlagsMulti"));

    // Reserved parameter name `this` => Malformed.
    let reserved = parse_ttl(
        r#"
        ex:BadComp a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:this ] ;
            sh:validator [ a sh:SPARQLAskValidator ; sh:ask "ASK { FILTER (true) }" ] .
        ex:S a sh:NodeShape ; sh:targetNode ex:x ; ex:this "a" .
        "#,
    );
    let pr = parse_rdf_shapes(&reserved).expect("parse");
    let err = validate_sparql(&empty, &reserved, &pr, SparqlLimits::default())
        .expect_err("reserved param must fail");
    assert!(matches!(err, ShaclSparqlError::Malformed(_)));

    // ASK validator inside sh:nodeValidator => Malformed per W3C §6.2.3.
    let bad_node_val = parse_ttl(
        r#"
        ex:AskNodeComp a sh:ConstraintComponent ;
            sh:parameter [ sh:path ex:k ] ;
            sh:nodeValidator [ a sh:SPARQLAskValidator ; sh:ask "ASK { FILTER (true) }" ] .
        ex:S2 a sh:NodeShape ; sh:targetNode ex:x ; ex:k "a" .
        "#,
    );
    let pbn = parse_rdf_shapes(&bad_node_val).expect("parse");
    let err2 = validate_sparql(&empty, &bad_node_val, &pbn, SparqlLimits::default())
        .expect_err("sh:ask in sh:nodeValidator must fail");
    assert!(matches!(err2, ShaclSparqlError::Malformed(_)));
}

#[test]
fn malformed_sparql_budget_exhaustion_and_prebound_param_rebind_refusal() {
    let empty = TripleIndex::from_graph(&crate::ontology::rdf::Graph::new());

    // Malformed SPARQL syntax => Malformed (exit 2).
    let malformed = parse_ttl(
        r#"
        ex:BadSyntax a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:sparql [ sh:select "SELECT $this WHERE { $this <http://example.org/p>" ] .
        "#,
    );
    let pm = parse_rdf_shapes(&malformed).expect("parse");
    let err = validate_sparql(&empty, &malformed, &pm, SparqlLimits::default())
        .expect_err("malformed syntax");
    assert_eq!(err.exit_code(), EXIT_MALFORMED);
    assert!(matches!(err, ShaclSparqlError::Malformed(_)));

    // Budget exhaustion => Eval(BudgetExhausted) (exit 2).
    let budget_shapes = parse_ttl(
        r#"
        ex:BudgetShape a sh:NodeShape ;
            sh:targetNode ex:x ;
            sh:sparql [ sh:select "SELECT $this ?v WHERE { $this <http://example.org/p> ?v }" ] .
        "#,
    );
    let data = parse_ttl(r#"ex:x ex:p 1, 2, 3 ."#);
    let pb = parse_rdf_shapes(&budget_shapes).expect("parse");
    let berr = validate_sparql(
        &data,
        &budget_shapes,
        &pb,
        SparqlLimits {
            max_steps: 1,
            ..SparqlLimits::default()
        },
    )
    .expect_err("budget exhausted");
    assert_eq!(berr, ShaclSparqlError::Eval(EvalError::BudgetExhausted));

    // Rebinding $value or $param in validator => Refused (exit 3).
    for (name, query) in [
        ("REBIND_VALUE", "ASK { BIND(1 AS $value) }"),
        ("REBIND_PARAM", "ASK { BIND(1 AS $k) }"),
    ] {
        let rebind = parse_ttl(&format!(
            r#"
            ex:RebindComp a sh:ConstraintComponent ;
                sh:parameter [ sh:path ex:k ] ;
                sh:validator [ a sh:SPARQLAskValidator ; sh:ask "{query}" ] .
            ex:S a sh:NodeShape ; sh:targetNode ex:x ; ex:k "a" .
            "#
        ));
        let pr = parse_rdf_shapes(&rebind).expect("parse");
        let rerr = validate_sparql(&empty, &rebind, &pr, SparqlLimits::default()).expect_err(name);
        assert_eq!(rerr.exit_code(), EXIT_REFUSED, "{name}: {rerr}");
    }
}
