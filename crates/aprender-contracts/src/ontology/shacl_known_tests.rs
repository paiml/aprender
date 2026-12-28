use super::*;

const JUDGED: &str = "and class closed datatype deactivated description disjoint equals flags group hasValue \
    ignoredProperties in lessThan lessThanOrEquals maxCount maxExclusive maxInclusive maxLength message minCount \
    minExclusive minInclusive minLength name node nodeKind not or order path pattern property \
    qualifiedMaxCount qualifiedMinCount qualifiedValueShape severity targetClass targetSubjectsOf xone";

const REFUSED: &str = "alternativePath annotationProperty annotationValue annotationVarName ask condition \
    conforms construct declare defaultValue detail editor entailment expression filterShape focusNode inversePath \
    intersection js jsFunctionName jsLibrary jsLibraryURL labelTemplate languageIn namespace nodeValidator nodes \
    object oneOrMorePath optional parameter predicate prefix prefixes propertyValidator \
    qualifiedValueShapesDisjoint result resultAnnotation resultMessage resultPath resultSeverity returnType rule \
    select shapesGraph shapesGraphWellFormed sourceConstraint sourceConstraintComponent sourceShape sparql \
    subject suggestedShapesGraph target targetNode targetObjectsOf this union uniqueLang update validator value \
    viewer zeroOrMorePath zeroOrOnePath notAShaclTerm";

fn one(predicate: &str, object: &str) -> Option<String> {
    let mut graph = Graph::new();
    graph.insert_term(
        Term::iri("x:s".to_string()),
        predicate.to_string(),
        Term::iri(object.to_string()),
    );
    unknown(&graph).map(|(_, what)| what)
}

/// A term that is added to a list without a word here turns this red.
#[test]
fn every_predicate_of_the_vocabulary_is_judged_or_refused_by_name() {
    let mut judged = [ANY, NODE, PROPERTY, VALUE_COMPONENTS].concat();
    judged.sort_unstable();
    let want: Vec<&str> = JUDGED.split_whitespace().collect();
    assert_eq!(judged, want);
    for local in want {
        assert_eq!(one(&format!("{SH_NS}{local}"), "x:o"), None, "{local}");
    }
    for local in REFUSED.split_whitespace() {
        let named = one(&format!("{SH_NS}{local}"), "x:o");
        assert_eq!(named, Some(format!("sh:{local}")));
    }
}

#[test]
fn every_value_of_the_vocabulary_is_known_or_refused_by_name() {
    let known = "NodeShape PropertyShape IRI BlankNode Literal BlankNodeOrIRI BlankNodeOrLiteral IRIOrLiteral \
        Violation Warning Info";
    assert_eq!(VALUES.join(" "), known);
    for local in VALUES {
        assert_eq!(one("x:p", &format!("{SH_NS}{local}")), None, "{local}");
    }
    for local in "SPARQLTargetType SPARQLFunction ConstraintComponent Rule Shape minCount notATerm"
        .split(' ')
    {
        let named = one("x:p", &format!("{SH_NS}{local}"));
        assert_eq!(named, Some(format!("sh:{local}")));
    }
}

#[test]
fn an_import_is_refused() {
    assert_eq!(one(OWL_IMPORTS, "x:o").as_deref(), Some("owl:imports"));
}
