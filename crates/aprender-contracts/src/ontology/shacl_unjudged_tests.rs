use super::*;

#[test]
fn a_pair_of_values_that_is_not_ordered_alike_is_named() {
    let graph = |text: &str| {
        let text = format!(
            "@prefix sh: <{SH_NS}> .\n@prefix xsd: <{XSD_NS}> .\n@prefix ex: <urn:x:> .\n{text}"
        );
        let mut blanks = crate::ontology::rdf::BlankAllocator::new();
        crate::ontology::turtle_parse::parse(&text, "t", None, &mut blanks).expect("turtle")
    };
    let less = graph("ex:S sh:path ex:p ; sh:lessThan ex:q .");
    let or_equal = graph("ex:S sh:path ex:p ; sh:lessThanOrEquals ex:q .");
    let any_path = graph("ex:S sh:path ( ex:a ex:p ) ; sh:lessThan ex:q .");
    for (data, named) in [
        ("ex:i ex:p \"09:00:00\"^^xsd:time .", true),
        ("ex:i ex:q \"2026\"^^xsd:gYear .", true),
        (
            "ex:i ex:p \"2026-01-01Z\"^^xsd:date ; ex:q \"2026-01-02\"^^xsd:date .",
            true,
        ),
        (
            "ex:i ex:p \"2026-01-01\"^^xsd:date . ex:j ex:p \"2026-01-01T00:00:00Z\"^^xsd:dateTime .",
            true,
        ),
        ("ex:i ex:p 1 ; ex:q 2.5 , \"a\" , true .", false),
        ("ex:i ex:p ex:o ; ex:q ex:o .", true),
        ("ex:i ex:p 1 ; ex:q _:x .", true),
        ("ex:i ex:p \"2026-13-01\"^^xsd:date .", true),
        ("ex:i ex:q \"soon\"^^xsd:date .", true),
        ("ex:i ex:q \"2026-01-01T99:00:00\"^^xsd:dateTime .", true),
        (
            "ex:i ex:p \"2026-01-01Z\"^^xsd:date ; ex:q \"2026-01-02+01:00\"^^xsd:date .",
            true,
        ),
        (
            "ex:i ex:p \"2026-01-01+01:00\"^^xsd:date ; ex:q \"2026-01-02+01:00\"^^xsd:date .",
            false,
        ),
        (
            "ex:i ex:p \"2026-01-01T00:00:00Z\"^^xsd:dateTime ; ex:q \"2026-01-01T00:00:00+01:00\"^^xsd:dateTime .",
            false,
        ),
        ("ex:i ex:other \"09:00:00\"^^xsd:time .", false),
    ] {
        for shapes in [&less, &or_equal] {
            assert_eq!(unjudged_pair(shapes, &graph(data)).is_some(), named, "{data}");
        }
    }
    let time = graph("ex:i ex:other \"09:00:00\"^^xsd:time .");
    assert!(unjudged_pair(&any_path, &time).is_some());
    let no_pair = graph("ex:S sh:path ex:p ; sh:equals ex:q .");
    let time = graph("ex:i ex:p \"09:00:00\"^^xsd:time .");
    assert_eq!(unjudged_pair(&no_pair, &time), None);
}
