//! aprender#8039 — values that are read and about which no verdict is given, because Apache Jena judges them
//! otherwise or not at all: single literals, and pairs under `sh:lessThan`.

use std::collections::BTreeSet;

use crate::ontology::rdf::Graph;
use crate::ontology::rdf_datatypes::{long_fraction, DATATYPES};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shapes::{compare_terms, XSD_NS};
use crate::ontology::shapes_strict::{well_formed_as, zone};

/// The first literal of `graph` that no verdict is given about: white space round a value that is no string,
/// which Apache Jena reads and this engine does not, and an `xsd:float` or `xsd:double` that is `NaN` or a
/// negative zero, which Jena orders as Java does and SPARQL does not; an `xsd:date` or `xsd:dateTime` whose
/// year has more than 9 digits, which Jena reads and this engine does not; an `xsd:dateTime` whose second has more
/// than 9 digits, which Jena can fail to load; and every XSD datatype that is not in [`DATATYPES`].
#[must_use]
pub fn unjudged_literal(graph: &Graph) -> Option<String> {
    let unjudged = |(value, datatype): (&str, &str)| {
        let Some(local) = datatype.strip_prefix(XSD_NS).filter(|l| *l != "string") else {
            return false;
        };
        let number = match local {
            "double" => value.parse::<f64>().ok(),
            "float" => value.parse::<f32>().ok().map(f64::from),
            _ => None,
        };
        let year = value.strip_prefix('-').unwrap_or(value).split('-').next();
        let far = matches!(local, "date" | "dateTime")
            && year.is_some_and(|y| y.len() > 9 && y.bytes().all(|b| b.is_ascii_digit()));
        let fine = local == "dateTime"
            && value.split_once('.').is_some_and(|(_, f)| {
                long_fraction(f.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
            });
        // a negative number too small for a float is -0.0 beside one, which Java orders below 0
        let under = value.starts_with('-')
            && value.bytes().any(|b| matches!(b, b'1'..=b'9'))
            && value.parse::<f32>().is_ok_and(|x| x == 0.0);
        !DATATYPES.contains(&local)
            || far
            || fine
            || under
            || value.trim() != value
            || number.is_some_and(|x| x.is_nan() || (x == 0.0 && x.is_sign_negative()))
    };
    let mut objects = graph.iter().map(|t| &t.object);
    objects
        .find(|o| o.as_literal().is_some_and(unjudged))
        .map(ToString::to_string)
}

/// The first value that leaves `sh:lessThan` or `sh:lessThanOrEquals` of `shapes` without a verdict on `data`.
/// A pair this engine does not order is a result, which `sh:not` turns into a pass, and Jena orders some of them.
/// Refused is a value of the compared predicates of a type outside numbers, string, boolean, date and dateTime, and
/// dates and dateTimes of which some name a time zone and others none, or that are no real day or time, and dates of
/// two time zones, which Jena takes as equal where the days overlap. Refused is
/// an IRI or a blank node too: Jena takes one beside itself as equal. A path that is no IRI compares every value.
#[must_use]
pub fn unjudged_pair(shapes: &Graph, data: &Graph) -> Option<String> {
    let pair = |p: &str| matches!(p.strip_prefix(SH_NS), Some("lessThan" | "lessThanOrEquals"));
    let path = format!("{SH_NS}path");
    let mut compared = BTreeSet::new();
    let mut every = false;
    for t in shapes.iter().filter(|t| pair(&t.predicate)) {
        let paths = shapes.objects_of(&t.subject, &path);
        for end in paths.into_iter().chain([&t.object]) {
            match end.as_iri() {
                Some(iri) => {
                    compared.insert(iri);
                }
                None => every = true,
            }
        }
    }
    let mut zoned = BTreeSet::new();
    let mut date_zones = BTreeSet::new();
    let values = data
        .iter()
        .filter(|t| every || compared.contains(t.predicate.as_str()));
    values
        .map(|t| &t.object)
        .find(|o| {
            let Some((value, datatype)) = o.as_literal() else {
                return true;
            };
            if matches!(datatype.strip_prefix(XSD_NS), Some("date" | "dateTime")) {
                let offset = zone(value).and_then(|(_, offset)| offset);
                zoned.insert(offset.is_some());
                if datatype.ends_with("#date") {
                    date_zones.insert(offset);
                }
            }
            zoned.len() > 1
                || date_zones.len() > 1
                || !well_formed_as(true, value, datatype)
                || compare_terms(o, o).is_none()
        })
        .map(ToString::to_string)
}

#[cfg(test)]
#[path = "shacl_unjudged_tests.rs"]
mod tests;
