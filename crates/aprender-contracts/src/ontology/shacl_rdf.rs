//! aprender#8039 — SHACL shapes read from an RDF graph, into the model [`crate::ontology::shapes`] validates.
//!
//! **Nothing is skipped.** A predicate of the `sh:` namespace that this module does not implement, in any triple of
//! the shapes graph, is [`ShapeError::Unsupported`]; so is one that is implemented but written where it is not
//! judged (a count on a node shape, `sh:closed` on a property shape), a second value of a component the model holds
//! once, and `owl:imports`. `sh:name`, `sh:description`, `sh:order`, `sh:group` and `rdfs:` annotations describe
//! and are ignored.
//!
//! A shape is judged when it has a target: `sh:targetClass`, `sh:targetSubjectsOf`, or being an `rdfs:Class` too.
//! A shape that reaches itself through any reference is refused.

use crate::ontology::rdf::{Graph, Term};
use crate::ontology::shacl_scope::{
    bare, path, refuse_unknown, targeted, targets_of, ANY, NODE, PROPERTY,
};
use crate::ontology::shacl_terms::{malformed, name, unsupported, Terms};
use crate::ontology::shacl_values::{CHECKED, VALUE_COMPONENTS};
use crate::ontology::shapes::{NodeShape, PropertyShape, Qualified, ShapeError, XSD_NS};
use crate::ontology::shapes_logic::Logic;
use crate::ontology::turtle_strict::long_fraction;

/// How deep shapes may refer to shapes, and how many a file may unfold to.
const MAX_DEPTH: usize = 64;
const MAX_SHAPES: usize = 100_000;

/// The first literal of `graph` that no verdict is given about: white space round a value that is no string,
/// which Apache Jena reads and this engine does not, and an `xsd:float` or `xsd:double` that is `NaN` or a
/// negative zero, which Jena orders as Java does and SPARQL does not; an `xsd:date` or `xsd:dateTime` whose
/// year has more than 9 digits, which Jena reads and this engine does not; an `xsd:dateTime` whose second has more
/// than 9 digits, which Jena can fail to load; and every XSD datatype that is not in [`CHECKED`].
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
        !CHECKED.contains(&local)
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

/// The shapes of `graph` that have a target, one per target.
///
/// # Errors
/// [`ShapeError`] for anything that is not judged exactly, and for a graph with no shape to judge.
pub fn shapes_from_graph(graph: &Graph) -> Result<Vec<NodeShape>, ShapeError> {
    refuse_unknown(graph)?;
    if let Some(literal) = unjudged_literal(graph) {
        let what = format!("the literal {literal}");
        return Err(unsupported("shapes", what));
    }
    let mut reader = Reader {
        terms: Terms { graph },
        stack: Vec::new(),
        built: 0,
    };
    let mut out = Vec::new();
    for root in targeted(graph) {
        reader.targets(&root, &mut out)?;
    }
    if out.is_empty() {
        return Err(malformed("shapes", "no shape with a target".into()));
    }
    Ok(out)
}

struct Reader<'g> {
    terms: Terms<'g>,
    stack: Vec<Term>,
    built: usize,
}

impl Reader<'_> {
    /// The logical components and the message, which node and property shapes share.
    fn logic(&mut self, node: &Term) -> Result<Logic, ShapeError> {
        self.terms.order(node)?;
        let mut logic = Logic {
            message: self.terms.text(node, "message")?,
            strict: true,
            ..Logic::default()
        };
        for (local, lists) in [
            ("and", &mut logic.and),
            ("or", &mut logic.or),
            ("xone", &mut logic.xone),
        ] {
            for head in self.terms.all(node, local) {
                let members = self.terms.list(node, head)?;
                if members.is_empty() {
                    return Err(malformed(&name(node), format!("sh:{local} of no shape")));
                }
                let shapes = members.into_iter().map(|m| self.shape(m));
                lists.push(shapes.collect::<Result<_, _>>()?);
            }
        }
        for m in self.terms.all(node, "not") {
            logic.not.push(self.shape(m)?);
        }
        for m in self.terms.all(node, "node") {
            if !self.terms.all(m, "path").is_empty() {
                return Err(malformed(&name(node), "sh:node of a property shape".into()));
            }
            logic.node.push(self.shape(m)?);
        }
        Ok(logic)
    }

    /// The shape `node` names: a node shape, or, with `sh:path`, a node shape of that one property.
    fn shape(&mut self, node: &Term) -> Result<NodeShape, ShapeError> {
        let id = name(node);
        if self.terms.graph.predicates_of_term(node).is_empty() {
            let what = "is referred to as a shape and declares nothing";
            return Err(malformed(&id, what.into()));
        }
        if self.stack.contains(node) {
            return Err(unsupported(&id, "a shape that refers to itself".into()));
        }
        self.built += 1;
        if self.stack.len() >= MAX_DEPTH || self.built > MAX_SHAPES {
            return Err(unsupported(&id, "that many nested shapes".into()));
        }
        self.stack.push(node.clone());
        let shape = self.node_shape(node, id);
        self.stack.pop();
        shape
    }

    fn node_shape(&mut self, node: &Term, id: String) -> Result<NodeShape, ShapeError> {
        let mut out = NodeShape {
            id,
            target_class: String::new(),
            target_subjects_of: None,
            closed: false,
            ignored_properties: Vec::new(),
            properties: Vec::new(),
            or: Vec::new(),
            not: None,
            allow_empty: None,
            logic: Logic {
                strict: true,
                ..Logic::default()
            },
        };
        let terms = self.terms;
        if !terms.all(node, "path").is_empty() {
            out.properties.push(self.property(node)?);
            return Ok(out);
        }
        terms.only(node, &[ANY, NODE], "node shape")?;
        let unset = out.clone();
        out.closed = terms.flag(node, "closed")?;
        if let Some(head) = terms.one(node, "ignoredProperties")? {
            for member in terms.list(node, head)? {
                let iri = Terms::iri_of(node, "ignoredProperties", member)?;
                out.ignored_properties.push(iri);
            }
        }
        for p in terms.all(node, "property") {
            if terms.all(p, "path").is_empty() {
                return Err(malformed(&name(p), "a property with no sh:path".into()));
            }
            out.properties.push(self.property(p)?);
        }
        out.logic = self.logic(node)?;
        out.logic.severity = Some(terms.severity(node)?);
        // every node conforms to a deactivated shape (SHACL §2.1.5), which has to be well formed all the same
        let off = terms.flag(node, "deactivated")?;
        Ok(if off { unset } else { out })
    }

    fn property(&mut self, node: &Term) -> Result<PropertyShape, ShapeError> {
        let terms = self.terms;
        terms.only(node, &[ANY, PROPERTY, VALUE_COMPONENTS], "property shape")?;
        let mut p = bare(path(terms, node)?);
        let unset = p.clone();
        p.qualified = self.qualified(node)?;
        p.severity = terms.severity(node)?;
        p.logic = self.logic(node)?;
        terms.values(node, &mut p)?;
        let off = terms.flag(node, "deactivated")?;
        Ok(if off { unset } else { p })
    }

    fn qualified(&mut self, node: &Term) -> Result<Option<Qualified>, ShapeError> {
        let min = self.terms.count(node, "qualifiedMinCount")?;
        let max = self.terms.count(node, "qualifiedMaxCount")?;
        match (self.terms.one(node, "qualifiedValueShape")?, min.or(max)) {
            (None, None) => Ok(None),
            (Some(inner), Some(_)) => Ok(Some(Qualified {
                shape: Box::new(self.shape(inner)?),
                min,
                max,
            })),
            _ => Err(malformed(
                &name(node),
                "sh:qualifiedValueShape and a qualified count go together".into(),
            )),
        }
    }

    /// One judged shape per target of `root`; a deactivated shape targets nothing.
    fn targets(&mut self, root: &Term, out: &mut Vec<NodeShape>) -> Result<(), ShapeError> {
        let terms = self.terms;
        let (classes, subjects) = targets_of(terms, root)?;
        let shape = self.shape(root)?;
        if terms.flag(root, "deactivated")? {
            return Ok(());
        }
        for class in classes {
            let mut s = shape.clone();
            s.target_class = class;
            out.push(s);
        }
        for predicate in subjects {
            let mut s = shape.clone();
            s.target_subjects_of = Some(predicate);
            out.push(s);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "shacl_rdf_tests.rs"]
mod tests;
