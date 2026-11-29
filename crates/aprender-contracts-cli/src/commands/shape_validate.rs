//! `pv shape-validate <data.nt> --shapes <shapes.yaml>` (aprender#7561): judge an N-Triples data graph by shapes
//! written in the contract YAML dialect.
//!
//! Exit codes: 0 conforms, 1 at least one `Violation`, 2 an input that could not be judged (unreadable file,
//! malformed data, a shape the validator refuses), 3 nothing was judged (no focus node, or a shape without
//! `allowEmpty` targets none). Only 0 is a pass.

use std::path::Path;

use provable_contracts::ontology::ntriples;
use provable_contracts::ontology::rdf::{Graph, RDF_TYPE};
use provable_contracts::ontology::shapes::{expand, parse_shapes_str, validate, NodeShape};

pub fn run(data: &Path, shapes: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let (graph, shapes) = match load(data, shapes) {
        Ok(inputs) => inputs,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };
    let report = validate(&graph, &shapes);
    for r in &report.results {
        println!("{:?} {} {}: {}", r.severity, r.shape, r.focus, r.message);
    }
    let empty: Vec<&str> = shapes
        .iter()
        .filter(|s| s.allow_empty.is_none())
        .filter(|s| validate(&graph, std::slice::from_ref(*s)).focus_nodes_n == 0)
        .map(|s| s.id.as_str())
        .collect();
    let verdict = if report.conforms() {
        "conforms"
    } else {
        "refused"
    };
    println!(
        "pv shape-validate: {verdict}: {} shape(s), {} focus node(s), {} violation(s), {} warning(s)",
        shapes.len(),
        report.focus_nodes_n,
        report.violations(),
        report.warnings()
    );
    if !report.conforms() {
        std::process::exit(1);
    }
    if report.focus_nodes_n == 0 || !empty.is_empty() {
        eprintln!(
            "error: nothing judged; no focus node for: {}",
            empty.join(", ")
        );
        std::process::exit(3);
    }
    Ok(())
}

fn load(data: &Path, shapes: &Path) -> Result<(Graph, Vec<NodeShape>), String> {
    let read =
        |path: &Path| std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()));
    let graph = ntriples::parse(&read(data)?).map_err(|e| format!("{}: {e}", data.display()))?;
    let named = |e: &dyn std::fmt::Display| format!("{}: {e}", shapes.display());
    let stem = shapes
        .file_stem()
        .map_or_else(|| "shapes".into(), |s| s.to_string_lossy());
    let parsed = parse_shapes_str(&stem, &read(shapes)?).map_err(|e| named(&e))?;
    if let Some(shape) = parsed.iter().find(|s| uses_resolves(s)) {
        // `resolves:` is checked by the extractor, never by the validator.
        let id = &shape.id;
        return Err(named(&format!(
            "shape {id} uses `resolves`, which is not checked here"
        )));
    }
    if let Some(iri) = unnameable(&graph) {
        return Err(format!("{}: no shape can name <{iri}>", data.display()));
    }
    if parsed.is_empty() {
        return Err(named(&"no shape declared"));
    }
    Ok((graph, parsed))
}

fn uses_resolves(shape: &NodeShape) -> bool {
    shape
        .properties
        .iter()
        .any(|p| p.resolves.is_some() || p.node.as_deref().is_some_and(uses_resolves))
}

/// A predicate or class the shapes dialect cannot write: it keeps only `http(s)` IRIs as written and reads any
/// other `p:name` as a vocabulary prefix, so a constraint on such a term would see no values and pass.
fn unnameable(graph: &Graph) -> Option<&str> {
    graph
        .iter()
        .flat_map(|t| {
            let class = t.object.as_iri().filter(|_| t.predicate == RDF_TYPE);
            [Some(t.predicate.as_str()), class]
        })
        .flatten()
        .find(|iri| expand(iri) != *iri)
}
