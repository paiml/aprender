//! `pv shape-explain --shapes <shapes> [data]` (PVSHACL-001 DX-1):
//! print deterministic target resolution and SHACL-SPARQL BGP join plans.

use std::path::Path;

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{BlankAllocator, Term};
use provable_contracts::ontology::shacl_targets::resolve_targets;
use provable_contracts::ontology::sparql::check::check_sparql_source;
use provable_contracts::ontology::sparql::parse::{ParsedQuery, Pattern, Predicate};
use provable_contracts::ontology::sparql::plan::{explain_query, plan_bgp};
use provable_contracts::ontology::sparql::prebind::substitute_path;

use super::shacl_cli::{extract_sparql_queries, load_rdf_index, load_rdf_shapes, RdfCliError};

pub fn run(shapes: &Path, data: Option<&Path>) -> Result<(), Box<dyn std::error::Error>> {
    match explain(shapes, data) {
        Ok(output) => {
            print!("{output}");
            Ok(())
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    }
}

fn explain(shapes: &Path, data: Option<&Path>) -> Result<String, RdfCliError> {
    use std::fmt::Write as _;

    let mut blanks = BlankAllocator::new();
    let (shapes_idx, shape_graph) = load_rdf_shapes(shapes, &mut blanks)?;
    if shape_graph.shapes.is_empty() && shape_graph.components.is_empty() {
        return Err(RdfCliError::Refused(format!(
            "{}: no SHACL shapes declared",
            shapes.display()
        )));
    }
    let data_idx = data.map(|p| load_rdf_index(p, &mut blanks)).transpose()?;

    let mut out = String::new();
    let _ = writeln!(out, "SHAPES: {}", shape_graph.shapes.len());
    if let Some(ref d) = data_idx {
        let _ = writeln!(out, "DATA_TRIPLES: {}", d.len());
    }
    for (id, shape) in &shape_graph.shapes {
        if shape.deactivated || shape.targets.is_empty() {
            continue;
        }
        match &data_idx {
            Some(d) => {
                let n = resolve_targets(d, &shape.targets).len();
                let _ = writeln!(out, "TARGET {id}: focus_nodes={n}");
            }
            None => {
                let _ = writeln!(out, "TARGET {id}: static");
            }
        }
    }

    let queries = extract_sparql_queries(&shapes_idx, &shape_graph)?;
    if queries.is_empty() {
        let _ = writeln!(out, "(no SHACL-SPARQL queries)");
        return Ok(out);
    }

    for q in queries {
        let buf = q.path.as_ref().map(|p| substitute_path(&q.src, p));
        let src = buf.as_deref().unwrap_or(&q.src);
        let parsed = check_sparql_source(src, &q.prefixes, &q.prebound).map_err(|f| {
            let msg = format!("{} ({}): {f}", q.owner, q.source_id);
            if f.exit_code == 3 {
                RdfCliError::Refused(msg)
            } else {
                RdfCliError::Malformed(msg)
            }
        })?;
        let _ = writeln!(out, "--- {} ({}) ---", q.owner, q.source_id);
        out.push_str(&explain_query(&parsed, &q.prebound));
        if let Some(ref d) = data_idx {
            append_data_selectivity(&parsed, &q.prebound, d, &mut out);
        }
    }
    Ok(out)
}

fn append_data_selectivity(
    query: &ParsedQuery,
    prebound: &std::collections::BTreeSet<String>,
    data: &TripleIndex,
    out: &mut String,
) {
    use std::fmt::Write as _;

    let body = match query {
        ParsedQuery::Select(q) => q.body.as_slice(),
        ParsedQuery::Ask(q) => q.body.as_slice(),
    };
    for pat in body {
        if let Pattern::Bgp(triples) = pat {
            let planned = plan_bgp(triples, prebound);
            for pt in planned {
                let card = match &triples[pt.original_index].predicate {
                    Predicate::Iri(iri) => {
                        let p = Term::iri(iri.as_str());
                        data.match_pattern(None, Some(&p), None).len()
                    }
                    _ => data.len(),
                };
                let _ = writeln!(
                    out,
                    "  DATA_CARDINALITY #{} [{}]: {card} triple(s)",
                    pt.original_index,
                    pt.access.label()
                );
            }
        }
    }
}
