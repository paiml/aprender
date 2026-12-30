//! `pv shape-stats --shapes <shapes> <data>` (PVSHACL-001 DX-5):
//! run SHACL validation and emit deterministic [`ValidationStats`] JSON to stdout.
//!
//! Fail-closed exit lattice: `0` conforms, `1` violation, `2` malformed, `3` refused / nothing judged.

use std::path::Path;
use std::time::Instant;

use provable_contracts::ontology::rdf::BlankAllocator;
use provable_contracts::ontology::shacl_core_eval::validate_core;
use provable_contracts::ontology::shacl_targets::resolve_targets;
use provable_contracts::ontology::stats::collect_stats;

use super::shacl_cli::{
    check_all_sparql_queries, extract_sparql_queries, has_active_sparql_or_components,
    load_rdf_index, load_rdf_shapes, to_core_shapes, RdfCliError,
};

pub fn run(shapes: &Path, data: &Path) -> Result<(), Box<dyn std::error::Error>> {
    match compute_stats(shapes, data) {
        Ok((json, conforms)) => {
            println!("{json}");
            if !conforms {
                std::process::exit(1);
            }
            Ok(())
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    }
}

fn compute_stats(shapes: &Path, data: &Path) -> Result<(String, bool), RdfCliError> {
    let mut blanks = BlankAllocator::new();
    let (shapes_idx, shape_graph) = load_rdf_shapes(shapes, &mut blanks)?;
    if shape_graph.shapes.is_empty() && shape_graph.components.is_empty() {
        return Err(RdfCliError::Refused(format!(
            "{}: no SHACL shapes declared",
            shapes.display()
        )));
    }
    let queries = extract_sparql_queries(&shapes_idx, &shape_graph)?;
    let _ = check_all_sparql_queries(&queries)?;
    if has_active_sparql_or_components(&shape_graph) {
        return Err(RdfCliError::Refused(
            "active sh:sparql / custom sh:ConstraintComponent evaluation is refused until full SHACL-SPARQL evaluator is wired"
                .into(),
        ));
    }
    let data_idx = load_rdf_index(data, &mut blanks)?;
    let core_shapes = to_core_shapes(&shapes_idx, &shape_graph);
    let started = Instant::now();
    let report = validate_core(&data_idx, &core_shapes)
        .map_err(|e| RdfCliError::Malformed(e.to_string()))?;
    let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let focus_nodes_n: usize = shape_graph
        .shapes
        .values()
        .filter(|s| !s.deactivated && !s.targets.is_empty())
        .map(|s| resolve_targets(&data_idx, &s.targets).len())
        .sum();
    if report.conforms() && data_idx.is_empty() && focus_nodes_n == 0 {
        return Err(RdfCliError::Refused(
            "nothing judged; empty data graph and no focus nodes".into(),
        ));
    }
    let stats = collect_stats(&data_idx, &shape_graph, &report, elapsed_us);
    Ok((stats.to_json(), stats.conforms))
}
