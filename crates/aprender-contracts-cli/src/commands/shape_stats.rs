//! `pv shape-stats --shapes <shapes> <data>` (PVSHACL-001 DX-5):
//! run SHACL validation and emit deterministic [`ValidationStats`] JSON to stdout.

use std::path::Path;
use std::time::Instant;

use provable_contracts::ontology::rdf::BlankAllocator;
use provable_contracts::ontology::shacl_core_eval::validate_core;
use provable_contracts::ontology::sparql::check::check_sparql_source;
use provable_contracts::ontology::sparql::prebind::substitute_path;
use provable_contracts::ontology::stats::collect_stats;

use super::shacl_cli::{
    extract_sparql_queries, load_rdf_index, load_rdf_shapes, to_core_shapes, RdfCliError,
};

pub fn run(shapes: &Path, data: &Path) -> Result<(), Box<dyn std::error::Error>> {
    match compute_stats_json(shapes, data) {
        Ok(json) => {
            println!("{json}");
            Ok(())
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    }
}

fn compute_stats_json(shapes: &Path, data: &Path) -> Result<String, RdfCliError> {
    let mut blanks = BlankAllocator::new();
    let (shapes_idx, shape_graph) = load_rdf_shapes(shapes, &mut blanks)?;
    if shape_graph.shapes.is_empty() {
        return Err(RdfCliError::Refused(format!(
            "{}: no SHACL shapes declared",
            shapes.display()
        )));
    }
    for q in extract_sparql_queries(&shapes_idx, &shape_graph)? {
        let buf = q.path.as_ref().map(|p| substitute_path(&q.src, p));
        let src = buf.as_deref().unwrap_or(&q.src);
        if let Err(failure) = check_sparql_source(src, &q.prefixes, &q.prebound) {
            let msg = format!("{} ({}): {failure}", q.owner, q.source_id);
            return Err(if failure.exit_code == 3 {
                RdfCliError::Refused(msg)
            } else {
                RdfCliError::Malformed(msg)
            });
        }
    }
    let data_idx = load_rdf_index(data, &mut blanks)?;
    let core_shapes = to_core_shapes(&shape_graph);
    let started = Instant::now();
    let report = validate_core(&data_idx, &core_shapes)
        .map_err(|e| RdfCliError::Malformed(e.to_string()))?;
    let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let stats = collect_stats(&data_idx, &shape_graph, &report, elapsed_us);
    Ok(stats.to_json())
}
