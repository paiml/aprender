//! `pv shape-check --shapes <shapes>` (PVSHACL-001 DX-3):
//! static closed-subset and W3C SHACL Appendix A pre-binding safety checker.
//!
//! Exit codes: `0` safe, `2` malformed syntax / invalid regex / I/O error, `3` refused construct.

use std::path::Path;

use provable_contracts::ontology::rdf::BlankAllocator;
use provable_contracts::ontology::shacl_merge::check_shapes_graph_dx3_and_meta;
use provable_contracts::ontology::shapes::parse_shapes_str;

use super::shacl_cli::{is_rdf_path, load_rdf_shapes, RdfCliError};

pub fn run(shapes: &Path) -> Result<(), Box<dyn std::error::Error>> {
    match check(shapes) {
        Ok(summary) => {
            println!("{summary}");
            Ok(())
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    }
}

fn check(shapes: &Path) -> Result<String, RdfCliError> {
    if !is_rdf_path(shapes) {
        return check_yaml(shapes);
    }
    let mut blanks = BlankAllocator::new();
    let (shapes_idx, shape_graph) = load_rdf_shapes(shapes, &mut blanks)?;
    if shape_graph.shapes.is_empty() && shape_graph.components.is_empty() {
        return Err(RdfCliError::Refused(format!(
            "{}: no SHACL shapes declared",
            shapes.display()
        )));
    }
    let summary = check_shapes_graph_dx3_and_meta(&shapes_idx, &shape_graph).map_err(|e| {
        if e.exit_code() == 3 {
            RdfCliError::Refused(e.to_string())
        } else {
            RdfCliError::Malformed(e.to_string())
        }
    })?;
    let af_suffix = if summary.af_rules_n > 0 {
        format!(
            ", {} AF rule(s) in {} stratum(a)",
            summary.af_rules_n, summary.af_strata_n
        )
    } else {
        String::new()
    };
    Ok(format!(
        "pv shape-check: OK ({} shape(s), {} SPARQL query(ies) verified, meta-shacl OK{af_suffix})",
        summary.shapes_n, summary.sparql_queries_n
    ))
}

fn check_yaml(shapes: &Path) -> Result<String, RdfCliError> {
    let text = std::fs::read_to_string(shapes)
        .map_err(|e| RdfCliError::Malformed(format!("{}: {e}", shapes.display())))?;
    let stem = shapes
        .file_stem()
        .map_or_else(|| "shapes".into(), |s| s.to_string_lossy());
    let parsed = parse_shapes_str(&stem, &text)
        .map_err(|e| RdfCliError::Malformed(format!("{}: {e}", shapes.display())))?;
    if parsed.is_empty() {
        return Err(RdfCliError::Refused(format!(
            "{}: no shape declared",
            shapes.display()
        )));
    }
    Ok(format!(
        "pv shape-check: OK (yaml, {} shape(s))",
        parsed.len()
    ))
}
