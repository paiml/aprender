//! `pv shape-check --shapes <shapes>` (PVSHACL-001 DX-3):
//! static closed-subset and W3C SHACL Appendix A pre-binding safety checker.
//!
//! Exit codes: `0` safe, `2` malformed syntax / invalid regex / I/O error, `3` refused construct.

use std::path::Path;

use provable_contracts::ontology::rdf::BlankAllocator;
use provable_contracts::ontology::shacl_parse_rdf::CoreConstraint;
use provable_contracts::ontology::shapes::parse_shapes_str;
use provable_contracts::ontology::sparql::check::check_sparql_source;
use provable_contracts::ontology::sparql::prebind::substitute_path;
use regex::RegexBuilder;

use super::shacl_cli::{extract_sparql_queries, is_rdf_path, load_rdf_shapes, RdfCliError};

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
    for shape in shape_graph.shapes.values() {
        for c in &shape.constraints {
            if let CoreConstraint::Pattern { pattern, flags } = c {
                validate_regex(pattern, flags.as_deref())?;
            }
        }
    }
    let queries = extract_sparql_queries(&shapes_idx, &shape_graph)?;
    let mut worst_code: u8 = 0;
    let mut messages = Vec::new();
    for q in &queries {
        let buf = q.path.as_ref().map(|p| substitute_path(&q.src, p));
        let src = buf.as_deref().unwrap_or(&q.src);
        if let Err(failure) = check_sparql_source(src, &q.prefixes, &q.prebound) {
            worst_code = worst_code.max(failure.exit_code);
            messages.push(format!("{} ({}): {failure}", q.owner, q.source_id));
        }
    }
    if worst_code != 0 {
        let detail = messages.join("; ");
        return Err(if worst_code == 3 {
            RdfCliError::Refused(detail)
        } else {
            RdfCliError::Malformed(detail)
        });
    }
    Ok(format!(
        "pv shape-check: OK ({} shape(s), {} SPARQL query(ies) verified)",
        shape_graph.shapes.len(),
        queries.len()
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

fn validate_regex(pattern: &str, flags: Option<&str>) -> Result<(), RdfCliError> {
    let mut builder = RegexBuilder::new(pattern);
    if let Some(fl) = flags {
        for ch in fl.chars() {
            match ch {
                'i' => {
                    builder.case_insensitive(true);
                }
                'm' => {
                    builder.multi_line(true);
                }
                's' => {
                    builder.dot_matches_new_line(true);
                }
                'x' => {
                    builder.ignore_whitespace(true);
                }
                other => {
                    return Err(RdfCliError::Malformed(format!(
                        "unsupported sh:flags character `{other}`"
                    )));
                }
            }
        }
    }
    builder
        .build()
        .map(|_| ())
        .map_err(|e| RdfCliError::Malformed(format!("invalid sh:pattern `{pattern}`: {e}")))
}
