//! `pv shape-validate <data> --shapes <shapes> [--format text|nt|ttl|json]`:
//! judge an RDF data graph (`.ttl` or `.nt`) by SHACL shapes (`.ttl`, `.nt`, or `.yaml`).
//!
//! Fail-closed exit lattice:
//! - `0`: Conforms
//! - `1`: Violation (at least one `sh:Violation`)
//! - `2`: Malformed input / syntax / I/O / regex / recursion error
//! - `3`: Refused (DX-3 safety violation, unsupported construct, or nothing judged)

use std::path::Path;

use provable_contracts::ontology::ntriples;
use provable_contracts::ontology::rdf::{BlankAllocator, Graph, Term, RDF_TYPE};
use provable_contracts::ontology::shacl_core_eval::validate_core;
use provable_contracts::ontology::shacl_known::SH_NS;
use provable_contracts::ontology::shacl_report::{Severity, ValidationReport, ValidationResult};
use provable_contracts::ontology::shacl_targets::resolve_targets;
use provable_contracts::ontology::shapes::{
    expand, parse_shapes_str, validate, NodeShape, Report as YamlReport, Severity as YamlSeverity,
};
use provable_contracts::ontology::turtle_parse::Texts;

use crate::cli::ShapeFormat;

use super::rdf_file;
use super::shacl_cli::{
    check_all_sparql_queries, extract_sparql_queries, has_active_sparql_or_components, is_rdf_path,
    load_rdf_index, load_rdf_shapes, to_core_shapes, RdfCliError,
};

pub fn run(
    data: &Path,
    shapes: &Path,
    format: ShapeFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    if is_rdf_path(shapes) {
        run_rdf(data, shapes, format)
    } else {
        run_yaml(data, shapes, format)
    }
}

fn run_rdf(
    data: &Path,
    shapes: &Path,
    format: ShapeFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    let (report, shape_count, focus_nodes_n, data_empty) = match eval_rdf(data, shapes) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    };
    // Decide final exit code BEFORE emitting stdout so we never print `conforms` / exit_code 0 on exit 3.
    if report.conforms() && data_empty && focus_nodes_n == 0 {
        eprintln!("error: nothing judged; empty data graph and no focus nodes");
        std::process::exit(3);
    }
    emit_report(&report, shape_count, focus_nodes_n, format);
    if !report.conforms() {
        std::process::exit(1);
    }
    Ok(())
}

fn eval_rdf(
    data: &Path,
    shapes: &Path,
) -> Result<(ValidationReport, usize, usize, bool), RdfCliError> {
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
    let report = validate_core(&data_idx, &core_shapes)
        .map_err(|e| RdfCliError::Malformed(e.to_string()))?;
    let focus_nodes_n: usize = shape_graph
        .shapes
        .values()
        .filter(|s| !s.deactivated && !s.targets.is_empty())
        .map(|s| resolve_targets(&data_idx, &s.targets).len())
        .sum();
    Ok((
        report,
        shape_graph.shapes.len(),
        focus_nodes_n,
        data_idx.is_empty(),
    ))
}

fn emit_report(
    report: &ValidationReport,
    shape_count: usize,
    focus_nodes_n: usize,
    format: ShapeFormat,
) {
    match format {
        ShapeFormat::Text => {
            for r in &report.results {
                let msg = r
                    .message
                    .as_deref()
                    .unwrap_or(&r.source_constraint_component);
                println!(
                    "{:?} {} {}: {msg}",
                    r.severity, r.source_shape, r.focus_node
                );
            }
            let violations = report
                .results
                .iter()
                .filter(|r| r.severity == Severity::Violation)
                .count();
            let warnings = report
                .results
                .iter()
                .filter(|r| r.severity == Severity::Warning)
                .count();
            let verdict = if report.conforms() {
                "conforms"
            } else {
                "refused"
            };
            println!(
                "pv shape-validate: {verdict}: {shape_count} shape(s), {focus_nodes_n} focus node(s), {violations} violation(s), {warnings} warning(s)"
            );
        }
        ShapeFormat::Nt => print!("{}", report.to_ntriples()),
        ShapeFormat::Ttl => print!("{}", report.to_turtle()),
        ShapeFormat::Json => println!("{}", report.to_json()),
    }
}

fn run_yaml(
    data: &Path,
    shapes: &Path,
    format: ShapeFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    let (graph, shapes) = match load_yaml(data, shapes) {
        Ok(inputs) => inputs,
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    };
    let report = validate(&graph, &shapes);
    let empty: Vec<&str> = shapes
        .iter()
        .filter(|s| s.allow_empty.is_none())
        .filter(|s| validate(&graph, std::slice::from_ref(*s)).focus_nodes_n == 0)
        .map(|s| s.id.as_str())
        .collect();
    // Decide final exit code BEFORE emitting stdout so we never print `conforms` / exit_code 0 on exit 3.
    if report.conforms() && (report.focus_nodes_n == 0 || !empty.is_empty()) {
        eprintln!(
            "error: nothing judged; no focus node for: {}",
            empty.join(", ")
        );
        std::process::exit(3);
    }
    if format == ShapeFormat::Text {
        for r in &report.results {
            println!("{:?} {} {}: {}", r.severity, r.shape, r.focus, r.message);
        }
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
    } else {
        let converted = yaml_report_to_shacl(&report);
        emit_report(&converted, shapes.len(), report.focus_nodes_n, format);
    }
    if !report.conforms() {
        std::process::exit(1);
    }
    Ok(())
}

fn yaml_component_iri(short: &str) -> String {
    if short.contains("://") || short.starts_with("urn:") {
        return short.to_owned();
    }
    if short.ends_with("ConstraintComponent") {
        return format!("{SH_NS}{short}");
    }
    let mut chars = short.chars();
    let capitalized = match chars.next() {
        Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
        None => String::new(),
    };
    format!("{SH_NS}{capitalized}ConstraintComponent")
}

fn yaml_shape_term(shape: &str) -> Term {
    if shape.contains("://") || shape.starts_with("urn:") {
        Term::iri(shape)
    } else {
        Term::iri(format!("urn:pv:shape:{shape}"))
    }
}

fn yaml_path_term(path: &str) -> Term {
    if path.chars().any(char::is_whitespace) {
        let joined = path.split_whitespace().collect::<Vec<_>>().join("/");
        Term::iri(format!("urn:pv:path:{joined}"))
    } else if path.contains("://") || path.starts_with("urn:") {
        Term::iri(path)
    } else {
        Term::iri(format!("urn:pv:path:{path}"))
    }
}

fn yaml_focus_term(focus: &str) -> Term {
    if let Some(id) = focus
        .strip_prefix("_:b")
        .and_then(|s| s.parse::<u32>().ok())
    {
        Term::Blank(id)
    } else {
        Term::iri(focus)
    }
}

fn yaml_report_to_shacl(report: &YamlReport) -> ValidationReport {
    let mut out = ValidationReport {
        results: report
            .results
            .iter()
            .map(|r| ValidationResult {
                focus_node: yaml_focus_term(&r.focus),
                result_path: r.path.as_deref().map(yaml_path_term),
                value: None,
                source_shape: yaml_shape_term(&r.shape),
                source_constraint_component: yaml_component_iri(r.component),
                severity: match r.severity {
                    YamlSeverity::Violation => Severity::Violation,
                    YamlSeverity::Warning => Severity::Warning,
                    YamlSeverity::Info => Severity::Info,
                },
                message: Some(r.message.clone()),
            })
            .collect(),
    };
    out.canonicalize();
    out
}

fn load_yaml(data: &Path, shapes: &Path) -> Result<(Graph, Vec<NodeShape>), String> {
    let read =
        |path: &Path| std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()));
    let graph = if data
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|e| e.eq_ignore_ascii_case("ttl"))
    {
        let mut blanks = BlankAllocator::new();
        rdf_file::read_any_case(data, Texts::Any, &mut blanks)?.0
    } else {
        ntriples::parse(&read(data)?).map_err(|e| format!("{}: {e}", data.display()))?
    };
    let named = |e: &dyn std::fmt::Display| format!("{}: {e}", shapes.display());
    let stem = shapes
        .file_stem()
        .map_or_else(|| "shapes".into(), |s| s.to_string_lossy());
    let parsed = parse_shapes_str(&stem, &read(shapes)?).map_err(|e| named(&e))?;
    if let Some(shape) = parsed.iter().find(|s| uses_resolves(s)) {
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
