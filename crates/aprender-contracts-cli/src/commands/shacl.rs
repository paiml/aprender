//! `pv shacl validate --shapes S --data D` (aprender#8039): judge RDF data by SHACL shapes read from RDF. Both
//! are Turtle (`.ttl`) or N-Triples (`.nt`), one file each: of several Apache Jena reads only the last.
//!
//! Exit codes: 0 conforms; 1 does not (one line per result on stdout: severity, focus node, path, component,
//! message, shape, separated by tabs; a result of any severity counts); 2 not judged, a file that can not be read
//! or parsed, or data with a literal that is not judged; 3 nothing judged (no focus node in the whole run, or a shape
//! that is refused). Only 0 is a pass.

use std::io::Write;
use std::path::Path;

use provable_contracts::lint::shapes_gate::target_class_map;
use provable_contracts::ontology::rdf::{BlankAllocator, Graph};
use provable_contracts::ontology::shacl_rdf::shapes_from_graph;
use provable_contracts::ontology::shacl_report::{
    default_violation_message, Severity as RdfSeverity, ValidationReport,
};
use provable_contracts::ontology::shacl_sparql_eval::validate_shacl_full;
use provable_contracts::ontology::shacl_targets::resolve_targets;
use provable_contracts::ontology::shacl_unjudged::{unjudged_literal, unjudged_pair};
use provable_contracts::ontology::shapes::{
    parse_shapes_yaml_doc, to_turtle, validate, Report, ShapeError,
};
use provable_contracts::ontology::turtle_parse::Texts;

use crate::cli::ShapeFormat;

use super::rdf_file;
use super::shacl_cli::{
    check_all_sparql_queries, extract_sparql_queries, load_rdf_index, load_rdf_shapes, RdfCliError,
};

/// Why there is no verdict: the exit code and what to say.
type Refused = (i32, String);

pub fn run(shapes: &Path, data: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let code = match judge(shapes, data).and_then(|report| print(&report)) {
        Ok(code) => code,
        Err((code, message)) => {
            eprintln!("error: {message}");
            code
        }
    };
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

/// Unified `pv shacl validate` entry point.
///
/// When called with only `--shapes` and `--data` (no `--format`, `--w3c`, `--require-focus`, or
/// `--strict-severity`), preserves the exact legacy TSV/exit contract verified by `shacl_validate.rs`.
/// Otherwise evaluates via the full Core+SPARQL engine (`validate_shacl_full`) with explicit
/// separation between pure W3C conformance (`--w3c`) and consumer policies (`--require-focus`,
/// `--strict-severity`).
pub fn run_validate(
    shapes: &Path,
    data: &Path,
    format: Option<ShapeFormat>,
    w3c: bool,
    require_focus: bool,
    strict_severity: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if format.is_none() && !w3c && !require_focus && !strict_severity {
        return run(shapes, data);
    }
    let fmt = format.unwrap_or(ShapeFormat::Text);
    let (report, shape_count, focus_nodes_n) = match eval_full(shapes, data) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    };
    let enforce_focus = !w3c || require_focus;
    if enforce_focus && focus_nodes_n == 0 {
        eprintln!("error: nothing judged; no shape has a focus node");
        std::process::exit(3);
    }
    if let Err(err) = emit_full_report(&report, shape_count, focus_nodes_n, fmt, strict_severity) {
        eprintln!("error: stdout: {err}");
        std::process::exit(2);
    }
    let code = i32::from(report.exit_code(strict_severity));
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

fn eval_full(shapes: &Path, data: &Path) -> Result<(ValidationReport, usize, usize), RdfCliError> {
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
    let data_idx = load_rdf_index(data, &mut blanks)?;
    let report = validate_shacl_full(&data_idx, &shapes_idx).map_err(|e| {
        if e.exit_code() == 3 {
            RdfCliError::Refused(e.to_string())
        } else {
            RdfCliError::Malformed(e.to_string())
        }
    })?;
    let focus_nodes_n: usize = shape_graph
        .shapes
        .values()
        .filter(|s| !s.deactivated && !s.targets.is_empty())
        .map(|s| resolve_targets(&data_idx, &s.targets).len())
        .sum();
    Ok((report, shape_graph.shapes.len(), focus_nodes_n))
}

fn emit_full_report(
    report: &ValidationReport,
    shape_count: usize,
    focus_nodes_n: usize,
    format: ShapeFormat,
    strict_severity: bool,
) -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    match format {
        ShapeFormat::Text => {
            for r in &report.results {
                let msg = default_violation_message(r);
                writeln!(
                    out,
                    "{:?} {} {}: {msg}",
                    r.severity, r.source_shape, r.focus_node
                )?;
            }
            let violations = report
                .results
                .iter()
                .filter(|r| r.severity == RdfSeverity::Violation)
                .count();
            let warnings = report
                .results
                .iter()
                .filter(|r| r.severity == RdfSeverity::Warning)
                .count();
            let infos = report
                .results
                .iter()
                .filter(|r| r.severity == RdfSeverity::Info)
                .count();
            let verdict = if report.exit_code(strict_severity) == 0 {
                "conforms"
            } else {
                "non-conforming"
            };
            writeln!(
                out,
                "pv shacl validate: {verdict}: {shape_count} shape(s), {focus_nodes_n} focus node(s), {violations} violation(s), {warnings} warning(s), {infos} info(s)"
            )?;
        }
        ShapeFormat::Nt => out.write_all(report.to_ntriples().as_bytes())?,
        ShapeFormat::Ttl => out.write_all(report.to_turtle().as_bytes())?,
        ShapeFormat::Json => writeln!(out, "{}", report.to_json_with_policy(strict_severity))?,
        ShapeFormat::Sarif => writeln!(out, "{}", report.to_sarif())?,
    }
    out.flush()
}

/// One-way converter from legacy YAML contract/shape blocks to lossless W3C SHACL Turtle (`.ttl`).
///
/// Exit codes: `0` converted; `2` unreadable or malformed YAML/shape; `3` unsupported construct or zero shapes.
pub fn run_convert(input: &Path, out: Option<&Path>) -> Result<(), Box<dyn std::error::Error>> {
    let raw = match std::fs::read_to_string(input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {}: {e}", input.display());
            std::process::exit(2);
        }
    };
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("shape");
    let targets = input.parent().map(target_class_map).unwrap_or_default();
    let shapes = match parse_shapes_yaml_doc(stem, &raw, &targets) {
        Ok(s) => s,
        Err(e @ ShapeError::Unsupported { .. }) => {
            eprintln!("error: {}: {e}", input.display());
            std::process::exit(3);
        }
        Err(e) => {
            eprintln!("error: {}: {e}", input.display());
            std::process::exit(2);
        }
    };
    if shapes.is_empty() {
        eprintln!("error: {}: no SHACL shapes declared", input.display());
        std::process::exit(3);
    }
    let ttl = to_turtle(&shapes);
    if let Some(dest) = out {
        if let Err(e) = std::fs::write(dest, &ttl) {
            eprintln!("error: {}: {e}", dest.display());
            std::process::exit(2);
        }
    } else {
        let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
        if let Err(e) = stdout
            .write_all(ttl.as_bytes())
            .and_then(|()| stdout.flush())
        {
            eprintln!("error: stdout: {e}");
            std::process::exit(2);
        }
    }
    Ok(())
}

fn judge(shapes: &Path, data: &Path) -> Result<Report, Refused> {
    let mut blanks = BlankAllocator::new();
    let shapes_graph = load(shapes, &mut blanks)?;
    let data_graph = load(data, &mut blanks)?;
    if let Some(literal) = unjudged_literal(&data_graph) {
        let why =
            "white space round a value that is no string, NaN, a negative zero, a long year, over 9 digits of a second, or a datatype that is not read";
        return Err((
            2,
            format!("the data literal {literal} is not judged: {why}"),
        ));
    }
    let shapes = shapes_from_graph(&shapes_graph).map_err(|e| (3, e.to_string()))?;
    if let Some(literal) = unjudged_pair(&shapes_graph, &data_graph) {
        let why = "sh:lessThan orders numbers, strings, booleans, and dates and dateTimes that all name a time zone or all name none";
        return Err((
            2,
            format!("the data literal {literal} is not judged: {why}"),
        ));
    }
    let report = validate(&data_graph, &shapes);
    if report.focus_nodes_n == 0 {
        return Err((3, "nothing judged; no shape has a focus node".into()));
    }
    Ok(report)
}

/// A text that is not valid for its datatype is read: `sh:datatype` judges it.
fn load(path: &Path, blanks: &mut BlankAllocator) -> Result<Graph, Refused> {
    let read = rdf_file::read(path, Texts::Any, blanks);
    read.map(|(graph, _)| graph).map_err(|why| (2, why))
}

/// One field of a result line: no tab or line break survives in it.
fn field(text: &str) -> String {
    text.replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

/// The results on stdout; 0 or 1. A report that can not be written is not a verdict.
fn print(report: &Report) -> Result<i32, Refused> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let written = report
        .results
        .iter()
        .try_for_each(|r| {
            writeln!(
                out,
                "{:?}\t{}\t{}\t{}\t{}\t{}",
                r.severity,
                field(&r.focus),
                field(r.path.as_deref().unwrap_or("-")),
                r.component,
                field(&r.message),
                field(&r.shape)
            )
        })
        .and_then(|()| out.flush());
    written.map_err(|e| (2, format!("stdout: {e}")))?;
    Ok(i32::from(!report.results.is_empty()))
}
