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
use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{BlankAllocator, Graph};
use provable_contracts::ontology::shacl_af::ast::{AfDocument, AfError, AuthorityPolicy};
use provable_contracts::ontology::shacl_af::eval::{
    eval_expression_constraints, resolve_all_focus_nodes, AfEvalBudget, AfEvalEnv, EffectiveIndex,
};
use provable_contracts::ontology::shacl_af::infer::{run_af_inference, InferMode, InferOutput};
use provable_contracts::ontology::shacl_af::parse::parse_af_document;
use provable_contracts::ontology::shacl_af::stratify::{stratify_af_program, StratifiedAfProgram};
use provable_contracts::ontology::shacl_parse_rdf::RdfShapeGraph;
use provable_contracts::ontology::shacl_rdf::shapes_from_graph;
use provable_contracts::ontology::shacl_report::{
    default_violation_message, Severity as RdfSeverity, ValidationReport, ValidationResult,
};
use provable_contracts::ontology::shacl_sparql_eval::validate_shacl_full;
use provable_contracts::ontology::shacl_unjudged::{unjudged_literal, unjudged_pair};
use provable_contracts::ontology::shapes::{
    parse_shapes_yaml_doc, to_turtle, validate, Report, ShapeError,
};
use provable_contracts::ontology::turtle_parse::Texts;

const SH_EXPRESSION_CONSTRAINT_COMPONENT: &str =
    "http://www.w3.org/ns/shacl#ExpressionConstraintComponent";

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

/// Arguments for [`run_infer`].
#[derive(Debug, Clone, Copy)]
pub struct InferArgs<'a> {
    pub shapes: &'a Path,
    pub data: &'a Path,
    pub single_pass: bool,
    pub out: Option<&'a Path>,
    pub combined_out: Option<&'a Path>,
    pub receipt: Option<&'a Path>,
    pub max_steps: Option<usize>,
    pub max_derived: Option<usize>,
    pub max_iterations: Option<usize>,
}

fn map_af_err(err: AfError) -> RdfCliError {
    if err.exit_code() == 3 {
        RdfCliError::Refused(err.to_string())
    } else {
        RdfCliError::Malformed(err.to_string())
    }
}

/// Run static SPARQL DX-3 checks and SHACL-AF parsing/stratification without short-circuiting,
/// guaranteeing `Refused(3)` strictly dominates `Malformed(2)` across both checks.
fn compile_static_sparql_and_af(
    shapes_idx: &TripleIndex,
    shape_graph: &RdfShapeGraph,
) -> Result<(AfDocument, StratifiedAfProgram), RdfCliError> {
    let sparql_err = extract_sparql_queries(shapes_idx, shape_graph)
        .and_then(|queries| check_all_sparql_queries(&queries).map(|_| ()))
        .err();
    let af_res = parse_af_document(shapes_idx)
        .and_then(|doc| {
            let program = stratify_af_program(&doc, shape_graph, &AuthorityPolicy::default())?;
            Ok((doc, program))
        })
        .map_err(map_af_err);

    let mut worst_code: i32 = 0;
    let mut messages = Vec::new();
    if let Some(err) = sparql_err {
        worst_code = worst_code.max(err.exit_code());
        messages.push(err.to_string());
    }
    match af_res {
        Ok(pair) if worst_code == 0 => Ok(pair),
        Ok(_) => {
            if worst_code == 3 {
                Err(RdfCliError::Refused(messages.join("; ")))
            } else {
                Err(RdfCliError::Malformed(messages.join("; ")))
            }
        }
        Err(af_err) => {
            worst_code = worst_code.max(af_err.exit_code());
            messages.push(af_err.to_string());
            if worst_code == 3 {
                Err(RdfCliError::Refused(messages.join("; ")))
            } else {
                Err(RdfCliError::Malformed(messages.join("; ")))
            }
        }
    }
}

fn build_af_budget(
    max_steps: Option<usize>,
    max_derived: Option<usize>,
    max_iterations: Option<usize>,
) -> Result<AfEvalBudget, RdfCliError> {
    let mut budget = AfEvalBudget::default();
    if let Some(v) = max_steps {
        if v == 0 {
            return Err(RdfCliError::Refused("--max-steps must be >= 1".into()));
        }
        budget.max_steps = v;
    }
    if let Some(v) = max_derived {
        if v == 0 {
            return Err(RdfCliError::Refused("--max-derived must be >= 1".into()));
        }
        budget.max_derived_triples = v;
    }
    if let Some(v) = max_iterations {
        if v == 0 {
            return Err(RdfCliError::Refused("--max-iterations must be >= 1".into()));
        }
        budget.max_iterations_per_stratum = v;
    }
    Ok(budget)
}

fn execute_infer(args: InferArgs<'_>) -> Result<InferOutput, RdfCliError> {
    let mut blanks = BlankAllocator::new();
    let (shapes_idx, shape_graph) = load_rdf_shapes(args.shapes, &mut blanks)?;
    if shape_graph.shapes.is_empty() && shape_graph.components.is_empty() {
        return Err(RdfCliError::Refused(format!(
            "{}: no SHACL shapes declared",
            args.shapes.display()
        )));
    }
    let (doc, program) = compile_static_sparql_and_af(&shapes_idx, &shape_graph)?;
    let mut budget = build_af_budget(args.max_steps, args.max_derived, args.max_iterations)?;
    let data_idx = load_rdf_index(args.data, &mut blanks)?;
    let mode = if args.single_pass {
        InferMode::SinglePass
    } else {
        InferMode::Fixpoint
    };
    run_af_inference(
        &data_idx,
        &shapes_idx,
        &shape_graph,
        &program,
        &doc,
        mode,
        &mut budget,
    )
    .map_err(map_af_err)
}

/// Execute SHACL-AF rules (`--single-pass` or `--fixpoint`) to derive canonical N-Triples
/// and optional combined N-Triples + deterministic SHA-256 JSON receipt.
///
/// Exit codes: `0` success; `2` malformed input or I/O error; `3` static refusal or budget exhaustion.
pub fn run_infer(args: InferArgs<'_>) -> Result<(), Box<dyn std::error::Error>> {
    let output = match execute_infer(args) {
        Ok(out) => out,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    };
    if let Some(dest) = args.out {
        if let Err(e) = std::fs::write(dest, &output.derived_ntriples) {
            eprintln!("error: {}: {e}", dest.display());
            std::process::exit(2);
        }
    } else {
        let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
        if let Err(e) = stdout
            .write_all(output.derived_ntriples.as_bytes())
            .and_then(|()| stdout.flush())
        {
            eprintln!("error: stdout: {e}");
            std::process::exit(2);
        }
    }
    if let Some(dest) = args.combined_out {
        if let Err(e) = std::fs::write(dest, &output.combined_ntriples) {
            eprintln!("error: {}: {e}", dest.display());
            std::process::exit(2);
        }
    }
    if let Some(dest) = args.receipt {
        let json = match serde_json::to_string_pretty(&output.receipt) {
            Ok(s) => format!("{s}\n"),
            Err(e) => {
                eprintln!("error: serialize receipt: {e}");
                std::process::exit(2);
            }
        };
        if let Err(e) = std::fs::write(dest, json) {
            eprintln!("error: {}: {e}", dest.display());
            std::process::exit(2);
        }
    }
    Ok(())
}

/// Unified `pv shacl validate` entry point.
///
/// When called with only `--shapes` and `--data` (no `--format`, `--w3c`, `--require-focus`,
/// `--strict-severity`, or `--af-infer`), preserves the exact legacy TSV/exit contract verified
/// by `shacl_validate.rs`. Otherwise evaluates via the full Core+SPARQL+AF engine with explicit
/// separation between pure W3C conformance (`--w3c`) and consumer policies (`--require-focus`,
/// `--strict-severity`, `--af-infer`).
#[allow(clippy::too_many_arguments)]
pub fn run_validate(
    shapes: &Path,
    data: &Path,
    format: Option<ShapeFormat>,
    w3c: bool,
    require_focus: bool,
    strict_severity: bool,
    af_infer: bool,
    af_single_pass: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if format.is_none()
        && !w3c
        && !require_focus
        && !strict_severity
        && !af_infer
        && !af_single_pass
    {
        return run(shapes, data);
    }
    let fmt = format.unwrap_or(ShapeFormat::Text);
    let (report, shape_count, focus_nodes_n) =
        match eval_full(shapes, data, af_infer || af_single_pass, af_single_pass) {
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

fn eval_full(
    shapes: &Path,
    data: &Path,
    af_infer: bool,
    af_single_pass: bool,
) -> Result<(ValidationReport, usize, usize), RdfCliError> {
    let mut blanks = BlankAllocator::new();
    let (shapes_idx, shape_graph) = load_rdf_shapes(shapes, &mut blanks)?;
    if shape_graph.shapes.is_empty() && shape_graph.components.is_empty() {
        return Err(RdfCliError::Refused(format!(
            "{}: no SHACL shapes declared",
            shapes.display()
        )));
    }
    let (doc, program) = compile_static_sparql_and_af(&shapes_idx, &shape_graph)?;
    let data_idx = load_rdf_index(data, &mut blanks)?;

    let mut budget = AfEvalBudget::default();
    let effective_idx = if af_infer {
        let mode = if af_single_pass {
            InferMode::SinglePass
        } else {
            InferMode::Fixpoint
        };
        let inferred = run_af_inference(
            &data_idx,
            &shapes_idx,
            &shape_graph,
            &program,
            &doc,
            mode,
            &mut budget,
        )
        .map_err(map_af_err)?;
        let mut eff = EffectiveIndex::new(&data_idx);
        for t in inferred.derived_triples {
            eff.insert_derived(t);
        }
        eff.to_triple_index()
    } else {
        data_idx
    };

    let mut report = validate_shacl_full(&effective_idx, &shapes_idx).map_err(|e| {
        if e.exit_code() == 3 {
            RdfCliError::Refused(e.to_string())
        } else {
            RdfCliError::Malformed(e.to_string())
        }
    })?;

    let eff = EffectiveIndex::new(&effective_idx);
    let env = AfEvalEnv {
        eff: &eff,
        shapes_idx: &shapes_idx,
        shapes: &shape_graph,
        doc: &doc,
    };

    if !doc.expr_constraints.is_empty() {
        let expr_violations = eval_expression_constraints(&env, &mut budget).map_err(map_af_err)?;
        for v in expr_violations {
            let severity = shape_graph
                .shapes
                .get(&v.shape_id)
                .map_or(RdfSeverity::Violation, |s| s.severity);
            let message = v.messages.into_iter().next().or_else(|| {
                Some(
                    "SHACL-AF sh:expression constraint did not evaluate to true^^xsd:boolean"
                        .into(),
                )
            });
            // ValidationReport::conforms() is dynamically `self.results.is_empty()` (no separate
            // mutable conforms flag), so pushing expression violations updates conformance directly.
            report.results.push(ValidationResult {
                focus_node: v.focus_node,
                result_path: None,
                value: None,
                source_shape: v.shape_id,
                source_constraint_component: SH_EXPRESSION_CONSTRAINT_COMPONENT.to_owned(),
                severity,
                message,
            });
        }
        report.results.sort();
        report.results.dedup();
    }

    let mut focus_nodes_n = 0usize;
    for s in shape_graph.shapes.values().filter(|s| !s.deactivated) {
        let has_custom_target = doc.targets.iter().any(|ct| match ct {
            provable_contracts::ontology::shacl_af::ast::CustomTarget::NodeExprTarget {
                owning_shape,
                ..
            }
            | provable_contracts::ontology::shacl_af::ast::CustomTarget::SparqlTarget {
                owning_shape,
                ..
            }
            | provable_contracts::ontology::shacl_af::ast::CustomTarget::SparqlTargetType {
                owning_shape,
                ..
            } => owning_shape == &s.id,
        });
        if !s.targets.is_empty() || has_custom_target {
            focus_nodes_n += resolve_all_focus_nodes(&env, &s.id, &mut budget)
                .map_err(map_af_err)?
                .len();
        }
    }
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
