//! `pv shape-explain --shapes <shapes> [data]` (PVSHACL-001 DX-1):
//! print deterministic target resolution and SHACL-SPARQL BGP join plans.

use std::path::Path;

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{BlankAllocator, Term};
use provable_contracts::ontology::shacl_af::ast::CustomTarget;
use provable_contracts::ontology::shacl_af::eval::{
    resolve_all_focus_nodes, AfEvalBudget, AfEvalEnv, EffectiveIndex,
};
use provable_contracts::ontology::sparql::parse::{Expr, ParsedQuery, Pattern, Predicate};
use provable_contracts::ontology::sparql::plan::{explain_query, plan_bgp};

use super::shacl_cli::{
    compile_static_sparql_and_af, load_rdf_index, load_rdf_shapes, map_af_err, RdfCliError,
};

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
    // Evaluate ALL SPARQL and SHACL-AF static checks upfront so Refused(3) dominates Malformed(2).
    let compiled = compile_static_sparql_and_af(&shapes_idx, &shape_graph)?;
    let queries = compiled.queries;
    let parsed_queries = compiled.parsed_queries;
    let data_idx = data.map(|p| load_rdf_index(p, &mut blanks)).transpose()?;

    let mut out = String::new();
    let _ = writeln!(out, "SHAPES: {}", shape_graph.shapes.len());
    if let Some(ref d) = data_idx {
        let _ = writeln!(out, "DATA_TRIPLES: {}", d.len());
    }
    append_target_lines(
        &shape_graph,
        &shapes_idx,
        &compiled.doc,
        data_idx.as_ref(),
        &mut out,
    )?;

    if queries.is_empty() {
        let _ = writeln!(out, "(no SHACL-SPARQL queries)");
        return Ok(out);
    }

    for (q, parsed) in queries.iter().zip(&parsed_queries) {
        let _ = writeln!(out, "--- {} ({}) ---", q.owner, q.source_id);
        out.push_str(&explain_query(parsed, &q.prebound));
        if let Some(ref d) = data_idx {
            append_data_selectivity(parsed, &q.prebound, d, &mut out);
        }
    }
    Ok(out)
}

fn shape_has_custom_target(
    doc: &provable_contracts::ontology::shacl_af::ast::AfDocument,
    id: &Term,
) -> bool {
    doc.targets.iter().any(|ct| match ct {
        CustomTarget::NodeExprTarget { owning_shape, .. }
        | CustomTarget::SparqlTarget { owning_shape, .. }
        | CustomTarget::SparqlTargetType { owning_shape, .. } => owning_shape == id,
    })
}

fn append_target_lines(
    shape_graph: &provable_contracts::ontology::shacl_parse_rdf::RdfShapeGraph,
    shapes_idx: &TripleIndex,
    doc: &provable_contracts::ontology::shacl_af::ast::AfDocument,
    data_idx: Option<&TripleIndex>,
    out: &mut String,
) -> Result<(), RdfCliError> {
    use std::fmt::Write as _;
    let mut af_budget = AfEvalBudget::default();
    for (id, shape) in &shape_graph.shapes {
        if shape.deactivated {
            continue;
        }
        let has_custom = shape_has_custom_target(doc, id);
        if shape.targets.is_empty() && !has_custom {
            continue;
        }
        if let Some(d) = data_idx {
            let eff = EffectiveIndex::new(d);
            let env = AfEvalEnv {
                eff: &eff,
                shapes_idx,
                shapes: shape_graph,
                doc,
            };
            let n = resolve_all_focus_nodes(&env, id, &mut af_budget)
                .map_err(map_af_err)?
                .len();
            let _ = writeln!(out, "TARGET {id}: focus_nodes={n}");
        } else if has_custom && shape.targets.is_empty() {
            let _ = writeln!(out, "TARGET {id}: static (custom sh:target)");
        } else {
            let _ = writeln!(out, "TARGET {id}: static");
        }
    }
    Ok(())
}

fn collect_exists_bodies<'a>(expr: &'a Expr, out: &mut Vec<&'a [Pattern]>) {
    match expr {
        Expr::Var(_) | Expr::Term(_) | Expr::Aggregate { arg: None, .. } => {}
        Expr::Unary(_, e) | Expr::Cast { arg: e, .. } | Expr::Aggregate { arg: Some(e), .. } => {
            collect_exists_bodies(e, out);
        }
        Expr::Binary(_, l, r) => {
            collect_exists_bodies(l, out);
            collect_exists_bodies(r, out);
        }
        Expr::In { expr, list, .. } => {
            collect_exists_bodies(expr, out);
            for e in list {
                collect_exists_bodies(e, out);
            }
        }
        Expr::Builtin { args, .. } => {
            for e in args {
                collect_exists_bodies(e, out);
            }
        }
        Expr::Exists { body, .. } => out.push(body.as_slice()),
    }
}

fn bgp_selectivity(
    triples: &[provable_contracts::ontology::sparql::parse::TriplePattern],
    bound: &mut std::collections::BTreeSet<String>,
    data: &TripleIndex,
    out: &mut String,
) {
    use std::fmt::Write as _;

    let planned = plan_bgp(triples, bound);
    for pt in &planned {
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
        bound.extend(pt.newly_bound_vars.iter().cloned());
    }
}

fn exists_selectivity(
    expr: &Expr,
    bound: &std::collections::BTreeSet<String>,
    data: &TripleIndex,
    out: &mut String,
) {
    let mut ex = Vec::new();
    collect_exists_bodies(expr, &mut ex);
    for body in ex {
        walk_selectivity(body, &mut bound.clone(), data, out);
    }
}

fn union_selectivity(
    branches: &[Vec<Pattern>],
    bound: &mut std::collections::BTreeSet<String>,
    data: &TripleIndex,
    out: &mut String,
) {
    let mut common: Option<std::collections::BTreeSet<String>> = None;
    for branch in branches {
        let mut bset = bound.clone();
        walk_selectivity(branch, &mut bset, data, out);
        common = Some(match common {
            None => bset,
            Some(acc) => acc.intersection(&bset).cloned().collect(),
        });
    }
    if let Some(vars) = common {
        bound.extend(vars);
    }
}

fn walk_selectivity(
    pats: &[Pattern],
    bound: &mut std::collections::BTreeSet<String>,
    data: &TripleIndex,
    out: &mut String,
) {
    for pat in pats {
        match pat {
            Pattern::Bgp(triples) => bgp_selectivity(triples, bound, data, out),
            Pattern::Filter(expr) => exists_selectivity(expr, bound, data, out),
            Pattern::Optional(sub) => walk_selectivity(sub, &mut bound.clone(), data, out),
            Pattern::Union(branches) => union_selectivity(branches, bound, data, out),
            Pattern::Bind { expr, var } => {
                exists_selectivity(expr, bound, data, out);
                bound.insert(var.clone());
            }
            Pattern::Values { vars, .. } => bound.extend(vars.iter().cloned()),
            Pattern::Group(sub) => walk_selectivity(sub, bound, data, out),
        }
    }
}

fn append_data_selectivity(
    query: &ParsedQuery,
    prebound: &std::collections::BTreeSet<String>,
    data: &TripleIndex,
    out: &mut String,
) {
    let body = match query {
        ParsedQuery::Select(q) => q.body.as_slice(),
        ParsedQuery::Ask(q) => q.body.as_slice(),
    };
    walk_selectivity(body, &mut prebound.clone(), data, out);
}
