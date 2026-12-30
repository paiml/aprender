//! PVSHACL-001 C4a (#10091, #8039) — deterministic SPARQL 1.1 BGP join planner and DX-1 explain.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use serde::Serialize;

use crate::ontology::sparql::parse::{
    Expr, ParsedQuery, Pattern, Predicate, TermOrVar, TriplePattern,
};

/// Physical index access path chosen for a triple pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum IndexAccess {
    Spo,
    Pos,
    Osp,
    #[serde(rename = "SCAN")]
    FullScan,
}

impl IndexAccess {
    /// Deterministic DX-1 index label (`SPO`, `POS`, `OSP`, `SCAN`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Spo => "SPO",
            Self::Pos => "POS",
            Self::Osp => "OSP",
            Self::FullScan => "SCAN",
        }
    }
}

/// One triple pattern placed into a deterministic BGP join order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlannedTriple {
    pub original_index: usize,
    pub access: IndexAccess,
    pub estimated_cost: u32,
    pub bound_vars_before: Vec<String>,
    pub newly_bound_vars: Vec<String>,
}

fn score_triple(tp: &TriplePattern, bound: &BTreeSet<String>) -> (IndexAccess, u32) {
    let s = !matches!(&tp.subject, TermOrVar::Var(v) if !bound.contains(v));
    let p = !matches!(&tp.predicate, Predicate::Var(v) if !bound.contains(v));
    let o = !matches!(&tp.object, TermOrVar::Var(v) if !bound.contains(v));
    let (access, base) = match (s, p, o) {
        (true, true, true) => (IndexAccess::Spo, 1),
        (true, true, false) => (IndexAccess::Spo, 5),
        (false, true, true) => (IndexAccess::Pos, 5),
        (true, false, true) => (IndexAccess::Osp, 8),
        (true, false, false) => (IndexAccess::Spo, 20),
        (false, false, true) => (IndexAccess::Osp, 25),
        (false, true, false) => (IndexAccess::Pos, 40),
        (false, false, false) => (IndexAccess::FullScan, 100),
    };
    let penalty = if matches!(tp.predicate, Predicate::Iri(_) | Predicate::Var(_)) {
        0
    } else {
        10
    };
    (access, base + penalty)
}

fn newly_bound(tp: &TriplePattern, bound: &BTreeSet<String>) -> Vec<String> {
    let mut vars = BTreeSet::new();
    let tv = |t: &TermOrVar| match t {
        TermOrVar::Var(v) if !bound.contains(v) => Some(v.clone()),
        _ => None,
    };
    vars.extend(tv(&tp.subject));
    if let Predicate::Var(v) = &tp.predicate {
        if !bound.contains(v) {
            vars.insert(v.clone());
        }
    }
    vars.extend(tv(&tp.object));
    vars.into_iter().collect()
}

/// Greedily order a BGP by selectivity, tie-breaking deterministically by `original_index`.
#[must_use]
pub fn plan_bgp(
    triples: &[TriplePattern],
    initially_bound: &BTreeSet<String>,
) -> Vec<PlannedTriple> {
    let (mut bound, mut used) = (initially_bound.clone(), vec![false; triples.len()]);
    let mut out = Vec::with_capacity(triples.len());
    for _ in 0..triples.len() {
        let best = triples
            .iter()
            .enumerate()
            .filter(|(i, _)| !used[*i])
            .map(|(i, tp)| (i, score_triple(tp, &bound)))
            .min_by_key(|&(i, (_, cost))| (cost, i));
        let Some((idx, (access, estimated_cost))) = best else {
            break;
        };
        used[idx] = true;
        let bound_vars_before = bound.iter().cloned().collect();
        let newly_bound_vars = newly_bound(&triples[idx], &bound);
        bound.extend(newly_bound_vars.iter().cloned());
        out.push(PlannedTriple {
            original_index: idx,
            access,
            estimated_cost,
            bound_vars_before,
            newly_bound_vars,
        });
    }
    out
}

#[derive(Serialize)]
struct QueryPlan {
    kind: &'static str,
    prebound: Vec<String>,
    steps: Vec<PlanNode>,
}

#[derive(Serialize)]
struct PlanNode {
    op: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    triples: Vec<PlannedTriple>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    children: Vec<PlanNode>,
}

fn node(op: &'static str, children: Vec<PlanNode>) -> PlanNode {
    PlanNode {
        op,
        triples: Vec::new(),
        children,
    }
}

fn collect_exists<'a>(expr: &'a Expr, out: &mut Vec<(&'static str, &'a [Pattern])>) {
    match expr {
        Expr::Var(_) | Expr::Term(_) | Expr::Aggregate { arg: None, .. } => {}
        Expr::Unary(_, e) | Expr::Cast { arg: e, .. } | Expr::Aggregate { arg: Some(e), .. } => {
            collect_exists(e, out);
        }
        Expr::Binary(_, l, r) => {
            collect_exists(l, out);
            collect_exists(r, out);
        }
        Expr::In { expr, list, .. } => {
            collect_exists(expr, out);
            list.iter().for_each(|e| collect_exists(e, out));
        }
        Expr::Builtin { args, .. } => args.iter().for_each(|e| collect_exists(e, out)),
        Expr::Exists { negated, body } => {
            out.push((if *negated { "NOT EXISTS" } else { "EXISTS" }, body));
        }
    }
}

fn build_nodes(pats: &[Pattern], bound: &mut BTreeSet<String>) -> Vec<PlanNode> {
    pats.iter()
        .map(|pat| match pat {
            Pattern::Bgp(triples) => {
                let planned = plan_bgp(triples, bound);
                planned
                    .iter()
                    .for_each(|pt| bound.extend(pt.newly_bound_vars.iter().cloned()));
                PlanNode {
                    op: "BGP",
                    triples: planned,
                    children: Vec::new(),
                }
            }
            Pattern::Filter(expr) => node("FILTER", exists_children(expr, bound)),
            Pattern::Optional(sub) => node("OPTIONAL", build_nodes(sub, &mut bound.clone())),
            Pattern::Union(br) => {
                let mut kids = Vec::with_capacity(br.len());
                let mut common: Option<BTreeSet<String>> = None;
                for b in br {
                    let mut bset = bound.clone();
                    kids.push(node("BRANCH", build_nodes(b, &mut bset)));
                    common = Some(match common {
                        None => bset,
                        Some(acc) => acc.intersection(&bset).cloned().collect(),
                    });
                }
                if let Some(vars) = common {
                    bound.extend(vars);
                }
                node("UNION", kids)
            }
            Pattern::Bind { expr, var } => {
                let kids = exists_children(expr, bound);
                bound.insert(var.clone());
                node("BIND", kids)
            }
            Pattern::Values { vars, .. } => {
                bound.extend(vars.iter().cloned());
                node("VALUES", Vec::new())
            }
            Pattern::Group(sub) => node("GROUP", build_nodes(sub, bound)),
        })
        .collect()
}

fn exists_children(expr: &Expr, bound: &BTreeSet<String>) -> Vec<PlanNode> {
    let mut ex = Vec::new();
    collect_exists(expr, &mut ex);
    ex.into_iter()
        .map(|(t, b)| node(t, build_nodes(b, &mut bound.clone())))
        .collect()
}

fn build_plan(query: &ParsedQuery, prebound: &BTreeSet<String>) -> QueryPlan {
    let (kind, body) = match query {
        ParsedQuery::Select(q) => ("SELECT", q.body.as_slice()),
        ParsedQuery::Ask(q) => ("ASK", q.body.as_slice()),
    };
    QueryPlan {
        kind,
        prebound: prebound.iter().cloned().collect(),
        steps: build_nodes(body, &mut prebound.clone()),
    }
}

fn render_nodes(nodes: &[PlanNode], d: usize, out: &mut String) {
    let pad = "  ".repeat(d);
    for n in nodes {
        let _ = writeln!(out, "{pad}{}", n.op);
        for (i, pt) in n.triples.iter().enumerate() {
            let nb = pt.newly_bound_vars.join(", ");
            let _ = writeln!(
                out,
                "{pad}  {}. [{} cost={}] #{} bind=[{nb}]",
                i + 1,
                pt.access.label(),
                pt.estimated_cost,
                pt.original_index,
            );
        }
        render_nodes(&n.children, d + 1, out);
    }
}

/// Format a deterministic human-readable DX-1 explain plan for a parsed query.
#[must_use]
pub fn explain_query(query: &ParsedQuery, prebound: &BTreeSet<String>) -> String {
    let plan = build_plan(query, prebound);
    let pre = if plan.prebound.is_empty() {
        "(none)".to_string()
    } else {
        plan.prebound.join(", ")
    };
    let mut out = format!("QUERY {}\nPREBOUND {pre}\n", plan.kind);
    render_nodes(&plan.steps, 0, &mut out);
    out
}

/// Format a deterministic JSON DX-1 explain plan for a parsed query.
#[must_use]
pub fn explain_query_json(query: &ParsedQuery, prebound: &BTreeSet<String>) -> String {
    serde_json::to_string(&build_plan(query, prebound)).unwrap_or_default()
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
