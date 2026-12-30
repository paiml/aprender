//! PVSHACL-001 C4a (#10091, #8039) — deterministic SPARQL 1.1 BGP join planner and DX-1 explain.

use std::collections::BTreeSet;

use serde::Serialize;

use crate::ontology::sparql::parse::{Predicate, TermOrVar, TriplePattern};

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
