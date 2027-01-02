//! PVSHACL-002 Phase 3 PR-1 — Acyclic RDF-to-SHACL-AF parser over [`TripleIndex`].
//!
//! Enforces parse-time acyclicity, `depth <= MAX_AF_EXPR_DEPTH (32)`, and
//! `nodes <= MAX_AF_EXPR_NODES (4096)` on every RDF-encoded `NodeExpr`, `sh:Function`,
//! and RDF list (PVSHACL-002 F7).

use crate::ontology::index::{RdfListError, TripleIndex, RDF_FIRST};
use crate::ontology::path::parse_property_path;
use crate::ontology::rdf::{Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
use crate::ontology::shacl_af::ast::{
    AfDocument, AfError, AfRefusalKind, AfRule, CustomTarget, ExpressionConstraint, FunctionBody,
    NodeExpr, ResultAnnotation, RuleBody, ShaclFunction, MAX_AF_EXPR_DEPTH, MAX_AF_EXPR_NODES,
};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::sparql::parse::{SH_DECLARE, SH_NAMESPACE, SH_PREFIX, SH_PREFIXES};
use std::collections::{BTreeMap, BTreeSet};

const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";
const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";

fn sh(local: &str) -> Term {
    Term::iri(format!("{SH_NS}{local}"))
}

fn sh_iri(local: &str) -> String {
    format!("{SH_NS}{local}")
}

fn one_opt<'a>(idx: &'a TripleIndex, s: &Term, local: &str) -> Result<Option<&'a Term>, AfError> {
    let objs = idx.objects_of(s, &sh(local));
    match objs.as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(*only)),
        _ => Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:{local} on {s} has multiple values"),
        )),
    }
}

fn opt_deactivated(idx: &TripleIndex, s: &Term) -> Result<bool, AfError> {
    match one_opt(idx, s, "deactivated")? {
        None => Ok(false),
        Some(t) => match t.as_literal() {
            Some(("true", XSD_BOOLEAN)) => Ok(true),
            Some(("false" | "0" | "1", XSD_BOOLEAN)) => Ok(false),
            _ => Err(AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:deactivated on {s} expects xsd:boolean, got {t}"),
            )),
        },
    }
}

/// Parse an exact fixed-point `sh:order` (integer or decimal) into `order_micros` (`value * 1_000_000`)
/// without floating-point arithmetic.
pub fn parse_order_micros(term: &Term) -> Result<i64, AfError> {
    let Some((raw, dt)) = term.as_literal() else {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order expects numeric literal, got {term}"),
        ));
    };
    if dt != XSD_INTEGER && dt != XSD_DECIMAL {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order expects xsd:integer or xsd:decimal, got {term}"),
        ));
    }
    let s = raw.trim();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (int_str, frac_str) = match rest.split_once('.') {
        Some((i, f)) => (i, f),
        None => (rest, ""),
    };
    if int_str.is_empty() && frac_str.is_empty() {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order has empty numeric value {raw:?}"),
        ));
    }
    let int_part: i64 = if int_str.is_empty() {
        0
    } else {
        int_str.parse::<i64>().map_err(|_| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:order integer part out of range: {raw:?}"),
            )
        })?
    };
    if !frac_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order invalid fractional digits: {raw:?}"),
        ));
    }
    let mut frac_micros: i64 = 0;
    let mut scale: i64 = 100_000;
    for b in frac_str.bytes().take(6) {
        frac_micros += i64::from(b - b'0') * scale;
        scale /= 10;
    }
    let total = int_part
        .checked_mul(1_000_000)
        .and_then(|v| v.checked_add(frac_micros))
        .ok_or_else(|| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:order overflow: {raw:?}"),
            )
        })?;
    Ok(if neg { -total } else { total })
}

fn opt_order_micros(idx: &TripleIndex, s: &Term) -> Result<i64, AfError> {
    match one_opt(idx, s, "order")? {
        None => Ok(0),
        Some(t) => parse_order_micros(t),
    }
}

fn req_str_lit(t: &Term, pred: &str) -> Result<String, AfError> {
    match t.as_literal() {
        Some((v, XSD_STRING)) => Ok(v.to_owned()),
        _ => Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:{pred} expects xsd:string, got {t}"),
        )),
    }
}

fn req_u64_lit(t: &Term, pred: &str) -> Result<u64, AfError> {
    match t.as_literal() {
        Some((v, XSD_INTEGER)) => v.parse::<u64>().map_err(|_| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:{pred} expects non-negative xsd:integer, got {t}"),
            )
        }),
        _ => Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:{pred} expects xsd:integer, got {t}"),
        )),
    }
}

fn collect_prefixes(idx: &TripleIndex, node: &Term) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let p_prefixes = Term::iri(SH_PREFIXES);
    let p_declare = Term::iri(SH_DECLARE);
    let p_prefix = Term::iri(SH_PREFIX);
    let p_ns = Term::iri(SH_NAMESPACE);
    for pref_node in idx.objects_of(node, &p_prefixes) {
        for decl in idx.objects_of(pref_node, &p_declare) {
            if let (Some(p_term), Some(ns_term)) = (
                idx.objects_of(decl, &p_prefix).first().copied(),
                idx.objects_of(decl, &p_ns).first().copied(),
            ) {
                if let (Some((p_val, _)), Some((ns_val, _))) =
                    (p_term.as_literal(), ns_term.as_literal())
                {
                    out.insert(p_val.to_owned(), ns_val.to_owned());
                }
            }
        }
    }
    out
}

fn read_rdf_list(idx: &TripleIndex, head: &Term) -> Result<Vec<Term>, AfError> {
    idx.rdf_list(head).map_err(|e| match e {
        RdfListError::Cycle => AfError::new(
            AfRefusalKind::CyclicRdfList,
            format!("cyclic RDF list at {head}"),
        ),
        other => AfError::new(
            AfRefusalKind::CyclicRdfList,
            format!("invalid RDF list at {head}: {other}"),
        ),
    })
}

/// Acyclic, depth- and node-budget-bounded RDF-to-[`NodeExpr`] parser.
struct NodeExprParser<'a> {
    idx: &'a TripleIndex,
    visiting: BTreeSet<Term>,
    nodes_visited: usize,
    ctx: Option<&'a mut AfParseCtx>,
}

impl<'a> NodeExprParser<'a> {
    fn new(idx: &'a TripleIndex) -> Self {
        Self {
            idx,
            visiting: BTreeSet::new(),
            nodes_visited: 0,
            ctx: None,
        }
    }

    fn with_ctx(idx: &'a TripleIndex, ctx: &'a mut AfParseCtx) -> Self {
        Self {
            idx,
            visiting: BTreeSet::new(),
            nodes_visited: 0,
            ctx: Some(ctx),
        }
    }

    fn mark(&mut self, node: &Term, local: &str) {
        if let Some(ref mut ctx) = self.ctx {
            ctx.consumed.insert((node.clone(), sh_iri(local)));
        }
    }

    fn mark_node_expr(&mut self, node: &Term) {
        if let Some(ref mut ctx) = self.ctx {
            ctx.node_expr_nodes.insert(node.clone());
        }
    }

    fn visit_present_children(&mut self, terms: &[&Term], depth: usize) -> Result<(), AfError> {
        for t in terms {
            if let Err(e) = self.parse(t, depth + 1) {
                if e.exit_code() == 3 {
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    fn visit_pred_children(
        &mut self,
        node: &Term,
        local: &str,
        depth: usize,
    ) -> Result<(), AfError> {
        let objs = self.idx.objects_of(node, &sh(local));
        self.visit_present_children(&objs, depth)
    }

    fn parse(&mut self, node: &Term, depth: usize) -> Result<NodeExpr, AfError> {
        if depth > MAX_AF_EXPR_DEPTH {
            return Err(AfError::new(
                AfRefusalKind::ExprDepthExceeded,
                format!("SHACL-AF NodeExpr depth exceeds {MAX_AF_EXPR_DEPTH} at {node}"),
            ));
        }
        self.nodes_visited += 1;
        if self.nodes_visited > MAX_AF_EXPR_NODES {
            return Err(AfError::new(
                AfRefusalKind::ExprNodeBudgetExceeded,
                format!("SHACL-AF NodeExpr node count exceeds {MAX_AF_EXPR_NODES}"),
            ));
        }
        if node.as_iri() == Some(sh_iri("this").as_str()) {
            return Ok(NodeExpr::This);
        }
        if matches!(node, Term::Literal { .. }) {
            return Ok(NodeExpr::Constant(node.clone()));
        }
        // Check whether this node has outgoing AF node-expression structure.
        let outgoing = self.idx.match_pattern(Some(node), None, None);
        if outgoing.is_empty() {
            return Ok(NodeExpr::Constant(node.clone()));
        }
        if !self.visiting.insert(node.clone()) {
            return Err(AfError::new(
                AfRefusalKind::CyclicNodeExpr,
                format!("cyclic SHACL-AF NodeExpr graph detected at {node}"),
            ));
        }
        let result = self.parse_structured(node, &outgoing, depth);
        self.visiting.remove(node);
        result
    }

    fn parse_structured(
        &mut self,
        node: &Term,
        outgoing: &[&crate::ontology::rdf::Triple],
        depth: usize,
    ) -> Result<NodeExpr, AfError> {
        if let Some(expr) = self.try_parse_path_filter_set(node, depth)? {
            return Ok(expr);
        }
        if let Some(expr) = self.try_parse_agg_and_slice(node, depth)? {
            return Ok(expr);
        }
        if let Some(expr) = self.try_parse_if_or_call(node, outgoing, depth)? {
            return Ok(expr);
        }
        Ok(NodeExpr::Constant(node.clone()))
    }

    fn req_nodes(
        &mut self,
        node: &Term,
        label: &str,
        depth: usize,
    ) -> Result<Box<NodeExpr>, AfError> {
        self.mark(node, "nodes");
        let objs = self.idx.objects_of(node, &sh("nodes"));
        match objs.as_slice() {
            [only] => Ok(Box::new(self.parse(only, depth + 1)?)),
            [] => Err(AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:{label} at {node} missing sh:nodes"),
            )),
            _ => {
                self.visit_present_children(&objs, depth)?;
                Err(AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:nodes on {node} has multiple values"),
                ))
            }
        }
    }

    fn parse_child_acc(
        &mut self,
        term: &Term,
        depth: usize,
        first_err: &mut Option<AfError>,
    ) -> Result<Option<NodeExpr>, AfError> {
        match self.parse(term, depth + 1) {
            Ok(expr) => Ok(Some(expr)),
            Err(e) if e.exit_code() == 3 => Err(e),
            Err(e) => {
                record_slot_err(first_err, e);
                Ok(None)
            }
        }
    }

    fn parse_expr_list(&mut self, head: &Term, depth: usize) -> Result<Vec<NodeExpr>, AfError> {
        let items = read_rdf_list(self.idx, head)?;
        let mut exprs = Vec::with_capacity(items.len());
        let mut first_err: Option<AfError> = None;
        for item in &items {
            if let Some(expr) = self.parse_child_acc(item, depth, &mut first_err)? {
                exprs.push(expr);
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(exprs)
    }

    fn parse_list_expr_pred(
        &mut self,
        node: &Term,
        pred: &str,
        depth: usize,
    ) -> Result<Option<Vec<NodeExpr>>, AfError> {
        let objs = self.idx.objects_of(node, &sh(pred));
        if objs.is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        self.mark(node, pred);
        if objs.len() > 1 {
            for head in &objs {
                if let Err(e) = self.parse_expr_list(head, depth) {
                    if e.exit_code() == 3 {
                        return Err(e);
                    }
                }
            }
            return Err(AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:{pred} on {node} has multiple values"),
            ));
        }
        Ok(Some(self.parse_expr_list(objs[0], depth)?))
    }

    fn try_parse_path_expr(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if self.idx.objects_of(node, &sh("path")).is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        if !self.idx.objects_of(node, &sh("nodes")).is_empty() {
            self.mark(node, "nodes");
        }
        let path_node = match one_opt(self.idx, node, "path") {
            Ok(Some(p)) => p,
            Ok(None) => return Ok(None),
            Err(e) => {
                self.visit_pred_children(node, "nodes", depth)?;
                return Err(e);
            }
        };
        let path = parse_property_path(self.idx, path_node).map_err(|e| {
            AfError::new(
                AfRefusalKind::CyclicNodeExpr,
                format!("invalid sh:path in NodeExpr {node}: {e}"),
            )
        })?;
        let nodes_objs = self.idx.objects_of(node, &sh("nodes"));
        let nodes = match nodes_objs.as_slice() {
            [] => None,
            [only] => Some(Box::new(self.parse(only, depth + 1)?)),
            _ => {
                self.visit_present_children(&nodes_objs, depth)?;
                return Err(AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:nodes on {node} has multiple values"),
                ));
            }
        };
        Ok(Some(NodeExpr::Path { path, nodes }))
    }

    fn try_parse_filter_shape_expr(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if self.idx.objects_of(node, &sh("filterShape")).is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        self.mark(node, "filterShape");
        self.mark(node, "nodes");
        let shape = match one_opt(self.idx, node, "filterShape") {
            Ok(Some(s)) => s,
            Ok(None) => return Ok(None),
            Err(e) => {
                self.visit_pred_children(node, "nodes", depth)?;
                return Err(e);
            }
        };
        let nodes = self.req_nodes(node, "filterShape", depth)?;
        Ok(Some(NodeExpr::FilterShape {
            shape: shape.clone(),
            nodes,
        }))
    }

    fn try_parse_minus_expr(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if self.idx.objects_of(node, &sh("minus")).is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        self.mark(node, "minus");
        self.mark(node, "nodes");
        let minus_right = match one_opt(self.idx, node, "minus") {
            Ok(Some(r)) => r,
            Ok(None) => return Ok(None),
            Err(e) => {
                self.visit_pred_children(node, "minus", depth)?;
                self.visit_pred_children(node, "nodes", depth)?;
                return Err(e);
            }
        };
        let left = match self.req_nodes(node, "minus", depth) {
            Ok(l) => l,
            Err(e) => {
                if e.exit_code() == 2 {
                    self.visit_present_children(&[minus_right], depth)?;
                }
                return Err(e);
            }
        };
        let right = Box::new(self.parse(minus_right, depth + 1)?);
        Ok(Some(NodeExpr::Minus { left, right }))
    }

    fn try_parse_path_filter_set(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if let Some(expr) = self.try_parse_path_expr(node, depth)? {
            return Ok(Some(expr));
        }
        if let Some(expr) = self.try_parse_filter_shape_expr(node, depth)? {
            return Ok(Some(expr));
        }
        if let Some(items) = self.parse_list_expr_pred(node, "union", depth)? {
            return Ok(Some(NodeExpr::Union(items)));
        }
        if let Some(items) = self.parse_list_expr_pred(node, "intersection", depth)? {
            return Ok(Some(NodeExpr::Intersection(items)));
        }
        self.try_parse_minus_expr(node, depth)
    }

    fn try_parse_unary_agg(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        for (pred, ctor) in [
            (
                "distinct",
                NodeExpr::Distinct as fn(Box<NodeExpr>) -> NodeExpr,
            ),
            ("count", NodeExpr::Count as fn(Box<NodeExpr>) -> NodeExpr),
            ("min", NodeExpr::Min as fn(Box<NodeExpr>) -> NodeExpr),
            ("max", NodeExpr::Max as fn(Box<NodeExpr>) -> NodeExpr),
            ("sum", NodeExpr::Sum as fn(Box<NodeExpr>) -> NodeExpr),
            ("exists", NodeExpr::Exists as fn(Box<NodeExpr>) -> NodeExpr),
        ] {
            let objs = self.idx.objects_of(node, &sh(pred));
            if !objs.is_empty() {
                self.mark_node_expr(node);
                self.mark(node, pred);
                if objs.len() > 1 {
                    self.visit_present_children(&objs, depth)?;
                    return Err(AfError::new(
                        AfRefusalKind::MalformedAfDeclaration,
                        format!("sh:{pred} on {node} has multiple values"),
                    ));
                }
                return Ok(Some(ctor(Box::new(self.parse(objs[0], depth + 1)?))));
            }
        }
        Ok(None)
    }

    fn try_parse_slice_pred(
        &mut self,
        node: &Term,
        pred: &str,
        depth: usize,
    ) -> Result<Option<(Box<NodeExpr>, u64)>, AfError> {
        if self.idx.objects_of(node, &sh(pred)).is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        self.mark(node, pred);
        self.mark(node, "nodes");
        let term = match one_opt(self.idx, node, pred) {
            Ok(Some(t)) => t,
            Ok(None) => return Ok(None),
            Err(e) => {
                self.visit_pred_children(node, "nodes", depth)?;
                return Err(e);
            }
        };
        let nodes = self.req_nodes(node, pred, depth)?;
        let count = req_u64_lit(term, pred)?;
        Ok(Some((nodes, count)))
    }

    fn try_parse_group_concat(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if self.idx.objects_of(node, &sh("groupConcat")).is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        self.mark(node, "groupConcat");
        self.mark(node, "separator");
        let inner = match one_opt(self.idx, node, "groupConcat") {
            Ok(Some(t)) => t,
            Ok(None) => return Ok(None),
            Err(e) => {
                self.visit_pred_children(node, "groupConcat", depth)?;
                return Err(e);
            }
        };
        let nodes = Box::new(self.parse(inner, depth + 1)?);
        let separator = one_opt(self.idx, node, "separator")?
            .map(|t| req_str_lit(t, "separator"))
            .transpose()?;
        Ok(Some(NodeExpr::GroupConcat { nodes, separator }))
    }

    fn try_parse_order_by(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if self.idx.objects_of(node, &sh("orderBy")).is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        self.mark(node, "orderBy");
        self.mark(node, "nodes");
        self.mark(node, "desc");
        let order_expr = match one_opt(self.idx, node, "orderBy") {
            Ok(Some(t)) => t,
            Ok(None) => return Ok(None),
            Err(e) => {
                self.visit_pred_children(node, "orderBy", depth)?;
                self.visit_pred_children(node, "nodes", depth)?;
                return Err(e);
            }
        };
        let nodes = match self.req_nodes(node, "orderBy", depth) {
            Ok(n) => n,
            Err(e) => {
                if e.exit_code() == 2 {
                    self.visit_present_children(&[order_expr], depth)?;
                }
                return Err(e);
            }
        };
        let expr = Box::new(self.parse(order_expr, depth + 1)?);
        let desc = one_opt(self.idx, node, "desc")?
            .is_some_and(|t| matches!(t.as_literal(), Some(("true" | "1", XSD_BOOLEAN))));
        Ok(Some(NodeExpr::OrderBy { nodes, expr, desc }))
    }

    fn try_parse_agg_and_slice(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if let Some(expr) = self.try_parse_unary_agg(node, depth)? {
            return Ok(Some(expr));
        }
        if let Some(expr) = self.try_parse_group_concat(node, depth)? {
            return Ok(Some(expr));
        }
        if let Some(expr) = self.try_parse_order_by(node, depth)? {
            return Ok(Some(expr));
        }
        if let Some((nodes, count)) = self.try_parse_slice_pred(node, "limit", depth)? {
            return Ok(Some(NodeExpr::Limit { nodes, count }));
        }
        if let Some((nodes, count)) = self.try_parse_slice_pred(node, "offset", depth)? {
            return Ok(Some(NodeExpr::Offset { nodes, count }));
        }
        Ok(None)
    }

    fn try_parse_if_expr(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if self.idx.objects_of(node, &sh("if")).is_empty() {
            return Ok(None);
        }
        self.mark_node_expr(node);
        self.mark(node, "if");
        self.mark(node, "then");
        self.mark(node, "else");
        let cond_res = one_opt(self.idx, node, "if");
        let then_res = one_opt(self.idx, node, "then");
        let else_res = one_opt(self.idx, node, "else");
        if let (Ok(Some(c)), Ok(Some(t)), Ok(Some(e))) = (cond_res, then_res, else_res) {
            let mut first_err: Option<AfError> = None;
            let cond = self.parse_child_acc(c, depth, &mut first_err)?;
            let then_branch = self.parse_child_acc(t, depth, &mut first_err)?;
            let else_branch = self.parse_child_acc(e, depth, &mut first_err)?;
            if let Some(err) = first_err {
                return Err(err);
            }
            if let (Some(cond), Some(then_branch), Some(else_branch)) =
                (cond, then_branch, else_branch)
            {
                return Ok(Some(NodeExpr::If {
                    cond: Box::new(cond),
                    then_branch: Box::new(then_branch),
                    else_branch: Box::new(else_branch),
                }));
            }
        }
        self.visit_pred_children(node, "if", depth)?;
        self.visit_pred_children(node, "then", depth)?;
        self.visit_pred_children(node, "else", depth)?;
        let _ = one_opt(self.idx, node, "if")?;
        let _ = one_opt(self.idx, node, "then")?.ok_or_else(|| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:if at {node} missing sh:then"),
            )
        })?;
        let _ = one_opt(self.idx, node, "else")?.ok_or_else(|| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:if at {node} missing sh:else"),
            )
        })?;
        Ok(None)
    }

    fn try_parse_if_or_call(
        &mut self,
        node: &Term,
        outgoing: &[&crate::ontology::rdf::Triple],
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if let Some(expr) = self.try_parse_if_expr(node, depth)? {
            return Ok(Some(expr));
        }
        let func_candidates: Vec<_> = outgoing
            .iter()
            .filter(|t| {
                !t.predicate.starts_with(SH_NS)
                    && t.predicate != RDF_TYPE
                    && t.predicate != RDF_FIRST
            })
            .collect();
        if matches!(node, Term::Blank(_)) && func_candidates.len() == 1 {
            self.mark_node_expr(node);
            let call_triple = func_candidates[0];
            let args = self.parse_expr_list(&call_triple.object, depth)?;
            return Ok(Some(NodeExpr::FunctionCall {
                func: Term::iri(call_triple.predicate.clone()),
                args,
            }));
        }
        Ok(None)
    }
}

/// Parse a standalone SHACL-AF `NodeExpr` rooted at `node` from `idx`.
///
/// # Errors
/// Returns [`AfError`] on cycles, depth > 32, node count > 4096, cyclic lists, or malformed nodes.
pub fn parse_node_expr(idx: &TripleIndex, node: &Term) -> Result<NodeExpr, AfError> {
    NodeExprParser::new(idx).parse(node, 0)
}

/// All 20 SHACL-AF predicates exclusive to `NodeExpr` nodes.
const NODE_EXPR_PREDICATES: &[&str] = &[
    "nodes",
    "filterShape",
    "union",
    "intersection",
    "minus",
    "distinct",
    "count",
    "min",
    "max",
    "sum",
    "groupConcat",
    "separator",
    "orderBy",
    "desc",
    "limit",
    "offset",
    "exists",
    "if",
    "then",
    "else",
];

/// Parse context tracking consumed AF predicates, disjoint AF node roles, and per-item
/// `Malformed(2)` accumulation so `Refused(3)` strictly dominates `Malformed(2)`.
#[derive(Default)]
struct AfParseCtx {
    consumed: BTreeSet<(Term, String)>,
    first_malformed: Option<AfError>,
    shape_af_owners: BTreeSet<Term>,
    node_expr_nodes: BTreeSet<Term>,
    rule_nodes: BTreeSet<Term>,
    function_nodes: BTreeSet<Term>,
    sparql_target_nodes: BTreeSet<Term>,
    annotation_nodes: BTreeSet<Term>,
}

impl AfParseCtx {
    fn mark_af(&mut self, subject: &Term, local: &str) {
        self.consumed.insert((subject.clone(), sh_iri(local)));
    }

    fn record_item_err(&mut self, err: AfError) -> Result<(), AfError> {
        if err.exit_code() == 3 {
            return Err(err);
        }
        if self.first_malformed.is_none() {
            self.first_malformed = Some(err);
        }
        Ok(())
    }
}

/// Result of parsing a SHACL-AF document while collecting all valid declarations even when a
/// `Malformed(2)` error occurred, so downstream `stratify_af_program` can still surface any
/// `Refused(3)` error before returning `first_malformed`.
#[derive(Debug, Clone)]
pub struct PartialAfParse {
    pub doc: AfDocument,
    pub first_malformed: Option<AfError>,
}

fn parse_node_expr_tracking(
    idx: &TripleIndex,
    node: &Term,
    ctx: &mut AfParseCtx,
) -> Result<NodeExpr, AfError> {
    NodeExprParser::with_ctx(idx, ctx).parse(node, 0)
}

fn parse_one_annotation(
    idx: &TripleIndex,
    ann: &Term,
    ctx: &mut AfParseCtx,
) -> Result<ResultAnnotation, AfError> {
    ctx.annotation_nodes.insert(ann.clone());
    ctx.mark_af(ann, "annotationProperty");
    ctx.mark_af(ann, "annotationVarName");
    ctx.mark_af(ann, "annotationValue");
    let prop_objs = idx.objects_of(ann, &sh("annotationProperty"));
    let prop_iri = match prop_objs.as_slice() {
        [only] => only.as_iri().map(str::to_owned).ok_or_else(|| {
            AfError::new(
                AfRefusalKind::MissingAnnotationProperty,
                format!("sh:annotationProperty on {ann} must be an IRI, got {only}"),
            )
        })?,
        [] => {
            return Err(AfError::new(
                AfRefusalKind::MissingAnnotationProperty,
                format!("sh:resultAnnotation {ann} missing required sh:annotationProperty"),
            ));
        }
        _ => {
            return Err(AfError::new(
                AfRefusalKind::MissingAnnotationProperty,
                format!("sh:resultAnnotation {ann} must have exactly one sh:annotationProperty"),
            ));
        }
    };
    let var_name = one_opt(idx, ann, "annotationVarName")?
        .map(|t| req_str_lit(t, "annotationVarName"))
        .transpose()?;
    let value = one_opt(idx, ann, "annotationValue")?.cloned();
    Ok(ResultAnnotation {
        annotation_property: prop_iri,
        var_name,
        value,
    })
}

fn parse_annotations(
    idx: &TripleIndex,
    owner: &Term,
    ctx: &mut AfParseCtx,
) -> Result<Vec<ResultAnnotation>, AfError> {
    let mut out = Vec::new();
    for ann in idx.objects_of(owner, &sh("resultAnnotation")) {
        ctx.mark_af(owner, "resultAnnotation");
        match parse_one_annotation(idx, ann, ctx) {
            Ok(parsed) => out.push(parsed),
            Err(e) => ctx.record_item_err(e)?,
        }
    }
    Ok(out)
}

fn visit_exprs_for_refusal(
    idx: &TripleIndex,
    terms: &[&Term],
    ctx: &mut AfParseCtx,
) -> Result<(), AfError> {
    for t in terms {
        if let Err(e) = parse_node_expr_tracking(idx, t, ctx) {
            if e.exit_code() == 3 {
                return Err(e);
            }
        }
    }
    Ok(())
}

fn parse_function_params(idx: &TripleIndex, fid: &Term) -> Result<Vec<String>, AfError> {
    let mut params = Vec::new();
    for pnode in idx.objects_of(fid, &sh("parameter")) {
        let Some(path_t) = one_opt(idx, pnode, "path")? else {
            continue;
        };
        if let Some(iri) = path_t.as_iri() {
            let local = iri
                .rsplit_once(['#', '/'])
                .map_or(iri, |(_, tail)| tail)
                .to_owned();
            params.push(local);
        }
    }
    Ok(params)
}

fn parse_function_body(
    idx: &TripleIndex,
    fid: &Term,
    body_expr_objs: &[&Term],
    ctx: &mut AfParseCtx,
) -> Result<FunctionBody, AfError> {
    if !body_expr_objs.is_empty() {
        if body_expr_objs.len() > 1 {
            visit_exprs_for_refusal(idx, body_expr_objs, ctx)?;
            return Err(AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:bodyExpression on {fid} has multiple values"),
            ));
        }
        return Ok(FunctionBody::BodyExpr(parse_node_expr_tracking(
            idx,
            body_expr_objs[0],
            ctx,
        )?));
    }
    if let Some(sel_t) = one_opt(idx, fid, "select")? {
        return Ok(FunctionBody::SparqlSelect {
            select: req_str_lit(sel_t, "select")?,
            prefixes: collect_prefixes(idx, fid),
        });
    }
    if let Some(ask_t) = one_opt(idx, fid, "ask")? {
        return Ok(FunctionBody::SparqlAsk {
            ask: req_str_lit(ask_t, "ask")?,
            prefixes: collect_prefixes(idx, fid),
        });
    }
    Err(AfError::new(
        AfRefusalKind::MalformedAfDeclaration,
        format!("sh:Function {fid} missing sh:bodyExpression, sh:select, or sh:ask"),
    ))
}

fn parse_one_function(
    idx: &TripleIndex,
    fid: &Term,
    ctx: &mut AfParseCtx,
) -> Result<Option<ShaclFunction>, AfError> {
    ctx.function_nodes.insert(fid.clone());
    if !idx.objects_of(fid, &sh("returnType")).is_empty() {
        ctx.mark_af(fid, "returnType");
    }
    let body_expr_objs = idx.objects_of(fid, &sh("bodyExpression"));
    if !body_expr_objs.is_empty() {
        ctx.mark_af(fid, "bodyExpression");
    }
    let mut meta_err: Option<AfError> = None;
    let params = match parse_function_params(idx, fid) {
        Ok(p) => p,
        Err(e) if e.exit_code() == 3 => return Err(e),
        Err(e) => {
            record_slot_err(&mut meta_err, e);
            Vec::new()
        }
    };
    let return_type = match one_opt(idx, fid, "returnType") {
        Ok(t) => t.and_then(|v| v.as_iri().map(str::to_owned)),
        Err(e) if e.exit_code() == 3 => return Err(e),
        Err(e) => {
            record_slot_err(&mut meta_err, e);
            None
        }
    };
    match parse_function_body(idx, fid, &body_expr_objs, ctx) {
        Ok(body) => {
            if let Some(err) = meta_err {
                ctx.record_item_err(err)?;
            }
            Ok(Some(ShaclFunction {
                id: fid.clone(),
                params,
                return_type,
                body,
            }))
        }
        Err(e) if e.exit_code() == 3 => Err(e),
        Err(e) => {
            ctx.record_item_err(meta_err.unwrap_or(e))?;
            Ok(None)
        }
    }
}

fn parse_functions(
    idx: &TripleIndex,
    ctx: &mut AfParseCtx,
) -> Result<BTreeMap<Term, ShaclFunction>, AfError> {
    let mut func_ids: BTreeSet<Term> = BTreeSet::new();
    let rdf_type = Term::iri(RDF_TYPE);
    for class_local in ["Function", "SPARQLFunction"] {
        for s in idx.subjects_of(&rdf_type, &sh(class_local)) {
            func_ids.insert(s.clone());
        }
    }
    for t in idx.match_pattern(None, Some(&sh("bodyExpression")), None) {
        func_ids.insert(t.subject.clone());
    }

    let mut out = BTreeMap::new();
    for fid in func_ids {
        if let Some(func) = parse_one_function(idx, &fid, ctx)? {
            out.insert(fid, func);
        }
    }
    Ok(out)
}

fn parse_one_target(
    idx: &TripleIndex,
    shape: Term,
    target_node: Term,
    ctx: &mut AfParseCtx,
) -> Result<CustomTarget, AfError> {
    let rdf_type = Term::iri(RDF_TYPE);
    let sparql_target_cls = sh("SPARQLTarget");
    let types = idx.objects_of(&target_node, &rdf_type);
    if types.iter().any(|t| **t == sparql_target_cls)
        || !idx.objects_of(&target_node, &sh("select")).is_empty()
    {
        ctx.sparql_target_nodes.insert(target_node.clone());
        let sel = one_opt(idx, &target_node, "select")?.ok_or_else(|| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:SPARQLTarget {target_node} missing sh:select"),
            )
        })?;
        Ok(CustomTarget::SparqlTarget {
            id: target_node.clone(),
            owning_shape: shape,
            select: req_str_lit(sel, "select")?,
            prefixes: collect_prefixes(idx, &target_node),
        })
    } else if let Some(custom_type) = types
        .iter()
        .copied()
        .find(|t| t.as_iri().is_some_and(|iri| !iri.starts_with(SH_NS)))
    {
        ctx.sparql_target_nodes.insert(target_node.clone());
        let mut params = BTreeMap::new();
        for pt in idx.match_pattern(Some(&target_node), None, None) {
            if pt.predicate != RDF_TYPE && !pt.predicate.starts_with(SH_NS) {
                params.insert(pt.predicate.clone(), pt.object.clone());
            }
        }
        Ok(CustomTarget::SparqlTargetType {
            id: target_node,
            owning_shape: shape,
            target_type: custom_type.clone(),
            params,
        })
    } else {
        let expr = parse_node_expr_tracking(idx, &target_node, ctx)?;
        Ok(CustomTarget::NodeExprTarget {
            id: target_node,
            owning_shape: shape,
            expr,
        })
    }
}

fn parse_targets(idx: &TripleIndex, ctx: &mut AfParseCtx) -> Result<Vec<CustomTarget>, AfError> {
    let mut out = Vec::new();
    for triple in idx.match_pattern(None, Some(&sh("target")), None) {
        let shape = triple.subject.clone();
        let target_node = triple.object.clone();
        ctx.shape_af_owners.insert(shape.clone());
        ctx.mark_af(&shape, "target");
        match parse_one_target(idx, shape, target_node, ctx) {
            Ok(target) => out.push(target),
            Err(e) => ctx.record_item_err(e)?,
        }
    }
    Ok(out)
}

fn parse_expr_constraints(
    idx: &TripleIndex,
    ctx: &mut AfParseCtx,
) -> Result<Vec<ExpressionConstraint>, AfError> {
    let mut out = Vec::new();
    for triple in idx.match_pattern(None, Some(&sh("expression")), None) {
        let shape_id = triple.subject.clone();
        ctx.shape_af_owners.insert(shape_id.clone());
        ctx.mark_af(&shape_id, "expression");
        let expr = match parse_node_expr_tracking(idx, &triple.object, ctx) {
            Ok(e) => e,
            Err(err) => {
                ctx.record_item_err(err)?;
                continue;
            }
        };
        let mut messages = Vec::new();
        for m in idx.objects_of(&shape_id, &sh("message")) {
            if let Some((v, XSD_STRING | RDF_LANG_STRING)) = m.as_literal() {
                messages.push(v.to_owned());
            }
        }
        let annotations = parse_annotations(idx, &shape_id, ctx)?;
        out.push(ExpressionConstraint {
            shape_id,
            expr,
            messages,
            annotations,
        });
    }
    Ok(out)
}

fn record_slot_err(first_err: &mut Option<AfError>, err: AfError) {
    if first_err.is_none() {
        *first_err = Some(err);
    }
}

fn parse_rule_slot(
    idx: &TripleIndex,
    rule_id: &Term,
    pred: &str,
    ctx: &mut AfParseCtx,
    first_err: &mut Option<AfError>,
) -> Result<Option<NodeExpr>, AfError> {
    let objs = idx.objects_of(rule_id, &sh(pred));
    match objs.as_slice() {
        [] => {
            record_slot_err(
                first_err,
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:TripleRule {rule_id} missing sh:{pred}"),
                ),
            );
            Ok(None)
        }
        [only] => match parse_node_expr_tracking(idx, only, ctx) {
            Ok(expr) => Ok(Some(expr)),
            Err(e) if e.exit_code() == 3 => Err(e),
            Err(e) => {
                record_slot_err(first_err, e);
                Ok(None)
            }
        },
        _ => {
            visit_exprs_for_refusal(idx, &objs, ctx)?;
            record_slot_err(
                first_err,
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:{pred} on {rule_id} has multiple values"),
                ),
            );
            Ok(None)
        }
    }
}

fn parse_triple_rule_body(
    idx: &TripleIndex,
    rule_id: &Term,
    ctx: &mut AfParseCtx,
) -> Result<RuleBody, AfError> {
    let mut first_err: Option<AfError> = None;
    let s = parse_rule_slot(idx, rule_id, "subject", ctx, &mut first_err)?;
    let p = parse_rule_slot(idx, rule_id, "predicate", ctx, &mut first_err)?;
    let o = parse_rule_slot(idx, rule_id, "object", ctx, &mut first_err)?;
    if let Some(err) = first_err {
        return Err(err);
    }
    match (s, p, o) {
        (Some(subject), Some(predicate), Some(object)) => Ok(RuleBody::TripleRule {
            subject: Box::new(subject),
            predicate: Box::new(predicate),
            object: Box::new(object),
        }),
        _ => Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:TripleRule {rule_id} incomplete subject/predicate/object"),
        )),
    }
}

fn parse_rule_metadata(
    idx: &TripleIndex,
    rule_id: &Term,
) -> Result<(i64, bool, Option<AfError>), AfError> {
    let mut meta_err: Option<AfError> = None;
    let order_micros = match opt_order_micros(idx, rule_id) {
        Ok(v) => v,
        Err(e) if e.exit_code() == 3 => return Err(e),
        Err(e) => {
            record_slot_err(&mut meta_err, e);
            0
        }
    };
    let deactivated = match opt_deactivated(idx, rule_id) {
        Ok(v) => v,
        Err(e) if e.exit_code() == 3 => return Err(e),
        Err(e) => {
            record_slot_err(&mut meta_err, e);
            false
        }
    };
    Ok((order_micros, deactivated, meta_err))
}

fn parse_one_rule(
    idx: &TripleIndex,
    owning_shape: Term,
    rule_id: Term,
    ctx: &mut AfParseCtx,
) -> Result<Option<AfRule>, AfError> {
    let rdf_type = Term::iri(RDF_TYPE);
    let triple_rule_cls = sh("TripleRule");
    let sparql_rule_cls = sh("SPARQLRule");
    ctx.rule_nodes.insert(rule_id.clone());

    let conditions: Vec<Term> = idx
        .objects_of(&rule_id, &sh("condition"))
        .into_iter()
        .cloned()
        .collect();
    if !conditions.is_empty() {
        ctx.mark_af(&rule_id, "condition");
    }

    let types = idx.objects_of(&rule_id, &rdf_type);
    let is_sparql_rule = types.iter().any(|t| **t == sparql_rule_cls)
        || !idx.objects_of(&rule_id, &sh("construct")).is_empty();
    let is_triple_rule = types.iter().any(|t| **t == triple_rule_cls)
        || !idx.objects_of(&rule_id, &sh("subject")).is_empty()
        || !idx.objects_of(&rule_id, &sh("predicate")).is_empty()
        || !idx.objects_of(&rule_id, &sh("object")).is_empty();

    if is_sparql_rule && is_triple_rule {
        return Err(AfError::new(
            AfRefusalKind::UnsupportedAfConstruct,
            format!("sh:rule {rule_id} mixes sh:SPARQLRule and sh:TripleRule predicates"),
        ));
    }
    if is_sparql_rule {
        ctx.mark_af(&rule_id, "construct");
    } else if is_triple_rule {
        ctx.mark_af(&rule_id, "subject");
        ctx.mark_af(&rule_id, "predicate");
        ctx.mark_af(&rule_id, "object");
    }

    let (order_micros, deactivated, meta_err) = parse_rule_metadata(idx, &rule_id)?;
    let body_res = if is_sparql_rule {
        one_opt(idx, &rule_id, "construct").and_then(|opt| {
            let construct_t = opt.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:SPARQLRule {rule_id} missing sh:construct"),
                )
            })?;
            Ok(RuleBody::SparqlRule {
                construct: req_str_lit(construct_t, "construct")?,
                prefixes: collect_prefixes(idx, &rule_id),
            })
        })
    } else if is_triple_rule {
        parse_triple_rule_body(idx, &rule_id, ctx)
    } else {
        Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:rule {rule_id} is neither a valid sh:TripleRule nor sh:SPARQLRule"),
        ))
    };

    match body_res {
        Ok(body) => {
            if let Some(err) = meta_err {
                ctx.record_item_err(err)?;
            }
            Ok(Some(AfRule {
                id: rule_id,
                owning_shape,
                order_micros,
                deactivated,
                conditions,
                body,
            }))
        }
        Err(e) if e.exit_code() == 3 => Err(e),
        Err(e) => {
            ctx.record_item_err(meta_err.unwrap_or(e))?;
            Ok(None)
        }
    }
}

fn parse_rules(idx: &TripleIndex, ctx: &mut AfParseCtx) -> Result<Vec<AfRule>, AfError> {
    let mut out = Vec::new();
    for triple in idx.match_pattern(None, Some(&sh("rule")), None) {
        let owning_shape = triple.subject.clone();
        let rule_id = triple.object.clone();
        ctx.shape_af_owners.insert(owning_shape.clone());
        ctx.mark_af(&owning_shape, "rule");
        if let Some(rule) = parse_one_rule(idx, owning_shape, rule_id, ctx)? {
            out.push(rule);
        }
    }
    Ok(out)
}

fn seed_rule_and_fn_roles(idx: &TripleIndex, ctx: &mut AfParseCtx) {
    let rdf_type = Term::iri(RDF_TYPE);
    for t in idx.match_pattern(None, Some(&sh("rule")), None) {
        ctx.rule_nodes.insert(t.object.clone());
    }
    for class_local in ["TripleRule", "SPARQLRule"] {
        for s in idx.subjects_of(&rdf_type, &sh(class_local)) {
            ctx.rule_nodes.insert(s.clone());
        }
    }
    for pred in ["construct", "subject", "predicate", "object", "condition"] {
        for t in idx.match_pattern(None, Some(&sh(pred)), None) {
            ctx.rule_nodes.insert(t.subject.clone());
        }
    }
    for class_local in ["Function", "SPARQLFunction"] {
        for s in idx.subjects_of(&rdf_type, &sh(class_local)) {
            ctx.function_nodes.insert(s.clone());
        }
    }
    for pred in ["bodyExpression", "returnType"] {
        for t in idx.match_pattern(None, Some(&sh(pred)), None) {
            ctx.function_nodes.insert(t.subject.clone());
        }
    }
}

fn seed_target_expr_and_ann_roles(idx: &TripleIndex, ctx: &mut AfParseCtx) {
    let rdf_type = Term::iri(RDF_TYPE);
    for pred in NODE_EXPR_PREDICATES {
        for t in idx.match_pattern(None, Some(&sh(pred)), None) {
            ctx.node_expr_nodes.insert(t.subject.clone());
        }
    }
    for class_local in ["SPARQLTarget", "SPARQLTargetType"] {
        for s in idx.subjects_of(&rdf_type, &sh(class_local)) {
            ctx.sparql_target_nodes.insert(s.clone());
        }
    }
    for t in idx.match_pattern(None, Some(&sh("target")), None) {
        let has_select = !idx.objects_of(&t.object, &sh("select")).is_empty();
        let has_custom_type = idx
            .objects_of(&t.object, &rdf_type)
            .iter()
            .any(|ty| ty.as_iri().is_some_and(|iri| !iri.starts_with(SH_NS)));
        if has_select || has_custom_type {
            ctx.sparql_target_nodes.insert(t.object.clone());
        }
    }
    for t in idx.match_pattern(None, Some(&sh("resultAnnotation")), None) {
        ctx.annotation_nodes.insert(t.object.clone());
    }
    for pred in ["annotationProperty", "annotationVarName", "annotationValue"] {
        for t in idx.match_pattern(None, Some(&sh(pred)), None) {
            ctx.annotation_nodes.insert(t.subject.clone());
        }
    }
}

fn seed_af_node_roles(idx: &TripleIndex, ctx: &mut AfParseCtx) {
    for local in ["expression", "rule", "target"] {
        for t in idx.match_pattern(None, Some(&sh(local)), None) {
            ctx.shape_af_owners.insert(t.subject.clone());
        }
    }
    seed_rule_and_fn_roles(idx, ctx);
    seed_target_expr_and_ann_roles(idx, ctx);
}

fn non_shape_role_of(ctx: &AfParseCtx, node: &Term) -> Option<&'static str> {
    if ctx.node_expr_nodes.contains(node) {
        Some("NodeExpr")
    } else if ctx.rule_nodes.contains(node) {
        Some("Rule")
    } else if ctx.function_nodes.contains(node) {
        Some("Function")
    } else if ctx.sparql_target_nodes.contains(node) {
        Some("SPARQLTarget")
    } else if ctx.annotation_nodes.contains(node) {
        Some("ResultAnnotation")
    } else {
        None
    }
}

fn check_shape_af_owners_disjoint(ctx: &AfParseCtx) -> Result<(), AfError> {
    for owner in &ctx.shape_af_owners {
        if let Some(role) = non_shape_role_of(ctx, owner) {
            return Err(AfError::new(
                AfRefusalKind::UnsupportedAfConstruct,
                format!(
                    "shape-level SHACL-AF predicate on {role} node {owner} is not allowed (disjoint AF roles)"
                ),
            ));
        }
    }
    Ok(())
}

fn check_non_shape_roles_pairwise_disjoint(ctx: &AfParseCtx) -> Result<(), AfError> {
    let role_sets: [(&str, &BTreeSet<Term>); 5] = [
        ("NodeExpr", &ctx.node_expr_nodes),
        ("Rule", &ctx.rule_nodes),
        ("Function", &ctx.function_nodes),
        ("SPARQLTarget", &ctx.sparql_target_nodes),
        ("ResultAnnotation", &ctx.annotation_nodes),
    ];
    for i in 0..role_sets.len() {
        for j in (i + 1)..role_sets.len() {
            let (name_a, set_a) = role_sets[i];
            let (name_b, set_b) = role_sets[j];
            if let Some(node) = set_a.intersection(set_b).next() {
                return Err(AfError::new(
                    AfRefusalKind::UnsupportedAfConstruct,
                    format!(
                        "node {node} combines incompatible SHACL-AF roles {name_a} and {name_b}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn collect_valid_annotation_owners(idx: &TripleIndex, ctx: &AfParseCtx) -> BTreeSet<Term> {
    let rdf_type = Term::iri(RDF_TYPE);
    let mut valid_owners: BTreeSet<Term> = BTreeSet::new();
    for pred in ["sparql", "validator", "nodeValidator", "propertyValidator"] {
        for t in idx.match_pattern(None, Some(&sh(pred)), None) {
            valid_owners.insert(t.object.clone());
        }
    }
    for cls in [
        "SPARQLConstraint",
        "SPARQLSelectValidator",
        "SPARQLAskValidator",
        "NodeShape",
        "PropertyShape",
    ] {
        for s in idx.subjects_of(&rdf_type, &sh(cls)) {
            valid_owners.insert(s.clone());
        }
    }
    for pred in ["select", "ask"] {
        for t in idx.match_pattern(None, Some(&sh(pred)), None) {
            if !ctx.function_nodes.contains(&t.subject)
                && !ctx.sparql_target_nodes.contains(&t.subject)
            {
                valid_owners.insert(t.subject.clone());
            }
        }
    }
    for t in idx.match_pattern(None, Some(&sh("expression")), None) {
        if non_shape_role_of(ctx, &t.subject).is_none() {
            valid_owners.insert(t.subject.clone());
        }
    }
    valid_owners
}

fn check_annotation_owners(
    idx: &TripleIndex,
    ctx: &AfParseCtx,
    annotation_owners: &BTreeSet<Term>,
) -> Result<(), AfError> {
    if annotation_owners.is_empty() {
        return Ok(());
    }
    let valid_owners = collect_valid_annotation_owners(idx, ctx);
    for owner in annotation_owners {
        if let Some(role) = non_shape_role_of(ctx, owner) {
            return Err(AfError::new(
                AfRefusalKind::UnsupportedAfConstruct,
                format!(
                    "sh:resultAnnotation on {role} node {owner} is not allowed (invalid annotation owner)"
                ),
            ));
        }
        if !valid_owners.contains(owner) {
            return Err(AfError::new(
                AfRefusalKind::UnsupportedAfConstruct,
                format!(
                    "sh:resultAnnotation on {owner} requires a valid shape, sh:SPARQLConstraint, or validator owner"
                ),
            ));
        }
    }
    Ok(())
}

fn check_disjoint_af_roles(
    idx: &TripleIndex,
    ctx: &AfParseCtx,
    annotation_owners: &BTreeSet<Term>,
) -> Result<(), AfError> {
    check_shape_af_owners_disjoint(ctx)?;
    check_non_shape_roles_pairwise_disjoint(ctx)?;
    check_annotation_owners(idx, ctx, annotation_owners)
}

/// Extract and validate all 6 SHACL-AF pillars from a shapes [`TripleIndex`], returning valid
/// parsed declarations alongside any first `Malformed(2)` error so callers can still run
/// `stratify_af_program` before surfacing `Malformed(2)`.
///
/// Guarantees `Refused(3)` strictly dominates `Malformed(2)` across all 6 pillars, disjoint AF
/// node-role checks, and orphan predicate checks.
///
/// # Errors
/// Returns [`AfError`] immediately on any `Refused(3)` violation (cycles, depth/node budget,
/// missing `sh:annotationProperty`, disjoint AF role collision, or orphaned AF predicate).
pub fn parse_af_document_partial(idx: &TripleIndex) -> Result<PartialAfParse, AfError> {
    let mut ctx = AfParseCtx::default();
    seed_af_node_roles(idx, &mut ctx);

    let targets = parse_targets(idx, &mut ctx)?;
    let functions = parse_functions(idx, &mut ctx)?;
    let expr_constraints = parse_expr_constraints(idx, &mut ctx)?;
    let rules = parse_rules(idx, &mut ctx)?;

    // Also validate every sh:resultAnnotation anywhere in the shapes graph (e.g. on sh:sparql constraints).
    let mut annotations: BTreeMap<Term, Vec<ResultAnnotation>> = BTreeMap::new();
    let mut owners: BTreeSet<Term> = BTreeSet::new();
    for t in idx.match_pattern(None, Some(&sh("resultAnnotation")), None) {
        owners.insert(t.subject.clone());
    }
    for owner in &owners {
        let parsed = parse_annotations(idx, owner, &mut ctx)?;
        annotations.insert(owner.clone(), parsed);
    }

    check_disjoint_af_roles(idx, &ctx, &owners)?;

    // Refuse any SHACL-AF predicate triple not consumed by a valid AF declaration (fail closed).
    for t in idx.triples() {
        if crate::ontology::shacl_parse_rdf::is_af_predicate(&t.predicate)
            && !ctx
                .consumed
                .contains(&(t.subject.clone(), t.predicate.clone()))
        {
            return Err(AfError::new(
                AfRefusalKind::UnsupportedAfConstruct,
                format!(
                    "orphaned or misplaced SHACL-AF predicate `{}` on {}",
                    t.predicate, t.subject
                ),
            ));
        }
    }

    Ok(PartialAfParse {
        doc: AfDocument {
            targets,
            annotations,
            functions,
            expr_constraints,
            rules,
        },
        first_malformed: ctx.first_malformed,
    })
}

/// Extract and validate all 6 SHACL-AF pillars from a shapes [`TripleIndex`].
///
/// Guarantees `Refused(3)` strictly dominates `Malformed(2)` across all 6 pillars, disjoint AF
/// node-role checks, and orphan checks.
///
/// # Errors
/// Returns [`AfError`] on cycles, depth/node budget violations, missing `sh:annotationProperty`,
/// disjoint AF role collisions, orphaned/misplaced AF predicates, or malformed declarations.
pub fn parse_af_document(idx: &TripleIndex) -> Result<AfDocument, AfError> {
    let partial = parse_af_document_partial(idx)?;
    if let Some(err) = partial.first_malformed {
        return Err(err);
    }
    Ok(partial.doc)
}
