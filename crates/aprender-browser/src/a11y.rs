//! Sound accessibility-tree pruner with single enforced byte budget (`BR-005`).
//!
//! Uses an interactive-roles-first priority queue (`BinaryHeap`), enforces a strict
//! byte ceiling (`default = 12,288` bytes, `max_nodes = 400`), and returns
//! `{ truncated, frontier }` so callers can drill into omitted subtrees via `selector_root`.

use aprender_cdp::BackendNodeId;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Default maximum serialized byte budget for a pruned A11y tree.
pub const DEFAULT_A11Y_MAX_BYTES: usize = 12_288;
/// Default maximum node count for a pruned A11y tree.
pub const DEFAULT_A11Y_MAX_NODES: usize = 400;

/// Single enforced A11y pruning budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct A11yBudget {
    /// Strict maximum serialized JSON bytes.
    pub max_bytes: usize,
    /// Strict maximum node count.
    pub max_nodes: usize,
}

impl Default for A11yBudget {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_A11Y_MAX_BYTES,
            max_nodes: DEFAULT_A11Y_MAX_NODES,
        }
    }
}

/// Minimal normalized accessibility node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct A11yNode {
    /// Stable CDP backend DOM node ID.
    pub backend_node_id: BackendNodeId,
    /// ARIA / AX role (`button`, `link`, `textbox`, `heading`, `generic`, ...).
    pub role: String,
    /// Accessible name (caller must redact before returning if needed).
    pub name: String,
    /// Tree depth from root (`0` = root).
    pub depth: u16,
    /// Child node backend IDs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<BackendNodeId>,
}

/// Output of `prune_a11y_tree`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunedA11yTree {
    /// Selected nodes ordered by priority (interactive roles first, shallower first).
    pub nodes: Vec<A11yNode>,
    /// Actual serialized byte size of `nodes` (guaranteed `<= budget.max_bytes`).
    pub bytes_used: usize,
    /// True iff one or more input nodes were omitted due to byte or node budget.
    pub truncated: bool,
    /// Backend IDs of highest-priority omitted nodes for `selector_root` drill-down.
    pub frontier: Vec<BackendNodeId>,
}

fn role_priority(role: &str) -> u8 {
    match role.to_ascii_lowercase().as_str() {
        "button" | "link" | "textbox" | "searchbox" | "combobox" | "checkbox" | "radio"
        | "switch" | "menuitem" | "tab" | "slider" | "spinbutton" | "option" => 3,
        "heading" | "navigation" | "main" | "form" | "dialog" | "alertdialog" | "alert" => 2,
        "region" | "list" | "listitem" | "table" | "row" | "cell" | "img" => 1,
        _ => 0,
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ScoredNode {
    priority: u8,
    depth: u16,
    seq: usize,
    node: A11yNode,
}

impl Ord for ScoredNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for ScoredNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Prune `nodes` using an interactive-roles-first priority queue under `budget`.
#[must_use]
pub fn prune_a11y_tree(nodes: Vec<A11yNode>, budget: A11yBudget) -> PrunedA11yTree {
    let mut heap = BinaryHeap::with_capacity(nodes.len());
    for (seq, node) in nodes.into_iter().enumerate() {
        let priority = role_priority(&node.role);
        heap.push(ScoredNode {
            priority,
            depth: node.depth,
            seq,
            node,
        });
    }

    let mut kept = Vec::new();
    let mut frontier = Vec::new();
    let mut truncated = false;
    // Account for JSON array wrapper `[]`.
    let mut bytes_used = 2usize;

    while let Some(item) = heap.pop() {
        let node_bytes = serde_json::to_vec(&item.node).map_or(usize::MAX, |v| v.len());
        let sep = usize::from(!kept.is_empty());
        let next_bytes = bytes_used.saturating_add(sep).saturating_add(node_bytes);

        if kept.len() < budget.max_nodes && next_bytes <= budget.max_bytes {
            kept.push(item.node);
            bytes_used = next_bytes;
        } else {
            truncated = true;
            if frontier.len() < 32 {
                frontier.push(item.node.backend_node_id);
            }
        }
    }

    PrunedA11yTree {
        nodes: kept,
        bytes_used,
        truncated,
        frontier,
    }
}
