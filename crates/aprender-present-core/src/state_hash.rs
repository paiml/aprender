//! #8662 Row D3: Deterministic, cross-target (`wasm32` / `x86_64` / `aarch64`),
//! endian-independent BLAKE3 `state_hash` over widget/layout state snapshots.
//!
//! Guarantees:
//! - `-0.0_f32` is canonicalized to `+0.0_f32` before bit encoding.
//! - All floats use IEEE-754 `to_bits().to_le_bytes()`.
//! - All lengths and counts are encoded as `u64::to_le_bytes()` (never `usize::to_ne_bytes()`).
//! - Non-finite floats (`NaN`, `+/-Infinity`) fail closed with [`StateHashError::NonFiniteFloat`].

use serde::{Deserialize, Serialize};
use std::fmt;

/// Domain separation prefix for canonical widget/layout state digests.
const DOMAIN_SEP: &[u8] = b"presentar-state-hash-v1\0";

/// Canonical snapshot of a widget/layout node for cross-target `state_hash` verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateNode {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub visible: bool,
    pub dirty: bool,
    pub label: String,
    pub children: Vec<StateNode>,
}

/// 256-bit canonical BLAKE3 digest of a [`StateNode`] tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateDigest([u8; 32]);

impl StateDigest {
    /// Raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase 64-character hex encoding.
    #[must_use]
    pub fn to_hex(&self) -> String {
        blake3::Hash::from_bytes(self.0).to_hex().to_string()
    }
}

impl fmt::Display for StateDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Refusal error when canonicalizing a [`StateNode`] tree for hashing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateHashError {
    /// A coordinate or dimension was `NaN` or `+/-Infinity`.
    NonFiniteFloat { field: &'static str, path: String },
}

impl fmt::Display for StateHashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteFloat { field, path } => {
                write!(
                    f,
                    "non-finite float in state_hash field `{field}` at node `{path}`"
                )
            }
        }
    }
}

impl std::error::Error for StateHashError {}

fn hash_f32(
    hasher: &mut blake3::Hasher,
    value: f32,
    field: &'static str,
    path: &str,
) -> Result<(), StateHashError> {
    if !value.is_finite() {
        return Err(StateHashError::NonFiniteFloat {
            field,
            path: path.to_string(),
        });
    }
    let norm = if value == 0.0 { 0.0_f32 } else { value };
    hasher.update(&norm.to_bits().to_le_bytes());
    Ok(())
}

fn hash_node(
    hasher: &mut blake3::Hasher,
    node: &StateNode,
    path: &str,
) -> Result<(), StateHashError> {
    hasher.update(b"\x1en");
    hash_f32(hasher, node.x, "x", path)?;
    hash_f32(hasher, node.y, "y", path)?;
    hash_f32(hasher, node.width, "width", path)?;
    hash_f32(hasher, node.height, "height", path)?;
    hasher.update(&[u8::from(node.visible), u8::from(node.dirty)]);
    hasher.update(&(node.label.len() as u64).to_le_bytes());
    hasher.update(node.label.as_bytes());
    hasher.update(&(node.children.len() as u64).to_le_bytes());
    for (idx, child) in node.children.iter().enumerate() {
        let child_path = format!("{path}/{idx}");
        hash_node(hasher, child, &child_path)?;
    }
    Ok(())
}

/// Compute the deterministic, endian-independent BLAKE3 `state_hash` of a [`StateNode`] tree.
///
/// # Errors
/// Returns [`StateHashError::NonFiniteFloat`] if any node has a `NaN` or infinite float.
pub fn hash_state_node(root: &StateNode) -> Result<StateDigest, StateHashError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_SEP);
    hash_node(&mut hasher, root, "root")?;
    Ok(StateDigest(*hasher.finalize().as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical_tree() -> StateNode {
        StateNode {
            x: 0.0,
            y: 0.0,
            width: 800.0,
            height: 600.0,
            visible: true,
            dirty: false,
            label: "app-root".to_string(),
            children: vec![
                StateNode {
                    x: 16.0,
                    y: 24.5,
                    width: 240.0,
                    height: 32.0,
                    visible: true,
                    dirty: true,
                    label: "header".to_string(),
                    children: Vec::new(),
                },
                StateNode {
                    x: 16.0,
                    y: 72.0,
                    width: 768.0,
                    height: 512.0,
                    visible: true,
                    dirty: false,
                    label: "canvas".to_string(),
                    children: Vec::new(),
                },
            ],
        }
    }

    #[test]
    fn d3_identical_state_produces_identical_digest() {
        let tree = canonical_tree();
        let first = hash_state_node(&tree).expect("valid tree hashes");
        let second = hash_state_node(&tree).expect("repeated hash succeeds");
        assert_eq!(first, second);
        assert_eq!(first.to_hex().len(), 64);
    }

    #[test]
    fn d3_negative_zero_canonicalizes_to_positive_zero() {
        let pos = canonical_tree();
        let mut neg = canonical_tree();
        neg.x = -0.0;
        neg.y = -0.0;
        neg.children[0].x = -0.0;
        let mut pos_child = pos.clone();
        pos_child.children[0].x = 0.0;
        assert_eq!(
            hash_state_node(&pos_child).expect("pos zero"),
            hash_state_node(&neg).expect("neg zero")
        );
    }

    #[test]
    fn d3_non_finite_floats_fail_closed() {
        for (bad_val, field_name) in [
            (f32::NAN, "x"),
            (f32::INFINITY, "width"),
            (f32::NEG_INFINITY, "height"),
        ] {
            let mut tree = canonical_tree();
            match field_name {
                "x" => tree.x = bad_val,
                "width" => tree.children[0].width = bad_val,
                _ => tree.children[1].height = bad_val,
            }
            let err = hash_state_node(&tree).expect_err("non-finite float must fail closed");
            assert!(
                matches!(err, StateHashError::NonFiniteFloat { field, .. } if field == field_name),
                "unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn d3_golden_digest_vector_for_canonical_tree() {
        let digest = hash_state_node(&canonical_tree()).expect("canonical tree hashes");
        // Verify exact pinned BLAKE3 hex vector (endian- and pointer-width-independent).
        assert_eq!(
            digest.to_hex(),
            "1c6998fa46270cdb24b27edc308e13d7e6f242ab4bbb886b52f245176e5b8c5b"
        );
    }

    #[test]
    fn d3_single_field_mutation_changes_digest() {
        let base_tree = canonical_tree();
        let base = hash_state_node(&base_tree).expect("base hashes");

        let mut mut_x = base_tree.clone();
        mut_x.x = 1.0;
        assert_ne!(hash_state_node(&mut_x).expect("x"), base);

        let mut mut_vis = base_tree.clone();
        mut_vis.visible = false;
        assert_ne!(hash_state_node(&mut_vis).expect("visible"), base);

        let mut mut_dirty = base_tree.clone();
        mut_dirty.dirty = true;
        assert_ne!(hash_state_node(&mut_dirty).expect("dirty"), base);

        let mut mut_label = base_tree.clone();
        mut_label.label.push('!');
        assert_ne!(hash_state_node(&mut_label).expect("label"), base);

        let mut mut_order = base_tree;
        mut_order.children.swap(0, 1);
        assert_ne!(hash_state_node(&mut_order).expect("child order"), base);
    }
}
