//! #8662 Row D3: Deterministic, cross-target (`wasm32` / `x86_64` / `aarch64`),
//! endian-independent BLAKE3 `state_hash` over widget/layout state snapshots.
//!
//! Guarantees:
//! - `-0.0_f32` is canonicalized to `+0.0_f32` before bit encoding.
//! - All floats use IEEE-754 `to_bits().to_le_bytes()`.
//! - All lengths and counts are encoded as `u64::to_le_bytes()` (never `usize::to_ne_bytes()`).
//! - Non-finite floats (`NaN`, `+/-Infinity`) fail closed with [`StateHashError::NonFiniteFloat`].

#[cfg(feature = "digest")]
use serde::{Deserialize, Serialize};
#[cfg(feature = "digest")]
use std::fmt;

/// Domain separation prefix for canonical widget/layout state digests.
#[cfg(feature = "digest")]
const DOMAIN_SEP: &[u8] = b"presentar-state-hash-v1\0";

/// Canonical snapshot of a widget/layout node for cross-target `state_hash` verification.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "digest", derive(Serialize, Deserialize))]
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
#[cfg(feature = "digest")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateDigest([u8; 32]);

#[cfg(feature = "digest")]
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

#[cfg(feature = "digest")]
impl fmt::Display for StateDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Refusal error when canonicalizing a [`StateNode`] tree for hashing.
#[cfg(feature = "digest")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateHashError {
    /// A coordinate or dimension was `NaN` or `+/-Infinity`.
    NonFiniteFloat { field: &'static str, path: String },
}

#[cfg(feature = "digest")]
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

#[cfg(feature = "digest")]
impl std::error::Error for StateHashError {}

#[cfg(feature = "digest")]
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

#[cfg(feature = "digest")]
fn hash_node(
    hasher: &mut blake3::Hasher,
    node: &StateNode,
    path: &str,
) -> Result<(), StateHashError> {
    // Exhaustive destructuring (no `..` wildcard) ensures adding any field to `StateNode`
    // is a compile error until explicitly canonicalized into the BLAKE3 digest.
    let StateNode {
        x,
        y,
        width,
        height,
        visible,
        dirty,
        label,
        children,
    } = node;
    hasher.update(b"\x1en");
    hash_f32(hasher, *x, "x", path)?;
    hash_f32(hasher, *y, "y", path)?;
    hash_f32(hasher, *width, "width", path)?;
    hash_f32(hasher, *height, "height", path)?;
    hasher.update(&[u8::from(*visible), u8::from(*dirty)]);
    hasher.update(&(label.len() as u64).to_le_bytes());
    hasher.update(label.as_bytes());
    hasher.update(&(children.len() as u64).to_le_bytes());
    for (idx, child) in children.iter().enumerate() {
        let child_path = format!("{path}/{idx}");
        hash_node(hasher, child, &child_path)?;
    }
    Ok(())
}

/// Compute the deterministic, endian-independent BLAKE3 `state_hash` of a [`StateNode`] tree.
///
/// # Errors
/// Returns [`StateHashError::NonFiniteFloat`] if any node has a `NaN` or infinite float.
#[cfg(feature = "digest")]
pub fn hash_state_node(root: &StateNode) -> Result<StateDigest, StateHashError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_SEP);
    hash_node(&mut hasher, root, "root")?;
    Ok(StateDigest(*hasher.finalize().as_bytes()))
}

#[cfg(all(test, feature = "digest"))]
#[path = "state_hash_tests.rs"]
mod tests;
