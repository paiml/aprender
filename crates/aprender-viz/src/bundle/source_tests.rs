//! Tests for the in-memory part source (`bundle` feature).

use std::collections::BTreeMap;

use crate::bundle::decode::BundleError;
use crate::bundle::source::{MemorySource, PartSource};

fn source() -> MemorySource {
    let mut parts = BTreeMap::new();
    parts.insert("cells".to_string(), b"cell bytes".to_vec());
    MemorySource::new(parts)
}

#[test]
fn memory_source_returns_the_bytes_of_a_known_part() {
    assert_eq!(source().fetch("cells").expect("known part fetches"), b"cell bytes".to_vec());
}

#[test]
fn memory_source_refuses_an_unknown_part_by_name() {
    assert_eq!(
        source().fetch("missing"),
        Err(BundleError::MissingPart { name: "missing".to_string() })
    );
}

#[test]
fn a_reference_to_a_source_is_a_source() {
    let src = source();
    let by_ref: &MemorySource = &src;
    assert_eq!(by_ref.fetch("cells").expect("a reference fetches"), b"cell bytes".to_vec());
}
