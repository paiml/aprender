//! L6 PR 2 first tests (FS-1011-NB / R291e,i): the named-entry container and the
//! Merkle DAG record reject a flipped checkpoint byte and a 2-node cycle.
#![allow(missing_docs)]

use apr_format::entries::{EntryContainer, EntryContainerWriter, ENTRY_ALIGNMENT};
use apr_format::merkle_record::{DagNode, MerkleRecord, RecordError};

fn sha_hex(bytes: &[u8]) -> String {
    apr_format::entries::sha256_hex(bytes)
}

fn container() -> Vec<u8> {
    let mut w = EntryContainerWriter::new();
    w.add(
        "checkpoint/step-0001",
        "application/octet-stream",
        &[7u8; 100],
    )
    .unwrap();
    w.add(
        "notebook/orbit.nb.yaml",
        "application/yaml",
        b"notebook: orbit\n",
    )
    .unwrap();
    w.finish().unwrap()
}

#[test]
fn entries_round_trip_aligned_and_hashed() {
    let bytes = container();
    let c = EntryContainer::parse(&bytes).unwrap();
    assert_eq!(c.entries().len(), 2);
    for e in c.entries() {
        assert_eq!(
            e.offset % ENTRY_ALIGNMENT as u64,
            0,
            "entry {} unaligned",
            e.name
        );
    }
    assert_eq!(c.get("checkpoint/step-0001").unwrap(), &[7u8; 100][..]);
    assert_eq!(
        c.entry("checkpoint/step-0001").unwrap().sha256,
        sha_hex(&[7u8; 100])
    );
    c.verify_all().unwrap();
}

#[test]
fn flipped_checkpoint_byte_is_rejected() {
    let mut bytes = container();
    let off = EntryContainer::parse(&bytes)
        .unwrap()
        .entry("checkpoint/step-0001")
        .unwrap()
        .offset as usize;
    bytes[off + 3] ^= 0x01;
    let c = EntryContainer::parse(&bytes).unwrap();
    assert!(c.verify_all().is_err());
    assert!(c.get("checkpoint/step-0001").is_err());
    // the untouched entry still reads
    assert!(c.get("notebook/orbit.nb.yaml").is_ok());
}

#[test]
fn duplicate_names_and_truncation_are_rejected() {
    let mut w = EntryContainerWriter::new();
    w.add("a", "x/y", b"1").unwrap();
    assert!(w.add("a", "x/y", b"2").is_err());
    let bytes = container();
    assert!(EntryContainer::parse(&bytes[..bytes.len() - 5]).is_err());
}

fn node(id: &str, deps: &[&str], out: &[u8]) -> DagNode {
    DagNode {
        id: id.into(),
        decl_sha256: sha_hex(id.as_bytes()),
        deps: deps.iter().map(|s| s.to_string()).collect(),
        output_entry: Some(format!("out/{id}")),
        output_sha256: sha_hex(out),
    }
}

#[test]
fn two_node_cycle_is_rejected() {
    let nodes = vec![node("a", &["b"], b"A"), node("b", &["a"], b"B")];
    assert!(matches!(
        MerkleRecord::build("orbit", nodes),
        Err(RecordError::Cycle(_))
    ));
}

#[test]
fn self_loop_unknown_dep_and_duplicate_id_are_rejected() {
    assert!(matches!(
        MerkleRecord::build("orbit", vec![node("a", &["a"], b"A")]),
        Err(RecordError::Cycle(_))
    ));
    assert!(matches!(
        MerkleRecord::build("orbit", vec![node("a", &["zz"], b"A")]),
        Err(RecordError::UnknownDep { .. })
    ));
    assert!(matches!(
        MerkleRecord::build("orbit", vec![node("a", &[], b"A"), node("a", &[], b"B")]),
        Err(RecordError::DuplicateId(_))
    ));
}

#[test]
fn record_binds_container_and_detects_flipped_byte() {
    let mut w = EntryContainerWriter::new();
    w.add("out/init", "application/octet-stream", b"state0")
        .unwrap();
    w.add("out/step", "application/octet-stream", b"state1")
        .unwrap();
    let bytes = w.finish().unwrap();
    let rec = MerkleRecord::build(
        "orbit",
        vec![
            node("init", &[], b"state0"),
            node("step", &["init"], b"state1"),
        ],
    )
    .unwrap();
    rec.verify().unwrap();
    let c = EntryContainer::parse(&bytes).unwrap();
    rec.verify_against(&c).unwrap();

    let mut bad = bytes.clone();
    let off = c.entry("out/step").unwrap().offset as usize;
    bad[off] ^= 0x80;
    let c2 = EntryContainer::parse(&bad).unwrap();
    assert!(rec.verify_against(&c2).is_err());
}

#[test]
fn upstream_change_changes_downstream_and_root() {
    let a = MerkleRecord::build(
        "orbit",
        vec![node("init", &[], b"s0"), node("step", &["init"], b"s1")],
    )
    .unwrap();
    let b = MerkleRecord::build(
        "orbit",
        vec![node("init", &[], b"s0x"), node("step", &["init"], b"s1")],
    )
    .unwrap();
    assert_ne!(a.node_hash("step"), b.node_hash("step"));
    assert_ne!(a.root(), b.root());
    // tampering a stored hash after build fails verify()
    let mut t = a.clone();
    t.nodes_mut_for_test()[0].output_sha256 = sha_hex(b"evil");
    assert!(t.verify().is_err());
}
