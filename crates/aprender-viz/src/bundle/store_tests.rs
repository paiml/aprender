//! Tests for the shared part store and the loader (`bundle` feature).
//!
//! Every bundle is written by `BundleWriter`, the same way `write_tests.rs` writes one: an eager
//! `cells` part and a lazy `notes` part. The two hold different values, so their digests differ
//! and a digest edit can only hit the entry it names.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};

use crate::bundle::decode::{BundleError, Mismatch};
use crate::bundle::manifest::{Manifest, PartKind};
use crate::bundle::write::BundleWriter;

use super::{LazyStep, Loader, OpenBundle, SharedStore, SupplyError};

/// Three rows of Int64 `n`, one record batch.
fn fixture(values: Vec<i64>) -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))])
        .expect("fixture matches its schema");
    vec![batch]
}

/// The manifest bytes and the part bytes of the fixed two-part bundle.
fn written() -> (Vec<u8>, BTreeMap<String, Vec<u8>>) {
    let mut writer = BundleWriter::new(1.0, "albers");
    writer.add_part("cells", PartKind::Eager, "cells", &fixture(vec![1, 2, 3])).expect("accepted");
    writer.add_part("notes", PartKind::Lazy, "notes", &fixture(vec![4, 5, 6])).expect("accepted");
    writer.finish().expect("bundle finishes")
}

fn part(parts: &BTreeMap<String, Vec<u8>>, name: &str) -> Vec<u8> {
    parts.get(name).expect("part is written").clone()
}

/// A store holding the named parts from `parts`, and nothing else.
fn store_with(parts: &BTreeMap<String, Vec<u8>>, names: &[&str]) -> SharedStore {
    let store = SharedStore::new();
    for name in names {
        store.insert(name, part(parts, name));
    }
    store
}

/// Open over `store`, and return the refusal. Panics if the open succeeds.
fn open_err(manifest: &[u8], store: SharedStore) -> BundleError {
    match Loader::from_manifest(manifest).expect("manifest parses").open(store) {
        Ok(_) => panic!("open should be refused"),
        Err(e) => e,
    }
}

/// Open over `store`, expecting success.
fn open_ok(manifest: &[u8], store: SharedStore) -> OpenBundle {
    match Loader::from_manifest(manifest).expect("manifest parses").open(store) {
        Ok(opened) => opened,
        Err(e) => panic!("open should succeed, got {e}"),
    }
}

/// The manifest with one hex digit of the named part's sha256 changed.
fn flip_digest_digit(manifest: &[u8], name: &str) -> Vec<u8> {
    let parsed = Manifest::parse(manifest).expect("manifest parses");
    let digest =
        parsed.parts.iter().find(|p| p.name == name).expect("part is listed").sha256.clone();
    let mut chars: Vec<char> = digest.chars().collect();
    chars[0] = if chars[0] == '0' { '1' } else { '0' };
    let flipped: String = chars.into_iter().collect();
    let text = String::from_utf8(manifest.to_vec()).expect("manifest is utf8");
    assert_eq!(text.matches(&digest).count(), 1, "the digest appears exactly once");
    let edited = text.replacen(&digest, &flipped, 1);
    assert_ne!(edited, text, "the digest was found and changed");
    edited.into_bytes()
}

#[test]
fn eager_open_requests_each_eager_part_once_and_no_lazy_part() {
    let (manifest, parts) = written();
    let store = store_with(&parts, &["cells"]);
    let loader = Loader::from_manifest(&manifest).expect("manifest parses");
    assert_eq!(loader.eager_names(), ["cells"]);
    let opened = loader.open(store.clone()).expect("eager part verifies");
    assert_eq!(store.requests(), ["cells"]);
    assert_eq!(opened.eager_rows("cells"), Some(3));
    assert_eq!(opened.eager_rows("notes"), None, "a lazy table is not an eager one");
    assert_eq!(opened.lazy_name("notes").as_deref(), Some("notes"));
    assert_eq!(opened.lazy_name("cells"), None, "an eager table has no lazy part");
    assert_eq!(opened.part_names(), ["cells", "notes"]);
}

#[test]
fn eager_part_missing_from_the_store_refuses_open_naming_it() {
    let (manifest, _) = written();
    let err = open_err(&manifest, SharedStore::new());
    assert_eq!(err, BundleError::MissingPart { name: "cells".to_string() });
    assert!(err.to_string().contains("cells"), "the message names the part: {err}");
}

#[test]
fn lazy_before_insert_is_refused_by_name_and_not_cached() {
    let (manifest, parts) = written();
    let store = store_with(&parts, &["cells"]);
    let opened = open_ok(&manifest, store.clone());
    match opened.lazy("notes") {
        Err(BundleError::MissingPart { name }) => assert_eq!(name, "notes"),
        other => panic!("expected a MissingPart for notes, got {other:?}"),
    }
    assert_eq!(store.requests(), ["cells"], "an absent part is not requested");
    store.insert("notes", part(&parts, "notes"));
    assert_eq!(opened.lazy("notes").expect("lazy part decodes once supplied"), 3);
}

#[test]
fn lazy_after_insert_is_fetched_once_and_a_second_call_adds_no_request() {
    let (manifest, parts) = written();
    let store = store_with(&parts, &["cells"]);
    let opened = open_ok(&manifest, store.clone());
    store.insert("notes", part(&parts, "notes"));
    assert_eq!(opened.lazy("notes").expect("first call decodes"), 3);
    assert_eq!(opened.lazy("notes").expect("second call is cached"), 3);
    assert_eq!(store.requests(), ["cells", "notes"]);
}

#[test]
fn lazy_unknown_table_is_refused_with_no_table() {
    let (manifest, parts) = written();
    let opened = open_ok(&manifest, store_with(&parts, &["cells"]));
    assert_eq!(opened.lazy("nope"), Err(BundleError::NoTable { table: "nope".to_string() }));
}

#[test]
fn digest_digit_flipped_in_eager_entry_refuses_open_naming_the_part() {
    let (manifest, parts) = written();
    let bad = flip_digest_digit(&manifest, "cells");
    let err = open_err(&bad, store_with(&parts, &["cells", "notes"]));
    assert_eq!(
        err,
        BundleError::PartMismatch { name: "cells".to_string(), what: Mismatch::Sha256 }
    );
    assert!(err.to_string().contains("cells"), "the message names the part: {err}");
}

#[test]
fn digest_digit_flipped_in_lazy_entry_is_refused_on_first_use_naming_the_part() {
    let (manifest, parts) = written();
    let bad = flip_digest_digit(&manifest, "notes");
    let store = store_with(&parts, &["cells", "notes"]);
    let opened = open_ok(&bad, store.clone());
    let expected = BundleError::PartMismatch { name: "notes".to_string(), what: Mismatch::Sha256 };
    assert_eq!(opened.lazy("notes"), Err(expected));
}

#[test]
fn flipped_byte_in_eager_part_refuses_open_naming_the_part() {
    let (manifest, parts) = written();
    let mut cells = part(&parts, "cells");
    let mid = cells.len() / 2;
    cells[mid] ^= 0x01;
    let store = store_with(&parts, &["notes"]);
    store.insert("cells", cells);
    let err = open_err(&manifest, store);
    assert_eq!(
        err,
        BundleError::PartMismatch { name: "cells".to_string(), what: Mismatch::Sha256 }
    );
    assert!(err.to_string().contains("cells"), "the message names the part: {err}");
}

#[test]
fn flipped_byte_in_lazy_part_is_refused_on_first_use_and_the_refusal_is_cached() {
    let (manifest, parts) = written();
    let mut notes = part(&parts, "notes");
    let mid = notes.len() / 2;
    notes[mid] ^= 0x01;
    let store = store_with(&parts, &["cells"]);
    store.insert("notes", notes);
    let opened = open_ok(&manifest, store.clone());
    let expected = BundleError::PartMismatch { name: "notes".to_string(), what: Mismatch::Sha256 };
    assert_eq!(opened.lazy("notes"), Err(expected.clone()), "first use is refused");
    assert_eq!(opened.lazy("notes"), Err(expected), "the refusal is returned again");
    assert_eq!(store.requests(), ["cells", "notes"], "the source is asked once for notes");
}

/// The committed MAP-4 browser smoke fixture (`tests/map4_smoke/bundle/`): the manifest and the
/// two parts of the fixed bundle, written as files. The browser page reads them over HTTP.
///
/// Rebuilding is a deliberate act: `MAP4_FIXTURE_REGEN=1 cargo test ...` writes the files first,
/// then the same comparison runs. Without the env var the test only compares, so a hand edit of
/// a committed file, or a writer change that moves the bytes, fails here.
#[test]
fn the_committed_smoke_fixture_is_reproducible() {
    let (manifest, parts) = written();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/map4_smoke/bundle");
    if std::env::var_os("MAP4_FIXTURE_REGEN").is_some() {
        std::fs::create_dir_all(&dir).expect("fixture directory can be created");
        std::fs::write(dir.join("manifest.json"), &manifest).expect("manifest is written");
        for (name, bytes) in &parts {
            std::fs::write(dir.join(name), bytes).expect("part is written");
        }
    }
    let committed = std::fs::read(dir.join("manifest.json")).expect("committed manifest exists");
    assert_eq!(committed, manifest, "committed manifest.json is the fresh writer output");
    for (name, bytes) in &parts {
        let on_disk = std::fs::read(dir.join(name)).expect("committed part exists");
        assert_eq!(&on_disk, bytes, "committed part `{name}` is the fresh writer output");
    }
    let file_count = std::fs::read_dir(&dir).expect("fixture directory is readable").count();
    assert_eq!(file_count, parts.len() + 1, "no file beyond the manifest and its parts");
}

#[test]
fn begin_fetch_grants_one_fetch_per_name_until_insert() {
    let (manifest, parts) = written();
    let store = store_with(&parts, &["cells"]);
    let opened = open_ok(&manifest, store.clone());
    assert!(store.begin_fetch("notes"), "the first caller starts the fetch");
    assert!(!store.begin_fetch("notes"), "an overlapping caller is refused while in flight");
    store.insert("notes", part(&parts, "notes"));
    assert!(!store.begin_fetch("notes"), "once supplied, no fetch begins");
    assert_eq!(opened.lazy("notes").expect("lazy part decodes"), 3);
}

#[test]
fn fail_fetch_releases_the_name_so_a_retry_may_begin() {
    let store = SharedStore::new();
    assert!(store.begin_fetch("notes"));
    store.fail_fetch("notes");
    assert!(store.begin_fetch("notes"), "after a failed fetch a retry may begin");
}

/// Owned part names, as a caller of `from_buffers` supplies them.
fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn check_supplied_refuses_a_name_not_in_the_manifest_naming_it() {
    let (manifest, _) = written();
    let loader = Loader::from_manifest(&manifest).expect("manifest parses");
    let err = loader
        .check_supplied(&names(&["cells", "ghost"]))
        .expect_err("a name the manifest does not list is refused");
    assert_eq!(err, SupplyError::Unknown { name: "ghost".to_string() });
    assert!(err.to_string().contains("ghost"), "the message names the part: {err}");
}

#[test]
fn check_supplied_refuses_a_duplicate_name_naming_it() {
    let (manifest, _) = written();
    let loader = Loader::from_manifest(&manifest).expect("manifest parses");
    let err = loader
        .check_supplied(&names(&["cells", "notes", "cells"]))
        .expect_err("a name supplied twice is refused");
    assert_eq!(err, SupplyError::Duplicate { name: "cells".to_string() });
    assert!(err.to_string().contains("cells"), "the message names the part: {err}");
}

#[test]
fn check_supplied_accepts_each_manifest_name_once_even_when_partial() {
    let (manifest, _) = written();
    let loader = Loader::from_manifest(&manifest).expect("manifest parses");
    assert_eq!(loader.check_supplied(&names(&["cells", "notes"])), Ok(()));
    assert_eq!(
        loader.check_supplied(&names(&["notes"])),
        Ok(()),
        "a missing part is open's refusal"
    );
    assert_eq!(loader.check_supplied(&[]), Ok(()));
}

#[test]
fn lazy_overlap_is_refused_while_the_first_fetch_is_in_flight() {
    let store = SharedStore::new();
    assert_eq!(store.lazy_step("notes"), LazyStep::Fetch, "the first caller fetches");
    assert_eq!(store.lazy_step("notes"), LazyStep::Loading, "an overlapping call is refused");
    assert_eq!(store.lazy_step("notes"), LazyStep::Loading, "and so is a third");
    assert!(!store.contains("notes"), "nothing is stored while the fetch is in flight");
}

#[test]
fn lazy_failed_fetch_releases_the_part_for_a_retry() {
    let store = SharedStore::new();
    assert_eq!(store.lazy_step("notes"), LazyStep::Fetch);
    assert_eq!(store.finish_fetch("notes", Err::<Vec<u8>, &str>("404")), Err("404"));
    assert_eq!(store.lazy_step("notes"), LazyStep::Fetch, "a retry is a fetch, not Loading");
    assert!(!store.contains("notes"), "a failed fetch stores nothing");
}

#[test]
fn lazy_loaded_part_is_not_fetched_again() {
    let (_, parts) = written();
    let bytes = part(&parts, "notes");
    let store = SharedStore::new();
    assert_eq!(store.lazy_step("notes"), LazyStep::Fetch);
    assert_eq!(store.finish_fetch("notes", Ok::<Vec<u8>, &str>(bytes.clone())), Ok(()));
    assert_eq!(store.lazy_step("notes"), LazyStep::Ready, "a loaded part is ready, not refetched");
    assert!(store.contains("notes"));
    assert_eq!(
        crate::bundle::source::PartSource::fetch(&store, "notes").expect("stored"),
        bytes,
        "the stored bytes are the ones given"
    );
}
