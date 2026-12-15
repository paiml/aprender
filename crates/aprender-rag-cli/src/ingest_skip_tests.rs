//! Regression tests for the source-less skip in `attach_assets`.

use super::*;

#[test]
fn source_less_doc_and_chunk_stay_unbound_instead_of_aborting() {
    let mut idx = PersistedIndex {
        chunks: vec![PersistedChunk {
            content: "orphan".into(),
            title: None,
            source: None,
            asset_id: String::new(),
            start_secs: None,
            end_secs: None,
        }],
        ..Default::default()
    };
    let docs = [Document::new("source-less body")];
    attach_assets(Path::new("."), "root", &docs, &mut idx)
        .expect("a source-less document or chunk must be kept, not abort the run");
    assert_eq!(idx.chunks.len(), 1, "the chunk is kept");
    assert!(idx.chunks[0].asset_id.is_empty(), "and stays unbound");
}

#[test]
fn unreadable_file_is_skipped_and_other_docs_still_get_assets() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base = tmp.path();
    let good = base.join("good.txt");
    fs::write(&good, "readable body").expect("write good");
    // A path that does not exist: fs::read fails for it.
    let missing = base.join("missing.txt");

    let mut bad_doc = Document::new("unreadable body");
    bad_doc.source = Some(missing.to_string_lossy().into_owned());
    let mut good_doc = Document::new("readable body");
    good_doc.source = Some(good.to_string_lossy().into_owned());

    let chunk = |content: &str, source: &std::path::Path| PersistedChunk {
        content: content.into(),
        title: None,
        source: Some(source.to_string_lossy().into_owned()),
        asset_id: String::new(),
        start_secs: None,
        end_secs: None,
    };
    let mut idx = PersistedIndex {
        chunks: vec![
            chunk("unreadable body", &missing),
            chunk("readable body", &good),
        ],
        ..Default::default()
    };
    attach_assets(base, "root", &[bad_doc, good_doc], &mut idx)
        .expect("one unreadable file must not abort the run");

    assert_eq!(idx.assets.len(), 1, "only the readable file gets an asset");
    assert!(
        idx.chunks[0].asset_id.is_empty(),
        "unreadable chunk stays unbound"
    );
    assert_eq!(
        idx.chunks[0].source.as_deref(),
        Some("root/missing.txt"),
        "unreadable chunk source is canonicalized, not the absolute host path"
    );
    assert_eq!(idx.chunks[1].asset_id, crate::sha256_hex(b"readable body"));
    assert_eq!(idx.chunks[1].source.as_deref(), Some("root/good.txt"));
}
