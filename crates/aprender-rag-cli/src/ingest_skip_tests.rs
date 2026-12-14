//! Regression tests for the source-less skip in `attach_assets_and_cites`.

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
    attach_assets_and_cites(Path::new("."), "root", &docs, &mut idx)
        .expect("a source-less document or chunk must be kept, not abort the run");
    assert_eq!(idx.chunks.len(), 1, "the chunk is kept");
    assert!(idx.chunks[0].asset_id.is_empty(), "and stays unbound");
}
