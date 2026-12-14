//! CLI Integration Tests (EXTREME TDD - RED Phase)
//!
//! These tests define the expected behavior BEFORE implementation.

// APR-MONO §S #1976: workspace `.clippy.toml` disallowed-methods now applies; allow
// unwrap() in this integration-test crate per aprender-core convention.
#![allow(clippy::disallowed_methods)]

use assert_cmd::Command;
use predicates::prelude::*;
use std::fs;
use tempfile::TempDir;

/// Helper to get CLI command
fn cli() -> Command {
    Command::cargo_bin("aprender-rag").unwrap()
}

// ============================================================================
// INFO COMMAND TESTS
// ============================================================================

#[test]
fn test_info_shows_version() {
    cli()
        .arg("info")
        .assert()
        .success()
        .stdout(predicate::str::contains("Trueno-RAG Pipeline"))
        .stdout(predicate::str::contains("Version:"));
}

#[test]
fn test_info_shows_components() {
    cli()
        .arg("info")
        .assert()
        .success()
        .stdout(predicate::str::contains("Chunkers:"))
        .stdout(predicate::str::contains("Embedders:"))
        .stdout(predicate::str::contains("TF-IDF"));
}

// ============================================================================
// DEMO COMMAND TESTS
// ============================================================================

#[test]
fn test_demo_default_query() {
    cli()
        .arg("demo")
        .assert()
        .success()
        .stdout(predicate::str::contains("Trueno-RAG Demo"))
        .stdout(predicate::str::contains("Indexed"))
        .stdout(predicate::str::contains("Results"));
}

#[test]
fn test_demo_custom_query() {
    cli()
        .args(["demo", "--query", "What is deep learning?"])
        .assert()
        .success()
        .stdout(predicate::str::contains("What is deep learning?"));
}

#[test]
fn test_demo_custom_top_k() {
    cli()
        .args(["demo", "--top-k", "2"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Results (2)").or(predicate::str::contains("Results (")));
}

#[test]
fn test_demo_shows_citations() {
    cli()
        .arg("demo")
        .assert()
        .success()
        .stdout(predicate::str::contains("Citations:"));
}

// ============================================================================
// INDEX COMMAND TESTS
// ============================================================================

#[test]
fn test_index_single_file() {
    let tmp = TempDir::new().unwrap();
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "This is a test document about machine learning.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Indexed"));

    // Verify index was created
    assert!(index_path.exists(), "Index directory should be created");
}

#[test]
fn test_index_directory() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(docs_dir.join("doc1.txt"), "First document about AI.").unwrap();
    fs::write(docs_dir.join("doc2.txt"), "Second document about ML.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("2 documents"));
}

#[test]
fn test_index_with_chunk_size() {
    let tmp = TempDir::new().unwrap();
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "A ".repeat(500)).unwrap(); // Long document

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--chunk-size",
            "100",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("chunks"));
}

#[test]
fn test_index_nonexistent_path_fails() {
    cli()
        .args([
            "index",
            "--path",
            "/nonexistent/path",
            "--output",
            "/tmp/out",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found").or(predicate::str::contains("No such file")));
}

// ============================================================================
// QUERY COMMAND TESTS
// ============================================================================

#[test]
fn test_query_requires_index() {
    let tmp = TempDir::new().unwrap();
    let index_path = tmp.path().join("nonexistent_index");

    cli()
        .args([
            "query",
            "test query",
            "--index",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("index").or(predicate::str::contains("not found")));
}

#[test]
fn test_query_with_index() {
    let tmp = TempDir::new().unwrap();

    // First, create an index
    let doc_path = tmp.path().join("test.txt");
    fs::write(
        &doc_path,
        "Machine learning is a field of artificial intelligence.",
    )
    .unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // Now query
    cli()
        .args([
            "query",
            "What is machine learning?",
            "--index",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Results"));
}

#[test]
fn test_query_json_output() {
    let tmp = TempDir::new().unwrap();

    // Create index
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "Test document content.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // Query with JSON output
    cli()
        .args([
            "query",
            "test",
            "--index",
            index_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("{").and(predicate::str::contains("}")));
}

#[test]
fn test_query_top_k() {
    let tmp = TempDir::new().unwrap();

    // Create index with multiple docs
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();
    for i in 0..5 {
        fs::write(
            docs_dir.join(format!("doc{i}.txt")),
            format!("Document {i} content."),
        )
        .unwrap();
    }

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // Query with limited results
    cli()
        .args([
            "query",
            "document",
            "--index",
            index_path.to_str().unwrap(),
            "--top-k",
            "2",
        ])
        .assert()
        .success();
}

// ============================================================================
// TRANSCRIBE COMMAND TESTS
// ============================================================================

#[test]
fn test_transcribe_dry_run_no_media() {
    let tmp = TempDir::new().unwrap();
    // Empty directory — no media files
    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("No media files found"));
}

#[test]
fn test_transcribe_dry_run_with_media() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.mp4"), b"").unwrap();
    fs::write(tmp.path().join("talk.wav"), b"").unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("2 media files"))
        .stdout(predicate::str::contains("2 need transcription"))
        .stdout(predicate::str::contains("lecture.mp4"))
        .stdout(predicate::str::contains("talk.wav"));
}

#[test]
fn test_transcribe_skips_existing_sidecars() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.mp4"), b"").unwrap();
    fs::write(
        tmp.path().join("lecture.srt"),
        "1\n00:00:01,000 --> 00:00:05,000\nHello.\n",
    )
    .unwrap();
    fs::write(tmp.path().join("talk.wav"), b"").unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("1 with .srt/.vtt"))
        .stdout(predicate::str::contains("1 need transcription"))
        .stdout(predicate::str::contains("talk.wav"));
}

#[test]
fn test_transcribe_all_have_sidecars() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.mp4"), b"").unwrap();
    fs::write(
        tmp.path().join("lecture.srt"),
        "1\n00:00:01,000 --> 00:00:05,000\nHello.\n",
    )
    .unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Nothing to do"));
}

#[test]
fn test_transcribe_nonexistent_path() {
    cli()
        .args(["transcribe", "--path", "/nonexistent/path", "--dry-run"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not found"));
}

#[test]
fn test_transcribe_help() {
    cli()
        .args(["transcribe", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Batch transcribe"));
}

#[test]
fn test_transcribe_backend_flag() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("lecture.wav"), b"").unwrap();

    cli()
        .args([
            "transcribe",
            "--path",
            tmp.path().to_str().unwrap(),
            "--backend",
            "gpu",
            "--dry-run",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("1 media files"));
}

#[test]
fn test_index_with_manifest() {
    let tmp = TempDir::new().unwrap();
    let doc_path = tmp.path().join("test.txt");
    fs::write(&doc_path, "This is a test document about machine learning.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            doc_path.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--manifest",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Manifest saved to"));

    // Verify manifest file was created
    let manifest_file = index_path.join("manifest.json");
    assert!(manifest_file.exists(), "Manifest file should exist");

    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_file).unwrap()).unwrap();
    assert_eq!(manifest["file_count"], 1);
    assert!(manifest["chunk_count"].as_u64().unwrap() >= 1);
    assert!(manifest["files"].is_array());
}

#[test]
#[cfg(feature = "sqlite")]
fn test_index_with_sqlite_flag() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(
        docs_dir.join("doc1.txt"),
        "First document about Rust programming.",
    )
    .unwrap();
    fs::write(
        docs_dir.join("doc2.txt"),
        "Second document about Python scripting.",
    )
    .unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--sqlite",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("SQLite index saved to"))
        .stdout(predicate::str::contains("2 docs"));

    // Verify both index.json and index.sqlite exist
    assert!(index_path.join("index.json").exists());
    assert!(index_path.join("index.sqlite").exists());
}

#[test]
#[cfg(feature = "sqlite")]
fn test_index_sqlite_with_dedup() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(docs_dir.join("a.txt"), "Identical content here.").unwrap();
    fs::write(docs_dir.join("b.txt"), "Identical content here.").unwrap(); // duplicate
    fs::write(docs_dir.join("c.txt"), "Unique content about SIMD.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--sqlite",
            "--dedup",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("SQLite index saved to"));

    assert!(index_path.join("index.sqlite").exists());
}

#[test]
fn test_index_parallel_jobs() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();

    fs::write(docs_dir.join("doc1.txt"), "First document about AI.").unwrap();
    fs::write(docs_dir.join("doc2.txt"), "Second document about ML.").unwrap();
    fs::write(docs_dir.join("doc3.txt"), "Third document about NLP.").unwrap();

    let index_path = tmp.path().join("index");

    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().unwrap(),
            "--output",
            index_path.to_str().unwrap(),
            "--jobs",
            "2",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Loading with 2 parallel jobs"))
        .stdout(predicate::str::contains("3 documents"));
}

// ============================================================================
// HELP AND VERSION TESTS
// ============================================================================

#[test]
fn test_help() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("Pure-Rust RAG pipeline CLI"));
}

#[test]
fn test_version() {
    cli()
        .arg("--version")
        .assert()
        .success()
        .stdout(predicate::str::contains("aprender-rag"));
}

#[test]
fn test_subcommand_help() {
    cli()
        .args(["index", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Index documents"));
}

// ============================================================================
// ROOT_ID & SQLITE INCREMENTAL DOC_ID PARITY TESTS (#8446 Slice 1)
// ============================================================================

fn make_index_cmd(
    path: &std::path::Path,
    output: &std::path::Path,
    sqlite: bool,
    incremental: bool,
    root_id: Option<&str>,
) -> aprender_rag_cli::Commands {
    aprender_rag_cli::Commands::Index {
        path: path.to_string_lossy().into_owned(),
        output: output.to_string_lossy().into_owned(),
        chunk_size: 512,
        chunk_overlap: 64,
        dimension: 64,
        embedder: aprender_rag_cli::EmbedderType::Tfidf,
        model: aprender_rag_cli::SemanticModel::MiniLm,
        recursive: true,
        chunk_strategy: aprender_rag_cli::ChunkStrategy::Recursive,
        jobs: 1,
        manifest: false,
        exclude: vec![],
        dedup: false,
        sqlite,
        incremental,
        root_id: root_id.map(str::to_string),
    }
}

#[test]
fn test_index_rejects_absolute_root_id() {
    let tmp = TempDir::new().expect("tempdir");
    let docs_dir = tmp.path().join("docs");
    fs::create_dir(&docs_dir).expect("mkdir");
    fs::write(docs_dir.join("a.txt"), "hello world").expect("write");

    let index_dir = tmp.path().join("index");
    cli()
        .args([
            "index",
            "--path",
            docs_dir.to_str().expect("utf8"),
            "--output",
            index_dir.to_str().expect("utf8"),
            "--root-id",
            "/abs/forbidden",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Absolute").or(predicate::str::contains("absolute")));
}

#[test]
fn index_canonicalizes_sources_with_root_id_and_dirname_fallback() {
    for root in [None, Some("my-corpus")] {
        let tmp = TempDir::new().expect("tempdir");
        let docs_dir = tmp.path().join("corpus");
        let sub_dir = docs_dir.join("nested");
        fs::create_dir_all(&sub_dir).expect("mkdir");
        fs::write(docs_dir.join("alpha.txt"), "Alpha document about Rust.").expect("write alpha");
        fs::write(
            sub_dir.join("beta.md"),
            "# Beta\n\nBeta document about RAG.",
        )
        .expect("write beta");

        let index_dir = tmp.path().join("index");
        aprender_rag_cli::dispatch(make_index_cmd(&docs_dir, &index_dir, false, false, root))
            .expect("dispatch index");

        let raw = fs::read_to_string(index_dir.join("index.json")).expect("read index.json");
        let idx: serde_json::Value = serde_json::from_str(&raw).expect("parse index.json");
        let chunks = idx["chunks"].as_array().expect("chunks array");
        assert!(!chunks.is_empty());

        let prefix = root.unwrap_or("corpus");
        let sources: Vec<&str> = chunks.iter().filter_map(|c| c["source"].as_str()).collect();
        assert!(sources.contains(&format!("{prefix}/alpha.txt").as_str()));
        assert!(sources.contains(&format!("{prefix}/nested/beta.md").as_str()));
        for s in sources {
            assert!(
                !std::path::Path::new(s).is_absolute() && !s.starts_with('/'),
                "source must never be absolute: {s}"
            );
        }
    }
}

#[test]
fn root_id_rejects_absolute_and_traversal_sources() {
    for bad in [
        "",
        "   ",
        "/etc/passwd",
        "\\\\server\\share",
        "C:\\docs\\a.txt",
        "file:///a.txt",
        "https://x/y.txt",
        "../escape.txt",
    ] {
        assert!(
            aprender_rag_cli::validate_asset_source(bad).is_err(),
            "expected refusal for {bad}"
        );
    }
    assert!(aprender_rag_cli::format_asset_source("/abs", std::path::Path::new("a.txt")).is_err());
    assert!(
        aprender_rag_cli::format_asset_source("docs", std::path::Path::new("/abs/a.txt")).is_err()
    );
    assert!(
        aprender_rag_cli::format_asset_source("docs", std::path::Path::new("../a.txt")).is_err()
    );
    assert_eq!(
        aprender_rag_cli::format_asset_source("docs", std::path::Path::new("sub/a.txt"))
            .expect("valid"),
        "docs/sub/a.txt"
    );
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_incremental_matches_full_sqlite_doc_ids_with_and_without_root_id() {
    for root in [None, Some("custom-root")] {
        let tmp = TempDir::new().expect("tempdir");
        let docs = tmp.path().join("corpus");
        fs::create_dir(&docs).expect("mkdir");
        fs::write(docs.join("a.txt"), "Alpha original content about Rust.").expect("write a");
        fs::write(docs.join("b.txt"), "Beta content to be deleted later.").expect("write b");

        let out = tmp.path().join("idx");
        aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, true, false, root))
            .expect("full sqlite index");
        let db = aprender_rag::SqliteIndex::open(out.join("index.sqlite")).expect("open sqlite");
        assert_eq!(db.document_count().expect("count"), 2);
        drop(db);

        // Unchanged incremental run: updates existing rows by identical doc_id, zero duplicates.
        aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, true, true, root))
            .expect("noop incremental");
        let db = aprender_rag::SqliteIndex::open(out.join("index.sqlite")).expect("open sqlite");
        assert_eq!(db.document_count().expect("count"), 2);
        drop(db);

        // Mutate corpus: update a.txt, remove b.txt, add c.txt.
        fs::write(docs.join("a.txt"), "Alpha updated content about Tokio.").expect("update a");
        fs::remove_file(docs.join("b.txt")).expect("remove b");
        fs::write(docs.join("c.txt"), "Gamma brand new file about SIMD.").expect("write c");

        aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, true, true, root))
            .expect("delta incremental");
        let db = aprender_rag::SqliteIndex::open(out.join("index.sqlite")).expect("open sqlite");
        assert_eq!(
            db.document_count().expect("count"),
            2,
            "exact unique files for root={root:?}"
        );
        assert!(!db.search_fts("Tokio", 5).expect("fts").is_empty());
        assert!(!db.search_fts("SIMD", 5).expect("fts").is_empty());
        assert!(db.search_fts("deleted", 5).expect("fts").is_empty());
        let prefix = root.unwrap_or("corpus");
        assert_eq!(
            db.remove_by_source(&format!("{prefix}/a.txt"))
                .expect("rm a"),
            1
        );
        assert_eq!(
            db.remove_by_source(&format!("{prefix}/c.txt"))
                .expect("rm c"),
            1
        );
        assert_eq!(db.document_count().expect("empty after removals"), 0);
    }

    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    fs::write(docs.join("a.txt"), "hello").expect("write");
    let out = tmp.path().join("idx");
    assert!(
        aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, true, true, Some("/abs/bad")))
            .is_err()
    );
}

// ============================================================================
// ASSET TABLE TESTS (#8446)
// ============================================================================

#[test]
fn rebuilt_index_attaches_asset_to_every_chunk_and_forbids_absolute_sources() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    let sub = docs.join("sub");
    fs::create_dir_all(&sub).expect("mkdir");
    fs::write(
        docs.join("readme.md"),
        "# Guide\n\nRust retrieval pipeline.",
    )
    .expect("write md");
    fs::write(sub.join("notes.txt"), "Secondary plain text document.").expect("write txt");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("kb")))
        .expect("initial index");
    // Rebuild into the same output directory
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("kb")))
        .expect("rebuilt index");

    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");

    assert_eq!(idx.assets.len(), 2);
    assert!(!idx.chunks.is_empty());
    idx.validate_assets()
        .expect("every chunk has a valid asset");
    for a in &idx.assets {
        assert_eq!(a.sha256.len(), 64);
        assert!(
            !std::path::Path::new(&a.source).is_absolute() && !a.source.starts_with('/'),
            "asset source must never be absolute: {}",
            a.source
        );
        assert!(
            a.source.starts_with("kb/"),
            "expected root_id prefix: {}",
            a.source
        );
    }
    for c in &idx.chunks {
        assert!(!c.asset_id.is_empty(), "chunk missing asset_id");
        assert!(
            idx.assets.iter().any(|a| a.sha256 == c.asset_id),
            "chunk asset_id {} missing from asset table",
            c.asset_id
        );
    }
}

#[test]
fn asset_table_rejects_absolute_source_and_orphan_chunks() {
    let mut idx = aprender_rag_cli::PersistedIndex::default();
    for bad in [
        "/abs/file.txt",
        "C:\\win\\file.txt",
        "file:///a.txt",
        "../up.txt",
        "",
    ] {
        let err = idx.upsert_asset(aprender_rag_cli::AssetRow {
            sha256: "a".repeat(64),
            kind: "text".to_string(),
            source: bad.to_string(),
        });
        assert!(err.is_err(), "must reject invalid/absolute source: {bad}");
    }

    // An orphan: a chunk whose non-empty asset_id is absent from the table.
    // (An EMPTY asset_id is a source-less chunk and is allowed by design.)
    let mut orphan = aprender_rag_cli::PersistedChunk::default();
    orphan.asset_id = "c".repeat(64);
    idx.chunks.push(orphan);
    assert!(
        idx.validate_assets().is_err(),
        "chunk naming an asset absent from the table must fail"
    );

    idx.assets.push(aprender_rag_cli::AssetRow {
        sha256: "b".repeat(64),
        kind: "text".to_string(),
        source: "/abs/leaked.txt".to_string(),
    });
    idx.chunks[0].asset_id = "b".repeat(64);
    assert!(
        idx.validate_assets().is_err(),
        "absolute asset source must fail"
    );
}

#[test]
fn indexing_same_sha256_twice_produces_one_asset_row() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let body = "Identical file bytes shared across two filenames.";
    fs::write(docs.join("first.txt"), body).expect("write first");
    fs::write(docs.join("second.txt"), body).expect("write second");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("dup")))
        .expect("index duplicate files");

    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let mut idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");

    assert_eq!(
        idx.assets.len(),
        1,
        "same sha256 must produce one asset row"
    );
    let sha = idx.assets[0].sha256.clone();
    assert_eq!(sha, aprender_rag_cli::sha256_hex(body.as_bytes()));
    assert_eq!(idx.chunks.len(), 2);
    assert!(idx.chunks.iter().all(|c| c.asset_id == sha));
    // Dedup is per asset row only: each chunk keeps its own source file.
    let sources: Vec<&str> = idx
        .chunks
        .iter()
        .filter_map(|c| c.source.as_deref())
        .collect();
    assert!(
        sources.iter().any(|s| s.ends_with("/first.txt")),
        "a chunk must name first.txt: {sources:?}"
    );
    assert!(
        sources.iter().any(|s| s.ends_with("/second.txt")),
        "a chunk must name second.txt: {sources:?}"
    );
    idx.validate_assets().expect("valid");

    // Re-upserting the same sha256 still keeps one asset row
    idx.upsert_asset(aprender_rag_cli::AssetRow {
        sha256: sha.clone(),
        kind: "text".to_string(),
        source: "dup/third.txt".to_string(),
    })
    .expect("upsert duplicate sha");
    assert_eq!(idx.assets.len(), 1);
}

#[test]
fn query_json_carries_asset_id_for_indexed_chunks() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let body = "Rust retrieval pipeline with asset provenance.";
    fs::write(docs.join("guide.md"), body).expect("write guide");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("qa")))
        .expect("index guide");

    let stdout = cli()
        .args(["query", "rust retrieval", "--index"])
        .arg(&out)
        .args(["--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let results: Vec<serde_json::Value> =
        serde_json::from_slice(&stdout).expect("query JSON array");
    assert!(!results.is_empty(), "query returned no results");
    let sha = aprender_rag_cli::sha256_hex(body.as_bytes());
    assert_eq!(
        results[0]["asset_id"].as_str(),
        Some(sha.as_str()),
        "query JSON must carry the chunk's asset_id"
    );
}

#[test]
fn cites_table_stores_and_queries_without_reindexing_cited_text() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let external_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let cited_body = "Cited internal note about attention sinks.";
    let citing_body =
        format!("Main paper referencing [notes](notes.md) and external sha256:{external_sha}.");
    fs::write(docs.join("paper.md"), &citing_body).expect("write paper");
    fs::write(docs.join("notes.md"), cited_body).expect("write notes");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("papers")))
        .expect("index papers");

    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let mut idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");

    let paper_sha = aprender_rag_cli::sha256_hex(citing_body.as_bytes());
    let notes_sha = aprender_rag_cli::sha256_hex(cited_body.as_bytes());

    // External cited asset was NOT added to assets or chunks (no re-indexing of its text)
    assert_eq!(idx.assets.len(), 2);
    assert!(!idx.assets.iter().any(|a| a.sha256 == external_sha));
    assert_eq!(
        idx.chunks
            .iter()
            .filter(|c| c.asset_id == paper_sha && c.content.contains("attention sinks"))
            .count(),
        0,
        "citing asset must not re-index cited asset text"
    );

    let cited = idx.cited_by(&paper_sha);
    assert_eq!(cited.len(), 2);
    assert!(cited.contains(&external_sha));
    assert!(cited.contains(&notes_sha.as_str()));
    assert!(idx
        .cites
        .iter()
        .any(|c| c.citing_sha256 == paper_sha && c.cited_sha256 == external_sha));

    // Duplicate cite insertion is idempotent
    idx.add_cite(&paper_sha, external_sha)
        .expect("idempotent add_cite");
    assert_eq!(idx.cited_by(&paper_sha).len(), 2);
}

#[test]
fn cross_directory_markdown_link_records_cite_edge() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    let sub = docs.join("sub");
    fs::create_dir_all(&sub).expect("mkdir");
    let notes_body = "Top-level notes on sparse retrieval.";
    let paper_body = "Survey that links [notes](../notes.md) from a subdirectory.";
    fs::write(docs.join("notes.md"), notes_body).expect("write notes");
    fs::write(sub.join("paper.md"), paper_body).expect("write paper");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("xdir")))
        .expect("index cross-directory links");

    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");

    let paper_sha = aprender_rag_cli::sha256_hex(paper_body.as_bytes());
    let notes_sha = aprender_rag_cli::sha256_hex(notes_body.as_bytes());
    assert!(
        idx.cited_by(&paper_sha).contains(&notes_sha.as_str()),
        "../notes.md from sub/paper.md must resolve to the notes asset"
    );
}

#[test]
fn markdown_link_escaping_base_records_no_cite_edge_despite_same_named_file() {
    // Relative base so the escaped target collapses to `outside.md`, the same key
    // as the indexed `corpus/outside.md`. Only the `starts_with` guard keeps it out.
    let tmp = TempDir::new().expect("tempdir");
    let sub = tmp.path().join("corpus").join("sub");
    fs::create_dir_all(&sub).expect("mkdir");
    let outside = tmp.path().join("outside.md");
    fs::write(&outside, "Stray file outside the indexed base.").expect("write outside");
    let indexed = tmp.path().join("corpus").join("outside.md");
    fs::write(&indexed, "Same-named file inside the base.").expect("write indexed");
    let paper_body = "Escapes the base via [outside](../../outside.md).";
    fs::write(sub.join("paper.md"), paper_body).expect("write paper");

    let out = tmp.path().join("idx");
    cli()
        .current_dir(tmp.path())
        .args(["index", "--path", "corpus", "--recursive"])
        .args(["--root-id", "xdir", "--output"])
        .arg(&out)
        .assert()
        .success();

    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");
    assert_eq!(idx.assets.len(), 2, "both corpus files must be indexed");
    let paper_sha = aprender_rag_cli::sha256_hex(paper_body.as_bytes());
    assert!(
        idx.cited_by(&paper_sha).is_empty(),
        "a link leaving the base must record no cite edge"
    );
}

fn cites_from_corpus(tmp: &TempDir, root_id: &str) -> aprender_rag_cli::PersistedIndex {
    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(
        &tmp.path().join("corpus"),
        &out,
        false,
        false,
        Some(root_id),
    ))
    .expect("index");
    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    serde_json::from_str(&raw).expect("parse PersistedIndex")
}

#[test]
fn markdown_link_with_title_records_cite_edge() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let notes = "Notes body.";
    let paper = "See [n](notes.md \"Notes\") for detail.";
    fs::write(docs.join("notes.md"), notes).expect("write notes");
    fs::write(docs.join("paper.md"), paper).expect("write paper");
    let idx = cites_from_corpus(&tmp, "title");
    let paper_sha = aprender_rag_cli::sha256_hex(paper.as_bytes());
    let notes_sha = aprender_rag_cli::sha256_hex(notes.as_bytes());
    assert_eq!(idx.cited_by(&paper_sha), vec![notes_sha.as_str()]);
}

#[test]
fn markdown_link_in_angle_brackets_records_cite_edge() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let notes = "Notes body.";
    let paper = "See [n](<notes.md>) for detail.";
    fs::write(docs.join("notes.md"), notes).expect("write notes");
    fs::write(docs.join("paper.md"), paper).expect("write paper");
    let idx = cites_from_corpus(&tmp, "angle");
    let paper_sha = aprender_rag_cli::sha256_hex(paper.as_bytes());
    let notes_sha = aprender_rag_cli::sha256_hex(notes.as_bytes());
    assert_eq!(idx.cited_by(&paper_sha), vec![notes_sha.as_str()]);
}

#[test]
fn percent_encoded_markdown_link_records_cite_edge() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let notes = "Notes body.";
    let paper = "See [n](my%20notes.md) for detail.";
    fs::write(docs.join("my notes.md"), notes).expect("write notes");
    fs::write(docs.join("paper.md"), paper).expect("write paper");
    let idx = cites_from_corpus(&tmp, "pct");
    let paper_sha = aprender_rag_cli::sha256_hex(paper.as_bytes());
    let notes_sha = aprender_rag_cli::sha256_hex(notes.as_bytes());
    assert_eq!(idx.cited_by(&paper_sha), vec![notes_sha.as_str()]);
}

#[test]
fn percent_encoded_escape_outside_base_records_no_cite_edge() {
    // `%2e%2e%2f` decodes to `../`, so the escape is refused after decoding.
    let tmp = TempDir::new().expect("tempdir");
    let sub = tmp.path().join("corpus").join("sub");
    fs::create_dir_all(&sub).expect("mkdir");
    fs::write(
        tmp.path().join("outside.md"),
        "Stray file outside the base.",
    )
    .expect("write");
    fs::write(
        tmp.path().join("corpus").join("outside.md"),
        "Same-named file inside the base.",
    )
    .expect("write");
    let paper = "Escapes via [o](%2e%2e%2f%2e%2e%2foutside.md).";
    fs::write(sub.join("paper.md"), paper).expect("write paper");
    let idx = cites_from_corpus(&tmp, "enc-escape");
    let paper_sha = aprender_rag_cli::sha256_hex(paper.as_bytes());
    assert!(idx.cited_by(&paper_sha).is_empty());
}

#[test]
fn self_markdown_link_records_no_cite_edge() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let paper = "This page links [itself](paper.md).";
    fs::write(docs.join("paper.md"), paper).expect("write paper");
    let idx = cites_from_corpus(&tmp, "self");
    let paper_sha = aprender_rag_cli::sha256_hex(paper.as_bytes());
    assert!(
        idx.cited_by(&paper_sha).is_empty(),
        "self-citation is not an edge"
    );
}

#[test]
fn cite_sha_with_65_hex_digits_records_no_edge() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let sha64 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let body = format!("Digest sha256:{sha64}0 is one byte too long.");
    fs::write(docs.join("paper.md"), &body).expect("write paper");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("hexlen")))
        .expect("index");
    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");

    let paper_sha = aprender_rag_cli::sha256_hex(body.as_bytes());
    assert!(
        idx.cited_by(&paper_sha).is_empty(),
        "65 hex digits after sha256: must not record the 64-digit prefix"
    );
}

#[test]
fn cite_sha_of_exactly_64_hex_digits_before_punctuation_is_recorded() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let sha64 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
    let body = format!("See sha256:{sha64}. Also sha256:{sha64}, done.");
    fs::write(docs.join("paper.md"), &body).expect("write paper");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("punct")))
        .expect("index");
    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");

    let paper_sha = aprender_rag_cli::sha256_hex(body.as_bytes());
    assert_eq!(idx.cited_by(&paper_sha), vec![sha64]);
}

#[test]
fn citing_doc_sorting_before_its_target_still_records_cite_edge() {
    let tmp = TempDir::new().expect("tempdir");
    let docs = tmp.path().join("corpus");
    fs::create_dir(&docs).expect("mkdir");
    let citing_body = "Early-sorting doc linking [late](zz-target.md).";
    let target_body = "Late-sorting target note on retrieval.";
    fs::write(docs.join("aa-citing.md"), citing_body).expect("write citing");
    fs::write(docs.join("zz-target.md"), target_body).expect("write target");

    let out = tmp.path().join("idx");
    aprender_rag_cli::dispatch(make_index_cmd(&docs, &out, false, false, Some("order")))
        .expect("index");
    let raw = fs::read_to_string(out.join("index.json")).expect("read index.json");
    let idx: aprender_rag_cli::PersistedIndex =
        serde_json::from_str(&raw).expect("parse PersistedIndex");

    let citing_sha = aprender_rag_cli::sha256_hex(citing_body.as_bytes());
    let target_sha = aprender_rag_cli::sha256_hex(target_body.as_bytes());
    assert_eq!(idx.cited_by(&citing_sha), vec![target_sha.as_str()]);
}
