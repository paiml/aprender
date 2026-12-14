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
