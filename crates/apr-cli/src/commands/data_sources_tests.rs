//! Unit and adversarial tests for composable `data.sources`, `ExampleIr`,
//! heldout-bound cache fingerprinting, and fail-closed exact/13-gram overlap gate.

use super::*;
use crate::commands::train_recipe::{sha256_bytes, TrainRecipe};
use arrow_array::{Array, LargeStringArray, RecordBatch, StringArray};
use parquet::arrow::ArrowWriter;
use std::sync::Arc;

const PINNED_REV: &str = "0123456789abcdef0123456789abcdef01234567";

fn write_file(path: &Path, content: &[u8]) -> String {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, content).expect("write fixture");
    sha256_bytes(content)
}

fn write_parquet_columns(path: &Path, cols: Vec<(&str, Vec<Option<&str>>)>, large: bool) -> String {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    let iter_cols: Vec<(&str, Arc<dyn Array>)> = cols
        .into_iter()
        .map(|(name, vals)| {
            let arr: Arc<dyn Array> = if large {
                Arc::new(LargeStringArray::from(vals))
            } else {
                Arc::new(StringArray::from(vals))
            };
            (name, arr)
        })
        .collect();
    let batch = RecordBatch::try_from_iter(iter_cols).expect("record batch");
    {
        let f = File::create(path).expect("create parquet");
        let mut writer = ArrowWriter::try_new(f, batch.schema(), None).expect("arrow writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close parquet");
    }
    let bytes = fs::read(path).expect("read parquet");
    sha256_bytes(&bytes)
}

fn make_jsonl_spec(path: PathBuf, sha256: Option<String>) -> DataSourceSpec {
    DataSourceSpec {
        kind: DataSourceKind::Jsonl,
        path: Some(path),
        repo_id: None,
        revision: None,
        file: None,
        cache_dir: None,
        sha256,
        weight: 1.0,
        max_rows: None,
        column_map: None,
    }
}

fn make_parquet_spec(
    path: PathBuf,
    sha256: Option<String>,
    column_map: Option<ParquetColumnMap>,
) -> DataSourceSpec {
    DataSourceSpec {
        kind: DataSourceKind::Parquet,
        path: Some(path),
        repo_id: None,
        revision: None,
        file: None,
        cache_dir: None,
        sha256,
        weight: 1.0,
        max_rows: None,
        column_map,
    }
}

#[test]
fn local_jsonl_and_parquet_round_trip_canonicalization() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let jsonl_path = tmp.path().join("train.jsonl");
    let jsonl_sha = write_file(
        &jsonl_path,
        b"{\"text\":\"Alpha   Beta  Gamma\"}\n{\"instruction\":\"Sort list\",\"output\":\"Use slice sort\"}\n",
    );

    let pq_text_path = tmp.path().join("text.parquet");
    let pq_text_sha = write_parquet_columns(
        &pq_text_path,
        vec![("body", vec![Some("Rust ownership prevents data races")])],
        false,
    );

    let pq_inst_path = tmp.path().join("instruct.parquet");
    let pq_inst_sha = write_parquet_columns(
        &pq_inst_path,
        vec![
            ("prompt", vec![Some("Explain borrowing")]),
            ("ctx", vec![Some("In Rust 2021")]),
            (
                "ans",
                vec![Some("References follow aliasing XOR mutability")],
            ),
        ],
        true, // exercises LargeStringArray
    );

    let pq_msg_path = tmp.path().join("messages.parquet");
    let pq_msg_sha = write_parquet_columns(
        &pq_msg_path,
        vec![(
            "conv",
            vec![Some(
                r#"[{"role":"user","content":"Hello"},{"role":"assistant","content":"World"}]"#,
            )],
        )],
        false,
    );

    let (jsonl_ex, sha0) =
        load_source_examples(&make_jsonl_spec(jsonl_path, Some(jsonl_sha.clone())), 0)
            .expect("jsonl load");
    assert_eq!(sha0, jsonl_sha);
    assert_eq!(jsonl_ex.len(), 2);
    assert_eq!(
        jsonl_ex[0].canonical.canonical_text,
        "\x1etext\x1falpha beta gamma"
    );

    let (pq_text_ex, sha1) = load_source_examples(
        &make_parquet_spec(
            pq_text_path,
            Some(pq_text_sha.clone()),
            Some(ParquetColumnMap::Text {
                text: "body".to_string(),
            }),
        ),
        1,
    )
    .expect("parquet text load");
    assert_eq!(sha1, pq_text_sha);
    assert_eq!(pq_text_ex.len(), 1);
    assert_eq!(
        pq_text_ex[0].canonical.canonical_text,
        "\x1etext\x1frust ownership prevents data races"
    );

    let (pq_inst_ex, sha2) = load_source_examples(
        &make_parquet_spec(
            pq_inst_path,
            Some(pq_inst_sha.clone()),
            Some(ParquetColumnMap::Instruct {
                instruction: "prompt".to_string(),
                input: Some("ctx".to_string()),
                output: "ans".to_string(),
            }),
        ),
        2,
    )
    .expect("parquet instruct load");
    assert_eq!(sha2, pq_inst_sha);
    assert_eq!(pq_inst_ex.len(), 1);
    assert_eq!(
        pq_inst_ex[0].canonical.turns,
        vec![
            ("instruction".to_string(), "explain borrowing".to_string()),
            ("input".to_string(), "in rust 2021".to_string()),
            (
                "output".to_string(),
                "references follow aliasing xor mutability".to_string()
            ),
        ]
    );

    let (pq_msg_ex, sha3) = load_source_examples(
        &make_parquet_spec(
            pq_msg_path,
            Some(pq_msg_sha.clone()),
            Some(ParquetColumnMap::MessagesJson {
                messages_json: "conv".to_string(),
            }),
        ),
        3,
    )
    .expect("parquet messages load");
    assert_eq!(sha3, pq_msg_sha);
    assert_eq!(pq_msg_ex.len(), 1);
    assert_eq!(
        pq_msg_ex[0].canonical.canonical_text,
        "\x1euser\x1fhello\x1eassistant\x1fworld"
    );
}

#[test]
fn hf_cache_pinned_snapshot_resolves_jsonl_and_parquet() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let snap = tmp
        .path()
        .join("datasets--org--corpus")
        .join("snapshots")
        .join(PINNED_REV);
    let jsonl_sha = write_file(
        &snap.join("data/train.jsonl"),
        b"{\"text\":\"Pinned snapshot row one\"}\n",
    );
    let pq_sha = write_parquet_columns(
        &snap.join("data/shard.parquet"),
        vec![("text", vec![Some("Pinned parquet row two")])],
        false,
    );

    let spec_jsonl = DataSourceSpec {
        kind: DataSourceKind::HfCache,
        path: None,
        repo_id: Some("org/corpus".to_string()),
        revision: Some(PINNED_REV.to_string()),
        file: Some("data/train.jsonl".to_string()),
        cache_dir: Some(tmp.path().to_path_buf()),
        sha256: Some(jsonl_sha),
        weight: 1.0,
        max_rows: None,
        column_map: None,
    };
    let (ex_j, _) = load_source_examples(&spec_jsonl, 0).expect("hf_cache jsonl");
    assert_eq!(ex_j.len(), 1);

    let spec_pq = DataSourceSpec {
        kind: DataSourceKind::HfCache,
        path: None,
        repo_id: Some("org/corpus".to_string()),
        revision: Some(PINNED_REV.to_string()),
        file: Some("data/shard.parquet".to_string()),
        cache_dir: Some(tmp.path().to_path_buf()),
        sha256: Some(pq_sha),
        weight: 1.0,
        max_rows: None,
        column_map: None,
    };
    let (ex_p, _) = load_source_examples(&spec_pq, 1).expect("hf_cache parquet");
    assert_eq!(ex_p.len(), 1);
    assert_eq!(
        ex_p[0].canonical.canonical_text,
        "\x1etext\x1fpinned parquet row two"
    );
}

#[test]
fn hf_cache_refuses_unpinned_revision_traversal_nul_and_missing_sha256() {
    let mut bad = Vec::new();
    let raw = vec![
        RawDataSource {
            kind: Some("hf_cache".to_string()),
            path: None,
            repo_id: Some("org/corpus".to_string()),
            revision: Some("main".to_string()),
            file: Some("../secret.jsonl".to_string()),
            cache_dir: None,
            sha256: None,
            weight: None,
            max_rows: None,
            column_map: None,
        },
        RawDataSource {
            kind: Some("hf_cache".to_string()),
            path: None,
            repo_id: Some("org/corpus".to_string()),
            revision: Some(PINNED_REV.to_string()),
            file: Some("/etc/passwd".to_string()),
            cache_dir: None,
            sha256: Some("aa".repeat(32)),
            weight: None,
            max_rows: None,
            column_map: None,
        },
        RawDataSource {
            kind: Some("hf_cache".to_string()),
            path: None,
            repo_id: Some("org/corpus".to_string()),
            revision: Some(PINNED_REV.to_string()),
            file: Some("train\0.jsonl".to_string()),
            cache_dir: None,
            sha256: Some("aa".repeat(32)),
            weight: None,
            max_rows: None,
            column_map: None,
        },
    ];
    let _ = validate_raw_sources(&raw, Path::new("/recipes"), &mut bad);
    let joined = bad.join(" | ");
    assert!(joined.contains("40-char lower-case hex"), "{joined}");
    assert!(joined.contains("`..` path traversal"), "{joined}");
    assert!(joined.contains("sha256` is required"), "{joined}");
    assert!(joined.contains("without leading `/`"), "{joined}");
    assert!(joined.contains("NUL bytes"), "{joined}");
}

#[cfg(unix)]
#[test]
fn hf_cache_refuses_symlink_escape_outside_snapshot() {
    use std::os::unix::fs::symlink;

    let tmp = tempfile::tempdir().expect("tempdir");
    let outside = tmp.path().join("outside.jsonl");
    let outside_sha = write_file(&outside, b"{\"text\":\"escaped secret\"}\n");

    let snap = tmp
        .path()
        .join("hub")
        .join("datasets--org--corpus")
        .join("snapshots")
        .join(PINNED_REV);
    fs::create_dir_all(&snap).expect("snap dir");
    symlink(&outside, snap.join("escape.jsonl")).expect("symlink");

    let spec = DataSourceSpec {
        kind: DataSourceKind::HfCache,
        path: None,
        repo_id: Some("org/corpus".to_string()),
        revision: Some(PINNED_REV.to_string()),
        file: Some("escape.jsonl".to_string()),
        cache_dir: Some(tmp.path().join("hub")),
        sha256: Some(outside_sha),
        weight: 1.0,
        max_rows: None,
        column_map: None,
    };
    let err = load_source_examples(&spec, 0)
        .expect_err("symlink escape must be refused")
        .to_string();
    assert!(err.contains("symlink escape"), "{err}");
}

#[cfg(unix)]
#[test]
fn fifo_open_nonblock_is_refused_without_hanging() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let fifo = tmp.path().join("pipe.jsonl");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo");
    assert!(status.success(), "mkfifo must succeed");

    let err = open_and_hash_regular_nofollow(&fifo)
        .expect_err("FIFO must be refused")
        .to_string();
    assert!(
        err.contains("not a regular file") || err.contains("cannot open"),
        "{err}"
    );
}

#[test]
fn sha256_pin_mismatch_is_refused() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("train.jsonl");
    let _actual = write_file(&path, b"{\"text\":\"hello world\"}\n");
    let spec = make_jsonl_spec(path, Some("00".repeat(32)));
    let err = load_source_examples(&spec, 0)
        .expect_err("sha256 mismatch must fail")
        .to_string();
    assert!(err.contains("sha256 pin mismatch"), "{err}");
}

#[test]
fn cache_fingerprint_invalidates_on_heldout_change_and_hits_when_identical() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let src_path = tmp.path().join("train.jsonl");
    let src_sha = write_file(
        &src_path,
        b"{\"text\":\"distinct training sample alpha beta gamma\"}\n\
          {\"text\":\"another clean training row delta epsilon zeta\"}\n",
    );
    let heldout_v1 = tmp.path().join("heldout_v1.jsonl");
    write_file(
        &heldout_v1,
        b"{\"text\":\"completely disjoint heldout example one\"}\n",
    );
    let heldout_v2 = tmp.path().join("heldout_v2.jsonl");
    write_file(
        &heldout_v2,
        b"{\"text\":\"completely disjoint heldout example two\"}\n",
    );

    let cache_dir = tmp.path().join("cache");
    let sources = vec![make_jsonl_spec(src_path, Some(src_sha))];

    let first =
        compose_and_cache_sources(&sources, &heldout_v1, 42, &cache_dir).expect("first compose");
    assert!(!first.cache_hit);
    assert_eq!(first.row_count, 2);
    assert!(first.cache_path.is_file());

    let second =
        compose_and_cache_sources(&sources, &heldout_v1, 42, &cache_dir).expect("cache hit");
    assert!(second.cache_hit);
    assert_eq!(second.fingerprint.digest, first.fingerprint.digest);
    assert_eq!(second.cache_path, first.cache_path);

    let third = compose_and_cache_sources(&sources, &heldout_v2, 42, &cache_dir)
        .expect("heldout change invalidates cache");
    assert!(!third.cache_hit);
    assert_ne!(third.fingerprint.digest, first.fingerprint.digest);
    assert_ne!(
        third.fingerprint.heldout_sha256,
        first.fingerprint.heldout_sha256
    );
    assert_ne!(third.cache_path, first.cache_path);
}

#[test]
fn fail_closed_exact_and_13gram_overlap_writes_no_cache_artifact() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Case 1: exact overlap under NFKC/case/whitespace normalization.
    let train_exact = tmp.path().join("train_exact.jsonl");
    write_file(&train_exact, b"{\"text\":\"EXACT   Match  Row\"}\n");
    let heldout_exact = tmp.path().join("heldout_exact.jsonl");
    write_file(&heldout_exact, b"{\"text\":\"exact match row\"}\n");
    let cache_exact = tmp.path().join("cache_exact");

    let err_exact = compose_and_cache_sources(
        &[make_jsonl_spec(train_exact, None)],
        &heldout_exact,
        7,
        &cache_exact,
    )
    .expect_err("exact overlap must fail closed")
    .to_string();
    assert!(err_exact.contains("exact_overlaps=1"), "{err_exact}");
    assert!(
        !cache_exact.exists() || fs::read_dir(&cache_exact).unwrap().next().is_none(),
        "no cache artifact may be written on exact overlap"
    );

    // Case 2: 13-word n-gram overlap (different prefix/suffix, shared 13-word span).
    let shared_13 = "one two three four five six seven eight nine ten eleven twelve thirteen";
    let train_ngram = tmp.path().join("train_ngram.jsonl");
    write_file(
        &train_ngram,
        format!("{{\"text\":\"prefix {shared_13} train_suffix\"}}\n").as_bytes(),
    );
    let heldout_ngram = tmp.path().join("heldout_ngram.jsonl");
    write_file(
        &heldout_ngram,
        format!("{{\"text\":\"other_prefix {shared_13} eval_suffix\"}}\n").as_bytes(),
    );
    let cache_ngram = tmp.path().join("cache_ngram");

    let err_ngram = compose_and_cache_sources(
        &[make_jsonl_spec(train_ngram, None)],
        &heldout_ngram,
        7,
        &cache_ngram,
    )
    .expect_err("13-gram overlap must fail closed")
    .to_string();
    assert!(err_ngram.contains("ngram_overlaps=1"), "{err_ngram}");
    assert!(
        !cache_ngram.exists() || fs::read_dir(&cache_ngram).unwrap().next().is_none(),
        "no cache artifact may be written on 13-gram overlap"
    );
}

#[test]
fn weighted_and_bounded_composition_is_deterministic() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let src_a = tmp.path().join("a.jsonl");
    let src_b = tmp.path().join("b.jsonl");
    write_file(
        &src_a,
        b"{\"text\":\"source alpha row 1\"}\n{\"text\":\"source alpha row 2\"}\n{\"text\":\"source alpha row 3\"}\n",
    );
    write_file(
        &src_b,
        b"{\"text\":\"source beta row 1\"}\n{\"text\":\"source beta row 2\"}\n",
    );
    let heldout = tmp.path().join("heldout.jsonl");
    write_file(&heldout, b"{\"text\":\"disjoint eval sample\"}\n");

    let mut spec_a = make_jsonl_spec(src_a, None);
    spec_a.weight = 3.0;
    spec_a.max_rows = Some(2);
    let mut spec_b = make_jsonl_spec(src_b, None);
    spec_b.weight = 1.0;

    let cache_1 = tmp.path().join("c1");
    let cache_2 = tmp.path().join("c2");
    let r1 = compose_and_cache_sources(&[spec_a.clone(), spec_b.clone()], &heldout, 99, &cache_1)
        .expect("compose 1");
    let r2 =
        compose_and_cache_sources(&[spec_a, spec_b], &heldout, 99, &cache_2).expect("compose 2");

    assert_eq!(r1.fingerprint.digest, r2.fingerprint.digest);
    assert_eq!(r1.row_count, 4); // max_rows=2 from A + 2 from B
    assert_eq!(
        fs::read(&r1.cache_path).expect("read 1"),
        fs::read(&r2.cache_path).expect("read 2")
    );
}

#[test]
fn train_recipe_parses_data_sources_and_enforces_mutual_exclusion_and_require_inputs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base = tmp.path().join("base.apr");
    let src1 = tmp.path().join("s1.jsonl");
    let src2 = tmp.path().join("s2.parquet");
    let heldout = tmp.path().join("heldout.jsonl");
    write_file(&base, b"APR");
    let sha1 = write_file(&src1, b"{\"text\":\"train sample one\"}\n");
    let sha2 = write_parquet_columns(&src2, vec![("text", vec![Some("train sample two")])], false);
    let eval_sha = write_file(&heldout, b"{\"text\":\"heldout sample\"}\n");

    let valid_yaml = format!(
        r#"recipe: apr-recipe-v1
name: composed-demo
base: base.apr
method: lora
data:
  sources:
    - kind: jsonl
      path: s1.jsonl
      sha256: {sha1}
      weight: 2.0
    - kind: parquet
      path: s2.parquet
      sha256: {sha2}
      max_rows: 10
      column_map:
        text: text
eval:
  heldout: heldout.jsonl
  sha256: {eval_sha}
seed: 42
"#
    );
    let recipe = TrainRecipe::parse(&valid_yaml, tmp.path(), "composed.yaml")
        .expect("valid data.sources recipe");
    assert_eq!(recipe.data_sources.len(), 2);
    assert!(recipe.train.as_os_str().is_empty());
    recipe.require_inputs().expect("require_inputs passes");

    // Mutual exclusion: both data.train and data.sources set -> refused.
    let both_yaml = valid_yaml.replace("data:\n", "data:\n  train: s1.jsonl\n");
    let err_both = TrainRecipe::parse(&both_yaml, tmp.path(), "both.yaml")
        .expect_err("both train and sources must fail")
        .to_string();
    assert!(err_both.contains("not both"), "{err_both}");

    // Empty sources -> refused.
    let empty_yaml = "\
recipe: apr-recipe-v1
name: empty-sources
base: base.apr
method: lora
data:
  sources: []
eval:
  heldout: heldout.jsonl
seed: 42
";
    let err_empty = TrainRecipe::parse(empty_yaml, tmp.path(), "empty.yaml")
        .expect_err("empty sources must fail")
        .to_string();
    assert!(
        err_empty.contains("data.sources` must not be empty"),
        "{err_empty}"
    );

    // require_inputs rejects source colliding with heldout (hardlink / same file).
    let collide_yaml = valid_yaml.replace("path: s1.jsonl", "path: heldout.jsonl");
    let err_collide = TrainRecipe::parse(&collide_yaml, tmp.path(), "collide.yaml")
        .expect_err("lexical collision with heldout must fail")
        .to_string();
    assert!(err_collide.contains("data.sources[0]"), "{err_collide}");

    // require_inputs rejects sha256 mismatch on disk.
    let bad_pin_yaml = valid_yaml.replace(&sha1, &"ff".repeat(32));
    let bad_pin_recipe = TrainRecipe::parse(&bad_pin_yaml, tmp.path(), "badpin.yaml")
        .expect("parses before disk check");
    let err_pin = bad_pin_recipe
        .require_inputs()
        .expect_err("pin mismatch must fail require_inputs")
        .to_string();
    assert!(err_pin.contains("data.sources[0].sha256"), "{err_pin}");
}
