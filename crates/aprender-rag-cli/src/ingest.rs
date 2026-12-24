//! Document loading, chunking, embedding, and index persistence.
//!
//! Covers the full indexing pipeline: discover files, load documents,
//! chunk content, compute embeddings, save to JSON and/or SQLite.

use anyhow::{Context, Result};
use globset::GlobSet;
use rayon::prelude::*;

use aprender_rag::{
    chunk::{RecursiveChunker, TimestampChunker},
    embed::{Embedder, TfIdfEmbedder},
    loader::LoaderRegistry,
    Chunk, Chunker, Document,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

#[cfg(feature = "embeddings")]
use aprender_rag::{EmbeddingModelType, FastEmbedder};

use crate::discover::{build_exclude_set, classify_files, discover_files};
use crate::{
    AssetRow, ChunkStrategy, CiteRow, EmbedderType, PersistedChunk, PersistedIndex, SemanticModel,
};

/// Load documents from discovered files, reporting progress and errors.
/// Uses rayon parallel loading when `jobs` > 1.
pub(crate) fn load_documents(
    files: &[PathBuf],
    registry: &LoaderRegistry,
    jobs: usize,
) -> Result<Vec<Document>> {
    if jobs > 1 {
        load_documents_parallel(files, registry, jobs)
    } else {
        load_documents_sequential(files, registry)
    }
}

pub(crate) fn load_documents_sequential(
    files: &[PathBuf],
    registry: &LoaderRegistry,
) -> Result<Vec<Document>> {
    let mut documents = Vec::new();
    let mut load_errors = 0usize;

    for (i, file) in files.iter().enumerate() {
        match registry.load(file) {
            Ok(doc) => documents.push(doc),
            Err(e) => {
                eprintln!("  Warning: failed to load {}: {}", file.display(), e);
                load_errors += 1;
            }
        }
        if (i + 1) % 100 == 0 {
            println!("  Loaded {}/{} files...", i + 1, files.len());
        }
    }

    finish_load_report(documents, load_errors)
}

fn load_documents_parallel(
    files: &[PathBuf],
    registry: &LoaderRegistry,
    jobs: usize,
) -> Result<Vec<Document>> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .context("Failed to create thread pool")?;

    let documents = Mutex::new(Vec::new());
    let load_errors = Mutex::new(0usize);

    pool.install(|| {
        files.par_iter().for_each(|file| match registry.load(file) {
            Ok(doc) => {
                documents
                    .lock()
                    .expect("documents mutex poisoned")
                    .push(doc);
            }
            Err(e) => {
                eprintln!("  Warning: failed to load {}: {}", file.display(), e);
                *load_errors.lock().expect("load_errors mutex poisoned") += 1;
            }
        });
    });

    let documents = documents.into_inner().expect("documents mutex poisoned");
    let load_errors = load_errors
        .into_inner()
        .expect("load_errors mutex poisoned");
    finish_load_report(documents, load_errors)
}

pub(crate) fn finish_load_report(
    documents: Vec<Document>,
    load_errors: usize,
) -> Result<Vec<Document>> {
    if documents.is_empty() {
        anyhow::bail!("All files failed to load ({} errors)", load_errors);
    }

    if load_errors > 0 {
        println!(
            "Loaded {} documents ({} failed)",
            documents.len(),
            load_errors
        );
    } else {
        println!("Loaded {} documents", documents.len());
    }

    Ok(documents)
}

/// Select the appropriate chunker for a document based on strategy.
fn chunk_document(
    doc: &Document,
    strategy: ChunkStrategy,
    recursive_chunker: &RecursiveChunker,
    timestamp_chunker: &TimestampChunker,
) -> Result<Vec<Chunk>> {
    let use_timestamps = match strategy {
        ChunkStrategy::Timestamp => true,
        ChunkStrategy::Recursive => false,
        ChunkStrategy::Auto => doc.metadata.contains_key("subtitle_cues"),
    };
    if use_timestamps {
        Ok(timestamp_chunker.chunk(doc)?)
    } else {
        Ok(recursive_chunker.chunk(doc)?)
    }
}

/// Convert a raw Chunk into a PersistedChunk, carrying forward document source.
fn to_persisted_chunk(chunk: &Chunk, doc: &Document) -> PersistedChunk {
    PersistedChunk {
        content: chunk.content.clone(),
        title: chunk.metadata.title.clone(),
        source: doc.source.clone(),
        asset_id: String::new(),
        start_secs: chunk
            .metadata
            .custom
            .get("start_secs")
            .and_then(serde_json::Value::as_f64),
        end_secs: chunk
            .metadata
            .custom
            .get("end_secs")
            .and_then(serde_json::Value::as_f64),
    }
}

/// Check if a chunk is a duplicate based on content hash. Returns true if novel.
fn is_novel_chunk(seen: &mut HashSet<u64>, content: &str) -> bool {
    let mut hasher = std::hash::DefaultHasher::new();
    content.hash(&mut hasher);
    seen.insert(hasher.finish())
}

/// Embed and collect chunks from a single document, deduplicating if enabled.
fn embed_doc_chunks(
    doc: &Document,
    chunks: Vec<Chunk>,
    embedder: &dyn Embedder,
    dedup: bool,
    seen: &mut HashSet<u64>,
    all_chunks: &mut Vec<PersistedChunk>,
    all_embeddings: &mut Vec<Vec<f32>>,
) -> Result<usize> {
    let mut dedup_count = 0usize;
    for chunk in chunks {
        if dedup && !is_novel_chunk(seen, &chunk.content) {
            dedup_count += 1;
            continue;
        }
        all_embeddings.push(embedder.embed(&chunk.content)?);
        all_chunks.push(to_persisted_chunk(&chunk, doc));
    }
    Ok(dedup_count)
}

/// Chunk documents and compute embeddings, returning parallel vectors.
pub(crate) fn chunk_and_embed(
    documents: &[Document],
    embedder: &dyn Embedder,
    recursive_chunker: &RecursiveChunker,
    timestamp_chunker: &TimestampChunker,
    strategy: ChunkStrategy,
    dedup: bool,
) -> Result<(Vec<PersistedChunk>, Vec<Vec<f32>>)> {
    let mut all_chunks = Vec::new();
    let mut all_embeddings = Vec::new();

    let mut seen: HashSet<u64> = HashSet::new();
    let mut dedup_count = 0usize;
    let mut skipped_empty = 0usize;
    for doc in documents {
        if doc.content.is_empty() {
            skipped_empty += 1;
            continue;
        }
        let chunks = chunk_document(doc, strategy, recursive_chunker, timestamp_chunker)?;
        dedup_count += embed_doc_chunks(
            doc,
            chunks,
            embedder,
            dedup,
            &mut seen,
            &mut all_chunks,
            &mut all_embeddings,
        )?;
    }

    if skipped_empty > 0 {
        println!("Skipped {} empty documents", skipped_empty);
    }
    if dedup && dedup_count > 0 {
        println!("Deduplicated: removed {} duplicate chunks", dedup_count);
    }

    Ok((all_chunks, all_embeddings))
}

/// Discover files and load documents, reporting progress.
pub(crate) fn discover_and_load(
    path: &Path,
    recursive: bool,
    jobs: usize,
    exclude: &Option<GlobSet>,
) -> Result<(Vec<PathBuf>, HashMap<String, usize>, Vec<Document>)> {
    let registry = LoaderRegistry::new();
    let files = discover_files(path, recursive, &registry, exclude)?;

    if files.is_empty() {
        let exts = registry.supported_extensions().join(", ");
        anyhow::bail!(
            "No supported files found at: {} (supported: {})",
            path.display(),
            exts
        );
    }

    let classification = classify_files(&files);
    println!(
        "Scanning {}{}... found {} files",
        path.display(),
        if recursive { " (recursive)" } else { "" },
        files.len()
    );
    for (ext, count) in &classification {
        println!("  {} .{} files", count, ext);
    }

    if jobs > 1 {
        println!("Loading with {} parallel jobs", jobs);
    }
    let documents = load_documents(&files, &registry, jobs)?;
    report_media_text_split(&documents);
    Ok((files, classification, documents))
}

/// Print how many documents have timestamp metadata vs plain text.
pub(crate) fn report_media_text_split(documents: &[Document]) {
    let media_count = documents
        .iter()
        .filter(|d| d.metadata.contains_key("subtitle_cues"))
        .count();
    if media_count > 0 {
        let text_count = documents.len() - media_count;
        println!(
            "  {} with timestamps, {} plain text",
            media_count, text_count
        );
    }
}

/// Create an embedder based on the selected type and return it with metadata.
pub(crate) fn create_embedder(
    embedder_type: EmbedderType,
    dimension: usize,
    #[allow(unused_variables)] model: SemanticModel,
    documents: &[Document],
) -> Result<(Box<dyn Embedder>, usize, String, Option<String>)> {
    match embedder_type {
        EmbedderType::Tfidf => {
            let mut embedder = TfIdfEmbedder::new(dimension);
            let doc_texts: Vec<&str> = documents.iter().map(|d| d.content.as_str()).collect();
            embedder.fit(&doc_texts);
            println!("Using TF-IDF embedder (dimension: {})", dimension);
            Ok((Box::new(embedder), dimension, "tfidf".to_string(), None))
        }
        EmbedderType::Semantic => {
            #[cfg(feature = "embeddings")]
            {
                let model_type = match model {
                    SemanticModel::MiniLm => EmbeddingModelType::AllMiniLmL6V2,
                    SemanticModel::BgeSmall => EmbeddingModelType::BgeSmallEnV15,
                    SemanticModel::BgeBase => EmbeddingModelType::BgeBaseEnV15,
                };
                println!(
                    "Loading semantic model: {} (dimension: {})",
                    model_type.model_name(),
                    model_type.dimension()
                );
                let embedder = FastEmbedder::new(model_type)
                    .context("Failed to initialize semantic embedder")?;
                let dim = embedder.dimension();
                let name = model_type.model_name().to_string();
                Ok((Box::new(embedder), dim, "semantic".to_string(), Some(name)))
            }
            #[cfg(not(feature = "embeddings"))]
            {
                anyhow::bail!(
                    "Semantic embeddings require the 'embeddings' feature.\n\
                     Build with: cargo build --features embeddings"
                );
            }
        }
    }
}

/// Save a persisted index to disk, optionally writing a manifest and/or SQLite export.
pub(crate) fn save_index(
    persisted: &PersistedIndex,
    output: &str,
    manifest: bool,
    files: &[PathBuf],
    classification: &HashMap<String, usize>,
    sqlite: bool,
) -> Result<()> {
    let output_path = Path::new(output);
    fs::create_dir_all(output_path)?;

    let index_file = output_path.join("index.json");
    let json = serde_json::to_string_pretty(persisted)?;
    fs::write(&index_file, json)?;
    println!("Index saved to: {}", index_file.display());

    if manifest {
        let manifest_data = build_index_manifest(files, classification, &persisted.chunks);
        let manifest_file = output_path.join("manifest.json");
        let manifest_json = serde_json::to_string_pretty(&manifest_data)?;
        fs::write(&manifest_file, manifest_json)?;
        println!("Manifest saved to: {}", manifest_file.display());
    }

    if sqlite {
        export_sqlite(persisted, output_path)?;
    }

    Ok(())
}

/// Export a `PersistedIndex` to a `SqliteIndex` for FTS5 BM25 search.
#[cfg(feature = "sqlite")]
pub(crate) fn export_sqlite(persisted: &PersistedIndex, output_path: &Path) -> Result<()> {
    use std::collections::BTreeMap;

    let db_path = output_path.join("index.sqlite");
    // Remove stale DB so we get a clean export
    if db_path.exists() {
        fs::remove_file(&db_path)?;
    }
    let sqlite_index = aprender_rag::SqliteIndex::open(&db_path)
        .map_err(|e| anyhow::anyhow!("Failed to create SQLite index: {e}"))?;

    // Group chunks by source document
    let mut doc_chunks: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut doc_titles: HashMap<String, Option<String>> = HashMap::new();
    for (i, pc) in persisted.chunks.iter().enumerate() {
        let doc_id = pc.source.as_deref().unwrap_or("unknown").to_string();
        let chunk_id = format!("{}#{}", doc_id, i);
        doc_chunks
            .entry(doc_id.clone())
            .or_default()
            .push((chunk_id, pc.content.clone()));
        doc_titles.entry(doc_id).or_insert_with(|| pc.title.clone());
    }

    let doc_count = doc_chunks.len();
    let chunk_count = persisted.chunks.len();

    for (doc_id, chunks) in &doc_chunks {
        let title = doc_titles.get(doc_id).and_then(|t| t.as_deref());
        // Concatenate all chunk content as the document-level content
        let content: String = chunks
            .iter()
            .map(|(_, c)| c.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        sqlite_index
            .insert_document(doc_id, title, Some(doc_id.as_str()), &content, chunks, None)
            .map_err(|e| anyhow::anyhow!("Failed to insert document {doc_id}: {e}"))?;
    }

    sqlite_index
        .optimize()
        .map_err(|e| anyhow::anyhow!("Failed to optimize SQLite index: {e}"))?;

    println!(
        "SQLite index saved to: {} ({} docs, {} chunks)",
        db_path.display(),
        doc_count,
        chunk_count,
    );
    Ok(())
}

/// Stub when sqlite feature is not enabled.
#[cfg(not(feature = "sqlite"))]
pub(crate) fn export_sqlite(_persisted: &PersistedIndex, _output_path: &Path) -> Result<()> {
    anyhow::bail!(
        "SQLite export requires the 'sqlite' feature.\n\
         Build with: cargo build --features sqlite"
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_index(
    path: &str,
    output: &str,
    chunk_size: usize,
    chunk_overlap: usize,
    dimension: usize,
    embedder_type: EmbedderType,
    #[allow(unused_variables)] model: SemanticModel,
    recursive: bool,
    chunk_strategy: ChunkStrategy,
    jobs: usize,
    manifest: bool,
    exclude_patterns: &[String],
    dedup: bool,
    sqlite: bool,
    root_id: Option<&str>,
) -> Result<()> {
    let path = Path::new(path);
    if !path.exists() {
        anyhow::bail!("Path not found: {}", path.display());
    }
    let (base, root_id) = (
        crate::base_dir(path),
        crate::resolve_root_id(path, root_id)?,
    );

    let exclude = build_exclude_set(exclude_patterns)?;
    let (files, classification, documents) = discover_and_load(path, recursive, jobs, &exclude)?;
    let (embedder_box, actual_dimension, embedder_name, model_name) =
        create_embedder(embedder_type, dimension, model, &documents)?;

    let recursive_chunker = RecursiveChunker::new(chunk_size, chunk_overlap);
    let timestamp_chunker = TimestampChunker::new(60.0);
    let (all_chunks, all_embeddings) = chunk_and_embed(
        &documents,
        &*embedder_box,
        &recursive_chunker,
        &timestamp_chunker,
        chunk_strategy,
        dedup,
    )?;

    println!(
        "Indexed {} documents ({} chunks)",
        documents.len(),
        all_chunks.len()
    );
    let mut persisted = PersistedIndex {
        chunks: all_chunks,
        embeddings: all_embeddings,
        dimension: actual_dimension,
        embedder_type: embedder_name,
        model_name,
        ..Default::default()
    };
    attach_assets(base, &root_id, &documents, &mut persisted)?;

    save_index(
        &persisted,
        output,
        manifest,
        &files,
        &classification,
        sqlite,
    )
}

fn attach_assets(
    base: &Path,
    root: &str,
    docs: &[Document],
    idx: &mut PersistedIndex,
) -> Result<()> {
    let mut meta: HashMap<String, (Option<String>, String)> = HashMap::new();
    let mut known: HashSet<String> = idx.assets.iter().map(|a| a.sha256.clone()).collect();
    // Sorted so the first row kept per sha256 does not depend on parallel load order.
    let mut sorted: Vec<&Document> = docs.iter().filter(|d| !d.content.is_empty()).collect();
    sorted.sort_by(|a, b| a.source.cmp(&b.source));
    for d in sorted {
        let Some(raw) = d.source.as_deref() else {
            continue;
        };
        let p = Path::new(raw);
        let src = crate::canonical_source(base, root, p)?;
        let sha = match fs::read(p) {
            Ok(bytes) => {
                let sha = crate::sha256_hex(&bytes);
                let kind = p.extension().and_then(|e| e.to_str()).unwrap_or("unknown");
                let asset = AssetRow {
                    sha256: sha.clone(),
                    kind: kind.to_lowercase(),
                    source: src.clone(),
                };
                asset.validate()?;
                // As `upsert_asset`, without its scan of all assets for each file.
                if known.insert(sha.clone()) {
                    idx.assets.push(asset);
                }
                Some(sha)
            }
            Err(e) => {
                eprintln!("  Warning: skipping asset for {}: {}", p.display(), e);
                None
            }
        };
        meta.insert(raw.to_string(), (sha, src));
    }
    for pc in &mut idx.chunks {
        if let Some((sha, canon)) = pc.source.as_deref().and_then(|s| meta.get(s)) {
            pc.source = Some(canon.clone());
            if let Some(sha) = sha {
                pc.asset_id = sha.clone();
            }
        }
    }
    let by_canon: HashMap<&str, &str> = meta
        .values()
        .filter_map(|(s, c)| Some((c.as_str(), s.as_deref()?)))
        .collect();
    // Walk citers in source order so the edge list does not depend on parallel load order.
    let mut citers: Vec<&Document> = docs.iter().collect();
    citers.sort_by(|a, b| a.source.cmp(&b.source));
    for d in citers {
        if let Some((Some(sha), _)) = d.source.as_deref().and_then(|r| meta.get(r)) {
            extract_cites(base, root, sha, d, &by_canon, &mut idx.cites)?;
        }
    }
    idx.cites.sort_by(|a, b| {
        (&a.citing_sha256, &a.cited_sha256).cmp(&(&b.citing_sha256, &b.cited_sha256))
    });
    // Sorted by the whole row, so repeated edges are neighbours.
    idx.cites.dedup();
    idx.validate_assets()
}

/// Record `sha256:<hex>` mentions and in-base markdown links from `d` as cite edges,
/// one per mention: the caller drops the repeated ones.
fn extract_cites(
    base: &Path,
    root: &str,
    citing: &str,
    d: &Document,
    by_canon: &HashMap<&str, &str>,
    cites: &mut Vec<CiteRow>,
) -> Result<()> {
    for w in d.content.split("sha256:").skip(1) {
        // Exactly 64 hex digits: a 65th hex digit means this is not a sha256 digest.
        let next_is_hex = w.as_bytes().get(64).is_some_and(u8::is_ascii_hexdigit);
        if let Some(h) = w
            .get(..64)
            .filter(|s| !next_is_hex && s.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            cites.extend(CiteRow::new(citing, &h.to_ascii_lowercase())?);
        }
    }
    let parent = Path::new(d.source.as_deref().unwrap_or(""))
        .parent()
        .unwrap_or(base);
    let nb = normalize_lexical(base);
    for seg in d.content.split("](").skip(1) {
        let Some(tgt) = link_target(seg) else {
            continue;
        };
        if tgt.is_empty() || tgt.contains("://") || tgt.starts_with('/') {
            continue;
        }
        // `../` links resolve lexically; a target that leaves the base stays outside `nb`.
        // This runs after decoding, so `%2e%2e%2f` is refused like `../`.
        let full = normalize_lexical(&parent.join(&tgt));
        let canon = full
            .starts_with(&nb)
            .then(|| crate::canonical_source(&nb, root, &full).ok())
            .flatten();
        if let Some(cited) = canon.and_then(|c| by_canon.get(&*c).copied()) {
            cites.extend(CiteRow::new(citing, cited)?);
        }
    }
    Ok(())
}

/// Destination of the markdown link whose `](` precedes `seg`: `<dest>` or a bare run up to
/// whitespace or `)` (an optional title follows), then `#fragment` dropped and `%XX` decoded.
fn link_target(seg: &str) -> Option<String> {
    let seg = seg.trim_start();
    let raw = match seg.strip_prefix('<') {
        Some(rest) => rest.split('>').next().unwrap_or(""),
        None => seg
            .split(|c: char| c == ')' || c.is_whitespace())
            .next()
            .unwrap_or(""),
    };
    percent_decode(raw.split('#').next().unwrap_or(""))
}

/// Decode `%XX` escapes. A `%` not followed by two hex digits stays literal. `None` if the
/// result is not UTF-8.
fn percent_decode(s: &str) -> Option<String> {
    fn hex(c: u8) -> Option<u8> {
        u8::try_from((c as char).to_digit(16)?).ok()
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let escape = b.get(i + 1..i + 3).and_then(|p| match p {
            [h, l] => Some(hex(*h)? * 16 + hex(*l)?),
            _ => None,
        });
        match (b[i], escape) {
            (b'%', Some(v)) => {
                out.push(v);
                i += 3;
            }
            (c, _) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

/// Collapse `.` and `..` lexically. A `..` with nothing to pop is kept, so the path stays refused.
fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir if out.file_name().is_some() => {
                out.pop();
            }
            _ => out.push(c),
        }
    }
    out
}

/// Build a JSON manifest of indexed files and chunks.
// APR-MONO §S #1976: the `serde_json::json!` macro expands to an internal `.unwrap()`,
// which the workspace `.clippy.toml` disallowed-methods lint flags at the macro call site.
// The unwrap is inside library macro code, not author-written, so allow it locally.
#[allow(clippy::disallowed_methods)]
pub(crate) fn build_index_manifest(
    files: &[PathBuf],
    classification: &HashMap<String, usize>,
    chunks: &[PersistedChunk],
) -> serde_json::Value {
    let file_entries: Vec<serde_json::Value> = files
        .iter()
        .map(|f| {
            let ext = f.extension().and_then(|e| e.to_str()).unwrap_or("unknown");
            serde_json::json!({
                "path": f.to_string_lossy(),
                "extension": ext,
            })
        })
        .collect();

    serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "file_count": files.len(),
        "chunk_count": chunks.len(),
        "format_counts": classification,
        "files": file_entries,
    })
}

#[cfg(test)]
#[path = "ingest_skip_tests.rs"]
mod skip_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn index_in(
        src: &Path,
        out: &Path,
        exclude: &[String],
        dedup: bool,
        manifest: bool,
    ) -> Result<()> {
        run_index(
            &src.to_string_lossy(),
            &out.to_string_lossy(),
            200,
            20,
            64,
            EmbedderType::Tfidf,
            SemanticModel::MiniLm,
            true,
            ChunkStrategy::Recursive,
            1,
            manifest,
            exclude,
            dedup,
            false,
            None,
        )
    }

    fn read_index(out: &Path) -> serde_json::Value {
        let raw = fs::read_to_string(out.join("index.json")).expect("index.json written");
        serde_json::from_str(&raw).expect("index.json parses")
    }

    /// Rows come out as if each one had gone through `upsert_asset` and `add_cite`,
    /// which look for a duplicate on every insert.
    #[test]
    fn attach_assets_matches_row_by_row_deduplication() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let external = "AB".repeat(32); // a digest that is no file of this corpus
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };

        // File n10 to n19 repeat n0 to n9 byte for byte: same sha256, same edges.
        let mut bodies: Vec<(String, Vec<String>)> = Vec::new();
        for i in 0..10 {
            let mut body = format!("note {i}");
            let mut cited = Vec::new();
            for _ in 0..next(12) {
                match next(4) {
                    0 => {
                        body.push_str(&format!(" sha256:{external}"));
                        cited.push(external.to_ascii_lowercase());
                    }
                    _ => {
                        let name = format!("n{:02}.md", next(20));
                        body.push_str(&format!(" [x]({name})"));
                        cited.push(name);
                    }
                }
            }
            bodies.push((body, cited));
        }
        bodies.extend_from_within(..);

        let sha_of = |i: usize| crate::sha256_hex(bodies[i].0.as_bytes());
        let mut want = PersistedIndex::default();
        let mut docs = Vec::new();
        for (i, (body, _)) in bodies.iter().enumerate() {
            let path = base.join(format!("n{i:02}.md"));
            fs::write(&path, body).expect("write");
            let mut doc = Document::new(body.clone());
            doc.source = Some(path.to_string_lossy().into_owned());
            docs.push(doc);
            want.upsert_asset(AssetRow {
                sha256: sha_of(i),
                kind: "md".into(),
                source: format!("root/n{i:02}.md"),
            })
            .expect("valid asset");
        }
        for (i, (_, cited)) in bodies.iter().enumerate() {
            for target in cited {
                let file = target.strip_prefix('n').and_then(|t| t.strip_suffix(".md"));
                let cited_sha = match file {
                    Some(number) => sha_of(number.parse().expect("file number")),
                    None => target.clone(),
                };
                want.add_cite(&sha_of(i), &cited_sha).expect("valid edge");
            }
        }
        want.cites.sort_by(|a, b| {
            (&a.citing_sha256, &a.cited_sha256).cmp(&(&b.citing_sha256, &b.cited_sha256))
        });
        assert_eq!(want.assets.len(), 10);
        assert!(want.cites.len() > 10, "{} edges", want.cites.len());

        docs.reverse(); // load order must not matter
        let mut got = PersistedIndex::default();
        attach_assets(base, "root", &docs, &mut got).expect("attach");
        assert_eq!(got.assets, want.assets);
        assert_eq!(got.cites, want.cites);
    }

    #[test]
    fn run_index_missing_path_errors_and_writes_nothing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let out = tmp.path().join("out");
        let err = index_in(&tmp.path().join("nope"), &out, &[], false, false).expect_err("bails");
        assert!(err.to_string().contains("Path not found"), "{err}");
        assert!(!out.exists(), "no output dir on early bail");
    }

    #[test]
    fn run_index_bad_exclude_glob_errors_before_loading() {
        let tmp = tempfile::tempdir().expect("tempdir");
        fs::write(tmp.path().join("a.txt"), "hello world").expect("write");
        let out = tmp.path().join("out");
        let bad = vec!["[".to_string()];
        let err = index_in(tmp.path(), &out, &bad, false, false).expect_err("bad glob");
        assert!(err.to_string().contains("Invalid exclude glob"), "{err}");
        assert!(!out.exists());
    }

    #[test]
    fn run_index_no_supported_files_errors() {
        let tmp = tempfile::tempdir().expect("tempdir");
        fs::write(tmp.path().join("blob.zzz"), "x").expect("write");
        let out = tmp.path().join("out");
        let err = index_in(tmp.path(), &out, &[], false, false).expect_err("nothing to index");
        assert!(err.to_string().contains("No supported files"), "{err}");
    }

    #[test]
    fn run_index_writes_index_with_tfidf_metadata_and_no_manifest() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let src = tmp.path().join("src");
        fs::create_dir(&src).expect("mkdir");
        fs::write(src.join("a.txt"), "rust ownership and borrowing rules").expect("write");
        fs::write(src.join("b.txt"), "python decorators and generators").expect("write");
        let out = tmp.path().join("out");
        index_in(&src, &out, &[], false, false).expect("index");
        let idx = read_index(&out);
        assert_eq!(idx["embedder_type"], "tfidf");
        assert_eq!(idx["dimension"], 64);
        let chunks = idx["chunks"].as_array().expect("chunks");
        assert!(chunks.len() >= 2);
        assert_eq!(
            idx["embeddings"].as_array().expect("emb").len(),
            chunks.len()
        );
        assert!(
            !out.join("manifest.json").exists(),
            "manifest off by default"
        );
    }

    #[test]
    fn run_index_manifest_flag_writes_counts() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let src = tmp.path().join("src");
        fs::create_dir(&src).expect("mkdir");
        fs::write(src.join("a.txt"), "alpha beta gamma").expect("write");
        let out = tmp.path().join("out");
        index_in(&src, &out, &[], false, true).expect("index");
        let raw = fs::read_to_string(out.join("manifest.json")).expect("manifest");
        let m: serde_json::Value = serde_json::from_str(&raw).expect("json");
        assert_eq!(m["file_count"], 1);
        assert_eq!(
            m["chunk_count"],
            read_index(&out)["chunks"].as_array().expect("c").len()
        );
    }

    #[test]
    fn run_index_exclude_pattern_drops_matching_files() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let src = tmp.path().join("src");
        fs::create_dir(&src).expect("mkdir");
        fs::write(src.join("keep.txt"), "keepable unique words here").expect("write");
        fs::write(src.join("skip.txt"), "skippable distinct phrase there").expect("write");
        let out = tmp.path().join("out");
        index_in(&src, &out, &["**/skip.txt".to_string()], false, false).expect("index");
        let text = fs::read_to_string(out.join("index.json")).expect("read");
        assert!(text.contains("keepable"));
        assert!(
            !text.contains("skippable"),
            "excluded file leaked into index"
        );
    }

    #[test]
    fn run_index_dedup_removes_identical_chunks_across_files() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let src = tmp.path().join("src");
        fs::create_dir(&src).expect("mkdir");
        fs::write(src.join("a.txt"), "the very same sentence").expect("write");
        fs::write(src.join("b.txt"), "the very same sentence").expect("write");
        let (plain, deduped) = (tmp.path().join("plain"), tmp.path().join("deduped"));
        index_in(&src, &plain, &[], false, false).expect("plain");
        index_in(&src, &deduped, &[], true, false).expect("dedup");
        let n = |o: &Path| read_index(o)["chunks"].as_array().expect("c").len();
        assert_eq!(n(&plain), 2);
        assert_eq!(n(&deduped), 1);
    }

    #[test]
    fn run_index_sqlite_flag_without_feature_errors_after_saving_json() {
        if cfg!(feature = "sqlite") {
            return;
        }
        let tmp = tempfile::tempdir().expect("tempdir");
        let src = tmp.path().join("src");
        fs::create_dir(&src).expect("mkdir");
        fs::write(src.join("a.txt"), "some content").expect("write");
        let out = tmp.path().join("out");
        let err = run_index(
            &src.to_string_lossy(),
            &out.to_string_lossy(),
            200,
            20,
            64,
            EmbedderType::Tfidf,
            SemanticModel::MiniLm,
            true,
            ChunkStrategy::Recursive,
            1,
            false,
            &[],
            false,
            true,
            None,
        )
        .expect_err("sqlite feature off");
        assert!(err.to_string().contains("'sqlite' feature"), "{err}");
        assert!(out.join("index.json").exists());
    }
}
