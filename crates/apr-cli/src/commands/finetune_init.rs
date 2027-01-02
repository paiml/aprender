//! Deterministic `apr finetune --init-recipe` scaffolder with duplicate-grouped
//! `--auto-split`, dual train+heldout SHA-256 pinning, single-open `O_NOFOLLOW`
//! snapshot reads, `(dev, ino)` collision checks, 13-gram contamination audit on
//! explicit `--heldout`, and content-addressed atomic publish.
//!
//! Hardware-independent by construction: resolves the preset deterministically,
//! emits a fully materialized `apr-recipe-v1` YAML, validates the staged recipe
//! with `TrainRecipe::load` + `require_inputs()`, and atomically publishes splits
//! before renaming `<OUT.yaml>` last.

use super::dataset_canon::{audit_train_against_heldout, canonicalize_jsonl_row};
use super::finetune_preset::{resolve_preset_plan, PresetOverrides, ResolvedPresetPlan};
use super::train_recipe::{sha256_bytes, TrainRecipe, RECIPE_SCHEMA};
use crate::error::{CliError, Result};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static STAGE_NONCE: AtomicU64 = AtomicU64::new(0);

/// Arguments for [`run_finetune_init`].
#[derive(Debug, Clone)]
pub(crate) struct FinetuneInitArgs {
    pub(crate) preset: String,
    pub(crate) base: PathBuf,
    pub(crate) train_input: PathBuf,
    pub(crate) heldout: Option<PathBuf>,
    pub(crate) auto_split: Option<f64>,
    pub(crate) seed: u64,
    pub(crate) vram_gb: Option<f64>,
    pub(crate) out_recipe: PathBuf,
    pub(crate) force: bool,
}

/// Summary returned after publishing a validated recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FinetuneInitResult {
    pub(crate) recipe_path: PathBuf,
    pub(crate) train_path: PathBuf,
    pub(crate) heldout_path: PathBuf,
    pub(crate) train_sha256: String,
    pub(crate) heldout_sha256: String,
    pub(crate) train_rows: usize,
    pub(crate) heldout_rows: usize,
}

/// Pinned SplitMix64 PRNG (versioned deterministic shuffle for `--auto-split`).
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Single-open `O_NOFOLLOW` + regular-file snapshot read returning `(utf8, sha256)`.
fn read_regular_file_nofollow(path: &Path) -> Result<(String, String)> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut file = opts.open(path).map_err(|e| {
        CliError::ValidationFailed(format!("cannot open {} (O_NOFOLLOW): {e}", path.display()))
    })?;
    let meta = file
        .metadata()
        .map_err(|e| CliError::ValidationFailed(format!("cannot stat {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(CliError::ValidationFailed(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| CliError::ValidationFailed(format!("cannot read {}: {e}", path.display())))?;
    let sha = sha256_bytes(&bytes);
    let text = String::from_utf8(bytes).map_err(|e| {
        CliError::ValidationFailed(format!("{} is not valid UTF-8: {e}", path.display()))
    })?;
    Ok((text, sha))
}

#[cfg(unix)]
fn same_inode(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(a), fs::metadata(b)) {
        (Ok(x), Ok(y)) => x.dev() == y.dev() && x.ino() == y.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_inode(_a: &Path, _b: &Path) -> bool {
    false
}

fn check_no_collision(src: &Path, targets: &[&Path]) -> Result<()> {
    let canon_src = fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
    for target in targets {
        if same_inode(src, target) {
            return Err(CliError::ValidationFailed(format!(
                "refusing to overwrite input file {} (same device/inode as {})",
                src.display(),
                target.display()
            )));
        }
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        let resolved = match target.file_name() {
            Some(name) => canon_parent.join(name),
            None => canon_parent,
        };
        if resolved == canon_src {
            return Err(CliError::ValidationFailed(format!(
                "refusing to overwrite input file {}",
                src.display()
            )));
        }
    }
    Ok(())
}

fn check_no_clobber(targets: &[&Path], force: bool) -> Result<()> {
    if force {
        return Ok(());
    }
    for target in targets {
        if target.exists() {
            return Err(CliError::ValidationFailed(format!(
                "output file already exists: {} (pass --force to overwrite)",
                target.display()
            )));
        }
    }
    Ok(())
}

fn parse_non_empty_lines(src: &str) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::ValidationFailed(format!(
                "blank line at line {line_no} is forbidden in JSONL dataset"
            )));
        }
        lines.push(trimmed.to_string());
    }
    Ok(lines)
}

fn group_jsonl_examples(lines: &[String]) -> Result<Vec<Vec<String>>> {
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (idx, line) in lines.iter().enumerate() {
        let ex = canonicalize_jsonl_row(line, idx + 1)?;
        groups.entry(ex.sha256).or_default().push(line.clone());
    }
    // BTreeMap iterates stably sorted by canonical group digest.
    Ok(groups.into_values().collect())
}

/// Deterministically split JSONL rows into `(train_lines, heldout_lines)`,
/// keeping identical normalized examples strictly inside one partition.
pub(crate) fn deterministic_grouped_split(
    input_path: &Path,
    frac: f64,
    seed: u64,
) -> Result<(Vec<String>, Vec<String>)> {
    if !(frac.is_finite() && frac > 0.0 && frac < 0.5) {
        return Err(CliError::ValidationFailed(format!(
            "invalid --auto-split fraction {frac}: must be in (0.0, 0.5)"
        )));
    }
    let (src, _raw_sha) = read_regular_file_nofollow(input_path)?;
    let lines = parse_non_empty_lines(&src)?;
    let mut groups = group_jsonl_examples(&lines)?;
    if groups.len() < 2 {
        return Err(CliError::ValidationFailed(format!(
            "--auto-split requires at least 2 unique normalized examples, found {}",
            groups.len()
        )));
    }

    let mut rng = SplitMix64::new(seed);
    for i in (1..groups.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        groups.swap(i, j);
    }

    let heldout_groups = (((groups.len() as f64) * frac).floor() as usize)
        .max(1)
        .min(groups.len() - 1);
    let mut heldout = Vec::new();
    let mut train = Vec::new();
    for (idx, rows) in groups.into_iter().enumerate() {
        if idx < heldout_groups {
            heldout.extend(rows);
        } else {
            train.extend(rows);
        }
    }
    Ok((train, heldout))
}

#[cfg(unix)]
fn set_mode_0600(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|e| {
        CliError::ValidationFailed(format!("failed to chmod 0600 {}: {e}", path.display()))
    })
}

#[cfg(not(unix))]
fn set_mode_0600(_path: &Path) -> Result<()> {
    Ok(())
}

fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

fn write_synced_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path).map_err(|e| {
        CliError::ValidationFailed(format!("failed to write {}: {e}", path.display()))
    })?;
    set_mode_0600(path)?;
    f.write_all(bytes).map_err(|e| {
        CliError::ValidationFailed(format!("failed to write {}: {e}", path.display()))
    })?;
    f.sync_all()
        .map_err(|e| CliError::ValidationFailed(format!("failed to fsync {}: {e}", path.display())))
}

fn encode_lines_with_sha(lines: &[String]) -> (Vec<u8>, String) {
    let mut buf = String::new();
    for line in lines {
        buf.push_str(line);
        buf.push('\n');
    }
    let bytes = buf.into_bytes();
    let sha = sha256_bytes(&bytes);
    (bytes, sha)
}

fn render_materialized_recipe(
    name: &str,
    base: &str,
    train_rel: &str,
    train_sha: &str,
    heldout_rel: &str,
    heldout_sha: &str,
    seed: u64,
    plan: &ResolvedPresetPlan,
) -> String {
    [
        format!("recipe: {RECIPE_SCHEMA}"),
        format!("name: {name}"),
        format!("base: {base}"),
        format!("model_size: \"{}\"", plan.model_size),
        format!("method: {}", plan.method),
        "data:".to_string(),
        format!("  train: {train_rel}"),
        format!("  sha256: {train_sha}"),
        "eval:".to_string(),
        format!("  heldout: {heldout_rel}"),
        format!("  sha256: {heldout_sha}"),
        format!("seed: {seed}"),
        "training:".to_string(),
        format!("  rank: {}", plan.rank),
        format!("  epochs: {}", plan.epochs),
        format!("  learning_rate: {}", plan.learning_rate),
        format!("  max_seq_len: {}", plan.max_seq_len),
        "lora:".to_string(),
        format!("  alpha: {}", plan.lora_alpha),
        String::new(),
    ]
    .join("\n")
}

fn publish_staged_file(staged: &Path, final_path: &Path) -> Result<()> {
    fs::rename(staged, final_path).map_err(|e| {
        CliError::ValidationFailed(format!(
            "failed to publish {} -> {}: {e}",
            staged.display(),
            final_path.display()
        ))
    })?;
    if let Some(parent) = final_path.parent() {
        sync_dir(parent);
    }
    Ok(())
}

fn run_staged_autosplit(
    args: &FinetuneInitArgs,
    frac: f64,
    resolved: &ResolvedPresetPlan,
    out_dir: &Path,
    stage_dir: &Path,
    stem: &str,
    base_abs: &Path,
) -> Result<FinetuneInitResult> {
    let (train_lines, heldout_lines) =
        deterministic_grouped_split(&args.train_input, frac, args.seed)?;
    let (train_bytes, train_sha) = encode_lines_with_sha(&train_lines);
    let (heldout_bytes, heldout_sha) = encode_lines_with_sha(&heldout_lines);

    let train_name = format!("{stem}.train.{}.jsonl", &train_sha[..16]);
    let heldout_name = format!("{stem}.heldout.{}.jsonl", &heldout_sha[..16]);
    let final_train = out_dir.join(&train_name);
    let final_heldout = out_dir.join(&heldout_name);
    check_no_collision(
        &args.train_input,
        &[&args.out_recipe, &final_train, &final_heldout],
    )?;
    check_no_clobber(
        &[&args.out_recipe, &final_train, &final_heldout],
        args.force,
    )?;

    let staged_train = stage_dir.join(&train_name);
    let staged_heldout = stage_dir.join(&heldout_name);
    write_synced_0600(&staged_train, &train_bytes)?;
    write_synced_0600(&staged_heldout, &heldout_bytes)?;

    let yaml = render_materialized_recipe(
        stem,
        &base_abs.display().to_string(),
        &train_name,
        &train_sha,
        &heldout_name,
        &heldout_sha,
        args.seed,
        resolved,
    );
    let staged_recipe = stage_dir.join("recipe.yaml");
    write_synced_0600(&staged_recipe, yaml.as_bytes())?;
    let parsed = TrainRecipe::load(&staged_recipe)?;
    if base_abs.is_file() {
        parsed.require_inputs()?;
    }

    // Publish content-addressed split files FIRST, then rename <OUT.yaml> LAST.
    publish_staged_file(&staged_train, &final_train)?;
    publish_staged_file(&staged_heldout, &final_heldout)?;
    publish_staged_file(&staged_recipe, &args.out_recipe)?;

    Ok(FinetuneInitResult {
        recipe_path: args.out_recipe.clone(),
        train_path: final_train,
        heldout_path: final_heldout,
        train_sha256: train_sha,
        heldout_sha256: heldout_sha,
        train_rows: train_lines.len(),
        heldout_rows: heldout_lines.len(),
    })
}

fn run_staged_explicit_heldout(
    args: &FinetuneInitArgs,
    heldout_in: &Path,
    resolved: &ResolvedPresetPlan,
    stage_dir: &Path,
    stem: &str,
    base_abs: &Path,
) -> Result<FinetuneInitResult> {
    check_no_collision(&args.train_input, &[&args.out_recipe, heldout_in])?;
    check_no_collision(heldout_in, &[&args.out_recipe])?;
    check_no_clobber(&[&args.out_recipe], args.force)?;

    let (train_src, train_sha) = read_regular_file_nofollow(&args.train_input)?;
    let (heldout_src, heldout_sha) = read_regular_file_nofollow(heldout_in)?;
    let train_lines = parse_non_empty_lines(&train_src)?;
    let heldout_lines = parse_non_empty_lines(&heldout_src)?;

    let report = audit_train_against_heldout(&train_lines, &heldout_lines)?;
    if !report.is_clean() {
        return Err(CliError::ValidationFailed(format!(
            "contamination detected between --data and --heldout (exact={}, 13-gram={}, short_row={})",
            report.exact_overlaps, report.ngram_overlaps, report.short_row_overlaps
        )));
    }

    let train_abs =
        fs::canonicalize(&args.train_input).unwrap_or_else(|_| args.train_input.clone());
    let heldout_abs = fs::canonicalize(heldout_in).unwrap_or_else(|_| heldout_in.to_path_buf());
    let yaml = render_materialized_recipe(
        stem,
        &base_abs.display().to_string(),
        &train_abs.display().to_string(),
        &train_sha,
        &heldout_abs.display().to_string(),
        &heldout_sha,
        args.seed,
        resolved,
    );
    let staged_recipe = stage_dir.join("recipe.yaml");
    write_synced_0600(&staged_recipe, yaml.as_bytes())?;
    let parsed = TrainRecipe::load(&staged_recipe)?;
    if base_abs.is_file() {
        parsed.require_inputs()?;
    }
    publish_staged_file(&staged_recipe, &args.out_recipe)?;

    Ok(FinetuneInitResult {
        recipe_path: args.out_recipe.clone(),
        train_path: train_abs,
        heldout_path: heldout_abs,
        train_sha256: train_sha,
        heldout_sha256: heldout_sha,
        train_rows: train_lines.len(),
        heldout_rows: heldout_lines.len(),
    })
}

/// Scaffold a fully materialized, validated `apr-recipe-v1` YAML (and optional
/// deterministic grouped split files), staged and published atomically.
pub(crate) fn run_finetune_init(args: &FinetuneInitArgs) -> Result<FinetuneInitResult> {
    if args.heldout.is_some() == args.auto_split.is_some() {
        return Err(CliError::ValidationFailed(
            "apr finetune --init-recipe requires exactly one of --heldout <FILE> or --auto-split <FRAC>"
                .to_string(),
        ));
    }
    let resolved = resolve_preset_plan(
        &args.preset,
        &PresetOverrides {
            vram_gb: args.vram_gb,
            ..Default::default()
        },
    )?;

    let out_dir = args
        .out_recipe
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(out_dir).map_err(|e| {
        CliError::ValidationFailed(format!("cannot create {}: {e}", out_dir.display()))
    })?;

    let stem = args
        .out_recipe
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("recipe");

    let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
    let stage_dir = out_dir.join(format!(
        ".apr-init-stage-{stem}-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&stage_dir)
        .map_err(|e| CliError::ValidationFailed(format!("cannot create staging dir: {e}")))?;

    let base_abs = fs::canonicalize(&args.base).unwrap_or_else(|_| args.base.clone());
    let res = if let Some(frac) = args.auto_split {
        run_staged_autosplit(args, frac, &resolved, out_dir, &stage_dir, stem, &base_abs)
    } else if let Some(ref heldout_in) = args.heldout {
        run_staged_explicit_heldout(args, heldout_in, &resolved, &stage_dir, stem, &base_abs)
    } else {
        Err(CliError::ValidationFailed("missing --heldout".to_string()))
    };
    let _ = fs::remove_dir_all(&stage_dir);
    res
}

#[cfg(test)]
#[path = "finetune_init_tests.rs"]
mod tests;
