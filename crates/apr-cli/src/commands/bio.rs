//! `apr bio` (BIO-CLI-001): thin routing onto `aprender_bio::cli_ops`.
//!
//! Every format rule, parse, conversion and exit code lives in `cli_ops`. This
//! module reads the file, resolves the format name (from `--format` or the
//! extension), calls one `cli_ops` handler, and maps its exit code onto
//! [`CliError`]: 4 becomes `InvalidInput`, 12 becomes `Refused`.

use std::io::Write;
use std::path::{Path, PathBuf};

use aprender_bio::cli_ops::{self, BioFormat, CliOpError};

use crate::error::{refuse_overwrite, CliError, Result};
use crate::{BioCommands, FreeText, InputFile, OutputPath};

/// Run one `apr bio` subcommand. `json` selects a JSON report for the commands
/// that print one; `convert` with no `--output` writes the converted bytes to stdout.
pub(crate) fn run(command: &BioCommands, json: bool) -> Result<()> {
    match command {
        BioCommands::Inspect { file, format } => inspect_cmd(file, format.as_ref(), json),
        BioCommands::Validate { file, format } => validate_cmd(file, format.as_ref(), json),
        BioCommands::Convert {
            file,
            from,
            to,
            output,
            allow_lossy,
            force,
        } => convert_cmd(
            file,
            from.as_ref(),
            to,
            output.as_ref(),
            *allow_lossy,
            *force,
            json,
        ),
        BioCommands::Index {
            file,
            format,
            output,
            force,
        } => index_cmd(file, format.as_ref(), output.as_ref(), *force, json),
        BioCommands::Featurize { file, format, k } => {
            featurize_cmd(file, format.as_ref(), *k, json)
        }
    }
}

/// Map a `cli_ops` failure onto the CLI's error type by its exit code.
fn map_op(e: CliOpError) -> CliError {
    match e.exit_code {
        cli_ops::EXIT_INPUT_UNUSABLE => CliError::InvalidInput(e.to_string()),
        cli_ops::EXIT_REFUSED => CliError::Refused(e.to_string()),
        _ => CliError::ValidationFailed(e.to_string()),
    }
}

/// Read the input file, with the same missing/not-a-file errors every command gives.
fn read_input(file: &InputFile) -> Result<Vec<u8>> {
    let path = file.as_path();
    if !path.exists() {
        return Err(CliError::FileNotFound(path.to_path_buf()));
    }
    if !path.is_file() {
        return Err(CliError::NotAFile(path.to_path_buf()));
    }
    Ok(std::fs::read(path)?)
}

/// The format name from `--format`, or else from the file extension.
fn parse_format(name: &str) -> Result<BioFormat> {
    BioFormat::from_name(name).map_err(map_op)
}

/// Resolve the format of `path`: an explicit `--format` wins; otherwise the extension.
fn resolve_format(explicit: Option<&FreeText>, path: &Path) -> Result<BioFormat> {
    if let Some(name) = explicit {
        return parse_format(name.as_str());
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("bgz") => parse_format("bgzf"),
        Some("fna") => parse_format("fasta"),
        Some(e) => parse_format(e),
        None => Err(CliError::Refused(format!(
            "BIO_ERR_NO_FORMAT: cannot tell the format of {}; pass --format",
            path.display()
        ))),
    }
}

/// The canonical lowercase label of a format (`fasta`, `gff3`, ...).
fn label(format: BioFormat) -> String {
    format!("{format:?}").to_ascii_lowercase()
}

/// Print a report: the JSON value under `--json`, otherwise the text line.
fn report(json: bool, value: &serde_json::Value, text: &str) {
    if json {
        println!("{value}");
    } else {
        println!("{text}");
    }
}

fn inspect_cmd(file: &InputFile, format: Option<&FreeText>, json: bool) -> Result<()> {
    let input = read_input(file)?;
    let format = resolve_format(format, file.as_path())?;
    let summary = cli_ops::inspect(format, &input).map_err(map_op)?;
    let value = serde_json::json!({
        "format": label(summary.format),
        "records": summary.record_count,
        "detail": summary.detail,
    });
    let text = format!(
        "format: {}\nrecords: {}\ndetail: {}",
        label(summary.format),
        summary.record_count,
        summary.detail
    );
    report(json, &value, &text);
    Ok(())
}

fn validate_cmd(file: &InputFile, format: Option<&FreeText>, json: bool) -> Result<()> {
    let input = read_input(file)?;
    let format = resolve_format(format, file.as_path())?;
    let summary = cli_ops::validate(format, &input).map_err(map_op)?;
    let value = serde_json::json!({
        "valid": true,
        "format": label(summary.format),
        "records": summary.record_count,
    });
    let text = format!(
        "ok: {} parses as {} ({} records)",
        file.as_path().display(),
        label(summary.format),
        summary.record_count
    );
    report(json, &value, &text);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn convert_cmd(
    file: &InputFile,
    from: Option<&FreeText>,
    to: &FreeText,
    output: Option<&OutputPath>,
    allow_lossy: bool,
    force: bool,
    json: bool,
) -> Result<()> {
    // Refuse an overwrite before doing any work, so a refused run leaves the file alone.
    let target = output.map(|o| o.as_path().to_path_buf());
    if let Some(path) = &target {
        refuse_overwrite(path, force)?;
    }
    let input = read_input(file)?;
    let from = resolve_format(from, file.as_path())?;
    let to = parse_format(to.as_str())?;
    let bytes = cli_ops::convert_with_lossy(from, to, &input, allow_lossy).map_err(map_op)?;
    let Some(path) = target else {
        std::io::stdout().write_all(&bytes)?;
        return Ok(());
    };
    std::fs::write(&path, &bytes)?;
    let value = serde_json::json!({
        "output": path.display().to_string(),
        "format": label(to),
        "bytes": bytes.len(),
    });
    let text = format!(
        "wrote {} ({} bytes, {})",
        path.display(),
        bytes.len(),
        label(to)
    );
    report(json, &value, &text);
    Ok(())
}

/// `<input>.fai` or `<input>.gzi`: the input path with the index suffix appended.
fn default_index_path(input: &Path, suffix: &str) -> PathBuf {
    let mut name = input.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

fn index_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    output: Option<&OutputPath>,
    force: bool,
    json: bool,
) -> Result<()> {
    let input_path = file.as_path();
    let format = resolve_format(format, input_path)?;
    let (bytes, suffix) = match format {
        BioFormat::Fasta => (
            cli_ops::index_fasta(&read_input(file)?).map_err(map_op)?,
            ".fai",
        ),
        BioFormat::Bgzf => (
            cli_ops::index_bgzf(&read_input(file)?).map_err(map_op)?,
            ".gzi",
        ),
        other => {
            return Err(CliError::Refused(format!(
                "BIO_ERR_INDEX_FORMAT: index supports fasta and bgzf, not {}",
                label(other)
            )))
        }
    };
    let path = match output {
        Some(o) => o.as_path().to_path_buf(),
        None => default_index_path(input_path, suffix),
    };
    refuse_overwrite(&path, force)?;
    std::fs::write(&path, &bytes)?;
    let value = serde_json::json!({
        "index": path.display().to_string(),
        "bytes": bytes.len(),
    });
    let text = format!("wrote index {} ({} bytes)", path.display(), bytes.len());
    report(json, &value, &text);
    Ok(())
}

fn featurize_cmd(file: &InputFile, format: Option<&FreeText>, k: usize, json: bool) -> Result<()> {
    let input = read_input(file)?;
    let format = resolve_format(format, file.as_path())?;
    let counts = cli_ops::featurize_kmers(&input, format, k).map_err(map_op)?;
    if json {
        let rows: Vec<serde_json::Value> = counts
            .iter()
            .map(|(kmer, count)| serde_json::json!({ "kmer": kmer, "count": count }))
            .collect();
        println!("{}", serde_json::Value::Array(rows));
    } else {
        println!("kmer,count");
        for (kmer, count) in &counts {
            println!("{kmer},{count}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FASTA: &[u8] = b">chr1 desc\nACGTACGT\nAC\n>chr2\nTTTT\n";
    const FASTQ: &[u8] = b"@r1\nACGT\n+\nIIII\n@r2\nGGCC\n+\nJJJJ\n";
    /// Quality string one byte short of the sequence: the FASTQ parser must refuse it.
    const FASTQ_BAD: &[u8] = b"@r1\nACGT\n+\nII\n";

    fn input_of(path: &Path) -> InputFile {
        InputFile::from(path.to_str().expect("utf8 path"))
    }

    fn output_of(path: &Path) -> OutputPath {
        OutputPath::from(path.to_str().expect("utf8 path"))
    }

    fn write(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write fixture");
        path
    }

    #[test]
    fn inspect_fasta_text_is_ok() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fa", FASTA);
        assert!(inspect_cmd(&input_of(&path), None, false).is_ok());
    }

    #[test]
    fn inspect_fasta_json_is_ok() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fasta", FASTA);
        assert!(inspect_cmd(&input_of(&path), None, true).is_ok());
    }

    #[test]
    fn inspect_missing_file_is_file_not_found() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("absent.fa");
        let err = inspect_cmd(&input_of(&path), None, false).expect_err("missing");
        assert!(matches!(err, CliError::FileNotFound(_)));
        assert_eq!(err.exit_code_value(), 3);
    }

    #[test]
    fn inspect_directory_is_not_a_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = inspect_cmd(&input_of(dir.path()), Some(&FreeText::from("fasta")), false)
            .expect_err("directory");
        assert!(matches!(err, CliError::NotAFile(_)));
    }

    #[test]
    fn validate_valid_fasta_is_ok() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fa", FASTA);
        assert!(validate_cmd(&input_of(&path), None, false).is_ok());
    }

    #[test]
    fn validate_malformed_fastq_is_invalid_input_exit_4() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "bad.fq", FASTQ_BAD);
        let err = validate_cmd(&input_of(&path), None, false).expect_err("malformed");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
    }

    #[test]
    fn convert_fastq_to_fasta_without_allow_lossy_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "reads.fq", FASTQ);
        let out = dir.path().join("reads.fa");
        let err = convert_cmd(
            &input_of(&src),
            None,
            &FreeText::from("fasta"),
            Some(&output_of(&out)),
            false,
            false,
            false,
        )
        .expect_err("lossy");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert!(!out.exists(), "a refused conversion must not write");
    }

    #[test]
    fn convert_fastq_to_fasta_with_allow_lossy_writes_then_refuses_then_forces() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "reads.fq", FASTQ);
        let out = dir.path().join("reads.fa");
        let to = FreeText::from("fasta");
        let target = output_of(&out);

        convert_cmd(
            &input_of(&src),
            None,
            &to,
            Some(&target),
            true,
            false,
            false,
        )
        .expect("lossy convert with flag");
        let written = std::fs::read_to_string(&out).expect("output exists");
        assert!(written.starts_with(">r1"), "{written}");

        let err = convert_cmd(
            &input_of(&src),
            None,
            &to,
            Some(&target),
            true,
            false,
            false,
        )
        .expect_err("exists without force");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        assert_eq!(err.exit_code_value(), 5);

        convert_cmd(&input_of(&src), None, &to, Some(&target), true, true, true)
            .expect("force overwrites");
    }

    #[test]
    fn convert_to_stdout_when_no_output_is_ok() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        convert_cmd(
            &input_of(&src),
            None,
            &FreeText::from("fasta"),
            None,
            false,
            false,
            false,
        )
        .expect("round trip to stdout");
    }

    #[test]
    fn convert_unknown_target_format_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let err = convert_cmd(
            &input_of(&src),
            None,
            &FreeText::from("parquet"),
            None,
            false,
            false,
            false,
        )
        .expect_err("unknown");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert!(err.to_string().contains("BIO_ERR_UNKNOWN_FORMAT"));
    }

    #[test]
    fn index_fasta_writes_fai_beside_input() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        index_cmd(&input_of(&src), None, None, false, false).expect("index");
        let fai = dir.path().join("seqs.fa.fai");
        let text = std::fs::read_to_string(&fai).expect("fai exists");
        assert!(text.starts_with("chr1\t"), "{text}");
    }

    #[test]
    fn index_refuses_overwrite_without_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        index_cmd(&input_of(&src), None, None, false, false).expect("first index");
        let err = index_cmd(&input_of(&src), None, None, false, false).expect_err("second");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        index_cmd(&input_of(&src), None, None, true, false).expect("force");
    }

    #[test]
    fn index_fastq_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "reads.fq", FASTQ);
        let err = index_cmd(&input_of(&src), None, None, false, false).expect_err("fastq");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
    }

    #[test]
    fn featurize_k3_json_is_ok() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        featurize_cmd(&input_of(&src), None, 3, true).expect("featurize k=3");
    }

    #[test]
    fn featurize_k_zero_is_invalid_input_exit_4() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let err = featurize_cmd(&input_of(&src), None, 0, false).expect_err("k=0");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
    }

    #[test]
    fn featurize_bed_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "regions.bed", b"chr1\t0\t10\n");
        let err = featurize_cmd(&input_of(&src), None, 3, false).expect_err("bed");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
    }

    #[test]
    fn extensionless_file_without_format_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "noext", FASTA);
        let err = inspect_cmd(&input_of(&src), None, false).expect_err("no format");
        assert!(err.to_string().contains("BIO_ERR_NO_FORMAT"), "{err}");
    }

    #[test]
    fn explicit_format_overrides_extension() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.txt", FASTA);
        inspect_cmd(&input_of(&src), Some(&FreeText::from("fasta")), false)
            .expect("explicit --format");
    }

    #[test]
    fn refused_maps_to_exit_12_and_displays_its_message() {
        let err = CliError::Refused("BIO_ERR_X: nope".to_string());
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(err.to_string(), "BIO_ERR_X: nope");
    }
}
