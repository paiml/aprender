//! `apr bio` (BIO-CLI-001): routing onto `aprender_bio::cli_ops`.
//!
//! Parsing, conversion, indexing, k-mer counting, the format-name table and the
//! exit codes live in `cli_ops`. This module owns what a file-based command adds
//! to them: reading the input, choosing a default format from the file extension
//! (`bgz` means `bgzf`, `fna` means `fasta`, any other extension is a format
//! name), choosing the index suffix (`.fai` for FASTA, `.gzi` for BGZF), writing
//! output files, and printing reports. A `cli_ops` exit code maps onto
//! [`CliError`]: 4 becomes `InvalidInput`, 12 becomes `Refused`.

use std::io::Write;
use std::path::{Path, PathBuf};

use aprender_bio::cli_ops::{self, BioFormat, CliOpError};

use crate::error::{refuse_overwrite, CliError, Result};
use crate::{BioCommands, FreeText, InputFile, OutputPath};

/// Run one `apr bio` subcommand. `json` selects a JSON report for the commands
/// that print one; `convert` with no `--output` writes the converted bytes to stdout.
pub(crate) fn run(command: &BioCommands, json: bool) -> Result<()> {
    let stdout = std::io::stdout();
    run_to(command, json, &mut stdout.lock())
}

/// [`run`] with the output stream named, so a test can read what a user would see.
fn run_to(command: &BioCommands, json: bool, out: &mut dyn Write) -> Result<()> {
    match command {
        BioCommands::Inspect { file, format } => inspect_cmd(file, format.as_ref(), json, out),
        BioCommands::Validate { file, format } => validate_cmd(file, format.as_ref(), json, out),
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
            out,
        ),
        BioCommands::Index {
            file,
            format,
            output,
            force,
        } => index_cmd(file, format.as_ref(), output.as_ref(), *force, json, out),
        BioCommands::Featurize { file, format, k } => {
            featurize_cmd(file, format.as_ref(), *k, json, out)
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

/// Write a report: the JSON value under `--json`, otherwise the text, one line each.
fn report(out: &mut dyn Write, json: bool, value: &serde_json::Value, text: &str) -> Result<()> {
    if json {
        writeln!(out, "{value}")?;
    } else {
        writeln!(out, "{text}")?;
    }
    Ok(())
}

fn inspect_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    json: bool,
    out: &mut dyn Write,
) -> Result<()> {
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
    report(out, json, &value, &text)
}

fn validate_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    json: bool,
    out: &mut dyn Write,
) -> Result<()> {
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
    report(out, json, &value, &text)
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
    out: &mut dyn Write,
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
        out.write_all(&bytes)?;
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
    report(out, json, &value, &text)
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
    out: &mut dyn Write,
) -> Result<()> {
    let input_path = file.as_path();
    let input = read_input(file)?;
    let format = resolve_format(format, input_path)?;
    let (bytes, suffix) = match format {
        BioFormat::Fasta => (cli_ops::index_fasta(&input).map_err(map_op)?, ".fai"),
        BioFormat::Bgzf => (cli_ops::index_bgzf(&input).map_err(map_op)?, ".gzi"),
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
    report(out, json, &value, &text)
}

fn featurize_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    k: usize,
    json: bool,
    out: &mut dyn Write,
) -> Result<()> {
    let input = read_input(file)?;
    let format = resolve_format(format, file.as_path())?;
    let counts = cli_ops::featurize_kmers(&input, format, k).map_err(map_op)?;
    if json {
        let rows: Vec<serde_json::Value> = counts
            .iter()
            .map(|(kmer, count)| serde_json::json!({ "kmer": kmer, "count": count }))
            .collect();
        writeln!(out, "{}", serde_json::Value::Array(rows))?;
    } else {
        writeln!(out, "kmer,count")?;
        for (kmer, count) in &counts {
            writeln!(out, "{kmer},{count}")?;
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
    /// What `FASTA` converts to (and back): the header line keeps its description.
    const FASTA_OUT: &str = ">chr1 desc\nACGTACGTAC\n>chr2\nTTTT\n";
    /// What `FASTQ` becomes under `--allow-lossy`: names and bases, no qualities.
    const FASTQ_AS_FASTA: &str = ">r1\nACGT\n>r2\nGGCC\n";

    fn input_of(path: &Path) -> InputFile {
        InputFile::from(path.to_str().expect("utf8 path"))
    }

    fn output_of(path: &Path) -> OutputPath {
        OutputPath::from(path.to_str().expect("utf8 path"))
    }

    fn free(text: &str) -> FreeText {
        FreeText::from(text)
    }

    fn write(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write fixture");
        path
    }

    /// Run a command that must succeed and return everything it wrote to its output.
    fn stdout_of(command: impl FnOnce(&mut dyn Write) -> Result<()>) -> String {
        let mut buf: Vec<u8> = Vec::new();
        command(&mut buf).expect("command succeeds");
        String::from_utf8(buf).expect("utf-8 output")
    }

    /// One JSON report line, parsed.
    fn json_line(text: &str) -> serde_json::Value {
        assert!(text.ends_with('\n'), "a JSON report is one line: {text:?}");
        assert_eq!(text.matches('\n').count(), 1, "one line only: {text:?}");
        serde_json::from_str(text.trim_end()).expect("valid JSON")
    }

    /// The BGZF bytes of a short payload, with its EOF block.
    fn bgzf_fixture() -> Vec<u8> {
        aprender_bio::bgzf::compress(b"ACGTACGT")
    }

    // ---- inspect -------------------------------------------------------------

    #[test]
    fn inspect_fasta_text_reports_format_records_and_bases() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fa", FASTA);
        let out = stdout_of(|o| inspect_cmd(&input_of(&path), None, false, o));
        assert_eq!(out, "format: fasta\nrecords: 2\ndetail: bases=14\n");
    }

    #[test]
    fn inspect_fasta_json_has_exactly_format_records_detail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fasta", FASTA);
        let out = stdout_of(|o| inspect_cmd(&input_of(&path), None, true, o));
        assert_eq!(
            json_line(&out),
            serde_json::json!({"format": "fasta", "records": 2, "detail": "bases=14"})
        );
    }

    #[test]
    fn inspect_fastq_counts_its_own_records() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "reads.fq", FASTQ);
        let out = stdout_of(|o| inspect_cmd(&input_of(&path), None, true, o));
        assert_eq!(
            json_line(&out),
            serde_json::json!({"format": "fastq", "records": 2, "detail": "bases=8"})
        );
    }

    #[test]
    fn inspect_missing_file_is_file_not_found() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("absent.fa");
        let mut out = Vec::new();
        let err = inspect_cmd(&input_of(&path), None, false, &mut out).expect_err("missing");
        assert!(matches!(err, CliError::FileNotFound(_)));
        assert_eq!(err.exit_code_value(), 3);
        assert!(out.is_empty(), "a failed run prints no report");
    }

    #[test]
    fn inspect_directory_is_not_a_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = inspect_cmd(
            &input_of(dir.path()),
            Some(&free("fasta")),
            false,
            &mut Vec::new(),
        )
        .expect_err("directory");
        assert!(matches!(err, CliError::NotAFile(_)));
    }

    #[test]
    fn extensionless_file_without_format_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "noext", FASTA);
        let err =
            inspect_cmd(&input_of(&src), None, false, &mut Vec::new()).expect_err("no format");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert!(err.to_string().contains("BIO_ERR_NO_FORMAT"), "{err}");
        assert!(err.to_string().contains("noext"), "{err}");
    }

    #[test]
    fn explicit_format_overrides_extension() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.txt", FASTA);
        let out = stdout_of(|o| inspect_cmd(&input_of(&src), Some(&free("fasta")), false, o));
        assert_eq!(out, "format: fasta\nrecords: 2\ndetail: bases=14\n");
        let err = inspect_cmd(&input_of(&src), None, false, &mut Vec::new())
            .expect_err("`.txt` is not a format");
        assert!(err.to_string().contains("BIO_ERR_UNKNOWN_FORMAT"), "{err}");
    }

    #[test]
    fn bgz_extension_is_bgzf_and_fna_extension_is_fasta() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bgz = write(&dir, "blocks.bgz", &bgzf_fixture());
        let out = stdout_of(|o| inspect_cmd(&input_of(&bgz), None, false, o));
        assert_eq!(
            out,
            "format: bgzf\nrecords: 1\ndetail: uncompressed_bytes=8\n"
        );
        let fna = write(&dir, "genome.fna", FASTA);
        let out = stdout_of(|o| inspect_cmd(&input_of(&fna), None, false, o));
        assert_eq!(out, "format: fasta\nrecords: 2\ndetail: bases=14\n");
    }

    #[test]
    fn extension_to_format_table() {
        let cases = [
            ("a.bgz", BioFormat::Bgzf),
            ("a.BGZ", BioFormat::Bgzf),
            ("a.bgzf", BioFormat::Bgzf),
            ("a.fna", BioFormat::Fasta),
            ("a.FNA", BioFormat::Fasta),
            ("a.fa", BioFormat::Fasta),
            ("a.fasta", BioFormat::Fasta),
            ("a.fq", BioFormat::Fastq),
            ("a.fastq", BioFormat::Fastq),
            ("a.bed", BioFormat::Bed),
            ("a.sam", BioFormat::Sam),
            ("a.vcf", BioFormat::Vcf),
            ("a.gff", BioFormat::Gff3),
            ("a.gff3", BioFormat::Gff3),
        ];
        for (name, want) in cases {
            let got = resolve_format(None, Path::new(name)).expect(name);
            assert_eq!(got, want, "{name}");
        }
        let err = resolve_format(None, Path::new("a.xyz")).expect_err("unknown extension");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert!(err.to_string().contains("BIO_ERR_UNKNOWN_FORMAT"), "{err}");
        assert!(err.to_string().contains("xyz"), "{err}");
        let explicit = resolve_format(Some(&free("BED")), Path::new("a.fa")).expect("explicit");
        assert_eq!(explicit, BioFormat::Bed, "--format beats the extension");
    }

    // ---- validate ------------------------------------------------------------

    #[test]
    fn validate_valid_fasta_text_names_file_format_and_count() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fa", FASTA);
        let out = stdout_of(|o| validate_cmd(&input_of(&path), None, false, o));
        assert_eq!(
            out,
            format!("ok: {} parses as fasta (2 records)\n", path.display())
        );
    }

    #[test]
    fn validate_valid_fasta_json_has_valid_format_records() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fa", FASTA);
        let out = stdout_of(|o| validate_cmd(&input_of(&path), None, true, o));
        assert_eq!(
            json_line(&out),
            serde_json::json!({"valid": true, "format": "fasta", "records": 2})
        );
    }

    #[test]
    fn validate_malformed_fastq_is_invalid_input_exit_4() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "bad.fq", FASTQ_BAD);
        let mut out = Vec::new();
        let err = validate_cmd(&input_of(&path), None, false, &mut out).expect_err("malformed");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
        assert!(err.to_string().contains("BIO_ERR_FASTQ"), "{err}");
        assert!(out.is_empty(), "a failed validation prints no ok line");
    }

    // ---- convert -------------------------------------------------------------

    #[test]
    fn convert_fastq_to_fasta_without_allow_lossy_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "reads.fq", FASTQ);
        let out = dir.path().join("reads.fa");
        let err = convert_cmd(
            &input_of(&src),
            None,
            &free("fasta"),
            Some(&output_of(&out)),
            false,
            false,
            false,
            &mut Vec::new(),
        )
        .expect_err("lossy");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert!(
            err.to_string().contains("BIO_ERR_LOSSY_CONVERSION"),
            "{err}"
        );
        assert!(!out.exists(), "a refused conversion must not write");
    }

    #[test]
    fn convert_fastq_to_fasta_with_allow_lossy_writes_then_refuses_then_forces() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "reads.fq", FASTQ);
        let out = dir.path().join("reads.fa");
        let to = free("fasta");
        let target = output_of(&out);

        let report_text = stdout_of(|o| {
            convert_cmd(
                &input_of(&src),
                None,
                &to,
                Some(&target),
                true,
                false,
                false,
                o,
            )
        });
        assert_eq!(
            std::fs::read_to_string(&out).expect("output"),
            FASTQ_AS_FASTA
        );
        assert_eq!(
            report_text,
            format!(
                "wrote {} ({} bytes, fasta)\n",
                out.display(),
                FASTQ_AS_FASTA.len()
            )
        );

        let err = convert_cmd(
            &input_of(&src),
            None,
            &to,
            Some(&target),
            true,
            false,
            false,
            &mut Vec::new(),
        )
        .expect_err("exists without force");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        assert_eq!(err.exit_code_value(), 5);

        std::fs::write(&out, b"stale").expect("plant stale output");
        let forced = stdout_of(|o| {
            convert_cmd(
                &input_of(&src),
                None,
                &to,
                Some(&target),
                true,
                true,
                true,
                o,
            )
        });
        assert_eq!(
            std::fs::read_to_string(&out).expect("output"),
            FASTQ_AS_FASTA
        );
        assert_eq!(
            json_line(&forced),
            serde_json::json!({
                "output": out.display().to_string(),
                "format": "fasta",
                "bytes": FASTQ_AS_FASTA.len(),
            })
        );
    }

    #[test]
    fn convert_to_stdout_writes_exactly_the_converted_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let out = stdout_of(|o| {
            convert_cmd(
                &input_of(&src),
                None,
                &free("fasta"),
                None,
                false,
                false,
                false,
                o,
            )
        });
        assert_eq!(out, FASTA_OUT, "no report line is mixed into the bytes");
        // `--json` does not wrap converted bytes either.
        let json_out = stdout_of(|o| {
            convert_cmd(
                &input_of(&src),
                None,
                &free("fasta"),
                None,
                false,
                false,
                true,
                o,
            )
        });
        assert_eq!(json_out, FASTA_OUT);
    }

    #[test]
    fn convert_from_overrides_the_extension() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "reads.txt", FASTQ);
        let to = free("fasta");
        let out = stdout_of(|o| {
            convert_cmd(
                &input_of(&src),
                Some(&free("fastq")),
                &to,
                None,
                true,
                false,
                false,
                o,
            )
        });
        assert_eq!(out, FASTQ_AS_FASTA);
        // Without `--from`, the same file has no usable format: the override did the work.
        let err = convert_cmd(
            &input_of(&src),
            None,
            &to,
            None,
            true,
            false,
            false,
            &mut Vec::new(),
        )
        .expect_err("`.txt` is not a format");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert!(err.to_string().contains("BIO_ERR_UNKNOWN_FORMAT"), "{err}");
    }

    #[test]
    fn convert_unknown_target_format_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let err = convert_cmd(
            &input_of(&src),
            None,
            &free("parquet"),
            None,
            false,
            false,
            false,
            &mut Vec::new(),
        )
        .expect_err("unknown");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert!(err.to_string().contains("BIO_ERR_UNKNOWN_FORMAT"));
        assert!(err.to_string().contains("parquet"), "{err}");
    }

    // ---- index ---------------------------------------------------------------

    #[test]
    fn index_fasta_writes_fai_beside_input() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let report_text = stdout_of(|o| index_cmd(&input_of(&src), None, None, false, false, o));
        let fai_path = dir.path().join("seqs.fa.fai");
        let fai = std::fs::read(&fai_path).expect("fai exists");
        assert_eq!(fai, cli_ops::index_fasta(FASTA).expect("reference index"));
        assert_eq!(
            String::from_utf8(fai.clone()).expect("utf-8"),
            "chr1\t10\t11\t8\t9\nchr2\t4\t29\t4\t5\n"
        );
        assert_eq!(
            report_text,
            format!("wrote index {} ({} bytes)\n", fai_path.display(), fai.len())
        );
    }

    #[test]
    fn index_bgzf_writes_gzi_beside_input_for_bgz_and_for_format_flag() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bytes = bgzf_fixture();
        let want = cli_ops::index_bgzf(&bytes).expect("reference index");

        let bgz = write(&dir, "blocks.bgz", &bytes);
        let report_text = stdout_of(|o| index_cmd(&input_of(&bgz), None, None, false, true, o));
        let gzi_path = dir.path().join("blocks.bgz.gzi");
        assert_eq!(std::fs::read(&gzi_path).expect("gzi exists"), want);
        assert!(!dir.path().join("blocks.bgz.fai").exists());
        assert_eq!(
            json_line(&report_text),
            serde_json::json!({
                "index": gzi_path.display().to_string(),
                "bytes": want.len(),
            })
        );

        let dat = write(&dir, "blocks.dat", &bytes);
        stdout_of(|o| index_cmd(&input_of(&dat), Some(&free("bgzf")), None, false, false, o));
        assert_eq!(
            std::fs::read(dir.path().join("blocks.dat.gzi")).expect("gzi for --format bgzf"),
            want
        );
    }

    #[test]
    fn index_output_flag_sets_the_index_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let custom = dir.path().join("custom.idx");
        let target = output_of(&custom);
        let report_text =
            stdout_of(|o| index_cmd(&input_of(&src), None, Some(&target), false, false, o));
        let fai = std::fs::read(&custom).expect("index at the -o path");
        assert_eq!(fai, cli_ops::index_fasta(FASTA).expect("reference index"));
        assert!(
            !dir.path().join("seqs.fa.fai").exists(),
            "the default path is not written when -o is given"
        );
        assert_eq!(
            report_text,
            format!("wrote index {} ({} bytes)\n", custom.display(), fai.len())
        );

        // The custom path is held to the same overwrite rule.
        let err = index_cmd(
            &input_of(&src),
            None,
            Some(&target),
            false,
            false,
            &mut Vec::new(),
        )
        .expect_err("exists without force");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        assert_eq!(err.exit_code_value(), 5);
        std::fs::write(&custom, b"stale").expect("plant stale index");
        stdout_of(|o| index_cmd(&input_of(&src), None, Some(&target), true, false, o));
        assert_eq!(std::fs::read(&custom).expect("rewritten"), fai);
    }

    #[test]
    fn index_refuses_overwrite_without_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        stdout_of(|o| index_cmd(&input_of(&src), None, None, false, false, o));
        let fai = dir.path().join("seqs.fa.fai");
        std::fs::write(&fai, b"keep me").expect("plant marker");
        let err = index_cmd(&input_of(&src), None, None, false, false, &mut Vec::new())
            .expect_err("second");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        assert_eq!(std::fs::read(&fai).expect("untouched"), b"keep me");
        stdout_of(|o| index_cmd(&input_of(&src), None, None, true, false, o));
        assert_eq!(
            std::fs::read(&fai).expect("forced"),
            cli_ops::index_fasta(FASTA).expect("reference index")
        );
    }

    #[test]
    fn index_other_formats_are_refused_with_bio_err_index_format() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, bytes, label) in [
            ("reads.fq", FASTQ, "fastq"),
            ("regions.bed", b"chr1\t0\t10\n".as_slice(), "bed"),
        ] {
            let src = write(&dir, name, bytes);
            let mut out = Vec::new();
            let err = index_cmd(&input_of(&src), None, None, false, false, &mut out)
                .expect_err("not indexable");
            assert!(matches!(err, CliError::Refused(_)), "{err}");
            assert_eq!(err.exit_code_value(), 12);
            let text = err.to_string();
            assert!(text.contains("BIO_ERR_INDEX_FORMAT"), "{text}");
            assert!(text.contains(&format!("not {label}")), "{text}");
            assert!(out.is_empty());
            for suffix in [".fai", ".gzi"] {
                assert!(!dir.path().join(format!("{name}{suffix}")).exists());
            }
        }
    }

    #[test]
    fn index_missing_file_is_file_not_found_before_the_format_is_resolved() {
        let dir = tempfile::tempdir().expect("tempdir");
        for name in ["absent", "absent.xyz", "absent.fa"] {
            let path = dir.path().join(name);
            let err = index_cmd(&input_of(&path), None, None, false, false, &mut Vec::new())
                .expect_err("missing");
            assert!(matches!(err, CliError::FileNotFound(_)), "{name}: {err}");
            assert_eq!(err.exit_code_value(), 3, "{name}");
        }
        let path = dir.path().join("absent.dat");
        let err = index_cmd(
            &input_of(&path),
            Some(&free("cram")),
            None,
            false,
            false,
            &mut Vec::new(),
        )
        .expect_err("missing, bad --format");
        assert_eq!(err.exit_code_value(), 3, "{err}");
    }

    #[test]
    fn index_malformed_input_is_invalid_input_exit_4_and_writes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "plain.bgz", b"not bgzf at all");
        let err = index_cmd(&input_of(&src), None, None, false, false, &mut Vec::new())
            .expect_err("not bgzf");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
        assert!(!dir.path().join("plain.bgz.gzi").exists());
    }

    // ---- featurize -----------------------------------------------------------

    #[test]
    fn featurize_k3_text_is_a_csv_of_canonical_kmer_counts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let out = stdout_of(|o| featurize_cmd(&input_of(&src), None, 3, false, o));
        // chr1 = ACGTACGTAC: ACG/CGT x4 (canonical 6), GTA/TAC x4 (canonical 44);
        // chr2 = TTTT: TTT x2 (canonical 0, the reverse complement AAA).
        assert_eq!(out, "kmer,count\n0,2\n6,4\n44,4\n");
        let want = cli_ops::featurize_kmers(FASTA, BioFormat::Fasta, 3).expect("reference");
        assert_eq!(want, vec![(0, 2), (6, 4), (44, 4)]);
    }

    #[test]
    fn featurize_k3_json_is_an_array_of_kmer_count_objects() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let out = stdout_of(|o| featurize_cmd(&input_of(&src), None, 3, true, o));
        assert_eq!(
            json_line(&out),
            serde_json::json!([
                {"kmer": 0, "count": 2},
                {"kmer": 6, "count": 4},
                {"kmer": 44, "count": 4},
            ])
        );
    }

    #[test]
    fn featurize_fastq_counts_its_sequences() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "reads.fq", FASTQ);
        let out = stdout_of(|o| featurize_cmd(&input_of(&src), None, 4, false, o));
        // ACGT is its own reverse complement (canonical 27); GGCC likewise (canonical 165).
        assert_eq!(out, "kmer,count\n27,1\n165,1\n");
    }

    #[test]
    fn featurize_k_zero_is_invalid_input_exit_4() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let mut out = Vec::new();
        let err = featurize_cmd(&input_of(&src), None, 0, false, &mut out).expect_err("k=0");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
        assert!(err.to_string().contains("BIO_ERR_K_RANGE"), "{err}");
        assert!(out.is_empty(), "no CSV header before a refusal");
    }

    #[test]
    fn featurize_bed_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "regions.bed", b"chr1\t0\t10\n");
        let err = featurize_cmd(&input_of(&src), None, 3, false, &mut Vec::new()).expect_err("bed");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert!(
            err.to_string().contains("BIO_ERR_FEATURIZE_FORMAT"),
            "{err}"
        );
    }

    // ---- dispatch and output errors -----------------------------------------

    #[test]
    fn run_to_routes_each_subcommand_to_its_handler() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fa = write(&dir, "seqs.fa", FASTA);
        let file = || input_of(&fa);

        let inspect = BioCommands::Inspect {
            file: file(),
            format: None,
        };
        assert_eq!(
            stdout_of(|o| run_to(&inspect, false, o)),
            "format: fasta\nrecords: 2\ndetail: bases=14\n"
        );
        let validate = BioCommands::Validate {
            file: file(),
            format: None,
        };
        assert_eq!(
            json_line(&stdout_of(|o| run_to(&validate, true, o))),
            serde_json::json!({"valid": true, "format": "fasta", "records": 2})
        );
        let convert = BioCommands::Convert {
            file: file(),
            from: None,
            to: free("fasta"),
            output: None,
            allow_lossy: false,
            force: false,
        };
        assert_eq!(stdout_of(|o| run_to(&convert, false, o)), FASTA_OUT);
        let featurize = BioCommands::Featurize {
            file: file(),
            format: None,
            k: 3,
        };
        assert_eq!(
            stdout_of(|o| run_to(&featurize, false, o)),
            "kmer,count\n0,2\n6,4\n44,4\n"
        );
        let index = BioCommands::Index {
            file: file(),
            format: None,
            output: None,
            force: false,
        };
        let out = stdout_of(|o| run_to(&index, false, o));
        assert!(out.starts_with("wrote index "), "{out}");
        assert!(dir.path().join("seqs.fa.fai").exists());
    }

    /// A stream that refuses every write, like a closed pipe.
    struct ClosedPipe;

    impl Write for ClosedPipe {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "pipe closed",
            ))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_closed_output_stream_is_an_error_not_a_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let err = inspect_cmd(&input_of(&src), None, false, &mut ClosedPipe)
            .expect_err("write to a closed pipe");
        assert!(err.to_string().contains("pipe closed"), "{err}");
        let err = featurize_cmd(&input_of(&src), None, 3, false, &mut ClosedPipe)
            .expect_err("write to a closed pipe");
        assert!(err.to_string().contains("pipe closed"), "{err}");
    }

    #[test]
    fn refused_maps_to_exit_12_and_displays_its_message() {
        let err = CliError::Refused("BIO_ERR_X: nope".to_string());
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(err.to_string(), "BIO_ERR_X: nope");
    }
}
