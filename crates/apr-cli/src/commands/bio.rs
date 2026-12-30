//! `apr bio` (BIO-CLI-001): routing onto `aprender_bio::cli_ops`: inspect, validate,
//! convert, index, featurize.
//!
//! Parsing, conversion, indexing, k-mer counting and the format-name table live in
//! `cli_ops`. This module adds what a file-based command needs on top: reading the
//! input, choosing a format from the file extension when `--format` is absent (`bgz`
//! is bgzf, `fna` is fasta, any other extension is read as a format name), choosing
//! the index suffix (`.fai` for FASTA, `.gzi` for BGZF), writing output files, and
//! printing the report. A `cli_ops` exit code maps onto [`CliError`]: 4 is
//! `InvalidInput`, 12 is `Refused`.

use std::io::Write;
use std::path::{Path, PathBuf};

use aprender_bio::cli_ops::{self, BioFormat, CliOpError};

use crate::error::{refuse_overwrite, CliError, Result};
use crate::{BioCommands, FreeText, InputFile, OutputPath};

/// What a successful command prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Report {
    /// The text report.
    Text,
    /// One JSON object (`--json`, which `--quiet` does not suppress).
    Json,
    /// Nothing (`--quiet` without `--json`); the exit code is the answer.
    Silent,
}

/// Run one `apr bio` subcommand, printing its report on stdout.
pub(crate) fn run(command: &BioCommands, json: bool, quiet: bool) -> Result<()> {
    let stdout = std::io::stdout();
    run_buffered(command, report_for(json, quiet), stdout.lock())
}

/// [`run_to`] through a buffer: stdout alone issues one write per line, and
/// `featurize` prints one line per k-mer.
fn run_buffered(command: &BioCommands, report: Report, out: impl Write) -> Result<()> {
    let mut out = std::io::BufWriter::with_capacity(1 << 16, out);
    let result = run_to(command, report, &mut out);
    // After a failure too, so that whatever was printed before it is not lost.
    let flushed = out.flush();
    result?;
    Ok(flushed?)
}

/// `--json` prints the JSON object even under `--quiet`; `--quiet` alone prints nothing.
fn report_for(json: bool, quiet: bool) -> Report {
    match (json, quiet) {
        (true, _) => Report::Json,
        (false, true) => Report::Silent,
        (false, false) => Report::Text,
    }
}

/// [`run`] with the output stream named, so a test can read what a user would see.
fn run_to(command: &BioCommands, report: Report, out: &mut dyn Write) -> Result<()> {
    match command {
        BioCommands::Inspect { file, format } => inspect_cmd(file, format.as_ref(), report, out),
        BioCommands::Validate { file, format } => validate_cmd(file, format.as_ref(), report, out),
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
            report,
            out,
        ),
        BioCommands::Index {
            file,
            format,
            output,
            force,
        } => index_cmd(file, format.as_ref(), output.as_ref(), *force, report, out),
        BioCommands::Featurize { file, format, k } => {
            featurize_cmd(file, format.as_ref(), *k, report, out)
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

/// Cap in-memory bio file reads so multi-GB FASTA/FASTQ/BGZF files fail fast
/// instead of attempting an unbounded `Vec<u8>` allocation (`aprender_bio::cli_ops`
/// parses from `&[u8]`).
const MAX_BIO_INPUT_BYTES: u64 = 256 * 1024 * 1024;

/// Read the input file, with the same missing/not-a-file errors every command gives,
/// bounded by [`MAX_BIO_INPUT_BYTES`].
fn read_input(file: &InputFile) -> Result<Vec<u8>> {
    read_input_bounded(file.as_path(), MAX_BIO_INPUT_BYTES)
}

fn read_input_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    if !path.exists() {
        return Err(CliError::FileNotFound(path.to_path_buf()));
    }
    if !path.is_file() {
        return Err(CliError::NotAFile(path.to_path_buf()));
    }
    let len = std::fs::metadata(path)?.len();
    if len > max_bytes {
        return Err(CliError::Refused(format!(
            "BIO_ERR_INPUT_TOO_LARGE: {} is {len} bytes, exceeding the {max_bytes}-byte limit",
            path.display()
        )));
    }
    let file = std::fs::File::open(path)?;
    let cap = usize::try_from(len).unwrap_or(0);
    let mut buf = Vec::with_capacity(cap);
    file.take(max_bytes + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(CliError::Refused(format!(
            "BIO_ERR_INPUT_TOO_LARGE: {} exceeds the {max_bytes}-byte limit",
            path.display()
        )));
    }
    Ok(buf)
}

/// Resolve the format of `path`: an explicit `--format` wins; otherwise the extension.
fn resolve_format(explicit: Option<&FreeText>, path: &Path) -> Result<BioFormat> {
    let name = match explicit {
        Some(name) => name.as_str().to_owned(),
        None => match path.extension().and_then(|e| e.to_str()) {
            Some(ext) => match ext.to_ascii_lowercase().as_str() {
                "bgz" => "bgzf".to_owned(),
                "fna" => "fasta".to_owned(),
                other => other.to_owned(),
            },
            None => {
                return Err(CliError::Refused(format!(
                    "BIO_ERR_NO_FORMAT: cannot tell the format of {}; pass --format",
                    path.display()
                )))
            }
        },
    };
    BioFormat::from_name(&name).map_err(map_op)
}

/// The lowercase label of a format as `inspect` prints it.
fn label(format: BioFormat) -> &'static str {
    match format {
        BioFormat::Fasta => "fasta",
        BioFormat::Fastq => "fastq",
        BioFormat::Bed => "bed",
        BioFormat::Sam => "sam",
        BioFormat::Vcf => "vcf",
        BioFormat::Gff3 => "gff3",
        BioFormat::Bgzf => "bgzf",
    }
}

fn inspect_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    report: Report,
    out: &mut dyn Write,
) -> Result<()> {
    let input = read_input(file)?;
    let format = resolve_format(format, file.as_path())?;
    let summary = cli_ops::inspect(format, &input).map_err(map_op)?;
    match report {
        Report::Json => {
            let value = serde_json::json!({
                "format": label(summary.format),
                "records": summary.record_count,
                "detail": summary.detail,
            });
            writeln!(out, "{value}")?;
        }
        Report::Text => writeln!(
            out,
            "format: {}\nrecords: {}\ndetail: {}",
            label(summary.format),
            summary.record_count,
            summary.detail
        )?,
        Report::Silent => {}
    }
    Ok(())
}

/// `apr bio validate`: `cli_ops::validate` does the strict check; see `BioCommands::Validate`.
fn validate_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    report: Report,
    out: &mut dyn Write,
) -> Result<()> {
    let input = read_input(file)?;
    let format = resolve_format(format, file.as_path())?;
    let summary = cli_ops::validate(format, &input).map_err(map_op)?;
    match report {
        Report::Json => {
            let value = serde_json::json!({
                "valid": true,
                "format": label(summary.format),
                "records": summary.record_count,
            });
            writeln!(out, "{value}")?;
        }
        Report::Text => writeln!(
            out,
            "ok: {} parses as {} ({} records)",
            file.as_path().display(),
            label(summary.format),
            summary.record_count
        )?,
        Report::Silent => {}
    }
    Ok(())
}

/// Write `value` under `--json`, `text` as one line otherwise, nothing under `--quiet`.
fn write_report(
    out: &mut dyn Write,
    report: Report,
    value: &serde_json::Value,
    text: &str,
) -> Result<()> {
    match report {
        Report::Json => writeln!(out, "{value}")?,
        Report::Text => writeln!(out, "{text}")?,
        Report::Silent => {}
    }
    Ok(())
}

/// Refuse an output path that names the input file: `--force` overwrites an old
/// output, never the file being read.
fn refuse_input_as_output(input: &Path, output: &Path) -> Result<()> {
    if same_file(input, output) {
        return Err(CliError::Refused(format!(
            "BIO_ERR_OUTPUT_IS_INPUT: the output {} is the input file; --force does not allow that",
            output.display()
        )));
    }
    Ok(())
}

/// Whether two paths name one file: the same canonical path, or (unix) the same device
/// and inode, which catches a hard link. Paths that do not both exist are never the same.
fn same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(x), Ok(y)) if x == y) || same_inode(a, b)
}

#[cfg(unix)]
fn same_inode(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    matches!((a.metadata(), b.metadata()), (Ok(x), Ok(y)) if x.dev() == y.dev() && x.ino() == y.ino())
}

#[cfg(not(unix))]
fn same_inode(_: &Path, _: &Path) -> bool {
    false
}

/// `apr bio convert`; see `BioCommands::Convert`. Without `-o` the converted bytes are
/// the output under every report mode.
#[allow(clippy::too_many_arguments)]
fn convert_cmd(
    file: &InputFile,
    from: Option<&FreeText>,
    to: &FreeText,
    output: Option<&OutputPath>,
    allow_lossy: bool,
    force: bool,
    report: Report,
    out: &mut dyn Write,
) -> Result<()> {
    // Refuse before doing any work, so a refused run leaves every file alone.
    let target = output.map(|o| o.as_path().to_path_buf());
    if let Some(path) = &target {
        refuse_input_as_output(file.as_path(), path)?;
        refuse_overwrite(path, force)?;
    }
    let input = read_input(file)?;
    let from = resolve_format(from, file.as_path())?;
    let to = BioFormat::from_name(to.as_str()).map_err(map_op)?;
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
    write_report(out, report, &value, &text)
}

/// `<input>.fai` or `<input>.gzi`: the input path with the index suffix appended.
fn default_index_path(input: &Path, suffix: &str) -> PathBuf {
    let mut name = input.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// `apr bio index`; see `BioCommands::Index`.
fn index_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    output: Option<&OutputPath>,
    force: bool,
    report: Report,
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
    refuse_input_as_output(input_path, &path)?;
    refuse_overwrite(&path, force)?;
    std::fs::write(&path, &bytes)?;
    let value = serde_json::json!({
        "index": path.display().to_string(),
        "bytes": bytes.len(),
    });
    let text = format!("wrote index {} ({} bytes)", path.display(), bytes.len());
    write_report(out, report, &value, &text)
}

/// `apr bio featurize`; see `BioCommands::Featurize`. The counts are the output, so
/// `--quiet` prints the CSV as the text mode does.
fn featurize_cmd(
    file: &InputFile,
    format: Option<&FreeText>,
    k: usize,
    report: Report,
    out: &mut dyn Write,
) -> Result<()> {
    let input = read_input(file)?;
    let format = resolve_format(format, file.as_path())?;
    let counts = cli_ops::featurize_kmers(&input, format, k).map_err(map_op)?;
    if report == Report::Json {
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
    use clap::Parser;
    use std::path::PathBuf;

    const FASTA: &[u8] = b">chr1 desc\nACGTACGT\nAC\n>chr2\nTTTT\n";
    const FASTQ: &[u8] = b"@r1\nACGT\n+\nIIII\n@r2\nGGCC\n+\nJJJJ\n";
    /// Quality string one byte short of the sequence: the FASTQ parser must refuse it.
    const FASTQ_BAD: &[u8] = b"@r1\nACGT\n+\nII\n";
    const BED: &[u8] = b"chr1\t0\t10\nchr1\t20\t30\nchr2\t5\t8\n";
    const SAM: &[u8] =
        b"@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:100\nr1\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\n";
    const VCF: &[u8] = b"##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t5\t.\tA\tG\t50\tPASS\t.\n";
    const GFF3: &[u8] = b"##gff-version 3\nchr1\tsrc\tgene\t1\t100\t.\t+\t.\tID=g1\nchr1\tsrc\texon\t1\t50\t.\t+\t.\tID=e1\n";

    fn input_of(path: &Path) -> InputFile {
        InputFile::from(path.to_str().expect("utf8 path"))
    }

    fn free(text: &str) -> FreeText {
        FreeText::from(text)
    }

    fn write(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write fixture");
        path
    }

    /// Run `inspect` on `bytes` saved as `name`, and return what it printed.
    fn inspect_text(name: &str, bytes: &[u8], format: Option<&str>, report: Report) -> String {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, name, bytes);
        let format = format.map(free);
        let mut buf: Vec<u8> = Vec::new();
        inspect_cmd(&input_of(&path), format.as_ref(), report, &mut buf).expect("inspect succeeds");
        String::from_utf8(buf).expect("utf-8 output")
    }

    /// One JSON report: a single newline-terminated line, parsed (key order is not part of the contract).
    fn json_line(text: &str) -> serde_json::Value {
        assert_eq!(text.matches('\n').count(), 1, "one line only: {text:?}");
        assert!(text.ends_with('\n'), "newline-terminated: {text:?}");
        serde_json::from_str(text.trim_end()).expect("valid JSON")
    }

    #[test]
    fn inspect_fasta_text_is_three_exact_lines() {
        assert_eq!(
            inspect_text("seqs.fa", FASTA, None, Report::Text),
            "format: fasta\nrecords: 2\ndetail: bases=14\n"
        );
    }

    #[test]
    fn inspect_fasta_json_is_one_exact_object() {
        assert_eq!(
            json_line(&inspect_text("seqs.fasta", FASTA, None, Report::Json)),
            serde_json::json!({"format": "fasta", "records": 2, "detail": "bases=14"})
        );
    }

    #[test]
    fn inspect_bgzf_text_and_json_are_exact() {
        let bytes = aprender_bio::bgzf::compress(b"ACGTACGT");
        assert_eq!(
            inspect_text("blocks.bgz", &bytes, None, Report::Text),
            "format: bgzf\nrecords: 1\ndetail: uncompressed_bytes=8\n"
        );
        assert_eq!(
            json_line(&inspect_text("blocks.bgz", &bytes, None, Report::Json)),
            serde_json::json!({"format": "bgzf", "records": 1, "detail": "uncompressed_bytes=8"})
        );
    }

    #[test]
    fn inspect_prints_each_format_with_its_own_detail() {
        let cases: [(&str, &[u8], &str); 5] = [
            (
                "a.fq",
                FASTQ,
                "format: fastq\nrecords: 2\ndetail: bases=8\n",
            ),
            ("a.bed", BED, "format: bed\nrecords: 3\ndetail: intervals\n"),
            (
                "a.sam",
                SAM,
                "format: sam\nrecords: 1\ndetail: header_lines=2\n",
            ),
            ("a.vcf", VCF, "format: vcf\nrecords: 1\ndetail: samples=0\n"),
            (
                "a.gff3",
                GFF3,
                "format: gff3\nrecords: 2\ndetail: version=3\n",
            ),
        ];
        for (name, bytes, want) in cases {
            assert_eq!(
                inspect_text(name, bytes, None, Report::Text),
                want,
                "{name}"
            );
        }
    }

    #[test]
    fn silent_report_prints_nothing_but_still_checks_the_file() {
        assert_eq!(inspect_text("seqs.fa", FASTA, None, Report::Silent), "");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "bad.fq", FASTQ_BAD);
        let err = inspect_cmd(&input_of(&path), None, Report::Silent, &mut Vec::new())
            .expect_err("malformed");
        assert_eq!(err.exit_code_value(), 4);
    }

    #[test]
    fn json_wins_over_quiet_and_quiet_silences_text() {
        assert_eq!(report_for(false, false), Report::Text);
        assert_eq!(report_for(true, false), Report::Json);
        assert_eq!(report_for(false, true), Report::Silent);
        assert_eq!(report_for(true, true), Report::Json);
    }

    #[test]
    fn format_flag_overrides_the_extension() {
        let want = "format: fasta\nrecords: 2\ndetail: bases=14\n";
        assert_eq!(
            inspect_text("seqs.txt", FASTA, Some("fasta"), Report::Text),
            want
        );
        // The flag beats a different, valid extension: `.fq` text read as FASTA.
        assert_eq!(
            inspect_text("seqs.fq", FASTA, Some("FA"), Report::Text),
            want
        );
    }

    #[test]
    fn missing_file_is_file_not_found_exit_3_and_prints_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("absent.fa");
        let mut out = Vec::new();
        let err = inspect_cmd(&input_of(&path), None, Report::Text, &mut out).expect_err("missing");
        assert!(matches!(err, CliError::FileNotFound(_)), "{err}");
        assert_eq!(err.exit_code_value(), 3);
        assert!(out.is_empty(), "a failed run prints no report");
    }

    #[test]
    fn directory_is_not_a_file_exit_3() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = inspect_cmd(
            &input_of(dir.path()),
            Some(&free("fasta")),
            Report::Text,
            &mut Vec::new(),
        )
        .expect_err("directory");
        assert!(matches!(err, CliError::NotAFile(_)), "{err}");
        assert_eq!(err.exit_code_value(), 3);
    }

    #[test]
    fn unknown_extension_error_names_the_extension_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.xyz", FASTA);
        let err =
            inspect_cmd(&input_of(&path), None, Report::Text, &mut Vec::new()).expect_err("xyz");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(
            err.to_string(),
            "BIO_ERR_UNKNOWN_FORMAT: unknown format `xyz`"
        );
    }

    #[test]
    fn unknown_format_flag_names_the_flag_value_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fa", FASTA);
        let err = inspect_cmd(
            &input_of(&path),
            Some(&free("cram")),
            Report::Text,
            &mut Vec::new(),
        )
        .expect_err("cram");
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(
            err.to_string(),
            "BIO_ERR_UNKNOWN_FORMAT: unknown format `cram`"
        );
    }

    #[test]
    fn extensionless_file_without_format_is_refused_naming_the_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "noext", FASTA);
        let err =
            inspect_cmd(&input_of(&path), None, Report::Text, &mut Vec::new()).expect_err("none");
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(
            err.to_string(),
            format!(
                "BIO_ERR_NO_FORMAT: cannot tell the format of {}; pass --format",
                path.display()
            )
        );
    }

    #[test]
    fn malformed_input_is_invalid_input_exit_4_and_prints_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "bad.fq", FASTQ_BAD);
        let mut out = Vec::new();
        let err =
            inspect_cmd(&input_of(&path), None, Report::Text, &mut out).expect_err("malformed");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
        assert!(err.to_string().contains("BIO_ERR_FASTQ"), "{err}");
        assert!(out.is_empty());
    }

    /// Every extension `inspect` can resolve, with the format it must pick.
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
            ("dir.v2/a.Fa", BioFormat::Fasta),
        ];
        for (name, want) in cases {
            assert_eq!(resolve_format(None, Path::new(name)).expect(name), want);
        }
        // Only the last extension counts: a compressed FASTA is not FASTA.
        assert!(resolve_format(None, Path::new("a.fa.gz")).is_err());
        assert_eq!(
            resolve_format(Some(&free("BED")), Path::new("a.fa")).expect("flag"),
            BioFormat::Bed
        );
    }

    #[test]
    fn labels_are_the_format_names_inspect_prints() {
        let all = [
            (BioFormat::Fasta, "fasta"),
            (BioFormat::Fastq, "fastq"),
            (BioFormat::Bed, "bed"),
            (BioFormat::Sam, "sam"),
            (BioFormat::Vcf, "vcf"),
            (BioFormat::Gff3, "gff3"),
            (BioFormat::Bgzf, "bgzf"),
        ];
        for (format, want) in all {
            assert_eq!(label(format), want);
        }
    }

    #[test]
    fn cli_ops_exit_codes_map_to_cli_errors() {
        let op = |exit_code| CliOpError {
            exit_code,
            code: "BIO_ERR_X",
            message: "m".to_owned(),
        };
        assert!(matches!(map_op(op(4)), CliError::InvalidInput(_)));
        assert!(matches!(map_op(op(12)), CliError::Refused(_)));
        let other = map_op(op(99));
        assert!(matches!(other, CliError::ValidationFailed(_)), "{other}");
        assert_eq!(other.to_string(), "Validation failed: BIO_ERR_X: m");
    }

    /// Run `validate` on `bytes` saved as `name`; return the path and what it printed.
    fn validate_text(name: &str, bytes: &[u8], report: Report) -> (PathBuf, String) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, name, bytes);
        let mut buf: Vec<u8> = Vec::new();
        validate_cmd(&input_of(&path), None, report, &mut buf).expect("validate succeeds");
        (path, String::from_utf8(buf).expect("utf-8 output"))
    }

    /// One valid file per format: (file name, bytes, format label, record count).
    fn valid_files() -> Vec<(&'static str, Vec<u8>, &'static str, u64)> {
        vec![
            ("a.fa", FASTA.to_vec(), "fasta", 2),
            ("a.fq", FASTQ.to_vec(), "fastq", 2),
            ("a.bed", BED.to_vec(), "bed", 3),
            ("a.sam", SAM.to_vec(), "sam", 1),
            ("a.vcf", VCF.to_vec(), "vcf", 1),
            ("a.gff3", GFF3.to_vec(), "gff3", 2),
            (
                "a.bgz",
                aprender_bio::bgzf::compress(b"ACGTACGT"),
                "bgzf",
                1,
            ),
        ]
    }

    #[test]
    fn validate_text_is_one_ok_line_for_each_format() {
        for (name, bytes, format, records) in valid_files() {
            let (path, text) = validate_text(name, &bytes, Report::Text);
            assert_eq!(
                text,
                format!(
                    "ok: {} parses as {format} ({records} records)\n",
                    path.display()
                ),
                "{name}"
            );
        }
    }

    #[test]
    fn validate_json_is_one_exact_object_for_each_format() {
        for (name, bytes, format, records) in valid_files() {
            let (_, text) = validate_text(name, &bytes, Report::Json);
            assert_eq!(
                json_line(&text),
                serde_json::json!({"valid": true, "format": format, "records": records}),
                "{name}"
            );
        }
    }

    #[test]
    fn validate_silent_prints_nothing_but_still_checks_the_file() {
        assert_eq!(validate_text("a.fa", FASTA, Report::Silent).1, "");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "bad.fq", FASTQ_BAD);
        let err = validate_cmd(&input_of(&path), None, Report::Silent, &mut Vec::new())
            .expect_err("malformed");
        assert_eq!(err.exit_code_value(), 4);
    }

    #[test]
    fn validate_format_flag_overrides_the_extension() {
        let dir = tempfile::tempdir().expect("tempdir");
        // `.fq` is a valid extension, so only the flag can make this FASTA.
        for name in ["seqs.txt", "seqs.fq"] {
            let path = write(&dir, name, FASTA);
            let mut buf = Vec::new();
            validate_cmd(&input_of(&path), Some(&free("FA")), Report::Json, &mut buf)
                .expect("--format FA validates it as FASTA");
            assert_eq!(
                json_line(&String::from_utf8(buf).expect("utf-8")),
                serde_json::json!({"valid": true, "format": "fasta", "records": 2}),
                "{name}"
            );
        }
    }

    /// What makes `validate` more than `inspect`: files that parse, and that `inspect`
    /// reports on, but that the strict check refuses. In BED, a `track` line with tabs
    /// is data to the parser and a reserved name to the writer; in BGZF, an empty block
    /// before the first data block cannot be indexed by a `.gzi`.
    #[test]
    fn validate_refuses_files_that_inspect_accepts() {
        let mut leading_empty = aprender_bio::bgzf::EOF_BLOCK.to_vec();
        leading_empty.extend(aprender_bio::bgzf::compress(b"ACGT"));
        let cases: [(&str, &[u8], &str); 2] = [
            (
                "a.bed",
                b"track\t1\t2\n",
                "BIO_ERR_BED: BIO_ERR_BED_RESERVED_CHROM: ",
            ),
            ("a.bgz", &leading_empty, "BIO_ERR_GZI_LEADING_EMPTY_BLOCK: "),
        ];
        for (name, bytes, code) in cases {
            inspect_text(name, bytes, None, Report::Text);
            let dir = tempfile::tempdir().expect("tempdir");
            let path = write(&dir, name, bytes);
            let mut out = Vec::new();
            let err = validate_cmd(&input_of(&path), None, Report::Text, &mut out).expect_err(name);
            assert_eq!(err.exit_code_value(), 4, "{name}: {err}");
            assert!(err.to_string().contains(code), "{name}: {err}");
            assert!(out.is_empty(), "{name}: a failed run prints no report");
        }
    }

    /// Malformed files, at least one per format, with the code each must be refused with.
    #[test]
    fn validate_refuses_a_malformed_file_with_its_bio_err_code_exit_4() {
        let mut eofless = aprender_bio::bgzf::compress(b"ACGTACGT");
        eofless.truncate(eofless.len() - aprender_bio::bgzf::EOF_BLOCK.len());
        let cases: [(&str, &[u8], &str); 8] = [
            ("bad.fa", b"ACGT\n", "BIO_ERR_FASTA"),
            ("bad.fq", FASTQ_BAD, "BIO_ERR_FASTQ"),
            ("bad.bed", b"chr1\tx\t10\n", "BIO_ERR_BED"),
            ("bad.sam", b"r1\n", "BIO_ERR_SAM"),
            ("bad.vcf", b"chr1\t5\n", "BIO_ERR_VCF"),
            ("bad.gff3", b"chr1\tonly\n", "BIO_ERR_GFF3"),
            ("bad.bgz", b"not a bgzf file", "BIO_ERR_BGZF"),
            (
                "cut.bgz",
                &eofless,
                "BIO_ERR_BGZF: BIO_ERR_BGZF_EOF_MISSING",
            ),
        ];
        for (name, bytes, code) in cases {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = write(&dir, name, bytes);
            let mut out = Vec::new();
            let err = validate_cmd(&input_of(&path), None, Report::Text, &mut out).expect_err(name);
            assert!(matches!(err, CliError::InvalidInput(_)), "{name}: {err}");
            assert_eq!(err.exit_code_value(), 4, "{name}");
            // The trailing colon makes it the whole code, not a prefix of a longer one.
            assert!(
                err.to_string().contains(&format!("{code}: ")),
                "{name}: {err}"
            );
            assert!(out.is_empty(), "{name}: a failed run prints no report");
        }
    }

    #[test]
    fn validate_missing_file_and_directory_are_exit_3_naming_the_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("absent.fa");
        let err = validate_cmd(&input_of(&path), None, Report::Text, &mut Vec::new())
            .expect_err("missing");
        assert!(matches!(err, CliError::FileNotFound(_)), "{err}");
        assert_eq!(err.exit_code_value(), 3);
        assert!(err.to_string().contains("absent.fa"), "{err}");
        let err = validate_cmd(
            &input_of(dir.path()),
            Some(&free("fasta")),
            Report::Text,
            &mut Vec::new(),
        )
        .expect_err("directory");
        assert!(matches!(err, CliError::NotAFile(_)), "{err}");
        assert_eq!(err.exit_code_value(), 3);
    }

    #[test]
    fn validate_unknown_or_missing_format_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let xyz = write(&dir, "seqs.xyz", FASTA);
        let err =
            validate_cmd(&input_of(&xyz), None, Report::Text, &mut Vec::new()).expect_err("xyz");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(
            err.to_string(),
            "BIO_ERR_UNKNOWN_FORMAT: unknown format `xyz`"
        );
        let bare = write(&dir, "noext", FASTA);
        let err = validate_cmd(&input_of(&bare), None, Report::Text, &mut Vec::new())
            .expect_err("no extension");
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(
            err.to_string(),
            format!(
                "BIO_ERR_NO_FORMAT: cannot tell the format of {}; pass --format",
                bare.display()
            )
        );
    }

    /// A stream whose reader has gone: every write fails like a closed pipe.
    struct ClosedPipe;

    impl Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
    }

    #[test]
    fn closed_output_stream_is_an_io_error_not_a_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, "seqs.fa", FASTA);
        for report in [Report::Text, Report::Json] {
            let err = inspect_cmd(&input_of(&path), None, report, &mut ClosedPipe)
                .expect_err("write must fail");
            assert!(matches!(err, CliError::Io(_)), "{err}");
            assert_eq!(err.exit_code_value(), 7);
            let err = validate_cmd(&input_of(&path), None, report, &mut ClosedPipe)
                .expect_err("validate write must fail");
            assert_eq!(err.exit_code_value(), 7, "{err}");
        }
    }

    /// The real path: clap parses the argv, `execute_command` dispatches to `run`,
    /// which prints on the process stdout. A missing file reaches `inspect_cmd`
    /// through all of it and comes back as the same error. Runs on a 64 MiB stack
    /// like `cli_main`: the full `Cli` dispatch overflows a 2 MiB test thread.
    #[test]
    fn execute_command_routes_apr_bio_inspect_to_inspect() {
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let dir = tempfile::tempdir().expect("tempdir");
                let present = write(&dir, "seqs.fa", FASTA);
                let missing = dir.path().join("absent.fa");
                let argv = |path: &Path| {
                    let path = path.to_str().expect("utf8 path").to_owned();
                    crate::Cli::try_parse_from(["apr", "bio", "inspect", &path])
                        .expect("argv parses")
                };
                crate::execute_command(&argv(&present)).expect("a valid FASTA inspects");
                let err = crate::execute_command(&argv(&missing)).expect_err("missing file");
                assert!(matches!(err, CliError::FileNotFound(_)), "{err}");
            })
            .expect("spawn")
            .join()
            .expect("dispatch test thread");
    }

    /// The same path for `validate`. The BED file is one `inspect` accepts, so the
    /// refusal proves the argv reached `validate_cmd`.
    #[test]
    fn execute_command_routes_apr_bio_validate_to_validate() {
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let dir = tempfile::tempdir().expect("tempdir");
                let good = write(&dir, "seqs.fa", FASTA);
                let reserved = write(&dir, "a.bed", b"track\t1\t2\n");
                let argv = |path: &Path| {
                    let path = path.to_str().expect("utf8 path").to_owned();
                    crate::Cli::try_parse_from(["apr", "bio", "validate", &path])
                        .expect("argv parses")
                };
                crate::execute_command(&argv(&good)).expect("a valid FASTA validates");
                let err = crate::execute_command(&argv(&reserved)).expect_err("reserved chrom");
                assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
            })
            .expect("spawn")
            .join()
            .expect("dispatch test thread");
    }

    // ---- convert, index, featurize ---------------------------------------------

    /// What `FASTA` converts to (and back): the header line keeps its description.
    const FASTA_OUT: &str = ">chr1 desc\nACGTACGTAC\n>chr2\nTTTT\n";
    /// What `FASTQ` becomes under `--allow-lossy`: names and bases, no qualities.
    const FASTQ_AS_FASTA: &str = ">r1\nACGT\n>r2\nGGCC\n";

    fn output_of(path: &Path) -> OutputPath {
        OutputPath::from(path.to_str().expect("utf8 path"))
    }

    /// Run a command that must succeed and return everything it wrote to its output.
    fn stdout_of(command: impl FnOnce(&mut dyn Write) -> Result<()>) -> String {
        let mut buf: Vec<u8> = Vec::new();
        command(&mut buf).expect("command succeeds");
        String::from_utf8(buf).expect("utf-8 output")
    }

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
            Report::Text,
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
        let run = |force, report, sink: &mut dyn Write| {
            convert_cmd(
                &input_of(&src),
                None,
                &to,
                Some(&target),
                true,
                force,
                report,
                sink,
            )
        };

        let report_text = stdout_of(|o| run(false, Report::Text, o));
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

        let err = run(false, Report::Text, &mut Vec::new()).expect_err("exists without force");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        assert_eq!(err.exit_code_value(), 5);

        std::fs::write(&out, b"stale").expect("plant stale output");
        let forced = stdout_of(|o| run(true, Report::Json, o));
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

        std::fs::write(&out, b"stale").expect("plant stale output");
        assert_eq!(stdout_of(|o| run(true, Report::Silent, o)), "");
        assert_eq!(
            std::fs::read_to_string(&out).expect("output"),
            FASTQ_AS_FASTA,
            "--quiet silences the report, not the write"
        );
    }

    #[test]
    fn convert_to_stdout_writes_exactly_the_converted_bytes_in_every_mode() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        for report in [Report::Text, Report::Json, Report::Silent] {
            let out = stdout_of(|o| {
                convert_cmd(
                    &input_of(&src),
                    None,
                    &free("fasta"),
                    None,
                    false,
                    false,
                    report,
                    o,
                )
            });
            assert_eq!(out, FASTA_OUT, "{report:?}: the bytes are the output");
        }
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
                Report::Text,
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
            Report::Text,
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
            Report::Text,
            &mut Vec::new(),
        )
        .expect_err("unknown");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert_eq!(
            err.to_string(),
            "BIO_ERR_UNKNOWN_FORMAT: unknown format `parquet`"
        );
    }

    /// Haiku review of f6a513b4f9: `convert -o <input> --force` destroyed the input.
    /// The output may name the input by another spelling; both must be refused.
    #[test]
    fn convert_output_that_is_the_input_is_refused_even_with_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let other_spelling = dir.path().join(".").join("seqs.fa");
        for target in [src.clone(), other_spelling] {
            for force in [false, true] {
                let mut out = Vec::new();
                let err = convert_cmd(
                    &input_of(&src),
                    None,
                    &free("fasta"),
                    Some(&output_of(&target)),
                    false,
                    force,
                    Report::Text,
                    &mut out,
                )
                .expect_err("output is the input");
                assert!(matches!(err, CliError::Refused(_)), "{err}");
                assert_eq!(err.exit_code_value(), 12);
                assert!(
                    err.to_string().starts_with("BIO_ERR_OUTPUT_IS_INPUT: "),
                    "{err}"
                );
                assert!(out.is_empty());
                assert_eq!(std::fs::read(&src).expect("input kept"), FASTA);
            }
        }
    }

    /// A hard link is a second path to the same inode: canonical paths differ, so only
    /// the inode comparison can refuse it. Without that check `--force` truncates the input.
    #[test]
    fn convert_output_that_hard_links_the_input_is_refused_even_with_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let alias = dir.path().join("alias.fa");
        std::fs::hard_link(&src, &alias).expect("hard link");
        let err = convert_cmd(
            &input_of(&src),
            None,
            &free("fasta"),
            Some(&output_of(&alias)),
            false,
            true,
            Report::Text,
            &mut Vec::new(),
        )
        .expect_err("hard link to the input");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert!(
            err.to_string().starts_with("BIO_ERR_OUTPUT_IS_INPUT: "),
            "{err}"
        );
        assert_eq!(std::fs::read(&src).expect("input kept"), FASTA);
    }

    fn run_bio(
        src: &Path,
        from: Option<&str>,
        to: &str,
        out: Option<&Path>,
        flags: (bool, bool),
        report: Report,
    ) -> Result<String> {
        let mut sink = Vec::new();
        convert_cmd(
            &input_of(src),
            from.map(free).as_ref(),
            &free(to),
            out.map(output_of).as_ref(),
            flags.0,
            flags.1,
            report,
            &mut sink,
        )?;
        Ok(String::from_utf8(sink).expect("utf-8"))
    }

    #[test]
    fn convert_rewrites_every_text_format_to_exact_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fq_in = b"@r1\nACGT\n+r1\nIIII\n@r2\nGGCC\n+\nJJJJ\n";
        let bed_in = b"track name=t\nchr1\t0\t10\nchr1\t20\t30\nchr2\t5\t8\n";
        let sam_in =
            b"@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:100\nr1\t0\tchr1\t01\t60\t4M\t*\t0\t0\tACGT\tIIII\n";
        for (name, input, to, want) in [
            ("a.fna", FASTA, "fa", FASTA_OUT.as_bytes()),
            ("a.fq", fq_in, "FQ", FASTQ),
            ("a.bed", bed_in, "bed", BED),
            ("a.sam", sam_in, "SAM", SAM),
            ("a.vcf", VCF, "vcf", VCF),
            ("a.gff", GFF3, "gff3", GFF3),
        ] {
            let src = write(&dir, name, input);
            let got = run_bio(&src, None, to, None, (false, false), Report::Text).expect(name);
            assert_eq!(got.as_bytes(), want, "{name}");
        }
    }

    #[test]
    fn convert_wraps_fasta_and_fastq_to_fasta_at_80_columns() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (a, c, g) = ("A".repeat(80), "C".repeat(80), "G".repeat(10));
        let seq = format!("{a}{c}{g}");
        let want = format!(">long desc\n{a}\n{c}\n{g}\n");
        let fa = write(&dir, "long.fa", format!(">long desc\n{seq}\n").as_bytes());
        let fa_out = run_bio(&fa, None, "fasta", None, (false, false), Report::Text).expect("fa");
        assert_eq!(fa_out, want);
        let fq_body = format!("@long desc\n{seq}\n+\n{}\n", "I".repeat(seq.len()));
        let fq = write(&dir, "long.fq", fq_body.as_bytes());
        let fq_out = run_bio(&fq, None, "fa", None, (true, false), Report::Text).expect("fq");
        assert_eq!(fq_out, want);
    }

    #[test]
    fn convert_file_report_json_and_overwrite_refusal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "regions.bed", BED);
        let out = dir.path().join("rewritten.bed");
        let r = run_bio(&src, None, "bed", Some(&out), (false, false), Report::Json).expect("json");
        let want = serde_json::json!({"output": out.display().to_string(), "format": "bed", "bytes": BED.len()});
        assert_eq!(json_line(&r), want);
        assert_eq!(std::fs::read(&out).expect("bed written"), BED);
        std::fs::write(&out, b"keep-existing").expect("plant");
        let err = run_bio(&src, None, "bed", Some(&out), (false, false), Report::Text)
            .expect_err("exists");
        assert!(matches!(err, CliError::ValidationFailed(_)) && err.exit_code_value() == 5);
        assert_eq!(std::fs::read(&out).expect("kept"), b"keep-existing");
    }

    #[test]
    fn convert_exit_12_refusals_leave_no_output() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fa = write(&dir, "seqs.fa", FASTA);
        let fq = write(&dir, "reads.fq", FASTQ);
        let bare = write(&dir, "noext", FASTA);
        let bgz = write(&dir, "blocks.bgz", &aprender_bio::bgzf::compress(b"ACGT"));
        let cases = [
            (&fq, None, "fasta", "BIO_ERR_LOSSY_CONVERSION"),
            (&fa, None, "fastq", "BIO_ERR_UNSUPPORTED_CONVERSION"),
            (&bgz, None, "bgzf", "BIO_ERR_UNSUPPORTED_CONVERSION"),
            (&bgz, None, "fasta", "BIO_ERR_UNSUPPORTED_CONVERSION"),
            (&bare, None, "fasta", "BIO_ERR_NO_FORMAT"),
            (&fa, Some("cram"), "fasta", "BIO_ERR_UNKNOWN_FORMAT"),
            (&fa, None, "parquet", "BIO_ERR_UNKNOWN_FORMAT"),
        ];
        for (i, (src, from, to, code)) in cases.into_iter().enumerate() {
            let out = dir.path().join(format!("refused_{i}.out"));
            let err =
                run_bio(src, from, to, Some(&out), (false, false), Report::Text).expect_err(code);
            assert!(matches!(err, CliError::Refused(_)) && err.exit_code_value() == 12);
            assert!(err.to_string().contains(code) && !out.exists(), "{code}");
        }
    }

    #[test]
    fn convert_malformed_missing_and_closed_pipe_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bad_fq = write(&dir, "bad.fq", FASTQ_BAD);
        let bad_utf8 = write(&dir, "bad.fa", &[0xff, 0xfe]);
        for (src, to, code) in [
            (&bad_fq, "fastq", "BIO_ERR_FASTQ"),
            (&bad_utf8, "fasta", "BIO_ERR_UTF8"),
        ] {
            let out = dir.path().join("no_out.fa");
            let err =
                run_bio(src, None, to, Some(&out), (false, false), Report::Text).expect_err(code);
            assert!(matches!(err, CliError::InvalidInput(_)) && err.exit_code_value() == 4);
            assert!(err.to_string().contains(code) && !out.exists());
        }
        let kept = write(&dir, "kept.fa", b"keep");
        let err = run_bio(
            &bad_fq,
            None,
            "fasta",
            Some(&kept),
            (true, true),
            Report::Text,
        )
        .expect_err("bad");
        assert!(err.exit_code_value() == 4 && std::fs::read(&kept).expect("kept") == b"keep");
        for bad_path in [&dir.path().join("absent.fa"), dir.path()] {
            let out = dir.path().join("missing_out.fa");
            let err = run_bio(
                bad_path,
                Some("fasta"),
                "fasta",
                Some(&out),
                (false, false),
                Report::Text,
            )
            .expect_err("exit 3");
            assert!(err.exit_code_value() == 3 && !out.exists());
        }
        let fa = write(&dir, "seqs.fa", FASTA);
        let out = output_of(&dir.path().join("pipe.fa"));
        for report in [Report::Text, Report::Json] {
            let f = free("fasta");
            let err = convert_cmd(
                &input_of(&fa),
                None,
                &f,
                Some(&out),
                false,
                true,
                report,
                &mut ClosedPipe,
            )
            .expect_err("exit 7");
            assert!(matches!(err, CliError::Io(_)) && err.exit_code_value() == 7);
        }
    }

    #[test]
    fn index_fasta_writes_fai_beside_input() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let report_text =
            stdout_of(|o| index_cmd(&input_of(&src), None, None, false, Report::Text, o));
        let fai_path = dir.path().join("seqs.fa.fai");
        let fai = std::fs::read(&fai_path).expect("fai exists");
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
        let bytes = aprender_bio::bgzf::compress(b"ACGTACGT");
        let want = cli_ops::index_bgzf(&bytes).expect("reference index");

        let bgz = write(&dir, "blocks.bgz", &bytes);
        let report_text =
            stdout_of(|o| index_cmd(&input_of(&bgz), None, None, false, Report::Json, o));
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
        let quiet = stdout_of(|o| {
            index_cmd(
                &input_of(&dat),
                Some(&free("bgzf")),
                None,
                false,
                Report::Silent,
                o,
            )
        });
        assert_eq!(quiet, "", "--quiet prints no report");
        assert_eq!(
            std::fs::read(dir.path().join("blocks.dat.gzi")).expect("gzi for --format bgzf"),
            want
        );
    }

    #[test]
    fn index_output_flag_sets_the_index_path_under_the_overwrite_rule() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let custom = dir.path().join("custom.idx");
        let target = output_of(&custom);
        let run = |force, sink: &mut dyn Write| {
            index_cmd(
                &input_of(&src),
                None,
                Some(&target),
                force,
                Report::Text,
                sink,
            )
        };
        let report_text = stdout_of(|o| run(false, o));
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
        let err = run(false, &mut Vec::new()).expect_err("exists without force");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        assert_eq!(err.exit_code_value(), 5);
        std::fs::write(&custom, b"stale").expect("plant stale index");
        stdout_of(|o| run(true, o));
        assert_eq!(std::fs::read(&custom).expect("rewritten"), fai);
    }

    #[test]
    fn index_refuses_overwrite_without_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let run = |force, sink: &mut dyn Write| {
            index_cmd(&input_of(&src), None, None, force, Report::Text, sink)
        };
        stdout_of(|o| run(false, o));
        let fai = dir.path().join("seqs.fa.fai");
        std::fs::write(&fai, b"keep me").expect("plant marker");
        let err = run(false, &mut Vec::new()).expect_err("second");
        assert!(matches!(err, CliError::ValidationFailed(_)), "{err}");
        assert_eq!(std::fs::read(&fai).expect("untouched"), b"keep me");
        stdout_of(|o| run(true, o));
        assert_eq!(
            std::fs::read(&fai).expect("forced"),
            cli_ops::index_fasta(FASTA).expect("reference index")
        );
    }

    /// Haiku review of f6a513b4f9: `index -o seqs.fa --force` overwrote the FASTA with its index.
    #[test]
    fn index_output_that_is_the_input_is_refused_even_with_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        for force in [false, true] {
            let err = index_cmd(
                &input_of(&src),
                None,
                Some(&output_of(&src)),
                force,
                Report::Text,
                &mut Vec::new(),
            )
            .expect_err("index path is the input");
            assert!(matches!(err, CliError::Refused(_)), "{err}");
            assert_eq!(err.exit_code_value(), 12);
            assert!(
                err.to_string().starts_with("BIO_ERR_OUTPUT_IS_INPUT: "),
                "{err}"
            );
            assert_eq!(std::fs::read(&src).expect("input kept"), FASTA);
        }
    }

    #[test]
    fn index_other_formats_are_refused_with_bio_err_index_format() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, bytes, label) in [("reads.fq", FASTQ, "fastq"), ("regions.bed", BED, "bed")] {
            let src = write(&dir, name, bytes);
            let mut out = Vec::new();
            let err = index_cmd(&input_of(&src), None, None, false, Report::Text, &mut out)
                .expect_err("not indexable");
            assert!(matches!(err, CliError::Refused(_)), "{err}");
            assert_eq!(err.exit_code_value(), 12);
            assert_eq!(
                err.to_string(),
                format!("BIO_ERR_INDEX_FORMAT: index supports fasta and bgzf, not {label}")
            );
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
            let err = index_cmd(
                &input_of(&path),
                None,
                None,
                false,
                Report::Text,
                &mut Vec::new(),
            )
            .expect_err("missing");
            assert!(matches!(err, CliError::FileNotFound(_)), "{name}: {err}");
            assert_eq!(err.exit_code_value(), 3, "{name}");
        }
    }

    #[test]
    fn index_malformed_input_is_invalid_input_exit_4_and_writes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "plain.bgz", b"not bgzf at all");
        let err = index_cmd(
            &input_of(&src),
            None,
            None,
            false,
            Report::Text,
            &mut Vec::new(),
        )
        .expect_err("not bgzf");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
        assert!(!dir.path().join("plain.bgz.gzi").exists());
    }

    #[test]
    fn featurize_k3_csv_is_printed_in_text_and_quiet_modes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        // chr1 = ACGTACGTAC: ACG/CGT x4 (canonical 6), GTA/TAC x4 (canonical 44);
        // chr2 = TTTT: TTT x2 (canonical 0, the reverse complement AAA).
        for report in [Report::Text, Report::Silent] {
            let out = stdout_of(|o| featurize_cmd(&input_of(&src), None, 3, report, o));
            assert_eq!(out, "kmer,count\n0,2\n6,4\n44,4\n", "{report:?}");
        }
    }

    #[test]
    fn featurize_k3_json_is_an_array_of_kmer_count_objects() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let out = stdout_of(|o| featurize_cmd(&input_of(&src), None, 3, Report::Json, o));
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
        let out = stdout_of(|o| featurize_cmd(&input_of(&src), None, 4, Report::Text, o));
        // ACGT is its own reverse complement (canonical 27); GGCC likewise (canonical 165).
        assert_eq!(out, "kmer,count\n27,1\n165,1\n");
    }

    #[test]
    fn featurize_k_zero_is_invalid_input_exit_4() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let mut out = Vec::new();
        let err = featurize_cmd(&input_of(&src), None, 0, Report::Text, &mut out).expect_err("k=0");
        assert!(matches!(err, CliError::InvalidInput(_)), "{err}");
        assert_eq!(err.exit_code_value(), 4);
        assert!(err.to_string().contains("BIO_ERR_K_RANGE"), "{err}");
        assert!(out.is_empty(), "no CSV header before a refusal");
    }

    #[test]
    fn featurize_bed_is_refused_exit_12() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "regions.bed", BED);
        let err = featurize_cmd(&input_of(&src), None, 3, Report::Text, &mut Vec::new())
            .expect_err("bed");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert_eq!(err.exit_code_value(), 12);
        assert!(
            err.to_string().contains("BIO_ERR_FEATURIZE_FORMAT"),
            "{err}"
        );
    }

    #[test]
    fn convert_index_featurize_closed_output_stream_is_an_io_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "seqs.fa", FASTA);
        let err = featurize_cmd(&input_of(&src), None, 3, Report::Text, &mut ClosedPipe)
            .expect_err("featurize write must fail");
        assert_eq!(err.exit_code_value(), 7, "{err}");
        let err = convert_cmd(
            &input_of(&src),
            None,
            &free("fasta"),
            None,
            false,
            false,
            Report::Text,
            &mut ClosedPipe,
        )
        .expect_err("convert write must fail");
        assert_eq!(err.exit_code_value(), 7, "{err}");
    }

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
            stdout_of(|o| run_to(&inspect, Report::Text, o)),
            "format: fasta\nrecords: 2\ndetail: bases=14\n"
        );
        let validate = BioCommands::Validate {
            file: file(),
            format: None,
        };
        assert_eq!(
            json_line(&stdout_of(|o| run_to(&validate, Report::Json, o))),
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
        assert_eq!(stdout_of(|o| run_to(&convert, Report::Text, o)), FASTA_OUT);
        let featurize = BioCommands::Featurize {
            file: file(),
            format: None,
            k: 3,
        };
        assert_eq!(
            stdout_of(|o| run_to(&featurize, Report::Text, o)),
            "kmer,count\n0,2\n6,4\n44,4\n"
        );
        let index = BioCommands::Index {
            file: file(),
            format: None,
            output: None,
            force: false,
        };
        let out = stdout_of(|o| run_to(&index, Report::Text, o));
        assert!(out.starts_with("wrote index "), "{out}");
        assert!(dir.path().join("seqs.fa.fai").exists());
    }

    /// `run_buffered` prints what `run_to` prints, in few writes, and still reports a
    /// write that fails.
    #[test]
    fn run_buffered_prints_the_same_bytes_in_few_writes() {
        #[derive(Default)]
        struct Counting {
            bytes: Vec<u8>,
            writes: usize,
        }
        impl Write for &mut Counting {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.bytes.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut fasta = b">r\n".to_vec();
        fasta.extend((0..20_000).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            b"ACGT"[(state % 4) as usize]
        }));
        fasta.push(b'\n');
        let dir = tempfile::tempdir().expect("tempdir");
        let src = write(&dir, "r.fa", &fasta);
        let commands = [
            BioCommands::Featurize {
                file: input_of(&src),
                format: None,
                k: 21,
            },
            BioCommands::Inspect {
                file: input_of(&src),
                format: None,
            },
        ];
        for command in &commands {
            for report in [Report::Text, Report::Json, Report::Silent] {
                let mut got = Counting::default();
                run_buffered(command, report, &mut got).expect("succeeds");
                let want = stdout_of(|o| run_to(command, report, o));
                assert!(got.bytes == want.as_bytes(), "{report:?}");
                assert!(
                    got.writes <= want.len() / (1 << 15) + 1,
                    "{} writes for {} bytes",
                    got.writes,
                    want.len()
                );
            }
            // `inspect` prints less than one buffer, so only the final flush can fail.
            let err = run_buffered(command, Report::Text, ClosedPipe).expect_err("closed");
            assert_eq!(err.exit_code_value(), 7, "{err}");
        }
    }

    /// clap parses every new subcommand's flags into the variant `run_to` matches on.
    /// Runs on a 64 MiB stack: parsing the full `Cli` overflows a 2 MiB test thread.
    #[test]
    fn clap_parses_convert_index_featurize_flags() {
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(clap_parses_convert_index_featurize_flags_body)
            .expect("spawn")
            .join()
            .expect("clap parse test thread");
    }

    fn clap_parses_convert_index_featurize_flags_body() {
        let parse = |argv: &[&str]| {
            crate::Cli::try_parse_from(argv)
                .expect("argv parses")
                .command
        };
        match *parse(&[
            "apr",
            "bio",
            "convert",
            "r.fq",
            "--to",
            "fasta",
            "-o",
            "r.fa",
            "--allow-lossy",
            "--force",
        ]) {
            crate::Commands::Bio(BioCommands::Convert {
                ref to,
                ref output,
                allow_lossy,
                force,
                ref from,
                ..
            }) => {
                assert_eq!(to.as_str(), "fasta");
                assert_eq!(
                    output.as_ref().map(|o| o.as_path().to_path_buf()),
                    Some(PathBuf::from("r.fa"))
                );
                assert!(allow_lossy && force && from.is_none());
            }
            ref other => panic!("not convert: {other:?}"),
        }
        match *parse(&["apr", "bio", "featurize", "s.fa", "--k", "5"]) {
            crate::Commands::Bio(BioCommands::Featurize { k, .. }) => assert_eq!(k, 5),
            ref other => panic!("not featurize: {other:?}"),
        }
        match *parse(&["apr", "bio", "index", "s.fa", "--format", "fasta"]) {
            crate::Commands::Bio(BioCommands::Index {
                ref format,
                ref output,
                force,
                ..
            }) => {
                assert_eq!(format.as_ref().map(FreeText::as_str), Some("fasta"));
                assert!(output.is_none() && !force);
            }
            ref other => panic!("not index: {other:?}"),
        }
        assert!(
            crate::Cli::try_parse_from(["apr", "bio", "convert", "r.fq"]).is_err(),
            "--to is required"
        );
    }

    #[test]
    fn oversized_input_is_refused_without_reading_into_ram() {
        let dir = tempfile::tempdir().expect("tempdir");
        let small = write(&dir, "small.fa", b">a\nACGT\n");
        assert_eq!(
            read_input_bounded(&small, small.metadata().expect("meta").len())
                .expect("exact limit passes")
                .len(),
            8
        );
        let over_small = read_input_bounded(&small, 7).expect_err("limit+1 refuses");
        assert!(matches!(over_small, CliError::Refused(_)), "{over_small}");
        assert!(over_small.to_string().contains("BIO_ERR_INPUT_TOO_LARGE"));

        let path = dir.path().join("huge.fa");
        let f = std::fs::File::create(&path).expect("create sparse file");
        f.set_len(MAX_BIO_INPUT_BYTES + 1).expect("set_len");
        let err = inspect_cmd(&input_of(&path), None, Report::Text, &mut Vec::new())
            .expect_err("oversized file must be refused");
        assert!(matches!(err, CliError::Refused(_)), "{err}");
        assert!(
            err.to_string().contains("BIO_ERR_INPUT_TOO_LARGE"),
            "unexpected error: {err}"
        );
    }
}
