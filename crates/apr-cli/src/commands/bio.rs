//! `apr bio` (BIO-CLI-001): routing onto `aprender_bio::cli_ops`. Only `inspect` exists so far.
//!
//! Parsing and the format-name table live in `cli_ops`. This module adds what a
//! file-based command needs on top: reading the input, choosing a format from the
//! file extension when `--format` is absent (`bgz` is bgzf, `fna` is fasta, any other
//! extension is read as a format name), and printing the report. A `cli_ops` exit
//! code maps onto [`CliError`]: 4 is `InvalidInput`, 12 is `Refused`.

use std::io::Write;
use std::path::Path;

use aprender_bio::cli_ops::{self, BioFormat, CliOpError};

use crate::error::{CliError, Result};
use crate::{BioCommands, FreeText, InputFile};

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
    run_to(command, report_for(json, quiet), &mut stdout.lock())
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
}
