//! `apr bio convert` (BIO-CLI-001, APR-BIO-NB-001 §11): `cli_ops::convert_with_lossy` on files.

use std::io::Write;
use std::path::Path;

use aprender_bio::cli_ops::{self, BioFormat};

use super::{label, map_op, read_input, resolve_format, Report};
use crate::error::{refuse_overwrite, CliError, Result};
use crate::{BioConvertFlags, FreeText};

/// Read, convert, then write: a run that fails leaves the output path as it was.
pub(super) fn convert_cmd(
    flags: &BioConvertFlags,
    report: Report,
    out: &mut dyn Write,
) -> Result<()> {
    let output = flags.output.as_path();
    let input = read_input(&flags.file)?;
    let from = resolve_format(flags.format.as_ref(), flags.file.as_path())?;
    let to = output_format(flags.to.as_ref(), output)?;
    refuse_overwrite(output, flags.force)?;
    let bytes =
        cli_ops::convert_with_lossy(from, to, &input, flags.drop_qualities).map_err(map_op)?;
    std::fs::write(output, &bytes)?;
    match report {
        Report::Json => {
            let value = serde_json::json!({
                "input": flags.file.as_path().display().to_string(),
                "output": output.display().to_string(),
                "from": label(from),
                "to": label(to),
                "bytes": bytes.len(),
            });
            writeln!(out, "{value}")?;
        }
        Report::Text => writeln!(
            out,
            "wrote {}: {} to {} ({} bytes)",
            output.display(),
            label(from),
            label(to),
            bytes.len()
        )?,
        Report::Silent => {}
    }
    Ok(())
}

/// [`resolve_format`] for the output, whose flag is `--to`.
fn output_format(to: Option<&FreeText>, output: &Path) -> Result<BioFormat> {
    if to.is_none() && output.extension().is_none() {
        return Err(CliError::Refused(format!(
            "BIO_ERR_NO_FORMAT: cannot tell the format of {}; pass --to",
            output.display()
        )));
    }
    resolve_format(to, output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BioCommands, InputFile, OutputPath};
    use std::path::PathBuf;

    const FASTA: &[u8] = b">chr1 desc\nACGTACGT\nAC\n";
    const FASTQ: &[u8] = b"@r1 lane=2\nACGT\n+\nIIII\n@r2\nGGCC\n+\nJJJJ\n";
    const SAM: &[u8] =
        b"@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:100\nr1\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\n";
    const VCF: &[u8] = b"##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t5\t.\tA\tG\t50\tPASS\t.\n";
    const GFF3: &[u8] = b"##gff-version 3\n# a comment\nchr1\tsrc\tgene\t1\t100\t.\t+\t.\tID=g1\n";

    /// A temporary directory holding one input file, and the flags to convert it.
    struct Job {
        dir: tempfile::TempDir,
        flags: BioConvertFlags,
    }

    impl Job {
        fn new(input: &str, bytes: &[u8], output: &str) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let file = dir.path().join(input);
            std::fs::write(&file, bytes).expect("write input");
            let flags = BioConvertFlags {
                file: InputFile::from(file.to_str().expect("utf8 path")),
                output: OutputPath::from(dir.path().join(output).to_str().expect("utf8 path")),
                format: None,
                to: None,
                drop_qualities: false,
                force: false,
            };
            Job { dir, flags }
        }

        fn output(&self) -> PathBuf {
            self.flags.output.as_path().to_path_buf()
        }

        /// Run through the `apr bio` router and return what it printed.
        fn run(&self, report: Report) -> Result<String> {
            let mut buf = Vec::new();
            super::super::run_to(&BioCommands::Convert(self.flags.clone()), report, &mut buf)?;
            Ok(String::from_utf8(buf).expect("utf-8 report"))
        }

        /// Run a conversion that must fail: the exit code and the message.
        fn fail(&self) -> (i32, String) {
            let err = self.run(Report::Text).expect_err("must fail");
            (i32::from(err.exit_code_value()), err.to_string())
        }

        fn written(&self) -> String {
            std::fs::read_to_string(self.output()).expect("output written")
        }
    }

    #[test]
    fn fastq_to_fasta_with_drop_qualities_writes_the_exact_file_and_report() {
        let mut job = Job::new("r.fq", FASTQ, "r.fa");
        job.flags.drop_qualities = true;
        let want = ">r1 lane=2\nACGT\n>r2\nGGCC\n";
        assert_eq!(
            job.run(Report::Text).expect("converts"),
            format!(
                "wrote {}: fastq to fasta ({} bytes)\n",
                job.output().display(),
                want.len()
            )
        );
        assert_eq!(job.written(), want);
    }

    #[test]
    fn json_report_is_one_exact_object_and_silent_prints_nothing() {
        let mut job = Job::new("a.fa", FASTA, "b.fasta");
        let text = job.run(Report::Json).expect("converts");
        assert!(
            text.ends_with('\n') && text.lines().count() == 1,
            "{text:?}"
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&text).expect("JSON"),
            serde_json::json!({
                "input": job.flags.file.as_path().display().to_string(),
                "output": job.output().display().to_string(),
                "from": "fasta",
                "to": "fasta",
                "bytes": 22,
            })
        );
        job.flags.force = true;
        assert_eq!(job.run(Report::Silent).expect("converts"), "");
    }

    #[test]
    fn each_text_format_rewrites_to_its_exact_bytes() {
        let cases: [(&str, &[u8], &[u8]); 6] = [
            ("fasta", FASTA, b">chr1 desc\nACGTACGTAC\n"),
            ("fastq", FASTQ, FASTQ),
            // BED header and comment lines are not carried over; the help says so.
            ("bed", b"track name=x\n# c\nchr1\t0\t10\n", b"chr1\t0\t10\n"),
            ("sam", SAM, SAM),
            ("vcf", VCF, VCF),
            ("gff3", GFF3, GFF3),
        ];
        for (ext, input, want) in cases {
            let job = Job::new(&format!("in.{ext}"), input, &format!("out.{ext}"));
            job.run(Report::Silent).expect(ext);
            assert_eq!(job.written().as_bytes(), want, "{ext}");
        }
    }

    #[test]
    fn fasta_rewrite_wraps_at_80_columns() {
        let job = Job::new(
            "a.fa",
            format!(">s\n{}\n", "A".repeat(81)).as_bytes(),
            "b.fa",
        );
        job.run(Report::Silent).expect("converts");
        assert_eq!(job.written(), format!(">s\n{}\nA\n", "A".repeat(80)));
    }

    #[test]
    fn refused_pairs_exit_12_with_their_code_and_write_nothing() {
        let bgzf = aprender_bio::bgzf::compress(b"ACGT");
        let cases: [(&str, &[u8], &str, &str); 5] = [
            ("r.fq", FASTQ, "r.fa", "BIO_ERR_LOSSY_CONVERSION"),
            ("r.fa", FASTA, "r.fq", "BIO_ERR_UNSUPPORTED_CONVERSION"),
            ("a.bgz", &bgzf, "b.bgz", "BIO_ERR_UNSUPPORTED_CONVERSION"),
            ("a.vcf", VCF, "a.bgz", "BIO_ERR_UNSUPPORTED_CONVERSION"),
            ("a.sam", SAM, "a.bam", "BIO_ERR_UNKNOWN_FORMAT"),
        ];
        for (input, bytes, output, code) in cases {
            let job = Job::new(input, bytes, output);
            let (exit, message) = job.fail();
            assert_eq!(exit, 12, "{input} to {output}: {message}");
            assert!(message.contains(code), "{input} to {output}: {message}");
            assert!(!job.output().exists(), "{output} must not be written");
        }
        let (_, message) = Job::new("r.fq", FASTQ, "r.fa").fail();
        assert!(message.contains("--drop-qualities"), "{message}");
    }

    #[test]
    fn existing_output_is_refused_exit_5_and_force_replaces_it() {
        let mut job = Job::new("a.fa", FASTA, "b.fa");
        std::fs::write(job.output(), "keep").expect("existing output");
        let (exit, message) = job.fail();
        assert_eq!(exit, 5, "{message}");
        assert!(message.contains("--force"), "{message}");
        assert_eq!(job.written(), "keep");
        job.flags.force = true;
        job.run(Report::Silent).expect("forced");
        assert_eq!(job.written(), ">chr1 desc\nACGTACGTAC\n");
    }

    #[test]
    fn malformed_input_exits_4_and_force_does_not_touch_the_old_output() {
        let mut job = Job::new("bad.fq", b"@r1\nACGT\n+\nII\n", "b.fq");
        let (exit, message) = job.fail();
        assert_eq!(exit, 4, "{message}");
        assert!(message.contains("BIO_ERR_FASTQ"), "{message}");
        assert!(!job.output().exists());
        std::fs::write(job.output(), "keep").expect("existing output");
        job.flags.force = true;
        assert_eq!(job.fail().0, 4);
        assert_eq!(job.written(), "keep");
    }

    #[test]
    fn missing_input_exits_3_and_unwritable_output_exits_7() {
        let mut job = Job::new("a.fa", FASTA, "no/such/dir/b.fa");
        assert_eq!(job.fail().0, 7);
        job.flags.file = InputFile::from(job.dir.path().join("x.fa").to_str().expect("utf8 path"));
        assert_eq!(job.fail().0, 3);
    }

    #[test]
    fn format_and_to_flags_name_formats_the_extensions_do_not() {
        let mut job = Job::new("reads", FASTQ, "seqs");
        job.flags.drop_qualities = true;
        job.flags.format = Some(FreeText::from("fastq"));
        let (exit, message) = job.fail();
        assert_eq!(exit, 12, "{message}");
        assert!(
            message.contains("BIO_ERR_NO_FORMAT") && message.contains("pass --to"),
            "{message}"
        );
        job.flags.to = Some(FreeText::from("fasta"));
        job.run(Report::Silent).expect("converts");
        assert_eq!(job.written(), ">r1 lane=2\nACGT\n>r2\nGGCC\n");
    }
}
