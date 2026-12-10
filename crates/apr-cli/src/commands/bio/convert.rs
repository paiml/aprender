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

    const FASTQ: &[u8] = b"@r1 lane=2\nACGT\n+\nIIII\n@r2\nGGCC\n+\nJJJJ\n";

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
}
