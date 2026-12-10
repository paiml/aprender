# apr bio

Bioinformatics file operations. Today the command has two subcommands: `inspect`, which reports a sequence or annotation file's format and record count, and `validate`, which checks a file strictly. The logic lives in `aprender_bio::cli_ops`; this command parses flags and hands the work to it.

**Category**: Tools & Integration

## Synopsis

```text
apr bio inspect [OPTIONS] <FILE>
apr bio validate [OPTIONS] <FILE>
```

## Subcommands

| Subcommand | What it does |
|------------|--------------|
| `inspect` | Prints the file's format, record count and one detail line. A BGZF file counts its data blocks, a GFF3 file its features. |
| `validate` | Parses the file as `inspect` does, then writes it back in memory with the format's strict writer; anything the writer refuses is refused here, such as a BED interval on a chromosome named `track`. A BGZF file is indexed instead, which refuses an empty block before the first data block. Prints one `ok:` line. |

## Options

Both subcommands take the same options.

| Option | Meaning |
|--------|---------|
| `<FILE>` | The file to read. |
| `--format <FORMAT>` | The format: `fa` or `fasta`, `fq` or `fastq`, `bed`, `sam`, `vcf`, `gff` or `gff3`, `bgzf`. Default: the file extension, read as one of those names (`bgz` as bgzf, `fna` as fasta). |
| `--json` | `inspect` prints one JSON object with the keys `format`, `records` and `detail`; `validate` prints one with the keys `valid`, `format` and `records`. |
| `--quiet` | Print nothing; the exit code is the answer. `--json` wins over `--quiet`. |

The `inspect` text report is three lines: `format:`, `records:` and `detail:`. The `validate` text report is one line: `ok: <FILE> parses as <format> (<N> records)`.

## Exit codes

| Code | Meaning |
|------|---------|
| 3 | The file is missing. |
| 4 | The file does not parse as its format (for `validate`, or does not pass the strict check). |
| 12 | The format is unknown, or cannot be told (no extension and no `--format`). |

The command takes no model and only reads the file you name.

## Examples

```bash
apr bio inspect reads.fastq
apr bio inspect --json variants.vcf
apr bio inspect --format fasta contigs.txt
apr bio validate reads.fastq
apr bio validate --json --format fasta contigs.txt
```

## See also

- Registry: `contracts/apr-cli-commands-v1.yaml` (entry `bio`)
- Source: `crates/apr-cli/src/commands/bio.rs` and the `BioCommands` enum in `crates/apr-cli/src/commands_enum.rs`
