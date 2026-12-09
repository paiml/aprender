# apr bio

Bioinformatics file operations: inspect, validate, convert, index and featurize sequence and alignment files. The logic lives in `aprender_bio::cli_ops`; this command parses flags and hands the work to it.

**Category**: Tools & Integration

## Synopsis

```text
apr bio <SUBCOMMAND> [OPTIONS] <FILE>
```

## Subcommands

| Subcommand | What it does |
|------------|--------------|
| `inspect` | Summarises a sequence or alignment file: its format and record count. `--format` overrides the format named by the extension. |
| `validate` | Checks that a file parses in its format. Exits 4 when it does not. |
| `convert` | Converts between two formats. `--to` is required; `--from` defaults to the extension. `-o/--output` writes a file, otherwise the bytes go to stdout. `--allow-lossy` permits a lossy conversion (for example FASTQ to FASTA, which drops qualities). `--force` overwrites an existing output. |
| `index` | Writes an index beside a FASTA (`.fai`) or BGZF (`.gzi`) file. `-o/--output` sets the index path; the default appends the suffix to the input path. `--force` overwrites an existing index. |
| `featurize` | Counts k-mers in a FASTA or FASTQ file and prints a CSV: the header `kmer,count`, then one row per k-mer with its index and count. `--json` prints JSON arrays instead. `--k` is required and must be 1 to 31. |

The command takes no model. Its only side effect is reading the input file and writing the output or index file you name.

## Examples

```bash
apr bio --help
apr bio inspect --help
```

With files of your own:

```text
apr bio inspect reads.fastq
apr bio convert reads.fastq --to fasta -o reads.fasta --allow-lossy
```

Run `apr bio <SUBCOMMAND> --help` for the complete option list of each subcommand.

## See also

- Registry: `contracts/apr-cli-commands-v1.yaml` (entry `bio`)
- Source: `crates/apr-cli/src/commands/bio.rs` and the `BioCommands` enum in `crates/apr-cli/src/commands_enum.rs`
