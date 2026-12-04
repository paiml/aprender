# apr map

Map artefacts: `bundle` builds a parquet map bundle from shapes and a CSV.

**Category**: Tools & Integration

## Synopsis

```text
apr map bundle [OPTIONS]
```

## Subcommands

| Subcommand | What it does |
|------------|--------------|
| `bundle` | Writes a parquet map bundle from a shapes file and a CSV of values (the `trueno_viz::bundle` CLI). |

Takes no model. Its only side effect is writing files to disk.

## Example

```bash
apr map bundle --help
```

Run `apr map bundle --help` for the complete option list for the shapes and CSV inputs and the output path.

## See also

- Registry: `contracts/apr-cli-commands-v1.yaml` (entry `map`)
