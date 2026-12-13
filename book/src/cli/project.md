# apr project

Project base-layer tools: `digest` computes the OPBD1 base digest of an `org.paiml.project` FCPXML file.

## Synopsis

```text
apr project digest <PATH>
```

Prints the 64-character OPBD1 SHA-256 hex digest (or `{"digest":"<sha256>"}` with `--json`). Exits `3` when `<PATH>` is missing or not a file, and `4` on FCPXML refusal.

## Example

```bash
apr project digest crates/aprender-simbake/tests/fixtures/media-blob/project.fcpxml
```
