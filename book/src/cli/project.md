# apr project

Base-layer tools for `org.paiml.project` FCPXML files (`--json` supported; exits `3` if missing/not a file, `4` on FCPXML/asset/path refusal):

- `apr project digest <PATH>` — compute the OPBD1 SHA-256 base digest.
- `apr project materialize <PATH> [--roots FILE | --root ID=DIR]... [-o OUT]` — verify asset SHA-256 digests (F-17) and rewrite `file:///__ROOT__/` placeholders to local `file://` URLs.
- `apr project dematerialize <PATH> [--roots FILE | --root ID=DIR]... [-o OUT]` — rewrite local `file://` URLs back to `file:///__ROOT__/` and verify no absolute paths remain (F-16).

```bash
apr project digest crates/aprender-simbake/tests/fixtures/media-blob/project.fcpxml
apr project materialize project.fcpxml --roots roots.toml -o project.local.fcpxml
apr project dematerialize project.local.fcpxml --roots roots.toml -o project.fcpxml
```
