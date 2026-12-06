# Apache Jena SHACL 5.6.0 Fixture Provenance

All report fixtures in this directory were captured directly from Apache Jena
SHACL 5.6.0 using synthetic `http://example.org/` and `urn:example:` inputs.
Commands below are run with this fixture directory as the working directory and
Apache Jena 5.6.0 `shacl` on `PATH` (no local paths or private inputs).

- **Tool**: Apache Jena SHACL (`shacl`)
- **Version output** (`shacl --version`, captured on stderr, exit `0`, stored in `jena-5.6.0-version.txt`): `Apache Jena SHACL version 5.6.0`
- **Capture date (UTC)**: `2026-12-06`
- **Reproducibility**: The capture run itself is not reproducible from this repository alone (Apache Jena 5.6.0 is not bundled or executed by this repo); stream and exit-code columns record the capture run metadata (no separate exit-code capture log is committed), while tests verify the committed fixture SHA-256 digests, recorded metadata format, and per-case input file references rather than re-running `shacl`.

## Captured Output Fixtures

| Fixture File | Command | Stream | Exit Code | Capture Date (UTC) | SHA-256 |
|---|---|---|---|---|---|
| `jena-5.6.0-version.txt` | `shacl --version` | `stderr` | `0` | `2026-12-06` | `d8ee5ad00b7569aa9ab53624f42f7c1f927adee72be280e9766a82c51dcff1ec` |
| `jena-5.6.0-report-conforms.ttl` | `shacl validate --shapes shapes.ttl --data data-conforms.ttl` | `stdout` | `0` | `2026-12-06` | `0ee6381c4000944bea7501fd4c89d7e0465f2f40ded3dbbfbb2b2f3bae8e4f64` |
| `jena-5.6.0-report-violation.ttl` | `shacl validate --shapes shapes.ttl --data data-violation.ttl` | `stdout` | `0` | `2026-12-06` | `eee0052f8b5fcd0d5868be9f62b698461eecb65882f7baa55f0aacb3df886c8b` |
| `jena-5.6.0-report-warning-only.ttl` | `shacl validate --shapes shapes.ttl --data data-warning-only.ttl` | `stdout` | `0` | `2026-12-06` | `82795adbe57c97086df095d849bac6bc13af033b0b1f7cb040ab5c1e91caeea3` |
| `jena-5.6.0-report-mixed.ttl` | `shacl validate --shapes shapes.ttl --data data-mixed.ttl` | `stdout` | `0` | `2026-12-06` | `1d0ade76e1bc97ee45ddf45cc9738cd55666477dd5cc0e8adcdab61d3d451741` |
| `jena-5.6.0-report-bnode.ttl` | `shacl validate --shapes shapes.ttl --data data-bnode.ttl` | `stdout` | `0` | `2026-12-06` | `90a62f90b522adbbdca9b484f2eb280a08d023d74b8e36843b2037410e809133` |
| `jena-5.6.0-report-multi-bad.ttl` | `shacl validate --shapes shapes-multi.ttl --data data-multi-bad.ttl` | `stdout` | `0` | `2026-12-06` | `0fea928d5c196ed7d1a418a457f8eb319302f907628a4fbb1a8e0ea0b0c23c30` |

## Synthetic Input Fixtures

| Fixture File | Namespace / Role | SHA-256 |
|---|---|---|
| `shapes.ttl` | Synthetic `http://example.org/` shapes (`sh:Violation` + `sh:Warning`) | `910c45943b921409c77fd688779cb2aa9aae08620cb052f3d2a7cb57ea0b7cb3` |
| `shapes-multi.ttl` | Synthetic `http://example.org/` shapes (`sh:in` + `sh:or`) | `248c49e147a1d0a69a9e00e05190d2aa47c8819a3e0bdc3f0791495abfa003b9` |
| `data-conforms.ttl` | Synthetic `http://example.org/` conforming graph | `9ec4b00371ba509e7502efec658ba04551c2e7f4a7f11fba41f645569e1e43b6` |
| `data-violation.ttl` | Synthetic `http://example.org/` single-violation graph | `ed45298a69834b504763a2042cacbc3c3a4deea896634fabbad4a858b25e77a5` |
| `data-warning-only.ttl` | Synthetic `http://example.org/` warning-only graph | `9ac92d9d6860226b856430e04cbcf6073861d04a23b4374009b11f6d1b6b0710` |
| `data-mixed.ttl` | Synthetic `http://example.org/` violation + warning graph | `a8454451488d7d206b5f4b0e2b4ffa2590772142cfad2de32dbf4e96e06dee9d` |
| `data-bnode.ttl` | Synthetic `http://example.org/` blank-node focus graph | `600a945d3ee7d9571191e718593f3201baecb3abaf00d0438763430c57d8a26f` |
| `data-multi-bad.ttl` | Synthetic `urn:example:` multi-violation graph | `ca18cae9cc36174c68ba29ed0f1caa9647cfd3743790864d0d67c68b9a6a2775` |
