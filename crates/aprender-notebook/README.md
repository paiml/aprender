# aprender-notebook

APR-NB-001 declarative notebook core: schema, shapes, canonical JSON and the hash-chained record.

This is Slice 1 of the declarative notebook spec
(`docs/specifications/APR-BIO-NB-001-bio-core-and-declarative-notebook.md`, APR-NB-001).
A notebook is a strict `<name>.nb.yaml` file. Each step is exactly one of four kinds:
prose, primitive, external or inert.

| Module | What it does |
|---|---|
| `schema` | Strict YAML parse of the notebook: unknown fields, duplicate keys and typeless non-finite floats are refused |
| `manifest` | Primitive manifests (typed parameters and outputs) and the registry that resolves them |
| `shapes` | The shape rules (NB-ID, NB-KIND, NB-ORDER, NB-REF, NB-PRIM, NB-PIN, NB-CONTRACT, NB-EXT, NB-CHAINHEAD, NB-COMPARE) |
| `jcs` | RFC 8785 canonical JSON, with ECMAScript number formatting that rounds ties to even |
| `record` | Hash-chained JSONL record: chain writer, strict parser and verifier |
| `blob` | Content-addressed blob store under `.apr-nb/blobs/` |

Exit codes: 0 pass, 3 input missing, 4 input unusable, 5 gate rejected, 7 unreadable,
12 not implemented, 15 refused.

This crate is not published (`publish = false`). It is part of the monorepo: https://github.com/paiml/aprender
