# aprender-simbake

The base layer of an `org.paiml.project` file: a validated project model, its digest, and the FCPXML carrier that stores it. Native only. Not published to crates.io.

| Module | What it does |
|--------|--------------|
| `model` | Project model (lanes, clips, markers, captions, assets), its validation rules and the base digest |
| `fcpxml` | Writes the model to FCPXML and reads it back, refusing whatever the model refuses |
| `blob` | Deterministic blob generator for public test fixtures |

## Use

```rust,ignore
use aprender_simbake::fcpxml;

let project = fcpxml::read(&std::fs::read_to_string("project.fcpxml")?)?;
println!("{}", project.base_digest());
```

A breach is returned as a `Refusal` whose `rule` field names the rule that was broken.

## Not here yet

A command-line digest, the simulation extension, materialize and dematerialize, and a wasm-safe reader.

## Test

```bash
cargo test -p aprender-simbake --lib
```

## License

MIT — see [paiml/aprender](https://github.com/paiml/aprender).
