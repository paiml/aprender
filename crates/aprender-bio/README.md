# aprender-bio

Bioinformatics formats and sequence kernels for [aprender](https://github.com/paiml/aprender),
first-party with no C dependency. Part of the `paiml/aprender` monorepo; `publish = false`.

## Contents

- `seq` — 2-bit packed nucleotide sequences (`PackedSeq`, PMAT-7806).

## Build and test

```bash
cargo test -p aprender-bio --lib
```
