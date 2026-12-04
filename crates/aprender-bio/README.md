# aprender-bio

Bioinformatics formats and sequence kernels for aprender. First-party code with no C dependency.

Current surface (`src/seq.rs`):

- `pack` / `unpack`: 2-bit packing of nucleotide sequences, with a side mask for non-ACGT bytes.
- `PackedSeq`: the packed representation, with `len`, `is_empty`, `bases_2bit`, `non_acgt_mask` and `aux_bytes`.

This crate is not published (`publish = false`). It is part of the monorepo: https://github.com/paiml/aprender
