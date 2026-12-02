# Module: `aprender::random_projection`

Public module of the `aprender-core` crate.

## Source

[`crates/aprender-core/src/random_projection.rs`](https://github.com/paiml/aprender/blob/main/crates/aprender-core/src/random_projection.rs) or directory.

## Example

```rust
use aprender::random_projection::johnson_lindenstrauss_min_dim;

assert_eq!(johnson_lindenstrauss_min_dim(1000, 0.1), Some(5920));
// The distortion must lie strictly between 0 and 1.
assert_eq!(johnson_lindenstrauss_min_dim(1000, 1.0), None);
```

## Module summary

`aprender::random_projection` holds random projection helpers.
`johnson_lindenstrauss_min_dim` returns the smallest target dimension the
Johnson-Lindenstrauss lemma guarantees for `n_samples` points at distortion
`eps`, or `None` when `n_samples` is 0 or `eps` is outside `(0, 1)`.

## Full API

Run `cargo doc -p aprender-core --open` for the rendered rustdoc, or browse
[docs.rs/aprender](https://docs.rs/aprender) for the published version.
