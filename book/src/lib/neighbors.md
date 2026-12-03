# Module: `aprender::neighbors`

Public module of the `aprender-core` crate.

## Source

[`crates/aprender-core/src/neighbors.rs`](https://github.com/paiml/aprender/blob/main/crates/aprender-core/src/neighbors.rs) or directory.

## Example

```rust
use aprender::neighbors::KdTree;

let tree = KdTree::new(vec![vec![0.0, 0.0], vec![3.0, 4.0], vec![1.0, 0.0]]);

// The two nearest points as (index, Euclidean distance), nearest first.
assert_eq!(tree.query(&[0.0, 0.0], 2), vec![(0, 0.0), (2, 1.0)]);
```

## Module summary

`aprender::neighbors` provides exact nearest-neighbour search with a kd-tree.
`KdTree::new` panics if the points differ in dimension or hold a non-finite
coordinate. `KdTree::query` returns the `k` nearest points in ascending
distance, with ties broken by index, and panics if the query has a different
dimension from the points. Pass a finite query: the order for a `NaN` query is
unspecified.

## Full API

Run `cargo doc -p aprender-core --open` for the rendered rustdoc, or browse
[docs.rs/aprender](https://docs.rs/aprender) for the published version.
