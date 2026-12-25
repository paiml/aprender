# aprender-present-mvu

The Model-View-Update core of the Presentar UI framework, small enough for a WASM page: no dependencies by default.

Part of the [Aprender](https://github.com/paiml/aprender) monorepo.

- `MvuApp`: your application, with its messages, `update` and subscriptions.
- `MvuController`: the only place that passes messages on, in the order they came.
- `Subscription`: when the passing of time sends a message. The caller gives the time; the crate reads no clock.

```rust
use presentar_mvu::{MvuApp, MvuController, StateNode};

struct Counter(u32);

impl MvuApp for Counter {
    type Msg = u32;
    fn update(&mut self, add: u32) -> Vec<u32> {
        self.0 += add;
        Vec::new()
    }
    fn state_node(&self) -> StateNode {
        StateNode::Null
    }
}

let mut page = MvuController::new(Counter(1));
page.dispatch(2).unwrap();
assert_eq!((page.app().0, page.seq()), (3, 1));
```

## Features

| Feature | What it adds |
|---|---|
| `digest` | a BLAKE3 digest of the state after every message, for replay and comparison (`blake3`, `serde`) |

`aprender-present-core` re-exports these modules with `digest` on.

## Links

- [Monorepo](https://github.com/paiml/aprender)
- [Documentation](https://docs.rs/aprender-present-mvu)
