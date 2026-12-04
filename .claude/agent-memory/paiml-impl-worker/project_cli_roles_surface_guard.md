---
name: cli-roles surface guard (apr-cli, PMAT-7512 S6)
description: where batuta_common::cli_roles lives, how role types convert back to Path/str, and what the surface guard RED looks like
metadata:
  type: project
---

`batuta_common::cli_roles` resolves to the in-tree `crates/aprender-common/src/cli_roles.rs` (workspace dep `batuta-common`), not a registry copy. Path roles (`InputFile`, `OutputPath`, `DirPath`, ...) expose `as_path()` and `into_path_buf()`; text roles (`FreeText`, `PromptText`) expose `as_str()` and `as_string()`. `cli_roles::strings(&[T])` turns a `Vec<FreeText>` into the `Vec<String>` a downstream `&[String]` wants.

`crates/apr-cli/src/lib.rs` re-exports the role types, and `commands_enum.rs` and `dispatch.rs` are `include!`d into lib.rs, so they need no own `use` lines.

**Why:** the surface guard reads role types from clap args; a raw `PathBuf`/`String` is an undeclared free-form arg. The RED on HEAD showed 7 failing surface tests (not only the mutant and the undeclared-args test), because the undeclared map-bundle args contaminate every scan.

**How to apply:** when a clap arg trips the guard, retype it to the matching role and convert at the consumer with the methods above. Do not edit the guard or its tests.
