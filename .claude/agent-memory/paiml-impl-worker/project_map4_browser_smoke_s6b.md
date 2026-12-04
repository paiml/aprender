---
name: map4 browser smoke fixture, page and lab script (PMAT-7512 S6b)
description: committed bundle fixture regen pattern, CASE/DONE page protocol, flip helpers, zsh env-assignment trap, node check from bash
metadata:
  type: project
---

Fixture `crates/aprender-viz/tests/map4_smoke/bundle/` (cells eager, notes lazy, 3 rows each) is
written by `bundle::store::store_tests::the_committed_smoke_fixture_is_reproducible`. Regenerate
only with `MAP4_FIXTURE_REGEN=1` on that test; without the env it only compares bytes and the file
count. The test lives under `bundle::store::store_tests::`, not `bundle::store_tests::`.

**Why:** the browser page and the lab script read the committed bytes; a silent writer change
must fail a native test, not a browser run.

**How to apply:** after any `BundleWriter` byte change, regen once, then run without the env var.

Page protocol (`tests/map4_smoke/index.html`): one module script, `window.fetch` wrapped before
`init` to fill `window.__netlog` with pathnames; each case emits `CASE <name> PASS|FAIL <detail>`
into `<pre id="result">`, then `DONE <n>`. `scripts/lab/map4_smoke.sh` `check_results` is closed:
any unexpected CASE, a duplicate, a missing name, or DONE != 8 is FAIL.

Flip helpers in the script: `flip_first_digest_digit` (sed on the first `"sha256": "<hex>` line,
which is cells because parts are name-sorted) and `flip_middle_byte` (od read, printf `%b` octal,
dd write-back). Both keep the file length or hex validity, so the refusal comes from the part check.

Traps:
- zsh does not word-split a `$VAR` that holds `env` assignments. Write the `env -u ... CARGO_TARGET_DIR=...`
  form inline in the Bash call, or the command is "not found" (exit 127).
- `node` in zsh is an nvm lazy shim that prints `_nvm_lazy_load` noise. Run `bash -c 'node --check FILE'`.
- `bashrs lint` on the lab script: 0 errors; SEC014 warnings on `cp` with repo-relative variables are accepted.

Template for the lab script: `scripts/lab/map2_smoke.sh` (kfocus build, wasm-bindgen cache match, probador serve, headless Chrome).
