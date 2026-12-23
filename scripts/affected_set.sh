#!/usr/bin/env bash
# FLOW-010 E5: the diff -> the set of workspace packages whose tests it can change.
#
#   scripts/affected_set.sh [--filter] [--diff-from FILE] [BASE [HEAD]]
#
# Prints one package per line, or the single word ALL. With --filter it prints the
# nextest filterset instead (`package(a) | package(b)`, or `all()` for ALL).
# Fail-safe: anything this tool cannot place in a package is ALL.
#
# Consumed on the PR path by scripts/ci/pr_fast_plan.sh (ORDER 222), which NARROWS READERS to
# aprender-contracts (AFFECTED_READERS): pr-fast owes the changed crates and their reverse dependencies;
# workspace-test on push to main runs the tree-reader targets, not every test of each reader. The full READERS list therefore
# gates no PR, and scripts/check_affected_readers.sh stays the nightly LAB step.
#   crates/<pkg>/...        the package + its reverse-dependency closure (cargo metadata)
#   a CORE crate            ALL (its closure is the workspace; naming it would only hide that)
#   Cargo.toml of a crate   ALL (a manifest edit changes features/deps, which no path can bound)
#   ci/ (sections.yml, explicit-test-commands.d/, ...), Cargo.lock, root Cargo.toml, rust-toolchain.toml, .cargo/, .github/, Makefile,
#   any other path outside a crate            ALL
#   docs/, contracts/, evidence/, root *.md   READERS only (#6042): their run-time readers are all in READERS (evidence/ readers
#                           are also guarded in EVIDENCE_READERS and included even when READERS is narrowed). Exceptions, ALL:
#                           contracts binding.yaml, contracts model-families, the BUILD_CONTRACTS, BUILD_DOCS and BUILD_EVIDENCE files (nested too; compiled into a crate)
#   .claude/
#                           NO-READER list (#5809): the only run-time readers of these paths (grep of crates/**/*.rs: contracts-cli,
#                           orchestrate, core, mcp, apr-cli) are all in READERS, so the set is READERS alone. Alone or
#                           beside crate .rs files; any other path in the diff still decides ALL.
# Any non-.rs file under crates/<pkg>/ (README.md, *.json, *.toml, ...) is ALL: other crates' tests read them
# (aprender-core readme_contract.rs reads every crates/*/README.md; aprender-contracts reads aprender-serve/kernel-registry.json).
# An empty diff, or a diff git cannot compute (bad base: exit 128), is ALL: nothing was
# measured, so nothing may be skipped.
# git diff runs with --no-renames: a moved file is its old path AND its new path (a rename
# out of a crate would otherwise show only the destination and the source crate would be skipped).
# --diff-from reads the changed paths from FILE (tests). AFFECTED_META / AFFECTED_ROOT
# replace `cargo metadata` and the checkout root (tests; synthetic graphs).
set -euo pipefail
# CORE = ALL on touch. Reader edges are not in cargo metadata, so a crate whose source another crate reads at run time must be
# listed (aprender-quant: aprender-serve/capability.rs reads aprender-quant/src/ggml_type.rs). Any crates/*/build.rs is ALL:
# contracts/build_helper.rs reads crates/*/build.rs. apr-cli is NOT here: a .rs touch of apr-cli plans apr-cli, its reverse
# dependencies and APR_CLI_READERS (below); its manifest, build.rs and non-.rs files stay ALL (crates/* rule).
CORE="${AFFECTED_CORE:-aprender-core aprender-compute aprender-contracts aprender-quant}"
# APR_CLI_READERS = every crate whose run-time tests read apr-cli's files (readme_contract, spec_checklist_*, falsification_spec_v10_*),
# run its binary (cargo run -p apr-cli, CARGO_BIN_EXE_apr, Command::new("apr")) or name its target. Proven by check_affected_readers.sh
# (APR_CLI_PAT): RED on any such crate missing here. The root facade `aprender` depends on apr-cli, so it is also in the closure.
# Walkers too: a crate whose code walks or roots at crates/ (read_dir, join("crates"), build.rs scan) reads apr-cli's files without
# naming it. check_affected_readers.sh (WALK_ROOT_PAT) puts every such crate here: contracts-cli (kaizen, verify-bindings), ci-tools
# (spec sec6 per-crate read), decide (test-command crate read), present-cli (dev watch), qa-certify (root detection), serve (build.rs scan).
APR_CLI_READERS="${AFFECTED_APR_CLI_READERS:-aprender aprender-build-sha aprender-contracts aprender-core aprender-mcp aprender-orchestrate aprender-qa-runner aprender-serve aprender-contracts-cli aprender-ci-tools aprender-decide aprender-present-cli aprender-qa-certify}"
# READERS = crates whose tests read OTHER crates' files at run time (CARGO_MANIFEST_DIR/.., crates/, ../<crate>). CORE ones are ALL on touch, but that does not put them in a non-ALL set; every non-ALL set includes them, because the touched crate may be what they read. scripts/check_affected_readers.sh
# goes RED on a reader this list (or CORE) lacks.
READERS="${AFFECTED_READERS:-apr-cli apr-format aprender-bio aprender-build-sha aprender-cbtop aprender-cgp aprender-ci-tools aprender-compute aprender-compute-xtask aprender-contracts aprender-contracts-cli aprender-contracts-macros aprender-contrastive-data aprender-core aprender-data aprender-db aprender-decide aprender-distribute aprender-explain aprender-gpu aprender-graph aprender-mcp aprender-notebook aprender-orchestrate aprender-present-cli aprender-present-core aprender-present-layout aprender-present-lib aprender-present-terminal aprender-present-widgets aprender-present-yaml aprender-profile aprender-ptx-debug aprender-pv-grade aprender-qa-certify aprender-qa-cli aprender-qa-gen aprender-qa-report aprender-qa-runner aprender-quant aprender-rag aprender-rag-cli aprender-registry aprender-review-experiment aprender-rollup aprender-scene-ir aprender-serve aprender-shell aprender-simbake aprender-simulate aprender-simulate-webgl aprender-test-cli aprender-test-lib aprender-train aprender-train-bench aprender-train-common aprender-train-distill aprender-train-inspect aprender-train-lora aprender-train-protocol aprender-train-shell aprender-tsp aprender-update aprender-verify-ml aprender-viz aprender-viz-ttop aprender-zram aprender-zram-cli aprender-zram-generator}"
# EVIDENCE_READERS = crates whose Rust reads evidence/ at run/test time. check_affected_readers.sh
# goes RED on a crate reading evidence/ that this list lacks. Always added on evidence/* diffs even when READERS is narrowed.
EVIDENCE_READERS="${AFFECTED_EVIDENCE_READERS:-apr-cli aprender-ci-tools aprender-contracts aprender-contracts-cli aprender-core aprender-orchestrate aprender-pv-grade aprender-qa-cli aprender-review-experiment aprender-serve aprender-test-lib}"
[ -z "${AFFECTED_EVIDENCE_READERS+x}" ] || EVIDENCE_READERS="$AFFECTED_EVIDENCE_READERS"
filter=0 from="" bad=0 self_test=0
while [ $# -gt 0 ]; do
  case "$1" in
    --filter) filter=1; shift ;;
    --diff-from) [ $# -ge 2 ] || { bad=1; break; }; from="$2"; shift 2 ;;
    --self-test) self_test=1; shift ;;
    *) break ;;
  esac
done
if [ "$self_test" = 1 ]; then # case table: synthetic graph c(core) <- a <- b ; d standalone; r = reader
  t="$(mktemp -d)"; trap 'rm -rf -- "${t:?}"' EXIT; fail=0; rows=0
  pk() { printf '{"name":"%s","manifest_path":"/w/crates/%s/Cargo.toml","dependencies":[%s]}' "$1" "$1" "$2"; }
  dp() { printf '{"name":"%s"}' "$1"; }
  ddp() { printf '{"name":"%s","kind":"dev"}' "$1"; }
  printf '{"packages":[%s,%s,%s,%s,%s,%s,%s,%s,%s,%s]}' "$(pk c '')" "$(pk a "$(dp c)")" "$(pk b "$(dp a)")" "$(pk d '')" "$(pk f "$(ddp a)")" "$(pk g "$(dp f)")" "$(pk r '')" "$(pk apr-cli '')" "$(pk m "$(dp apr-cli)")" "$(pk y '')" > "$t/meta.json"
  check_row() { # label want got
    rows=$((rows + 1))
    [ "$3" = "$2" ] || { echo "FAIL $1: want [$2] got [$3]"; fail=1; }
  }
  row() { # name want paths...
    local name="$1" want="$2" got; shift 2; printf '%s\n' "$@" > "$t/diff"
    got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r bash "$0" --diff-from "$t/diff" | paste -sd' ')"
    check_row "$name" "$want" "$got"
  }
  : > "$t/diff"; got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w bash "$0" --diff-from "$t/diff")"
  check_row 'empty diff' ALL "$got"
  row 'closure plus reader (1-hop dev-dep f included, transitive g excluded)' 'a b f r' crates/a/src/lib.rs
  row 'leaf plus reader' 'b r' crates/b/src/lib.rs
  row 'standalone plus reader' 'd r' crates/d/src/x.rs
  row 'core crate is ALL' ALL crates/c/src/lib.rs
  row 'non-rs under crates is ALL' ALL crates/d/README.md
  row 'build.rs is ALL' ALL crates/d/build.rs
  row 'unplaced path is ALL' ALL scripts/foo.sh
  row 'docs is READERS only (#6042)' r docs/x.md
  printf 'evidence/crux/0.76.0/a.json\n' > "$t/diff"
  got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS=d bash "$0" --diff-from "$t/diff" | paste -sd' ')"
  check_row 'evidence is EVIDENCE_READERS + READERS' 'd r' "$got"
  got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS='' bash "$0" --diff-from "$t/diff" | paste -sd' ')"
  check_row 'blank EVIDENCE_READERS fails closed to ALL' ALL "$got"
  got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS='no-such' bash "$0" --diff-from "$t/diff" | paste -sd' ')"
  check_row 'stale EVIDENCE_READERS fails closed to ALL' ALL "$got"
  got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS='d no-such' bash "$0" --diff-from "$t/diff" | paste -sd' ')"
  check_row 'partially stale EVIDENCE_READERS fails closed to ALL' ALL "$got"
  # Fail-closed stage errors: sort failure and grep rc=2 must emit ALL (never masked by || true)
  mkdir -p "$t/fakebin"
  cat > "$t/fakebin/sort" <<'EOF'
#!/usr/bin/env bash
exit 2
EOF
  cat > "$t/fakebin/grep" <<'EOF'
#!/usr/bin/env bash
exit 2
EOF
  chmod +x "$t/fakebin/sort" "$t/fakebin/grep"
  got="$(PATH="$t/fakebin:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS=d bash "$0" --diff-from "$t/diff" 2>/dev/null | paste -sd' ')"
  check_row 'evidence grep/sort rc=2 fails closed to ALL' ALL "$got"
  mkdir -p "$t/fakesort"
  cp "$t/fakebin/sort" "$t/fakesort/sort"
  got="$(PATH="$t/fakesort:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS=d bash "$0" --diff-from "$t/diff" 2>/dev/null | paste -sd' ')"
  check_row 'evidence sort failure fails closed to ALL' ALL "$got"
  printf 'crates/d/src/x.rs\n' > "$t/diff"
  got="$(PATH="$t/fakesort:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r bash "$0" --diff-from "$t/diff" 2>/dev/null | paste -sd' ')"
  check_row 'touched sort failure fails closed to ALL' ALL "$got"
  got="$(PATH="$t/fakebin:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r bash "$0" --diff-from "$t/diff" 2>/dev/null | paste -sd' ')"
  check_row 'touched grep rc=2 fails closed to ALL' ALL "$got"
  # mixed diff: a no-reader docs path sets skipped=1, so only the touched-stage guard can make this ALL (a grep that fails ONLY on the touched call)
  mkdir -p "$t/fakegrep"
  cat > "$t/fakegrep/grep" <<EOF
#!/usr/bin/env bash
if [ "\$1" = -v ] && [ "\${2:-}" = '^\$' ]; then exit 2; fi
exec $(command -v grep) "\$@"
EOF
  chmod +x "$t/fakegrep/grep"
  printf 'docs/x.md\ncrates/d/src/x.rs\n' > "$t/diff"
  got="$(PATH="$t/fakegrep:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r bash "$0" --diff-from "$t/diff" 2>/dev/null | paste -sd' ')"
  check_row 'mixed docs+crate diff, touched grep rc=2 fails closed to ALL (not READERS-only)' ALL "$got"
  mkdir -p "$t/fakesort-mixed"
  cat > "$t/fakesort-mixed/sort" <<EOF
#!/usr/bin/env bash
if [ "\${1:-}" = -u ]; then exit 2; fi
exec $(command -v sort) "\$@"
EOF
  chmod +x "$t/fakesort-mixed/sort"
  got="$(PATH="$t/fakesort-mixed:$PATH" AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r bash "$0" --diff-from "$t/diff" 2>/dev/null | paste -sd' ')" || true
  check_row 'mixed docs+crate diff, touched sort rc=2 fails closed to ALL (not READERS-only)' ALL "$got"
  printf 'evidence/verbs/refusals.json\n' > "$t/diff"
  got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS=d bash "$0" --diff-from "$t/diff" | paste -sd' ')"
  check_row 'evidence build input is ALL' ALL "$got"
  printf 'evidence/sub/x.json\n' > "$t/diff"
  got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_EVIDENCE_READERS=d AFFECTED_BUILD_EVIDENCE='sub/x.json' bash "$0" --diff-from "$t/diff" | paste -sd' ')"
  check_row 'nested BUILD_EVIDENCE is ALL' ALL "$got"
  row 'ALL wins over a placed path' ALL crates/d/src/x.rs Cargo.lock
  printf 'crates/d/src/x.rs\nCargo.lock\n' > "$t/diff"
  check_row '--filter ALL is all()' 'all()' "$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w bash "$0" --filter --diff-from "$t/diff")"
  echo 'crates/d/src/x.rs' > "$t/diff"
  check_row '--filter set' 'package(d) | package(r)' "$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r bash "$0" --filter --diff-from "$t/diff")"
  # apr-cli: a .rs touch plans apr-cli, its reverse deps (m) and APR_CLI_READERS (y) only; READERS (r) join only with another crate or a no-reader path
  apr_row() { # name want paths...   (APR_CLI_READERS=y)
    local name="$1" want="$2" got; shift 2; printf '%s\n' "$@" > "$t/diff"
    got="$(AFFECTED_META="$t/meta.json" AFFECTED_ROOT=/w AFFECTED_CORE=c AFFECTED_READERS=r AFFECTED_APR_CLI_READERS=y bash "$0" --diff-from "$t/diff" | paste -sd' ')"
    check_row "$name" "$want" "$got"
  }
  apr_row 'apr-cli .rs = apr-cli + reverse dep + APR_CLI_READERS only' 'apr-cli m y' crates/apr-cli/src/main.rs
  apr_row 'apr-cli .rs + other crate also adds READERS' 'a apr-cli b f m r y' crates/apr-cli/src/main.rs crates/a/src/lib.rs
  apr_row 'apr-cli .rs + no-reader doc also adds READERS' 'apr-cli m r y' crates/apr-cli/src/main.rs docs/x.md
  apr_row 'apr-cli Cargo.toml is ALL' ALL crates/apr-cli/Cargo.toml
  apr_row 'apr-cli build.rs is ALL' ALL crates/apr-cli/build.rs
  apr_row 'apr-cli non-.rs is ALL' ALL crates/apr-cli/configs/aliases.yaml
  [ "$fail" -eq 0 ] && echo "ok: affected_set self-test ($rows rows)"; exit "$fail"
fi
emit() { # $@ = package names, or ALL
  if [ "${1:-}" = ALL ]; then [ "$filter" = 1 ] && echo 'all()' || echo ALL; return; fi
  if [ "$filter" = 1 ]; then printf '%s\n' "$@" | sed 's/.*/package(&)/' | paste -sd'|' | sed 's/|/ | /g'; else printf '%s\n' "$@"; fi
}
[ "$bad" = 0 ] || { emit ALL; exit 0; }   # --diff-from with no FILE
case "$from" in *..*) echo "affected_set: refusing a --diff-from with \"..\": $from" >&2; emit ALL; exit 0 ;; esac   # bashrs SEC010: refuse the path (never read it), fail closed with ALL
if [ -n "$from" ]; then files="$(cat "$from")" || files=""
else files="$(git diff --name-only --no-renames "${1:-origin/main}...${2:-HEAD}")" || files=""; fi
[ -n "$files" ] || { emit ALL; exit 0; }
if [ -n "${AFFECTED_META:-}" ]; then meta="$(cat "$AFFECTED_META")" || meta=""
else meta="$(cargo metadata --no-deps --format-version 1 --offline 2>/dev/null || cargo metadata --no-deps --format-version 1)" || meta=""; fi
root="${AFFECTED_ROOT:-$(git rev-parse --show-toplevel)}" || root=""
[ -n "$meta" ] && [ -n "$root" ] || { emit ALL; exit 0; }   # no metadata, no checkout root: nothing measured
dirs="$(jq -r --arg root "$root/" '.packages[] | [.name, (.manifest_path | sub($root;"") | sub("/?Cargo.toml$";""))] | @tsv' <<<"$meta")" || { emit ALL; exit 0; }
[ -n "$dirs" ] || { emit ALL; exit 0; }
# Root contracts/ files that build.rs or include_str!/include! turn into compiled code or constants (aprender-serve build.rs generates
# arch/tensor-name code from three of them; apr-cli and mcp embed others). A change reaches dependents of the compiling crate, so these are ALL.
# check_affected_readers.sh derives this list from the tree and is RED on a file it omits.
BUILD_CONTRACTS="${AFFECTED_BUILD_CONTRACTS:-apr-mcp-tool-schemas-v1.yaml apr-model-capability-v1.yaml apr-recipe-v1.yaml arch-constraints-v1.yaml architecture-requirements-v1.yaml kernel-fusion-v1.yaml kernel-registry-v1.yaml layer-parity-v1.yaml softmax-kernel-v1.yaml tensor-names-v1.yaml thinking-budgets-v1.yaml visual-theme-v1.yaml}"
# docs/ files embedded the same way (include_str!/include_bytes!, also nested ones): a change reaches the compiling crate's dependents, so ALL. Same RED guard.
BUILD_DOCS="${AFFECTED_BUILD_DOCS:-audits/prm-001/analysis-plan.md audits/prm-001/prereg.lock audits/rex-001/prereg.lock audits/review-corpus/prompts/v1.txt audits/review-corpus/test-manifest-v1.txt audits/rex-001/analysis-plan.md specifications/PRM-001-prometheus.md specifications/review-experiment-protocol.md}"
# evidence/ files embedded at compile time (include_str!/include_bytes!/build.rs): a change reaches the compiling crate's dependents, so ALL. Same RED guard.
BUILD_EVIDENCE="${AFFECTED_BUILD_EVIDENCE:-verbs/refusals.json}"
touched="" skipped=0 evidence=0 apr=0 other=0
while IFS= read -r f; do
  case "$f" in */*) ;; *.md) skipped=1; continue ;; esac   # root *.md: its run-time readers are in READERS
  case "$f" in contracts/*) case " $BUILD_CONTRACTS " in *" ${f#contracts/} "*) emit ALL; exit 0 ;; esac ;; esac
  case "$f" in docs/*) case " $BUILD_DOCS " in *" ${f#docs/} "*) emit ALL; exit 0 ;; esac ;; esac
  case "$f" in evidence/*) case " $BUILD_EVIDENCE " in *" ${f#evidence/} "*) emit ALL; exit 0 ;; esac ;; esac
  case "$f" in
    '') continue ;;
    contracts/binding.yaml | contracts/*/binding.yaml | contracts/model-families/* | contracts/*/model-families/*) emit ALL; exit 0 ;;   # build inputs of core/compute/contracts/simulate/train: their generated code reaches dependents
    contracts/* | docs/*) skipped=1; continue ;;   # #6042: run-time readers are in READERS
    evidence/*) skipped=1; evidence=1; continue ;;   # run-time readers are in EVIDENCE_READERS (and READERS); BUILD_EVIDENCE above is ALL
    .claude/*) skipped=1; continue ;;
    crates/*/build.rs) emit ALL; exit 0 ;;
    crates/*.rs) ;;
    crates/*) emit ALL; exit 0 ;;
  esac
  # longest manifest dir that prefixes the path
  pkg="$(awk -F'\t' -v f="$f" 'index(f, $2 "/") == 1 && length($2) > best { best = length($2); n = $1 } END { print n }' <<<"$dirs")"
  [ -n "$pkg" ] || { emit ALL; exit 0; }
  case " $CORE " in *" $pkg "*) emit ALL; exit 0 ;; esac
  if [ "$pkg" = apr-cli ]; then apr=1; else other=1; fi
  touched="$touched"$'\n'"$pkg"
done <<<"$files"
if [ -n "$touched" ]; then
  t_rc=0
  touched="$(grep -v '^$' <<<"$touched")" || t_rc=$?
  [ "$t_rc" -le 1 ] || { emit ALL; exit 0; }
  if [ -n "$touched" ]; then
    touched="$(sort -u <<<"$touched")" || { emit ALL; exit 0; }
  fi
fi
[ -n "$touched" ] || [ "$skipped" = 1 ] || { emit ALL; exit 0; }   # nothing placed in a package and nothing on the no-reader list: nothing may be skipped
rd="$READERS"
if [ "$apr" = 1 ]; then # an apr-cli touch needs only its own readers; READERS too when another crate or a no-reader path is in the diff
  if [ "$other" = 0 ] && [ "$skipped" = 0 ]; then rd="$APR_CLI_READERS"; else rd="$READERS $APR_CLI_READERS"; fi
fi
if [ "$evidence" = 1 ]; then
  ev_lines="$(tr '[:space:]' '\n' <<<"$EVIDENCE_READERS")" || { emit ALL; exit 0; }
  ev_rc=0
  ev="$(grep -v '^$' <<<"$ev_lines")" || ev_rc=$?
  [ "$ev_rc" -le 1 ] || { emit ALL; exit 0; }
  [ -n "$ev" ] || { emit ALL; exit 0; }
  ev="$(sort -u <<<"$ev")" || { emit ALL; exit 0; }
  [ -n "$ev" ] || { emit ALL; exit 0; }
  ev_json="$(jq -Rs 'split("\n") | map(select(. != ""))' <<<"$ev")" || { emit ALL; exit 0; }
  ev_ok="$(jq -r --argjson ev "$ev_json" '
    (.packages | map(.name)) as $m
    | if (($ev | length) > 0) and ((($ev - $m) | length) == 0) then "OK" else "BAD" end' <<<"$meta")" || { emit ALL; exit 0; }
  [ "$ev_ok" = OK ] || { emit ALL; exit 0; }
  ev_line="$(paste -sd' ' <<<"$ev")" || { emit ALL; exit 0; }
  rd="$rd $ev_line"
fi
# The closure, then aprender-core: its falsification_spec_v10 test scans every crate's src, so ANY non-ALL set includes it (and the READERS).
# Cargo never propagates dev-dependencies transitively: if B dev-depends on A, only B's tests/examples/benches
# depend on A, never B's library. Expand normal+build edges transitively, then add 1-hop dev-dependents.
res="$(jq -r --argjson t "$(printf '%s\n' "$touched" | jq -R . | jq -s .)" --arg rd "$rd" '
  (.packages | map({
    name,
    norm: [.dependencies[] | select(.kind != "dev") | .name],
    dev: [.dependencies[] | select(.kind == "dev") | .name]
  })) as $p
  | def grow($s): ($s + [$p|.[] | select(any(.norm[]; . as $d | $s | index($d))) | .name] | unique);
    (.packages | map(.name)) as $m
    | ($t | until(grow(.) == .; grow(.))) as $c
    | ($c + [$p|.[] | select(any(.dev[]; . as $d | $c | index($d))) | .name] + ($rd | split(" ")) | unique)
    | .[] | select(. as $n | $m | index($n))' <<<"$meta")" || { emit ALL; exit 0; }
[ -n "$res" ] || { emit ALL; exit 0; }
mapfile -t out <<<"$res"
emit "${out[@]}"
