#!/usr/bin/env bash
# check_tree_reader_tests.sh — the test targets that READ THE TREE (BSE-17,
# PMAT-1077, PMAT-3120): derived from the sources, never hand-listed.
#
# WHY. On 2026-09-07 both of PR #3039's workspace-test reds came from Rust
# tests that read files outside any crate: aprender-contracts' baseline reader
# (a lib unit test reading scripts/contract_test_binding_baseline.txt) and
# aprender-core's readme_contract.rs (reading README.md). Neither PR touched
# those crates. A quick test tier selected by touched crate alone would have
# run nothing and passed. So the quick tier always runs these targets, and the
# set is DERIVED here from an oracle over the test sources on every run, with no
# committed registry to diff against — a hand-kept list is the two-lists defect
# (bashrs#266's root cause). A discovery that fails is RED, never a short list.
#
# GRANULARITY (PMAT-3120, measured: issue #3120). Naming the CRATE when one
# test FILE in it reads the tree cost 88.08 % of ALL test-seconds — the 18
# whole `--lib` crates were the entire PR-tier bill, not the touched-crate
# expansion (~0.26 %). So a lib row now names the MODULE that holds the
# reader: `crate<TAB>--lib<TAB>module::path`. Mapping, from the file path:
#   src/a/b.rs      -> a::b        src/a/mod.rs -> a
#   src/lib.rs      -> <root>      (the crate root module)
#   an include!()-pulled file -> the module of the INCLUDING file (resolved by
#   scanning the crate for `include!("…/<file>")` and for `#[path = "…"] mod N;`)
# A file that no `mod <leaf>;` declares and that nothing includes is
# UNRESOLVABLE: the row falls back to the whole crate (`crate<TAB>--lib`) and a
# `WARN unresolved-include` line goes to stderr — a silent fallback would put
# the 88 % bill back without anyone noticing. Integration rows are unchanged
# (`crate<TAB>--test<TAB>name`), as are bin-only crates (`crate<TAB>--bins`).
#
# ORACLE. A test target reads the tree when its source names a path INTO the
# repository or resolves one from the manifest dir:
#   "scripts/  "docs/  "README  "contracts/  "../../  "../..
#   CARGO_MANIFEST_DIR  workspace_root(  project_root(
#   workspace_path_or_skip!(  workspace_file_or_skip!(   (#4175: the shared macro
#   hides the manifest-dir walk, and a relative path like "configs/x.yaml" names
#   none of the prefixes above, so a caller moved onto it would drop out silently)
# Integration targets: crates/<c>/tests/<t>.rs -> `<c> --test <t>`.
# Lib targets: any crates/<c>/src/**/*.rs that contains `#[cfg(test)]` AND the
# oracle -> `<c> --lib <module>`. Fixture-only readers (tests/fixtures/...) are
# not excluded: an extra target costs seconds, a missing one costs a red main.
#
# Usage:
#   scripts/check_tree_reader_tests.sh            # vacuity + unwired ledger; exit 1 on drift
#   scripts/check_tree_reader_tests.sh --print    # print the derived set (wired half) — the quick tier's list
#   scripts/check_tree_reader_tests.sh --derive [ROOT]        # the raw derived set
#   scripts/check_tree_reader_tests.sh --check-derived [ROOT] # the derived set is non-empty
#   scripts/check_tree_reader_tests.sh --update   # rewrite the unwired ledger
#   scripts/check_tree_reader_tests.sh --self-test
# There is NO second list: the wired set is derived from the sources on every run.
set -euo pipefail

ORACLE=${ORACLE:-'"scripts/|"docs/|"README|"contracts/|"\.\./\.\./|"\.\./\.\.|CARGO_MANIFEST_DIR|workspace_root\(|project_root\(|workspace_(path|file)_or_skip!\('}
export ORACLE

# The three mutation switches the --self-test falsifier rows need. They are read
# from the environment ONLY under --self-test: a mutation that a CI run could
# turn on from outside is a hole, not a falsifier.
MUTATE_NO_INCLUDE=0
MUTATE_FLAT=0
MUTATE_NO_2018=0
if [ "${TREE_READER_SELF_TEST:-0}" = 1 ]; then
    MUTATE_NO_INCLUDE=${TREE_READER_MUTATE_NO_INCLUDE:-0}
    MUTATE_FLAT=${TREE_READER_MUTATE_FLAT:-0}
    MUTATE_NO_2018=${TREE_READER_MUTATE_NO_2018:-0}
fi

INDEX_DIR=""

index_of() { # index_of <root> <crate> -> path of that crate's module index (built once)
    local root=$1 c=$2 src="$root/crates/$2/src" idx="$INDEX_DIR/$2.idx" rc=0
    [ -f "$idx" ] && { printf '%s\n' "$idx"; return 0; }
    : > "$idx"
    # ONE grep per crate: every `mod NAME;` declaration (with the DIRECTORY that
    # may own it), every include!() target and every #[path = "…"] attribute,
    # both resolved to a repo path. Per-reader greps over a crate the size of
    # aprender-serve cost minutes; this costs one pass.
    # Fail closed: grep 1 = no declaration (legitimate), 2+ = error. An error leaves
    # no index, and the cache file is removed so a later call cannot read a partial one.
    if [ -d "$src" ]; then
        local raw="$INDEX_DIR/$2.raw"
        grep -rn --include='*.rs' -E 'include!\(|#\[path[[:space:]]*=|mod[[:space:]]+[A-Za-z0-9_]+[[:space:]]*;' "$src" > "$raw" || rc=$?
        if [ "$rc" -gt 1 ]; then
            printf 'FAIL  discovery producer failed (rc=%s): grep for module declarations under %s — no partial list\n' "$rc" "$src" >&2
            rm -f "$idx"; return 2
        fi
        awk -v OFS='\t' '
            function dirof(p,   d) { d = p; if (sub(/\/[^\/]*$/, "", d)) return d; return "." }
            function resolve(dir, rel,   parts, n, i, stack, m, out, abs) {
                abs = (substr(dir, 1, 1) == "/")
                n = split(dir "/" rel, parts, "/"); m = 0
                for (i = 1; i <= n; i++) {
                    if (parts[i] == "" || parts[i] == ".") continue
                    if (parts[i] == "..") { if (m > 0) m--; continue }
                    stack[++m] = parts[i]
                }
                out = ""
                for (i = 1; i <= m; i++) out = out (i > 1 ? "/" : "") stack[i]
                return (abs ? "/" : "") out
            }
            { i = index($0, ":"); file = substr($0, 1, i - 1); rest = substr($0, i + 1)
              j = index(rest, ":"); ln = substr(rest, 1, j - 1) + 0; txt = substr(rest, j + 1)
              sub(/^\.\//, "", file)
              # A COMMENT is not a declaration. The fixture crate proves this row
              # is load-bearing: its doc comments say "no `mod mystery;` declares
              # this file", and without this skip that prose WAS the declaration —
              # the first fixture run resolved both unresolvable files from prose.
              trimmed = txt; sub(/^[[:space:]]+/, "", trimmed)
              if (trimmed ~ /^(\/\/|\/\*|\*)/) next
              rel = ""
              if (match(txt, /"[^"]*\.rs"/)) rel = substr(txt, RSTART + 1, RLENGTH - 2)
              if (txt ~ /include!\(/ && rel != "") print "inc", resolve(dirof(file), rel), file
              if (txt ~ /#\[path[[:space:]]*=/ && rel != "") { pend[file] = resolve(dirof(file), rel); pline[file] = ln }
              if (match(txt, /mod[[:space:]]+[A-Za-z0-9_]+[[:space:]]*;/)) {
                  name = substr(txt, RSTART, RLENGTH); sub(/^mod[[:space:]]+/, "", name); sub(/[[:space:]]*;$/, "", name)
                  if (file in pend && ln - pline[file] <= 3) { print "path", pend[file], file, name; delete pend[file] }
                  else print "mod", name, file, dirof(file)
              } }' "$raw" >> "$idx" || { printf 'FAIL  discovery producer failed: awk over the module declarations under %s — no partial list\n' "$src" >&2; rm -f "$idx"; return 2; }
    fi
    printf '%s\n' "$idx"
}

module_of() { # module_of <root> <crate> <file> [depth] -> the module path; rc 1 = unresolvable
    local root=$1 c=$2 f=$3 depth=${4:-0} rel base leaf cand idx owner site name parent fn sib
    if [ "$depth" -gt 4 ]; then
        printf 'WARN unresolved-include %s: include!() chain deeper than 4 hops — falling back to the whole crate (%s --lib)\n' "$f" "$c" >&2
        return 1
    fi
    fn=${f#./}
    rel=${fn#*"/crates/$c/src/"}
    rel=${rel#"crates/$c/src/"}
    case "$rel" in lib.rs | main.rs) printf '<root>\n'; return 0 ;; esac
    base=${rel##*/}
    # The DIRECTORY whose files may declare this module: `mod b;` for src/a/b.rs
    # must live in src/a/ (src/a/mod.rs or a file include!()-spliced into it, a
    # pattern this repo uses everywhere); for src/a/mod.rs it must live in src/.
    # A crate-wide name match is too loose: `mod tests;` exists in dozens of
    # directories, and matching it resolved aprender-serve's src/cli/tests.rs to
    # `cli::tests` when the real path is `cli::cli_tests` (#[path]) — a filterset
    # atom matching ZERO tests, the silent-miss defect this ticket exists to kill.
    if [ "$base" = "mod.rs" ]; then
        cand=${rel%/mod.rs}; cand=${cand//\//::}; owner=${fn%/*}; owner=${owner%/*}
    else
        cand=${rel%.rs}; cand=${cand//\//::}; owner=${fn%/*}
    fi
    leaf=${cand##*::}
    if [ "$MUTATE_FLAT" = 1 ]; then cand=$leaf; fi
    # rc 2 = a producer failed (no index, or awk over it): never read as "unresolvable".
    idx=$(index_of "$root" "$c") || return 2
    # ...or in the 2018-layout sibling FILE: `mod b;` for src/a/b.rs may live in
    # src/a.rs (no src/a/mod.rs). Missing it sent aprender-contracts'
    # ontology/extract/json/github.rs (declared in json.rs) to the whole-crate
    # fallback, which then won over every module row of that crate.
    sib="$owner.rs"
    if [ "$MUTATE_NO_2018" = 1 ]; then sib=""; fi
    # awk exit: 0 found, 1 not found, 2+ error. Only 0 and 1 are answers.
    arc=0
    awk -F'\t' -v n="$leaf" -v d="$owner" -v s="$sib" '$1 == "mod" && $2 == n && ($4 == d || $3 == s) { found = 1 } END { exit !found }' "$idx" || arc=$?
    if [ "$arc" -eq 0 ]; then printf '%s\n' "$cand"; return 0; fi
    if [ "$arc" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): awk over the module index for %s — no partial list\n' "$arc" "$f" >&2; return 2; fi
    if [ "$MUTATE_NO_INCLUDE" != 1 ]; then
        # `include!("…")` resolving to this file — its tests live in the INCLUDER's module.
        site=$(awk -F'\t' -v p="$fn" '$1 == "inc" && $2 == p { print $3; exit }' "$idx") || return 2
        if [ -n "$site" ] && [ "$site" != "$fn" ]; then module_of "$root" "$c" "$site" "$((depth + 1))"; return $?; fi
        # `#[path = "…"] mod NAME;` — a module of the DECLARING file, named NAME.
        site=$(awk -F'\t' -v p="$fn" '$1 == "path" && $2 == p { print $3; exit }' "$idx") || return 2
        name=$(awk -F'\t' -v p="$fn" '$1 == "path" && $2 == p { print $4; exit }' "$idx") || return 2
        if [ -n "$site" ] && [ -n "$name" ] && [ "$site" != "$fn" ]; then
            parent=$(module_of "$root" "$c" "$site" "$((depth + 1))") || return $?
            if [ "$parent" = "<root>" ]; then printf '%s\n' "$name"; else printf '%s::%s\n' "$parent" "$name"; fi
            return 0
        fi
    fi
    printf 'WARN unresolved-include %s: no `mod %s;` in %s/ declares it and no include!()/#[path] resolves to it — falling back to the whole crate (%s --lib)\n' "$f" "$leaf" "$owner" "$c" >&2
    return 1
}

pkg_name_of() { # pkg_name_of <root> <dir> -> Cargo [package] name (falls back to <dir> when Cargo.toml is absent or has none)
    local toml="$1/crates/$2/Cargo.toml" cache="$INDEX_DIR/$2.pkg" p="" rc=0
    if [ -f "$cache" ]; then cat "$cache"; return 0; fi
    if [ -f "$toml" ]; then
        p=$(awk '
            /^[[:space:]]*\[/ { in_pkg = ($0 ~ /^[[:space:]]*\[package\][[:space:]]*(#.*)?$/); next }
            in_pkg && /^[[:space:]]*name[[:space:]]*=/ {
                sub(/^[^=]*=[[:space:]]*/, "")
                if ($0 ~ /^"[^"]+"/) { sub(/^"/, ""); sub(/".*$/, ""); print; exit }
                if ($0 ~ /^\047[^\047]+\047/) { sub(/^\047/, ""); sub(/\047.*$/, ""); print; exit }
            }
        ' "$toml") || rc=$?
        if [ "$rc" -gt 0 ]; then
            printf 'FAIL  discovery producer failed (rc=%s): awk over %s — no partial list\n' "$rc" "$toml" >&2
            return 2
        fi
    fi
    [ -n "$p" ] || p=$2
    printf '%s\n' "$p" > "$cache"
    printf '%s\n' "$p"
}

derive() { # derive <repo root> -> sorted rows: crate\t--test\tname | crate\t--lib[\tmodule] | crate\t--bins
    # FAIL-CLOSED. Every discovery producer writes to a file and ITS exit status decides.
    # A `done < <(find | xargs grep)` discards that status: with a failing find the
    # lib/bins readers vanished and rc was 0 (70 rows where 226 were derived). Here:
    # grep 0 = matched, 1 = no match (legitimate), 2+ = error; find: any nonzero is an
    # error. On any error: a named message, rc 1, and NO rows (rows go out only at the end).
    local root=$1 f c p m rc t mrc
    local -a sdirs=() tfiles=() srcs=() hits=() tests=()
    INDEX_DIR=$(mktemp -d "${TMPDIR:-/tmp}/tree-reader-idx.XXXXXX")
    trap 'rm -rf "${INDEX_DIR:?}"' RETURN
    # A glob that matches NOTHING is an empty tree (vacuity, reported by check_derived),
    # not an error: nullglob makes it an empty array, never the literal pattern.
    shopt -s nullglob
    sdirs=("$root"/crates/*/src)
    tfiles=("$root"/crates/*/tests/*.rs)
    shopt -u nullglob
    : > "$INDEX_DIR/tests.nul"
    if [ "${#tfiles[@]}" -gt 0 ]; then
        rc=0; grep -lZE -- "$ORACLE" "${tfiles[@]}" > "$INDEX_DIR/tests.nul" || rc=$?
        if [ "$rc" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): grep over crates/*/tests under %s — no partial list\n' "$rc" "$root" >&2; return 1; fi
    fi
    : > "$INDEX_DIR/src.nul"
    if [ "${#sdirs[@]}" -gt 0 ] && ! find "${sdirs[@]}" -name '*.rs' -print0 > "$INDEX_DIR/src.nul"; then
        printf 'FAIL  discovery producer failed: find over crates/*/src under %s — no partial list\n' "$root" >&2; return 1
    fi
    # #5427: ONE grep over all the candidates, not one fork per file (the per-file pair was
    # 42 s of system time per call; ci_test_tier.sh calls this once per tier decision).
    # The same files are selected: a file is kept iff it matches ORACLE (tests/) or both
    # `#[cfg(test)]` and ORACLE (src/); module_of still decides each src file's module.
    mapfile -d '' -t srcs < "$INDEX_DIR/src.nul"
    : > "$INDEX_DIR/hits.nul"
    if [ "${#srcs[@]}" -gt 0 ]; then
        rc=0; grep -lZ -- '#\[cfg(test)\]' "${srcs[@]}" > "$INDEX_DIR/cfg.nul" || rc=$?
        if [ "$rc" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): grep for cfg(test) under %s — no partial list\n' "$rc" "$root" >&2; return 1; fi
        mapfile -d '' -t srcs < "$INDEX_DIR/cfg.nul"
        if [ "${#srcs[@]}" -gt 0 ]; then
            rc=0; grep -lZE -- "$ORACLE" "${srcs[@]}" > "$INDEX_DIR/hits.nul" || rc=$?
            if [ "$rc" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): grep for ORACLE over cfg(test) files under %s — no partial list\n' "$rc" "$root" >&2; return 1; fi
        fi
    fi
    {
        mapfile -d '' -t tests < "$INDEX_DIR/tests.nul"
        for f in ${tests[@]+"${tests[@]}"}; do
            [ -f "$f" ] || continue
            # parameter expansion, not 4 forks per file: crates/<c>/tests/<t>.rs -> c, t
            c=${f%/*}; c=${c%/*}; c=${c##*/}; t=${f##*/}; t=${t%.rs}
            p=$(pkg_name_of "$root" "$c") || return 1
            printf '%s\t--test\t%s\n' "$p" "$t"
        done
        mapfile -d '' -t hits < "$INDEX_DIR/hits.nul"
        for f in ${hits[@]+"${hits[@]}"}; do
            c=${f#"$root"/crates/}; c=${c%%/*}
            p=$(pkg_name_of "$root" "$c") || return 1
            # `--lib` on a crate with NO library target is a hard error, never a
            # passable gate: `error: no library targets found in package X`.
            # aprender-compute-xtask is bin-only and its src carries a cfg(test)
            # reader, so the first quick-tier trial died on it (2026-09-07).
            # cohete shipped this exact shape as a pre-push hook and every push
            # then used --no-verify. The target follows the crate.
            if [ ! -f "$root/crates/$c/src/lib.rs" ]; then
                printf '%s\t--bins\n' "$p"
            else
                # rc 1 = unresolvable (the whole-crate fallback, already WARNed); rc 2+ = a
                # producer failed, and that is an error, never a fallback row.
                mrc=0; m=$(module_of "$root" "$c" "$f") || mrc=$?
                if [ "$mrc" -gt 1 ]; then printf 'FAIL  discovery producer failed: module path of %s — no partial list\n' "$f" >&2; return 1; fi
                if [ "$mrc" -eq 0 ]; then printf '%s\t--lib\t%s\n' "$p" "$m"
                else printf '%s\t--lib\n' "$p"; fi
            fi
        done
    } > "$INDEX_DIR/rows" || return 1
    LC_ALL=C sort -u "$INDEX_DIR/rows" || { printf 'FAIL  discovery producer failed: sort of the derived rows\n' >&2; return 1; }
}


# WIRED vs UNWIRED (BSE-17, measured 2026-09-07).
#
# A tree-reader target belongs in the QUICK TIER only if CI runs it somewhere.
# The first run of this tier ran `apr-cli --test pixel_regression`, which NO
# workflow runs and which fails on main (4 of 6 pixel tests red, golden
# snapshots that no lane has compared in months). A quick tier stricter than
# the full tier is a gate that cannot pass, and this repository has one of
# those on the record already (cohete's pre-push).
#
# So the derived set is SPLIT by an oracle, never a hand list:
#   * `--lib`  — wired: the full tier runs `cargo nextest run --workspace --lib`
#                and the excluded crates have their own named steps.
#   * `--test NAME` — wired iff some file under .github/workflows/ or
#                ci/sections.yml (#4433: the job bodies ci.yml's fat jobs run) names
#                `--test NAME`.
# Unwired targets go to the ledger below and are NOT in the quick tier. The
# ledger is shrink-only in the sense that matters: a new unwired reader FAILS
# (write the test into a lane, or ledger it deliberately), and a ledger line
# that has since been wired FAILS too (delete it). "Reads the tree and nothing
# runs it" is itself a finding — 36 of 80 targets on the day this was written.
UNWIRED_LEDGER_DEFAULT="scripts/tree_reader_unwired_baseline.txt"

# full_tier_excludes ROOT -- the crates the full tier's `--workspace --lib` run
# EXCLUDES (gpu, cuda-edge, compute: they need hardware or their own step).
# Read from the workflow, never restated: a lib target of an excluded crate is
# not wired by `--workspace --lib`, and the first quick-tier run would have
# tested aprender-gpu --lib on a CPU runner had this not been derived.
full_tier_excludes() { # full_tier_excludes <root> -> one crate per line. rc 2 = a producer failed
    local root=$1 p line excl rc=0
    local -a paths=()
    for p in "$root"/.github/workflows/ "$root"/ci/sections.yml; do
        [ -e "$p" ] && paths+=("$p")
    done
    # A tree with no workflow at all has no excludes: an empty tree, not an error.
    [ "${#paths[@]}" -gt 0 ] || return 0
    # grep 0 = matched, 1 = no match (legitimate), 2+ = error. The status is the grep's,
    # captured, never a pipeline's: a failed grep must not read as "no excludes".
    rc=0; line=$(grep -rhoE 'nextest run --profile ci --workspace --lib( --exclude [a-z0-9-]+)+' "${paths[@]}") || rc=$?
    if [ "$rc" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): grep for the full-tier excludes under %s — no partial list\n' "$rc" "$root" >&2; return 2; fi
    # head has its own status: a failed head must not read as "no excludes".
    rc=0; line=$(head -n 1 <<< "$line") || rc=$?
    if [ "$rc" -gt 0 ]; then printf 'FAIL  discovery producer failed (rc=%s): head over the full-tier line under %s — no partial list\n' "$rc" "$root" >&2; return 2; fi
    [ -n "$line" ] || return 0
    rc=0; excl=$(grep -oE -- '--exclude [a-z0-9-]+' <<< "$line") || rc=$?
    if [ "$rc" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): grep for the exclude names under %s — no partial list\n' "$rc" "$root" >&2; return 2; fi
    awk '{ print $2 }' <<< "$excl" || { printf 'FAIL  discovery producer failed: awk over the exclude names under %s — no partial list\n' "$root" >&2; return 2; }
}

# names_test ROOT NAME -- rc 0 when a lane names `--test NAME`: any file under
# .github/workflows/, OR a fragment under ci/explicit-test-commands.d/, which
# workspace-test's "Integration tests" step executes one file per command
# (PMAT-3313: that list used to be one ci.yml line). Reading only the workflows
# after the move would call all 39 of its commands unwired. grep -q exits 0 on a
# match even if the directory is absent.
#
# #4329: the match is WHOLE-WORD and PER-PACKAGE, on one line. The old unanchored
# `grep -F -- "--test integration"` matched `--test integration_test` of ANOTHER
# crate, so `aprender-cgp --test integration` read as wired while no lane ran it.
# A line wires CRATE NAME only if it names `-p CRATE` (or `--package CRATE`) AND
# `--test NAME`, each ending at a non-name character. $3 (CRATE) is required.
names_lines() { # names_lines ROOT -> the lane lines that name --test. rc 2 = a producer failed
    local root=$1 f joined filtered rc=0
    local -a files=()
    for f in "$root"/ci/explicit-test-commands.d/*.cmd "$root"/.github/workflows/* "$root"/ci/sections.yml; do
        [ -f "$f" ] && files+=("$f")
    done
    [ "${#files[@]}" -gt 0 ] || return 0
    # A command continued with a trailing `\` is ONE line (ci.yml's `-p aprender-core \`
    # then `--test falsification_spec_v10_tests`), so continuations are joined first.
    # FNR == 1 resets the join per file, as the old per-file awk did. awk's status decides.
    joined=$(awk 'FNR == 1 { buf = "" } /\\$/ { sub(/\\$/, " "); buf = buf $0; next } { print buf $0; buf = "" }' "${files[@]}") \
        || { printf 'FAIL  discovery producer failed: awk over the lane files under %s — no partial list\n' "$root" >&2; return 2; }
    filtered=$(grep -E -- '--test' <<< "$joined") || rc=$?
    if [ "$rc" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): grep for --test over the lane files under %s — no partial list\n' "$rc" "$root" >&2; return 2; fi
    printf '%s\n' "$filtered"
}

names_test() { # names_test ROOT NAME CRATE -> rc 0 wired, 1 not wired, 2 a producer failed
    local e='([^A-Za-z0-9_-]|$)' pk ts rc=0 lines r=0
    pk="(^|[[:space:]])(-p|--package)[[:space:]=]+$3$e"
    ts="(^|[[:space:]])--test[[:space:]=]+$2$e"
    # The lane lines are read ONCE per root (a per-target re-read cost +10 s a pass).
    # The status is cached with them: a failed read stays failed for every target.
    if [ "${NT_ROOT:-}" != "$1" ]; then
        NT_ROOT=$1; NT_RC=0; NT_LINES=""
        NT_LINES=$(names_lines "$1") || NT_RC=$?
    fi
    [ "$NT_RC" -eq 0 ] || return 2
    # A here-string, never `{ grep ...; } | grep -q`: under pipefail the producer's
    # SIGPIPE after grep -q's first match fails the pipeline (the class in wired_targets).
    lines=$(grep -E -- "$ts" <<< "$NT_LINES") || rc=$?
    if [ "$rc" -gt 1 ]; then return 2; fi
    grep -qE -- "$pk" <<< "$lines" || r=$?
    return "$r"
}

wired_targets() { # wired_targets <root> -- the derived set, wired half only. rc 1 = a producer failed
    local root=$1 ex c kind name rows nt line out=""
    # A status-carrying capture, never `derive | while`: that pipeline's status is the
    # loop's, so a failed derivation looked like a shorter list. derive names the producer.
    ex=$(full_tier_excludes "$root") || return 1
    rows=$(derive "$root") || return 1
    while IFS=$'\t' read -r c kind name; do
        [ -n "$c" ] || continue
        if [ "$kind" = "--lib" ] || [ "$kind" = "--bins" ]; then
            # excluded from --workspace --lib by the full tier (hardware, own step)?
            # A case match, not a grep: no producer to fail, and no printf piped into grep -q
            # SIGPIPE under pipefail (run 34634920736, aprender-gpu not skipped on CI).
            case $'\n'"$ex"$'\n' in *$'\n'"$c"$'\n'*) continue ;; esac
            if [ -n "$name" ]; then printf -v line '%s\t%s\t%s' "$c" "$kind" "$name"
            else printf -v line '%s\t%s' "$c" "$kind"; fi
            out+="$line"$'\n'
        else
            nt=0; names_test "$root" "$name" "$c" || nt=$?
            if [ "$nt" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): the lane-wiring read for %s under %s — no partial list\n' "$nt" "$name" "$root" >&2; return 1; fi
            if [ "$nt" -eq 0 ]; then out+="$c"$'\t--test\t'"$name"$'\n'; fi
        fi
    done <<< "$rows"
    # Self-test only: a wired_targets that emits its rows AND then fails. The caller
    # must read that as RED (rc 1), never as a shorter list that passes.
    if [ "${TREE_READER_SELF_TEST:-}" = 1 ] && [ "${TREE_READER_MUTATE_WIRED_PARTIAL:-}" = 1 ]; then
        printf 'FAIL  discovery producer failed (self-test mutant): wired_targets returned rc 1 after its rows\n' >&2
        printf '%s' "$out"
        return 1
    fi
    printf '%s' "$out"
}

unwired_targets() { # unwired_targets <root> -- reads the tree, no lane runs it. rc 1 = a producer failed
    local root=$1 c kind name rows nt out=""
    rows=$(derive "$root") || return 1
    while IFS=$'\t' read -r c kind name; do
        [ -n "$c" ] || continue
        [ "$kind" = "--test" ] || continue
        nt=0; names_test "$root" "$name" "$c" || nt=$?
        if [ "$nt" -gt 1 ]; then printf 'FAIL  discovery producer failed (rc=%s): the lane-wiring read for %s under %s — no partial list\n' "$nt" "$name" "$root" >&2; return 1; fi
        if [ "$nt" -eq 1 ]; then out+="$c"$'\t--test\t'"$name"$'\n'; fi
    done <<< "$rows"
    printf '%s' "$out"
}

check_unwired() { # check_unwired <root> <ledger> -> 0 same, 1 drift or a failed producer, 2 env
    local root=$1 ledger=$2 want have
    [ -f "$ledger" ] || { printf 'ENV   %s missing — run --update to derive it\n' "$ledger"; return 2; }
    want=$(unwired_targets "$root") || { printf 'FAIL  the unwired derivation failed under %s — no verdict from a partial list\n' "$root"; return 1; }
    have=$(registry_body "$ledger") || { printf 'FAIL  %s could not be read — no verdict\n' "$ledger"; return 1; }
    if [ "$want" != "$have" ]; then
        printf 'FAIL  %s drifted (<: ledgered but now wired — delete the line, >: new unwired tree-reader — wire it into a lane or ledger it):\n' "$ledger"
        diff <(printf '%s\n' "$have") <(printf '%s\n' "$want") | grep '^[<>]' | sed 's/^/        /' | head -30
        return 1
    fi
    printf 'PASS  %s: %s tree-reader target(s) that no workflow runs\n' "$ledger" "$(printf '%s\n' "$want" | grep -c .)"
}

# A comments-only registry makes `grep -v` exit 1; that is an empty body, not an error
# (the old `|| true` hid that AND an unreadable ledger, so both read as "no entries").
registry_body() { # registry_body LEDGER -> its entries, sorted. rc 2 = the ledger could not be read
    local body rc=0
    # grep 1 = no entry left (a comments-only ledger, legitimate); 2+ = unreadable.
    body=$(grep -vE '^(#|[[:space:]]*$)' "$1") || rc=$?
    [ "$rc" -le 1 ] || return 2
    LC_ALL=C sort -u <<< "$body"
}

check_derived() { # check_derived <root> -> 0 non-empty, 1 vacuous or a failed producer. No registry: the sources ARE the list.
    local root=$1 want
    # Explicit status, not `want=$(...)` read under `&&` where errexit is off: a producer
    # that failed after printing rows must be RED, not a passable short list.
    want=$(wired_targets "$root") || { printf 'FAIL  the tree-reader derivation failed under %s — no verdict from a partial list\n' "$root"; return 1; }
    [ -n "$want" ] || { printf 'FAIL  the oracle derived ZERO tree-reader targets under %s — a detector that finds nothing over a real tree is broken, not a pass\n' "$root"; return 1; }
    printf 'PASS  the sources: %s tree-reader target(s) (derived on every run; no second list)\n' "$(printf '%s\n' "$want" | wc -l | tr -d ' ')"
}

self_test() {
    local td n=0 red=0 out rc T FX
    export TREE_READER_SELF_TEST=1
    T=$0
    FX="tests/fixtures/tree_reader"
    td=$(mktemp -d "${TMPDIR:-/tmp}/tree-readers.XXXXXX")
    trap 'rm -rf "${td:?}"' RETURN
    mkdir -p "$td/crates/alpha/tests" "$td/crates/alpha/src" "$td/crates/beta/src/lint" "$td/crates/gamma/src" "$td/crates/gamma/tests"
    printf 'use std::path::Path;\n#[test] fn t() { let _ = std::fs::read_to_string(Path::new("README.md")); }\n' > "$td/crates/alpha/tests/reads_readme.rs"
    printf '#[test] fn t() { assert_eq!(1, 1); }\n' > "$td/crates/alpha/tests/pure.rs"
    printf 'pub fn f() {}\n' > "$td/crates/alpha/src/lib.rs"
    printf 'pub fn parse() {}\n#[cfg(test)]\nmod tests { #[test] fn t() { let _ = std::fs::read_to_string("scripts/x_baseline.txt"); } }\n' > "$td/crates/beta/src/lint/mod.rs"
    printf 'pub mod lint;\n' > "$td/crates/beta/src/lib.rs"
    printf 'pub fn load() { let _ = std::fs::read_to_string("scripts/config.txt"); }\n' > "$td/crates/gamma/src/lib.rs"
    printf '#[test] fn t() { let _ = env!("CARGO_MANIFEST_DIR"); }\n' > "$td/crates/gamma/tests/manifest_dir.rs"
    row() { # row WANT_RC LABEL MUST_MATCH -- CMD...
        local want=$1 label=$2 pat=$3; shift 3; n=$((n + 1))
        rc=0; out=$("$@" 2>&1) || rc=$?
        if [ "$rc" = "$want" ] && grep -qE -- "$pat" <<< "$out"; then printf 'ok    row %-2s rc=%s  %s\n' "$n" "$rc" "$label"
        else printf 'FAIL  row %-2s rc=%s (wanted %s, must match /%s/)  %s\n' "$n" "$rc" "$want" "$pat" "$label"; printf '%s\n' "$out" | sed 's/^/        /'; red=1; fi
    }
    row 0 "derive: alpha reads_readme (README path), beta --lib lint (cfg(test) + scripts/ path), gamma manifest_dir (CARGO_MANIFEST_DIR); NOT alpha pure, NOT gamma --lib (reader without cfg(test))" \
        '^alpha	--test	reads_readme$' bash "$T" --derive "$td"
    out=$(bash "$T" --derive "$td" 2>/dev/null) || true
    n=$((n + 1))
    if grep -q '^beta	--lib	lint$' <<< "$out" && grep -q '^gamma	--test	manifest_dir$' <<< "$out" && ! grep -q 'pure' <<< "$out" && ! grep -q '^gamma	--lib' <<< "$out"; then
        printf 'ok    row %-2s        derived set is exactly {alpha reads_readme, beta --lib lint, gamma manifest_dir} — the beta row names the MODULE (src/lint/mod.rs -> lint), not the crate\n' "$n"
    else
        printf 'FAIL  row %-2s        derived set wrong:\n%s\n' "$n" "$out"; red=1
    fi
    # delta: a crate with a cfg(test) reader and NO src/lib.rs is bin-only, so
    # the target is --bins. `--lib` there is `error: no library targets found`
    # — a gate that cannot pass, which is how cohete's pre-push trained
    # --no-verify on every push.
    mkdir -p "$td/crates/delta/src"
    printf 'fn main() {}\n#[cfg(test)]\nmod tests { #[test] fn t() { let _ = std::fs::read_to_string("scripts/d.txt"); } }\n' > "$td/crates/delta/src/main.rs"
    n=$((n + 1))
    if grep -q '^delta	--bins$' <<< "$(bash "$T" --derive "$td" 2>/dev/null)" && ! grep -q '^delta	--lib' <<< "$(bash "$T" --derive "$td" 2>/dev/null)"; then
        printf 'ok    row %-2s        a bin-only crate (cfg(test) reader, no src/lib.rs) is --bins, never --lib\n' "$n"
    else
        printf 'FAIL  row %-2s        bin-only crate mis-targeted: %s\n' "$n" "$(bash "$T" --derive "$td" 2>/dev/null | grep '^delta' | tr '\n' ';')"; red=1
    fi
    # eta (#4175): a target that reaches the tree ONLY through the shared macro,
    # with a relative path no other oracle pattern names. Moving a caller onto the
    # macro must never drop it from the ledger.
    mkdir -p "$td/crates/eta/tests"
    printf '#[test] fn t() { let _p = provable_contracts::workspace_file_or_skip!(t, "configs/aliases.yaml"); }\n' > "$td/crates/eta/tests/via_macro.rs"
    n=$((n + 1))
    if grep -q '^eta	--test	via_macro$' <<< "$(bash "$T" --derive "$td" 2>/dev/null)"; then
        printf 'ok    row %-2s        a target reading the tree only through workspace_file_or_skip!() is derived (#4175)\n' "$n"
    else
        printf 'FAIL  row %-2s        a workspace_file_or_skip!() caller dropped out of the derived set\n' "$n"; red=1
    fi
    # A workflow that names one target, so the wired/unwired split is exercised
    # rather than assumed: alpha reads_readme is run by a lane, gamma manifest_dir
    # is not, beta --lib is covered by the full tier's --workspace --lib.
    mkdir -p "$td/.github/workflows"
    printf 'jobs:\n  t:\n    steps:\n      - run: cargo test -p alpha --test reads_readme\n' > "$td/.github/workflows/ci.yml"
    n=$((n + 1))
    w=$(bash "$T" --print "$td" 2>/dev/null); u=$(bash "$T" --print-unwired "$td" 2>/dev/null)
    if grep -q '^alpha' <<< "$w" && grep -q '^beta	--lib	lint$' <<< "$w" && grep -q '^gamma' <<< "$u" && ! grep -q '^alpha' <<< "$u"; then
        printf 'ok    row %-2s        WIRED/UNWIRED split: a lane names alpha reads_readme (quick tier), gamma manifest_dir is run by nothing (ledger), beta --lib lint is covered by --workspace --lib\n' "$n"
    else
        printf 'FAIL  row %-2s        split wrong. wired=[%s] unwired=[%s]\n' "$n" "$(printf '%s' "$w" | tr '\n' ';')" "$(printf '%s' "$u" | tr '\n' ';')"; red=1
    fi
    # #4433: the same lane moved into ci/sections.yml is still wired.
    mkdir -p "$td/ci"; mv "$td/.github/workflows/ci.yml" "$td/ci/sections.yml"
    n=$((n + 1))
    w=$(bash "$T" --print "$td" 2>/dev/null)
    if grep -q '^alpha' <<< "$w"; then
        printf 'ok    row %-2s        a lane named only in ci/sections.yml (#4433) is wired\n' "$n"
    else
        printf 'FAIL  row %-2s        ci/sections.yml lane not read. wired=[%s]\n' "$n" "$(printf '%s' "$w" | tr '\n' ';')"; red=1
    fi
    mv "$td/ci/sections.yml" "$td/.github/workflows/ci.yml"
    # PMAT-3313: the explicit integration list is a directory of one-command
    # fragments, not a workflow line. A target named ONLY there is wired; the same
    # tree without that fragment is not.
    mkdir -p "$td/ci/explicit-test-commands.d"
    printf 'cargo test -p gamma --test manifest_dir\n' > "$td/ci/explicit-test-commands.d/010-gamma-manifest-dir.cmd"
    n=$((n + 1))
    w=$(bash "$T" --print "$td" 2>/dev/null); u=$(bash "$T" --print-unwired "$td" 2>/dev/null)
    rm -rf "${td:?}/ci"
    if grep -q '^gamma	--test	manifest_dir$' <<< "$w" && ! grep -q '^gamma' <<< "$u"; then
        printf 'ok    row %-2s        a target named only in a ci/explicit-test-commands.d/ fragment is WIRED (PMAT-3313)\n' "$n"
    else
        printf 'FAIL  row %-2s        ci/explicit-test-commands.d/ not read as wiring. wired=[%s] unwired=[%s]\n' "$n" "$(printf '%s' "$w" | tr '\n' ';')" "$(printf '%s' "$u" | tr '\n' ';')"; red=1
    fi
    # #4329: names_test is whole-word AND per-package. Each case is run against
    # gamma manifest_dir alone, in a ci/ fragment, then the fragment is removed.
    local frag want label
    while IFS='|' read -r want frag label; do
        mkdir -p "$td/ci/explicit-test-commands.d"
        printf '%b\n' "$frag" > "$td/ci/explicit-test-commands.d/020-case.cmd"
        u=$(bash "$T" --print-unwired "$td" 2>/dev/null); rm -rf "${td:?}/ci"; n=$((n + 1))
        if grep -q '^gamma	--test	manifest_dir$' <<< "$u"; then got=unwired; else got=wired; fi
        if [ "$got" = "$want" ]; then printf 'ok    row %-2s        #4329 %s -> %s\n' "$n" "$label" "$got"
        else printf 'FAIL  row %-2s        #4329 %s: wanted %s, got %s\n' "$n" "$label" "$want" "$got"; red=1; fi
    done <<'CASES'
wired|cargo test -p gamma --test manifest_dir|exact package + name
wired|cargo nextest run --package=gamma --test=manifest_dir --no-fail-fast|--package= / --test= spellings
wired|cargo test -p gamma \\\n    --test manifest_dir|a backslash-continued command is one line
unwired|cargo test -p other --test manifest_dir_extra|a LONGER test name of another crate (the cgp/orchestrate substring bug)
unwired|cargo test -p gamma --test manifest_dir_extra|a longer test name, same package
unwired|cargo test -p other --test manifest_dir|same test name, ANOTHER package
unwired|cargo test -p gamma-extra --test manifest_dir|a package that only PREFIXES gamma
unwired|cargo test -p gamma\ncargo test -p other --test manifest_dir|package and test on DIFFERENT commands
CASES
    # A crate whose directory name differs from its Cargo.toml [package] name
    # (e.g. crates/pv-grade -> aprender-pv-grade) must emit the Cargo package name
    # so `cargo test -p <pkg>` and `binary_id(<pkg>::...)` stay valid.
    mkdir -p "$td/pkgmap/crates/dir-only/tests" "$td/pkgmap/ci/explicit-test-commands.d"
    printf '[package]\nname = "renamed-pkg"\nversion = "0.1.0"\n' > "$td/pkgmap/crates/dir-only/Cargo.toml"
    printf '#[test] fn t() { let _ = std::fs::read_to_string("README.md"); }\n' > "$td/pkgmap/crates/dir-only/tests/reads_tree.rs"
    printf 'cargo test -p renamed-pkg --test reads_tree\n' > "$td/pkgmap/ci/explicit-test-commands.d/010-renamed.cmd"
    n=$((n + 1))
    w=$(bash "$T" --print "$td/pkgmap" 2>/dev/null); u=$(bash "$T" --print-unwired "$td/pkgmap" 2>/dev/null)
    if grep -q '^renamed-pkg	--test	reads_tree$' <<< "$w" && [ -z "$u" ]; then
        printf 'ok    row %-2s        crate dir != [package] name resolves to Cargo package name (renamed-pkg)\n' "$n"
    else
        printf 'FAIL  row %-2s        crate dir != [package] name: wired=[%s] unwired=[%s]\n' "$n" "$(printf '%s' "$w" | tr '\n' ';')" "$(printf '%s' "$u" | tr '\n' ';')"; red=1
    fi
    # THE LIST IS THE SOURCES: no hand-kept registry exists, so the derived check
    # needs no file. The tree $td has none, and must still pass.
    row 0 "derived check on a tree with NO registry file -> PASS (no hand-kept list to drift)" '^PASS' bash "$T" --check-derived "$td"
    mkdir -p "$td/empty/crates/x/tests"; printf '#[test] fn t() {}\n' > "$td/empty/crates/x/tests/t.rs"
    row 1 "a tree with ZERO readers -> RED (vacuity), never a pass" 'derived ZERO' bash "$T" --check-derived "$td/empty"
    # MUTANT: drop the scripts/ pattern from the oracle -> beta vanishes from the derived set (the falsifier discriminates)
    row 0 "mutant oracle without the scripts/ pattern loses beta --lib lint — this row proves the oracle is load-bearing" 'MUTANT-LOST-BETA' \
        env ORACLE="${ORACLE/\"scripts\/|/}" bash -c "if bash '$T' --derive '$td' 2>/dev/null | grep -q '^beta'; then echo MUTANT-KEPT-BETA; else echo MUTANT-LOST-BETA; fi"

    # MUTANT: drop the macro pattern from the oracle -> eta vanishes (the #4175 row is load-bearing)
    row 0 "mutant oracle without the workspace_*_or_skip! pattern loses eta via_macro" 'MUTANT-LOST-ETA' \
        env ORACLE="${ORACLE/|workspace_(path|file)_or_skip!\\(/}" bash -c "if bash '$T' --derive '$td' 2>/dev/null | grep -q '^eta'; then echo MUTANT-KEPT-ETA; else echo MUTANT-LOST-ETA; fi"

    # --- PMAT-3120: module granularity, against the COMMITTED fixture crate.
    # Hermetic (no cargo, no workspace): tests/fixtures/tree_reader/crates/** is
    # a tree of .rs files, and the golden is the derived registry text.
    bash "$T" --derive "$FX" > "$td/fx.out" 2> "$td/fx.warn" || true
    row 0 "fixture: the derived rows equal the committed golden (root / nested mod.rs / leaf.rs / include!()-pulled / unresolvable / integration)" \
        '^$' diff "$FX/derived.golden.txt" "$td/fx.out"
    row 0 "  ...src/lib.rs -> <root>" '^reader_mods	--lib	<root>$' cat "$td/fx.out"
    row 0 "  ...src/deep/mod.rs -> deep" '^reader_mods	--lib	deep$' cat "$td/fx.out"
    row 0 "  ...src/deep/leaf.rs -> deep::leaf" '^reader_mods	--lib	deep::leaf$' cat "$td/fx.out"
    row 0 "  ...src/gen/part.rs, pulled by include!() from src/inc.rs -> inc (the INCLUDER's module)" '^reader_mods	--lib	inc$' cat "$td/fx.out"
    row 0 "  ...src/flat/child.rs, declared in the 2018-layout sibling src/flat.rs -> flat::child" '^reader_mods	--lib	flat::child$' cat "$td/fx.out"
    row 0 "  ...src/attached.rs, declared #[path] as mod bolted from src/deep/mod.rs -> deep::bolted" '^reader_mods	--lib	deep::bolted$' cat "$td/fx.out"
    row 0 "  ...tests/it.rs -> --test it (integration rows unchanged)" '^reader_mods	--test	it$' cat "$td/fx.out"
    row 0 "  ...an unresolvable reader -> the WHOLE crate, 2 columns (fallback, never a guessed module)" '^reader_orphan	--lib$' cat "$td/fx.out"
    row 0 "  ...and that fallback is VISIBLE on stderr, never silent" 'WARN unresolved-include .*mystery\.rs' cat "$td/fx.warn"
    # MUTATION 1: hide the include-resolver -> the include!()-pulled reader loses
    # its module and the crate falls back whole. The golden CHANGES.
    row 1 "MUTATION: include-resolver hidden (TREE_READER_MUTATE_NO_INCLUDE=1) -> the golden DIFFERS" '^[<>]' \
        bash -c "TREE_READER_MUTATE_NO_INCLUDE=1 bash '$T' --derive '$FX' 2>/dev/null | diff '$FX/derived.golden.txt' -"
    row 0 "  ...and it equals the committed no-include golden: inc/deep::bolted gone, reader_mods --lib (whole crate) instead" '^$' \
        bash -c "TREE_READER_MUTATE_NO_INCLUDE=1 bash '$T' --derive '$FX' 2>/dev/null | diff '$FX/derived.no-include.golden.txt' -"
    # MUTATION 2: flatten the module path (leaf only) -> deep::leaf becomes leaf.
    row 1 "MUTATION: module path flattened to the leaf (TREE_READER_MUTATE_FLAT=1) -> the golden DIFFERS" '^[<>]' \
        bash -c "TREE_READER_MUTATE_FLAT=1 bash '$T' --derive '$FX' 2>/dev/null | diff '$FX/derived.golden.txt' -"
    row 0 "  ...and it equals the committed flat golden (deep::leaf -> leaf)" '^$' \
        bash -c "TREE_READER_MUTATE_FLAT=1 bash '$T' --derive '$FX' 2>/dev/null | diff '$FX/derived.flat.golden.txt' -"
    # MUTATION 3: forget the 2018-layout sibling file (the scanner before this row)
    # -> src/flat/child.rs is undeclared, and reader_mods falls back whole.
    # (\074/\076 and the hunk-header filter keep literal angle brackets out of the source.)
    TREE_READER_MUTATE_NO_2018=1 bash "$T" --derive "$FX" > "$td/no2018.out" 2> /dev/null || true
    diff "$FX/derived.golden.txt" "$td/no2018.out" > "$td/no2018.diff" || true
    grep -v -e '^[0-9]' -e '^---$' "$td/no2018.diff" > "$td/no2018.raw" || true
    LC_ALL=C sort -o "$td/no2018.lines" "$td/no2018.raw"
    printf '\074 reader_mods\t--lib\tflat::child\n\076 reader_mods\t--lib\n' > "$td/no2018.want"
    row 0 "MUTATION: 2018-layout sibling ignored (TREE_READER_MUTATE_NO_2018=1) -> the golden DIFFERS" '^[0-9]' cat "$td/no2018.diff"
    row 0 "  ...and exactly flat::child is lost to the whole-crate fallback (reader_mods --lib)" '^$' diff "$td/no2018.want" "$td/no2018.lines"
    env -u TREE_READER_SELF_TEST TREE_READER_MUTATE_NO_2018=1 bash "$T" --derive "$FX" > "$td/no2018.inert" 2> /dev/null || true
    row 0 "  ...and TREE_READER_MUTATE_NO_2018 is inert outside --self-test (the real golden)" '^$' diff "$FX/derived.golden.txt" "$td/no2018.inert"
    # The mutations are self-test-only: without TREE_READER_SELF_TEST the switch is inert.
    row 1 "the mutation switches are inert outside --self-test (TREE_READER_SELF_TEST unset -> the real golden)" '^[<>]' \
        env -u TREE_READER_SELF_TEST TREE_READER_MUTATE_FLAT=1 bash -c "bash '$T' --derive '$FX' 2>/dev/null | diff '$FX/derived.flat.golden.txt' -"
    # --- PR 7955 defects: a failing discovery producer must fail CLOSED, never a partial list.
    # Shims put on PATH for one invocation only. The find shim prints the first 3 real
    # rows then exits 1; the grep shim fails (rc 2) only on the cfg(test) producer, so
    # the tests/ producer succeeds first and the list is partial.
    local real_find real_grep shf shg
    real_find=$(command -v find); real_grep=$(command -v grep)
    shf="$td/shim-find"; shg="$td/shim-grep"; mkdir -p "$shf" "$shg"
    printf '#!/bin/bash\n"%s" "$@" | head -n 3\nexit 1\n' "$real_find" > "$shf/find"
    printf '#!/bin/bash\ncase "$*" in *cfg*) exit 2 ;; esac\nexec "%s" "$@"\n' "$real_grep" > "$shg/grep"
    chmod +x "$shf/find" "$shg/grep"
    row 1 "MUTANT: a failing find -> --print fails closed (rc 1), never a partial list at rc 0" \
        'discovery producer failed' env PATH="$shf:$PATH" bash "$T" --print "$td"
    row 1 "MUTANT: a partial wired_targets (cfg(test) producer fails after tests/) -> --check-derived RED, never PASS" \
        '^FAIL' env PATH="$shg:$PATH" bash "$T" --check-derived "$td"
    # PR 7960: every remaining producer fails closed too. Each shim fails (rc 2) on ONE
    # producer only, so the other producers and the rest of the pipeline stay real.
    local real_awk shn sha shi shx
    real_awk=$(command -v awk)
    shim() { # shim KEY NAME CASE-BODY REAL -> a dir holding one fake NAME on PATH (one dir per KEY)
        local d="$td/shim-$1" name=$2
        mkdir -p "$d"
        printf '#!/bin/bash\n%s\nexec "%s" "$@"\n' "$3" "$4" > "$d/$name"
        chmod +x "$d/$name"
        printf '%s' "$d"
    }
    shn=$(shim names grep 'case "$*" in "-E -- --test") exit 2 ;; esac' "$real_grep")
    sha=$(shim lanes awk 'case "$*" in *explicit-test-commands*) exit 2 ;; esac' "$real_awk")
    shi=$(shim index grep 'case "$*" in *include!*) exit 2 ;; esac' "$real_grep")
    shx=$(shim excludes grep 'case "$*" in *nextest*) exit 2 ;; esac' "$real_grep")
    row 1 "MUTANT: a grep error naming --test (names_test producer, rc 2) -> --check-derived RED, never a short list" \
        '^FAIL' env PATH="$shn:$PATH" bash "$T" --check-derived "$td"
    # The fixture's ci/ was removed by the fragment rows above: this row needs its own fragment,
    # or the awk shim (which matches the fragment path) is never invoked and the row passes.
    mkdir -p "$td/ci/explicit-test-commands.d"
    printf 'cargo test -p gamma --test manifest_dir\n' > "$td/ci/explicit-test-commands.d/010-gamma-manifest-dir.cmd"
    row 1 "MUTANT: an awk error reading ci/explicit-test-commands.d (names_test producer) -> --check-derived RED" \
        '^FAIL' env PATH="$sha:$PATH" bash "$T" --check-derived "$td"
    rm -rf "${td:?}/ci"
    row 1 "MUTANT: a grep error building the module index (index_of producer) -> --print RED, no lib row without its module" \
        'discovery producer failed' env PATH="$shi:$PATH" bash "$T" --print "$td"
    row 1 "MUTANT: a grep error reading the workflow excludes (full_tier_excludes) -> --check-derived RED" \
        '^FAIL' env PATH="$shx:$PATH" bash "$T" --check-derived "$td"
    # The wired-partial self-test hook was read by wired_targets but set by NO row (dead).
    # Asserts check_derived's OWN verdict line: the mutant prints a '^FAIL' of its own, so a
    # check_derived that lost its explicit status (errexit exits silently) would still match '^FAIL'.
    row 1 "MUTANT: wired_targets emits its rows then rc 1 (TREE_READER_MUTATE_WIRED_PARTIAL) -> --check-derived RED with its own verdict" \
        'the tree-reader derivation failed' env TREE_READER_MUTATE_WIRED_PARTIAL=1 bash "$T" --check-derived "$td"
    # The guard is `= 1` like every other self-test switch: a switch set to 0 is inert (rc 0 on the same tree).
    row 0 "MUTANT switch set to 0 is inert (TREE_READER_MUTATE_WIRED_PARTIAL=0) -> --check-derived GREEN" \
        '.' env TREE_READER_SELF_TEST=1 TREE_READER_MUTATE_WIRED_PARTIAL=0 bash "$T" --check-derived "$td"
    # PR 7960 defects: a failing `head` in full_tier_excludes read as "no excludes" (the
    # excluded crate came back at rc 0). The tree has one excluded crate, so a fail-open
    # shows as a list that includes it.
    local real_head shh shg2
    real_head=$(command -v head)
    mkdir -p "$td/exc/.github/workflows" "$td/exc/crates/gamma/tests"
    printf 'jobs:\n  t:\n    steps:\n      - run: cargo nextest run --profile ci --workspace --lib --exclude gamma\n' > "$td/exc/.github/workflows/ci.yml"
    printf '#[test] fn t() { let _ = std::fs::read_to_string("README.md"); }\n' > "$td/exc/crates/gamma/tests/readme.rs"
    shh=$(shim head head 'exit 2' "$real_head")
    row 1 "MUTANT: a failing head reading the workflow excludes (full_tier_excludes) -> --print fails closed, never a list" \
        'discovery producer failed' env PATH="$shh:$PATH" bash "$T" --print "$td/exc"
    # The unwired half had no self-test row: a names_test producer error must give no list
    # (--print-unwired), no verdict (--check-unwired) and no ledger write (--update).
    row 1 "MUTANT: a names grep error in the unwired derivation -> --print-unwired RED, no partial list" \
        'discovery producer failed' env PATH="$shn:$PATH" bash "$T" --print-unwired "$td"
    printf '# ledger\n' > "$td/ledger.txt"
    row 1 "MUTANT: a names grep error during --check-unwired -> RED, no verdict from a partial list" \
        'no verdict' env PATH="$shn:$PATH" bash "$T" --check-unwired "$td" "$td/ledger.txt"
    printf 'SENTINEL\n' > "$td/ledger-upd.txt"
    row 1 "MUTANT: a names grep error during --update -> exit 1 and the ledger is NOT rewritten" \
        'SENTINEL-KEPT' bash -c "PATH='$shn':\$PATH bash '$T' --update '$td' '$td/ledger-upd.txt' >/dev/null 2>&1; rc=\$?; grep -q SENTINEL '$td/ledger-upd.txt' && echo SENTINEL-KEPT; exit \$rc"
    # registry_body: an unreadable ledger is "could not be read", never an empty ledger that drifts.
    shg2=$(shim ledger grep 'case "$*" in *"(#|"*) exit 2 ;; esac' "$real_grep")
    row 1 "MUTANT: an unreadable ledger (registry_body grep rc 2) -> --check-unwired says 'could not be read', not drift" \
        'could not be read' env PATH="$shg2:$PATH" bash "$T" --check-unwired "$td" "$td/ledger.txt"
    # This script's own comments must not spell a pipe into grep -q: the repo ratchet counts them.
    row 0 "the pipe-into-grep-q ratchet holds on this tree (no new producer-into-grep-q site, this file included)" '  PASS' bash scripts/check_no_pipe_into_grep_q.sh
    # The real tree: every lib row carries a module, or its 2-column fallback was warned about.
    n=$((n + 1))
    bash "$T" --derive . > "$td/real.out" 2> "$td/real.warn" || true
    local bare warned
    bare=$(awk -F'\t' '$2 == "--lib" && NF == 2 { print $1 }' "$td/real.out" | sort -u | wc -l | tr -d ' ')
    warned=$(grep -c 'WARN unresolved-include' "$td/real.warn" || true)
    if [ "$bare" = 0 ] || [ "$warned" -gt 0 ]; then
        printf 'ok    row %-2s        the real tree: %s whole-crate lib fallback(s), %s WARN unresolved-include line(s) — a fallback without a WARN is the silent 88 %% bill\n' "$n" "$bare" "$warned"
    else
        printf 'FAIL  row %-2s        %s whole-crate lib fallback(s) with ZERO WARN lines\n' "$n" "$bare"; red=1
    fi
    printf '\n%s checks, %s failed\n' "$n" "$red"
    [ "$red" -eq 0 ]
}

case "${1:-}" in
    --self-test) self_test ;;
    --derive) derive "${2:-.}" ;;
    --print) wired_targets "${2:-.}" ;;
    --print-unwired) unwired_targets "${2:-.}" ;;
    --check-derived) check_derived "${2:-.}" ;;
    --check-unwired) check_unwired "${2:-.}" "${3:-$UNWIRED_LEDGER_DEFAULT}" ;;
    --update) body=$(unwired_targets "${2:-.}") || exit 1; { printf '# tool_version=none (derived by scripts/check_tree_reader_tests.sh --print-unwired; regenerate with --update, never edit)\n'; printf '# Test targets that READ THE TREE and that no workflow runs. Not in the quick\n# tier (it must never be stricter than the full tier), and each line is a\n# finding: a test nothing executes (BSE-17, PMAT-1077).\n'; if [ -n "$body" ]; then printf '%s\n' "$body"; fi; } > "${3:-$UNWIRED_LEDGER_DEFAULT}"; printf 'ok    wrote %s (%s unwired target(s))\n' "${3:-$UNWIRED_LEDGER_DEFAULT}" "$(printf '%s' "$body" | grep -c . || true)" ;;
    "") check_derived . || exit 1; check_unwired . "$UNWIRED_LEDGER_DEFAULT" ;;
    *) printf 'usage: %s [--print [ROOT] | --derive [ROOT] | --check-derived [ROOT] | --check-unwired [ROOT [LEDGER]] | --update [ROOT [LEDGER]] | --self-test]\n' "$0" >&2; exit 2 ;;
esac
