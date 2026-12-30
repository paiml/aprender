#!/usr/bin/env bash
# ci_test_tier.sh — decide which test tier a CI run owes (BSE-17, PMAT-1077).
#
#   quick  pull_request: the touched crates + direct reverse dependents
#          (scripts/gate_touched_crates.sh) PLUS every test target that reads
#          the tree (derived from the sources by
#          scripts/check_tree_reader_tests.sh --print on every decision; there is no
#          registry file to drift). ALSO merge_group and push: see
#          THE QUEUE MIRRORS THE PR below.
#   full   schedule, workflow_dispatch — that is where FULL lives now
#          (coverage-nightly, full-nightly, the pre-publish dogfood; PMAT-1098
#          67-E2 decision D-1) — plus any event whose diff touches a ROOT
#          manifest (rule (ii)) or whose own diff cannot be derived.
#
# THE QUEUE MIRRORS THE PR (PMAT-1098 67-E2, #3084; operator 2026-10-17: the merge
# queue runs the QUICK tier, FULL only on a tag/release push). A rebase is not new
# evidence about a PR's diff. This script used to answer `full` for every
# merge_group, a ~1h full workspace run each time. Now:
#   merge_group: the same selection a PR gets, over the entry's diff,
#     MG_BASE_SHA (github.event.merge_group.base_sha) .. HEAD. base_sha is the PRIOR
#     ENTRY's head (main's tip only for the first entry; evidence on #5468), so the
#     diff is this entry's own change. Not HEAD^1..HEAD: when an entry carries more
#     than one commit that sees only the last. MG_BASE_SHA unset or not a commit, an
#     EMPTY diff, or a failed diff -> full (fail closed). Only a non-empty docs-only
#     diff is none. Renames: diff_into uses --no-renames (#3664), both sides touched.
#   docs-only: every touched path under docs/roadmaps/ (not a fold input: entries/, roadmap-base.yaml, roadmap.yaml, #6902) or docs/audits/ and present
#     at HEAD -> tier=none; workspace-test has nothing to measure (#3658).
#   push to main: the same, over the push's own range github.event.before..after
#     (env PUSH_BEFORE..HEAD; the queue rebase-merges, so a push carries N commits).
#     PUSH_BEFORE missing, all-zero or not a commit here -> full (fail closed).
#   rule (ii): a diff touching a ROOT Cargo.toml / Cargo.lock /
#     rust-toolchain.toml keeps `full` at the PR, in the queue and on push —
#     dependency bumps are where compile-level integration breaks. The rule is
#     gate_touched_crates.sh's own ("root Cargo.toml/Cargo.lock/
#     rust-toolchain.toml touched -> full workspace check"), cited not copied.
#   rule (i): a selection OVER THE CAP (gate_touched_crates.sh CAP=3, rule text
#     "selection of N crate(s) exceeds cap") is no longer an hour of full
#     workspace tests. It is `quick` plus check_workspace=1, which ci.yml turns into
#     one `cargo check --workspace --all-targets --locked` (compile only). The tests
#     that run are the tree readers and, on pull_request, the TOUCHED crates; on
#     push and merge_group, the touched crates and their direct normal-dependency users.
#   reuse  push to main only (T36, below); a merge_group never reuses a PR head, and a
#          TAG push NEVER reuses the queue's (quick) green: tag => full (#5172).
#          push (T36): the merge queue tested this very commit and main was
#          moved to it, so the push run would measure the same sha twice. With
#          --mg-run/--mg-sha/--mg-conclusion (scripts/ci_mg_workspace_result.sh
#          reads them from the merge_group run) a push reuses when that run's
#          workspace-test concluded success AND its sha is HEAD (and GITHUB_SHA,
#          when set). Any doubt -> the push's own tier, below, unchanged; the
#          reason says why it was not reused. Only workspace-test is reused:
#          every other push job runs as before.
#
# Output: KEY=VALUE lines — tier, crates (space list), targets (crate:--lib,
# crate:--lib:module, crate:--bins or crate:--test:name; space list),
# check_workspace (1, only under rule (i)), reason, cite (on reuse: the PR head
# sha for a merge_group, the merge_group run id for a push).
# Feature-gated suites (model-tests, setfit, ...) belong to the full tier only;
# the quick tier runs default features. Exit 2 on ENV (unknown event, registry
# drift); 0 otherwise. `--self-test` runs the case table.
#
# `--filterset '<targets>'` (or the same list on stdin) prints the cargo-nextest
# FILTERSET expression that selects exactly those targets — one clause per token,
# UNIONed with `|`. It is the whole of PMAT-1098 (#3084): the quick tier used to
# expand `targets` into a `&&` chain of one `cargo nextest run -p CRATE ...` per
# crate — 26 cargo invocations, 26 compiles of the shared dependency graph, run
# serially. Measured 55 min on a one-file YAML PR (run 34449608126) and killed at
# the 60-minute step timeout under fleet load on #3063 (#3070). One invocation
# over the filterset builds the union ONCE and runs the tests in parallel.
#   crate:--lib        -> (package(crate) & kind(lib))
#   crate:--lib:MOD    -> (package(crate) & kind(lib) & test(/^MOD::/))
#   crate:--bins       -> (package(crate) & kind(bin))    [bin-only crates: no lib target]
#   crate:--test:NAME  -> binary_id(crate::NAME)
# The binary-id forms are nextest's own, verified on cargo-nextest 0.9.132 against
# this workspace (`cargo nextest list --message-format json`): a lib suite's id is
# the bare package name, an integration target's is `package::target`, a bin's is
# `package::bin/name`. `kind(lib)`/`kind(bin)` are equality matches on those kinds,
# which is why the lib and bins tokens do not need to name the binary at all.
#
# PMAT-3120 — the registry names MODULES, not crates. A `crate:--lib` token ran
# the crate's WHOLE lib suite for the sake of one reader: measured 88.08% of all
# quick-tier test-seconds for a single reader FILE. The registry therefore
# carries a third column, the module that holds the reader
# (derived by scripts/check_tree_reader_tests.sh --print):
#   crate<TAB>--lib<TAB>module::path   a lib MODULE     -> crate:--lib:module::path
#   crate<TAB>--lib<TAB><root>         the crate root   -> crate:--lib
#   crate<TAB>--lib                    the WHOLE lib (the module was unresolvable;
#                                      the derivation said so, WARN unresolved-include)
# and the module token narrows the clause with `test(/^module::/)` — nextest
# matches a test's full path, so the `^module::` anchor selects that module and
# its descendants and nothing else. A crate that carries a whole-lib row WINS
# over its own module rows: the registry asking for the whole lib is never
# answered with a narrower atom. `targets=` keeps its shape (a space list of
# tokens), so ci.yml's one `--filterset` call needed no change at all.
#
#   --tier-of-record [--tsv F]   print the 80/20 tier of record (default
#          evidence/fleet/test-tier.tsv, spec §6.2/§6.3) as ONE nextest filterset
#          plus tier_of_record_{tests,modules,packages,seconds}. Exit 1 — never a
#          silent full run and never a silent empty set — when the table is
#          missing, headerless, malformed, has zero pr rows, or has a pr row with
#          an empty crate/module.
#   --union-touched              with --tier-of-record and --event pull_request
#          --comparand REF (or --diff-from FILE): the tier-of-record filterset OR
#          the quick tier's touched crates OR its tree-reader targets, so a PR
#          always runs its own crates' full lib tests plus the cross-tree 20%.
#          When the quick tier falls closed the FULL suite runs and no filterset
#          is emitted.
set -euo pipefail
SCRATCH=(); trap 'rm -rf -- "${SCRATCH[@]}"' EXIT  # PMAT-6647: scratch dies with the script

# Internal mode flags are set ONLY by their own option, never read from the
# environment. An exported SELF_TEST=1 used to reach the dispatch below, and
# every self-test case runs this script again, so each child started a whole
# self-test of its own: a fork bomb that took lambda down (2026-10-05).
# `unset` also drops the export attribute, so no child can inherit them.
unset SELF_TEST FILTERSET FS_TARGETS
SELF_TEST=0; FILTERSET=0
EVENT=""; COMPARAND=""; DIFF_FROM=""; PR_HEAD=""; PR_CONCLUSION=""; MG_RUN=""; MG_SHA=""; MG_CONCLUSION=""; MG_GIVEN=0; REGISTRY=""; DERIVED_LIST=""; ROOT="."
# The sibling scripts and the registry always come from the checkout this script
# runs in (cwd = repo root, in ci.yml and in the case table alike); --repo-root
# re-points only the GIT queries — HEAD, its parents, their trees — which is how
# the case table hands this a throwaway queue-shaped repository.
TREE="."
TSV="evidence/fleet/test-tier.tsv"; TIER_OF_RECORD=0; UNION=0
while [ $# -gt 0 ]; do
    case "$1" in
        --event) EVENT=$2; shift 2 ;;
        --comparand) COMPARAND=$2; shift 2 ;;
        --diff-from) DIFF_FROM=$2; shift 2 ;;
        --pr-head) PR_HEAD=$2; shift 2 ;;
        --pr-head-conclusion) PR_CONCLUSION=$2; shift 2 ;;
        --mg-run) MG_RUN=$2; MG_GIVEN=1; shift 2 ;;
        --mg-sha) MG_SHA=$2; MG_GIVEN=1; shift 2 ;;
        --mg-conclusion) MG_CONCLUSION=$2; MG_GIVEN=1; shift 2 ;;
        --registry) REGISTRY=$2; shift 2 ;;
        --repo-root) ROOT=$2; shift 2 ;;
        --tsv) TSV=$2; shift 2 ;;
        --tier-of-record) TIER_OF_RECORD=1; shift ;;
        --union-touched) UNION=1; shift ;;
        --self-test) SELF_TEST=1; shift ;;
        # optional operand: `--filterset 'a:--lib b:--test:c'`, or nothing and the
        # list comes from stdin (how ci.yml pipes steps.tier.outputs.targets in).
        --filterset) FILTERSET=1; shift; if [ $# -gt 0 ]; then FS_TARGETS=$1; shift; fi ;;
        # same operand rules as --filterset; prints the cargo BUILD flags for the same tokens
        --build-flags) BUILDFLAGS=1; shift; if [ $# -gt 0 ]; then FS_TARGETS=$1; shift; fi ;;
        *) printf 'usage: %s --event EVENT [--comparand REF] [--diff-from FILE] [--pr-head SHA --pr-head-conclusion C] [--mg-run ID --mg-sha SHA --mg-conclusion C] [--registry FILE] [--repo-root DIR] | --filterset [TARGETS] | --tier-of-record [--tsv FILE] [--union-touched --event pull_request --comparand REF] | --self-test\n' "$0" >&2; exit 2 ;;
    esac
done

targets_from_registry() { # -> space list crate:--lib | crate:--lib:module | crate:--bins | crate:--test:name
    # Two passes in one awk: a crate with a WHOLE-lib row (2 columns, or the
    # module `<root>`) collapses its own module rows into that one token —
    # a narrower atom than the registry asks for would silently stop running
    # the reader the unresolved-include warning was about.
    grep -v '^#' "$1" | grep -v '^[[:space:]]*$' | awk -F"\t" '
        { rows[++n] = $0
          if ($2 == "--lib" && (NF < 3 || $3 == "" || $3 == "<root>")) whole[$1] = 1 }
        END { for (i = 1; i <= n; i++) { split(rows[i], f, "\t")
                  if (f[2] == "--test") t = f[1] ":--test:" f[3]
                  else if (f[2] == "--lib" && !(f[1] in whole)) t = f[1] ":--lib:" f[3]
                  else if (f[2] == "--lib") t = f[1] ":--lib"
                  else t = f[1] ":" f[2]
                  if (!(t in seen)) { seen[t] = 1; printf "%s%s", (m++ ? " " : ""), t } } }'
}

re_escape() { # regex-escape a module path for a nextest test(/^.../) atom; `::` is not special, so it stays literal
    printf '%s' "$1" | sed 's#[].^$*+?()[{}|\\/]#\\&#g'
}

build_flags_from_targets() { # <space list of crate:--lib|crate:--bins|crate:--test:NAME> -> cargo flags that build ONLY those binaries
    # `-p A -p B --lib --tests` linked every integration binary of every named
    # package (605 built, 93 run, 512 skipped: run 39004459852). A token names
    # its binary, so the build set is the named packages' lib/bins (if any
    # token asks) plus exactly the named `--test` targets; nextest's -E still
    # narrows the run, so this is only ever a superset of what runs.
    local t pkgs="" lib="" bins="" tests="" c
    for t in $1; do
        c=${t%%:*}
        case " $pkgs " in *" -p $c "*) ;; *) pkgs="$pkgs -p $c" ;; esac
        case "$t" in
            *:--lib|*:--lib:*) lib=" --lib" ;;
            *:--bins)          bins=" --bins" ;;
            *:--test:*)        case " $tests " in *" --test ${t#*:--test:} "*) ;; *) tests="$tests --test ${t#*:--test:}" ;; esac ;;
            *) printf 'ENV: unrecognised target token "%s" — expected crate:--lib, crate:--bins or crate:--test:NAME\n' "$t" >&2; return 2 ;;
        esac
    done
    [ -n "$pkgs" ] || { printf 'ENV: no targets given — refusing to emit empty build flags (cargo would build the WHOLE workspace)\n' >&2; return 2; }
    printf '%s\n' "${pkgs# }$lib$bins$tests"
}

filterset_from_targets() { # <space list of crate:--lib|crate:--bins|crate:--test:NAME> -> nextest -E expression
    local t clause expr=""
    for t in $1; do
        case "$t" in
            *:--lib)    clause="(package(${t%:--lib}) & kind(lib))" ;;
            # PMAT-3120: a module token. nextest matches the test's full path, so
            # `^module::` is that module and its descendants — and nothing else.
            *:--lib:*)  clause="(package(${t%%:--lib:*}) & kind(lib) & test(/^$(re_escape "${t#*:--lib:}")::/))" ;;
            *:--bins)   clause="(package(${t%:--bins}) & kind(bin))" ;;
            *:--test:*) clause="binary_id(${t%%:--test:*}::${t#*:--test:})" ;;
            # Never a silent drop: a token this does not understand is a
            # tree-reader target that would stop running while the step stayed
            # green — exactly the darkness the derived tree-reader list exists
            # to end. ENV, exit 2, name the token.
            *) printf 'ENV: unrecognised target token "%s" — expected crate:--lib, crate:--bins or crate:--test:NAME\n' "$t" >&2; return 2 ;;
        esac
        expr="${expr:+$expr | }$clause"
    done
    # An empty -E is not "select nothing", it is `cargo nextest run --workspace`
    # with no filter at all. Refuse rather than run the full tier by accident.
    [ -n "$expr" ] || { printf 'ENV: no targets given — refusing to emit an empty filterset (nextest would then select the WHOLE workspace)\n' >&2; return 2; }
    printf '%s\n' "$expr"
}

# The tier a given touched-path set owes. ONE function for all three events
# that carry a diff (pull_request, merge_group on a moved main, push to main):
# the queue and main must not answer a different question about the same diff
# than the PR did, and one code path is how that stays true.
docs_only() { # $1 = diff file -> 0 iff every non-empty path is docs/roadmaps/** or docs/audits/** AND exists at HEAD of $ROOT
    local p any=0
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        any=1
        # #6902: a FOLD INPUT is read by rollup_fold (aprender-ci-tools) and the aprender-rollup
        # fold tests, which assert roadmap.yaml == fold(roadmap-base.yaml, entries/). A diff that
        # touches one is never docs-only, so the PR owes the registry's fold targets.
        case "$p" in docs/roadmaps/entries/*|docs/roadmaps/roadmap-base.yaml|docs/roadmaps/roadmap.yaml) return 1 ;; esac
        case "$p" in docs/roadmaps/*|docs/audits/*) ;; *) return 1 ;; esac
        git -C "$ROOT" cat-file -e "HEAD:$p" 2>/dev/null || return 1
    done < "$1"
    [ "$any" = 1 ]
}

tree_targets() { # the tree-reader tokens: a --registry FILE (self-test fixture), else the list selection() derived
    if [ -n "$REGISTRY" ]; then targets_from_registry "$TREE/$REGISTRY"; else targets_from_registry - <<< "$DERIVED_LIST"; fi
}

listed_in_workspace() { # $1 = space list -> 0 iff it is not empty and every name is a workspace package
    local known c
    [ -n "$1" ] || return 1
    known=" $(cargo metadata --no-deps --format-version 1 2>/dev/null | jq -r '.packages[].name' | tr '\n' ' ') "
    for c in $1; do
        [[ "$known" == *" $c "* ]] || return 1
    done
}

selection() { # $1 = reason prefix (names the event and how the diff was derived), $2 = diff file ("" -> gate_touched_crates' own git diff)
    local prefix=$1 diff=$2 chk sel crates rule touched nreg
    # #3658 EMPTY DIFF: the change lands no path at all (its tree equals its
    # base's), so there is nothing to measure. Callers check that the diff
    # COMMAND succeeded before handing over the file, so empty here means empty,
    # not a failed git read as "nothing touched".
    if [ -n "$diff" ] && [ -f "$diff" ] && ! [ -s "$diff" ]; then
        printf 'tier=none\nreason=%s: empty diff -- the change lands no path, so workspace-test has nothing to measure (#3658)\n' "$prefix"
        return 0
    fi
    # #3658 DOCS-ONLY: a diff whose EVERY path is under docs/roadmaps/ or
    # docs/audits/ AND present at HEAD (an add or an edit, never a delete) gives
    # workspace-test nothing to measure. No Rust source, test or tree-reader
    # target reads those two directories at run time -- measured by grep over
    # crates/ and src/: the only hits are doc comments citing an audit, and the
    # tests that read docs/ read docs/specifications/. A delete falls through,
    # because a tree reader (readme_contract) asserts cited paths EXIST. Guards
    # over these files (roadmap, fragments, receipts) run in guard-tree, not here.
    if [ -n "$diff" ] && [ -s "$diff" ] && docs_only "$diff"; then
        printf 'tier=none\nreason=%s: docs-only -- all %s touched path(s) are under docs/roadmaps/ or docs/audits/ and present at HEAD; no Rust source, test or tree-reader target reads those paths, so workspace-test has nothing to measure (#3658)\n' \
            "$prefix" "$(grep -c . "$diff")"
        return 0
    fi
    if ! chk=$(bash "$TREE/scripts/check_tree_reader_tests.sh" 2>&1); then printf 'ENV: %s\n' "$chk" >&2; return 2; fi
    # The tree-reader list is DERIVED from the sources once per decision — there is no
    # file to drift. --registry FILE (a self-test fixture) is the only override.
    if [ -z "$REGISTRY" ]; then
        DERIVED_LIST=$(bash "$TREE/scripts/check_tree_reader_tests.sh" --print "$TREE" 2>/dev/null) \
            || { printf 'ENV: check_tree_reader_tests.sh --print failed; no quick tier over an underived list\n' >&2; return 2; }
    fi
    sel=$(bash "$TREE/scripts/gate_touched_crates.sh" --print-selection ${COMPARAND:+--comparand "$COMPARAND"} ${diff:+--diff-from "$diff"} 2>/dev/null | tail -1)
    crates=$(printf '%s' "$sel" | sed -n 's/^selection=[a-z]* crates=\(.*\) rule=.*$/\1/p'); rule=${sel#*rule=}
    # Tokens, not lines: since PMAT-3120 a crate's module rows can collapse into
    # one whole-lib token, so a line count would over-report what actually runs.
    nreg=$(tree_targets | wc -w | tr -d ' ')
    case "$sel" in
        selection=full*)
            # gate_touched_crates.sh prints `selection=full` for BOTH fail-closed
            # rules and distinguishes them only in the rule text, so this reads
            # the rule rather than duplicating either test (that script is the
            # owner of both; PMAT-1098 67-E2 rule (i)/(ii)).
            case "$rule" in
                *"exceeds cap"*)
                    # Rule (i): over the cap is not a reason to spend an hour; check_workspace=1
                    # compiles the whole workspace in one `cargo check`. pull_request: the TOUCHED
                    # crates run their tests. push and merge_group: their direct normal-dependency users
                    # too (not dev-only or build-only ones; the gate's list leaves those out).
                    local list='touched crate(s)' who='the touched crate(s) run their tests and ONE cargo check --workspace --all-targets covers every reverse dependent at compile level'
                    if [ "$EVENT" != pull_request ]; then
                        list='selected (touched + direct reverse dependents)'
                        who='the touched crate(s) and their direct normal-dependency users run their tests, and one cargo check covers the rest'
                    fi
                    touched=$(bash "$TREE/scripts/gate_touched_crates.sh" --dry-run ${diff:+--diff-from "$diff"} 2>/dev/null | sed -n "s/^gate_touched_crates: $list: //p")
                    if [ "$EVENT" = pull_request ]; then
                        if [ "$touched" = "(none)" ]; then touched=""; fi
                    elif ! listed_in_workspace "$touched"; then
                        printf 'ENV: gate_touched_crates --dry-run gave no readable "%s" list: "%s"\n' "$list" "$touched" >&2; return 2
                    fi
                    printf 'tier=quick\ncrates=%s\ntargets=%s\ncheck_workspace=1\nreason=%s: %s -- rule (i): %s; plus %s tree-reader target(s) from %s\n' \
                        "$touched" "$(tree_targets)" "$prefix" "$rule" "$who" "$nreg" "${REGISTRY:-the sources}" ;;
                # Rule (ii): a ROOT manifest stays full at the PR, in the queue and
                # on push alike — a dependency bump is exactly where compile-level
                # integration breaks, and its blast radius is the whole workspace.
                *) printf 'tier=full\nreason=%s: %s\n' "$prefix" "$rule" ;;
            esac ;;
        selection=quick*|selection=none*) printf 'tier=quick\ncrates=%s\ntargets=%s\nreason=%s: %s; plus %s tree-reader target(s) from %s\n' "$crates" "$(tree_targets)" "$prefix" "$rule" "$nreg" "${REGISTRY:-the sources}" ;;
        *) printf 'ENV: gate_touched_crates --print-selection gave "%s"\n' "$sel" >&2; return 2 ;;
    esac
}

# The diff between a base revision and HEAD, as paths, into a file. Two-dot on
# purpose: for a merge or a squash the base IS an ancestor of HEAD, so
# base..HEAD and base...HEAD name the same tree comparison, and the two-dot form
# needs no merge-base — which a shallow CI checkout usually cannot compute.
diff_into() { # $1 = out file, $2 = base rev
    # --no-renames (#3664, found by aprender-b3): git's default rename
    # detection makes --name-only print only the NEW path of a rename, so a
    # move crates/x/src/lib.rs -> docs/audits/lib.rs would list one docs path
    # and read as docs-only (tier=none: zero tests for a removed source file).
    # Both sides of every rename are touched paths.
    git -C "$ROOT" diff --no-renames --name-only "$2" HEAD > "$1" 2>/dev/null
}

# push_reuse_why: prints nothing when a push may reuse the merge_group result
# it was handed (T36); otherwise ONE line saying why not. Each refusal ends in a
# `# R-<NAME>` marker for scripts/check_ci_push_reuse.sh --self-test.
push_reuse_why() {
    local head gsha
    gsha=$(printenv GITHUB_SHA || true)  # the event's own sha, when Actions set one
    [[ $MG_RUN =~ ^[0-9]+$ ]] || { echo "no merge_group workspace-test run to reuse (run id '${MG_RUN:-none}')"; return; } # R-MGRUN
    head=$(git -C "$ROOT" rev-parse -q --verify HEAD 2>/dev/null || true)
    [ -n "$head" ] && [ "$MG_SHA" = "$head" ] || { echo "merge_group run $MG_RUN tested ${MG_SHA:-no sha}, not HEAD ${head:-?}"; return; } # R-MGSHA
    [ -z "$gsha" ] || [ "$gsha" = "$head" ] || { echo "GITHUB_SHA $gsha is not HEAD $head"; return; } # R-GHSHA
    [ "$MG_CONCLUSION" = success ] || { echo "merge_group run $MG_RUN's workspace-test concluded ${MG_CONCLUSION:-nothing}, not success"; return; } # R-MGCONCL
}

decide() {
    local df rc=0
    case "$EVENT" in
        schedule|workflow_dispatch)
            printf 'tier=full\nreason=%s event: the whole workspace, every feature-gated suite -- FULL lives here (coverage-nightly, full-nightly, the pre-publish dogfood; 67-E2 decision D-1)\n' "$EVENT" ;;
        push)
            # A push to main is the merge queue landing one or more commits (it
            # rebase-merges), so the push's own diff is PUSH_BEFORE..HEAD, below. It
            # used to be a flat `full`, which is how every landing paid an hour for
            # work the PR and the queue had both already measured.
            local base how why=""
            # #5172: a TAG push (the release tag) runs the whole workspace. The queue result on
            # the tagged commit is never cited and no diff is refined: v0.71.0's tag push reused
            # it and ran no workspace test at all.
            local gref; gref=$(printenv GITHUB_REF || true)
            case "$gref" in refs/tags/*) printf 'tier=full\nreason=push of tag %s: a release tag runs the whole workspace -- never a reused merge_group result, never a refined diff (#5172)\n' "${gref#refs/tags/}"; return 0 ;; esac # R-TAGREF
            if [ "$MG_GIVEN" = 1 ]; then
                why=$(push_reuse_why)
                if [ -z "$why" ]; then
                    printf 'tier=reuse\ncite=%s\nreason=push: merge_group run %s tested this very commit (%s) and its workspace-test succeeded -- the same sha measured twice (T36)\n' "$MG_RUN" "$MG_RUN" "${MG_SHA:0:9}"
                    return 0
                fi
            fi
            # The queue REBASE-merges, so one push to main carries N commits and
            # HEAD^1..HEAD sees only the last (operator ruling 2026-10-22 14:57Z). The
            # push's own range is github.event.before..github.event.after (PUSH_BEFORE..HEAD).
            # A missing, all-zero (a new ref) or non-commit before cannot name
            # that range, and a one-commit guess would under-test a multi-commit landing:
            # it FAILS CLOSED to full (never a HEAD^1 fallback).
            local pb; pb=$(printenv PUSH_BEFORE || true)
            if ! { [[ $pb =~ ^[0-9a-f]{40}$ ]] && [ "$pb" != 0000000000000000000000000000000000000000 ] \
                && git -C "$ROOT" cat-file -e "$pb^{commit}" 2>/dev/null; }; then
                printf 'tier=full\nreason=push: github.event.before "%s" is missing, all-zero or not a commit here -- the pushed range cannot be derived, so this falls closed to full (never HEAD^1..HEAD)\n' "${pb:-unset}"; return 0 # R-PUSHBEFORE
            fi
            base="$pb"; how="the push's own range, github.event.before..after (${pb:0:9}..HEAD)"
            [ -z "$why" ] || how="$how; merge_group not reused: $why"
            df=$(mktemp "${TMPDIR:-/tmp}/ci-tier-diff.XXXXXX"); SCRATCH+=("$df")
            if ! diff_into "$df" "$base"; then rm -f "$df"; printf 'tier=full\nreason=push: git diff %s..HEAD failed -- the pushed diff cannot be derived, so this falls closed to full\n' "$base"; return 0; fi
            if [ ! -s "$df" ]; then rm -f "${df:?}"; printf 'tier=full\nreason=push: diff %s..HEAD is empty -- fail closed to full, never none\n' "$base"; return 0; fi # R-PUSHEMPTY
            selection "push: $how" "$df" || rc=$?
            rm -f "$df"; return $rc ;;
        merge_group)
            # Operator 2026-10-17 (cop window), verbatim: "we are not gaiting on night this is a
            # boondoggle, only gating on tags/release". The queue runs the SAME selection a PR
            # head does, over the entry's diff: MG_BASE_SHA (github.event.merge_group.base_sha =
            # the PRIOR ENTRY's head, main's tip for the first) .. HEAD. HEAD^1..HEAD would
            # see only the last commit of a multi-commit entry. Full is forced by the usual rules (root manifest, lock,
            # ci files, foundation crate) and by any diff that cannot be derived. A TAG push is
            # the full gate (push case, #5172). `none` (docs-only) is none here too.
            local df mgb; mgb=$(printenv MG_BASE_SHA || true)
            if [ -z "$mgb" ] || ! git -C "$ROOT" cat-file -e "$mgb^{commit}" 2>/dev/null; then
                printf 'tier=full\nreason=merge_group: base sha "%s" unavailable, so the group diff cannot be derived -- fail closed to full\n' "${mgb:-unset}"; return
            fi
            df=$(mktemp "${TMPDIR:-/tmp}/ci-tier-diff.XXXXXX"); SCRATCH+=("$df")
            if ! diff_into "$df" "$mgb"; then rm -f "${df:?}"; printf 'tier=full\nreason=merge_group: git diff %s..HEAD failed -- fail closed to full\n' "$mgb"; return; fi
            # The queue never answers none for an EMPTY diff (an empty group lands no path to prove
            # it is docs-only; sign-off r1 of #5468): only a non-empty docs-only diff is none.
            if [ ! -s "$df" ]; then rm -f "${df:?}"; printf 'tier=full\nreason=merge_group: group diff %s..HEAD is empty -- fail closed to full, never none\n' "$mgb"; return; fi
            selection "merge_group: group diff $mgb..HEAD (quick tier; full only on tag/release)" "$df" || rc=$?
            rm -f "${df:?}"; return ${rc:-0} ;;
        pull_request)
            selection "pull_request" "$DIFF_FROM" || return $? ;;
        *) printf 'ENV: unknown event "%s" — refusing to guess a tier\n' "$EVENT" >&2; return 2 ;;
    esac
}

tier_of_record() { # -> filterset= + tier_of_record_* KEY=VALUE lines; 1 on an unusable table
    local out rc=0
    out=$(python3 "$TREE/scripts/lib/test_tier.py" filterset --tsv "$TSV" 2>&1) || rc=$?
    if [ "$rc" != 0 ]; then printf 'DATA: %s\n' "$out" >&2; return 1; fi
    printf '%s\n' "$out"
}

union_touched() { # the tier of record OR the touched crates OR the tree-reader targets; 1 on an unusable table, 2 on ENV
    local tor dec crates targets expr pkgs trfs
    tor=$(tier_of_record) || return 1
    dec=$(decide) || return $?
    printf '%s\n' "$dec"
    if printf '%s\n' "$dec" | grep -qx 'tier=full'; then
        # Fail OPEN, towards more tests: the full suite runs, so a filterset would
        # only be a narrowing nobody asked for.
        printf 'union_touched_crates=\n'
        printf '%s\n' "$tor" | grep -v '^filterset='
        return 0
    fi
    crates=$(printf '%s\n' "$dec" | sed -n 's/^crates=//p')
    targets=$(printf '%s\n' "$dec" | sed -n 's/^targets=//p')
    expr=$(printf '%s\n' "$tor" | sed -n 's/^filterset=//p')
    # The quick tier's own targets go through the SAME token->clause translation
    # ci.yml uses, so the union can never disagree with the step about what a
    # token means. Exactly one filterset= line is printed, or a consumer would
    # have to guess which of two it owed.
    trfs=""; if [ -n "$targets" ]; then trfs=$(filterset_from_targets "$targets") || return 2; fi
    pkgs=$(printf '%s' "$crates" | awk '{ for (i = 1; i <= NF; i++) printf "%spackage(=%s)", (i > 1 ? " | " : ""), $i }')
    case "$crates" in
        "") printf 'filterset=%s' "$expr" ;;
        *)  printf 'filterset=%s | (%s)' "$expr" "$pkgs" ;;
    esac
    if [ -n "$trfs" ]; then printf ' | %s\n' "$trfs"; else printf '\n'; fi
    printf 'union_touched_crates=%s\n' "$crates"
    printf '%s\n' "$tor" | grep -v '^filterset='
}

self_test() {
    local td n=0 red=0 out rc leaf
    # Depth guard: a self-test never starts inside another one. The marker is
    # exported, so a case below that reaches --self-test (or any future path back
    # into this function) refuses at once instead of fanning out again.
    if [ -n "${CI_TEST_TIER_SELF_TEST_PID:-}" ]; then
        printf 'ci_test_tier: refusing a nested self-test (outer self-test pid %s)\n' "$CI_TEST_TIER_SELF_TEST_PID" >&2; return 2
    fi
    # #5172: a tag-push run's own GITHUB_REF would turn every push row below full.
    unset GITHUB_REF
    export CI_TEST_TIER_SELF_TEST_PID=$$
    td=$(mktemp -d "${TMPDIR:-/tmp}/ci-tier.XXXXXX"); SCRATCH+=("$td"); trap 'rm -rf "${td:?}"' RETURN
    # One decision, many rows. Each full decision re-runs check_tree_reader_tests.sh
    # (~23s, it re-derives the registry from the sources), so a fixture is DECIDED
    # once into a file and every assertion about it replays that file with its exit
    # code. Same output, same rc — the rows are not weakened, only the wall clock.
    cap() { local name=$1 r=0; shift; "$@" > "$td/$name.out" 2>&1 || r=$?; printf '%s' "$r" > "$td/$name.rc"; }
    replay() { printf 'cat "%s/%s.out"; exit "$(cat "%s/%s.rc")"' "$td" "$1" "$td" "$1"; }
    # r4: "owed FULL" is two facts at once: the tier line is exactly tier=full AND no quick-only line
    # (crates=/targets=/check_workspace=) rides along. Empty or failed output is NOT a pass: it prints
    # BAD-EMPTY, never the OK token (the old `| grep -c || true` printed 0 on an empty capture).
    full_only() { # full_only <capture-name-or-script...> -> prints OK-FULL-ONLY or BAD-*
        local o r=0
        o=$(bash -c "$1" 2>&1) || r=$?
        [ "$r" = 0 ] || { echo "BAD-RC-$r"; return 0; }
        [ -n "$o" ] || { echo BAD-EMPTY; return 0; }
        grep -qx 'tier=full' <<< "$o" || { echo BAD-NOT-FULL; return 0; }
        if grep -qE '^(crates|targets|check_workspace)=' <<< "$o"; then echo BAD-QUICK-LINE-LEAK; else echo OK-FULL-ONLY; fi
    }
    row() { local want=$1 label=$2 pat=$3; shift 3; n=$((n + 1)); rc=0; out=$("$@" 2>&1) || rc=$?
        if [ "$rc" = "$want" ] && printf '%s\n' "$out" | grep -qE -- "$pat"; then printf 'ok    row %-2s rc=%s  %s\n' "$n" "$rc" "$label"
        else printf 'FAIL  row %-2s rc=%s (wanted %s, must match /%s/)  %s\n' "$n" "$rc" "$want" "$pat" "$label"; printf '%s\n' "$out" | sed 's/^/        /'; red=1; fi; }
    T=$0
    # File-shaped assertions. `row` can call a shell FUNCTION, which keeps the
    # quoting out of `bash -c` and gives an exact-text verdict.
    contains_all() { # FILE PAT... -> ALL-PRESENT, or the first missing pattern and rc 1
        local f=$1 pat
        shift
        for pat in "$@"; do
            if ! grep -qF -- "$pat" "$f"; then printf 'MISSING %s\n' "$pat"; return 1; fi
        done
        printf 'ALL-PRESENT\n'
    }
    lacks() { if grep -qF -- "$2" "$1"; then printf 'STILL-PRESENT %s\n' "$2"; return 1; fi; printf 'ABSENT\n'; }
    full_ok() { if ! grep -qx 'tier=full' "$1"; then printf 'NOT-FULL\n'; return 1; fi
        if grep -q '^filterset=' "$1"; then printf 'FULL-WITH-A-FILTERSET\n'; return 1; fi; printf 'FULL-NO-FILTERSET\n'; }
    fs_of() { sed -n 's/^targets=//p' "$1" | bash "$T" --filterset; } # a captured decision's targets -> the expression ci.yml runs
    clauses_vs_tokens() { # FILE -> EQUAL | DIFFER: one clause per TOKEN, nothing dropped, nothing invented
        local tg ntok ncl
        tg=$(sed -n 's/^targets=//p' "$1"); ntok=$(printf '%s' "$tg" | wc -w | tr -d ' ')
        ncl=$(printf '%s' "$tg" | bash "$T" --filterset | tr '|' '\n' | wc -l | tr -d ' ')
        if [ "$ntok" = "$ncl" ]; then printf 'EQUAL\n'; else printf 'DIFFER tokens=%s clauses=%s\n' "$ntok" "$ncl"; fi
    }
    all_translated() { # FILE -> NONE-LEFT: every registry token became a clause
        local e
        e=$(fs_of "$1")
        if [ -z "$e" ]; then printf 'EMPTY\n'; elif printf '%s' "$e" | grep -q ':--'; then printf 'LEFTOVER\n'; else printf 'NONE-LEFT\n'; fi
    }
    # Recursion rows FIRST: with any of them broken, every case below can start a
    # self-test of its own, so they must go red before the first case runs. Each
    # call is bounded by `timeout 30` (it signals its whole process group) and
    # reads /dev/null, so a broken guard fails this row instead of fanning out.
    bounded() { timeout 30 "$@" < /dev/null; }
    row 2 "a nested --self-test refuses at once (depth guard), never a second case table" 'refusing a nested self-test' bounded bash "$T" --self-test
    row 0 "SELF_TEST=1 in the environment is ignored: the --filterset that was asked for runs, not a self-test" '^\(package\(apr-cli\) & kind\(lib\)\)$' bounded env SELF_TEST=1 bash "$T" --filterset 'apr-cli:--lib'
    row 0 "FILTERSET=1 in the environment is ignored: --event schedule still decides a tier" '^tier=full' bounded env FILTERSET=1 bash "$T" --event schedule
    row 0 "a self-test case's child inherits no SELF_TEST" '^UNSET$' bounded bash -c 'printf "%s\n" "${SELF_TEST-UNSET}"'
    row 0 "schedule -> full (FULL still lives on the nightlies — decision D-1)" '^tier=full' bash "$T" --event schedule
    row 0 "workflow_dispatch -> full" '^tier=full' bash "$T" --event workflow_dispatch
    row 2 "unknown event -> ENV (exit 2), never a guess" 'refusing to guess' bash "$T" --event release
    printf 'scripts/foo.sh\n' > "$td/d-scripts.txt"
    cap pr-scripts bash "$T" --event pull_request --diff-from "$td/d-scripts.txt"
    row 0 "pull_request, scripts-only diff -> quick with NO crates" '^crates=$' bash -c "$(replay pr-scripts)"
    row 0 "  ...and the tree-reader targets are in it (readme_contract, the reader that bit #3039)" 'aprender-core:--test:readme_contract' bash -c "$(replay pr-scripts)"
    row 0 "  ...including the lib module whose unit test reads a baseline (aprender-contracts)" 'aprender-contracts:--lib:' bash -c "$(replay pr-scripts)"
    printf 'Cargo.toml\n' > "$td/d-root.txt"
    row 0 "pull_request, root Cargo.toml touched -> full (fail closed)" '^tier=full' bash "$T" --event pull_request --diff-from "$td/d-root.txt"
    printf 'crates/aprender-core/src/lib.rs\n' > "$td/d-core.txt"
    cap pr-cap bash "$T" --event pull_request --diff-from "$td/d-core.txt"
    row 0 "pull_request over the cap (aprender-core) -> quick, NOT an hour of full workspace tests" '^tier=quick' bash -c "$(replay pr-cap)"
    row 0 "  ...with check_workspace=1: ONE cargo check --workspace covers every reverse dependent (rule (i))" '^check_workspace=1$' bash -c "$(replay pr-cap)"
    row 0 "  ...and the touched crate itself still runs its tests" '^crates=.*aprender-core' bash -c "$(replay pr-cap)"
    row 0 "pull_request WITHIN the cap emits NO check_workspace line (the workspace check is not free)" '^NO-CHECK-WORKSPACE$' bash -c "if bash '$T' --event pull_request --diff-from '$td/d-leaf.txt' | grep -q '^check_workspace='; then echo HAS-CHECK-WORKSPACE; else echo NO-CHECK-WORKSPACE; fi"
    leaf=$(cargo metadata --no-deps --format-version 1 2>/dev/null | jq -r '[.packages[]|select(.manifest_path|test("/crates/"))] | (map(.name) - (map(.dependencies[]?.name)|unique)) | sort | .[0]')
    printf 'crates/%s/src/lib.rs\n' "$leaf" > "$td/d-leaf.txt"
    row 0 "pull_request, a leaf crate ($leaf) touched -> quick with that crate" "^crates=.*$leaf" bash "$T" --event pull_request --diff-from "$td/d-leaf.txt"
    # The quick tier's list is derived from the sources on every decision (no
    # registry file to drift): the derived list is what the tier names.
    row 0 "pull_request: the quick tier names the DERIVED tree readers (readme_contract) with no registry file present" 'aprender-core:--test:readme_contract' bash "$T" --event pull_request --diff-from "$td/d-scripts.txt"
    # merge_group (operator 2026-10-17: the queue runs the QUICK tier, full only on tag/release).
    # The queue runs the PR's own selection over the entry's diff, MG_BASE_SHA..HEAD.
    mkqueue() { # $1 dir, $2 touched path -> HEAD = merge(main tip, PR head), a queue ref's shape
        local d=$1 f=$2
        git init -q -b main "$d"
        ( cd "$d" \
          && export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
          && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null \
          && git commit -q --allow-empty -m base \
          && git branch pr \
          && printf 'moved\n' > main-moved.txt && git add -A && git commit -q -m "main moved under the PR" \
          && git checkout -q pr && mkdir -p "$(dirname "$f")" && printf 'x\n' > "$f" && git add -A && git commit -q -m "the PR" \
          && git checkout -q main && git merge -q --no-ff -m "queue merge" pr )
    }
    mkqueue "$td/q-leaf" "crates/$leaf/src/lib.rs"
    mkqueue "$td/q-root" "Cargo.toml"
    mkqueue "$td/q-cap"  "crates/aprender-core/src/lib.rs"
    mkgroup() { # $1 dir -> base; c1 touches root Cargo.toml; c2 (HEAD) touches only a leaf crate (base is TWO commits back, so HEAD^1 != base)
        local d=$1
        git init -q -b main "$d"
        ( cd "$d" \
          && export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
          && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null \
          && git commit -q --allow-empty -m base \
          && printf 'x\n' > Cargo.toml && git add -A && git commit -q -m "group entry 1: root manifest" )
        # bashrs disable-next-line=SEC010
        mkdir -p "$d/crates/${leaf:?}/src"
        ( cd "$d" \
          && export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
          && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null \
          && printf 'x\n' > "crates/${leaf:?}/src/lib.rs" && git add -A && git commit -q -m "group entry 2: leaf" )
    }
    mkgroup "$td/g-stack"
    rootc() { git -C "$1" rev-list --max-parents=0 HEAD; } # a fixture's first commit = the group's base
    mgrun() { local b=$1; shift; env MG_BASE_SHA="$b" bash "$T" --event merge_group "$@"; }
    cap mg-leaf mgrun "$(rootc "$td/q-leaf")" --repo-root "$td/q-leaf"
    row 0 "merge_group, group diff touches a leaf crate -> tier=quick (the queue runs the quick tier)" '^tier=quick$' bash -c "$(replay mg-leaf)"
    row 0 "  ...with that crate selected ($leaf)" "^crates=.*$leaf" bash -c "$(replay mg-leaf)"
    row 0 "  ...the reason names the group diff, so the path taken is auditable" 'group diff .*\.\.HEAD' bash -c "$(replay mg-leaf)"
    row 0 "  ...and no check_workspace line within the cap" '^NO-CHECK-WORKSPACE$' bash -c "if grep -q '^check_workspace=' '$td/mg-leaf.out'; then echo HAS; else echo NO-CHECK-WORKSPACE; fi"
    cap mg-stack mgrun "$(rootc "$td/g-stack")" --repo-root "$td/g-stack"
    row 0 "merge_group whose base is 2 commits back, the FIRST touches a root Cargo.toml and the second a leaf -> tier=full (base..HEAD, not HEAD^1)" '^tier=full$' bash -c "$(replay mg-stack)"
    row 0 "  ...citing the root-manifest rule" 'root Cargo.toml' bash -c "$(replay mg-stack)"
    sed 's|diff_into "\$df" "\$mgb"; then rm -f "\${df:?}"|diff_into "$df" HEAD^1; then rm -f "${df:?}"|' "$T" > "$td/mutant-head1.sh"
    row 0 "  (mutant file really differs from the script)" '^DIFFERS$' bash -c "if cmp -s '$T' '$td/mutant-head1.sh'; then echo SAME; else echo DIFFERS; fi"
    row 0 "MUTANT: a merge_group arm that diffs HEAD^1 instead of MG_BASE_SHA sees only the last commit -> quick, row above goes RED" '^MUTANT-QUICK$' bash -c "o=\$(MG_BASE_SHA='$(rootc "$td/g-stack")' bash '$td/mutant-head1.sh' --event merge_group --repo-root '$td/g-stack'); if grep -q '^tier=quick$' <<< \"\$o\"; then echo MUTANT-QUICK; else echo MUTANT-FULL; fi"
    # Rebase-merge: one push carries N commits; the range is github.event.before..after, not HEAD^1..HEAD.
    pbrun() { local b=$1; shift; env PUSH_BEFORE="$b" bash "$T" --event push --repo-root "$td/g-stack" "$@"; }
    row 0 "push of a 2-commit rebase landing, before = the old tip, the FIRST commit touches a root Cargo.toml -> tier=full (before..HEAD, not HEAD^1)" '^tier=full$' bash -c "$(declare -f pbrun); T='$T'; td='$td'; o=\$(pbrun '$(rootc "$td/g-stack")') || exit \$?; printf '%s\\n' \"\$o\" | head -n1"
    row 0 "  ...the reason names before..after" 'github.event.before' bash -c "$(declare -f pbrun); T='$T'; td='$td'; pbrun '$(rootc "$td/g-stack")'"
    row 0 "push with an all-zero before (new ref / force-push) -> tier=full, fail closed (never HEAD^1..HEAD)" '^OK-FULL-ONLY$' full_only "$(declare -f pbrun); T='$T'; td='$td'; pbrun 0000000000000000000000000000000000000000"
    row 0 "push with a before that is not a commit here -> tier=full, fail closed" '^OK-FULL-ONLY$' full_only "$(declare -f pbrun); T='$T'; td='$td'; pbrun 0123456789abcdef0123456789abcdef01234567"
    row 0 "push with PUSH_BEFORE unset -> tier=full, fail closed" '^OK-FULL-ONLY$' full_only "T='$T'; td='$td'; env -u PUSH_BEFORE bash \"\$T\" --event push --repo-root \"\$td/g-stack\""
    row 0 "  ...a before that is not a commit here names that reason (deleting the cat-file -e check turns this RED)" 'not a commit here' bash -c "$(declare -f pbrun); T='$T'; td='$td'; pbrun 0123456789abcdef0123456789abcdef01234567"
    sed 's|\&\& git -C "\$ROOT" cat-file -e "\$pb^{commit}" 2>/dev/null||' "$T" > "$td/mutant-nocat.sh"
    row 0 "  (cat-file mutant file really differs from the script)" '^DIFFERS$' bash -c "if cmp -s '$T' '$td/mutant-nocat.sh'; then echo SAME; else echo DIFFERS; fi"
    row 0 "MUTANT: a push arm without the cat-file -e commit check lets a non-commit before through -> the reason row above goes RED" '^MUTANT-NO-REASON$' bash -c "o=\$(PUSH_BEFORE=0123456789abcdef0123456789abcdef01234567 bash '$td/mutant-nocat.sh' --event push --repo-root '$td/g-stack' 2>&1); if grep -q 'not a commit here' <<< \"\$o\"; then echo STILL-NAMED; else echo MUTANT-NO-REASON; fi"
    row 0 "push whose before..HEAD range is leaf-only (before = HEAD^1) -> tier=quick (the range is honoured, not blanket full)" '^tier=quick$' bash -c "$(declare -f pbrun); T='$T'; td='$td'; o=\$(pbrun '$(git -C "$td/g-stack" rev-parse HEAD^1)') || exit \$?; printf '%s\\n' \"\$o\" | head -n1"
    sed 's|pb=\$(printenv PUSH_BEFORE \|\| true)|pb=$(printenv PUSH_BEFORE \|\| true); case "$pb" in ""\|0*) pb=$(git -C "$ROOT" rev-parse HEAD^1) ;; esac|' "$T" > "$td/mutant-nopb.sh"
    row 0 "  (push mutant file really differs from the script)" '^DIFFERS$' bash -c "if cmp -s '$T' '$td/mutant-nopb.sh'; then echo SAME; else echo DIFFERS; fi"
    row 0 "MUTANT: a push arm that falls open to HEAD^1 on a missing/zero before -> quick, the fail-closed rows go RED" '^MUTANT-QUICK$' bash -c "o=\$(PUSH_BEFORE=0000000000000000000000000000000000000000 bash '$td/mutant-nopb.sh' --event push --repo-root '$td/g-stack'); if grep -q '^tier=quick$' <<< \"\$o\"; then echo MUTANT-QUICK; else echo MUTANT-FULL; fi"
    sed 's|pb=\$(printenv PUSH_BEFORE \|\| true)|pb=$(git -C "$ROOT" rev-parse HEAD^1)|' "$T" > "$td/mutant-ignorepb.sh"
    row 0 "MUTANT: a push arm that ignores PUSH_BEFORE and uses HEAD^1 sees one commit -> quick over the 2-commit landing, the before..HEAD full row goes RED" '^MUTANT-QUICK$' bash -c "o=\$(PUSH_BEFORE='$(rootc "$td/g-stack")' bash '$td/mutant-ignorepb.sh' --event push --repo-root '$td/g-stack'); if grep -q '^tier=quick$' <<< \"\$o\"; then echo MUTANT-QUICK; else echo MUTANT-FULL; fi"
    # A 3-commit landing whose MIDDLE commit is the bad one: neither the first nor the last commit sees it.
    mkmid() { # $1 dir; c1 leaf, c2 root Cargo.toml (the bad middle), c3 leaf
        local d=$1
        git init -q -b main "$d"
        # bashrs disable-next-line=SEC010
        mkdir -p "$d/crates/${leaf:?}/src"
        ( cd "$d" \
          && export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
          && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null \
          && git commit -q --allow-empty -m base \
          && printf '1\n' > "crates/${leaf:?}/src/lib.rs" && git add -A && git commit -q -m "landing 1: leaf" \
          && printf 'x\n' > Cargo.toml && git add -A && git commit -q -m "landing 2: root manifest (the bad middle)" \
          && printf '2\n' > "crates/${leaf:?}/src/lib.rs" && git add -A && git commit -q -m "landing 3: leaf" )
    }
    mkmid "$td/g-mid"
    row 0 "push of a 3-commit landing whose MIDDLE commit touches a root Cargo.toml -> tier=full (a bad middle is not hidden by good ends)" '^tier=full$' bash -c "o=\$(env PUSH_BEFORE='$(rootc "$td/g-mid")' bash '$T' --event push --repo-root '$td/g-mid') || exit \$?; printf '%s\\n' \"\$o\" | head -n1"
    row 0 "MUTANT: HEAD^1 instead of before sees only the last commit of the same landing -> quick, the middle-bad row goes RED" '^MUTANT-QUICK$' bash -c "o=\$(PUSH_BEFORE='$(rootc "$td/g-mid")' bash '$td/mutant-ignorepb.sh' --event push --repo-root '$td/g-mid'); if grep -q '^tier=quick$' <<< \"\$o\"; then echo MUTANT-QUICK; else echo MUTANT-FULL; fi"
    cap mg-root mgrun "$(rootc "$td/q-root")" --repo-root "$td/q-root"
    row 0 "merge_group, the group touched a ROOT manifest -> tier=full (rule (ii))" '^tier=full$' bash -c "$(replay mg-root)"
    row 0 "  ...exactly tier=full and no quick line leaks" '^OK-FULL-ONLY$' full_only "$(replay mg-root)"
    cap mg-nobase env -u MG_BASE_SHA bash "$T" --event merge_group --repo-root "$td/q-leaf"
    row 0 "merge_group with MG_BASE_SHA unset -> tier=full (fail closed)" '^tier=full$' bash -c "$(replay mg-nobase)"
    row 0 "  ...exactly tier=full and no quick line, naming the unavailable base" '^OK-FULL-ONLY$' full_only "$(replay mg-nobase)"
    cap mg-badbase mgrun "0123456789abcdef0123456789abcdef01234567" --repo-root "$td/q-leaf"
    row 0 "merge_group with MG_BASE_SHA not a commit -> tier=full (fail closed)" '^tier=full$' bash -c "$(replay mg-badbase)"
    row 0 "  ...exactly tier=full and no quick line" '^OK-FULL-ONLY$' full_only "$(replay mg-badbase)"
    cap mg-emptybase mgrun "" --repo-root "$td/q-leaf"
    row 0 "merge_group with MG_BASE_SHA empty -> tier=full (fail closed)" '^OK-FULL-ONLY$' full_only "$(replay mg-emptybase)"
    cap mg-empty mgrun "$(git -C "$td/q-leaf" rev-parse HEAD)" --repo-root "$td/q-leaf"
    row 0 "merge_group with an EMPTY group diff (MG_BASE_SHA == HEAD) -> tier=full, never none (sign-off r1 of #5468)" '^OK-FULL-ONLY$' full_only "$(replay mg-empty)"
    row 0 "  ...and the reason says the diff is empty" 'is empty' bash -c "$(replay mg-empty)"
    sed '/group diff %s..HEAD is empty/d' "$T" > "$td/mutant-empty.sh"
    row 0 "  (mutant file really differs from the script)" '^DIFFERS$' bash -c "if cmp -s '$T' '$td/mutant-empty.sh'; then echo SAME; else echo DIFFERS; fi"
    row 0 "MUTANT: a merge_group arm without the empty-diff guard answers none -> the row above goes RED" '^MUTANT-NONE$' bash -c "o=\$(MG_BASE_SHA=\"\$(git -C '$td/q-leaf' rev-parse HEAD)\" bash '$td/mutant-empty.sh' --event merge_group --repo-root '$td/q-leaf'); if grep -q '^tier=none$' <<< \"\$o\"; then echo MUTANT-NONE; else echo SURVIVED; fi"
    cap mg-cap mgrun "$(rootc "$td/q-cap")" --repo-root "$td/q-cap"
    row 0 "merge_group over the cap -> tier=quick with check_workspace=1, as pull_request does" '^check_workspace=1$' bash -c "$(replay mg-cap)"
    row 0 "  ...tier=quick, not full" '^tier=quick$' bash -c "$(replay mg-cap)"
    row 0 "  ...and the touched crate itself still runs its tests" '^crates=.*aprender-core' bash -c "$(replay mg-cap)"
    row 0 "MUTANT: a nonzero replay rc cannot pass full_only (BAD-RC-3)" '^BAD-RC-3$' full_only "echo tier=full; exit 3"
    row 0 "MUTANT: an empty capture is BAD-EMPTY, never a pass" '^BAD-EMPTY$' full_only "true"
    row 0 "MUTANT: a quick tier is BAD-NOT-FULL under full_only" '^BAD-NOT-FULL$' full_only "echo tier=quick; echo crates=aprender-core"
    cap push-empty env PUSH_BEFORE="$(git -C "$td/q-leaf" rev-parse HEAD)" bash "$T" --event push --repo-root "$td/q-leaf"
    row 0 "push with an EMPTY diff (github.event.before == HEAD) -> tier=full, never none" '^OK-FULL-ONLY$' full_only "$(replay push-empty)"
    row 0 "  ...and the reason says the diff is empty" 'is empty' bash -c "$(replay push-empty)"
    sed '/R-PUSHEMPTY/d' "$T" > "$td/mutant-pempty.sh"
    row 0 "  (push mutant file really differs from the script)" '^DIFFERS$' bash -c "if cmp -s '$T' '$td/mutant-pempty.sh'; then echo SAME; else echo DIFFERS; fi"
    row 0 "MUTANT: a push arm without the empty-diff guard answers none -> the row above goes RED" '^MUTANT-NONE$' bash -c "o=\$(PUSH_BEFORE=\"\$(git -C '$td/q-leaf' rev-parse HEAD)\" bash '$td/mutant-pempty.sh' --event push --repo-root '$td/q-leaf'); if grep -q '^tier=none$' <<< \"\$o\"; then echo MUTANT-NONE; else echo MUTANT-SURVIVED; fi"
    cap push-leaf env PUSH_BEFORE="$(git -C "$td/q-leaf" rev-parse HEAD^1)" bash "$T" --event push --repo-root "$td/q-leaf"
    row 0 "push (a queue merge of one PR) -> quick with the PUSH own diff, not the whole workspace" "^crates=.*$leaf" bash -c "$(replay push-leaf)"
    row 0 "  ...and the reason names github.event.before..after, so the diff is auditable" 'github.event.before' bash -c "$(replay push-leaf)"
    cap push-root env PUSH_BEFORE="$(git -C "$td/q-root" rev-parse HEAD^1)" bash "$T" --event push --repo-root "$td/q-root"
    row 0 "push touching a ROOT manifest -> full on main too (rule (ii))" '^tier=full' bash -c "$(replay push-root)"
    cap push-cap env PUSH_BEFORE="$(git -C "$td/q-cap" rev-parse HEAD^1)" bash "$T" --event push --repo-root "$td/q-cap"
    row 0 "push over the cap -> quick + check_workspace=1 (rule (i))" '^check_workspace=1$' bash -c "$(replay push-cap)"
    # The crate's direct users: a change of aprender-compute must run aprender-db's tests off the PR.
    printf 'crates/aprender-compute/src/lib.rs\n' > "$td/d-comp.txt"
    mkqueue "$td/q-comp" "crates/aprender-compute/src/lib.rs"
    cap pr-comp bash "$T" --event pull_request --diff-from "$td/d-comp.txt"
    row 0 "pull_request over the cap keeps the TOUCHED crate only" '^crates=aprender-compute$' bash -c "$(replay pr-comp)"
    cap mg-comp mgrun "$(rootc "$td/q-comp")" --repo-root "$td/q-comp"
    row 0 "merge_group over the cap names a direct user that was not touched (aprender-db)" '^crates[=](.* )?aprender-db( |$)' bash -c "$(replay mg-comp)"
    row 0 "  ...and the touched crate, with check_workspace=1" '^ALL-PRESENT$' contains_all "$td/mg-comp.out" "aprender-compute" "check_workspace=1" "their direct normal-dependency users run their tests"
    cap push-comp env PUSH_BEFORE="$(git -C "$td/q-comp" rev-parse HEAD^1)" bash "$T" --event push --repo-root "$td/q-comp"
    row 0 "push over the cap names a direct user that was not touched (aprender-db)" '^crates[=](.* )?aprender-db( |$)' bash -c "$(replay push-comp)"
    row 0 "  ...and the touched crate, with check_workspace=1" '^ALL-PRESENT$' contains_all "$td/push-comp.out" "aprender-compute" "check_workspace=1" "their direct normal-dependency users run their tests"
    # A list that cannot be read is an ENV error, never a silent fall back to "touched". Stub siblings.
    mkdir -p "$td/stub/scripts"
    printf 'printf "x\\t--lib\\n"\n' > "$td/stub/scripts/check_tree_reader_tests.sh"
    printf 'case "$*" in *--print-selection*) echo "selection=full crates= rule=selection of 9 crate(s) exceeds cap (3)" ;; *) cat "%s/stub/dry.txt" ;; esac\n' "$td" > "$td/stub/scripts/gate_touched_crates.sh"
    sed "s|^TREE=\"\\.\"\$|TREE=\"$td/stub\"|" "$T" > "$td/stubbed.sh"
    stubrun() { printf '%s\n' "$1" > "$td/stub/dry.txt"; env PUSH_BEFORE="$(git -C "$td/q-comp" rev-parse HEAD^1)" bash "$td/stubbed.sh" --event push --repo-root "$td/q-comp"; }
    local sel='gate_touched_crates: selected (touched + direct reverse dependents):'
    row 0 "  (control) stub gate with a readable list -> that list" '^crates=aprender-compute aprender-db$' stubrun "$sel aprender-compute aprender-db"
    row 2 "push over the cap, the list line is missing -> ENV" 'no readable' stubrun 'gate_touched_crates: touched crate(s): aprender-compute'
    row 2 "  ...the list is empty -> ENV" 'no readable' stubrun "$sel "
    row 2 "  ...the list is (none) -> ENV" 'no readable' stubrun "$sel (none)"
    row 2 "  ...the list names a crate that is not in the workspace -> ENV" 'no readable' stubrun "$sel aprender-compute no-such-crate"
    row 0 "push whose diff cannot be derived (root commit, no reflog) -> full (fail closed)" '^tier=full' bash -c "d=$td/p-root; git init -q -b main \"\$d\"; git -C \"\$d\" -c user.name=t -c user.email=t@t commit -q --allow-empty -m only; PUSH_BEFORE=0000000000000000000000000000000000000000 bash '$T' --event push --repo-root \"\$d\""
    # #3658 SQUASH QUEUE: the shape this repo's merge queue actually produces --
    # main moved, then the PR landed as ONE squash commit (one parent).
    mksquash() { # $1 dir, $2 touched path -> HEAD = squash(PR) on a moved main; branch pr = the PR head
        local d=$1 f=$2
        git init -q -b main "$d"
        ( cd "$d" \
          && export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
          && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null \
          && git commit -q --allow-empty -m base \
          && git branch pr \
          && printf 'moved\n' > main-moved.txt && git add -A && git commit -q -m "main moved under the PR" \
          && git checkout -q pr && mkdir -p "$(dirname "$f")" && printf 'x\n' > "$f" && git add -A && git commit -q -m "the PR" \
          && git checkout -q main && git merge -q --squash pr && git commit -q -m "queue squash" )
    }
    mksquash "$td/s-leaf" "crates/$leaf/src/lib.rs"
    mksquash "$td/s-docs" "docs/roadmaps/entries/PMAT-9999.yaml"
    row 0 "  (fixture) the squash queue ref really has ONE parent" '^ONE-PARENT$' bash -c "if git -C '$td/s-leaf' rev-parse -q --verify 'HEAD^2' >/dev/null; then echo TWO; else echo ONE-PARENT; fi"
    cap sq-leaf mgrun "$(git -C "$td/s-leaf" rev-parse HEAD~1)" --repo-root "$td/s-leaf"
    row 0 "merge_group on a SQUASH queue ref, leaf crate -> tier=quick with that crate ($leaf)" "^crates=.*$leaf" bash -c "$(replay sq-leaf)"
    cap sq-docs mgrun "$(git -C "$td/s-docs" rev-parse HEAD~1)" --repo-root "$td/s-docs"
    row 0 "merge_group, a roadmap entry only is NOT docs-only: the fold tests run (#6902)" '^tier=quick$' bash -c "$(replay sq-docs)"
    row 0 "  ...and the quick tier carries the fold test target" 'aprender-ci-tools:--test:rollup_fold' bash -c "$(replay sq-docs)"
    row 0 "push of a SQUASH landing (one parent, no reflog) -> quick over PUSH_BEFORE..HEAD, not full" "^crates=.*$leaf" env PUSH_BEFORE="$(git -C "$td/s-leaf" rev-parse HEAD^1)" bash "$T" --event push --repo-root "$td/s-leaf"
    row 0 "push of a TAG (#5172) -> ONE tier line, full, over the same squash repo: never the refined diff" '^tier=full 1$' bash -c "o=\$(GITHUB_REF=refs/tags/v9.9.9 bash '$T' --event push --repo-root '$td/s-leaf'); printf '%s %s\\n' \"\$(printf '%s\\n' \"\$o\" | grep '^tier=' | head -n1)\" \"\$(printf '%s\\n' \"\$o\" | grep -c '^tier=')\""
    MGARGS="--mg-run 123456 --mg-sha \$(git -C '$td/s-leaf' rev-parse HEAD) --mg-conclusion success"
    row 0 "push of a plain sha WITH a successful merge_group result for HEAD -> reuse (T36 control)" '^tier=reuse$' bash -c "bash '$T' --event push --repo-root '$td/s-leaf' $MGARGS | head -n1"
    row 0 "TAG push of a sha the queue already tested (quick) green -> tier=full, NEVER reuse (sign-off r2 #5468)" '^tier=full$' bash -c "GITHUB_REF=refs/tags/v9.9.9 bash '$T' --event push --repo-root '$td/s-leaf' $MGARGS | head -n1"
    sed 's|refs/tags/\*)|refs/tags/NEVER/*)|' "$T" > "$td/mutant-tagreuse.sh"
    row 0 "  (mutant file really differs from the script)" '^DIFFERS$' bash -c "if cmp -s '$T' '$td/mutant-tagreuse.sh'; then echo SAME; else echo DIFFERS; fi"
    row 0 "MUTANT: a push arm that does not special-case tags reuses the quick MG green on a tag -> the row above goes RED" '^MUTANT-REUSE$' bash -c "o=\$(GITHUB_REF=refs/tags/v9.9.9 bash '$td/mutant-tagreuse.sh' --event push --repo-root '$td/s-leaf' $MGARGS); if grep -q '^tier=reuse$' <<< \"\$o\"; then echo MUTANT-REUSE; else echo SURVIVED; fi"
    # #3658 DOCS-ONLY on a pull_request (paths that exist in this tree).
    printf 'docs/audits/pp-066-plan-quorum.md\ndocs/roadmaps/README.md\n' > "$td/d-docs.txt"
    row 0 "pull_request, audit + roadmap README only -> tier=none (no Rust test reads those paths)" '^tier=none$' bash "$T" --event pull_request --diff-from "$td/d-docs.txt"
    for p in docs/roadmaps/entries/GH-4045.yaml docs/roadmaps/roadmap-base.yaml docs/roadmaps/roadmap.yaml; do
        printf "%s\n" "$p" > "$td/d-fold.txt"
        row 0 "pull_request, ONLY $p (a fold input) -> tier=quick with the fold test, not none (#6902)" "^aprender-ci-tools:--test:rollup_fold|targets=.*aprender-ci-tools:--test:rollup_fold" bash "$T" --event pull_request --diff-from "$td/d-fold.txt"
    done
    printf 'docs/roadmaps/roadmap.yaml\ndocs/roadmaps/entries/PMAT-DELETED-3658.yaml\n' > "$td/d-docs-del.txt"
    row 0 "  ...but a DELETED docs path falls through to quick (a tree reader asserts cited paths exist)" '^tier=quick$' bash "$T" --event pull_request --diff-from "$td/d-docs-del.txt"
    printf 'docs/roadmaps/roadmap.yaml\nscripts/foo.sh\n' > "$td/d-docs-mixed.txt"
    row 0 "  ...and roadmap + ANY non-docs path is not docs-only -> quick" '^tier=quick$' bash "$T" --event pull_request --diff-from "$td/d-docs-mixed.txt"
    printf 'docs/specifications/aprender-monorepo-consolidation.md\n' > "$td/d-spec.txt"
    row 0 "  ...and docs/specifications/ is NOT docs-only (falsification_spec_v10_tests reads it)" '^tier=quick$' bash "$T" --event pull_request --diff-from "$td/d-spec.txt"
    # #3664 RENAME: a source file moved INTO docs/audits/ removes the source.
    # With rename detection on, --name-only lists only the new (docs) path.
    mkrename() { # $1 dir, $2 source path, $3 destination -> HEAD = squash of "git mv $2 $3" on a moved main
        local d=$1 f=$2 t=$3
        git init -q -b main "$d"
        ( cd "$d" \
          && export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
          && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null \
          && mkdir -p "$(dirname "$f")" && printf 'pub fn f() {}\n' > "$f" && git add -A && git commit -q -m base \
          && git branch pr \
          && printf 'moved\n' > main-moved.txt && git add -A && git commit -q -m "main moved under the PR" \
          && git checkout -q pr && mkdir -p "$(dirname "$t")" && git mv "$f" "$t" && git commit -q -m "the PR: a rename out of a crate" \
          && git checkout -q main && git merge -q --squash pr && git commit -q -m "queue squash" )
    }
    mkrename "$td/s-rename" "crates/$leaf/src/lib.rs" "docs/audits/lib.rs"
    row 0 "  (fixture) default git diff --name-only on the rename lists ONLY the new docs path -- the trap is real" '^docs/audits/lib\.rs$' git -C "$td/s-rename" diff --name-only HEAD^1 HEAD
    cap sq-rename mgrun "$(git -C "$td/s-rename" rev-parse HEAD~2)" --repo-root "$td/s-rename"
    row 0 "merge_group, a crate source RENAMED into docs/audits/ -> NOT none (the removed source is a touched path): the crate it left IS selected" "^crates=.*$leaf" bash -c "$(replay sq-rename)"
    row 0 "  ...and it is quick, not none" '^tier=quick$' bash -c "$(replay sq-rename)"
    sed 's| diff --no-renames --name-only | diff --name-only |' "$T" > "$td/mutant-renames.sh"
    cap push-rename env PUSH_BEFORE="$(git -C "$td/s-rename" rev-parse HEAD^1)" bash "$T" --event push --repo-root "$td/s-rename"
    row 0 "push, a crate source RENAMED into docs/audits/ -> the crate it left IS selected (--no-renames; the push arm carries this guard independently of the merge_group arm)" "^crates=.*$leaf" bash -c "$(replay push-rename)"
    row 0 "mutant without --no-renames on the push arm drops the left crate -- the rename rows go RED" 'MUTANT-DROPPED' bash -c "o=\$(PUSH_BEFORE=\$(git -C '$td/s-rename' rev-parse HEAD^1) bash '$td/mutant-renames.sh' --event push --repo-root '$td/s-rename' 2>&1); case \"\$o\" in *\"crates=\"*$leaf*) echo MUTANT-KEPT ;; *) echo MUTANT-DROPPED ;; esac"
    row 0 "ci/sections.yml (#4433) lists the pull_request touched paths through pr_touched_paths.sh, which keeps --no-renames" '^ALL-PRESENT$' contains_all "$TREE/ci/sections.yml" 'bash scripts/ci/pr_touched_paths.sh "origin/${GITHUB_BASE_REF}" HEAD > "$RUNNER_TEMP/touched.txt"'
    row 0 "  ...and the helper diffs with --no-renames" '^ALL-PRESENT$' contains_all "$TREE/scripts/ci/pr_touched_paths.sh" 'git diff --no-renames --name-only "$mb" "$head"'
    # #5391: main moves AFTER the PR branched. The PR touches crates/<leaf>; main's later commit
    # touches crates/other-crate. The PR's touched list must hold the first and never the second.
    mkmoved() { # $1 dir -> branch pr off base touching crates/$leaf; main then touches crates/other-crate
        local d=$1
        git init -q -b main "$d"
        ( cd "$d" \
          && export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
          && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null \
          && mkdir -p "crates/own-crate/src" crates/other-crate/src && printf 'a\n' > "crates/own-crate/src/lib.rs" \
          && printf 'a\n' > crates/other-crate/src/lib.rs && git add -A && git commit -q -m base \
          && git checkout -q -b pr && printf 'b\n' > "crates/own-crate/src/lib.rs" && git commit -q -am "the PR" \
          && git checkout -q main && printf 'c\n' > crates/other-crate/src/lib.rs && git commit -q -am "main moved: other-crate" \
          && git checkout -q pr )
    }
    mkmoved "$td/s-moved"
    PTP="$(cd "$TREE" && pwd)/scripts/ci/pr_touched_paths.sh"  # rows cd into the fixture; TREE may be "."
    row 0 "#5391 PR touched list: the PR's own crate is listed (merge-base diff)" "^crates/own-crate/src/lib\.rs\$" bash -c "cd '$td/s-moved' && bash '$PTP' main HEAD 2>/dev/null"
    row 0 "#5391 ...and a crate only main's later commit touched is NOT listed (own crate present, so not vacuous)" '^NOT-LISTED$' bash -c "cd '$td/s-moved' && o=\$(bash '$PTP' main HEAD 2>/dev/null); case \"\$o\" in *other-crate*) echo LISTED-OR-EMPTY;; *crates/own-crate/*) echo NOT-LISTED;; *) echo LISTED-OR-EMPTY;; esac"
    sed 's|git diff --no-renames --name-only "\$mb" "\$head"|git diff --no-renames --name-only "$base" "$head"|' "$TREE/scripts/ci/pr_touched_paths.sh" > "$td/mutant-tipvstip.sh"
    row 0 "#5391 mutant (tip vs tip, the old behaviour) lists main's crate -- the rows discriminate" '^MUTANT-LISTS-IT$' bash -c "cd '$td/s-moved' && m=\$(bash '$td/mutant-tipvstip.sh' main HEAD 2>/dev/null); case \"\$m\" in *other-crate*) echo MUTANT-LISTS-IT;; *) echo MUTANT-SURVIVES;; esac"
    # --filterset (PMAT-1098, #3084): the quick tier's 26-way `&&` chain of
    # per-crate cargo invocations became ONE build graph + one nextest run over a
    # filterset. These rows pin the token->clause translation in BOTH polarities:
    # every recognised token becomes exactly one clause, and anything else is ENV
    # (exit 2) — a token silently dropped here is a tree-reader target that stops
    # running while the step stays green, which is the failure mode this whole
    # registry exists to prevent.
    row 0 "--filterset: a lib token -> (package & kind(lib))" '^\(package\(apr-cli\) & kind\(lib\)\)$' bash "$T" --filterset 'apr-cli:--lib'
    row 0 "--filterset: a test token -> binary_id(crate::name), nextest's id for an integration target" '^binary_id\(aprender-core::readme_contract\)$' bash "$T" --filterset 'aprender-core:--test:readme_contract'
    row 0 "--filterset: a bins token -> (package & kind(bin)); a bin-only crate has NO lib target" '^\(package\(aprender-compute-xtask\) & kind\(bin\)\)$' bash "$T" --filterset 'aprender-compute-xtask:--bins'
    row 0 "--filterset: two tokens are UNIONed with |" 'kind\(lib\)\) \| binary_id\(' bash "$T" --filterset 'apr-cli:--lib aprender-core:--test:readme_contract'
    row 2 "--filterset: an unknown token -> ENV (exit 2), never a silently dropped target" 'unrecognised target token' bash "$T" --filterset 'apr-cli:--doc'
    row 0 "--build-flags: lib+test tokens -> packages once, --lib once, each --test once (NOT --tests)" '^-p apr-cli -p aprender-core --lib --test readme_contract$' bash "$T" --build-flags 'apr-cli:--lib aprender-core:--lib:foo aprender-core:--test:readme_contract apr-cli:--test:readme_contract'
    row 0 "--build-flags: a bins token -> --bins" '^-p x --bins$' bash "$T" --build-flags 'x:--bins'
    row 2 "--build-flags: an unknown token -> ENV (exit 2)" 'unrecognised target token' bash "$T" --build-flags 'apr-cli:--doc'
    row 2 "--build-flags: no targets -> ENV (exit 2); empty flags would build the WHOLE workspace" 'empty build flags' bash "$T" --build-flags ''
    row 2 "--filterset: no targets -> ENV (exit 2); an empty -E would select the WHOLE workspace" 'empty filterset' bash "$T" --filterset ''
    row 0 "--filterset reads stdin and translates EVERY registry token (no ':--' survives)" '^NONE-LEFT$' all_translated "$td/pr-scripts.out"
    # Per TOKEN, not per registry line: since PMAT-3120 a crate's module rows can
    # collapse into one whole-lib token, so a line count would not be the thing
    # that runs.
    row 0 "--filterset over the registry: one clause per TOKEN (nothing dropped, nothing invented)" '^EQUAL$' clauses_vs_tokens "$td/pr-scripts.out"
    # MUTANT: a copy that drops the tree-reader targets from the quick tier must lose readme_contract — the falsifier discriminates
    sed 's/targets=%s\\n/targets=\\n/; s/"\$(tree_targets)" //' "$T" > "$td/mutant.sh"
    row 0 "mutant without tree-reader targets loses readme_contract (proves the inclusion is load-bearing)" 'MUTANT-LOST' bash -c "if bash '$td/mutant.sh' --event pull_request --diff-from '$td/d-scripts.txt' | grep -q readme_contract; then echo MUTANT-KEPT; else echo MUTANT-LOST; fi"
    # --- PMAT-3119: the tier of record as a filterset. Hermetic: committed fixture + temp copies, no cargo.
    local FX GOLD tor_expr realn
    FX="tests/fixtures/test_tier/tier-small.tsv"; GOLD="tests/fixtures/test_tier/tier-small.filterset.txt"
    tor_expr=$(sed 's/^filterset=//' "$GOLD")
    bash "$T" --tier-of-record --tsv "$FX" > "$td/fx.out" 2>&1 || true
    grep '^filterset=' "$td/fx.out" > "$td/fx-fs.txt" || true
    row 0 "fixture TSV -> the committed GOLDEN filterset, textually (2 lib modules grouped, 1 in another crate, 1 binary)" '^$' diff "$GOLD" "$td/fx-fs.txt"
    row 0 "  ...tier_of_record_tests=8 (the nightly/full rows' 11 tests excluded)" '^tier_of_record_tests=8$' cat "$td/fx.out"
    row 0 "  ...tier_of_record_modules=4" '^tier_of_record_modules=4$' cat "$td/fx.out"
    row 0 "  ...tier_of_record_packages=3" '^tier_of_record_packages=3$' cat "$td/fx.out"
    row 0 "  ...tier_of_record_seconds=10.75 at 2dp (not the table's 152.75)" '^tier_of_record_seconds=10\.75$' cat "$td/fx.out"
    # MUTATION: drop one pr row -> a DIFFERENT filterset, missing exactly that module
    grep -v '^crateA::guard' "$FX" > "$td/mut.tsv"
    bash "$T" --tier-of-record --tsv "$td/mut.tsv" > "$td/mut.out" 2>&1 || true
    grep '^filterset=' "$td/mut.out" > "$td/mut-fs.txt" || true
    row 1 "MUTATION: one pr row deleted -> the filterset DIFFERS from the golden (every row is load-bearing)" '^<' diff "$GOLD" "$td/mut-fs.txt"
    row 0 "  ...the deleted module is absent from it" '^ABSENT$' lacks "$td/mut-fs.txt" "guard"
    row 0 "  ...and the other three atoms survive" '^ALL-PRESENT$' contains_all "$td/mut-fs.txt" "dense" "test(/^(light)::/)" "binary(=readme_contract)"
    row 0 "  ...with modules=3" '^tier_of_record_modules=3$' cat "$td/mut.out"
    row 0 "  ...and tests=6 (the deleted row's 2 tests are gone from the budget too)" '^tier_of_record_tests=6$' cat "$td/mut.out"
    # exit-1 contract: never a silent full run, never a silent empty filterset
    row 1 "missing TSV -> exit 1" 'not readable' bash "$T" --tier-of-record --tsv "$td/absent.tsv"
    head -1 "$FX" > "$td/hdr.tsv"
    row 1 "header-only TSV -> exit 1 (zero pr rows)" 'zero tier=pr rows' bash "$T" --tier-of-record --tsv "$td/hdr.tsv"
    awk -F"\t" 'NR == 1 || $8 != "pr"' "$FX" > "$td/nopr.tsv"
    row 1 "rows but no pr row -> exit 1 (an empty filterset would run nothing)" 'zero tier=pr rows' bash "$T" --tier-of-record --tsv "$td/nopr.tsv"
    awk -F"\t" 'NR > 1' "$FX" > "$td/nohdr.tsv"
    row 1 "no header row -> exit 1" 'header is not' bash "$T" --tier-of-record --tsv "$td/nohdr.tsv"
    { head -1 "$FX"; printf 'crateZ::m\tm\t\t1\t1.00\t1\t0\tpr\tlib\n'; } > "$td/nocrate.tsv"
    row 1 "a pr row with an empty crate -> exit 1 (no half-formed atom)" 'empty crate/module' bash "$T" --tier-of-record --tsv "$td/nocrate.tsv"
    { head -1 "$FX"; printf 'crateZ::\t\tcrateZ\t1\t1.00\t1\t0\tpr\tlib\n'; } > "$td/nomodule.tsv"
    row 1 "a pr row with an empty module -> exit 1" 'empty crate/module' bash "$T" --tier-of-record --tsv "$td/nomodule.tsv"
    # the real table of record: rc 0 and a module count DERIVED from the file
    realn=$(awk -F"\t" 'NR > 1 && $8 == "pr"' evidence/fleet/test-tier.tsv | wc -l | tr -d ' ')
    row 0 "the real table of record -> rc 0 and modules=$realn, derived from the TSV" "^tier_of_record_modules=$realn\$" bash "$T" --tier-of-record
    # --union-touched: misuse is exit 2, never a quiet tier-of-record-only run
    row 2 "--union-touched without --tier-of-record -> exit 2" 'requires --tier-of-record' bash "$T" --union-touched --event pull_request --diff-from "$td/d-scripts.txt"
    row 2 "--union-touched on a push event -> exit 2" 'requires --event pull_request' bash "$T" --tier-of-record --union-touched --event push
    row 2 "--union-touched without a comparand/diff -> exit 2" 'requires --comparand' bash "$T" --tier-of-record --union-touched --event pull_request
    bash "$T" --tier-of-record --tsv "$FX" --union-touched --event pull_request --diff-from "$td/d-leaf.txt" > "$td/u-leaf.out" 2>&1 || true
    row 0 "--union-touched, leaf crate touched -> the tier of record OR that crate's package() atom" '^ALL-PRESENT$' contains_all "$td/u-leaf.out" "filterset=$tor_expr | (package(=$leaf)" "union_touched_crates=$leaf"
    bash "$T" --tier-of-record --tsv "$FX" --union-touched --event pull_request --diff-from "$td/d-root.txt" > "$td/u-root.out" 2>&1 || true
    row 0 "--union-touched when the quick tier falls closed -> tier=full and NO filterset (fail open to more tests)" '^FULL-NO-FILTERSET$' full_ok "$td/u-root.out"
    row 0 "--union-touched folds the tree-reader targets through the SAME token->clause translation, into ONE filterset= line" '^1$' \
        bash -c "grep -c '^filterset=' '$td/u-leaf.out'"
    row 0 "  ...so the union carries a tree-reader MODULE atom too, not just the touched packages" 'kind\(lib\) & test\(/\^' cat "$td/u-leaf.out"
    # --- PMAT-3120: the registry's 3-column lib rows. Hermetic: a committed
    # hand-written registry (one of each column shape) + two goldens. The token
    # grammar is the whole of this ticket, so both goldens are asserted TEXTUALLY.
    local RFX
    RFX="tests/fixtures/tree_reader/registry-small.txt"
    cap r3 bash "$T" --event pull_request --diff-from "$td/d-scripts.txt" --registry "$RFX"
    grep '^targets=' "$td/r3.out" > "$td/r3-tg.txt" || true
    fs_of "$td/r3.out" > "$td/r3-fs.txt" 2>&1 || true
    row 0 "3-column registry -> the committed GOLDEN targets=: a module row becomes crate:--lib:module, <root> and an unresolvable row become crate:--lib" \
        '^$' diff "tests/fixtures/tree_reader/registry-small.targets.txt" "$td/r3-tg.txt"
    row 0 "  ...and those tokens translate to the committed GOLDEN filterset — ONE clause per token, UNIONed (this is what ci.yml runs)" \
        '^$' diff "tests/fixtures/tree_reader/registry-small.filterset.txt" "$td/r3-fs.txt"
    row 0 "  ...a module token -> kind(lib) narrowed by an ANCHORED test(/^M::/) atom" \
        'package\(crateB\) & kind\(lib\) & test\(/\^deep::leaf::/\)' cat "$td/r3-fs.txt"
    row 0 "  ...a --test row is still binary_id(crate::name), untouched by PMAT-3120" 'binary_id\(crateC::it\)' cat "$td/r3-fs.txt"
    row 0 "  ...a --bins row is still kind(bin), never kind(lib)" 'package\(crateD\) & kind\(bin\)' cat "$td/r3-fs.txt"
    row 0 "  ...crateE carries BOTH a whole-lib row and a module row: the whole lib WINS (never a narrower atom than the registry asks for)" \
        'package\(crateE\) & kind\(lib\)\)$' cat "$td/r3-fs.txt"
    row 0 "  ...and crateE's module atom is NOT emitted alongside it" '^ABSENT$' lacks "$td/r3-fs.txt" "commands::x"
    # MUTATION: collapse every lib row to the whole crate (the pre-PMAT-3120 shape)
    # -> the filterset loses the module atoms. This row proves the 3rd column is load-bearing.
    awk -F"\t" -v OFS="\t" '/^#/ { print; next } $2 == "--lib" { print $1, $2; next } { print }' "$RFX" | LC_ALL=C sort -u > "$td/flat-reg.txt"
    cap r2 bash "$T" --event pull_request --diff-from "$td/d-scripts.txt" --registry "$td/flat-reg.txt"
    fs_of "$td/r2.out" > "$td/r2-fs.txt" 2>&1 || true
    row 1 "MUTATION: the module column dropped from every lib row -> the filterset DIFFERS from the golden" '^[<>]' \
        diff "tests/fixtures/tree_reader/registry-small.filterset.txt" "$td/r2-fs.txt"
    row 0 "  ...crateB becomes the WHOLE lib (the 88%-of-test-seconds shape this ticket removes)" '^ABSENT$' lacks "$td/r2-fs.txt" "deep::leaf"
    # the REAL registry, through the real decision captured above
    fs_of "$td/pr-scripts.out" > "$td/real-fs.txt" 2>&1 || true
    row 0 "the real registry -> targets= names the MODULE that holds the reader, not the crate (aprender-contracts lint::strict_test_binding)" \
        '^targets=.*aprender-contracts:--lib:lint::strict_test_binding' cat "$td/pr-scripts.out"
    row 0 "  ...whose clause is anchored at ^ inside the lib, so sibling modules do NOT run" '^ALL-PRESENT$' \
        contains_all "$td/real-fs.txt" "(package(aprender-contracts) & kind(lib) & test(/^lint::strict_test_binding::/))"
    row 0 "  ...while apr-cli, whose registry carries an UNRESOLVED whole-lib row, still runs its WHOLE lib (fail open)" '^ALL-PRESENT$' \
        contains_all "$td/real-fs.txt" "(package(apr-cli) & kind(lib))"
    row 0 "  ...with no narrower apr-cli module atom beside it" '^ABSENT$' lacks "$td/real-fs.txt" "package(apr-cli) & kind(lib) & test"
    printf '\n%s checks, %s failed\n' "$n" "$red"; [ "$red" -eq 0 ]
}

if [ "${SELF_TEST:-0}" = 1 ]; then self_test; exit $?; fi
if [ "${BUILDFLAGS:-0}" = 1 ]; then
    if [ -z "${FS_TARGETS+x}" ]; then FS_TARGETS=$(cat); fi
    build_flags_from_targets "$FS_TARGETS"; exit $?
fi
if [ "${FILTERSET:-0}" = 1 ]; then
    if [ -z "${FS_TARGETS+x}" ]; then FS_TARGETS=$(cat); fi
    filterset_from_targets "$FS_TARGETS"; exit $?
fi
if [ "$UNION" = 1 ]; then
    if [ "$TIER_OF_RECORD" != 1 ]; then
        printf 'usage: --union-touched requires --tier-of-record\n' >&2
        exit 2
    fi
    if [ "$EVENT" != "pull_request" ]; then
        printf 'usage: --union-touched requires --event pull_request (got "%s")\n' "$EVENT" >&2
        exit 2
    fi
    if [ -z "$COMPARAND$DIFF_FROM" ]; then
        printf 'usage: --union-touched requires --comparand REF (or --diff-from FILE)\n' >&2
        exit 2
    fi
    URC=0; union_touched || URC=$?; exit "$URC"
fi
if [ "$TIER_OF_RECORD" = 1 ]; then tier_of_record || exit 1; exit 0; fi
[ -n "$EVENT" ] || { printf 'usage: %s --event EVENT ...\n' "$0" >&2; exit 2; }
decide
