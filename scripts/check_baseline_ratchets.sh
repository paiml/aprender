#!/usr/bin/env bash
# check_baseline_ratchets.sh — every baseline in scripts/ is classified, and
# every one classified as shrink-only is compared against a ref this branch
# cannot rewrite.
#
# WHY THIS EXISTS
# ---------------
# Twelve guards in this repository described their baseline as "shrink-only",
# "monotonically decreasing", "may only fall", "the count is enforced, not
# asserted". A sweep that appended ONE entry to each — cloned from that file's
# own last real entry, so no scanner could tell it from a real one — found
# 12 of 12 green. On two of them the appended entry then laundered a fresh
# violation created in the same commit: guard rc=0, defect in the tree.
#
# The individual guards now enforce their own baseline (each sources
# scripts/lib_baseline_ratchet.sh). This file is the COVERAGE backstop, and it
# is not a second opinion:
#
#   1. THE UNIVERSE. A baseline that no guard ratchets is invisible to every
#      per-guard fix, and the way this class stays alive is a NEW baseline file
#      arriving unclassified. So the universe is derived at run time from the
#      working tree, unioned with the index, and an unclassified file is a HARD
#      FAILURE — never a silent skip.
#
#   2. THE FILES WITH NO SHELL OWNER. contract_duplicate_stem_baseline.txt is
#      read by Rust (`pv lint`, PV-DUP-001/002) and hardcoded_path_shipped_-
#      baseline.txt only by `check_hardcoded_paths.sh --full`, which no
#      workflow runs. Their shrink-only claim would be unenforced in CI if this
#      guard only checked the guards.
#
#   3. `git ls-files` ALONE IS A FREE PASS. A baseline present in the working
#      tree but not yet added is invisible to a tracked-only universe — the
#      shape that cost this repo four separate guards. The universe is the
#      UNION of a `find` over the working tree and the index.
#
# WHAT IT DOES NOT DO. It does not decide whether a finding is real; the owning
# guard does that. It decides only whether the recorded set grew.
#
#   bash scripts/check_baseline_ratchets.sh --classify-only  # classification only (PR path)
#   bash scripts/check_baseline_ratchets.sh --ratchet        # classify + compare (nightly)
#   bash scripts/check_baseline_ratchets.sh                  # same as --ratchet
#   bash scripts/check_baseline_ratchets.sh --self-test      # case table
#
# TWO MODES, ONE PER PATH (#5182, GATE/LAB). The classification rows are a
# fixed bound -- every scripts/*.txt is classified, and there are 10+ of them --
# and run on every PR (`--classify-only`). The shrink-only COMPARISON is a
# ratchet, and a ratchet may not sit on a PR, merge-queue or release path, so it
# runs nightly in guards-nightly.yml (`--ratchet`), where a red opens or updates
# one ticket with one owner. Both CI invocations carry an argument, so
# guard_tree.sh skips its bare run of this guard (wired-with-args).
#
# Refs: paiml/aprender#2706 (APR-PERF-GATE-001), PERF-008, PERF-028.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# shellcheck source=scripts/lib_baseline_ratchet.sh
. "${REPO_ROOT}/scripts/lib_baseline_ratchet.sh" || exit 1

# ---------------------------------------------------------------------------
# THE CLASSIFICATION. Every scripts/*.txt is either a shrink-only ratchet with
# a comparison kind, or is NOT one and says why. There is no third answer, and
# an unlisted file takes none of these branches — it fails.
#
#   set   — the entry LIST may only shrink. Subset, not count: counting passes
#           a swap, which is an append wearing the old total.
#   count — the file holds one integer, which may only fall.
#   keyed — lines are <path><TAB><count>; no key may rise, no key may appear.
#   keyed2 — lines are <key> <int> <int>; NEITHER number may rise, no key may
#           appear. The complexity ratchet records a pair per function
#           (cyclomatic AND cognitive) and its rule is "over EITHER", so a
#           baseline ratcheting one of them would cover half the predicate
#           while looking complete.
#   none  — not a ratchet by its own stated contract; the reason is the value.
#   set-aperture
#         — `set`, plus the ONE admission a widened guard needs (PERF-049): an
#           added <path>:<line> whose line PREDATES the comparand — byte-identical
#           there, or MOVED and still present in the same file at no greater
#           count — in a diff that also changes the owning guard, named in the
#           value.
#           Everything else is refused as `set` refuses it, and every admitted
#           coordinate is printed. Without this the guard could never be
#           widened at all: `check_no_claim_literals.sh` could not see the
#           `2.93× Ollama` it was built for, and reading it reveals 18 claims
#           that were already in the tree. See lib_baseline_ratchet.sh.
classify() { # classify <basename> -> "<kind>[<TAB>reason]", rc 1 if unclassified
    case "$1" in
        assertion_exclusion_baseline.txt)        printf 'keyed\n' ;;
        axioms_baseline.txt)                     printf 'set\n' ;;   # trusted verification axioms (crate TAB rel_path TAB symbol TAB kind) (PV-AXM-02a): may only shrink
        bin_cli_unwired_baseline.txt)            printf 'set\n' ;;   # spawning test targets no lane runs (scripts/check_bin_cli_tests_wired.sh, #4059): may only shrink
        claim_literal_baseline.txt)              printf 'set-aperture\tscripts/check_no_claim_literals.sh\n' ;;
        contract_duplicate_stem_baseline.txt)    printf 'set\n' ;;
        comparator_consumer_baseline.txt)        printf 'set\n' ;;   # known llama.cpp consumers not resolving through llama_bin.sh, each owned by an issue (scripts/check_comparator_consumers_resolve.sh, #3740)
        comparator_pin_citations.txt)            printf 'set\n' ;;   # files citing a SUPERSEDED llama.cpp pin as dated history / fixture, one line each (scripts/check_comparator_pin_citations.sh, #3741)
        contract_test_binding_baseline.txt)      printf 'keyed\n' ;;
        complexity_baseline.txt)                 printf 'keyed2\n' ;;
        fabricated_baseline_rust_sites.txt)      printf 'set\n' ;;
        hand_rolled_parsers_baseline.txt)        printf 'set\n' ;;
        include_fmt_baseline.txt)                printf 'set\n' ;;   # include!d .rs files rustfmt would change (scripts/include_fmt_ratchet.sh, #4151); instrument pinned in its own header
        hardcoded_path_shipped_baseline.txt)     printf 'count\n' ;;
        lockfile_registry_siblings_baseline.txt) printf 'set\n' ;;
        perf_claim_citation_baseline.txt)        printf 'set-aperture\tscripts/check_perf_claims_cite_receipts.sh\n' ;;
        # aprender#3686, scripts/check_unwired_capabilities.sh. Three files, three
        # DIFFERENT contracts -- classified by what each one actually does, which
        # is not the same answer for all three.
        #
        # A shrink-only integer: rule 1's site count. `--update` REFUSES to raise
        # it ("--update may only lower the rule-1 baseline"), so `count` is exact.
        unwired_doc_assert_baseline.txt)         printf 'count\n' ;;
        # NOT a ratchet. This is a derived registry: every RequiredOp variant must
        # appear exactly once, and the guard FAILS with "MAP INCOMPLETE" when the
        # enum grows past it (case rows W1/W2, proven by planting a variant). It
        # MUST grow when the enum grows, so freezing it against main would forbid
        # adding an op. Enforced one way today -- a missing variant fails, a row
        # naming a variant that no longer exists is dead data nothing consults.
        capability_op_impl_map.txt)
            printf 'none\tderived registry of op -> implementing symbol; exact-match against the RequiredOp enum, a missing variant FAILS as MAP INCOMPLETE (scripts/check_unwired_capabilities.sh)\n' ;;
        # NOT a ratchet, and it must not become one. This is a SUPPRESSION LEDGER:
        # each row names an unwired capability and the OPEN ISSUE that excuses it,
        # and every row is printed on every run so a suppression cannot go quiet.
        # Adding a row is a reviewed decision (it costs an issue number), and
        # REMOVING a row is mandatory when its issue closes -- a row that outlives
        # its defect silently exempts the next instance of that op. Freezing it
        # against main would forbid acknowledging a newly-found capability; a
        # count would say nothing about whether the rows are still true.
        unwired_capabilities_acknowledged.txt)
            printf 'none\tsuppression ledger; each row names an open issue and is printed every run, and a row MUST be deleted when its issue closes or it exempts the next instance (scripts/check_unwired_capabilities.sh)\n' ;;
        # NOT a ratchet. The exact test paths `make coverage` excludes (`--exact --skip <line>`,
        # #3839): each row is a reviewed exclusion with its reason in the file's own comments, and
        # the set must be free to grow when a new flaky or host-bound test is excluded.
        coverage-skips.txt)
            printf 'none\tcoverage exclusion list, one exact test path per line with its reason (Makefile coverage target, #3839); not a ratchet\n' ;;
        pipe_grep_q_baseline.txt)                printf 'count\n' ;;   # `producer | grep -q` sites under pipefail (scripts/check_no_pipe_into_grep_q.sh)
        pathonly_devdeps_baseline.txt)           printf 'set\n' ;;   # (manifest,alias) pairs whose src/ uses a publish-stripped dev-dep (scripts/check_pathonly_devdeps_unused_in_src.sh, #3305/#3306)
        roadmap_uncited_completion_baseline.txt) printf 'set\n' ;;
        # #3904's surface. Rows are <class>TAB<file>|<hash>|<idx>TAB<text>, and the
        # KEY already carries a content hash, so a text edit produces a new entry
        # rather than a moved one -- which is what `set` wants.
        #
        # CLASSIFIED `set` DELIBERATELY, AND CONSERVATIVELY. Its own header states
        # the laundering vector it exists to close: "a baseline regenerated to clear
        # churn takes any genuine new truncation in the same commit with it", which
        # is why it has no `--update` and "deliberately will not get one". `set`
        # refuses every addition, so it cannot open that vector. The header also
        # says "Add a row by hand, with its class and a reason" -- under `set` such
        # an addition is REFUSED against origin/main, and that friction is the
        # intended cost: a new silent truncation should be argued, not appended.
        #
        # If hand-additions must be admitted, the upgrade is `set-aperture` with
        # scripts/check_no_silent_truncation.sh as the owning guard, NOT a loosening
        # of this arm -- and it needs the (a1)/(a2) aperture argument in
        # lib_baseline_ratchet.sh's header, since from the working tree an aperture
        # reveal and a fresh violation look identical. Erring toward the kind that
        # refuses more is the safe direction for a release gate: a wrong `set` costs
        # an author one conversation, a wrong `set-aperture` costs a hole.
        silent_truncation_baseline.txt)          printf 'set\n' ;;
        shell_lint_baseline.txt)                 printf 'count\n' ;;
        guard_fail_fast_baseline.txt)            printf 'keyed\n' ;;   # #4415: <guard section><TAB><fail-fast steps>; no section may rise, none may appear (scripts/check_guard_steps_run_all.sh)
        ci_guards_uncovered.txt)                 printf 'set\n' ;;   # #4415: guard scripts ci_guards.sh cannot reach, one <section> <script> row each; may only shrink (scripts/ci_guards.sh --check-coverage)
        src_test_files_unwired_baseline.txt)     printf 'set\n' ;;   # dark src test files, SHRINK-ONLY exact set (scripts/check_src_test_files_wired.sh, #3809)
        cb200_baseline.txt)                      printf 'count\n' ;;   # mirrors .pmat-gates.toml [tdg] baseline (PMAT-937)
        test_fixture_path_baseline.txt)          printf 'count\n' ;;
        tracked_ignored_baseline.txt)            printf 'count\n' ;;
        unwired_guards_baseline.txt)             printf 'set-aperture\tscripts/check_guards_are_wired.sh\n' ;;   # NAME entries: a guard file that predates the comparand may be ledgered when the meta-guard itself widens (#3644)
        wallclock_assert_baseline.txt)           printf 'keyed\n' ;;   # #3703: <assertion text><TAB><count>; keyed on TEXT so a line moving is not growth
        # The tree-reader ledger (scripts/tree_reader_unwired_baseline.txt): tree readers no workflow runs. Same kind of
        # file, same reason it is not a ratchet — it is an exact match against
        # the sources, and drift FAILS in both directions in its own guard.
        tree_reader_unwired_baseline.txt)
            printf 'none\tderived ledger of tree-reader targets no lane runs (exact-match against the sources, scripts/check_tree_reader_tests.sh)\n' ;;
        # NOT a ratchet, and deliberately so. This file MODELS INTENT: its own
        # header says the declared set must match the OBSERVED set EXACTLY, an
        # entry whose duplicate no longer exists FAILS as stale, and adding a
        # line is a reviewed claim that two packages must ship one bin name.
        # Freezing it against main would forbid renaming a crate. Growth here
        # is a decision, not a leak — the distinction this guard exists to keep.
        guards_nightly_manifest.txt)
            printf 'none\tledger of steps moved to guards-nightly.yml; exact-match against that workflow, a name that is not a step FAILS there\n' ;;
        # #4430. Neither is a ratchet against main: both are new with the bin-name rename,
        # and each is exact-matched by its own guard instead.
        bin_names_pending_fold.txt)
            printf 'none\tfold ledger (#4430); exact-match against the observed [[bin]] set, a row whose bin is gone FAILS (scripts/check_bin_names_aprender.sh)\n' ;;
        bin_renames.txt)
            printf 'none\tdeclared [[bin]] renames <old> <new> (#4430); read by the dogfood ledger gate to map comparand rows (scripts/lib/dogfood_coverage_gate.py)\n' ;;
        feature_renames.txt)
            printf 'none\tdeclared dogfood feature renames <bin>TAB<old>TAB<new> (#4502 ruling b); a stale <old> or missing <new> FAILS in scripts/lib/dogfood_coverage_gate.py\n' ;;
        duplicate_bin_names_allowlist.txt)
            printf 'none\tintent model, exact-match against the observed set (stale entries FAIL)\n' ;;
        # #4023. coverage-solo.txt EXCLUDES NOTHING: its tests still run and are still
        # measured, each in its own process, so growth cannot hide a line of coverage.
        coverage-solo.txt)
            printf 'none\tprocess-isolation list for make coverage; every entry still runs and is measured\n' ;;
        # coverage-skips.txt DOES remove tests from coverage. Its own header requires a
        # MEASURED reason written next to each entry, and entries are exact test paths, so
        # each line is a reviewed claim. A shrink-only ratchet would be stricter; it can
        # only be armed once the file exists on origin/main (#4023 adds it there).
        coverage-skips.txt)
            printf 'none\tintent model: exact test paths, each with a measured reason in the file (reviewed per entry)\n' ;;
        # NOT a ratchet. A gzip -9n byte count of each release .wasm artifact plus the rustc that built
        # it, compared by EXACT match (cmp -s) in check_wasm32_viz_builds.sh: a size that moves in
        # EITHER direction fails until --write is run. It is a pin, not a shrink-only count, so it
        # is not classified as one (scripts/check_wasm32_viz_builds.sh, MAP-2, PMAT-7510).
        wasm32_size_record.txt)
            printf 'none\texact-match size pin of release .wasm artifacts + rustc line, regenerated by --write (scripts/check_wasm32_viz_builds.sh, MAP-2, PMAT-7510)\n' ;;
        *) return 1 ;;
    esac
}

# THE UNIVERSE, and where its edge is.
#
# `find` over the working tree UNION the index. Tracked-only is a free pass —
# an untracked file is invisible to `git ls-files`, and untracked is exactly
# how a new baseline arrives. That shape has cost this repository four separate
# guards, so it is not repeated here.
#
# The edge: baselines live at scripts/*.txt, depth 1. Deeper scripts/**/*.txt
# are case fixtures for guard self-tests (scripts/lib/facade_cases/*, etc.) and
# enumerating them as exemptions would be the same defect one level up. So the
# depth-1 set is taken whole, and a deeper file is pulled in ONLY if its name
# claims to be one of these — `baseline`, `allowlist` or `ledger` anywhere in
# it. Such a file arrives with its directory in the key, so classify() refuses
# it and the guard says so out loud rather than skipping it silently.
universe() {
    {
        find "$REPO_ROOT/scripts" -maxdepth 1 -type f -name '*.txt' -printf '%f\n' 2>/dev/null
        find "$REPO_ROOT/scripts" -mindepth 2 -type f -name '*.txt' 2>/dev/null \
            | sed "s|^${REPO_ROOT}/scripts/||"
        git -C "$REPO_ROOT" ls-files 'scripts/*.txt' 2>/dev/null | sed 's|^scripts/||'
    } | LC_ALL=C sort -u | grep -vE '^$' | while IFS= read -r rel; do
        case "$rel" in
            */*) printf '%s\n' "$rel" | grep -iE 'baseline|allowlist|ledger' ;;
            *)   printf '%s\n' "$rel" ;;
        esac
    done
}

# ---------------------------------------------------------------------------
if [ "${1:-}" = "--self-test" ] || [ "${1:-}" = "--selftest" ]; then
    TD=$(mktemp -d) || exit 1
    trap 'rm -rf "${TD:?}"' EXIT
    cd -- "$TD" || exit 1; export GIT_CEILING_DIRECTORIES="${TD%/*}"   # a fetch that loses its -C must not reach the caller's checkout (#5025)
    bad=0
    rows=0

    say_row() { # say_row <label> <want-rc> <got-rc>
        rows=$((rows + 1))
        if [ "$2" != "$3" ]; then
            printf 'FAIL  %-46s want rc=%s got rc=%s\n' "$1" "$2" "$3"
            bad=1
        fi
    }

    # -- set: subset semantics, including the SWAP that a count would pass.
    printf '%b' 'a\nb\nc\n'        > "$TD/set_base"
    printf '%b' '# note\na\nb\nc\n' > "$TD/set_same"
    printf '%b' 'a\nb\nc\nd\n'     > "$TD/set_grow"
    printf '%b' 'a\nb\nd\n'        > "$TD/set_swap"
    printf '%b' 'a\nb\n'           > "$TD/set_shrink"
    printf '%b' ''                 > "$TD/set_empty"
    printf '%b' 'a\n'              > "$TD/set_one"
    _br_cmp_set "$TD/set_base" "$TD/set_same";    say_row 'set   unchanged (comment added)' 0 $?
    _br_cmp_set "$TD/set_base" "$TD/set_grow";    say_row 'set   one entry appended'        1 $?
    _br_cmp_set "$TD/set_base" "$TD/set_swap";    say_row 'set   swap, count unchanged'     1 $?
    _br_cmp_set "$TD/set_base" "$TD/set_shrink";  say_row 'set   one entry deleted'         0 $?
    _br_cmp_set "$TD/set_empty" "$TD/set_one";    say_row 'set   empty base, one entry'     1 $?
    _br_cmp_set "$TD/set_base" "$TD/set_empty";   say_row 'set   emptied entirely'          0 $?

    # -- count: one integer, may only fall.
    printf '876\n'            > "$TD/cnt_base"
    printf '# why\n876\n'     > "$TD/cnt_same"
    printf '877\n'            > "$TD/cnt_grow"
    printf '875\n'            > "$TD/cnt_shrink"
    printf 'not-a-number\n'   > "$TD/cnt_junk"
    _br_cmp_count "$TD/cnt_base" "$TD/cnt_same";   say_row 'count unchanged (comment added)' 0 $?
    _br_cmp_count "$TD/cnt_base" "$TD/cnt_grow";   say_row 'count raised by one'             1 $?
    _br_cmp_count "$TD/cnt_base" "$TD/cnt_shrink"; say_row 'count lowered by one'            0 $?
    _br_cmp_count "$TD/cnt_base" "$TD/cnt_junk";   say_row 'count unreadable in tree'        2 $?
    _br_cmp_count "$TD/cnt_junk" "$TD/cnt_base";   say_row 'count unreadable at comparand'   2 $?

    # -- keyed: per-key non-increase, no new keys. A DROPPED key is a shrink,
    #    and a raised key is refused even while another key falls further --
    #    the keyed form of the swap.
    printf 'a\t3\nb\t2\n'          > "$TD/kv_base"
    printf '# hdr\na\t3\nb\t2\n'   > "$TD/kv_same"
    printf 'a\t4\nb\t2\n'          > "$TD/kv_raise"
    printf 'a\t3\nb\t2\nc\t1\n'    > "$TD/kv_newkey"
    printf 'a\t2\nb\t2\n'          > "$TD/kv_lower"
    printf 'a\t3\n'                > "$TD/kv_drop"
    printf 'a\t4\nb\t0\n'          > "$TD/kv_swap"
    _br_cmp_keyed "$TD/kv_base" "$TD/kv_same";   say_row 'keyed unchanged (header added)' 0 $?
    _br_cmp_keyed "$TD/kv_base" "$TD/kv_raise";  say_row 'keyed one key raised'          1 $?
    _br_cmp_keyed "$TD/kv_base" "$TD/kv_newkey"; say_row 'keyed new key appears'         1 $?
    _br_cmp_keyed "$TD/kv_base" "$TD/kv_lower";  say_row 'keyed one key lowered'         0 $?
    _br_cmp_keyed "$TD/kv_base" "$TD/kv_drop";   say_row 'keyed one key dropped'         0 $?
    _br_cmp_keyed "$TD/kv_base" "$TD/kv_swap";   say_row 'keyed raise + deeper fall'     1 $?

    # -- keyed2: the same rule over a PAIR, and the rows that matter are the
    #    ones a single-number comparator would pass: the second integer rising
    #    on its own, and the second rising while the first falls.
    printf 'a 30 20\nb 10 10\n'        > "$TD/k2_base"
    printf '# hdr\na 30 20\nb 10 10\n' > "$TD/k2_same"
    printf 'a 31 20\nb 10 10\n'        > "$TD/k2_raise1"
    printf 'a 30 21\nb 10 10\n'        > "$TD/k2_raise2"
    printf 'a 29 21\nb 10 10\n'        > "$TD/k2_trade"
    printf 'a 29 19\nb 10 10\n'        > "$TD/k2_lower"
    printf 'a 30 20\nb 10 10\nc 1 1\n' > "$TD/k2_newkey"
    printf 'a 30 20\n'                  > "$TD/k2_drop"
    _br_cmp_keyed2 "$TD/k2_base" "$TD/k2_same";   say_row 'keyed2 unchanged (header added)'   0 $?
    _br_cmp_keyed2 "$TD/k2_base" "$TD/k2_raise1"; say_row 'keyed2 first integer raised'       1 $?
    _br_cmp_keyed2 "$TD/k2_base" "$TD/k2_raise2"; say_row 'keyed2 second integer raised'      1 $?
    _br_cmp_keyed2 "$TD/k2_base" "$TD/k2_trade";  say_row 'keyed2 second up while first down' 1 $?
    _br_cmp_keyed2 "$TD/k2_base" "$TD/k2_lower";  say_row 'keyed2 both integers lowered'      0 $?
    _br_cmp_keyed2 "$TD/k2_base" "$TD/k2_newkey"; say_row 'keyed2 new key appears'            1 $?
    _br_cmp_keyed2 "$TD/k2_base" "$TD/k2_drop";   say_row 'keyed2 one key dropped'            0 $?

    # -- THE COMPARAND RESOLVER, against a scratch repository. The branch that
    #    must NEVER be taken is "fall back to comparing this branch against
    #    itself", and it cannot be exercised from inside a checkout that
    #    already satisfies it. A missing comparand has to be provably LOUD.
    SR="$TD/scratch"
    P='scripts/probe_baseline.txt'
    if mkdir -p "$SR/scripts" \
       && git -C "$SR" init -q >/dev/null 2>&1 \
       && git -C "$SR" config user.email selftest@example.invalid \
       && git -C "$SR" config user.name selftest \
       && printf 'x\n' > "$SR/scripts/unrelated.txt" \
       && git -C "$SR" add -A \
       && git -C "$SR" -c commit.gpgsign=false commit -qm 'no baseline yet' >/dev/null 2>&1; then
        SR_NOBASE=$(git -C "$SR" rev-parse HEAD)
        printf '# header\na\nb\n' > "$SR/$P"
        if git -C "$SR" add -A \
           && git -C "$SR" -c commit.gpgsign=false commit -qm 'add baseline' >/dev/null 2>&1; then
            SR_BASE=$(git -C "$SR" rev-parse HEAD)

            res_row() { # res_row <label> <want-mode> <ref>
                local got
                got=$(baseline_ratchet_resolve "$SR" "$3" "$P")
                got=${got%%$'\t'*}
                rows=$((rows + 1))
                if [ "$got" != "$2" ]; then
                    printf 'FAIL  %-46s want %-12s got %s\n' "$1" "$2" "$got"
                    bad=1
                fi
            }
            res_row 'resolve ref does not exist'  UNRESOLVABLE 'refs/heads/no-such-branch-xyzzy'
            res_row 'resolve ref predates baseline' ABSENT     "$SR_NOBASE"
            res_row 'resolve ref carries baseline' MERGEBASE   "$SR_BASE"

            # BOOTSTRAP: the commit that INTRODUCES a baseline. Without this
            # verdict the first new baseline since this library landed is
            # blocked by the gate it arms -- neither protected ref can carry a
            # file that does not exist yet. It must be reachable ONLY for the
            # real protected ref AND only while the file is in the working
            # tree, or it becomes a way to disarm any ratchet by deleting its
            # baseline. Both edges are rows here.
            git -C "$SR" update-ref refs/remotes/origin/main "$SR_NOBASE" 2>/dev/null
            res_row 'resolve new baseline vs origin/main' BOOTSTRAP 'origin/main'
            mv "$SR/$P" "$SR/$P.hidden"
            res_row 'resolve absent from tree too stays ABSENT' ABSENT 'origin/main'
            mv "$SR/$P.hidden" "$SR/$P"
            # An OVERRIDDEN comparand keeps the loud branch: a stale or hand-picked
            # ref must never silently become a bootstrap.
            res_row 'resolve overridden ref never bootstraps' ABSENT "$SR_NOBASE"
            git -C "$SR" update-ref -d refs/remotes/origin/main 2>/dev/null

            # TIP is not decoration: CI checks out shallow, so the CI path IS
            # the tip path. Force it with a ref that shares NO history.
            if git -C "$SR" checkout -q --orphan unrelated >/dev/null 2>&1 \
               && git -C "$SR" rm -q -rf . >/dev/null 2>&1 \
               && mkdir -p "$SR/scripts" \
               && printf 'z\n' > "$SR/scripts/other.txt" \
               && git -C "$SR" add -A \
               && git -C "$SR" -c commit.gpgsign=false commit -qm 'orphan' >/dev/null 2>&1; then
                res_row 'resolve no common ancestor -> TIP' TIP "$SR_BASE"
                git -C "$SR" checkout -q "$SR_BASE" >/dev/null 2>&1
            else
                printf 'FAIL  resolve TIP fallback UNTESTED — the orphan branch could not\n'
                printf '      be built, and the CI path is the tip path. Not a skip.\n'
                bad=1
            fi

            # FIRSTPARENT (#4983): a pull_request re-run. CI checks out GitHub's
            # merge commit at depth 1, so there is no merge-base, and the re-run
            # fetches origin/main fresh. Here main moved on and SHRANK the
            # baseline (b deleted). Against the tip, the PR "appends" b, an
            # entry it never touched; against the first parent, it changed
            # nothing. The shallow clone is its own repository under $TD.
            SC="$TD/shallow"
            if git -C "$SR" checkout -q -b fp-pr "$SR_BASE" >/dev/null 2>&1 \
               && printf 'pr edit\n' > "$SR/scripts/unrelated.txt" \
               && git -C "$SR" -c commit.gpgsign=false commit -qam 'pr: unrelated edit' >/dev/null 2>&1 \
               && SR_X=$(git -C "$SR" rev-parse HEAD) \
               && git -C "$SR" checkout -q --detach "$SR_BASE" >/dev/null 2>&1 \
               && git -C "$SR" -c commit.gpgsign=false merge -q --no-ff --no-edit "$SR_X" >/dev/null 2>&1 \
               && SR_M=$(git -C "$SR" rev-parse HEAD) \
               && git -C "$SR" update-ref refs/pull/1/merge "$SR_M" \
               && git -C "$SR" checkout -q --detach "$SR_NOBASE" >/dev/null 2>&1 \
               && git -C "$SR" -c commit.gpgsign=false merge -q --no-ff --no-edit "$SR_BASE" >/dev/null 2>&1 \
               && SR_M2=$(git -C "$SR" rev-parse HEAD) \
               && git -C "$SR" update-ref refs/pull/2/merge "$SR_M2" \
               && git -C "$SR" checkout -q --detach "$SR_BASE" >/dev/null 2>&1 \
               && printf '# header\na\n' > "$SR/$P" \
               && git -C "$SR" -c commit.gpgsign=false commit -qam 'main: shrink the baseline' >/dev/null 2>&1 \
               && git -C "$SR" update-ref refs/heads/fp-main "$(git -C "$SR" rev-parse HEAD)" \
               && git -C "$SR" checkout -q --detach "$SR_BASE" >/dev/null 2>&1 \
               && git -C "$SR" config uploadpack.allowAnySHA1InWant true \
               && git init -q "$SC" >/dev/null 2>&1 \
               && [ "$(git -C "$SC" rev-parse --absolute-git-dir 2>/dev/null)" = "$SC/.git" ] \
               && git -C "$SC" fetch -q --no-tags --depth=1 "file://$SR" '+refs/pull/1/merge:refs/remotes/pull/1/merge' >/dev/null 2>&1 \
               && git -C "$SC" checkout -q --detach refs/remotes/pull/1/merge >/dev/null 2>&1 \
               && git -C "$SC" fetch -q --no-tags --depth=1 "file://$SR" '+refs/heads/fp-main:refs/remotes/origin/main' >/dev/null 2>&1 \
               && [ -z "$(git -C "$SC" merge-base HEAD origin/main 2>/dev/null)" ] \
               && ! git -C "$SC" cat-file -e "${SR_BASE}^{commit}" 2>/dev/null; then

                fp_row() { # fp_row <label> <want-mode> <want-ref|-> <GITHUB_EVENT_NAME> <GITHUB_SHA>
                    local got ref
                    got=$(GITHUB_EVENT_NAME="$4" GITHUB_SHA="$5" baseline_ratchet_resolve "$SC" origin/main "$P")
                    ref=${got##*$'\t'}
                    got=${got%%$'\t'*}
                    rows=$((rows + 1))
                    if [ "$got" != "$2" ] || { [ "$3" != - ] && [ "$ref" != "$3" ]; }; then
                        printf 'FAIL  %-46s want %s %s got %s %s\n' "$1" "$2" "$3" "$got" "$ref"
                        bad=1
                    fi
                }
                fp_e2e() { # fp_e2e <label> <want-rc> <GITHUB_EVENT_NAME> <GITHUB_SHA>
                    local got
                    ( GITHUB_EVENT_NAME="$3" GITHUB_SHA="$4" BASELINE_RATCHET_BASE_REF=origin/main \
                      baseline_ratchet_check "$SC" "$P" set ) >/dev/null 2>&1
                    got=$?
                    rows=$((rows + 1))
                    if [ "$got" != "$2" ]; then
                        printf 'FAIL  %-46s want rc=%s got rc=%s\n' "$1" "$2" "$got"
                        bad=1
                    fi
                }
                # Controls: the tip path is unchanged off the event, and it
                # carries the false red this fix removes.
                fp_row 'firstparent: push event keeps TIP'        TIP          origin/main push         "$SR_M"
                fp_e2e 'firstparent: tip blames PR for main shrink' 1                      push         "$SR_M"
                # A head that is not the event's own merge commit is never read.
                fp_row 'firstparent: HEAD != GITHUB_SHA keeps TIP' TIP         origin/main pull_request "$SR_X"
                # Fail-closed: the parent not fetched is UNRESOLVABLE, never TIP.
                fp_row 'firstparent: parent unfetched -> UNRESOLVABLE' UNRESOLVABLE "$SR_BASE" pull_request "$SR_M"
                fp_e2e 'firstparent: parent unfetched -> rc 1'    1                      pull_request "$SR_M"
                if git -C "$SC" fetch -q --no-tags --depth=1 "file://$SR" "$SR_BASE" >/dev/null 2>&1 \
                   && [ -z "$(git -C "$SC" merge-base HEAD origin/main 2>/dev/null)" ]; then
                    fp_row 'firstparent: parent fetched -> FIRSTPARENT' FIRSTPARENT "$SR_BASE" pull_request "$SR_M"
                    fp_e2e 'firstparent: re-run after main moved'  0                      pull_request "$SR_M"
                else
                    printf 'FAIL  firstparent: the first parent could not be fetched, or it made a\n'
                    printf '      merge-base resolve. FIRSTPARENT is UNTESTED. Not a skip.\n'
                    bad=1
                fi
                # A single-parent head (a merge_group squash) has no first
                # parent to trust: it keeps TIP.
                if git -C "$SC" fetch -q --no-tags --depth=1 "file://$SR" "$SR_X" >/dev/null 2>&1 \
                   && git -C "$SC" checkout -q --detach "$SR_X" >/dev/null 2>&1; then
                    fp_row 'firstparent: single-parent head keeps TIP' TIP     origin/main pull_request "$SR_X"
                else
                    printf 'FAIL  firstparent: the single-parent head could not be checked out. UNTESTED.\n'
                    bad=1
                fi
                # The base the PR was merged onto has no baseline: the PR
                # introduces it. The tip, which has one, is NOT consulted.
                if git -C "$SC" fetch -q --no-tags --depth=1 "file://$SR" '+refs/pull/2/merge:refs/remotes/pull/2/merge' "$SR_NOBASE" >/dev/null 2>&1 \
                   && git -C "$SC" checkout -q --detach refs/remotes/pull/2/merge >/dev/null 2>&1; then
                    fp_row 'firstparent: parent lacks file -> BOOTSTRAP' BOOTSTRAP "$SR_NOBASE" pull_request "$SR_M2"
                    mv "$SC/$P" "$SC/$P.hidden"
                    fp_row 'firstparent: not in tree either -> ABSENT' ABSENT    "$SR_NOBASE" pull_request "$SR_M2"
                    mv "$SC/$P.hidden" "$SC/$P"
                else
                    printf 'FAIL  firstparent: the second merge commit could not be checked out. UNTESTED.\n'
                    bad=1
                fi
            else
                printf 'FAIL  resolve FIRSTPARENT UNTESTED — the shallow re-run clone could\n'
                printf '      not be built, and a pull_request re-run is that shape. Not a skip.\n'
                bad=1
            fi
            git -C "$SR" checkout -q --detach "$SR_BASE" >/dev/null 2>&1

            # END TO END, through the public entry point, on a real repository:
            # append -> RED, delete -> GREEN, unchanged -> GREEN.
            e2e_row() { # e2e_row <label> <want-rc> <content>
                local got
                printf '%b' "$3" > "$SR/$P"
                ( BASELINE_RATCHET_BASE_REF="$SR_BASE" \
                  baseline_ratchet_check "$SR" "$P" set ) >/dev/null 2>&1
                got=$?
                rows=$((rows + 1))
                if [ "$got" != "$2" ]; then
                    printf 'FAIL  %-46s want rc=%s got rc=%s\n' "$1" "$2" "$got"
                    bad=1
                fi
            }
            e2e_row 'end-to-end unchanged'        0 '# header\na\nb\n'
            e2e_row 'end-to-end one entry appended' 1 '# header\na\nb\nc\n'
            e2e_row 'end-to-end swap at equal count' 1 '# header\na\nc\n'
            e2e_row 'end-to-end one entry deleted' 0 '# header\na\n'

            # -- set-aperture (PERF-049). The admission is narrow and every
            # branch of it must be shown to REFUSE, not just to admit. A rule
            # exercised only on its happy path is a rule nobody has tested.
            #
            # The scratch repo gets a "guard" and two source files. `pre.md`
            # exists at the comparand and is untouched here, so its line
            # PREDATES; `fresh.md` is written by the working tree only.
            printf 'the old claim, 2.93 times faster\n' > "$SR/pre.md"
            printf 'GUARD v1\n' > "$SR/guard.sh"
            # for the NAME-entry rows (#3644): an owner in a subdirectory with a
            # sibling file, the shape of scripts/check_guards_are_wired.sh and
            # its ledger of basenames
            mkdir -p "$SR/sub"
            printf 'OWNER v1\n' > "$SR/sub/owner.sh"
            printf 'a sibling that predates\n' > "$SR/sub/sib.sh"
            git -C "$SR" add -A >/dev/null 2>&1
            git -C "$SR" -c commit.gpgsign=false commit -qm 'aperture base' >/dev/null 2>&1
            SR_APER=$(git -C "$SR" rev-parse HEAD)

            ap_row() { # ap_row <label> <want-rc> <baseline-content> <guard-content> <pre.md-content>
                local got
                printf '%b' "$3" > "$SR/$P"
                printf '%b' "$4" > "$SR/guard.sh"
                printf '%b' "$5" > "$SR/pre.md"
                printf 'written by this branch\n' > "$SR/fresh.md"
                ( BASELINE_RATCHET_BASE_REF="$SR_APER" \
                  baseline_ratchet_check "$SR" "$P" set-aperture guard.sh ) >/dev/null 2>&1
                got=$?
                rows=$((rows + 1))
                if [ "$got" != "$2" ]; then
                    printf 'FAIL  %-46s want rc=%s got rc=%s\n' "$1" "$2" "$got"
                    bad=1
                fi
            }
            AP_BASE='# header\npre.md:1\n'
            # The one thing it must ADMIT: a line that predates the comparand,
            # in a diff that moves the guard.
            ap_row 'aperture reveal admitted'            0 "$AP_BASE" 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            # (b) The aperture did not move -> nothing may be recorded. This is
            # what keeps "record it instead of fixing it" off ordinary PRs.
            ap_row 'aperture guard UNCHANGED refuses'    1 "$AP_BASE" 'GUARD v1\n' 'the old claim, 2.93 times faster\n'
            # (a) PERF-028's laundering shape, which is the whole point: the
            # entry and its matching violation in one commit.
            ap_row 'aperture line REWRITTEN refuses'     1 "$AP_BASE" 'GUARD v2\n' 'a claim this branch just wrote\n'
            # (a2), THE MOVE. PERF-019 inserted a 28-line subsection above two
            # already-baselined claims in docs/benchmarking-gate-spec.md, and
            # under coordinate-identity alone both became brand-new violations
            # with no legal remedy. The claim did not change; only its line did.
            ap_row 'aperture line MOVED down is admitted'  0 '# header\npre.md:2\n' 'GUARD v2\n' \
                'a line inserted above it\nthe old claim, 2.93 times faster\n'
            # ...and the hole (a2) could have opened, closed by counting: a
            # launderer COPIES a baselined claim to a second site in the same
            # file, where its text IS present at the comparand. The occurrence
            # count is what tells the two apart. If this row goes green, (a2)
            # buys a bookkeeping convenience at the price of the property
            # PERF-028 exists to enforce.
            ap_row 'aperture line DUPLICATED refuses'      1 '# header\npre.md:2\n' 'GUARD v2\n' \
                'the old claim, 2.93 times faster\nthe old claim, 2.93 times faster\n'
            # A MOVED line still needs the aperture to have moved: (a2) widens
            # (a), it does not bypass (b).
            ap_row 'aperture MOVED without a guard edit refuses' 1 '# header\npre.md:2\n' 'GUARD v1\n' \
                'a line inserted above it\nthe old claim, 2.93 times faster\n'
            ap_row 'aperture file absent at comparand'   1 '# header\nfresh.md:1\n' 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            ap_row 'aperture line past end of file'      1 '# header\npre.md:9\n'  'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            ap_row 'aperture non-coordinate refuses'     1 '# header\nnot-a-coordinate\n' 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            ap_row 'aperture non-numeric line refuses'   1 '# header\npre.md:x\n' 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            # THIS ROW IS THE ONLY ONE THE NUMERIC CHECK CATCHES ALONE, and it
            # was found by mutating that check rather than by reading it:
            # deleting it left the table GREEN, because `pre.md:x` is refused
            # one branch later ("empty in BOTH copies") when sed errors. `$` is
            # not an error — it is sed's LAST-LINE address, so an entry reading
            # `pre.md:$` would compare the last line to itself and be ADMITTED
            # while naming no line at all.
            ap_row 'aperture sed address ($) refuses'    1 '# header\npre.md:$\n' 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            # Removal stays free, and an unchanged file stays green with no
            # guard edit at all -- otherwise the new kind would be strictly
            # WORSE than `set` on the ordinary path.
            ap_row 'aperture unchanged is green'         0 '# header\n' 'GUARD v1\n' 'the old claim, 2.93 times faster\n'
            # -- NAME entries (#3644). unwired_guards_baseline.txt is a set of
            # FILES, not of lines: the meta-guard's name:-line blindness hid
            # four dark guards, and widening it reveals files already in the
            # tree. (a) for a name is "the comparand carries the file" -- at the
            # entry's path, or beside the owning guard, since the ledger names
            # siblings by basename. Each admission has its refusal beside it.
            ap_row 'aperture NAME entry that predates is admitted' 0 '# header\npre.md\n' 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            ap_row 'aperture NAME entry this branch WROTE refuses' 1 '# header\nfresh.md\n' 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            ap_row 'aperture NAME entry without a guard edit refuses' 1 '# header\npre.md\n' 'GUARD v1\n' 'the old claim, 2.93 times faster\n'
            ap_row 'aperture NAME entry escaping the repo refuses' 1 '# header\n../pre.md\n' 'GUARD v2\n' 'the old claim, 2.93 times faster\n'
            # beside the owner: `sib.sh` is not at the root, it is next to sub/owner.sh
            printf '# header\nsib.sh\n' > "$SR/$P"
            printf 'OWNER v2\n' > "$SR/sub/owner.sh"
            ( BASELINE_RATCHET_BASE_REF="$SR_APER" \
              baseline_ratchet_check "$SR" "$P" set-aperture sub/owner.sh ) >/dev/null 2>&1
            say_row 'aperture NAME entry beside the OWNER is admitted' 0 $?
            printf '# header\nsib.sh\n' > "$SR/$P"
            printf 'GUARD v2\n' > "$SR/guard.sh"
            ( BASELINE_RATCHET_BASE_REF="$SR_APER" \
              baseline_ratchet_check "$SR" "$P" set-aperture guard.sh ) >/dev/null 2>&1
            say_row 'aperture NAME entry beside a DIFFERENT owner refuses' 1 $?
            printf 'OWNER v1\n' > "$SR/sub/owner.sh"
            # A missing owner argument must fail CLOSED. Called with no guard
            # path, "could not check" must never read as "no growth".
            printf '%b' "$AP_BASE" > "$SR/$P"
            printf 'GUARD v2\n' > "$SR/guard.sh"
            ( BASELINE_RATCHET_BASE_REF="$SR_APER" \
              baseline_ratchet_check "$SR" "$P" set-aperture ) >/dev/null 2>&1
            say_row 'aperture with NO owning guard refuses' 1 $?
            # And the admission must be LOUD. A silent one is this file's own
            # defect one level up.
            printf '%b' "$AP_BASE" > "$SR/$P"
            ap_out=$( BASELINE_RATCHET_BASE_REF="$SR_APER" \
                      baseline_ratchet_check "$SR" "$P" set-aperture guard.sh 2>&1 )
            rows=$((rows + 1))
            case "$ap_out" in
                *"APERTURE REVEAL"*"pre.md:1"*) : ;;
                *)  printf 'FAIL  an aperture reveal was admitted without NAMING it. A\n'
                    printf '      silent admission is the defect this file is about.\n'
                    bad=1 ;;
            esac
            git -C "$SR" checkout -q -- . >/dev/null 2>&1
            rm -f "$SR/fresh.md"
            printf '# header\na\nb\n' > "$SR/$P"

            # A REAL RED IS NOT A CRASH, and both exit 1. A comparator returns
            # 1 BY DESIGN on the growth path, so a caller running `set -e`
            # (check_no_claim_literals.sh does) can die AT the call instead of
            # reporting through it: identical status, zero verdict rows, and a
            # guard that looks armed while proving nothing. Assert the ROW.
            printf '%b' '# header\na\nb\nc\n' > "$SR/$P"
            e_out=$(BASELINE_RATCHET_BASE_REF="$SR_BASE" bash -euo pipefail -c \
                '. "$1"/scripts/lib_baseline_ratchet.sh || exit 9
                 baseline_ratchet_check "$2" "$3" set' \
                _ "$REPO_ROOT" "$SR" "$P" 2>&1)
            e_rc=$?
            say_row 'errexit caller still REPORTS the growth' 1 "$e_rc"
            rows=$((rows + 1))
            case "$e_out" in
                *GREW*) : ;;
                *)  printf 'FAIL  errexit caller produced rc=%s with NO verdict row. That is a\n' "$e_rc"
                    printf '      crash wearing a RED exit code, not enforcement.\n'
                    bad=1 ;;
            esac
            printf '' > "$SR/$P"

            # A DELETED baseline is not "no growth". Both directions must be loud.
            rm -f "$SR/$P"
            ( BASELINE_RATCHET_BASE_REF="$SR_BASE" \
              baseline_ratchet_check "$SR" "$P" set ) >/dev/null 2>&1
            say_row 'end-to-end baseline deleted from tree' 1 $?
            ( BASELINE_RATCHET_BASE_REF='refs/heads/no-such-branch-xyzzy' \
              baseline_ratchet_check "$REPO_ROOT" 'scripts/shell_lint_baseline.txt' count ) >/dev/null 2>&1
            say_row 'end-to-end unresolvable comparand' 1 $?
        else
            printf 'FAIL  scratch repo: could not commit, so UNRESOLVABLE/ABSENT/TIP are\n'
            printf '      UNTESTED. A selftest that silently skips its hardest case is the\n'
            printf '      defect this guard is about.\n'
            bad=1
        fi
    else
        printf 'FAIL  scratch repo: could not be built, so the branch that must never be\n'
        printf '      taken is UNTESTED. That is not a skip.\n'
        bad=1
    fi

    # -- the classification is TOTAL over the universe it will actually meet.
    unclassified=0
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        classify "$f" >/dev/null || unclassified=$((unclassified + 1))
    done <<< "$(universe)"
    rows=$((rows + 1))
    if [ "$unclassified" -ne 0 ]; then
        printf 'FAIL  %s baseline file(s) in this tree are unclassified\n' "$unclassified"
        bad=1
    fi
    rows=$((rows + 1))
    if classify 'a_brand_new_baseline.txt' >/dev/null 2>&1; then
        printf 'FAIL  an unknown baseline was CLASSIFIED. The table must be total over\n'
        printf '      what it lists and REFUSE everything else, or a new baseline\n'
        printf '      arrives unratcheted and this guard says nothing.\n'
        bad=1
    fi
    # PV-AXM-02a: axioms_baseline.txt MUST classify as `set` (4-col TAB rows, not key TAB int)
    # and appending a new row for the same crate MUST fail _br_cmp_set.
    rows=$((rows + 1))
    if [ "$(classify 'axioms_baseline.txt')" != 'set' ]; then
        printf 'FAIL  axioms_baseline.txt must classify as set, got %s\n' "$(classify 'axioms_baseline.txt')"
        bad=1
    fi
    printf 'foo\tsrc/a.rs\tsym1\tunsafe\n' >"$TD/ax_base"
    printf 'foo\tsrc/a.rs\tsym1\tunsafe\nfoo\tsrc/b.rs\tsym2\tunsafe\n' >"$TD/ax_append"
    _br_cmp_set "$TD/ax_base" "$TD/ax_append"; say_row 'axioms set rejects same-crate append' 1 $?

    # -- the INSTRUMENT is CI's pinned bashrs, never the ambient one (tools.toml).
    # The fleet runs nightly bashrs (7.4.2) while CI pins 7.4.1; a probe that read
    # PATH measured a different instrument on every box. Fixtures: a fake
    # tools.toml pinning 9.9.1 and mock binaries whose version is an argument, so
    # the same mock drives the match and the MISMATCH rows. Nothing here installs.
    PT="$TD/pin"
    mkbashrs() { # mkbashrs <dir> <reported-version> -> <dir>/bashrs
        mkdir -p "$1"
        printf '#!/bin/sh\nprintf "bashrs %s\\n"\n' "$2" > "$1/bashrs"
        chmod +x "$1/bashrs"
    }
    mkdir -p "$PT"
    printf '[pmat]\nversion = "0.0.1"\n\n[bashrs]\nversion = "9.9.1"\n' > "$PT/tools.toml"
    printf '[pmat]\nversion = "0.0.1"\n' > "$PT/nobashrs.toml"
    printf '# tool_version=bashrs 9.9.1\n3\n' > "$PT/base.txt"
    printf '# tool_version=bashrs 9.9.0\n3\n' > "$PT/base_old.txt"
    # restamped by `--update` on a box whose bashrs drifted: header and binary AGREE,
    # and only the pin comparison can see that neither is CI's instrument.
    printf '# tool_version=bashrs 9.9.2\n3\n' > "$PT/base_drift.txt"
    mkbashrs "$PT/root-ok/bin" 9.9.1
    mkbashrs "$PT/root-bad/bin" 9.9.2
    mkbashrs "$PT/path-match" 9.9.1
    mkbashrs "$PT/path-drift" 9.9.2
    pin_row() { # pin_row <label> <want-rc> <must-match> <lib> <toml> <root> <PATH-dir> <baseline>
        local out got
        out=$(env TOOL_PIN_TOML="$5" BASHRS_PIN_ROOT="$6" BASHRS_PIN_NO_INSTALL=1 PATH="$7:$PATH" \
            bash -c '. "$1" || exit 9; baseline_require_tool_version "$2"' _ "$4" "$8" 2>&1); got=$?
        say_row "$1" "$2" "$got"
        if [ "$got" = "$2" ] && ! grep -qE -- "$3" <<< "$out"; then
            printf 'FAIL  %-46s rc ok but output lacks /%s/: %s\n' "$1" "$3" "$out"
            bad=1
        fi
    }
    LIB="$REPO_ROOT/scripts/lib_baseline_ratchet.sh"
    pin_row 'pin   pinned 9.9.1, PATH drifted to 9.9.2'   0 '^$' \
        "$LIB" "$PT/tools.toml" "$PT/root-ok" "$PT/path-drift" "$PT/base.txt"
    pin_row 'pin   MISMATCH: pinned root + header at 9.9.2' 4 'reports "bashrs 9\.9\.2", tools\.toml pins bashrs 9\.9\.1' \
        "$LIB" "$PT/tools.toml" "$PT/root-bad" "$PT/path-match" "$PT/base_drift.txt"
    pin_row 'pin   pin absent, PATH matches: no fallback' 4 'not installed at .*no PATH fallback' \
        "$LIB" "$PT/tools.toml" "$PT/root-none" "$PT/path-match" "$PT/base.txt"
    pin_row 'pin   baseline 9.9.0 vs pinned 9.9.1'        4 'recorded under bashrs 9\.9\.0, runner has bashrs 9\.9\.1' \
        "$LIB" "$PT/tools.toml" "$PT/root-ok" "$PT/path-match" "$PT/base_old.txt"
    pin_row 'pin   tools.toml names no [bashrs]'          4 'names no \[bashrs\] version' \
        "$LIB" "$PT/nobashrs.toml" "$PT/root-ok" "$PT/path-match" "$PT/base.txt"
    # -- WHERE the pin lives: the default base is lambda's layout, and a clean-room
    # runner without it must fall back to RUNNER_TEMP -- still the pinned binary,
    # never a skip (aprender#4429: both ratchets red with "cannot create").
    # $PT/blocked is a regular FILE, so mkdir under it fails even as root.
    : > "$PT/blocked"
    mkbashrs "$PT/rt/tool-pins/bashrs-9.9.1/bin" 9.9.1
    mkdir -p "$PT/rt-empty"
    fb_row() { # fb_row <label> <want-rc> <must-match> <bashrs_pin.sh> <RUNNER_TEMP or ->
        local out got rt=()
        [ "$5" = - ] && rt=(-u RUNNER_TEMP) || rt=(RUNNER_TEMP="$5")
        out=$(env -u BASHRS_PIN_ROOT "${rt[@]}" TOOL_PIN_TOML="$PT/tools.toml" TOOL_PIN_BASE="$PT/blocked/base" \
            BASHRS_PIN_NO_INSTALL=1 bash -c '. "$1" || exit 9; bashrs_pin_resolve || exit $?; printf "BASHRS=%s\n" "$BASHRS"' \
            _ "$4" 2>&1); got=$?
        say_row "$1" "$2" "$got"
        if [ "$got" = "$2" ] && ! grep -qE -- "$3" <<< "$out"; then
            printf 'FAIL  %-46s rc ok but output lacks /%s/: %s\n' "$1" "$3" "$out"
            bad=1
        fi
    }
    PIN="$REPO_ROOT/scripts/bashrs_pin.sh"
    fb_row 'pin   base unwritable, pin in RUNNER_TEMP'    0 "^BASHRS=$PT/rt/tool-pins/bashrs-9\.9\.1/bin/bashrs$" "$PIN" "$PT/rt"
    fb_row 'pin   base unwritable, RUNNER_TEMP empty'     4 "not installed at $PT/rt-empty/tool-pins/bashrs-9\.9\.1/bin/bashrs" "$PIN" "$PT/rt-empty"
    fb_row 'pin   base unwritable, no RUNNER_TEMP'        4 'no writable root for pinned bashrs 9\.9\.1' "$PIN" -
    # MUTANT C: the fallback deleted -> the first row must go RED, or it proves nothing.
    mkdir -p "$PT/mutC"
    sed '/# --- TOOLPIN-FALLBACK-BEGIN ---/,/# --- TOOLPIN-FALLBACK-END ---/d' "$PIN" > "$PT/mutC/bashrs_pin.sh"
    rows=$((rows + 1))
    if cmp -s "$PIN" "$PT/mutC/bashrs_pin.sh"; then
        printf 'FAIL  pin mutant C not built: its markers moved\n'
        bad=1
    elif env -u BASHRS_PIN_ROOT RUNNER_TEMP="$PT/rt" TOOL_PIN_TOML="$PT/tools.toml" TOOL_PIN_BASE="$PT/blocked/base" \
            BASHRS_PIN_NO_INSTALL=1 bash -c '. "$1" || exit 9; bashrs_pin_resolve' _ "$PT/mutC/bashrs_pin.sh" >/dev/null 2>&1; then
        printf 'FAIL  pin mutant C (no RUNNER_TEMP fallback) still resolves: the fallback row does not discriminate\n'
        bad=1
    fi

    # MUTANTS. Each must turn its row GREEN, or that row proves nothing.
    #   A: the resolver swapped back to PATH -> "pin absent, PATH matches" passes.
    #   B: the pin comparison deleted       -> "MISMATCH" passes.
    for m in A B; do
        mkdir -p "$PT/mut$m"
        cp "$REPO_ROOT/scripts/lib_baseline_ratchet.sh" "$REPO_ROOT/scripts/bashrs_pin.sh" "$PT/mut$m/"
        case $m in
            A) sed -i '/# --- TOOLPIN-RESOLVE-BEGIN ---/,/# --- TOOLPIN-RESOLVE-END ---/c\    bin=$(command -v "$tool" 2>/dev/null) || bin=""' "$PT/mutA/lib_baseline_ratchet.sh"
               f=lib_baseline_ratchet.sh root="$PT/root-none" base="$PT/base.txt" ;;
            B) sed -i '/# --- BASHRS-PIN-CMP-BEGIN ---/,/# --- BASHRS-PIN-CMP-END ---/d' "$PT/mutB/bashrs_pin.sh"
               f=bashrs_pin.sh root="$PT/root-bad" base="$PT/base_drift.txt" ;;
        esac
        rows=$((rows + 1))
        if cmp -s "$REPO_ROOT/scripts/$f" "$PT/mut$m/$f"; then
            printf 'FAIL  pin mutant %s not built: its markers moved\n' "$m"
            bad=1
            continue
        fi
        env TOOL_PIN_TOML="$PT/tools.toml" BASHRS_PIN_ROOT="$root" BASHRS_PIN_NO_INSTALL=1 PATH="$PT/path-match:$PATH" \
            bash -c '. "$1" || exit 9; baseline_require_tool_version "$2"' _ "$PT/mut$m/lib_baseline_ratchet.sh" "$base" \
            >/dev/null 2>&1
        m_rc=$?
        if [ "$m_rc" != 0 ]; then
            printf 'FAIL  pin mutant %s still refuses (rc=%s): its row does not discriminate\n' "$m" "$m_rc"
            bad=1
        fi
    done

    # --classify-only (#5182), through the public entry point, on a copy of
    # this tree's baselines in a repository with NO comparand. A mode that
    # compared anything would fail to resolve origin/main and exit 1, so rc 0
    # here is the proof it compared nothing; an unclassified file must still
    # fail it, or the PR path would keep no gate at all.
    CO="$TD/classify_only"
    if mkdir -p "$CO/scripts" \
       && cp "$REPO_ROOT"/scripts/*.txt "$REPO_ROOT/scripts/${BASH_SOURCE[0]##*/}" "$REPO_ROOT/scripts/lib_baseline_ratchet.sh" "$CO/scripts/" \
       && git -C "$CO" init -q >/dev/null 2>&1; then
        co_self="$CO/scripts/${BASH_SOURCE[0]##*/}"
        ( GIT_CEILING_DIRECTORIES="$TD" bash "$co_self" --classify-only ) >/dev/null 2>&1
        say_row 'classify-only: no comparand, every file classified' 0 $?
        printf 'x\n' > "$CO/scripts/zz_unclassified_baseline.txt"
        ( GIT_CEILING_DIRECTORIES="$TD" bash "$co_self" --classify-only ) >/dev/null 2>&1
        say_row 'classify-only: an unclassified baseline still fails' 1 $?
        rm -f "$CO/scripts/zz_unclassified_baseline.txt"
        ( GIT_CEILING_DIRECTORIES="$TD" bash "$co_self" --no-such-mode ) >/dev/null 2>&1
        say_row 'unknown argument is a usage error' 2 $?
    else
        printf 'FAIL  classify-only: the scratch tree could not be built, so the PR-path\n'
        printf '      mode is UNTESTED. Not a skip.\n'
        bad=1
    fi

    if [ "$bad" -ne 0 ]; then
        printf '\nSELF-TEST FAILED\n'
        exit 1
    fi
    printf 'PASS  case table only: %s rows (set, count, keyed, keyed2, comparand resolver,\n' "$rows"
    printf '      end-to-end, classification totality, bashrs pin + root fallback + 3 mutants). NO baseline in this tree was\n'
    printf '      compared — run with no arguments for that.\n'
    exit 0
fi

# ---------------------------------------------------------------------------
case "${1:-}" in
    -h|--help)
        printf 'usage: bash scripts/check_baseline_ratchets.sh [--classify-only|--ratchet|--self-test]\n'
        exit 0 ;;
    --classify-only) MODE=classify ;;
    --ratchet|'')    MODE=ratchet ;;
    *)  printf 'check_baseline_ratchets.sh: unknown argument %s (want --classify-only, --ratchet or --self-test)\n' "$1" >&2
        exit 2 ;;
esac

if [ "$MODE" = classify ]; then
    printf '=== every baseline in scripts/ is classified; nothing compared (check_baseline_ratchets.sh --classify-only) ===\n'
else
    printf '=== every baseline in scripts/ is classified and ratcheted (check_baseline_ratchets.sh) ===\n'
fi

rc=0
n_total=0
n_ratchet=0
n_none=0
n_probed=0
n_noheader=0
# Baselines that do not yet name an instrument. MAY ONLY FALL. Wired at 2;
# aprender#3214 then landed the `# tool_version=bashrs 7.0.1` header on
# shell_lint_baseline.txt, so it is 1. The remaining one is
# hardcoded_path_shipped_baseline.txt -- the very file whose 277-vs-317 drift
# across pmat 3.31.0 -> 3.37.0 is quoted in lib_baseline_ratchet.sh as the
# reason this header exists at all.
NOHEADER_CEILING=1

while IFS= read -r f; do
    [ -n "$f" ] || continue
    n_total=$((n_total + 1))
    if ! entry=$(classify "$f"); then
        printf 'FAIL  %s is not classified.\n' "scripts/$f"
        printf '      Every baseline is either shrink-only (set / count / keyed / keyed2) or is\n'
        printf '      NOT a ratchet and says why. An unclassified file is neither, and\n'
        printf '      "no rule" is how a baseline arrives that nothing ever compares.\n'
        printf '      Add it to classify() in %s.\n' "$(basename "$0")"
        rc=1
        continue
    fi
    kind=${entry%%$'\t'*}
    if [ "$kind" = none ]; then
        n_none=$((n_none + 1))
        printf 'ok    exempt   %-44s %s\n' "scripts/$f" "${entry#*$'\t'}"
        continue
    fi
    n_ratchet=$((n_ratchet + 1))
    if [ "$MODE" = classify ]; then # CLASSIFY-ONLY-MUTATION-POINT
        printf 'ok    %-8s %s\n' "$kind" "scripts/$f"
        continue
    fi
    # THE INSTRUMENT, BEFORE THE COMPARISON. lib_baseline_ratchet.sh has shipped
    # baseline_require_tool_version since BSE-10a and NOTHING has ever called it
    # (aprender#3217) -- a facility with a self-test and no caller. It is in
    # scope here already, because this file sources that library.
    #
    # It matters because a ratchet compares (tree, instrument) and a count that
    # moved because the ANALYSER moved is not a regression. PMAT-1059 measured
    # 277 vs 317 on an UNCHANGED tree when the fleet went 3.31.0 -> 3.37.0.
    # Comparing two instruments' verdicts is the defect; refuse before comparing.
    tv_out=$(baseline_require_tool_version "scripts/$f" 2>&1); tv_rc=$?
    case "$tv_rc" in
        0)  if ! grep -qE '^#[[:space:]]*tool_version=none' "$REPO_ROOT/scripts/$f" 2>/dev/null; then
                n_probed=$((n_probed + 1))
            fi ;;
        1)  n_noheader=$((n_noheader + 1))
            printf 'REPORT   %-44s names no instrument yet (# tool_version=)\n' "scripts/$f" ;;
        *)  printf 'FAIL  %s\n' "$tv_out"
            printf '      Re-measure and restamp this baseline under the instrument the\n'
            printf '      FLEET runs, or converge the box. Two analysers, two verdicts.\n'
            rc=1
            continue ;;
    esac
    baseline_ratchet_check "$REPO_ROOT" "scripts/$f" "$kind" "${entry#*$'\t'}" || rc=1
done <<< "$(universe)"

# Vacuity: a glob that matched nothing would compare nothing and look like a
# pass. That is the exact failure mode this guard is about.
if [ "$n_total" -lt 10 ]; then
    printf '\nFAIL (vacuity): only %s baseline file(s) found under scripts/, expected 10+.\n' "$n_total"
    printf 'The universe is broken, not the tree. Fix the scan rather than this number.\n'
    exit 1
fi

if [ "$MODE" = classify ]; then
    printf '\n%s baseline file(s): %s classified shrink-only, %s exempt with a stated reason\n' \
        "$n_total" "$n_ratchet" "$n_none"
    if [ "$rc" -ne 0 ]; then
        printf 'FAIL  see rows above: a baseline is unclassified.\n'
    else
        printf 'PASS  every baseline is classified. The shrink-only comparison runs nightly (--ratchet).\n'
    fi
    exit "$rc"
fi

printf '\n%s baseline file(s): %s ratcheted, %s exempt with a stated reason\n' \
    "$n_total" "$n_ratchet" "$n_none"
printf '%s ratchet baseline(s) name a versioned instrument and it was PROBED; %s name none yet (ceiling %s)\n' \
    "$n_probed" "$n_noheader" "$NOHEADER_CEILING"
# VACUITY FLOOR. If nothing named a real analyser, baseline_require_tool_version
# ran over `none` rows only and this check measured no instrument at all -- which
# is the state aprender#3217 describes, just one level up.
if [ "$n_probed" -lt 1 ]; then
    printf 'FAIL (vacuity): no ratchet baseline named a versioned instrument, so no\n'
    printf '      analyser version was compared. A tool_version check that probes\n'
    printf '      nothing is the shape this wiring exists to remove.\n'
    rc=1
fi
if [ "$n_noheader" -gt "$NOHEADER_CEILING" ]; then
    printf 'FAIL  %s ratchet baseline(s) name no instrument, ceiling %s. A new baseline\n' \
        "$n_noheader" "$NOHEADER_CEILING"
    printf '      must carry "# tool_version=<tool> <version>" (or "none" with the\n'
    printf '      reason). Do not raise the ceiling.\n'
    rc=1
fi
if [ "$rc" -ne 0 ]; then
    printf 'FAIL  see rows above (#2706 PERF-028).\n'
else
    printf 'PASS  no shrink-only baseline grew against a ref this branch cannot rewrite.\n'
fi
exit "$rc"
