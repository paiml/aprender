#!/usr/bin/env bash
# dogfood — sovereign-stack PRE-RELEASE protocol.
#
# Run inside a Rust crate repo BEFORE generating a GitHub + crates.io release.
# It runs every local release gate, then DOGFOODS the crate (uses its own release
# binary on real data), and writes a go/no-go receipt.
#
# Toyota way: ANY red gate STOPS the release — fix the root cause, never bypass.
#
# Usage:  dogfood.sh [REPO_DIR]        (defaults to $PWD)
# Exit:   0 = GO (all gates green) · 1 = NO-GO (a gate failed) · 2 = setup error
#         3 = the receipt this run wrote is unreadable (verdict withheld: the
#             evidence cannot be read back, so no verdict is reported)
set -uo pipefail

# WHERE THIS SKILL LIVES — resolved BEFORE the `cd` below, and that order is
# load-bearing. `${BASH_SOURCE[0]}` is whatever the caller typed: for the
# documented fleet invocation `bash scripts/dogfood.sh ../other-crate` it is
# RELATIVE, so resolving it after `cd "$REPO_DIR"` looks for this skill's helper
# files inside the TARGET repo. That was harmless while the helpers were
# optional; #2640 made verifier_pin.sh load-bearing and fail-closed, and the
# runner then refused to start on every relative invocation — the exact fleet
# path the whole canon/shim arrangement exists to serve. Absolute invocations
# kept working, which is why it looked fine. Gated by PART 3 of
# scripts/check_verifier_pinning.sh.
SKILL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# PHASE (PMAT-745, F-9). `--phase pre-publish` is the run the publish gate
# (scripts/check_publish_preflight.sh R5) reads BEFORE a cascade: the rows that
# can only be measured against the PUBLISHED crate -- `publish-dry-run` of a
# workspace root whose members are not on the registry yet, and the declared
# multi-host `cargo install aprender` sweep -- are recorded OPEN, a named post-publish
# obligation (#3957 F1b; DEFER is abolished), listed on the receipt as OPEN and never
# as passed. Every other row is measured exactly as in a full run. The default is the
# full run: an OPEN row outside the pre-publish phase is an unmet obligation, a FAIL. Measured
# 2026-09-03: the full run is NO-GO on every commit before its own cascade, by
# construction, which made a GO precondition on publishing unsatisfiable.
DOGFOOD_PHASE="${DOGFOOD_PHASE:-full}"
REPO_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --phase)
      # `shift 2` with one argument left does not shift, so a bare `--phase`
      # looped forever (seventh review of #2859, measured). A flag with no
      # value is a usage error.
      [ $# -ge 2 ] || { echo "dogfood: --phase needs a value (full|pre-publish|post-publish|nightly)" >&2; exit 2; }
      DOGFOOD_PHASE="$2"; shift 2 ;;
    --phase=*) DOGFOOD_PHASE="${1#--phase=}"; shift ;;
    -h|--help) sed -n '2,14p' "$0"; echo "        dogfood.sh [--phase full|pre-publish|post-publish|nightly] [REPO_DIR]"; exit 0 ;;
    *) REPO_DIR="$1"; shift ;;
  esac
done
case "$DOGFOOD_PHASE" in full|pre-publish|post-publish|nightly) : ;; *) echo "dogfood: unknown --phase '$DOGFOOD_PHASE' (full|pre-publish|post-publish|nightly)" >&2; exit 2 ;; esac
# --phase nightly (#4672) runs the pre-publish row set against the commit under test, H, with no
# OPEN state: a row that cannot be measured at H is NOT_MEASURED, and NOT_MEASURED is RED. Its
# version row asks of DOGFOOD_TARGET_VERSION, the train's next version, instead of the tree's,
# and the scheduled job derives that from the milestones. The override exists for nightly only:
# a release-day phase that accepted it would answer the version question for a version it is
# not publishing, so every other phase refuses it. The preflight (R5) refuses a nightly receipt.
if [ -n "${DOGFOOD_TARGET_VERSION:-}" ] && [ "$DOGFOOD_PHASE" != nightly ]; then
  echo "dogfood: DOGFOOD_TARGET_VERSION is honoured by --phase nightly only; --phase $DOGFOOD_PHASE publishes the tree's own version" >&2; exit 2
fi
export DOGFOOD_PHASE
REPO_DIR="${REPO_DIR:-$PWD}"
# The target is resolved to a real, existing directory before the cd (SEC010):
# a path with `..` components or a dangling symlink is refused, not walked.
REPO_DIR=$(realpath -e -- "$REPO_DIR" 2>/dev/null) || { echo "dogfood: no such dir: ${1:-$PWD}" >&2; exit 2; }
cd -- "$REPO_DIR" 2>/dev/null || { echo "dogfood: no such dir: $REPO_DIR" >&2; exit 2; }
[ -f Cargo.toml ] || { echo "dogfood: not a Rust crate (no Cargo.toml) in $REPO_DIR" >&2; exit 2; }
# jq reads every JSON this script consumes and writes the receipt (#4377: python3
# did, and the gate path may not need Python). Without jq no row means anything,
# so it is a setup error before any gate runs, not a red row.
command -v jq >/dev/null 2>&1 || { echo "dogfood: jq is not installed; it parses every tool's JSON and writes the receipt" >&2; exit 2; }

# Resolve identity from cargo itself, NOT by grepping Cargo.toml.
#
# The sed this replaces produced an EMPTY version for any crate using workspace
# inheritance (`version.workspace = true`) — and an empty version made
# version-unpublished PASS, because the crates.io lookup for "" finds nothing.
# Measured 2026-08-20 on pforge-cli: sed gave "", cargo metadata gives 0.2.1,
# and the gate printed "[ OK ] version-unpublished   not yet published" for a
# version string that did not exist. A false pass in the gate whose entire job
# is to stop an immutable double-publish.
#
# The same sed took the FIRST `name =` in the file, which on a virtual workspace
# manifest is whatever member or dependency happens to sort first.
# `cargo metadata --no-deps` lists EVERY workspace member regardless of cwd, so
# it must be filtered by manifest_path — picking ps[0], or requiring len==1,
# silently yields nothing for any member of a workspace.
# _pkg_json prints, as one JSON object, the package whose manifest_path is
# ./Cargo.toml. Both sides go through realpath, so a symlinked checkout still
# matches. Status 1, and no output, when there is no such package or the
# metadata is unreadable (#4377: these readers were python3).
_pkg_json() {
  local here meta mp i=0
  here=$(realpath Cargo.toml 2>/dev/null) || return 1
  meta=$(cargo metadata --no-deps --format-version 1 2>/dev/null) || return 1
  while IFS= read -r mp; do
    if [ "$(realpath "$mp" 2>/dev/null)" = "$here" ]; then
      printf '%s' "$meta" | jq -c ".packages[$i]" 2>/dev/null
      return
    fi
    i=$((i + 1))
  done < <(printf '%s' "$meta" | jq -r '.packages[]? | (.manifest_path // "")' 2>/dev/null)
  return 1
}
_meta() {
  local pj
  pj=$(_pkg_json) || { echo ""; return 0; }
  printf '%s' "$pj" | jq -r --arg f "$1" '(.[$f] // "") | tostring' 2>/dev/null || echo ""
}
CRATE=$(_meta name)
VERSION=$(_meta version)
# Fall back to the old parse only if cargo could not answer, and NEVER proceed
# with an empty version: an unknown version cannot be checked against crates.io.
CRATE="${CRATE:-$(sed -n 's/^name = "\(.*\)"/\1/p' Cargo.toml | head -1)}"
VERSION="${VERSION:-$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)}"
if [ -z "$CRATE" ] || [ -z "$VERSION" ]; then
  echo "dogfood: cannot resolve this crate's identity (name='${CRATE}' version='${VERSION}')." >&2
  echo "  A virtual workspace root has no package of its own. Run dogfood from the" >&2
  echo "  member you are releasing, e.g. crates/<name>/ — pointing it at the root" >&2
  echo "  built the wrong binary (telemetry-server instead of pforge) and cascaded" >&2
  echo "  into a 'no package named' error carrying an EMPTY name, on 2026-08-20." >&2
  ls -d ./*/ crates/*/ 2>/dev/null | head -12 | sed 's/^/    candidate: /' >&2
  exit 2
fi
# Crates that gate their binary behind a `cli` feature need it for test/clippy.
# Look ONLY inside [features]: `cli = { e2e = "…" }` in
# [package.metadata.transports] is not a cargo feature, and matching it made
# every gate below run with `--features cli` against a crate that has no such
# feature ("error: the package does not contain this feature: cli").
#
# A crate may also declare a feature that gates DELIBERATELY-RED tests. pmat's
# Cargo.toml documents `red-phase-tests` as "red-phase TDD tests (expected
# failures, not yet passing) ... NEVER add to any feature bundle" — the same
# contract as `broken-tests`, under a different name. Enabling it turned 24
# by-design failures into a release-blocking NO-GO, which is the harness
# overriding the project's own declaration rather than measuring it.
#
# `--all-features` is NOT a safe fallback. A crate may declare a feature that is
# DELIBERATELY non-compiling: pmat has `broken-tests`, a quarantine with 49
# sites (paiml-mcp-agent-toolkit#1023). Using --all-features there measures the
# quarantine, not the crate, and yields a permanent RED that says nothing about
# release readiness — and a gate that is always red is one everybody learns to
# walk past.
#
# So the fallback is every declared feature MINUS known-broken quarantines, and
# the exclusion is REPORTED. A silent exclusion is how a gate quietly stops
# covering what it claims to.
if grep -qE '^cli *=' <<< "$(awk '/^\[features\]/{f=1;next} /^\[/{f=0} f' Cargo.toml)" ; then
  FEATS="--features cli"; FEAT_NOTE="--features cli"
else
  ALL_FEATS=$(awk '/^\[features\]/{f=1;next} /^\[/{f=0} f' Cargo.toml \
    | grep -oE '^[a-zA-Z0-9_-]+ *=' | tr -d ' =' \
    | grep -vxE 'default|broken-tests|broken|wip|red-phase-tests|red-phase' | sort -u | paste -sd, -)
  EXCLUDED=$(awk '/^\[features\]/{f=1;next} /^\[/{f=0} f' Cargo.toml \
    | grep -oE '^[a-zA-Z0-9_-]+ *=' | tr -d ' =' \
    | grep -xE 'broken-tests|broken|wip|red-phase-tests|red-phase' | sort -u | paste -sd, -)
  if [ -n "$ALL_FEATS" ]; then
    FEATS="--features $ALL_FEATS"
    if [ -n "$EXCLUDED" ]; then FEAT_NOTE="all features EXCEPT quarantined: $EXCLUDED"
    else FEAT_NOTE="all declared features"; fi
  else
    FEATS="--all-features"; FEAT_NOTE="--all-features"
  fi
fi

# $PWD, not $REPO_DIR: the cd above already resolved the target, and a RELATIVE
# argument ("bash dogfood.sh crates/foo" from a repo root) used to concatenate
# into $REPO_DIR/$REPO_DIR/.dogfood — the receipt nested INSIDE the target tree
# one level too deep, where the next run's git-clean counted it as dirt
# (#2644, DF-3). Absolute by construction now.
RECEIPT_DIR="$PWD/.dogfood"
mkdir -p "$RECEIPT_DIR"
# The receipt's stamp honours SOURCE_DATE_EPOCH (the reproducible-build
# convention, DET002) and falls back to the clock: a receipt records when it
# ran, and a caller that wants a pinned stamp sets the epoch. `date -d @E` is
# jq (checked at the top; it writes the receipt) formats it: `strftime` is
# UTC on GNU and BSD alike, where `date -d @E` is GNU-only, and bashrs reads a
# formatted `date` call as DET002 (#4377: this was python3).
TS_EPOCH=${SOURCE_DATE_EPOCH:-$(date -u +%s)}
TS=$(jq -rn --argjson e "$TS_EPOCH" '$e | strftime("%Y%m%dT%H%M%SZ")') \
  || { echo "dogfood: cannot format the receipt stamp from epoch '$TS_EPOCH'" >&2; exit 2; }
# The commit the evidence describes, stamped INTO the receipt: a consumer that
# globs for the newest receipt after a crashed run would otherwise read a
# previous verdict as current with nothing to expose it (#2644, DF-12). With
# the SHA inside, staleness is checkable against HEAD; "unknown" is itself
# evidence (a non-repo cannot carry the tag a receipt gates).
RECEIPT_SHA=$(git rev-parse HEAD 2>/dev/null) || RECEIPT_SHA=unknown
RECEIPT="$RECEIPT_DIR/receipt-$TS.json"
# Written as .partial and atomically renamed on completion: a mid-run crash
# leaves NO receipt — never a complete-looking one (#2644, DF-12 / QUAL-013).
RECEIPT_PARTIAL="$RECEIPT.partial"

# ── gate bookkeeping ─────────────────────────────────────────────────────────
declare -a NAMES=() RESULTS=() NOTES=()
FAILED=0
# ROW ORDER AND ROW TIME (#4672). In 0.70.1 the coverage row ran for about 3.5 h
# before the bashrs row (about 1 min) was reached, and that row was RED: a one-minute
# finding surfaced hours late. So the LONG rows run LAST, after every other row, and
# each row records how long it took. The order changes nothing else: every row still
# runs, none is removed, no threshold moves, and the verdict is still the AND of all
# rows -- a red cheap row does not stop the long rows (scripts/check_dogfood_row_order.sh
# holds both properties). DOGFOOD_LONG_ROWS is the one place the long set is named.
DOGFOOD_LONG_ROWS="test coverage"
declare -a DURS=() ENDS=()
ROW_T0="$SECONDS"
# row_time — the seconds since the previous row closed, and when this one closed
row_time() { DURS+=("$((SECONDS - ROW_T0))"); ENDS+=("$SECONDS"); ROW_T0="$SECONDS"; }
# Statuses:
#   PASS   — the gate ran and its subject held.
#   FAIL   — the gate ran and its subject did not hold  → NO-GO.
#   SKIP   — the gate's subject does not exist in this crate, and its absence is
#            legitimate. The note MUST record the enumeration that found nothing,
#            so "no subject" can be told apart from "did not look".
#   REPORT — the gate RAN and produced a measurement that is deliberately NOT
#            gating. Every REPORT must carry (a) the number it measured and
#            (b) the upstream issue it is waiting on. A REPORT with no issue
#            number is a WARN wearing a costume; do not add one.
#   MANUAL — a hard gate that runs elsewhere (clean-room).
# WARN is retained only for pre-existing hygiene checks. Do not add new WARNs:
# "a WARN in a release protocol is a step everybody learns to walk past."
# Strip BOTH CSI sequences (\e[0m) and charset selects (\e(B, which cargo fmt
# emits) — a note that renders as "(B[m" tells the reader nothing.
strip_ansi() { sed -e 's/\x1b\[[0-9;]*[A-Za-z]//g' -e 's/\x1b([A-Z]//g'; }
gate() { # gate <name> <cmd...> — runs cmd, records pass/fail
  local name="$1"; shift
  local out rc log
  # KEEP THE OUTPUT (#3844; e8c341cca cited #3841 in error). This used to discard `out` into a shell variable, so
  # `gate` was the ONLY row family writing nothing into $WORKLOG -- fmt, clippy, test
  # and bashrs. d8's keep-the-worklog-on-NO-GO fix could not reach them because they
  # never put anything there to keep. A red `test` row's real output was simply gone.
  log="${WORKLOG:-${TMPDIR:-/tmp}}/$name.log"
  out=$("$@" 2>&1); rc=$?          # command substitution, NOT a pipeline: rc is cmd's
  out=$(printf '%s' "$out" | strip_ansi)
  printf '%s\n' "$out" > "$log" 2>/dev/null || :
  local note
  # ANCHORED picker (#3844). The old pattern was an unanchored case-insensitive
  # 'error|fail|...' and it matched SUBSTRINGS INSIDE DEPENDENCY NAMES, so on a red
  # row the entire visible explanation could be a `Compiling` line emitted minutes
  # before the real diagnostic. Three instances measured on ONE yoga run:
  #   clippy      -> "Compiling thiserror v1.0.69"            ("error" in thiserror)
  #   test        -> "Compiling proc-macro-error-attr2 v2.0.0"
  #   dogfood-use -> "2 pass / 0 fail / 2 skip"               ("fail" inside "0 fail")
  # The last is the clearest: a FAILING row explained by a line saying zero failures.
  note=$(printf '%s' "$out" | grep -nE '^(error|error\[|warning:)|^test result: FAILED|panicked at|^FAIL[: ]|^\s*✗|REGRESSION|^Error:' | head -1 | cut -d: -f2-)
  # Fall back to the LAST line, never to an unanchored match: a trailing summary is
  # a worse note than a real diagnostic but it cannot be a dependency's name.
  [ -z "$note" ] && note=$(printf '%s' "$out" | tail -1)
  [ "$rc" -ne 0 ] && note="$note  [log: $log]"
  NAMES+=("$name"); row_time
  if [ $rc -eq 0 ]; then RESULTS+=("PASS"); else RESULTS+=("FAIL"); FAILED=1; fi
  NOTES+=("${note:0:120}")
  printf '  [%s] %-26s %s\n' "$([ $rc -eq 0 ] && echo ' OK ' || echo 'FAIL')" "$name" "${note:0:80}"
}
# #3957 F1b, operator ruling (a) 2026-09-23. DEFER is ABOLISHED ("no defer": a row is
# measured or it is RED). Exactly two rows cannot be measured BEFORE a publish by
# construction -- a workspace root cannot dry-run before its members are on the registry,
# and no host can `cargo install` a version that is not on crates.io -- and they alone may
# be OPEN: a named post-publish obligation, legal in --phase pre-publish only, listed on the
# receipt as OPEN and never as passed. In any other phase an OPEN row is an unmet obligation
# and FAILs, which is what makes the post-publish dogfood discharge it. The list is closed.
POST_PUBLISH_OBLIGATIONS="publish-dry-run declared:check_multiplatform_dogfood"
# #5079, what --phase nightly owes. It has no OPEN state, so each of the two obligations above gets a
# phase definition instead of a permanent red:
#   · publish-dry-run is MEASURED at H, as the whole workspace (`cargo publish --workspace --dry-run`),
#     which packages and verifies every member against the others' local sources, so it does not wait
#     on the registry. PASS or FAIL on its exit code; never --allow-dirty.
#   · declared:check_multiplatform_dogfood installs the PUBLISHED version on each host. Before a publish
#     there is nothing to install, so it is not in the nightly row set: not a SKIP row, no row at all.
#     The pre-publish and post-publish phases still owe it.
NIGHTLY_NOT_OWED="declared:check_multiplatform_dogfood"
nightly_owes() { # nightly_owes <row> -> 1 when --phase nightly does not owe <row>, by phase definition
  [ "$DOGFOOD_PHASE" = nightly ] || return 0
  case " $NIGHTLY_NOT_OWED " in *" $1 "*) return 1 ;; esac
  return 0
}
publish_dry_run_at_h() { # the workspace dry-run at H; the caller reads its exit code
  env -u CARGO_REGISTRY_TOKEN cargo publish --workspace --dry-run
}
mark_publish_dry_run() { # mark_publish_dry_run <rc> <output> -- row 10
  if [ "$DOGFOOD_PHASE" = pre-publish ]; then
    mark publish-dry-run OPEN "a workspace root cannot dry-run before its members are on the registry; discharged by the cascade's own per-tier publish and the post-publish dogfood"
  elif [ "$1" -eq 0 ]; then
    mark publish-dry-run PASS "packages cleanly$([ "$DOGFOOD_PHASE" = nightly ] && printf ' (cargo publish --workspace --dry-run at H)')"
  else
    mark publish-dry-run FAIL "$(printf '%s' "$2" | grep -iE 'error' | head -1)"
  fi
}
mark() { # mark <name> <PASS|FAIL|SKIP|REPORT|WARN|INFO|MANUAL|OPEN> <note>
  local st="$2" note="$3"
  if [ "$st" = DEFER ]; then
    st=FAIL; note="DEFER is abolished (operator 2026-09-23, \"no defer\"): a row is measured or it is RED -- $note"
  fi
  if [ "$st" = OPEN ] && [ "$DOGFOOD_PHASE" = nightly ]; then
    st=FAIL; note="NOT_MEASURED at H: --phase nightly has no OPEN state, and a row it cannot measure is RED: $note"
  elif [ "$st" = OPEN ] && [ "$DOGFOOD_PHASE" != pre-publish ]; then
    st=FAIL; note="an OPEN post-publish obligation outside --phase pre-publish is an UNMET obligation: $note"
  elif [ "$st" = OPEN ]; then
    case " $POST_PUBLISH_OBLIGATIONS " in *" $1 "*) ;; *) st=FAIL; note="only [$POST_PUBLISH_OBLIGATIONS] may be OPEN; '$1' is not a post-publish obligation: $note" ;; esac
  fi
  NAMES+=("$1"); RESULTS+=("$st"); NOTES+=("${note:0:200}"); row_time
  [ "$st" = FAIL ] && FAILED=1
  printf '  [%s] %-26s %s\n' "$([ "$st" = PASS ] && echo ' OK ' || echo "$st")" "$1" "${note:0:96}"
}
# classify_declared <name> <path> <rc> <log> — records ONE declared gate's row from its exit
# code and log; returns 1 when the row counts against the declared gates. A function so the
# rule can be lifted and driven by a case table (scripts/check_dogfood_no_defer.sh).
classify_declared() {
  local name="$1" path="$2" rc="$3" log="$4" tail defer obl scoped
  tail=$(tail -3 "$log" 2>/dev/null | strip_ansi | tr '\n' ' ')
  defer=$(grep -m1 '^DEFERRED: ' "$log" 2>/dev/null | strip_ansi)
  obl=$(grep -m1 '^OPEN-OBLIGATION: ' "$log" 2>/dev/null | strip_ansi)
  # #4086: a gate that judged a RECORDED scope instead of its full subject says so on a `SCOPED:` line
  # (check_model_ladder.sh under a release's emergency scope). The row carries it, green or red: a
  # scoped pass that read `exit=0` would be indistinguishable from the full gate passing. Only the scope's
  # NAME is carried (the line reads `SCOPED: <name> -- <why>`): mark() keeps 200 chars of a note, and a
  # long prefix would push a red row's reason out of it.
  scoped=$(grep -m1 '^SCOPED: ' "$log" 2>/dev/null | strip_ansi | cut -c1-120)
  scoped=${scoped%% -- *}
  scoped=${scoped:+ -- $scoped (a recorded scope, not the full gate)}
  if [ -n "$defer" ]; then
    # #3957 F1b: the DEFERRED: hatch is gone. A gate that still says it is a refusal to measure.
    mark "$name" FAIL "$path printed a DEFERRED: line -- DEFER is abolished (#3957 F1b): ${defer#DEFERRED: }"
    return 1
  elif [ -n "$obl" ] && [ "$rc" -eq 0 ]; then
    # A named post-publish obligation. mark() admits OPEN only for the closed list, pre-publish.
    mark "$name" OPEN "$path: ${obl#OPEN-OBLIGATION: }"
    [ "${RESULTS[${#RESULTS[@]}-1]}" = OPEN ] || return 1
  elif [ "$rc" -eq 0 ]; then
    mark "$name" PASS "$path exit=0$scoped"
  elif [ "$DOGFOOD_PHASE" = nightly ] && grep -qE 'STALE BY SHA|no receipt at ' "$log" 2>/dev/null; then
    # --phase nightly measures H. A lane whose receipt is for another commit, or absent, has not
    # measured H: NOT_MEASURED, which is RED, and named so a reader knows which lane owes H.
    mark "$name" FAIL "NOT_MEASURED at H: $path has no receipt for this commit (stale by sha, or none) — $tail"
    return 1
  else
    mark "$name" FAIL "$path exit=$rc$scoped — $tail"
    return 1
  fi
  return 0
}
# run_to <logfile> <cmd...> — runs cmd with stdout+stderr to <logfile> and puts
# the command's OWN exit status in $RUN_RC. Never a pipeline: `cmd | tee log`
# yields tee's status, and `cmd | grep -q x || fallback` binds the `||` to grep.
# Both have produced false GREENs in this fleet; use this and read $RUN_RC.
RUN_RC=0
run_to() { local log="$1"; shift; "$@" > "$log" 2>&1; RUN_RC=$?; }
# run_split <outfile> <errfile> <cmd...> — same, but keeps stdout and stderr
# apart (bashrs puts machine-readable JSON on stdout and its scan receipt on
# stderr; merging them destroys the receipt check).
run_split() { local o="$1" e="$2"; shift 2; "$@" > "$o" 2> "$e"; RUN_RC=$?; }

# SKILL_DIR is resolved at the top of this file, before the `cd` — see the note
# there. It must not be recomputed here: from inside the target repo a relative
# ${BASH_SOURCE[0]} points at the wrong tree.
WORKLOG=$(mktemp -d)
# The delete is guarded (SEC011): an empty or root WORKLOG is left alone.
# A NO-GO KEEPS ITS EVIDENCE. This used to delete the worklog unconditionally on exit,
# while the FAIL messages cite paths inside it -- "[FAIL] pv-lint ... see
# /tmp/tmp.XXXX/pv-lint.log" and "mark model-parity FAIL ... ($WORKLOG/c14-build.log)".
# So a NO-GO told the operator to read logs it had just destroyed. Measured by aprender-d8
# in the 0.69.1 tail rehearsal: a 38m20s run ended NO-GO with four red rows whose causes
# were unreadable, and gate()'s note-picker surfaced a benign "warning:" line as the
# coverage row's entire visible output. That is the difference between one 38-minute run
# and three, which is why it is fixed for 0.69.1 rather than filed.
#
# On a GO the worklog is noise and is removed as before. On a NO-GO it is the only record
# of WHY, so it is kept and its path is printed.
_rm_worklog() {
  local v="${WORKLOG:-}"
  case "$v" in
    /tmp/?*|/var/folders/?*|/mnt/?*|"${TMPDIR:-/tmp}"/?*) ;;
    *) return 0 ;;
  esac
  [ -n "$v" ] && [ "$v" != "/" ] || return 0
  if [ "${FAILED:-0}" -ne 0 ]; then
    printf '\nWORKLOG KEPT (verdict was not GO): %s\n  every FAIL row above cites a log in here; it is not deleted so the causes stay readable\n' "$v" >&2
    return 0
  fi
  rm -rf -- "$v" || :
}
trap _rm_worklog EXIT

# THE VERIFIER-PINNING RULE, and the two pins that implement it, live in exactly
# one file. Read scripts/verifier_pin.sh — the rule is stated there and nowhere
# else, because a rule restated is a rule that drifts. This runner only CALLS it.
if [ -f "$SKILL_DIR/verifier_pin.sh" ]; then
  . "$SKILL_DIR/verifier_pin.sh"
else
  echo "dogfood: $SKILL_DIR/verifier_pin.sh is missing." >&2
  echo "  It carries the rule that decides WHICH pv and WHICH pmat this protocol" >&2
  echo "  is allowed to believe. Without it every verifier would fall back to" >&2
  echo "  PATH, which is the exact defect #2640 closed. Refusing to run." >&2
  exit 2
fi
if [ -f "$SKILL_DIR/bashrs_pin.sh" ]; then
  . "$SKILL_DIR/bashrs_pin.sh"
else
  echo "dogfood: $SKILL_DIR/bashrs_pin.sh is missing." >&2
  echo "  It resolves the pinned bashrs from tools.toml without falling back to" >&2
  echo "  PATH. Refusing to run." >&2
  exit 2
fi

# THE PINS RESOLVE BEFORE ANY GATE RUNS. The declared gates below execute as
# CHILD processes and consume the pins from the environment (the lib exports
# them) — a pin resolved after they ran is a pin delivered to nobody, while
# pin_audit certified consumption the environment never carried (#2644, VPIN-4).
#
# The pmat pin is called here with NO artifact: for every crate but pmat that
# already yields the final answer (the fleet pmat). For the one crate where the
# artifact matters — releasing pmat itself — it cannot exist before the build,
# so this phase leaves PMAT_BIN EMPTY there and any declared gate consuming it
# fails closed rather than measuring a PATH binary that is not the build being
# released. The post-build call further down upgrades the pin to the artifact.
verifier_pin_pmat "$CRATE" ""
PV=""
verifier_pin_pv
VERIFIER_PIN_PV_RC=$?
BASHRS=""
BASHRS_PIN=""
bashrs_pin_resolve
BASHRS_PIN_RC=$?

# The banner names the phase that RAN (#3543): it read "pre-release" in the post-publish run too, so
# a reader of that log believed they were looking at the pre-release gate set.
phase_banner() { printf '══ dogfood %s: %s v%s ══\n' "$1" "$2" "$3"; }
phase_banner "$DOGFOOD_PHASE" "$CRATE" "$VERSION"

# ── 1. hygiene ───────────────────────────────────────────────────────────────
# `.dogfood/` (this receipt), `.pmat/` (the index the pmat gate must build before
# CB-200 can run at all) and `.pv/` (pv's lint cache) are artefacts THIS PROTOCOL
# creates. Excluding them is not hiding dirt — it is refusing to let the
# measurement fail itself. Everything else, including untracked shell scripts,
# still counts. Ask the crate to gitignore all three.
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  # A failed `git status` used to leave DIRTY empty, and empty read as clean:
  # the absence of the measurement wearing the measurement's PASS (#2644, DF-7).
  # A release is a tag; a directory that cannot carry one fails the gate.
  mark git-clean FAIL "not a git repository — cleanliness cannot be measured and a tag cannot exist; a missing measurement is RED, never clean"
else
  DIRTY=$(git status --porcelain 2>/dev/null | grep -vE '^\?\? ([^ ]*/)?\.(dogfood|pmat|pv)/?$' | head -1)
  if [ -z "$DIRTY" ]; then mark git-clean PASS "working tree clean"
  else mark git-clean WARN "uncommitted changes present (commit before tagging)"; fi
fi

# ── 1b. the crate's OWN release gates, DISCOVERED not duplicated ────────────
#
# A repo that has written its own release guards must not have to get them
# copied into this runner — that is how the runner acquired a second copy of
# itself (#2640). The declaration lives in the crate's Cargo.toml, versioned
# with the code it guards, and reuses the mechanism this runner already
# implements for [package.metadata.transports]:
#
#   [package.metadata.dogfood]
#   gates = ["scripts/check_multiplatform_dogfood.sh", "scripts/dogfood_surfaces.sh"]
#
# Each discovered gate gets its OWN row in the receipt. Rolling them into one
# aggregate verdict is how a red gate hides behind a green neighbour.
#
# TWO VACUITY GUARDS, because a clean sweep over an empty set is this protocol's
# signature failure and it reappears one layer up at DISCOVERY:
#   · a declared script that does not exist is FAIL, never SKIP. "Declared but
#     absent" is the state a deleted guard leaves behind, and a SKIP would make
#     deleting a guard the cheapest way to make it stop complaining.
#   · no [package.metadata.dogfood] block at all, or `gates = []`, is FAIL. A
#     crate with zero release gates of its own is a claim, and an unmade claim
#     reads exactly like a satisfied one.
run_to "$WORKLOG/meta-dogfood.json" cargo metadata --no-deps --format-version 1
DG_META_RC=$RUN_RC
# ONE parser, shared with scripts/check_verifier_pinning.sh — see
# scripts/lib/dogfood_gates.jq (#4377: ported from Python). This used to be an embedded heredoc while the
# guard scraped the same TOML with awk+grep, so the guard's scan universe could
# be strictly smaller than the set the runner EXECUTES (#2644 audit, CI-3/VP-05).
DG_PLAN=$(jq -r --arg crate "$CRATE" -f "$SKILL_DIR/lib/dogfood_gates.jq" \
  "$WORKLOG/meta-dogfood.json" 2>/dev/null || echo "META_ERROR")
if [ "$DG_META_RC" -ne 0 ]; then
  mark dogfood-gates FAIL "\`cargo metadata\` failed (exit=$DG_META_RC) — the release gates this crate declares could not be discovered, so none of them ran"
elif [ "$DG_PLAN" = "META_ERROR" ]; then
  # cargo succeeded; the jq step died. The old message blamed cargo with
  # "failed (exit=0)" attached — an operator sent to the wrong component
  # (#2644, CI-4).
  mark dogfood-gates FAIL "gate discovery's jq step failed (cargo metadata itself exited 0) — \`$SKILL_DIR/lib/dogfood_gates.jq\` could not parse the declaration (or is missing), so no declared gate ran"
elif [ "$DG_PLAN" = "NOPKG" ]; then
  mark dogfood-gates FAIL "no package named '$CRATE' in cargo metadata — run dogfood from the crate dir, not the virtual workspace root"
elif [ "$DG_PLAN" = "NODECL" ]; then
  mark dogfood-gates FAIL "no [package.metadata.dogfood] in Cargo.toml. Declare the release gates this crate owns, e.g.  [package.metadata.dogfood]  gates = [\"scripts/check_multiplatform_dogfood.sh\"]. A crate that declares none is asserting it has none — say so deliberately, in the manifest, where review can see it."
elif [ "$DG_PLAN" = "EMPTY" ]; then
  mark dogfood-gates FAIL "[package.metadata.dogfood] declares \`gates = []\` — a clean sweep over an empty gate set is the vacuous pass this protocol exists to refuse. Declare the gates, or remove the claim to have any."
elif [ "$DG_PLAN" = "BADSHAPE" ]; then
  mark dogfood-gates FAIL "[package.metadata.dogfood] gates must be a non-empty list of script paths — a malformed declaration verifies nothing"
else
  # The declared gates that resolve an `apr` binary through scripts/apr_bin.sh need
  # target/release/apr to EXIST and to carry HEAD's sha. This loop used to run ~293
  # lines BEFORE the release build below, so `declared:float16_greedy_parity` and
  # `declared:tokenizer_parity` fell through to whatever target/debug/apr was lying
  # around, saw a stale sha, and printed STALE apr BINARY -- a REFUSAL to measure, not
  # a measurement. On any tree that has ever built a debug binary (every dev box, and
  # any release runner that has built before) that made pre-publish dogfood unable to
  # reach GO, so check_publish_preflight R5 could never accept a receipt and the tag
  # could never be gated. Measured by aprender-d8 in the 0.69.1 tail rehearsal.
  #
  # Build it here, before the gates that read it. FEATS is set far above (the feature
  # resolution around line 130), and the `cargo build --release` further down is then a
  # cache hit rather than a second compile.
  # This pre-build is an ENABLER, not a gate, and its failure must not be charged to
  # gates that never touch a binary. aprender-d8 measured the regression: inside
  # check_verifier_pinning.sh's temp-dir fixture the build cannot succeed, and marking
  # `dogfood-gates` FAIL turned that gate RED even though all 18 MUST-FLAG, all 16
  # MUST-NOT-FLAG and all 7 CALL-SITE rows passed. A build failure invalidates
  # float16_greedy_parity and tokenizer_parity -- and those two REFUSE LOUDLY on their
  # own (STALE apr BINARY, exit 1), which is the honest attribution. So: note it and let
  # the dependent gates speak for themselves.
  # shellcheck disable=SC2086
  if ! cargo build --release $FEATS --bin apr > "$WORKLOG/prebuild-apr.log" 2>&1; then
    printf 'NOTE  no target/release/apr could be built here (%s); any declared gate that resolves an apr binary will refuse by name rather than measure\n' \
      "$WORKLOG/prebuild-apr.log"
  fi
  DG_N=0; DG_BAD=0
  while read -r dg_kind dg_path; do
    [ "$dg_kind" = "GATE" ] || continue
    DG_N=$((DG_N + 1))
    dg_name="declared:$(basename "$dg_path" .sh)"
    if ! nightly_owes "$dg_name"; then
      DG_N=$((DG_N - 1))
      printf '  not in the nightly row set (phase definition, #5079): %s needs the published crate\n' "$dg_name"
      continue
    fi
    if [ ! -f "$dg_path" ]; then
      mark "$dg_name" FAIL "declared in [package.metadata.dogfood] but no such file: $dg_path — a declared gate that does not exist is a deleted gate, not an absent requirement"
      DG_BAD=$((DG_BAD + 1)); continue
    fi
    run_to "$WORKLOG/$(basename "$dg_path").log" bash "$dg_path"
    classify_declared "$dg_name" "$dg_path" "$RUN_RC" "$WORKLOG/$(basename "$dg_path").log" || DG_BAD=$((DG_BAD + 1))
  done <<EOF
$DG_PLAN
EOF
  if [ "$DG_N" -eq 0 ]; then
    mark dogfood-gates FAIL "[package.metadata.dogfood] parsed but yielded no gate — a declaration matching nothing is not a pass"
  elif [ "$DG_BAD" -eq 0 ]; then
    mark dogfood-gates PASS "$DG_N declared gate(s) discovered and all green"
  else
    mark dogfood-gates FAIL "$DG_N declared gate(s) discovered, $DG_BAD RED (each named in its own row above)"
  fi
fi

# DOGFOOD_GATES_ONLY runs the discovery section and stops. It exists so the
# discovery mechanism itself can be exercised — by
# scripts/check_verifier_pinning.sh's fleet-path test, and by hand — without
# paying for a full release sweep, and it runs the SAME
# code the release runs rather than a copy of it, which is the whole point of
# this ticket. It can never print GO: a partial run is not a verdict.
if [ -n "${DOGFOOD_GATES_ONLY:-}" ]; then
  echo "────────────────────────────────────────────────"
  echo "PARTIAL: DOGFOOD_GATES_ONLY — only the declared repo gates above ran."
  echo "         This is NOT a release verdict. A GO comes only from a full run."
  exit "$FAILED"
fi

# ── 2 + 10. version + publish dry-run (authoritative: cargo's own registry
# index, not a flaky crates.io HTTP call). A dry-run SUCCEEDS even when the
# version exists (it only warns), so the "already exists" string — not the exit
# code — is what tells us the version is taken.
# index_version_state CRATE VERSION -> prints ONE line: "present", "absent", "crate-absent" or
# "unknown <why>", from the crates.io SPARSE INDEX (the file cargo itself resolves against). Both
# publish phases ask it (#3543): pre-publish needs the version ABSENT, post-publish needs it PRESENT.
# The SPARSE INDEX is consulted, not the web API: it is the file cargo itself
# resolves against, it is not rate-limited the way api/v1 is (measured
# 2026-09-03: two api/v1 calls in a row answered HTTP 429), and a crate that
# has never been published answers 404 -- the strongest possible "absent", not
# a transport failure (third review of #2859, dogfood-curl-404-defect). The
# HTTP status is read separately from the body so 404, 200 and anything else
# each get their own verdict.
# The index is keyed by the LOWERCASED name (crates.io folds case; cargo
# metadata reports the manifest's spelling verbatim) -- fifth review of
# #2859, F-CRATES-IO-CASE.
index_version_state() {
  local name path code rc parse
  name=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "${#name}" in
    1) path="1/$name" ;; 2) path="2/$name" ;; 3) path="3/${name:0:1}/$name" ;;
    *) path="${name:0:2}/${name:2:2}/$name" ;;
  esac
  code=$(curl -sS -o "$WORKLOG/registry.ndjson" -w '%{http_code}' \
        -A "aprender-dogfood (+https://github.com/paiml/aprender)" \
        "https://index.crates.io/$path" 2>"$WORKLOG/registry.err"); rc=$?
  if [ "$rc" -ne 0 ]; then
    printf 'unknown index.crates.io not consulted (curl exit=%s): %s\n' "$rc" "$(tail -1 "$WORKLOG/registry.err" 2>/dev/null | cut -c1-100)"; return 0
  fi
  case "$code" in
    404) printf 'crate-absent\n'; return 0 ;;
    200) ;;
    *) printf 'unknown index.crates.io answered HTTP %s for %s\n' "$code" "$1"; return 0 ;;
  esac
  # Three outcomes, three exit codes: 0 the version is in the index, 1 the
  # index parsed and does not carry it, 2 the body is not the index (an HTML
  # error page behind a 200, a captive portal). Only 1 is "absent"; 2 is
  # UNKNOWN -- a gate that read `unparseable` as `absent` was fail-open
  # (fourth review of #2859, dogfood-index-decode-bypass).
  # jq reads every record before it answers, so one malformed line anywhere is
  # 2 (unknown), even after a match. That is stricter than the python3 it
  # replaced (#4377), never looser. A jq that dies prints nothing, which is also 2.
  parse=$(jq -n --arg want "$2" '[inputs] as $r
    | if ($r | length) == 0 then 2
      elif any($r | .[]; (type != "object") or ((has("vers")) | not)) then 2
      elif any($r | .[]; .vers == $want) then 0
      else 1 end' "$WORKLOG/registry.ndjson" 2>/dev/null) || parse=2
  case "$parse" in 0|1) ;; *) parse=2 ;; esac
  case "$parse" in
    0) printf 'present\n' ;;
    1) printf 'absent\n' ;;
    *) printf 'unknown index.crates.io answered HTTP 200 but the body is not the index (%s…)\n' "$(head -c 60 "$WORKLOG/registry.ndjson" | tr -d '\n' | cut -c1-60)" ;;
  esac
}

# version_row PHASE CRATE VERSION STATE -> "ROW STATUS NOTE", the version row a publish phase owes (#3543)
#   pre-publish   version-unpublished: PASS only when the version is ABSENT (the cascade must not collide)
#   post-publish  version-published:   PASS only when the version is PRESENT (the cascade ran), and
#                 mark_version_row also requires it to INSTALL from crates.io. This
#                 phase used to run the pre-publish row, which a successful publish turns RED forever,
#                 so the post-publish dogfood could never say GO (0.68.2, 2026-09-20).
#   nightly       version-unpublished: VERSION is the train's target (DOGFOOD_TARGET_VERSION); PASS only
#                 when it is X.Y.Z, absent, and strictly above MAX, the highest stable version the index
#                 carries (5th argument; "" when the crate is not on the index). A target at or below MAX
#                 is a train that would publish backwards or collide.
# An unknown index is FAIL in every phase: an unconsulted registry is not evidence either way.
version_row() {
  local phase=$1 crate=$2 ver=$3 state=$4 max=${5:-} why=""
  case "$state" in unknown\ *) why=${state#unknown }; state=unknown ;; esac
  if [ "$phase" = nightly ]; then
    if ! [[ "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      printf 'version-unpublished FAIL NOT_MEASURED: the train target %s is not X.Y.Z (DOGFOOD_TARGET_VERSION; nightly phase)\n' "${ver:-<unset>}"; return 0
    fi
    case "$state" in
      unknown) printf 'version-unpublished FAIL %s — the target %s cannot be compared with crates.io (nightly phase)\n' "$why" "$ver" ;;
      present) printf 'version-unpublished FAIL %s %s, the train target, is ALREADY in the crates.io index (nightly phase)\n' "$crate" "$ver" ;;
      crate-absent) printf 'version-unpublished PASS %s is not in the crates.io index at all (HTTP 404), so the target %s is above it (nightly phase)\n' "$crate" "$ver" ;;
      absent)
        if [ -z "$max" ]; then
          printf 'version-unpublished FAIL the crates.io index for %s carries no stable X.Y.Z version to compare the target %s with (nightly phase)\n' "$crate" "$ver"
        elif [ "$ver" != "$max" ] && [ "$(printf '%s\n%s\n' "$max" "$ver" | sort -V | tail -n 1)" = "$ver" ]; then
          printf 'version-unpublished PASS the train target %s is above crates.io max %s (consulted directly; nightly phase)\n' "$ver" "$max"
        else
          printf 'version-unpublished FAIL the train target %s is not above crates.io max %s — the train would publish backwards (nightly phase)\n' "$ver" "$max"
        fi ;;
      *) printf 'version-unpublished FAIL version_row has no verdict for phase nightly, state %s\n' "$state" ;;
    esac
    return 0
  fi
  case "$phase:$state" in
    pre-publish:absent)        printf 'version-unpublished PASS %s absent from the crates.io index (consulted directly, HTTP 200, index parsed; pre-publish phase)\n' "$ver" ;;
    pre-publish:crate-absent)  printf 'version-unpublished PASS %s is not in the crates.io index at all (HTTP 404), so %s is absent (pre-publish phase)\n' "$crate" "$ver" ;;
    pre-publish:present)       printf 'version-unpublished FAIL %s %s is ALREADY in the crates.io index — bump the version\n' "$crate" "$ver" ;;
    pre-publish:unknown)       printf 'version-unpublished FAIL %s — the version'"'"'s status is UNKNOWN\n' "$why" ;;
    post-publish:present)      printf 'version-published PASS %s %s is in the crates.io index (consulted directly), as the post-publish phase requires\n' "$crate" "$ver" ;;
    post-publish:absent)       printf 'version-published FAIL %s %s is NOT in the crates.io index — this phase runs after the cascade, so the version was not published\n' "$crate" "$ver" ;;
    post-publish:crate-absent) printf 'version-published FAIL %s is not in the crates.io index at all (HTTP 404) — this phase runs after the cascade, so nothing was published\n' "$crate" ;;
    post-publish:unknown)      printf 'version-published FAIL %s — whether %s was published is UNKNOWN\n' "$why" "$ver" ;;
    *)                         printf 'version-unpublished FAIL version_row has no verdict for phase %s, state %s\n' "$phase" "$state" ;;
  esac
}

# published_install_check CRATE VERSION -> "ok <what>" or "fail <why>". #3543: post-publish the version
# must be "on the index, resolvable, and `cargo install` of it works". Presence in the index is not
# installability: a yanked version is still listed, and a published crate can miss a file it needs
# to build (the CB-510 class). So the published crate is installed from crates.io, exactly as a user
# would (`--version =<v> --locked`, a scratch root, the token unset), and every binary it installs
# must report the version. Resolution happens inside that install; a version cargo cannot resolve
# fails it.
published_install_check() {
  local root="$WORKLOG/published-install" rc b v n=0 bad=""
  env -u CARGO_REGISTRY_TOKEN cargo install "$1" --version "=$2" --locked --root "$root" \
      --target-dir "$WORKLOG/published-install-target" > "$WORKLOG/published-install.log" 2>&1; rc=$?
  if [ "$rc" -ne 0 ]; then
    printf 'fail `cargo install %s --version =%s --locked` exited %s: %s\n' "$1" "$2" "$rc" \
      "$(grep -E '^error' "$WORKLOG/published-install.log" | head -n 1 | strip_ansi | cut -c1-120)"
    return 0
  fi
  for b in "$root"/bin/*; do
    [ -f "$b" ] && [ -x "$b" ] || continue
    n=$((n + 1))
    v=$("$b" --version 2>&1 | head -n 1)
    case "$v" in *"$2"*) ;; *) bad="$bad $(basename "$b")='$v'" ;; esac
  done
  [ "$n" -gt 0 ] || { printf 'fail `cargo install %s --version =%s` succeeded but installed no binary\n' "$1" "$2"; return 0; }
  [ -z "$bad" ] || { printf 'fail the binaries installed from crates.io do not report %s:%s\n' "$2" "$bad"; return 0; }
  printf 'ok %s binary(ies) installed from crates.io (--version =%s --locked) report %s\n' "$n" "$2" "$2"
}

# mark_version_row PHASE -> marks the row version_row decides, from a fresh index lookup; post-publish,
# a version the index carries must also INSTALL (published_install_check)
mark_version_row() {
  local row st note line state inst ver="$VERSION" max=""
  [ "$1" = nightly ] && ver="${DOGFOOD_TARGET_VERSION:-}"
  state=$(index_version_state "$CRATE" "$ver")
  if [ "$1" = nightly ] && [ "$state" = absent ]; then
    # The highest stable version on the index, in bash (no new python): X.Y.Z only, sort -V.
    max=$(grep -oE '"vers":"[0-9]+\.[0-9]+\.[0-9]+"' "$WORKLOG/registry.ndjson" 2>/dev/null \
          | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | sort -V | tail -n 1)
  fi
  line=$(version_row "$1" "$CRATE" "$ver" "$state" "$max")
  row=${line%% *}; line=${line#* }; st=${line%% *}; note=${line#* }
  if [ "$1" = post-publish ] && [ "$state" = present ]; then
    inst=$(published_install_check "$CRATE" "$VERSION")
    case "$inst" in
      ok\ *) note="$note; resolvable, and \`cargo install\` of it works: ${inst#ok }" ;;
      *)     st=FAIL; note="$CRATE $VERSION is in the crates.io index but is NOT installable: ${inst#fail }" ;;
    esac
  fi
  mark "$row" "$st" "$note"
}

if [ "$DOGFOOD_PHASE" = pre-publish ] || [ "$DOGFOOD_PHASE" = nightly ]; then
  # Before the cascade a dry-run of a workspace root cannot resolve its own
  # members (they are not on the registry yet), so it fails for a reason that
  # says nothing about the version. The question this row exists to answer --
  # "is $VERSION already on crates.io?" -- is asked of the registry directly.
  DRY=""; DRC=0
  # --phase nightly measures the packaging at H (row 10, #5079): the WORKSPACE dry-run resolves the
  # members against each other's local sources, so the registry reason above does not apply to it.
  if [ "$DOGFOOD_PHASE" = nightly ]; then DRY=$(publish_dry_run_at_h 2>&1); DRC=$?; fi
  mark_version_row "$DOGFOOD_PHASE"
else
DRY=$(env -u CARGO_REGISTRY_TOKEN cargo publish --dry-run --allow-dirty 2>&1); DRC=$?
if [ "$DOGFOOD_PHASE" = post-publish ]; then
  # #3543: after the cascade the version SHOULD be on crates.io. The dry-run above still runs --
  # row 10 (publish-dry-run) reads DRC, discharging the pre-publish OPEN obligation -- but the version row is
  # the index lookup, asserting the opposite of pre-publish.
  mark_version_row post-publish
# Here-string, never `printf | grep -q`: with the marker early and more than a
# pipe buffer behind it, grep exits at first match, printf takes SIGPIPE, and
# under pipefail the `if` reads 141 — a PUBLISHED version marked "not yet
# published" (#2644, DF-2; the same construct inverted a verdict the other way
# in the pinning guard, VP-06).
elif grep -qiE "already (exists|uploaded)" <<< "$DRY"; then
  mark version-unpublished FAIL "$CRATE $VERSION is ALREADY on crates.io — bump the version"
elif [ "$DRC" -ne 0 ]; then
  # No already-exists marker AND the dry-run itself died: the registry was
  # never consulted, so "not yet published" is an assertion with no source
  # behind it (#2644, DF-8) — same empty-and-zero rule as the advisory gate.
  mark version-unpublished FAIL "cargo publish --dry-run failed (exit=$DRC) with no already-exists marker — the registry was never consulted, so the version's status is UNKNOWN: $(tail -2 <<< "$DRY" | strip_ansi | tr '\n' ' ' | cut -c1-120)"
else
  mark version-unpublished PASS "$VERSION not yet published (dry-run exit 0, no already-exists marker)"
fi
fi

# ── 3. changelog mentions the version ───────────────────────────────────────
# A workspace member keeps its CHANGELOG and Makefile at the repo root. Looking
# only in the crate dir reported "no CHANGELOG.md" for a repo that has one three
# directories up — the same false-negative that made dogfood-use claim a crate
# had no dogfood gate when it did.
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || echo .)"
find_up() {  # echo the first of $1 in CWD then the repo root, or nothing
  [ -f "$1" ] && { printf '%s' "$1"; return; }
  [ -f "$REPO_ROOT/$1" ] && printf '%s' "$REPO_ROOT/$1"
}
CHANGELOG_PATH=$(find_up CHANGELOG.md)
if [ -n "$CHANGELOG_PATH" ] && grep -qF "$VERSION" "$CHANGELOG_PATH"; then mark changelog PASS "CHANGELOG has $VERSION"
elif [ -n "$CHANGELOG_PATH" ]; then mark changelog WARN "$CHANGELOG_PATH has no entry for $VERSION"
else mark changelog WARN "no CHANGELOG.md (looked in $PWD and $REPO_ROOT)"; fi

# ── C316 item 2c (#4672): pre-publish READS what the commit already has ─────
# fmt and test re-ran, on the release commit, work CI had already done for that same commit. In
# --phase pre-publish they now read it instead, for exactly HEAD's sha: fmt reads `ci / gate`
# (same `cargo fmt --all -- --check`), test reads `workspace-test` (nextest --lib over the whole
# workspace; the root facade's doctests and bin tests are not in it). No green receipt for that
# sha is RED, never a skip: a red, pending or missing check, a green check on another commit, a
# failed GitHub read, and a tree with uncommitted tracked changes. Coverage reads the receipt
# cut_tag already requires: `tag_coverage_gate.sh --resolve SHA` (the coverage-nightly receipt,
# #4734), PASS only on its rc 0. clippy stays measured; see where it sits (C314 design round, #4886).
# One GraphQL call (GH-1); scripts/release/sha_checks.sh --self-test plants the reds.
CI_READ="" CI_READ_ERR="" CI_SHA=""
CI_SPEC_GATE="CI:ci / gate" CI_SPEC_TEST="CI:workspace-test"
if [ "$DOGFOOD_PHASE" = pre-publish ]; then
  CI_SHA=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null)
  if [ -z "$CI_SHA" ]; then CI_READ_ERR="there is no git HEAD to read CI for"
  elif [ -n "$(git -C "$REPO_ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    CI_READ_ERR="the tree has uncommitted tracked changes, so no CI result for ${CI_SHA:0:10} describes it"
  else
    CI_READ=$(bash "$SKILL_DIR/release/sha_checks.sh" "$CI_SHA" "$CI_SPEC_GATE" "$CI_SPEC_TEST" 2>&1)
    printf '%s\n' "$CI_READ" > "${WORKLOG:-${TMPDIR:-/tmp}}/ci-read.log" 2>/dev/null || :
  fi
fi
ci_mark() { # ci_mark <row> <spec> -- PASS only on sha_checks' "ok" line for <spec>
  local line
  if [ -n "$CI_READ_ERR" ]; then mark "$1" FAIL "pre-publish reads CI for HEAD, and $CI_READ_ERR"; return; fi
  line=$(printf '%s\n' "$CI_READ" | grep -F -- " $2 -- " | head -1)
  case "$line" in
    "ok "*)  mark "$1" PASS "read, not re-run: ${line#ok "$2" -- }" ;;
    "bad "*) mark "$1" FAIL "no green receipt: ${line#bad "$2" -- }" ;;
    *)       mark "$1" FAIL "no receipt for '$2' on ${CI_SHA:0:10}: ${CI_READ:0:100}" ;;
  esac
}
cov_mark() { # cov_mark -- PASS only when tag_coverage_gate.sh --resolve exits 0 for HEAD's sha
  local out rc
  if [ -n "$CI_READ_ERR" ]; then mark coverage FAIL "pre-publish reads the coverage receipt for HEAD, and $CI_READ_ERR"; return; fi
  out=$(GIT_DIR=$(git -C "$REPO_ROOT" rev-parse --absolute-git-dir 2>/dev/null) bash "$SKILL_DIR/release/tag_coverage_gate.sh" --resolve "$CI_SHA" 2>&1); rc=$?
  printf '%s\n' "$out" > "${WORKLOG:-${TMPDIR:-/tmp}}/coverage-gate.log" 2>/dev/null || :
  if [ "$rc" -eq 0 ]; then mark coverage PASS "read, not re-run: coverage-nightly receipt for ${CI_SHA:0:10} holds COV_FLOOR"
  else mark coverage FAIL "no coverage receipt at or above COV_FLOOR for ${CI_SHA:0:10} (tag_coverage_gate.sh --resolve rc $rc): $(printf '%s' "$out" | tail -n 1 | cut -c1-160)"; fi
}

# ── After the publish, test and coverage are read when CI really ran both ───
# Both ran again here for hours, on a commit CI had measured already. ci_measured() is 0 only when, for
# exactly HEAD and a tree without changes, a FULL run of ci.yml is green (sha_checks.sh --full: every
# shard ran, a skipped or cancelled job is not green) AND the coverage job measured this same commit at
# or above COV_FLOOR (tag_coverage_gate.sh --exact). One of them missing, red or unreadable: both are
# measured here, as before, and CI_WHY says why.
CI_TEST="" CI_COV="" CI_WHY=""
ci_measured() {
  local sha
  sha=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null) && [ -n "$sha" ] || { CI_WHY="there is no git HEAD"; return 1; }
  if ! git -C "$REPO_ROOT" diff --quiet HEAD -- 2>/dev/null; then CI_WHY="the tree has uncommitted tracked changes"; return 1; fi
  CI_TEST=$(bash "$SKILL_DIR/release/sha_checks.sh" --full "$sha" 2>&1) || { CI_WHY="tests: $(tail -n 1 <<<"$CI_TEST" | cut -c1-160)"; return 1; }
  CI_COV=$(GIT_DIR=$(git -C "$REPO_ROOT" rev-parse --absolute-git-dir) bash "$SKILL_DIR/release/tag_coverage_gate.sh" --exact "$sha" 2>&1) || { CI_WHY="coverage: $(tail -n 1 <<<"$CI_COV" | cut -c1-160)"; return 1; }
}

# ── 4-8. quality gates ──────────────────────────────────────────────────────
mark feature-scope INFO "clippy/test run with: ${FEAT_NOTE}"
if [ "$DOGFOOD_PHASE" = pre-publish ]; then
  ci_mark fmt    "$CI_SPEC_GATE"
else
  gate fmt              cargo fmt --all -- --check
fi
# clippy stays MEASURED in every phase (C314 design round on #4886): `ci / gate` lints default
# features only, allows unused-variables and falls back to lib-only, which is narrower than this row.
# shellcheck disable=SC2086
gate clippy           cargo clippy --all-targets $FEATS -- -D warnings
if command -v cargo-deny >/dev/null 2>&1; then gate security cargo deny check advisories
else mark security FAIL "cargo-deny not installed — the advisory scan did not run, and a scan that did not run is not a clean scan"; fi

# ── security, second source: cargo-deny's GREEN is only as wide as RustSec ──
#
# `cargo deny check advisories` answers "is anything in my tree listed in the
# RustSec database". That is NOT the same question as "is anything in my tree
# known-vulnerable", and the difference is not theoretical:
#
#   pmat 3.32.0, 2026-08-21. `cargo deny check advisories` printed
#   "no crate matched advisory criteria / advisories ok" while
#   thrift 0.17.0 sat in the tree (parquet 57.3.1 <- aprender-db) carrying
#   CVE-2026-43868, medium, CVSS 5.3, patched in 0.23.0. RustSec's db, pulled
#   the same day with 1,208 advisories, had no thrift entry at all. GitHub's
#   Advisory Database did.
#
# So cargo-deny was telling the truth about its database and a falsehood about
# the tree — the same shape as every other gate this protocol exists to catch.
# GitHub's Dependabot is an INDEPENDENT database, which is the whole point of
# consulting it: two sources fail differently.
#
# WARN, not FAIL, and deliberately: this reads a remote service over the
# network, it needs `gh` authenticated, and a transitive advisory with no
# semver-reachable fix must not be able to block a release on its own. But it
# must never be silent — an unreported alert is how "advisories ok" gets
# believed. Absence of `gh` is reported too: a source that did not run is not
# a source that found nothing.
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  # rc is captured, stderr is kept, and a FAILED call routes to the did-not-run
  # branch: `2>/dev/null … || true` made an empty result from a dead call
  # indistinguishable from a clean scan (#2644, DF-1). The rule this encodes:
  # a probe whose empty output means PASS must FAIL on rc!=0 — "empty-and-zero"
  # is the only PASS shape (v1.13 P7).
  DEPA=$(gh api "repos/{owner}/{repo}/dependabot/alerts" --paginate \
           --jq '.[] | select(.state=="open") |
                 "\(.security_advisory.severity)|\(.dependency.package.name)|\(.security_vulnerability.first_patched_version.identifier // "no-fix")"' \
         2>"$WORKLOG/depa.err")
  DEPA_RC=$?
  if [ "$DEPA_RC" -ne 0 ]; then
    mark security-2nd-source WARN "gh api FAILED (exit=$DEPA_RC: $(tail -1 "$WORKLOG/depa.err" 2>/dev/null | strip_ansi | cut -c1-100)) — the second advisory source did NOT run; an empty result from a failed call is not a clean scan"
  elif [ -z "$DEPA" ]; then
    mark security-2nd-source PASS "GitHub Advisory DB (independent of RustSec): 0 open Dependabot alerts"
  else
    DN=$(printf '%s\n' "$DEPA" | grep -c . )
    DCRIT=$(printf '%s\n' "$DEPA" | grep -c '^critical\|^high' || true)
    DLIST=$(printf '%s\n' "$DEPA" | awk -F'|' '{printf "%s %s(fix:%s) ", $1, $2, $3}')
    if [ "${DCRIT:-0}" -gt 0 ]; then
      mark security-2nd-source FAIL "GitHub Advisory DB reports $DN open alert(s), $DCRIT of them high/critical, that cargo-deny's RustSec scan did not: $DLIST"
    else
      mark security-2nd-source WARN "GitHub Advisory DB reports $DN open alert(s) cargo-deny did not see (none high/critical): $DLIST — RustSec and GHSA are different databases; a green cargo-deny does not mean the tree is clean"
    fi
  fi
else
  mark security-2nd-source WARN "gh unavailable or unauthenticated — the second advisory source did not run, so \`advisories ok\` rests on RustSec alone"
fi

# ── build the release binary ONCE, HERE ─────────────────────────────────────
# Everything below verifies the ARTIFACT: renacer traces it, cli-surface reads
# its --help, the interface gates spawn it, dogfood-use runs it. It used to be
# built two-thirds of the way down, AFTER the renacer gate already referenced
# $BINPATH — and under `set -u` that is a fatal unbound-variable abort, not a
# skipped gate. Reproduced: a crate with a renacer.toml (trueno has one, and
# renacer is installed here) aborted at `dogfood.sh: line 181: BINPATH: unbound
# variable`, exit 1 — the SAME exit code this script uses for NO-GO. A crashed
# protocol was indistinguishable from a considered verdict, and it never
# reached the dogfood step, the contracts step, or the receipt.
# shellcheck disable=SC2086
BUILD_JSON=$(cargo build --release $FEATS --message-format=json 2>/dev/null)
# Prefer an executable named after the crate...
BINPATH=$(printf '%s' "$BUILD_JSON" \
  | sed -n 's/.*"executable":"\([^"]*'"$CRATE"'\)".*/\1/p' | tail -1)
# ...but a crate's binary need not share its name (aprender ships `apr`), so
# fall back to whatever executable the build actually produced.
if [ -z "$BINPATH" ]; then
  BINPATH=$(printf '%s' "$BUILD_JSON" \
    | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' | grep -v null | tail -1)
fi
BINPATH="${BINPATH:-}"
# Which pmat runs the pmat gates. The rule and its measured evidence are in
# scripts/verifier_pin.sh; this is the post-build call site — the early phase
# above already delivered the policy answer to the declared gates, and this one
# upgrades the pin to the just-built artifact for the case where the crate IS
# pmat. Its verdict gets a row in EVERY receipt: a pin that reports only on
# failure is the version-conditional vanish this audit just closed (DF-9 class).
verifier_pin_pmat "$CRATE" "$BINPATH"
VERIFIER_PIN_PMAT_RC=$?
if [ "$VERIFIER_PIN_PMAT_RC" -ne 0 ]; then
  mark pmat-pin FAIL "releasing pmat but the built artifact is missing or failed behavior verification (--version) — refusing the PATH fallback: a stale fleet pmat measuring a pmat release is the recorded 3.32.0-vs-3.32.0 incident (see scripts/verifier_pin.sh). Every pmat gate below is unverifiable against the artifact being released"
elif [ "$CRATE" = "pmat" ]; then
  mark pmat-pin PASS "releasing pmat: gates measure the BUILT artifact ($PMAT_BIN), behavior-verified"
else
  mark pmat-pin PASS "fleet pmat is the correct verifier for a non-pmat crate (exported to declared gates)"
fi
readonly PMAT_BIN
if [ -n "$BINPATH" ] && [ -x "$BINPATH" ]; then
  mark release-binary PASS "built: $BINPATH"
else
  mark release-binary FAIL "cargo build --release $FEATS produced no executable — every artifact gate below is unverifiable"
fi

# ── 8b. Sovereign deterministic tooling ─────────────────────────────────────
# These are the fleet's own tools, and they are deterministic: same input, same
# verdict, no model in the loop. They are gated here rather than left to a
# human because every one of them has caught something CI did not.
#
# A MISSING TOOL IS REPORTED, NEVER SILENTLY SKIPPED. A gate that goes quiet
# when its subject is absent is indistinguishable from a gate that passed, which
# is the failure mode this whole protocol exists to prevent.

# ── DETERMINISTIC TOOLS ARE MANDATORY ───────────────────────────────────────
#
# pv, bashrs and probador are the verifiers this protocol is built on. They are
# DETERMINISTIC — the same input yields the same verdict on any machine, unlike
# reading the diff and forming an opinion.
#
# Their ABSENCE is a NO-GO, not a WARN. This used to WARN, which contradicted
# this skill's own rule two sections up: "a WARN in a release protocol is a step
# everybody learns to walk past." A release verified by tools that were not
# installed is an unverified release that says GO.
#
# Concretely, on 2026-08-16 `pv validate` was run across forjar's contracts for
# the first time and SIX of them had never passed it — including the contract
# `forjar prove` maps into its own "N/N proofs passed" line. Nothing had ever
# run the validator, so nothing knew.
#
# pv is PINNED, never PATH-resolved. The rule, and the measurement behind it,
# are in scripts/verifier_pin.sh; `verifier_pin_pv` is the pin. A repo that
# ships no pin leaves PV empty and the contract gates below REPORT that rather
# than falling back to whatever PATH offers.
MISSING_TOOLS=""
# pv was pinned ONCE, in the early phase before any gate ran (the declared gates
# consume it from the environment); this consumes that verdict rather than
# resolving a second time — two resolutions can disagree, and the one the gates
# already used is the only one that matters.
case "$VERIFIER_PIN_PV_RC" in
  0) : ;;                                              # pinned, exported, behavior-verified
  1) MISSING_TOOLS="$MISSING_TOOLS pv" ;;              # pin present, failed to resolve
  *) : ;;                                              # this repo ships no pin
esac
readonly PV
case "$BASHRS_PIN_RC" in
  0) : ;;                                              # pinned, exported, behavior-verified
  *) MISSING_TOOLS="$MISSING_TOOLS bashrs" ;;          # pin failed to resolve (never fall back to PATH)
esac
readonly BASHRS BASHRS_PIN
# probador is unpinned in this repo, so PATH is the only answer there and
# asking it is correct. pmat and bashrs are PINNED, and `command -v` on their
# bare names would ask PATH about tools whose answers the pins have already
# decided — for pmat (releasing pmat itself) and for bashrs (where PATH may
# carry a newer release whose lint findings drift from tools.toml) it reports
# the wrong binary.
command -v probador >/dev/null 2>&1 || MISSING_TOOLS="$MISSING_TOOLS probador"
command -v "$PMAT_BIN" >/dev/null 2>&1 || MISSING_TOOLS="$MISSING_TOOLS pmat"
if [ -n "$MISSING_TOOLS" ]; then
  mark deterministic-tools FAIL "NOT INSTALLED:$MISSING_TOOLS — install them; a release cannot be verified by absent verifiers"
else
  # Every version here comes from the binary the gates will actually run. This
  # line used a bare `pmat --version` inside the quoted note — the ONE row whose
  # job is to say which pmat measured this release named a pmat off PATH, which
  # may be a different build at the same version string (verifier_pin.sh records
  # the 3.32.0-vs-3.32.0 case). It read as inert text to the guard, too: a
  # command substitution inside double quotes is still command position.
  mark deterministic-tools PASS "pv $("${PV:-:}" --version 2>/dev/null | head -1 | awk '{print $2}'), bashrs $("$BASHRS" --version 2>/dev/null | head -1 | awk '{print $2}'), pmat $("$PMAT_BIN" --version 2>/dev/null | head -1 | awk '{print $2}'), probador $(probador --version 2>/dev/null | head -1 | awk '{print $2}')"
fi

# pv — provable-contract validation (YAML contracts, verification ladder).
# Validates EVERY contract, and treats a directory that yields no contracts as a
# failure: a glob matching nothing passes vacuously, which is the shape this
# whole protocol exists to catch.
#
# NEVER swap this per-file loop for `pv lint <FILE>`. Verified three ways, all
# exit 0 with "Result: PASS": on a contract that `pv validate` rejects, on
# binding.yaml, and on a path that DOES NOT EXIST. `pv lint` only reads
# DIRECTORIES; handed a file it lints zero contracts and calls that a pass.
# `pv lint <DIR>` is a real gate and is run separately below.
if [ -n "${PV:-}" ] && [ -x "$PV" ]; then
  # POSITIVE CONTROL: a deliberately malformed contract must be rejected. If it
  # is not, "N contracts valid" is a count of files, not a verdict.
  printf 'id: BOGUS\nnot_a_real_field: 1\n' > "$WORKLOG/bogus-contract.yaml"
  run_to "$WORKLOG/pv-pc.log" "$PV" validate "$WORKLOG/bogus-contract.yaml"
  PV_PC_RC=$RUN_RC
  if [ -d contracts ]; then
    if [ "$PV_PC_RC" -eq 0 ]; then
      mark pv-contracts FAIL "POSITIVE CONTROL FAILED: \`pv validate\` accepted a malformed contract (exit 0) — its verdicts cannot be trusted this run"
    else
    PV_FAILED=""
    PV_N=0
    # `find`, not a top-level glob: 549 of aprender's contracts live in
    # subdirectories and were silently outside the gate that carries the word
    # "contracts" in its name (#2644, DF-6). Sorted for a deterministic
    # receipt; NUL-delimited so no path shape can split.
    while IFS= read -r -d '' c; do
      case "$(basename "$c")" in
        binding.yaml) continue ;;   # a binding REGISTRY, not a contract
      esac
      # Σ (contracts/ontology.yaml, ONT-2b, #3472) declares what contracts may
      # say; it is not a contract and `pv validate` rejects it ("missing field
      # metadata"). Keyed on the file's own `schema:` line, not its name, so a
      # second Σ-shaped file is skipped for the same reason and a contract that
      # merely sits at that path is not. Measured: the 2026-09-18 T-2 preflight
      # on e6dad31a8 went RED here with "1845 checked, FAILED: ontology.yaml".
      if grep -qE '^schema:[[:space:]]*ont-sigma-v[0-9]+[[:space:]]*$' "$c" 2>/dev/null; then continue; fi
      PV_N=$((PV_N + 1))
      "$PV" validate "$c" >/dev/null 2>&1 || PV_FAILED="$PV_FAILED ${c#contracts/}"
    done < <(find contracts -name '*.yaml' -type f -print0 | sort -z)
    if [ "$PV_N" -eq 0 ]; then
      mark pv-contracts FAIL "contracts/ exists but contains no validatable contract — a glob matching nothing is not a pass"
    elif [ -n "$PV_FAILED" ]; then
      mark pv-contracts FAIL "$PV_N checked, FAILED:$PV_FAILED"
    else
      mark pv-contracts PASS "$PV_N contract(s) valid (positive control fired)"
    fi
    fi

    # pv lint over the DIRECTORY — the 8-gate schema sweep (duplicate ids,
    # dangling refs, reverse coverage, composition). Directory form only.
    PV_BINDARG=()
    [ -f contracts/binding.yaml ] && PV_BINDARG=(--binding contracts/binding.yaml --crate-dir .)
    run_to "$WORKLOG/pv-lint.log" "$PV" lint contracts "${PV_BINDARG[@]+"${PV_BINDARG[@]}"}"
    PV_LINT_RC=$RUN_RC
    PV_LINT_SUM=$(grep -m1 '^Summary:' "$WORKLOG/pv-lint.log" | strip_ansi)
    if [ "$PV_LINT_RC" -eq 0 ]; then
      mark pv-lint PASS "${PV_LINT_SUM:-8/8 gates passed}"
    else
      mark pv-lint FAIL "${PV_LINT_SUM:-lint failed} — see $WORKLOG/pv-lint.log"
    fi

    # R3 RESOLVES — every binding names a symbol that exists in this source
    # tree. `pv proof-status --binding` does NOT do this: verified against a
    # binding pointing at `ThisFunctionDoesNotExistAnywhere::nope`, it printed
    # "Bindings 2/2" and exited 0. It counts entries; it does not resolve them.
    # `pv verify-bindings` does resolve, and is CWD-sensitive (run from the
    # crate root or every binding reads as a ghost).
    #
    # REPORT, not FAIL, and here is the number to re-arm against: in pv 0.49.0
    # verify-bindings misses `pub(super) fn` (rmedia: `apply_loudnorm` at
    # crates/rmedia-core/src/audio_cleanup/normalize.rs:27 is reported a ghost
    # and is real) and matches prose-qualified `function:` fields literally
    # ("all_entries (slug field)"). It is also module-blind: a binding with the
    # right function name under a module that does not exist verifies clean.
    # Making it blocking today would make it permanently red on false
    # positives, and a permanently red gate is bypassed for substance.
    # Re-arm when paiml/provable-contracts fixes visibility + module matching.
    # A crate-local R1-R4 linter (rmedia's scripts/lint-contract-bindings.sh)
    # is the enforcing gate meanwhile — run it from the crate's own Makefile.
    if [ -f contracts/binding.yaml ]; then
      run_to "$WORKLOG/pv-vb.log" "$PV" verify-bindings contracts/binding.yaml --crate-name "$CRATE"
      PV_VB_RC=$RUN_RC
      PV_VB_LINE=$(grep -m1 'binding functions verified in source' "$WORKLOG/pv-vb.log" | strip_ansi)
      if [ -z "$PV_VB_LINE" ]; then
        # No verification line at all = the tool did not run (bad path, bad
        # crate name, parse error). That is a FAIL: an unrun verifier is not
        # a clean one, and it is the exact shape this protocol exists to catch.
        mark pv-bindings FAIL "\`pv verify-bindings\` produced no verification line (exit=$PV_VB_RC): $(head -1 "$WORKLOG/pv-vb.log" | strip_ansi | head -c 100)"
      elif [ "$PV_VB_RC" -eq 0 ]; then
        mark pv-bindings PASS "$PV_VB_LINE"
      else
        PV_GHOSTS=$(grep -c '^  - ' "$WORKLOG/pv-vb.log")
        mark pv-bindings REPORT "$PV_VB_LINE; $PV_GHOSTS ghost(s) — NOT gating: pv 0.49.0 misses pub(super) fn and is module-blind (paiml/provable-contracts, re-arm when fixed). Triage each ghost by hand."
      fi
    else
      mark pv-bindings SKIP "no contracts/binding.yaml — nothing to resolve"
    fi
  else
    mark pv-contracts SKIP "no contracts/ directory in this crate"
  fi
else
  # Branch on WHY pv is absent: rc=1 (pin present, FAILED) and rc=2 (no pin
  # shipped) used to share one note claiming "no scripts/pv_bin.sh" — a wrong
  # diagnosis whenever the file exists and the build failed (#2644, DIV-4).
  if [ "${VERIFIER_PIN_PV_RC:-2}" -eq 1 ]; then
    mark pv-contracts REPORT "scripts/pv_bin.sh is PRESENT but the pin FAILED to build/resolve pv (its diagnostics are on stderr above) — contracts NOT validated. A PATH-resolved pv is refused on purpose: 0.49.0 and 0.63.0 disagree on the binding gate."
  else
    mark pv-contracts REPORT "pv is not pinned in this repo (no scripts/pv_bin.sh) — contracts NOT validated. A PATH-resolved pv is refused on purpose: 0.49.0 and 0.63.0 disagree on the binding gate, so a verdict from an unknown pv is not a verdict."
  fi
fi

# bashrs — shell purification (pinned via scripts/bashrs_pin.sh / tools.toml).
#
# Gated on the rules that are TRUSTWORTHY, reported on the rules that are not.
# SC1020/SC1035/SC1140 fire inside string literals (paiml/bashrs#226, still OPEN
# in 6.66.2 — verified: even `echo "done"` trips SC1035), so gating on them
# would make this unpassable, and an unpassable gate trains people to bypass the
# whole protocol. SEC*/DET*/IDEM* do not have that defect and are exactly the
# ones that matter: SEC011 caught a genuine unguarded `rm -rf "$tmp"` in a
# forjar resource. Those FAIL the release.
#
# THREE THINGS THIS GATE PROVES BEFORE IT BELIEVES A CLEAN RESULT — because a
# clean bashrs result has three different causes and only one of them is "the
# shell is clean":
#
#  1. POSITIVE CONTROL. A sentinel script containing a known DET002 is linted
#     first. If bashrs does not flag it, bashrs is not enforcing anything here
#     and a green verdict on the real surface means nothing. Measured cost: 83ms.
#  2. THE SCAN RECEIPT. bashrs prints `Linted N file(s): …` on STDERR, and this
#     gate asserts N equals the number of files it enumerated itself. Without
#     that assertion a `.bashrsignore` silently zeroes the gate — verified:
#     a repo-root `.bashrsignore` containing `*.sh` made
#     `bashrs lint --level error sub/bad.sh` (a file with DET002 in it) print
#     `Skipped: sub/bad.sh` and exit 0, with NO receipt at all. `--no-ignore`
#     restores the finding (exit 2). Both defences are load-bearing.
#     The receipt is only emitted for N>=2, so a clean sentinel is appended to
#     the argv to guarantee it exists — for a one-script crate the receipt would
#     otherwise be absent and unassertable.
#  3. NO PIPELINE, NO xargs. `xargs bashrs lint` remaps any exit in 1..125 to
#     123, so "warnings" and "errors" become indistinguishable — the same class
#     of exit-code laundering as the PIPESTATUS problem. argv is built with a
#     read loop instead.
#
# Exit codes are overloaded and must NOT be read as a 3-value ladder:
#   0 = nothing at/above --level  OR everything was .bashrsignore'd
#   1 = warning-tier findings     OR "No lintable files found"
#   2 = error-tier findings       OR the path does not exist
# Only the receipt disambiguates. `--level` (not `--fail-on`) is what drives the
# exit code: verified, `--fail-on error` on a warning-only file still exits 1.
if [ -n "${BASHRS:-}" ] && [ -x "$BASHRS" ]; then
  BR_VER=$("$BASHRS" --version 2>/dev/null | head -1 | awk '{print $2}')
  BR_DIR="$WORKLOG/bashrs"; mkdir -p "$BR_DIR"
  # bashrs >= 6.67.0's DET002 does sink analysis: it flags a timestamp that
  # reaches a REPRODUCIBLE sink (an artifact name, a hash, a build id, a
  # truncating redirect) and deliberately does NOT flag one that only reaches
  # stdout/stderr or an append-only log — that distinction is the fix for
  # paiml/bashrs#230, adversarially reviewed before release. A sentinel that
  # only echoes a timestamp is therefore CORRECTLY silent on >=6.67.0 and is
  # not a valid positive control; the sentinel must land the timestamp in an
  # artifact's own name, which is what DET002 actually exists to catch.
  printf '#!/bin/sh\nSTAMP=$(date +%%s%%N)\ncp build.log "out/report_$STAMP.log"\n' > "$BR_DIR/dirty-sentinel.sh"
  printf '#!/bin/sh\necho ok\n'                              > "$BR_DIR/clean-sentinel.sh"

  run_split "$BR_DIR/pc.json" "$BR_DIR/pc.err" \
    "$BASHRS" lint --no-ignore --level error --format json \
      "$BR_DIR/dirty-sentinel.sh" "$BR_DIR/clean-sentinel.sh"
  BR_PC_RC=$RUN_RC
  BR_PC_HIT=1; grep -q 'DET002' "$BR_DIR/pc.json" && BR_PC_HIT=0

  if [ "$BR_PC_RC" -ne 2 ] || [ "$BR_PC_HIT" -ne 0 ]; then
    mark bashrs FAIL "POSITIVE CONTROL FAILED: a sentinel with a known DET002 did not fire under bashrs ${BR_VER:-$BASHRS_PIN} (exit=$BR_PC_RC, DET002 found=$([ $BR_PC_HIT -eq 0 ] && echo yes || echo no)). bashrs is not enforcing anything here — do not read a clean result as clean."
  else
    # Enumerate the surface OURSELVES. bashrs cannot certify a non-empty scan.
    git ls-files -z '*.sh' '*.bash' 'Makefile' '*/Makefile' '**/*.sh' > "$BR_DIR/surface.z" 2>/dev/null
    BR_N=0; BR_ARGS=()
    while IFS= read -r -d '' f; do BR_ARGS+=("$f"); BR_N=$((BR_N + 1)); done < "$BR_DIR/surface.z"

    if [ "$BR_N" -eq 0 ]; then
      # Empty is only legitimate if the tree really has no shell. A .gitignore
      # that hides the shell surface from `git ls-files` is the same hole as a
      # .bashrsignore, one layer up.
      BR_HIDDEN=$(git ls-files --others --ignored --exclude-standard -- '*.sh' 2>/dev/null | head -3 | tr '\n' ' ')
      if [ -n "$BR_HIDDEN" ]; then
        mark bashrs FAIL "shell scripts exist but are INVISIBLE to \`git ls-files\` (gitignored): $BR_HIDDEN— the gate's subject is being hidden from it"
      else
        mark bashrs SKIP "0 files from: git ls-files '*.sh' '*.bash' Makefile — positive control fired (bashrs ${BR_VER:-$BASHRS_PIN}); this tree has no shell surface"
      fi
    else
      BR_EXPECT=$((BR_N + 1))   # +1 for the clean sentinel that forces the receipt
      run_split "$BR_DIR/out.json" "$BR_DIR/out.err" \
        "$BASHRS" lint --no-ignore --level error --format json \
          "${BR_ARGS[@]}" "$BR_DIR/clean-sentinel.sh"
      BR_RC=$RUN_RC
      grep -q "Linted $BR_EXPECT file(s)" "$BR_DIR/out.err"; BR_RECEIPT=$?

      # Classify by CODE PREFIX from the JSON, not by grepping rendered text.
      # (`--format json` prepends an ANSI tracing line when exactly ONE file is
      # linted; the sentinel guarantees >=2, and the parser skips it anyway.)
      # jq -s reads the stream of concatenated objects; everything before the first
      # `{` (the ANSI line) is cut off first. jq is the LAST command of the pipe, so
      # `|| PARSE_ERROR` sees jq's status (#4377: this was python3). An absent
      # `diagnostics` holds none; one that is present but not a list is a
      # PARSE_ERROR, as it was under python3.
      # The soft-code filter sits on one quoted line of its own: check_bashrs_gate.sh
      # greps for it verbatim, and check_dogfood_row_order.sh reads an unquoted
      # `(. ` as a shell `.` (source) between the rows.
      BR_OFF=$(grep -bo '{' "$BR_DIR/out.json" 2>/dev/null | head -n 1 | cut -d: -f1)
      BR_SOFT='select(. == "SC1020" or . == "SC1035" or . == "SC1140")'
      BR_CLASS=$( { [ -n "$BR_OFF" ] && tail -c +"$((BR_OFF + 1))" "$BR_DIR/out.json"; } \
        | jq -rs '[.[] | (if has("diagnostics") then .diagnostics else [] end)
          | if type == "array" then .[] else error("bashrs diagnostics is not a list") end
          | select(.severity == "error") | (.code // "")] as $c
          | ($c | map(select(test("^(SEC|DET|IDEM)")))) as $g
          | ($c | map('"$BR_SOFT"') | length) as $soft
          | "\($g | length) \($soft) \(($c | length) - ($g | length) - $soft) \($g | unique | join(" "))"' \
        2>/dev/null || echo "PARSE_ERROR")
      BR_GATING=$(printf '%s' "$BR_CLASS" | awk '{print $1}')
      BR_SOFT=$(printf '%s'   "$BR_CLASS" | awk '{print $2}')
      BR_OTHER=$(printf '%s'  "$BR_CLASS" | awk '{print $3}')
      BR_RULES=$(printf '%s'  "$BR_CLASS" | cut -d' ' -f4-)

      if [ "$BR_CLASS" = "PARSE_ERROR" ]; then
        mark bashrs FAIL "could not parse bashrs ${BR_VER:-$BASHRS_PIN} --format json (exit=$BR_RC) — a gate that cannot read its own tool's output has not run"
      elif [ "$BR_RECEIPT" -ne 0 ]; then
        mark bashrs FAIL "NO SCAN RECEIPT: expected \`Linted $BR_EXPECT file(s)\` on stderr, got '$(head -c 60 "$BR_DIR/out.err" | tr -d '\n')' (exit=$BR_RC) — bashrs ${BR_VER:-$BASHRS_PIN} did not lint the $BR_N file(s) enumerated; check for a .bashrsignore"
      elif [ "${BR_GATING:-1}" -eq 0 ]; then
        mark bashrs PASS "$BR_N file(s) linted with bashrs ${BR_VER:-$BASHRS_PIN} (receipt confirmed), 0 SEC/DET/IDEM errors (${BR_SOFT:-0} SC10xx suppressed — bashrs#226; ${BR_OTHER:-0} other)"
      else
        mark bashrs FAIL "$BR_GATING SEC/DET/IDEM error(s) over $BR_N file(s) with bashrs ${BR_VER:-$BASHRS_PIN}: ${BR_RULES} — real findings, not #226 false positives"
      fi
    fi
  fi
else
  mark bashrs FAIL "pinned bashrs unavailable (${BASHRS_PIN_ERR:-check tools.toml / BASHRS_PIN_ROOT}) — refusing PATH fallback"
fi

# aprender-profile (formerly renacer) — golden tracing. Mandatory for
# transpilers, multi-process workflows and cross-language integrations, where a
# unit test cannot see the seam (#9755).
if command -v aprender-profile >/dev/null 2>&1 && [ -f renacer.toml ]; then
  gate aprender-profile aprender-profile validate --baseline .renacer --ignore-timing -- "$BINPATH" --version
elif [ -f renacer.toml ]; then
  mark aprender-profile WARN "renacer.toml present but aprender-profile not installed"
else
  mark aprender-profile SKIP "no renacer.toml — golden tracing not configured for this crate"
fi

# pmat — the fleet's own quality gate, run against the crate under release.
# `verify` is the CI-faithful one (format, complexity, satd, clippy, tests).
# The probe asks about "$PMAT_BIN", NOT about a bare `pmat`. Those differ in
# exactly the case the pin exists for: releasing pmat itself, where PMAT_BIN is
# the freshly built artifact and PATH may hold an older pmat or none at all. A
# bare `command -v pmat` there either skips every gate below or answers about a
# binary none of them run.
if command -v "$PMAT_BIN" >/dev/null 2>&1; then
  # `pmat verify` runs cargo underneath and hard-errors on a crate with no lib
  # target: "error: no library targets found in package `pforge-cli`". That is a
  # gate that CANNOT PASS for any bin-only crate, and an unpassable gate trains
  # people to bypass the whole protocol (the same trap that had cohete's pre-push
  # running `cargo test --lib` on a bin-only crate, so every push used
  # --no-verify). So detect the absence of a lib target structurally and record
  # it as a SKIP that names the enumeration, rather than a FAIL nobody can fix.
  #
  # Note pmat-comply below still runs and still gates CB-200, so a bin-only crate
  # is NOT unmeasured — it loses one of two pmat gates, not both.
  HAS_LIB_TARGET=$( { _pkg_json || echo null; } \
    | jq -r 'if type != "object" then "unknown"
             elif any(.targets[]?.kind[]?; test("^r?lib$")) then "yes"
             else "no" end' 2>/dev/null || echo unknown)
  if [ "$HAS_LIB_TARGET" = "no" ]; then
    TGTS=$(_pkg_json | jq -r '[.targets[]?.kind[]?] | unique | join(",")' 2>/dev/null)
    mark pmat-verify SKIP "package has no lib target (kinds present: ${TGTS:-?}) — \`pmat verify\` requires one and hard-errors otherwise; pmat-comply/CB-200 below still gates this crate"
  else
    gate pmat-verify "$PMAT_BIN" verify --format json
  fi

  # ── pmat comply: gate on WHAT ACTUALLY RAN, not on the exit code ──────────
  # `pmat comply check` runs 155 checks and its exit code CANNOT SEE A SKIP.
  # Measured on a clean tiny crate: {"pass":26,"warn":13,"fail":0,"skip":116},
  # "is_compliant": true, exit 0 — and THREE of those 116 skipped checks carry
  # "severity": "Error". `--strict` does not help; it only adds a warnings
  # tri-state (exit 2), skips appear nowhere in it. So a release that runs bare
  # `comply check` prints green while the checks that matter never executed.
  #
  # The sharpest case is CB-200 (TDG Grade Gate). In a fresh `git clone` with no
  # .pmat/ it reports Skip: "Not measured: no .pmat/context.db. `comply check`
  # will not build one … Run `pmat query \"x\"` to create the index."  Measured
  # on rmedia: fresh clone {"fail":3,"skip":95} with CB-200=Skip; after ONE
  # `pmat query`, {"fail":4,"skip":93} with CB-200=Fail — "24 function(s) below
  # minimum grade A". The green was the index's absence, not the tree's quality.
  #
  # So: BUILD THE INDEX FIRST, then gate on CB-200 specifically (Skip and Fail
  # are both NO-GO — unmeasured is not a pass), and REPORT the rest. The rest
  # stays non-gating because 17 further checks want state a release checkout
  # structurally cannot have — a gitignored .pmat-work/ ticket dir, a SIBLING
  # ../provable-contracts/proof-status.json, a ledger — which is genuinely a
  # property of the workstation (paiml/paiml-mcp-agent-toolkit#1008). CB-200 is
  # NOT in that category: it is fixable with one command, so it is gated.
  run_to "$WORKLOG/pmat-index.log" timeout 900 "$PMAT_BIN" query "x" --limit 1
  PMAT_IDX_RC=$RUN_RC
  # run_SPLIT, not run_to: comply writes JSON to stdout and per-group progress
  # to stderr, so merging the two streams corrupts the JSON and the gate would
  # report "could not parse" for a run that worked perfectly.
  run_split "$WORKLOG/comply.json" "$WORKLOG/comply.err" timeout 900 "$PMAT_BIN" comply check --format json
  PMAT_COMPLY_RC=$RUN_RC
  # Checks are keyed by name, last one wins, as before. A missing summary.fail,
  # summary.skip, check name or CB-200 status is an error, so PARSE_ERROR
  # (#4377: this was python3).
  PMAT_SUM=$(jq -r '
    def need($k): if has($k) then .[$k] else error("missing \($k)") end;
    (.summary | need("fail")) as $fail | (.summary | need("skip")) as $skip
    | (reduce .checks[] as $c ({}; .[($c | need("name"))] = $c) | to_entries | map(.value)) as $checks
    | ([$checks | .[] | select(.name | startswith("CB-200"))] | first) as $cb
    | ([$checks | .[] | select(.status == "Skip" and .severity == "Error")] | length) as $dark
    | "\($fail) \($skip) \(if $cb == null then "ABSENT" else ($cb | need("status")) end) \($dark)"' \
    "$WORKLOG/comply.json" 2>/dev/null || echo "PARSE_ERROR")
  if [ "$PMAT_SUM" = "PARSE_ERROR" ]; then
    mark pmat-comply FAIL "could not parse \`pmat comply check --format json\` (exit=$PMAT_COMPLY_RC, index build exit=$PMAT_IDX_RC) — the fleet gate did not run"
  else
    CM_FAIL=$(printf '%s' "$PMAT_SUM" | awk '{print $1}')
    CM_SKIP=$(printf '%s' "$PMAT_SUM" | awk '{print $2}')
    CM_CB200=$(printf '%s' "$PMAT_SUM" | awk '{print $3}')
    CM_DARK=$(printf '%s' "$PMAT_SUM" | awk '{print $4}')
    case "$CM_CB200" in
      Pass)
        mark pmat-comply PASS "CB-200 measured and passing; ${CM_FAIL} other fail(s), ${CM_SKIP} skip(s) of which ${CM_DARK} are Error-severity (workstation state, #1008)" ;;
      # CB-200 is a RATCHET on a recorded baseline: `Warn` means the count is AT or under the
      # STORED number. Nothing else pins that number, so `Warn` is not a GO by itself: it is
      # re-judged head-vs-release in the `Warn|Fail)` arm below, like `Fail`.
      #
      # `Warn` rather than `Pass` is deliberate on pmat's side:
      # `retain_blocking_checks` switches on CheckStatus alone and drops `Pass`
      # unconditionally, so under `--failures-only` — which is what
      # quality-gate.yml runs — a `Pass` would have hidden the debt from the only
      # place anyone reads it. `Warn` lands in `summary.warn`, which is tallied
      # before the list is narrowed.
      #
      # `Skip` (nothing was measured) remains NO-GO below, unchanged. `Fail`
      # and `Warn` (at or under the STORED baseline: a number nothing else pins) are re-judged head-vs-last-release in the
      # `Warn|Fail)` arm below — cop ruling 2026-09-29 21:33Z — and is NO-GO unless
      # head <= that release; unmeasurable stays NO-GO.
      Skip)
        mark pmat-comply FAIL "CB-200 (TDG Grade Gate) is UNMEASURED, not passing — run \`pmat query \"x\"\` in this repo to build .pmat/context.db, then re-run. ${CM_DARK} Error-severity checks went dark; comply's own exit code (${PMAT_COMPLY_RC}) cannot see a skip." ;;
      ABSENT)
        mark pmat-comply FAIL "CB-200 absent from comply's check list — this pmat build does not run the TDG grade gate" ;;
      Warn|Fail)
        # The stored `[tdg] baseline` is not evidence: a moved scanner or a stale number turns FINAL
        # red with no code change. Judge head vs BASE, one pmat, one run, baseline neutralised in
        # both trees (scripts/cb200_head_vs_base.sh). BASE = $DOGFOOD_CB200_BASE, else the
        # newest FINAL release tag (vX.Y.Z, no -rc/-dev; not the merge-base, which compares a tree to itself). Unmeasurable (rc 3) stays FAIL, never a pass.
        CB200_BASE=${DOGFOOD_CB200_BASE:-$(bash "$SKILL_DIR/cb200_head_vs_base.sh" --default-base)}
        if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
          # The helper measures committed HEAD; refuse before it spends its pmat runs on a tree it cannot see.
          mark pmat-comply FAIL "CB-200 head-vs-base measures committed HEAD but tracked files are modified — NOT MEASURED"
        elif [ -z "$CB200_BASE" ]; then
          mark pmat-comply FAIL "CB-200 = $CM_CB200 against the stored baseline and no BASE ref to compare to (set DOGFOOD_CB200_BASE) — NOT MEASURED"
        else
          bash "$SKILL_DIR/cb200_head_vs_base.sh" --base "$CB200_BASE" --head HEAD > "$WORKLOG/cb200.txt" 2>&1; CB200_RC=$?
          CB200_MSG=$(tail -n 1 "$WORKLOG/cb200.txt")
          if [ "$CB200_RC" -eq 0 ]; then
            mark pmat-comply PASS "CB-200 stored baseline says $CM_CB200; head <= base ($CB200_MSG) — debt did not grow"
          else
            mark pmat-comply FAIL "CB-200 head vs base rc=$CB200_RC: $CB200_MSG"
          fi
        fi ;;
      *)
        mark pmat-comply FAIL "CB-200 (TDG Grade Gate) = $CM_CB200 — see \`pmat comply check\`; ${CM_FAIL} total fail(s), ${CM_DARK} Error-severity checks dark (#1008, not gated)" ;;
    esac
  fi
  # reachability: code the build never compiles. New in pmat 3.32.0.
  #
  # These two lines were BARE `pmat` in BOTH copies of the runner — the
  # user-scope copy that invented PMAT_BIN never applied it here, because the
  # subcommand landed after the hardening did. Found by
  # scripts/check_verifier_pinning.sh on its first run, which is the argument
  # for the gate: the rule's own author missed a site, and only a mechanical
  # sweep of the whole file noticed. `--help` on a stale pmat also decides
  # whether the gate runs AT ALL, so an unpinned probe silently skips it.
  if "$PMAT_BIN" analyze reachability --help >/dev/null 2>&1; then
    RO=$(timeout 900 "$PMAT_BIN" analyze reachability -p . -f json 2>/dev/null | jq -r 'if has("orphan_count") and has("orphan_tests") then "\(.orphan_count) \(.orphan_tests)" else error("no orphan counts") end' 2>/dev/null || echo "? ?")
    mark reachability WARN "unreachable files/tests: $RO (a file the build never compiles cannot be tested)"
  else
    # The if-with-no-else made this row VANISH on any pmat without the
    # subcommand — violating this script's own receipt-completeness rule
    # (#2644, DF-9): a gate that vanishes reads as a gate that passed.
    mark reachability SKIP "this pmat has no \`analyze reachability\` (pre-3.32.0) — the orphan sweep did NOT run"
  fi
else
  mark pmat-verify WARN "pmat not installed — the fleet quality gate did NOT run"
fi

# ── 9. provable contracts (the sovereign differentiator) ────────────────────
#
# `make contracts` runs what this script cannot generically replicate — the Lean
# (L4) proofs and the falsification suites. It is NOT the authority on the pv
# layer: pv-contracts / pv-lint / pv-bindings above run pv directly, so their
# exit codes are ours.
#
# EXIT-CODE INTEGRITY, checked statically on the recipe. A POSIX `for` loop exits
# with its LAST iteration's status, so
#     @for c in contracts/*.yaml; do pv validate "$c"; done
# reports whatever the alphabetically-last contract did. That is rmedia's actual
# recipe; running its body against rmedia's real contracts exits 0 with 17 of 47
# contracts FAILING validation, because the last name in the glob
# (visual-quality-v1.yaml) passes — the single largest false GREEN found in this
# fleet. The same recipe's second line, `pv lint contracts/binding.yaml
# 2>/dev/null || true`, is dead twice over: `pv lint` on a FILE passes over zero
# contracts, and `|| true` would swallow it anyway.
# Correct shape (copia's): `do pv validate "$$c" || exit 1; done`.
# The Makefile is discovered like the CHANGELOG is: a workspace member keeps
# its Makefile at the repo root, and looking only in the crate dir silently
# degraded the sovereign differentiator to a non-gating WARN for every member
# (#2644, DF-5 — changelog and coverage were fixed this way; this gate was not).
# First Makefile that DECLARES the target, not the first that exists: a member
# Makefile without `contracts:` must not shadow the root one that has it
# (residual found verifying DF-5).
MKPATH=""
for mk_cand in Makefile "$REPO_ROOT/Makefile"; do
  if [ -f "$mk_cand" ] && grep -qE '^contracts:' "$mk_cand" 2>/dev/null; then
    MKPATH="$mk_cand"; break
  fi
done
if [ -n "$MKPATH" ]; then
  MK_RECIPE=$(awk '/^contracts:/{f=1;next} /^[^\t]/{f=0} f' "$MKPATH")
  MK_SMELL=""
  grep -qE 'for .*; *do' <<< "$MK_RECIPE" \
    && ! grep -qE '\|\| *exit' <<< "$MK_RECIPE" \
    && MK_SMELL="a for-loop with no \`|| exit\` (exits with its LAST iteration)"
  grep -qE '\|\| *true' <<< "$MK_RECIPE" \
    && MK_SMELL="$MK_SMELL${MK_SMELL:+; }\`|| true\` swallows a real failure"
  if [ -n "$MK_SMELL" ]; then
    mark contracts-exit-integrity FAIL "the \`contracts:\` recipe launders its exit code: $MK_SMELL. Its GREEN cannot be believed — fix the recipe before trusting it."
  else
    mark contracts-exit-integrity PASS "\`contracts:\` recipe propagates failure (no bare for-loop, no \`|| true\`)"
  fi
  gate contracts make -C "$(dirname "$MKPATH")" contracts
else
  mark contracts WARN "no contracts make target"
fi

# ── 10. publish dry-run (already run above; verdict is its exit code) ───────
mark_publish_dry_run "$DRC" "$DRY"

# ── 10b. the four apr binaries the tag owes (row 67-A1, PMAT-1098, #3082) ───
# v0.66.0 shipped eight `pv` tarballs and ZERO `apr` binaries, and no gate said
# so. The asset set is a POST-PUBLISH question by construction: binary-release.yml
# fires on `release: published`, so the assets do not exist until the tag does.
#
# It is a SKIP, not an OPEN obligation, before that. OPEN is admitted only for
# POST_PUBLISH_OBLIGATIONS above, mirrored by scripts/check_publish_preflight.sh's
# PREPUBLISH_OPEN_OBLIGATIONS ("publish-dry-run declared:check_multiplatform_dogfood");
# a pre-publish receipt with any other OPEN row, or any DEFER, is REFUSED (#3957 F1b). Adding
# `release-assets` to that list is the honest shape and is owed by a follow-up
# (that file is outside PMAT-1098's scope) — until then this row names the phase
# that owes the measurement instead of borrowing a word that would turn the
# preflight red.
if [ "$DOGFOOD_PHASE" = post-publish ]; then
  if [ -f scripts/check_release_assets.sh ]; then
    run_to "$WORKLOG/release-assets.log" bash scripts/check_release_assets.sh "v$VERSION"
    RA_RC=$RUN_RC
    RA_MISS=$(grep -c '^MISSING ' "$WORKLOG/release-assets.log" 2>/dev/null || true)
    if [ "$RA_RC" -eq 0 ]; then
      mark release-assets PASS "v$VERSION carries all 18 assets (4 apr {cuda,cpu}x{x86_64,aarch64} + darwin cpu, each + sha256, + 8 pv)"
    elif [ "$RA_RC" -eq 2 ]; then
      # ENV is a FAIL here on purpose: "the release could not be read" is not
      # evidence that the release is complete.
      mark release-assets FAIL "ENV — the release v$VERSION could not be read (no gh, no token, no network); that is not a pass"
    else
      mark release-assets FAIL "v$VERSION is missing ${RA_MISS:-?} asset(s): $(grep -m1 '^MISSING ' "$WORKLOG/release-assets.log" | sed 's/^MISSING //')"
    fi
  else
    mark release-assets FAIL "scripts/check_release_assets.sh is absent — the four apr binaries are asserted by nothing"
  fi
else
  mark release-assets SKIP "assets exist only after the tag; measured by the post-publish dogfood (DOGFOOD_PHASE=post-publish), not by this phase"
fi

# ── 11. DOGFOOD: use the crate's own release binary on real data ────────────
# The repo supplies scripts/dogfood-use.sh (given $BIN = built release binary +
# $WORK = a scratch dir). It must exit non-zero if the tool misbehaves on real data.
# Native gate first. It lives with the code, is versioned with it, is itself
# unit-tested, and can enumerate its own surface exhaustively — a shell script
# beside the repo cannot do any of that, and the one forjar had covered only
# `file` resources while two new resource types shipped broken.
# (The release binary was built near the top; $BINPATH is set there.)

# ── RELEASE INTERFACE VERIFICATION (CLI / HTTP / MCP) ───────────────────────
#
# WHY THIS IS NOT probador. probador 1.0.3 is "Playwright-Compatible Testing for
# WASM + TUI Applications". Its subcommands are: test, record, report, coverage,
# init, config, serve, build, watch, playbook, comply, av-sync, audio, video,
# animation, stress, llm. NONE of them drives another process's CLI, an
# arbitrary HTTP endpoint, or a JSON-RPC/MCP stdio server:
#   · `serve` is a DEV SERVER for the WASM app under test (axum + extract::ws,
#     hot reload, COOP/COEP headers) — it hosts a page, it is not an HTTP client.
#   · `llm` IS a real HTTP client, and `llm bench --start <cmd>` even has the
#     right shape, but the protocol is hardwired: crates/probar/src/llm/client.rs
#     builds `{base_url}/v1/chat/completions` and POSTs a typed ChatRequest.
#     There is no way to say "POST /v1/<verb> with this body and diff the bytes".
#   · MCP is INERT: `jsonrpc` appears in exactly two files, both
#     generated_contracts.rs, and the generated `contract_jsonrpc_framing!`
#     macros have ZERO call sites in probar or probar-cli. It has the
#     vocabulary, not the capability.
#   · `probador comply` is vacuous off-WASM: on a plain 4-line Rust CLI crate
#     with no WASM, no HTML and no browser it scored 8/10, passing "Custom
#     elements tested", "Threading modes tested", "WASM size limit". Gating on
#     that would be exactly the defect this protocol exists to catch.
# So probador's honest contribution to a Rust CLI release today is its own
# suite where a crate configures it, and NOTHING for CLI/HTTP/MCP parity. That
# gap is named in SKILL.md as work, not papered over with an invocation that
# would pass without verifying anything.
#
# WHAT ENFORCES IT INSTEAD — cargo, which is already here, in three gates:
#
# (a) cli-surface: enumerate the subcommands the binary ADVERTISES in its own
#     --help and require each to answer `--help` with exit 0. Catches a release
#     shipping a subcommand that panics, was renamed, or is listed but
#     unimplemented. Read from the artifact, so it cannot drift.
#
# (b) transport-decl + interface-parity: every non-CLI transport must be
#     DECLARED in Cargo.toml, and every declared transport must have an e2e test
#     target that SPAWNS THE SHIPPED BINARY and passes. This exists because
#     agreement cannot falsify reachability: rmedia's four-way parity suite was
#     GREEN for the whole period `mcp::serve_stdio` and `http::serve` had no
#     caller from main.rs (GH-247). The transports agreed with each other
#     perfectly and were unreachable from the process entry point.
#
#     The `--test <target>` naming is the load-bearing detail. Verified:
#       cargo test --test e2e_http_t              (feature not enabled)
#         → error: target `e2e_http_t` … requires the features: `http`, EXIT=101
#       cargo test                                (bare)
#         → EXIT=0, and the target is not mentioned ONCE in the output.
#     Naming the target converts "absent" into exit 101. A bare `cargo test`
#     silently EXCLUDES every required-features target, which is a gate-shaped
#     silence.
#
# (c) undeclared-transport absence: if the binary advertises an `mcp`/`serve`
#     subcommand that no declaration covers, that is a FAIL. An undeclared
#     transport is an unverified one, and this turns "we have no HTTP surface"
#     from an assumption into an enforced fact.
if [ -x "$BINPATH" ]; then
  CLI_HELP=$("$BINPATH" --help 2>&1); CLI_HELP_RC=$?
  SUBS=$(printf '%s\n' "$CLI_HELP" \
    | awk '/[Cc]ommands:/{f=1;next} /^[A-Za-z].*:[[:space:]]*$/{f=0} f' \
    | grep -oE '^ {2}[a-z][a-z0-9_-]+' | tr -d ' ' | sort -u)
  # Exactly two leading spaces: clap lists a subcommand at column 2 and wraps a
  # long description onto continuation lines at the description column. The
  # previous pattern (any indent) read those continuation lines as commands --
  # "existing", "model", "the", "yet" -- and failed the row on prose. Measured
  # on the 0.65.0 binary: 123 "commands" -> 111 real ones; all 110 (help aside)
  # answer --help, so the row was red on the parser, not on the surface.
  if [ "$CLI_HELP_RC" -ne 0 ]; then
    # `|| true` used to discard this exit; a binary that CRASHES on --help
    # then read as "advertises no subcommands" — a SKIP cascading into
    # transport-absence PASSing over an empty surface (#2644, DF-4).
    mark cli-surface FAIL "the release binary cannot answer --help (exit=$CLI_HELP_RC) — the advertised surface is unknowable: $(tail -1 <<< "$CLI_HELP" | strip_ansi | cut -c1-100)"
  elif [ -z "$SUBS" ]; then
    mark cli-surface SKIP "binary advertises no subcommands in --help (--help exit 0; Commands section empty or absent)"
  else
    CLI_BAD=""
    CLI_N=0
    for sub in $SUBS; do
      case "$sub" in help) continue ;; esac
      CLI_N=$((CLI_N + 1))
      "$BINPATH" "$sub" --help >/dev/null 2>&1 || CLI_BAD="$CLI_BAD $sub"
    done
    if [ -n "$CLI_BAD" ]; then
      mark cli-surface FAIL "advertised but unusable:$CLI_BAD (of $CLI_N checked)"
    else
      mark cli-surface PASS "$CLI_N advertised subcommand(s) answer --help"
    fi
  fi
else
  mark cli-surface FAIL "no release binary at $BINPATH — nothing to verify"
  SUBS=""
fi

# ── transport declaration + interface parity ────────────────────────────────
# Declaration lives in Cargo.toml so it is versioned with the code it describes:
#
#   [package.metadata.transports]
#   cli  = { e2e = "e2e_cli_t" }
#   mcp  = { e2e = "e2e_mcp_stdio_t", features = ["mcp"] }
#   http = { e2e = "e2e_http_serve_t", features = ["http", "lua"] }
#
# Each named target must (1) exist, (2) reference CARGO_BIN_EXE_ — i.e. spawn
# the SHIPPED BINARY rather than call the library, which is the reachability
# property a library-level parity suite structurally cannot see — and (3) run
# at least one test that passes. "0 tests, ok" is a vacuous pass and FAILs here.
run_to "$WORKLOG/meta.json" cargo metadata --no-deps --format-version 1
META_RC=$RUN_RC
# The parser is scripts/lib/dogfood_transports.jq (#4377: this was python3).
TP_PLAN=$(jq -r --arg crate "$CRATE" -f "$SKILL_DIR/lib/dogfood_transports.jq" \
  "$WORKLOG/meta.json" 2>/dev/null || echo "META_ERROR")
TP_BLOCKED=""
if [ "$TP_PLAN" = "META_ERROR" ] || [ "$META_RC" -ne 0 ]; then
  mark transport-decl FAIL "\`cargo metadata\` failed (exit=$META_RC) — the transport declaration could not be read"
  TP_BLOCKED="cargo metadata failed"
elif [ "${TP_PLAN%% *}" = "NOPKG" ]; then
  mark transport-decl FAIL "no package named '$CRATE' in cargo metadata (found: ${TP_PLAN#NOPKG }) — run dogfood from the crate dir, not the virtual workspace root"
  TP_BLOCKED="package not found in cargo metadata"
elif [ "$TP_PLAN" = "NODECL" ]; then
  mark transport-decl FAIL "no [package.metadata.transports] in Cargo.toml. Declare every interface this release ships, e.g.  [package.metadata.transports]  cli = { e2e = \"e2e_cli_t\" }  mcp = { e2e = \"e2e_mcp_stdio_t\", features = [\"mcp\"] }. An undeclared transport is an unverified one."
  TP_BLOCKED="no [package.metadata.transports] declaration"
fi
if [ -n "$TP_BLOCKED" ]; then
  # Both downstream gates still appear in the receipt, each naming what blocked
  # it. A gate that vanishes from the receipt reads as one that passed.
  mark transport-absence  SKIP "not evaluated: $TP_BLOCKED (transport-decl is RED above)"
  mark interface-parity   SKIP "not evaluated: $TP_BLOCKED (transport-decl is RED above)"
else
  TP_NAMES=$(printf '%s\n' "$TP_PLAN" | awk '$1=="DECL"{print $2}' | tr '\n' ' ')
  TP_BAD=$(printf '%s\n' "$TP_PLAN" | awk '$1=="BADSHAPE"{print $2}' | tr '\n' ' ')
  if [ -n "$TP_BAD" ]; then
    mark transport-decl FAIL "transport(s) declared as a bare bool: $TP_BAD — each needs { e2e = \"<test target>\", features = [...] }; a declaration with no e2e target verifies nothing"
  else
    mark transport-decl PASS "declared: $TP_NAMES"
  fi

  # (c) absence of UNDECLARED transports, probed on the real binary.
  if [ "${CLI_HELP_RC:-0}" -ne 0 ]; then
    mark transport-absence SKIP "not evaluated: the binary could not answer --help (cli-surface is RED above), so the advertised surface is unknown — asserting absence over an unreadable surface is a vacuous pass (#2644, DF-4)"
    TP_INTRUDERS=""
  else
  TP_INTRUDERS=""
  for probe in mcp serve http api rpc; do
    grep -qx "$probe" <<< "$SUBS" || continue
    # `serve` names no protocol. A subcommand called `serve` may be an HTTP
    # listener OR an MCP stdio server — pforge's is the latter — so demanding an
    # `http` declaration for it forces a crate to declare a transport it does
    # not ship. A false declaration is worse than a missing one: it makes the
    # gate assert an interface nobody can exercise.
    #
    # So `serve` is satisfied by EITHER mcp or http, while the protocol-specific
    # names still demand their own.
    case "$probe" in
      mcp|rpc)   want=mcp ;;
      http|api)  want=http ;;
      serve)     want="mcp http" ;;
    esac
    satisfied=""
    for w in $want; do
      grep -qw "$w" <<< "$TP_NAMES" && satisfied=yes
    done
    [ -n "$satisfied" ] || TP_INTRUDERS="$TP_INTRUDERS $probe(→${want// //})"
  done
  if [ -n "$TP_INTRUDERS" ]; then
    mark transport-absence FAIL "binary advertises undeclared transport surface:$TP_INTRUDERS — declare it in [package.metadata.transports] with an e2e target, or remove it. An undeclared transport is an unverified one."
  else
    mark transport-absence PASS "no undeclared mcp/http surface advertised by the binary"
  fi
  fi

  # (b) run each declared transport's e2e target, naming it with --test.
  IP_BAD=""; IP_OK=0; IP_TESTS=0
  while read -r kind tname ttarget tfeats tsrc; do
    [ "$kind" = "DECL" ] || continue
    if [ "$ttarget" = "-" ]; then
      IP_BAD="$IP_BAD $tname(no e2e target declared)"; continue
    fi
    if [ "$tsrc" = "-" ]; then
      IP_BAD="$IP_BAD $tname(target '$ttarget' does not exist)"; continue
    fi
    # Reachability: the target must spawn the shipped binary, not the library.
    if ! grep -q 'CARGO_BIN_EXE_' "$tsrc" 2>/dev/null; then
      IP_BAD="$IP_BAD $tname(e2e '$ttarget' never references CARGO_BIN_EXE_ — it exercises the library, not the release artifact)"
      continue
    fi
    IP_FEATARG=()
    [ "$tfeats" != "-" ] && IP_FEATARG=(--features "$(printf '%s' "$tfeats" | tr ',' ' ')")
    run_to "$WORKLOG/iface-$tname.log" \
      cargo test -p "$CRATE" "${IP_FEATARG[@]+"${IP_FEATARG[@]}"}" --test "$ttarget"
    IP_RC=$RUN_RC
    IP_PASSED=$(grep -oE 'test result: ok\. [0-9]+ passed' "$WORKLOG/iface-$tname.log" \
                | grep -oE '[0-9]+' | awk '{s+=$1} END{print s+0}')
    if [ "$IP_RC" -ne 0 ]; then
      IP_BAD="$IP_BAD $tname(exit=$IP_RC)"
    elif [ "${IP_PASSED:-0}" -eq 0 ]; then
      IP_BAD="$IP_BAD $tname(target ran 0 tests — a vacuous pass)"
    else
      IP_OK=$((IP_OK + 1)); IP_TESTS=$((IP_TESTS + IP_PASSED))
    fi
  done <<< "$TP_PLAN"
  if [ -n "$IP_BAD" ]; then
    mark interface-parity FAIL "declared transport(s) not verified:$IP_BAD — each must have an e2e target that spawns the release binary and passes (see rmedia e2e_mcp_stdio_t / e2e_http_serve_t)"
  else
    mark interface-parity PASS "$IP_OK transport(s), $IP_TESTS e2e test(s) against the spawned release binary"
  fi
fi

# ── transport invariance: every transport LIVE AT ONCE, verbs DERIVED ───────
# interface-parity proves each transport is reachable and green in its own e2e.
# Necessary, not sufficient: three transports can each pass their own test file
# and still disagree about what a verb RETURNS, because nothing compares them.
# This gate invokes the SAME verb through every declared transport while all of
# them are standing, and requires byte-identical results.
#
# Two properties, both deliberate:
#
#   DERIVED, not hand-written. The verb list comes from the BINARY, never from a
#   probe list in this script. A hand-written probe tests the verbs someone
#   remembered; a derived one tests the surface that shipped, and grows when the
#   surface grows. It FAILS when the binary lists nothing, because a parity
#   check over an empty surface is vacuously true.
#
#   SIMULTANEOUS, not sequential. One transport at a time cannot distinguish
#   "they agree" from "they share a process-global only one may hold at a time".
#   All of them up together is what a real client fleet produces, and what
#   surfaces a shared listener, lock, or runtime.
#
# Declare it in Cargo.toml beside [package.metadata.transports]; see SKILL.md.
#
# NOT a pipeline: `checker ... | head` reports head's status, and this gate's
# whole value is its own exit code. run_to keeps the command's status in
# $RUN_RC — see run_to's comment and the two false GREENs that earned it.
# The declaration of the package named $CRATE, compact; "" when absent, empty,
# or unreadable (#4377: this was python3).
UI_DECL=$(jq -c --arg crate "$CRATE" '
  (first(.packages[] | select(.name == $crate)) // {}) | (.metadata // {}).unified_surface
  | (select(IN(null, false, 0, "", [], {}) | not) // "")' \
  "$WORKLOG/meta.json" 2>/dev/null) || UI_DECL=""
[ "$UI_DECL" = '""' ] && UI_DECL=""
if [ ! -x "$BINPATH" ]; then
  mark transport-invariance FAIL "no release binary at $BINPATH — nothing to invoke"
elif [ -z "$UI_DECL" ]; then
  mark transport-invariance SKIP "no [package.metadata.unified_surface] — declare list/cli/http/probe to enable the simultaneous cross-transport check"
elif [ ! -f "$SKILL_DIR/invariance.sh" ]; then
  mark transport-invariance FAIL "invariance.sh missing from $SKILL_DIR — a gate that cannot run is not a SKIP"
else
  run_to "$WORKLOG/invariance.log" bash "$SKILL_DIR/invariance.sh" "$BINPATH" "$UI_DECL"
  INV_RC=$RUN_RC
  INV_MSG=$(head -1 "$WORKLOG/invariance.log" 2>/dev/null || echo "")
  case "$INV_RC:$INV_MSG" in
    0:INVARIANCE_SKIP*) mark transport-invariance SKIP "${INV_MSG#INVARIANCE_SKIP }" ;;
    0:INVARIANCE_PASS*) mark transport-invariance PASS "${INV_MSG#INVARIANCE_PASS }" ;;
    0:*)                mark transport-invariance FAIL "checker exited 0 with no verdict line — an unverdicted run is a failure, never a pass: $INV_MSG" ;;
    1:*)                mark transport-invariance FAIL "$(sed -n '1,3p' "$WORKLOG/invariance.log" | tr '\n' ' ')" ;;
    *)                  mark transport-invariance FAIL "checker error (exit $INV_RC): $INV_MSG" ;;
  esac
fi

# (e) surface-derivation — is the interface DERIVED from one source, or three
# hand-maintained lists that happen to agree today?
#
# interface-parity above proves each transport RUNS. It cannot prove they are
# projections of a single registry rather than parallel hand-written surfaces,
# and agreement is not single-sourcing: three lists edited by the same person in
# the same hour agree perfectly and drift next week. rmedia's four-way parity
# suite was GREEN for the whole period its MCP and HTTP transports had no caller
# (paiml/rmedia#247) — the surfaces agreed and were unreachable.
#
# The check: the crate declares a manifest and the generator that emits it. The
# gate REGENERATES it and requires the tree to be unchanged. A hand-maintained
# list cannot survive that — either the generator does not exist, or
# regenerating rewrites the file. Docs as a projection make drift
# unrepresentable; a manifest maintained BESIDE the code is the drift.
#
#   [package.metadata.transports]
#   manifest = { path = "docs/surface.json", regen = "regenerate_surface" }
#
# Declaring no manifest is a REPORT, not a FAIL: a crate whose CLI is still
# hand-rolled is in a known, common state, and failing it here would make this
# gate unpassable for every crate that has not migrated yet — which is how a
# gate gets bypassed wholesale. It becomes a FAIL once a manifest IS declared
# and does not regenerate cleanly, because that is a broken claim rather than an
# absent one.
if [ -n "${TP_PLAN:-}" ]; then
  SD_PATH=$(printf '%s\n' "$TP_PLAN" | awk '$1=="MANIFEST"{print $2}' | head -1)
  SD_REGEN=$(printf '%s\n' "$TP_PLAN" | awk '$1=="MANIFEST"{print $3}' | head -1)
  if [ -z "$SD_PATH" ] || [ "$SD_PATH" = "-" ]; then
    mark surface-derivation REPORT "no manifest declared in [package.metadata.transports] — the interface may be hand-rolled per transport; nothing here can tell single-sourcing from three lists that agree (declare manifest = { path, regen } to gate it)"
  elif [ ! -f "$SD_PATH" ]; then
    mark surface-derivation FAIL "declared manifest '$SD_PATH' does not exist — a declared surface that is not committed cannot be diffed against a regeneration"
  else
    SD_BEFORE=$(sha256sum "$SD_PATH" | cut -d" " -f1)
    run_to "$WORKLOG/surface-regen.log" \
      cargo test -p "$CRATE" --all-targets "$SD_REGEN" -- --ignored
    SD_RC=$RUN_RC
    SD_AFTER=$(sha256sum "$SD_PATH" | cut -d" " -f1)
    # A generator that matched NO test leaves the file untouched and exits 0,
    # so before==after would read as "regenerates identically" when nothing
    # regenerated at all. Verified on forjar: `cargo test -p forjar <name>`
    # without --all-targets printed `0 passed; 14 filtered out`, exit 0, hashes
    # equal — a vacuous PASS on a manifest that could be arbitrarily stale.
    # interface-parity already guards this shape; this gate must too.
    SD_RAN=$(grep -oE 'test result: ok\. [0-9]+ passed' "$WORKLOG/surface-regen.log" \
             | grep -oE '[0-9]+' | awk '{s+=$1} END{print s+0}')
    if [ "$SD_RC" -ne 0 ]; then
      mark surface-derivation FAIL "manifest generator '$SD_REGEN' failed (exit=$SD_RC) — the surface cannot be regenerated, so it is maintained by hand"
    elif [ "${SD_RAN:-0}" -eq 0 ]; then
      mark surface-derivation FAIL "manifest generator '$SD_REGEN' matched NO test (0 passed) — an unchanged file proves nothing when nothing ran; check the test name and that it is #[ignore]d"
    elif [ "$SD_BEFORE" != "$SD_AFTER" ]; then
      mark surface-derivation FAIL "regenerating '$SD_PATH' CHANGED it — the committed surface was stale, so at least one transport has drifted from the registry"
    else
      mark surface-derivation PASS "'$SD_PATH' regenerates byte-identical via '$SD_REGEN' ($SD_RAN test(s) ran) — the surface is a projection, not a parallel list"
    fi
  fi
fi

# probador — its OWN suite, where the crate configures it. This is all probador
# can gate for a Rust CLI today; see the block above for why it is not the
# CLI/HTTP/MCP gate. Missing CONFIGURATION is a SKIP with its reason; a missing
# TOOL is already a NO-GO in deterministic-tools.
if command -v probador >/dev/null 2>&1; then
  if [ -f probar.toml ] || [ -f probador.toml ] || grep -q 'jugar-probar' Cargo.toml 2>/dev/null; then
    gate probador-suite probador test
  else
    mark probador-suite SKIP "crate does not configure probador (no probar.toml, no jugar-probar dep) — probador tests WASM/TUI apps; it has no CLI/HTTP/MCP interface verb (see interface-parity)"
  fi
fi

NATIVE_DOGFOOD=""
if [ -n "$BINPATH" ] && [ -x "$BINPATH" ] && "$BINPATH" dogfood --help >/dev/null 2>&1; then
  NATIVE_DOGFOOD="yes"
fi

if [ -z "$BINPATH" ] || [ ! -x "$BINPATH" ]; then
  mark dogfood-use FAIL "could not build the release binary"
elif [ -n "$NATIVE_DOGFOOD" ]; then
  gate dogfood-use "$BINPATH" dogfood
elif [ -f scripts/dogfood-use.sh ] || [ -f "$(git rev-parse --show-toplevel 2>/dev/null)/scripts/dogfood-use.sh" ]; then
  # A workspace member legitimately shares repo-level scripts. Looking only in
  # the crate dir reported "no dogfood gate" for a crate that HAS one three
  # directories up, which is a false NO-GO — and a gate that is red for the
  # wrong reason is one people learn to bypass.
  if [ -f scripts/dogfood-use.sh ]; then
    DF_SCRIPT="scripts/dogfood-use.sh"
  else
    DF_SCRIPT="$(git rev-parse --show-toplevel)/scripts/dogfood-use.sh"
  fi
  WORK=$(mktemp -d)
  gate dogfood-use env BIN="$BINPATH" WORK="$WORK" bash "$DF_SCRIPT"
  case "${WORK:-}" in
    /tmp/?*|/var/folders/?*|/mnt/?*|"${TMPDIR:-/tmp}"/?*) if [ -n "$WORK" ] && [ "$WORK" != "/" ]; then rm -rf -- "$WORK" || :; fi ;;
    *) : ;;
  esac
else
  mark dogfood-use FAIL "no dogfood gate — add a native \`<bin> dogfood\` subcommand (preferred) or scripts/dogfood-use.sh. A released tool nobody ran is not dogfooded, and a WARN here is a step everyone learns to walk past."
fi

# ── C14: GPU = CPU per supported-model manifest model (PP-066 L0-1a, #2971) ──
# Never vacuous. The row's own falsifier runs first: the must-RED twin
# (tests/fixtures/parity/defective/one-position-at-0.5.json) has to turn C14 RED
# on every run, or the gate proves nothing. Then the manifest: a MEASURED
# failure FAILs; a host that holds no manifest model REPORTs with the reason —
# the pre-publish proof of claim 2 lives on lambda and gx10 through
# `make fleet-verify ROW=release`, never on a GPU-less dev box.
if [ -f scripts/check_model_parity.sh ]; then
  if bash scripts/check_model_parity.sh --judge tests/fixtures/parity/defective/one-position-at-0.5.json --model qwen2.5-coder-7b-instruct >/dev/null 2>&1; then
    mark model-parity-falsifier FAIL "the must-RED twin (one position at cosine 0.5) PASSED C14 — the gate cannot turn RED and proves nothing"
  else
    mark model-parity-falsifier PASS "the must-RED twin turns C14 RED (tests/fixtures/parity/defective/one-position-at-0.5.json)"
  fi
  # The release-binary gate builds $FEATS (`--features cli` on this workspace), which
  # carries no cuda, and `apr parity` on that binary exits "Feature not enabled: cuda"
  # — a TOOL defect the row read as a MODEL defect (the 0.66.0 cut, PMAT-1096: C14 FAIL
  # on lambda while the same manifest measured 3/3 PASS with a cuda build). On a host
  # with a CUDA device the C14 leg therefore builds its own cuda binary into a separate
  # target dir, so the release-binary artifact above is untouched; a GPU-less host keeps
  # the default binary and REPORTs UNMEASURED as before. The records go to a work dir,
  # never into evidence/parity/<host>/ (an untracked dir would dirty the tree R1 reads).
  C14_BIN="$BINPATH"; C14_NOTE="$FEAT_NOTE"
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    C14_TGT="${CARGO_TARGET_DIR:-target}/dogfood-cuda"
    if cargo build --release --features cuda --bin apr --target-dir "$C14_TGT" > "$WORKLOG/c14-build.log" 2>&1 \
       && [ -x "$C14_TGT/release/apr" ]; then
      C14_BIN="$C14_TGT/release/apr"; C14_NOTE="--features cuda"
    else
      C14_BIN=""
    fi
  fi
  C14_DIR=$(mktemp -d)
  if [ -z "$C14_BIN" ]; then
    mark model-parity FAIL "C14: this host has a CUDA device but the --features cuda build failed ($WORKLOG/c14-build.log) — claim 2 cannot be measured here"
  else
    if C14_OUT=$(bash scripts/check_model_parity.sh --manifest --apr "$C14_BIN" --out "$C14_DIR" 2>&1); then C14_RC=0; else C14_RC=$?; fi
    if [ "$C14_RC" -eq 0 ] && grep -q '^PASS ' <<<"$C14_OUT"; then
      mark model-parity PASS "C14: $(printf '%s\n' "$C14_OUT" | grep -c '^PASS ') manifest model(s) measured over >= 64 positions on $(hostname -s) with $C14_NOTE"
    elif grep -q -E '^FAIL |^override:' <<<"$C14_OUT"; then
      mark model-parity FAIL "C14: $(printf '%s\n' "$C14_OUT" | grep -E '^FAIL |^override:' | head -1 | cut -c1-160)"
    else
      mark model-parity REPORT "C14 UNMEASURED on $(hostname -s): $(printf '%s\n' "$C14_OUT" | tail -1 | cut -c1-120) — proven on lambda and gx10 by make fleet-verify ROW=release, never here"
    fi
  fi
else
  mark model-parity FAIL "scripts/check_model_parity.sh is missing — claim 2 (GPU = CPU per manifest model) is unmeasured"
fi

# ── 12. the LONG rows, LAST (#4672) ─────────────────────────────────────────
# test and coverage ($DOGFOOD_LONG_ROWS) take hours; every row above takes minutes. They
# run here so a red cheap row is known before the long wait, not after it. Moved
# from section 4-8 unchanged but for one note's wording; their verdicts count exactly as before.
# The read of CI and its note come before the first long row, so the reason to measure is known before the wait.
CI_READ=0
if [ "$DOGFOOD_PHASE" = post-publish ]; then
  if ci_measured; then CI_READ=1; else mark ci-read INFO "test and coverage are measured here: $CI_WHY"; fi
fi
if [ "$DOGFOOD_PHASE" = pre-publish ]; then
  ci_mark test     "$CI_SPEC_TEST"
  cov_mark
elif [ "$CI_READ" = 1 ]; then
  mark test PASS "read, not re-run: ${CI_TEST#ok }"
  mark coverage PASS "read, not re-run: ${CI_COV#ok }"
else
# shellcheck disable=SC2086
gate test             cargo test $FEATS
MAKEFILE_PATH=$(find_up Makefile)
if [ -n "$MAKEFILE_PATH" ] && grep -qE '^coverage-check:' "$MAKEFILE_PATH" 2>/dev/null; then
  # #3839 made coverage DEFERRABLE in pre-publish (operator 2026-09-22). SUPERSEDED by #3957
  # F1b (operator 2026-09-23: "no defer", and "fold in 88% coverage" blocks 0.69.1): a miss is
  # RED in every phase. The pre-publish branch below keeps the measured percentage in its note,
  # because a FAIL that does not say what it measured is harder to act on.
  #
  # WHY. 87.82% (824853/939270) against COV_FLOOR 88, red in the nightly for 8
  # consecutive runs back to 2026-09-15 and independent of any one release. The
  # measurement itself is known wrong in both directions: COVERAGE_EXCLUDE_REGEX was
  # last touched 2026-02-08 and APR-MONO moved realizar/entrenar/trueno in April, so
  # `entrenar/` matches nothing at all and `trueno` matches 73 files in aprender-zram
  # instead of 580 in aprender-compute. Repairing that moves a release gate's
  # denominator in the direction that helps whoever moves it, so it is NOT done here.
  #
  cov_out=$(make -C "$(dirname "$MAKEFILE_PATH")" coverage-check 2>&1); cov_rc=$?
  # KEEP THE LOG (#3844). `gate()` rows now write $WORKLOG/<name>.log,
  # but coverage is a `mark` row with its own command substitution, so it was still
  # discarding everything but one grep'd line. This is the row whose deferral is being
  # asked for, which makes it the row whose evidence matters most.
  printf '%s\n' "$cov_out" > "${WORKLOG:-${TMPDIR:-/tmp}}/coverage.log" 2>/dev/null || :
  # ANCHOR the percentage to the line that ONLY EXISTS when LCOV was parsed.
  # A bare `grep -oE '[0-9.]+%' | tail -1` scraped the Makefile's own BANNER --
  # `@echo "Running coverage ($(COV_THRESHOLD)%+ threshold)..."`, COV_THRESHOLD := 95
  # (Makefile:495,610) -- so an aborted run reported `measured 95% against floor 88`:
  # a FABRICATED number, ABOVE the floor, for a gate that never ran. The
  # `NO PERCENTAGE` fallback below was dead code, because the banner guarantees a
  # match on every run. Found on a release rehearsal.
  # Measured: banner-only output -> new extractor yields "" (fallback fires);
  #           `TOTAL: 824853/939270 lines covered (87.82%)` -> yields 87.82%.
  cov_pct=$(printf '%s' "$cov_out" | grep -oE 'lines covered \([0-9]+(\.[0-9]+)?%\)' \
            | grep -oE '[0-9]+(\.[0-9]+)?%' | tail -1)
  cov_why=$(printf '%s' "$cov_out" | grep -iE 'REGRESSION|below the enforced floor|coverage [0-9]' | head -1)
  if [ "$cov_rc" -eq 0 ]; then
    mark coverage PASS "${cov_pct:+$cov_pct, }floor met"
  elif [ "$DOGFOOD_PHASE" = pre-publish ]; then
    # #3957 F1b: coverage is deferred WORK, not an unmeasurable row -- it is RED (operator
    # rulings 2026-09-23: "no defer", and "fold in 88% coverage" blocks 0.69.1).
    mark coverage FAIL "measured ${cov_pct:-NO PERCENTAGE (the run died before parsing LCOV)} against floor ${COV_FLOOR:-88}; owed by #3839 (stale COVERAGE_EXCLUDE_REGEX + the real gap). ${cov_why:0:60}"
  else
    mark coverage FAIL "${cov_why:-coverage-check failed (rc $cov_rc)}"
  fi
else mark coverage FAIL "no coverage-check make target in ${MAKEFILE_PATH:-$PWD/Makefile} — the >=95% floor is UNVERIFIED, which is not the same as met (was a WARN, contradicting the rule of this skill that a missing capability is a NO-GO)"; fi
fi # end: pre-publish reads CI (C316 2c), post-publish reads it when CI ran both, every other phase measures

# ── clean-room reminder (heavy, runs on the CI box; not automated here) ─────
mark clean-room MANUAL "run \`make -C ../infra/machines/clean-room clean-room-$CRATE\` (MANDATORY release gate)"

# ── receipt + verdict ───────────────────────────────────────────────────────
#
# The receipt is the artifact this protocol tells you to attach to the release
# as its evidence, so it has to survive being read back.
#
# It did not. Notes were escaped with `sed 's/"/\\"/g'`, which handles the quote
# and nothing else — no newline, no backslash, no tab, no control character.
# `pmat verify --format json` embeds a multi-line JSON blob in its note, and
# that one note made the whole receipt unparseable:
#
#   json.decoder.JSONDecodeError: Expecting ',' delimiter: line 22 column 147
#
# An unreadable receipt is the same defect this protocol exists to catch: a
# file that exists, looks like evidence, and answers no question. Encoded with
# a real JSON encoder now, and the result is parsed back before the script will
# claim it wrote one.
#
# Since #4377 the receipt is also a dogfood-receipt/v1 (paiml/infra
# contracts/dogfood-receipt-v1.yaml): `schema`, `repo`, `tag`, `commit`, `host`,
# `verdict`, `rows` and `counts` sit beside the fields the release preflight
# already reads (crate, version, timestamp, gates, phase, deferred,
# open_obligations), which keep their meaning. One object, one verdict. It is
# written twice: as receipt-<TS>.json, and as dogfood-receipt-v1.<host>.json,
# the asset name the tag's release carries. Encoded by jq (#4377: python3 did
# this, and no step of the gate path may need Python).
#
# VERDICT is the AND over every row. The v1 verdict is that AND and three more
# conditions, none of which is a row (a row here would run after the long rows):
#   - a run in which no row PASSed is NO-GO (DFR-INV-003): zero passes is vacuous;
#   - a status outside mark()'s vocabulary has no v1 meaning, so it is RED;
#   - a receipt with no owner/name repo is inadmissible, so it is not a GO.
# Each one that holds is named in the receipt's `refusals`, and the script exits
# on the receipt's verdict, so the printed verdict and the receipt cannot disagree.
VERDICT="$([ $FAILED -eq 0 ] && echo GO || echo NO-GO)"
# repo: DOGFOOD_REPO, else owner/name from origin.
# tag: DOGFOOD_TAG, else the tag exactly at HEAD, else the tag this version
# would carry; tag_source records which. host: DOGFOOD_HOST, else <arch>-<os>,
# which names the platform and not the machine, because the asset is public.
DF_REPO=${DOGFOOD_REPO:-$(git remote get-url origin 2>/dev/null \
  | sed -nE 's#^.*[:/]([^/:]+)/([^/]+)$#\1/\2#p' | sed 's/\.git$//')}
if [ -n "${DOGFOOD_TAG:-}" ]; then DF_TAG=$DOGFOOD_TAG DF_TAG_SRC=env
elif DF_TAG=$(git describe --exact-match --tags HEAD 2>/dev/null); then DF_TAG_SRC=exact-at-head
else DF_TAG="v$VERSION" DF_TAG_SRC=version
fi
DF_HOST=${DOGFOOD_HOST:-$(uname -m)-$(uname -s | tr '[:upper:]' '[:lower:]')}
DF_HOST=$(printf '%s' "$DF_HOST" | tr -c 'A-Za-z0-9._-' '_')
RECEIPT_V1="$RECEIPT_DIR/dogfood-receipt-v1.$DF_HOST.json"
# One JSON line per row first (jq does the string escaping), then one object.
DF_ENC_OK=1
: > "$RECEIPT_PARTIAL.rows"
for i in "${!NAMES[@]}"; do
  jq -nc --arg g "${NAMES[$i]}" --arg r "${RESULTS[$i]}" --arg n "${NOTES[$i]}" \
    '{gate: $g, result: $r, note: $n}' >> "$RECEIPT_PARTIAL.rows" || DF_ENC_OK=0
done
if [ "$DF_ENC_OK" != 1 ] || ! jq -s \
  --arg crate "$CRATE" --arg version "$VERSION" --arg ts "$TS" --arg sha "$RECEIPT_SHA" \
  --arg phase "$DOGFOOD_PHASE" --arg verdict "$VERDICT" --arg repo "$DF_REPO" \
  --arg tag "$DF_TAG" --arg tag_source "$DF_TAG_SRC" --arg host "$DF_HOST" '
  # legacy status -> v1 status. Only PASS counts as passed. WARN, REPORT and INFO
  # never gate, so they are SKIP with a reason that says so; MANUAL and OPEN were
  # not run by this script, so they are NotRun.
  def v1: {PASS: "PASS", FAIL: "FAIL", SKIP: "SKIP", WARN: "SKIP", REPORT: "SKIP",
           INFO: "SKIP", MANUAL: "NotRun", OPEN: "NotRun"}[.] // "FAIL";
  def reason($g):
    ($g.note | if . == "" then "\($g.result) with no note" else . end) as $n
    | if ($g.result | IN("WARN", "REPORT", "INFO")) then "non-gating \($g.result): \($n)"
      elif ($g.result | IN("PASS", "FAIL", "SKIP", "MANUAL", "OPEN")) then $n
      else "unknown status \($g.result): \($n)" end;
  . as $gates
  # a row id is the gate name; a repeated name gets #2, #3 (DFR-INV-004: ids unique)
  | [foreach ($gates | .[]) as $g ({};
       .[$g.gate] += 1;
       {id: (if .[$g.gate] == 1 then $g.gate
             else "\($g.gate)#\(.[$g.gate])" end),
        status: ($g.result | v1), reason: reason($g),
        legacy_result: $g.result})] as $rows
  | ([$rows | .[] | select(.status == "PASS")] | length) as $passed
  | ([$rows | .[] | select(.status == "FAIL")] | length) as $red
  | ([$gates | .[] | select(.result | IN("PASS", "FAIL", "SKIP", "WARN", "REPORT", "INFO", "MANUAL", "OPEN") | not)
     | "\(.gate)=\(.result)"]) as $alien
  | [if $passed == 0 then "no row PASSed: a GO over zero measured passes is vacuous (DFR-INV-003)" else empty end,
     if ($alien | length) > 0 then "row status outside the mark() vocabulary: \($alien | join(" "))" else empty end,
     if ($repo | test("^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")) then empty
     else "no owner/name for this repo (origin unset or not a hosted remote; set DOGFOOD_REPO): got \"\($repo)\"" end]
    as $refusals
  | {schema: "dogfood-receipt/v1", repo: $repo, tag: $tag, tag_source: $tag_source,
     commit: $sha, host: $host,
     verdict: (if $verdict == "GO" and $red == 0 and ($refusals | length) == 0 then "GO" else "NO-GO" end),
     refusals: $refusals,
     rows: $rows,
     counts: {rows: ($rows | length), passed: $passed, failed: $red,
              unmeasured: ([$rows | .[] | select(.status == "NotRun" or .status == "SKIP")] | length)},
     crate: $crate, version: $version, timestamp: $ts, gates: $gates, phase: $phase,
     deferred: [$gates | .[] | select(.result == "DEFER") | .gate],   # always empty since #3957 F1b; R5 refuses any
     open_obligations: [$gates | .[] | select(.result == "OPEN") | .gate]}' "$RECEIPT_PARTIAL.rows" > "$RECEIPT_PARTIAL"; then
  echo "FATAL: the receipt encoder (jq) failed ($RECEIPT_PARTIAL)." >&2
  echo "       Refusing to report a verdict backed by evidence that was not written." >&2
  exit 3
fi
if ! jq -e 'type == "object" and .schema == "dogfood-receipt/v1"' "$RECEIPT_PARTIAL" >/dev/null 2>&1; then
  echo "FATAL: the receipt this run just wrote is not valid JSON ($RECEIPT_PARTIAL)." >&2
  echo "       Refusing to report a verdict backed by evidence that cannot be read." >&2
  echo "       The .partial is kept as-is; no completed receipt exists for this run." >&2
  exit 3
fi
rm -f "${RECEIPT_PARTIAL:?}.rows"
# Atomic completion: the receipt EXISTS only once it is whole and parseable.
mv "$RECEIPT_PARTIAL" "$RECEIPT"
# The same bytes under the release-asset name (one per host, newest run wins).
# Attach it to the tag's release: gh release upload <tag> "$RECEIPT_V1".
if cp "$RECEIPT" "$RECEIPT_V1.partial" && mv "$RECEIPT_V1.partial" "$RECEIPT_V1"; then
  echo "receipt: $RECEIPT_V1 (dogfood-receipt/v1; attach to the release of $DF_TAG)"
else
  echo "FATAL: could not write $RECEIPT_V1" >&2
  exit 3
fi
# ROW TIME (#4672) goes in a sidecar beside the receipt, one line per receipt row in run
# order, so the receipt's schema -- which the release preflight reads -- does not change.
# dur_s is the time since the previous row closed; closed_at_s is time since the run began.
TIMING="${RECEIPT%.json}.timing.tsv"
if ! { printf 'idx\tgate\tresult\tdur_s\tclosed_at_s\n'
       for i in "${!NAMES[@]}"; do
         printf '%s\t%s\t%s\t%s\t%s\n' "$i" "${NAMES[$i]}" "${RESULTS[$i]}" "${DURS[$i]:-}" "${ENDS[$i]:-}"
       done; } > "$TIMING"; then
  echo "row times: not_measured -- the timing sidecar could not be written ($TIMING)" >&2
fi
# The CHEAP tier is every row that is neither long nor the clean-room reminder.
CHEAP_N=0 CHEAP_END=0 CHEAP_RED=""
for i in "${!NAMES[@]}"; do
  case " $DOGFOOD_LONG_ROWS clean-room " in *" ${NAMES[$i]} "*) continue ;; esac
  CHEAP_N=$((CHEAP_N+1)); CHEAP_END="${ENDS[$i]:-$CHEAP_END}"
  [ "${RESULTS[$i]}" = FAIL ] && CHEAP_RED="$CHEAP_RED ${NAMES[$i]}"
done

echo "────────────────────────────────────────────────"
echo "receipt: $RECEIPT"
echo "row times: $TIMING"
if [ -n "$CHEAP_RED" ]; then
  echo "CHEAP TIER: RED ($CHEAP_N rows; red:$CHEAP_RED) closed at +${CHEAP_END}s of +${SECONDS}s -- the long rows ($DOGFOOD_LONG_ROWS) still ran after it"
else
  echo "CHEAP TIER: GREEN ($CHEAP_N rows) closed at +${CHEAP_END}s of +${SECONDS}s"
fi
# The exit follows the receipt's verdict: VERDICT and, beyond it, the receipt's refusals.
DF_V1_VERDICT=$(jq -r '.verdict' "$RECEIPT" 2>/dev/null) || DF_V1_VERDICT=NO-GO
if [ "$DF_V1_VERDICT" = GO ]; then
  for i in "${!NAMES[@]}"; do
    [ "${RESULTS[$i]}" = OPEN ] || continue
    printf '  · OPEN  %-18s %s\n' "${NAMES[$i]}" "${NOTES[$i]}"
  done
  if [ "$DOGFOOD_PHASE" = nightly ]; then
    echo "VERDICT: ✅ GO (phase nightly) — every row measured green at H. A nightly receipt is not a release receipt: the preflight (R5) refuses it."
  elif [ "$DOGFOOD_PHASE" = pre-publish ]; then
    echo "VERDICT: ✅ GO (phase pre-publish) — every measurable gate green; the OPEN rows above are post-publish obligations, NOT passed: the post-publish dogfood FAILs if any is unmet (#3957 F1b)."
  else
    echo "VERDICT: ✅ GO — all automated gates green. Complete clean-room (MANDATORY) then release."
  fi
  exit 0
else
  # Name every failing gate and its note. A verdict that says only "a gate
  # failed" makes the reader hunt for it, and the hunt is where bypasses start.
  echo "NO-GO — these gates are RED, or the receipt refuses a GO (fix the root cause; never bypass):"
  jq -r '.refusals[]? | "  · receipt: \(.)"' "$RECEIPT" 2>/dev/null
  for i in "${!NAMES[@]}"; do
    [ "${RESULTS[$i]}" = FAIL ] || continue
    printf '  · %-24s %s\n' "${NAMES[$i]}" "${NOTES[$i]}"
  done
  echo "VERDICT: ❌ NO-GO — fix the ROOT CAUSE (Toyota way), never bypass. Re-run dogfood."
  exit 1
fi
