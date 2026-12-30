#!/usr/bin/env bash
# SPEC-HF-PUBLISH-001 v1.0.0 — crates.io cascade publish in dep order.
#
# Usage:
#   scripts/cascade-publish.sh                # run full cascade for current workspace version
#   scripts/cascade-publish.sh --check        # report which crates are still behind
#   scripts/cascade-publish.sh --tier 1       # publish only Tier 1 (leaves)
#
# Prerequisites:
#   - Workspace version already bumped (Cargo.toml + per-crate Cargo.toml refs)
#   - Cargo.lock regenerated (cargo check --workspace)
#   - All workspace tests pass
#   - A VALID crates.io token in ~/.cargo/credentials.toml (`cargo login`).
#
# AUTH GOTCHA (v0.60.0, ~2h lost): if $CARGO_REGISTRY_TOKEN is exported with a
# STALE value, cargo uses it over the valid credentials file and every upload
# fails "403 authentication failed" (dry-runs pass — they skip upload). Run this
# with `unset CARGO_REGISTRY_TOKEN` unless you KNOW the env token is fresh.
#
# CONFIG GOTCHA (v0.60.0): publish from a tree with NO .cargo/config.toml. The
# dev-only [patch.crates-io] there points siblings at ../<repo> paths that don't
# exist in a git worktree → "failed to load source". Remove it first; the
# consolidated monorepo resolves siblings via in-tree path deps.
#
# This script bypasses `make publish` (which has a known issue with .cargo/config.toml
# stub interaction on some crates per the v0.34.0 cascade observation) and uses
# direct `cargo publish` calls. It also tolerates "already at target version" as success.

set +e  # don't exit on individual crate failures — track each and report at end

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# Tier definitions per SPEC-HF-PUBLISH-001 § crates.io release cascade.
declare -A TIERS
TIERS[1]="aprender-legacy-codec aprender-update apr-format aprender-scene-ir aprender-build-sha aprender-contracts-macros aprender-quant aprender-gemm-codegen aprender-sparse aprender-solve aprender-rand aprender-fft aprender-image aprender-tensor aprender-cupti aprender-bio aprender-simbake aprender-present-scene3d aprender-present-mvu aprender-physics"
TIERS[2]="aprender-contracts aprender-core aprender-profile-core aprender-graph aprender-contrastive-data"
TIERS[3]="aprender-profile aprender-pv-grade aprender-train-protocol"
TIERS[4]="aprender-gpu"
TIERS[5]="aprender-cuda-edge aprender-cgp"
TIERS[6]="aprender-compute"
TIERS[7]="aprender-cbtop aprender-ptx-debug aprender-explain"
TIERS[8]="aprender-common aprender-train-common aprender-train aprender-train-lora aprender-train-distill aprender-serve aprender-mcp aprender-data aprender-orchestrate"
TIERS[9]="aprender-present-core aprender-present-layout aprender-present-yaml aprender-present-widgets aprender-present-terminal"
TIERS[10]="apr-cli"
TIERS[11]="aprender"
TIERS[12]="aprender-tsp aprender-monte-carlo aprender-shell"
TIERS[13]="aprender-test-derive aprender-test-lib aprender-test-js-gen aprender-test-cli aprender-test-showcase aprender-zram-core aprender-zram-adaptive aprender-zram-generator aprender-zram-cli aprender-zram aprender-present-test-macros aprender-present-test aprender-present-lib aprender-present-cli aprender-db aprender-rag aprender-viz aprender-registry aprender-distribute aprender-simulate aprender-verify aprender-verify-ml aprender-train-shell aprender-train-inspect aprender-train-bench aprender-train-wasm aprender-contracts-cli aprender-rag-cli"
TIERS[14]="aprender-simulate-webgl"
# TIER 15 — the crates.io compatibility facades (aprender#2559).
#
# THESE WERE NOT HERE, AND THE CASCADE STILL REPORTED SUCCESS. Tiers 1-13 are
# EXACTLY the 70 publishable crates of the root workspace — MEASURED, zero drift
# in either direction — so the table looked complete. `crates/facades/` is a
# second workspace, `exclude`d from the root, and FINAL VERIFICATION below
# iterates TIERS[]: three publishable crates were absent from the loop, so their
# absence read as "✅ ALL crates at $TARGET". See scripts/lib/cascade_universe.py.
#
# LAST TIER ON PURPOSE, AND THE ORDER IS ENFORCED, NOT ASSUMED. A re-export
# facade resolves `aprender-contracts*` FROM THE REGISTRY, not through its path
# dep, so publishing a facade before its upstream yields a crate that cannot
# compile for anyone. Being last makes the order LIKELY; `facade_upstream_ready`
# below makes it TRUE — it refuses to upload a facade until the exact upstream
# version that facade requires is live on the sparse index.
TIERS[15]="provable-contracts provable-contracts-macros provable-contracts-cli"

TARGET_VERSION=$(grep -E '^version = "' Cargo.toml | head -1 | sed 's/.*"\(.*\)".*/\1/')
[ -z "$TARGET_VERSION" ] && { echo "ERROR: could not detect target version from Cargo.toml"; exit 1; }
echo "Target version: $TARGET_VERSION"

# --------------------------------------------------------------------------
# THE UNIVERSE — read from cargo, across EVERY workspace, never hand-written.
#
# Two facts about each crate that a bare name cannot carry, and that this
# cascade got wrong for the facades in both directions:
#
#   MANIFEST[c]  `cargo publish -p provable-contracts` is not merely wrong from
#                the repo root, it is IMPOSSIBLE — MEASURED, rc=101, "package ID
#                specification `provable-contracts` did not match any packages".
#                An excluded crate must be published by --manifest-path.
#
#   EXPECT[c]    the facades version INDEPENDENTLY of the aprender version line
#                (0.4.0 vs 0.63.0) and that is deliberate (aprender#2546 — these
#                names have no 0.63.0 history). Comparing them against one
#                $TARGET_VERSION would mark them permanently behind and make
#                FINAL VERIFICATION unreachable — a false failure on an
#                append-only registry.
# --------------------------------------------------------------------------
declare -A MANIFEST
declare -A EXPECT
declare -A ROOTWS
UNIVERSE_N=0
while IFS=$'\t' read -r _u_name _u_ver _u_manifest _u_ws; do
  [ -n "$_u_name" ] || continue
  EXPECT[$_u_name]="$_u_ver"
  MANIFEST[$_u_name]="$_u_manifest"
  ROOTWS[$_u_name]="$_u_ws"
  UNIVERSE_N=$((UNIVERSE_N + 1))
done < <(python3 "$REPO_ROOT/scripts/lib/cascade_universe.py" "$REPO_ROOT")
# Vacuity: an enumeration that saw nothing would publish nothing and verify
# nothing, and every row below would read as a clean pass. Make it RED.
if [ "$UNIVERSE_N" -lt 70 ]; then
  echo "ERROR (vacuity): cascade_universe.py enumerated $UNIVERSE_N crate(s), expected 70+."
  echo "The ENUMERATION is broken. Refusing to publish against an unknown universe."
  exit 1
fi
echo "Universe: $UNIVERSE_N publishable crate(s) across all workspaces"

# What version this crate is expected to reach. Falls back to the workspace
# version for anything cargo did not enumerate, so an unknown name still gets a
# defined answer rather than an empty string that matches nothing.
expected_version() {
  echo "${EXPECT[$1]:-$TARGET_VERSION}"
}

MODE="${1:-publish}"
ONLY_TIER="${2:-}"

check_version() {
  local crate=$1
  # crates.io REJECTS requests without a User-Agent (returns an error page, not
  # JSON) — omitting it made this always print "none", which silently broke the
  # --check STATUS report AND the FINAL VERIFICATION gate (every crate looked
  # unpublished). Always send a UA. (v0.60.0 cascade lesson.)
  curl -s -H "User-Agent: aprender-cascade-publish (release automation)" \
    "https://crates.io/api/v1/crates/$crate" 2>/dev/null \
    | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('crate',{}).get('max_version','none'))" 2>/dev/null
}

# Is EXACTLY this version of this crate live? `check_version` answers
# max_version, which cannot express "0.64.0 is up" once 0.65.0 exists, and the
# publish-ORDER precondition below needs the exact question. Uses the sparse
# index (a static CDN, what cargo itself resolves against) rather than the JSON
# API, which rate-limited the v0.61.0 cascade into reporting 0/70.
version_live() {
  local crate=$1 want=$2 n p
  n=${#crate}
  if   [ "$n" -eq 1 ]; then p="1/${crate}"
  elif [ "$n" -eq 2 ]; then p="2/${crate}"
  elif [ "$n" -eq 3 ]; then p="3/${crate:0:1}/${crate}"
  else p="${crate:0:2}/${crate:2:2}/${crate}"
  fi
  local idx
  idx=$(curl -s --retry 3 --retry-delay 2 \
    -H "User-Agent: aprender-cascade-publish (release automation)" \
    "https://index.crates.io/${p}" 2>/dev/null) || idx=''
  grep -qF "\"vers\":\"${want}\"" <<< "$idx"
}

# PUBLISH ORDER AS A PRECONDITION, NOT AS A COMMENT.
#
# `scripts/check_facade_compat.sh` already ends with a `note` saying the order
# is a hard constraint. A note is not a mechanism: nothing stopped tier 14 being
# uploaded first, and nothing would have noticed. Inside THIS tree `upstream`
# resolves through its `path` and every build is green; a consumer installing
# from crates.io resolves it from the REGISTRY. Only the second is what
# `cargo install provable-contracts` does, and a facade published ahead of its
# upstream is a crate that cannot compile for anyone.
#
# The requirement is READ FROM THE FACADE'S OWN MANIFEST rather than assumed to
# equal $TARGET_VERSION, so it stays true if the pin ever legitimately differs.
# A crate with no `upstream =` line (the lib-only signpost facade, which has no
# dependencies at all) is ready by construction — that independence is stated in
# its manifest and is what makes it publishable at any point in the cascade.
# WHICH FACADES MUST HAVE AN UPSTREAM (aprender#2628).
#
# The previous implementation read the requirement with a line-shaped `sed` and
# treated "I could not parse one" as "there is none to order against" -- it
# returned READY. MEASURED: `cargo` accepts the inline and the multi-line
# dependency table as IDENTICAL (`cargo metadata` returns the same
# `('aprender-contracts','upstream','^0.63.0')` for both), while the sed parses
# only the inline spelling. So rewriting
#
#   upstream = { path = "...", version = "0.63.0", package = "aprender-contracts" }
# as
#   [dependencies.upstream]
#   path = "..."
#   version = "0.63.0"
#   package = "aprender-contracts"
#
# -- a semantically null edit that `cargo add` itself can produce and that no
# reviewer would flag -- silently DISARMED this gate, and the cascade would
# upload a facade before its upstream: a crate nobody can compile, on an
# append-only registry.
#
# Two changes close it, and the second matters more than the first:
#   1. Resolve the requirement with `cargo metadata`, the authority on what a
#      manifest MEANS, instead of a regex over one of its spellings.
#   2. Assert POSITIVELY. Absence of evidence must not read as evidence of
#      absence: a facade named here that resolves to no upstream is a FAILURE,
#      not a pass. `provable-contracts-cli` is deliberately absent from the list
#      -- it is the lib-only signpost facade with no [dependencies] at all, which
#      check_facade_compat.sh row R3 enforces from the other direction.
FACADE_EXPECTS_UPSTREAM="provable-contracts provable-contracts-macros"

# Resolve a facade's upstream (name and required version) from cargo itself.
# Echoes "<name> <version>" or nothing. The dependency is identified by its
# RENAME (`upstream`), which is how the manifest refers to it, so this does not
# depend on the dependency's spelling or position in the file.
facade_upstream_of() {
  local manifest=$1 pkg=$2
  cargo metadata --format-version 1 --no-deps --manifest-path "$manifest" 2>/dev/null \
    | PKG="$pkg" python3 -c '
import json, os, sys
try:
    meta = json.load(sys.stdin)
except Exception:
    sys.exit(0)
want = os.environ["PKG"]
for p in meta.get("packages", []):
    if p.get("name") != want:
        continue
    for d in p.get("dependencies", []):
        if d.get("rename") == "upstream":
            req = (d.get("req") or "").lstrip("^~=v ").strip()
            if d.get("name") and req:
                print(d["name"], req)
            sys.exit(0)
' 2>/dev/null
}

facade_upstream_ready() {
  local crate=$1 manifest=${MANIFEST[$1]:-} resolved up_name up_ver expected=0
  [ -n "$manifest" ] || return 0

  case " $FACADE_EXPECTS_UPSTREAM " in *" $crate "*) expected=1 ;; esac

  resolved=$(facade_upstream_of "$manifest" "$crate")
  up_name=${resolved%% *}
  up_ver=${resolved##* }

  if [ -z "$resolved" ] || [ -z "$up_name" ] || [ -z "$up_ver" ]; then
    if [ "$expected" -eq 1 ]; then
      # The gate could not answer the question it exists to answer. Refuse.
      echo "ORDER-FAIL ($crate is declared to require an upstream, but cargo"
      echo "            resolved none from $manifest -- refusing to publish"
      echo "            rather than assuming there is nothing to order against;"
      echo "            see aprender#2628)"
      return 1
    fi
    # Not expected to have one (the lib-only signpost facade): ready by design.
    return 0
  fi

  if version_live "$up_name" "$up_ver"; then
    return 0
  fi
  echo "ORDER-WAIT (needs $up_name $up_ver on crates.io first)"
  return 1
}

publish_crate() {
  local crate=$1
  local want=$(expected_version "$crate")
  local cur=$(check_version "$crate")
  if [ "$cur" = "$want" ]; then
    echo "  ✓ $crate (already $want)"
    return 0
  fi
  echo -n "  → $crate ($cur → $want): "
  # ORDER PRECONDITION. Deliberately a DEFER, not a FATAL: the drain re-runs the
  # cascade, so a facade whose upstream lands in pass N becomes publishable in
  # pass N+1 — the same mechanism every other dependency layer uses. Failing
  # hard here would abort a release that is still making forward progress.
  if ! facade_upstream_ready "$crate"; then
    return 1
  fi
  # An excluded crate has no package ID in the root workspace; `-p` cannot name
  # it at all (rc=101, "did not match any packages"). Select by manifest path
  # for anything cargo enumerated from a workspace other than the root one.
  local sel=(-p "$crate")
  if [ -n "${MANIFEST[$crate]:-}" ] && [ "${ROOTWS[$crate]:-}" != "$REPO_ROOT" ]; then
    sel=(--manifest-path "${MANIFEST[$crate]}")
  fi
  local out
  # No dirty-tree override here: scripts/check_publish_preflight.sh proved the tree
  # clean before the first upload (F-9, PMAT-745); a dirty tree stops the cascade there.
  # cargo's OWN exit status, read from the command: `cmd | tail -6` handed back
  # tail's status, so the verdict below came from six lines of text alone. Two
  # independent review lanes on #2859 reached this line. A zero exit without the
  # `Published` line is not counted as published either -- it is deferred and
  # named, so a drain pass asks again.
  local log rc
  log=$(mktemp "${TMPDIR:-/tmp}/cascade-publish.XXXXXX") || { echo "FATAL-ENV (mktemp failed; nothing uploaded for $crate)"; return 1; }
  cargo publish "${sel[@]}" --locked > "$log" 2>&1; rc=$?
  out=$(tail -6 "$log"); rm -f "$log"
  if [ "$rc" -eq 0 ] && grep -q "Published $crate" <<< "$out" ; then
    echo "✓ PUBLISHED"
    sleep 10  # let crates.io index settle before dependents try to fetch
    return 0
  elif grep -qE "already.*upload|already exists" <<< "$out" ; then
    echo "(already on registry)"
    return 0
  elif [ "$rc" -eq 0 ]; then
    echo "DEFER (cargo publish exited 0 but printed no 'Published $crate' line — not counted as published)"
    return 1
  # Surface the two FATAL classes that are NOT dep-ordering deferrals — a bare
  # "Caused by:" truncation hid both for ~2h in the v0.60.0 cascade:
  #   1. 403 authentication failed — a STALE $CARGO_REGISTRY_TOKEN env var
  #      overrides a valid ~/.cargo/credentials.toml. Fix: `unset
  #      CARGO_REGISTRY_TOKEN` so the file token is used (or refresh the env one).
  #   2. failed to load source for dependency `<sibling>` — a dev-only
  #      [patch.crates-io] in .cargo/config.toml points at ../<repo> paths that
  #      don't exist in a worktree. Fix: remove .cargo/config.toml before publish
  #      (the consolidated monorepo resolves siblings via in-tree path deps).
  elif grep -qiE "403|authentication failed" <<< "$out" ; then
    echo "FATAL-AUTH (403 — unset stale \$CARGO_REGISTRY_TOKEN; use ~/.cargo/credentials.toml)"
    return 1
  elif grep -qiE "failed to load source|no such file or directory" <<< "$out" ; then
    echo "FATAL-CONFIG (dev [patch.crates-io] in .cargo/config.toml — remove it before publish)"
    return 1
  else
    local err
    err=$(echo "$out" | grep -oE "candidate versions found which didn't match:.*$" | head -1)
    [ -z "$err" ] && err=$(echo "$out" | grep -oiE "(error|caused by)[:].*$" | head -1)
    [ -z "$err" ] && err=$(echo "$out" | head -1)
    echo "DEFER ($err)"
    return 1
  fi
}

# ==========================================================================
# THE CLEAN-ROOM GATE (PMAT-3318). The cascade refuses to start unless
# `clean-room.yml` is green on EXACTLY the tag's commit. Fail-closed, no flag,
# no environment bypass.
#
# WHY: clean-room was the first gate named in the release doctrine and was
# enforced nowhere -- none of the publish/cascade scripts referenced it. It ran
# red 8/8 from 2026-09-08 to 2026-09-15 and v0.66.0 and v0.67.0 both shipped
# over it.
#
# WHAT A RUN ACTUALLY TESTED. The workflow lives in paiml/infra, and the job
# does `git clone --depth 1 git@github.com:paiml/aprender.git`: it tests
# aprender's main HEAD AT CLONE TIME. A run's `headSha` is an INFRA commit, so
# comparing it to an aprender tag would compare two repositories. MEASURED
# (infra run 34915682258, job 104212693804): the only record of the aprender
# commit is one line printed by infra's Makefile `_copy-source`,
#
#     2026-09-15T01:06:22.6420228Z     commit:  030d9b14
#
# (`git rev-parse --short HEAD` of the clone). The result CSV has no sha column
# and no per-repo artifact is uploaded. So the gate reads that line from the
# job log, and it reads it STRICTLY: exactly one such line, 7-40 hex chars,
# which must resolve in THIS repository to exactly the tag commit
# (`git rev-parse --verify <abbrev>^{commit}` refuses an ambiguous prefix).
# Zero lines, two different lines, or a changed format all REFUSE -- if infra
# rewords the line, the release stops; it never silently passes.
#
# THE STRUCTURED RECORD (infra#621/#622, PMAT-3318) is that durable fix, and it
# is PREFERRED over the log line wherever it exists. infra's clean-room job now
# runs `Assert the commit under test` immediately after the clone: it refuses to
# build anything that is not the dispatched ref, and it records the tested
# commit as a full 40-char sha in three places -- the results.csv `tested_sha`
# column, the step summary, and the line
#
#     2026-09-16T00:52:43.0000000Z     tested-sha: <40 hex>
#
# in the JOB LOG. The gate reads the log copy, and only that copy, because it is
# the one that is BOTH per-run and reachable: results.csv holds one row per
# repo (the latest run, not this run) and the step summary text is not exposed
# by any REST endpoint. Reading it costs no new API surface -- it is the same
# `actions/jobs/<id>/logs` response the abbreviation is parsed from.
#
# PRECEDENCE, and what each path still has to prove:
#   structured present -> it must be a full 40-char LOWERCASE sha (an
#     abbreviation in that field is a refusal: being unabbreviated is the whole
#     point of the column), the `Assert the commit under test` step must itself
#     have concluded success (a recorded sha whose assertion did not pass is
#     not evidence), and if the old log line is there too the two must agree --
#     a disagreement REFUSES and prints both.
#   structured absent -> the strict log-line parse above, unchanged.
#   neither -> REFUSE, exactly as before.
# No path is looser than the one it replaces: all of them still require exactly
# one `clean-room (aprender)` job, conclusion `success`, and a tested commit
# EQUAL to the tag commit.
#
# Everything the gate cannot prove is a refusal: no run, a run still queued or
# in progress, cancelled or failed, a different sha, gh unauthenticated or
# erroring, any output it cannot parse. The repository, workflow and job name
# are literals, not parameters: an override would be a bypass.
# ==========================================================================

# stdin: `gh run list --json databaseId,status,conclusion,createdAt`.
# $1: the tag commit's committer time (epoch). A run CREATED before the commit
# existed cannot have cloned it. Prints one TSV row per run:
#   <id> <status> <conclusion|none> <createdAt> <after|before>
# Exits 3 on anything that is not that shape.
clean_room_parse_runs() {
  python3 -c '
import json, sys
from datetime import datetime, timezone
try:
    since = int(sys.argv[1])
    runs = json.load(sys.stdin)
    if not isinstance(runs, list):
        raise ValueError("run list is not a JSON array")
    rows = []
    for r in runs:
        rid = r["databaseId"]
        if isinstance(rid, bool) or not isinstance(rid, int):
            raise ValueError("databaseId is not an integer")
        created = datetime.strptime(r["createdAt"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        side = "after" if created.timestamp() >= since else "before"
        rows.append("%d\t%s\t%s\t%s\t%s" % (rid, str(r["status"]), r.get("conclusion") or "none", r["createdAt"], side))
except Exception as e:
    print("clean-room: unparseable run list: %s" % e, file=sys.stderr)
    sys.exit(3)
for row in rows:
    print(row)
' "$1"
}

# stdin: `gh run view <id> --json jobs`. $1: the exact job name, $2: the exact
# name of the step that asserts the tested commit.
# Prints "<job id> <status> <conclusion|none> <assert state>" for that job, or
# NONE. The assert state is "<status>/<conclusion>", or `absent` when the job
# has no such step (every run before infra#622), or `ambiguous` when it has
# more than one -- both of which the gate refuses to read a structured sha
# through. Exits 3 on malformed input or on more than one job of that name.
clean_room_parse_job() {
  python3 -c '
import json, sys
try:
    jobs = json.load(sys.stdin)["jobs"]
    if not isinstance(jobs, list):
        raise ValueError("jobs is not a JSON array")
    hits = [j for j in jobs if j.get("name") == sys.argv[1]]
    if len(hits) > 1:
        raise ValueError("%d jobs named %r" % (len(hits), sys.argv[1]))
    row = None
    if hits:
        jid = hits[0]["databaseId"]
        if isinstance(jid, bool) or not isinstance(jid, int):
            raise ValueError("job databaseId is not an integer")
        steps = hits[0].get("steps")
        if steps is None:
            state = "absent"
        elif not isinstance(steps, list):
            raise ValueError("steps is not a JSON array")
        else:
            hit = [st for st in steps if st.get("name") == sys.argv[2]]
            if len(hit) > 1:
                state = "ambiguous"
            elif not hit:
                state = "absent"
            else:
                state = "%s/%s" % (str(hit[0].get("status")), hit[0].get("conclusion") or "none")
        row = "%d\t%s\t%s\t%s" % (jid, str(hits[0]["status"]), hits[0].get("conclusion") or "none", state)
except Exception as e:
    print("clean-room: unparseable jobs: %s" % e, file=sys.stderr)
    sys.exit(3)
print(row if row else "NONE")
' "$1" "$2"
}

# stdin: a clean-room job log. Prints the DISTINCT aprender commits the log
# says it copied into the container -- the `_copy-source` line, optionally
# preceded by the Actions timestamp. Nothing else in the log is trusted.
clean_room_tested_abbrevs() {
  tr -d '\r' \
    | { grep -E '^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+Z )?    commit:  [0-9a-f]{7,40}$' || true; } \
    | sed -E 's/^.*    commit:  //' \
    | sort -u
}

# stdin: a clean-room job log. Prints the DISTINCT values infra's
# `Assert the commit under test` step recorded as the tested commit -- the
# structured `tested-sha:` field (infra#621/#622), whatever it says. The value
# is captured LOOSELY and validated by the caller ON PURPOSE: a truncated or
# uppercased field has to reach the gate as a malformed record it can refuse by
# name, not vanish and read as "this run predates the structured record".
clean_room_tested_shas() {
  tr -d '\r' \
    | { grep -E '^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+Z )?[[:space:]]*tested-sha: .+$' || true; } \
    | sed -E 's/^.*tested-sha: //' \
    | sed -E 's/[[:space:]]+$//' \
    | sort -u
}

# clean_room_gate ROOT TAG -- 0 only when a completed `clean-room (aprender)`
# job, whose log records exactly one tested commit resolving to TAG's commit,
# concluded `success`. Every other outcome prints a REFUSE line and returns 1.
# clean_room_gate ROOT TAG RUN_ID -- the same, but only the run RUN_ID (a run id
# recorded earlier) is examined; a green run other than that one does not count.
# An empty RUN_ID is refused: passing the third argument means a run was recorded.
clean_room_gate() {
  local root=$1 tag=$2 pin="" pinned=""
  if [ "$#" -ge 3 ]; then
    pin=$3
    case "$pin" in
      ''|*[!0-9]*) echo "CLEAN-ROOM REFUSE: recorded clean-room run id '$pin' for tag $tag is not a run id"; return 1 ;;
    esac
  fi
  local repo="paiml/infra" workflow="clean-room.yml" job_name="clean-room (aprender)"
  local assert_step="Assert the commit under test"
  local want epoch runs_json runs examined=0 seen=""
  local rid rstatus rconcl rcreated side jobs_json job jid jstatus jconcl jassert
  local log abbrevs n shas ns malformed agrees tested tdisp tsource resolved

  want=$(git -C "$root" rev-parse --verify --quiet "refs/tags/${tag}^{commit}" 2>/dev/null) || want=""
  if [ -z "$want" ]; then
    echo "CLEAN-ROOM REFUSE: tag $tag does not resolve to a commit in $root -- cannot prove clean-room ran on it"
    return 1
  fi
  epoch=$(git -C "$root" log -1 --format=%ct "$want" 2>/dev/null) || epoch=""
  case "$epoch" in
    ''|*[!0-9]*) echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); could not read its commit time"; return 1 ;;
  esac
  if ! gh auth status >/dev/null 2>&1; then
    echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); gh is unauthenticated or erroring -- cannot prove clean-room ran on it"
    return 1
  fi
  if [ -n "$pin" ]; then
    # PINNED (PMAT-4687): judge exactly the recorded run and no other. It is read
    # through the same parser and loop below, so it passes only on the same proof.
    if ! pinned=$(gh api "repos/$repo/actions/runs/$pin" \
          --jq '.path, ([{databaseId: .id, status: .status, conclusion: .conclusion, createdAt: .created_at}] | tojson)' 2>/dev/null); then
      echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); recorded run $pin could not be read from $repo"
      return 1
    fi
    if [ "$(head -n 1 <<< "$pinned")" != ".github/workflows/$workflow" ]; then
      echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); recorded run $pin is not a $workflow run (path: $(head -n 1 <<< "$pinned"))"
      return 1
    fi
    runs_json=$(sed -n '2p' <<< "$pinned")
  elif ! runs_json=$(gh run list --repo "$repo" --workflow "$workflow" --limit 30 \
        --json databaseId,status,conclusion,createdAt 2>/dev/null); then
    echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); gh run list --repo $repo --workflow $workflow failed"
    return 1
  fi
  if ! runs=$(clean_room_parse_runs "$epoch" <<< "$runs_json" 2>/dev/null); then
    echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); the $workflow run list could not be parsed"
    return 1
  fi

  while IFS=$'\t' read -r rid rstatus rconcl rcreated side; do
    [ -n "$rid" ] || continue
    [ "$side" = "after" ] || continue
    examined=$((examined + 1))
    if ! jobs_json=$(gh run view "$rid" --repo "$repo" --json jobs 2>/dev/null); then
      echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); gh run view $rid failed"
      return 1
    fi
    if ! job=$(clean_room_parse_job "$job_name" "$assert_step" <<< "$jobs_json" 2>/dev/null); then
      echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); the jobs of run $rid could not be parsed"
      return 1
    fi
    if [ "$job" = "NONE" ]; then
      seen="$seen"$'\n'"  - run $rid ($rstatus/$rconcl, $rcreated): no '$job_name' job"
      continue
    fi
    IFS=$'\t' read -r jid jstatus jconcl jassert <<< "$job"
    if [ "$jstatus" != "completed" ]; then
      seen="$seen"$'\n'"  - run $rid job $jid: $jstatus -- tested sha unknown, conclusion=$jconcl"
      continue
    fi
    if ! log=$(gh api "repos/$repo/actions/jobs/$jid/logs" 2>/dev/null); then
      echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); could not read the log of run $rid job $jid"
      return 1
    fi
    shas=$(clean_room_tested_shas <<< "$log")
    ns=$(grep -c . <<< "$shas" || true); ns=${ns:-0}
    abbrevs=$(clean_room_tested_abbrevs <<< "$log")
    n=$(grep -c . <<< "$abbrevs" || true); n=${n:-0}
    tested=""; tdisp=""; tsource=""; resolved=""

    if [ "$ns" -gt 1 ]; then
      seen="$seen"$'\n'"  - run $rid job $jid: $ns structured tested-sha record(s) in the log (need exactly 1), conclusion=$jconcl"
      continue
    fi
    if [ "$ns" -eq 1 ]; then
      # The structured record wins -- after it proves it is what it claims.
      malformed=0
      case "${#shas}" in 40) : ;; *) malformed=1 ;; esac
      case "$shas" in *[!0-9a-f]*) malformed=1 ;; esac
      if [ "$malformed" -ne 0 ]; then
        seen="$seen"$'\n'"  - run $rid job $jid: structured tested-sha '$shas' is not a full 40-char lowercase sha, conclusion=$jconcl"
        continue
      fi
      if [ "$jassert" != "completed/success" ]; then
        seen="$seen"$'\n'"  - run $rid job $jid: structured tested-sha $shas but the '$assert_step' step is $jassert (need completed/success), conclusion=$jconcl"
        continue
      fi
      if [ "$n" -gt 1 ]; then
        seen="$seen"$'\n'"  - run $rid job $jid: $n tested-commit record(s) in the log beside structured tested-sha $shas, conclusion=$jconcl"
        continue
      fi
      # The abbreviation is `git rev-parse --short HEAD` of the SAME clone, so
      # agreement is exactly "the log line is a prefix of the structured sha".
      # A quoted glob, not a substring expansion: the latter is SC2299.
      agrees=0
      case "$shas" in "$abbrevs"*) agrees=1 ;; esac
      if [ "$n" -eq 1 ] && [ "$agrees" -ne 1 ]; then
        seen="$seen"$'\n'"  - run $rid job $jid: the two records disagree -- structured tested-sha says $shas, the log line says $abbrevs, conclusion=$jconcl"
        continue
      fi
      tested=$shas; tdisp=$shas; resolved=$shas; tsource="structured"
    else
      if [ "$n" -ne 1 ]; then
        seen="$seen"$'\n'"  - run $rid job $jid: $n tested-commit record(s) in the log (need exactly 1), conclusion=$jconcl"
        continue
      fi
      resolved=$(git -C "$root" rev-parse --verify --quiet "${abbrevs}^{commit}" 2>/dev/null) || resolved=""
      tested=$abbrevs; tdisp="$abbrevs${resolved:+ ($resolved)}"; tsource="log-line"
    fi

    if [ "$resolved" != "$want" ]; then
      seen="$seen"$'\n'"  - run $rid job $jid: tested $tdisp, conclusion=$jconcl [$tsource]"
      continue
    fi
    if [ "$jconcl" = "success" ]; then
      echo "CLEAN-ROOM PROCEED: run $rid job $jid '$job_name' tested $tested = $want (tag $tag), conclusion=success [tested-sha source: $tsource]"
      return 0
    fi
    seen="$seen"$'\n'"  - run $rid job $jid: tested $tested = the tag commit, conclusion=$jconcl [$tsource]"
  done <<< "$runs"

  echo "CLEAN-ROOM REFUSE: looked for $want (tag $tag); no green '$job_name' run tested it${pin:+ -- only recorded run $pin was examined} ($examined $workflow run(s) created after that commit examined)${seen:- -- found none}"
  return 1
}

# THE GATE (F-9, PMAT-745). Every mode that uploads passes through
# scripts/check_publish_preflight.sh first: clean tree, version from cargo
# metadata, tag at HEAD, HEAD on origin/main or origin/release/<version> (P5, #4286), dogfood receipt GO for this commit
# and version. --check and --order-check upload nothing and are not gated. The
# drain re-runs this script per pass, so the gate is re-asked before every pass.
# Under the standing release policy the preflight's R7 judges CRUX smoke from
# MODEL_LADDER_CRUX_DIR and CRUX_CERT, inherited from the caller: the autopilot's
# cascade step hands down the receipts its preflight step judged (D4). A hand run
# passes them the same way, or R7 refuses.
#
# The clean-room gate runs FIRST, before the preflight and before any upload.
# There is no mode, flag or variable that skips it for a publishing run;
# --check REPORTS its verdict (it uploads nothing, so there is nothing to bypass).
# --rehearse asks both gates the way the night can answer them, in the block after
# this one, and exits before the config backup and every upload. It sits AFTER the
# publishing path's block so that block stays the first of both calls in this file:
# check_cascade_clean_room_gate.sh reads the first call of each to prove the order.
case "$MODE" in
  --check|--order-check|--rehearse) : ;;
  *)
    if ! clean_room_gate "$REPO_ROOT" "v$TARGET_VERSION"; then
      echo "⛔ clean-room gate refused (clean-room.yml is not green on exactly the v$TARGET_VERSION commit); nothing was published." >&2
      exit 1
    fi
    if ! bash "$REPO_ROOT/scripts/check_publish_preflight.sh"; then
      echo "⛔ check_publish_preflight.sh refused; nothing was published." >&2
      exit 1
    fi
    # Neither is the full test run: ask for a green FULL run of ci.yml on exactly the tag's commit.
    if ! bash "$REPO_ROOT/scripts/release/sha_checks.sh" --full "$(git -C "$REPO_ROOT" rev-parse --verify --quiet "refs/tags/v$TARGET_VERSION^{commit}")"; then
      echo "⛔ the v$TARGET_VERSION commit was not shown to have a green full CI run (the line above says why); nothing was published." >&2
      exit 1
    fi
    ;;
esac

# THE RELEASE REHEARSAL (scripts/release/rehearse.sh, APR-071 B1/H10): the two gates above, asked
# the way the night can answer them, then a stop before the config backup and every upload. No tag
# exists, so the clean-room fact is the night's cleanroom-cpu lane on C (the bump's parent), and the
# preflight's R3 judges the tag the tag step would have made. Both gates are asked even when the
# first refuses, so one night names both. Refused outright unless RELEASE_REHEARSAL=1.
if [ "$MODE" = --rehearse ]; then
  [ "${RELEASE_REHEARSAL:-}" = 1 ] || { echo "⛔ --rehearse runs only under RELEASE_REHEARSAL=1 (scripts/release/rehearse.sh)" >&2; exit 2; }
  # shellcheck source=scripts/release/lib_rehearsal.sh
  . "$REPO_ROOT/scripts/release/lib_rehearsal.sh" || exit 2
  reh_rc=0
  if reh_run=$(rehearsal_lane cleanroom-cpu); then
    echo "CLEAN-ROOM OK (rehearsal): the night's cleanroom-cpu run $reh_run is green on C ${RELEASE_REHEARSAL_C:0:9}"
  else
    echo "⛔ clean-room gate refused (rehearsal): lane cleanroom-cpu on C: $reh_run; nothing was published." >&2
    reh_rc=1
  fi
  PUBLISH_PREFLIGHT_WOULD_TAG=$(cat "${RELEASE_AP:-/nonexistent}/would-tag" 2>/dev/null) || PUBLISH_PREFLIGHT_WOULD_TAG=""
  export PUBLISH_PREFLIGHT_WOULD_TAG
  if ! bash "$REPO_ROOT/scripts/check_publish_preflight.sh"; then
    echo "⛔ check_publish_preflight.sh refused; nothing was published." >&2
    reh_rc=1
  fi
  [ "$reh_rc" = 0 ] || exit 1
  echo "REHEARSAL: every publishing gate asked and green; stopped before the config backup and the uploads"
  exit 0
fi

# Backup .cargo/config.toml once (publish needs a clean one without [patch.crates-io]).
# The backup lives OUTSIDE the tree. Beside the config it was an untracked file
# inside the root crate's package directory -- `.cargo/config.toml` is ignored,
# `.cargo/config.toml.cascade-backup` was not -- and with the dirty-tree override
# gone (F-9) `cargo publish` of the root crate would have refused on the file this
# script itself created, after the preflight had already passed R1. Found by the
# cross-vendor review of #2859. Measured: with the backup beside the config,
# `git status --porcelain --untracked-files=all` lists it; with mktemp, nothing.
# A backup that cannot be created is a refusal, not an empty string: with
# CASCADE_CONFIG_BACKUP="" the config would be overwritten and never restored
# (second review of #2859, mktemp-data-loss).
CASCADE_CONFIG_BACKUP=""
if [ -f .cargo/config.toml ]; then
  CASCADE_CONFIG_BACKUP=$(mktemp "${TMPDIR:-/tmp}/cascade-config-backup.XXXXXX") || CASCADE_CONFIG_BACKUP=""
  if [ -z "$CASCADE_CONFIG_BACKUP" ] || [ ! -f "$CASCADE_CONFIG_BACKUP" ]; then
    echo "⛔ could not create a backup of .cargo/config.toml (mktemp failed under ${TMPDIR:-/tmp}); nothing was published." >&2
    exit 2
  fi
  # A failed copy leaves a partial backup that must not be restored later and
  # must not be left behind: it is removed before the refusal.
  cp .cargo/config.toml "$CASCADE_CONFIG_BACKUP" || { rm -f "$CASCADE_CONFIG_BACKUP"; echo "⛔ could not back up .cargo/config.toml; nothing was published." >&2; exit 2; }
  # The restore trap is armed BEFORE the overwrite: between the two there was a
  # window in which an interrupt lost the config (sixth review of #2859).
  trap 'if [ -n "$CASCADE_CONFIG_BACKUP" ] && [ -f "$CASCADE_CONFIG_BACKUP" ]; then cp "$CASCADE_CONFIG_BACKUP" .cargo/config.toml && rm -f "$CASCADE_CONFIG_BACKUP"; fi' EXIT
  echo "# Clean config for cascade publishing" > .cargo/config.toml
fi

# --order-check: run ONLY the publish-order precondition, against the live
# registry, and publish nothing. Two reasons this mode exists rather than the
# order being checked implicitly at publish time:
#
#   1. PRE-FLIGHT. It answers "is it safe to run tier 14 right now" before any
#      upload, which is the question an operator actually has.
#   2. IT MAKES THE PRECONDITION TESTABLE. A branch that only ever runs in the
#      middle of a real cascade cannot be exercised, so it cannot be shown to
#      turn RED — and an ordering rule that has only ever been green is
#      indistinguishable from one that never ran. This mode drives the SAME
#      `facade_upstream_ready` the publish path calls; there is no second copy.
if [ "$MODE" = "--order-check" ]; then
  echo ""
  echo "=== PUBLISH ORDER PRECONDITION (not publishing) ==="
  order_rc=0
  for crate in ${TIERS[15]}; do
    echo -n "  $crate: "
    if facade_upstream_ready "$crate"; then
      echo "READY"
    else
      order_rc=1
    fi
  done
  if [ $order_rc -eq 0 ]; then
    echo "  ✅ every facade has its upstream live at the version it requires"
  else
    echo "  ⛔ publish the upstream crates FIRST — a facade published ahead of its"
    echo "     upstream resolves the upstream from the REGISTRY and cannot compile."
  fi
  exit $order_rc
fi

if [ "$MODE" = "--check" ]; then
  echo ""
  echo "=== CLEAN-ROOM GATE (verdict reported; a publishing run refuses unless PROCEED) ==="
  clean_room_gate "$REPO_ROOT" "v$TARGET_VERSION" | sed 's/^/  /'
  echo ""
  echo "=== STATUS REPORT (not publishing) ==="
  any_behind=0
  for tier in $(echo "${!TIERS[@]}" | tr ' ' '\n' | sort -n); do
    for crate in ${TIERS[$tier]}; do
      want=$(expected_version "$crate")
      cur=$(check_version "$crate")
      if [ "$cur" != "$want" ]; then
        echo "  T$tier  $crate: $cur (want $want)"
        any_behind=1
      fi
    done
  done
  [ $any_behind -eq 0 ] && echo "  ✅ ALL $UNIVERSE_N crates at their target version"
  # #7000: the post-publish smoke is SKIPPED here, on purpose. --check uploads
  # nothing, so there is no release this run published to smoke or yank, and a
  # container compile has no place in a status report.
  echo "  post-publish smoke: SKIPPED in --check (uploads nothing; nothing this run published to smoke or yank)"
  exit 0
fi

# Walk tiers in order
DEFERRED=""
for tier in $(echo "${!TIERS[@]}" | tr ' ' '\n' | sort -n); do
  if [ -n "$ONLY_TIER" ] && [ "$tier" != "$ONLY_TIER" ]; then
    continue
  fi
  echo ""
  echo "=== TIER $tier ==="
  for crate in ${TIERS[$tier]}; do
    publish_crate "$crate" || DEFERRED="$DEFERRED $crate"
  done
done

# DRAIN UNTIL NO FORWARD PROGRESS, not once (#3892).
#
# This was ONE retry round, so the cascade had exactly TWO passes: the tier walk
# plus one retry. MEASURED by aprender-45 against the real dependency graph at
# 014f93bdc, simulating each pass:
#
#   PASS 1 (tier order)   published 34   deferred 37
#   DRAIN pass 1          published 49   deferred 22   <- the script stopped HERE, exit 1
#   DRAIN pass 2          published 54   deferred 17
#   DRAIN pass 3          published 59   deferred 12
#   DRAIN pass 4          published 71   deferred  0
#
# needs 5 passes, had 2. And the failure was not a clean abort: 49 crates would be
# PERMANENTLY on crates.io at the new version (you cannot unpublish), with
# `aprender` and `apr-cli` -- the two crates `cargo install aprender` pulls --
# among the 22 that never publish. So `cargo install aprender` would still resolve
# the OLD version while half its dependency set had moved. That is worse than not
# starting, and it is reached through a loud, correct-looking failure.
#
# WHY IT NEEDS MORE THAN ONE ROUND. The TIERS[] numbers do not describe the real
# order: aprender-core is T2 and has non-optional workspace deps on aprender-common
# (T8) and aprender-compute (T6), so T2 cannot publish until T8 has, and everything
# downstream inherits it. 44 strictly-later-tier deps and 30 same-tier deps, 74
# total. Fixing the tiers is the better fix and is 0.70.0 work (#3892); draining
# correctly makes the cascade complete regardless of the tier order.
#
# THE PER-CRATE SAFETY IS UNCHANGED and was verified sound on four independent
# grounds before this loop was written: `cargo publish --locked` with no
# --no-verify builds against the registry so a missing dep version fails the
# verification build; the DEFER branch greps cargo's own
# `candidate versions found which didn't match`; rc=0 WITHOUT a `Published` line
# is also deferred rather than counted as success; and crates.io independently
# rejects an upload whose deps do not resolve. So a wrong order can never leave an
# unresolvable crate on the registry -- the defect was only ever that the cascade
# gave up before finishing.
#
# NO-FORWARD-PROGRESS is the failure condition, not a round count: a round that
# publishes nothing means the remainder can never publish, and THAT is the real
# error. A round cap alone would reintroduce this defect at a larger number.
if [ -n "$DEFERRED" ]; then
  round=0
  while [ -n "$DEFERRED" ]; do
    round=$((round + 1))
    echo ""
    echo "=== DRAIN ROUND $round ==="
    STILL_DEFERRED=""
    for crate in $DEFERRED; do
      publish_crate "$crate" || STILL_DEFERRED="$STILL_DEFERRED $crate"
    done
    # Compare by content, not by count: two crates swapping places is not progress.
    if [ "$(echo $STILL_DEFERRED | tr ' ' '\n' | sort | tr '\n' ' ')" = \
         "$(echo $DEFERRED       | tr ' ' '\n' | sort | tr '\n' ' ')" ]; then
      echo ""
      echo "❌ STUCK after $round drain round(s): no crate published in the last round."
      echo "   The remaining crates can never publish -- each is waiting on another"
      echo "   member of this same set, or on a dependency that is not in TIERS[]."
      echo "   Still deferred:$STILL_DEFERRED"
      echo "   This is a dependency-order defect, not a transient registry delay (#3892)."
      exit 1
    fi
    DEFERRED="$STILL_DEFERRED"
  done
  echo ""
  echo "✅ drained in $round round(s)"
fi

echo ""
echo "=== FINAL VERIFICATION ==="
# Iterates the UNIVERSE, not TIERS[]. Verifying the same list you published is
# circular: a crate missing from TIERS[] was skipped by the publish loop AND by
# the verify loop, so it could not be reported. That is precisely how the three
# facades went unshipped under a green "✅ ALL crates at $TARGET" — the check
# and the omission shared one list. scripts/check_cascade_covers_all_crates.sh
# closes the other half by failing CI when TIERS[] and the universe disagree.
ALL_OK=1
VERIFIED=0
for crate in $(printf '%s\n' "${!EXPECT[@]}" | sort); do
  want=$(expected_version "$crate")
  cur=$(check_version "$crate")
  VERIFIED=$((VERIFIED + 1))
  if [ "$cur" != "$want" ]; then
    echo "  ✗ $crate at $cur (expected $want)"
    ALL_OK=0
  fi
done

if [ $ALL_OK -eq 1 ]; then
  echo "  ✅ ALL $VERIFIED crates at their target version (root $TARGET_VERSION)"
  echo ""
  # POST-PUBLISH SMOKE (#7000). This used to only echo the install command, so
  # nothing ever ran `cargo install aprender@<v>` and a broken release stayed
  # live. Now it runs in a clean container, and a failing smoke yanks THIS
  # run's version (operator ruling 2026-10-25 16:23Z; scripts/post_publish_smoke.sh
  # holds the only yank). Reaching here means a publishing run (--check,
  # --order-check and --rehearse exit earlier), so the live path applies; any
  # other MODE gets --dry-run so it can never yank.
  # Wait (bounded) for the sparse index cargo resolves against to show the root.
  # If it never shows, the smoke is NOT run as a yanking run: the version is not
  # resolvable yet, which says nothing about the release. Report not_measured
  # (rc 3, andon line with the exact rerun command) and exit non-zero.
  idx_try=0
  until version_live aprender "$TARGET_VERSION" || [ "$idx_try" -ge 20 ]; do
    idx_try=$((idx_try + 1)); sleep 15
  done
  if ! version_live aprender "$TARGET_VERSION"; then
    bash "$REPO_ROOT/scripts/post_publish_smoke.sh" --version "$TARGET_VERSION" \
      --train-published "$TARGET_VERSION" \
      --not-measured "sparse index still lacks aprender $TARGET_VERSION after 5 min"
    smoke_rc=$?
    [ "$smoke_rc" -ne 0 ] || smoke_rc=3
    exit "$smoke_rc"
  fi
  SMOKE_FLAGS=""
  case "$MODE" in
    publish|--tier) : ;;
    *) SMOKE_FLAGS="--dry-run"; echo "  post-publish smoke: MODE=$MODE is not a publishing run, calling with --dry-run (no yank possible)" ;;
  esac
  smoke_rc=0
  bash "$REPO_ROOT/scripts/post_publish_smoke.sh" --version "$TARGET_VERSION" \
    --train-published "$TARGET_VERSION" $SMOKE_FLAGS || smoke_rc=$?
  if [ "$smoke_rc" -eq 0 ] && [ -z "$SMOKE_FLAGS" ] && [ -x "$REPO_ROOT/scripts/sync_apr_cookbook.sh" ]; then
    echo "=== Post-Smoke: syncing paiml/apr-cookbook to $TARGET_VERSION ==="
    bash "$REPO_ROOT/scripts/sync_apr_cookbook.sh" "$TARGET_VERSION" --non-blocking || true
  fi
  exit "$smoke_rc"
else
  exit 1
fi
