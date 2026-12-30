#!/usr/bin/env bash
# Warm-cache Lean discharge runner: transfers a clean git bundle of HEAD into a
# persistent checkout inside a single flock (preserving lean/.lake), runs
# `pv discharge run --leanchecker-threads 4`, and atomically installs a verified
# discharge-summary.json.
set -euo pipefail

die() { printf 'lean_warm_discharge: error: %s\n' "$*" >&2; exit 1; }
sh_quote() { local s="$1" sq="'"; printf "'%s'" "${s//$sq/$sq\\$sq$sq}"; }

_SELF_TEST_TMP=""
BUNDLE=""
STAGE_SUMMARY=""
R_TMP=""
HOST=""
cleanup() {
  local st="${STAGE_SUMMARY:-}" bn="${BUNDLE:-}" rtmp="${R_TMP:-}" stmp="${_SELF_TEST_TMP:-}"
  STAGE_SUMMARY=""; BUNDLE=""; R_TMP=""; _SELF_TEST_TMP=""
  [ -n "$st" ] && rm -f -- "$st"
  [ -n "$bn" ] && rm -f -- "$bn"
  if [ -n "$rtmp" ] && [ -n "${HOST:-}" ]; then
    case "$rtmp" in
      /*) [ "$rtmp" != "/" ] && ssh -o BatchMode=yes -o ConnectTimeout=5 -- "$HOST" "rm -rf -- $(sh_quote "${rtmp:?}")" </dev/null >/dev/null 2>&1 || true ;;
    esac
  fi
  if [ -n "$stmp" ] && [ "$stmp" != "/" ]; then rm -rf -- "${stmp:?}"; fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

guard_remote_dir() {
  local dir="$1" wt_abs="$2" local_mode="$3" home_abs d_abs
  [ -n "$dir" ] || die "--remote-dir (or LEAN_DISCHARGE_DIR) is required"
  case "$dir" in *$'\n'*|*$'\r'*) die "control char in --remote-dir" ;; esac
  case "$dir" in /*) ;; *) die "--remote-dir must be an absolute path: $dir" ;; esac
  case "$dir" in *"//"*|*"/.."*|*"/./"*|*"/."|*"~"*|"/"|*/) die "unsafe --remote-dir: $dir" ;; esac
  home_abs="$(realpath -m "$HOME")"
  if [ "$local_mode" -eq 1 ]; then
    [ ! -L "$dir" ] || die "--remote-dir cannot be a symlink: $dir"
    d_abs="$(realpath -m "$dir")"
    case "$d_abs" in "/"|"$home_abs"|"$wt_abs"|"$wt_abs"/*) die "unsafe local --remote-dir: $d_abs" ;; esac
    case "$home_abs" in "$d_abs"/*) die "unsafe local --remote-dir: ancestor of HOME: $d_abs" ;; esac
    case "$wt_abs" in "$d_abs"/*) die "--remote-dir cannot be ancestor of --worktree: $d_abs" ;; esac
    D_ABS="$d_abs"
  fi
}

validate_summary() {
  local f="$1" want_tree="$2"
  [ -s "$f" ] || die "discharge-summary.json missing or empty: $f"
  command -v jq >/dev/null 2>&1 || die "jq is required to validate discharge-summary.json"
  jq -s -e --arg want "$want_tree" '
    length == 1 and (.[0] |
      type == "object" and .tree_sha == $want and .build_exit == 0 and .lake_exit == 0 and
      .leanchecker_exit == 0 and .axioms_ok == true and .escapes_ok == true and
      (.challenges_closed | type == "string" and test("\\A[1-9][0-9]*/[1-9][0-9]*\\z") and (split("/") | length == 2 and .[0] == .[1]))
    )
  ' "$f" >/dev/null 2>&1 || die "discharge-summary.json failed invariant check (want tree_sha=$want_tree): $f"
  jq -n -e --stream '
    [inputs | select((length == 2 and (.[0] | length) == 1) or (length == 1 and (.[0] | length) == 2)) | .[0] | .[0]]
    | length == (unique | length)
  ' "$f" >/dev/null 2>&1 || die "discharge-summary.json duplicate-key check failed: $f"
}

assert_fail() {
  local want="$1" err; shift
  if err="$("$@" 2>&1 >/dev/null)"; then die "self-test: expected failure ($want) but succeeded"; fi
  grep -qF -- "$want" <<< "$err" || die "self-test: expected stderr '$want', got: $err"
}

mk_fake_pv() {
  local path="$1" body="$2"
  printf '#!/usr/bin/env bash\nset -euo pipefail\ntsha="$(git rev-parse HEAD:crates/aprender-contracts-staging/lean)"\nmkdir -p crates/aprender-contracts-staging\n%s\n' "$body" > "$path"
  chmod 0755 "$path"
}

run_self_test() {
  local wt rem sym pv_ok pv_bad pv_stale pv_dup pv_mdup pv_udup pv_mdoc pv_trunc pv_zero pv_nl sha1 sha2 args_log fl_ready q_in q_out
  unset LEAN_DISCHARGE_HOST LEAN_DISCHARGE_DIR LEAN_DISCHARGE_PV LEAN_DISCHARGE_LOCK LEAN_DISCHARGE_MEM_MAX LEAN_DISCHARGE_CPU_QUOTA
  _SELF_TEST_TMP="$(mktemp -d)"; [ -n "$_SELF_TEST_TMP" ] && [ "$_SELF_TEST_TMP" != "/" ] || die "mktemp failed"
  wt="$_SELF_TEST_TMP/wt"; rem="$_SELF_TEST_TMP/rem"; sym="$_SELF_TEST_TMP/sym"
  args_log="$_SELF_TEST_TMP/pv.args"; fl_ready="$_SELF_TEST_TMP/fl.ready"
  mkdir -p "$wt/crates/aprender-contracts-staging/lean" "$wt/sub" "$rem/crates/aprender-contracts-staging/lean/.lake"
  ln -s "$rem" "$sym"
  printf 'keep-me\n' > "$rem/crates/aprender-contracts-staging/lean/.lake/sentinel"
  printf 'stale\n' > "$rem/stale.ignored"
  printf 'stale.ignored\n' > "$wt/.gitignore"
  printf 'theorem a : True := trivial\n' > "$wt/crates/aprender-contracts-staging/lean/A.lean"
  git -C "$wt" init -q -b main && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m init
  sha1="$(git -C "$wt" rev-parse HEAD:crates/aprender-contracts-staging/lean)"

  pv_ok="$_SELF_TEST_TMP/pv-ok"; pv_bad="$_SELF_TEST_TMP/pv-bad"; pv_stale="$_SELF_TEST_TMP/pv-stale"
  pv_dup="$_SELF_TEST_TMP/pv-dup"; pv_mdup="$_SELF_TEST_TMP/pv-mdup"; pv_udup="$_SELF_TEST_TMP/pv-udup"
  pv_mdoc="$_SELF_TEST_TMP/pv-mdoc"; pv_trunc="$_SELF_TEST_TMP/pv-trunc"; pv_zero="$_SELF_TEST_TMP/pv-zero"; pv_nl="$_SELF_TEST_TMP/pv-nl"
  mk_fake_pv "$pv_ok" "printf '%s\n' \"\$*\" > '$args_log'; printf '{\"tree_sha\":\"%s\",\"build_exit\":0,\"lake_exit\":0,\"leanchecker_exit\":0,\"axioms_ok\":true,\"escapes_ok\":true,\"challenges_closed\":\"3/3\",\"notes\":\"\\\\\"build_exit\\\\\":0\",\"modules\":[{\"build_exit\":1}]}\n' \"\$tsha\" > crates/aprender-contracts-staging/discharge-summary.json"
  mk_fake_pv "$pv_bad" 'printf '\''{"tree_sha":"%s","build_exit":0,"lake_exit":0,"leanchecker_exit":1,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"3/3"}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_stale" 'printf '\''{"tree_sha":"0000000000000000000000000000000000000000","build_exit":0,"lake_exit":0,"leanchecker_exit":0,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"3/3"}\n'\'' > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_dup" 'printf '\''{"tree_sha":"%s","build_exit":1,"build_exit":0,"lake_exit":0,"leanchecker_exit":0,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"3/3"}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_mdup" 'printf '\''{"tree_sha":"%s","build_exit":1,"build_exit"\n:0,"lake_exit":0,"leanchecker_exit":0,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"3/3"}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_udup" 'printf '\''{"tree_sha":"%s","build_exit":1,"\\u0062uild_exit":0,"lake_exit":0,"leanchecker_exit":0,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"3/3"}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_mdoc" 'printf '\''{"error":"fail"}\n{"tree_sha":"%s","build_exit":0,"lake_exit":0,"leanchecker_exit":0,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"3/3"}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_trunc" 'printf '\''{"tree_sha":"%s","build_exit":0,"meta":{"ok":1}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_zero" 'printf '\''{"tree_sha":"%s","build_exit":0,"lake_exit":0,"leanchecker_exit":0,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"0/0"}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'
  mk_fake_pv "$pv_nl" 'printf '\''{"tree_sha":"%s","build_exit":0,"lake_exit":0,"leanchecker_exit":0,"axioms_ok":true,"escapes_ok":true,"challenges_closed":"3\\n3/3\\n3"}\n'\'' "$tsha" > crates/aprender-contracts-staging/discharge-summary.json'

  printf 'dirty\n' > "$wt/untracked"
  assert_fail "worktree is dirty" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  rm -f "$wt/untracked"
  assert_fail "git repository root" bash "$0" --worktree "$wt/sub" --local --remote-dir "$rem" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "pv binary not executable" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$_SELF_TEST_TMP/no-pv" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "--remote-dir (or LEAN_DISCHARGE_DIR) is required" bash "$0" --worktree "$wt" --local --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "unsafe --remote-dir" bash "$0" --worktree "$wt" --local --remote-dir "$sym/" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "cannot be a symlink" bash "$0" --worktree "$wt" --local --remote-dir "$sym" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "ancestor of --worktree" bash "$0" --worktree "$wt" --local --remote-dir "$_SELF_TEST_TMP" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "ancestor of HOME" env HOME="$_SELF_TEST_TMP/fakehome/u" bash "$0" --worktree "$wt" --local --remote-dir "$_SELF_TEST_TMP/fakehome" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "failed invariant check" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_bad" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "failed invariant check" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_stale" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "duplicate-key check failed" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_dup" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "duplicate-key check failed" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_mdup" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "duplicate-key check failed" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_udup" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "failed invariant check" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_mdoc" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "failed invariant check" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_trunc" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "failed invariant check" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_zero" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  assert_fail "failed invariant check" bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_nl" --lock "$_SELF_TEST_TMP/l.lock" --unscoped
  q_in="a'b;\$(echo pwn)"
  q_out="$(sh -c "printf '%s' $(sh_quote "$q_in")")"
  [ "$q_out" = "$q_in" ] || die "self-test: sh_quote broke on single quote: got $q_out"
  flock "$_SELF_TEST_TMP/busy.lock" bash -c 'touch "$1"; sleep 2' _ "$fl_ready" &
  while [ ! -f "$fl_ready" ]; do sleep 0.05; done
  if bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/busy.lock" --unscoped >/dev/null 2>&1; then die "self-test: flock contention not refused"; fi
  [ ! -e "$args_log" ] || die "self-test: pv ran despite flock contention"
  wait

  bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped >/dev/null
  [ -f "$rem/crates/aprender-contracts-staging/lean/.lake/sentinel" ] || die "self-test: .lake/sentinel lost on run 1"
  [ ! -e "$rem/stale.ignored" ] || die "self-test: gitignored stale file not cleaned"
  grep -qF -- "--leanchecker-threads 4" "$args_log" || die "self-test: --leanchecker-threads 4 not passed to pv"
  [ "$(stat -c %a "$wt/crates/aprender-contracts-staging/discharge-summary.json")" = "644" ] || die "self-test: summary mode not 644"
  validate_summary "$wt/crates/aprender-contracts-staging/discharge-summary.json" "$sha1"
  git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m s1
  printf 'theorem b : True := trivial\n' > "$wt/crates/aprender-contracts-staging/lean/B.lean"
  git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m c2
  sha2="$(git -C "$wt" rev-parse HEAD:crates/aprender-contracts-staging/lean)"
  bash "$0" --worktree "$wt" --local --remote-dir "$rem" --pv "$pv_ok" --lock "$_SELF_TEST_TMP/l.lock" --unscoped >/dev/null
  [ -f "$rem/crates/aprender-contracts-staging/lean/.lake/sentinel" ] || die "self-test: .lake/sentinel lost on run 2"
  validate_summary "$wt/crates/aprender-contracts-staging/discharge-summary.json" "$sha2"
  printf 'lean_warm_discharge: self-test ok (23 checks passed)\n'
}

WORKTREE="." HOST="${LEAN_DISCHARGE_HOST:-}" LOCAL_MODE=0 REMOTE_DIR="${LEAN_DISCHARGE_DIR:-}" D_ABS=""
PV_BIN="${LEAN_DISCHARGE_PV:-}" LOCK_FILE="${LEAN_DISCHARGE_LOCK:-}"
MEM_MAX="${LEAN_DISCHARGE_MEM_MAX:-64G}" CPU_QUOTA="${LEAN_DISCHARGE_CPU_QUOTA:-800%}"
UNSCOPED=0 SELF_TEST=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --worktree) [ "$#" -ge 2 ] || die "--worktree requires a value"; WORKTREE="$2"; shift 2 ;;
    --host) [ "$#" -ge 2 ] || die "--host requires a value"; HOST="$2"; shift 2 ;;
    --remote-dir) [ "$#" -ge 2 ] || die "--remote-dir requires a value"; REMOTE_DIR="$2"; shift 2 ;;
    --pv) [ "$#" -ge 2 ] || die "--pv requires a value"; PV_BIN="$2"; shift 2 ;;
    --lock) [ "$#" -ge 2 ] || die "--lock requires a value"; LOCK_FILE="$2"; shift 2 ;;
    --memory-max) [ "$#" -ge 2 ] || die "--memory-max requires a value"; MEM_MAX="$2"; shift 2 ;;
    --cpu-quota) [ "$#" -ge 2 ] || die "--cpu-quota requires a value"; CPU_QUOTA="$2"; shift 2 ;;
    --local) LOCAL_MODE=1; shift ;;
    --unscoped) UNSCOPED=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    *) die "unknown argument: $1" ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then run_self_test; exit 0; fi
[ -n "$PV_BIN" ] || die "--pv (or LEAN_DISCHARGE_PV) is required"
for v in "$PV_BIN" "$LOCK_FILE" "$MEM_MAX" "$CPU_QUOTA"; do
  case "$v" in *$'\n'*|*$'\r'*) die "control char in option value" ;; esac
done
if [ "$LOCAL_MODE" -eq 0 ]; then
  [ -n "$HOST" ] || die "--host (or LEAN_DISCHARGE_HOST) or --local is required"
  case "$HOST" in -*|*$'\n'*|*$'\r'*) die "unsafe --host: $HOST" ;; esac
fi
git -C "$WORKTREE" rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "not a git worktree: $WORKTREE"
WT_ABS="$(realpath "$WORKTREE")"
[ "$WT_ABS" = "$(git -C "$WT_ABS" rev-parse --show-toplevel)" ] || die "--worktree must be a git repository root: $WT_ABS"
[ -z "$(git -C "$WT_ABS" status --porcelain)" ] || die "worktree is dirty; commit or clean first: $WT_ABS"
guard_remote_dir "$REMOTE_DIR" "$WT_ABS" "$LOCAL_MODE"

HEAD_SHA="$(git -C "$WT_ABS" rev-parse HEAD)"
LEAN_TREE_SHA="$(git -C "$WT_ABS" rev-parse 'HEAD:crates/aprender-contracts-staging/lean')"
SUMMARY_REL="crates/aprender-contracts-staging/discharge-summary.json"
BUNDLE="$(mktemp "${TMPDIR:-/tmp}/lean-warm-XXXXXX.bundle")"
mkdir -p "$(dirname "$WT_ABS/$SUMMARY_REL")"
STAGE_SUMMARY="$(mktemp "$(dirname "$WT_ABS/$SUMMARY_REL")/.discharge-summary-XXXXXX.json")"
git -C "$WT_ABS" bundle create "$BUNDLE" HEAD >/dev/null 2>&1

if [ "$LOCAL_MODE" -eq 1 ]; then
  PV_ABS="$(realpath -m "$PV_BIN")"
  [ -f "$PV_ABS" ] && [ -x "$PV_ABS" ] || die "pv binary not executable: $PV_ABS"
  LOCK_EFFECTIVE="${LOCK_FILE:-$HOME/lean-discharge.lock}"
  flock -n "$LOCK_EFFECTIVE" bash -s -- "$D_ABS" "$PV_ABS" "$BUNDLE" "$MEM_MAX" "$CPU_QUOTA" "$UNSCOPED" "$SUMMARY_REL" "$STAGE_SUMMARY" <<'LOC'
{
  set -euo pipefail
  dir="$1" pv="$2" bundle="$3" mem="$4" cpu="$5" unscoped="$6" summary="$7" out="$8"
  mkdir -p "$dir"; [ -d "$dir/.git" ] || git -C "$dir" init -q </dev/null
  git -C "$dir" fetch -q "$bundle" HEAD </dev/null
  git -C "$dir" checkout -q --force --detach FETCH_HEAD </dev/null
  git -C "$dir" clean -fdxq -e crates/aprender-contracts-staging/lean/.lake </dev/null
  rm -f "$dir/$summary"
  if [ "$unscoped" -eq 1 ]; then
    (export PATH="$HOME/.elan/bin:$PATH"; cd "$dir" && "$pv" discharge run --leanchecker-threads 4 crates/aprender-contracts-staging/lean </dev/null)
  else
    systemd-run --user --scope -p "MemoryMax=$mem" -p MemorySwapMax=0 -p "CPUQuota=$cpu" --collect nice -n 10 \
      bash -lc 'export PATH="$HOME/.elan/bin:$PATH"; cd "$1" && "$2" discharge run --leanchecker-threads 4 crates/aprender-contracts-staging/lean' _ "$dir" "$pv" </dev/null
  fi
  cp -- "$dir/$summary" "$out"
}
LOC
else
  r_tmp_raw="$(ssh -o BatchMode=yes -- "$HOST" mktemp -d </dev/null)"
  case "$r_tmp_raw" in /*) ;; *) die "unsafe remote mktemp output: $r_tmp_raw" ;; esac
  case "$r_tmp_raw" in *".."*|*$'\n'*|*$'\r'*|*" "*|"/"|*/) die "unsafe remote mktemp output: $r_tmp_raw" ;; esac
  R_TMP="$r_tmp_raw"
  scp -q -o BatchMode=yes -- "$BUNDLE" "$HOST:$R_TMP/h.bundle" </dev/null
  ssh -o BatchMode=yes -- "$HOST" "bash -s -- $(sh_quote "$REMOTE_DIR") $(sh_quote "$PV_BIN") $(sh_quote "${LOCK_FILE:-__DEFAULT__}") $(sh_quote "$MEM_MAX") $(sh_quote "$CPU_QUOTA") $UNSCOPED $(sh_quote "$SUMMARY_REL") $(sh_quote "$R_TMP")" <<'REM'
{
  set -euo pipefail
  dir="$1" pv="$2" lock="$3" mem="$4" cpu="$5" unscoped="$6" summary="$7" rtmp="$8"
  [ "$lock" != "__DEFAULT__" ] || lock="$HOME/lean-discharge.lock"
  pv="$(realpath -m "$pv")"
  [ -f "$pv" ] && [ -x "$pv" ] || { echo "remote pv not executable: $pv" >&2; exit 1; }
  [ ! -L "$dir" ] || { echo "remote dir is symlink: $dir" >&2; exit 1; }
  d_abs="$(realpath -m "$dir")"; home_abs="$(realpath -m "$HOME")"
  case "$d_abs" in "/"|"$home_abs") echo "unsafe remote dir: $d_abs" >&2; exit 1 ;; esac
  case "$home_abs" in "$d_abs"/*) echo "unsafe remote dir: ancestor of HOME: $d_abs" >&2; exit 1 ;; esac
  flock -n "$lock" bash -s -- "$d_abs" "$pv" "$rtmp/h.bundle" "$mem" "$cpu" "$unscoped" "$summary" "$rtmp/s.json" <<'INNER'
  {
    set -euo pipefail
    dir="$1" pv="$2" bundle="$3" mem="$4" cpu="$5" unscoped="$6" summary="$7" out="$8"
    mkdir -p "$dir"; [ -d "$dir/.git" ] || git -C "$dir" init -q </dev/null
    git -C "$dir" fetch -q "$bundle" HEAD </dev/null
    git -C "$dir" checkout -q --force --detach FETCH_HEAD </dev/null
    git -C "$dir" clean -fdxq -e crates/aprender-contracts-staging/lean/.lake </dev/null
    rm -f "$dir/$summary"
    if [ "$unscoped" -eq 1 ]; then
      (export PATH="$HOME/.elan/bin:$PATH"; cd "$dir" && "$pv" discharge run --leanchecker-threads 4 crates/aprender-contracts-staging/lean </dev/null)
    else
      systemd-run --user --scope -p "MemoryMax=$mem" -p MemorySwapMax=0 -p "CPUQuota=$cpu" --collect nice -n 10 \
        bash -lc 'export PATH="$HOME/.elan/bin:$PATH"; cd "$1" && "$2" discharge run --leanchecker-threads 4 crates/aprender-contracts-staging/lean' _ "$dir" "$pv" </dev/null
    fi
    cp -- "$dir/$summary" "$out"
  }
INNER
}
REM
  scp -q -o BatchMode=yes -- "$HOST:$R_TMP/s.json" "$STAGE_SUMMARY" </dev/null
fi

validate_summary "$STAGE_SUMMARY" "$LEAN_TREE_SHA"
chmod 0644 "$STAGE_SUMMARY"
mv -f "$STAGE_SUMMARY" "$WT_ABS/$SUMMARY_REL"
printf 'lean_warm_discharge: ok HEAD=%s LEAN_TREE=%s summary=%s\n' "$HEAD_SHA" "$LEAN_TREE_SHA" "$WT_ABS/$SUMMARY_REL"
