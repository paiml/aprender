#!/usr/bin/env bash
# Single-integrator Lean batch assembler: validates single-commit proof branches
# (0 Rust, fail-closed 0 sorry/admit/sorryAx in Lean, 0 binaries/symlinks,
# ins+del non-Lean cap, >=1 applicable file, no overlap), applies cleanly with
# global EXIT-trap rollback to ORIG_HEAD, and updates shared files once.
set -euo pipefail
die() { printf 'lean_batch_integrate: error: %s\n' "$*" >&2; exit 1; }

_SELF_TEST_TMP=""
_ROLLBACK_WT=""
_ROLLBACK_ORIG=""
_CLEANUP_FILES=()
cleanup() {
  local f rb_wt="${_ROLLBACK_WT:-}" rb_orig="${_ROLLBACK_ORIG:-}" stmp="${_SELF_TEST_TMP:-}"
  local files=("${_CLEANUP_FILES[@]}")
  _ROLLBACK_WT=""; _ROLLBACK_ORIG=""; _SELF_TEST_TMP=""; _CLEANUP_FILES=()
  for f in "${files[@]}"; do [ -n "$f" ] && rm -f -- "$f"; done
  if [ -n "$rb_wt" ] && [ -n "$rb_orig" ]; then
    git -C "$rb_wt" reset -q --hard "$rb_orig" >/dev/null 2>&1 || true
    git -C "$rb_wt" clean -fdq >/dev/null 2>&1 || true
  fi
  if [ -n "$stmp" ] && [ "$stmp" != "/" ]; then rm -rf -- "${stmp:?}"; fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

is_shared_generated() {
  case "$1" in
    crates/aprender-contracts-staging/lean/Axioms.lean|crates/aprender-contracts-staging/lean/ProvableContracts.lean|crates/aprender-contracts-staging/lean/Challenge/*.lean|crates/aprender-contracts-staging/discharge-summary.json|contracts/contracts.nt|contracts/proof-areas.json|contracts/witness/*) return 0 ;;
    *) return 1 ;;
  esac
}

check_no_sorry_token() {
  # Fail-closed across all lines (drains stdin completely to avoid SIGPIPE):
  # exits 0 when clean, 1 when sorry/admit/sorryAx appears anywhere in Lean files
  # so pipe failures under set -o pipefail also fail closed under `if ! ...`.
  awk '/(^|[^A-Za-z0-9_])(sorry|admit|sorryAx)([^A-Za-z0-9_]|$)/ { f=1 } END { exit (f ? 1 : 0) }'
}

assert_no_symlink_components() {
  local wt="$1" path="$2" rem="$2" cur="$1" comp
  while [ -n "$rem" ]; do
    case "$rem" in
      */*) comp="${rem%%/*}"; rem="${rem#*/}" ;;
      *) comp="$rem"; rem="" ;;
    esac
    [ -n "$comp" ] || continue
    cur="$cur/$comp"
    [ ! -L "$cur" ] || die "refusing to traverse or overwrite symlink in path: $path"
  done
}

validate_branch() {
  local wt="$1" branch="$2" max_nl="$3" seen="$4" parent diff_f nl=0 app=0 rec ins del path rest
  parent="$(git -C "$wt" rev-parse --verify "${branch}^^{commit}" 2>/dev/null)" || die "branch has no parent: $branch"
  diff_f="$(mktemp)"; _CLEANUP_FILES+=("$diff_f")
  git -C "$wt" diff --no-renames --numstat -z "$parent" "$branch" -- > "$diff_f"
  while IFS= read -r -d '' rec; do
    ins="${rec%%$'\t'*}"; rest="${rec#*$'\t'}"; del="${rest%%$'\t'*}"; path="${rest#*$'\t'}"
    [ -n "$path" ] || continue
    case "$path" in *$'\n'*) die "newline in path not supported: $branch" ;; esac
    case "/$path/" in
      //*) die "absolute path not allowed: $path ($branch)" ;;
      */../*) die "path traversal not allowed: $path ($branch)" ;;
      */.[Gg][Ii][Tt]/*) die ".git path not allowed: $path ($branch)" ;;
    esac
    case "$path" in *.rs) die "branch $branch modifies Rust file: $path" ;; esac
    is_shared_generated "$path" && continue
    app=$((app + 1))
    if grep -qxF -- "$path" "$seen" </dev/null 2>/dev/null; then die "overlapping non-shared file: $path ($branch)"; fi
    printf '%s\n' "$path" >> "$seen"
    case "$ins" in '-') die "branch $branch contains binary file: $path" ;; esac
    if ! git -C "$wt" ls-tree "$branch" -- ":(literal)$path" | awk '$1=="120000"||$1=="160000"{f=1} END{exit (f ? 1 : 0)}'; then
      die "branch $branch contains symlink/submodule (or ls-tree failed): $path"
    fi
    case "$path" in
      *.lean)
        if git -C "$wt" cat-file -e "${branch}:${path}" 2>/dev/null; then
          if ! git -C "$wt" show "${branch}:${path}" | check_no_sorry_token; then die "branch $branch contains sorry/admit/sorryAx (or read failed) in $path"; fi
        fi ;;
      *)
        case "$ins" in ''|*[!0-9]*) die "non-numeric ins for $path" ;; esac
        case "$del" in ''|*[!0-9]*) die "non-numeric del for $path" ;; esac
        nl=$((nl + ins + del)) ;;
    esac
  done < "$diff_f"
  [ "$app" -gt 0 ] || die "branch $branch has 0 applicable non-shared files"
  [ "$nl" -le "$max_nl" ] || die "branch $branch exceeds non-Lean cap ($nl > $max_nl)"
}

apply_branch() {
  local wt="$1" branch="$2" parent diff_f path b_mode p_mode h_mode out_mode hh ph bh h_type p_type b_type b_f o_f m_f msg
  parent="$(git -C "$wt" rev-parse --verify "${branch}^^{commit}")"
  diff_f="$(mktemp)"; _CLEANUP_FILES+=("$diff_f")
  git -C "$wt" diff --no-renames --name-only -z "$parent" "$branch" -- > "$diff_f"
  while IFS= read -r -d '' path; do
    [ -n "$path" ] || continue
    case "$path" in *$'\n'*) die "newline in path not supported: $branch" ;; esac
    case "/$path/" in
      //*) die "absolute path not allowed: $path ($branch)" ;;
      */../*) die "path traversal not allowed: $path ($branch)" ;;
      */.[Gg][Ii][Tt]/*) die ".git path not allowed: $path ($branch)" ;;
    esac
    is_shared_generated "$path" && continue
    hh=0; ph=0; bh=0
    if h_type="$(git -C "$wt" cat-file -t "HEAD:${path}" 2>/dev/null)"; then
      [ "$h_type" = "blob" ] || die "file/directory conflict on $path ($branch)"
      hh=1
    fi
    if p_type="$(git -C "$wt" cat-file -t "${parent}:${path}" 2>/dev/null)"; then
      [ "$p_type" = "blob" ] || die "file/directory conflict on $path ($branch)"
      ph=1
    fi
    if b_type="$(git -C "$wt" cat-file -t "${branch}:${path}" 2>/dev/null)"; then
      [ "$b_type" = "blob" ] || die "file/directory conflict on $path ($branch)"
      bh=1
    fi
    if [ "$bh" -eq 1 ]; then
      assert_no_symlink_components "$wt" "$path"
      mkdir -p -- "$wt/$(dirname -- "$path")"
      if [ "$hh" -eq 1 ] && [ "$ph" -eq 0 ]; then die "add/add conflict on $path ($branch)"
      elif [ "$hh" -eq 0 ] && [ "$ph" -eq 1 ]; then die "modify/delete conflict on $path ($branch)"
      elif [ "$hh" -eq 1 ] && [ "$ph" -eq 1 ] && ! git -C "$wt" diff --quiet "$parent" HEAD -- ":(literal)$path"; then
        b_f="$(mktemp)"; o_f="$(mktemp)"; m_f="$(mktemp)"; _CLEANUP_FILES+=("$b_f" "$o_f" "$m_f")
        # $wt canonicalized via cd -- && pwd -P; $path validated no leading '/' or '..'
        # bashrs disable-next-line=SEC010
        git -C "$wt" show "${parent}:${path}" > "$b_f"; git -C "$wt" show "${branch}:${path}" > "$o_f"; cp -- "$wt/$path" "$m_f"
        git merge-file -q "$m_f" "$b_f" "$o_f" || die "3-way merge conflict on $path ($branch)"
        # bashrs disable-next-line=SEC010
        mv -f -- "$m_f" "$wt/$path"
      else git -C "$wt" show "${branch}:${path}" > "$wt/$path"; fi
      b_mode="$(git -C "$wt" ls-tree "$branch" -- ":(literal)$path" | awk '{print $1}')"
      out_mode="$b_mode"
      if [ "$hh" -eq 1 ] && [ "$ph" -eq 1 ]; then
        p_mode="$(git -C "$wt" ls-tree "$parent" -- ":(literal)$path" | awk '{print $1}')"
        h_mode="$(git -C "$wt" ls-tree HEAD -- ":(literal)$path" | awk '{print $1}')"
        if [ "$b_mode" != "$p_mode" ] && [ "$h_mode" != "$p_mode" ] && [ "$b_mode" != "$h_mode" ]; then
          die "mode conflict on $path ($branch)"
        elif [ "$b_mode" = "$p_mode" ]; then out_mode="$h_mode"; fi
      fi
      if [ "$out_mode" = "100755" ]; then chmod 0755 -- "$wt/$path"; else chmod 0644 -- "$wt/$path"; fi
      git -C "$wt" add -- ":(literal)$path"
    else
      if [ "$hh" -eq 1 ] && [ "$ph" -eq 1 ] && ! git -C "$wt" diff --quiet "$parent" HEAD -- ":(literal)$path"; then
        die "delete/modify conflict on $path ($branch)"
      fi
      # git rm uses :(literal)$path; $wt canonicalized, $path validated no leading '/' or '..'
      # bashrs disable-next-line=SEC010
      git -C "$wt" rm -q --ignore-unmatch -- ":(literal)$path"
    fi
  done < "$diff_f"
  if ! git -C "$wt" diff --cached --quiet; then
    msg="$(git -C "$wt" log -1 --format=%B "$branch" --)"
    git -C "$wt" -c user.name='paiml-fleet[bot]' -c user.email='342943712+paiml-fleet[bot]@users.noreply.github.com' commit -q -m "$msg"
  fi
}

sync_root_imports() {
  local wt="$1" lean_dir="$1/crates/aprender-contracts-staging/lean" root_file tmp_out
  root_file="$lean_dir/ProvableContracts.lean"; [ -f "$root_file" ] || return 0
  tmp_out="$(mktemp "$lean_dir/.ProvableContracts-XXXXXX.lean")"; _CLEANUP_FILES+=("$tmp_out")
  {
    {
      grep '^import ' "$root_file" | grep -v '^import ProvableContracts\.Theorems\.' || true
      if [ -d "$lean_dir/ProvableContracts/Theorems" ]; then
        find "$lean_dir/ProvableContracts/Theorems" -name '*.lean' -type f | while IFS= read -r f; do
          printf 'import %s\n' "${f#"$lean_dir/"}" | sed 's/\.lean$//' | tr '/' '.'
        done
      fi
    } | LC_ALL=C sort -u
    grep -v '^import ' "$root_file" || true
  } > "$tmp_out"
  chmod 0644 "$tmp_out" && mv -f "$tmp_out" "$root_file"
}

assert_fail() {
  local want="$1" err; shift
  if err="$("$@" 2>&1 >/dev/null)"; then die "self-test: expected failure ($want) but succeeded"; fi
  grep -qF -- "$want" <<< "$err" || die "self-test: expected stderr '$want', got: $err"
}

run_self_test() {
  local wt orig_sha outside
  _SELF_TEST_TMP="$(mktemp -d)"; [ -n "$_SELF_TEST_TMP" ] && [ "$_SELF_TEST_TMP" != "/" ] || die "mktemp failed"
  wt="$_SELF_TEST_TMP/v1..v2/repo"; outside="$_SELF_TEST_TMP/outside"; mkdir -p "$wt" "$outside"
  mkdir -p "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo" "$wt/crates/aprender-contracts-staging/lean/Challenge" "$wt/contracts" "$wt/src"
  printf 'import ProvableContracts.Basic\nimport ProvableContracts.Theorems.Demo.Old\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts.lean"
  printf 'theorem old : True := trivial\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Old.lean"
  printf '#!/bin/sh\necho hi\n' > "$wt/contracts/run.sh"; chmod 0755 "$wt/contracts/run.sh"
  printf 'l1\nl2\nl3\n' > "$wt/contracts/merge.yaml"; printf 'fn main() {}\n' > "$wt/src/lib.rs"; seq 1 12 > "$wt/contracts/del.yaml"
  git -C "$wt" init -q -b main && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m base
  git -C "$wt" checkout -q -b good-b
  printf 'theorem ok : True := trivial\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Good.lean"
  git -C "$wt" rm -q crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Old.lean
  chmod 0644 "$wt/contracts/run.sh"; printf 'id: demo\n' > "$wt/contracts/demo.yaml"
  git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m $'proof(demo): add Good\n\nSigned-off-by: demo <demo@example.com>'
  git -C "$wt" checkout -q -b good-m3 main && printf 'l1\nl2\nl3-branch\n' > "$wt/contracts/merge.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "m3"
  git -C "$wt" checkout -q -b bad-conf main && printf 'l1-branch\nl2\nl3\n' > "$wt/contracts/merge.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "conf"
  git -C "$wt" checkout -q -b bad-pdir main && mkdir -p "$wt/contracts/symdir" && printf 'x\n' > "$wt/contracts/symdir/esc.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "pdir"
  git -C "$wt" checkout -q -b bad-shared main && printf 'theorem ch : False := sorry\n' > "$wt/crates/aprender-contracts-staging/lean/Challenge/demo.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "ch"
  git -C "$wt" checkout -q -b bad-glue main && printf 'theorem t : False := by/- -/sorry\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/G.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "glue"
  git -C "$wt" checkout -q -b bad-chr main && printf 'def q : Char := '\''"'\''\ntheorem t : False := sorry\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/Ch.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "chr"
  git -C "$wt" checkout -q -b bad-raw main && printf 'def s := r#"\\"#\ntheorem t : False := admit\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/R.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "raw"
  git -C "$wt" checkout -q -b bad-interp main && printf 'def s := s!"{(sorryAx _ : Nat)}"\n' > "$wt/crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Demo/I.lean" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "interp"
  git -C "$wt" checkout -q -b bad-rs main && git -C "$wt" mv src/lib.rs src/lib2.rs && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "rs"
  git -C "$wt" checkout -q -b bad-sym main && ln -s /etc/hosts "$wt/contracts/link[a]" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "sym"
  git -C "$wt" checkout -q -b bad-bin main && printf '\x00\x01\x02\x03' > "$wt/contracts/b.bin" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "bin"
  git -C "$wt" checkout -q -b bad-dash main && printf 'x\n' > "$wt/-i" && printf 'fn x(){}\n' > "$wt/src/x.rs" && git -C "$wt" add -- -i src/x.rs && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "dash"
  git -C "$wt" checkout -q -b bad-del main && git -C "$wt" rm -q contracts/del.yaml && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "del"
  git -C "$wt" checkout -q main && ln -s "$outside" "$wt/contracts/symdir" && printf 'l1-main\nl2\nl3\n' > "$wt/contracts/merge.yaml" && chmod 0755 "$wt/contracts/merge.yaml" && git -C "$wt" add . && git -C "$wt" -c user.name=t -c user.email=t@t commit -q -m "main-advance"
  orig_sha="$(git -C "$wt" rev-parse HEAD)"

  assert_fail "requires a value" bash "$0" --worktree
  printf 'good-b\n' > "$_SELF_TEST_TMP/m.txt"
  assert_fail "invalid worktree path" bash "$0" --worktree "" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  assert_fail "invalid worktree path" bash "$0" --worktree "--version" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  assert_fail "not a git worktree" bash "$0" --worktree "$wt/.git" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  assert_fail "git repository root" bash "$0" --worktree "$wt/contracts" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf '# only\n' > "$_SELF_TEST_TMP/e.txt"; assert_fail "0 branches" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/e.txt" --skip-pv
  printf 'bad-rs\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "modifies Rust file" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-glue\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-chr\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-raw\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-interp\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "sorry/admit/sorryAx" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-shared\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "0 applicable non-shared files" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-sym\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "symlink/submodule" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-bin\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "binary file" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-dash\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "modifies Rust file" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  printf 'bad-del\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "exceeds non-Lean cap" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --max-non-lean-lines 5 --skip-pv
  printf 'good-b\nbad-conf\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "3-way merge conflict" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  [ "$(git -C "$wt" rev-parse HEAD)" = "$orig_sha" ] && [ -z "$(git -C "$wt" status --porcelain)" ] || die "self-test: rollback failed after conflict"
  printf 'bad-pdir\n' > "$_SELF_TEST_TMP/m.txt"; assert_fail "symlink in path" bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/m.txt" --skip-pv
  [ ! -e "$outside/esc.yaml" ] || die "self-test: wrote through parent dir symlink"
  printf 'good-b\ngood-m3\n' > "$_SELF_TEST_TMP/g.txt"
  bash "$0" --worktree "$wt" --manifest "$_SELF_TEST_TMP/g.txt" --skip-pv >/dev/null
  grep -qF 'import ProvableContracts.Theorems.Demo.Good' "$wt/crates/aprender-contracts-staging/lean/ProvableContracts.lean" || die "self-test: missing import"
  ! grep -qF 'import ProvableContracts.Theorems.Demo.Old' "$wt/crates/aprender-contracts-staging/lean/ProvableContracts.lean" || die "self-test: dangling import"
  [ ! -x "$wt/contracts/run.sh" ] || die "self-test: mode downgrade dropped"
  [ -x "$wt/contracts/merge.yaml" ] || die "self-test: 3-way merge clobbered HEAD +x mode"
  git -C "$wt" log -2 --format=%B | grep -qF 'Signed-off-by: demo <demo@example.com>' || die "self-test: trailer dropped"
  printf 'lean_batch_integrate: self-test ok (24 checks passed)\n'
}

WORKTREE="." MANIFEST="" MAX_NON_LEAN=180 PV_BIN="${LEAN_DISCHARGE_PV:-pv}" DRY_RUN=0 SKIP_PV=0 SELF_TEST=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --worktree) [ "$#" -ge 2 ] || die "--worktree requires a value"; WORKTREE="$2"; shift 2 ;;
    --manifest) [ "$#" -ge 2 ] || die "--manifest requires a value"; MANIFEST="$2"; shift 2 ;;
    --max-non-lean-lines) [ "$#" -ge 2 ] || die "--max-non-lean-lines requires a value"; MAX_NON_LEAN="$2"; shift 2 ;;
    --pv) [ "$#" -ge 2 ] || die "--pv requires a value"; PV_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-pv) SKIP_PV=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    *) die "unknown argument: $1" ;;
  esac
done
if [ "$SELF_TEST" -eq 1 ]; then run_self_test; exit 0; fi
case "$MAX_NON_LEAN" in ''|*[!0-9]*) die "--max-non-lean-lines must be a non-negative integer: $MAX_NON_LEAN" ;; esac
[ -n "$MANIFEST" ] && [ -f "$MANIFEST" ] && [ -r "$MANIFEST" ] || die "--manifest file is required"
# Canonicalize existing worktree root portably (handles CDPATH, '-', leading '-', and '..' in dir names).
[ -n "$WORKTREE" ] && [ -d "$WORKTREE" ] || die "invalid worktree path: $WORKTREE"
case "$WORKTREE" in /*) _WT_TARGET="$WORKTREE" ;; *) _WT_TARGET="./$WORKTREE" ;; esac
# bashrs disable-next-line=SEC010
_WT_CANON="$(CDPATH='' cd -- "$_WT_TARGET" && pwd -P)" || die "invalid worktree path: $WORKTREE"
WORKTREE="$_WT_CANON"
[ "$(git -C "$WORKTREE" rev-parse --is-inside-work-tree 2>/dev/null || true)" = "true" ] || die "not a git worktree: $WORKTREE"
[ -z "$(git -C "$WORKTREE" rev-parse --show-prefix 2>/dev/null)" ] || die "--worktree must be a git repository root: $WORKTREE"
WT_STATUS="$(git -C "$WORKTREE" status --porcelain)" || die "git status failed in: $WORKTREE"
[ -z "$WT_STATUS" ] || die "worktree is dirty: $WORKTREE"
MANIFEST_CLEAN="$(sed 's/#.*//; s/^[[:space:]]*//; s/[[:space:]]*$//' < "$MANIFEST" | awk 'NF > 0')"
[ -n "$MANIFEST_CLEAN" ] || die "manifest contains 0 branches (anti-vacuity)"
mapfile -t BRANCHES <<< "$MANIFEST_CLEAN"
COMMITS=()
for b in "${BRANCHES[@]}"; do
  case "$b" in -*) die "branch name cannot start with '-': $b" ;; esac
  sha="$(git -C "$WORKTREE" rev-parse --verify --end-of-options "${b}^{commit}" 2>/dev/null)" || die "branch not found: $b"
  COMMITS+=("$sha")
done
SEEN_FILES="$(mktemp)"; _CLEANUP_FILES+=("$SEEN_FILES")
for sha in "${COMMITS[@]}"; do validate_branch "$WORKTREE" "$sha" "$MAX_NON_LEAN" "$SEEN_FILES"; done
if [ "$DRY_RUN" -eq 1 ]; then printf 'lean_batch_integrate: dry-run ok (%d branches validated)\n' "${#COMMITS[@]}"; exit 0; fi
_ROLLBACK_WT="$WORKTREE"; _ROLLBACK_ORIG="$(git -C "$WORKTREE" rev-parse HEAD)"
for sha in "${COMMITS[@]}"; do apply_branch "$WORKTREE" "$sha"; done
sync_root_imports "$WORKTREE"
if [ "$SKIP_PV" -eq 0 ]; then
  # WORKTREE canonicalized via cd -- && pwd -P and verified as git worktree root
  # bashrs disable-next-line=SEC010
  (CDPATH='' cd -- "$WORKTREE" && "$PV_BIN" challenge gen contracts crates/aprender-contracts-staging/lean && "$PV_BIN" discharge gen-axioms crates/aprender-contracts-staging/lean && "$PV_BIN" discharge gate contracts --lower && "$PV_BIN" extract && "$PV_BIN" discharge check --no-lake crates/aprender-contracts-staging/lean && "$PV_BIN" lint contracts/ --severity error)
fi
_ROLLBACK_WT=""; _ROLLBACK_ORIG=""
printf 'lean_batch_integrate: ok (%d branches integrated)\n' "${#BRANCHES[@]}"
