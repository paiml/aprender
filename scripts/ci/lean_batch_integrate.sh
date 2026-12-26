#!/usr/bin/env bash
# Single-integrator Lean batch validator (Piece 1 of 2): validates single-commit
# proof branches (0 Rust, fail-closed 0 sorry/admit/sorryAx in Lean, 0 binaries,
# 0 symlinks/submodules, no .git/traversal paths, ins+del non-Lean cap, >=1
# applicable file, no overlap) using immutable commit SHAs.
set -euo pipefail
die() { printf 'lean_batch_integrate: error: %s\n' "$*" >&2; exit 1; }

_CLEANUP_FILES=()
cleanup() {
  local f files=("${_CLEANUP_FILES[@]}")
  _CLEANUP_FILES=()
  for f in "${files[@]}"; do [ -n "$f" ] && rm -f -- "$f"; done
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

WORKTREE="." MANIFEST="" MAX_NON_LEAN=180 DRY_RUN=0 SELF_TEST=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --worktree) [ "$#" -ge 2 ] || die "--worktree requires a value"; WORKTREE="$2"; shift 2 ;;
    --manifest) [ "$#" -ge 2 ] || die "--manifest requires a value"; MANIFEST="$2"; shift 2 ;;
    --max-non-lean-lines) [ "$#" -ge 2 ] || die "--max-non-lean-lines requires a value"; MAX_NON_LEAN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    *) die "unknown argument: $1" ;;
  esac
done
if [ "$SELF_TEST" -eq 1 ]; then
  _SELF_REAL="$(readlink -f -- "$0")" || die "cannot resolve script path: $0"
  _SELF_DIR="${_SELF_REAL%/*}"
  exec bash -- "${_SELF_DIR%/*}/tests/lean_batch_integrate_test.sh" "$_SELF_REAL"
fi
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
die "apply mode lands in follow-up PR; pass --dry-run to validate"
