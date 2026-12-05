#!/usr/bin/env bash
# Case table for the PreToolUse guard that refuses `git reset --hard` in a shared
# checkout directly under /home/noah/src (paiml/aprender#7073).
# Fixtures live in a throwaway tree; @SRC@ and @WT@ are replaced with its paths.
# Each row: expect<TAB>cwd<TAB>command. expect is allow or refuse.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUARD="$HERE/check_reset_hard_guard.sh"

ROOT="$(mktemp -d)"
trap 'rm -rf "${ROOT:?}"' EXIT
SRC="$ROOT/src"
WT="$ROOT/wt"
mkdir -p "$SRC/shared/sub" "$WT/feat"
git -C "$SRC/shared" init -q
git -C "$WT/feat" init -q

fail=0
total=0

check() {
    local expect="$1" cwd="$2" cmd="$3" got rc
    total=$((total + 1))
    rc=0
    RESET_GUARD_SHARED_ROOT="$SRC" bash "$GUARD" --decide "$cwd" "$cmd" >/dev/null 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then got=allow; else got=refuse; fi
    if [ "$got" != "$expect" ]; then
        fail=$((fail + 1))
        printf 'FAIL expect=%s got=%s cwd=%s cmd=%s\n' "$expect" "$got" "$cwd" "$cmd"
    fi
}

sub() { printf '%s' "${1//@SRC@/$SRC}" | sed "s#@WT@#$WT#g"; }

while IFS=$'\t' read -r expect cwd cmd; do
    [ -z "${expect:-}" ] && continue
    case "$expect" in \#*) continue ;; esac
    check "$expect" "$(sub "$cwd")" "$(sub "$cmd")"
done <<'TABLE'
refuse	@SRC@/shared	git reset --hard
refuse	@SRC@/shared/sub	git reset --hard HEAD~1
allow	@WT@/feat	git reset --hard
refuse	@WT@/feat	git -C @SRC@/shared reset --hard
refuse	@WT@/feat	cd @SRC@/shared && git reset --hard
refuse	@WT@/feat	cd @SRC@/shared; git reset --hard
allow	@SRC@/shared	cd @WT@/feat && git reset --hard
allow	@SRC@/shared	git -C @WT@/feat reset --hard
refuse	@SRC@/shared	git -C . reset --hard
refuse	@WT@/feat	git -C ../../src/shared reset --hard
refuse	@WT@/feat	cd "@SRC@/shared" && git reset --hard
allow	@SRC@/shared	git reset --soft HEAD~1
allow	@SRC@/shared	git status && git log -1
allow	@WT@/feat	echo "git reset --hard is refused in shared checkouts"
allow	@WT@/feat	git reset --hard && cd @SRC@/shared && git status
refuse	@WT@/feat	(cd @SRC@/shared && git reset --hard)
refuse	@WT@/feat	bash -c "git -C @SRC@/shared reset --hard"
refuse	@WT@/feat	cd $HOME/x && git reset --hard
refuse	@WT@/feat	git -C @SRC@/shared/sub reset --hard
allow	@WT@/feat	git -c user.name=x reset --hard
TABLE

# Stdin mode: the hook receives the Claude Code PreToolUse JSON on stdin.
total=$((total + 1))
json_in() { printf '{"tool_name":"Bash","tool_input":{"command":"%s"},"cwd":"%s"}' "$1" "$2"; }
rc=0
json_in 'git reset --hard' "$SRC/shared" | RESET_GUARD_SHARED_ROOT="$SRC" bash "$GUARD" >/dev/null 2>&1 || rc=$?
[ "$rc" -eq 2 ] || { fail=$((fail + 1)); echo "FAIL stdin refuse rc=$rc"; }
rc=0
json_in 'git reset --hard' "$WT/feat" | RESET_GUARD_SHARED_ROOT="$SRC" bash "$GUARD" >/dev/null 2>&1 || rc=$?
[ "$rc" -eq 0 ] || { fail=$((fail + 1)); echo "FAIL stdin allow rc=$rc"; }

echo "reset-hard guard: $((total - fail))/$total passed"
[ "$fail" -eq 0 ]
