#!/usr/bin/env bash
# Case table for the PreToolUse guard that refuses `git reset --hard` unless the repo it
# runs in is positively resolved as NOT a shared checkout directly under /home/noah/src
# (paiml/aprender#7073). Fixtures live in a throwaway tree; @SRC@ and @WT@ are replaced.
# Each row: expect<TAB>cwd<TAB>command. expect is allow or refuse.
# Exit 2 is the only refusal code; any other non-zero exit is a guard error and fails the row.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUARD="$HERE/check_reset_hard_guard.sh"

ROOT="$(mktemp -d)"
trap 'rm -rf "${ROOT:?}"' EXIT
SRC="$ROOT/src"
WT="$ROOT/wt"
mkdir -p "$SRC/shared/sub" "$SRC/my repo" "$WT/feat"
git -C "$SRC/shared" init -q
git -C "$SRC/my repo" init -q
git -C "$WT/feat" init -q

fail=0
total=0

# classify <rc>: map a guard exit code to allow | refuse | error(rc).
classify() {
    case "$1" in
        0) echo allow ;;
        2) echo refuse ;;
        *) echo "error($1)" ;;
    esac
}

# check <expect> <cwd> <command>: decide mode.
check() {
    local expect="$1" cwd="$2" cmd="$3" got rc=0 err
    total=$((total + 1))
    # stderr is captured: a refusal that is really a guard error (trap rewrites rc to 2) must fail.
    err="$(RESET_GUARD_SHARED_ROOT="$SRC" bash "$GUARD" --decide "$cwd" "$cmd" 2>&1 >/dev/null)" || rc=$?
    got="$(classify "$rc")"
    if [ "$got" != "$expect" ] || [[ "$err" == *"guard error"* ]]; then
        fail=$((fail + 1))
        printf 'FAIL expect=%s got=%s cwd=%s cmd=%s err=%s\n' "$expect" "$got" "$cwd" "$cmd" "$err"
    fi
}

# @D@ stands for a literal dollar sign, so table rows never hold a bare $ (bashrs flags those).
sub() { local s="${1//@SRC@/$SRC}"; s="${s//@WT@/$WT}"; printf '%s' "${s//@D@/\$}"; }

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
refuse	@WT@/feat	echo "git reset --hard is refused in shared checkouts"
allow	@WT@/feat	git reset --hard && cd @SRC@/shared && git status
refuse	@WT@/feat	(cd @SRC@/shared && git reset --hard)
refuse	@WT@/feat	bash -c "git -C @SRC@/shared reset --hard"
refuse	@WT@/feat	cd $HOME/x && git reset --hard
refuse	@WT@/feat	git -C @SRC@/shared/sub reset --hard
allow	@WT@/feat	git -c user.name=x reset --hard
allow	@WT@/feat	git commit -m "fix reset logic"
refuse	@WT@/feat	cd -P @SRC@/shared && git reset --hard
refuse	@WT@/feat	pushd @SRC@/shared && git reset --hard
refuse	@WT@/feat	git --git-dir=@SRC@/shared/.git --work-tree=@SRC@/shared reset --hard
refuse	@WT@/feat	git --git-dir @SRC@/shared/.git reset --hard
refuse	@WT@/feat	git -C@SRC@/shared reset --hard
refuse	@WT@/feat	git -c user.name=x -C @SRC@/shared reset --hard
refuse	@WT@/feat	/usr/bin/git -C @SRC@/shared reset --hard
refuse	@WT@/feat	command git -C @SRC@/shared reset --hard
refuse	@WT@/feat	bash -lc "cd @SRC@/shared && git reset --hard"
refuse	@WT@/feat	sh -e -c "git -C @SRC@/shared reset --hard"
refuse	@SRC@/shared	cd @WT@/feat || git reset --hard
refuse	@SRC@/shared	false && cd @WT@/feat || git reset --hard
refuse	@WT@/feat	cd "@SRC@/my repo" && git reset --hard
refuse	@WT@/feat	cd ~noah/src/shared && git reset --hard
refuse	@WT@/feat	G=git; $G -C @SRC@/shared reset --hard
refuse	@WT@/feat	G=git; $G r$Z --h$Y
refuse	@WT@/feat	echo git reset --hard | sh
refuse	@SRC@/shared	git reset --ha
refuse	@WT@/feat	X='git reset'; eval "$X --hard"
refuse	@SRC@/shared	git r\eset --hard
refuse	@SRC@/shared	git reset --h\ard
refuse	@SRC@/shared	\git r\eset --h\ard
refuse	@SRC@/shared	echo "\"; cd @WT@/feat; \"" && git reset --hard
refuse	@SRC@/shared	false && cd @WT@/feat; git reset --hard
refuse	@SRC@/shared	cd @WT@/feat & git reset --hard
refuse	@SRC@/shared	cd @WT@/feat | git reset --hard
refuse	@SRC@/shared	H=--ha; git reset @D@H
refuse	@SRC@/shared	A=ha; git reset --@D@A
refuse	@WT@/feat	export GIT_DIR=@SRC@/shared/.git GIT_WORK_TREE=@SRC@/shared; git reset --hard
refuse	@WT@/feat	git -c core.worktree=@SRC@/shared reset --hard
refuse	@WT@/feat	git -c "alias.r=reset --hard" r
allow	@SRC@/shared	make reset
allow	@SRC@/shared	cargo test reset_state
allow	@SRC@/shared	cargo test -p x test_reset_hard_guard
TABLE

# Line continuation: a backslash-newline splices two words into `reset`.
nl=$'\n'
check refuse "$SRC/shared" "git res\\${nl}et --ha"

# Stdin mode: the hook receives the Claude Code PreToolUse JSON on stdin.
json_in() { printf '{"tool_name":"Bash","tool_input":{"command":"%s"},"cwd":"%s"}' "$1" "$2"; }
stdin_check() {
    local expect="$1" cwd="$2" cmd="$3" got rc=0
    total=$((total + 1))
    RESET_GUARD_SHARED_ROOT="$SRC" bash "$GUARD" <<< "$(json_in "$cmd" "$cwd")" >/dev/null 2>&1 || rc=$?
    got="$(classify "$rc")"
    if [ "$got" != "$expect" ]; then
        fail=$((fail + 1))
        printf 'FAIL stdin expect=%s got=%s cwd=%s\n' "$expect" "$got" "$cwd"
    fi
}
stdin_check refuse "$SRC/shared" 'git reset --hard'
stdin_check allow "$WT/feat" 'git reset --hard'
# Empty hook input is not a Bash call we can read: it must refuse, not fail open.
total=$((total + 1))
rc=0; bash "$GUARD" </dev/null >/dev/null 2>&1 || rc=$?
if [ "$rc" -ne 2 ]; then fail=$((fail + 1)); echo "FAIL stdin empty input rc=$rc"; fi

echo "reset-hard guard: $((total - fail))/$total passed"
[ "$fail" -eq 0 ]
