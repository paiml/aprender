#!/usr/bin/env bash
# PreToolUse hook (paiml/aprender#7073): refuse `git reset --hard` when the effective
# repo is a shared checkout directly under $RESET_GUARD_SHARED_ROOT (default /home/noah/src).
# Exit 0 = allow, 2 = refuse (reason on stderr; Claude Code shows it and blocks the call).
#   hook mode:  PreToolUse JSON on stdin
#   test mode:  --decide <absolute-cwd> <command>
# Fail-closed: a repo that cannot be resolved statically (cd/-C with a $ expansion,
# subshells, eval, bash -c) is refused when the command is a reset --hard.
set -uo pipefail

BT=$'\x60'
SHARED_ROOT="$(realpath -m -- "${RESET_GUARD_SHARED_ROOT:-/home/noah/src}")"

# resolve <base> <target>: absolute path, or UNKNOWN when it cannot be known statically.
resolve() {
    local base="$1" t="$2"
    if [ "$base" = UNKNOWN ] || [ "$t" = - ]; then echo UNKNOWN; return; fi
    case "$t" in *'$'* | *"$BT"*) echo UNKNOWN; return ;; esac
    t="${t/#\~/$HOME}"
    case "$t" in /*) ;; *) t="$base/$t" ;; esac
    realpath -m -- "$t"
}

# is_shared <dir>: 0 when the git toplevel of dir is a direct child of SHARED_ROOT,
# or when dir is UNKNOWN.
is_shared() {
    local top
    [ "$1" = UNKNOWN ] && return 0
    top="$(git -C "$1" rev-parse --show-toplevel 2>/dev/null)" || return 1
    [ -n "$top" ] || return 1
    [[ "$top" == "$SHARED_ROOT"/* ]] || return 1
    [[ "${top#"$SHARED_ROOT"/}" != */* ]]
}

# decide <cwd> <command>: 0 allow, 2 refuse.
decide() {
    local cwd="$1" cmd="$2" dir gdir seg i j
    local -a segs words
    [[ "$cmd" == *reset* && "$cmd" == *--hard* ]] || return 0
    if [[ "$cmd" == *'('* || "$cmd" == *"$BT"* || "$cmd" == *eval* || "$cmd" =~ (bash|sh|zsh)[[:space:]]+-c ]]; then
        echo "refuse: reset --hard inside a subshell/eval/-c cannot be resolved to a repo; run it directly" >&2
        return 2
    fi
    dir="$cwd"
    mapfile -t segs <<< "${cmd//[;&|]/$'\n'}"
    for seg in "${segs[@]}"; do
        seg="${seg//\"/}"
        seg="${seg//\'/}"
        read -ra words <<< "$seg"
        [ "${#words[@]}" -gt 0 ] || continue
        case "${words[0]}" in
            cd) dir="$(resolve "$dir" "${words[1]:-$HOME}")"; continue ;;
        esac
        for ((i = 0; i < ${#words[@]}; i++)); do
            [ "${words[i]}" = git ] || continue
            gdir="$dir"
            j=$((i + 1))
            while [ "$j" -lt "${#words[@]}" ]; do
                case "${words[j]}" in
                    -C) gdir="$(resolve "$gdir" "${words[j + 1]:-.}")"; j=$((j + 2)) ;;
                    -c) j=$((j + 2)) ;;
                    -*) j=$((j + 1)) ;;
                    *) break ;;
                esac
            done
            [ "${words[j]:-}" = reset ] || continue
            [[ " ${words[*]:j+1} " == *" --hard "* ]] || continue
            if is_shared "$gdir"; then
                echo "refuse: git reset --hard in shared checkout ${gdir} (under ${SHARED_ROOT}); use a worktree under /mnt/nvme-raid0/wt" >&2
                return 2
            fi
        done
    done
    return 0
}

if [ "${1:-}" = --decide ]; then
    decide "$(resolve / "${2:-/}")" "${3:-}"
    exit $?
fi

input="$(cat)"
tool="$(jq -r '.tool_name // empty' <<< "$input")" || { echo "refuse: unreadable hook input" >&2; exit 2; }
[ "$tool" = Bash ] || exit 0
cmd="$(jq -r '.tool_input.command // empty' <<< "$input")" || { echo "refuse: unreadable hook input" >&2; exit 2; }
cwd="$(jq -r '.cwd // empty' <<< "$input")" || { echo "refuse: unreadable hook input" >&2; exit 2; }
[ -n "$cwd" ] || cwd="$PWD"
decide "$(resolve / "$cwd")" "$cmd"
exit $?
