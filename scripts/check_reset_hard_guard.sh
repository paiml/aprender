#!/usr/bin/env bash
# PreToolUse hook (paiml/aprender#7073): refuse `git reset --hard` unless the repo it runs in is
# positively resolved as NOT a shared checkout directly under $RESET_GUARD_SHARED_ROOT (default
# /home/noah/src). Exit 0 = allow, 2 = refuse. Hook mode reads PreToolUse JSON on stdin;
# test mode is `--decide <absolute-cwd> <command>`. Fail-closed: any unresolvable case refuses.
#
# Scope: this guards against ACCIDENTS (an agent typing a reset --hard in the wrong checkout).
# It is not a sandbox and does not defend against deliberate obfuscation. Backslash escapes,
# quotes, substitutions, cd chains, GIT_* env and git -c config are refused, not parsed in full.
set -uo pipefail
unset CDPATH GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR
trap 'rc=$?; if [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ]; then echo "refuse: guard error (rc=$rc)" >&2; exit 2; fi' EXIT

BT=$'\x60'
SP=$'\x01'
SAFE=(echo printf true false test '[' ls cat head tail wc pwd date which sleep grep)
LAUNCHERS=(sh bash zsh dash ksh eval source . xargs env command builtin exec sudo time nice nohup timeout setsid stdbuf busybox doas)
SHARED_ROOT=""

refuse() { echo "refuse: $1" >&2; }
in_list() { local w="$1" x; shift; for x in "$@"; do [ "$w" = "$x" ] && return 0; done; return 1; }
# cfg_ok <key=value>: only user.* config is known not to move the repo or its aliases.
cfg_ok() { [[ "$1" == user.* ]]; }

# phys <path>: physical path of an existing directory, or nothing.
phys() { [ -n "$1" ] || return 0; (cd -- "$1" 2>/dev/null && pwd -P) || true; }

# resolve <base> <target>: physical directory, or UNKNOWN when not statically known.
resolve() {
    local base="$1" t="$2" p
    if [ "$base" = UNKNOWN ] || [ -z "$t" ]; then echo UNKNOWN; return; fi
    case "$t" in *'$'* | *"$BT"* | *[\*\?\[]* | '~'[!/]*) echo UNKNOWN; return ;; esac
    case "$t" in '~') t="$HOME" ;; '~/'*) t="$HOME/${t#'~/'}" ;; esac
    case "$t" in /*) ;; *) t="$base/$t" ;; esac
    p="$(phys "$t")"
    if [ -n "$p" ]; then echo "$p"; else echo UNKNOWN; fi
}

# cd_target <base> <cd args...>: the directory cd or pushd would enter.
cd_target() {
    local base="$1" a t="" found=0
    shift
    for a in "$@"; do
        case "$a" in -L | -P | -e | -@ | -n | --) continue ;; esac
        t="$a"; found=1; break
    done
    [ "$found" -eq 1 ] || t="$HOME"
    [ "$t" = - ] && { echo UNKNOWN; return; }
    resolve "$base" "$t"
}

# is_shared <dir>: 0 (refuse) unless dir is a repo whose toplevel is positively NOT shared.
is_shared() {
    local dir="$1" top
    [ "$dir" = UNKNOWN ] && return 0
    [ -n "$SHARED_ROOT" ] || return 0
    top="$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null)" || return 0
    [ -n "$top" ] || return 0
    [ "$top" = "$SHARED_ROOT" ] && return 0
    [[ "$top" == "$SHARED_ROOT"/* ]] || return 1
    [[ "${top#"$SHARED_ROOT"/}" != */* ]]
}

# protect <segment>: REPLY = segment with quotes removed; spaces inside quotes become $SP.
protect() {
    local s="$1" out="" in re_dq='^([^"]*)"([^"]*)"(.*)$' re_sq="^([^']*)'([^']*)'(.*)\$"
    while [[ "$s" =~ $re_dq ]]; do
        in="${BASH_REMATCH[2]}"; out+="${BASH_REMATCH[1]}${in// /$SP}"; s="${BASH_REMATCH[3]}"
    done
    s="$out$s"; out=""
    while [[ "$s" =~ $re_sq ]]; do
        in="${BASH_REMATCH[2]}"; out+="${BASH_REMATCH[1]}${in// /$SP}"; s="${BASH_REMATCH[3]}"
    done
    REPLY="$out$s"
}

# decide <cwd> <command>: 0 allow, 2 refuse.
decide() {
    local cwd="$1" cmd="$2" flat dir seg w0 sub gdir tok a k j rs hard spaced
    local -a segs words
    # flat: quotes, backslashes and newlines removed (a backslash-newline splices two words into
    # one). Used for the fast path and for escape detection. Escapes are refused, not parsed.
    flat="${cmd//[\"\'\\]/}"
    flat="${flat//$'\n'/}"
    if [[ "$flat" != *reset* && "$flat" != *hard* && "$cmd" != *'$'* && "$cmd" != *"$BT"* ]]; then
        return 0
    fi
    if [[ "$cmd" == *[\(\)\{\}]* ]]; then refuse "subshell or group cannot be resolved; run it directly"; return 2; fi
    if [[ "$cmd" == *\\* && "$flat" == *reset* && ( "$flat" == *hard* || "$flat" == *--h* ) ]]; then
        refuse "backslash-escaped reset/hard cannot be parsed positively; run it directly"; return 2
    fi
    # Substitution near git: the subcommand or flags cannot be resolved statically.
    if [[ "$cmd" == *git* && ( "$cmd" == *'$'* || "$cmd" == *"$BT"* ) ]]; then
        refuse "substitution near git cannot be resolved; run it directly"; return 2
    fi
    # GIT_* environment can point git at another repo or worktree.
    if [[ "$flat" == *reset* && "$cmd" == *GIT_* ]]; then
        refuse "GIT_* environment with reset cannot be resolved; run it directly"; return 2
    fi
    dir="$cwd"
    # A cd, pushd or popd joined by anything but && may or may not run before the git command.
    local chain="${cmd//&&/}"
    if [[ "$cmd" =~ (^|[^[:alnum:]_])(cd|pushd|popd)([[:space:]]|$) && ( "$chain" == *[';&|']* || "$chain" == *$'\n'* ) ]]; then
        dir=UNKNOWN
    fi
    mapfile -t segs <<< "${cmd//[;&|]/$'\n'}"
    for seg in "${segs[@]}"; do
        protect "$seg"; seg="$REPLY"
        if [[ "$seg" == *'"'* || "$seg" == *"'"* ]]; then refuse "quoting cannot be resolved; run it directly"; return 2; fi
        read -ra words <<< "$seg"
        [ "${#words[@]}" -gt 0 ] || continue
        words=("${words[@]//$SP/ }")
        w0="${words[0]##*/}"
        case "$w0" in
            cd | pushd) dir="$(cd_target "$dir" "${words[@]:1}")"; continue ;;
            popd) dir=UNKNOWN; continue ;;
        esac
        if [ "$w0" = git ]; then
            gdir="$dir"; j=1
            while [ "$j" -lt "${#words[@]}" ]; do
                tok="${words[j]}"
                case "$tok" in
                    -C) gdir="$(resolve "$gdir" "${words[j + 1]:-}")"; j=$((j + 2)) ;;
                    -C?*) gdir="$(resolve "$gdir" "${tok:2}")"; j=$((j + 1)) ;;
                    -c) cfg_ok "${words[j + 1]:-}" || { refuse "git -c other than user.* cannot be resolved; run it directly"; return 2; }; j=$((j + 2)) ;;
                    -c?*) cfg_ok "${tok:2}" || { refuse "git -c other than user.* cannot be resolved; run it directly"; return 2; }; j=$((j + 1)) ;;
                    -p | -P | --no-pager | --paginate | --no-replace-objects | --bare | --literal-pathspecs | --glob-pathspecs | --noglob-pathspecs | --icase-pathspecs | --no-optional-locks) j=$((j + 1)) ;;
                    -*) gdir=UNKNOWN; j=$((j + 1)) ;;
                    *) break ;;
                esac
            done
            sub="${words[j]:-}"
            if [[ "$sub" == *'$'* || "$sub" == *"$BT"* || "$sub" == *[\*\?\[]* ]]; then refuse "git subcommand is not literal"; return 2; fi
            # Scan every argument: --git-dir/--work-tree take a separate value, and git accepts
            # unambiguous prefixes of --hard.
            rs=0; hard=0
            for ((k = 1; k < ${#words[@]}; k++)); do
                a="${words[k]}"
                case "$a" in
                    reset) rs=1 ;;
                    --h | --ha | --har | --hard) hard=1 ;;
                esac
            done
            if [ "$rs" -eq 1 ] && [ "$hard" -eq 1 ]; then
                for a in "${words[@]:1}"; do
                    if [[ "$a" == *'$'* || "$a" == *"$BT"* ]]; then refuse "reset --hard argument is not literal"; return 2; fi
                done
                if is_shared "$gdir"; then refuse "git reset --hard in shared checkout ($gdir); use a worktree under /mnt/nvme-raid0/wt"; return 2; fi
            fi
            continue
        fi
        for ((k = 1; k < ${#words[@]}; k++)); do
            case "${words[k]##*/}" in cd | pushd | popd) dir=UNKNOWN ;; esac
        done
        spaced="${seg//$SP/ }"
        if [[ " $spaced " =~ [[:space:]/]git[[:space:]] ]]; then refuse "git is not the first word; run it directly"; return 2; fi
        in_list "$w0" "${SAFE[@]}" && continue
        # Only a launcher (sh -c, eval, xargs, ...) or an indirect command word can hide a git
        # invocation. Ordinary tools whose arguments merely contain "reset" or "hard" are allowed.
        if in_list "$w0" "${LAUNCHERS[@]}" || [[ "${words[0]}" == *'$'* || "${words[0]}" == *"$BT"* ]]; then
            refuse "indirect command (launcher or substitution); run the git command directly"; return 2
        fi
    done
    return 0
}

SHARED_ROOT="$(phys "${RESET_GUARD_SHARED_ROOT:-/home/noah/src}")"

if [ "${1:-}" = --decide ]; then
    decide "$(resolve / "${2:-/}")" "${3:-}"
    exit $?
fi

input="$(cat)"
[ -n "$input" ] || { refuse "empty hook input"; exit 2; }
tool="$(jq -r '.tool_name // empty' <<< "$input")" || { refuse "unreadable hook input"; exit 2; }
[ "$tool" = Bash ] || exit 0
cmd="$(jq -r '.tool_input.command // empty' <<< "$input")" || { refuse "unreadable hook input"; exit 2; }
cwd="$(jq -r '.cwd // empty' <<< "$input")" || { refuse "unreadable hook input"; exit 2; }
[ -n "$cwd" ] || cwd="$PWD"
decide "$(resolve / "$cwd")" "$cmd"
exit $?
