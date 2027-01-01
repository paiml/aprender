#!/usr/bin/env bash
# models_t1.sh -- the model matrix at T-1, on BOTH required hosts, at the release commit, before any
# tag (#3717; #3712 done_when 3). autopilot.sh's `models` step runs it from the release worktree.
#
# WHY. v0.69.0 reached its publish step with Q4_K models red on CUDA. The ladder receipts were not a
# precondition of the bump and were measured after the tag was public (#3712, #3708). This measures
# the commit that will be tagged, on lambda (here) and gx10 (over the operator-authorized
# lambda->gx10 SSH), in parallel, and judges both receipts with the judge T-4's R7 re-runs.
#
# PER HOST -- the measuring itself is scripts/model_ladder.sh (#3712's side, a frozen interface):
#   1. build `apr --features cuda` (binary-release.yml's command) FROM THE RELEASE COMMIT:
#        lambda  this worktree, into autopilot's CARGO_TARGET_DIR
#        gx10    a detached worktree at the release commit and a PER-RUN target dir,
#                $HOME/.cache/aprender-release/rel-<v>-<run> on gx10, derived there at run time (#3618:
#                no host path is a literal under scripts/release/). Every rel-* (this pid's too) is deleted
#                first, and only under that host's lock (below). NEVER ~/src/aprender/target: a shared
#                cache under an old checkout is how a stale instrument agrees with itself (#3600).
#                A run never reuses another run's dir, so it pays a fresh build every time (#5264).
#   2. prove the binary before measuring: `apr --version` must read "apr <v> (<release sha9>)"
#   3. `choom -n 1000 -- bash scripts/model_ladder.sh --host <id> --out <dir>`: the fleet GPU rule
#      (cop, 2026-09-21, after gx10's 15:56Z global OOM killed 18 CI containers) makes THIS run,
#      never the CI pool, the OOM victim; oom_score_adj is inherited across fork, so every apr the
#      ladder starts is covered. The GPU LOCK is model_ladder.sh's own, per apr call (#3712 row B):
#      this wrapper wraps NOTHING in a flock -- a second flock on the same file here would deadlock
#      the ladder's inner one (cop ruling, one owner). The build runs under neither.
# ONE RUN AT A TIME (#5264): a nightly's gx10 leg once removed a live release window's worktree,
#   because both ran rel-<v> for the same version. Two locks, both refusals (never a wait), neither the
#   GPU lock's file, and neither fd reaches the build or the measurer:
#     here   MODELS_T1_LOCK (default $HOME/.cache/aprender-release/models-t1.lock), taken before the
#            out dir or either host is touched; models_nightly.sh probes the same file before it starts
#            a run, so neither order of the two runs. Held: "MODELS NO-GO: another models_t1.sh
#            holds ...", exit 2.
#     gx10   $HOME/.cache/aprender-release/.lock there, taken before the sweep of every rel-*;
#            held: "MODELS-LEG gx10 ENV: busy ...", so exit 2.
#      The receipt's apr_version must be the line proved in step 2.
#   Both legs pass --cells (#3715 B1): the receipts carry cells[], the unit release-readiness-v1 grades at
#   the readiness step. A leg without it measures rungs only and every owed cell is a violation there.
# THEN scripts/check_model_ladder.sh --version <v> --receipts <out> judges both receipts.
#
# An unreachable host, a failed build, a binary that is not the release, a missing receipt, a red
# cell and a judge DECLINE (exit 2) are each NO-GO. None is a pass, and nothing is retried here.
#
# MEASURE MODE -- env MODELS_T1_MEASURE (from 0.71.0 a release ships on CRUX smoke, the standing
# `ladder.release_policy` in contracts/model-capability-ladder-v1.yaml):
#   unset|ladder  the above, unchanged.
#   crux          the same build + binary proof per leg, then
#                 `choom -n 1000 -- bash scripts/crux_sweep_shards.sh <v> --host <id> --apr <proved apr>
#                  --out <dir> --backend gpu --certification evidence/crux/<v>/prompt-certification.json`.
#                 That certification must be committed at the release commit (prepare_bump carries it
#                 forward), else exit 2 before any leg. Receipts: <out>/<host>-gpu.json (the local leg
#                 sweeps into <out>/lambda-crux/ and copies its receipt up: the sweep's meta/plan files
#                 beside it would be globbed by the judge). Each receipt's .apr.version_line must be the
#                 proved line. The judge runs as `check_model_ladder.sh --version <v> --crux <out>
#                 --cut-commit <sha>` with CRUX_CERT set, and its rc 0 counts only when it printed a
#                 `POLICY: ` or `SCOPED: ` line -- otherwise it judged no CRUX scope and crux mode
#                 measured nothing the release gate reads.
#   anything else exit 2.
#
# usage: [MODELS_T1_MEASURE=ladder|crux] models_t1.sh <version> <release-commit> <out-dir>
# exit:  0 GO on both hosts  ·  1 NO-GO  ·  2 usage/ENV (the caller STOPs on any non-zero)
set -uo pipefail
# Host pair from the tracked conf BESIDE this script (PMAT-7497), parsed as DATA, never sourced: a conf line
# that is not a blank, a #comment or LOCAL_HOST=/REMOTE_HOST=<[a-z0-9][a-z0-9-]*> is refused (exit 2) and never
# run; a key set twice, a missing key, one host for both, a host outside the operator's set (REMOTE_HOST only
# gx10, kfocus or jetson, never lambda) and a machine that is not the host it is named as are refused too (F3:
# a swapped pair run on lambda would measure one box twice). No env names the conf and none prints the pair: a
# caller cannot redirect the gate to another file, and no early exit 0 exists before the judge. The check
# points it elsewhere by running a COPY of this script beside its own conf (check_release_models_t1.sh fixture_build).
mt_conf="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/models_t1_hosts.conf"
[ -f "$mt_conf" ] && [ -s "$mt_conf" ] || { echo "MODELS-LEG config ENV: host config $mt_conf missing or empty"; exit 2; }
LOCAL_HOST="" REMOTE_HOST="" # an inherited value must not survive a conf that omits it
while IFS= read -r mt_line || [ -n "$mt_line" ]; do
    case $mt_line in ''|'#'*) continue ;; esac
    case $mt_line in
        LOCAL_HOST=*) mt_k=LOCAL_HOST ;;
        REMOTE_HOST=*) mt_k=REMOTE_HOST ;;
        *) echo "MODELS-LEG config ENV: $mt_conf has a line that is not LOCAL_HOST=/REMOTE_HOST=: refused, not run"; exit 2 ;;
    esac
    mt_v=${mt_line#*=}
    # no leading dash: the value reaches ssh as its host argument, where -x is an option
    [[ $mt_v =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "MODELS-LEG config ENV: $mt_k value does not match ^[a-z0-9][a-z0-9-]*\$"; exit 2; }
    [ -z "${!mt_k}" ] || { echo "MODELS-LEG config ENV: $mt_k set twice in $mt_conf"; exit 2; }
    printf -v "$mt_k" '%s' "$mt_v"
done < "$mt_conf"
[ -n "$LOCAL_HOST" ] && [ -n "$REMOTE_HOST" ] || { echo "MODELS-LEG config ENV: $mt_conf must set LOCAL_HOST and REMOTE_HOST"; exit 2; }
[ "$LOCAL_HOST" != "$REMOTE_HOST" ] || { echo "MODELS-LEG config ENV: LOCAL_HOST == REMOTE_HOST ($LOCAL_HOST): one host judged twice is never GO"; exit 2; }
# Operator 2026-11-27 (#7498): crux and whisper run only on gx10, kfocus and jetson. The remote is one of them;
# LOCAL_HOST may still be lambda, the host the 0.76 release runs this script on, until the conf moves it.
case $LOCAL_HOST in lambda|gx10|kfocus|jetson) ;; *) echo "MODELS-LEG config ENV: LOCAL_HOST=$LOCAL_HOST is not one of lambda gx10 kfocus jetson"; exit 2 ;; esac
case $REMOTE_HOST in gx10|kfocus|jetson) ;; *) echo "MODELS-LEG config ENV: REMOTE_HOST=$REMOTE_HOST is not one of gx10 kfocus jetson (lambda is never the remote)"; exit 2 ;; esac
# A fresh `cargo build --release -p apr-cli --bin apr --features cuda --locked` target, in KiB: the
# gx10 leg REFUSES up front, as ENV, when its filesystem has less free (after the sweep; the run's
# own dir is always new, so nothing in it counts). Half-building on a 97-99% disk fails later and
# worse. MEASURED 2026-09-21 on lambda (x86_64) at 629143eeb: a fresh target is 5,285,126,283 bytes
# (5,161,257 KiB, 244 s) and the worktree checkout 363,372 KiB, so 5,524,629 KiB. gx10 is aarch64 and
# was not measured; re-measure when the tree grows. MODELS_T1_NEED_KIB overrides it (the seam
# scripts/check_release_models_t1.sh uses to drive both sides of the refusal).
NEED_KIB=${MODELS_T1_NEED_KIB:-5524629}

# mt_receipt_fields RECEIPT -> "<apr_version>\t<executed>\t<red>" ('-' for a missing key), or
# "UNREADABLE\t-\t-". jq, not python3 (#4352); the values print as python's str() did, except a
# list/object value prints as JSON, not a python repr (display only: it never equals $want).
mt_receipt_fields() {
    # python read the file as locale UTF-8, so a BOM made it UNREADABLE; jq would skip it
    { [ -f "$1" ] && [ -r "$1" ] && [ "$(head -c 3 -- "$1")" != $'\xef\xbb\xbf' ] \
        && jq -rs 'if length != 1 then "UNREADABLE\t-\t-" else .[0] | if type != "object" then empty else
            . as $d | ["apr_version", "executed", "red"]
            | map(. as $k | if ($d | has($k)) | not then "-" else $d[$k]
                  | if type == "string" then . elif . == null then "None" elif . == true then "True"
                    elif . == false then "False" else tojson end end)
            | join("\t") end end' -- "$1" 2>/dev/null; } || printf 'UNREADABLE\t-\t-\n'
}

# mt_crux_fields RECEIPT -> "<apr.version_line>\t<summary.cells>\t<summary.RED>" for a
# crux-inference-receipt/v1, printed as mt_receipt_fields prints ('-' for a missing key), or
# "UNREADABLE\t-\t-". Same BOM rule.
mt_crux_fields() {
    { [ -f "$1" ] && [ -r "$1" ] && [ "$(head -c 3 -- "$1")" != $'\xef\xbb\xbf' ] \
        && jq -rs 'if length != 1 then "UNREADABLE\t-\t-" else .[0] | if type != "object" then empty else
            [(.apr | if type == "object" and has("version_line") then .version_line else "-" end),
             (.summary | if type == "object" and has("cells") then .cells else "-" end),
             (.summary | if type == "object" and has("RED") then .RED else "-" end)]
            | map(if type == "string" then . elif . == null then "None" elif . == true then "True"
                  elif . == false then "False" else tojson end)
            | join("\t") end end' -- "$1" 2>/dev/null; } || printf 'UNREADABLE\t-\t-\n'
}

# mt_fetch_commit REPO VER SHA -> rc 0 when SHA is in REPO after fetching origin main and, when it
# exists, origin release/VER. A patch release's commit is on its release branch, not on main, so a
# fetch of main alone left the remote leg FETCH-FAILED on every release cut from a release branch.
# Defined here and sent ahead of the remote leg with `declare -f`, so the self-test runs the same code.
mt_fetch_commit() {
    git -C "$1" fetch -q origin main || return 1
    git -C "$1" fetch -q origin "+refs/heads/release/$2:refs/remotes/origin/release/$2" 2> /dev/null || true
    git -C "$1" cat-file -e "$3^{commit}" 2> /dev/null
}

# mt_version_is LINE VER SHA -> rc 0 when LINE is exactly "apr VER (<h>)" and <h>, 7 to 40 hex digits,
# is a prefix of the full SHA. build.rs embeds `git rev-parse --short HEAD`, whose length git picks and
# grows with the object count (9 until 0.71.2, 10 there); a fixed --short=9 string compared exactly
# refused the release's own binary as NOT-THE-RELEASE (#5256). deep_bins_smoke.sh binds the same way.
# Sent ahead of the remote leg with `declare -f`, like mt_fetch_commit.
mt_version_is() {
    local h
    case $1 in "apr $2 ("*")") ;; *) return 1 ;; esac
    h=${1#"apr $2 ("}; h=${h%")"}
    [[ $h =~ ^[0-9a-f]{7,40}$ ]] || return 1
    case $3 in "$h"*) return 0 ;; *) return 1 ;; esac
}

# mt_host_id HOSTNAME -> the host id a box answers to, the mapping model_ladder.sh's host_id uses (gx10*) plus ANCHORED names (gx10* and the kfocus-*, jetson-* prefixes are prefix matches)
# (no substring globs: lambda-old is not lambda); anything else is its own name. Sent ahead of the remote leg with `declare -f`.
mt_host_id() {
    case $1 in
        gx10*) printf 'gx10' ;;
        lambda|noah-Lambda-Vector) printf 'lambda' ;;
        kfocus|kfocus-*) printf 'kfocus' ;;
        jetson|jetson-*) printf 'jetson' ;;
        *) printf '%s' "$1" ;;
    esac
}

# mt_run_detached CMD [ARGS...] -> run an external CMD in a new session (detached from
# /dev/tty) with stdin from /dev/null, forwarding INT/TERM/HUP to the detached process
# group so Ctrl-C, CI timeout, or supervisor kill never orphans the workload.
# Preserves SIG_IGN dispositions on return (custom caller traps are reset to default).
mt_run_detached() {
    if command -v setsid > /dev/null 2>&1; then
        local cpid="" rc=0 had_m=0 prev_term prev_int prev_hup
        case "$-" in *m*) had_m=1; set +m ;; esac
        prev_term=$(trap -p TERM)
        prev_int=$(trap -p INT)
        prev_hup=$(trap -p HUP)
        trap 'if [ -n "$cpid" ]; then kill -TERM -- "-$cpid" 2>/dev/null || kill -TERM "$cpid" 2>/dev/null || true; wait "$cpid" 2>/dev/null || true; fi; exit 143' TERM
        trap 'if [ -n "$cpid" ]; then kill -TERM -- "-$cpid" 2>/dev/null || kill -TERM "$cpid" 2>/dev/null || true; wait "$cpid" 2>/dev/null || true; fi; exit 130' INT
        trap 'if [ -n "$cpid" ]; then kill -HUP -- "-$cpid" 2>/dev/null || kill -HUP "$cpid" 2>/dev/null || true; wait "$cpid" 2>/dev/null || true; fi; exit 129' HUP
        setsid -- "$@" < /dev/null &
        cpid=$!
        wait "$cpid" || rc=$?
        if [ "$prev_term" = "trap -- '' SIGTERM" ]; then trap '' TERM; else trap - TERM; fi
        if [ "$prev_int" = "trap -- '' SIGINT" ]; then trap '' INT; else trap - INT; fi
        if [ "$prev_hup" = "trap -- '' SIGHUP" ]; then trap '' HUP; else trap - HUP; fi
        [ "$had_m" -eq 1 ] && set -m || true
        return "$rc"
    else
        "$@" < /dev/null
    fi
}

mt_self_test() {
    local d fail=0 want got
    d=$(mktemp -d -p "${RUNNER_TEMP:-${TMPDIR:-/tmp}}") || return 2
    while IFS='~' read -r want got; do
        printf '%s' "$got" > "$d/r.json"
        got=$(mt_receipt_fields "$d/r.json" | tr '\t' '|')
        if [ "$got" = "$want" ]; then echo "  ok   receipt -> $want"; else echo "  FAIL receipt: wanted $want, got $got"; fail=1; fi
    done <<'EOF'
apr 1.0.0 (abc)|3|0~{"apr_version":"apr 1.0.0 (abc)","executed":3,"red":0}
apr 1.0.0 (abc)|-|-~{"apr_version":"apr 1.0.0 (abc)"}
None|True|False~{"apr_version":null,"executed":true,"red":false}
UNREADABLE|-|-~not json
UNREADABLE|-|-~
UNREADABLE|-|-~{} {}
EOF
    printf '\xef\xbb\xbf{"apr_version":"apr 1.0.0 (abc)"}' > "$d/r.json"
    got=$(mt_receipt_fields "$d/r.json" | tr '\t' '|')
    if [ "$got" = "UNREADABLE|-|-" ]; then echo "  ok   a BOM-prefixed receipt is UNREADABLE, as python read it"; else echo "  FAIL BOM receipt gave '$got'"; fail=1; fi
    got=$(mt_receipt_fields "$d/absent.json" | tr '\t' '|')
    if [ "$got" = "UNREADABLE|-|-" ]; then echo "  ok   a missing receipt is UNREADABLE, once"; else echo "  FAIL missing receipt gave '$got'"; fail=1; fi
    while IFS='~' read -r want got; do
        printf '%s' "$got" > "$d/c.json"
        got=$(mt_crux_fields "$d/c.json" | tr '\t' '|')
        if [ "$got" = "$want" ]; then echo "  ok   crux receipt -> $want"; else echo "  FAIL crux receipt: wanted $want, got $got"; fail=1; fi
    done <<'EOF'
apr 1.0.0 (abc)|12|0~{"apr":{"version_line":"apr 1.0.0 (abc)"},"summary":{"cells":12,"RED":0,"verdict":"GREEN"}}
apr 1.0.0 (abc)|-|-~{"apr":{"version_line":"apr 1.0.0 (abc)"}}
-|4|1~{"apr":"apr 1.0.0 (abc)","summary":{"cells":4,"RED":1}}
None|-|-~{"apr":{"version_line":null},"summary":[]}
UNREADABLE|-|-~not json
UNREADABLE|-|-~
UNREADABLE|-|-~{} {}
EOF
    printf '\xef\xbb\xbf{"apr":{"version_line":"apr 1.0.0 (abc)"}}' > "$d/c.json"
    got=$(mt_crux_fields "$d/c.json" | tr '\t' '|')
    if [ "$got" = "UNREADABLE|-|-" ]; then echo "  ok   a BOM-prefixed crux receipt is UNREADABLE"; else echo "  FAIL BOM crux receipt gave '$got'"; fail=1; fi
    # mt_version_is: the binary's `apr --version` line against the release (#5256). F is a full sha;
    # git's auto --short grew to 10 at 0.71.2, so 9, 10 and 12 must all bind, and nothing else may.
    local F=42b9873da7c1e0f3a6b5d4c3b2a1f0e9d8c7b6a5
    while IFS='~' read -r want line what; do
        [ -n "$want" ] || continue
        if mt_version_is "$line" 9.9.9 "$F"; then got=match; else got=refused; fi
        if [ "$got" = "$want" ]; then echo "  ok   version: $what -> $want"; else echo "  FAIL version: $what wanted $want, got $got"; fail=1; fi
    done <<VERSION
match~apr 9.9.9 (42b9873da)~a 9-char sha, the old fixed length
match~apr 9.9.9 (42b9873da7)~a 10-char sha, git's auto length at 0.71.2
match~apr 9.9.9 (42b9873da7c1)~a 12-char sha
match~apr 9.9.9 ($F)~the full sha
match~apr 9.9.9 (42b9873)~a 7-char sha, git's floor
match~apr 9.9.9 (42b9873d)~an 8-char sha
refused~apr 9.9.9 (42b987)~a 6-char sha, below git's floor
refused~apr 9.9.9 (42b9873da8)~a 10-char sha that diverges at its last char
refused~apr 9.9.9 (52b9873da7)~a 10-char sha of another commit
refused~apr 9.9.8 (42b9873da7)~the right sha, the wrong version
refused~apr 9.9.90 (42b9873da7)~a version with 9.9.9 as its prefix
refused~apr 9.9.9 (42B9873DA7)~an upper-case sha (build.rs prints lower case)
refused~apr 9.9.9 (42b9873da7) dirty~trailing text after the sha
refused~apr 9.9.9 (42b9873da7~no closing paren
refused~apr 9.9.9 ()~an empty sha
refused~ apr 9.9.9 (42b9873da7)~leading space
refused~~an empty line (no binary, or --version failed)
VERSION
    # mt_host_id: the hostnames of the boxes the conf may name map to their ids; nothing else does (PMAT-7497)
    while IFS='~' read -r want line; do
        got=$(mt_host_id "$line")
        if [ "$got" = "$want" ]; then echo "  ok   host id: '$line' -> '$want'"; else echo "  FAIL host id: '$line' wanted '$want', got '$got'"; fail=1; fi
    done <<'HOSTID'
gx10~gx10-a5b5
lambda~noah-Lambda-Vector
lambda~lambda
lambda-old~lambda-old
not-lambda-box~not-lambda-box
kfocus~kfocus
lambda-labs~lambda-labs
kfocus~kfocus-ir14
jetson~jetson-orin
intel~intel
x-gx10~x-gx10
~
HOSTID
    # mt_fetch_commit against a local origin: a commit on main or on release/VER is found, one on
    # another branch or on the release branch of another version is not
    local o="$d/origin" c n=0 which sha s_main s_rel s_other
    # hermetic: no global or system git config and no template (GIT_TEMPLATE_DIR, init.templateDir):
    # a template hook or a url rewrite would change the cases
    local -x GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TEMPLATE_DIR="$d/no-template"
    mkdir -p "$GIT_TEMPLATE_DIR" || return 2
    local -a g=(git -c user.name=t -c user.email=t@t -c init.defaultBranch=main -c init.templateDir=)
    if "${g[@]}" init -q "$o" && "${g[@]}" -C "$o" commit -q --allow-empty -m m && s_main=$(git -C "$o" rev-parse HEAD) \
        && "${g[@]}" -C "$o" checkout -q -b release/9.9.9 && "${g[@]}" -C "$o" commit -q --allow-empty -m r \
        && s_rel=$(git -C "$o" rev-parse HEAD) && "${g[@]}" -C "$o" checkout -q -b other main \
        && "${g[@]}" -C "$o" commit -q --allow-empty -m x && s_other=$(git -C "$o" rev-parse HEAD) \
        && "${g[@]}" -C "$o" checkout -q main; then
        while IFS='~' read -r want ver which what; do
            case "$which" in main) sha="$s_main" ;; rel) sha="$s_rel" ;; *) sha="$s_other" ;; esac
            # a fresh clone of main per case, so a fetch in one case cannot satisfy the next
            n=$((n + 1)); c="$d/clone-$n"
            git clone -q --single-branch -b main "file://$o" "$c" 2> /dev/null || { echo "  FAIL fetch: clone"; fail=1; continue; }
            if mt_fetch_commit "$c" "$ver" "$sha"; then got=found; else got=refused; fi
            if [ "$got" = "$want" ]; then echo "  ok   fetch: $what -> $want"; else echo "  FAIL fetch: $what wanted $want, got $got"; fail=1; fi
        done <<'FETCH'
found~9.9.9~main~a commit on main
found~9.9.9~rel~a commit on release/9.9.9
refused~9.9.8~rel~a commit on the release branch of another version
refused~9.9.9~other~a commit on neither
FETCH
    else
        echo "  FAIL fetch: could not build the local origin"; fail=1
    fi
    # mt_run_detached: captures stdout, propagates non-zero rc, detaches /dev/tty + stdin,
    # and forwards SIGTERM to the detached process group without leaving orphans.
    got=$(mt_run_detached /usr/bin/env printf 'detached-ok')
    if [ "$got" = "detached-ok" ]; then echo "  ok   detached: stdout captured"; else echo "  FAIL detached: got '$got'"; fail=1; fi
    if mt_run_detached /usr/bin/env false; then echo "  FAIL detached: non-zero rc swallowed"; fail=1; else echo "  ok   detached: non-zero rc propagated"; fi
    if command -v setsid > /dev/null 2>&1; then
        if mt_run_detached sh -c 'exec < /dev/tty' 2>/dev/null; then
            echo "  FAIL detached: /dev/tty still reachable"; fail=1
        else
            echo "  ok   detached: /dev/tty detached"
        fi
        got=$(printf 'leaked' | mt_run_detached cat)
        if [ -z "$got" ]; then echo "  ok   detached: stdin is EOF"; else echo "  FAIL detached: stdin not EOF ('$got')"; fail=1; fi
        # SIGTERM tears down detached grandchild (proves process-group delivery, not single-PID)
        mt_run_detached sh -c 'sleep 30 & echo $! > "$1"; wait' _ "$d/gpid" &
        local p=$! spid="" i
        for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
            [ -s "$d/gpid" ] && break
            sleep 0.1
        done
        if [ -s "$d/gpid" ]; then
            spid=$(cat "$d/gpid")
            kill -TERM "$p" 2>/dev/null || true
            for i in $(seq 1 30); do
                kill -0 "$p" 2>/dev/null || break
                sleep 0.1
            done
            if kill -0 "$p" 2>/dev/null; then
                echo "  FAIL detached: SIGTERM supervisor hung past 3s"; fail=1
                kill -9 "$p" 2>/dev/null || true
                kill -9 -- "-$spid" 2>/dev/null || kill -9 "$spid" 2>/dev/null || true
                wait "$p" 2>/dev/null || true
            else
                wait "$p" 2>/dev/null || true
                sleep 0.2
                if kill -0 "$spid" 2>/dev/null; then
                    echo "  FAIL detached: SIGTERM left orphan grandchild pid $spid"; fail=1
                    kill -9 -- "-$spid" 2>/dev/null || kill -9 "$spid" 2>/dev/null || true
                else
                    echo "  ok   detached: SIGTERM tore down detached grandchild"
                fi
            fi
        else
            echo "  FAIL detached: grandchild pid file never appeared"; fail=1
            kill -TERM "$p" 2>/dev/null || true
            wait "$p" 2>/dev/null || true
        fi
        # SIGINT tears down detached grandchild (forwards TERM since async child inherits SIG_IGN for INT)
        if env --default-signal=INT true 2>/dev/null; then
            env --default-signal=INT "${BASH:-bash}" -c "$(declare -f mt_run_detached); mt_run_detached sh -c 'sleep 30 & echo \$! > \"\$1\"; wait' _ \"\$1\"" _ "$d/ipid" &
            p=$!; spid=""
            for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
                [ -s "$d/ipid" ] && break
                sleep 0.1
            done
            if [ -s "$d/ipid" ]; then
                spid=$(cat "$d/ipid")
                kill -INT "$p" 2>/dev/null || true
                for i in $(seq 1 30); do
                    kill -0 "$p" 2>/dev/null || break
                    sleep 0.1
                done
                if kill -0 "$p" 2>/dev/null; then
                    echo "  FAIL detached: SIGINT supervisor hung past 3s"; fail=1
                    kill -9 "$p" 2>/dev/null || true
                    kill -9 -- "-$spid" 2>/dev/null || kill -9 "$spid" 2>/dev/null || true
                    wait "$p" 2>/dev/null || true
                else
                    wait "$p" 2>/dev/null || true
                    sleep 0.2
                    if kill -0 "$spid" 2>/dev/null; then
                        echo "  FAIL detached: SIGINT left orphan grandchild pid $spid"; fail=1
                        kill -9 -- "-$spid" 2>/dev/null || kill -9 "$spid" 2>/dev/null || true
                    else
                        echo "  ok   detached: SIGINT tore down detached grandchild"
                    fi
                fi
            else
                echo "  FAIL detached: SIGINT grandchild pid file never appeared"; fail=1
                kill -TERM "$p" 2>/dev/null || true
                wait "$p" 2>/dev/null || true
            fi
        fi
    fi
    rm -rf -- "${d:?}"
    if [ "$fail" -eq 0 ]; then echo "models_t1 self-test: PASS"; else echo "models_t1 self-test: FAIL"; fi
    return "$fail"
}
if [ "${1:-}" = --self-test ]; then mt_self_test; exit $?; fi
# Detach from any controlling PTY once before running local/remote legs so child tools
# (e.g. llama-cli / CRUX smoke) write to stdout rather than /dev/tty, while keeping a
# signal-forwarding supervisor in the caller's process group.
if [ "${MT_PTY_DETACHED:-0}" != 1 ] && command -v setsid > /dev/null 2>&1 && (exec < /dev/tty) 2>/dev/null; then
    MT_PTY_DETACHED=1 mt_run_detached "${BASH:-bash}" "$0" "$@"
    exit $?
fi
# This box must BE LOCAL_HOST: its leg runs in-process and its receipt is named after LOCAL_HOST, so a conf run on
# another machine would measure that machine under LOCAL_HOST's name (PMAT-7497 F3). Refused before the lock.
mt_me=$(mt_host_id "$(hostname 2> /dev/null)")
[ "$mt_me" = "$LOCAL_HOST" ] || { echo "MODELS-LEG config ENV: this machine identifies as '$mt_me', not LOCAL_HOST=$LOCAL_HOST -- run models_t1.sh on $LOCAL_HOST or change the conf; refused, nothing built"; exit 2; }

USAGE="usage: [MODELS_T1_MEASURE=ladder|crux] models_t1.sh <version> <release-commit> <out-dir>"
MEASURE=${MODELS_T1_MEASURE:-ladder}
case $MEASURE in
    ladder|crux) ;;
    *) echo "models_t1: MODELS_T1_MEASURE='$MEASURE' is neither ladder nor crux" >&2; echo "$USAGE" >&2; exit 2 ;;
esac
[ $# -eq 3 ] || { echo "$USAGE" >&2; exit 2; }
ver=$1; out=$3
[[ $ver =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "models_t1: version '$ver' is not X.Y.Z" >&2; exit 2; }
sha=$(git rev-parse --verify --quiet "$2^{commit}") || { echo "models_t1: '$2' is not a commit in $(pwd)" >&2; exit 2; }
[ "$(git rev-parse HEAD)" = "$sha" ] \
    || { echo "models_t1: $(pwd) is at $(git rev-parse --short=9 HEAD), not the release commit ${sha:0:9}" >&2; exit 2; }
sha9=$(git rev-parse --short=9 "$sha")
want="apr $ver ($sha9)"
# crux mode: the receipt names (<host><RSUF>.json: LREC, RREC, each set from one variable), the measurer leg_reason names, the certification
RSUF=""
LREC="$LOCAL_HOST.json"
RREC="$REMOTE_HOST.json"
MEASURER=model_ladder.sh; CERT="evidence/crux/$ver/prompt-certification.json"
if [ "$MEASURE" = crux ]; then
    RSUF=-gpu
    LREC="$LOCAL_HOST-gpu.json"
    RREC="$REMOTE_HOST-gpu.json"
    MEASURER=crux_sweep_shards.sh
    git cat-file -e "$sha:$CERT" 2>/dev/null \
        || { echo "MODELS NO-GO: no prompt certification for $ver at $CERT -- CRUX smoke cannot be planned"; exit 2; }
fi
LOCK=${MODELS_T1_LOCK:-$HOME/.cache/aprender-release/models-t1.lock}
mkdir -p -- "${LOCK%/*}" || { echo "MODELS NO-GO: cannot create the directory of the run lock $LOCK"; exit 2; }
exec 7>> "$LOCK" || { echo "MODELS NO-GO: cannot open the run lock $LOCK"; exit 2; }
flock -n 7 || { echo "MODELS NO-GO: another models_t1.sh holds $LOCK -- refused before touching either host (#5264)"; exit 2; }
# names this run's gx10 dir: this pid, never a clock (bashrs DET002). Every rel-* is swept under the lock below, so a pid reused across runs still builds into a fresh dir (#5264)
run=$$
mkdir -p "$out" || exit 2
if [ "$MEASURE" = crux ]; then
    # the judge globs every *.json in $out: a ladder receipt left by an earlier pass would read as a bad CRUX one
    rm -f -- "${out:?}/$LOCAL_HOST.json" "${out:?}/$REMOTE_HOST.json" "${out:?}/$LREC" \
        "${out:?}/$RREC" "${out:?}/$RREC.part"
    rm -rf -- "${out:?}/$LOCAL_HOST-crux"
else
rm -f -- "$out/$LOCAL_HOST.json" "$out/$REMOTE_HOST.json" "$out/$REMOTE_HOST.json.part"
fi

local_leg() {
    local tdir got brc blog="$out/$LOCAL_HOST.build.log"
    cargo build --release -p apr-cli --bin apr --features cuda --locked > "$blog" 2>&1; brc=$?
    cat -- "$blog"
    # PMAT-7235 / L23: cargo-memcap REFUSING the build (disk under its floor rc 28, no slot rc 75, a
    # cannot-measure rc 2) is an environment refusal -- nothing was built or measured, so it is ENV (exit 2,
    # not_measured upstream), never a red build. A compile error is cargo's own rc 101 and stays BUILD-FAILED.
    if [ "$brc" -ne 0 ] && grep -qE '^cargo-memcap: (REFUSED|CANNOT MEASURE)' -- "$blog"; then
        case $brc in 2|28|75)
            echo "MODELS-LEG $LOCAL_HOST ENV: cargo-memcap refused the build (cargo rc $brc) -- nothing was built or measured"; return 3 ;;
        esac
    fi
    [ "$brc" -eq 0 ] \
        || { echo "MODELS-LEG $LOCAL_HOST BUILD-FAILED"; return 3; }
    tdir=${CARGO_TARGET_DIR:-$(cargo metadata --no-deps --format-version 1 | jq -r .target_directory)}
    got=$("$tdir/release/apr" --version 2>/dev/null | head -n 1)
    mt_version_is "$got" "$ver" "$sha" || { echo "MODELS-LEG $LOCAL_HOST NOT-THE-RELEASE: '$got' (want '$want')"; return 3; }
    if [ "$MEASURE" = crux ]; then
        local lrc cdir="$out/$LOCAL_HOST-crux"
        choom -n 1000 -- bash scripts/crux_sweep_shards.sh "$ver" --host "$LOCAL_HOST" --apr "$tdir/release/apr" --out "$cdir" --backend gpu --certification "$CERT"; lrc=$?
        [ ! -f "$cdir/$LREC" ] || cp -- "$cdir/$LREC" "$out/$LREC"
        return "$lrc"
    fi
    # the full ladder is LAB (#5147): a cell the host cannot take without swapping a runner job is deferred, not run (#6211)
    export LADDER_ADMIT=1
    choom -n 1000 -- bash scripts/model_ladder.sh --host "$LOCAL_HOST" --cells --out "$out"
}

remote_leg() {
    # mt_fetch_commit and mt_version_is go first on the stream, so the remote leg runs the code the self-test ran
    { declare -f mt_fetch_commit mt_version_is mt_host_id; cat <<HOST
set -u
mt_rid=\$(mt_host_id "\$(hostname 2> /dev/null)")
[ "\$mt_rid" = "$REMOTE_HOST" ] || { echo "MODELS-LEG $REMOTE_HOST ENV: ssh $REMOTE_HOST reached a host that identifies as '\$mt_rid', not $REMOTE_HOST -- refused before the lock, the sweep and the build"; exit 3; }
repo="\$HOME/src/aprender"; base="\$HOME/.cache/aprender-release"; dir="\$base/rel-$ver-$run"
mkdir -p "\$base" || exit 3
exec 8>> "\$base/.lock" || exit 3
flock -n 8 || { echo "MODELS-LEG $REMOTE_HOST ENV: busy -- another models_t1 leg holds \$base/.lock there; refused before the sweep and the build"; exit 3; }
for d in "\$base"/rel-*; do
  [ -d "\$d" ] || continue
  git -C "\$repo" worktree remove --force "\$d/wt" > /dev/null 2>&1
  rm -rf -- "\$d"
done
free_kib=\$(df -Pk "\$base" | awk 'NR == 2 {print \$4}')
if [ -z "\$free_kib" ] || [ "\$free_kib" -lt $NEED_KIB ]; then
  echo "MODELS-LEG $REMOTE_HOST ENV: \$(( free_kib / 1048576 )) GiB usable under \$base, a fresh cuda release target needs \$(( $NEED_KIB / 1048576 )) GiB -- refused before building"
  exit 4
fi
mt_fetch_commit "\$repo" "$ver" "$sha" \
  || { echo "MODELS-LEG $REMOTE_HOST FETCH-FAILED: $sha9 is not reachable from origin/main or origin/release/$ver there"; exit 3; }
git -C "\$repo" worktree remove --force "\$dir/wt" > /dev/null 2>&1
git -C "\$repo" worktree prune
git -C "\$repo" worktree add -q --detach "\$dir/wt" "$sha" || { echo "MODELS-LEG $REMOTE_HOST WORKTREE-FAILED"; exit 3; }
cd "\$dir/wt" || exit 3
export CARGO_TARGET_DIR="\$dir/target"
cargo build --release -p apr-cli --bin apr --features cuda --locked > "\$dir/build.log" 2>&1 8>&- \
  || { tail -n 20 "\$dir/build.log"; echo "MODELS-LEG $REMOTE_HOST BUILD-FAILED"; exit 3; }
got=\$("\$CARGO_TARGET_DIR/release/apr" --version 2>/dev/null | head -n 1)
mt_version_is "\$got" "$ver" "$sha" || { echo "MODELS-LEG $REMOTE_HOST NOT-THE-RELEASE: '\$got' (want '$want')"; exit 3; }
rm -rf -- "\$dir/out"
export LADDER_ADMIT=1  # LAB ladder: defer a cell the host cannot take (#6211)
case $MEASURE in
crux) choom -n 1000 -- bash scripts/crux_sweep_shards.sh "$ver" --host $REMOTE_HOST --apr "\$CARGO_TARGET_DIR/release/apr" --out "\$dir/out" --backend gpu --certification "$CERT" 8>&- ;;
*) choom -n 1000 -- bash scripts/model_ladder.sh --host $REMOTE_HOST --cells --out "\$dir/out" 8>&- ;;
esac; lrc=\$?
if [ -f "\$dir/out/$RREC" ]; then
  echo "---RECEIPT $REMOTE_HOST---"; cat "\$dir/out/$RREC"; echo "---END RECEIPT---"
fi
git -C "\$repo" worktree remove --force "\$dir/wt" > /dev/null 2>&1
exit \$lrc
HOST
    } | ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" "bash -s"
}

# leg_reason HOST RC -> why a leg produced no usable receipt, from its own log
leg_reason() {
    local r
    r=$(grep -E "^MODELS-LEG $1 " "$out/$1.log" | tail -n 1)
    if [ -n "$r" ]; then printf '%s (rc %s)' "${r#MODELS-LEG $1 }" "$2"
    elif [ "$1" = "$REMOTE_HOST" ] && [ "$2" = 255 ]; then printf 'unreachable over SSH (ssh rc 255)'
    else printf '%s wrote no receipt (rc %s)' "$MEASURER" "$2"; fi
}

# the legs never hold the run lock: only this shell does, so a process a leg leaves behind cannot keep it
local_leg > "$out/$LOCAL_HOST.log" 2>&1 7>&- & lpid=$!
remote_leg > "$out/$REMOTE_HOST.log" 2>&1 7>&- & rpid=$!
wait "$lpid"; lrc=$?
wait "$rpid"; rrc=$?
sed -n "/^---RECEIPT $REMOTE_HOST---\$/,/^---END RECEIPT---\$/p" "$out/$REMOTE_HOST.log" | sed '1d;$d' > "$out/$RREC.part"
if [ -s "$out/$RREC.part" ]; then mv -- "$out/$RREC.part" "$out/$RREC"
else rm -f -- "$out/$RREC.part"; fi

nogo=0; env=0
for h in "$LOCAL_HOST" "$REMOTE_HOST"; do
    grep -qE "^MODELS-LEG $h ENV:" "$out/$h.log" && env=1
done
for hr in "$LOCAL_HOST $lrc" "$REMOTE_HOST $rrc"; do
    set -- $hr; h=$1; rc=$2; receipt="$out/$h$RSUF.json"
    if [ ! -s "$receipt" ]; then
        echo "MODELS $h NO-GO: no receipt -- $(leg_reason "$h" "$rc")"; nogo=1; continue
    fi
    if [ "$MEASURE" = crux ]; then
        IFS=$'\t' read -r av cells red < <(mt_crux_fields "$receipt")
        if ! mt_version_is "$av" "$ver" "$sha"; then
            echo "MODELS $h NO-GO: the receipt was measured by '$av', not '$want'"; nogo=1; continue
        fi
        echo "MODELS $h measured by $want: cells=$cells red=$red (crux_sweep_shards rc $rc)"; continue
    fi
    # tab-separated: apr_version itself contains spaces ("apr <v> (<sha9>)")
    IFS=$'\t' read -r av executed red < <(mt_receipt_fields "$receipt")
    if ! mt_version_is "$av" "$ver" "$sha"; then
        echo "MODELS $h NO-GO: the receipt was measured by '$av', not '$want'"; nogo=1; continue
    fi
    echo "MODELS $h measured by $want: executed=$executed red=$red (model_ladder rc $rc)"
done

# MODELS_T1_SCOPE (optional) is passed to the judge as --scope. The nightly sets it to `none`: it judges
# the full ladder even where a release scope or the standing CRUX-smoke release policy covers $ver.
if [ "$MEASURE" = crux ]; then
    CRUX_CERT="$CERT" bash scripts/check_model_ladder.sh --version "$ver" --crux "$out" --cut-commit "$sha" ${MODELS_T1_SCOPE:+--scope "$MODELS_T1_SCOPE"} > "$out/judge.log" 2>&1; jrc=$?
else
bash scripts/check_model_ladder.sh --version "$ver" ${MODELS_T1_SCOPE:+--scope "$MODELS_T1_SCOPE"} --receipts "$out" > "$out/judge.log" 2>&1; jrc=$?
fi
case $jrc in
    0) # crux mode: a pass of no CRUX scope (the full ladder, with no ladder receipts here) judged nothing we measured
       if [ "$MEASURE" = crux ] && ! grep -qE '^(POLICY|SCOPED): ' "$out/judge.log"; then
           echo "MODELS NO-GO: the judge judged no CRUX scope for $ver (no POLICY:/SCOPED: line) -- crux mode measured nothing the release gate reads"; nogo=1
       fi ;;
    2) echo "MODELS NO-GO: the judge DECLINED (rc 2), and a decline is not a pass: $(tail -n 1 "$out/judge.log")"; nogo=1 ;;
    *) echo "MODELS NO-GO: the judge found red or missing cells (rc $jrc):"
       grep -E '^FAIL' "$out/judge.log" | head -n 40 | sed 's/^/MODELS   /'; nogo=1 ;;
esac
[ "$env" -eq 0 ] || exit 2
[ "$nogo" -eq 0 ] || exit 1
if [ "$MEASURE" = crux ]; then
    echo "MODELS GO (CRUX smoke) on $LOCAL_HOST and $REMOTE_HOST at $sha9: the judge passed both receipts ($want)"; exit 0
fi
echo "MODELS GO on $LOCAL_HOST and $REMOTE_HOST at $sha9: the judge passed both receipts ($want)"
exit 0
