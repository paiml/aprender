#!/usr/bin/env bash
# check_release_models_t1.sh -- the model matrix runs at T-1 on BOTH hosts before any tag, and every
# way it can fail to prove the release is a STOP, never a pass (#3717; #3712 done_when 3).
#
# WHAT THIS RUNS. The real scripts/release/autopilot.sh `models` step (from/to = models), which runs
# the real scripts/release/models_t1.sh, in a throwaway fixture:
#   - a local bare origin whose main holds a parent (9.9.8) and the release commit (9.9.9);
#   - the "gx10" leg through an ssh stub that runs the remote script locally, under a fake gx10
#     $HOME whose ~/src/aprender is a clone checked out at the OLD parent commit, with a stale
#     rel-9.9.7 dir and a stale same-version rel-9.9.9 dir beside it (an earlier run's, #5264);
#   - MODELS_T1_LOCK pointed at the fixture's own t1.lock, so a real run on this host never refuses a row;
#   - a build stub that writes an `apr` whose --version is baked from the tree it was built IN
#     (Cargo.toml version + `git rev-parse --short=10 HEAD`, the length build.rs's auto --short had
#     reached at 0.71.2, one longer than models_t1's sha9: every GO case proves the prefix bind, #5256),
#     so a build of the wrong tree is visible;
#   - committed stubs for scripts/model_ladder.sh (writes <out>/<host>.json with the apr_version it
#     measured by) and scripts/check_model_ladder.sh (the judge: 0 green, 1 red/missing, 2 decline).
#   The measuring and the judging are #3712's side (a frozen interface); this table proves the
#   wiring around them.
#
# THE ROWS
#   green-pair       both hosts green: "MODELS GO"; gx10's receipt was measured by
#                    "apr 9.9.9 (<release sha9>)" although its checkout sat at the parent; the gx10
#                    build went to this run's own rel-9.9.9-<run> dir, never ~/src/aprender/target
#                    nor the stale rel-9.9.9; rel-9.9.7 and rel-9.9.9 are gone (#5264).
#   gx10-unreachable ssh rc 255: STOP, "unreachable over SSH".
#   build-fails      lambda's build fails: STOP, "BUILD-FAILED".
#   build-refused   lambda's cargo-memcap REFUSES the build (disk under its floor, rc 28): ENV, exit 2, never BUILD-FAILED (PMAT-7235).
#   build-tmpdir-off-root       the caller's TMPDIR is on the root disk: the local build gets its own, and is green.
#   build-refused-tmpdir-is-env cargo-memcap refuses a TMPDIR (rc 2): ENV, never BUILD-FAILED.
#   missing-receipt  lambda's model_ladder writes nothing: STOP, "wrote no receipt".
#   red-cell         a red cell on gx10: STOP, "the judge found red".
#   judge-decline    the judge exits 2: STOP, "the judge DECLINED".
#   stale-binary     gx10 builds an apr that is not the release: STOP, "NOT-THE-RELEASE", before
#                    any measuring.
#   disk-refusal     gx10 has less free space than a fresh target needs: STOP, "ENV:", nothing built.
#   t1-lock-held     another models_t1.sh holds the run lock (a nightly, a release window): exit 2,
#                    "another models_t1.sh holds", nothing built on either host, gx10's rel-* untouched (#5264).
#   gx10-lock-held   another leg holds gx10's lock: exit 2, "ENV: busy", gx10 swept and built nothing.
#   oom-victim       the fleet GPU rule (cop ruling, one lock owner): both hosts' ladders run under
#                    `choom -n 1000`, and this wrapper takes NO flock -- the GPU lock is the
#                    ladder's own, per apr call, and a second one here would deadlock it. No build
#                    runs under a flock.
# CRUX MEASURE MODE (FX_POLICY=covers: the fixture ladder's release_policy covers 9.9.9, so autopilot picks
# MODELS_T1_MEASURE=crux itself): the fixture's release commit also carries
# evidence/crux/9.9.9/prompt-certification.json and a committed scripts/crux_sweep_shards.sh stub (writes
# <out>/<host>-gpu.json naming the apr it was handed, plus a meta .json); the judge stub's --crux branch
# prints "POLICY: " and, like crux_smoke_scope.py, reads every *.json in the dir.
#   ladder-explicit  MODELS_T1_MEASURE=ladder is green-pair exactly.
#   measure-bogus    models_t1.sh called directly with MODELS_T1_MEASURE=bogus: exit 2 naming the value, nothing built.
#   crux-green-pair  "MODELS GO (CRUX smoke)"; both <host>-gpu.json name the release apr; both sweeps under
#                    choom -n 1000 with the certification; no ladder; judge got --crux <out> --cut-commit <mc>.
#   crux-no-certification  no committed certification: exit 2 "no prompt certification", nothing built.
#   crux-wrong-binary      gx10's receipt names another apr: "the receipt was measured by".
#   crux-missing-gx10-receipt  "no receipt -- crux_sweep_shards.sh wrote no receipt".
#   crux-red-receipt       a RED receipt: "the judge found red".
#   crux-judge-no-policy   judge rc 0 with no POLICY:/SCOPED: line: "the judge judged no CRUX scope".
#   crux-env-cannot-override  the policy covers 9.9.9 and the caller exports MODELS_T1_MEASURE=ladder: still CRUX smoke.
#   crux-certification-carried  none committed, 9.9.8's covers the same prompt set: GO; each host made the copy
#                      in its own tree with prepare_bump.sh. (crux-no-certification: nothing to carry, refused.)
#   crux-prompts-changed   the prompt set moved since 9.9.8 certified it: today's refusal, no file, nothing built.
#   policy-unreadable-stops   a policy block the reader refuses: autopilot STOPs, nothing built or measured.
# T-4, R7 (R311a, R319a): rule_r7() is EXTRACTED from scripts/check_publish_preflight.sh and run on a
# tagged tree with the judge stub and committed receipts. CRUX smoke and the model ladder are a main
# check and NEVER block a tag or publish: rule_r7 must return 0, print "ok    R7 not a tag gate", and
# never invoke check_model_ladder.sh in any receipt/judge state.
#   r7-green         both committed receipts green: rc 0, "ok    R7 not a tag gate", judge not run.
#   r7-red           a red receipt: rc 0, "ok    R7 not a tag gate", judge not run.
#   r7-missing       gx10's receipt absent from the tree: rc 0, "ok    R7 not a tag gate", judge not run.
#   r7-decline       the judge exits 2: rc 0, "ok    R7 not a tag gate", judge not run.
#   r7-no-judge      no judge in the tree: rc 0, "ok    R7 not a tag gate", judge not run.
# THE MUTANTS -- one per row (each must turn its row RED), plus the autopilot's own STOP
#   shared-target    gx10 builds into ~/src/aprender/target (#3717's veto)  -> green-pair
#   no-255-reason    leg_reason's ssh-255 branch deleted                     -> gx10-unreachable
#   build-ignored    lambda's build failure no longer stops the leg          -> build-fails
#   no-receipt-ok    a missing receipt no longer NO-GOes by itself           -> missing-receipt
#   red-is-go        the judge's rc 1 read as GO                             -> red-cell
#   decline-is-go    the judge's rc 2 read as GO                             -> judge-decline
#   no-version-proof gx10's pre-measure `apr --version` proof deleted        -> stale-binary
#   no-disk-check    gx10's free-space refusal deleted                       -> disk-refusal
#   no-run-lock      models_t1.sh's own run lock not taken                   -> t1-lock-held
#   no-gx10-lock     gx10's lock not taken before its sweep                  -> gx10-lock-held
#   shared-rel-dir   gx10's dir is rel-<v> again, shared by every run of <v>  -> green-pair
#   autopilot-no-die the autopilot `models` step no longer dies on NO-GO     -> red-cell
#   no-choom         gx10's ladder runs without `choom -n 1000`              -> oom-victim
#   wrapper-flock    lambda's ladder wrapped in `flock /tmp/apr-gpu.lock`    -> oom-victim
#   r7-blocks-tag    rule_r7 returns 1 on a tag again (re-introduces R7)    -> r7-red
#   r7-runs-judge    rule_r7 invokes check_model_ladder.sh at tag time      -> r7-green
#   crux-bogus-ok         an unknown MODELS_T1_MEASURE falls back to ladder  -> measure-bogus
#   crux-no-cert-check    the certification precondition deleted             -> crux-no-certification
#   crux-any-binary       the receipt's version_line check deleted           -> crux-wrong-binary
#   crux-no-policy-ok     judge rc 0 counts without POLICY:/SCOPED:          -> crux-judge-no-policy
#   crux-local-ladder     lambda's crux leg runs the ladder                  -> crux-green-pair
#   crux-no-choom         gx10's sweep runs without choom -n 1000            -> crux-green-pair
#   crux-sweep-into-out   lambda sweeps straight into <out> (meta .json judged) -> crux-green-pair
#   crux-judge-ladder     the judge gets --receipts, not --crux              -> crux-green-pair
#   crux-no-cut-commit    the judge is not told the cut commit               -> crux-green-pair
#   crux-ladder-wording   leg_reason names model_ladder.sh in crux mode      -> crux-missing-gx10-receipt
#   crux-remote-rcpt-name gx10 prints <host>.json, not <host>-gpu.json       -> crux-green-pair
#   crux-no-local-carry   the run does not make the missing certification here     -> crux-certification-carried
#   crux-no-remote-carry  the run does not make it in the remote worktree          -> crux-certification-carried
#   ap-ignores-policy     autopilot measures the ladder whatever the policy says -> crux-green-pair
#   ap-env-overrides      a caller's MODELS_T1_MEASURE overrides the policy    -> crux-env-cannot-override
#   ap-policy-no-die      an unreadable policy reads as "no policy"           -> policy-unreadable-stops
#
# Exit 0 = every row green and every mutant killed. 1 = a row RED or a mutant survived.
# 2 = ENV: a subject or a mutation anchor is missing -- the table judged nothing.
set -uo pipefail
case "${1:-}" in -h|--help) printf "Usage: %s\n" "$0"; exit 2 ;; esac
ROOT="$(cd "$(dirname "$0")/.." && pwd)" || exit 2
AUTOPILOT="$ROOT/scripts/release/autopilot.sh"
MODELS="$ROOT/scripts/release/models_t1.sh"
PARAMS="$ROOT/scripts/release/lib_release_params.sh"
LIBDIR="$ROOT/scripts/lib"
PREFLIGHT="$ROOT/scripts/check_publish_preflight.sh"
A_SHARED='export CARGO_TARGET_DIR="\$dir/target"'
A_255='elif [ "$1" = "$REMOTE_HOST" ] && [ "$2" = 255 ]; then'
A_BUILD='        || { echo "MODELS-LEG $LOCAL_HOST BUILD-FAILED"; return 3; }'
A_NORCPT='        echo "MODELS $h NO-GO: no receipt -- $(leg_reason "$h" "$rc")"; nogo=1; continue'
A_RED='    *) echo "MODELS NO-GO: the judge found red or missing cells (rc $jrc):"'
A_DECLINE='    2) echo "MODELS NO-GO: the judge DECLINED (rc 2)'
A_PROOF='mt_version_is "\$got" "$ver" "$sha" || { echo "MODELS-LEG $REMOTE_HOST NOT-THE-RELEASE'
A_MEMGREP='    if [ "$brc" -ne 0 ] && grep -qE '"'"'^cargo-memcap: (REFUSED|CANNOT MEASURE|.*the job is NOT started)'"'"' -- "$blog"; then'
A_DISK='if [ -z "\$free_kib" ] || [ "\$free_kib" -lt $NEED_KIB ]; then'
A_LLOCK='flock -n 7 || { echo "MODELS NO-GO: another models_t1.sh holds $LOCK'
A_RLOCK='flock -n 8 || { echo "MODELS-LEG $REMOTE_HOST ENV: busy'
A_RUNDIR='dir="\$base/rel-$ver-$run"'
# models_nightly.sh probes the same lock file before it starts a run (#5264): the default must be one literal
A_LOCKDEF='${MODELS_T1_LOCK:-$HOME/.cache/aprender-release/models-t1.lock}'
NIGHTLY="$ROOT/scripts/release/models_nightly.sh"
A_DIE='  [ $rc -eq 0 ] || die "T-1 model matrix NO-GO'
A_RDIE='  [ $rc -eq 0 ] || die "T-1 release-readiness-v1'
A_RNODR='  [ -n "$DR" ] || die "T-1 readiness: no dogfood receipt'
A_RAPR='    || die "T-1 readiness: $TD/release/apr is not built from'
A_POLM='  local measure=ladder; [ "$AP_POLICY" != 1 ] || measure=crux'
A_POLENV='  MODELS_T1_MEASURE=$measure bash scripts/release/models_t1.sh'
A_POLDIE='AP_POLICY=$(ap_policy_applies "$V" 2>> "$LOG") || die'
A_CHOOM_R='choom -n 1000 -- bash scripts/model_ladder.sh --host $REMOTE_HOST'
A_CHOOM_L='    choom -n 1000 -- bash scripts/model_ladder.sh --host "$LOCAL_HOST"'
A_CELLS_R='bash scripts/model_ladder.sh --host $REMOTE_HOST --cells --out'
A_CELLS_L='bash scripts/model_ladder.sh --host "$LOCAL_HOST" --cells --out'
R_NOT_GATE='    echo "ok    R7 not a tag gate for $version: CRUX smoke and the model ladder are a main check, not judged at the tag"'
# crux measure mode anchors, in models_t1.sh
C_BOGUS='    *) echo "models_t1: MODELS_T1_MEASURE='"'"'$MEASURE'"'"' is neither ladder nor crux" >&2; echo "$USAGE" >&2; exit 2 ;;'
C_CERT='    git cat-file -e "$sha:$CERT" 2>/dev/null \'
C_VER='            echo "MODELS $h NO-GO: the receipt was measured by '"'"'$av'"'"', not '"'"'$want'"'"'"; nogo=1; continue'
C_POLICY='       if [ "$MEASURE" = crux ] && ! grep -qE '"'"'^(POLICY|SCOPED): '"'"' "$out/judge.log"; then'
C_LOCAL='        choom -n 1000 -- bash scripts/crux_sweep_shards.sh "$ver" --host "$LOCAL_HOST"'
C_CHOOM_R='crux) choom -n 1000 -- bash scripts/crux_sweep_shards.sh'
C_SUBDIR='        local lrc cdir="$out/$LOCAL_HOST-crux"'
C_JCRUX='CRUX_CERT="$CERT" bash scripts/check_model_ladder.sh --version "$ver" --crux "$out"'
C_CUT='--crux "$out" --cut-commit "$sha"'
C_NAME='    MEASURER=crux_sweep_shards.sh'
C_RRCPT='if [ -f "\$dir/out/$RREC" ]; then'
C_LCARRY='{ bash scripts/release/prepare_bump.sh --carry-cert "$PWD" "$ver" "$sha" && [ -f "$CERT" ]; }'
C_RCARRY='[ $MEASURE != crux ] || [ -f "$CERT" ] || {'
# host-config anchors (PMAT-7497), in models_t1.sh: one per check the hosts_* rows must see fire
H_CONF='mt_conf="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/models_t1_hosts.conf"'
H_EMPTY='[ -f "$mt_conf" ] && [ -s "$mt_conf" ] || {'
H_RESET='LOCAL_HOST="" REMOTE_HOST="" # an inherited value must not survive a conf that omits it'
H_READ='done < "$mt_conf"'
H_NONDATA='        *) echo "MODELS-LEG config ENV: $mt_conf has a line that is not LOCAL_HOST=/REMOTE_HOST=: refused, not run"; exit 2 ;;'
H_RE='    [[ $mt_v =~ ^[a-z0-9][a-z0-9-]*$ ]] || {'
H_DUP='    [ -z "${!mt_k}" ] || {'
H_NOKEY='[ -n "$LOCAL_HOST" ] && [ -n "$REMOTE_HOST" ] || {'
H_SAME='[ "$LOCAL_HOST" != "$REMOTE_HOST" ] || {'
H_LALLOW='case $LOCAL_HOST in lambda|gx10|kfocus|jetson)'
H_RALLOW='case $REMOTE_HOST in gx10|kfocus|jetson)'
H_LID='[ "$mt_me" = "$LOCAL_HOST" ] || {'
H_RID='[ "\$mt_rid" = "$REMOTE_HOST" ] || { echo "MODELS-LEG $REMOTE_HOST ENV: ssh'

env_die() { printf 'ENV   %s -- the table judged nothing, not a pass\n' "$*" >&2; exit 2; }
for f in "$AUTOPILOT" "$MODELS" "$PARAMS" "$PREFLIGHT"; do [ -r "$f" ] || env_die "no $f"; done
for t in git python3 flock; do command -v "$t" > /dev/null 2>&1 || env_die "no $t"; done
FX_REAL_FLOCK=$(command -v flock); export FX_REAL_FLOCK
for a in "$A_SHARED" "$A_255" "$A_BUILD" "$A_NORCPT" "$A_RED" "$A_DECLINE" "$A_PROOF" "$A_DISK" "$A_LLOCK" "$A_RLOCK" "$A_RUNDIR" "$A_LOCKDEF" "$A_CHOOM_R" "$A_CHOOM_L" "$A_CELLS_R" "$A_CELLS_L" \
         "$C_BOGUS" "$C_CERT" "$C_VER" "$C_POLICY" "$C_LOCAL" "$C_CHOOM_R" "$C_SUBDIR" "$C_JCRUX" "$C_CUT" "$C_NAME" "$C_RRCPT" \
         "$H_CONF" "$H_EMPTY" "$H_RESET" "$H_READ" "$H_NONDATA" "$H_RE" "$H_DUP" "$H_NOKEY" "$H_SAME" "$H_LALLOW" "$H_RALLOW" "$H_LID" "$H_RID"; do
    grep -qF -- "$a" "$MODELS" || env_die "models_t1.sh has no '$a' line -- the subject moved"
done
grep -qF -- "$A_LOCKDEF" "$NIGHTLY" || env_die "models_nightly.sh does not probe '$A_LOCKDEF' -- the two scripts lock different files"
for a in "$A_DIE" "$A_RDIE" "$A_RNODR"; do
    grep -qF -- "$a" "$AUTOPILOT" || env_die "autopilot.sh has no '$a' line -- the subject moved"
done
grep -qF -- "$R_NOT_GATE" "$PREFLIGHT" || env_die "check_publish_preflight.sh has no '$R_NOT_GATE' line -- the subject moved"
grep -q '^rule_r7() {' "$PREFLIGHT" || env_die "check_publish_preflight.sh has no rule_r7() -- the subject moved"

# R34-3: fixtures live under the runner's own temp root, never the shared /tmp a concurrent job can sweep
TMP=$(mktemp -d -p "${RUNNER_TEMP:-${TMPDIR:-/tmp}}") || exit 2
# SEC011: validate before rm -rf. An empty or '/' value must never reach it.
cleanup() { case "${TMP:-}" in ''|/) return 0 ;; *) [ -d "$TMP" ] && rm -rf -- "$TMP" ;; esac; }
trap cleanup EXIT
# hermeticity: an exported CARGO_TARGET_DIR must come out of the table exactly as it went in (the fixtures' stub toolchain writes an apr)
inh_state() { [ -n "${CARGO_TARGET_DIR:-}" ] && ls -l --time-style=+%s -- "$CARGO_TARGET_DIR/release/apr" "$CARGO_TARGET_DIR/BUILT_FROM" 2> /dev/null; echo "state-rc-ignored"; }
inh_before=$(inh_state)

# Hermetic git: no global hooks, signing or identity from the operator's config.
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid
export GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

mkdir -p "$TMP/bin"
# gh: milestone 7 titled 9.9.9, PR 99 merged as $FX_MC
cat > "$TMP/bin/gh" <<'STUB'
#!/usr/bin/env bash
case "${1:-}" in
  api) printf '7\n' ;;
  pr)  printf '%s\n' "$FX_MC" ;;
  *)   exit 1 ;;
esac
STUB
# ssh: "gx10 bash -s" runs the script here, as gx10 (FX_HOST), under the fake gx10 HOME
cat > "$TMP/bin/ssh" <<'STUB'
#!/usr/bin/env bash
while [ "${1:-}" = -o ]; do shift 2; done
host=${1:-}; shift
[ "${FX_SSH_DOWN:-0}" = 1 ] && { echo "ssh: connect to host $host port 22: No route to host" >&2; exit 255; }
[ "$host" = gx10 ] && [ "$*" = "bash -s" ] || exit 255
exec env HOME="$FX_GX10_HOME" FX_HOST=gx10 bash -s
STUB
# the build (only `metadata` and `build` are called): `build` writes an apr whose --version is
# baked from the tree it ran in; FX_BUILD_FAIL_HOST / FX_STALE_HOST pick a host to break
cat > "$TMP/bin/cargo" <<'STUB'
#!/usr/bin/env bash
host=${FX_HOST:-lambda}
tdir=${CARGO_TARGET_DIR:-$PWD/target}
v=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
case "${1:-}" in
  metadata)
    printf '{"packages":[{"name":"fx","version":"%s","manifest_path":"%s/Cargo.toml"}],"target_directory":"%s"}\n' "$v" "$PWD" "$tdir" ;;
  build)
    printf 'build host=%s oom=%s flock=%s\n' "$host" "${FX_OOM:-none}" "${FX_FLOCK:-0}" >> "$FX_LOG"
    [ "${FX_BUILD_FAIL_HOST:-}" = "$host" ] && { echo "error: could not compile (fixture)"; exit 101; }
    [ "${FX_BUILD_REFUSE_HOST:-}" = "$host" ] && { echo "cargo-memcap: REFUSED: /mnt/nvme-raid0 has 189G free, under the 200G floor; no new heavy job starts (PMAT-2976)" >&2; exit 28; }
    # FX_ROOT_TMP: the fixture's "root disk". As cargo-memcap, refuse the local build whose TMPDIR is it (or is missing)
    if [ -n "${FX_ROOT_TMP:-}" ] && [ "$host" = lambda ] && { [ "${TMPDIR:-}" = "$FX_ROOT_TMP" ] || [ ! -d "${TMPDIR:-}" ]; }; then
        echo "cargo-memcap: TMPDIR -> '${TMPDIR:-}' is on the root filesystem; the job is NOT started" >&2; exit 2
    fi
    # FX_BUILD_RC_HOST/FX_BUILD_RC/FX_BUILD_MSG: a build that exits FX_BUILD_RC printing one of five texts
    if [ "${FX_BUILD_RC_HOST:-}" = "$host" ]; then
        case "${FX_BUILD_MSG:-none}" in
            tmproot)  printf "refused: TMPDIR resolves onto /\ncargo-memcap: TMPDIR -> '/x' is on the root filesystem; the job is NOT started\n" >&2 ;;
            refuse)   echo "cargo-memcap: REFUSED: fixture refusal (PMAT-2976)" >&2 ;;
            block)    printf "refused by: jobs\ncargo-memcap: REFUSED: '\x63argo build' on lambda-labs (infra#3973)\n" >&2 ;;
            indented) echo "  cargo-memcap: REFUSED: echoed by a build script" >&2 ;;
            *)        echo "error: fixture build output, no refusal" >&2 ;;
        esac
        exit "${FX_BUILD_RC:-101}"
    fi
    s=$(git rev-parse --short=10 HEAD); [ "${FX_STALE_HOST:-}" = "$host" ] && s=deadbeef00
    mkdir -p "$tdir/release"
    printf '#!/usr/bin/env bash\nprintf "apr %s (%s)\\n"\n' "$v" "$s" > "$tdir/release/apr"
    chmod +x "$tdir/release/apr"
    printf '%s\n' "$PWD" > "$tdir/BUILT_FROM" ;;
  *) exit 0 ;;
esac
STUB
# choom / flock: record the call in $FX_LOG, then run the command with FX_OOM / FX_FLOCK set, so the
# ladder and the build can report what wrapped them
cat > "$TMP/bin/choom" <<'STUB'
#!/usr/bin/env bash
[ "${1:-}" = -n ] || exit 64
n=$2; shift 2; [ "${1:-}" = -- ] && shift
printf 'choom host=%s n=%s %s\n' "${FX_HOST:-lambda}" "$n" "$*" >> "$FX_LOG"
FX_OOM=$n exec "$@"
STUB
# An fd lock (`flock [-n] FD`, the run locks of #5264) is the real flock, logged as `fdlock`; only the
# wrapping form (`flock ... FILE CMD`) is the GPU-lock shape oom-victim forbids.
cat > "$TMP/bin/flock" <<'STUB'
#!/usr/bin/env bash
a=("$@"); while [ "${#a[@]}" -gt 0 ] && [ "${a[0]#-}" != "${a[0]}" ]; do [ "${a[0]}" = -w ] && a=("${a[@]:1}"); a=("${a[@]:1}"); done
if [ "${#a[@]}" -eq 1 ] && [[ ${a[0]} =~ ^[0-9]+$ ]]; then
    printf 'fdlock host=%s %s\n' "${FX_HOST:-lambda}" "$*" >> "$FX_LOG"; exec "$FX_REAL_FLOCK" "$@"
fi
printf 'flock host=%s %s\n' "${FX_HOST:-lambda}" "$*" >> "$FX_LOG"
while [ "${1#-}" != "${1:-}" ]; do [ "$1" = -w ] && shift; shift; done
shift
FX_FLOCK=1 exec "$@"
STUB
# hostname: the host identity models_t1.sh checks on each side. The real names (lambda = noah-Lambda-Vector,
# gx10 = gx10-a5b5) by default; FX_LOCAL_HOSTNAME / FX_REMOTE_HOSTNAME make one side a different box (PMAT-7497)
cat > "$TMP/bin/hostname" <<'STUB'
#!/usr/bin/env bash
if [ "${FX_HOST:-lambda}" = gx10 ]; then printf '%s\n' "${FX_REMOTE_HOSTNAME:-gx10-a5b5}"; else printf '%s\n' "${FX_LOCAL_HOSTNAME:-noah-Lambda-Vector}"; fi
STUB
chmod +x "$TMP/bin/gh" "$TMP/bin/ssh" "$TMP/bin/cargo" "$TMP/bin/choom" "$TMP/bin/flock" "$TMP/bin/hostname"
# the judge stub (check_model_ladder.sh's frozen interface): every required host's receipt present,
# green and for this version -> 0; otherwise 1 with a FAIL line each; FX_JUDGE_DECLINE=1 -> 2
cat > "$TMP/judge-stub.sh" <<'STUB'
#!/usr/bin/env bash
printf 'judge %s\n' "$*" >> "${FX_LOG:-/dev/null}"
v=""; d=""; x=""
while [ $# -gt 0 ]; do case "$1" in --version) v=$2; shift 2 ;; --receipts) d=$2; shift 2 ;; --crux) x=$2; shift 2 ;;
    --cut-commit|--scope) shift 2 ;; *) shift ;; esac; done
[ -n "$v" ] || { echo "decline: no --version given"; exit 2; }
# --crux: the standing CRUX-smoke policy covers $v -> "POLICY: " (FX_JUDGE_NO_POLICY=1: none, as when
# --scope none or no policy covers it). Like crux_smoke_scope.py it reads EVERY *.json in the dir, so a file
# that is not a crux-inference-receipt/v1 there is a FAIL; each host's <host>-gpu.json must be RED 0.
if [ -n "$x" ]; then
    [ "${FX_JUDGE_DECLINE:-0}" = 1 ] && { echo "decline: fixture CRUX receipts unreadable"; exit 2; }
    [ -n "${CRUX_CERT:-}" ] && [ -f "$CRUX_CERT" ] || { echo "FAIL  no certification at '${CRUX_CERT:-}'"; exit 1; }
    [ "${FX_JUDGE_NO_POLICY:-0}" = 1 ] || echo "POLICY: crux-smoke -- the fixture release policy covers $v"
    rc=0
    for f in "$x"/*.json; do
        [ -e "$f" ] || continue
        case ${f##*/} in prompt-certification*) continue ;; esac
        jq -e '.schema == "crux-inference-receipt/v1"' "$f" > /dev/null 2>&1 || { echo "FAIL  ${f##*/} is not a crux-inference-receipt/v1"; rc=1; }
    done
    for h in lambda gx10; do
        f="$x/$h-gpu.json"
        [ -f "$f" ] || { echo "FAIL  $h no CRUX receipt at $f"; rc=1; continue; }
        jq -e '.summary.RED == 0' "$f" > /dev/null 2>&1 || { echo "FAIL  $h CRUX smoke red"; rc=1; }
    done
    exit "$rc"
fi
[ -n "$d" ] || d="evidence/dogfood/models/$v"
[ "${FX_JUDGE_DECLINE:-0}" = 1 ] && { echo "decline: fixture ladder unreadable"; exit 2; }
python3 - "$d" "$v" <<'PY'
import json, os, sys
d, v = sys.argv[1:3]; rc = 0
for h in ("lambda", "gx10"):
    f = os.path.join(d, h + ".json")
    if not os.path.exists(f): print("FAIL  %s no receipt at %s" % (h, f)); rc = 1; continue
    r = json.load(open(f))
    if r.get("version") != v or r.get("red") != 0: print("FAIL  %s fx-rung red or stale" % h); rc = 1
sys.exit(rc)
PY
STUB

# fixture NAME AUTOPILOT MODELS_T1 -> $TMP/NAME: origin (parent 9.9.8 + release 9.9.9), the main
# checkout, the fake gx10 home. Returns 2 if it cannot be built.
fixture_build() {
    local d="$TMP/$1" r
    r="$d/repo"
    mkdir -p "$r/scripts/release" "$d/ap" || return 2
    cp -- "$2" "$r/scripts/release/autopilot.sh" && cp -- "$3" "$r/scripts/release/models_t1.sh" && cp -- "$ROOT/scripts/release/models_t1_hosts.conf" "$r/scripts/release/" \
        && cp -- "$PARAMS" "$r/scripts/release/lib_release_params.sh" && cp -- "$ROOT/scripts/release/prepare_bump.sh" "$r/scripts/release/" || return 2
    printf '#!/usr/bin/env bash\nexit 0\n' > "$r/scripts/bump-version.sh"
    # the standing release policy autopilot reads: this checkout's reader, and a ladder with no
    # policy (default), one covering every version (FX_POLICY=covers) or one the reader refuses (FX_POLICY=bad)
    mkdir -p "$r/scripts/lib" "$r/contracts" \
        && cp -- "$LIBDIR/release_policy.sh" "$LIBDIR"/release_policy_*.awk "$r/scripts/lib/" || return 2
    {   printf 'ladder:\n'
        case " ${*:4} " in *" FX_POLICY=covers "*|*" FX_POLICY=bad "*)
            printf '  release_policy:\n    name: crux-smoke\n    since: "0.0.0"\n    date: "d"\n    quote: "q"\n'
            printf '    hosts: [lambda, gx10]\n    thinking: ["off"]\n    larger_rows: nightly\n    red_row_needs: ticket\n    ticket_owner: "#1"\n'
            case " ${*:4} " in *" FX_POLICY=bad "*) ;; *) printf '    release_notes: known_failures\n' ;; esac ;;
        esac
        printf '  emergency_scopes:\n'
    } > "$r/contracts/model-capability-ladder-v1.yaml" || return 2
    # model_ladder.sh stub: measures by the apr in the target dir; FX_NO_RECEIPT_HOST / FX_RED_HOST
    cat > "$r/scripts/model_ladder.sh" <<'STUB'
#!/usr/bin/env bash
while [ $# -gt 0 ]; do case "$1" in --host) h=$2; shift 2 ;; --out) o=$2; shift 2 ;; --cells) c=1; shift ;; *) shift ;; esac; done
[ "${c:-0}" = 1 ] || { echo "fixture: no --cells on $h, so the receipt would carry no cells[] (#3715 B1)"; exit 2; }
printf 'ladder host=%s oom=%s flock=%s\n' "$h" "${FX_OOM:-none}" "${FX_FLOCK:-0}" >> "$FX_LOG"
[ "${FX_NO_RECEIPT_HOST:-}" = "$h" ] && { echo "fixture: measured nothing on $h"; exit 2; }
apr="${CARGO_TARGET_DIR:-$PWD/target}/release/apr"
v=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
red=0; [ "${FX_RED_HOST:-}" = "$h" ] && red=1
mkdir -p "$o"
printf '{"host":"%s","version":"%s","apr_version":"%s","executed":2,"red":%s}\n' "$h" "$v" "$("$apr" --version)" "$red" > "$o/$h.json"
[ "$red" = 0 ]
STUB
    # crux_sweep_shards.sh stub (crux mode): measures by the apr it is HANDED (--apr) and writes
    # <out>/<host>-gpu.json, a crux-inference-receipt/v1, plus a meta .json beside it as the real sweep does.
    # FX_NO_RECEIPT_HOST / FX_RED_HOST as above; FX_CRUX_LINE_HOST: the receipt names another binary
    cat > "$r/scripts/crux_sweep_shards.sh" <<'STUB'
#!/usr/bin/env bash
v=""; h=""; a=""; o=""; b=""; c=""
while [ $# -gt 0 ]; do case "$1" in --host) h=$2; shift 2 ;; --apr) a=$2; shift 2 ;; --out) o=$2; shift 2 ;;
    --backend) b=$2; shift 2 ;; --certification) c=$2; shift 2 ;; -*) echo "fixture: unknown argument '$1'"; exit 2 ;; *) v=$1; shift ;; esac; done
[ -n "$v" ] && [ -n "$h" ] && [ -n "$a" ] && [ -n "$o" ] || { echo "fixture: usage"; exit 2; }
[ "$b" = gpu ] || { echo "fixture: --backend '$b', not gpu"; exit 2; }
[ -n "$c" ] && [ -f "$c" ] || { echo "fixture: certification '$c' not found"; exit 2; }
[ -x "$a" ] || { echo "fixture: --apr $a is not executable"; exit 2; }
printf 'crux host=%s v=%s oom=%s flock=%s cert=%s\n' "$h" "$v" "${FX_OOM:-none}" "${FX_FLOCK:-0}" "$c" >> "$FX_LOG"
[ "${FX_NO_RECEIPT_HOST:-}" = "$h" ] && { echo "fixture: measured nothing on $h"; exit 2; }
line=$("$a" --version); [ "${FX_CRUX_LINE_HOST:-}" = "$h" ] && line="apr $v (0badc0de0)"
red=0; [ "${FX_RED_HOST:-}" = "$h" ] && red=1
mkdir -p "$o"
jq -n --arg h "$h" --arg l "$line" --argjson r "$red" \
    '{schema: "crux-inference-receipt/v1", host: $h, apr: {version_line: $l},
      summary: {cells: 4, RED: $r, verdict: (if $r == 0 then "GREEN" else "RED" end)}}' > "$o/$h-gpu.json"
printf '{"models":[]}\n' > "$o/$h-gpu.meta.json"
[ "$red" = 0 ]
STUB
    cp -- "$TMP/judge-stub.sh" "$r/scripts/check_model_ladder.sh" || return 2
    # release_readiness.sh stub (#3715): records its argv; a missing or empty --dogfood-receipt is a
    # caller error (3); otherwise prints FX_RR_LINE (default an ok R8 row) and exits FX_RR_RC
    cat > "$r/scripts/release/release_readiness.sh" <<'STUB'
#!/usr/bin/env bash
printf 'readiness %s\n' "$*" >> "$FX_LOG"
dr=""; while [ $# -gt 0 ]; do case "$1" in --dogfood-receipt) dr=$2; shift 2 ;; *) shift ;; esac; done
[ -n "$dr" ] && [ -f "$dr" ] || { echo "error: no dogfood receipt"; exit 3; }
printf '%s\n' "${FX_RR_LINE:-ok    R8 release-readiness-v1 Pass (fixture)}"
exit "${FX_RR_RC:-0}"
STUB
    printf 'target/\n.dogfood/\n' > "$r/.gitignore"
    # FX_OLD_CERT=same|changed: the parent carries 9.9.8's certification; changed: the prompt set moved since
    case " ${*:4} " in *" FX_OLD_CERT="*)
        mkdir -p "$r/evidence/crux/9.9.8" && printf 'P1\n' > "$r/scripts/prompts.json" \
            && printf '{"prompts":"scripts/prompts.json","prompts_sha256":"%s","apr_commit":"old"}\n' "$(sha256sum < "$r/scripts/prompts.json" | cut -d' ' -f1)" \
                > "$r/evidence/crux/9.9.8/prompt-certification.json" \
            && printf '{}\n' > "$r/evidence/crux/9.9.8/prompt-certification-inventory.json" || return 2 ;;
    esac
    case " ${*:4} " in *" FX_OLD_CERT=changed "*) printf 'P2\n' > "$r/scripts/prompts.json" ;; esac
    printf '[package]\nname = "fx"\nversion = "9.9.8"\nedition = "2021"\n' > "$r/Cargo.toml"
    git init -q --bare -b main "$d/origin.git" && git -C "$r" init -q -b main \
        && git -C "$r" add -A && git -C "$r" commit -q -m parent \
        && sed -i 's/^version = "9.9.8"$/version = "9.9.9"/' "$r/Cargo.toml" || return 2
    # the release commit carries its CRUX prompt certification (prepare_bump's carry-forward); FX_NO_CERT=1: not
    case " ${*:4} " in *" FX_NO_CERT=1 "*) ;; *)
        mkdir -p "$r/evidence/crux/9.9.9" && printf '{"fixture":"certification"}\n' > "$r/evidence/crux/9.9.9/prompt-certification.json" || return 2 ;;
    esac
    git -C "$r" add -A && git -C "$r" commit -q -m 'release: 9.9.9' \
        && git -C "$r" remote add origin "$d/origin.git" && git -C "$r" push -q origin main \
        && git -C "$r" fetch -q origin || return 2
    git -C "$r" rev-parse HEAD > "$d/mc"
    # the fake gx10: its checkout sits at the PARENT, with a stale release dir beside it
    mkdir -p "$d/gx10/src" "$d/gx10/.cache/aprender-release/rel-9.9.7/target" "$d/gx10/.cache/aprender-release/rel-9.9.9/target" || return 2
    # --no-local: a plain local clone walks origin.git/objects and link()s/copies every loose file, so one that
    # leaves that directory mid-walk kills it with "failed to copy file to ...: No such file or directory"
    # (PR runs on a git 2.55 runner, PMAT-7284). A pack-protocol clone reads through the object store instead.
    git clone -q --no-local "$d/origin.git" "$d/gx10/src/aprender" && git -C "$d/gx10/src/aprender" checkout -q --detach HEAD^ || return 2
}
# fx_diag NAME -- what a failed fixture build saw, so the next failure names its cause instead of "could not build"
fx_diag() {
    {   printf 'fixture-diag: %s: git %s; TMP %s (%s entries); row dir %s; loose objects in origin.git: %s\n' "$1" \
            "$(git --version | cut -d' ' -f3)" "$([ -d "$TMP" ] && echo present || echo GONE)" "$(find "$TMP" -mindepth 1 -maxdepth 1 2> /dev/null | wc -l)" \
            "$([ -d "$TMP/$1" ] && echo present || echo GONE)" "$(find "$TMP/$1/origin.git/objects" -type f -path '*/??/*' 2> /dev/null | wc -l)"
        printf 'fixture-diag: %s: git gc/repack/maintenance processes: %s\n' "$1" \
            "$(pgrep -af 'git (gc|repack|maintenance|prune)' 2> /dev/null | head -n 3 | tr '\n' ';')"
        printf 'fixture-diag: %s: %s\n' "$1" "$(df -P "$TMP" 2> /dev/null | tail -n 1)"
    } >&2
}
# fixture NAME AUTOPILOT MODELS_T1 -> fixture_build, and a failed build says what it saw
fixture() {
    fixture_build "$@" && return 0
    local rc=$?
    fx_diag "$1"
    return "$rc"
}

# models NAME AUTOPILOT MODELS_T1 [ENV=VAL ...] -> runs `autopilot.sh 9.9.9 99 models models`
models() {
    local n=$1 d="$TMP/$1"; shift
    fixture "$n" "$1" "$2" "${@:3}" || return 2
    : > "$d/wrap.log"
    shift 2
    ( export RELEASE_AP="$d/ap" RELEASE_EPIC=9002 CARGO_HOME="$TMP/cargo-home" PATH="$TMP/bin:$PATH" \
          FX_MC="$(cat "$d/mc")" FX_GX10_HOME="$d/gx10" MODELS_T1_NEED_KIB=1 FX_LOG="$d/wrap.log" MODELS_T1_LOCK="$d/t1.lock"
      for kv in "$@"; do export "${kv?}"; done
      # FX_HOLD=t1|gx10: another run holds that lock for the whole step (an fd of this subshell, not the step's)
      case "${FX_HOLD:-}" in
          t1)   exec 6>> "$d/t1.lock" && "$FX_REAL_FLOCK" -n 6 || exit 97 ;;
          gx10) exec 6>> "$d/gx10/.cache/aprender-release/.lock" && "$FX_REAL_FLOCK" -n 6 || exit 97 ;;
      esac
      bash "$d/repo/scripts/release/autopilot.sh" 9.9.9 99 models models 6>&- ) > "$d/out.log" 2>&1
    printf '%s\n' "$?" > "$d/rc"
}

# ready NAME AUTOPILOT MODELS_T1 [ENV=VAL ...] -> runs `autopilot.sh 9.9.9 99 readiness readiness` over a
# release worktree that already holds a dogfood receipt (FX_NO_DR=1: none) -- the state `dogfood` leaves
ready() {
    local n=$1 d="$TMP/$1" mc; shift
    fixture "$n" "$1" "$2" || return 2
    shift 2
    : > "$d/wrap.log"; mc=$(cat "$d/mc")
    git -C "$d/repo" worktree add -q --detach "$d/ap/wt" "$mc" || return 2
    case " $* " in *" FX_NO_DR=1 "*) ;; *) mkdir -p "$d/ap/wt/.dogfood" && printf '{}\n' > "$d/ap/wt/.dogfood/receipt-fx.json" || return 2 ;; esac
    # the apr `models` built from MC, where autopilot pins it (\$REPO_ROOT/target) (#3745): the step re-proves its sha and takes the surface from it.
    # FX_APR_SHA stands in a binary built from another commit.
    mkdir -p "$d/repo/target/release" || return 2
    cat > "$d/repo/target/release/apr" <<'STUB'
#!/usr/bin/env bash
case "$*" in
    --version) echo "apr 9.9.9 (${FX_APR_SHA:-${FX_MC:0:9}})" ;;
    "surface --json") echo '{"schema":"apr-cli-surface/v1.1","fixture":true}' ;;
    *) exit 2 ;;
esac
STUB
    chmod +x "$d/repo/target/release/apr" || return 2
    ( export RELEASE_AP="$d/ap" RELEASE_EPIC=9002 CARGO_HOME="$TMP/cargo-home" PATH="$TMP/bin:$PATH" \
          FX_MC="$mc" FX_LOG="$d/wrap.log"
      for kv in "$@"; do export "${kv?}"; done
      bash "$d/repo/scripts/release/autopilot.sh" 9.9.9 99 readiness readiness ) > "$d/out.log" 2>&1
    printf '%s\n' "$?" > "$d/rc"
}

fails=0; rows=0
row() { # row NAME RC MESSAGE
    rows=$((rows + 1))
    if [ "$2" = 0 ]; then printf 'ok    %s\n' "$1"
    elif [ "$2" = 2 ]; then env_die "row $1 could not build its fixture"
    else printf 'FAIL  %s: %s\n' "$1" "$3" >&2; fails=$((fails + 1)); fi
}

# ---- row bodies: TAG AUTOPILOT MODELS_T1 -> 0 green, 1 red (prints why), 2 fixture --------------
# run_dir_built D -> 0 when gx10 built into exactly one rel-9.9.9-<run> dir of its own, and the stale
# same-version rel-9.9.9 an earlier run left was swept, not reused (#5264)
run_dir_built() {
    local b="$1/gx10/.cache/aprender-release" f n=0
    for f in "$b"/rel-9.9.9-*/target/BUILT_FROM; do [ -f "$f" ] && n=$((n + 1)); done
    [ "$n" = 1 ] || { printf 'gx10 built into %s rel-9.9.9-<run> dir(s), not one of its own\n' "$n"; return 1; }
    [ ! -e "$b/rel-9.9.9" ] || { printf 'the stale same-version dir rel-9.9.9 was reused or left, not swept\n'; return 1; }
    return 0
}
green_pair() {
    local n="green-$1" d; d="$TMP/green-$1"
    models "$n" "$2" "$3" "${@:4}" || return 2
    [ "$(cat "$d/rc")" = 0 ] || { printf 'autopilot exited %s: %s\n' "$(cat "$d/rc")" "$(tail -n 1 "$d/ap/STATUS" 2>/dev/null)"; return 1; }
    grep -qF "MODELS GO at $(cat "$d/mc") on lambda and gx10" "$d/ap/STATUS" || { printf 'no "MODELS GO" line\n'; return 1; }
    grep -qF "apr 9.9.9 ($(cut -c1-10 "$d/mc"))" "$d/ap/models-t1/gx10.json" 2>/dev/null \
        || { printf 'gx10 was not measured by the release binary: %s\n' "$(cat "$d/ap/models-t1/gx10.json" 2>/dev/null)"; return 1; }
    run_dir_built "$d" || return 1
    [ ! -e "$d/gx10/src/aprender/target/BUILT_FROM" ] || { printf 'gx10 built into ~/src/aprender/target\n'; return 1; }
    [ ! -e "$d/gx10/.cache/aprender-release/rel-9.9.7" ] || { printf 'the previous release dir rel-9.9.7 was not deleted\n'; return 1; }
    return 0
}
stops() { # TAG AUTOPILOT MODELS_T1 NEEDLE ENV... -> 0 when the step STOPped naming NEEDLE
    local n="$1" d="$TMP/$1" needle=$4 a=$2 m=$3; shift 4
    models "$n" "$a" "$m" "$@" || return 2
    [ "$(cat "$d/rc")" != 0 ] || { printf 'autopilot exited 0 (%s)\n' "$*"; return 1; }
    grep -q 'STOP T-1 model matrix NO-GO' "$d/ap/STATUS" || { printf 'no T-1 STOP: %s\n' "$(tail -n 1 "$d/ap/STATUS")"; return 1; }
    grep -qF -- "$needle" "$d/ap/STATUS" || { printf 'the STOP never said "%s": %s\n' "$needle" "$(grep '^.*MODELS' "$d/ap/STATUS" | tail -n 2 | tr '\n' ' ')"; return 1; }
    return 0
}
unreachable()   { stops "unreach-$1" "$2" "$3" "MODELS gx10 NO-GO: no receipt -- unreachable over SSH" FX_SSH_DOWN=1; }
build_fails()   { stops "build-$1" "$2" "$3" "MODELS lambda NO-GO: no receipt -- BUILD-FAILED" FX_BUILD_FAIL_HOST=lambda; }
build_refused() {
    local rc; stops "refused-$1" "$2" "$3" "MODELS lambda NO-GO: no receipt -- ENV: cargo-memcap refused the build" FX_BUILD_REFUSE_HOST=lambda; rc=$?
    [ "$rc" = 0 ] || return "$rc"
    ! grep -q 'BUILD-FAILED' "$TMP/refused-$1/ap/STATUS" || { printf 'a refused build was named BUILD-FAILED\n'; return 1; }
    grep -q 'rc=2' "$TMP/refused-$1/ap/STATUS" || { printf 'models_t1.sh did not exit 2 (ENV)\n'; return 1; }
    return 0
}
# build_rc TAG RC MSG WANT AP MT -> WANT env: STOP names ENV (exit 2, never BUILD-FAILED); WANT bf: STOP names BUILD-FAILED, never ENV
build_rc() {
    local t="rc-$1" want=$2 d n; d="$TMP/rc-$1"
    if [ "$want" = env ]; then
        stops "$t" "$7" "$8" "MODELS lambda NO-GO: no receipt -- ENV: cargo-memcap refused the build" FX_BUILD_RC_HOST=lambda FX_BUILD_RC="$3" FX_BUILD_MSG="$4" || return $?
        ! grep -q 'BUILD-FAILED' "$d/ap/STATUS" || { printf 'a refusal was named BUILD-FAILED\n'; return 1; }
        grep -q 'rc=2' "$d/ap/STATUS" || { printf 'models_t1.sh did not exit 2 (ENV)\n'; return 1; }
        grep -qE "refused the build \(.* rc $3\)" "$d/ap/STATUS" || { printf 'the refusal did not carry the build exit code %s\n' "$3"; return 1; }
    else
        stops "$t" "$7" "$8" "MODELS lambda NO-GO: no receipt -- BUILD-FAILED" FX_BUILD_RC_HOST=lambda FX_BUILD_RC="$3" FX_BUILD_MSG="$4" || return $?
        ! grep -q 'ENV: cargo-memcap' "$d/ap/STATUS" || { printf 'a real build failure was named ENV\n'; return 1; }
    fi
    return 0
}
# rows: TAG-PREFIX is $1 (real|m-name) so each mutant has its own fixture dirs
r_env_rc2_block()    { build_rc "envrc2-$1" env 2 block x x "$2" "$3"; }
r_env_rc75()         { build_rc "envrc75-$1" env 75 refuse x x "$2" "$3"; }
r_bf_text_rc101()    { build_rc "bftext101-$1" bf 101 refuse x x "$2" "$3"; }
r_bf_rc28_no_text()  { build_rc "bf28-$1" bf 28 none x x "$2" "$3"; }
r_bf_rc2_no_text()   { build_rc "bf2-$1" bf 2 none x x "$2" "$3"; }
r_bf_indented_101()  { build_rc "bfind101-$1" bf 101 indented x x "$2" "$3"; }
r_bf_indented_28()   { build_rc "bfind28-$1" bf 28 indented x x "$2" "$3"; }
r_env_tmpdir()       { build_rc "envtmp-$1" env 2 tmproot x x "$2" "$3"; }
build_tmp_off_root() { mkdir -p "$TMP/fx-rootdisk" || return 2; green_pair "tmproot-$1" "$2" "$3" TMPDIR="$TMP/fx-rootdisk" FX_ROOT_TMP="$TMP/fx-rootdisk"; }
missing()       { stops "missing-$1" "$2" "$3" "MODELS lambda NO-GO: no receipt -- model_ladder.sh wrote no receipt" FX_NO_RECEIPT_HOST=lambda; }
red_cell()      { stops "red-$1" "$2" "$3" "MODELS NO-GO: the judge found red" FX_RED_HOST=gx10; }
decline()       { stops "decline-$1" "$2" "$3" "MODELS NO-GO: the judge DECLINED" FX_JUDGE_DECLINE=1; }
stale()         { stops "stale-$1" "$2" "$3" "MODELS gx10 NO-GO: no receipt -- NOT-THE-RELEASE" FX_STALE_HOST=gx10; }
disk() {
    local rc; stops "disk-$1" "$2" "$3" "MODELS gx10 NO-GO: no receipt -- ENV:" MODELS_T1_NEED_KIB=999999999999; rc=$?
    [ "$rc" = 0 ] || return "$rc"
    ! grep -q '^build host=gx10' "$TMP/disk-$1/wrap.log" || { printf 'gx10 built despite the refusal\n'; return 1; }
    grep -q 'rc=2' "$TMP/disk-$1/ap/STATUS" || { printf 'models_t1.sh did not exit 2 (ENV)\n'; return 1; }
    return 0
}

t1_held() { # another models_t1.sh (a nightly, a release window) holds the run lock: refused before either host
    local rc d="$TMP/t1held-$1"; stops "t1held-$1" "$2" "$3" "MODELS NO-GO: another models_t1.sh holds $d/t1.lock" FX_HOLD=t1; rc=$?
    [ "$rc" = 0 ] || return "$rc"
    grep -q 'rc=2' "$d/ap/STATUS" || { printf 'models_t1.sh did not exit 2\n'; return 1; }
    ! grep -q '^build ' "$d/wrap.log" || { printf 'a leg built under a held run lock: %s\n' "$(grep '^build ' "$d/wrap.log" | tr '\n' ' ')"; return 1; }
    [ -d "$d/gx10/.cache/aprender-release/rel-9.9.7" ] && [ -d "$d/gx10/.cache/aprender-release/rel-9.9.9" ] \
        || { printf "gx10's rel-* were swept under a held run lock\n"; return 1; }
    return 0
}
gx10_held() { # another leg holds gx10's lock: that leg refuses as ENV before its sweep and its build
    local rc d="$TMP/gx10held-$1"; stops "gx10held-$1" "$2" "$3" "MODELS gx10 NO-GO: no receipt -- ENV: busy" FX_HOLD=gx10; rc=$?
    [ "$rc" = 0 ] || return "$rc"
    grep -q 'rc=2' "$d/ap/STATUS" || { printf 'models_t1.sh did not exit 2 (ENV)\n'; return 1; }
    ! grep -q '^build host=gx10' "$d/wrap.log" || { printf 'gx10 built under a held lock\n'; return 1; }
    [ -d "$d/gx10/.cache/aprender-release/rel-9.9.7" ] && [ -d "$d/gx10/.cache/aprender-release/rel-9.9.9" ] \
        || { printf "gx10's rel-* were swept under another leg's lock\n"; return 1; }
    return 0
}

oom_victim() {
    local n="oom-$1" d; d="$TMP/oom-$1"
    models "$n" "$2" "$3" || return 2
    [ "$(cat "$d/rc")" = 0 ] || { printf 'autopilot exited %s: %s\n' "$(cat "$d/rc")" "$(tail -n 1 "$d/ap/STATUS" 2>/dev/null)"; return 1; }
    local h
    for h in lambda gx10; do
        grep -qx "ladder host=$h oom=1000 flock=0" "$d/wrap.log" \
            || { printf '%s ladder did not run under choom -n 1000 alone: %s\n' "$h" "$(grep "^ladder host=$h" "$d/wrap.log" | tr '\n' ' ')"; return 1; }
        grep -qx "build host=$h oom=none flock=0" "$d/wrap.log" \
            || { printf '%s build ran wrapped: %s\n' "$h" "$(grep "^build host=$h" "$d/wrap.log" | tr '\n' ' ')"; return 1; }
    done
    ! grep -q '^flock ' "$d/wrap.log" || { printf 'the wrapper took a flock (it would deadlock the ladder'"'"'s own): %s\n' "$(grep '^flock ' "$d/wrap.log" | head -n 1)"; return 1; }
    return 0
}

# ---- crux measure mode: MODELS_T1_MEASURE=crux -------------------------------------------
ladder_explicit() { green_pair "ladder-$1" "$2" "$3" MODELS_T1_MEASURE=ladder; }
crux_green() {
    local n="crux-green-$1" d mc h; d="$TMP/crux-green-$1"
    models "$n" "$2" "$3" FX_POLICY=covers "${@:4}" || return 2
    mc=$(cat "$d/mc")
    [ "$(cat "$d/rc")" = 0 ] || { printf 'autopilot exited %s: %s\n' "$(cat "$d/rc")" "$(grep 'MODELS' "$d/ap/STATUS" | tail -n 2 | tr '\n' ' ')"; return 1; }
    grep -qF "MODELS GO (CRUX smoke) on lambda and gx10 at ${mc:0:9}: the judge passed both receipts (apr 9.9.9 (${mc:0:9}))" "$d/ap/STATUS" \
        || { printf 'no "MODELS GO (CRUX smoke)" line\n'; return 1; }
    for h in lambda gx10; do
        [ "$(jq -r .apr.version_line "$d/ap/models-t1/$h-gpu.json" 2>/dev/null)" = "apr 9.9.9 (${mc:0:10})" ] \
            || { printf '%s-gpu.json was not measured by the release binary\n' "$h"; return 1; }
        grep -qx "crux host=$h v=9.9.9 oom=1000 flock=0 cert=evidence/crux/9.9.9/prompt-certification.json" "$d/wrap.log" \
            || { printf '%s crux sweep did not run under choom -n 1000 with the certification: %s\n' "$h" "$(grep "^crux host=$h" "$d/wrap.log" | tr '\n' ' ')"; return 1; }
    done
    ! grep -q '^ladder ' "$d/wrap.log" || { printf 'crux mode ran the ladder\n'; return 1; }
    grep -qF -- "--version 9.9.9 --crux $d/ap/models-t1 --cut-commit $mc" "$d/wrap.log" \
        || { printf 'the judge was not asked about the CRUX receipts at the cut: %s\n' "$(grep '^judge' "$d/wrap.log" | tr '\n' ' ')"; return 1; }
    run_dir_built "$d" || return 1
    return 0
}
crux_nocert() {
    local rc; stops "crux-nocert-$1" "$2" "$3" "MODELS NO-GO: no prompt certification for 9.9.9 at evidence/crux/9.9.9/prompt-certification.json -- CRUX smoke cannot be planned" FX_POLICY=covers FX_NO_CERT=1; rc=$?
    [ "$rc" = 0 ] || return "$rc"
    grep -q 'rc=2' "$TMP/crux-nocert-$1/ap/STATUS" || { printf 'models_t1.sh did not exit 2\n'; return 1; }
    ! grep -q '^build ' "$TMP/crux-nocert-$1/wrap.log" || { printf 'a leg built before the precondition\n'; return 1; }
    grep -qF "CERT refused: no earlier" "$TMP/crux-nocert-$1/ap/models-t1.log" || { printf 'the carry was never asked: no "CERT refused: no earlier"\n'; return 1; }
    return 0
}
crux_carried() {
    local d="$TMP/crux-green-carry-$1" f
    crux_green "carry-$1" "$2" "$3" FX_NO_CERT=1 FX_OLD_CERT=same || return $?
    f=$(find "$d" -path '*/evidence/crux/9.9.9/prompt-certification.json' ! -path "$d/gx10/*" | head -n 1)
    [ -n "$f" ] && [ "$(jq -r .apr_commit "$f")" = "$(cat "$d/mc")" ] || { printf 'no carried certification naming the release commit in the local tree (%s)\n' "$f"; return 1; }
    grep -q '^CERT carried: ' "$d/ap/models-t1/gx10.log" || { printf 'gx10 did not make its own copy\n'; return 1; }
}
crux_prompts() {
    local rc d="$TMP/crux-prompts-$1"
    stops "crux-prompts-$1" "$2" "$3" "MODELS NO-GO: no prompt certification for 9.9.9 at evidence/crux/9.9.9/prompt-certification.json -- CRUX smoke cannot be planned" FX_POLICY=covers FX_NO_CERT=1 FX_OLD_CERT=changed; rc=$?
    [ "$rc" = 0 ] || return "$rc"
    grep -qF "CERT refused: scripts/prompts.json is not the prompt set" "$d/ap/models-t1.log" || { printf 'the refusal never named the changed prompt set\n'; return 1; }
    ! grep -q '^build ' "$d/wrap.log" || { printf 'a leg built before the precondition\n'; return 1; }
    [ -z "$(find "$d" -path '*/crux/9.9.9/*')" ] || { printf 'a certification was written for a changed prompt set\n'; return 1; }
}
crux_wrongbin()  { stops "crux-wrongbin-$1" "$2" "$3" "MODELS gx10 NO-GO: the receipt was measured by 'apr 9.9.9 (0badc0de0)', not 'apr 9.9.9 (" FX_POLICY=covers FX_CRUX_LINE_HOST=gx10; }
crux_missing()   { stops "crux-missing-$1" "$2" "$3" "MODELS gx10 NO-GO: no receipt -- crux_sweep_shards.sh wrote no receipt" FX_POLICY=covers FX_NO_RECEIPT_HOST=gx10; }
crux_red()       { stops "crux-red-$1" "$2" "$3" "MODELS NO-GO: the judge found red" FX_POLICY=covers FX_RED_HOST=gx10; }
crux_nopolicy()  { stops "crux-nopol-$1" "$2" "$3" "MODELS NO-GO: the judge judged no CRUX scope for 9.9.9 (no POLICY:/SCOPED: line)" FX_POLICY=covers FX_JUDGE_NO_POLICY=1; }
measure_bogus() { # models_t1.sh's own refusal: autopilot never hands it a mode the policy did not pick, so call it
    local d="$TMP/bogus-$1" mc rc
    fixture "bogus-$1" "$2" "$3" || return 2
    : > "$d/wrap.log"; mc=$(cat "$d/mc")
    # CARGO_TARGET_DIR is the fixture's own: models_t1.sh run directly (no autopilot to set one) would otherwise let the
    # stub build step write its "apr 9.9.9" into a target dir the host exports (guard-cargo#m8 WRONG-TREE on kfocus)
    ( cd "$d/repo" && export CARGO_HOME="$TMP/cargo-home" CARGO_TARGET_DIR="$d/target" PATH="$TMP/bin:$PATH" FX_MC="$mc" FX_GX10_HOME="$d/gx10" \
          MODELS_T1_NEED_KIB=1 FX_LOG="$d/wrap.log" MODELS_T1_MEASURE=bogus MODELS_T1_LOCK="$d/t1.lock"
      bash scripts/release/models_t1.sh 9.9.9 "$mc" "$d/ap/models-t1" ) > "$d/ap/models-t1.log" 2>&1; rc=$?
    [ "$rc" = 2 ] || { printf 'models_t1.sh exited %s, not 2\n' "$rc"; return 1; }
    grep -qF "MODELS_T1_MEASURE='bogus' is neither ladder nor crux" "$d/ap/models-t1.log" || { printf 'the usage refusal never named the value\n'; return 1; }
    ! grep -q '^build ' "$d/wrap.log" || { printf 'a leg built on a bad mode\n'; return 1; }
    return 0
}
# models_t1.sh's host-config refusals (PMAT-7497): called directly, no autopilot, nothing may build and
# nothing may exit 0. The conf is the fixture's COPY beside its copy of the script (no env names a conf).
# $4 is the case: same (LOCAL_HOST == REMOTE_HOST), empty (empty conf), inject (a conf line that runs a
# command must not run it), badchar (a host outside the value regex), nokey (REMOTE_HOST absent while the env
# carries one), printhosts (MODELS_T1_PRINT_HOSTS=1 with a good conf and bad args must not exit 0), dup (a key
# set twice), swapped (LOCAL_HOST=gx10 REMOTE_HOST=lambda: lambda is never the remote), foreign (a pair outside
# the operator's hosts), dash (a value with a leading dash, an ssh option), envfile (a refused conf while every
# env a caller could use to name another conf or pair points at a good one), notme (a good conf run on a box
# that is not LOCAL_HOST). Each case must refuse with ITS OWN message (the needle), so a check that is gone
# cannot hide behind a later one.
hosts_refuse() {
    local d="$TMP/hostsref-$1-$4" mc rc conf="$TMP/hostsref-$1-$4/repo/scripts/release/models_t1_hosts.conf" needle
    local -a pre=()
    fixture "hostsref-$1-$4" "$2" "$3" || return 2
    : > "$d/wrap.log"; mc=$(cat "$d/mc")
    case $4 in
        same) printf 'LOCAL_HOST=gx10\nREMOTE_HOST=gx10\n' > "$conf"; needle='LOCAL_HOST == REMOTE_HOST (gx10)' ;;
        empty) : > "$conf"; needle='missing or empty' ;;
        inject) printf 'LOCAL_HOST=lambda\nREMOTE_HOST=gx10\ntouch %s/PWNED\n' "$d" > "$conf"; needle='has a line that is not LOCAL_HOST=/REMOTE_HOST=' ;;
        badchar) printf 'LOCAL_HOST=lambda\nREMOTE_HOST=gx10;touch %s/PWNED\n' "$d" > "$conf"; needle='REMOTE_HOST value does not match' ;;
        nokey) printf 'LOCAL_HOST=lambda\n' > "$conf"; pre=(REMOTE_HOST=gx10); needle='must set LOCAL_HOST and REMOTE_HOST' ;;
        printhosts) mc="not-a-commit"; needle="'not-a-commit' is not a commit" ;;
        dup) printf 'LOCAL_HOST=lambda\nREMOTE_HOST=gx10\nLOCAL_HOST=kfocus\n' > "$conf"; needle='LOCAL_HOST set twice' ;;
        swapped) printf 'LOCAL_HOST=gx10\nREMOTE_HOST=lambda\n' > "$conf"; needle='REMOTE_HOST=lambda is not one of gx10 kfocus jetson' ;;
        foreign) printf 'LOCAL_HOST=foo\nREMOTE_HOST=bar\n' > "$conf"; needle='LOCAL_HOST=foo is not one of lambda gx10 kfocus jetson' ;;
        dash) printf 'LOCAL_HOST=lambda\nREMOTE_HOST=-gx10\n' > "$conf"; needle='REMOTE_HOST value does not match' ;;
        envfile) printf 'LOCAL_HOST=lambda\nREMOTE_HOST=gx10\n' > "$d/good.conf"; printf 'LOCAL_HOST=gx10\nREMOTE_HOST=gx10\n' > "$conf"
                 pre=(MODELS_T1_HOSTS_FILE="$d/good.conf" MODELS_T1_HOSTS_CONF="$d/good.conf" MODELS_T1_CONF="$d/good.conf" LOCAL_HOST=lambda REMOTE_HOST=gx10)
                 needle='LOCAL_HOST == REMOTE_HOST (gx10)' ;;
        notme) pre=(FX_LOCAL_HOSTNAME=gx10-a5b5); needle="this machine identifies as 'gx10', not LOCAL_HOST=lambda" ;;
        *) return 2 ;;
    esac
    ( cd "$d/repo" && export CARGO_HOME="$TMP/cargo-home" CARGO_TARGET_DIR="$d/target" PATH="$TMP/bin:$PATH" FX_MC="$mc" FX_GX10_HOME="$d/gx10" \
          MODELS_T1_NEED_KIB=1 FX_LOG="$d/wrap.log" MODELS_T1_LOCK="$d/t1.lock" MODELS_T1_PRINT_HOSTS=1 "${pre[@]}"
      bash scripts/release/models_t1.sh 9.9.9 "$mc" "$d/ap/models-t1" ) > "$d/ap/models-t1.log" 2>&1; rc=$?
    [ "$rc" = 2 ] || { printf 'models_t1.sh exited %s, not 2\n' "$rc"; return 1; }
    grep -qF -- "$needle" "$d/ap/models-t1.log" || { printf 'the refusal never said "%s": %s\n' "$needle" "$(head -n 1 "$d/ap/models-t1.log")"; return 1; }
    [ ! -e "$d/PWNED" ] || { printf 'a conf line was EXECUTED\n'; return 1; }
    ! grep -q '^build ' "$d/wrap.log" || { printf 'a leg built on a refused host config\n'; return 1; }
    ! grep -q 'MODELS GO' "$d/ap/models-t1.log" || { printf 'refused config still printed GO\n'; return 1; }
    ! grep -q '^hosts ' "$d/ap/models-t1.log" || { printf 'the script printed a host pair instead of judging\n'; return 1; }
    return 0
}
hosts_same()  { hosts_refuse "$1" "$2" "$3" same; }
hosts_empty() { hosts_refuse "$1" "$2" "$3" empty; }
hosts_inject() { hosts_refuse "$1" "$2" "$3" inject; }
hosts_badchar() { hosts_refuse "$1" "$2" "$3" badchar; }
hosts_nokey() { hosts_refuse "$1" "$2" "$3" nokey; }
hosts_print() { hosts_refuse "$1" "$2" "$3" printhosts; }
hosts_dup() { hosts_refuse "$1" "$2" "$3" dup; }
hosts_swapped() { hosts_refuse "$1" "$2" "$3" swapped; }
hosts_foreign() { hosts_refuse "$1" "$2" "$3" foreign; }
hosts_dash() { hosts_refuse "$1" "$2" "$3" dash; }
hosts_envfile() { hosts_refuse "$1" "$2" "$3" envfile; }
hosts_notme() { hosts_refuse "$1" "$2" "$3" notme; }
# ssh REMOTE_HOST reaches a box that is not REMOTE_HOST (an ssh alias pointing home): that leg refuses as ENV
# before its lock, its sweep and its build, so one machine is never measured twice under two names
hosts_remote_notme() {
    local rc d="$TMP/ridnotme-$1"
    stops "ridnotme-$1" "$2" "$3" "MODELS gx10 NO-GO: no receipt -- ENV: ssh gx10 reached a host that identifies as 'lambda'" FX_REMOTE_HOSTNAME=noah-Lambda-Vector; rc=$?
    [ "$rc" = 0 ] || return "$rc"
    grep -q 'rc=2' "$d/ap/STATUS" || { printf 'models_t1.sh did not exit 2 (ENV)\n'; return 1; }
    ! grep -q '^build host=gx10' "$d/wrap.log" || { printf 'the remote leg built on a box that is not gx10\n'; return 1; }
    [ -d "$d/gx10/.cache/aprender-release/rel-9.9.7" ] || { printf "the remote leg swept rel-* on a box that is not gx10\n"; return 1; }
    return 0
}
crux_env() { crux_green "$1-env" "$2" "$3" MODELS_T1_MEASURE=ladder; } # the policy picks the mode, not the caller's env
policy_bad() { # a policy block the reader refuses: STOP before anything is built or measured
    local d="$TMP/polbad-$1"
    models "polbad-$1" "$2" "$3" FX_POLICY=bad || return 2
    [ "$(cat "$d/rc")" != 0 ] || { printf 'autopilot exited 0\n'; return 1; }
    grep -qF 'STOP the standing release policy cannot be judged for 9.9.9' "$d/ap/STATUS" || { printf 'no policy STOP: %s\n' "$(tail -n 1 "$d/ap/STATUS")"; return 1; }
    ! grep -qE '^(build|ladder|crux) ' "$d/wrap.log" || { printf 'something was built or measured under an unreadable policy\n'; return 1; }
    return 0
}

# ---- readiness (#3715): release-readiness-v1 at T-1, its own step after models -------------------
r_goes() { # TAG AUTOPILOT MODELS_T1 WORD LINE ENV... -> 0 when the step continued and said READINESS WORD
    local n="$1" d="$TMP/$1" word=$4 line=$5 a=$2 m=$3 mc; shift 5
    ready "$n" "$a" "$m" "$@" || return 2
    mc=$(cat "$d/mc")
    [ "$(cat "$d/rc")" = 0 ] || { printf 'autopilot exited %s: %s\n' "$(cat "$d/rc")" "$(tail -n 1 "$d/ap/STATUS" 2>/dev/null)"; return 1; }
    grep -qF -- "$line" "$d/ap/STATUS" || { printf 'the R8 row "%s" never reached STATUS\n' "$line"; return 1; }
    grep -qF "READINESS $word at $mc" "$d/ap/STATUS" || { printf 'no "READINESS %s" line: %s\n' "$word" "$(tail -n 1 "$d/ap/STATUS")"; return 1; }
    grep -qF -- "--version 9.9.9 --commit $mc --receipts $d/ap/models-t1 --dogfood-receipt .dogfood/receipt-fx.json" "$d/wrap.log" \
        || { printf 'the wrapper was not asked about the release: %s\n' "$(grep '^readiness' "$d/wrap.log")"; return 1; }
    grep -qF -- "--surface $d/ap/surface-t1.json" "$d/wrap.log" \
        || { printf 'the wrapper was not given the candidate surface: %s\n' "$(grep '^readiness' "$d/wrap.log")"; return 1; }
    grep -qF '"fixture":true' "$d/ap/surface-t1.json" 2>/dev/null || { printf 'surface-t1.json is not the release apr surface\n'; return 1; }
    return 0
}
r_stops() { # TAG AUTOPILOT MODELS_T1 NEEDLE ENV... -> 0 when the step STOPped naming NEEDLE
    local n="$1" d="$TMP/$1" needle=$4 a=$2 m=$3; shift 4
    ready "$n" "$a" "$m" "$@" || return 2
    [ "$(cat "$d/rc")" != 0 ] || { printf 'autopilot exited 0 (%s)\n' "$*"; return 1; }
    grep -qF -- "STOP $needle" "$d/ap/STATUS" || { printf 'the STOP never said "%s": %s\n' "$needle" "$(tail -n 1 "$d/ap/STATUS")"; return 1; }
    return 0
}
r_pass()    { r_goes "rpass-$1" "$2" "$3" ok "ok    R8 release-readiness-v1 Pass"; }
r_warn()    { r_stops "rwarn-$1" "$2" "$3" "T-1 release-readiness-v1 printed a WARN R8 row" 'FX_RR_LINE=WARN  R8 REPORT-ONLY fixture Fail'; }
r_fail()    { r_stops "rfail-$1" "$2" "$3" "T-1 release-readiness-v1 rc=1" FX_RR_RC=1 'FX_RR_LINE=FAIL  R8 fixture Fail'; }
r_decline() { r_stops "rdecl-$1" "$2" "$3" "T-1 release-readiness-v1 rc=2" FX_RR_RC=2 'FX_RR_LINE=FAIL  R8 fixture decline'; }
r_no_dr()   { r_stops "rnodr-$1" "$2" "$3" "T-1 readiness: no dogfood receipt" FX_NO_DR=1; }
r_stale()   { # an apr built from another commit: its surface would derive another release's cells
    r_stops "rstale-$1" "$2" "$3" "T-1 readiness: $TMP/rstale-$1/repo/target/release/apr is not built from" FX_APR_SHA=000000000 || return $?
    ! grep -q '^readiness' "$TMP/rstale-$1/wrap.log" || { printf 'the wrapper ran on a stale binary surface\n'; return 1; }
}

# ---- the rows ---------------------------------------------------------------------------------
for spec in "green-pair green_pair" "gx10-unreachable unreachable" "build-fails build_fails" "build-refused build_refused" \
            "build-refused-rc2-block r_env_rc2_block" "build-refused-rc75 r_env_rc75" "build-text-rc101-is-build-failed r_bf_text_rc101" \
            "build-rc28-no-text-is-build-failed r_bf_rc28_no_text" "build-rc2-no-text-is-build-failed r_bf_rc2_no_text" \
            "build-indented-text-rc101-is-build-failed r_bf_indented_101" "build-indented-text-rc28-is-build-failed r_bf_indented_28" \
            "build-tmpdir-off-root build_tmp_off_root" "build-refused-tmpdir-is-env r_env_tmpdir" \
            "missing-receipt missing" "red-cell red_cell" "judge-decline decline" \
            "stale-binary stale" "disk-refusal disk" "t1-lock-held t1_held" "gx10-lock-held gx10_held" "oom-victim oom_victim" \
            "ladder-explicit ladder_explicit" "measure-bogus measure_bogus" "hosts-local-eq-remote-exit2 hosts_same" "hosts-empty-conf-refuses hosts_empty" "hosts-conf-line-not-run hosts_inject" "hosts-bad-char-refused hosts_badchar" "hosts-missing-key-refused hosts_nokey" "hosts-print-hosts-no-exit0 hosts_print" \
            "hosts-duplicate-key-refused hosts_dup" "hosts-swapped-pair-refused hosts_swapped" "hosts-foreign-pair-refused hosts_foreign" \
            "hosts-leading-dash-refused hosts_dash" "hosts-env-cannot-name-a-conf hosts_envfile" "hosts-local-identity-refused hosts_notme" \
            "hosts-remote-identity-refused hosts_remote_notme" "crux-green-pair crux_green" \
            "crux-no-certification crux_nocert" "crux-certification-carried crux_carried" "crux-prompts-changed crux_prompts" "crux-wrong-binary crux_wrongbin" \
            "crux-missing-gx10-receipt crux_missing" "crux-red-receipt crux_red" "crux-judge-no-policy crux_nopolicy" \
            "crux-env-cannot-override crux_env" "policy-unreadable-stops policy_bad"; do
    set -- $spec
    msg=$($2 real "$AUTOPILOT" "$MODELS"); row "$1" "$?" "$msg"
done
for spec in "readiness-pass r_pass" "readiness-warn-stops r_warn" "readiness-fail-stops r_fail" \
            "readiness-decline-stops r_decline" "readiness-no-dogfood-receipt r_no_dr" \
            "readiness-stale-apr-stops r_stale"; do
    set -- $spec
    msg=$($2 real "$AUTOPILOT" "$MODELS"); row "$1" "$?" "$msg"
done

# ---- T-4: R7, extracted and run on a tagged tree (R311a/R319a: never a tag blocker) -----------
# r7 FNSRC NAME HOSTS RED [ENV=VAL ...] -> rule_r7's output in $TMP/r7-NAME/out, its rc in .../rc,
# and any unexpected judge invocations in .../judge.log.
# HOSTS: the hosts whose receipt is committed; RED: the one committed red ("-" for none);
# "nojudge" as a host drops the judge from the tree.
r7() {
    local src=$1 d="$TMP/r7-$2" hosts=$3 redh=$4 h; shift 4
    mkdir -p "$d/tree/scripts" "$d/tree/evidence/dogfood/models/9.9.9" || return 2
    : > "$d/judge.log" || return 2
    sed -n '/^rule_r7() {/,/^}/p' "$src" > "$d/fn.sh" || return 2
    [ -s "$d/fn.sh" ] || return 2
    case " $hosts " in *" nojudge "*) ;; *) cp -- "$TMP/judge-stub.sh" "$d/tree/scripts/check_model_ladder.sh" ;; esac
    for h in $hosts; do
        [ "$h" = nojudge ] && continue
        printf '{"host":"%s","version":"9.9.9","apr_version":"apr 9.9.9 (fixture)","executed":2,"red":%s}\n' \
            "$h" "$([ "$redh" = "$h" ] && echo 1 || echo 0)" > "$d/tree/evidence/dogfood/models/9.9.9/$h.json"
    done
    ( export FX_LOG="$d/judge.log"
      for kv in "$@"; do export "${kv?}"; done
      unset PUBLISH_PREFLIGHT_LADDER_JUDGE
      . "$d/fn.sh"; cd / && rule_r7 "$d/tree" 9.9.9 ) > "$d/out" 2>&1
    printf '%s\n' "$?" > "$d/rc"
}
r7_expect() { # NAME WANT_RC NEEDLE -> 0 when rule_r7 answered WANT_RC, said NEEDLE, and never ran the judge
    local d="$TMP/r7-$1"
    [ "$(cat "$d/rc")" = "$2" ] || { printf 'rule_r7 rc=%s, want %s: %s\n' "$(cat "$d/rc")" "$2" "$(head -n 1 "$d/out")"; return 1; }
    grep -qF -- "$3" "$d/out" || { printf 'rule_r7 never said "%s": %s\n' "$3" "$(head -n 2 "$d/out" | tr '\n' ' ')"; return 1; }
    [ ! -s "$d/judge.log" ] || { printf 'rule_r7 invoked the model-matrix judge at tag time: %s\n' "$(head -n 1 "$d/judge.log")"; return 1; }
    return 0
}
r7_green()   { r7 "$2" "green-$1" "lambda gx10" - || return 2; r7_expect "green-$1" 0 "ok    R7 not a tag gate for 9.9.9"; }
r7_red()     { r7 "$2" "red-$1" "lambda gx10" gx10 || return 2; r7_expect "red-$1" 0 "ok    R7 not a tag gate for 9.9.9"; }
r7_missing() { r7 "$2" "missing-$1" "lambda" - || return 2; r7_expect "missing-$1" 0 "ok    R7 not a tag gate for 9.9.9"; }
r7_decline() { r7 "$2" "decline-$1" "lambda gx10" - FX_JUDGE_DECLINE=1 || return 2; r7_expect "decline-$1" 0 "ok    R7 not a tag gate for 9.9.9"; }
r7_nojudge() { r7 "$2" "nojudge-$1" "lambda gx10 nojudge" - || return 2; r7_expect "nojudge-$1" 0 "ok    R7 not a tag gate for 9.9.9"; }
for spec in "r7-green r7_green" "r7-red r7_red" "r7-missing r7_missing" "r7-decline r7_decline" "r7-no-judge r7_nojudge"; do
    set -- $spec
    msg=$($2 real "$PREFLIGHT"); row "$1" "$?" "$msg"
done

# ---- PMAT-7284: how the fixture builder clones, and what a failed build reports ---------------------
# A git shim logs every call and, with FX_CLONE_FAIL=1, fails a clone with the error the PR runs printed.
FX_REAL_GIT=$(command -v git); export FX_REAL_GIT
mkdir -p "$TMP/fx-shim"
cat > "$TMP/fx-shim/git" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FX_GITLOG"
if [ "${FX_CLONE_FAIL:-0}" = 1 ]; then
    for a in "$@"; do [ "$a" = clone ] && { echo "fatal: failed to copy file to 'x/.git/objects/4f/57': No such file or directory" >&2; exit 128; }; done
fi
exec "$FX_REAL_GIT" "$@"
STUB
chmod +x "$TMP/fx-shim/git"
fx_clone_row() { # -> 0 when the fixture's gx10 clone goes through the pack protocol, not a loose-file walk
    ( PATH="$TMP/fx-shim:$PATH" FX_GITLOG="$TMP/fx-clone.log" fixture fx-clone "$AUTOPILOT" "$MODELS" ) > /dev/null 2>&1 || { printf 'the fixture did not build\n'; return 2; }
    grep -qE '^clone -q --no-local .*origin\.git' "$TMP/fx-clone.log" || { printf 'gx10 was cloned with a local object walk: %s\n' "$(grep '^clone' "$TMP/fx-clone.log" | head -n 1)"; return 1; }
}
fx_diag_row() { # -> 0 when a failed build returns 2 AND says what it saw
    local out frc
    out=$( ( PATH="$TMP/fx-shim:$PATH" FX_GITLOG="$TMP/fx-fail.log" FX_CLONE_FAIL=1 fixture fx-fail "$AUTOPILOT" "$MODELS" ) 2>&1 ); frc=$?
    [ "$frc" = 2 ] || { printf 'a failed clone returned %s, not 2\n' "$frc"; return 1; }
    grep -q '^fixture-diag: fx-fail: git .*TMP present' <<< "$out" || { printf 'no fixture-diag line: %s\n' "$(head -n 2 <<< "$out" | tr '\n' ' ')"; return 1; }
}
msg=$(fx_clone_row); row "fixture-clone-no-local" "$?" "$msg"
msg=$(fx_diag_row);  row "fixture-failure-diagnosed" "$?" "$msg"

# ---- the mutants ------------------------------------------------------------------------------
# mutant NAME SRC ANCHOR REPLACEMENT ROWFN [autopilot] -- replace ANCHOR's first line, run ROWFN
mutant() {
    local name=$1 src=$2 anchor=$3 repl=$4 fn=$5 which=${6:-models} m="$TMP/m-$1.sh" msg mrc
    python3 - "$src" "$m" "$anchor" "$repl" <<'PY' || env_die "$name mutant"
import sys
src, dst, anchor, repl = sys.argv[1:5]
s = open(src).read()
assert s.count(anchor) == 1, anchor
open(dst, "w").write(s.replace(anchor, repl, 1))
PY
    cmp -s "$src" "$m" && env_die "$name mutant is identical to its source"
    case "$which" in
        autopilot) msg=$($fn "m-$name" "$m" "$MODELS"); mrc=$? ;;
        preflight) msg=$($fn "m-$name" "$m"); mrc=$? ;;
        *)         msg=$($fn "m-$name" "$AUTOPILOT" "$m"); mrc=$? ;;
    esac
    [ "$mrc" = 2 ] && env_die "$name mutant could not build its fixture"
    [ "$mrc" != 0 ]; row "mutant $name is killed by $fn (${msg:-survived})" "$?" "the mutant PASSED -- the row does not discriminate"
}
mutant shared-target    "$MODELS" "$A_SHARED" 'export CARGO_TARGET_DIR="\$repo/target"' green_pair
mutant no-255-reason    "$MODELS" "$A_255" 'elif false; then' unreachable
mutant build-ignored    "$MODELS" "$A_BUILD" '        || true' build_fails
mutant guard-any-rc "$MODELS" '        case $brc in 2|28|75)' '        case $brc in *)' r_bf_text_rc101
mutant guard-text-ignored "$MODELS" "$A_MEMGREP" '    if [ "$brc" -ne 0 ] && true; then' r_bf_rc28_no_text
mutant guard-text-ignored-rc2 "$MODELS" "$A_MEMGREP" '    if [ "$brc" -ne 0 ] && true; then' r_bf_rc2_no_text
mutant guard-text-unanchored "$MODELS" "$A_MEMGREP" '    if [ "$brc" -ne 0 ] && grep -qE '"'"'(cargo-memcap: (REFUSED|CANNOT MEASURE|.*the job is NOT started)|error)'"'"' -- "$blog"; then' r_bf_rc28_no_text
mutant guard-text-unanchored-indent "$MODELS" "$A_MEMGREP" '    if [ "$brc" -ne 0 ] && grep -qE '"'"'cargo-memcap: (REFUSED|CANNOT MEASURE|.*the job is NOT started)'"'"' -- "$blog"; then' r_bf_indented_28
mutant guard-101-is-refusal-text "$MODELS" '        case $brc in 2|28|75)' '        case $brc in 2|28|75|101)' r_bf_text_rc101
mutant guard-drops-75 "$MODELS" '        case $brc in 2|28|75)' '        case $brc in 2|28)' r_env_rc75
mutant guard-drops-2 "$MODELS" '        case $brc in 2|28|75)' '        case $brc in 28|75)' r_env_rc2_block
mutant refusal-is-build "$MODELS" '        case $brc in 2|28|75)' '        case $brc in 99)' build_refused
mutant guard-drops-tmpdir-text "$MODELS" "$A_MEMGREP" '    if [ "$brc" -ne 0 ] && grep -qE '"'"'^cargo-memcap: (REFUSED|CANNOT MEASURE)'"'"' -- "$blog"; then' r_env_tmpdir
mutant build-keeps-tmpdir "$MODELS" 'TMPDIR="$tdir/tmp" cargo build' 'cargo build' build_tmp_off_root
mutant no-receipt-ok    "$MODELS" "$A_NORCPT" '        continue' missing
mutant red-is-go        "$MODELS" "$A_RED" '    *) ;; 99) echo' red_cell
mutant decline-is-go    "$MODELS" "$A_DECLINE" '    2) ;; 98) echo "' decline
mutant no-version-proof "$MODELS" "$A_PROOF" 'true || { echo "MODELS-LEG $REMOTE_HOST NOT-THE-RELEASE' stale
mutant no-disk-check    "$MODELS" "$A_DISK" 'if false; then' disk
mutant no-run-lock      "$MODELS" "$A_LLOCK" 'true || { echo "MODELS NO-GO: another models_t1.sh holds $LOCK' t1_held
mutant no-gx10-lock     "$MODELS" "$A_RLOCK" 'true || { echo "MODELS-LEG $REMOTE_HOST ENV: busy' gx10_held
mutant shared-rel-dir   "$MODELS" "$A_RUNDIR" 'dir="\$base/rel-$ver"' green_pair
mutant autopilot-no-die "$AUTOPILOT" "$A_DIE" '  [ $rc -eq $rc ] || die "T-1 model matrix NO-GO' red_cell autopilot
mutant readiness-no-die  "$AUTOPILOT" "$A_RDIE" '  [ $rc -eq $rc ] || die "T-1 release-readiness-v1' r_fail autopilot
mutant readiness-no-dr   "$AUTOPILOT" "$A_RNODR" '  true || die "T-1 readiness: no dogfood receipt' r_no_dr autopilot
mutant readiness-any-apr "$AUTOPILOT" "$A_RAPR" '    || true || die "T-1 readiness: $TD/release/apr is not built from' r_stale autopilot
mutant ap-ignores-policy "$AUTOPILOT" "$A_POLM" '  local measure=ladder' crux_green autopilot
mutant ap-env-overrides  "$AUTOPILOT" "$A_POLENV" '  MODELS_T1_MEASURE=${MODELS_T1_MEASURE:-$measure} bash scripts/release/models_t1.sh' crux_env autopilot
mutant ap-policy-no-die  "$AUTOPILOT" "$A_POLDIE" 'AP_POLICY=$(ap_policy_applies "$V" 2>> "$LOG") || true; : ' policy_bad autopilot
mutant no-choom         "$MODELS" "$A_CHOOM_R" 'bash scripts/model_ladder.sh --host $REMOTE_HOST' oom_victim
mutant wrapper-flock    "$MODELS" "$A_CHOOM_L" '    flock /tmp/apr-gpu.lock choom -n 1000 -- bash scripts/model_ladder.sh --host "$LOCAL_HOST"' oom_victim
mutant no-cells-remote   "$MODELS" "$A_CELLS_R" 'bash scripts/model_ladder.sh --host $REMOTE_HOST --out' green_pair
mutant no-cells-local    "$MODELS" "$A_CELLS_L" 'bash scripts/model_ladder.sh --host "$LOCAL_HOST" --out' green_pair
mutant r7-blocks-tag    "$PREFLIGHT" "$R_NOT_GATE" '    echo "FAIL  R7 model matrix NOT green for $version"; return 1' r7_red preflight
mutant r7-runs-judge    "$PREFLIGHT" "$R_NOT_GATE" '    bash "$1/scripts/check_model_ladder.sh" --version "$version" >/dev/null 2>&1 || true; echo "ok    R7 not a tag gate for $version"' r7_green preflight
mutant crux-bogus-ok        "$MODELS" "$C_BOGUS" '    *) MEASURE=ladder ;;' measure_bogus
mutant crux-no-cert-check   "$MODELS" "$C_CERT" '    true \' crux_nocert
mutant crux-any-binary      "$MODELS" "$C_VER" '            :' crux_wrongbin
mutant crux-no-policy-ok    "$MODELS" "$C_POLICY" '       if false; then' crux_nopolicy
mutant crux-local-ladder    "$MODELS" "$C_LOCAL" '        choom -n 1000 -- bash scripts/model_ladder.sh --cells --host "$LOCAL_HOST"' crux_green
mutant crux-no-choom        "$MODELS" "$C_CHOOM_R" 'crux) bash scripts/crux_sweep_shards.sh' crux_green
mutant crux-sweep-into-out  "$MODELS" "$C_SUBDIR" '        local lrc cdir="$out"' crux_green
mutant crux-judge-ladder    "$MODELS" "$C_JCRUX" 'CRUX_CERT="$CERT" bash scripts/check_model_ladder.sh --version "$ver" --receipts "$out"' crux_green
mutant crux-no-cut-commit   "$MODELS" "$C_CUT" '--crux "$out"' crux_green
mutant crux-ladder-wording  "$MODELS" "$C_NAME" '    MEASURER=model_ladder.sh' crux_missing
mutant crux-remote-rcpt-name "$MODELS" "$C_RRCPT" 'if [ -f "\$dir/out/$REMOTE_HOST.json" ]; then' crux_green
mutant crux-no-local-carry  "$MODELS" "$C_LCARRY" 'false' crux_carried
mutant crux-no-remote-carry "$MODELS" "$C_RCARRY" ': || {' crux_carried
# the host-config checks (PMAT-7497): each one removed must turn its own row red
mutant hosts-conf-from-env  "$MODELS" "$H_CONF" 'mt_conf="${MODELS_T1_HOSTS_FILE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/models_t1_hosts.conf}"' hosts_envfile
mutant hosts-empty-ok       "$MODELS" "$H_EMPTY" 'true || {' hosts_empty
mutant hosts-no-reset       "$MODELS" "$H_RESET" ': # inherited values survive' hosts_nokey
mutant hosts-sourced        "$MODELS" "$H_READ" 'done < /dev/null; . "$mt_conf"' hosts_inject
mutant hosts-nondata-skipped "$MODELS" "$H_NONDATA" '        *) continue ;;' hosts_inject
mutant hosts-dash-allowed   "$MODELS" "$H_RE" '    [[ $mt_v =~ ^[a-z0-9-]+$ ]] || {' hosts_dash
mutant hosts-dup-allowed    "$MODELS" "$H_DUP" '    true || {' hosts_dup
mutant hosts-nokey-ok       "$MODELS" "$H_NOKEY" 'true || {' hosts_nokey
mutant hosts-same-ok        "$MODELS" "$H_SAME" 'true || {' hosts_same
mutant hosts-any-local      "$MODELS" "$H_LALLOW" 'case $LOCAL_HOST in *)' hosts_foreign
mutant hosts-any-remote     "$MODELS" "$H_RALLOW" 'case $REMOTE_HOST in *)' hosts_swapped
mutant hosts-no-local-id    "$MODELS" "$H_LID" 'true || {' hosts_notme
mutant hosts-no-remote-id   "$MODELS" "$H_RID" 'true || { echo "MODELS-LEG $REMOTE_HOST ENV: ssh' hosts_remote_notme

# HERMETIC: no fixture may write into a CARGO_TARGET_DIR the host exports (guard-cargo#m8 WRONG-TREE, PMAT-5817)
rows=$((rows + 1))
if [ "$(inh_state)" != "$inh_before" ]; then printf 'FAIL  hermetic: the table changed the exported CARGO_TARGET_DIR (%s)\n' "${CARGO_TARGET_DIR:-}" >&2; fails=$((fails + 1)); fi

# VACUITY FLOOR: a table that ran fewer rows than it declares is not a pass.
[ "$rows" -ge 60 ] || { printf 'VACUOUS %s row(s) ran, fewer than the 60 declared\n' "$rows" >&2; exit 1; }
[ "$fails" -eq 0 ] || { printf 'RED   %s of %s row(s) failed\n' "$fails" "$rows" >&2; exit 1; }
printf 'PASS  %s row(s): T-1 model matrix checks hold, and R7 is not a tag blocker at T-4 (R311a/R319a)\n' "$rows"
