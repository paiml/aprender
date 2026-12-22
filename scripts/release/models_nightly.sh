#!/usr/bin/env bash
# models_nightly.sh -- the models lane's nightly producer (#4721, 0702-P4). The nightly train reads one
# lane per release gate; the models lane (models_t1.sh's GPU-host ladder, preflight R7) had no producer
# on main, so it printed not_measured every night. This is that producer.
#
# THE SAME ENTRY POINT RELEASE DAY RUNS. --run executes models_t1.sh AS IT IS AT C (main's head):
# both GPU-host ladder legs (one local, one over SSH), its own build, its own binary proof, its own judge. Nothing
# here measures a model; this file only runs C's measurer and carries its result to the train.
#
# WHY A RELAY. The GPU hosts are not Actions runners, and the train reads only Actions runs on main.
#   GPU host --run      measure C with C's models_t1.sh, classify, write a bundle to <work>/pending/<C>
#   GPU host --publish  commit pending bundles to branch nightly-evidence as models/<C>/ (never forced)
#   CI       --relay    models-nightly.yml, at C: fetch models/<C>, verify it, replay the verdict from the
#                       raw evidence, and hand the state to the `models` job. No bundle, a bundle that
#                       fails a check, or a replay that disagrees is not_measured: never a pass.
#   --run and --publish are separate so that the measuring step never sees the push credential: the
#   host's units keep the credential out of the measuring sandbox (the infra ticket, not this file).
#
# THE VERDICT (classify, run identically on the GPU host and in the relay, over the bundle's own files):
#   green         models_t1 exit 0 and its GO line at C, and both receipts bound to "apr <v> (<sha9>)"
#                 with executed > 0 and red == 0
#   red           a bound receipt with red cells, a build failure, a binary that is not C, a receipt
#                 measured by another binary, a ladder that exited 0/1 with no receipt, or the judge
#                 finding red/missing cells on two bound receipts. Red dominates, as in the judge.
#   not_measured  everything else: a host unreachable, a disk refusal (ENV), a judge DECLINE or DEFER
#                 (the judge's own "not green, not red"), a ladder decline, a timeout, an unknown exit,
#                 or a red seen while another models_t1.sh was running (it shares the remote leg's rel-* dirs).
#
# TWO MEASURE MODES (--measure, for --run and --relay; default ladder). Each has its own bundle path, so the
# same C can hold both and neither run skips for the other:
#   ladder  pending/<C> -> models/<C>       the full GPU-host ladder (MODELS_T1_SCOPE=none), receipts
#                                           <host>.json; its red rows go to tickets (--tickets)
#   crux    pending-crux/<C> -> models-crux/<C>   release day's own call: MODELS_T1_MEASURE=crux and no scope,
#                                           receipts <host>-gpu.json (crux-inference-receipt/v1), GO line
#                                           "MODELS GO (CRUX smoke) on ...". It is the rehearsal's models
#                                           lane (C332 a): a CRUX-smoke red stops a release, so --tickets
#                                           refuses a crux bundle rather than file it as a known failure.
#   --publish commits every pending bundle of both modes in one push.
#
# NO REGISTRY TOKEN: --run and --publish refuse (exit 3) where one is reachable -- a token in the env, a
# READABLE credentials{,.toml} under CARGO_HOME or $HOME/.cargo, or a token line in CARGO_HOME's config.
# Readable, not present: a sandbox that masks the file (InaccessiblePaths=) leaves an unreadable node at
# its path, and that is no token (#5062).
# PLANTED FAILURE: --relay --plant-red (workflow_dispatch plant_red) turns the lane red whatever the
# bundle says, so the train is shown to read this lane red. A planted run on C IS the newest run on C.
#
# usage:
#   models_nightly.sh --run --repo DIR --work DIR [--commit SHA] [--timeout SECONDS] [--measure ladder|crux]
#   models_nightly.sh --publish --repo DIR --work DIR
#   models_nightly.sh --relay --commit SHA --out DIR [--evidence DIR] [--plant-red] [--measure ladder|crux]   (cwd: a checkout)
#   models_nightly.sh --tickets --commit SHA --evidence BUNDLE --out FILE   open/update the issue of each red row (gh)
#   models_nightly.sh --self-test   the case table (fixture repos, no network, no GPU)
#   models_nightly.sh --mutants     each planted mutant must turn the case table RED
# exit: 0 done (a bundle written, published or relayed, whatever its state) · 2 failed · 3 refused
set -uo pipefail
SCRIPT_PATH=$(readlink -f -- "$0")
EV_BRANCH=nightly-evidence
KEEP=${MODELS_NIGHTLY_KEEP:-30}   # bundles kept on the branch tip (history keeps the rest)
TMO=21600                         # --timeout default: models_t1 gets six hours, then it is not_measured

# set_measure ladder|crux -> the names one measure mode reads and writes; every other line is shared
set_measure() {
    case $1 in
        ladder) PREFIX=models PENDING=pending RSUF="" MEASURER_RE='model_ladder\.sh' GO_RE='MODELS GO on' GO_SAY=GO ;;
        crux) PREFIX=models-crux PENDING=pending-crux RSUF=-gpu MEASURER_RE='crux_sweep_shards\.sh' GO_RE='MODELS GO \(CRUX smoke\) on' GO_SAY='GO (CRUX smoke)' ;;
        *) return 1 ;;
    esac
    MEASURE=$1
}
set_measure ladder

say() { printf 'MODELS-NIGHTLY %s\n' "$*"; }
refuse() { say "REFUSED: $*"; exit 3; }
die() { say "FAILED: $*"; exit 2; }
# A commit id names models/<C>/ and pending/<C>/, so it must be one: 40 hex, never a path.
commit_id() {
    case $1 in *..*|*/*) return 1 ;; esac
    [[ $1 =~ ^[0-9a-f]{40}$ ]]
}

# Adapted from nightly_train.sh's no_token: the CARGO_HOME credentials are tested readable (-r), not present
# (-e), so a masked node is not a token (#5062); plus the default credentials a redirected CARGO_HOME hides
no_token() {
    local ch="${CARGO_HOME:-$HOME/.cargo}"
    env | awk -F '=' '$1 == "CARGO_REGISTRY_TOKEN" || $1 ~ /^CARGO_REGISTRIES_[A-Za-z0-9_]+_TOKEN$/ { f = 1 } END { exit f }' || return 1
    [ ! -r "$ch/credentials" ] && [ ! -r "$ch/credentials.toml" ] || return 1
    [ ! -r "$HOME/.cargo/credentials" ] && [ ! -r "$HOME/.cargo/credentials.toml" ] || return 1
    ! grep -qsE '^[[:space:]]*token[[:space:]]*=' "$ch/config" "$ch/config.toml"
}

# ws_version < Cargo.toml -> [workspace.package] version, or nothing
ws_version() {
    awk '/^\[/ { s = ($0 == "[workspace.package]") }
         s && /^version[[:space:]]*=/ { sub(/^version[[:space:]]*=[[:space:]]*"/, ""); sub(/".*$/, ""); print; exit }'
}

# mt_entry GITDIR REV -> the verdict's entry key: REV's models_t1.sh blob and, when REV carries it, the blob of the
# host conf beside it (PMAT-7497: the pair is data there, not a literal in the script, so the script blob alone no
# longer pins which hosts were measured). A REV without the conf gives the key it always gave.
mt_entry() {
    local s c
    s=$(git -C "$1" rev-parse -q --verify "$2:scripts/release/models_t1.sh") || return 1
    if c=$(git -C "$1" rev-parse -q --verify "$2:scripts/release/models_t1_hosts.conf"); then
        printf 'scripts/release/models_t1.sh@%s scripts/release/models_t1_hosts.conf@%s\n' "$s" "$c"
    else
        printf 'scripts/release/models_t1.sh@%s\n' "$s"
    fi
}

# vget KEY < verdict -> the value of KEY=
vget() { awk -v k="$1" 'index($0, k "=") == 1 { print substr($0, length(k) + 2); exit }'; }

# foreign_t1 OWN-PGID < "pgid args" lines -> every models_t1.sh process outside OWN-PGID
# A line is decided by the program that actually receives models_t1.sh, not by the first word of the line, and it is
# a NON-run only when that is provable; anything ambiguous stays a run (fail closed).
#  - Known transparent wrappers (timeout, setsid, nice, ionice, taskset, flock, stdbuf, env, sudo, nohup, time, exec,
#    command) are skipped with their own options and operands; an option the table does not know makes the line a run.
#  - The program behind them is a non-run when it is a linter, editor, pager, searcher or copier that cannot execute
#    its operands (bashrs lint, vim, tail, grep, git log, ...; git and bashrs only for a read-only subcommand, an
#    editor only without a command option), or a shell carrying -n / -D (parse, do not execute).
#  - A shell's -c string is judged one simple command at a time (split on ; & | ( ) and a backquote); a
#    simple command is a run when models_t1.sh is its program or any of its words and it is not provably a non-run.
#  - Any other program with a models_t1.sh word on its line is a run (a wrapper script, python, xargs, find -exec).
foreign_t1() {
    local prog
    prog=$(cat <<'AWK'
        function strip(x) { gsub(/["\047]/, "", x); return x }
        function ist1(x) { x = strip(x); return x ~ /(^|[^A-Za-z0-9_.-])models_t1\.sh([^A-Za-z0-9_.-]|$)/ }
        function anyt1(w, a, b,   i) { for (i = a; i <= b; i++) if (ist1(w[i])) return 1; return 0 }
        # skipw WRAPPER-WORD ARRAY FIRST LAST -> index of the wrapped program, or -1 when an option is not in the table
        function skipw(w, p, i, b,   x, nm, tsc, pos) {
            tsc = 0
            for (;;) {
                if (i > b) return -1
                x = strip(w[i])
                if (x == "--") { i++; break }
                if (substr(x, 1, 1) != "-") break
                if (index(WF[p], " " x " ")) { i++; continue }
                if (index(WA[p], " " x " ")) { if (x == "-c") tsc = 1; i += 2; continue }
                nm = x; sub(/=.*/, "", nm)
                if (x ~ /^--/ && nm != x && index(WA[p], " " nm " ")) { i++; continue }
                if (p == "nice" && x ~ /^-[0-9]+$/) { i++; continue }
                if (p == "stdbuf" && x ~ /^-[ioe]./) { i++; continue }
                return -1   # M_WRAP_UNKNOWN_OPT
            }
            pos = WP[p]
            if (p == "taskset" && tsc) pos = 0
            if (i + pos > b + 1) return -1
            return i + pos
        }
        # nonrun_ok PROGRAM FIRST LAST -> 1 when this program provably does not execute its operands
        function nonrun_ok(w, p, j, b,   x, k) {
            if (p == "git") {
                while (j <= b) {
                    x = strip(w[j])
                    if (x == "-C") { j += 2; continue }
                    if (x == "--no-pager" || x == "-P" || x == "--paginate" || x == "-p") { j++; continue }
                    break
                }
                return (j <= b && (strip(w[j]) in GITRO)) ? 1 : 0   # M_GIT_SUBCOMMAND
            }
            if (p == "bashrs") return (j <= b && (strip(w[j]) in BRS)) ? 1 : 0   # M_BASHRS_SUBCOMMAND
            if (p in EDIT) {
                for (k = j; k <= b; k++) {
                    x = strip(w[k])
                    if (x ~ /^(-[A-Za-z]*[cSs]|--cmd|--eval|--funcall|--load|--script|\+.*)$/) return 0   # M_EDITOR_COMMAND
                }
            }
            return 1
        }
        # shellrun ARRAY FIRST SHELL-INDEX LAST
        function shellrun(w, a, i, b,   j, x, k, n, ch, np, noexec, cf, sg) {
            j = i + 1; noexec = 0; cf = 0
            while (j <= b) {
                x = strip(w[j])
                if (x == "--") { j++; break }
                if (x ~ /^[-+][A-Za-z]+$/) {
                    np = 0; n = length(x); sg = substr(x, 1, 1)
                    for (k = 2; k <= n; k++) {
                        ch = substr(x, k, 1)
                        if (sg == "+" && (ch == "n" || ch == "c" || ch == "D")) return anyt1(w, a, b)   # M_PLUS_N
                        if (ch == "n" || ch == "D") noexec = 1
                        else if (ch == "c") cf = 1
                        else if (ch == "o" || ch == "O") np++
                        else if (index("lisexvfuEHPpBbhkmtaCrIT", ch) == 0) return anyt1(w, a, b)   # M_SHELL_UNKNOWN_LETTER
                    }
                    j += 1 + np; continue   # M_OPTION_ARG
                }
                if (x ~ /^--/) {
                    if (index(" --norc --noprofile --posix --login --restricted --verbose --debugger --noediting ", " " x " ")) { j++; continue }
                    if (x == "--rcfile" || x == "--init-file") { j += 2; continue }   # M_RCFILE_ARG
                    return anyt1(w, a, b)   # M_SHELL_UNKNOWN_LONG
                }
                break   # M_SCRIPT_OPERAND
            }
            if (noexec) return 0   # M_NOEXEC
            if (cf && j <= b) return str(w, j, b)   # M_C_STRING
            if (j <= b && ist1(w[j])) return 1
            return anyt1(w, a, b)
        }
        # one simple command, words a..b
        function seg(w, a, b,   i, p, j) {
            i = a
            for (;;) {
                while (i <= b && strip(w[i]) ~ /^[A-Za-z_][A-Za-z0-9_]*=/) i++   # M_ASSIGNMENT
                if (i > b) return anyt1(w, a, b)
                p = strip(w[i]); sub(/.*\//, "", p)
                if (!(p in WA)) break   # M_WRAPPER
                j = skipw(w, p, i + 1, b)
                if (j < 0) return anyt1(w, a, b)
                i = j
            }
            if (ist1(w[i])) return 1
            if (p in NONRUN) return nonrun_ok(w, p, i + 1, b) ? 0 : anyt1(w, a, b)   # M_NONRUN
            if (p in SHELL) return shellrun(w, a, i, b)
            return anyt1(w, a, b)
        }
        # a command string: words j..b are split on shell operators and each simple command is judged on its own
        function str(w, j, b,   s, n, t, k, st) {
            s = ""
            for (k = j; k <= b; k++) s = s " " strip(w[k])
            gsub(/[;&|()\140]/, " ; ", s)   # M_SPLIT
            n = split(s, t, " ")
            st = 1
            for (k = 1; k <= n + 1; k++) {
                if (k > n || t[k] == ";") {
                    if (k - 1 >= st && seg(t, st, k - 1)) return 1
                    st = k + 1   # M_EVERY_SEGMENT
                }
            }
            return 0
        }
        BEGIN {
            nn = split("bashrs shellcheck shfmt vim vi nvim view nano emacs less more most cat head tail grep egrep fgrep diff cmp ls wc stat file sha256sum md5sum ps pgrep pkill man cp mv rm tee echo printf test git", npg, " ")
            for (k = 1; k <= nn; k++) NONRUN[npg[k]] = 1
            nn = split("vim vi nvim view nano emacs less more most", npg, " ")
            for (k = 1; k <= nn; k++) EDIT[npg[k]] = 1
            nn = split("log diff show blame status add commit grep ls-files rev-parse ls-tree cat-file shortlog describe", npg, " ")
            for (k = 1; k <= nn; k++) GITRO[npg[k]] = 1
            nn = split("lint check format purify audit score parse explain gate make", npg, " ")
            for (k = 1; k <= nn; k++) BRS[npg[k]] = 1
            nn = split("bash sh dash zsh ksh", npg, " ")
            for (k = 1; k <= nn; k++) SHELL[npg[k]] = 1
            WA["timeout"] = " -k --kill-after -s --signal "; WF["timeout"] = " --foreground --preserve-status -v --verbose "; WP["timeout"] = 1
            WA["setsid"] = " "; WF["setsid"] = " -c --ctty -f --fork -w --wait "; WP["setsid"] = 0
            WA["nice"] = " -n --adjustment "; WF["nice"] = " "; WP["nice"] = 0
            WA["ionice"] = " -c --class -n --classdata "; WF["ionice"] = " -t --ignore "; WP["ionice"] = 0
            WA["taskset"] = " -c --cpu-list "; WF["taskset"] = " -a --all-tasks "; WP["taskset"] = 1
            WA["flock"] = " -w --timeout -E --conflict-exit-code "; WF["flock"] = " -n --nonblock --nb -x --exclusive -s --shared -o --close "; WP["flock"] = 1
            WA["stdbuf"] = " -i -o -e --input --output --error "; WF["stdbuf"] = " "; WP["stdbuf"] = 0
            WA["env"] = " -u --unset -C --chdir "; WF["env"] = " -i --ignore-environment "; WP["env"] = 0
            WA["sudo"] = " -u --user -g --group -h --host -p --prompt -C -D --chdir -r --role -t --type -T --command-timeout -U --other-user "
            WF["sudo"] = " -E --preserve-env -H --set-home -n --non-interactive -S --stdin -b --background -P -k -A --askpass "; WP["sudo"] = 0
            WA["nohup"] = " "; WF["nohup"] = " "; WP["nohup"] = 0
            WA["time"] = " "; WF["time"] = " -p "; WP["time"] = 0
            WA["exec"] = " "; WF["exec"] = " "; WP["exec"] = 0
            WA["command"] = " "; WF["command"] = " "; WP["command"] = 0
        }
        $1 != own {
            for (i = 2; i <= NF; i++) w[i] = $i
            if (seg(w, 2, NF)) print
        }
AWK
    )
    awk -v own="$1" "$prog"
}

# The process table foreign_t1 reads. MODELS_NIGHTLY_PS_TABLE (a file of "pgid args" lines) is for
# the self-test only: on a host where anyone is running a models_t1.sh fixture, the real table would
# refuse every e2e row. The host units never set it.
ps_table() { if [ -n "${MODELS_NIGHTLY_PS_TABLE:-}" ]; then cat -- "$MODELS_NIGHTLY_PS_TABLE"; else ps -eo pgid=,args=; fi; }

# The receipt predicates of the current measure. ladder: a model_ladder receipt (apr_version, red,
# executed). crux: a crux-inference-receipt/v1 (apr.version_line, summary) -- red is what the collect
# judge calls red (summary.RED or summary.verdict RED); clean is its PASS with judged cells and RED 0.
receipt_bound() {
    [ -f "$1" ] || return 1
    case $MEASURE in
        crux) jq -es --arg w "$2" 'length == 1 and (.[0] | type == "object" and (.apr | type == "object") and .apr.version_line == $w)' -- "$1" > /dev/null 2>&1 ;;
        *) jq -es --arg w "$2" 'length == 1 and (.[0] | type == "object" and .apr_version == $w)' -- "$1" > /dev/null 2>&1 ;;
    esac
}
receipt_red() {
    case $MEASURE in
        crux) jq -es 'length == 1 and (.[0].summary | type == "object" and ((.RED | type == "number" and . > 0) or .verdict == "RED"))' -- "$1" > /dev/null 2>&1 ;;
        *) jq -es 'length == 1 and (.[0].red | type == "number" and . > 0)' -- "$1" > /dev/null 2>&1 ;;
    esac
}
receipt_clean() {
    case $MEASURE in
        crux) jq -es 'length == 1 and (.[0].summary | type == "object" and .verdict == "PASS" and (.RED | type == "number" and . == 0) and (.judged | type == "number" and . > 0))' -- "$1" > /dev/null 2>&1 ;;
        *) jq -es 'length == 1 and (.[0] | (.red | type == "number" and . == 0) and (.executed | type == "number" and . > 0))' -- "$1" > /dev/null 2>&1 ;;
    esac
}

# classify BUNDLE RC VERSION SHA9 -> "<state>\t<reason>", from the bundle's files only (in the current measure)
classify() {
    local b=$1 rc=$2 sha9=$4 want="apr $3 ($4)" log="$1/models-t1.log" h r bound=0 clean=0 red="" line
    for h in lambda gx10; do
        r="$b/$h$RSUF.json"
        receipt_bound "$r" "$want" || continue
        bound=$((bound + 1))
        if receipt_red "$r"; then red="${red:+$red; }$h receipt has red cells"
        elif receipt_clean "$r"; then clean=$((clean + 1)); fi
    done
    line=$(grep -E '^MODELS (lambda|gx10) NO-GO: (no receipt -- (BUILD-FAILED|NOT-THE-RELEASE|'"$MEASURER_RE"' wrote no receipt \(rc [01]\)$)|the receipt was measured by )' -- "$log" 2> /dev/null | head -n 1)
    [ -z "$line" ] || red="${red:+$red; }${line#MODELS }"
    if [ "$bound" = 2 ] && grep -qE '^MODELS NO-GO: the judge found red or missing cells' -- "$log" 2> /dev/null; then
        red="${red:+$red; }the judge found red or missing cells on two bound receipts"
    fi
    if [ -n "$red" ] && [ -f "$b/concurrent" ]; then
        printf 'not_measured\tred while another models_t1.sh ran (%s): %s\n' "$(head -n 1 -- "$b/concurrent")" "$red"; return 0
    fi
    if [ -n "$red" ]; then printf 'red\t%s\n' "$red"; return 0; fi
    if [ "$rc" = 0 ] && [ "$clean" = 2 ] && grep -qE "^$GO_RE lambda and gx10 at $sha9: " -- "$log" 2> /dev/null; then
        printf 'green\tmodels_t1 %s on lambda and gx10, both receipts bound to %s\n' "$GO_SAY" "$want"; return 0
    fi
    case $rc in
        124|137) line="models_t1 timed out (rc $rc)" ;;
        0) line="models_t1 exit 0, but the bundle does not hold its GO line and two clean receipts bound to $want" ;;
        *) line=$(grep -E '^MODELS( lambda| gx10)? NO-GO: ' -- "$log" 2> /dev/null | head -n 1)
           line=${line:-models_t1 exit $rc with no NO-GO line} ;;
    esac
    printf 'not_measured\t%s\n' "$line"
}

# seal BUNDLE COMMIT SHA9 VERSION ENTRY RC -> classify the bundle, write its verdict and SHA256SUMS
seal() {
    local b=$1 cls
    cls=$(classify "$b" "$6" "$4" "$3")
    printf 'commit=%s\nsha9=%s\nversion=%s\nentry=%s\nmeasure=%s\nt1_rc=%s\nstate=%s\nreason=%s\n' \
        "$2" "$3" "$4" "$5" "$MEASURE" "$6" "${cls%%$'\t'*}" "${cls#*$'\t'}" > "$b/verdict" || return 1
    (cd "$b" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\n' | LC_ALL=C sort | xargs -r sha256sum -- > SHA256SUMS)
}

# verify BUNDLE COMMIT -> "<state>\t<reason>"; the CI checkout supplies C's version and models_t1 blob
verify() {
    local b=$1 c=$2 v listed have ver blob sha9 replay rec
    [ -f "$b/verdict" ] && [ -f "$b/SHA256SUMS" ] || { printf 'not_measured\tno bundle for %s on %s\n' "${c:0:9}" "$EV_BRANCH"; return 0; }
    (cd "$b" && sha256sum --strict --quiet -c SHA256SUMS > /dev/null 2>&1) \
        || { printf 'not_measured\tthe bundle fails its own SHA256SUMS\n'; return 0; }
    listed=$(awk '{ print $2 }' "$b/SHA256SUMS" | LC_ALL=C sort)
    have=$(cd "$b" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\n' | LC_ALL=C sort)
    [ "$listed" = "$have" ] || { printf 'not_measured\tthe bundle holds a file its SHA256SUMS does not list\n'; return 0; }
    v=$(vget commit < "$b/verdict")
    [ "$v" = "$c" ] || { printf 'not_measured\tthe bundle measured %s, not %s\n' "${v:0:9}" "${c:0:9}"; return 0; }
    # a bundle sealed before the measure key existed is a ladder bundle; a crux bundle always names itself
    v=$(vget measure < "$b/verdict")
    [ "${v:-ladder}" = "$MEASURE" ] || { printf 'not_measured\tthe bundle was measured in mode %s, not %s\n' "${v:-ladder}" "$MEASURE"; return 0; }
    ver=$(git show "$c:Cargo.toml" 2> /dev/null | ws_version)
    v=$(vget version < "$b/verdict")
    [ -n "$ver" ] && [ "$v" = "$ver" ] || { printf 'not_measured\tthe bundle measured version %s, C is %s\n' "$v" "${ver:-unreadable}"; return 0; }
    blob=$(mt_entry . "$c")
    v=$(vget entry < "$b/verdict")
    [ -n "$blob" ] && [ "$v" = "$blob" ] \
        || { printf 'not_measured\tthe bundle was not measured by C'"'"'s models_t1.sh and host conf (%s)\n' "$v"; return 0; }
    sha9=$(vget sha9 < "$b/verdict")
    case $sha9 in "${c:0:9}"*) ;; *) printf 'not_measured\tthe bundle sha9 %s is not a prefix of C\n' "$sha9"; return 0 ;; esac
    replay=$(classify "$b" "$(vget t1_rc < "$b/verdict")" "$ver" "$sha9")
    rec=$(vget state < "$b/verdict")
    [ "${replay%%$'\t'*}" = "$rec" ] || { printf 'not_measured\tthe replay says %s, the bundle recorded %s\n' "${replay%%$'\t'*}" "$rec"; return 0; }
    printf '%s\n' "$replay"
}

relay() { # relay COMMIT OUT EVIDENCE PLANT
    local c=$1 out=$2 ev=$3 cls state reason bundle=
    mkdir -p -- "$out" || die "cannot create $out"
    if [ -z "$ev" ]; then
        ev="$out/$PREFIX/$c"
        if git fetch -q --no-tags --depth=1 origin "+refs/heads/$EV_BRANCH:refs/remotes/origin/$EV_BRANCH" 2> /dev/null \
            && git rev-parse -q --verify "refs/remotes/origin/$EV_BRANCH:$PREFIX/$c" > /dev/null; then
            git archive --format=tar "refs/remotes/origin/$EV_BRANCH" "$PREFIX/$c" > "$out/bundle.tar" \
                && tar -xf "$out/bundle.tar" -C "$out" && rm -f -- "$out/bundle.tar"
        fi
    fi
    cls=$(verify "$ev" "$c")
    state=${cls%%$'\t'*}; reason=${cls#*$'\t'}
    # bundle= is the dir readiness-nightly reads as artifact models-t1: a verified green or red only. Never
    # not_measured (its files proved nothing) and never a planted run (a plant is not a measurement).
    case $state in green|red) [ -n "$4" ] || bundle=$ev ;; esac
    [ -z "$4" ] || { reason="PLANTED red (plant_red), the bundle said $state: $reason"; state=red; }
    reason=$(printf '%s' "$reason" | tr -d '\r\n')
    if [ -n "${GITHUB_OUTPUT:-}" ]; then printf 'state=%s\nreason=%s\nbundle=%s\n' "$state" "$reason" "$bundle" >> "$GITHUB_OUTPUT" || die "cannot write GITHUB_OUTPUT"; fi
    say "RELAY $state at ${c:0:9}: $reason"
}

# red_rows BUNDLE -> "host<TAB>row<TAB>why", one line per red row of a red bundle: each rung a receipt
# does not mark green:true (a rung with no green key is red, as the judge counts it); a red with no
# rung to name (a build failure, a binary that is not C, no receipt)
# is one "lane" row, so a red never goes unticketed. A host with no readable receipt while the other
# host has one is its own "lane" row (a gx10 build or ssh failure must not hide behind a lambda rung);
# no readable receipt on either host is the one "all" lane row. Every row is listed: no cap.
red_rows() {
    local b=$1 h r rows="" missing="" seen=0
    for h in lambda gx10; do
        if [ -f "$b/$h.json" ] && r=$(jq -r --arg h "$h" '(.rungs // [])[] | select(.green != true)
            | [$h, (.id // .file // "unnamed-rung"), ("rung not green (" + (.file // "no file") + ")")] | @tsv' -- "$b/$h.json" 2> /dev/null); then
            seen=1; rows+=$r$'\n'
        else
            missing+=$h$'\t'lane$'\t'"no readable receipt from $h"$'\n'
        fi
    done
    [ "$seen" = 0 ] || rows+=$missing
    rows=$(printf '%s' "$rows" | awk 'NF')
    if [ -n "$rows" ]; then printf '%s\n' "$rows"
    else printf 'all\tlane\t%s\n' "$(vget reason < "$b/verdict" 2> /dev/null | tr -d '\t')"; fi
}

# tickets BUNDLE COMMIT OUT: the standing release policy sends every red nightly row to a ticket, and ALL the rows go
# to ONE ticket, release_policy.rollup_ticket (#9392). A verified red bundle writes one checklist line per red row
# ("- [ ] <row> on <host>: <why>") between the markers RP_BEG and RP_END of that ticket's body, under the marker line
# models-nightly@<C>. A verified green bundle writes "none red at <C>" into the same block, so a green run never
# leaves a stale red. Text outside the markers stays byte-for-byte, and the body is read back after the write.
# Refused (rc 2, nothing written) when the rollup ticket or, for a red bundle, the owner cannot be read, the ticket is
# not open, its body does not hold exactly one block (or none), or the write cannot be proved. A bundle that is
# neither green nor red touches nothing. OUT gets "host<TAB>row<TAB>#N" per red row. MODELS_NIGHTLY_GH,
# _LADDER and _POLICY_LIB point at another gh, ladder and library (the case table and the mutant runs only).
tickets() {
    local b=$1 c=$2 out=$3 gh=${MODELS_NIGHTLY_GH:-gh} j state rn cur mark kind bl el lines blk new back wd
    local lib=${MODELS_NIGHTLY_POLICY_LIB:-$(dirname -- "$SCRIPT_PATH")/../lib/release_policy.sh}
    local ladder=${MODELS_NIGHTLY_LADDER:-$(dirname -- "$SCRIPT_PATH")/../../contracts/model-capability-ladder-v1.yaml}
    # A crux bundle is release day's CRUX smoke: its red stops a release, so it is never a known-failure row.
    j=$(vget measure < "$b/verdict" 2> /dev/null); j=${j:-ladder}
    [ "$j" = ladder ] || refuse "--tickets files ladder rows only; this is a $j bundle, and its red stops a release, never a known failure"
    [ "$MEASURE" = ladder ] || refuse "--tickets files ladder rows only, never under --measure $MEASURE: that red stops a release, never a known failure"
    : > "$out" || die "cannot write $out"
    . "$lib" || die "cannot load the release policy library $lib"
    rn=$(rp_rollup_ticket "$ladder" 2>&1) || die "no rollup ticket, so nothing is written: $rn"
    state=$(vget state < "$b/verdict" 2> /dev/null)
    case $state in
        red) rp_ticket_owner "$ladder" > /dev/null || die "no ticket owner, so nothing is written: $RP_WHY" ;;
        green) ;;
        *) say "TICKETS none: the bundle at ${c:0:9} is neither green nor red, so $rn is not touched"; return 0 ;;
    esac
    MN_WD=$(mktemp -d "${TMPDIR:-/tmp}/models-reds.XXXXXX") || die "cannot make a work directory"; wd=$MN_WD
    trap 'if [ -n "${MN_WD:-}" ]; then rm -f -- "$MN_WD/cur" "$MN_WD/new"; rmdir -- "$MN_WD" 2>/dev/null; fi' EXIT
    cur=$("$gh" issue view "${rn#\#}" --json state,body) || die "reading $rn failed: nothing is written"
    [ "$(printf '%s' "$cur" | jq -r '.state // empty' 2> /dev/null)" = OPEN ] || die "$rn is not open, or its state cannot be read: nothing is written"
    printf '%s' "$cur" | jq -j '.body // empty' > "$wd/cur" 2> /dev/null || die "the body of $rn cannot be read: nothing is written"
    if [ "$state" = red ]; then
        lines=$(red_rows "$b" | awk -F '\t' '{ print "- [ ] " $2 " on " $1 ": " $3 }')
    else
        lines="none red at $c"
    fi
    blk=$(printf '%s\n%s\n%s\n%s' "$RP_BEG" "models-nightly@$c" "$lines" "$RP_END")
    # the markers: none (append the block), exactly one begin then one end (replace between them), anything else (refuse)
    mark=$(awk -v b="$RP_BEG" -v e="$RP_END" '{ l = $0; sub(/\r$/, "", l) }
        l == b { nb++; if (nb == 1) bl = NR; next }
        l == e { ne++; if (ne == 1) el = NR; next }
        END { if (nb == 0 && ne == 0) print "APPEND"; else if (nb == 1 && ne == 1 && bl < el) print "REPLACE " bl " " el; else print "BAD" }' "$wd/cur")
    read -r kind bl el <<< "$mark"
    case $kind in
        APPEND)
            { cat -- "$wd/cur"
              if [ -s "$wd/cur" ]; then [ -z "$(tail -c1 -- "$wd/cur")" ] || printf '\n'; printf '\n'; fi
              printf '%s\n' "$blk"; } > "$wd/new" || die "cannot build the new body of $rn" ;;
        REPLACE)
            { head -n $((bl - 1)) "$wd/cur"; printf "%s\n" "$blk"; tail -n +$((el + 1)) "$wd/cur"; } > "$wd/new" || die "cannot build the new body of $rn" ;;
        *) die "the body of $rn does not hold one $RP_BEG then one $RP_END (or neither): nothing is written" ;;
    esac
    if cmp -s -- "$wd/new" "$wd/cur"; then
        say "TICKET kept $rn: its block already holds models-nightly@${c:0:9} ($state)"
    else
        new=$("$gh" api -X PATCH "repos/{owner}/{repo}/issues/${rn#\#}" -F "body=@$wd/new") || die "writing $rn failed: not proved"
        jq -e --argjson n "${rn#\#}" '.number == $n' <<< "$new" > /dev/null 2>&1 || die "the write to $rn did not return that issue"
        back=$("$gh" issue view "${rn#\#}" --json body) || die "reading $rn back failed: not proved"
        back=$(printf '%s' "$back" | jq -j '.body // empty'; printf x); back=${back%x}
        [[ $back == *"$blk"* ]] || die "the read-back of $rn lacks its block: the write is not proved"
        say "TICKET written $rn: models-nightly@${c:0:9} ($state), read back"
    fi
    [ "$state" != red ] || red_rows "$b" | awk -F '\t' -v n="$rn" '{ print $1 "\t" $2 "\t" n }' > "$out" || die "cannot write $out"
    if [ "$state" = red ]; then say "TICKETS $(wc -l < "$out") row(s) at ${c:0:9} -> $rn ($out)"; else say "TICKETS cleared: $rn names none red at ${c:0:9}"; fi
}

# already_measured REPO COMMIT WORK -> 0 when a green or red verdict for COMMIT is pending or published
already_measured() {
    local s
    for s in "$(vget state 2> /dev/null < "$3/$PENDING/$2/verdict")" \
             "$(git -C "$1" cat-file -p "refs/remotes/origin/$EV_BRANCH:$PREFIX/$2/verdict" 2> /dev/null | vget state)"; do
        case $s in green|red) say "SKIP: ${2:0:9} is already measured $s ($MEASURE)"; return 0 ;; esac
    done
    return 1
}

run() { # run REPO WORK COMMIT TIMEOUT
    local repo=$1 work=$2 c=$3 tmo=$4 wt out b ver sha9 blob tpid spid rc f cls t1lock
    no_token || refuse "a registry token is reachable (env, CARGO_HOME or \$HOME/.cargo): this producer holds none"
    exec 9> "$work/.lock" || die "cannot open $work/.lock"
    flock -n 9 || refuse "another models_nightly.sh holds $work/.lock"
    f=$(ps_table | foreign_t1 0 | head -n 1)
    [ -z "$f" ] || refuse "another models_t1.sh is running (a release's models step shares the GPU hosts): $f"
    # the run lock every models_t1.sh takes (#5264), the same file models_t1.sh defaults to: probed and let go,
    # never held -- the models_t1.sh started below takes it, and would refuse a lock held here
    t1lock=${MODELS_T1_LOCK:-$HOME/.cache/aprender-release/models-t1.lock}
    mkdir -p -- "${t1lock%/*}" || die "cannot create ${t1lock%/*}"
    exec 7>> "$t1lock" || die "cannot open $t1lock"
    flock -n 7 || refuse "another models_t1.sh holds $t1lock (a release's models step shares the GPU hosts)"
    exec 7>&-
    git -C "$repo" fetch -q --no-tags origin +refs/heads/main:refs/remotes/origin/main || die "git fetch of main failed in $repo"
    git -C "$repo" fetch -q --no-tags origin "+refs/heads/$EV_BRANCH:refs/remotes/origin/$EV_BRANCH" 2> /dev/null || :
    [ -n "$c" ] || c=$(git -C "$repo" rev-parse refs/remotes/origin/main) || die "origin/main does not resolve"
    c=$(git -C "$repo" rev-parse -q --verify "$c^{commit}") || refuse "'$3' is not a commit in $repo"
    commit_id "$c" || refuse "'$c' is not a 40-hex commit id"
    ! already_measured "$repo" "$c" "$work" || return 0
    wt="$work/wt"; out="$work/out"
    git -C "$repo" worktree remove --force "$wt" > /dev/null 2>&1; rm -rf -- "${wt:?}"; git -C "$repo" worktree prune
    git -C "$repo" worktree add -q --detach "$wt" "$c" || die "worktree at ${c:0:9} failed"
    ver=$(ws_version < "$wt/Cargo.toml")
    [[ $ver =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || refuse "C's [workspace.package] version '$ver' is not X.Y.Z"
    grep -qE '^version\.workspace[[:space:]]*=[[:space:]]*true' -- "$wt/crates/apr-cli/Cargo.toml" \
        || refuse "apr-cli does not take the workspace version at C: its apr --version would not read $ver"
    blob=$(mt_entry "$wt" HEAD) || refuse "C has no scripts/release/models_t1.sh"
    sha9=$(git -C "$wt" rev-parse --short=9 HEAD)
    rm -rf -- "${out:?}"; mkdir -p -- "$out" "$work/target" || die "cannot create $out"
    : > "$work/foreign.log"
    # ladder, MODELS_T1_SCOPE=none: the nightly judges the FULL ladder, never a release scope or the standing
    # CRUX-smoke release policy. Its red rows are what the policy sends to tickets; a scoped nightly
    # would hide them.
    # crux: release day's own call -- MODELS_T1_MEASURE=crux and NO scope, so the judge reads the policy
    # that covers $ver exactly as the release does. A scope inherited from the caller is dropped.
    say "RUN models_t1.sh $ver at $sha9 (measure $MEASURE, timeout ${tmo}s)"
    if [ "$MEASURE" = crux ]; then
        (cd "$wt" && unset MODELS_T1_SCOPE && export CARGO_TARGET_DIR="$work/target" MODELS_T1_MEASURE=crux && exec timeout --kill-after=60 "$tmo" bash scripts/release/models_t1.sh "$ver" "$c" "$out") \
            > "$work/models-t1.log" 2>&1 9>&- &
    else
        (cd "$wt" && export CARGO_TARGET_DIR="$work/target" MODELS_T1_MEASURE=ladder MODELS_T1_SCOPE=none && exec timeout --kill-after=60 "$tmo" bash scripts/release/models_t1.sh "$ver" "$c" "$out") \
            > "$work/models-t1.log" 2>&1 9>&- &
    fi
    tpid=$!
    # timeout leads its own process group: any other models_t1.sh seen while it runs is foreign
    (while kill -0 "$tpid" 2> /dev/null; do ps_table | foreign_t1 "$tpid" >> "$work/foreign.log"; sleep 20; done) > /dev/null 2>&1 9>&- &
    spid=$!
    wait "$tpid"; rc=$?
    kill "$spid" 2> /dev/null; wait "$spid" 2> /dev/null
    b="$work/$PENDING/$c"
    rm -rf -- "${b:?}"; mkdir -p -- "$b" || die "cannot create $b"
    tail -n 400 -- "$work/models-t1.log" > "$b/models-t1.log"
    for f in lambda gx10; do
        [ ! -f "$out/$f$RSUF.json" ] || cp -- "$out/$f$RSUF.json" "$b/$f$RSUF.json"
        [ ! -f "$out/$f.log" ] || tail -n 200 -- "$out/$f.log" > "$b/$f.log.tail"
    done
    [ ! -f "$out/judge.log" ] || tail -n 200 -- "$out/judge.log" > "$b/judge.log"
    [ ! -s "$work/foreign.log" ] || head -n 1 -- "$work/foreign.log" > "$b/concurrent"
    seal "$b" "$c" "$sha9" "$ver" "$blob" "$rc" || die "cannot seal $b"
    git -C "$repo" worktree remove --force "$wt" > /dev/null 2>&1
    cls=$(vget state < "$b/verdict")
    say "RUN $cls at $sha9 ($ver, models_t1 rc $rc): $(vget reason < "$b/verdict")"
}

# stage REPO WORK PENDING PREFIX BASE: stage every bundle in WORK/PENDING as PREFIX/<C>/ in the temporary
# index, update PREFIX/INDEX (pruned to KEEP), and append to the caller's msg. Run inside publish only.
stage() {
    local repo=$1 work=$2 pend=$3 pfx=$4 base=$5 p c f new idx="$2/INDEX.$3" tag
    tag=""; [ "$pfx" = models ] || tag="$pfx "
    { [ -n "$base" ] && git -C "$repo" cat-file -p "$base:$pfx/INDEX" 2> /dev/null; } > "$idx"
    [ -s "$idx" ] || [ -n "$(find "$work/$pend" -mindepth 2 -maxdepth 2 -name verdict 2> /dev/null | head -n 1)" ] || return 0
    for p in "$work/$pend"/*/; do
        c=$(basename -- "$p")
        [[ $c =~ ^[0-9a-f]{40}$ ]] && [ -f "$p/verdict" ] || continue
        git -C "$repo" rm -r -q --cached --ignore-unmatch -- "$pfx/$c" > /dev/null || die "index rm failed"
        for f in "$p"*; do
            new=$(git -C "$repo" hash-object -w -- "$f") \
                && git -C "$repo" update-index --add --cacheinfo "100644,$new,$pfx/$c/${f##*/}" || die "cannot stage $f"
        done
        awk -v c="$c" '$1 != c' "$idx" > "$idx.new" && printf '%s %s\n' "$c" "$(vget state < "$p/verdict")" >> "$idx.new" && mv -- "$idx.new" "$idx"
        msg="$msg $tag${c:0:9} $(vget state < "$p/verdict")"
    done
    tail -n "$KEEP" -- "$idx" > "$idx.new" && mv -- "$idx.new" "$idx"
    git -C "$repo" ls-files -- "$pfx/" | awk -F/ 'NF == 3 { print $2 }' | LC_ALL=C sort -u | while IFS= read -r c; do
        awk -v c="$c" '$1 == c { f = 1 } END { exit !f }' "$idx" || git -C "$repo" rm -r -q --cached -- "$pfx/$c" > /dev/null
    done
    new=$(git -C "$repo" hash-object -w -- "$idx") && git -C "$repo" update-index --add --cacheinfo "100644,$new,$pfx/INDEX" || die "cannot stage $pfx/INDEX"
}

publish() { # publish REPO WORK
    local repo=$1 work=$2 p n base tree new try msg
    no_token || refuse "a registry token is reachable (env, CARGO_HOME or \$HOME/.cargo): this producer holds none"
    exec 9> "$work/.lock" || die "cannot open $work/.lock"
    flock -n 9 || refuse "another models_nightly.sh holds $work/.lock"
    n=$(find "$work/pending" "$work/pending-crux" -mindepth 2 -maxdepth 2 -name verdict 2> /dev/null | wc -l)
    [ "$n" -gt 0 ] || { say "PUBLISH: nothing pending"; return 0; }
    export GIT_INDEX_FILE="$work/evidence.index"
    for try in 1 2 3; do
        git -C "$repo" fetch -q --no-tags origin "+refs/heads/$EV_BRANCH:refs/remotes/origin/$EV_BRANCH" 2> /dev/null || :
        base=$(git -C "$repo" rev-parse -q --verify "refs/remotes/origin/$EV_BRANCH^{commit}") || base=""
        rm -f -- "$GIT_INDEX_FILE"
        if [ -n "$base" ]; then git -C "$repo" read-tree "$base"; else git -C "$repo" read-tree --empty; fi || die "read-tree failed"
        msg="models nightly:"
        stage "$repo" "$work" pending models "$base"
        stage "$repo" "$work" pending-crux models-crux "$base"
        tree=$(git -C "$repo" write-tree) || die "write-tree failed"
        if [ -n "$base" ]; then new=$(git -C "$repo" commit-tree "$tree" -p "$base" -m "$msg")
        else new=$(git -C "$repo" commit-tree "$tree" -m "$msg"); fi || die "commit-tree failed (is a git identity configured?)"
        if git -C "$repo" push -q origin "$new:refs/heads/$EV_BRANCH"; then
            rm -f -- "$GIT_INDEX_FILE"
            for p in "$work"/pending/*/ "$work"/pending-crux/*/; do [ ! -d "$p" ] || rm -rf -- "${p:?}"; done
            say "PUBLISHED $EV_BRANCH ${new:0:9}:$msg"; return 0
        fi
        say "push rejected (try $try of 3): refetching $EV_BRANCH"
    done
    die "push to $EV_BRANCH rejected three times; the bundles stay pending for the next publish"
}

# ---------------------------------------------------------------- self-test ------------------------------------------
# fixture bundle: cfx DIR LAMBDA GX10 LOG-LINE... ; a receipt spec is ok | red | wrong | none | bare
ST_V=9.8.7; ST_S=abcdef012; ST_WANT="apr $ST_V ($ST_S)"
cfx() {
    local d=$1 h spec; mkdir -p -- "$d"; shift
    for h in lambda gx10; do
        spec=$1; shift
        case $spec in
            ok)    printf '{"apr_version":"apr %s (%s)","executed":3,"red":0}\n' "$ST_V" "$ST_S" > "$d/$h.json" ;;
            red)   printf '{"apr_version":"apr %s (%s)","executed":3,"red":2}\n' "$ST_V" "$ST_S" > "$d/$h.json" ;;
            wrong) printf '{"apr_version":"apr 0.0.1 (000000000)","executed":3,"red":0}\n' > "$d/$h.json" ;;
            bare)  printf '{"apr_version":"apr %s (%s)"}\n' "$ST_V" "$ST_S" > "$d/$h.json" ;;
            none)  ;;
        esac
    done
    printf '%s\n' "$@" > "$d/models-t1.log"
}
GO_LINE="MODELS GO on lambda and gx10 at $ST_S: the judge passed both receipts ($ST_WANT)"
GO_CRUX="MODELS GO (CRUX smoke) on lambda and gx10 at $ST_S: the judge passed both receipts ($ST_WANT)"
# crux fixture bundle: cfxc DIR SUFFIX LAMBDA GX10 LOG-LINE... ; receipts at <host>SUFFIX.json, a spec is
# ok | red (RED 2, verdict RED) | detred (RED 0, deterministic red: verdict RED) | redcount (RED 2, verdict
# PASS) | decline (nothing judged) | empty (PASS, judged 0) | nopass (RED 0, verdict GREEN) | wrong | none
cfxc() {
    local d=$1 sfx=$2 h spec r g j v l; mkdir -p -- "$d"; shift 2
    for h in lambda gx10; do
        spec=$1; shift; l=$ST_WANT r=0 g=4 j=4 v=PASS
        case $spec in
            ok) ;; red) r=2 g=2 v=RED ;; detred) v=RED ;; redcount) r=2 g=2 ;; decline) g=0 j=0 v=DECLINE ;;
            empty) g=0 j=0 ;; nopass) v=GREEN ;; wrong) l="apr 0.0.1 (000000000)" ;; none) continue ;;
        esac
        jq -n --arg l "$l" --argjson r "$r" --argjson g "$g" --argjson j "$j" --arg v "$v" \
            '{schema: "crux-inference-receipt/v1", apr: {version_line: $l},
              summary: {RED: $r, GREEN: $g, cells: 4, judged: $j, verdict: $v, deterministic: {RED: 0, GREEN: 1}}}' > "$d/$h$sfx.json"
    done
    printf '%s\n' "$@" > "$d/models-t1.log"
}

self_test() {
    local tmp pass=0 fail=0 d o rc c1 c2 c3 c4 c5 work repo bare clone
    tmp=$(mktemp -d) || exit 3
    tmp=$(cd "$tmp" && pwd -P)
    cd -- "$tmp" || exit 3; export GIT_CEILING_DIRECTORIES="${tmp%/*}"   # a fetch that loses its -C must not reach the caller's checkout (#5025)
    export HOME="$tmp/home" CARGO_HOME="$tmp/cargo"; mkdir -p "$HOME" "$CARGO_HOME"; unset CARGO_REGISTRY_TOKEN GITHUB_OUTPUT MODELS_T1_LOCK
    while read -r o; do unset "$o"; done < <(env | awk -F "=" '$1 ~ /^CARGO_REGISTRIES_[A-Za-z0-9_]+_TOKEN$/ { print $1 }')
    export GIT_AUTHOR_NAME=st GIT_AUTHOR_EMAIL=st@invalid GIT_COMMITTER_NAME=st GIT_COMMITTER_EMAIL=st@invalid GIT_CONFIG_NOSYSTEM=1
    # row NAME EXPECT-RC NEEDLE FORBID -- CMD...
    row() {
        local name="$1" expect="$2" needle="$3" forbid="$4" o rc; shift 5
        o="$("$@" 2>&1)"; rc=$?
        if [ "$rc" != "$expect" ]; then printf '  BROKE %-48s expected exit %s got %s\n%s\n' "$name" "$expect" "$rc" "$o"; fail=$((fail + 1)); return 0; fi
        case "$o" in *"$needle"*) ;; *) printf '  BROKE %-48s never said: %s\n%s\n' "$name" "$needle" "$o"; fail=$((fail + 1)); return 0 ;; esac
        if [ -n "$forbid" ]; then case "$o" in *"$forbid"*) printf '  BROKE %-48s said: %s\n' "$name" "$forbid"; fail=$((fail + 1)); return 0 ;; esac; fi
        printf '  ok    %-48s exit=%s\n' "$name" "$rc"; pass=$((pass + 1))
    }
    cl() { local s; s=$(classify "$1" "$2" "$ST_V" "$ST_S"); printf "state=%s reason=%s\n" "${s%%$'\t'*}" "${s#*$'\t'}"; }
    G="state=green reason=" R="state=red reason=" N="state=not_measured reason="

    # -- classify: the verdict table
    d="$tmp/c/go"; cfx "$d" ok ok "$GO_LINE"
    row go_two_clean_bound_receipts_is_green 0 "$G" "" -- cl "$d" 0
    d="$tmp/c/go-gx10-missing"; cfx "$d" ok none "$GO_LINE"
    row go_line_without_gx10_receipt_is_not_measured 0 "$N" "$G" -- cl "$d" 0
    d="$tmp/c/go-bare"; cfx "$d" ok bare "$GO_LINE"
    row go_receipt_without_red_count_is_not_measured 0 "$N" "$G" -- cl "$d" 0
    d="$tmp/c/go-other-sha"; cfx "$d" ok ok "MODELS GO on lambda and gx10 at 999999999: the judge passed"
    row go_line_for_another_commit_is_not_measured 0 "$N" "$G" -- cl "$d" 0
    d="$tmp/c/go-rc1"; cfx "$d" ok ok "$GO_LINE"
    row go_line_with_nonzero_exit_is_not_green 0 "$N" "$G" -- cl "$d" 1
    d="$tmp/c/build"; cfx "$d" none ok "MODELS lambda NO-GO: no receipt -- BUILD-FAILED (rc 3)" "MODELS NO-GO: the judge found red or missing cells (rc 1):"
    row build_failure_is_red 0 "${R}lambda NO-GO: no receipt -- BUILD-FAILED" "" -- cl "$d" 1
    d="$tmp/c/memcap"; cfx "$d" none ok "MODELS lambda NO-GO: no receipt -- ENV: cargo-memcap refused the build (cargo rc 28) -- nothing was built or measured (rc 3)" "MODELS NO-GO: the judge found red or missing cells (rc 1):"
    row cargo_memcap_refusal_is_not_measured 0 "${N}MODELS lambda NO-GO: no receipt -- ENV: cargo-memcap refused" "$R" -- cl "$d" 2
    d="$tmp/c/memcap-red"; cfx "$d" none red "MODELS lambda NO-GO: no receipt -- ENV: cargo-memcap refused the build (cargo rc 28) -- nothing was built or measured (rc 3)"
    row refusal_beside_a_real_red_cell_stays_red 0 "${R}gx10 receipt has red cells" "" -- cl "$d" 2
    d="$tmp/c/notrel"; cfx "$d" ok none "MODELS gx10 NO-GO: no receipt -- NOT-THE-RELEASE: 'apr 1' (want 'apr 2') (rc 3)"
    row binary_not_c_is_red 0 "${R}gx10 NO-GO: no receipt -- NOT-THE-RELEASE" "" -- cl "$d" 1
    d="$tmp/c/wrongbin"; cfx "$d" wrong ok "MODELS lambda NO-GO: the receipt was measured by 'apr 0.0.1 (000000000)', not 'apr $ST_V ($ST_S)'"
    row receipt_by_another_binary_is_red 0 "${R}lambda NO-GO: the receipt was measured by" "" -- cl "$d" 1
    d="$tmp/c/judge-red"; cfx "$d" ok ok "MODELS NO-GO: the judge found red or missing cells (rc 1):"
    row judge_red_on_two_bound_receipts_is_red 0 "${R}the judge found red or missing cells on two bound" "" -- cl "$d" 1
    d="$tmp/c/ssh"; cfx "$d" ok none "MODELS gx10 NO-GO: no receipt -- unreachable over SSH (ssh rc 255)" "MODELS NO-GO: the judge found red or missing cells (rc 1):"
    row unreachable_gx10_is_not_measured 0 "${N}MODELS gx10 NO-GO: no receipt -- unreachable" "$R" -- cl "$d" 1
    d="$tmp/c/ssh-red"; cfx "$d" red none "MODELS gx10 NO-GO: no receipt -- unreachable over SSH (ssh rc 255)"
    row red_cells_on_one_host_are_red_alone 0 "${R}lambda receipt has red cells" "" -- cl "$d" 1
    d="$tmp/c/decline"; cfx "$d" ok ok "MODELS NO-GO: the judge DECLINED (rc 2), and a decline is not a pass: DEFERRED 1 row(s)"
    row judge_decline_or_defer_is_not_measured 0 "${N}MODELS NO-GO: the judge DECLINED" "$R" -- cl "$d" 1
    d="$tmp/c/ladder2"; cfx "$d" ok none "MODELS gx10 NO-GO: no receipt -- model_ladder.sh wrote no receipt (rc 2)"
    row ladder_decline_without_receipt_is_not_measured 0 "$N" "$R" -- cl "$d" 1
    d="$tmp/c/ladder1"; cfx "$d" ok none "MODELS gx10 NO-GO: no receipt -- model_ladder.sh wrote no receipt (rc 1)"
    row ladder_exit_1_without_receipt_is_red 0 "${R}gx10 NO-GO: no receipt -- model_ladder.sh wrote no receipt (rc 1)" "" -- cl "$d" 1
    d="$tmp/c/ladder137"; cfx "$d" ok none "MODELS gx10 NO-GO: no receipt -- model_ladder.sh wrote no receipt (rc 137)"
    row ladder_killed_without_receipt_is_not_measured 0 "$N" "$R" -- cl "$d" 1
    d="$tmp/c/env"; cfx "$d" ok none "MODELS gx10 NO-GO: no receipt -- ENV: 3 GiB usable under x, a fresh cuda release target needs 5 GiB -- refused before building (rc 4)"
    row disk_refusal_env_is_not_measured 0 "$N" "$R" -- cl "$d" 2
    d="$tmp/c/fetch"; cfx "$d" ok none "MODELS gx10 NO-GO: no receipt -- FETCH-FAILED: abc is not reachable from origin/main there (rc 3)"
    row gx10_fetch_failure_is_not_measured 0 "$N" "$R" -- cl "$d" 1
    d="$tmp/c/timeout"; cfx "$d" ok none
    row timeout_is_not_measured 0 "${N}models_t1 timed out (rc 124)" "" -- cl "$d" 124
    d="$tmp/c/timeout-red"; cfx "$d" red none
    row timeout_with_a_red_receipt_is_red 0 "${R}lambda receipt has red cells" "" -- cl "$d" 124
    d="$tmp/c/unknown"; cfx "$d" none none "something else"
    row unknown_exit_is_not_measured 0 "${N}models_t1 exit 1 with no NO-GO line" "" -- cl "$d" 1
    d="$tmp/c/concurrent"; cfx "$d" ok ok "MODELS NO-GO: the judge found red or missing cells (rc 1):"; echo "4242 bash x/models_t1.sh 0.70.2" > "$d/concurrent"
    row red_beside_a_concurrent_models_t1_is_not_measured 0 "${N}red while another models_t1.sh ran" "" -- cl "$d" 1

    # -- classify, crux measure: release day's CRUX-smoke receipts (<host>-gpu.json) and GO line
    clc() { (set_measure crux; cl "$@"); }
    d="$tmp/cx/go"; cfxc "$d" -gpu ok ok "$GO_CRUX"
    row crux_go_two_pass_receipts_is_green 0 "${G}models_t1 GO (CRUX smoke) on lambda and gx10" "" -- clc "$d" 0
    d="$tmp/cx/ladder-go"; cfxc "$d" -gpu ok ok "$GO_LINE"
    row crux_ladder_go_line_is_not_green 0 "$N" "$G" -- clc "$d" 0
    d="$tmp/cx/no-suffix"; cfxc "$d" "" ok ok "$GO_CRUX"
    row crux_receipts_at_the_ladder_names_are_not_green 0 "$N" "$G" -- clc "$d" 0
    d="$tmp/cx/ladder-shape"; cfx "$d" ok ok "$GO_CRUX"; cp -- "$d/lambda.json" "$d/lambda-gpu.json"; cp -- "$d/gx10.json" "$d/gx10-gpu.json"
    row crux_ladder_shaped_receipts_are_not_green 0 "$N" "$G" -- clc "$d" 0
    d="$tmp/cx/red"; cfxc "$d" -gpu red ok "MODELS NO-GO: the judge found red or missing cells (rc 1):"
    row crux_red_receipt_is_red 0 "${R}lambda receipt has red cells" "" -- clc "$d" 1
    d="$tmp/cx/detred"; cfxc "$d" -gpu ok detred "MODELS NO-GO: the judge found red or missing cells (rc 1):"
    row crux_deterministic_red_verdict_is_red 0 "${R}gx10 receipt has red cells" "" -- clc "$d" 1
    d="$tmp/cx/redcount"; cfxc "$d" -gpu redcount ok "$GO_CRUX"
    row crux_red_count_under_a_pass_verdict_is_red 0 "${R}lambda receipt has red cells" "" -- clc "$d" 0
    d="$tmp/cx/decline"; cfxc "$d" -gpu decline decline "$GO_CRUX"
    row crux_declined_receipts_are_not_green 0 "$N" "$G" -- clc "$d" 0
    d="$tmp/cx/empty"; cfxc "$d" -gpu ok empty "$GO_CRUX"
    row crux_pass_with_nothing_judged_is_not_green 0 "$N" "$G" -- clc "$d" 0
    d="$tmp/cx/nopass"; cfxc "$d" -gpu nopass ok "$GO_CRUX"
    row crux_receipt_without_a_pass_verdict_is_not_green 0 "$N" "$G" -- clc "$d" 0
    d="$tmp/cx/wrongbin"; cfxc "$d" -gpu wrong ok "MODELS lambda NO-GO: the receipt was measured by 'apr 0.0.1 (000000000)', not '$ST_WANT'"
    row crux_receipt_by_another_binary_is_red 0 "${R}lambda NO-GO: the receipt was measured by" "" -- clc "$d" 1
    d="$tmp/cx/wrong-go"; cfxc "$d" -gpu ok wrong "$GO_CRUX"
    row crux_go_line_over_a_foreign_receipt_is_not_green 0 "$N" "$G" -- clc "$d" 0
    d="$tmp/cx/sweep1"; cfxc "$d" -gpu ok none "MODELS gx10 NO-GO: no receipt -- crux_sweep_shards.sh wrote no receipt (rc 1)"
    row crux_sweep_exit_1_without_receipt_is_red 0 "${R}gx10 NO-GO: no receipt -- crux_sweep_shards.sh wrote no receipt (rc 1)" "" -- clc "$d" 1
    d="$tmp/cx/sweep2"; cfxc "$d" -gpu ok none "MODELS gx10 NO-GO: no receipt -- crux_sweep_shards.sh wrote no receipt (rc 2)"
    row crux_sweep_decline_without_receipt_is_not_measured 0 "$N" "$R" -- clc "$d" 1
    d="$tmp/cx/ladder1"; cfxc "$d" -gpu ok none "MODELS gx10 NO-GO: no receipt -- model_ladder.sh wrote no receipt (rc 1)"
    row crux_names_its_own_measurer_not_the_ladder 0 "$N" "$R" -- clc "$d" 1
    d="$tmp/cx/noscope"; cfxc "$d" -gpu ok ok "MODELS NO-GO: the judge judged no CRUX scope for $ST_V (no POLICY:/SCOPED: line) -- crux mode measured nothing the release gate reads"
    row crux_judge_with_no_crux_scope_is_not_measured 0 "${N}MODELS NO-GO: the judge judged no CRUX scope" "$R" -- clc "$d" 1

    # -- foreign_t1 and no_token
    row foreign_models_t1_is_seen 0 "77 bash scripts/release/models_t1.sh" "" -- foreign_t1 5 <<< $'77 bash scripts/release/models_t1.sh 0.70.2 abc out\n5 bash scripts/release/models_t1.sh 9.8.7 c out\n78 vim models_t1.sh.log'
    row own_group_and_lookalikes_are_not_foreign 0 "" "models_t1" -- foreign_t1 5 <<< $'5 bash scripts/release/models_t1.sh 9.8.7 c out\n78 tail -f out/models_t1.sh.log'
    # one ps line per row, each asserted on its own: a run is printed back, a non-run prints nothing
    t1_run() { row "t1_run_$1" 0 "9 $2" "" -- foreign_t1 5 <<< "9 $2"; }
    t1_not() { row "t1_not_$1" 0 "" "9 " -- foreign_t1 5 <<< "9 $2"; }
    t1_run direct "/r/scripts/release/models_t1.sh 1 c o"
    t1_run bash_script "bash scripts/release/models_t1.sh 1 c o"
    t1_run env_setsid_bash_x "env A=b setsid --wait bash -x scripts/release/models_t1.sh 1 c o"
    t1_run timeout_kill_after "timeout -k 30 21600 bash /r/scripts/release/models_t1.sh 1.2.3 c /o"
    t1_run timeout_s_kill "timeout -s KILL 5 bash scripts/release/models_t1.sh a"
    t1_run timeout_signal_term "timeout --signal TERM 5 bash scripts/release/models_t1.sh a"
    t1_run flock "flock /tmp/F bash models_t1.sh a"
    t1_run nohup "nohup bash scripts/release/models_t1.sh a"
    t1_run sudo_u "sudo -u u bash scripts/release/models_t1.sh a"
    t1_run sudo_u_git "sudo -u git bash scripts/release/models_t1.sh a"
    t1_run ionice "ionice -c 3 bash scripts/release/models_t1.sh a"
    t1_run taskset "taskset -c 0-3 bash scripts/release/models_t1.sh a"
    t1_run time "time bash scripts/release/models_t1.sh a"
    t1_run exec "exec bash scripts/release/models_t1.sh a"
    t1_run stdbuf_o_L "stdbuf -o L bash scripts/release/models_t1.sh a"
    t1_run bash_o_pipefail "bash -o pipefail scripts/release/models_t1.sh a"
    t1_run bash_plus_x "bash +x scripts/release/models_t1.sh a"
    t1_run bash_rcfile "bash --rcfile /f scripts/release/models_t1.sh a"
    t1_run env_u "env -u VAR bash scripts/release/models_t1.sh a"
    t1_run env_C "env -C /d bash scripts/release/models_t1.sh a"
    t1_run nice_n_plus "nice -n +5 bash scripts/release/models_t1.sh a"
    t1_run bash_lc_string 'bash -lc "models_t1.sh a"'
    t1_run sh_c_exec_bash "sh -c exec bash scripts/release/models_t1.sh"
    t1_run bash_c_after_options "bash -o pipefail -c \"scripts/release/models_t1.sh a\""
    t1_not bashrs_lint "bashrs lint --level error scripts/release/autopilot.sh scripts/release/models_t1.sh"
    t1_not vim "vim scripts/release/models_t1.sh"
    t1_not bash_c_grep "bash -c grep -c x scripts/release/models_t1.sh"
    t1_not cat "cat /r/models_t1.sh"
    t1_not tail_log "tail -f out/models_t1.sh.log"
    t1_not git_blame "git log -p -- scripts/release/models_t1.sh"
    t1_not bash_n "bash -n models_t1.sh"
    t1_not sh_n "sh -n scripts/release/models_t1.sh"
    t1_not bash_D "bash -D scripts/release/models_t1.sh"
    t1_not no_models_t1_word "timeout 5 bash scripts/release/other.sh 1.2"
    t1_not bare_dot "sleep ."
    t1_not nice_wrapped_bash_n "nice -n 5 bash -n scripts/release/models_t1.sh"
    t1_run compound_git_pull_then_run 'bash -c git pull && /r/scripts/release/models_t1.sh a'
    t1_run compound_echo_then_bash 'bash -c echo go; bash scripts/release/models_t1.sh a'
    t1_run compound_test_then_sh 'sh -c test -x x && models_t1.sh'
    t1_run compound_bash_n_then_run 'bash -c bash -n a.sh; models_t1.sh'
    t1_run compound_echo_n_then_run 'bash -c echo -n x; bash models_t1.sh'
    t1_run compound_git_fetch_exec 'bash -c git fetch -q && exec bash scripts/release/models_t1.sh 1.2.3 c /o'
    t1_run compound_rm_then_run 'bash -c rm -rf /tmp/out && bash scripts/release/models_t1.sh 1.2.3 c /o'
    t1_run compound_test_then_dot 'bash -c test -d /r && . scripts/release/models_t1.sh 1.2.3 c /o'
    t1_run compound_bash_n_other_then_run 'bash -c bash -n scripts/release/models_t1.sh && bash scripts/release/models_t1.sh 1.2.3 c /o'
    t1_run compound_attached_separator 'bash -c echo go;bash scripts/release/models_t1.sh a'
    t1_run git_C_not_a_subcommand 'git -C /r bash scripts/release/models_t1.sh a'
    t1_run git_exec_alias 'git -c alias.x=!bash x scripts/release/models_t1.sh'
    t1_run bashrs_run 'bashrs run scripts/release/models_t1.sh'
    t1_run vim_command_option 'vim -c !bash scripts/release/models_t1.sh'
    t1_run script_operand_then_n 'bash /usr/local/bin/wrapper.sh -n 1 bash scripts/release/models_t1.sh 1.2.3 c /o'
    t1_run python_wrapper 'python3 run.py scripts/release/models_t1.sh'
    t1_run xargs_bash 'xargs bash scripts/release/models_t1.sh'
    t1_run wrapper_unknown_option 'timeout --weird 5 bashrs lint scripts/release/models_t1.sh'
    t1_run shell_unknown_letter 'bash -Zn scripts/release/models_t1.sh'
    t1_run shell_plus_n 'bash +n scripts/release/models_t1.sh'
    t1_run shell_unknown_long 'bash --weird -n scripts/release/models_t1.sh'
    t1_run stdin_redirect_attached 'bash -c bash <scripts/release/models_t1.sh'
    t1_run prefix_assignment_run 'A=b bash scripts/release/models_t1.sh a'
    t1_not timeout_bashrs_lint 'timeout 60 bashrs lint --no-ignore --level error --format json scripts/release/models_t1.sh'
    t1_not setsid_bashrs_lint 'setsid --wait bashrs lint --level error scripts/release/models_t1.sh'
    t1_not nice_shellcheck 'nice -n 10 shellcheck scripts/release/models_t1.sh'
    t1_not sudo_vim 'sudo vim scripts/release/models_t1.sh'
    t1_not env_git_log 'env GIT_PAGER=cat git log -p -- scripts/release/models_t1.sh'
    t1_not c_cd_then_bashrs 'bash -c cd /repo && bashrs lint --level error scripts/release/models_t1.sh'
    t1_not c_assign_grep 'bash -c LC_ALL=C grep -n foo scripts/release/models_t1.sh'
    t1_not c_set_then_shellcheck 'bash -c set -euo pipefail; shellcheck scripts/release/models_t1.sh'
    t1_not taskset_mask_bashrs 'taskset 0x3 bashrs lint scripts/release/models_t1.sh'
    t1_not taskset_c_bashrs 'taskset -c 0 bashrs lint scripts/release/models_t1.sh'
    t1_not timeout_long_kill_after 'timeout --kill-after=30 60 shellcheck scripts/release/models_t1.sh'
    t1_not git_C_log 'git -C /r --no-pager log -p scripts/release/models_t1.sh'
    t1_not bash_o_then_n 'bash -o pipefail -n scripts/release/models_t1.sh'
    t1_not bash_norc_n 'bash --norc -n scripts/release/models_t1.sh'
    t1_not bash_rcfile_n 'bash --rcfile /f -n scripts/release/models_t1.sh'
    t1_not bash_nc_string 'bash -nc scripts/release/models_t1.sh'
    t1_not prefix_lookalike 'python3 /r/xmodels_t1.sh a'
    t1_not suffix_lookalike 'python3 /r/models_t1.sh.bak a'
    t1_not nonrun_then_other_cmd_nonrun 'bash -c echo a; vim scripts/release/models_t1.sh; cat x'
    row no_token_holds_in_a_clean_env 0 "" "" -- no_token
    row env_registry_token_refused 1 "" "" -- env CARGO_REGISTRY_TOKEN=x bash -c "$(declare -f no_token); no_token"
    row named_registry_token_refused 1 "" "" -- env CARGO_REGISTRIES_X_TOKEN=x bash -c "$(declare -f no_token); no_token"
    mkdir -p "$tmp/home2/.cargo"; : > "$tmp/home2/.cargo/credentials.toml"
    row home_credentials_refused_under_another_cargo_home 1 "" "" -- env HOME="$tmp/home2" bash -c "$(declare -f no_token); no_token"
    mkdir -p "$tmp/cargo3"; printf '[registry]\ntoken = "x"\n' > "$tmp/cargo3/config.toml"
    row config_token_refused 1 "" "" -- env CARGO_HOME="$tmp/cargo3" bash -c "$(declare -f no_token); no_token"
    # #5062: a sandbox mask leaves a mode-0 node at the credentials path; present but unreadable is no token.
    # Root reads a mode-0 file, so under root this row is red: the mask hides nothing from root either.
    mkdir -p "$tmp/cargo4"; : > "$tmp/cargo4/credentials.toml"; : > "$tmp/cargo4/credentials"; chmod 000 "$tmp/cargo4/credentials.toml" "$tmp/cargo4/credentials"
    row masked_credentials_node_is_not_a_token 0 "" "" -- env CARGO_HOME="$tmp/cargo4" bash -c "$(declare -f no_token); no_token"
    mkdir -p "$tmp/cargo5"; : > "$tmp/cargo5/credentials.toml"
    row readable_cargo_home_credentials_toml_refused 1 "" "" -- env CARGO_HOME="$tmp/cargo5" bash -c "$(declare -f no_token); no_token"
    mkdir -p "$tmp/cargo6"; : > "$tmp/cargo6/credentials"
    row readable_cargo_home_credentials_refused 1 "" "" -- env CARGO_HOME="$tmp/cargo6" bash -c "$(declare -f no_token); no_token"

    # -- end to end: a fixture repo whose C carries a stub models_t1.sh, a bare origin, --run/--publish/--relay
    bare="$tmp/origin.git"; repo="$tmp/repo"; work="$tmp/work"; clone="$tmp/clone"
    git init -q --bare -b main "$bare" && git init -q -b main "$tmp/src" || exit 3
    mkdir -p "$tmp/src/scripts/release" "$tmp/src/crates/apr-cli" "$work"
    printf '[workspace]\nmembers = []\n\n[workspace.package]\nversion = "%s"\n' "$ST_V" > "$tmp/src/Cargo.toml"
    printf '[package]\nname = "apr-cli"\nversion.workspace = true\n' > "$tmp/src/crates/apr-cli/Cargo.toml"
    cat > "$tmp/src/scripts/release/models_t1.sh" <<'STUB'
#!/usr/bin/env bash
ver=$1; out=$3; sha9=$(git rev-parse --short=9 HEAD); want="apr $ver ($sha9)"
# the run lock, as models_t1.sh takes it (#5264): every green e2e row proves the nightly probed it and let go
lock=${MODELS_T1_LOCK:-$HOME/.cache/aprender-release/models-t1.lock}; mkdir -p -- "${lock%/*}" && exec 7>> "$lock" || exit 2
flock -n 7 || { echo "MODELS NO-GO: another models_t1.sh holds $lock"; exit 2; }
[ -z "${STUB_MARK:-}" ] || : > "$STUB_MARK"
echo "MODELS_T1_SCOPE=${MODELS_T1_SCOPE-unset}"
echo "MODELS_T1_MEASURE=${MODELS_T1_MEASURE-unset}"
red=0; [ "${STUB_MODE:-green}" != red ] || red=2
[ "${STUB_MODE:-green}" != slow ] || exec sleep 30
# PMAT-7235: a refused lambda build (cargo-memcap, disk under its floor) is ENV, exit 2; a real one is BUILD-FAILED, exit 1
[ "${STUB_MODE:-green}" != refuse ] || { echo "MODELS lambda NO-GO: no receipt -- ENV: cargo-memcap refused the build (cargo rc 28) -- nothing was built or measured (rc 3)"; exit 2; }
[ "${STUB_MODE:-green}" != buildfail ] || { echo "MODELS lambda NO-GO: no receipt -- BUILD-FAILED (rc 3)"; echo "MODELS NO-GO: the judge found red or missing cells (rc 1):"; exit 1; }
if [ "${MODELS_T1_MEASURE:-ladder}" = crux ]; then
    v=PASS; [ "$red" = 0 ] || v=RED
    for h in lambda gx10; do
        printf '{"schema":"crux-inference-receipt/v1","apr":{"version_line":"%s"},"summary":{"RED":%s,"GREEN":2,"cells":4,"judged":4,"verdict":"%s"}}\n' \
            "$want" "$red" "$v" > "$out/$h-gpu.json"; echo "leg $h" > "$out/$h.log"
    done
    echo "judge ran" > "$out/judge.log"
    if [ "$red" = 0 ]; then echo "MODELS GO (CRUX smoke) on lambda and gx10 at $sha9: the judge passed both receipts ($want)"; exit 0; fi
    echo "MODELS NO-GO: the judge found red or missing cells (rc 1):"; exit 1
fi
for h in lambda gx10; do printf '{"apr_version":"%s","executed":3,"red":%s}\n' "$want" "$red" > "$out/$h.json"; echo "leg $h" > "$out/$h.log"; done
echo "judge ran" > "$out/judge.log"
if [ "$red" = 0 ]; then echo "MODELS GO on lambda and gx10 at $sha9: the judge passed both receipts ($want)"; exit 0; fi
echo "MODELS NO-GO: the judge found red or missing cells (rc 1):"; exit 1
STUB
    printf 'LOCAL_HOST=lambda\nREMOTE_HOST=gx10\n' > "$tmp/src/scripts/release/models_t1_hosts.conf"
    git -C "$tmp/src" add -A && git -C "$tmp/src" commit -q -m c1 && git -C "$tmp/src" push -q "$bare" main && git clone -q "$bare" "$repo" || exit 3
    c1=$(git -C "$tmp/src" rev-parse HEAD)
    : > "$tmp/ps.none"; export MODELS_NIGHTLY_PS_TABLE="$tmp/ps.none"   # hermetic: see ps_table
    nightly() { bash "$SCRIPT_PATH" "$@"; }
    row e2e_run_green 0 "RUN green at ${c1:0:9}" "" -- nightly --run --repo "$repo" --work "$work"
    row e2e_run_judges_the_full_ladder 0 "MODELS_T1_SCOPE=none" "" -- cat "$work/models-t1.log"
    row e2e_run_names_the_ladder_measure 0 "MODELS_T1_MEASURE=ladder" "" -- cat "$work/models-t1.log"
    row e2e_bundle_is_sealed 0 "OK" "FAILED" -- bash -c "cd '$work/pending/$c1' && sha256sum -c SHA256SUMS"
    row e2e_bundle_pins_the_host_conf 0 "entry=scripts/release/models_t1.sh@$(git -C "$tmp/src" rev-parse "$c1:scripts/release/models_t1.sh") scripts/release/models_t1_hosts.conf@$(git -C "$tmp/src" rev-parse "$c1:scripts/release/models_t1_hosts.conf")" "" -- cat "$work/pending/$c1/verdict"
    row e2e_second_run_on_c_skips_pending 0 "SKIP: ${c1:0:9} is already measured green" "RUN " -- env STUB_MARK="$tmp/mark" bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work"
    row e2e_skip_ran_no_measurer 1 "" "" -- test -e "$tmp/mark"
    row e2e_publish 0 "PUBLISHED $EV_BRANCH" "" -- nightly --publish --repo "$repo" --work "$work"
    row e2e_publish_cleared_pending 0 "" "verdict" -- find "$work/pending" -name verdict
    row e2e_publish_never_touched_main 0 "$c1" "" -- git -C "$bare" rev-parse refs/heads/main
    git clone -q "$bare" "$clone" || exit 3
    row e2e_relay_green 0 "RELAY green at ${c1:0:9}" "" -- bash -c "cd '$clone' && GITHUB_OUTPUT='$tmp/gho' bash '$SCRIPT_PATH' --relay --commit $c1 --out '$tmp/relay1'"
    row e2e_relay_wrote_github_output 0 "state=green" "" -- cat "$tmp/gho"
    row e2e_relay_green_gives_its_bundle 0 "bundle=$tmp/relay1/models/$c1" "" -- cat "$tmp/gho"
    row e2e_models_t1_root_holds_the_receipts 0 "" "" -- test -f "$tmp/relay1/models/$c1/lambda.json" -a -f "$tmp/relay1/models/$c1/gx10.json"
    row e2e_relay_plant_red 0 "RELAY red at ${c1:0:9}: PLANTED red" "RELAY green" -- bash -c "cd '$clone' && GITHUB_OUTPUT='$tmp/gho2' bash '$SCRIPT_PATH' --relay --commit $c1 --out '$tmp/relay2' --plant-red"
    row e2e_planted_red_gives_no_bundle 0 "bundle=" "bundle=/" -- cat "$tmp/gho2"
    row e2e_published_skip 0 "SKIP: ${c1:0:9} is already measured green" "RUN " -- nightly --run --repo "$repo" --work "$work"
    # crux on the same C: its own bundle path, so the ladder's published green neither skips nor feeds it
    row e2e_crux_run_green 0 "RUN green at ${c1:0:9}" "SKIP" -- env MODELS_T1_SCOPE=leak bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work" --commit "$c1" --measure crux
    row e2e_crux_run_is_release_days_call 0 "MODELS_T1_MEASURE=crux" "" -- cat "$work/models-t1.log"
    row e2e_crux_run_drops_an_inherited_scope 0 "MODELS_T1_SCOPE=unset" "MODELS_T1_SCOPE=leak" -- cat "$work/models-t1.log"
    row e2e_crux_bundle_holds_the_gpu_receipts 0 "" "" -- test -f "$work/pending-crux/$c1/lambda-gpu.json" -a -f "$work/pending-crux/$c1/gx10-gpu.json"
    row e2e_crux_verdict_names_its_measure 0 "measure=crux" "" -- grep -x -- measure=crux "$work/pending-crux/$c1/verdict"
    row e2e_crux_second_run_skips_pending 0 "SKIP: ${c1:0:9} is already measured green (crux)" "RUN " -- nightly --run --repo "$repo" --work "$work" --commit "$c1" --measure crux
    row e2e_publish_takes_no_measure 2 "takes no --measure" "PUBLISHED" -- nightly --publish --repo "$repo" --work "$work" --measure crux
    row e2e_unknown_measure_refused 2 "neither ladder nor crux" "RUN " -- nightly --run --repo "$repo" --work "$work" --measure smoke
    row e2e_crux_publish 0 "PUBLISHED $EV_BRANCH" "" -- nightly --publish --repo "$repo" --work "$work"
    row e2e_crux_publish_names_its_prefix 0 "models-crux ${c1:0:9} green" "" -- git -C "$bare" log -1 --format=%s "refs/heads/$EV_BRANCH"
    row e2e_crux_publish_cleared_pending 0 "" "verdict" -- find "$work/pending-crux" -name verdict
    row e2e_crux_publish_kept_the_ladder_bundle 0 "" "" -- git -C "$bare" cat-file -e "refs/heads/$EV_BRANCH:models/$c1/verdict"
    row e2e_crux_index 0 "$c1 green" "" -- git -C "$bare" cat-file -p "refs/heads/$EV_BRANCH:models-crux/INDEX"
    row e2e_crux_published_skip 0 "SKIP: ${c1:0:9} is already measured green (crux)" "RUN " -- nightly --run --repo "$repo" --work "$work" --commit "$c1" --measure crux
    row e2e_crux_relay_green 0 "RELAY green at ${c1:0:9}" "" -- bash -c "cd '$clone' && GITHUB_OUTPUT='$tmp/ghoc' bash '$SCRIPT_PATH' --relay --commit $c1 --out '$tmp/relayc' --measure crux"
    row e2e_crux_relay_gives_its_bundle 0 "bundle=$tmp/relayc/models-crux/$c1" "" -- cat "$tmp/ghoc"
    row e2e_ladder_bundle_is_not_crux 0 "measured in mode ladder, not crux" "RELAY green" -- bash -c "cd '$clone' && bash '$SCRIPT_PATH' --relay --commit $c1 --out '$tmp/relayx1' --evidence '$tmp/relay1/models/$c1' --measure crux"
    row e2e_crux_bundle_is_not_ladder 0 "measured in mode crux, not ladder" "RELAY green" -- bash -c "cd '$clone' && bash '$SCRIPT_PATH' --relay --commit $c1 --out '$tmp/relayx2' --evidence '$tmp/relayc/models-crux/$c1'"
    echo red >> "$tmp/src/Cargo.toml"; git -C "$tmp/src" commit -q -am c2 && git -C "$tmp/src" push -q "$bare" main || exit 3
    c2=$(git -C "$tmp/src" rev-parse HEAD)
    row e2e_run_red 0 "RUN red at ${c2:0:9}" "" -- env STUB_MODE=red bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work"
    row e2e_publish_keeps_the_last_n 0 "PUBLISHED" "" -- env MODELS_NIGHTLY_KEEP=1 bash "$SCRIPT_PATH" --publish --repo "$repo" --work "$work"
    git -C "$clone" fetch -q origin main && git -C "$clone" checkout -q "$c2" || exit 3
    row e2e_relay_red 0 "RELAY red at ${c2:0:9}" "" -- bash -c "cd '$clone' && GITHUB_OUTPUT='$tmp/gho4' bash '$SCRIPT_PATH' --relay --commit $c2 --out '$tmp/relay3'"
    row e2e_relay_red_gives_its_bundle 0 "bundle=$tmp/relay3/models/$c2" "" -- cat "$tmp/gho4"
    row e2e_pruned_bundle_is_not_measured 0 "RELAY not_measured at ${c1:0:9}: no bundle" "" -- bash -c "cd '$clone' && bash '$SCRIPT_PATH' --relay --commit $c1 --out '$tmp/relay4'"
    row e2e_relay_on_unmeasured_c_is_not_measured 0 "RELAY not_measured" "RELAY green" -- bash -c "cd '$clone' && GITHUB_OUTPUT='$tmp/gho3' bash '$SCRIPT_PATH' --relay --commit $c2 --out '$tmp/relay5' --evidence '$tmp/absent'"
    row e2e_not_measured_gives_no_bundle 0 "state=not_measured" "bundle=/" -- cat "$tmp/gho3"
    echo slow >> "$tmp/src/Cargo.toml"; git -C "$tmp/src" commit -q -am c3 && git -C "$tmp/src" push -q "$bare" main || exit 3
    c3=$(git -C "$tmp/src" rev-parse HEAD)
    row e2e_timeout_is_not_measured 0 "RUN not_measured at ${c3:0:9}" "" -- env STUB_MODE=slow bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work" --timeout 2
    row e2e_not_measured_is_measured_again 0 "RUN green at ${c3:0:9}" "SKIP" -- nightly --run --repo "$repo" --work "$work"
    # PMAT-7235 / L23: a refused build measured nothing, so it is not_measured and the next run measures C again;
    # a real build failure is red and final (flake-fishing protection: a real red is never re-rolled)
    echo refuse >> "$tmp/src/Cargo.toml"; git -C "$tmp/src" commit -q -am c4 && git -C "$tmp/src" push -q "$bare" main || exit 3
    c4=$(git -C "$tmp/src" rev-parse HEAD)
    row e2e_refused_build_is_not_measured 0 "RUN not_measured at ${c4:0:9}" "RUN red" -- env STUB_MODE=refuse bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work"
    row e2e_refused_build_verdict_is_not_measured 0 "state=not_measured" "state=red" -- cat "$work/$PENDING/$c4/verdict"
    row e2e_refused_build_second_run_runs_again 0 "RUN not_measured at ${c4:0:9}" "SKIP" -- env STUB_MODE=refuse bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work"
    row e2e_refused_build_then_green_is_measured 0 "RUN green at ${c4:0:9}" "SKIP" -- nightly --run --repo "$repo" --work "$work"
    echo buildfail >> "$tmp/src/Cargo.toml"; git -C "$tmp/src" commit -q -am c5 && git -C "$tmp/src" push -q "$bare" main || exit 3
    c5=$(git -C "$tmp/src" rev-parse HEAD)
    row e2e_real_build_failure_is_red 0 "RUN red at ${c5:0:9}" "RUN not_measured" -- env STUB_MODE=buildfail bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work"
    row e2e_real_build_failure_verdict_is_red 0 "state=red" "state=not_measured" -- cat "$work/$PENDING/$c5/verdict"
    row e2e_real_build_failure_second_run_skips 0 "SKIP: ${c5:0:9} is already measured red" "RUN " -- nightly --run --repo "$repo" --work "$work"
    row e2e_token_refused 3 "REFUSED: a registry token" "RUN " -- env CARGO_REGISTRY_TOKEN=x bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work"
    row e2e_publish_token_refused 3 "REFUSED: a registry token" "PUBLISHED" -- env CARGO_REGISTRY_TOKEN=x bash "$SCRIPT_PATH" --publish --repo "$repo" --work "$work"
    mkdir -p "$tmp/fake"; printf 'sleep 30\n' > "$tmp/fake/models_t1.sh"
    bash "$tmp/fake/models_t1.sh" > /dev/null 2>&1 & bg=$!
    printf '4242 bash /r/scripts/release/models_t1.sh 1.2.3 c /o\n' > "$tmp/ps.one"
    row e2e_foreign_in_the_table_refused 3 "running (a release's models step shares the GPU hosts): 4242 bash /r/scripts" "RUN " -- env MODELS_NIGHTLY_PS_TABLE="$tmp/ps.one" bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work" --commit "$c2"
    row e2e_foreign_models_t1_refused_by_ps 3 "REFUSED: another models_t1.sh is running" "RUN " -- env -u MODELS_NIGHTLY_PS_TABLE bash "$SCRIPT_PATH" --run --repo "$repo" --work "$work" --commit "$c2"
    kill "$bg" 2> /dev/null; wait "$bg" 2> /dev/null
    (exec 9> "$work/.lock"; flock 9; : > "$tmp/locked"; exec sleep 30) > /dev/null 2>&1 & bg=$!
    for _ in 1 2 3 4 5 6 7 8 9 10; do [ -e "$tmp/locked" ] && break; sleep 1; done
    row e2e_lock_held_refused 3 "REFUSED: another models_nightly.sh holds" "RUN " -- nightly --run --repo "$repo" --work "$work" --commit "$c2"
    kill "$bg" 2> /dev/null; wait "$bg" 2> /dev/null
    # a release window's models_t1.sh holds the run lock (#5264): the nightly never starts a second one
    mkdir -p "$HOME/.cache/aprender-release" || exit 3
    (exec 7>> "$HOME/.cache/aprender-release/models-t1.lock"; flock 7; : > "$tmp/t1locked"; exec sleep 30) > /dev/null 2>&1 & bg=$!
    for _ in 1 2 3 4 5 6 7 8 9 10; do [ -e "$tmp/t1locked" ] && break; sleep 1; done
    row e2e_t1_lock_held_refused 3 "REFUSED: another models_t1.sh holds $HOME/.cache/aprender-release/models-t1.lock" "RUN " -- nightly --run --repo "$repo" --work "$work" --commit "$c2"
    kill "$bg" 2> /dev/null; wait "$bg" 2> /dev/null

    # -- verify: the relay's checks on a sealed bundle (the clone holds C1..C3)
    git -C "$clone" fetch -q origin main || exit 3
    d="$tmp/v/good"; mkdir -p "$d"; cfx "$d" none none
    rl() { (cd "$clone" && bash "$SCRIPT_PATH" --relay --commit "$1" --out "$tmp/rl" --evidence "$2"); }
    mkb() { # mkb NAME RC STATE-OVERRIDE ; a bundle at C1 with green-shaped evidence
        local b s9; b=$(realpath -m -- "$tmp/v/$1"); s9=$(git -C "$clone" rev-parse --short=9 "$c1")
        rm -rf -- "${b:?}"; mkdir -p "$b"
        printf '{"apr_version":"apr %s (%s)","executed":3,"red":0}\n' "$ST_V" "$s9" | tee "$b/lambda.json" > "$b/gx10.json"
        printf 'MODELS GO on lambda and gx10 at %s: the judge passed both receipts\n' "$s9" > "$b/models-t1.log"
        seal "$b" "$c1" "$s9" "$ST_V" "$(mt_entry "$clone" "$c1")" "$2"
    }
    reseal() { (cd "$1" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\n' | LC_ALL=C sort | xargs sha256sum -- > SHA256SUMS); }
    mkb good 0
    row verify_sealed_green_bundle 0 "RELAY green" "" -- rl "$c1" "$tmp/v/good"
    mkb tamper 0; sed -i 's/"red":0/"red":5/' "$tmp/v/tamper/gx10.json"
    row verify_tampered_receipt_is_not_measured 0 "fails its own SHA256SUMS" "RELAY green" -- rl "$c1" "$tmp/v/tamper"
    mkb extra 0; echo x > "$tmp/v/extra/unlisted"
    row verify_unlisted_file_is_not_measured 0 "does not list" "RELAY green" -- rl "$c1" "$tmp/v/extra"
    mkb other 0
    row verify_bundle_for_another_commit_is_not_measured 0 "the bundle measured ${c1:0:9}, not ${c2:0:9}" "RELAY green" -- rl "$c2" "$tmp/v/other"
    mkb ver 0; sed -i 's/^version=.*/version=1.2.3/' "$tmp/v/ver/verdict"; reseal "$tmp/v/ver"
    row verify_other_version_is_not_measured 0 "measured version 1.2.3" "RELAY green" -- rl "$c1" "$tmp/v/ver"
    mkb entry 0; sed -i 's/^entry=.*/entry=scripts\/release\/models_t1.sh@0000/' "$tmp/v/entry/verdict"; reseal "$tmp/v/entry"
    row verify_other_entry_point_is_not_measured 0 "not measured by C's models_t1.sh" "RELAY green" -- rl "$c1" "$tmp/v/entry"
    # PMAT-7497: the host conf is pinned with the script: another conf blob, or no conf pin at all, is not C's run
    mkb conf 0; sed -i 's/models_t1_hosts\.conf@[0-9a-f]*/models_t1_hosts.conf@0000/' "$tmp/v/conf/verdict"; reseal "$tmp/v/conf"
    row verify_other_host_conf_is_not_measured 0 "not measured by C's models_t1.sh and host conf" "RELAY green" -- rl "$c1" "$tmp/v/conf"
    mkb noconf 0; sed -i 's/ scripts\/release\/models_t1_hosts\.conf@[0-9a-f]*$//' "$tmp/v/noconf/verdict"; reseal "$tmp/v/noconf"
    row verify_unpinned_host_conf_is_not_measured 0 "not measured by C's models_t1.sh and host conf" "RELAY green" -- rl "$c1" "$tmp/v/noconf"
    mkb replay 0; sed -i 's/"red":0/"red":1/' "$tmp/v/replay/lambda.json"; reseal "$tmp/v/replay"
    row verify_replay_disagreeing_is_not_measured 0 "the replay says red, the bundle recorded green" "RELAY green" -- rl "$c1" "$tmp/v/replay"
    mkb rc1 1
    row verify_recorded_not_measured_stays 0 "RELAY not_measured" "RELAY green" -- rl "$c1" "$tmp/v/rc1"

    # -- tickets: every red nightly row is one checklist line in the rollup ticket's block; a green run clears it
    cat > "$tmp/gh" <<'GH'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FXGH_LOG"
case "$1 $2" in
    "issue view") [ "${FXGH_FAIL:-}" != view ] || exit 1; cat -- "$FXGH_VIEW" ;;
    "api -X") [ "${FXGH_FAIL:-}" != patch ] || exit 1
        f=""; for a in "$@"; do case $a in body=@*) f=${a#body=@} ;; esac; done
        [ -n "$f" ] || exit 9
        if [ "${FXGH_FAIL:-}" != stale ]; then jq --rawfile b "$f" '.body = $b' "$FXGH_VIEW" > "$FXGH_VIEW.new" && mv -- "$FXGH_VIEW.new" "$FXGH_VIEW"; fi
        echo '{"number":9392,"state":"OPEN"}' ;;
    *) exit 9 ;;
esac
GH
    chmod +x "$tmp/gh"
    BEG='<!-- models-nightly-reds:begin -->'; END='<!-- models-nightly-reds:end -->'
    OLDB="Intro
$BEG
models-nightly@$c2
- [ ] old on lambda: x
$END
Tail
"
    tkb() { # tkb NAME STATE LAMBDA-RUNGS-JSON [no-gx10|bad-gx10] -> a bundle dir
        local d="$tmp/tk/$1"; mkdir -p -- "$d"
        printf 'state=%s\nreason=fixture %s\n' "$2" "$2" > "$d/verdict"
        [ -z "$3" ] || printf '{"red":1,"rungs":%s}\n' "$3" > "$d/lambda.json"
        [ -z "$3" ] || [ "${4:-}" = no-gx10 ] || printf '{"red":0,"rungs":[]}\n' > "$d/gx10.json"
        [ "${4:-}" != bad-gx10 ] || printf 'not json\n' > "$d/gx10.json"
    }
    tk() { # tk BUNDLE BODY [FAIL] -> tickets' output: OUT, the rollup body after the run, the gh calls.
        # BODY is the text, or @FILE to read it (exact bytes, trailing newline kept)
        if [ "${2:0:1}" = @ ]; then cp -- "${2:1}" "$tmp/tk-body"; else printf '%s' "$2" > "$tmp/tk-body"; fi
        : > "$tmp/tk-log"; rm -f -- "$tmp/tk-out"
        jq -n --rawfile b "$tmp/tk-body" --arg s "${FXSTATE:-OPEN}" '{state:$s,body:$b}' > "$tmp/tk-view"
        ( export MODELS_NIGHTLY_GH="$tmp/gh" FXGH_LOG="$tmp/tk-log" FXGH_VIEW="$tmp/tk-view" FXGH_FAIL="${3:-}" \
              MODELS_NIGHTLY_LADDER="${TK_LADDER:-$tmp/tk-ladder.yaml}"
          tickets "$1" "$c1" "$tmp/tk-out" ); local rc=$?
        printf 'OUT %s\n' "$(tr '\t\n' '| ' < "$tmp/tk-out" 2> /dev/null)"
        printf 'BODY %s\n' "$(jq -j '.body' "$tmp/tk-view" | tr '\n' '|')"
        printf 'GH %s\n' "$(tr '\n' ';' < "$tmp/tk-log")"
        return "$rc"
    }
    tkl() { # tkl NAME OWNER-LINE ROLLUP-LINE -> a ladder; - drops a line
        { printf 'ladder:\n  release_policy:\n    name: crux-smoke\n    since: "0.0.0"\n    date: "d"\n    quote: "q"\n'
          printf '    hosts: [lambda, gx10]\n    thinking: ["off"]\n    larger_rows: nightly\n    red_row_needs: ticket\n'
          [ "$2" = - ] || printf '    %s\n' "$2"
          [ "$3" = - ] || printf '    %s\n' "$3"
          printf '    release_notes: known_failures\n  emergency_scopes:\n'; } > "$tmp/$1"
    }
    tkl tk-ladder.yaml 'ticket_owner: "#42"' 'rollup_ticket: "#9392"'
    tkl tk-noowner.yaml - 'rollup_ticket: "#9392"'; tkl tk-badowner.yaml 'ticket_owner: "Some One"' 'rollup_ticket: "#9392"'
    tkl tk-norollup.yaml 'ticket_owner: "#42"' -; tkl tk-badrollup.yaml 'ticket_owner: "#42"' 'rollup_ticket: "9392"'
    tko() { local TK_LADDER="$1"; shift; tk "$@"; } # tko LADDER BUNDLE BODY -> tk against another ladder
    tksame() { tk "$tmp/tk/red" "" > /dev/null; jq -j '.body' "$tmp/tk-view" > "$tmp/same-body"; tk "$tmp/tk/red" "@$tmp/same-body"; }
    R1='[{"id":"fx-1","file":"a.gguf","green":false},{"id":"fx-2","file":"b.gguf","green":true}]'
    tkb green green "$R1"
    row tickets_green_clears_the_block 0 "TICKETS cleared: #9392" "" -- tk "$tmp/tk/green" "$OLDB"
    row tickets_green_body_outside_block_kept 0 "BODY Intro|$BEG|models-nightly@$c1|none red at $c1|$END|Tail|" "old on lambda" -- tk "$tmp/tk/green" "$OLDB"
    tkb red red "$R1"
    row tickets_red_rung_is_a_checklist_line 0 "BODY Intro|$BEG|models-nightly@$c1|- [ ] fx-1 on lambda: " "fx-2 on" -- tk "$tmp/tk/red" "$OLDB"
    row tickets_red_rung_out_names_the_rollup 0 "OUT lambda|fx-1|#9392 " "" -- tk "$tmp/tk/red" "$OLDB"
    row tickets_red_replaces_old_block_rows 0 "BODY Intro|" "old on lambda" -- tk "$tmp/tk/red" "$OLDB"
    row tickets_same_commit_is_written_once 0 "TICKET kept #9392" "api -X" -- tksame
    row tickets_appends_block_when_absent 0 "BODY Only prose.||$BEG|" "" -- tk "$tmp/tk/red" "Only prose."
    tkb nm not_measured ""
    row tickets_not_measured_touches_nothing 0 "neither green nor red, so #9392 is not touched" "api -X" -- tk "$tmp/tk/nm" "$OLDB"
    tkb cruxred red "$R1"; echo measure=crux >> "$tmp/tk/cruxred/verdict"
    row tickets_crux_bundle_is_never_ticketed 3 "this is a crux bundle" "api -X" -- tk "$tmp/tk/cruxred" "$OLDB"
    tkc() { (set_measure crux; tk "$@"); }
    row tickets_never_under_crux_measure 3 "never under --measure crux" "api -X" -- tkc "$tmp/tk/red" "$OLDB"
    row tickets_no_owner_writes_nothing 2 "release_policy has no ticket_owner" "api -X" -- \
        tko "$tmp/tk-noowner.yaml" "$tmp/tk/red" "$OLDB"
    row tickets_bad_owner_writes_nothing 2 "ticket_owner 'Some One' is neither" "api -X" -- tko "$tmp/tk-badowner.yaml" "$tmp/tk/red" "$OLDB"
    row tickets_no_rollup_writes_nothing 2 "no rollup ticket, so nothing is written: release_policy has no rollup_ticket" "issue view" -- \
        tko "$tmp/tk-norollup.yaml" "$tmp/tk/red" "$OLDB"
    row tickets_bad_rollup_writes_nothing 2 "rollup_ticket '9392' is not #N" "issue view" -- tko "$tmp/tk-badrollup.yaml" "$tmp/tk/red" "$OLDB"
    row tickets_no_ladder_writes_nothing 2 "cannot read the ladder" "api -X" -- tko "$tmp/none.yaml" "$tmp/tk/red" "$OLDB"
    row tickets_ladder_without_owner_writes_nothing 2 "no rollup ticket, so nothing is written" "api -X" -- tko "$tmp/tk-noowner.yaml" "$tmp/tk/green" "$OLDB"
    FXSTATE=CLOSED
    row tickets_closed_rollup_writes_nothing 2 "is not open, or its state cannot be read" "api -X" -- tk "$tmp/tk/red" "$OLDB"
    unset FXSTATE
    row tickets_failed_read_writes_nothing 2 "reading #9392 failed: nothing is written" "api -X" -- tk "$tmp/tk/red" "$OLDB" view
    row tickets_two_begin_markers_write_nothing 2 "does not hold one" "api -X" -- tk "$tmp/tk/red" "$BEG
$BEG
$END"
    row tickets_begin_without_end_writes_nothing 2 "does not hold one" "api -X" -- tk "$tmp/tk/red" "$BEG
models-nightly@$c2"
    row tickets_failed_write_fails_the_step 2 "writing #9392 failed: not proved" "" -- tk "$tmp/tk/red" "$OLDB" patch
    row tickets_stale_write_is_not_proved 2 "the read-back of #9392 lacks its block" "" -- tk "$tmp/tk/red" "$OLDB" stale
    tkb lane red ""
    row tickets_red_with_no_rung_is_a_lane_row 0 "- [ ] lane on all: " "" -- tk "$tmp/tk/lane" "$OLDB"
    tkb nogx red "$R1" no-gx10
    row tickets_missing_host_is_its_own_row 0 "- [ ] lane on gx10: " "lane on all" -- tk "$tmp/tk/nogx" "$OLDB"
    tkb badgx red "$R1" bad-gx10
    row tickets_unreadable_host_is_its_own_row 0 "- [ ] lane on gx10: " "" -- tk "$tmp/tk/badgx" "$OLDB"
    R25=$(for i in $(seq 1 25); do printf '{"id":"fx-%s","file":"f%s.gguf","green":false}\n' "$i" "$i"; done | jq -sc .)
    tkb many red "$R25"
    row tickets_every_red_row_no_cap 0 "|fx-25|#9392" "" -- tk "$tmp/tk/many" "$OLDB"
    tkb unset red '[{"id":"fx-n","file":"n.gguf"},{"id":"fx-z","file":"z.gguf","green":null},{"id":"fx-g","file":"g.gguf","green":true}]'
    row tickets_unset_green_rung_is_red 0 "OUT lambda|fx-n|#9392 lambda|fx-z|#9392 " "fx-g" -- tk "$tmp/tk/unset" "$OLDB"

    printf -- '--- %s/%s rows ---\n' "$pass" "$((pass + fail))"
    rm -rf -- "${tmp:?}"
    [ "$fail" -eq 0 ]
}

# each planted mutant must change the file, still parse, and turn at least one row RED
MN_MUTANTS='m01_red_receipt_ignored	s/receipt_red "\$r"; then red=/false; then red=/
m02_green_without_go_line	s/\[ "\$clean" = 2 \] && grep -qE "\^\$GO_RE/[ "$clean" = 2 ] || grep -qE "^$GO_RE/
m03_judge_red_without_two_bound	s/if \[ "\$bound" = 2 \] && grep -qE/if grep -qE/
m04_ladder_decline_counted_red	s/\(rc \[01\]/(rc [012]/
m05_build_failure_not_red	s/[(]BUILD-FAILED[|]NOT-THE-RELEASE[|]/(NOT-THE-RELEASE|/
m06_sums_unchecked	s/sha256sum --strict --quiet -c SHA256SUMS > \/dev\/null 2>&1/true/
m07_commit_mismatch_ignored	s/\[ "\$v" = "\$c" \] [|][|]/true ||/
m08_replay_unchecked	s/\[ "\$\{replay%%\$.\\t.\*\}" = "\$rec" \] [|][|]/true ||/
m09_home_credentials_ignored	/\[ ! -r "\$HOME\/.cargo\/credentials" \]/d
m10_plant_ignored	s/\[ -z "\$4" \] [|][|] \{ reason="PLANTED/true || { reason="PLANTED/
m11_measured_c_measured_again	s/^    ! already_measured "\$repo" "\$c" "\$work" [|][|] return 0$/    :/
m12_foreign_run_ignored	s/\[ -z "\$f" \] [|][|] refuse "another models_t1/true || refuse "another models_t1/
m13_concurrent_red_kept	s/if \[ -n "\$red" \] && \[ -f "\$b\/concurrent" \]; then/if false; then/
m14_timeout_counted_red	s/124[|]137[)] line="models_t1 timed out/124|137) printf "red\\tx\\n"; return 0; line="/
m15_version_unchecked	s/\[ -n "\$ver" \] && \[ "\$v" = "\$ver" \] [|][|]/true ||/
m16_entry_unchecked	s/\[ -n "\$blob" \] && \[ "\$v" = "\$blob" \] \\$/true \\/
m75_host_conf_unpinned	s/"\$2:scripts\/release\/models_t1_hosts\.conf"\)/"$2:scripts\/release\/models_t1_hosts.conf.none")/
m17_unlisted_file_ignored	s/\[ "\$listed" = "\$have" \] [|][|]/true ||/
m18_token_guard_dropped_from_run	0,/^    no_token [|][|] refuse/s/^    no_token [|][|] refuse/    true || refuse/
m19_prune_kept_everything	s/^    tail -n "\$KEEP" -- "\$idx"/    cat -- "$idx"/
m20_real_ps_never_read	s/else ps -eo pgid=,args=; fi/else :; fi/
m21_plant_feeds_readiness	s/\[ -n "\$4" \] [|][|] bundle=\$ev/bundle=$ev/
m22_unmeasured_feeds_readiness	s/case \$state in green[|]red[)] \[/case $state in *) [/
m23_nightly_judges_a_scope	s/ MODELS_T1_SCOPE=none \&\&/ \&\&/
m24_green_rungs_ticketed	s/select\(.green != true\)/select(.green != null)/
m30_rung_without_green_unticketed	s/select\(.green != true\)/select(.green == false)/
m32_non_list_search_trusted	s/if type == "array" then length else error end/length/
m33_crux_scope_leaked	s/unset MODELS_T1_SCOPE && //
m34_measure_key_unchecked	s/\[ "\$\{v:-ladder\}" = "\$MEASURE" \] [|][|]/true ||/
m35_crux_pass_not_required	s/\.verdict == "PASS" and //
m36_crux_verdict_red_ignored	s/ or \.verdict == "RED"//
m37_crux_receipt_bound_to_nothing	s/\.apr\.version_line == \$w/true/
m38_crux_reads_the_ladder_receipt	s/r="\$b\/\$h\$RSUF.json"/r="$b\/$h.json"/
m39_crux_bundle_ticketed	s/^    \[ "\$j" = ladder \] [|][|] refuse/    true || refuse/
m40_crux_mode_ticketed	s/^    \[ "\$MEASURE" = ladder \] [|][|] refuse/    true || refuse/
m41_publish_skips_crux	/stage "\$repo" "\$work" pending-crux models-crux/d
m42_crux_run_measures_the_ladder	s/MODELS_T1_MEASURE=crux &&/MODELS_T1_MEASURE=ladder \&\&/
m43_publish_takes_a_measure	s/\[ -z "\$MEAS" \] [|][|] \[ "\$MODE" != --publish \] [|][|]/true ||/
m44_crux_takes_the_ladder_go_line	s/GO_RE=.MODELS GO \\\(CRUX smoke\\\) on./GO_RE="MODELS GO.*on"/
m45_crux_names_the_ladder_measurer	s/MEASURER_RE=.crux_sweep_shards\\\.sh./MEASURER_RE="model_ladder\\.sh"/
m46_masked_node_counted_as_token	s/\[ ! -r "\$ch\/credentials" \] && \[ ! -r "\$ch\/credentials.toml" \]/[ ! -e "$ch\/credentials" ] \&\& [ ! -e "$ch\/credentials.toml" ]/
m47_cargo_home_credentials_ignored	/\[ ! -r "\$ch\/credentials" \] && \[ ! -r "\$ch\/credentials.toml" \]/d
m48_nonrunners_ignored	s#if \(p in NONRUN\) return#if (0) return#
m49_no_exec_shell_counted_a_run	s#if \(noexec\) return 0#if (0) return 0#
m50_c_string_unread	s#if \(cf && j <= b\) return str#if (0) return str#
m51_wrapper_not_skipped	s#if \(!\(p in WA\)\) break#break#
m52_only_the_first_segment_judged	s#st = k \+ 1#st = n + 2#
m53_command_string_not_split	s#gsub\(/\[;&\|\(\)\\140\]/, " ; ", s\)#s = s#
m54_unknown_wrapper_option_skipped	s#return -1   \# M_WRAP_UNKNOWN_OPT#i++; continue#
m55_git_any_subcommand	s#\(strip\(w\[j\]\) in GITRO\)#1#
m56_bashrs_any_subcommand	s#\(strip\(w\[j\]\) in BRS\)#1#
m57_editor_command_ignored	s#return 0   \# M_EDITOR_COMMAND#continue#
m58_unknown_shell_letter_ignored	s#return anyt1\(w, a, b\)   \# M_SHELL_UNKNOWN_LETTER#continue#
m59_plus_n_read_as_noexec	s#if \(sg == "\+" && \(ch == "n" [|][|] ch == "c" [|][|] ch == "D"\)\) return anyt1\(w, a, b\)   \# M_PLUS_N#if (0) ch = ch#
m60_shell_option_arg_not_consumed	s#j \+= 1 \+ np; continue#j += 1; continue#
m61_rcfile_arg_not_consumed	s#\{ j \+= 2; continue \}   \# M_RCFILE_ARG#{ j++; continue }#
m62_unknown_long_option_skipped	s#return anyt1\(w, a, b\)   \# M_SHELL_UNKNOWN_LONG#j++; continue#
m63_options_read_after_script_operand	s#break   \# M_SCRIPT_OPERAND#j++; continue#
m64_assignment_not_skipped	s#while \(i <= b && strip\(w\[i\]\) ~ /\^\[A-Za-z_\]\[A-Za-z0-9_\]\*=/\) i\+\+#while (0) i++#
m66_wrapper_positional_not_skipped	s#return i \+ pos$#return i#
m67_taskset_cpu_list_not_marked	s#if \(x == "-c"\) tsc = 1;#if (x == "-c") tsc = 0;#
m68_models_t1_suffix_unbounded	s#models_t1\\\.sh\(\[\^A-Za-z0-9_\.-\]\|\$\)/#models_t1\\.sh/#
m69_models_t1_prefix_unbounded	s#/\(\^\|\[\^A-Za-z0-9_\.-\]\)models_t1#/models_t1#
m70_git_C_operand_not_skipped	s#if \(x == "-C"\) \{ j \+= 2; continue \}#if (x == "-C") { j++; continue }#
m71_shell_D_not_noexec	s#if \(ch == "n" [|][|] ch == "D"\) noexec = 1#if (ch == "n") noexec = 1#
m72_refusal_is_final	s/case \$s in green[|]red[)] say/case $s in green|red|not_measured) say/
m73_env_refusal_is_red	s/[(]BUILD-FAILED[|]NOT-THE-RELEASE/(BUILD-FAILED|ENV:|NOT-THE-RELEASE/
m76_body_outside_markers_dropped	s/tail -n \+\$\(\(el \+ 1\)\) "\$wd\/cur"/tail -n +99999 "$wd\/cur"/
m77_write_failure_passes	s/ \|\| die "writing \$rn failed: not proved"/ || true/
m78_read_back_unchecked	s/\[\[ \$back == \*"\$blk"\* \]\] \|\| die/true || die/
m79_bad_owner_opened	s/red\) rp_ticket_owner "\$ladder" > \/dev\/null \|\| die/red) true || die/
m80_same_commit_rewritten	s/if cmp -s -- "\$wd\/new" "\$wd\/cur"; then/if false; then/
m81_closed_rollup_written	s/ = OPEN \] \|\| die/ = OPEN ] || true || die/
m82_two_markers_accepted	s/print "BAD" \}/print "APPEND" }/
m74_real_build_failure_rerolled	s/case \$s in green[|]red[)] say/case $s in green) say/'
mutants() {
    local tmp pass=0 fail=0 name expr o rc
    tmp=$(mktemp -d) || exit 3
    cp -- "$SCRIPT_PATH" "$tmp/models_nightly.sh"
    # the mutant copy lives outside the tree, so it is pointed at the real policy library
    export MODELS_NIGHTLY_POLICY_LIB="${MODELS_NIGHTLY_POLICY_LIB:-$(dirname -- "$SCRIPT_PATH")/../lib/release_policy.sh}"
    if ! bash "$tmp/models_nightly.sh" --self-test > /dev/null 2>&1; then printf '  BROKE %-44s the unmutated script is not green in the mutant dir\n' baseline; rm -rf -- "${tmp:?}"; return 1; fi
    while IFS=$'\t' read -r name expr; do
        [ -n "$name" ] || continue
        sed -E -e "$expr" "$SCRIPT_PATH" > "$tmp/models_nightly.sh"
        if cmp -s "$SCRIPT_PATH" "$tmp/models_nightly.sh"; then printf '  BROKE %-44s changed nothing: its pattern no longer matches\n' "$name"; fail=$((fail + 1)); continue; fi
        if ! bash -n "$tmp/models_nightly.sh" 2> /dev/null; then printf '  BROKE %-44s does not parse\n' "$name"; fail=$((fail + 1)); continue; fi
        o=$(bash "$tmp/models_nightly.sh" --self-test 2>&1); rc=$?
        case "$rc:$o" in
            0:*) printf '  BROKE %-44s SURVIVED: the case table stayed green\n' "$name"; fail=$((fail + 1)) ;;
            *"  BROKE "*) printf '  ok    %-44s killed, %s row(s) broke\n' "$name" "$(printf '%s\n' "$o" | awk '/^  BROKE /{n++} END{print n+0}')"; pass=$((pass + 1)) ;;
            *) printf '  BROKE %-44s exit %s with no broken row: not a kill\n' "$name" "$rc"; fail=$((fail + 1)) ;;
        esac
    done < <(printf '%s\n' "$MN_MUTANTS")
    printf -- '--- %s/%s mutants killed ---\n' "$pass" "$((pass + fail))"
    rm -rf -- "${tmp:?}"
    [ "$fail" -eq 0 ]
}

# ---------------------------------------------------------------- main -----------------------------------------------
MODE=${1:-}; [ $# -eq 0 ] || shift
case $MODE in
    --self-test) self_test; exit $? ;;
    --mutants) mutants; exit $? ;;
    --run|--publish|--relay|--tickets) ;;
    *) echo "usage: models_nightly.sh --run|--publish|--relay|--tickets|--self-test|--mutants (see the header)" >&2; exit 2 ;;
esac
REPO=""; WORK=""; COMMIT=""; OUT=""; EVIDENCE=""; PLANT=""; MEAS=""
while [ $# -gt 0 ]; do
    case $1 in
        --repo|--work|--commit|--out|--evidence|--timeout|--measure)
            [ $# -ge 2 ] || { echo "models_nightly: $1 needs a value" >&2; exit 2; }
            case $1 in
                --repo) REPO=$2 ;; --work) WORK=$2 ;; --commit) COMMIT=$2 ;;
                --out) OUT=$2 ;; --evidence) EVIDENCE=$2 ;; --timeout) TMO=$2 ;; --measure) MEAS=$2 ;;
            esac
            shift 2 ;;
        --plant-red) PLANT=1; shift ;;
        *) echo "models_nightly: unknown argument '$1'" >&2; exit 2 ;;
    esac
done
[[ $TMO =~ ^[1-9][0-9]*$ ]] || { echo "models_nightly: --timeout '$TMO' is not a positive integer" >&2; exit 2; }
# --publish commits both measures' bundles in one push, so a --measure there would name nothing it obeys
[ -z "$MEAS" ] || [ "$MODE" != --publish ] || { echo "models_nightly: --publish publishes every measure; it takes no --measure" >&2; exit 2; }
set_measure "${MEAS:-ladder}" || { echo "models_nightly: --measure '$MEAS' is neither ladder nor crux" >&2; exit 2; }
case $MODE in
    --run|--publish)
        [ -n "$REPO" ] && [ -n "$WORK" ] || { echo "models_nightly: $MODE needs --repo and --work" >&2; exit 2; }
        git -C "$REPO" rev-parse --git-dir > /dev/null 2>&1 || { echo "models_nightly: '$REPO' is not a git repository" >&2; exit 2; }
        mkdir -p -- "$WORK" && WORK=$(cd "$WORK" && pwd -P) || { echo "models_nightly: cannot use --work '$WORK'" >&2; exit 2; }
        if [ "$MODE" = --run ]; then run "$REPO" "$WORK" "$COMMIT" "$TMO"; else publish "$REPO" "$WORK"; fi ;;
    --relay)
        [[ $COMMIT =~ ^[0-9a-f]{40}$ ]] && [ -n "$OUT" ] || { echo "models_nightly: --relay needs --commit <40-hex sha> and --out" >&2; exit 2; }
        relay "$COMMIT" "$OUT" "$EVIDENCE" "$PLANT" ;;
    --tickets)
        [[ $COMMIT =~ ^[0-9a-f]{40}$ ]] && [ -n "$OUT" ] && [ -d "$EVIDENCE" ] || { echo "models_nightly: --tickets needs --commit <40-hex sha>, --evidence <bundle dir> and --out <file>" >&2; exit 2; }
        tickets "$EVIDENCE" "$COMMIT" "$OUT" ;;
esac
