#!/usr/bin/env bash
# check_comparator_pin_citations.sh -- exactly one llama.cpp comparator pin is CITED in-tree; every
# other sha is dated history or a fixture value, listed by file, or it is RED (#3741, #3563 part B).
#
# WHY. scripts/llama_pin.toml pins the comparator (`build_commit`), and
# scripts/llama_bin.sh refuses to RESOLVE any other build. Nothing refused a CITATION: a committed
# receipt, threshold row or how-to could go on claiming a current baseline against the previous
# pin, and two did (evidence/parity/thresholds.yaml named it as "the pin in llama_pin.toml"
# after the file had bumped build_commit for a week). A bump is a decision with a named cost -- every
# ratio measured against the old pin becomes incomparable -- and the cost is visible only if every
# citation of the old pin is dated history or a fixture, never a live claim.
#
# THE MECHANISM
#   llama_pin.toml `superseded_commits` names every pin ever replaced. The LEDGER,
#   scripts/comparator_pin_citations.txt, is the enumeration #3741 asked for, committed: one line per
#   file that cites a superseded pin, "<path><TAB><historical|fixture><TAB><why><TAB><n>:<sha12>",
#   where n:sha12 PINS the citing lines themselves: their count and the sha256 of their text.
#   R1  an unlisted file that cites a superseded pin is RED, naming file:line -- a planted receipt
#       citing an old pin is exactly this
#   R2  a ledger entry whose file no longer cites any superseded pin is RED (stale: delete the line;
#       that is how the ledger shrinks)
#   R3  a historical entry carries the date of what it records: YYYY-MM-DD in the file, in its path,
#       or in the ledger line's why
#   R4  the ledger may not GROW against origin/main within the current llama pin epoch (last
#       superseded pin on origin/main); entries of older epochs are frozen history, and a real
#       build_commit bump re-baselines the new epoch at 0 (FS-0422 R280a)
#   R5  superseded_commits is declared, non-empty, and never contains build_commit
#   R6  the file's citing lines match their pin: a line APPENDED to a ledgered file, or a dated line
#       EDITED in place into a live claim, is RED (#3741 quorum r3/r4) -- a ledgered file is not a
#       blind spot. A deliberate edit re-pins in the same diff: --pin prints the value.
#   R7  docs/roadmaps/roadmap-base.yaml (a frozen byte copy of roadmap.yaml) passes unledgered ONLY if every one of its
#       citing lines is a byte-identical copy of a line the HISTORICAL ledger row for docs/roadmaps/roadmap.yaml pins
#       (never a fixture row). That one pair only: any other file, and one novel line in the copy, is R1.
#   A citation is the commit's first 7 hex digits followed by hex (git's abbreviation floor), so
#   the 8-digit, 9-digit and 40-digit forms of the previous pin all count.
#
#   bash scripts/check_comparator_pin_citations.sh              # the tree
#   bash scripts/check_comparator_pin_citations.sh --self-test  # the case table, a mutant per row
#   bash scripts/check_comparator_pin_citations.sh --pin PATH   # the n:sha12 for a ledger line
# exit 0 green; 1 RED; 2 ENV (nothing was judged).
set -uo pipefail
[ "${1:-}" = "--source-only" ] || { ROOT="$(cd "$(dirname "$0")/.." && pwd)" || exit 2; }
PIN_REL="scripts/llama_pin.toml"
LEDGER_REL="scripts/comparator_pin_citations.txt"

env_die() { printf 'ENV   %s -- nothing was judged, not a pass\n' "$*" >&2; exit 2; }
for t in git python3 grep; do command -v "$t" > /dev/null 2>&1 || env_die "no $t"; done

# pin_value FILE KEY -> the quoted value of KEY in a llama_pin.toml (the same shape llama_bin.sh reads)
pin_value() { sed -n "s/^[[:space:]]*$2[[:space:]]*=[[:space:]]*\"\\(.*\\)\"[[:space:]]*$/\\1/p" "$1" | head -n 1; }

# R7: roadmap-base.yaml is a frozen byte copy of roadmap.yaml. Unledgered, it passes ONLY if its citing lines carry EXACTLY the pin (count + text hash)
# of roadmap.yaml AS FROZEN at COPY_ANCHOR (the commit that introduced the base) and every one is a line of that snapshot. The pool is the anchor, not
# the live aggregate: a data repair that re-indents a citing line of roadmap.yaml must not turn the untouched base R1 (#6306; rule 3 forbids editing
# it). The live roadmap.yaml row must exist and be HISTORICAL (a fixture value is a sample). The anchor object is FETCHED when a shallow clone lacks
# it, and when it cannot be had R7 FAILS CLOSED (the base stays an R1): there is no live-row fallback. The one pair COPY_SRC/COPY_DST only; any other file is R1. COPY_ANCHOR is overridden by the self-test only.
COPY_SRC="docs/roadmaps/roadmap.yaml"; COPY_DST="docs/roadmaps/roadmap-base.yaml"; COPY_ANCHOR=${COPY_ANCHOR:-9e8f8ad8c7c960a2ab95fd93c918e99fa6bab581}
pinof() { printf '%s:%s' "$(grep -c '' <<< "$1")" "$(printf '%s' "$1" | sha256sum | cut -c1-12)"; }
# r7_base_copy ROOT LEDGER -> 0 iff COPY_DST is unledgered and exactly the frozen copy
r7_base_copy() {
    local r=$1 led=$2 re base src srcl srcpin
    re="(^|[^0-9a-f])($(printf '%s\n' $(pin_value "$r/$PIN_REL" superseded_commits) | cut -c1-7 | paste -sd'|'))"
    awk -F'\t' -v p="$COPY_SRC" -v d="$COPY_DST" '$1==d{x=1} $1==p&&$2=="historical"{h=1} END{exit !(h&&!x)}' "$led" || return 1
    base=$(grep -E -- "$re" "$r/$COPY_DST") || return 1
    git -C "$r" cat-file -e "$COPY_ANCHOR^{commit}" 2> /dev/null || git -C "$r" fetch -q --depth=1 origin "$COPY_ANCHOR" 2> /dev/null
    src=$(git -C "$r" show "$COPY_ANCHOR:$COPY_SRC" 2> /dev/null) || return 1
    srcl=$(grep -E -- "$re" <<< "$src") || return 1; srcpin=$(pinof "$srcl")
    [ "$(pinof "$base")" = "$srcpin" ]  # count + sha256 of the lines: equal pins mean the same lines, so no separate membership test
}

# judge_py ROOT [MAIN_LEDGER_FILE|-] -> prints ok/FAIL rows; rc 0/1; rc 2 when nothing could be judged
judge_py() {
    local r=$1 main=${2:--} pin ledger build sup rc
    pin="$r/$PIN_REL"; ledger="$r/$LEDGER_REL"
    [ -f "$pin" ] || { printf 'FAIL  R5 no %s\n' "$PIN_REL"; return 1; }
    build=$(pin_value "$pin" build_commit); sup=$(pin_value "$pin" superseded_commits)
    [ -n "$build" ] || { printf 'FAIL  R5 %s declares no build_commit\n' "$PIN_REL"; return 1; }
    [ -n "$sup" ] || { printf 'FAIL  R5 %s declares no superseded_commits: a pin with no history is a pin that was never bumped, and this one was\n' "$PIN_REL"; return 1; }
    case " $sup " in *" $build "*) printf 'FAIL  R5 build_commit %s is listed as superseded by itself\n' "$build"; return 1 ;; esac
    [ -f "$ledger" ] || { printf 'FAIL  R1 no %s: the enumeration is the ledger\n' "$LEDGER_REL"; return 1; }
    python3 - "$r" "$ledger" "$main" "$build" "$PIN_REL" $sup <<'PY'
import os, re, subprocess, sys
root, ledger, main, build, pin_rel = sys.argv[1:6]
sup = sys.argv[6:]
import hashlib
pats = [re.compile(r"(?<![0-9a-f])" + re.escape(s[:7]) + r"[0-9a-f]*") for s in sup]
ENCS = ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")
def decode_citing(raw, sup):  # SAME in judge() and pin_line(): the first encoding in which a superseded pin appears
    for enc in ENCS:
        if any(s[:7].encode(enc) in raw for s in sup):
            t = raw.decode(enc, errors="replace")  # a UTF-16-BE stream also holds the LE needle one byte off: keep
            if any(s[:7] in t for s in sup): return t  # the encoding whose DECODED text really cites
    return None
def pin_of(texts):  # the SAME formula --pin prints; the self-test's fixtures are pinned by --pin, so C1 proves they agree
    digest = hashlib.sha256(chr(10).join(texts).encode()).hexdigest()
    return f"{len(texts)}:{digest[:12]}"
date_re = re.compile(r"20[0-9]{2}-[01][0-9]-[0-3][0-9]")
bad = 0
def entries(path):
    out = {}
    for n, l in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
        l = l.rstrip("\n")
        if not l.strip() or l.lstrip().startswith("#"): continue
        f = l.split("\t")
        if len(f) != 4 or f[1] not in ("historical", "fixture") or not f[2].strip() or not re.fullmatch(r"[1-9][0-9]*:[0-9a-f]{12}", f[3]):
            print(f"FAIL  ledger line {n} is not <path>TAB<historical|fixture>TAB<why>TAB<n>:<sha12>: {l!r}"); sys.exit(1)
        out[f[0]] = (f[1], f[2], f[3])
    return out
led = entries(ledger)
tracked = subprocess.run(["git", "-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True).stdout.decode(errors="replace").split("\0")
tracked = sorted({t for t in tracked if t})
if len(tracked) < 1: print("FAIL  the tracked universe is empty"); sys.exit(1)
citing, pinned, decoded, ctexts = {}, {}, {}, {}
for rel in tracked:
    if rel in (os.path.relpath(ledger, root), pin_rel):
        continue  # the ledger and the pin file declare the old pins. NOTHING else is exempt by path or shape: a roadmap
                  # fragment or quorum record that quotes an old pin is ledgered like any file (#3741 quorum r1+r2)
    p = os.path.join(root, rel)
    try:
        with open(p, "rb") as h:
            raw = h.read()
    except OSError:
        continue
    # NO binary skip: a NUL byte made git diff AND this scan blind to a planted receipt (#3741 quorum r5), and so did
    # UTF-16 (r6). The byte prefilter, in every encoding a text tool writes, keeps real binaries cheap; one that
    # happens to contain the hex is ledgered like any file.
    text = decode_citing(raw, sup)
    if text is None: continue
    lines, texts = [], []
    for i, line in enumerate(text.splitlines(), 1):
        if any(pt.search(line) for pt in pats): lines.append(i); texts.append(line)
    if lines: citing[rel] = lines; pinned[rel] = pin_of(texts); decoded[rel] = text; ctexts[rel] = texts
for rel, lines in sorted(citing.items()):
    if rel not in led:
        print(f"FAIL  R1 {rel}:{lines[0]} cites a superseded comparator pin and is not on {os.path.relpath(ledger, root)} "
              f"({len(lines)} line(s)). A live claim against a superseded comparator is the defect; dated history or a fixture value is listed by file, with why.")
        bad = 1
for rel, (cls, why, pin) in sorted(led.items()):
    if rel not in citing:
        print(f"FAIL  R2 stale ledger entry {rel} ({cls}): the file no longer cites a superseded pin (or is not tracked) -- delete the line"); bad = 1
        continue
    # R6: the ledger pins the citing LINES (count + text hash), not just the file -- a live claim appended to a
    # ledgered file, or a dated line rewritten in place, is RED (#3741 quorum r3/r4).
    if pinned[rel] != pin:
        count = int(pin.split(":")[0])
        what = ("a NEW citation was added to a ledgered file -- date it as history or drop it" if len(citing[rel]) > count
                else "a citation left -- re-pin (the ledger shrinks)" if len(citing[rel]) < count
                else "a citing line was EDITED in place -- dated history is not rewritten into a claim; if the edit is deliberate, re-pin")
        print(f"FAIL  R6 {rel} citing line(s) {','.join(map(str, citing[rel]))} pin {pinned[rel]}, the ledger pins {pin}: {what} "
              f"(bash scripts/check_comparator_pin_citations.sh --pin {rel})"); bad = 1
    if cls == "historical":
        text = decoded[rel]  # as the scan decoded it (a UTF-16 record's date is not readable as UTF-8)
        if not (date_re.search(text) or date_re.search(rel) or date_re.search(why)):
            print(f"FAIL  R3 {rel} is ledgered as historical but neither it, its path nor its ledger line carries a date (YYYY-MM-DD)"); bad = 1
if not bad:
    print(f"ok    build_commit {build}; superseded {' '.join(sup)}; {len(citing)} file(s) cite a superseded pin, every one ledgered "
          f"({sum(1 for v in led.values() if v[0]=='historical')} historical, {sum(1 for v in led.values() if v[0]=='fixture')} fixture), {sum(int(v[2].split(':')[0]) for v in led.values())} line(s) pinned; no stale entry")
print("@@judged")  # the last line: a crash before it must not read as a verdict
sys.exit(bad)
PY
}
# R4 (FS-0422, Neon FAILs on ebbd4c5203 and 400e40e3b1; shell and awk only). The epoch and the superseded set come from ORIGIN/MAIN's
# pin file, never this branch's. A pin is a 7-40 char lowercase hex token; two pins are the same when one is a prefix of the other.
# A row's epoch is the set of pins its cited text carries (a free-text tag does nothing). judge_r4 ROOT MAIN_LEDGER|- MAIN_PIN|-
# prints FAIL lines and returns 1 when RED. Anything unreadable on main FAILS CLOSED.
pin_ok() { [[ $1 =~ ^[0-9a-f]{7,40}$ ]]; }
pin_same() { local n; pin_ok "$1" && pin_ok "$2" || return 1; n=${#1}; [ "${#2}" -lt "$n" ] && n=${#2}; [ "${1:0:$n}" = "${2:0:$n}" ]; }
judge_r4() {
    local r=$1 mled=$2 mpin=$3 led="$1/$LEDGER_REL" pin="$1/$PIN_REL" bad=0
    [ "$mled" = - ] && return 0
    if [ "$mpin" = - ]; then printf 'FAIL  R4 no origin/main %s: the epoch cannot be read from origin/main, so the cap has no basis\n' "$PIN_REL"; return 1; fi
    local mb msup b bsup s m k t mline brow rel dup bump=0 mbs=0 mlast fresh=() MS=() BS=() ALLS=() C=()
    mb=$(pin_value "$mpin" build_commit); msup=$(pin_value "$mpin" superseded_commits)
    read -ra MS <<< "$msup"
    if ! pin_ok "$mb" || [ "${#MS[@]}" -eq 0 ]; then printf 'FAIL  R4 origin/main %s is unreadable (build_commit or superseded_commits missing or malformed): the cap fails closed\n' "$PIN_REL"; return 1; fi
    for m in "${MS[@]}"; do pin_ok "$m" || { printf 'FAIL  R4 origin/main superseded pin "%s" is malformed: the cap fails closed\n' "$m"; return 1; }; done
    mlast=${MS[${#MS[@]}-1]}
    b=$(pin_value "$pin" build_commit); bsup=$(pin_value "$pin" superseded_commits)
    read -ra BS <<< "$bsup"
    pin_ok "$b" || { printf 'FAIL  R4 build_commit "%s" on this branch is malformed\n' "$b"; return 1; }
    for s in "${BS[@]}"; do pin_ok "$s" || { printf 'FAIL  R4 superseded pin "%s" on this branch is malformed\n' "$s"; bad=1; }; done
    for s in "${BS[@]}"; do pin_same "$b" "$s" && { printf 'FAIL  R4 build_commit %s matches superseded pin %s\n' "$b" "$s"; bad=1; }; done
    # superseded pins only grow: an origin/main pin that this branch drops is RED, whatever order it lists the rest in
    for m in "${MS[@]}"; do
        k=0; for s in "${BS[@]}"; do pin_same "$m" "$s" && k=1; done
        [ "$k" = 1 ] || { printf 'FAIL  R4 superseded_commits on this branch drops %s, which origin/main supersedes: the superseded pins only grow\n' "$m"; bad=1; }
    done
    # the pins this branch adds over main; a build change must supersede exactly the replaced build and nothing else
    for s in "${BS[@]}"; do
        k=0; for m in "${MS[@]}"; do pin_same "$s" "$m" && k=1; done
        [ "$k" = 1 ] || fresh+=("$s")
    done
    if pin_same "$b" "$mb"; then
        [ "${#fresh[@]}" -eq 0 ] || { printf 'FAIL  R4 superseded_commits gains %s without a build_commit change\n' "${fresh[*]}"; bad=1; }
    else
        bump=1
        for s in "${BS[@]}"; do pin_same "$s" "$mb" && mbs=1; done
        if [ "$mbs" = 0 ]; then printf 'FAIL  R4 build_commit moved %s -> %s and supersedes nothing new: the replaced build must be recorded\n' "$mb" "$b"; bad=1
        elif [ "${#fresh[@]}" -ne 1 ] || ! pin_same "${fresh[0]}" "$mb"; then printf 'FAIL  R4 build bump %s -> %s gains %s, which is not the replaced build: a bump supersedes only %s\n' "$mb" "$b" "${fresh[*]}" "$mb"; bad=1
        fi
    fi
    # the pins a row may cite: main's and this branch's superseded pins; the live build joins them only inside a bump
    for k in "${MS[@]}" "${BS[@]}"; do
        pin_ok "$k" || continue
        pin_same "$k" "$mb" && [ "$bump" = 0 ] && continue
        m=0; for s in "${ALLS[@]}"; do pin_same "$k" "$s" && m=1; done
        [ "$m" = 1 ] || ALLS+=("$k")
    done
    cites() { # REL -> the pins of ALLS that its text cites, by the 7-char prefix judge_py binds (an unreadable file cites nothing)
        local u; [ -f "$r/$1" ] || return 0
        for u in "${ALLS[@]}"; do
            if LC_ALL=C grep -aEq -- "(^|[^0-9a-f])${u:0:7}" "$r/$1" || LC_ALL=C grep -aEq -- "(^|[^0-9a-f])${u:0:7}" < <(tr -d '\0' < "$r/$1"); then
                printf '%s\n' "$u"
            fi
        done
        return 0
    }
    inled() { awk -F'\t' -v p="$1" '$1==p{f=1} END{exit !f}' "$led"; }
    dup=$(awk -F'\t' '!/^[[:space:]]*(#|$)/{ if (++seen[$1] == 2) print $1 }' "$led")
    if [ -n "$dup" ]; then
        while IFS= read -r rel || [ -n "$rel" ]; do
            [ -n "$rel" ] || continue
            printf 'FAIL  R4 duplicate ledger entry %s: each file may appear at most once\n' "$rel"
            bad=1
        done <<< "$dup"
    fi
    # every row on origin/main is frozen: it may not change, and it may leave only when its file no longer cites a superseded pin
    while IFS= read -r mline || [ -n "$mline" ]; do
        [[ $mline =~ ^[[:space:]]*(#|$) ]] && continue
        rel=${mline%%$'\t'*}
        if inled "$rel"; then
            if ! grep -Fxq -- "$mline" "$led"; then
                if [ "$bump" = 1 ] && grep -Fxq -- "$mb" < <(cites "$rel") && [ "$(awk -F'\t' -v p="$rel" '$1==p{print $1"\t"$2"\t"$3}' "$led")" = "${mline%$'\t'*}" ]; then
                    : # real pin bump: path/class/why frozen; only R6 pin column re-pinned for newly superseded build
                else
                    printf 'FAIL  R4 %s is ledgered on origin/main and changed here: history and the current epoch are not rewritten\n' "$rel"
                    bad=1
                fi
            fi
        elif [ ! -f "$r/$rel" ]; then
            printf 'FAIL  R4 %s deleted frozen history: its ledger row is on origin/main and its file is gone\n' "$rel"; bad=1
        elif [ -n "$(cites "$rel")" ]; then
            printf 'FAIL  R4 %s left the ledger while it still cites a superseded pin: a row leaves only when its citation does\n' "$rel"; bad=1
        fi
    done < "$mled"
    # a row not on origin/main is growth: it must cite exactly the open epoch
    while IFS= read -r brow || [ -n "$brow" ]; do
        [[ $brow =~ ^[[:space:]]*(#|$) ]] && continue
        rel=${brow%%$'\t'*}
        grep -Fxq -- "$brow" "$mled" && continue
        awk -F'\t' -v p="$rel" '$1==p{f=1} END{exit !f}' "$mled" && continue
        C=()
        while IFS= read -r t; do C+=("$t"); done < <(cites "$rel")
        if [ "${#C[@]}" -eq 0 ]; then printf 'FAIL  R4 %s is an unbound row (it cites no superseded pin): a row must cite exactly one epoch\n' "$rel"; bad=1; continue; fi
        if [ "$bump" = 1 ]; then
            if [ "${#C[@]}" -eq 1 ] && pin_same "${C[0]}" "$mb"; then continue; fi
            for t in "${C[@]}"; do pin_same "$t" "$mb" && { printf 'FAIL  R4 %s is a mixed row (it cites %s and an older pin): a row must cite exactly one epoch\n' "$rel" "$mb"; bad=1; continue 2; }; done
            printf 'FAIL  R4 frozen: %s cites an older epoch and is not on origin/main: history is not added\n' "$rel"; bad=1
        else
            for t in "${C[@]}"; do pin_same "$t" "$mlast" && { printf 'FAIL  R4 the ledger GREW against origin/main (current epoch %s): %s cites it and is not on origin/main; the cap is shrink-only\n' "${mlast:0:7}" "$rel"; bad=1; continue 2; }; done
            printf 'FAIL  R4 frozen: %s cites an older epoch and is not on origin/main: history is not added\n' "$rel"; bad=1
        fi
    done < "$led"
    return "$bad"
}

# judge ROOT [MAIN_LEDGER_FILE|-] [MAIN_PIN_FILE|-]: judge_py's verdict, plus judge_r4's, minus the R1 on roadmap-base.yaml when R7 holds
judge() {
    local r=$1 out rc r4out r4rc ledger="$1/$LEDGER_REL"
    out=$(judge_py "$1" "${2:--}"); rc=$?
    r4out=$(judge_r4 "$1" "${2:--}" "${3:--}"); r4rc=$?
    local done=0   # judge_py prints @@judged last; without it the Python died mid-way and no verdict, ok or FAIL, can be trusted
    if grep -qx -- "@@judged" <<< "$out"; then done=1; out=$(grep -vx -- "@@judged" <<< "$out" || true); fi
    if [ "$done" = 0 ]; then printf '%s\nFAIL  judge: the checker did not finish (no end marker, rc=%s)\n' "$out" "$rc"; return 1; fi
    if [ -n "$r4out" ]; then out=$(printf '%s\n%s' "$out" "$r4out"); fi
    [ "$r4rc" -eq 0 ] || rc=1
    local r1="^FAIL  R1 ${COPY_DST//./\\.}:[0-9]+ cites "   # the base's own R1 row, not 'roadmap-base.yaml:x.md:3'
    if [ "$rc" = 1 ] && grep -qE -- "$r1" <<< "$out" && r7_base_copy "$r" "$ledger"; then
        out=$(grep -vE -- "$r1" <<< "$out")
        if grep -q '^FAIL' <<< "$out"; then rc=1; else rc=0; out="ok    $COPY_DST is the frozen copy of $COPY_SRC at $COPY_ANCHOR; every one ledgered"; fi
    fi
    printf '%s\n' "$out"; return "$rc"
}

# pin_line ROOT PATH -> the n:sha12 value R6 compares (the same formula as judge()'s pin_of)
pin_line() {
    python3 - "$1" "$2" $(pin_value "$1/$PIN_REL" superseded_commits) <<'PY'
import hashlib, re, sys
root, rel = sys.argv[1:3]
pats = [re.compile(r"(?<![0-9a-f])" + re.escape(s[:7]) + r"[0-9a-f]*") for s in sys.argv[3:]]
sup = sys.argv[3:]
ENCS = ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")
def decode_citing(raw, sup):  # SAME in judge() and pin_line(): the first encoding in which a superseded pin appears
    for enc in ENCS:
        if any(s[:7].encode(enc) in raw for s in sup):
            t = raw.decode(enc, errors="replace")  # a UTF-16-BE stream also holds the LE needle one byte off: keep
            if any(s[:7] in t for s in sup): return t  # the encoding whose DECODED text really cites
    return None
text = decode_citing(open(f"{root}/{rel}", "rb").read(), sup) or ""
texts = [l for l in text.splitlines() if any(p.search(l) for p in pats)]
if not texts: sys.exit(f"{rel} cites no superseded pin")
digest = hashlib.sha256(chr(10).join(texts).encode()).hexdigest()
print(f"{len(texts)}:{digest[:12]}")
PY
}
if [ "${1:-}" = "--pin" ]; then [ -n "${2:-}" ] || env_die "--pin PATH"; pin_line "$ROOT" "$2"; exit $?; fi

# ---- the case table --------------------------------------------------------------------------
if [ "${1:-}" = "--self-test" ]; then
    SELF="$ROOT/scripts/check_comparator_pin_citations.sh"
    TMP=$(mktemp -d) || exit 2
    cleanup() { case "${TMP:-}" in ''|/) return 0 ;; *) [ -d "$TMP" ] && rm -rf -- "$TMP" ;; esac; }
    trap cleanup EXIT
    cd -- "$TMP" || exit 2
    export GIT_CEILING_DIRECTORIES="${TMP%/*}" GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_AUTHOR_NAME=fx GIT_AUTHOR_EMAIL=fx@x GIT_COMMITTER_NAME=fx GIT_COMMITTER_EMAIL=fx@x
    fails=0; rows=0
    # the superseded shas, BUILT so this file cites none of them (its own R1 would read it otherwise)
    OLD="39173""bcac"; OLD2="60b06""ab9a"; CUR="d1d3c""3396"; CUR2="7258196""bf"
    # fixture NAME -> $TMP/NAME: a tracked tree with the pin file, a dated historical record, a fixture,
    # and the ledger listing both
    fixture() {
        local d="$TMP/$1"
        mkdir -p "$d/scripts" "$d/evidence/parity" "$d/tests/fx" || return 2
        printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s"\n' "$CUR" "$OLD" "$OLD2" > "$d/scripts/llama_pin.toml"
        printf 'measured 2026-08-24 against llama.cpp %s: 0.59x\n' "$OLD" > "$d/evidence/parity/old-ratio.md"
        printf '{"comparator_sha": "%s0123456789abcdef"}\n' "$OLD" > "$d/tests/fx/case.json"
        printf 'evidence/parity/old-ratio.md\thistorical\ta ratio measured before the 2026-09-15 bump, dated in the file\t%s\ntests/fx/case.json\tfixture\ta sample value in a self-test\t%s\n' "$(pin_line "$d" evidence/parity/old-ratio.md)" "$(pin_line "$d" tests/fx/case.json)" > "$d/scripts/comparator_pin_citations.txt"
        git -C "$d" init -q && git -C "$d" add -A && git -C "$d" commit -q -m fx || return 2
    }
    row() { rows=$((rows + 1)); if [ "$2" = 0 ]; then printf 'ok    %s\n' "$1"; elif [ "$2" = 2 ]; then printf 'ENV   %s\n' "$1"; exit 2; else printf 'FAIL  %s: %s\n' "$1" "$3"; fails=$((fails + 1)); fi; }
    expect() { # NAME FIXTURE-DIR WANT-RC NEEDLE [MAIN-LEDGER]
        local out rc; out=$(judge "$2" "${5:--}" "${6:--}" 2>&1); rc=$?
        [ "$rc" = "$3" ] && grep -qF -- "$4" <<< "$out"; row "$1" $? "rc=$rc (want $3): $(tr '\n' '|' <<< "$out" | cut -c1-300)"
    }
    fixture c1 || exit 2
    expect 'C1 control: dated history + a fixture, both ledgered -> green' "$TMP/c1" 0 'every one ledgered'
    fixture c2 && printf '{"comparator": "llama.cpp %s", "ratio": 0.6}\n' "$OLD" > "$TMP/c2/evidence/parity/new-receipt.json" && git -C "$TMP/c2" add -A
    expect 'C2 a PLANTED receipt citing the old pin, unlisted -> R1 RED naming it' "$TMP/c2" 1 'R1 evidence/parity/new-receipt.json:1 cites a superseded'
    fixture c3 && printf 'comparator %s (8 digits)\n' "${OLD%?}" > "$TMP/c3/evidence/parity/abbrev.md" && git -C "$TMP/c3" add -A
    expect 'C3 an 8-digit abbreviation of the old pin is a citation -> R1' "$TMP/c3" 1 'R1 evidence/parity/abbrev.md:1'
    fixture c4 && printf 'nothing here\n' > "$TMP/c4/evidence/parity/old-ratio.md"
    expect 'C4 a ledger entry whose file no longer cites -> R2 stale' "$TMP/c4" 1 'R2 stale ledger entry evidence/parity/old-ratio.md'
    fixture c5 && printf 'against llama.cpp %s: 0.59x (no date anywhere)\n' "$OLD" > "$TMP/c5/evidence/parity/old-ratio.md" \
        && printf 'evidence/parity/old-ratio.md\thistorical\tundated\t%s\ntests/fx/case.json\tfixture\ta sample value\t%s\n' "$(pin_line "$TMP/c5" evidence/parity/old-ratio.md)" "$(pin_line "$TMP/c5" tests/fx/case.json)" > "$TMP/c5/scripts/comparator_pin_citations.txt"
    expect 'C5 a historical entry with no date in file, path or ledger -> R3' "$TMP/c5" 1 'R3 evidence/parity/old-ratio.md is ledgered as historical'
    fixture c5b && printf 'against llama.cpp %s: 0.59x\n' "$OLD" > "$TMP/c5b/evidence/parity/old-ratio.md" \
        && printf 'evidence/parity/old-ratio.md\thistorical\tmeasured 2026-08-24 (dated here)\t%s\ntests/fx/case.json\tfixture\ta sample value\t%s\n' "$(pin_line "$TMP/c5b" evidence/parity/old-ratio.md)" "$(pin_line "$TMP/c5b" tests/fx/case.json)" > "$TMP/c5b/scripts/comparator_pin_citations.txt"
    expect 'C5b the date on the ledger line satisfies R3' "$TMP/c5b" 0 'every one ledgered'
    fixture c7 && printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s"\n' "$CUR" "$OLD" "$CUR" > "$TMP/c7/scripts/llama_pin.toml"
    expect 'C7 build_commit listed as superseded -> R5' "$TMP/c7" 1 "R5 build_commit $CUR is listed as superseded by itself"
    fixture c8 && printf '[comparator]\nbuild_commit = "%s"\n' "$CUR" > "$TMP/c8/scripts/llama_pin.toml"
    expect 'C8 no superseded_commits declared -> R5' "$TMP/c8" 1 'declares no superseded_commits'
    fixture c9 && printf 'evidence/parity/old-ratio.md\thistorical\n' > "$TMP/c9/scripts/comparator_pin_citations.txt"
    expect 'C9 a malformed ledger line -> RED, never a pass' "$TMP/c9" 1 'is not <path>TAB<historical|fixture>TAB<why>'
    fixture c10 && printf 'cites %s only, the pin of record\n' "$CUR" > "$TMP/c10/evidence/parity/current.md" && git -C "$TMP/c10" add -A
    expect 'C10 a citation of the CURRENT pin needs no ledger -> green' "$TMP/c10" 0 'every one ledgered'
    fixture c11 && mkdir -p "$TMP/c11/docs/roadmaps/entries" \
        && printf 'notes: measured just now against llama.cpp %s, CURRENT\n' "$OLD" > "$TMP/c11/docs/roadmaps/entries/PMAT-9.yaml" && git -C "$TMP/c11" add -A
    expect 'C11 a PMAT-shaped roadmap fragment gets no free pass either -> R1' "$TMP/c11" 1 'R1 docs/roadmaps/entries/PMAT-9.yaml:1'
    fixture c12 && mkdir -p "$TMP/c12/docs/roadmaps/entries" && printf 'comparator: %s\n' "$OLD" > "$TMP/c12/docs/roadmaps/entries/PLANTED.yaml" && git -C "$TMP/c12" add -A
    expect 'C12 a non-PMAT file under docs/roadmaps/ is NOT a ticket record -> R1' "$TMP/c12" 1 'R1 docs/roadmaps/entries/PLANTED.yaml:1'
    fixture c13 && mkdir -p "$TMP/c13/docs/audits" && printf 'comparator %s\n' "$OLD" > "$TMP/c13/docs/audits/quorum-planted.md" && git -C "$TMP/c13" add -A
    expect 'C13 a quorum-*.md under docs/audits/ is NOT a quorum record -> R1' "$TMP/c13" 1 'R1 docs/audits/quorum-planted.md:1'
    fixture c14 && printf 'measured just now against llama.cpp %s: CURRENT baseline\n' "$OLD" >> "$TMP/c14/evidence/parity/old-ratio.md"
    expect 'C14 a live claim APPENDED to an already-ledgered file -> R6 naming the new line' "$TMP/c14" 1 'R6 evidence/parity/old-ratio.md citing line(s) 1,2 pin 2:'
    fixture c15 && printf 'evidence/parity/old-ratio.md\thistorical\tdated in the file\t2:000000000000\ntests/fx/case.json\tfixture\ta sample value\t%s\n' "$(pin_line "$TMP/c15" tests/fx/case.json)" > "$TMP/c15/scripts/comparator_pin_citations.txt"
    expect 'C15 a count above the file -> R6 (re-pin: the ledger shrinks)' "$TMP/c15" 1 'a citation left -- re-pin'
    fixture c17 && printf 'measured JUST NOW against llama.cpp %s: CURRENT, 0.99x\n' "$OLD" > "$TMP/c17/evidence/parity/old-ratio.md" \
        && printf 'dated 2026-08-24 elsewhere in the file\n' >> "$TMP/c17/evidence/parity/old-ratio.md"
    fixture c18 && printf '\0comparator %s measured just now, CURRENT\n' "$OLD" > "$TMP/c18/evidence/parity/nul.md" && git -C "$TMP/c18" add -A
    expect 'C18 a planted receipt behind a NUL byte (git diff shows "Binary files differ") -> R1' "$TMP/c18" 1 'R1 evidence/parity/nul.md:1'
    fixture c19 && python3 -c 'import sys; open(sys.argv[1], "wb").write(("comparator %s measured just now, CURRENT\n" % sys.argv[2]).encode("utf-16"))' "$TMP/c19/evidence/parity/u16.md" "$OLD" && git -C "$TMP/c19" add -A
    expect 'C19 a planted receipt saved as UTF-16 (git diff: "Binary files differ") -> R1' "$TMP/c19" 1 'R1 evidence/parity/u16.md:1'
    fixture c19b && python3 -c 'import sys; open(sys.argv[1], "wb").write(("dated 2026-08-24, comparator %s\n" % sys.argv[2]).encode("utf-16-be"))' "$TMP/c19b/evidence/parity/u16.md" "$OLD" \
        && printf 'evidence/parity/u16.md\thistorical\ta UTF-16 record\t%s\n' "$(pin_line "$TMP/c19b" evidence/parity/u16.md)" >> "$TMP/c19b/scripts/comparator_pin_citations.txt" && git -C "$TMP/c19b" add -A
    expect 'C19b --pin and the judge decode UTF-16 the same way: ledgered by --pin -> green' "$TMP/c19b" 0 'every one ledgered'
    expect 'C17 a dated line EDITED IN PLACE into a live claim (same count, a date elsewhere) -> R6' "$TMP/c17" 1 'a citing line was EDITED in place'
    pair() { # NAME CLASS DST: a roadmap.yaml with one dated citing line, ledgered as CLASS, copied byte-for-byte to DST
        local d="$TMP/$1"; fixture "$1" || return 2
        mkdir -p "$d/docs/roadmaps" "$d/$(dirname "$3")" || return 2
        printf 'measured 2026-08-24 against llama.cpp %s: 0.59x\n' "$OLD" > "$d/docs/roadmaps/roadmap.yaml"
        printf 'docs/roadmaps/roadmap.yaml\t%s\tdated 2026-08-24\t%s\n' "$2" "$(pin_line "$d" docs/roadmaps/roadmap.yaml)" >> "$d/scripts/comparator_pin_citations.txt"
        cp "$d/docs/roadmaps/roadmap.yaml" "$d/$3" && git -C "$d" add -A && git -C "$d" commit -qm anchor && ANCHOR=$(git -C "$d" rev-parse HEAD)   # R7 reads the pool AT this commit
    }
    pair c20 historical docs/roadmaps/roadmap-base.yaml && export COPY_ANCHOR="$ANCHOR"
    expect 'C20 roadmap-base.yaml, a byte-copy of the historical roadmap.yaml line -> green' "$TMP/c20" 0 'every one ledgered'
    pair c21 historical docs/roadmaps/roadmap-base.yaml && export COPY_ANCHOR="$ANCHOR" && printf 'now CURRENT at %s\n' "$OLD" >> "$TMP/c21/docs/roadmaps/roadmap-base.yaml" && git -C "$TMP/c21" add -A
    expect 'C21 that copy plus ONE novel citing line -> R1' "$TMP/c21" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    pair c22 fixture docs/roadmaps/roadmap-base.yaml && export COPY_ANCHOR="$ANCHOR"
    expect 'C22 a copy of a FIXTURE-class ledger line -> R1 (only historical lines can be copied)' "$TMP/c22" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    pair c23 historical evidence/parity/copy.md && export COPY_ANCHOR="$ANCHOR"
    expect 'C23 the same historical line copied into any OTHER path -> R1 (R7 knows one pair)' "$TMP/c23" 1 'R1 evidence/parity/copy.md:1'
    pair c25 historical docs/roadmaps/roadmap-base.yaml && export COPY_ANCHOR="$ANCHOR" && cat "$TMP/c25/docs/roadmaps/roadmap.yaml" >> "$TMP/c25/docs/roadmaps/roadmap-base.yaml" && git -C "$TMP/c25" add -A
    expect 'C25 the copy DUPLICATES a pinned line (membership holds, the pin differs) -> R1' "$TMP/c25" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    pair c24 historical docs/roadmaps/roadmap-base.yaml && export COPY_ANCHOR="$ANCHOR" && git -C "$TMP/c24" rm -qf docs/roadmaps/roadmap.yaml && sed -i 's|^docs/roadmaps/roadmap.yaml\t|docs/roadmaps/roadmap-base.yaml\t|' "$TMP/c24/scripts/comparator_pin_citations.txt" && git -C "$TMP/c24" add -A
    expect 'C24 the aggregate removed and its ledger row moved onto roadmap-base.yaml -> green' "$TMP/c24" 0 'every one ledgered'
    fixture c16 && printf 'evidence/parity/old-ratio.md\thistorical\tdated in the file\ntests/fx/case.json\tfixture\ta sample value\n' > "$TMP/c16/scripts/comparator_pin_citations.txt"
    anchored() { # NAME [CLASS]: pair, committed (the anchor), then roadmap.yaml re-indented and RE-PINNED while the base stays untouched
        pair "$1" "${2:-historical}" docs/roadmaps/roadmap-base.yaml || return 2
        printf '  measured 2026-08-24 against llama.cpp %s: 0.59x\n' "$OLD" > "$TMP/$1/docs/roadmaps/roadmap.yaml"
        sed -i "s|^\(docs/roadmaps/roadmap.yaml\t.*\t\).*\$|\1$(pin_line "$TMP/$1" docs/roadmaps/roadmap.yaml)|" "$TMP/$1/scripts/comparator_pin_citations.txt" && git -C "$TMP/$1" add -A
    }
    anchored c26 && export COPY_ANCHOR="$ANCHOR"
    expect 'C26 roadmap.yaml re-indented and re-pinned, base untouched -> green (R7 reads the pool at the anchor, #6306)' "$TMP/c26" 0 'every one ledgered'
    anchored c27 && printf 'now CURRENT at %s\n' "$OLD" >> "$TMP/c27/docs/roadmaps/roadmap-base.yaml" && git -C "$TMP/c27" add -A && export COPY_ANCHOR="$ANCHOR"
    expect 'C27 re-pinned live roadmap.yaml plus a NOVEL line in the base -> R1' "$TMP/c27" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    anchored c28 && cp "$TMP/c28/docs/roadmaps/roadmap.yaml" "$TMP/c28/docs/roadmaps/roadmap-base.yaml" && git -C "$TMP/c28" add -A && export COPY_ANCHOR="$ANCHOR"
    expect 'C28 the base re-cut to the RE-INDENTED live line (not what the anchor froze) -> R1' "$TMP/c28" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    anchored c29 fixture && export COPY_ANCHOR="$ANCHOR"
    expect 'C29 the same re-pinned pair with the live row FIXTURE-class -> R1 (only a historical row opens the pool)' "$TMP/c29" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    anchored c30 && printf 'measured against llama.cpp %s: CURRENT\n' "$OLD" > "$TMP/c30/evidence/parity/other.md" && git -C "$TMP/c30" add -A && export COPY_ANCHOR="$ANCHOR"
    expect 'C30 R7 exempts the base but ANOTHER unledgered file cites the pin -> rc 1 with THAT file'"'"'s R1 (the exemption is one line, not the verdict)' "$TMP/c30" 1 'R1 evidence/parity/other.md:1'
    anchored c31 && export COPY_ANCHOR=0123456789abcdef0123456789abcdef01234567
    expect 'C31 the anchor object is ABSENT (shallow clone, cannot be fetched) -> R7 fails closed, the base is R1' "$TMP/c31" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    pair c33 historical docs/roadmaps/roadmap-base.yaml && export COPY_ANCHOR=0123456789abcdef0123456789abcdef01234567
    expect 'C33 anchor ABSENT and the base EQUALS the live row -> R1 (a live-row fallback would go green here)' "$TMP/c33" 1 'R1 docs/roadmaps/roadmap-base.yaml:1'
    anchored c32 && printf 'measured against llama.cpp %s: x\n' "$OLD" > "$TMP/c32/docs/roadmaps/roadmap-base.yaml:x.md" && git -C "$TMP/c32" add -A && export COPY_ANCHOR="$ANCHOR"
    expect 'C32 R7 exempts the base but an unledgered docs/roadmaps/roadmap-base.yaml:x.md cites the pin -> rc 1 with THAT file' "$TMP/c32" 1 'R1 docs/roadmaps/roadmap-base.yaml:x.md:1'
    anchored c34 && printf 'measured against llama.cpp %s: x\n' "$OLD" > "$TMP/c34/docs/roadmaps/roadmap-base.yaml:1" && git -C "$TMP/c34" add -A && export COPY_ANCHOR="$ANCHOR"
    expect 'C34 R7 exempts the base but an unledgered docs/roadmaps/roadmap-base.yaml:1 (a FILE whose name ends :1) cites the pin -> rc 1 with THAT file'"'"'s R1, not the base'"'"'s' "$TMP/c34" 1 'R1 docs/roadmaps/roadmap-base.yaml:1:1'
    # depth-1 clone over file://: the anchor is NOT in the clone, so only the fetch can bring it in (a full clone never exercises it)
    for c in c35 c35m; do
        pair "$c" historical docs/roadmaps/roadmap-base.yaml && git -C "$TMP/$c" commit -q --allow-empty -m tip && git clone -q --depth=1 "file://$TMP/$c" "$TMP/$c-shallow" 2> /dev/null || { printf 'FAIL  C35 cannot build the depth-1 clone\n'; fails=$((fails + 1)); }
        git -C "$TMP/$c-shallow" cat-file -e "$ANCHOR^{commit}" 2> /dev/null && { printf 'FAIL  C35 the depth-1 clone already holds the anchor: the row would not need the fetch\n'; fails=$((fails + 1)); }
    done
    export COPY_ANCHOR; COPY_ANCHOR=$(git -C "$TMP/c35" rev-parse HEAD~1)
    expect 'C35 depth-1 file:// clone lacking the anchor: R7 FETCHES it and exempts the base -> green' "$TMP/c35-shallow" 0 'every one ledgered'
    unset COPY_ANCHOR
    expect 'C16 a ledger line with no pin -> RED, never a pass' "$TMP/c16" 1 'TAB<n>:<sha12>'

    # MUTANTS: each must turn its row RED. The judge is re-sourced from a mutated copy of this file.
    mutant() { # NAME OLD NEW WANT-RC NEEDLE FIXTURE-DIR [MAIN-LEDGER] -- killed iff the row's expectation no longer holds
    # WANT-RC/NEEDLE are the UNMUTATED row's expectation (e.g. drop-copy-rule: C20 expects rc 0). The mutant is killed when the
    # mutated guard NO LONGER gives that rc+needle (disabling R7 makes C20 fail R1); it survives only if it still does.
        local name=$1 old=$2 new=$3 want=$4 needle=$5; shift 5
        python3 - "$SELF" "$TMP/mut-$name.sh" "$old" "$new" <<'PY' || { printf 'FAIL  mutant %s: anchor not found exactly once\n' "$name"; fails=$((fails + 1)); return; }
import sys
src, dst, old, new = sys.argv[1:5]
s = open(src).read()
# judge() precedes the self-test, whose mutant calls quote the same anchors: mutate the FIRST occurrence only
if s.count(old) < 1: sys.exit(1)
open(dst, "w").write(s.replace(old, new, 1))
PY
        local out rc base brc
        base=$(judge "$@" 2>&1); brc=$?   # the UNMUTATED guard must give the expectation, or 'killed' only means the fixture broke
        rows=$((rows + 1))
        if [ "$brc" != "$want" ] || ! grep -qF -- "$needle" <<< "$base"; then printf 'FAIL  mutant %s: the unmutated guard does not give the row (rc=%s)\n' "$name" "$brc"; fails=$((fails + 1)); return; fi
        out=$( . "$TMP/mut-$name.sh" --source-only; judge "$@" 2>&1 ); rc=$?
        if [ "$rc" = "$want" ] && grep -qF -- "$needle" <<< "$out"; then printf 'FAIL  mutant %s SURVIVED (the row still holds)\n' "$name"; fails=$((fails + 1))
        else printf 'ok    mutant %s killed\n' "$name"; fi
    }
    # R4 (FS-0422 / Neon FAIL on ebbd4c5203): the epoch is read from ORIGIN/MAIN's pin, never this branch's toml; a row's
    # epoch is the pins its CITED LINES contain (content), never a free-text tag. Pins: A=OLD (oldest), B=OLD2 (current on
    # main), C=CUR (main build). Main = build C, superseded "A B". Each case: NAME-main-ledger.txt / NAME-main-pin.toml.
    r4fix() {
        local d="$TMP/$1"
        mkdir -p "$d/scripts" "$d/evidence/parity" || return 2
        printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s"\n' "$CUR" "$OLD" "$OLD2" > "$d/scripts/llama_pin.toml"
        printf 'measured 2026-08-24 against llama.cpp %s: 0.59x\n' "$OLD" > "$d/evidence/parity/frozen-a.md"
        printf 'measured 2026-09-01 against llama.cpp %s: 0.61x\n' "$OLD2" > "$d/evidence/parity/current-b.md"
        printf 'evidence/parity/frozen-a.md\thistorical\tdated 2026-08-24\t%s\nevidence/parity/current-b.md\thistorical\tdated 2026-09-01\t%s\n' "$(pin_line "$d" evidence/parity/frozen-a.md)" "$(pin_line "$d" evidence/parity/current-b.md)" > "$d/scripts/comparator_pin_citations.txt"
        cp "$d/scripts/comparator_pin_citations.txt" "$TMP/$1-main-ledger.txt"; cp "$d/scripts/llama_pin.toml" "$TMP/$1-main-pin.toml"
        git -C "$d" init -q && git -C "$d" add -A && git -C "$d" commit -q -m fx || return 2
    }
    r4row() { # NAME REL MEASURE-LINE WHY: append a ledger row whose file is written with MEASURE-LINE
        printf '%s\n' "$3" > "$TMP/$1/$2" && printf '%s\thistorical\t%s\t%s\n' "$2" "$4" "$(pin_line "$TMP/$1" "$2")" >> "$TMP/$1/scripts/comparator_pin_citations.txt"
        git -C "$TMP/$1" add -A
    }
    r4bump() { # NAME: the PR supersedes main's build C (build D, superseded "A B C") and ledgers the new epoch's citation
        printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s %s"\n' "$CUR2" "$OLD" "$OLD2" "$CUR" > "$TMP/$1/scripts/llama_pin.toml"
        r4row "$1" evidence/parity/new-c.md "measured against llama.cpp $CUR: 0.7x" "dated 2026-12-06 (new epoch)"
    }
    r4fix a && expect 'R4-a control: the branch equals origin/main -> green' "$TMP/a" 0 'every one ledgered' "$TMP/a-main-ledger.txt" "$TMP/a-main-pin.toml"
    r4fix b && r4row b evidence/parity/grow-b.md "measured against llama.cpp $OLD2: 0.6x" "dated 2026-12-06"
    expect 'R4-b growth in the CURRENT epoch over the cap -> RED (the cap is shrink-only)' "$TMP/b" 1 "R4 the ledger GREW against origin/main (current epoch ${OLD2:0:7})" "$TMP/b-main-ledger.txt" "$TMP/b-main-pin.toml"
    r4fix c && printf 'evidence/parity/frozen-a.md\thistorical\tdated 2026-08-25\t%s\nevidence/parity/current-b.md\thistorical\tdated 2026-09-01\t%s\n' "$(pin_line "$TMP/c" evidence/parity/frozen-a.md)" "$(pin_line "$TMP/c" evidence/parity/current-b.md)" > "$TMP/c/scripts/comparator_pin_citations.txt"
    expect 'R4-c an entry on main edited in place (why rewritten) -> RED' "$TMP/c" 1 'R4 evidence/parity/frozen-a.md is ledgered on origin/main and changed here' "$TMP/c-main-ledger.txt" "$TMP/c-main-pin.toml"
    r4fix d && printf 'evidence/parity/current-b.md\thistorical\tdated 2026-09-01\t%s\n' "$(pin_line "$TMP/d" evidence/parity/current-b.md)" > "$TMP/d/scripts/comparator_pin_citations.txt"
    expect 'R4-d a frozen row deleted while its file still cites -> RED' "$TMP/d" 1 'R4 evidence/parity/frozen-a.md left the ledger while it still cites' "$TMP/d-main-ledger.txt" "$TMP/d-main-pin.toml"
    r4fix e && printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s"\n' "$CUR" "$OLD2" "$OLD" > "$TMP/e/scripts/llama_pin.toml" && r4row e evidence/parity/grow-a.md "measured against llama.cpp $OLD: 0.5x" "dated 2026-12-06"
    expect 'R4-e reordering superseded_commits + adding an OLDER-epoch row -> RED (order cannot unfreeze)' "$TMP/e" 1 'R4 frozen: evidence/parity/grow-a.md cites an older epoch' "$TMP/e-main-ledger.txt" "$TMP/e-main-pin.toml"
    r4fix f && r4bump f
    expect 'R4-f a real pin bump re-baselines: the new epoch starts at 0 on main -> green' "$TMP/f" 0 'every one ledgered' "$TMP/f-main-ledger.txt" "$TMP/f-main-pin.toml"
    r4fix g && r4bump g && r4row g evidence/parity/grow-b2.md "measured against llama.cpp $OLD2: 0.6x" "dated 2026-12-06"
    expect 'R4-g a pin bump that ALSO grows the old current epoch -> R4 frozen' "$TMP/g" 1 'R4 frozen: evidence/parity/grow-b2.md cites an older epoch' "$TMP/g-main-ledger.txt" "$TMP/g-main-pin.toml"
    r4fix h && r4row h evidence/parity/spoof-a.md "measured against llama.cpp $OLD: 0.5x" "dated 2026-12-06 [$OLD2]"
    expect 'R4-h a free-text tag claiming the current epoch does not unfreeze an OLD-pin row -> R4 frozen' "$TMP/h" 1 'R4 frozen: evidence/parity/spoof-a.md cites an older epoch' "$TMP/h-main-ledger.txt" "$TMP/h-main-pin.toml"
    r4fix i && printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s"\n' "$CUR2" "$OLD" "$OLD2" > "$TMP/i/scripts/llama_pin.toml"
    expect 'R4-i a build bump that supersedes nothing new -> RED' "$TMP/i" 1 'supersedes nothing new' "$TMP/i-main-ledger.txt" "$TMP/i-main-pin.toml"
    r4fix j && printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s"\n' "$CUR" "$OLD" > "$TMP/j/scripts/llama_pin.toml"
    expect 'R4-j a branch that drops a superseded pin -> RED (superseded pins only grow)' "$TMP/j" 1 "drops $OLD2" "$TMP/j-main-ledger.txt" "$TMP/j-main-pin.toml"
    r4fix k
    expect 'R4-k no origin/main pin to read the epoch from -> RED' "$TMP/k" 1 'no origin/main scripts/llama_pin.toml' "$TMP/k-main-ledger.txt" -
    r4fix l && r4bump l && printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s %s %s"\n' "$CUR2" "$OLD" "$OLD2" "$CUR" "deadbeef1" > "$TMP/l/scripts/llama_pin.toml"
    expect 'R4-l a forged bump: a fake pin rides along a real bump -> RED' "$TMP/l" 1 'is not the replaced build' "$TMP/l-main-ledger.txt" "$TMP/l-main-pin.toml"
    r4fix m && rm -f "${TMP:?}/m/evidence/parity/frozen-a.md" && printf 'evidence/parity/current-b.md\thistorical\tdated 2026-09-01\t%s\n' "$(pin_line "$TMP/m" evidence/parity/current-b.md)" > "$TMP/m/scripts/comparator_pin_citations.txt"
    expect 'R4-m a frozen row AND its file deleted together -> RED' "$TMP/m" 1 'deleted frozen history' "$TMP/m-main-ledger.txt" "$TMP/m-main-pin.toml"
    r4fix n && : > "$TMP/n-main-pin.toml"
    expect 'R4-n an empty origin/main pin fails closed, not open -> RED' "$TMP/n" 1 'is unreadable' "$TMP/n-main-ledger.txt" "$TMP/n-main-pin.toml"
    r4fix o && printf 'measured against llama.cpp %s: 0.6x\n' "$OLD2" > "$TMP/o/evidence/parity/grow-eof.md" \
        && printf 'evidence/parity/grow-eof.md\thistorical\tdated 2026-12-06\t%s' "$(pin_line "$TMP/o" evidence/parity/grow-eof.md)" >> "$TMP/o/scripts/comparator_pin_citations.txt" \
        && git -C "$TMP/o" add -A
    expect 'R4-o current-epoch growth appended WITHOUT trailing newline -> RED (no EOF bypass)' "$TMP/o" 1 "R4 the ledger GREW against origin/main (current epoch ${OLD2:0:7})" "$TMP/o-main-ledger.txt" "$TMP/o-main-pin.toml"
    r4fix p && printf 'measured against llama.cpp %s: 0.5x\n' "$OLD" > "$TMP/p/evidence/parity/frozen-eof.md" \
        && printf 'evidence/parity/frozen-eof.md\thistorical\tdated 2026-12-06\t%s' "$(pin_line "$TMP/p" evidence/parity/frozen-eof.md)" >> "$TMP/p/scripts/comparator_pin_citations.txt" \
        && git -C "$TMP/p" add -A
    expect 'R4-p older-epoch frozen row appended WITHOUT trailing newline -> RED (no EOF bypass)' "$TMP/p" 1 'R4 frozen: evidence/parity/frozen-eof.md cites an older epoch' "$TMP/p-main-ledger.txt" "$TMP/p-main-pin.toml"
    r4fix q && printf 'measured just now against llama.cpp %s: CURRENT\n' "$OLD2" >> "$TMP/q/evidence/parity/frozen-a.md" \
        && printf 'evidence/parity/frozen-a.md\thistorical\tdated 2026-12-06\t%s\n' "$(pin_line "$TMP/q" evidence/parity/frozen-a.md)" >> "$TMP/q/scripts/comparator_pin_citations.txt" \
        && git -C "$TMP/q" add -A
    expect 'R4-q duplicate ledger path rewriting a frozen origin/main row -> RED' "$TMP/q" 1 'R4 duplicate ledger entry evidence/parity/frozen-a.md' "$TMP/q-main-ledger.txt" "$TMP/q-main-pin.toml"
    utf16be() { local s=$1 i; for ((i=0; i<${#s}; i++)); do printf '\0%s' "${s:i:1}"; done; printf '\0\n'; }
    r4fix r && printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s %s"\n' "$CUR2" "$OLD" "$OLD2" "$CUR" > "$TMP/r/scripts/llama_pin.toml" \
        && utf16be "dated 2026-12-06, comparator $CUR" > "$TMP/r/evidence/parity/u16-c.md" \
        && printf 'evidence/parity/u16-c.md\thistorical\tdated 2026-12-06 (UTF-16 new epoch)\t%s\n' "$(pin_line "$TMP/r" evidence/parity/u16-c.md)" >> "$TMP/r/scripts/comparator_pin_citations.txt" \
        && git -C "$TMP/r" add -A
    expect 'R4-r real pin bump with a UTF-16-BE record citing replaced build -> green' "$TMP/r" 0 'every one ledgered' "$TMP/r-main-ledger.txt" "$TMP/r-main-pin.toml"
    r4fix s && printf '[comparator]\nbuild_commit = "%s"\nsuperseded_commits = "%s %s %s"\n' "${OLD:0:7}" "$OLD" "$OLD2" "$CUR" > "$TMP/s/scripts/llama_pin.toml"
    expect 'R4-s build bump rolling back to 7-char prefix of a superseded pin -> RED' "$TMP/s" 1 "R4 build_commit ${OLD:0:7} matches superseded pin" "$TMP/s-main-ledger.txt" "$TMP/s-main-pin.toml"
    # R4-t (#8055 review, :170): the LIVE tree run, with no origin/main ledger, must FAIL CLOSED, not print BOOTSTRAP and pass.
    mkdir -p "$TMP/t/scripts" && cp "$ROOT/scripts/check_comparator_pin_citations.sh" "$TMP/t/scripts/check_comparator_pin_citations.sh" && cp "$ROOT/$PIN_REL" "$TMP/t/$PIN_REL" && cp "$ROOT/$LEDGER_REL" "$TMP/t/$LEDGER_REL" \
        && git -C "$TMP/t" init -q 2> /dev/null
    # a CLEAN scratch tree (header-only ledger, so no R1/R2 noise): rc 1 can then come only from the missing origin/main ledger
    grep '^#' "$ROOT/$LEDGER_REL" > "$TMP/t/$LEDGER_REL" && git -C "$TMP/t" add -A && git -C "$TMP/t" -c user.name=t -c user.email=t@t commit -q -m t 2> /dev/null
    tout=$(LEDMISS=1 bash "$TMP/t/scripts/check_comparator_pin_citations.sh" 2>&1); trc=$?
    [ "$trc" != 0 ] && grep -qF -- 'FAIL  R4 no origin/main' <<< "$tout"; row 'R4-t live run with no origin/main ledger -> RED (fails closed, no BOOTSTRAP pass)' $? "rc=$trc: $(tr '\n' '|' <<< "$tout" | cut -c1-200)"
    git -C "$TMP/t" update-ref refs/remotes/origin/main HEAD
    tout=$(LEDMISS=1 bash "$TMP/t/scripts/check_comparator_pin_citations.sh" 2>&1); trc=$?
    [ "$trc" = 0 ] && ! grep -qF -- 'FAIL  R4' <<< "$tout"; row 'R4-u control: the same clean scratch repo WITH origin/main carrying the ledger (inherited LEDMISS=1 ignored) -> green' $? "rc=$trc: $(tr '\n' '|' <<< "$tout" | cut -c1-200)"
    mutant drop-r1 '    if rel not in led:
        print(f"FAIL  R1' '    if False:
        print(f"FAIL  R1' 1 'R1 evidence/parity/new-receipt.json:1' "$TMP/c2"
    mutant drop-r2 '    if rel not in citing:
        print(f"FAIL  R2' '    if False:
        print(f"FAIL  R2' 1 'R2 stale ledger entry' "$TMP/c4"
    mutant drop-r3 '        if not (date_re.search(text) or date_re.search(rel) or date_re.search(why)):' '        if False:' 1 'R3 evidence/parity/old-ratio.md' "$TMP/c5"
    mutant drop-r6 '    if pinned[rel] != pin:' '    if False:' 1 'R6 evidence/parity/old-ratio.md' "$TMP/c14"
    mutant nul-skip '    if text is None: continue' '    if text is None or b"\0" in raw[:4096]: continue' 1 'R1 evidence/parity/nul.md:1' "$TMP/c18"
    mutant utf8-only 'ENCS = ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")' 'ENCS = ("utf-8",)' 1 'R1 evidence/parity/u16.md:1' "$TMP/c19"
    mutant count-only '    if pinned[rel] != pin:' '    if pinned[rel].split(":")[0] != pin.split(":")[0]:' 1 'EDITED in place' "$TMP/c17"
    mutant shape-exempt 'pin_rel):' 'pin_rel) or rel.startswith("docs/roadmaps/entries/PMAT-"):' 1 'R1 docs/roadmaps/entries/PMAT-9.yaml:1' "$TMP/c11"
    mutant prefix-exempt 'pin_rel):' 'pin_rel) or rel.startswith(("docs/roadmaps/", "docs/audits/quorum-")):' 1 'R1 docs/roadmaps/entries/PLANTED.yaml:1' "$TMP/c12"
    CLS='$1==p&&$2=="historical"{h=1}'
    COPY_ANCHOR=$(git -C "$TMP/c20" rev-parse HEAD) mutant drop-copy-rule '&& r7_base_copy "$r" "$ledger"; then' '&& false; then' 0 'every one ledgered' "$TMP/c20"
    COPY_ANCHOR=$(git -C "$TMP/c22" rev-parse HEAD) mutant drop-class-filter "$CLS" '$1==p{h=1}' 1 'R1 docs/roadmaps/roadmap-base.yaml:1' "$TMP/c22"
    COPY_ANCHOR=$(git -C "$TMP/c25" rev-parse HEAD) mutant pin-dropped '[ "$(pinof "$base")" = "$srcpin" ]  #' 'true  #' 1 'R1 docs/roadmaps/roadmap-base.yaml:1' "$TMP/c25"
    export COPY_ANCHOR; COPY_ANCHOR=$(git -C "$TMP/c26" rev-parse HEAD)
    # mutant WANT-RC is the UNMUTATED row's rc (C26 is green, 0): a mutant is KILLED when the mutated guard stops giving it
    mutant live-row-pool 'src=$(git -C "$r" show "$COPY_ANCHOR:$COPY_SRC" 2> /dev/null) || return 1' 'src=$(cat "$r/$COPY_SRC")' 0 'every one ledgered' "$TMP/c26"
    COPY_ANCHOR=$(git -C "$TMP/c29" rev-parse HEAD)
    mutant anchor-any-class "$CLS" '$1==p{h=1}' 1 'R1 docs/roadmaps/roadmap-base.yaml:1' "$TMP/c29"
    COPY_ANCHOR=$(git -C "$TMP/c30" rev-parse HEAD)
    mutant widen-r1-filter 'local r1="^FAIL  R1 ${COPY_DST//./\\.}:[0-9]+ cites "' 'local r1="^FAIL  R1 "' 1 'R1 evidence/parity/other.md:1' "$TMP/c30"
    COPY_ANCHOR=$(git -C "$TMP/c32" rev-parse HEAD) mutant prefix-r1-filter 'local r1="^FAIL  R1 ${COPY_DST//./\\.}:[0-9]+ cites "' 'local r1="FAIL  R1 $COPY_DST:"' 1 'R1 docs/roadmaps/roadmap-base.yaml:x.md:1' "$TMP/c32"
    COPY_ANCHOR=$(git -C "$TMP/c34" rev-parse HEAD) mutant loose-r1-filter 'local r1="^FAIL  R1 ${COPY_DST//./\\.}:[0-9]+ cites "' 'local r1="^FAIL  R1 ${COPY_DST//./\\.}:[0-9:]+ cites "' 1 'R1 docs/roadmaps/roadmap-base.yaml:1:1' "$TMP/c34"
    # drop-fetch is hand-run: mutant()'s precheck would itself fetch the anchor into the clone and hide the kill
    sed 's# || git -C "$r" fetch -q --depth=1 origin "$COPY_ANCHOR" 2> /dev/null##' "$SELF" > "$TMP/mut-drop-fetch.sh"; rows=$((rows + 1))
    if cmp -s "$SELF" "$TMP/mut-drop-fetch.sh"; then printf 'FAIL  mutant drop-fetch: anchor not found\n'; fails=$((fails + 1))
    elif out=$( . "$TMP/mut-drop-fetch.sh" --source-only; COPY_ANCHOR=$(git -C "$TMP/c35m" rev-parse HEAD~1) judge "$TMP/c35m-shallow" 2>&1 ); [ "$?" = 0 ] && grep -qF 'every one ledgered' <<< "$out"; then printf 'FAIL  mutant drop-fetch SURVIVED (the row still holds)\n'; fails=$((fails + 1))
    else printf 'ok    mutant drop-fetch killed\n'; fi
    mutant swallow-fails "if grep -q '^FAIL' <<< \"\$out\"; then rc=1;" "if false; then rc=1;" 1 'R1 evidence/parity/other.md:1' "$TMP/c30"
    COPY_ANCHOR=0123456789abcdef0123456789abcdef01234567 mutant live-fallback 'src=$(git -C "$r" show "$COPY_ANCHOR:$COPY_SRC" 2> /dev/null) || return 1' 'src=$(git -C "$r" show "$COPY_ANCHOR:$COPY_SRC" 2> /dev/null) || src=$(cat "$r/$COPY_SRC")' 1 'R1 docs/roadmaps/roadmap-base.yaml:1' "$TMP/c33"
    # planted crash: the Python dies after the R1 rows but before its end marker. The unmutated judge() must go RED, and with the
    # marker check gone the same crash reads green (the fail-open the marker closes), so the row is a real discriminator
    COPY_ANCHOR=$(git -C "$TMP/c20" rev-parse HEAD)
    sed 's#^print("@@judged").*#raise RuntimeError("planted crash")#' "$SELF" > "$TMP/crash.sh"
    sed 's#if \[ "\$done" = 0 \]; then printf#if false; then printf#' "$TMP/crash.sh" > "$TMP/crash-open.sh"; rows=$((rows + 2))
    out=$( . "$TMP/crash.sh" --source-only; judge "$TMP/c20" 2>&1 ); rc=$?
    if [ "$rc" = 1 ] && grep -qF 'the checker did not finish' <<< "$out"; then printf 'ok    a planted crash before the end marker is RED, never green\n'
    else printf 'FAIL  a planted crash was not caught (rc=%s): %s\n' "$rc" "$(tr '\n' '|' <<< "$out" | cut -c1-200)"; fails=$((fails + 1)); fi
    out=$( . "$TMP/crash-open.sh" --source-only; judge "$TMP/c20" 2>&1 ); rc=$?
    if [ "$rc" = 0 ] && grep -qF 'every one ledgered' <<< "$out"; then printf 'ok    mutant no-marker-check killed (the crash reads green without it)\n'
    else printf 'FAIL  mutant no-marker-check SURVIVED (rc=%s): the crash row proves nothing\n' "$rc"; fails=$((fails + 1)); fi
    unset COPY_ANCHOR
    # mutant() must refuse a row the UNMUTATED guard does not give: a wrong needle has to be reported, not counted as a kill
    meta=$(mutant meta-baseline 'local r1=' 'local r1=' 1 'needle-that-is-never-printed' "$TMP/c33" 2>&1)
    if grep -qF 'the unmutated guard does not give the row' <<< "$meta"; then rows=$((rows + 1)); printf 'ok    mutant() precheck rejects a row the unmutated guard does not give\n'
    else rows=$((rows + 1)); fails=$((fails + 1)); printf 'FAIL  mutant() precheck is gone: a wrong expectation was not reported\n'; fi
    unset COPY_ANCHOR
    mutant full-sha-only 'pats = [re.compile(r"(?<![0-9a-f])" + re.escape(s[:7]) + r"[0-9a-f]*") for s in sup]' 'pats = [re.compile(r"(?<![0-9a-f])" + re.escape(s) + r"(?![0-9a-f])") for s in sup]' 1 'R1 evidence/parity/abbrev.md:1' "$TMP/c3"

    mutant r4-drop-current 'pin_same "$t" "$mlast" && {' 'false && {' 1 'R4 the ledger GREW against origin/main (current epoch' "$TMP/b" "$TMP/b-main-ledger.txt" "$TMP/b-main-pin.toml"
    mutant r4-drop-dropped '[ "$k" = 1 ] || { printf '"'"'FAIL  R4 superseded_commits on this branch drops' '[ "$k" = 0 ] || { printf '"'"'FAIL  R4 superseded_commits on this branch drops' 1 "drops $OLD2" "$TMP/j" "$TMP/j-main-ledger.txt" "$TMP/j-main-pin.toml"
    mutant r4-drop-forged 'elif [ "${#fresh[@]}" -ne 1 ] || ! pin_same' 'elif false || ! pin_same' 1 'is not the replaced build' "$TMP/l" "$TMP/l-main-ledger.txt" "$TMP/l-main-pin.toml"
    mutant r4-drop-deleted 'elif [ ! -f "$r/$rel" ]; then' 'elif false; then' 1 'deleted frozen history' "$TMP/m" "$TMP/m-main-ledger.txt" "$TMP/m-main-pin.toml"
    mutant r4-drop-empty 'if ! pin_ok "$mb" || [ "${#MS[@]}" -eq 0 ]; then' 'if false; then' 1 'is unreadable' "$TMP/n" "$TMP/n-main-ledger.txt" "$TMP/n-main-pin.toml"
    mutant r4-drop-eof-read 'while IFS= read -r brow || [ -n "$brow" ]; do' 'while IFS= read -r brow; do' 1 'R4 the ledger GREW against origin/main (current epoch' "$TMP/o" "$TMP/o-main-ledger.txt" "$TMP/o-main-pin.toml"
    mutant r4-drop-dup 'if (++seen[$1] == 2) print $1' 'if (0) print $1' 1 'R4 duplicate ledger entry evidence/parity/frozen-a.md' "$TMP/q" "$TMP/q-main-ledger.txt" "$TMP/q-main-pin.toml"
    mutant r4-drop-u16 ' || LC_ALL=C grep -aEq -- "(^|[^0-9a-f])${u:0:7}" < <(tr -d '"'"'\0'"'"' < "$r/$1")' '' 0 'every one ledgered' "$TMP/r" "$TMP/r-main-ledger.txt" "$TMP/r-main-pin.toml"
    mutant r4-drop-rollback 'pin_same "$b" "$s" && { printf '"'"'FAIL  R4 build_commit' 'false && { printf '"'"'FAIL  R4 build_commit' 1 "R4 build_commit ${OLD:0:7} matches superseded pin" "$TMP/s" "$TMP/s-main-ledger.txt" "$TMP/s-main-pin.toml"
    [ "$fails" -eq 0 ] || { printf '\nSELF-TEST FAILED (%s of %s)\n' "$fails" "$rows"; exit 1; }
    printf '\nSELF-TEST PASSED (%s rows and mutants)\n' "$rows"
    exit 0
fi
# a mutated copy is sourced by the self-test for its judge() only
[ "${1:-}" = "--source-only" ] && return 0 2> /dev/null

# ---- the tree --------------------------------------------------------------------------------
printf '=== one comparator pin is cited; every other is dated history or a fixture, by file (#3741) ===\n'
LEDMISS=0
MAINL=$(mktemp) || exit 2
if git -C "$ROOT" cat-file -e "origin/main:$LEDGER_REL" 2> /dev/null && git -C "$ROOT" show "origin/main:$LEDGER_REL" > "$MAINL" 2> /dev/null; then
    :
else
    printf 'FAIL  R4 no origin/main %s: the shrink-only floor has no comparand, so R4 fails closed (the ledger is on main; an unreadable one is not a bootstrap)\n' "$LEDGER_REL"
    rm -f -- "$MAINL"; MAINL=-; LEDMISS=1
fi
MAINP=$(mktemp) || exit 2
if git -C "$ROOT" cat-file -e "origin/main:$PIN_REL" 2> /dev/null; then
    git -C "$ROOT" show "origin/main:$PIN_REL" > "$MAINP"
else
    MAINP=-
fi
judge "$ROOT" "$MAINL" "$MAINP"; rc=$?
[ "${LEDMISS:-0}" = 1 ] && rc=1
[ "$MAINL" = - ] || rm -f -- "$MAINL"
[ "$MAINP" = - ] || rm -f -- "$MAINP"
[ "$rc" -eq 0 ] && printf 'PASS\n' || printf 'FAIL  (rc=%s)\n' "$rc"
exit "$rc"
