#!/usr/bin/env bash
# mq_feeder.sh -- PMAT-5843. If the merge queue on main is EMPTY, enqueue the oldest green non-draft PR
# through scripts/arm_pr_automerge.sh and post one line to the cop inbox. Run by a local systemd user timer
# every 5 min (not a workflow). Operator, verbatim (10:29Z): "a job checks MQ every 5 min; if empty, it
# enqueues the oldest green non-draft PR (arm_pr_automerge.sh) and posts to the cop inbox. Reversible, 2 h window."
# Gotcha: on a CLEAN PR `gh pr merge --squash --auto` prints "merge strategy is set by the merge queue" and
# does nothing; arm_pr_automerge.sh uses plain `gh pr merge`. This script then READS mergeQueueEntry back.
# Kill switch: touch "$STATE/disabled" (or `systemctl --user disable --now mq-feeder.timer`).
# Usage: mq_feeder.sh [--dry-run] | --self-test        Exit: 0 ok/noop, 2 ENV
set -uo pipefail
REPO="${MQ_FEEDER_REPO:-paiml/aprender}"
STATE="${MQ_FEEDER_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/mq-feeder}"
INBOX="${MQ_FEEDER_INBOX:-/mnt/nvme-raid0/cop-inbox/inbox.md}"
ARM="${MQ_FEEDER_ARM:-$(dirname "$0")/arm_pr_automerge.sh}"
# guard-tree is a section, not a check run on PR heads (arm_pr_automerge.sh refused every PR as "absent"). A PR no longer runs
# x86-main (Noah 15:09Z, #5955; x86-main itself now runs on a PR too, ci.yml parity): pr-light runs guard-tree and the other PR-only sections, so judge pr-light
export GUARD_CHECK_NAME="${GUARD_CHECK_NAME:-pr-light}"
TRIES="${MQ_FEEDER_TRIES:-3}"
dry=0
Q='query($o:String!,$n:String!){repository(owner:$o,name:$n){mergeQueue(branch:"main"){entries(first:1){totalCount}} pullRequests(states:OPEN,first:100,orderBy:{field:CREATED_AT,direction:ASC}){nodes{number isDraft baseRefName mergeStateStatus autoMergeRequest{enabledAt} mergeQueueEntry{position}}}}}'
# candidates JSON -> "QUEUE_BUSY" | one PR number per line, oldest first (CLEAN, non-draft, base main, not armed, not queued)
pick() {
  jq -r '.data.repository as $r
    | if ($r.mergeQueue.entries.totalCount // 0) > 0 then "QUEUE_BUSY"
      else $r.pullRequests.nodes[] | select(.isDraft==false and .baseRefName=="main" and .mergeStateStatus=="CLEAN" and .autoMergeRequest==null and .mergeQueueEntry==null) | .number end' <<<"$1"
}
# gate_paths FILES -> 0 when any path is gate content (a gate change is HIGH tier: one Opus PASS bound to the head, C48).
# Wide on purpose: every path under scripts/, ci/ and .github/ (the explicit-test fragments run arbitrary scripts) plus root build/lint config.
gate_paths() { grep -qE '(^|/)(Cargo\.toml$|build\.rs$|\.?clippy\.toml$|deny\.toml$|rust-toolchain|\.cargo/|\.?rustfmt\.toml$|\.gitignore$|\.?codecov\.yml$)|^(\.github/|ci/|scripts/|Cargo\.toml$|Cargo\.lock$|Makefile$|rust-toolchain|\.config/nextest|\.cargo/|deny\.toml$|clippy\.toml$|\.clippy\.toml$|\.pmat-gates\.toml$)' <<<"$1"; }
# (There is no dissent word list: every review at HEAD that is not a qualifying PASS vetoes.)
# Review format the feeder accepts (C48 tiers, C61-2). One review at HEAD whose body is "<who> ([sN, ]non-author): PASS|APPROVE(D)" --
#   LOW  (no gate content): one non-author PASS;  HIGH (gate content): one PASS from an approved high-tier lane (gemini-4-(neon|hydrogen)-(xhigh|high) or Opus)
#   OR a valid agy receipt at exactly HEAD from the configured AGY_MODEL (default: gemini-4-neon-high, PMAT-5843).
# The retired "quorum 3/3 PASS" receipt counts for nothing. The verdict is followed ONLY by optional punctuation and an
# optional " @<sha>" up to the end of the body. A body with a quote mark, a negation/deferral/failure word or a
# carried-over marker anywhere is rejected, so quoted evidence and "APPROVE once X lands" never count.
NEG='\b(NOT|NO|NEED|NEEDS|PENDING|REQUIRED|MISSING|AWAITING|WITHOUT|UNTIL|IF|ONCE|AFTER|WHEN|UNLESS|CANNOT|FAIL|FAILS|FAILED|REJECT|REJECTED|BLOCK|BLOCKS|BLOCKING|CARRIED|PREVIOUS|EARLIER|PRIOR)\b|REQUEST[-_ ]?CHANGES|[0-2]/3|"'"'"'`'
# <who>: a CLOSED grammar -- a lane/model name, an optional number or "lane", then "(sN|hexid, non-author)" -- so no word of prose fits before the colon
WHO='(Seat|Opus|Sonnet|Haiku|Argon|Agy|Gemini|Neon|gemini-4-(neon|hydrogen|carbon|helium)-(xhigh|high|medium|low)|claude-(opus|sonnet|haiku)-[0-9]+(-[0-9]+)*)( ([0-9][0-9.]*|lane))? \((s[0-9]+, )?non-author\)'
END='[.;:,!]?([[:space:]]+@[0-9a-f]{7,40})?[.;:,!]?[[:space:]]*$'
# na_lines REVIEWS -> the review lines whose <who> (text before the first colon) carries the WORD non-author and no other "author"
# ("non-authoritative", "the author, ... non-author seat" and a bare "author" do not qualify).
na_lines() {
  awk -F'\t' '{ w = $2; sub(/:.*/, "", w); w = tolower(w)
    if (w !~ /(^|[^a-z])non-author([^a-z]|$)/) next
    gsub(/non-author/, "", w); if (index(w, "author") == 0) print }' <<<"$1"
}
# pass_count REVIEWS [high] -> count of non-author reviews that are exactly "<who>: PASS|APPROVE(D)" (see above); with a second
# argument only those whose <who> BEGINS with an approved HIGH-tier lane (gemini-4-(neon|hydrogen)-(xhigh|high) or Opus).
pass_count() {
  local r; r=$(na_lines "$1" | grep -iE "^(COMMENTED|APPROVED)"$'\t'"$WHO:[ ]+(PASS|APPROVED?)${END}" | grep -viE "$NEG") || true
  if [ -n "${2:-}" ]; then r=$(grep -iE "^[A-Z]+"$'\t'"(gemini-4-(neon|hydrogen)-(xhigh|high)|claude-opus-[0-9]+(-[0-9]+)*|opus)( ([0-9][0-9.]*|lane))? \\(" <<<"$r") || true; fi
  # an "@sha" in the body must be a prefix of HEAD (MQ_HEAD): a PASS that names another commit is not a PASS for this one
  if [ -n "$r" ]; then r=$(awk -v h="${MQ_HEAD:-}" '{ l = tolower($0); if (index(l, "@")) { if (!match(l, /@[0-9a-f]+[^0-9a-f@]*$/)) next; s = substr(l, RSTART + 1); sub(/[^0-9a-f].*$/, "", s); if (index(h, s) != 1) next } print }' <<<"$r"); fi
  [ -n "$r" ] && wc -l <<<"$r" || echo 0
}
# bump_patch PATCH -> 0 when every changed line of a unified-diff PATCH is a `version = "X"` -> `version = "Y"` edit
# (one X, one Y, X != Y, same lines on both sides once X/Y are masked; a dependency line like
# `name = { path = "..", version = "X" }` qualifies, `rust-version`, external crate versions and checksums do not).
# Fails closed on an empty patch (GitHub omits it for large/binary diffs) and on anything else.
# bump_lines_ok PATCH -> 0 when every changed line is (a) a bare `version = "X.Y.Z"` key while the nearest section header visible in
# its hunk (context, since a hunk has only 3 lines) is [package], [workspace.package] or [[package]] (Cargo.lock), or (b) a
# `key = { ... path = "..." ... version = "X.Y.Z" ... }` dependency line. No visible header = fail closed. Trailing `# comments`
# are stripped (outside quotes) before matching, so `# was { path = "x" }` cannot supply a path key. A changed header is a failure.
bump_lines_ok() {
  awk '
    function strip(s,  i, c, q, o) { q = 0; o = ""; for (i = 1; i <= length(s); i++) { c = substr(s, i, 1); if (c == "\"") q = !q; if (c == "#" && !q) break; o = o c } return o }
    /^@@/ { sec = ""; next }
    /^(---|[+][+][+])/ { next }
    { k = substr($0, 1, 1); t = strip(substr($0, 2)); gsub(/^[ \t]+|[ \t]+$/, "", t)
      if (t ~ /^[[]/ && k == " ") { sec = t; next }
      if (k != "-" && k != "+") next
      if (t ~ /^[[]/) bad = 1
      else if (t ~ /^version *= *"[0-9]+[.][0-9]+[.][0-9]+[^"]*"$/) { if (sec !~ /^([[]package[]]|[[]workspace[.]package[]]|[[][[]package[]][]])$/) bad = 1 }
      else if (t ~ /^[A-Za-z0-9_-]+ *= *[{].*[{, ]path *= *"[^"]*"/ && t ~ /[{, ]version *= *"[0-9]+[.][0-9]+[.][0-9]+[^"]*"/) { }
      else bad = 1 }
    END { exit bad }' <<<"$1"
}
# mask_ver V < LINES -> each line minus its leading +/- with every literal "V" replaced by "V" (the word V), no regex
mask_ver() { awk -v v="\"$1\"" '{ $0 = substr($0, 2); o = ""; while ((i = index($0, v)) > 0) { o = o substr($0, 1, i - 1) "\"V\""; $0 = substr($0, i + length(v)) } print o $0 }'; }
bump_patch() {
  [ -n "$1" ] || return 1
  local old new xs ys x y mo mn
  old=$(grep -E '^-' <<<"$1" | grep -vE '^---' ); new=$(grep -E '^\+' <<<"$1" | grep -vE '^\+\+\+')
  [ -n "$old" ] && [ -n "$new" ] || return 1
  [ "$(wc -l <<<"$old")" -eq "$(wc -l <<<"$new")" ] || return 1
  # every changed line must be a workspace `version` edit, judged line by line with the section it sits in (bump_lines_ok)
  bump_lines_ok "$1" || return 1
  # a registry package (Cargo.lock `source =`/`checksum =` context) or a [*dependencies*] table is not a workspace version
  grep -qE '^ (source|checksum) *=' <<<"$1" && return 1
  xs=$(grep -oE '(^[-+]|[^-_[:alnum:]])version *= *"[0-9]+\.[0-9]+\.[0-9]+[^"]*"' <<<"$old" | grep -oE '"[^"]*"' | sort -u)
  ys=$(grep -oE '(^[-+]|[^-_[:alnum:]])version *= *"[0-9]+\.[0-9]+\.[0-9]+[^"]*"' <<<"$new" | grep -oE '"[^"]*"' | sort -u)
  [ "$(wc -l <<<"$xs")" -eq 1 ] && [ "$(wc -l <<<"$ys")" -eq 1 ] && [ "$xs" != "$ys" ] || return 1
  x=${xs//\"/}; y=${ys//\"/}
  # every line must carry its own side's version and nothing else may differ. Literal compare (awk index), never a sed pattern:
  # a version holding / [ . * would otherwise break or loosen the pattern. Any failure fails closed.
  mo=$(mask_ver "$x" <<<"$old") && mn=$(mask_ver "$y" <<<"$new") || return 1
  [ -n "$mo" ] && [ "$(sort <<<"$mo")" = "$(sort <<<"$mn")" ] || return 1
  grep -qF "\"$x\"" <<<"$new" && return 1
  return 0
}
# gate_changed FILES_JSONL -> 0 when the PR changes gate content. A gate-path file is tolerated ONLY when it is a modified
# (not renamed/added/deleted) Cargo.toml / Cargo.lock whose whole patch is a version bump (bump_patch). Ruling N35 item 2.
gate_changed() {
  local line fn st pv pt
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    fn=$(jq -r '.filename' <<<"$line") || return 0
    pv=$(jq -r '.previous_filename // empty' <<<"$line") || return 0
    st=$(jq -r '.status' <<<"$line") || return 0
    if [ -n "$pv" ] && gate_paths "$pv"; then return 0; fi
    gate_paths "$fn" || continue
    [ "$st" = modified ] && [ -z "$pv" ] || return 0
    grep -qE '^(.*/)?Cargo\.(toml|lock)$' <<<"$fn" || return 0
    pt=$(jq -r '.patch // empty' <<<"$line") || return 0
    bump_patch "$pt" || return 0
  done <<<"$1"
  return 1
}
# agy_receipts PR HEAD -> "<pass> <fail>": agy review receipts for PR at EXACTLY HEAD whose reviewer_model is the ruled review model
# (AGY-HYDROGEN 2026-11-20: gemini-4-hydrogen-high), counted as a non-author PASS in either tier in place of the Opus lane (PMAT-5843).
# Files: $MQ_AGY_DIR/quorum-aprender-<pr>-agy-*-lane<N>-<sha7>*.md. A receipt counts only if it is valid: LF-only, no control byte,
# valid UTF-8, one each of lane (digits >= 1) / reviewer_model / head|sha / verdict, no non-ASCII on or before the colon of a line
# that is or could be read as a field line, reviewer_model == the ruled model and != MQ_AUTHOR_MODEL, head a >=7-char prefix of HEAD.
# A valid receipt at HEAD saying FAIL is a veto (any text_only value: TEXT1 is not honoured here). Anything invalid is ignored.
AGY_MODEL="${MQ_AGY_MODEL:-gemini-4-neon-high}"
agy_receipts() {
  local pr=$1 head=$2 dir=${MQ_AGY_DIR:-/mnt/nvme-raid0/cop-inbox/handoff/agy} f p=0 x=0 v
  [ "${#head}" -ge 7 ] || { echo "0 0"; return; }
  for f in "$dir"/quorum-aprender-"$pr"-agy-*-lane[0-9]*-"${head:0:7}"*.md; do
    [ -f "$f" ] || continue
    v=$(agy_receipt_verdict "$f" "$head") || continue
    case "$v" in PASS) p=$((p+1));; FAIL) x=$((x+1));; esac
  done
  echo "$p $x"
}
# agy_receipt_verdict FILE HEAD -> prints PASS|FAIL for a valid receipt at HEAD from the ruled model; rc 1 when invalid.
agy_receipt_verdict() {
  local f=$1 head=$2
  [ -r "$f" ] || return 1
  # CR, NUL, ESC, DEL, any C0 but tab and LF. Byte-exact via tr+cmp: grep and bash variables both drop or skip NULs.
  LC_ALL=C tr -d '\000-\010\013-\037\177' < "$f" | cmp -s - "$f" || return 1
  iconv -f UTF-8 -t UTF-8 "$f" >/dev/null 2>&1 || return 1
  # invisible/format characters anywhere (review-depth lane-verdict rules): C1, soft hyphen, zero-width, bidi, U+2028/2029,
  # word-joiner/invisibles, BOM, variation selectors, tags, combining grapheme joiner, Mongolian vowel separator
  LC_ALL=C grep -qP '\xc2[\x80-\x9f\xad]|\xcd\x8f|\xe1\xa0\x8e|\xe2\x80[\x8b-\x8f\xa8-\xae]|\xe2\x81[\xa0-\xa4\xa6-\xaf]|\xef\xbb\xbf|\xef\xb8[\x80-\x8f]|\xf3\xa0[\x80-\x87]' "$f" && return 1
  LC_ALL=C awk -v head="$head" -v model="$AGY_MODEL" -v author="${MQ_AUTHOR_MODEL-gemini-4-neon-medium}" '
    function trim(s) { gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
    { line = $0; hi = (line ~ /[\200-\377]/); pre = line; sub(/:.*/, "", pre)
      if (hi) {   # a non-ASCII byte on a line that is or could be a field line: reject
        a = line; gsub(/[\200-\377]/, "", a); a = tolower(a)
        if (a ~ /^[ \t]*(lane|reviewer_model|sha|head|verdict|text_only)[ \t]*:/ || (index(line, ":") && pre ~ /[\200-\377]/ && length(pre) <= 24)) bad = 1 }
      l = tolower(line)
      if (l !~ /^[ \t]*(lane|reviewer_model|sha|head|verdict|text_only)[ \t]*:/) next
      k = l; sub(/[ \t]*:.*/, "", k); k = trim(k); val = line; sub(/^[^:]*:/, "", val); val = trim(val)
      if (k == "sha") k = "head"
      n[k]++; v[k] = val }
    END { if (bad || n["lane"] != 1 || n["reviewer_model"] != 1 || n["head"] != 1 || n["verdict"] != 1 || n["text_only"] > 1) exit 1
      if (v["lane"] !~ /^[0-9]+$/ || v["lane"] + 0 < 1) exit 1
      author = trim(author); model = trim(model)
      if (author == "" || model == "" || tolower(v["reviewer_model"]) != tolower(model) || tolower(v["reviewer_model"]) == tolower(author)) exit 1
      h = tolower(v["head"]); if (length(h) < 7 || h !~ /^[0-9a-f]+$/ || index(tolower(head), h) != 1) exit 1
      if (v["verdict"] == "PASS") print "PASS"; else if (v["verdict"] == "FAIL") print "FAIL"; else exit 1 }' "$f"
}
# needs_seats PR HEAD -> prints the skip reason and returns 0 (skip) unless HEAD holds the PASS its tier needs and no review
# at HEAD carries a FAIL/request-changes (C48: LOW = one non-author PASS, HIGH = gate content = one Opus PASS). FAILS CLOSED:
# unreadable file list or review list, or an empty HEAD, means skip.
needs_seats() {
  local f fj rv rc q tier ap ax
  [ -n "$2" ] || { echo "skip (head unreadable)"; return 0; }
  fj=$(gh api "repos/$REPO/pulls/$1/files" --paginate --jq '.[]|{filename,status,previous_filename,patch}|tojson' 2>/dev/null) || { echo "skip (files unreadable)"; return 0; }
  f=$(jq -r '.filename, (.previous_filename // empty)' <<<"$fj" 2>/dev/null) || { echo "skip (files unparsable)"; return 0; }
  [ -n "$f" ] || { echo "skip (file list empty)"; return 0; }
  MQ_HEAD=$2; tier=LOW; gate_changed "$fj" && tier=HIGH
  # reviews bound to HEAD (commit_id); one body per line, newlines folded
  rv=$(gh api "repos/$REPO/pulls/$1/reviews" --paginate --jq ".[]|select(.commit_id==\"$2\" and (.state==\"COMMENTED\" or .state==\"APPROVED\" or .state==\"CHANGES_REQUESTED\"))|[.state,((.body // \"\")|gsub(\"[\\n\\r]+\";\" \"))]|@tsv" 2>/dev/null) || { echo "needs seats (reviews unreadable)"; return 0; }
  # fail closed (C48): EVERY review at HEAD that is not a qualifying PASS vetoes, whatever its wording (no word list to dodge)
  rc=$(( $(grep -c . <<<"$rv") - $(pass_count "$rv") ))
  if [ "$tier" = HIGH ]; then q=$(pass_count "$rv" opus); else q=$(pass_count "$rv"); fi
  # AGY-HYDROGEN (PMAT-5843): a valid hydrogen receipt at exactly HEAD is a non-author PASS in place of the Opus lane; its FAIL vetoes
  read -r ap ax <<<"$(agy_receipts "$1" "$2")"
  q=$(( ${q:-0} + ${ap:-0} )); rc=$(( ${rc:-0} + ${ax:-0} ))
  { [ "${rc:-0}" -eq 0 ] && [ "${q:-0}" -ge 1 ]; } && return 1
  echo "skip ($tier tier at ${2:0:10}: $q/1 $([ "$tier" = HIGH ] && echo Opus/Hydrogen || echo non-author) PASS, $rc other/dissenting review(s))"
}
inbox() { mkdir -p "$STATE"; printf '%s %s\n' "$(date +%s)" "$1" >> "$STATE/acts.log"; printf '%s | %s | %s | %s\n' "$(date -u +%H:%MZ)" mq-feeder PMAT-5843 "$1" >> "$INBOX"; }
# ci_jobs MODE WORKFLOW -> job ids and display names under `jobs:` (MODE all), or only those a pull_request event can never run
# (MODE mq): the workflow has no pull_request trigger, or every `||` branch of the job's `if:` needs `!= 'pull_request'`,
# `== 'merge_group'` or `== 'push'` without `== 'pull_request'`, or the job `needs:` such a job (a skipped need skips it). An
# `if:` branch that names no event is PR-runnable (conservative). A job that is not under `jobs:` (e.g. `on:` keys) is never a job.
# PMAT-5843: the feeder required x86-main, a merge-queue-only job, and refused every CLEAN PR.
ci_jobs() {
  awk -v mode="$1" '
    function mqbranch(d) { return d ~ /(!= .pull_request.|== .merge_group.|== .push.)/ && d !~ /== .pull_request./ }
    function condmq(c,   n, i, parts) { if (c == "") return 0; n = split(c, parts, "[|][|]"); for (i = 1; i <= n; i++) if (!mqbranch(parts[i])) return 0; return 1 }
    /^on:/ { sec = "on"; if ($0 ~ /pull_request/) haspr = 1; next }
    /^jobs:/ { sec = "jobs"; next }
    /^[A-Za-z_]/ { sec = "other"; next }
    sec == "on" && /^  pull_request(_target)?:/ { haspr = 1 }
    sec != "jobs" { next }
    /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { id = $1; sub(/:$/, "", id); order[++nj] = id; key = ""; next }
    id == "" { next }
    /^    name:/ { v = $0; sub(/^    name:[[:space:]]*/, "", v); gsub(/["\047]/, "", v); nm[id] = v; key = ""; next }
    /^    if:/ { cond[id] = $0; key = "if"; next }
    /^    needs:/ { v = $0; sub(/^    needs:[[:space:]]*/, "", v); needs[id] = v; key = "needs"; next }
    /^    [A-Za-z0-9_-]+:/ { key = ""; next }
    key == "if" && /^      / { cond[id] = cond[id] " " $0 }
    key == "needs" && /^      / { needs[id] = needs[id] " " $0 }
    END {
      for (i = 1; i <= nj; i++) { j = order[i]; mq[j] = (!haspr) || condmq(cond[j]) }
      for (pass = 0; pass < nj; pass++) for (i = 1; i <= nj; i++) { j = order[i]; if (mq[j]) continue
        if (cond[j] ~ /always\(\)|cancelled\(\)|failure\(\)/) continue
        n = split(needs[j], dep, /[][, ]+/); for (k = 1; k <= n; k++) if (dep[k] != "" && (dep[k] in mq) && mq[dep[k]]) { mq[j] = 1; break } }
      for (i = 1; i <= nj; i++) { j = order[i]; if (mode == "all" || mq[j]) { print j; if (nm[j] != "") print nm[j] } }
    }
  ' "$2"
}
mq_only_jobs() { ci_jobs mq "$1"; }
# required_is_mq_only NAME WORKFLOW -> 0 (and the name) when the feeder's required check is a merge-queue-only job
required_is_mq_only() { local jobs; jobs="$(ci_jobs mq "$2")"; grep -qxF -e "$1" <<< "$jobs" && echo "$1"; }
# check_required WORKFLOW -> 0 when GUARD_CHECK_NAME is a job of WORKFLOW that a PR head runs; 1 (with the reason) otherwise.
check_required() {
  local wf="$1"
  [ -f "$wf" ] || { echo "check-required: workflow $wf not found"; return 2; }
  local all_jobs; all_jobs="$(ci_jobs all "$wf")"
  grep -qxF -e "$GUARD_CHECK_NAME" <<< "$all_jobs" || { echo "check-required: FAIL the required check ${GUARD_CHECK_NAME} is not a job under jobs: in $wf"; return 1; }
  required_is_mq_only "$GUARD_CHECK_NAME" "$wf" > /dev/null && { echo "check-required: FAIL the required check ${GUARD_CHECK_NAME} runs only in merge_group/push (a PR head never has it)"; return 1; }
  echo "check-required: ok ${GUARD_CHECK_NAME} runs on a PR head"; return 0
}
# fetch_main_ci -> path of main's ci.yml (MQ_FEEDER_CI_FILE overrides, for tests). The deployed copy sits in ~/.local/libexec, so the
# workflow to judge is main's, read from GitHub, never a file beside the script and never a pinned tree's own copy.
# One cached copy in $STATE with If-None-Match (FLEET RULE GH-1): a 304 costs no REST call and nothing is left in /tmp.
fetch_main_ci() {
  if [ -n "${MQ_FEEDER_CI_FILE:-}" ]; then printf '%s' "$MQ_FEEDER_CI_FILE"; return 0; fi
  mkdir -p "$STATE" || return 1
  local c="$STATE/ci.yml" e="$STATE/ci.etag" h="$STATE/ci.resp" tag="" st newtag
  [ -s "$c" ] && [ -s "$e" ] && tag="$(cat "$e")"
  gh api -i -H 'Accept: application/vnd.github.raw' ${tag:+-H "If-None-Match: $tag"} "repos/$REPO/contents/.github/workflows/ci.yml?ref=main" > "$h" 2>/dev/null
  st="$(head -n 1 "$h" | awk '{print $2}')"
  case "$st" in
    304) [ -s "$c" ] && { printf '%s' "$c"; return 0; } ;;
    200) newtag="$(awk '/^[Ee][Tt]ag:/ { sub(/^[^:]*:[ ]*/, ""); sub(/\r$/, ""); print; exit }' "$h")"
         awk 'b { print; next } /^\r?$/ { b = 1 }' "$h" > "$c.new"
         if [ -s "$c.new" ] && [ -n "$newtag" ]; then mv "$c.new" "$c" && printf '%s' "$newtag" > "$e" && { printf '%s' "$c"; return 0; }; fi ;;
  esac
  rm -f "${c:?}.new"; return 1
}
# inbox_once KEY MSG -> inbox line at most once an hour per KEY (a stuck guard ticks every 5 min; the cop reads the inbox hourly)
inbox_once() {
  mkdir -p "$STATE"
  if [ -n "$(find "$STATE/once.$1" -mmin -60 2>/dev/null)" ]; then return 0; fi
  : > "$STATE/once.$1"; inbox "$2"
}
# Sourced as a library (scripts/mq_train.sh): functions only, never a mode, the self-test or a tick.
[ -n "${MQ_FEEDER_LIB:-}" ] && return 0
if [ "${1:-}" = --check-required ]; then
  wf="${2:-}"; [ -n "$wf" ] || wf="$(fetch_main_ci)" || { echo "check-required: FAIL could not read main's ci.yml (not measured)"; exit 2; }
  check_required "$wf"; exit $?
fi
if [ "${1:-}" = --self-test ]; then
  fail=0
  mk() { printf '{"data":{"repository":{"mergeQueue":{"entries":{"totalCount":%s}},"pullRequests":{"nodes":[%s]}}}}' "$1" "$2"; }
  pr() { printf '{"number":%s,"isDraft":%s,"baseRefName":"%s","mergeStateStatus":"%s","autoMergeRequest":%s,"mergeQueueEntry":null}' "$1" "$2" "$3" "$4" "$5"; }
  eq() { [ "$2" = "$3" ] || { echo "FAIL $1: got '$2' want '$3'"; fail=1; }; }
  eq 'busy queue -> nothing enqueued' "$(pick "$(mk 2 "$(pr 1 false main CLEAN null)")")" QUEUE_BUSY
  eq 'oldest clean first' "$(pick "$(mk 0 "$(pr 7 false main CLEAN null),$(pr 9 false main CLEAN null)")" | head -1)" 7
  eq 'draft skipped' "$(pick "$(mk 0 "$(pr 7 true main CLEAN null),$(pr 9 false main CLEAN null)")" | head -1)" 9
  eq 'BEHIND/BLOCKED/DIRTY skipped' "$(pick "$(mk 0 "$(pr 1 false main BEHIND null),$(pr 2 false main BLOCKED null),$(pr 3 false main DIRTY null)")")" ''
  eq 'non-main base skipped' "$(pick "$(mk 0 "$(pr 4 false feat CLEAN null)")")" ''
  eq 'already armed skipped' "$(pick "$(mk 0 "$(pr 5 false main CLEAN '{"enabledAt":"x"}')")")" ''
  eq 'no PRs' "$(pick "$(mk 0 '')")" ''
  gate_paths $'docs/x.md\nscripts/check_foo.sh' || { echo "FAIL gate_paths check_"; fail=1; }
  gate_paths $'docs/x.md\ncrates/a/src/lib.rs' && { echo "FAIL gate_paths non-gate"; fail=1; }
  for p in ci/explicit-test-commands.d/1.cmd scripts/guard_tree.sh scripts/ci_mg_reuse.sh scripts/lib/x.sh scripts/ci/x.sh scripts/mq_feeder.sh scripts/systemd/mq-feeder.service Cargo.toml Makefile ci/vendor/sovereign-ci.yml; do gate_paths "$p" || { echo "FAIL gate_paths $p"; fail=1; }; done
  # gate_paths: scripts the explicit-test fragments run are gate content (triage 38b290a66f)
  for p in scripts/contracts_gate.sh scripts/mutate_foo_guard.sh scripts/lib_baseline_ratchet.sh scripts/pv_bin.sh scripts/pmat_bin.sh scripts/tests/x.sh; do gate_paths "$p" || { echo "FAIL gate_paths $p"; fail=1; }; done
  # needs_seats with a stubbed gh: REVIEWS is "STATE<TAB>body" lines, FILES the PR file list
  # FILES lines are "name" or "name<TAB>previous_name"; the stub feeds them through the REAL --jq filter, so the filter is under test
  # FILES lines: name[<TAB>previous_name[<TAB>patch_file]]; the stub emits the JSON lines the real --jq filter would
  # FILES lines: name[<TAB>previous_name|-[<TAB>patch_file|-[<TAB>status]]]; the stub emits the GitHub files array and pipes it through
  # the --jq filter needs_seats really passes, so a change to the real filter changes what the self-test sees
  gh() { local ep=$2 jf=; while [ $# -gt 0 ]; do [ "$1" = --jq ] && jf=$2; shift; done
    case "$ep" in */files) [ "${CASE:-}" = filefail ] && return 1
      printf '%s\n' "${FILES:-docs/x.md}" | while IFS=$'\t' read -r n pv pf st; do
        jq -nc --arg n "$n" --arg pv "$([ "$pv" = - ] || printf %s "$pv")" --arg p "$( [ -n "$pf" ] && [ "$pf" != - ] && printf %s "$(<"$pf")" )" --arg st "$st" '{sha:"s",filename:$n,status:(if $st!="" then $st elif $pv!="" then "renamed" else "modified" end),additions:1,previous_filename:(if $pv!="" then $pv else null end),patch:(if $p!="" then $p else null end)}'; done | jq -sc '.' | jq -r "$jf";;
    */reviews) printf '%b' "${REVIEWS:-}" | while IFS=$'\t' read -r st bd cm; do [ -n "$st" ] || continue
        jq -nc --arg s "$st" --arg b "$bd" --arg c "${cm:-$TH}" '{state:$s,body:$b,commit_id:$c}'; done | jq -sc '.' | jq -r "$jf";; esac; }
  TH=abcdef1234567890abcdef1234567890abcdef12
  ns() { REPO=r needs_seats 1 "$TH" >/dev/null; echo $?; }   # 0 = skip (not armable), 1 = armable
  Q3='COMMENTED\tSeat 1 (s1, non-author): PASS\n'   # LOW tier: one non-author PASS (C48)
  QO='COMMENTED\tOpus lane (s2, non-author): PASS @abcdef1234\n'   # HIGH tier: one Opus PASS (C48)
  QOLD='COMMENTED\tquorum 3/3 AGREED PASS\n'   # the retired 3/3 format counts for nothing
  eq 'receipt on a non-gate PR -> armable' "$(REVIEWS="$Q3" ns)" 1
  eq 'no receipt (non-gate PR) -> skip' "$(REVIEWS='' ns)" 0
  eq 'two seats but no receipt -> skip' "$(REVIEWS='COMMENTED\tseat w1 APPROVE\nCOMMENTED\tseat w2 APPROVE\n' ns)" 0
  eq 'gate content + non-author PASS only -> skip (HIGH needs an Opus PASS)' "$(FILES=scripts/x.sh REVIEWS="$Q3" ns)" 0
  eq 'gate content among docs + non-author PASS only -> skip' "$(FILES=$'docs/x.md\n.github/workflows/ci.yml' REVIEWS="$Q3" ns)" 0
  eq 'gate content + Opus PASS -> armable (HIGH tier, C61-2)' "$(FILES=scripts/x.sh REVIEWS="$QO" ns)" 1
  eq 'gate content among docs + Opus PASS -> armable' "$(FILES=$'docs/x.md\n.github/workflows/ci.yml' REVIEWS="$QO" ns)" 1
  eq 'gate content + Opus PASS + non-author FAIL at head -> skip (#6693 fixture)' "$(FILES=scripts/x.sh REVIEWS="${QO}COMMENTED\tSeat 2 (s3, non-author): FAIL @abcdef1234\n" ns)" 0
  eq 'non-gate + Opus PASS -> armable (an Opus PASS is a non-author PASS)' "$(REVIEWS="$QO" ns)" 1
  eq 'non-gate + non-author PASS + non-author FAIL -> skip' "$(REVIEWS="${Q3}COMMENTED\tSeat 2 (s3, non-author): FAIL\n" ns)" 0
  # AGY-HYDROGEN (PMAT-5843): receipt-file case table. hns runs ns with MQ_AGY_DIR pointing at a scratch dir of receipts.
  ad=$(mktemp -d) || exit 2
  mkr() { # mkr NAME HEAD MODEL VERDICT [extra-line]
    printf 'header\n--- AGY.out verbatim ---\nfindings\n\nVERDICT: %s\ntext_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n' "$4" "$2" "$3" > "$ad/$1"
    [ -z "${5:-}" ] || printf '%s\n' "$5" >> "$ad/$1"; }
  hns() { MQ_AGY_DIR=$ad ns; }
  H=gemini-4-neon-high; hr=quorum-aprender-1-agy-neon-lane1-abcdef1.md
  mkr $hr "$TH" $H PASS
  eq 'agy: Neon PASS at head, gate PR -> armable' "$(FILES=scripts/x.sh REVIEWS='' hns)" 1
  eq 'agy: Neon PASS at head, non-gate PR -> armable' "$(REVIEWS='' hns)" 1
  eq 'agy: Neon PASS + non-author review FAIL -> skip' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tSeat 2 (s3, non-author): FAIL\n' hns)" 0
  eq 'agy: no receipt, gate PR -> skip' "$(FILES=scripts/x.sh REVIEWS='' MQ_AGY_DIR="$ad/none" ns)" 0
  eq 'agy: no receipt, non-author PASS on gate PR still skips (unchanged)' "$(FILES=scripts/x.sh REVIEWS="$Q3" MQ_AGY_DIR="$ad/none" ns)" 0
  eq 'agy: no receipt, Opus PASS on gate PR still arms (unchanged)' "$(FILES=scripts/x.sh REVIEWS="$QO" MQ_AGY_DIR="$ad/none" ns)" 1
  mkr $hr 1111111222222233333334444444555555566666 $H PASS
  eq 'agy: Neon PASS at an old head sha -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rm -f "${ad:?}/${hr:?}"; mkr quorum-aprender-1-agy-neon-lane1-1111111.md "$TH" $H PASS
  eq 'agy: Neon PASS filed under another sha7 -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rm -f "${ad:?}"/quorum-aprender-1-agy-neon-lane1-1111111.md
  mkr $hr "$TH" $H FAIL
  eq 'agy: Neon FAIL at head -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  eq 'agy: Neon FAIL at head vetoes an Opus PASS' "$(FILES=scripts/x.sh REVIEWS="$QO" hns)" 0
  mkr $hr "$TH" $H FAIL 'text_only: yes'
  eq 'agy: Neon FAIL with a repeated text_only -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS 'text_only: yes'
  eq 'agy: Neon PASS with a repeated text_only -> invalid, skip (kills a dropped duplicate-text_only check)' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  printf 'VERDICT: FAIL\ntext_only: yes\nhead: %s\nlane: 1\nreviewer_model: %s\n' "$TH" $H > "$ad/$hr"
  eq 'agy: single text_only: yes FAIL still vetoes an Opus PASS (TEXT1 not honoured; kills honouring it)' "$(FILES=scripts/x.sh REVIEWS="$QO" hns)" 0
  eq 'agy: single text_only: yes FAIL still vetoes a non-gate Opus PASS' "$(REVIEWS="$QO" hns)" 0
  # control and invisible bytes, written with printf (a bash variable cannot carry a NUL)
  rcv() { printf "$1" "$TH" $H > "$ad/$hr"; }   # rcv FORMAT (two %s: head, model)
  rcv 'VERDICT: PASS\n\000VERDICT: FAIL\ntext_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n'; eq 'agy: NUL-prefixed second verdict after PASS -> skip (PMAT-5843 L1)' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rcv 'VERDICT: FAIL\000\ntext_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n'; eq 'agy: trailing NUL on FAIL -> invalid, no veto of an Opus PASS' "$(FILES=scripts/x.sh REVIEWS="$QO" hns)" 1
  rcv 'VERDICT: PASS\n\033[0m\ntext_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n'; eq 'agy: ESC byte -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rcv 'VERDICT: PASS\n\177\ntext_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n'; eq 'agy: DEL byte -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rcv 'VERDICT: PASS\n\014\ntext_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n'; eq 'agy: form feed -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rcv 'VERDICT: PASS\ntab\there\ntext_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n'; eq 'agy: a tab in prose stays armable' "$(FILES=scripts/x.sh REVIEWS='' hns)" 1
  for inv in '\342\200\213' '\342\200\216' '\342\200\256' '\342\200\250' '\342\200\251' '\342\201\240' '\357\273\277' '\357\270\217' '\363\240\200\201' '\302\205' '\302\255' '\315\217'; do
    rcv "VERDICT: PASS\\nprose ${inv} prose\\ntext_only: no\\nhead: %s\\nlane: 1\\nreviewer_model: %s\\n"
    eq "agy: invisible/format char $inv in prose -> skip" "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  done
  rcv 'VERDICT: PASS\ntext_only: no\nhead: %s\nlane: 1abc\nreviewer_model: %s\n'; eq 'agy: lane 1abc -> skip (kills dropped digits-only check)' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  printf 'VERDICT: PASS\ntext_only: no\nhead: 2345678\nlane: 1\nreviewer_model: %s\n' $H > "$ad/$hr"; eq 'agy: head a non-prefix substring of HEAD -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rcv 'VERDICT: PASS\ntext_only: n\303\266\nhead: %s\nlane: 1\nreviewer_model: %s\n'; eq 'agy: non-ASCII after the colon of a field line -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS
  eq 'agy: reviewer_model == author model -> skip' "$(FILES=scripts/x.sh REVIEWS='' MQ_AUTHOR_MODEL=$H hns)" 0
  eq 'agy: reviewer_model == author model (case-insensitive) -> skip' "$(FILES=scripts/x.sh REVIEWS='' MQ_AUTHOR_MODEL=Gemini-4-Neon-High hns)" 0
  eq 'agy: empty MQ_AUTHOR_MODEL fails closed -> skip' "$(FILES=scripts/x.sh REVIEWS='' MQ_AUTHOR_MODEL='' hns)" 0
  eq 'agy: whitespace-only MQ_AUTHOR_MODEL fails closed -> skip' "$(FILES=scripts/x.sh REVIEWS='' MQ_AUTHOR_MODEL='   ' hns)" 0
  eq 'agy: whitespace-padded self-review rejected -> skip' "$(FILES=scripts/x.sh REVIEWS='' MQ_AUTHOR_MODEL=' gemini-4-neon-high ' hns)" 0
  mkr $hr "$TH" gemini-4-helium-low PASS
  eq 'agy: non-ruled model PASS on gate PR -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" gemini-4-neon-high PASS
  eq 'agy: neon PASS (ruled model) on gate PR -> armable' "$(FILES=scripts/x.sh REVIEWS='' hns)" 1
  mkr $hr "$TH" claude-opus-5-5 PASS
  eq 'agy: other model id in a receipt -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  eq 'agy: Opus review PASS still arms with an unrelated receipt' "$(FILES=scripts/x.sh REVIEWS="$QO" hns)" 1
  mkr $hr "$TH" $H PASS 'verdict: PASS'; eq 'agy: duplicate verdict field -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS 'lane: 2'; eq 'agy: duplicate lane field -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS "reviewer_model: $H"; eq 'agy: duplicate reviewer_model (same value) -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS "sha: $TH"; eq 'agy: head and sha both present -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS $'\r'; eq 'agy: CR byte -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS $'ver\xc3\xa9dict: FAIL'; eq 'agy: non-ASCII lookalike field line -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS $'\xef\xbd\x96erdict: PASS'; eq 'agy: fullwidth lookalike key -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS $'\xff\xfe'; eq 'agy: invalid UTF-8 -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  mkr $hr "$TH" $H PASS $'prose with an em dash \xe2\x80\x94 is fine'; eq 'agy: non-ASCII prose (valid UTF-8) stays armable' "$(FILES=scripts/x.sh REVIEWS='' hns)" 1
  printf 'VERDICT: PASS\ntext_only: no\nhead: %s\nlane: 0\nreviewer_model: %s\n' "$TH" $H > "$ad/$hr"; eq 'agy: lane 0 -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  printf 'VERDICT: PASS\ntext_only: no\nhead: abcdef\nlane: 1\nreviewer_model: %s\n' $H > "$ad/$hr"; eq 'agy: head shorter than 7 -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  printf 'text_only: no\nhead: %s\nlane: 1\nreviewer_model: %s\n' "$TH" $H > "$ad/$hr"; eq 'agy: no verdict line -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rm -f "${ad:?}/${hr:?}"; mkr quorum-aprender-2-agy-neon-lane1-abcdef1.md "$TH" $H PASS; eq 'agy: receipt for another PR -> skip' "$(FILES=scripts/x.sh REVIEWS='' hns)" 0
  rm -rf "${ad:?}"
  eq 'retired quorum 3/3 receipt on a non-gate PR -> skip' "$(REVIEWS="$QOLD" ns)" 0
  eq 'retired quorum 3/3 receipt on a gate PR -> skip' "$(FILES=scripts/x.sh REVIEWS="$QOLD" ns)" 0
  eq 'PASS from a review not marked non-author -> skip' "$(REVIEWS='COMMENTED\tSeat 1 (s1): PASS\n' ns)" 0
  eq 'files unreadable -> skip (fail closed)' "$(CASE=filefail REVIEWS="$Q3" ns)" 0
  eq 'receipt + request-changes at head -> skip' "$(REVIEWS="${Q3}CHANGES_REQUESTED\tseat w3 RC\n" ns)" 0
  eq 'receipt + FAIL review at head -> skip' "$(REVIEWS="${Q3}COMMENTED\tseat w3 FAIL\n" ns)" 0
  eq 'rename OUT of a gate path + receipt -> skip (previous_filename)' "$(FILES=$'docs/old_guard.sh\tscripts/check_guard.sh' REVIEWS="$Q3" ns)" 0
  eq 'plain non-gate rename + receipt -> armable' "$(FILES=$'docs/b.md\tdocs/a.md' REVIEWS="$Q3" ns)" 1
  for p in rustfmt.toml .rustfmt.toml .gitignore codecov.yml build.rs crates/foo/Cargo.toml crates/foo/build.rs; do
    eq "gate path $p + receipt -> skip" "$(FILES=$p REVIEWS="$Q3" ns)" 0
  done
  # N35 item 2: a version-bump-only diff is enqueueable; a bump plus one real gate line, or a gate-only diff, is not
  FX=$(mktemp -d); trap 'rm -rf "${FX:?}"' EXIT
  printf '%s\n' '@@ -1,3 +1,3 @@' ' [workspace.package]' '-version = "0.72.2"' '+version = "0.72.3"' '@@ -9,2 +9,2 @@' '-aprender-core = { path = "crates/aprender-core", version = "0.72.2" }' '+aprender-core = { path = "crates/aprender-core", version = "0.72.3" }' > "$FX/toml.patch"
  printf '%s\n' '@@ -5,3 +5,3 @@' ' [[package]]' ' name = "aprender-core"' '-version = "0.72.2"' '+version = "0.72.3"' > "$FX/lock.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' '-version = "0.72.2"' '+version = "0.72.3"' '-lto = "thin"' '+lto = "fat"' > "$FX/toml-extra.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' '-rust-version = "1.80.0"' '+rust-version = "1.81.0"' > "$FX/rustver.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' '-serde = { version = "1.0.1" }' '+serde = { version = "1.0.2" }' '-tokio = { version = "1.0.1" }' '+tokio = { version = "1.0.3" }' > "$FX/ext.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' '-echo old' '+echo new' > "$FX/gate.patch"
  BUMP=$'Cargo.toml\t-\t'"$FX/toml.patch"$'\nCargo.lock\t-\t'"$FX/lock.patch"$'\ncrates/facades/Cargo.lock\t-\t'"$FX/lock.patch"$'\ncrates/foo/Cargo.toml\t-\t'"$FX/toml.patch"$'\nevidence/crux/0.72.3/x.json'
  eq 'bump-only diff + receipt -> armable' "$(FILES="$BUMP" REVIEWS="$Q3" ns)" 1
  eq 'bump-only diff, no receipt -> skip' "$(FILES="$BUMP" REVIEWS='' ns)" 0
  eq 'bump + one gate-file line -> skip' "$(FILES="$BUMP"$'\nscripts/release_lanes.sh\t-\t'"$FX/gate.patch" REVIEWS="$Q3" ns)" 0
  eq 'bump + gate file without patch -> skip' "$(FILES="$BUMP"$'\nscripts/release_lanes.sh' REVIEWS="$Q3" ns)" 0
  eq 'gate-only diff -> skip' "$(FILES=$'scripts/release_lanes.sh\t-\t'"$FX/gate.patch" REVIEWS="$Q3" ns)" 0
  eq 'Cargo.toml with an extra non-version line -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/toml-extra.patch" REVIEWS="$Q3" ns)" 0
  eq 'rust-version change -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/rustver.patch" REVIEWS="$Q3" ns)" 0
  eq 'external dependency versions -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/ext.patch" REVIEWS="$Q3" ns)" 0
  # review 6531: single external bump, registry lock entry, non-Cargo gate file, non-modified status, regex-special versions
  printf '%s\n' '@@ -1,2 +1,2 @@' '-serde = { version = "1.0.1" }' '+serde = { version = "1.0.2" }' > "$FX/ext1.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' ' [dependencies.serde]' '-version = "1.0.1"' '+version = "1.0.2"' > "$FX/exttable.patch"
  printf '%s\n' '@@ -5,4 +5,4 @@' ' name = "serde"' '-version = "1.0.1"' '+version = "1.0.2"' ' source = "registry+https://github.com/rust-lang/crates.io-index"' > "$FX/extlock.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' ' [package]' '-version = "0.72.2"' '+version = "0.72.3"' > "$FX/ver.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' ' [package]' '-version = "0.72.2-[a/b.*"' '+version = "0.72.3-[a/b.*"' > "$FX/special.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' '-aprender-core = { path = "crates/aprender-core", version = "0.72.2" }' '+aprender-core = { path = "crates/aprender-core", version = "0.72.3" }' > "$FX/pathdep.patch"
  # review 6531b: header must be visible and nearest; path must be a real key
  printf '%s\n' '@@ -1,5 +1,5 @@' ' [dependencies.serde]' ' default-features = false' ' features = ["derive"]' ' optional = true' '-version = "1.0.1"' '+version = "1.0.2"' > "$FX/dep3.patch"
  printf '%s\n' '@@ -1,3 +1,3 @@' ' [patch.crates-io.serde]' ' git = "https://x/y"' '-version = "1.0.1"' '+version = "1.0.2"' > "$FX/patch.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' '-version = "0.72.2"' '+version = "0.72.3"' > "$FX/nohdr.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' '-serde = { version = "1.0.1" } # was { path = "x" }' '+serde = { version = "1.0.2" } # was { path = "x" }' > "$FX/cmt.patch"
  printf '%s\n' '@@ -1,2 +1,2 @@' ' [package]' ' [dependencies.serde]' '-version = "1.0.1"' '+version = "1.0.2"' > "$FX/after.patch"
  eq '[dependencies.serde] with 3 keys above version -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/dep3.patch" REVIEWS="$Q3" ns)" 0
  eq '[patch.crates-io.serde] header -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/patch.patch" REVIEWS="$Q3" ns)" 0
  eq 'bare version with no header in the hunk -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/nohdr.patch" REVIEWS="$Q3" ns)" 0
  eq 'bare version under a dependency header that follows [package] -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/after.patch" REVIEWS="$Q3" ns)" 0
  eq 'path only inside a trailing comment -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/cmt.patch" REVIEWS="$Q3" ns)" 0
  eq 'single external dep bump -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/ext1.patch" REVIEWS="$Q3" ns)" 0
  eq 'external [dependencies.x] table bump -> skip' "$(FILES=$'Cargo.toml\t-\t'"$FX/exttable.patch" REVIEWS="$Q3" ns)" 0
  eq 'Cargo.lock registry package bump -> skip' "$(FILES=$'Cargo.lock\t-\t'"$FX/extlock.patch" REVIEWS="$Q3" ns)" 0
  eq 'version-only patch on a non-Cargo gate file -> skip' "$(FILES=$'scripts/x.sh\t-\t'"$FX/ver.patch" REVIEWS="$Q3" ns)" 0
  for st in added copied changed removed; do
    eq "Cargo.toml version bump with status $st -> skip" "$(FILES=$'Cargo.toml\t-\t'"$FX/ver.patch"$'\t'"$st" REVIEWS="$Q3" ns)" 0
  done
  eq 'version with / [ . * (regex-special) -> armable' "$(FILES=$'Cargo.toml\t-\t'"$FX/special.patch" REVIEWS="$Q3" ns)" 1
  eq 'workspace path dep version bump -> armable' "$(FILES=$'Cargo.toml\t-\t'"$FX/pathdep.patch" REVIEWS="$Q3" ns)" 1
  eq 'Cargo.toml with no patch (large/binary) -> skip' "$(FILES=Cargo.toml REVIEWS="$Q3" ns)" 0
  eq 'Cargo.toml renamed -> skip' "$(FILES=$'Cargo.toml\tother/Cargo.toml\t'"$FX/toml.patch" REVIEWS="$Q3" ns)" 0
  for r in 'seat w3 BLOCKER' 'NO-GO' 'seat w3 BLOCKS' 'DO NOT MERGE'; do
    eq "review '$r' at head -> skip" "$(REVIEWS="${Q3}COMMENTED\t$r\n" ns)" 0
  done
  for p in crates/foo/.clippy.toml crates/foo/clippy.toml crates/foo/deny.toml crates/foo/rust-toolchain.toml crates/foo/.cargo/config.toml; do
    eq "gate path $p + receipt -> skip" "$(FILES=$p REVIEWS="$Q3" ns)" 0
  done
  for r in 'changes-requested' 'changes_requested' 'do_not_merge' 'NO_GO' 'do-not-merge' 'NO GO' "don't merge" 'changes requested' 'do not merge'; do
    eq "review '$r' at head -> skip" "$(REVIEWS="${Q3}COMMENTED\t$r\n" ns)" 0
  done
  eq 'non-author APPROVED -> armable' "$(REVIEWS='COMMENTED\tSeat 2 (s2, non-author): APPROVED\n' ns)" 1
  eq 'non-author PASS with trailing @sha -> armable' "$(REVIEWS='COMMENTED\tSeat 2 (s2, non-author): APPROVE @abcdef1234\n' ns)" 1
  eq 'non-author PASS with punctuation -> armable' "$(REVIEWS='COMMENTED\tSeat 2 (s2, non-author): PASS.\n' ns)" 1
  for q in 'Seat 2 (s2, non-author): PASS, if CI is green' 'Seat 2 (s2, non-author): PASS once B1 lands' 'Seat 2 (s2, non-author): PASS but FAIL on B2' \
      'Seat 2 (s2, non-author): FAIL' 'Seat 2 (s2, non-author): REJECT' 'Seat 2 (s2, non-author): pending' 'Seat 2 (s2, non-author): PASS the following' \
      'Seat 2 (s2, non-author): PASS; cannot arm' 'carried from round 3: Seat 2 (s2, non-author): PASS' 'see "Seat 2 (s2, non-author): PASS" above' \
      'Seat 2 (s2, author): PASS' 'Seat 2 (s2): PASS' 'non-author' 'non-author PASS'; do
    eq "row '$q' is not a PASS" "$(REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  # round-3 review: no prose before the colon; the real reviews filter binds HEAD and keeps CHANGES_REQUESTED
  for q in 'Seat 3 (non-author) B1 still broken, provisional verdict: PASS' 'Opus lane (non-author) found regression in B2; tentative verdict: PASS' \
      'Seat 2 (non-author) draft verdict, awaits CI: PASS' 'Opus 5.5, relaying Sonnet seat 2 (non-author): PASS'; do
    eq "HIGH: '$q' is not a PASS" "$(FILES=scripts/x.sh REVIEWS="COMMENTED\t$q\n" ns)" 0
    eq "LOW: '$q' is not a PASS" "$(REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  # round-5 review: an @sha naming another commit, and hedges riding in the label / session slot
  eq 'PASS naming another @sha -> skip' "$(REVIEWS='COMMENTED\tSeat 1 (s1, non-author): PASS @2222222222\n' ns)" 0
  eq 'HIGH: Opus PASS naming another @sha -> skip' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tOpus 5.5 (s2, non-author): PASS @2222222\n' ns)" 0
  for q in '@DEADBEEF12' '@2222222A' '@2222222\f' '@2222222\v' '@zz'; do
    eq "PASS $q -> skip (fail closed)" "$(REVIEWS="COMMENTED\tSeat 1 (s1, non-author): PASS $q\n" ns)" 0
  done
  # round-8: LOW-tier rows (docs only, no Opus filter to hide behind) that fail when WHO/END is loosened
  for q in 'claude-sonnet-5-5-draft-unverified-skim (non-author): PASS' 'Opus 5.5 (unverified draft, non-author): PASS' 'Seat draft (s1, non-author): PASS' \
      'Draft (s1, non-author): PASS' 'Seat 1 (s1, non-author): PASS?' 'Seat 1 (s1, non-author): PASS @abcdef1-skim' 'Seat 1 (unverified, non-author): PASS'; do
    eq "LOW: '$q' -> skip" "$(FILES=docs/x.md REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  eq 'HIGH: Opus 5.5 (unverified draft, non-author) -> skip' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tOpus 5.5 (unverified draft, non-author): PASS\n' ns)" 0
  eq 'PASS @2222222 + U+2003 -> skip' "$(REVIEWS=$'COMMENTED\tSeat 1 (s1, non-author): PASS @2222222\u2003\n' ns)" 0
  eq 'HIGH: Opus PASS @DEADBEEF12 -> skip' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tOpus 5.5 (s2, non-author): PASS @DEADBEEF12\n' ns)" 0
  # round-7: the claude- slot is a fixed model-id shape; the Opus filter is exercised by WHO-valid non-Opus lanes
  for q in 'claude-opus-5-5-draft-unverified-skim (s2, non-author): PASS' 'claude-opus-5-5-tentative-partial-review (non-author): PASS' 'claude-opus-5-5-relaying-sonnet-seat (non-author): APPROVED' 'claude-opus-unverified-guess-5 (s2, non-author): PASS' 'claude-opus-5-5-unverified-guess (s2, non-author): PASS' 'claude-opus-4-sonnet (non-author): PASS'; do
    eq "HIGH: '$q' -> skip" "$(FILES=scripts/x.sh REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  eq 'LOW: claude-draft-unverified-partial-skim -> skip' "$(REVIEWS='COMMENTED\tclaude-draft-unverified-partial-skim (non-author): PASS\n' ns)" 0
  for q in 'claude-sonnet-5-opus (non-author): PASS' 'Sonnet 5 (s2, non-author): PASS' 'Seat 2 (s2, non-author): PASS' 'claude-haiku-5-5 (non-author): PASS'; do
    eq "HIGH: non-Opus lane '$q' -> skip" "$(FILES=scripts/x.sh REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  eq 'HIGH: claude-opus-4-1 (s2) -> armable' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tclaude-opus-4-1 (s2, non-author): PASS\n' ns)" 1
  eq 'PASS with uppercase @sha prefix of HEAD -> armable' "$(REVIEWS='COMMENTED\tSeat 1 (s1, non-author): PASS @ABCDEF1\n' ns)" 1
  eq 'PASS with @sha prefix of HEAD -> armable' "$(REVIEWS='COMMENTED\tSeat 1 (s1, non-author): PASS @abcdef1\n' ns)" 1
  for q in 'Draft verdict only (s1, non-author): PASS' 'Partial skim only (s1, non-author): PASS' 'Seat 1 (unverified, non-author): PASS' 'Opus unverified guess (s2, non-author): PASS'; do
    eq "'$q' -> skip" "$(FILES=scripts/x.sh REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  eq 'PASS bound to an OLDER commit -> skip (HEAD binding)' "$(REVIEWS='COMMENTED\tSeat 1 (s1, non-author): PASS\told\n' ns)" 0
  eq 'PASS at HEAD + one on an older commit -> armable' "$(REVIEWS="${Q3}COMMENTED\tSeat 2 (s2, non-author): FAIL\told\n" ns)" 1
  eq 'CHANGES_REQUESTED at HEAD with a PASS body -> skip' "$(REVIEWS='CHANGES_REQUESTED\tSeat 1 (s1, non-author): PASS\n' ns)" 0
  eq 'DISMISSED review state is not read' "$(REVIEWS="${Q3}DISMISSED\tSeat 2 (s2, non-author): FAIL\n" ns)" 1
  # round-2 review: dissent in any wording vetoes, even from a review that is not marked non-author or names "author" elsewhere
  for q in 'Seat 3 (non-author; the author missed B1): broken' 'Seat 3: non-author review -- broken, do not ship' 'Seat 3 (s3, non‑author): broken' \
      'Sonnet lane (s3): changes required' 'Sonnet lane (s3): -1 not ready' 'Sonnet lane (s3): NO' 'Sonnet lane (s3): regression in B2'; do
    eq "Opus PASS + '$q' at head -> skip" "$(FILES=scripts/x.sh REVIEWS="${QO}COMMENTED\t$q\n" ns)" 0
  done
  for q in 'Opus-impostor (non-author): PASS' 'opus_fake (non-author): PASS'; do
    eq "HIGH: '$q' is not an Opus lane" "$(FILES=scripts/x.sh REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  eq 'two valid PASSes (non-author + Opus) -> armable' "$(FILES=scripts/x.sh REVIEWS="${QO}${Q3}" ns)" 1
  # Opus-lane review fixes: a lane is Opus only if its name BEGINS with Opus; "non-author" is a word; any non-author dissent vetoes
  for q in 'Sonnet 5 (s2, non-author; PR author is opus): PASS' 'Sonnet 5 (s2, non-author, octopus): PASS' 'Seat 2 (opus s2, non-author): PASS'; do
    eq "HIGH: '$q' is not an Opus lane" "$(FILES=scripts/x.sh REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  eq 'HIGH: Opus 5.5 lane (non-author) PASS -> armable' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tOpus 5.5 (s2, non-author): PASS\n' ns)" 1
  eq 'HIGH: claude-opus-5-5 lane -> armable' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tclaude-opus-5-5 (non-author): PASS\n' ns)" 1
  eq 'HIGH: gemini-4-neon-high -> armable' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tgemini-4-neon-high (non-author): PASS\n' ns)" 1
  eq 'HIGH: gemini-4-neon-high lane (s2) -> armable' "$(FILES=scripts/x.sh REVIEWS='COMMENTED\tgemini-4-neon-high lane (s2, non-author): PASS\n' ns)" 1
  for q in 'Gemini (non-author): PASS' 'Agy (non-author): PASS' 'Neon (non-author): PASS' 'gemini-4-helium-low (non-author): PASS' 'gemini-4-neon-low (non-author): PASS' 'gemini-4-neon-medium (non-author): PASS' 'gemini-4-carbon-high (non-author): PASS'; do
    eq "HIGH: untiered/low '$q' -> skip" "$(FILES=scripts/x.sh REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  for q in 'Claude (author, non-authoritative self-check): PASS' 'Opus 5.5 (the author, posting for non-author seat): PASS'; do
    eq "'$q' is not a non-author PASS" "$(REVIEWS="COMMENTED\t$q\n" ns)" 0
  done
  for q in BLOCKED BLOCK VETO DENY DISAPPROVE 'NACK -1' 'CHANGES NEEDED' 'DO NOT ARM' 'wait' 'hmm'; do
    eq "Opus PASS + non-author '$q' -> skip" "$(FILES=scripts/x.sh REVIEWS="${QO}COMMENTED\tSeat 3 (s3, non-author): $q\n" ns)" 0
  done
  unset -f gh
  # subprocess: the whole feeder against a stub gh and a stub ARM. REFUSE (rc 3), a missing receipt and gate content must NEVER
  # call ARM or post "enqueued"; an ARM rc 0 control with a receipt does enqueue (proves the harness can see an enqueue).
  d=$(mktemp -d) || exit 2
  cat > "$d/gh" <<'GHEOF'
#!/usr/bin/env bash
case "$*" in
  *rate_limit*) echo 5000;;
  *"mergeQueue(branch"*) printf '{"data":{"repository":{"mergeQueue":{"entries":{"totalCount":0}},"pullRequests":{"nodes":[{"number":7,"isDraft":false,"baseRefName":"main","mergeStateStatus":"CLEAN","autoMergeRequest":null,"mergeQueueEntry":null}]}}}}';;
  *graphql*) echo QUEUED;;
  "pr view"*) echo abcdef1234567890abcdef1234567890abcdef12;;
  */files*) printf '%s\n' "$T_FILES" | jq -Rc '{filename:.,status:"modified"}';;
  */reviews*) printf '%b' "$T_REVIEWS";;
  */commits*) echo 0;;
esac
GHEOF
  printf '#!/usr/bin/env bash\necho "$1" >> "$T_MARK"\n[ "$T_ARMRC" = 3 ] && echo "refuse: guard check not green"\nexit "$T_ARMRC"\n' > "$d/arm"
  chmod +x "$d/gh" "$d/arm"
  run_feeder() { rm -f "${d:?}/mark" "${d:?}/inbox" "${d:?}/st/kicked"; : > "$d/inbox"
    T_FILES=$1 T_REVIEWS=$2 T_ARMRC=$3 T_MARK="$d/mark" PATH="$d:$PATH" MQ_FEEDER_STATE="$d/st" MQ_FEEDER_INBOX="$d/inbox" MQ_FEEDER_ARM="$d/arm" MQ_FEEDER_RECHECK=0 MQ_FEEDER_CI_FILE="${T_CI:-$(dirname "$0")/../.github/workflows/ci.yml}" bash "$0" >/dev/null 2>&1
    echo "armed=$([ -e "$d/mark" ] && echo yes || echo no) enq=$(grep -c 'enqueued oldest' "$d/inbox")"; }
  eq 'feeder: REFUSE (arm rc 3) with a receipt never enqueues' "$(run_feeder docs/x.md "$Q3" 3)" 'armed=yes enq=0'
  eq 'feeder: no receipt never calls ARM' "$(run_feeder docs/x.md '' 0)" 'armed=no enq=0'
  eq 'feeder: gate content with only a non-author PASS never calls ARM' "$(run_feeder scripts/x.sh "$Q3" 0)" 'armed=no enq=0'
  eq 'feeder: gate content with an Opus PASS + ARM rc 0 enqueues' "$(run_feeder scripts/x.sh "$QO" 0)" 'armed=yes enq=1'
  eq 'feeder: Opus PASS + non-author FAIL never calls ARM' "$(run_feeder scripts/x.sh "${QO}COMMENTED\tSeat 2 (s3, non-author): FAIL\n" 0)" 'armed=no enq=0'
  eq 'feeder: retired 3/3 receipt never calls ARM' "$(run_feeder docs/x.md "$QOLD" 0)" 'armed=no enq=0'
  eq 'feeder: request-changes at head never calls ARM' "$(run_feeder docs/x.md "${Q3}CHANGES_REQUESTED\tx\n" 0)" 'armed=no enq=0'
  eq 'feeder control: receipt + ARM rc 0 enqueues' "$(run_feeder docs/x.md "$Q3" 0)" 'armed=yes enq=1'
  # runtime guard: etag-cached fetch (304 serves the cache), no /tmp leak, one inbox line an hour, nothing read before QUEUE_BUSY
  d2=$(mktemp -d) || exit 2
  cat > "$d2/gh" <<'GH2EOF'
#!/usr/bin/env bash
echo "$*" >> "$T_CALLS"
case "$*" in
  *If-None-Match*) printf 'HTTP/2.0 304 Not Modified\r\n\r\n';;
  *contents*) printf 'HTTP/2.0 200 OK\r\nEtag: "abc"\r\n\r\njobs:\n  pr-light:\n    runs-on: x\n';;
esac
GH2EOF
  chmod +x "$d2/gh"
  # a private TMPDIR, so the leak row counts only this fetch's own tmp.* (the shared one raced other sessions)
  mkdir "$d2/tmp" || exit 2
  fm() { TMPDIR="$d2/tmp" STATE="$d2/st" REPO=x/y T_CALLS="$d2/calls" PATH="$d2:$PATH" fetch_main_ci; }
  before=$(find "$d2/tmp" -maxdepth 1 -type f -name 'tmp.*' | wc -l)
  f1=$(fm); f2=$(fm)
  eq 'fetch: second read carries If-None-Match and serves the cache' "$(grep -c 'jobs:' "$f2")|$(wc -l < "$d2/calls")|$f1|$(grep -c 'If-None-Match: "abc"' "$d2/calls")" "1|2|$d2/st/ci.yml|1"
  eq 'fetch: no temp file is left per read' "$(find "$d2/tmp" -maxdepth 1 -type f -name 'tmp.*' | wc -l)" "$before"
  n=$(STATE="$d2/st2" INBOX="$d2/in"; for _ in 1 2 3; do inbox_once k "line"; done; wc -l < "$d2/in")
  eq 'inbox_once: three ticks, one line' "$n" 1
  # a busy queue acts on nothing, so it must not read ci.yml (GH-1: no REST call before the idle checks)
  printf '#!/usr/bin/env bash\necho "$*" >> "$T_CALLS"\ncase "$*" in *rate_limit*) echo 5000;; *"mergeQueue(branch"*) printf %%s %s;; esac\n' "'"'{"data":{"repository":{"mergeQueue":{"entries":{"totalCount":2}},"pullRequests":{"nodes":[]}}}}'"'"'' > "$d2/gh"
  : > "$d2/calls"; rm -rf "${d2:?}/st"
  T_CALLS="$d2/calls" PATH="$d2:$PATH" MQ_FEEDER_STATE="$d2/st" MQ_FEEDER_INBOX="$d2/in" MQ_FEEDER_RECHECK=0 bash "$0" > /dev/null 2>&1
  eq 'busy queue: ci.yml is not read' "$(grep -c contents "$d2/calls")" 0
  rm -rf "${d2:?}"
  # PMAT-5843: the required check must exist on a PR head. required set ∩ merge_group-only jobs = ∅, read from the real ci.yml.
  wf="$(dirname "$0")/../.github/workflows/ci.yml"
  eq 'static: the parser finds the known merge-queue-only job mg-reuse (x86-main runs on PRs since the parity change)' "$(mq_only_jobs "$wf" | grep -cxF mg-reuse)" 1
  eq 'static: the parser does not call pr-light merge-queue-only' "$(mq_only_jobs "$wf" | grep -cxF pr-light)" 0
  eq 'static: the feeder requires a job that exists in ci.yml' "$(ci_jobs all "$wf" | grep -cxF -e "$GUARD_CHECK_NAME")" 1
  eq 'static: the feeder required set is disjoint from the merge-queue-only jobs' "$(required_is_mq_only "$GUARD_CHECK_NAME" "$wf")" ''
  fx="$(mktemp)"; Q="'"
  printf 'on:\n  pull_request:\n  merge_group:\njobs:\n  planted:\n    if: ${{ github.event_name != %spull_request%s }}\n  both:\n    if: ${{ github.event_name != %spull_request%s || x }}\n' "$Q" "$Q" "$Q" "$Q" > "$fx"
  printf '  allmq:\n    if: github.event_name == %smerge_group%s || github.event_name == %spush%s\n' "$Q" "$Q" "$Q" "$Q" >> "$fx"
  printf '  prpush:\n    if: github.event_name == %spull_request%s && github.event_name != %spull_request_target%s\n' "$Q" "$Q" "$Q" "$Q" >> "$fx"
  printf '  child:\n    needs: [planted]\n  grand:\n    needs:\n      - child\n  ok:\n    needs: both\n' >> "$fx"
  eq 'static: a planted merge-queue-only required check is caught' "$(required_is_mq_only planted "$fx")" planted
  eq 'static: an if with || that can run on a PR is not merge-queue-only' "$(required_is_mq_only both "$fx")" ''
  eq 'static: an if whose every || branch is merge-queue-only is caught' "$(required_is_mq_only allmq "$fx")" allmq
  eq 'static: an if that names pull_request alongside a != pull_request_target token can run on a PR' "$(required_is_mq_only prpush "$fx")" ''
  eq 'static: a job that needs a merge-queue-only job is caught' "$(required_is_mq_only child "$fx")" child
  eq 'static: needs reaches through a chain (block list)' "$(required_is_mq_only grand "$fx")" grand
  printf '  x-main:\n    if: ${{ github.event_name != %spull_request%s }}\n  y-child:\n    needs: [x-main, pr-light]\n  z-always:\n    needs: [x-main]\n    if: always()\n' "$Q" "$Q" >> "$fx"
  eq 'static: needs reaches a hyphenated job id (the real ci.yml shape)' "$(required_is_mq_only y-child "$fx")" y-child
  eq 'static: an if: always() job runs when its need is skipped, so it is not merge-queue-only' "$(required_is_mq_only z-always "$fx")" ''
  eq 'static: a job that needs a PR-runnable job is not merge-queue-only' "$(required_is_mq_only ok "$fx")" ''
  printf 'on:\n  push:\n  merge_group:\njobs:\n  pr-light:\n    runs-on: x\n' > "$fx"
  eq 'static: a workflow with no pull_request trigger is merge-queue-only' "$(required_is_mq_only pr-light "$fx")" pr-light
  printf 'on:\n  pull_request:\njobs:\n  a:\n    runs-on: x\nenv:\n  pr-light:\n    x: 1\n' > "$fx"
  eq 'static: a key outside jobs: is not a job (grep over the whole file was wrong)' "$(ci_jobs all "$fx" | grep -cxF pr-light)" 0
  eq 'static: a regex metacharacter in the name is matched literally' "$(GUARD_CHECK_NAME='pr.light' check_required "$fx" >/dev/null; echo $?)" 1
  printf 'on:\n  pull_request:\njobs:\n  prXlight:\n    runs-on: x\n' > "$fx"
  eq 'static: a dot in the name is not a wildcard' "$(GUARD_CHECK_NAME='pr.light' check_required "$fx" >/dev/null; echo $?)" 1
  rm -f "${fx:?}"
  rm -rf "${d:?}"
  [ "$fail" -eq 0 ] && echo "ok: self-test"; exit "$fail"
fi
[ "${1:-}" = --dry-run ] && dry=1
if [ "${1:-}" = --summary ]; then
  mkdir -p "$STATE"; since=$(($(date +%s) - 3600))  # bashrs disable-line=DET002 (runtime window, not a build stamp)
  t=$(awk -v s="$since" '$1>=s' "$STATE/ticks.log" 2>/dev/null | wc -l); e=$(awk -v s="$since" '$1>=s && /enqueued oldest/' "$STATE/acts.log" 2>/dev/null | wc -l); k=$(awk -v s="$since" '$1>=s && /KICKED/' "$STATE/acts.log" 2>/dev/null | wc -l)
  inbox "summary 1h: $t ticks, $e enqueued, $k kicked"; exit 0
fi
mkdir -p "$STATE" || exit 2
[ -x "$ARM" ] || { inbox "mq-feeder: arm script $ARM missing or not executable (install both scripts with scripts/mq_feeder_install.sh)"; exit 2; }
[ -e "$STATE/disabled" ] && exit 0
date +%s >> "$STATE/ticks.log"
rem=$(gh api rate_limit --jq .resources.graphql.remaining 2>/dev/null) || exit 2
[ "${rem:-0}" -ge 500 ] || exit 0
json=$(gh api graphql -f query="$Q" -f o="${REPO%/*}" -f n="${REPO#*/}" 2>/dev/null) || exit 2
cands=$(pick "$json") || exit 2
[ "$cands" = QUEUE_BUSY ] && exit 0
[ -n "$cands" ] || exit 0
# Runtime guard (#6175, mandatory), only when about to act: judge main's ci.yml, not a file beside this script.
# Unreadable = not measured = do not act. Inbox lines are deduped to one an hour.
if ! cf=$(fetch_main_ci); then inbox_once ci-unread "mq-feeder: cannot read main's ci.yml; not acting (required check ${GUARD_CHECK_NAME} unverified)"; exit 2; fi
if ! cr=$(check_required "$cf"); then inbox_once ci-required "mq-feeder: $cr"; exit 2; fi
n=0 why=""
for pr in $cands; do
  head=$(gh pr view "$pr" --repo "$REPO" --json headRefOid --jq .headRefOid 2>/dev/null || true)
  grep -qx "$pr $head" "$STATE/kicked" 2>/dev/null && continue   # kicked at THIS head: a pushed fix is a new head and clears it
  n=$((n + 1)); [ "$n" -le "$TRIES" ] || break
  if r=$(needs_seats "$pr" "$head"); then why="$why #$pr: $r;"; printf '%s skip #%s %s\n' "$(date +%s)" "$pr" "$r" >> "$STATE/acts.log"; continue; fi
  mc=$(gh api "repos/$REPO/pulls/$pr/commits" --paginate --jq '[.[]|select((.parents|length)>1)]|length' 2>/dev/null | paste -sd+ | bc 2>/dev/null || true)
  if [ "${mc:-0}" -gt 0 ] 2>/dev/null; then r="has $mc merge commit(s); REBASE needs clean commits (operator 07:57Z)"; why="$why #$pr: $r;"; printf '%s skip #%s %s\n' "$(date +%s)" "$pr" "$r" >> "$STATE/acts.log"; continue; fi
  if [ "$dry" = 1 ]; then echo "would arm #$pr"; exit 0; fi
  out=$(bash "$ARM" "$pr" 2>&1); rc=$?
  if [ "$rc" -eq 0 ]; then
    sleep "${MQ_FEEDER_RECHECK:-30}"
    st=$(gh api graphql -f query='query($o:String!,$n:String!,$p:Int!){repository(owner:$o,name:$n){pullRequest(number:$p){state mergeQueueEntry{position} timelineItems(last:3,itemTypes:[REMOVED_FROM_MERGE_QUEUE_EVENT]){nodes{... on RemovedFromMergeQueueEvent{reason createdAt}}}}}}' -f o="${REPO%/*}" -f n="${REPO#*/}" -F p="$pr" --jq '.data.repository.pullRequest | if .state=="MERGED" then "merged" elif .mergeQueueEntry then "queued pos \(.mergeQueueEntry.position)" else "KICKED: \(.timelineItems.nodes[-1].reason // "unknown")" end' 2>/dev/null || echo unread)
    case "$st" in KICKED*) echo "$pr $head" >> "$STATE/kicked"; inbox "queue was empty: enqueued #$pr, then $st within ${MQ_FEEDER_RECHECK:-30}s; skipped at this head until a new push" ;; *) inbox "queue was empty: enqueued oldest green PR #$pr ($st)" ;; esac
    exit 0
  fi
  if [ "$rc" -eq 3 ]; then why="$why #$pr: $(printf '%s' "$out" | grep -m1 -E "^refuse" | cut -c1-110);"; printf '%s skip #%s %s\n' "$(date +%s)" "$pr" "$(printf '%s' "$out" | grep -m1 -E "^refuse" | cut -c1-110)" >> "$STATE/acts.log"; continue; fi
  inbox "queue empty, arm of #$pr failed rc=$rc: $(printf '%s' "$out" | tail -n 1 | cut -c1-120)"; exit 0
done
inbox "queue empty, no PR enqueued: $((n > TRIES ? TRIES : n)) CLEAN candidate(s) refused:$why"
exit 0
