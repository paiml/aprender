#!/usr/bin/env bash
# mq_train.sh -- MQ4 batch merge train (CRUSH item 3, #7638): N reviewed PRs tested as ONE CI run, bisect on failure.
# Reuses, never copies: mq_feeder.sh for eligibility (pick = CLEAN non-draft base main; needs_seats = the tier's non-author
# PASS at HEAD and no dissent) and batch_fold.sh to fold the PR heads onto origin/main. Added here: not held (a label in
# HOLD_LABELS or a number in MQ_TRAIN_HELD), the batch stack, and bisection.
# One train at a time. $STATE/stack holds batches, one line of PR numbers each; the LAST line is the top.
#   no open train PR  -> pop the top batch (empty stack: plan up to N eligible PRs), fold them in $STATE/wt on a NEW branch
#                        mq-train/<id> (never force-push), push, open a ready PR listing "Batch-of: #N" (no closing keyword).
#   train PR green    -> inbox "GREEN" with the PRs and the head; arbiter-cop merges. This script never merges or arms.
#   train PR red      -> close it, push both halves on the stack (first half on top). A red batch of ONE is the culprit:
#                        inbox, and it is skipped at that head until a new push.
# Verdict = the required contexts (ci / gate, gate, workspace-test) on the train head. Kill switch: touch $STATE/disabled.
# Usage: mq_train.sh [--dry-run] | --self-test        Exit 0 ok/noop, 2 env.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/mq_feeder.sh
MQ_FEEDER_LIB=1 . "$HERE/mq_feeder.sh" || exit 2
# Set AFTER sourcing: mq_feeder.sh reassigns REPO, STATE and INBOX at top level, which would clobber MQ_TRAIN_STATE and
# MQ_TRAIN_INBOX and share the feeder's kill switch.
REPO="${MQ_FEEDER_REPO:-paiml/aprender}"
STATE="${MQ_TRAIN_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/mq-train}"
INBOX="${MQ_TRAIN_INBOX:-/mnt/nvme-raid0/cop-inbox/inbox.md}"
N="${MQ_TRAIN_N:-4}"
HOLD_LABELS="${MQ_TRAIN_HOLD_LABELS:-hold held do-not-merge}"
REQUIRED="${MQ_TRAIN_REQUIRED:-ci / gate|gate|workspace-test}"

plan() { tr ' ' '\n' <<<"$2" | grep -E '^[0-9]+$' | head -n "$1" | paste -sd' ' -; } # N "CANDS" -> one batch line
# bisect "a b c" -> two lines, first half (ceil) then second; "a" -> "CULPRIT a"; "" -> nothing
bisect() {
  local -a b; read -r -a b <<<"$1"; local k=${#b[@]} h
  [ "$k" -eq 0 ] && return 0
  [ "$k" -eq 1 ] && { echo "CULPRIT ${b[0]}"; return 0; }
  h=$(( (k + 1) / 2 )); echo "${b[*]:0:h}"; echo "${b[*]:h}"
}
# verdict LINES ("name<TAB>conclusion", the train head's check runs) -> GREEN | RED | PENDING. Every required name must
# be success for GREEN; any required name failed/cancelled/timed out is RED; absent or running is PENDING.
verdict() {
  local n c out=GREEN
  while IFS= read -r n; do
    c=$(awk -F'\t' -v n="$n" '$1 == n { print $2 }' <<<"$1" | sort -u)
    if grep -qxE 'failure|cancelled|timed_out|action_required|startup_failure' <<<"$c"; then echo RED; return; fi
    [ "$c" = success ] || out=PENDING
  done < <(tr '|' '\n' <<<"$REQUIRED")
  echo "$out"
}
held() { local l; for l in $HOLD_LABELS; do grep -qxF "$l" <<<"$2" && return 0; done; grep -qwF "$1" <<<"${MQ_TRAIN_HELD:-}"; } # PR LABELS
push_halves() { local h; mapfile -t h < <(bisect "$1"); [ "${#h[@]}" -eq 2 ] && printf '%s\n%s\n' "${h[1]}" "${h[0]}" >> "$STATE/stack"; }
pop() { local t; t=$(tail -n 1 "$STATE/stack" 2>/dev/null) || true; [ -n "$t" ] && sed -i '$d' "$STATE/stack"; echo "$t"; }
# next_batch: a dry run only peeks at the top batch; a live run pops it
next_batch() { if [ "$dry" = 1 ]; then tail -n 1 "$STATE/stack" 2>/dev/null || true; else pop; fi; }
# requeue "PRS": put a batch back on top, so a failed fold or an abandoned train is not lost
requeue() { printf '%s\n' "$1" >> "$STATE/stack"; }
# still_ok PR HEAD LABELS: 0 when the PR may be batched (not held, no culprit at this head)
still_ok() { held "$1" "$3" && return 1; grep -qx "$1 $2" "$STATE/culprits" 2>/dev/null && return 1; return 0; }
say() { printf '%s | mq-train | %s\n' "$(date -u +%Y-%m-%dT%H:%MZ)" "$1" >> "$INBOX"; }  # bashrs disable-line=DET002  (log timestamp only; never names an artifact)
hashes() { printf "#%s " $1 | sed "s/ $//"; } # "1 2" -> "#1 #2"

if [ "${1:-}" = --paths ]; then echo "$STATE $INBOX"; exit 0; fi
if [ "${1:-}" = --self-test ]; then
  fail=0; eq() { [ "$2" = "$3" ] || { echo "FAIL $1: got '$2' want '$3'"; fail=1; }; }
  eq 'feeder does not clobber train paths' "$(MQ_TRAIN_STATE=/probe/s MQ_TRAIN_INBOX=/probe/i bash "$0" --paths)" '/probe/s /probe/i'
  eq 'plan caps at N' "$(plan 2 '7 9 11')" '7 9'
  eq 'plan drops junk' "$(plan 4 '7 x 9')" '7 9'
  eq 'plan empty' "$(plan 4 '')" ''
  eq 'bisect even' "$(bisect '1 2 3 4' | paste -sd/ -)" '1 2/3 4'
  eq 'bisect odd: ceil first' "$(bisect '1 2 3' | paste -sd/ -)" '1 2/3'
  eq 'bisect pair' "$(bisect '5 6' | paste -sd/ -)" '5/6'
  eq 'bisect one is the culprit' "$(bisect '5')" 'CULPRIT 5'
  eq 'bisect empty' "$(bisect '')" ''
  T=$'\t'
  eq 'all required success' "$(verdict "ci / gate${T}success"$'\n'"gate${T}success"$'\n'"workspace-test${T}success")" GREEN
  eq 'one required failed' "$(verdict "ci / gate${T}success"$'\n'"gate${T}failure"$'\n'"workspace-test${T}success")" RED
  eq 'cancelled is red' "$(verdict "ci / gate${T}cancelled")" RED
  eq 'missing required is pending' "$(verdict "ci / gate${T}success"$'\n'"gate${T}success")" PENDING
  eq 'running is pending' "$(verdict "ci / gate${T}"$'\n'"gate${T}success"$'\n'"workspace-test${T}success")" PENDING
  eq 'non-required failure ignored' "$(verdict "ci / gate${T}success"$'\n'"gate${T}success"$'\n'"workspace-test${T}success"$'\n'"lab${T}failure")" GREEN
  eq 'a name is matched whole' "$(verdict "xgate${T}success"$'\n'"ci / gate${T}success"$'\n'"workspace-test${T}success")" PENDING
  eq 'a rerun success after a failure stays red' "$(verdict "gate${T}failure"$'\n'"gate${T}success")" RED
  eq 'empty is pending' "$(verdict '')" PENDING
  held 5 $'x\nhold' || { echo "FAIL hold label"; fail=1; }
  held 5 'holder' && { echo "FAIL label matched whole"; fail=1; }
  MQ_TRAIN_HELD='4242 15' held 5 '' && { echo "FAIL 5 is not 15"; fail=1; }
  MQ_TRAIN_HELD='4242 5' held 5 '' || { echo "FAIL held list"; fail=1; }
  STATE=$(mktemp -d "${TMPDIR:-/tmp}/mqt.XXXXXX") || exit 2
  echo '9' > "$STATE/stack"; push_halves '1 2 3'
  eq 'red batch: first half on top' "$(pop)" '1 2'
  eq 'then the second half' "$(pop)" '3'
  eq 'then the older batch' "$(pop)" '9'
  eq 'hashes' "$(hashes '1 2')" '#1 #2'
  eq 'empty stack pops nothing' "$(pop)" ''
  push_halves '7'; eq 'a culprit is not re-stacked' "$(cat "$STATE/stack")" ''
  echo '9' > "$STATE/stack"; dry=1
  eq 'dry-run peeks the batch' "$(next_batch)" '9'
  eq 'dry-run keeps the stack' "$(cat "$STATE/stack")" '9'
  dry=0; eq 'live pops the batch' "$(next_batch)" '9'
  eq 'live empties the stack' "$(cat "$STATE/stack")" ''
  requeue '4 5'; eq 'a failed fold is requeued' "$(next_batch)" '4 5'
  printf '6 abc\n' > "$STATE/culprits"
  still_ok 6 abc '' && { echo "FAIL culprit at this head is re-tested"; fail=1; }
  still_ok 7 abc $'x\nhold' && { echo "FAIL held PR is re-tested"; fail=1; }
  still_ok 7 abc '' || { echo "FAIL eligible PR refused"; fail=1; }
  [ "$fail" -eq 0 ] && echo "ok: self-test"; exit "$fail"
fi
[ "${1:-}" = --dry-run ] && dry=1 || dry=0
mkdir -p "$STATE" || exit 2
[ -e "$STATE/disabled" ] && exit 0
cur=$(gh pr list -R "$REPO" --state open --json number,headRefName,headRefOid,body --jq '[.[]|select(.headRefName|startswith("mq-train/"))][0] // empty' 2>/dev/null) || exit 2
if [ -n "$cur" ]; then
  tp=$(jq -r .number <<<"$cur"); th=$(jq -r .headRefOid <<<"$cur")
  batch=$(jq -r .body <<<"$cur" | sed -n 's/^Batch-of: #//p' | paste -sd' ' -)
  checks=$(gh api "repos/$REPO/commits/$th/check-runs" --paginate --jq '.check_runs[]|[.name,(.conclusion // "")]|@tsv' 2>/dev/null) || exit 2
  v=$(verdict "$checks")
  case "$v" in
    PENDING) exit 0 ;;
    GREEN) grep -qxF "$tp" "$STATE/reported" 2>/dev/null || { say "GREEN train #$tp @${th:0:10}: batch $(hashes "$batch") tested as one run; arbiter-cop merges"; echo "$tp" >> "$STATE/reported"; } ; exit 0 ;;
  esac
  [ "$dry" = 1 ] && { echo "would close red train #$tp and bisect '$batch'"; exit 0; }
  gh pr close "$tp" -R "$REPO" --comment "mq-train: RED at ${th:0:10}; bisecting $(hashes "$batch")" > /dev/null || exit 2
  c=$(bisect "$batch" | sed -n 's/^CULPRIT //p')
  if [ -n "$c" ]; then
    h=$(gh pr view "$c" -R "$REPO" --json headRefOid --jq .headRefOid 2>/dev/null || true)
    echo "$c $h" >> "$STATE/culprits"; say "RED train #$tp: culprit #$c at ${h:0:10}; skipped until a new push"
  else push_halves "$batch"; say "RED train #$tp: bisecting $(hashes "$batch")"; fi
  exit 0
fi
batch=$(next_batch)
if [ -n "$batch" ] && [ "$dry" = 0 ]; then # a stacked batch is re-checked at its current heads before it is tested
  kept=""
  for pr in $batch; do
    meta=$(gh pr view "$pr" -R "$REPO" --json headRefOid,labels --jq '.headRefOid, (.labels[].name)' 2>/dev/null) || continue
    head=$(head -n 1 <<<"$meta"); labels=$(tail -n +2 <<<"$meta")
    still_ok "$pr" "$head" "$labels" || continue
    needs_seats "$pr" "$head" > /dev/null && continue
    kept="$kept $pr"
  done
  batch=$(plan "$N" "$kept")
fi
if [ -z "$batch" ]; then
  json=$(gh api graphql -f query="$Q" -f o="${REPO%/*}" -f n="${REPO#*/}" 2>/dev/null) || exit 2
  ok=""
  for pr in $(pick "$json" | grep -E '^[0-9]+$'); do
    meta=$(gh pr view "$pr" -R "$REPO" --json headRefOid,labels --jq '.headRefOid, (.labels[].name)' 2>/dev/null) || continue
    head=$(head -n 1 <<<"$meta"); labels=$(tail -n +2 <<<"$meta")
    still_ok "$pr" "$head" "$labels" || continue
    needs_seats "$pr" "$head" > /dev/null && continue
    ok="$ok $pr"; [ "$(wc -w <<<"$ok")" -ge "$N" ] && break
  done
  batch=$(plan "$N" "$ok")
fi
[ -n "$batch" ] || exit 0
[ "$dry" = 1 ] && { echo "would test batch: $batch"; exit 0; }
id="$(date -u +%Y%m%dT%H%M%SZ)"; wt="$STATE/wt"; refs=""  # bashrs disable-line=DET002  (uniqueness of the train branch name, per .bashrsignore DET002 rationale)
[ -d "$wt" ] || git -C "$HERE/.." worktree add -q --detach "$wt" origin/main || exit 2
git -C "$wt" fetch -q origin main || exit 2
for pr in $batch; do git -C "$wt" fetch -q origin "pull/$pr/head:mq-src/$pr-$id" && refs="$refs mq-src/$pr-$id"; done
git -C "$wt" checkout -q -b "mq-train/$id" origin/main || exit 2
# shellcheck disable=SC2086
out=$(cd "$wt" && bash scripts/batch_fold.sh --regen $refs 2>&1); rc=$?
folded=$(sed -n 's/^folded mq-src\/\([0-9]*\)-.*/\1/p' <<<"$out" | paste -sd' ' -)
[ "$rc" -le 1 ] && [ -n "$folded" ] || { requeue "$batch"; say "batch '$batch' did not fold (rc=$rc), requeued: $(tail -n 1 <<<"$out" | cut -c1-120)"; exit 0; }
git -C "$wt" push -q -u origin "mq-train/$id" || exit 2
body="MQ4 batch train (CRUSH item 3, #7638): these PRs, folded onto main and tested as one CI run. Do not merge by hand; arbiter-cop merges a green batch."$'\n\n'"$(printf 'Batch-of: #%s\n' $folded)"$'\n\n'"🤖 Generated with [Claude Code](https://claude.com/claude-code)"
gh pr create -R "$REPO" --base main --head "mq-train/$id" --title "mq-train: batch $(hashes "$folded")" --body "$body" > /dev/null || exit 2
say "train mq-train/$id opened for $(hashes "$folded")$([ "$rc" = 1 ] && echo "; conflicts left out: $(grep -c '^SKIP' <<<"$out")")"
