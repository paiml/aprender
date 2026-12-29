#!/usr/bin/env bash
# check_release_train_version.sh — the case table for release_train_version in
# scripts/release/lib_release_params.sh (#4672, the rule of #4723): the train the nightly measures is
# the lowest open X.Y.Z milestone above the newest final vX.Y.Z tag.
# Every row runs the lib in a child shell under `set -eo pipefail` (as a workflow step does) against a
# fixture repo holding FX_TAGS, with `gh` stubbed on PATH: FX_MS is the open milestones as
# "title number" lines, "down" (no output, rc 1) or "partial" (one page, then rc 1, as a failed
# --paginate does). Then each mutant is applied to a copy of the lib and must turn at least one row
# WRONG; a table that only ever saw the shipped lib is indistinguishable from one that reads nothing.
# Exit 0 = every row as expected and every mutant killed · 1 = a row or a mutant landed wrong.
set -uo pipefail
case "${1:-}" in -h|--help) printf "Usage: %s\n" "$0"; exit 2 ;; esac
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LIB="$HERE/release/lib_release_params.sh"
T=$(mktemp -d) || exit 1
trap 'rm -rf "${T:?}"' EXIT
mkdir -p "$T/bin" "$T/repo"
cat > "$T/bin/gh" <<'STUB'
#!/usr/bin/env bash
case "$FX_MS" in
  down) echo "HTTP 502" >&2; exit 1 ;;
  partial) printf '0.70.2 35\n'; echo "HTTP 502 on page 2" >&2; exit 1 ;;
esac
printf '%b' "$FX_MS"
STUB
chmod +x "$T/bin/gh"
G() { git -C "$T/repo" -c core.hooksPath=/dev/null "$@"; }
G init -q && G -c user.name=t -c user.email=t@t commit -q --allow-empty -m fixture || exit 1

TAGS='v0.69.4 v0.70.0 v0.70.1'          # newest final tag: v0.70.1
# the 09:47Z shape: thirteen open milestones, five at or below the last tag
MS13='0.69.3 30\n0.69.4 31\n0.69.5 32\n0.70.0 33\n0.70.1 34\n0.70.2 35\n0.70.3 36\n0.71.0 37\n0.72.0 38\n0.73.0 39\n0.74.0 40\n0.75.0 41\n0.76.0 42\n'

# run <lib> <tags> <milestones> -> "rc=N out" from a set -eo pipefail child
run() {
  local out rc t
  G tag -l | while IFS= read -r t; do G tag -d "$t" > /dev/null; done
  for t in $2; do G tag "$t"; done
  out=$(PATH="$T/bin:$PATH" FX_MS="$3" bash -c 'set -eo pipefail; . "$1"; release_train_version "$2"' _ "$1" "$T/repo" 2>/dev/null)
  rc=$?
  printf "rc=%s%s" "$rc" "${out:+ $out}"
}
CASES="thirteen_open_picks_the_lowest_above|$TAGS|$MS13|rc=0 0.70.2 35 0.70.1
order_is_semver_not_lexical|$TAGS|0.70.10 50\n0.70.9 51\n|rc=0 0.70.9 51 0.70.1
the_tagged_version_is_not_the_train|$TAGS|0.70.1 34\n|rc=2
nothing_above_is_not_measured|$TAGS|0.69.5 32\n0.70.0 33\n|rc=2
no_open_milestone_is_not_measured|$TAGS||rc=2
non_version_titles_are_ignored|$TAGS|backlog 9\n0.70.2-rc 10\nv0.70.2 11\n0.70.3 36\n|rc=0 0.70.3 36 0.70.1
an_rc_tag_is_not_final|v0.70.1 v0.71.0-rc.1|0.70.2 35\n0.71.0 37\n|rc=0 0.70.2 35 0.70.1
the_newest_tag_is_semver_not_lexical|v0.70.9 v0.70.10|0.70.10 60\n0.70.11 61\n|rc=0 0.70.11 61 0.70.10
an_unprefixed_tag_is_not_a_release|v0.70.1 0.71.0|0.70.2 35\n0.71.1 38\n|rc=0 0.70.2 35 0.70.1
no_final_tag_is_not_measured|v0.1.0-alpha|0.70.2 35\n|rc=2
no_tag_at_all_is_not_measured||0.70.2 35\n|rc=2
milestones_down_is_not_measured|$TAGS|down|rc=2
a_partial_milestone_read_is_not_measured|$TAGS|partial|rc=2
v3_named_milestone_is_parsed|$TAGS|v0.83.1 — Arm Rescue 88\n|rc=0 0.83.1 88 0.70.1
invalid_v3_titles_are_ignored|$TAGS|v0.83.1 — One 81\nv0.83.1 — One Two Three 82\nv0.83.1 — misc work 83\n|rc=2"

table() { # table <lib> -> number of WRONG rows; prints each row
  local lib="$1" wrong=0 name tags ms want got
  while IFS='|' read -r name tags ms want; do
    [ -n "$name" ] || continue
    got=$(run "$lib" "$tags" "$ms")
    if [ "$got" = "$want" ]; then printf '  ok    %-44s %s\n' "$name" "$got"
    else printf '  WRONG %-44s got [%s] want [%s]\n' "$name" "$got" "$want"; wrong=$((wrong + 1)); fi
  done <<< "$CASES"
  return "$wrong"
}

bad=0
table "$LIB" || bad=1
rows=$(grep -c '|' <<< "$CASES")
[ "$rows" -ge 13 ] || { printf 'VACUOUS %s row(s), fewer than the 13 declared\n' "$rows"; bad=1; }

# mutant <name> <sed expression>: applied to a copy of the lib, the table must go WRONG
mutant() {
  local m="$T/m-$1.sh"
  sed "$2" "$LIB" > "$m"
  if cmp -s "$LIB" "$m"; then printf '  INCONCLUSIVE mutant %s changed nothing\n' "$1"; bad=1; return; fi
  bash -n "$m" || { printf "  BROKEN   mutant %s does not parse\n" "$1"; bad=1; return; }
  if table "$m" > /dev/null; then printf '  SURVIVED mutant %s\n' "$1"; bad=1
  else printf "  killed   mutant %s (%s)\n" "$1" "$(table "$m" | grep -m1 -o "WRONG [a-z_]*")"; fi
}
mutant equal-is-above     's/^        \[ "\$t" != "\$last" \] && \[/        [/'
mutant lowest-lexical     's/"\$best" "\$t" | sort -V | head -n 1/"$best" "$t" | sort | head -n 1/'
mutant highest-not-lowest 's/"\$best" "\$t" | sort -V | head -n 1/"$best" "$t" | sort -V | tail -n 1/'
mutant any-title          '/^        t=\$(release_milestone_ver /s/.*/        :/'
mutant rc-tag-is-final    '/^    last=/s/\[0-9\]+\$/[0-9]+/'
mutant unprefixed-tag     "/^    last=/s/tag -l 'v\*'/tag -l/; /^    last=/s/grep -E '\^v/grep -E '^v?/"
mutant newest-tag-lexical '/^    last=/s/sort -V/sort/'
mutant no-tag-is-ok       's/^    \[ -n "\$last" \] || {/    true || {/'
mutant read-failure-ok    '/^        || { printf .release: reading/s/|| {/|| true || {/'
mutant empty-is-a-train   's/^    \[ -n "\$best" \] || {/    true || {/'

[ "$bad" = 0 ] && printf 'PASS  %s row(s) and every mutant killed: the train is the lowest open X.Y.Z milestone above the newest final vX.Y.Z tag, else NOT_MEASURED (#4672)\n' "$rows"
exit "$bad"
