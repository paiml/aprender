#!/usr/bin/env bash
# check_readme_numeric_claims.sh — README.md states no "number + countable noun".
#
# FALSIFY-README-003. The README used to carry counts (crates, contracts, commands,
# chapters, examples) and an inventory that dispositioned each one. The counts were
# removed from the page, so the rule is now the simple one: a line that states a
# count is RED. There is no inventory and no exemption.
#
# This is the plain-text form of the rule. `check_readme_claims.sh --claim no_counts`
# catches the bold and generated-block forms; this one catches "86 crates" written
# with no markup, inside or outside a fence. Fenced lines are scanned on purpose: a
# fence-skip once hid two wrong counts in a directory-tree diagram.
#
# ANTI-VACUITY. "Found nothing" is only a pass if the enumerator can find something.
# Every enforcing run first plants a count in a scratch string and requires the
# enumerator to report it; a pattern that matches nothing fails there, by name.
#
#   bash scripts/check_readme_numeric_claims.sh              # enforce
#   bash scripts/check_readme_numeric_claims.sh --list       # print the count lines
#   bash scripts/check_readme_numeric_claims.sh --self-test  # the case table
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
README="${README_PATH:-$REPO_ROOT/README.md}"

# The countable nouns a claim can be about. Deliberately a closed list: an open one
# ("any word after a number") turns every version string and byte count into a claim
# and the gate becomes noise that gets switched off.
NOUNS='workspace crates|workspace crate|crates|crate|directories|directory|provable contracts|provable contract|contracts|contract|CLI commands|CLI command|commands|command|chapters|chapter|worked examples|worked example|examples|example|recipes|recipe|rungs|rung|model rungs|model rung|subcommands|subcommand'

# A count: number (optionally bold, `1,400+`), up to two plain words ("86 monorepo crates"),
# then a noun (case-insensitive, optionally bold); OR a table cell pair `| Crates | 86 |`.
WRAP_OPEN='(\*\*\*|\*\*|\*|__|<[a-z]+>|`|_|\[)?'
WRAP_CLOSE='(\*\*\*|\*\*|\*|__|</[a-z]+>|`|_|\])?'
COUNT_RE="~?${WRAP_OPEN}[0-9][0-9,]*\+?${WRAP_CLOSE}(:[ ]|[ "$'\t'"-]|"$'\xc2\xa0'")(${WRAP_OPEN}[A-Za-z-]+${WRAP_CLOSE} ){0,2}${WRAP_OPEN}(${NOUNS})${WRAP_CLOSE}([^A-Za-z0-9]|$)|\|[ ]*${WRAP_OPEN}(${NOUNS})${WRAP_CLOSE}[ ]*\|[ ]*~?${WRAP_OPEN}[0-9]"

# Emit "line<TAB>text" for every line of stdin that states a count.
enumerate_claims() {
  grep -niE "${COUNT_RE}" | sed -E 's/^([0-9]+):/\1\t/'
}

mode=enforce
for a in "${@:-}"; do
  case "$a" in
    --list) mode=list ;;
    --self-test) mode=selftest ;;
    "") ;;
    *) echo "unknown arg: $a" >&2; exit 2 ;;
  esac
done

if [[ "$mode" = selftest ]]; then
  TD=$(mktemp -d)
  # SEC011: the delete is guarded — an empty or non-temp TD is left alone. Same idiom
  # as scripts/dogfood.sh::_rm_worklog; an unguarded `rm -rf "$VAR"` in a trap is one
  # typo away from deleting the tree it was meant to clean up after.
  _rm_td() {
    local v="${TD:-}"
    case "$v" in /tmp/?*|"${TMPDIR:-/tmp}"/?*|/var/folders/?*) ;; *) return 0 ;; esac
    [ -n "$v" ] && [ "$v" != "/" ] && rm -rf -- "$v" || :
  }
  trap _rm_td EXIT
  n=0; red=0
  row() { # row <want rc> <label> ; README fixture already written to $TD/README.md
    local want=$1 label=$2 rc=0
    n=$((n + 1))
    env README_PATH="$TD/README.md" bash "$0" >"$TD/out.$n" 2>&1 || rc=$?
    if [ "$rc" = "$want" ]; then printf 'ok    row %-2s rc=%s  %s\n' "$n" "$rc" "$label"
    else printf 'FAIL  row %-2s rc=%s (wanted %s)  %s\n' "$n" "$rc" "$want" "$label"; sed 's/^/        /' "$TD/out.$n"; red=1; fi
  }

  printf '# apr\n\nNo counts here; port 8080 and version 0.75 are not counts.\n' > "$TD/README.md"
  row 0 "a README that states no count: PASS"

  printf '# apr\n\nThis repo has 42 recipes.\n' > "$TD/README.md"
  row 1 "a plain count: RED"

  printf '# apr\n\n| Crates | **86** workspace crates |\n' > "$TD/README.md"
  row 1 "a bold count in a table row: RED"

  # THE FENCE ROW. A number inside a fenced block IS enumerated. If someone
  # reinstates a fence-skip, this row goes green and catches them.
  printf '# apr\n\n```\n999 recipes\n```\n' > "$TD/README.md"
  row 1 "a count INSIDE a fence: RED (fences are scanned, not skipped)"

  planted_forms=(
    "Aprender has 1,400+ provable contracts."
    "an 86-crate monorepo"
    "a 104-subcommand CLI"
    "It has **1,400+** contracts."
    "It has 86 crate."
    "The repo has 86 monorepo crates."
    "86 Crates are in the tree."
    "It has 86 **crates**."
    "| Crates | 86 |"
    "Aprender has 86 different crates."
    "| Crates | ~86 |"
    "| Crates | \`86\` |"
    "<b>86</b> crates"
    "<strong>86</strong> crates"
    "86 _crates_"
    "86 \`crates\`"
    "\`86\` crates"
    "86 [crates](https://x.y)"
    "$(printf 'Aprender has 86\tcrates.')"
    "__86__ crates"
    "It has __1,400+__ contracts."
    "86 __crates__"
    "***86*** crates"
    "*86* crates"
    "<em>86</em> crates"
    "The stack has 86 pure-Rust crates."
    "86 Rust-based crates"
    "The stack has 86 **unique** crates."
    "86 <em>unique</em> crates"
    "The stack has 86: crates in it."
    "$(printf '86\xc2\xa0crates')"
  )
  for planted in "${planted_forms[@]}"; do
    printf '# apr\n\n%s\n' "$planted" > "$TD/README.md"
    row 1 "measured form: $planted"
  done

  cp "$REPO_ROOT/README.md" "$TD/README.md"
  row 0 "the committed README: states no count"

  printf '%s/%s rows\n' "$((n - red))" "$n"
  [ "$red" = 0 ] || exit 1
  exit 0
fi

# ANTI-VACUITY, before any verdict about the README.
if [[ -z "$(printf 'plant: 42 recipes\n' | enumerate_claims || true)" ]]; then
  echo "FAIL FALSIFY-README-003 numeric_claims: the enumerator did not report a planted count ('42 recipes'). It cannot find anything, so an empty result proves nothing. This is a broken check, not a README defect." >&2
  exit 1
fi
if [[ ! -s "$README" ]]; then
  echo "FAIL FALSIFY-README-003 numeric_claims: $README is missing or empty" >&2
  exit 1
fi

claims=$(enumerate_claims < "$README" || true)
if [[ "$mode" = list ]]; then printf '%s\n' "$claims"; exit 0; fi
if [[ -n "$claims" ]]; then
  echo "FAIL FALSIFY-README-003 numeric_claims: README.md states a count. Counts live in the tree, not on the page; remove:" >&2
  printf '%s\n' "$claims" | sed -E 's/^([0-9]+)\t/       L\1: /' >&2
  exit 1
fi
echo "PASS FALSIFY-README-003 numeric_claims: README.md states no counts (enumerator proven on a planted count)"
