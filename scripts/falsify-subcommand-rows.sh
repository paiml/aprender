#!/usr/bin/env bash
# falsify-subcommand-rows.sh — proves scripts/subcommand-rows.awk reads the verb
# rows of a GROUPED `apr --help` (U-08, aprender#7485). The grouped template
# prints unindented headings ("Models:", "Lint checks:") inside the Commands
# block; a parser that ends the block on any letter-initial line returns none
# of the verbs under the first heading. Mutants prove the fixture bites.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
AWK_PROG="${AWK_PROG:-scripts/subcommand-rows.awk}"
T=$(mktemp -d); trap 'rm -rf -- "${T:?}"' EXIT
PASS=0; FAIL=0

cat > "$T/grouped.txt" <<'EOS'
apr - test binary

Usage: apr [OPTIONS] <COMMAND>

Commands:
Models:
  import        Import a model
  serve         Serve models over HTTP
Lint checks:
  check-lint    Lint a checkpoint
  data-lint     Lint a dataset
Other:
  help          Print this message

Options:
  -h, --help  Print help
EOS

cat > "$T/flat.txt" <<'EOS'
Usage: apr [OPTIONS] <COMMAND>

Commands:
  import  Import a model
  serve   Serve models over HTTP

Options:
  -h, --help  Print help
EOS

rows() { LC_ALL=C awk -f "$AWK_PROG" "$1" 2>/dev/null | cut -f1 | LC_ALL=C sort -u | tr '\n' ' '; }
check() { # NAME GOT WANT
  if [ "$2" = "$3" ]; then PASS=$((PASS+1)); printf '  ok   %s\n' "$1"
  else FAIL=$((FAIL+1)); printf '  FAIL %s (got [%s] want [%s])\n' "$1" "$2" "$3"; fi
}

WANT_GROUPED="check-lint data-lint help import serve "
check "grouped help: every verb under every heading is listed" \
  "$(rows "$T/grouped.txt")" "$WANT_GROUPED"
check "flat help: verbs still listed" "$(rows "$T/flat.txt")" "import serve "

# mutant: the pre-fix rule (any letter-initial line ends the block) must fail
# the grouped fixture, else the fixture proves nothing.
OLD=$T/old.awk
cat > "$OLD" <<'EOS'
/^[Cc]ommands:/ { inb=1; next }
/^[A-Za-z]/     { inb=0 }
inb && /^  [a-z][a-z0-9._-]*([[:space:]]|$)/ { print $1 "\t" $0 }
EOS
GOT=$(LC_ALL=C awk -f "$OLD" "$T/grouped.txt" | cut -f1 | LC_ALL=C sort -u | tr '\n' ' ')
if [ "$GOT" != "$WANT_GROUPED" ]; then PASS=$((PASS+1)); echo "  ok   mutant pre-fix rule is caught (got [$GOT])"
else FAIL=$((FAIL+1)); echo "  FAIL mutant pre-fix rule survives (got [$GOT])"; fi

echo "subcommand-rows falsifier: $PASS ok, $FAIL failed"
[ "$FAIL" -eq 0 ]
