#!/usr/bin/env bash
# apr_embed_probe_test.sh - #7667: the probe's `# apr=` header takes line 1 of `apr --version`
# only; the trailing bare `paiml.com` line must not land as a non-comment TSV row.
set -euo pipefail
SELF="$(readlink -f "${BASH_SOURCE[0]}")"

# check_rows FILE: FILE must hold at least one data row, and every data row must have 3 fields.
# One awk counts both, so zero matches cannot make a pipeline fail under pipefail.
check_rows() {
    local rows bad
    read -r rows bad < <(awk -F'\t' '/^#/ || /^verb\t/ {next} {r++; if (NF != 3) b++} END {print r + 0, b + 0}' "$1")
    [ "$rows" -gt 0 ] || { echo "FAIL: no data rows in $1"; exit 1; }
    [ "$bad" -eq 0 ] || { echo "FAIL: $bad malformed rows in $1"; exit 1; }
}

if [ "${1:-}" = "--check" ]; then
    [ -n "${2:-}" ] || { echo "usage: $0 --check FILE"; exit 2; }
    check_rows "$2"
    echo "apr_embed_probe_check: PASS"
    exit 0
fi

cd "$(dirname "${SELF}")/../.."
W="$(mktemp -d)"; trap 'rm -rf "${W:?}"' EXIT

# A header-only table must fail loudly, with its message, not abort silently.
printf '# apr=x model_sha256=y timeout_s=120\nverb\texit\tfirst_line\n' > "$W/hdr.tsv"
if bash "${SELF}" --check "$W/hdr.tsv" > "$W/hdr.out" 2>&1; then
    echo "FAIL: header-only table passed"; exit 1
fi
grep -qx 'FAIL: no data rows in '"$W"'/hdr.tsv' "$W/hdr.out" || { echo "FAIL: header-only table not named: $(cat "$W/hdr.out")"; exit 1; }

printf 'x' > "$W/m.gguf"
printf 'explain\tE001\n' > "$W/table.tsv"
APR_EMBED_PROBE_TABLE="$W/table.tsv" bash scripts/apr_embed_probe.sh "$W/m.gguf" "$W/m.gguf" "$W/out.tsv" > /dev/null || { echo "FAIL: probe run failed"; exit 1; }
n_hdr=$(grep -c '^# apr=' "$W/out.tsv" || true)
[ "$n_hdr" -eq 1 ] || { echo "FAIL: want one '# apr=' header, got $n_hdr"; exit 1; }
grep -qE '^# apr=.+ model_sha256=' "$W/out.tsv" || { echo "FAIL: '# apr=' header carries no version"; exit 1; }
# The probe must read line 1 of a binary whose --version really ends in the trailer.
. scripts/apr_bin.sh
ver="$("$APR" --version 2>/dev/null)" || { echo "FAIL: apr --version exited non-zero"; exit 1; }
last=$(printf '%s\n' "$ver" | tail -n 1)
[ "$last" = "paiml.com" ] || { echo "FAIL: apr --version does not end with paiml.com: $last"; exit 1; }
if grep -qxF 'paiml.com' "$W/out.tsv"; then echo "FAIL: bare paiml.com row in the TSV"; exit 1; fi
check_rows "$W/out.tsv"
echo "apr_embed_probe_test: PASS"
