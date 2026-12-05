#!/usr/bin/env bash
# apr_embed_probe_test.sh - #7667: the probe's `# apr=` header takes line 1 of `apr --version`
# only; the trailing bare `paiml.com` line must not land as a non-comment TSV row.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
W="$(mktemp -d)"; trap 'rm -rf "${W:?}"' EXIT
printf 'x' > "$W/m.gguf"
printf 'explain\tE001\n' > "$W/table.tsv"
APR_EMBED_PROBE_TABLE="$W/table.tsv" bash scripts/apr_embed_probe.sh "$W/m.gguf" "$W/m.gguf" "$W/out.tsv" > /dev/null
n_hdr=$(grep -c '^# apr=' "$W/out.tsv" || true)
[ "$n_hdr" -eq 1 ] || { echo "FAIL: want one '# apr=' header, got $n_hdr"; exit 1; }
grep -qE '^# apr=.+ model_sha256=' "$W/out.tsv" || { echo "FAIL: '# apr=' header carries no version"; exit 1; }
# The probe must read line 1 of a binary whose --version really ends in the trailer.
. scripts/apr_bin.sh
last=$("$APR" --version | tail -n 1)
[ "$last" = "paiml.com" ] || { echo "FAIL: apr --version does not end with paiml.com: $last"; exit 1; }
if grep -qxF 'paiml.com' "$W/out.tsv"; then echo "FAIL: bare paiml.com row in the TSV"; exit 1; fi
bad=$(grep -vE '^#|^verb	' "$W/out.tsv" | awk -F'\t' 'NF!=3' | wc -l)
[ "$bad" -eq 0 ] || { echo "FAIL: $bad malformed rows"; exit 1; }
echo "apr_embed_probe_test: PASS"
