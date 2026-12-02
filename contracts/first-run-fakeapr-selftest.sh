#!/usr/bin/env bash
# Fake-binary check for contracts/first-run-ux-v1.yaml row U-05 (F-FR-U00-006).
# A crashing `apr run` whose stderr mentions "cpu" must NOT pass the row: the
# row's pipeline status must come from apr, not from grep. Exit 0 when the row is
# RED on the crash; exit 1 when the row passes a failed run.
here="$(cd "$(dirname "$0")" && pwd)"
yaml="$here/first-run-ux-v1.yaml"
body="$(awk -v id="F-FR-U00-006" '
  $0 == "- id: " id { f = 1; next }
  f && /^- id: /     { exit }
  f && /^  test: \|-$/ { t = 1; next }
  t && /^  [^ ]/      { exit }
  t && /^    /       { sub(/^    /, ""); print; next }
  t && /^$/           { print ""; next }
' "$yaml")"
[ -n "$body" ] || { echo "NOT RUN: no test body for F-FR-U00-006" >&2; exit 75; }

fake="$(mktemp -d)"
printf '#!/usr/bin/env bash\necho "panic: cpu allocator failed" >&2\nexit 1\n' > "$fake/apr"
chmod +x "$fake/apr"
PATH="$fake:$PATH" bash -c "$body" >/dev/null 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then
  echo "F-FR-U00-006 PASSED a crashing apr run: the pipeline hides apr's exit status" >&2
  exit 1
fi
echo "F-FR-U00-006 RED on a crashing apr run (exit $rc), as required"
exit 0
