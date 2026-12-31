#!/usr/bin/env bash
# stranger-proof.sh — evidence that a stranger can get useful work out of `apr`.
#
# The proof is deliberately NOT a source-tree test, a CI receipt, or a benchmark
# against an insider-pinned comparator. It runs against an installed `apr` binary,
# offline, on a checked-in 34 KiB toy model (`tests/fixtures/stranger/tiny-qwen4.gguf`),
# and checks that a new user can:
#   1. run the binary and see its version
#   2. read its capability registry
#   3. enumerate devices without crashing
#   4. inspect and validate a model
#   5. run deterministic CPU inference and get the pinned tokens
#   6. start the HTTP server and complete an OpenAI-compatible request
#
# What it is NOT: a claim that this model is intelligent. Its 34 KiB of made-up
# weights are a smoke fixture; the point is that the pipeline works for a stranger.
#
# Usage:
#   scripts/stranger-proof.sh [--apr PATH] [--receipt FILE]
#   scripts/stranger-proof.sh --self-test
#
# Exit: 0 = pass · 1 = a proof step failed · 2 = setup/usage error
# Requirements: bash, curl, sha256sum or shasum.
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FIXTURE="$ROOT/tests/fixtures/stranger/tiny-qwen4.gguf"
FIXTURE_SHA="3c73bc6955b80a551975bc4654f2c1dc7939e07703b6ab6767af05bb853dc6fe"
EXPECTED_TOKENS='"tokens":[4,11,9,7]'

usage() {
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
}

JSON_ESCAPE() {
  tr -d '\000-\010\013-\037' | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | awk 'BEGIN{ORS=""} {gsub(/\t/,"\\t"); if (NR>1) print "\\n"; print}'
}

die_setup() {
  printf 'stranger-proof: %s\n' "$1" >&2
  exit 2
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    die_setup "neither sha256sum nor shasum is available"
  fi
}

APR_ARG=""
RECEIPT=""
SELF_TEST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --apr)
      [ $# -ge 2 ] || die_setup "--apr needs a path"
      APR_ARG="$2"; shift 2 ;;
    --apr=*) APR_ARG="${1#--apr=}"; shift ;;
    --receipt)
      [ $# -ge 2 ] || die_setup "--receipt needs a path"
      RECEIPT="$2"; shift 2 ;;
    --receipt=*) RECEIPT="${1#--receipt=}"; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die_setup "unknown argument: $1" ;;
  esac
done

APR_BIN="${APR_ARG:-${APR_BIN:-}}"
if [ -z "$APR_BIN" ]; then
  APR_BIN=$(command -v apr 2>/dev/null || true)
fi
if [ -z "$APR_BIN" ] || [ ! -x "$APR_BIN" ]; then
  die_setup "no apr binary found. Install with 'cargo install aprender' or the installer, or pass --apr PATH"
fi
APR_BIN=$(cd "$(dirname "$APR_BIN")" 2>/dev/null && pwd)/$(basename "$APR_BIN") \
  || die_setup "apr path is not executable: ${APR_ARG:-$APR_BIN}"
[ -x "$APR_BIN" ] || die_setup "apr path is not executable: ${APR_ARG:-$APR_BIN}"

# Prove the proof can fail: same script, a forged `apr` that returns wrong tokens.
if [ "$SELF_TEST" -eq 1 ]; then
  command -v curl >/dev/null 2>&1 || die_setup "self-test needs curl"
  st=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/apr-stranger-selftest.XXXXXX") || die_setup "mktemp failed"
  cleanup_st() {
    if [ -n "${st:-}" ] && [ "$st" != "/" ]; then
      rm -rf -- "${st:?}"
    fi
  }
  trap cleanup_st EXIT
  fake="$st/apr"
  apr_q=$(printf '%q' "$APR_BIN")
  {
    printf '#!/usr/bin/env bash\n'
    printf 'if [ "${1:-}" = "run" ]; then\n'
    printf '  printf %s\n' "'"'{"tokens":[0,0,0,0],"completion_tokens":4,"status":"ok","backend":{"ran":"cpu"},"tok_per_sec":0}\n'"'"
    printf '  exit 0\n'
    printf 'fi\n'
    printf 'exec %s "$@"\n' "$apr_q"
  } > "$fake"
  chmod +x "$fake"
  if bash "${BASH_SOURCE[0]}" --apr "$fake" --receipt "$st/receipt.json" >"$st/out.txt" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  if [ "$rc" -ne 0 ] && grep -q '"verdict": "fail"' "$st/receipt.json" 2>/dev/null && grep -Eq 'FAIL[[:space:]]+infer' "$st/out.txt"; then
    printf 'PASS  self-test: forged wrong-token apr was rejected (rc=%s)\n' "$rc"
    exit 0
  fi
  printf 'FAIL  self-test: the proof accepted a forged apr (rc=%s)\n' "$rc" >&2
  sed 's/^/  /' "$st/out.txt" >&2 || true
  exit 1
fi

[ -f "$FIXTURE" ] || die_setup "fixture missing: $FIXTURE"
command -v curl >/dev/null 2>&1 || die_setup "curl is required for the HTTP proof step"

TMP=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/apr-stranger-proof.XXXXXX") || die_setup "mktemp failed"
SERVE_PID=""
cleanup() {
  if [ -n "$SERVE_PID" ]; then
    kill "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
  fi
  if [ -n "${TMP:-}" ] && [ "$TMP" != "/" ]; then
    rm -rf -- "${TMP:?}"
  fi
}
trap cleanup EXIT

NAMES=()
STATUSES=()
DETAILS=()
OVERALL=0

record() { # name status detail
  NAMES+=("$1")
  STATUSES+=("$2")
  DETAILS+=("$3")
  printf '%-4s %-14s %s\n' "$2" "$1" "$3"
}

pass() { record "$1" PASS "$2"; }
fail() { record "$1" FAIL "$2"; OVERALL=1; }

# 1. version
if "$APR_BIN" --version >"$TMP/version.txt" 2>&1; then
  VERSION=$(head -n 1 "$TMP/version.txt" | tr -d '\r')
else
  VERSION=""
fi
if printf '%s' "$VERSION" | grep -Eq '^apr [0-9]+\.[0-9]+\.[0-9]+'; then
  pass version "$VERSION"
else
  fail version "apr --version did not print an apr semver: ${VERSION:-<empty>}"
fi

# 2. capability
if "$APR_BIN" capability --offline --json >"$TMP/capability.json" 2>"$TMP/capability.err"; then
  OPS=$(grep -c '"op":' "$TMP/capability.json" 2>/dev/null || true)
  if [ "${OPS:-0}" -gt 0 ]; then
    pass capability "offline registry parsed, ${OPS} ops"
  else
    fail capability "capability JSON had no ops"
  fi
else
  fail capability "$(tail -n 1 "$TMP/capability.err" 2>/dev/null)"
fi

# 3. devices
if "$APR_BIN" devices --offline --json >"$TMP/devices.json" 2>"$TMP/devices.err"; then
  FLAT=$(tr -d '[:space:]' <"$TMP/devices.json" 2>/dev/null || true)
  if printf '%s' "$FLAT" | grep -Fq '"schema":"apr-devices-v1"' && printf '%s' "$FLAT" | grep -Fq '"kind":"cpu"'; then
    pass devices "apr-devices-v1 with a CPU entry"
  else
    fail devices "devices JSON missing schema or CPU entry"
  fi
else
  fail devices "$(tail -n 1 "$TMP/devices.err" 2>/dev/null)"
fi

# 4. fixture integrity (so a swapped fixture cannot fake the proof)
ACTUAL_SHA=$(sha256_file "$FIXTURE")
if [ "$ACTUAL_SHA" = "$FIXTURE_SHA" ]; then
  pass fixture "sha256 ${ACTUAL_SHA}"
else
  fail fixture "sha256 ${ACTUAL_SHA} != pinned ${FIXTURE_SHA}"
fi

# 5. inspect
if "$APR_BIN" inspect "$FIXTURE" --offline --json >"$TMP/inspect.json" 2>"$TMP/inspect.err"; then
  FLAT=$(tr -d '[:space:]' <"$TMP/inspect.json" 2>/dev/null || true)
  if printf '%s' "$FLAT" | grep -Fq '"format":"GGUF"' \
    && printf '%s' "$FLAT" | grep -Fq '"architecture":"qwen4exp"' \
    && printf '%s' "$FLAT" | grep -Fq '"total_params":6360' \
    && printf '%s' "$FLAT" | grep -Fq '"tensor_count":50'; then
    pass inspect "GGUF qwen4exp, 6360 params, 50 tensors"
  else
    fail inspect "inspect JSON did not match the pinned fixture"
  fi
else
  fail inspect "$(tail -n 1 "$TMP/inspect.err" 2>/dev/null)"
fi

# 6. validate
if "$APR_BIN" validate "$FIXTURE" --offline --json >"$TMP/validate.json" 2>"$TMP/validate.err"; then
  FLAT=$(tr -d '[:space:]' <"$TMP/validate.json" 2>/dev/null || true)
  if printf '%s' "$FLAT" | grep -Fq '"total_tensors":50' \
    && printf '%s' "$FLAT" | grep -Fq '"failed_tensors":0'; then
    pass validate "50/50 tensors pass integrity validation"
  else
    fail validate "validate JSON did not report 50 tensors and 0 failures"
  fi
else
  fail validate "$(tail -n 1 "$TMP/validate.err" 2>/dev/null)"
fi

# 7. deterministic offline inference (the actual product)
if "$APR_BIN" run "$FIXTURE" --prompt Hi --max-tokens 4 --json --offline >"$TMP/run.json" 2>"$TMP/run.err"; then
  FLAT=$(tr -d '[:space:]' <"$TMP/run.json" 2>/dev/null || true)
  TOK_S=$(sed -n 's/.*"tok_per_sec":\([^,}]*\).*/\1/p' <<<"$FLAT")
  if printf '%s' "$FLAT" | grep -Fq "$EXPECTED_TOKENS" \
    && printf '%s' "$FLAT" | grep -Fq '"completion_tokens":4' \
    && printf '%s' "$FLAT" | grep -Fq '"status":"ok"' \
    && printf '%s' "$FLAT" | grep -Fq '"ran":"cpu"'; then
    pass infer "tokens=[4,11,9,7] on CPU, ${TOK_S:-?} tok/s"
  else
    fail infer "run JSON did not match the pinned deterministic answer"
  fi
else
  fail infer "$(tail -n 1 "$TMP/run.err" 2>/dev/null)"
fi

# 8. HTTP server: OpenAI-compatible completion over a real socket
SERVE_OK=0
SERVE_DETAIL=""
command -v curl >/dev/null 2>&1 || fail serve "curl missing"
if command -v curl >/dev/null 2>&1; then
  for attempt in 1 2 3 4 5; do
    PORT=$((20000 + RANDOM % 30000))
    "$APR_BIN" serve run "$FIXTURE" --port "$PORT" --host 127.0.0.1 --no-gpu --offline >"$TMP/serve.log" 2>&1 &
    SERVE_PID=$!
    READY=0
    for _ in $(seq 1 100); do
      kill -0 "$SERVE_PID" 2>/dev/null || break
      if curl -sf "http://127.0.0.1:$PORT/health" >"$TMP/health.json" 2>/dev/null; then
        READY=1
        break
      fi
      sleep 0.1
    done
    if [ "$READY" -eq 1 ]; then
      CODE=$(curl -sS -o "$TMP/completion.json" -w '%{http_code}' \
        -X POST "http://127.0.0.1:$PORT/v1/completions" \
        -H 'content-type: application/json' \
        -d '{"model":"tiny-qwen4","prompt":"Hi","max_tokens":4,"temperature":0}' 2>"$TMP/curl.err" || true)
      [ -n "$CODE" ] || CODE=000
      kill "$SERVE_PID" 2>/dev/null || true
      wait "$SERVE_PID" 2>/dev/null || true
      SERVE_PID=""
      FLAT=$(tr -d '[:space:]' <"$TMP/completion.json" 2>/dev/null || true)
      if [ "$CODE" = "200" ] \
        && printf '%s' "$FLAT" | grep -Fq '"text":"</think>\u0006\u0004\u0002"' \
        && printf '%s' "$FLAT" | grep -Fq '"usage":{"prompt_tokens":2,"completion_tokens":4,"total_tokens":6}'; then
        SERVE_OK=1
        SERVE_DETAIL="HTTP 200 /v1/completions on 127.0.0.1:${PORT}, 4 completion tokens"
        break
      fi
      SERVE_DETAIL="port ${PORT}: health=${READY} HTTP ${CODE}"
    else
      kill "$SERVE_PID" 2>/dev/null || true
      wait "$SERVE_PID" 2>/dev/null || true
      SERVE_PID=""
      SERVE_DETAIL="server did not become healthy (attempt ${attempt})"
    fi
  done
fi
if [ "$SERVE_OK" -eq 1 ]; then
  pass serve "$SERVE_DETAIL"
else
  [ -n "$SERVE_DETAIL" ] || SERVE_DETAIL="server proof did not run"
  fail serve "$SERVE_DETAIL"
fi

# receipt
if [ -n "$RECEIPT" ]; then
  mkdir -p "$(dirname "$RECEIPT")" 2>/dev/null || true
  GENERATED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  VERDICT=$([ "$OVERALL" -eq 0 ] && printf pass || printf fail)
  {
    printf '{\n'
    printf '  "schema": "apr-stranger-proof-v1",\n'
    printf '  "generated_at_utc": "%s",\n' "$GENERATED"
    printf '  "apr_bin": "%s",\n' "$(basename "$APR_BIN" | JSON_ESCAPE)"
    printf '  "apr_version": "%s",\n' "$(printf '%s' "$VERSION" | JSON_ESCAPE)"
    printf '  "host": "%s %s",\n' "$(uname -s | JSON_ESCAPE)" "$(uname -m | JSON_ESCAPE)"
    printf '  "fixture": "tests/fixtures/stranger/tiny-qwen4.gguf",\n'
    printf '  "fixture_sha256": "%s",\n' "$ACTUAL_SHA"
    printf '  "steps": [\n'
    for i in "${!NAMES[@]}"; do
      printf '    {"name": "%s", "status": "%s", "detail": "%s"}' \
        "$(printf '%s' "${NAMES["$i"]}" | JSON_ESCAPE)" \
        "$(printf '%s' "${STATUSES["$i"]}" | JSON_ESCAPE)" \
        "$(printf '%s' "${DETAILS["$i"]}" | JSON_ESCAPE)"
      if [ "$i" -lt $(( ${#NAMES[@]} - 1 )) ]; then printf ','; fi
      printf '\n'
    done
    printf '  ],\n'
    printf '  "verdict": "%s"\n' "$VERDICT"
    printf '}\n'
  } >"$RECEIPT"
  printf '\nreceipt: %s\n' "$RECEIPT"
fi

if [ "$OVERALL" -eq 0 ]; then
  printf '\nPASS  stranger proof: %s\n' "${VERSION:-apr }"
else
  printf '\nFAIL  stranger proof: one or more steps failed\n'
fi
exit "$OVERALL"
