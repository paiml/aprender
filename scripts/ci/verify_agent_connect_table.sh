#!/usr/bin/env bash
# Verifier for docs/roadmaps/agent-connect-formats-0.81.tsv (EPIC #8991 AG-10).
set -euo pipefail

DEFAULT_TSV="docs/roadmaps/agent-connect-formats-0.81.tsv"
REQUIRED_AGENTS="claude-code codex opencode cline"

verify_file() {
  local target="$1"
  if [[ ! -f "${target}" ]] || [[ ! -s "${target}" ]]; then
    echo "FAIL: missing or empty table: ${target}" >&2
    return 2
  fi
  if [[ -n "$(tail -c 1 "${target}")" ]]; then
    echo "FAIL: missing trailing newline: ${target}" >&2
    return 1
  fi
  if LC_ALL=C grep -q $'\r' "${target}"; then
    echo "FAIL: CRLF line ending in ${target}" >&2
    return 1
  fi

  awk -F'\t' -v req="${REQUIRED_AGENTS}" '
    function valid_date(d,    y, m, day, maxd) {
      if (d !~ /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]$/) return 0
      y = substr(d, 1, 4) + 0; m = substr(d, 6, 2) + 0; day = substr(d, 9, 2) + 0
      if (m < 1 || m > 12 || day < 1) return 0
      maxd = (m == 2) ? ((y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)) ? 29 : 28) : ((m == 4 || m == 6 || m == 9 || m == 11) ? 30 : 31)
      return (day <= maxd)
    }
    BEGIN {
      req_n = split(req, arr, " "); for (i = 1; i <= req_n; i++) need[arr[i]] = 1
      rows = 0; bad = 0; hdr_ok = 0
    }
    NR == 1 {
      if (NF == 9 && $1 == "agent" && $2 == "protocol" && $3 == "config_path" && $4 == "format" && $5 == "key_path" && $6 == "mode" && $7 == "verified_date" && $8 == "source_url" && $9 == "reviewer") {
        hdr_ok = 1
      } else {
        print "FAIL: invalid header" > "/dev/stderr"; bad = 1
      }
      next
    }
    /^[[:space:]]*$/ { next }
    {
      rows++
      if (NF != 9) { print "FAIL: line " NR " expected 9 cols, got " NF > "/dev/stderr"; bad = 1; next }
      for (i = 1; i <= 9; i++) {
        if ($i == "") { print "FAIL: line " NR " empty col " i > "/dev/stderr"; bad = 1 }
        if ($i ~ /^[[:space:]]/ || $i ~ /[[:space:]]$/) { print "FAIL: line " NR " untrimmed col " i > "/dev/stderr"; bad = 1 }
      }
      if (!($1 in need)) { print "FAIL: line " NR " unsupported agent: " $1 > "/dev/stderr"; bad = 1 }
      if ($2 != "anthropic_messages" && $2 != "openai_chat" && $2 != "openai_responses" && $2 != "ollama_chat") {
        print "FAIL: line " NR " invalid protocol: " $2 > "/dev/stderr"; bad = 1
      }
      if ($4 != "json" && $4 != "toml" && $4 != "env") {
        print "FAIL: line " NR " invalid format: " $4 > "/dev/stderr"; bad = 1
      }
      if ($6 != "write" && $6 != "print_steps") {
        print "FAIL: line " NR " invalid mode: " $6 > "/dev/stderr"; bad = 1
      }
      if (!valid_date($7)) {
        print "FAIL: line " NR " invalid verified_date: " $7 > "/dev/stderr"; bad = 1
      }
      if ($8 !~ /^https:\/\/[^[:space:]]+$/) {
        print "FAIL: line " NR " invalid source_url: " $8 > "/dev/stderr"; bad = 1
      }
      if ($1 in seen) { print "FAIL: line " NR " duplicate agent: " $1 > "/dev/stderr"; bad = 1 }
      seen[$1] = 1
    }
    END {
      if (rows == 0) { print "FAIL: no data rows" > "/dev/stderr"; exit 2 }
      for (a in need) if (!(a in seen)) { print "FAIL: missing required agent " a > "/dev/stderr"; bad = 1 }
      if (!hdr_ok || bad) exit 1
      printf "%d/%d\n", rows, req_n
    }
  ' "${target}"
}

SELF_TEST_PASSED=0
assert_rc() {
  local want="$1" label="$2"; shift 2
  local rc=0
  "$@" >/dev/null 2>&1 || rc=$?
  [[ "${rc}" -eq "${want}" ]] || { echo "SELF-TEST FAIL (${label}): expected rc=${want}, got ${rc}" >&2; return 1; }
  SELF_TEST_PASSED=$((SELF_TEST_PASSED + 1))
}

assert_rc_err() {
  local want="$1" substr="$2" label="$3"; shift 3
  local out="" rc=0
  out="$("$@" 2>&1 >/dev/null)" || rc=$?
  [[ "${rc}" -eq "${want}" ]] || { echo "SELF-TEST FAIL (${label}): expected rc=${want}, got ${rc}" >&2; return 1; }
  [[ "${out}" == *"${substr}"* ]] || { echo "SELF-TEST FAIL (${label}): stderr missing '${substr}': ${out}" >&2; return 1; }
  SELF_TEST_PASSED=$((SELF_TEST_PASSED + 1))
}

run_self_test() {
  local tmpdir; tmpdir="$(mktemp -d)"
  trap 'rm -rf "${tmpdir:-}"' EXIT RETURN
  SELF_TEST_PASSED=0

  local valid="${tmpdir}/valid.tsv"
  cat > "${valid}" <<'EOF'
agent	protocol	config_path	format	key_path	mode	verified_date	source_url	reviewer
claude-code	anthropic_messages	.claude/settings.local.json	json	env.ANTHROPIC_BASE_URL	write	2026-12-18	https://docs.anthropic.com/en/docs/claude-code/settings	rev
codex	openai_responses	.codex/config.toml	toml	model_providers.apr.base_url	write	2026-12-18	https://github.com/openai/codex/blob/main/docs/config.md	rev
opencode	openai_chat	opencode.json	json	provider.apr.options.baseURL	write	2026-12-18	https://opencode.ai/docs/providers/	rev
cline	openai_chat	VSCode globalStorage	json	openAiBaseUrl	print_steps	2026-12-18	https://docs.cline.bot/provider-config/openai-compatible	rev
EOF

  assert_rc 0 "valid fixture" verify_file "${valid}"
  : > "${tmpdir}/empty.tsv"
  assert_rc 2 "empty file" verify_file "${tmpdir}/empty.tsv"
  printf 'agent\tprotocol\tconfig_path\tformat\tkey_path\tmode\tverified_date\tsource_url\treviewer\n   \n' > "${tmpdir}/blank.tsv"
  assert_rc 2 "blank-only rows" verify_file "${tmpdir}/blank.tsv"
  grep -v '^cline' "${valid}" > "${tmpdir}/missing.tsv"
  assert_rc 1 "missing cline" verify_file "${tmpdir}/missing.tsv"
  cp "${valid}" "${tmpdir}/extra_agent.tsv"
  printf 'foo\topenai_chat\tfoo.json\tjson\tk\twrite\t2026-12-18\thttps://example.com\trev\n' >> "${tmpdir}/extra_agent.tsv"
  assert_rc 1 "unsupported 5th agent" verify_file "${tmpdir}/extra_agent.tsv"
  cp "${valid}" "${tmpdir}/dup.tsv"
  printf 'cline\topenai_chat\tp\tjson\tk\tprint_steps\t2026-12-18\thttps://example.com\trev\n' >> "${tmpdir}/dup.tsv"
  assert_rc 1 "duplicate agent" verify_file "${tmpdir}/dup.tsv"
  sed 's/openai_responses/bogus_proto/' "${valid}" > "${tmpdir}/bad_proto.tsv"
  assert_rc 1 "bad protocol" verify_file "${tmpdir}/bad_proto.tsv"
  sed 's/\ttoml\t/\tyaml\t/' "${valid}" > "${tmpdir}/bad_fmt.tsv"
  assert_rc 1 "bad format" verify_file "${tmpdir}/bad_fmt.tsv"
  sed 's/\tprint_steps\t/\tauto\t/' "${valid}" > "${tmpdir}/bad_mode.tsv"
  assert_rc 1 "bad mode" verify_file "${tmpdir}/bad_mode.tsv"
  sed 's/2026-12-18/2026-02-29/' "${valid}" > "${tmpdir}/bad_leap.tsv"
  assert_rc 1 "non-leap 2026-02-29" verify_file "${tmpdir}/bad_leap.tsv"
  sed 's/2026-12-18/2100-02-29/' "${valid}" > "${tmpdir}/bad_century.tsv"
  assert_rc 1 "century non-leap 2100-02-29" verify_file "${tmpdir}/bad_century.tsv"
  sed 's/2026-12-18/2026-1-8/' "${valid}" > "${tmpdir}/bad_date_fmt.tsv"
  assert_rc 1 "bad date format" verify_file "${tmpdir}/bad_date_fmt.tsv"
  sed 's|https://|http://|' "${valid}" > "${tmpdir}/bad_url.tsv"
  assert_rc 1 "non-https url" verify_file "${tmpdir}/bad_url.tsv"
  sed '1s/reviewer/bad_col/' "${valid}" > "${tmpdir}/bad_hdr.tsv"
  assert_rc 1 "bad header" verify_file "${tmpdir}/bad_hdr.tsv"
  sed '2s/\trev$/\trev\textra/' "${valid}" > "${tmpdir}/too_many_cols.tsv"
  assert_rc 1 "10 cols rejected" verify_file "${tmpdir}/too_many_cols.tsv"
  sed '2s/\.claude\/settings\.local\.json//' "${valid}" > "${tmpdir}/empty_col.tsv"
  assert_rc 1 "empty field" verify_file "${tmpdir}/empty_col.tsv"
  sed '2s/\.claude\/settings\.local\.json/.claude\/settings.local.json /' "${valid}" > "${tmpdir}/trailing_ws.tsv"
  assert_rc 1 "trailing whitespace" verify_file "${tmpdir}/trailing_ws.tsv"
  head -c -1 "${valid}" > "${tmpdir}/no_nl.tsv"
  assert_rc 1 "missing trailing newline" verify_file "${tmpdir}/no_nl.tsv"
  sed 's/$/\r/' "${valid}" > "${tmpdir}/crlf.tsv"
  assert_rc_err 1 "CRLF" "CRLF rejected" verify_file "${tmpdir}/crlf.tsv"

  local want_tests=19
  [[ "${SELF_TEST_PASSED}" -eq "${want_tests}" ]] || { echo "SELF-TEST FAIL: ran ${SELF_TEST_PASSED}, expected ${want_tests}" >&2; return 1; }
  echo "SELF-TEST PASS: ${SELF_TEST_PASSED}/${want_tests} assertions passed"
}

main() {
  if [[ "${1:-}" == "--self-test" ]]; then
    run_self_test
  else
    local target="${1:-${DEFAULT_TSV}}"
    local counts
    counts="$(verify_file "${target}")"
    echo "PASS: ${target} verified (${counts} agents)"
  fi
}

main "$@"
