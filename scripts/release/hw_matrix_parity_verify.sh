#!/usr/bin/env bash
# hw_matrix_parity_verify.sh — Bash + jq SHA-256-sealed hardware matrix parity receipt gate (HW-MATRIX-PARITY-001).
# Scope: verifies receipt SHA-256 seal (integrity-only), schema, unique cells, correctness, throughput, stretch, brick_profile.
# Usage: scripts/release/hw_matrix_parity_verify.sh --self-test | [--expected-sha <40-hex>] <receipt.json>
set -euo pipefail
SELF_TEST_TD=""
hash_file() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum -- "$1" | awk '{print $1}'
    else shasum -a 256 -- "$1" | awk '{print $1}'; fi
}
verify_receipt() {
    local require_sha=$1 expected_sha=$2 receipt=$3 seal base line want_hash="" want_name actual_hash summary
    [ "$require_sha" -eq 0 ] || [[ $expected_sha =~ ^[0-9a-f]{40}$ ]] || { printf 'FAIL hw-matrix: malformed --expected-sha "%s"\n' "$expected_sha" >&2; return 1; }
    [ ! -L "$receipt" ] && [ -f "$receipt" ] || { printf 'FAIL hw-matrix: missing or symlinked receipt %s\n' "$receipt" >&2; return 1; }
    seal="${receipt}.sha256"
    [ ! -L "$seal" ] && [ -f "$seal" ] || { printf 'FAIL hw-matrix: missing or symlinked seal %s\n' "$seal" >&2; return 1; }
    awk 'END{exit(NR!=1)}' "$seal" || { printf 'FAIL hw-matrix: seal must be exactly 1 line (%s)\n' "$seal" >&2; return 1; }
    IFS= read -r line < "$seal" || true
    base=$(basename -- "$receipt")
    if [[ $line =~ ^([0-9a-f]{64})$ ]]; then
        want_hash="${BASH_REMATCH[1]}"
    elif [[ $line =~ ^([0-9a-f]{64})[[:space:]]+\*?([^[:space:]]+)$ ]]; then
        want_hash="${BASH_REMATCH[1]}"; want_name="${BASH_REMATCH[2]}"
        [ "$want_name" = "$base" ] || { printf 'FAIL hw-matrix: seal filename "%s" != "%s"\n' "$want_name" "$base" >&2; return 1; }
    else
        printf 'FAIL hw-matrix: malformed seal %s\n' "$seal" >&2; return 1
    fi
    actual_hash=$(hash_file "$receipt")
    [ "$actual_hash" = "$want_hash" ] || { printf 'FAIL hw-matrix: sha256 mismatch (%s != %s)\n' "$actual_hash" "$want_hash" >&2; return 1; }
    jq -n --stream -e '
        reduce inputs as $in ({seen:{}, closed:{}, dup:false};
            if ($in | length) == 2 then
                ($in[0]) as $p | ($p | tojson) as $ps | (.seen) as $s | (.closed) as $c |
                if $s[$ps] or $c[$ps] or ([range(1; $p | length) | ($p[0:.] | tojson)] | any($s[.] or $c[.])) then .dup = true
                else .seen[$ps] = true end
            elif ($in[0] | length) > 1 then .closed[($in[0][0:-1] | tojson)] = true
            else . end
        ) | .dup | not
    ' "$receipt" >/dev/null 2>&1 || { printf 'FAIL hw-matrix: duplicate JSON key or invalid stream in %s\n' "$receipt" >&2; return 1; }
    summary=$(jq -s -er --arg exp "$expected_sha" '
        def pos_int: (type == "number") and (. == floor) and (. > 0) and (. <= 1000000000);
        def ok_brick:
            (type == "object") and ((.name | type) == "string") and ((.name | length) > 0)
            and ((.ms_per_tok | type) == "number") and (.ms_per_tok >= 0)
            and (.ms_per_tok | isnan | not) and (.ms_per_tok | isinfinite | not);
        def ok_cell:
            (type == "object")
            and ((.host | type) == "string") and ((.host | length) > 0)
            and ((.model | type) == "string") and ((.model | length) > 0)
            and (.mode == "run" or .mode == "serve") and (.device == "cuda" or .device == "cpu")
            and (.correctness == "ok") and ((.fell_back | type) == "boolean") and (.fell_back == false)
            and (.apr_tps_100 | pos_int) and (.llama_tps_100 | pos_int) and (.apr_tps_100 >= .llama_tps_100)
            and ((.status == "PASS") or (.status == "STRETCH_PASS" and (.apr_tps_100 * 4 >= .llama_tps_100 * 5)))
            and ((.brick_profile | type) == "object") and (.brick_profile.source == "apr_profile_json")
            and ((.brick_profile.derived | type) == "boolean") and (.brick_profile.derived == false)
            and ((.brick_profile.bricks | type) == "array") and ((.brick_profile.bricks | length) >= 1)
            and ([.brick_profile.bricks[] | ok_brick] | all);
        if (length == 1) then .[0] else error("multi_doc") end
        | if (type == "object") and (.schema_version == "hw-matrix-parity-v1")
            and ((.git_sha | type) == "string") and (.git_sha | test("^[0-9a-f]{40}$"))
            and (($exp == "") or (.git_sha == $exp))
            and ((.cells | type) == "array") and ((.cells | length) >= 1)
            and (([.cells[] | "\(.host)\u0000\(.model)\u0000\(.mode)"] | unique | length) == (.cells | length))
            and ([.cells[] | ok_cell] | all)
          then
            (.cells | length) as $n
            | ([.cells[] | select(.apr_tps_100 * 4 >= .llama_tps_100 * 5)] | length) as $s
            | "PASS: hw-matrix-parity (\($n) cells, \($s)/\($n) STRETCH_PASS, sha=\(.git_sha))"
          else error("predicate_failed") end
    ' "$receipt" 2>/dev/null) || { printf 'FAIL hw-matrix: receipt predicate failed on %s\n' "$receipt" >&2; return 1; }
    [ -n "$summary" ] || { printf 'FAIL hw-matrix: empty summary on %s\n' "$receipt" >&2; return 1; }
    printf '%s\n' "$summary"
}
self_test() {
    local sha="0123456789abcdef0123456789abcdef01234567" fails=0 n=0 good_json
    SELF_TEST_TD=$(mktemp -d "${TMPDIR:-/var/tmp}/hw-matrix-verify-test.XXXXXX")
    trap 'rm -rf "${SELF_TEST_TD:?}"' EXIT
    local td="$SELF_TEST_TD"
    write_sealed() {
        printf '%s\n' "$2" > "$1"
        if [ "${3:-named}" = "bare" ]; then hash_file "$1" > "${1}.sha256"
        else printf '%s  %s\n' "$(hash_file "$1")" "$(basename -- "$1")" > "${1}.sha256"; fi
    }
    good_json=$(printf '{"schema_version":"hw-matrix-parity-v1","git_sha":"%s","cells":[{"host":"gx10","model":"Qwen4-35B-A3B-Q8_0","mode":"run","device":"cuda","correctness":"ok","fell_back":false,"apr_tps_100":7000,"llama_tps_100":5530,"status":"STRETCH_PASS","brick_profile":{"source":"apr_profile_json","derived":false,"bricks":[{"name":"moe","ms_per_tok":6.2}]}},{"host":"mini","model":"Qwen3.5-4B-Q4_K_M","mode":"serve","device":"cpu","correctness":"ok","fell_back":false,"apr_tps_100":1000,"llama_tps_100":1000,"status":"PASS","brick_profile":{"source":"apr_profile_json","derived":false,"bricks":[{"name":"q4k","ms_per_tok":0.0}]}}]}' "$sha")
    assert_case() {
        local want=$1 pat=$2 label=$3 rc=0 out; shift 3; n=$((n + 1))
        out=$(bash "$0" "$@" 2>&1) || rc=$?
        if [ "$rc" -eq "$want" ] && [ -n "$pat" ] && [[ $out == *"$pat"* ]]; then
            printf 'ok   row %s (rc=%s) %s\n' "$n" "$rc" "$label"
        else
            printf 'FAIL row %s (rc=%s want=%s pat=%s) %s :: %s\n' "$n" "$rc" "$want" "$pat" "$label" "$out" >&2; fails=1
        fi
    }
    assert_jq_fail() {
        write_sealed "$td/$1.json" "$(printf '%s' "$good_json" | jq "$2")"
        assert_case 1 "receipt predicate failed" "$3" "$td/$1.json"
    }
    write_sealed "$td/good.json" "$good_json" named; assert_case 0 "2 cells, 1/2 STRETCH_PASS" "valid sealed receipt (named sha256)" "$td/good.json"; assert_case 0 "sha=${sha}" "valid receipt with matching --expected-sha" --expected-sha "$sha" "$td/good.json"; assert_case 1 "receipt predicate failed" "mismatched --expected-sha fails" --expected-sha "ffffffffffffffffffffffffffffffffffffffff" "$td/good.json"; assert_case 1 "malformed --expected-sha" "malformed --expected-sha fails" --expected-sha "01234567" "$td/good.json"; assert_case 1 "malformed --expected-sha" "41-char --expected-sha fails" --expected-sha "${sha}0" "$td/good.json"; assert_case 1 "malformed --expected-sha" "uppercase --expected-sha fails" --expected-sha "0123456789ABCDEF0123456789ABCDEF01234567" "$td/good.json"; assert_case 2 "usage:" "extra arg with --expected-sha returns usage rc=2" --expected-sha "$sha" "$td/good.json" extra; assert_case 2 "usage:" "missing receipt with --expected-sha returns usage rc=2" --expected-sha "$sha"; assert_case 2 "usage:" "--self-test extra returns usage rc=2" --self-test extra; assert_case 2 "usage:" "no args returns usage rc=2"; assert_case 2 "usage:" "extra arg on default path returns usage rc=2" "$td/good.json" extra; assert_case 1 "malformed --expected-sha" "empty --expected-sha fails" --expected-sha "" "$td/good.json"
    write_sealed "$td/bare.json" "$good_json" bare; assert_case 0 "PASS: hw-matrix-parity" "valid sealed receipt (bare sha256)" "$td/bare.json"; cp "$td/good.json" "$td/nonl.json"; printf '%s' "$(hash_file "$td/nonl.json")" > "$td/nonl.json.sha256"; assert_case 0 "PASS: hw-matrix-parity" "valid bare seal without trailing NL" "$td/nonl.json"; cp "$td/good.json" "$td/binseal.json"; printf '%s  *binseal.json\n' "$(hash_file "$td/binseal.json")" > "$td/binseal.json.sha256"; assert_case 0 "PASS: hw-matrix-parity" "valid binary-mode *filename seal passes" "$td/binseal.json"; write_sealed "$td/onecell.json" "$(printf '%s' "$good_json" | jq '.cells = [.cells[0]]')"; assert_case 0 "1 cells, 1/1 STRETCH_PASS" "single-cell receipt passes" "$td/onecell.json"
    write_sealed "$td/runserve.json" "$(printf '%s' "$good_json" | jq '.cells[1].host = .cells[0].host | .cells[1].model = .cells[0].model | .cells[1].mode = "serve"')"; assert_case 0 "2 cells, 1/2 STRETCH_PASS" "same host+model run+serve pair passes" "$td/runserve.json"; write_sealed "$td/diffhost.json" "$(printf '%s' "$good_json" | jq '.cells[1].model = .cells[0].model | .cells[1].mode = .cells[0].mode')"; assert_case 0 "2 cells, 1/2 STRETCH_PASS" "same model+mode different host passes" "$td/diffhost.json"; write_sealed "$td/diffmodel.json" "$(printf '%s' "$good_json" | jq '.cells[1].host = .cells[0].host | .cells[1].mode = .cells[0].mode')"; assert_case 0 "2 cells, 1/2 STRETCH_PASS" "same host+mode different model passes" "$td/diffmodel.json"; write_sealed "$td/sep.json" "$(printf '%s' "$good_json" | jq '.cells[0].host = "ab" | .cells[0].model = "c" | .cells[1].host = "a" | .cells[1].model = "bc" | .cells[1].mode = "run"')"; assert_case 0 "2 cells, 1/2 STRETCH_PASS" "colliding host+model concat passes (u0000 sep)" "$td/sep.json"; write_sealed "$td/passstretch.json" "$(printf '%s' "$good_json" | jq '.cells[1].apr_tps_100 = 1300 | .cells[1].llama_tps_100 = 1000 | .cells[1].status = "PASS"')"; assert_case 0 "2 cells, 2/2 STRETCH_PASS" "PASS status at >=1.25x counts in arithmetic stretch summary" "$td/passstretch.json"
    cp "$td/good.json" "$td/noseal.json"; assert_case 1 "missing or symlinked seal" "missing .sha256 seal fails" "$td/noseal.json"; assert_case 1 "missing or symlinked receipt" "missing receipt without seal fails" "$td/nonexistent.json"; cp "$td/good.json" "$td/badhash.json"; printf '0000000000000000000000000000000000000000000000000000000000000000  badhash.json\n' > "$td/badhash.json.sha256"; assert_case 1 "sha256 mismatch" "tampered sha256 digest fails" "$td/badhash.json"; cp "$td/good.json" "$td/wrongname.json"; printf '%s  other.json\n' "$(hash_file "$td/wrongname.json")" > "$td/wrongname.json.sha256"; assert_case 1 "seal filename" "wrong filename in .sha256 fails" "$td/wrongname.json"
    cp "$td/good.json" "$td/twoline.json"; printf '%s  twoline.json\nextra' "$(hash_file "$td/twoline.json")" > "$td/twoline.json.sha256"; assert_case 1 "exactly 1 line" "two-line seal without trailing NL fails" "$td/twoline.json"; cp "$td/good.json" "$td/emptyseal.json"; : > "$td/emptyseal.json.sha256"; assert_case 1 "exactly 1 line" "empty seal file fails" "$td/emptyseal.json"; cp "$td/good.json" "$td/upseal.json"; printf '%s\n' "$(hash_file "$td/upseal.json" | tr 'a-f' 'A-F')" > "$td/upseal.json.sha256"; assert_case 1 "malformed seal" "uppercase bare seal fails" "$td/upseal.json"; cp "$td/good.json" "$td/upnamed.json"; printf '%s  upnamed.json\n' "$(hash_file "$td/upnamed.json" | tr 'a-f' 'A-F')" > "$td/upnamed.json.sha256"; assert_case 1 "malformed seal" "uppercase named seal fails" "$td/upnamed.json"; cp "$td/good.json" "$td/prebare.json"; printf 'garbage%s\n' "$(hash_file "$td/prebare.json")" > "$td/prebare.json.sha256"; assert_case 1 "malformed seal" "prefixed bare seal fails" "$td/prebare.json"; cp "$td/good.json" "$td/sufbare.json"; printf '%sX\n' "$(hash_file "$td/sufbare.json")" > "$td/sufbare.json.sha256"; assert_case 1 "malformed seal" "suffixed bare seal fails" "$td/sufbare.json"; cp "$td/good.json" "$td/b63.json"; printf '%s\n' "$(hash_file "$td/b63.json" | cut -c1-63)" > "$td/b63.json.sha256"; assert_case 1 "malformed seal" "63-hex bare seal fails" "$td/b63.json"; cp "$td/good.json" "$td/b65.json"; printf '%s0\n' "$(hash_file "$td/b65.json")" > "$td/b65.json.sha256"; assert_case 1 "malformed seal" "65-hex bare seal fails" "$td/b65.json"; cp "$td/good.json" "$td/n63.json"; printf '%s  n63.json\n' "$(hash_file "$td/n63.json" | cut -c1-63)" > "$td/n63.json.sha256"; assert_case 1 "malformed seal" "63-hex named seal fails" "$td/n63.json"; cp "$td/good.json" "$td/n65.json"; printf '%s0  n65.json\n' "$(hash_file "$td/n65.json")" > "$td/n65.json.sha256"; assert_case 1 "malformed seal" "65-hex named seal fails" "$td/n65.json"; cp "$td/good.json" "$td/prenamed.json"; printf 'junk%s  prenamed.json\n' "$(hash_file "$td/prenamed.json")" > "$td/prenamed.json.sha256"; assert_case 1 "malformed seal" "prefixed named seal fails" "$td/prenamed.json"; cp "$td/good.json" "$td/trailnamed.json"; printf '%s  trailnamed.json trailing\n' "$(hash_file "$td/trailnamed.json")" > "$td/trailnamed.json.sha256"; assert_case 1 "malformed seal" "trailing-token named seal fails" "$td/trailnamed.json"; cp "$td/good.json" "$td/nospace.json"; printf '%s%s\n' "$(hash_file "$td/nospace.json")" "nospace.json" > "$td/nospace.json.sha256"; assert_case 1 "malformed seal" "no-space named seal fails" "$td/nospace.json"; cp "$td/good.json" "$td/spseal.json"; printf '%s \n' "$(hash_file "$td/spseal.json")" > "$td/spseal.json.sha256"; assert_case 1 "malformed seal" "trailing-space bare seal fails (kills IFS= removal)" "$td/spseal.json"; cp "$td/good.json" "$td/bsseal.json"; printf '%s\\\n' "$(hash_file "$td/bsseal.json")" > "$td/bsseal.json.sha256"; assert_case 1 "malformed seal" "trailing-backslash bare seal fails (kills read -r removal)" "$td/bsseal.json"; ln -sfn "$td/good.json" "$td/sym.json"; printf '%s\n' "$(hash_file "$td/good.json")" > "$td/sym.json.sha256"; assert_case 1 "symlink" "symlinked receipt refused (bare seal)" "$td/sym.json"; cp "$td/good.json" "$td/symseal.json"; ln -sfn "$td/bare.json.sha256" "$td/symseal.json.sha256"; assert_case 1 "symlink" "symlinked .sha256 refused" "$td/symseal.json"
    assert_jq_fail empty '.cells = []' "empty cells fails (anti-vacuity)"; assert_jq_fail schema '.schema_version = "v0"' "wrong schema_version fails"; assert_jq_fail badsha '.git_sha = "deadbeef"' "short git_sha fails"; assert_jq_fail longsha '.git_sha = (.git_sha + "0")' "41-char git_sha fails"; assert_jq_fail upsha '.git_sha = "0123456789ABCDEF0123456789ABCDEF01234567"' "uppercase git_sha fails"; assert_jq_fail dup '.cells += [.cells[0]]' "duplicate (host,model,mode) cell fails"; assert_jq_fail dupdev '.cells[1].host = .cells[0].host | .cells[1].model = .cells[0].model | .cells[1].mode = .cells[0].mode | .cells[1].device = "cpu"' "duplicate (host,model,mode) across different device fails"; assert_jq_fail corr '.cells[0].correctness = "mismatch"' "correctness != ok fails"; assert_jq_fail fb '.cells[0].fell_back = true' "fell_back=true fails"; assert_jq_fail slow '.cells[1].apr_tps_100 = 999' "apr_tps_100 < llama_tps_100 fails"; assert_jq_fail float '.cells[1].apr_tps_100 = 1000.5' "non-integer apr_tps_100 fails"; assert_jq_fail llamafloat '.cells[1].apr_tps_100 = 1001 | .cells[1].llama_tps_100 = 1000.5' "non-integer llama_tps_100 fails"; assert_jq_fail notmeas '.cells[1].status = "NOT_MEASURED"' "status=NOT_MEASURED fails"; assert_jq_fail badstatus '.cells[1].status = "FAIL"' "status=FAIL fails"; assert_jq_fail derived '.cells[0].brick_profile.derived = true' "derived brick_profile fails (F-PROF-001)"
    assert_jq_fail nobrick '.cells[0].brick_profile.bricks = []' "empty bricks array fails"; assert_jq_fail badsrc '.cells[0].brick_profile.source = "derived"' "wrong brick_profile.source fails"; assert_jq_fail negms '.cells[0].brick_profile.bricks[0].ms_per_tok = -0.1' "negative ms_per_tok fails"; assert_jq_fail multibrick '.cells[0].brick_profile.bricks = [{"name":"a","ms_per_tok":1.0},{"name":"","ms_per_tok":1.0}]' "second bad brick in multi-brick cell fails"; assert_jq_fail zero '.cells[1].apr_tps_100 = 0 | .cells[1].llama_tps_100 = 0' "zero tps_100 fails"; assert_jq_fail zerollama '.cells[1].llama_tps_100 = 0' "zero llama_tps_100 fails"; assert_jq_fail huge '.cells[0].apr_tps_100 = 1000000001' "oversized apr_tps_100 fails"; write_sealed "$td/max1e9.json" "$(printf '%s' "$good_json" | jq '.cells[0].apr_tps_100 = 1000000000')"; assert_case 0 "PASS: hw-matrix-parity" "exact 1e9 apr_tps_100 passes" "$td/max1e9.json"; assert_jq_fail baddev '.cells[1].device = "tpu"' "invalid device fails"; assert_jq_fail badmode '.cells[1].mode = "bench"' "invalid mode fails"; assert_jq_fail badname '.cells[0].brick_profile.bricks[0].name = 5' "non-string brick name fails"; assert_jq_fail emptybrick '.cells[0].brick_profile.bricks[0].name = ""' "empty brick name fails"; assert_jq_fail emptyhost '.cells[0].host = ""' "empty host fails"; assert_jq_fail numhost '.cells[0].host = 5' "non-string host fails"; assert_jq_fail emptymodel '.cells[0].model = ""' "empty model fails"; assert_jq_fail nummodel '.cells[0].model = 5' "non-string model fails"
    write_sealed "$td/exactstretch.json" "$(printf '%s' "$good_json" | jq '.cells[1].apr_tps_100 = 1250 | .cells[1].status = "STRETCH_PASS"')"; assert_case 0 "2/2 STRETCH_PASS" "exact 1.25x (1250/1000) STRETCH_PASS passes" "$td/exactstretch.json"; assert_jq_fail fakestretch '.cells[1].apr_tps_100 = 1249 | .cells[1].status = "STRETCH_PASS"' "STRETCH_PASS below 1.25x fails"; write_sealed "$td/infms.json" "${good_json/\"ms_per_tok\":6.2/\"ms_per_tok\":1e1000}"; assert_case 1 "receipt predicate failed" "infinite ms_per_tok (1e1000) fails" "$td/infms.json"
    write_sealed "$td/dupkey1.json" "${good_json/\"derived\":false/\"derived\":true,\"derived\":false}"; assert_case 1 "duplicate JSON key" "duplicate JSON key (derived) fails" "$td/dupkey1.json"; write_sealed "$td/dupkey2.json" "${good_json/\"correctness\":\"ok\"/\"correctness\":\"mismatch\",\"correctness\":\"ok\"}"; assert_case 1 "duplicate JSON key" "duplicate JSON key (correctness) fails" "$td/dupkey2.json"; write_sealed "$td/dupcont1.json" "${good_json%\}},\"x\":{\"a\":1},\"x\":2}"; assert_case 1 "duplicate JSON key" "duplicate closed-container key fails" "$td/dupcont1.json"; write_sealed "$td/dupcont2.json" "${good_json%\}},\"x\":1,\"x\":{\"a\":2}}"; assert_case 1 "duplicate JSON key" "duplicate prefix key fails" "$td/dupcont2.json"; write_sealed "$td/dupcont3.json" "${good_json%\}},\"x\":{\"a\":1},\"x\":{\"b\":2}}"; assert_case 1 "duplicate JSON key" "duplicate container key (disjoint leaves) fails" "$td/dupcont3.json"; write_sealed "$td/dupcont4.json" "${good_json%\}},\"x\":{\"a\":1},\"x\":{\"b\":{\"c\":2}}}"; assert_case 1 "duplicate JSON key" "multi-prefix duplicate container key fails" "$td/dupcont4.json"
    write_sealed "$td/multidoc.json" "${good_json}"$'\n'"{\"extra\":true}"; assert_case 1 "receipt predicate failed" "multi-document JSON fails" "$td/multidoc.json"; write_sealed "$td/malformed.json" "{not-json"; assert_case 1 "duplicate JSON key or invalid stream" "malformed JSON fails" "$td/malformed.json"; ( fails=0; assert_case 1 "PASS: hw-matrix-parity" "neg-rc" "$td/good.json" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) && ( fails=0; assert_case 0 "NO_SUCH_SUBSTR" "neg-pat" "$td/good.json" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) && ( fails=0; assert_case 0 "" "neg-empty-pat" "$td/good.json" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) && ( fails=0; assert_case 0 "PASS: hw-matrix-*" "neg-glob" "$td/good.json" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) || { printf 'FAIL assert_case negative control\n' >&2; fails=1; }
    local want_rows=84; [ "$n" -eq "$want_rows" ] || { printf 'SELF-TEST FAILED (n=%s want=%s)\n' "$n" "$want_rows" >&2; return 1; }; [ "$fails" -eq 0 ] || { printf 'SELF-TEST FAILED (fails=%s)\n' "$fails" >&2; return 1; }
    printf 'SELF-TEST PASS (%s/%s)\n' "$n" "$n"
}
case "${1:-}" in
    --self-test) [ "$#" -eq 1 ] || { printf 'usage: %s --self-test\n' "$0" >&2; exit 2; }; self_test ;;
    --expected-sha) [ "$#" -eq 3 ] || { printf 'usage: %s --expected-sha <40-hex> <receipt.json>\n' "$0" >&2; exit 2; }; verify_receipt 1 "$2" "$3" ;;
    *) [ "$#" -eq 1 ] || { printf 'usage: %s --self-test | [--expected-sha <40-hex>] <receipt.json>\n' "$0" >&2; exit 2; }; verify_receipt 0 "" "$1" ;;
esac
