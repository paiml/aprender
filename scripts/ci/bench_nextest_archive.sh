#!/usr/bin/env bash
# bench_nextest_archive.sh — Build-once `cargo nextest archive` fan-out timing receipt
# generator and fail-closed verifier (#8467 P-12). Pure bash + jq + awk (zero Python).
# Usage:
#   bash scripts/ci/bench_nextest_archive.sh --verify-receipt <json>
#   bash scripts/ci/bench_nextest_archive.sh --emit-receipt <out.json> --commit <40-hex> --archive-build-s <f> --shard-run-s <csv> --naive-build-s <f>
#   bash scripts/ci/bench_nextest_archive.sh --self-test
set -euo pipefail

die() { printf 'bench_nextest_archive: error: %s\n' "$*" >&2; exit 2; }
command -v jq >/dev/null 2>&1 || die "jq is required on PATH"
command -v awk >/dev/null 2>&1 || die "awk is required on PATH"

verify_receipt() {
    local file="$1" err_msg speedup
    if [ ! -f "$file" ] || [ ! -s "$file" ]; then
        printf 'FAIL: receipt missing or empty: %s\n' "$file" >&2; return 1
    fi
    if ! jq -e 'type == "object"' "$file" >/dev/null 2>&1; then
        printf 'FAIL: invalid JSON object in %s\n' "$file" >&2; return 1
    fi
    err_msg="$(jq -r '
        def bad_sha: (type != "string") or (length != 40) or (test("\\A[0-9a-f]{40}\\z") | not) or test("\\A0{40}\\z");
        def bad_pos: (type != "number") or (isnan) or (isinfinite) or (. <= 0);
        def bad_int2: (type != "number") or ((. | floor) != .) or (. < 2);
        if (.commit_sha | bad_sha) then "invalid or all-zero commit_sha"
        elif (.shard_count | bad_int2) then "invalid shard_count: must be integer >= 2"
        elif (.archive_build_s | bad_pos) then "invalid archive_build_s: must be finite > 0"
        elif (.naive_build_s | bad_pos) then "invalid naive_build_s: must be finite > 0"
        elif (.shard_run_s | type) != "array" or (.shard_run_s | length) != .shard_count then "shard_run_s must be array of length shard_count"
        elif (.shard_run_s | any(.[]; bad_pos)) then "invalid shard_run_s element: all durations must be finite > 0"
        elif (.total_archive_s | bad_pos) then "invalid total_archive_s: must be finite > 0"
        elif (.speedup_ratio | bad_pos) then "invalid speedup_ratio: must be finite > 0"
        elif ((.total_archive_s - (.archive_build_s + (.shard_run_s | max))) | fabs) > 0.05 then "total_archive_s mismatch: expected archive_build_s + max(shard_run_s)"
        elif ((.speedup_ratio - (.naive_build_s / .total_archive_s)) | fabs) > 0.02 then "speedup_ratio mismatch: expected naive_build_s / total_archive_s"
        else "OK" end
    ' "$file")"
    if [ "$err_msg" != "OK" ]; then
        printf 'FAIL: %s (%s)\n' "$err_msg" "$file" >&2; return 1
    fi
    speedup="$(jq -r '.speedup_ratio' "$file" | awk '{ printf "%.3f", $1 }')"
    printf 'PASS: %s (shards=%s, speedup_ratio=%sx)\n' "$file" "$(jq -r '.shard_count' "$file")" "$speedup"
    return 0
}

emit_receipt() {
    local out="$1" sha="$2" arch_s="$3" shards_csv="$4" naive_s="$5"
    local shards_json max_s total_s speedup
    shards_json="$(awk -F',' '{
        printf "["
        for (i = 1; i <= NF; i++) {
            if (i > 1) printf ","
            printf "%s", $i
        }
        printf "]"
    }' <<<"$shards_csv")"
    max_s="$(jq -r 'max' <<<"$shards_json")" || die "invalid --shard-run-s: $shards_csv"
    total_s="$(awk -v a="$arch_s" -v m="$max_s" 'BEGIN { printf "%.4f", (a + 0) + (m + 0) }')"
    speedup="$(awk -v n="$naive_s" -v t="$total_s" 'BEGIN { if ((t + 0) <= 0) exit 1; printf "%.4f", (n + 0) / (t + 0) }')"
    jq -n \
        --arg schema "nextest-archive-v1" \
        --arg sha "$sha" \
        --argjson arch "$arch_s" \
        --argjson shards "$shards_json" \
        --argjson naive "$naive_s" \
        --argjson total "$total_s" \
        --argjson ratio "$speedup" \
        '{schema:$schema, commit_sha:$sha, shard_count:($shards|length), archive_build_s:$arch, shard_run_s:$shards, naive_build_s:$naive, total_archive_s:$total, speedup_ratio:$ratio}' > "$out"
    verify_receipt "$out"
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td sha zero_sha
    sha="abcdef0123456789abcdef0123456789abcdef01"
    zero_sha="0000000000000000000000000000000000000000"
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/nextest-archive-selftest.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN

    t() {
        local name="$1" want="$2" expect="$3" json="$4" rc=0 out
        printf '%s\n' "$json" > "$td/$name.json"
        out="$(verify_receipt "$td/$name.json" 2>&1)" || rc=$?
        [ "$rc" -eq "$want" ] || die "self-test $name: rc=$rc want $want ($out)"
        grep -qE "$expect" <<<"$out" || die "self-test $name: output '$out' missing /$expect/"
    }

    t valid_pass 0 '^PASS:.*speedup_ratio=2\.500x' \
        "{\"commit_sha\":\"$sha\",\"shard_count\":4,\"archive_build_s\":30.0,\"shard_run_s\":[8.0,10.0,9.5,7.0],\"naive_build_s\":100.0,\"total_archive_s\":40.0,\"speedup_ratio\":2.5}"
    t shard_lt2 1 'shard_count' \
        "{\"commit_sha\":\"$sha\",\"shard_count\":1,\"archive_build_s\":30.0,\"shard_run_s\":[10.0],\"naive_build_s\":100.0,\"total_archive_s\":40.0,\"speedup_ratio\":2.5}"
    t zero_sha 1 'commit_sha' \
        "{\"commit_sha\":\"$zero_sha\",\"shard_count\":2,\"archive_build_s\":30.0,\"shard_run_s\":[10.0,9.0],\"naive_build_s\":100.0,\"total_archive_s\":40.0,\"speedup_ratio\":2.5}"
    t short_sha 1 'commit_sha' \
        "{\"commit_sha\":\"deadbeef\",\"shard_count\":2,\"archive_build_s\":30.0,\"shard_run_s\":[10.0,9.0],\"naive_build_s\":100.0,\"total_archive_s\":40.0,\"speedup_ratio\":2.5}"
    t newline_sha 1 'commit_sha' \
        "{\"commit_sha\":\"${sha}\\n\",\"shard_count\":2,\"archive_build_s\":30.0,\"shard_run_s\":[10.0,9.0],\"naive_build_s\":100.0,\"total_archive_s\":40.0,\"speedup_ratio\":2.5}"
    t zero_dur 1 'archive_build_s' \
        "{\"commit_sha\":\"$sha\",\"shard_count\":2,\"archive_build_s\":0,\"shard_run_s\":[10.0,9.0],\"naive_build_s\":100.0,\"total_archive_s\":10.0,\"speedup_ratio\":10.0}"
    t neg_shard 1 'shard_run_s element' \
        "{\"commit_sha\":\"$sha\",\"shard_count\":2,\"archive_build_s\":30.0,\"shard_run_s\":[-1.0,10.0],\"naive_build_s\":100.0,\"total_archive_s\":40.0,\"speedup_ratio\":2.5}"
    t bad_ratio 1 'speedup_ratio mismatch' \
        "{\"commit_sha\":\"$sha\",\"shard_count\":2,\"archive_build_s\":30.0,\"shard_run_s\":[10.0,9.0],\"naive_build_s\":100.0,\"total_archive_s\":40.0,\"speedup_ratio\":9.9}"
    t empty_json 1 'commit_sha' '{}'

    local emit_out miss_rc=0 miss_out
    emit_out="$(emit_receipt "$td/emitted.json" "$sha" "20.0" "5.0,10.0,8.0" "90.0")"
    grep -qE 'speedup_ratio=3\.000x' <<<"$emit_out" || die "self-test emit_receipt: unexpected output $emit_out"
    miss_out="$(verify_receipt "$td/missing.json" 2>&1)" || miss_rc=$?
    [ "$miss_rc" -eq 1 ] || die "self-test missing_file: rc=$miss_rc want 1"
    grep -qE 'missing or empty' <<<"$miss_out" || die "self-test missing_file: unexpected output $miss_out"

    printf 'bench_nextest_archive --self-test: PASS (11/11)\n'
    exit 0
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--verify-receipt <json> | --emit-receipt <out.json> --commit <40-hex> --archive-build-s <f> --shard-run-s <csv> --naive-build-s <f> | --self-test]\n' "$0"
        exit 0
        ;;
    --self-test)
        self_test
        ;;
    --verify-receipt)
        verify_receipt "${2:?--verify-receipt requires json path}"
        ;;
    --emit-receipt)
        shift
        OUT="${1:?--emit-receipt requires output path}"; shift
        SHA="" ARCH="" SHARDS="" NAIVE=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --commit) SHA="${2:?}"; shift 2 ;;
                --archive-build-s) ARCH="${2:?}"; shift 2 ;;
                --shard-run-s) SHARDS="${2:?}"; shift 2 ;;
                --naive-build-s) NAIVE="${2:?}"; shift 2 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        [ -n "$SHA" ] && [ -n "$ARCH" ] && [ -n "$SHARDS" ] && [ -n "$NAIVE" ] || die "missing required --emit-receipt flags"
        emit_receipt "$OUT" "$SHA" "$ARCH" "$SHARDS" "$NAIVE"
        ;;
    *)
        die "unknown argument: ${1:-<none>} (try --help)"
        ;;
esac
