#!/usr/bin/env bash
# parity_scorecard.sh — Release-time read-only parity & multi-hardware scorecard
# aggregator (`contracts/hardware-parity-matrix-v1.yaml`, #8978 I-07).
# Pure bash/awk/jq. Reads required hardware cells dynamically from the contract
# YAML (single source of truth); marks missing cells NOT_MEASURED.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
CONTRACT="$REPO_ROOT/contracts/hardware-parity-matrix-v1.yaml"

SCRATCH=()
cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do
        [ -n "$d" ] && rm -rf -- "$d"
    done
}
trap cleanup EXIT

die() { printf 'parity_scorecard: error: %s\n' "$*" >&2; exit 1; }

read_contract_cells() {
    local contract_path="$1"
    [ -r "$contract_path" ] || die "contract not readable: $contract_path"
    local cells_raw
    cells_raw=$(awk '
        /^[[:space:]]*explicit_not_measured_hardware_matrix:/ { in_eq = 1; next }
        in_eq && /^[[:space:]]{2}[a-z0-9_]+:/ { in_eq = 0 }
        in_eq && /^[[:space:]]*domain:[[:space:]]*"required_cells in \{/ {
            if (index($0, "}") == 0) {
                print "BAD_CELL:unclosed_brace_multiline_domain"
                exit 0
            }
            line = $0
            sub(/^.*\{/, "", line)
            sub(/\}.*$/, "", line)
            n = split(line, arr, ",")
            for (i = 1; i <= n; i++) {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", arr[i])
                if (arr[i] == "") continue
                if (arr[i] !~ /^[a-z0-9_]+$/) {
                    print "BAD_CELL:" arr[i]
                    exit 0
                }
                print arr[i]
            }
            exit 0
        }
    ' "$contract_path")
    [ -n "$cells_raw" ] || die "anti-vacuity: 0 required_cells parsed from $contract_path"
    if grep -q '^BAD_CELL:' <<< "$cells_raw"; then
        die "malformed cell token in $contract_path (missing comma?): $(grep -m1 '^BAD_CELL:' <<< "$cells_raw")"
    fi
    printf '%s\n' "$cells_raw"
}

build_scorecard() {
    local receipt_dir="$1" format="$2" contract_path="${3:-$CONTRACT}"
    [ -d "$receipt_dir" ] || die "receipt directory not found: $receipt_dir"

    local req_cells=() c
    local -A seen_cells=()
    while IFS= read -r c; do
        [ -n "$c" ] || continue
        if [ -n "${seen_cells[$c]:-}" ]; then
            die "duplicate required cell '$c' in $contract_path"
        fi
        seen_cells["$c"]=1
        req_cells+=("$c")
    done < <(read_contract_cells "$contract_path")
    local min_cells=9
    [ "${#req_cells[@]}" -ge "$min_cells" ] || die "anti-vacuity: expected at least $min_cells distinct required cells in $contract_path, got ${#req_cells[@]}"

    local files=() f
    while IFS= read -r -d '' f; do
        files+=("$f")
    done < <(find "$receipt_dir" -maxdepth 2 -type f -name '*.json' -print0 | sort -z)

    if [ "${#files[@]}" -eq 0 ]; then
        die "anti-vacuity: 0 JSON receipts found in $receipt_dir"
    fi

    local work_base="${TMPDIR:-${RUNNER_TEMP:-/mnt/nvme-raid0/tmp}}"
    mkdir -p "$work_base"
    local merged
    merged=$(mktemp "${work_base}/scorecard-merged.XXXXXX")
    SCRATCH+=("$merged")
    for f in "${files[@]}"; do
        jq -es '
            length == 1
            and (.[0] | type == "object")
            and (.[0].cell | type == "string")
            and (.[0].state | type == "string")
            and (
                .[0].state != "MEASURED"
                or (
                    (.[0].apr_tok_s | type == "number") and .[0].apr_tok_s > 0
                    and (.[0].ref_tok_s | type == "number") and .[0].ref_tok_s > 0
                    and (.[0].speed_ratio | type == "number") and .[0].speed_ratio > 0
                    and (((.[0].speed_ratio - (.[0].apr_tok_s / .[0].ref_tok_s)) | fabs) <= ((.[0].apr_tok_s / .[0].ref_tok_s) * 0.001 + 1e-6))
                )
            )
        ' "$f" >/dev/null \
            || die "malformed receipt JSON (single object; MEASURED requires positive apr_tok_s/ref_tok_s/speed_ratio matching apr/ref): $f"
    done
    jq -s '.' "${files[@]}" > "$merged"

    local req_json
    req_json=$(printf '%s\n' "${req_cells[@]}" | jq -R . | jq -s .)

    if [ "$format" = "json" ]; then
        jq --argjson req "$req_json" '
            . as $rows |
            ($req | map(. as $c |
                ($rows | map(select(.cell == $c)) | .[0]) // {
                    cell: $c,
                    kind: "unspecified",
                    comparator: "-",
                    state: "NOT_MEASURED",
                    apr_tok_s: null,
                    ref_tok_s: null,
                    speed_ratio: null
                }
            )) | {
                schema: "parity-scorecard-v1",
                measured_count: (map(select(.state == "MEASURED")) | length),
                not_measured_count: (map(select(.state != "MEASURED")) | length),
                cells: .
            }
        ' "$merged"
    else
        printf '### Hardware & Parity Scorecard (`hardware-parity-matrix-v1`)\n\n'
        printf '| Hardware Cell | Kind | Comparator | State | apr tok/s | ref tok/s | Ratio |\n'
        printf '|---|---|---|---|---:|---:|---:|\n'
        jq -r --argjson req "$req_json" '
            . as $rows |
            $req[] as $c |
            (($rows | map(select(.cell == $c)) | .[0]) // {
                cell: $c, kind: "-", comparator: "-", state: "NOT_MEASURED",
                apr_tok_s: "-", ref_tok_s: "-", speed_ratio: "-"
            }) |
            "| `\(.cell)` | \(.kind // "-") | \(.comparator // "-") | \(.state) | \(.apr_tok_s // "-") | \(.ref_tok_s // "-") | \(.speed_ratio // "-") |"
        ' "$merged"
    fi
}

run_verify_scorecard() {
    local work_base="${TMPDIR:-${RUNNER_TEMP:-/mnt/nvme-raid0/tmp}}"
    mkdir -p "$work_base"
    local td
    td=$(mktemp -d "${work_base}/scorecard-verify.XXXXXX")
    SCRATCH+=("$td")
    mkdir -p "$td/ok" "$td/empty" "$td/bad"

    cat > "$td/ok/cuda_x64.json" <<'EOF'
{"schema":"parity-ft-v1","cell":"cuda_x64","kind":"training","comparator":"unsloth","state":"MEASURED","apr_tok_s":1200,"ref_tok_s":1000,"speed_ratio":1.2}
EOF
    cat > "$td/ok/metal_arm64.json" <<'EOF'
{"schema":"parity-inf-v1","cell":"metal_arm64","kind":"inference","comparator":"llama.cpp","state":"MEASURED","apr_tok_s":48,"ref_tok_s":50,"speed_ratio":0.96}
EOF

    local out_json out_md out_10
    # 1. Valid aggregation renders all 9 contract cells with explicit NOT_MEASURED for offline cells
    out_json=$(build_scorecard "$td/ok" "json" "$CONTRACT")
    printf '%s\n' "$out_json" | jq -e '.measured_count == 2 and .not_measured_count == 7 and (.cells | length) == 9' >/dev/null \
        || die "verify: JSON scorecard counts mismatch (expected 2 measured, 7 not_measured, 9 total)"

    # 2. Markdown table names jetson_uma, wasm_webgpu, wasm_simd128, amd_gpu_wgpu, hybrid_gpu_cpu
    out_md=$(build_scorecard "$td/ok" "markdown" "$CONTRACT")
    for cell in jetson_uma wasm_webgpu wasm_simd128 amd_gpu_wgpu hybrid_gpu_cpu; do
        grep -Fq "\`${cell}\`" <<< "$out_md" || die "verify: missing ${cell} row"
    done

    # 3. I-07 SSOT proof: adding a 10th cell to a fixture copy of the contract prints 10 rows with zero script edits
    sed 's/wasm_simd128}/wasm_simd128, npu_hexagon}/' "$CONTRACT" > "$td/contract_10.yaml"
    out_10=$(build_scorecard "$td/ok" "json" "$td/contract_10.yaml")
    printf '%s\n' "$out_10" | jq -e '(.cells | length) == 10 and (.cells | map(select(.cell == "npu_hexagon" and .state == "NOT_MEASURED")) | length) == 1' >/dev/null \
        || die "verify: I-07 10-cell fixture failed"

    # 4. Anti-vacuity: empty directory must fail closed
    if bash "$0" --dir "$td/empty" --format json >/dev/null 2>&1; then
        die "verify: expected anti-vacuity failure on empty receipt dir"
    fi

    # 5. Malformed JSON must fail closed
    printf '{not-json' > "$td/bad/broken.json"
    if bash "$0" --dir "$td/bad" --format json >/dev/null 2>&1; then
        die "verify: expected failure on malformed JSON receipt"
    fi

    # 6. Negative control: missing comma in contract domain (e.g. "cuda_arm64 jetson_uma") must fail closed
    sed 's/cuda_arm64, jetson_uma/cuda_arm64 jetson_uma/' "$CONTRACT" > "$td/bad_comma.yaml"
    if bash "$0" --contract "$td/bad_comma.yaml" --dir "$td/ok" --format json >/dev/null 2>&1; then
        die "verify: expected failure on missing comma in contract domain"
    fi

    # 7. Negative control: MEASURED receipt without numeric throughput/ratio must fail closed
    mkdir -p "$td/no_nums"
    printf '{"cell":"cuda_x64","state":"MEASURED"}\n' > "$td/no_nums/cuda_x64.json"
    if bash "$0" --dir "$td/no_nums" --format json >/dev/null 2>&1; then
        die "verify: expected failure on MEASURED receipt lacking numeric fields"
    fi

    # 8. Negative control: concatenated receipt file with invalid first object must fail closed
    mkdir -p "$td/concat"
    printf '{"cell":"cuda_x64","state":"MEASURED"}\n{"cell":"cuda_x64","state":"NOT_MEASURED"}\n' > "$td/concat/cuda_x64.json"
    if bash "$0" --dir "$td/concat" --format json >/dev/null 2>&1; then
        die "verify: expected failure on concatenated multi-object receipt"
    fi

    # 9. Negative control: bogus speed_ratio != apr_tok_s / ref_tok_s must fail closed
    mkdir -p "$td/bad_ratio"
    printf '{"cell":"cuda_x64","state":"MEASURED","apr_tok_s":1,"ref_tok_s":1000,"speed_ratio":5000}\n' > "$td/bad_ratio/cuda_x64.json"
    if bash "$0" --dir "$td/bad_ratio" --format json >/dev/null 2>&1; then
        die "verify: expected failure on inconsistent speed_ratio"
    fi

    # 10. Negative control: invalid --format (e.g. yaml) must fail closed
    if bash "$0" --dir "$td/ok" --format yaml >/dev/null 2>&1; then
        die "verify: expected failure on unsupported --format yaml"
    fi

    # 11. Negative control: multi-line wrapped required_cells domain must fail closed (never drop cells)
    sed 's/cuda_arm64, jetson_uma/cuda_arm64,\n      jetson_uma/' "$CONTRACT" > "$td/wrapped.yaml"
    if bash "$0" --contract "$td/wrapped.yaml" --dir "$td/ok" --format json >/dev/null 2>&1; then
        die "verify: expected failure on multi-line wrapped required_cells domain"
    fi

    # 12. Negative control: narrowed contract domain (< 9 required cells) must fail closed on render path
    sed 's/required_cells in {[^}]*}/required_cells in {cuda_x64}/' "$CONTRACT" > "$td/narrow.yaml"
    if bash "$0" --contract "$td/narrow.yaml" --dir "$td/ok" --format json >/dev/null 2>&1; then
        die "verify: expected failure on narrowed 1-cell contract (< 9 required cells)"
    fi

    # 13. Negative control: 9 duplicate cells must fail closed (must have >= 9 distinct cells)
    sed 's/required_cells in {[^}]*}/required_cells in {cuda_x64, cuda_x64, cuda_x64, cuda_x64, cuda_x64, cuda_x64, cuda_x64, cuda_x64, cuda_x64}/' "$CONTRACT" > "$td/dup9.yaml"
    if bash "$0" --contract "$td/dup9.yaml" --dir "$td/ok" --format json >/dev/null 2>&1; then
        die "verify: expected failure on 9 duplicate required_cells"
    fi

    printf 'parity_scorecard verify-scorecard: PASS (13/13, 9 distinct contract cells + 10-cell I-07 fixture)\n'
    exit 0
}

DIR=""
FORMAT="markdown"
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-scorecard) run_verify_scorecard ;;
        --dir) DIR="${2:-}"; shift 2 ;;
        --format) FORMAT="${2:-markdown}"; shift 2 ;;
        --contract) CONTRACT="${2:-}"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s --dir <receipt_dir> [--format markdown|json] [--contract <yaml>] | --verify-scorecard\n' "$0"
            exit 0
            ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ -n "$DIR" ] || die "missing --dir <receipt_dir> (or pass --verify-scorecard)"
case "$FORMAT" in
    markdown|json) ;;
    *) die "unsupported --format '$FORMAT' (must be markdown or json)" ;;
esac
build_scorecard "$DIR" "$FORMAT" "$CONTRACT"
