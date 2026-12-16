#!/usr/bin/env bash
# parity_scorecard.sh — Release-time read-only parity & multi-hardware scorecard
# aggregator (`contracts/hardware-parity-matrix-v1.yaml`).
# Pure bash/jq. Emits Markdown table + JSON summary; marks missing cells NOT_MEASURED.
set -euo pipefail

SCRATCH=()
cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do
        [ -n "$d" ] && rm -rf -- "$d"
    done
}
trap cleanup EXIT

die() { printf 'parity_scorecard: error: %s\n' "$*" >&2; exit 1; }

REQUIRED_CELLS=(
    "cuda_x64"
    "cuda_arm64"
    "jetson"
    "cpu_x86_64"
    "metal_arm64"
    "amd_gpu_wgpu"
    "hybrid_gpu_cpu"
)

build_scorecard() {
    local receipt_dir="$1" format="$2"
    [ -d "$receipt_dir" ] || die "receipt directory not found: $receipt_dir"

    local files=() f
    while IFS= read -r -d '' f; do
        files+=("$f")
    done < <(find "$receipt_dir" -maxdepth 2 -type f -name '*.json' -print0 | sort -z)

    if [ "${#files[@]}" -eq 0 ]; then
        die "anti-vacuity: 0 JSON receipts found in $receipt_dir"
    fi

    # Validate every receipt is valid JSON object carrying .cell and .state.
    local merged
    merged=$(mktemp "${TMPDIR:-/mnt/nvme-raid0/tmp}/scorecard-merged.XXXXXX")
    SCRATCH+=("$merged")
    for f in "${files[@]}"; do
        jq -e 'type == "object" and (.cell | type == "string") and (.state | type == "string")' "$f" >/dev/null \
            || die "malformed receipt JSON: $f"
    done
    jq -s '.' "${files[@]}" > "$merged"

    local req_json
    req_json=$(printf '%s\n' "${REQUIRED_CELLS[@]}" | jq -R . | jq -s .)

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
    local td
    td=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/scorecard-verify.XXXXXX")
    SCRATCH+=("$td")
    mkdir -p "$td/ok" "$td/empty" "$td/bad"

    cat > "$td/ok/cuda_x64.json" <<'EOF'
{"schema":"parity-ft-v1","cell":"cuda_x64","kind":"training","comparator":"unsloth","state":"MEASURED","apr_tok_s":1200,"ref_tok_s":1000,"speed_ratio":1.2}
EOF
    cat > "$td/ok/metal_arm64.json" <<'EOF'
{"schema":"parity-inf-v1","cell":"metal_arm64","kind":"inference","comparator":"llama.cpp","state":"MEASURED","apr_tok_s":48,"ref_tok_s":50,"speed_ratio":0.96}
EOF

    # 1. Valid aggregation renders all 7 required cells with explicit NOT_MEASURED for offline cells
    local out_json
    out_json=$(build_scorecard "$td/ok" "json")
    printf '%s\n' "$out_json" | jq -e '.measured_count == 2 and .not_measured_count == 5 and (.cells | length) == 7' >/dev/null \
        || die "verify: JSON scorecard counts mismatch"

    # 2. Markdown table names amd_gpu_wgpu and hybrid_gpu_cpu explicitly as NOT_MEASURED
    local out_md
    out_md=$(build_scorecard "$td/ok" "markdown")
    printf '%s\n' "$out_md" | grep -Fq '`amd_gpu_wgpu`' || die "verify: missing amd_gpu_wgpu row"
    printf '%s\n' "$out_md" | grep -Fq '`hybrid_gpu_cpu`' || die "verify: missing hybrid_gpu_cpu row"

    # 3. Anti-vacuity: empty directory must fail closed
    if bash "$0" --dir "$td/empty" --format json >/dev/null 2>&1; then
        die "verify: expected anti-vacuity failure on empty receipt dir"
    fi

    # 4. Malformed JSON must fail closed
    printf '{not-json' > "$td/bad/broken.json"
    if bash "$0" --dir "$td/bad" --format json >/dev/null 2>&1; then
        die "verify: expected failure on malformed JSON receipt"
    fi

    printf 'parity_scorecard verify-scorecard: PASS (4/4)\n'
    exit 0
}

DIR=""
FORMAT="markdown"
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-scorecard) run_verify_scorecard ;;
        --dir) DIR="${2:-}"; shift 2 ;;
        --format) FORMAT="${2:-markdown}"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s --dir <receipt_dir> [--format markdown|json] | --verify-scorecard\n' "$0"
            exit 0
            ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ -n "$DIR" ] || die "--dir is required"
case "$FORMAT" in markdown|json) ;; *) die "unsupported --format: $FORMAT" ;; esac
build_scorecard "$DIR" "$FORMAT"
