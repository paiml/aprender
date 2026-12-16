#!/usr/bin/env bash
# check_issue_close_gate.sh - Receipt-gated & zero-unchecked-box issue close guard (#8969).
#
# Refuses closing any GitHub issue carrying unchecked `- [ ]` acceptance rows
# unless an explicit maintainer WAIVER is present, and requires a shipped-binary
# `apr qa` Capability Match PASS receipt before closing any model-support epic.
# Pure bash/awk + jq (zero Python). Run `--verify-close-gate` for offline self-test.
set -euo pipefail

REPO="paiml/aprender"
ISSUE=""
JSON_FILE=""
MODE="check"

die() { printf 'check_issue_close_gate: %s\n' "$*" >&2; exit 2; }

evaluate_issue_json() {
    local json_path=$1
    [ -r "$json_path" ] || die "cannot read issue JSON: $json_path"

    local title body comments unchecked has_waiver is_model_epic has_qa_receipt
    title=$(jq -r '.title // ""' "$json_path")
    body=$(jq -r '.body // ""' "$json_path")
    comments=$(jq -r '[.comments[]?.body // ""] | join("\n")' "$json_path")

    unchecked=$(awk '/^[[:space:]]*-[[:space:]]*\[[[:space:]]\]/ { c++ } END { print c + 0 }' <<< "$body")
    has_waiver=0
    if grep -Eq 'WAIVER:[[:space:]]*@[A-Za-z0-9_-]+' <<< "$comments"; then
        has_waiver=1
    fi

    if [ "$unchecked" -gt 0 ] && [ "$has_waiver" -eq 0 ]; then
        printf 'REFUSE: %s unchecked acceptance row(s) (`- [ ]`) with no maintainer WAIVER\n' "$unchecked" >&2
        return 1
    fi

    is_model_epic=0
    if grep -Eiq 'EPIC.*(QWEN|LLAMA|MISTRAL|MODEL|INFERENCE|PARITY|CUDA)' <<< "$title"; then
        is_model_epic=1
    fi

    if [ "$is_model_epic" -eq 1 ]; then
        has_qa_receipt=0
        if grep -Fq 'apr qa' <<< "$comments" && grep -Fq 'Capability Match' <<< "$comments" && grep -Fq 'PASS' <<< "$comments"; then
            has_qa_receipt=1
        fi
        if [ "$has_qa_receipt" -eq 0 ] && [ "$has_waiver" -eq 0 ]; then
            printf 'REFUSE: model-support epic lacks shipped-binary `apr qa` Capability Match PASS receipt\n' >&2
            return 1
        fi
    fi

    printf 'ALLOW: unchecked=%s waiver=%s model_epic=%s\n' "$unchecked" "$has_waiver" "$is_model_epic"
    return 0
}

verify_close_gate() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}"
    mkdir -p "$work_base"
    local tmp
    tmp=$(mktemp -d "${work_base}/close-gate-verify.XXXXXX")
    trap 'rm -rf -- "${tmp:-}"' RETURN

    local err_msg=""

    # 1. #8079 fixture: 5 unchecked rows, only "Released in v0.77.0" comment -> MUST REFUSE.
    cat > "$tmp/8079.json" <<'EOF'
{"title":"EPIC: 0.77.0 QWEN4-CUDA","body":"- [x] P0\n- [ ] P1\n- [ ] P2\n- [ ] P3\n- [ ] P4\n- [ ] P9","comments":[{"body":"Released in aprender v0.77.0. Closing as released."}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/8079.json" 2>&1) && die "verify: #8079 fixture was not refused"
    grep -Fq "5 unchecked acceptance row" <<< "$err_msg" || die "verify: wrong refusal for #8079: $err_msg"

    # 2. #8631 fixture: 9 unchecked rows -> MUST REFUSE.
    cat > "$tmp/8631.json" <<'EOF'
{"title":"EPIC: 0.77.0 QLORA-PARITY","body":"- [ ] 1\n- [ ] 2\n- [ ] 3\n- [ ] 4\n- [ ] 5\n- [ ] 6\n- [ ] 7\n- [ ] 8\n- [ ] 9","comments":[]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/8631.json" 2>&1) && die "verify: #8631 fixture was not refused"
    grep -Fq "9 unchecked acceptance row" <<< "$err_msg" || die "verify: wrong refusal for #8631: $err_msg"

    # 3. #8467 fixture: 4 unchecked rows -> MUST REFUSE.
    cat > "$tmp/8467.json" <<'EOF'
{"title":"EPIC: 0.77.0 RELEASE-HARDENING","body":"- [x] A\n- [ ] B\n- [ ] C\n- [ ] D\n- [ ] E","comments":[]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/8467.json" 2>&1) && die "verify: #8467 fixture was not refused"
    grep -Fq "4 unchecked acceptance row" <<< "$err_msg" || die "verify: wrong refusal for #8467: $err_msg"

    # 4. Model-support epic with 0 unchecked rows but NO apr qa receipt -> MUST REFUSE.
    cat > "$tmp/no_qa.json" <<'EOF'
{"title":"EPIC: 0.79.0 QWEN4-CUDA","body":"- [x] P1","comments":[{"body":"Released in v0.79.0"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/no_qa.json" 2>&1) && die "verify: model epic without apr qa receipt was not refused"
    grep -Fq "apr qa" <<< "$err_msg" || die "verify: wrong refusal for missing qa receipt: $err_msg"

    # 5. Clean model-support epic with 0 unchecked rows + apr qa Capability Match PASS -> MUST ALLOW.
    cat > "$tmp/clean.json" <<'EOF'
{"title":"EPIC: 0.79.0 QWEN4-CUDA","body":"- [x] P1\n- [x] P2","comments":[{"body":"Receipt: apr qa Qwen4-35B-A3B.gguf -> Capability Match PASS, Golden Output PASS"}]}
EOF
    evaluate_issue_json "$tmp/clean.json" >/dev/null || die "verify: valid receipted close was refused"

    printf 'check_issue_close_gate --verify-close-gate: PASS (5/5)\n'
    exit 0
}

while [ $# -gt 0 ]; do
    case "$1" in
        --verify-close-gate) MODE="verify"; shift ;;
        --repo) [ $# -ge 2 ] || die "--repo needs value"; REPO="$2"; shift 2 ;;
        --json) [ $# -ge 2 ] || die "--json needs value"; JSON_FILE="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s <issue_number> [--repo owner/name] | --json <file> | --verify-close-gate\n' "$0"
            exit 0
            ;;
        -*) die "unknown flag: $1" ;;
        *) [ -z "$ISSUE" ] || die "unexpected arg: $1"; ISSUE="$1"; shift ;;
    esac
done

if [ "$MODE" = "verify" ]; then
    verify_close_gate
fi

if [ -n "$JSON_FILE" ]; then
    evaluate_issue_json "$JSON_FILE"
    exit $?
fi

[ -n "$ISSUE" ] || die "missing issue number or --json <file>"
GH_BIN="${GH:-$(command -v gh || true)}"
[ -n "$GH_BIN" ] || die "gh CLI not found in PATH"

work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}"
mkdir -p "$work_base"
tmp=$(mktemp -d "${work_base}/close-gate-live.XXXXXX")
trap 'rm -rf -- "${tmp:-}"' EXIT
"$GH_BIN" issue view -R "$REPO" "$ISSUE" --json title,body,comments > "$tmp/issue.json"
evaluate_issue_json "$tmp/issue.json"
