#!/usr/bin/env bash
# check_issue_close_gate.sh - Receipt-gated & zero-unchecked-box issue close guard (#8969).
#
# Refuses closing any GitHub issue carrying unchecked markdown task boxes
# (`- [ ]`, `* [ ]`, `+ [ ]`, `1. [ ]`, `1) [ ]`, or blockquoted `> - [ ]`)
# unless an explicit maintainer WAIVER (OWNER/MEMBER/COLLABORATOR) is present,
# and requires a maintainer/bot non-failing shipped-binary `apr qa`
# Capability Match PASS receipt before closing any model-support issue/epic.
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

    local title body labels maintainer_comments unchecked has_waiver is_model_epic has_qa_receipt
    title=$(jq -r '.title // ""' "$json_path")
    body=$(jq -r '.body // ""' "$json_path")
    labels=$(jq -r '[.labels[]?.name // ""] | join("\n")' "$json_path")
    maintainer_comments=$(jq -r '
        [.comments[]?
         | select((.authorAssociation // "") as $a
                  | $a == "OWNER" or $a == "MEMBER" or $a == "COLLABORATOR")
         | .body // ""] | join("\n")
    ' "$json_path")

    unchecked=$(awk '
        /^[[:space:]>]*([-*+]|[0-9]+[.)])[[:space:]]*\[[[:space:]]\]/ { c++ }
        END { print c + 0 }
    ' <<< "$body")

    has_waiver=0
    if grep -Eq 'WAIVER:[[:space:]]*@[A-Za-z0-9_-]+' <<< "$maintainer_comments"; then
        has_waiver=1
    fi

    if [ "$unchecked" -gt 0 ] && [ "$has_waiver" -eq 0 ]; then
        printf 'REFUSE: %s unchecked acceptance row(s) with no maintainer WAIVER\n' "$unchecked" >&2
        return 1
    fi

    is_model_epic=0
    if grep -Eiq '(^|[^A-Za-z])(model-support|model-parity)([^A-Za-z]|$)' <<< "$labels"; then
        is_model_epic=1
    elif grep -Eiq '(QWEN|LLAMA|MISTRAL|GEMMA|DEEPSEEK|PHI|WHISPER|SMOL)' <<< "$title" \
        && grep -Eiq '(SUPPORT|INFERENCE|PARITY|CUDA|GGUF|FORWARD|EPIC|MODEL)' <<< "$title"; then
        is_model_epic=1
    elif grep -Eiq '(^|[^A-Za-z])EPIC([^A-Za-z]|$)' <<< "$title" \
        && grep -Eiq '(MODEL|INFERENCE|PARITY|CUDA)' <<< "$title"; then
        is_model_epic=1
    fi

    if [ "$is_model_epic" -eq 1 ]; then
        has_qa_receipt=$(jq -r '
            [.comments[]?
             | select(
                 ((.authorAssociation // "") as $a
                  | $a == "OWNER" or $a == "MEMBER" or $a == "COLLABORATOR")
                 or ((.author.login // "") | test("\\[bot\\]$|^paiml-fleet$"))
               )
             | (.body // "") | split("\n")[]
             | select(test("^APR_QA_RECEIPT: capability_match=PASS golden_output=PASS binary=v[0-9]+\\.[0-9]+\\.[0-9]+$"))
            ] | length
        ' "$json_path")
        if [ "$has_qa_receipt" -eq 0 ] && [ "$has_waiver" -eq 0 ]; then
            printf 'REFUSE: model-support issue lacks maintainer/bot exact line `APR_QA_RECEIPT: capability_match=PASS golden_output=PASS binary=vX.Y.Z`\n' >&2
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

    # 1. #8079 fixture: 5 unchecked rows -> MUST REFUSE.
    cat > "$tmp/8079.json" <<'EOF'
{"title":"EPIC: 0.77.0 QWEN4-CUDA","body":"- [x] P0\n- [ ] P1\n- [ ] P2\n- [ ] P3\n- [ ] P4\n- [ ] P9","comments":[{"authorAssociation":"NONE","body":"Released in aprender v0.77.0."}]}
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

    # 4. Bypass: non-maintainer WAIVER -> MUST REFUSE.
    cat > "$tmp/non_maint_waiver.json" <<'EOF'
{"title":"Regular bug","body":"- [ ] still broken","comments":[{"authorAssociation":"NONE","body":"WAIVER: @random-driveby"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/non_maint_waiver.json" 2>&1) && die "verify: non-maintainer WAIVER was not refused"
    grep -Fq "1 unchecked acceptance row" <<< "$err_msg" || die "verify: wrong refusal for non-maintainer WAIVER: $err_msg"

    # 5. Bypass: *, +, 1., 1), and > - [ ] unchecked boxes -> MUST REFUSE.
    cat > "$tmp/alt_bullets.json" <<'EOF'
{"title":"Checklist","body":"* [ ] one\n+ [ ] two\n1. [ ] three\n1) [ ] four\n> - [ ] five","comments":[]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/alt_bullets.json" 2>&1) && die "verify: alt-bullet/blockquote checkboxes were not refused"
    grep -Fq "5 unchecked acceptance row" <<< "$err_msg" || die "verify: wrong refusal for alt bullets: $err_msg"

    # 6. Bypass: EPIC placed after model name -> MUST REFUSE.
    cat > "$tmp/epic_after.json" <<'EOF'
{"title":"Qwen4-35B-A3B Inference EPIC","body":"- [x] P1","comments":[{"authorAssociation":"OWNER","body":"Released in v0.79.0"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/epic_after.json" 2>&1) && die "verify: model-before-EPIC title was not refused"
    grep -Fq "APR_QA_RECEIPT" <<< "$err_msg" || die "verify: wrong refusal for model-before-EPIC: $err_msg"

    # 7. Bypass: model-support title without word EPIC -> MUST REFUSE.
    cat > "$tmp/no_epic_word.json" <<'EOF'
{"title":"Qwen4-35B-A3B GGUF inference support","body":"- [x] P1","comments":[{"authorAssociation":"OWNER","body":"Shipped"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/no_epic_word.json" 2>&1) && die "verify: model-support title without EPIC was not refused"
    grep -Fq "APR_QA_RECEIPT" <<< "$err_msg" || die "verify: wrong refusal for no-EPIC title: $err_msg"

    # 8. Bypass: model-support label without model name in title -> MUST REFUSE.
    cat > "$tmp/label_model_support.json" <<'EOF'
{"title":"Add new architecture","labels":[{"name":"model-support"}],"body":"- [x] P1","comments":[]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/label_model_support.json" 2>&1) && die "verify: model-support label was not refused"
    grep -Fq "APR_QA_RECEIPT" <<< "$err_msg" || die "verify: wrong refusal for model-support label: $err_msg"

    # 9. Bypass: Golden Output FAILED or Capability Match NOT PASS prose -> MUST REFUSE.
    cat > "$tmp/golden_failed.json" <<'EOF'
{"title":"EPIC: 0.79.0 QWEN4-CUDA","body":"- [x] P1","comments":[{"authorAssociation":"OWNER","body":"apr qa Qwen4.gguf: Capability Match: NOT PASS, Golden Output: FAILED"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/golden_failed.json" 2>&1) && die "verify: FAILED / NOT PASS receipt was not refused"
    grep -Fq "APR_QA_RECEIPT" <<< "$err_msg" || die "verify: wrong refusal for FAILED receipt: $err_msg"

    # 10. Bypass: non-maintainer commenter forging exact APR_QA_RECEIPT line -> MUST REFUSE.
    cat > "$tmp/non_maint_receipt.json" <<'EOF'
{"title":"EPIC: 0.79.0 QWEN4-CUDA","body":"- [x] P1","comments":[{"authorAssociation":"NONE","author":{"login":"driveby"},"body":"APR_QA_RECEIPT: capability_match=PASS golden_output=PASS binary=v0.79.0"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/non_maint_receipt.json" 2>&1) && die "verify: non-maintainer receipt was not refused"
    grep -Fq "APR_QA_RECEIPT" <<< "$err_msg" || die "verify: wrong refusal for non-maintainer receipt: $err_msg"

    # 11. Positive control: maintainer WAIVER (OWNER) allows closing with unchecked item.
    cat > "$tmp/maint_waiver.json" <<'EOF'
{"title":"Deferred task","body":"- [ ] moved to v0.80.0","comments":[{"authorAssociation":"OWNER","body":"WAIVER: @paiml-owner"}]}
EOF
    evaluate_issue_json "$tmp/maint_waiver.json" >/dev/null || die "verify: valid OWNER WAIVER was refused"

    # 12. Positive control: clean model-support epic with exact maintainer APR_QA_RECEIPT line -> MUST ALLOW.
    cat > "$tmp/clean.json" <<'EOF'
{"title":"EPIC: 0.79.0 QWEN4-CUDA","body":"- [x] P1\n- [x] P2","comments":[{"authorAssociation":"MEMBER","body":"Verified on release binary:\nAPR_QA_RECEIPT: capability_match=PASS golden_output=PASS binary=v0.79.0"}]}
EOF
    evaluate_issue_json "$tmp/clean.json" >/dev/null || die "verify: valid receipted close was refused"

    printf 'check_issue_close_gate --verify-close-gate: PASS (12/12)\n'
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
"$GH_BIN" issue view -R "$REPO" "$ISSUE" --json title,body,comments,labels > "$tmp/issue.json"
evaluate_issue_json "$tmp/issue.json"
