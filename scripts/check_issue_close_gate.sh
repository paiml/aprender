#!/usr/bin/env bash
# check_issue_close_gate.sh - Receipt-gated & zero-unchecked-box issue close guard (#8969).
#
# Refuses closing any GitHub issue carrying unchecked markdown task boxes
# (`- [ ]`, `* [ ]`, `+ [ ]`, `1. [ ]`) unless an explicit maintainer WAIVER
# (OWNER/MEMBER/COLLABORATOR) is present, and requires a non-failing
# shipped-binary `apr qa` Capability Match PASS receipt before closing any
# model-support epic. Pure bash/awk + jq (zero Python).
# Run `--verify-close-gate` for offline self-test.
set -euo pipefail

REPO="paiml/aprender"
ISSUE=""
JSON_FILE=""
MODE="check"

die() { printf 'check_issue_close_gate: %s\n' "$*" >&2; exit 2; }

evaluate_issue_json() {
    local json_path=$1
    [ -r "$json_path" ] || die "cannot read issue JSON: $json_path"

    local title body maintainer_comments unchecked has_waiver is_model_epic has_qa_receipt
    title=$(jq -r '.title // ""' "$json_path")
    body=$(jq -r '.body // ""' "$json_path")
    maintainer_comments=$(jq -r '
        [.comments[]?
         | select((.authorAssociation // "") as $a
                  | $a == "OWNER" or $a == "MEMBER" or $a == "COLLABORATOR")
         | .body // ""] | join("\n")
    ' "$json_path")

    unchecked=$(awk '
        /^[[:space:]]*([-*+]|[0-9]+\.)[[:space:]]*\[[[:space:]]\]/ { c++ }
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
    if grep -Eiq '(^|[^A-Za-z])EPIC([^A-Za-z]|$)' <<< "$title" \
        && grep -Eiq '(QWEN|LLAMA|MISTRAL|MODEL|INFERENCE|PARITY|CUDA)' <<< "$title"; then
        is_model_epic=1
    fi

    if [ "$is_model_epic" -eq 1 ]; then
        has_qa_receipt=$(jq -r '
            [.comments[]? | .body // ""
             | select(
                 (test("apr qa"; "i"))
                 and (test("Capability Match[^\\n]*\\bPASS\\b"; "i"))
                 and (test("Capability Match[^\\n]*\\bFAIL\\b"; "i") | not)
                 and (test("apr qa[^\\n]*\\bFAIL\\b"; "i") | not)
                 and (test("Overall[^\\n]*\\bFAIL\\b"; "i") | not)
               )] | length
        ' "$json_path")
        if [ "$has_qa_receipt" -eq 0 ] && [ "$has_waiver" -eq 0 ]; then
            printf 'REFUSE: model-support epic lacks non-failing shipped-binary `apr qa` Capability Match PASS receipt\n' >&2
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
{"title":"EPIC: 0.77.0 QWEN4-CUDA","body":"- [x] P0\n- [ ] P1\n- [ ] P2\n- [ ] P3\n- [ ] P4\n- [ ] P9","comments":[{"authorAssociation":"NONE","body":"Released in aprender v0.77.0. Closing as released."}]}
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

    # 4. Bypass #1: non-maintainer WAIVER (authorAssociation=NONE) -> MUST REFUSE.
    cat > "$tmp/non_maint_waiver.json" <<'EOF'
{"title":"Regular bug","body":"- [ ] still broken","comments":[{"authorAssociation":"NONE","body":"WAIVER: @random-driveby"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/non_maint_waiver.json" 2>&1) && die "verify: non-maintainer WAIVER was not refused"
    grep -Fq "1 unchecked acceptance row" <<< "$err_msg" || die "verify: wrong refusal for non-maintainer WAIVER: $err_msg"

    # 5. Bypass #2: asterisk / plus / numbered unchecked boxes -> MUST REFUSE.
    cat > "$tmp/alt_bullets.json" <<'EOF'
{"title":"Checklist","body":"* [ ] one\n+ [ ] two\n1. [ ] three","comments":[]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/alt_bullets.json" 2>&1) && die "verify: alt-bullet checkboxes were not refused"
    grep -Fq "3 unchecked acceptance row" <<< "$err_msg" || die "verify: wrong refusal for alt bullets: $err_msg"

    # 6. Bypass #3: EPIC placed after model name in title -> MUST REFUSE without apr qa receipt.
    cat > "$tmp/epic_after.json" <<'EOF'
{"title":"Qwen4-35B-A3B Inference EPIC","body":"- [x] P1","comments":[{"authorAssociation":"OWNER","body":"Released in v0.79.0"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/epic_after.json" 2>&1) && die "verify: model-before-EPIC title was not refused"
    grep -Fq "apr qa" <<< "$err_msg" || die "verify: wrong refusal for model-before-EPIC: $err_msg"

    # 7. Bypass #4: FAIL receipt that also mentions PASS elsewhere -> MUST REFUSE.
    cat > "$tmp/fail_with_pass.json" <<'EOF'
{"title":"EPIC: 0.79.0 QWEN4-CUDA","body":"- [x] P1","comments":[{"authorAssociation":"OWNER","body":"apr qa: FAIL (Capability Match FAIL; metadata check PASS)"}]}
EOF
    err_msg=$(evaluate_issue_json "$tmp/fail_with_pass.json" 2>&1) && die "verify: FAIL receipt containing PASS was not refused"
    grep -Fq "apr qa" <<< "$err_msg" || die "verify: wrong refusal for FAIL receipt: $err_msg"

    # 8. Positive control: maintainer WAIVER (OWNER) allows closing with unchecked item.
    cat > "$tmp/maint_waiver.json" <<'EOF'
{"title":"Deferred task","body":"- [ ] moved to v0.80.0","comments":[{"authorAssociation":"OWNER","body":"WAIVER: @paiml-owner"}]}
EOF
    evaluate_issue_json "$tmp/maint_waiver.json" >/dev/null || die "verify: valid OWNER WAIVER was refused"

    # 9. Positive control: clean model-support epic with non-failing apr qa Capability Match PASS -> MUST ALLOW.
    cat > "$tmp/clean.json" <<'EOF'
{"title":"EPIC: 0.79.0 QWEN4-CUDA","body":"- [x] P1\n- [x] P2","comments":[{"authorAssociation":"MEMBER","body":"Receipt: apr qa Qwen4-35B-A3B.gguf -> Capability Match PASS, Golden Output PASS"}]}
EOF
    evaluate_issue_json "$tmp/clean.json" >/dev/null || die "verify: valid receipted close was refused"

    printf 'check_issue_close_gate --verify-close-gate: PASS (9/9)\n'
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
