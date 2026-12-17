#!/usr/bin/env bash
# publish_hf_showcase.sh - Declarative verifier & README/receipt generator for
# the 12-model paiml/* Hugging Face viral showcase (v0.79.0, §5 H-1..H-12).
# Pure bash/awk (zero Python). Runs offline in <5s under --verify-showcase.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
MANIFEST="$ROOT/configs/hf-showcase-models.yaml"
OUT_DIR=""
MODE="render"

die() { printf 'publish_hf_showcase: %s\n' "$*" >&2; exit 2; }

validate_manifest() {
    local mf=$1 min_count=${2:-1}
    [ -r "$mf" ] || die "manifest not readable: $mf"
    [ -s "$mf" ] || die "anti-vacuity: manifest is empty: $mf"
    grep -Fxq 'schema: apr-hf-showcase-v1' "$mf" || die "bad or missing schema in $mf"
    local count
    count=$(awk '
        function check_entry() {
            if (cur == "") return
            if (repo == "" || lic == "" || verb == "" || max_mb == "" || fmts == "" || st == "") { bad = 1 }
            else if (lic != "apache-2.0" && lic != "mit") { bad = 2 }
            else if (max_mb !~ /^[0-9]+$/ || max_mb + 0 <= 0 || max_mb + 0 > 2500) { bad = 3 }
            else if (index(fmts, "apr") == 0 || index(fmts, "gguf") == 0) { bad = 4 }
            else if (st != "planned" && st != "pending" && st != "published") { bad = 5 }
            else if (index(repo, "..") > 0 || repo ~ /^\//) { bad = 6 }
            n++
        }
        /^  - id: /      { check_entry(); cur = $3; repo = ""; lic = ""; verb = ""; max_mb = ""; fmts = ""; st = ""; next }
        /^    repo: /    { repo = $2; next }
        /^    license: / { lic = $2; next }
        /^    verb: /    { verb = $2; next }
        /^    max_mb: /  { max_mb = $2; next }
        /^    formats: / { fmts = $0; next }
        /^    status: /  { st = $2; gsub(/^["'\'']|["'\'']$/, "", st); next }
        END {
            check_entry()
            if (bad != 0) { print "ERR:" bad; exit 0 }
            print n + 0
        }
    ' "$mf")
    case "$count" in
        ERR:1) die "manifest entry missing required field (repo/license/verb/max_mb/formats/status)" ;;
        ERR:2) die "manifest entry uses non-permissive license (must be apache-2.0 or mit)" ;;
        ERR:3) die "manifest entry max_mb out of bounds (must be integer 1..=2500 MB)" ;;
        ERR:4) die "manifest entry must declare dual [apr, gguf] formats" ;;
        ERR:5) die "manifest entry has invalid status (must be planned, pending, or published)" ;;
        ERR:6) die "manifest entry has invalid repo path (must not contain .. or leading /)" ;;
    esac
    [ "$count" -ge "$min_count" ] || die "anti-vacuity: expected >= $min_count showcase models, found $count"
    printf '%s\n' "$count"
}

canon_path() {
    local p=$1 d b
    d=$(cd "$(dirname "$p")" 2>/dev/null && pwd -P) || { printf '%s\n' "$p"; return 0; }
    b=$(basename "$p")
    printf '%s/%s\n' "$d" "$b"
}

verify_receipt_file() {
    local id=$1 rpath=$2 repo_dir=${3:-} rel_path=${4:-}
    if [ ! -f "$rpath" ] || [ ! -s "$rpath" ]; then
        printf 'FAIL: %s: receipt missing or empty (%s)\n' "$id" "$rpath" >&2
        return 1
    fi
    local in_git=0 shas sha valid_sha=0
    if [ -n "$repo_dir" ] && [ -n "$rel_path" ] && git -C "$repo_dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        in_git=1
        if ! git -C "$repo_dir" ls-files --error-unmatch -- "$rel_path" >/dev/null 2>&1; then
            printf 'FAIL: %s: receipt is not git-tracked: %s\n' "$id" "$rpath" >&2
            return 1
        fi
    fi
    shas=$(awk '
        /apr[[:space:]]+[0-9]+\.[0-9]+/ || /apr_version[[:space:]]*[:=][[:space:]]*"?[0-9]+\.[0-9]+/ { has_apr = 1 }
        {
            low = tolower($0)
            tmp = low
            gsub(/[^a-z0-9]+/, " ", tmp)
            n = split(tmp, tok, /[[:space:]]+/)
            for (i = 1; i <= n; i++) {
                if (tok[i] ~ /^[0-9a-f]{40}$/ && tok[i] !~ /^0+$/) print tok[i]
            }
            if (match(low, /(^|[^a-z0-9_])(commit_sha|git_sha|commit|sha|rev)[^a-f0-9]*[0-9a-f]{7,40}([^a-f0-9]|$)/)) {
                seg = substr(low, RSTART, RLENGTH)
                sub(/^.*(commit_sha|git_sha|commit|sha|rev)[^a-f0-9]*/, "", seg)
                sub(/[^a-f0-9].*$/, "", seg)
                if (seg ~ /^[0-9a-f]{7,40}$/ && seg !~ /^0+$/) print seg
            }
        }
        END { if (!has_apr) exit 1 }
    ' "$rpath") || {
        printf 'FAIL: %s: receipt must name both apr version and commit SHA (%s)\n' "$id" "$rpath" >&2
        return 1
    }
    while IFS= read -r sha; do
        [ -n "$sha" ] || continue
        if [ "$in_git" -eq 1 ]; then
            if git -C "$repo_dir" cat-file -e "${sha}^{commit}" 2>/dev/null; then valid_sha=1; break; fi
        elif [[ "$sha" =~ [a-f] ]]; then
            valid_sha=1; break
        fi
    done <<<"$shas"
    if [ "$valid_sha" -ne 1 ]; then
        printf 'FAIL: %s: receipt must name both apr version and valid commit SHA (%s)\n' "$id" "$rpath" >&2
        return 1
    fi
    return 0
}

verify_showcase() {
    local mf=${1:-$MANIFEST}
    local mf_canon shipped_canon
    mf_canon=$(canon_path "$mf")
    shipped_canon=$(canon_path "$ROOT/configs/hf-showcase-models.yaml")
    local min_count=1 base_dir="$ROOT"
    if [ "$mf_canon" = "$shipped_canon" ]; then
        min_count=10
    else
        base_dir=$(cd "$(dirname "$mf")" && pwd -P)
    fi
    local cnt
    cnt=$(validate_manifest "$mf" "$min_count") || return 1
    local rows pub_count=0 fail_count=0
    rows=$(awk '
        function emit() {
            if (cur != "") printf "%s\t%s\t%s\n", cur, (st == "" ? "-" : st), (rcpt == "" ? "-" : rcpt)
        }
        /^  - id: /      { emit(); cur = $3; st = ""; rcpt = ""; next }
        /^    status: /  { st = $2; gsub(/^["'\'']|["'\'']$/, "", st); next }
        /^    receipt: / { rcpt = $2; gsub(/^["'\'']|["'\'']$/, "", rcpt); next }
        END { emit() }
    ' "$mf") || return 1
    while IFS=$'\t' read -r row_id row_status row_receipt; do
        [ -n "$row_id" ] || continue
        [ "$row_status" = "-" ] && row_status=""
        [ "$row_receipt" = "-" ] && row_receipt=""
        if [ "$row_status" = "published" ]; then
            pub_count=$((pub_count + 1))
            if [ -z "$row_receipt" ]; then
                printf 'FAIL: %s: status is published but receipt field is missing\n' "$row_id" >&2
                fail_count=$((fail_count + 1))
                continue
            fi
            case "$row_receipt" in
                /*|*..*)
                    printf 'FAIL: %s: invalid receipt path (%s)\n' "$row_id" "$row_receipt" >&2
                    fail_count=$((fail_count + 1))
                    continue
                    ;;
            esac
            if ! verify_receipt_file "$row_id" "$base_dir/$row_receipt" "$base_dir" "$row_receipt"; then
                fail_count=$((fail_count + 1))
            fi
        fi
    done <<<"$rows"
    [ "$fail_count" -eq 0 ] || return 1
    printf 'publish_hf_showcase --verify-showcase: PASS (%s models, %s published verified)\n' "$cnt" "$pub_count"
}

render_cards() {
    local mf=$1 out=$2
    [ -n "$out" ] && [ "$out" != "/" ] || die "invalid --out dir: $out"
    mkdir -p "$out"
    awk -v out="$out" '
        function flush_entry() {
            if (id == "") return
            if (index(repo, "..") > 0 || repo ~ /^\//) { print "render_cards: invalid repo: " repo > "/dev/stderr"; exit 2 }
            slug = repo
            gsub("/", "__", slug)
            card = out "/" slug ".README.md"
            printf "---\nlicense: %s\ntags:\n  - aprender\n  - rust\n  - apr-format\n  - gguf\n  - %s\n---\n\n# %s\n\n", lic, verb, repo > card
            printf "1-command run (zero Python, zero HF token):\n\n```bash\napr run hf://%s\n```\n\n", repo >> card
            printf "- **Capability:** `%s`\n- **Base:** `%s`\n- **Max Size:** `%s MB`\n- **Targets:** `%s`\n", verb, base, max_mb, target >> card
            close(card)
        }
        /^  - id: /      { flush_entry(); id = $3; repo=""; base=""; lic=""; max_mb=""; verb=""; target=""; next }
        /^    repo: /    { repo = $2; next }
        /^    base: /    { base = $2; next }
        /^    license: / { lic = $2; next }
        /^    max_mb: /  { max_mb = $2; next }
        /^    verb: /    { verb = $2; next }
        /^    target: /  { target = $2; next }
        END { flush_entry() }
    ' "$mf"
}

run_self_test() {
    local work_base="${TMPDIR:-/tmp}"
    mkdir -p "$work_base"
    local tmp
    tmp=$(mktemp -d "${work_base}/hf-showcase-verify.XXXXXX")
    trap 'rm -rf -- "${tmp:-}"' RETURN

    # 1. Shipped manifest passes --verify-showcase and renders all cards.
    local cnt rendered
    cnt=$(validate_manifest "$MANIFEST" 10)
    verify_showcase "$MANIFEST" >/dev/null
    render_cards "$MANIFEST" "$tmp/cards"
    rendered=$(find "$tmp/cards" -maxdepth 1 -type f -name '*.README.md' | wc -l)
    [ "$rendered" -eq "$cnt" ] || die "self-test: rendered $rendered cards != $cnt models"

    # 2. Negative control: gated/non-permissive license MUST fail.
    sed '0,/license: apache-2.0/s//license: llama3-community/' "$MANIFEST" > "$tmp/bad_lic.yaml"
    local err_msg=""
    err_msg=$( (validate_manifest "$tmp/bad_lic.yaml" 10) 2>&1 ) && die "self-test: gated license was not refused"
    grep -Fq "non-permissive license" <<< "$err_msg" || die "self-test: wrong refusal for gated license: $err_msg"

    # 3. Negative control: oversized >2500 MB model MUST fail.
    sed '0,/max_mb: 450/s//max_mb: 18000/' "$MANIFEST" > "$tmp/bad_size.yaml"
    err_msg=$( (validate_manifest "$tmp/bad_size.yaml" 10) 2>&1 ) && die "self-test: oversized >2500 MB model was not refused"
    grep -Fq "max_mb out of bounds" <<< "$err_msg" || die "self-test: wrong refusal for oversized model: $err_msg"

    # 3b. Negative controls: typo status (pubilshed), non-int max_mb, and '..' in repo MUST fail.
    sed '0,/status: planned/s//status: pubilshed/' "$MANIFEST" > "$tmp/bad_st.yaml"
    err_msg=$( (validate_manifest "$tmp/bad_st.yaml" 10) 2>&1 ) && die "self-test: typo status pubilshed passed"
    grep -Fq "invalid status" <<< "$err_msg" || die "self-test: wrong refusal for bad status: $err_msg"
    sed '0,/max_mb: 450/s//max_mb: 450mb/' "$MANIFEST" > "$tmp/bad_mb_str.yaml"
    err_msg=$( (validate_manifest "$tmp/bad_mb_str.yaml" 10) 2>&1 ) && die "self-test: non-int max_mb passed"
    grep -Fq "max_mb out of bounds" <<< "$err_msg" || die "self-test: wrong refusal for non-int max_mb: $err_msg"
    sed '0,/repo: paiml\/apr-qwen4-0.6b-rust-qlora/s//repo: paiml\/..\/escape/' "$MANIFEST" > "$tmp/bad_repo.yaml"
    err_msg=$( (validate_manifest "$tmp/bad_repo.yaml" 10) 2>&1 ) && die "self-test: '..' repo passed"
    grep -Fq "invalid repo path" <<< "$err_msg" || die "self-test: wrong refusal for '..' repo: $err_msg"

    # 4. Negative control: empty manifest MUST fail anti-vacuity.
    : > "$tmp/empty.yaml"
    err_msg=$( (verify_showcase "$tmp/empty.yaml") 2>&1 ) && die "self-test: empty manifest was not refused"
    grep -Fq "anti-vacuity" <<< "$err_msg" || die "self-test: wrong refusal for empty manifest: $err_msg"

    # 5..11 run inside a tiny temp git repo so git-tracked & commit-object enforcement is verified.
    mkdir -p "$tmp/repo"
    git -C "$tmp/repo" init -q
    git -C "$tmp/repo" -c user.name=test -c user.email=test@example.com commit --allow-empty -qm init
    local real_sha
    real_sha=$(git -C "$tmp/repo" rev-parse HEAD)

    # 5. Negative control: status: published with NO receipt MUST fail naming row ID.
    cat > "$tmp/repo/pub_no_rcpt.yaml" <<'EOF'
schema: apr-hf-showcase-v1
org: paiml
models:
  - id: H-1
    repo: paiml/test-pub
    base: Qwen/Qwen4-0.6B-Instruct
    license: apache-2.0
    max_mb: 420
    verb: finetune
    formats: [apr, gguf]
    status: published
    target: cpu
EOF
    err_msg=$( (verify_showcase "$tmp/repo/pub_no_rcpt.yaml") 2>&1 ) && die "self-test: published without receipt passed"
    grep -Fq "FAIL: H-1:" <<< "$err_msg" || die "self-test: missing FAIL: H-1 diagnostic: $err_msg"

    # 6. Negative control: untracked valid receipt inside git repo MUST fail.
    printf 'apr 0.79.0\ncommit_sha: 0123456789abcdef0123456789abcdef01234567\n' > "$tmp/repo/untracked_rcpt.txt"
    printf '    receipt: untracked_rcpt.txt\n' | cat "$tmp/repo/pub_no_rcpt.yaml" - > "$tmp/repo/pub_untracked.yaml"
    err_msg=$( (verify_showcase "$tmp/repo/pub_untracked.yaml") 2>&1 ) && die "self-test: untracked receipt passed"
    grep -Fq "receipt is not git-tracked" <<< "$err_msg" || die "self-test: wrong refusal for untracked receipt: $err_msg"

    # 7. Negative control: tracked receipt with only a decimal date (20261217) and no commit SHA MUST fail.
    printf 'apr 0.79.0\ndate: 20261217\nstatus: ok\n' > "$tmp/repo/date_only.txt"
    git -C "$tmp/repo" add date_only.txt
    printf '    receipt: date_only.txt\n' | cat "$tmp/repo/pub_no_rcpt.yaml" - > "$tmp/repo/pub_date_only.yaml"
    err_msg=$( (verify_showcase "$tmp/repo/pub_date_only.yaml") 2>&1 ) && die "self-test: date-only receipt (20261217) passed"
    grep -Fq "FAIL: H-1:" <<< "$err_msg" || die "self-test: missing FAIL: H-1 for date-only receipt: $err_msg"

    # 7b. Negative controls: pure-digit bogus SHAs (12345678, 20261217120000) MUST fail.
    printf 'apr 0.79.0\ncommit: 12345678\n' > "$tmp/repo/digits8.txt"
    printf 'apr 0.79.0\ncommit_sha: 20261217120000\n' > "$tmp/repo/digits14.txt"
    git -C "$tmp/repo" add digits8.txt digits14.txt
    printf '    receipt: digits8.txt\n' | cat "$tmp/repo/pub_no_rcpt.yaml" - > "$tmp/repo/pub_d8.yaml"
    err_msg=$( (verify_showcase "$tmp/repo/pub_d8.yaml") 2>&1 ) && die "self-test: commit: 12345678 passed"
    grep -Fq "FAIL: H-1:" <<< "$err_msg" || die "self-test: missing FAIL: H-1 for 12345678: $err_msg"
    printf '    receipt: digits14.txt\n' | cat "$tmp/repo/pub_no_rcpt.yaml" - > "$tmp/repo/pub_d14.yaml"
    err_msg=$( (verify_showcase "$tmp/repo/pub_d14.yaml") 2>&1 ) && die "self-test: commit_sha: 20261217120000 passed"
    grep -Fq "FAIL: H-1:" <<< "$err_msg" || die "self-test: missing FAIL: H-1 for 20261217120000: $err_msg"

    # 8. Positive control: git-tracked valid receipt with real git rev-parse HEAD SHA MUST pass.
    printf 'apr 0.79.0\ncommit_sha: %s\n' "$real_sha" > "$tmp/repo/good_rcpt.txt"
    git -C "$tmp/repo" add good_rcpt.txt
    printf '    receipt: good_rcpt.txt\n' | cat "$tmp/repo/pub_no_rcpt.yaml" - > "$tmp/repo/pub_ok.yaml"
    verify_showcase "$tmp/repo/pub_ok.yaml" >/dev/null || die "self-test: valid tracked receipt failed"

    # 9. Positive control: status: pending without receipt MUST pass.
    sed 's/status: published/status: pending/' "$tmp/repo/pub_no_rcpt.yaml" > "$tmp/repo/pending_ok.yaml"
    verify_showcase "$tmp/repo/pending_ok.yaml" >/dev/null || die "self-test: pending row without receipt failed"

    # 10. Relative path to shipped manifest still canonicalizes and passes with >=10 models.
    (cd "$ROOT" && verify_showcase "configs/hf-showcase-models.yaml" >/dev/null) || die "self-test: relative shipped manifest path failed"

    printf 'publish_hf_showcase --self-test: PASS (%s models, 12/12 checks)\n' "$cnt"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --verify-showcase)
            MODE="verify"
            if [ $# -ge 2 ] && [ "${2#-}" = "$2" ]; then MANIFEST="$2"; shift 2; else shift; fi
            ;;
        --self-test|--verify-self) MODE="selftest"; shift ;;
        --manifest) [ $# -ge 2 ] || die "--manifest needs value"; MANIFEST="$2"; shift 2 ;;
        --out) [ $# -ge 2 ] || die "--out needs value"; OUT_DIR="$2"; shift 2 ;;
        *) die "unknown arg: $1" ;;
    esac
done

if [ "$MODE" = "verify" ]; then
    verify_showcase "$MANIFEST"
    exit 0
elif [ "$MODE" = "selftest" ]; then
    run_self_test
    exit 0
fi

cnt=$(validate_manifest "$MANIFEST" 10)
[ -n "$OUT_DIR" ] || die "missing --out <dir>"
render_cards "$MANIFEST" "$OUT_DIR"
printf 'HF_SHOWCASE_RENDERED count=%s out=%s\n' "$cnt" "$OUT_DIR"
