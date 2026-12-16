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
    local mf=$1
    [ -r "$mf" ] || die "manifest not readable: $mf"
    grep -Fxq 'schema: apr-hf-showcase-v1' "$mf" || die "bad or missing schema in $mf"
    local count
    count=$(awk '
        /^  - id: / {
            if (cur != "") {
                if (repo == "" || lic == "" || verb == "" || max_mb == "" || fmts == "") { bad = 1 }
                if (lic != "apache-2.0" && lic != "mit") { bad = 2 }
                if (max_mb + 0 <= 0 || max_mb + 0 > 2500) { bad = 3 }
                if (index(fmts, "apr") == 0 || index(fmts, "gguf") == 0) { bad = 4 }
                n++
            }
            cur = $3; repo = ""; lic = ""; verb = ""; max_mb = ""; fmts = ""
            next
        }
        /^    repo: /    { repo = $2; next }
        /^    license: / { lic = $2; next }
        /^    verb: /    { verb = $2; next }
        /^    max_mb: /  { max_mb = $2; next }
        /^    formats: / { fmts = $0; next }
        END {
            if (cur != "") {
                if (repo == "" || lic == "" || verb == "" || max_mb == "" || fmts == "") { bad = 1 }
                if (lic != "apache-2.0" && lic != "mit") { bad = 2 }
                if (max_mb + 0 <= 0 || max_mb + 0 > 2500) { bad = 3 }
                if (index(fmts, "apr") == 0 || index(fmts, "gguf") == 0) { bad = 4 }
                n++
            }
            if (bad != 0) { print "ERR:" bad; exit 0 }
            print n + 0
        }
    ' "$mf")
    case "$count" in
        ERR:1) die "manifest entry missing required field (repo/license/verb/max_mb/formats)" ;;
        ERR:2) die "manifest entry uses non-permissive license (must be apache-2.0 or mit)" ;;
        ERR:3) die "manifest entry max_mb out of bounds (must be 1..=2500 MB)" ;;
        ERR:4) die "manifest entry must declare dual [apr, gguf] formats" ;;
    esac
    [ "$count" -ge 10 ] || die "anti-vacuity: expected >= 10 showcase models, found $count"
    printf '%s\n' "$count"
}

render_cards() {
    local mf=$1 out=$2
    [ -n "$out" ] && [ "$out" != "/" ] || die "invalid --out dir: $out"
    mkdir -p "$out"
    awk -v out="$out" '
        function flush_entry() {
            if (id == "") return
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

verify_showcase() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}"
    mkdir -p "$work_base"
    local tmp
    tmp=$(mktemp -d "${work_base}/hf-showcase-verify.XXXXXX")
    trap 'rm -rf -- "${tmp:-}"' RETURN

    # 1. Real manifest must pass with >= 10 models and render all cards.
    local cnt
    cnt=$(validate_manifest "$MANIFEST")
    render_cards "$MANIFEST" "$tmp/cards"
    local rendered
    rendered=$(find "$tmp/cards" -maxdepth 1 -type f -name '*.README.md' | wc -l)
    [ "$rendered" -eq "$cnt" ] || die "verify: rendered $rendered cards != $cnt models"

    # 2. Negative control: gated/non-permissive license on a 12-model manifest MUST fail on license check.
    sed '0,/license: apache-2.0/s//license: llama3-community/' "$MANIFEST" > "$tmp/bad_lic.yaml"
    local err_msg=""
    err_msg=$( (validate_manifest "$tmp/bad_lic.yaml") 2>&1 ) && die "verify: gated license was not refused"
    grep -Fq "non-permissive license" <<< "$err_msg" || die "verify: wrong refusal for gated license: $err_msg"

    # 3. Negative control: oversized >2500 MB model on a 12-model manifest MUST fail on size check.
    sed '0,/max_mb: 450/s//max_mb: 18000/' "$MANIFEST" > "$tmp/bad_size.yaml"
    err_msg=$( (validate_manifest "$tmp/bad_size.yaml") 2>&1 ) && die "verify: oversized >2500 MB model was not refused"
    grep -Fq "max_mb out of bounds" <<< "$err_msg" || die "verify: wrong refusal for oversized model: $err_msg"

    # 4. Negative control: vacuous (<10 models) MUST fail on anti-vacuity check.
    cat > "$tmp/vacuous.yaml" <<'EOF'
schema: apr-hf-showcase-v1
org: paiml
models:
  - id: H-1
    repo: paiml/only-one
    base: Qwen/Qwen4-0.6B-Instruct
    license: apache-2.0
    max_mb: 420
    verb: finetune
    formats: [apr, gguf]
    target: cpu
EOF
    err_msg=$( (validate_manifest "$tmp/vacuous.yaml") 2>&1 ) && die "verify: vacuous 1-model manifest was not refused"
    grep -Fq "anti-vacuity" <<< "$err_msg" || die "verify: wrong refusal for vacuous manifest: $err_msg"

    printf 'publish_hf_showcase --verify-showcase: PASS (%s models, 4/4 checks)\n' "$cnt"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --verify-showcase) MODE="verify"; shift ;;
        --manifest) [ $# -ge 2 ] || die "--manifest needs value"; MANIFEST="$2"; shift 2 ;;
        --out) [ $# -ge 2 ] || die "--out needs value"; OUT_DIR="$2"; shift 2 ;;
        *) die "unknown arg: $1" ;;
    esac
done

if [ "$MODE" = "verify" ]; then
    verify_showcase
    exit 0
fi

cnt=$(validate_manifest "$MANIFEST")
[ -n "$OUT_DIR" ] || die "missing --out <dir>"
render_cards "$MANIFEST" "$OUT_DIR"
printf 'HF_SHOWCASE_RENDERED count=%s out=%s\n' "$cnt" "$OUT_DIR"
