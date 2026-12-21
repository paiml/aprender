#!/usr/bin/env bash
# release_train_check.sh — Pure bash/awk pre-release train gate with --self-test.
# Usage: scripts/release_train_check.sh --self-test | <X.Y.Z> <40-hex-main-sha>
set -euo pipefail; unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_CONFIG_GLOBAL GIT_CONFIG_SYSTEM GIT_CONFIG_COUNT GIT_NAMESPACE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${RELEASE_TRAIN_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
GH_REPO="${RELEASE_TRAIN_REPO:-paiml/aprender}"
DEMOS_REPO="${RELEASE_TRAIN_DEMOS_REPO:-paiml/apr-present-demos}"

read_pin() {
    tr '\r' '\n' < "$2" 2>/dev/null | awk -v s="[$1]" '$0==s{i=1;next} /^\[/{i=0} i&&$1=="version"{v=$0;sub(/^[^"]*"/,"",v);sub(/".*$/,"",v);print v;exit}'
}
check_main_sha() {
    local sha=$1 rids rid gate_ok
    [[ $sha =~ ^[0-9a-f]{40}$ ]] || { printf 'FAIL main-sha: malformed sha %s\n' "$sha" >&2; return 1; }
    rids=$(gh api "repos/${GH_REPO}/actions/workflows/ci.yml/runs?branch=main&head_sha=${sha}&status=completed&per_page=20" \
        --jq '.workflow_runs[] | select(.conclusion == "success") | .id' 2>/dev/null) || { printf 'FAIL main-sha: gh api failed\n' >&2; return 1; }
    for rid in $rids; do
        gate_ok=$(gh api "repos/${GH_REPO}/actions/runs/${rid}/jobs?per_page=100" \
            --jq '[.jobs[] | select(.name == "gate" and .conclusion == "success")] | length' 2>/dev/null) || continue
        [ -n "$gate_ok" ] && [ "$gate_ok" -ge 1 ] && { printf 'ok   main-sha: %s green (run %s)\n' "$sha" "$rid"; return 0; }
    done
    printf 'FAIL main-sha: no green ci.yml gate job for %s\n' "$sha" >&2; return 1
}
check_tools_toml() {
    local tf="${REPO_ROOT}/tools.toml" pmat_pin bashrs_pin b total=0 pmat_n=0 bashrs_n=0 bad=0 tool ver pin found
    [ -f "$tf" ] || { printf 'FAIL tools: missing %s\n' "$tf" >&2; return 1; }
    pmat_pin=$(read_pin pmat "$tf"); bashrs_pin=$(read_pin bashrs "$tf")
    [[ $pmat_pin =~ ^[0-9]+\.[0-9]+\.[0-9]+$ && $bashrs_pin =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { printf 'FAIL tools: bad pins\n' >&2; return 1; }
    for b in "${REPO_ROOT}"/scripts/*baseline*.txt; do
        [ -f "$b" ] || continue
        total=$((total + 1)); found=0
        while read -r tool ver; do
            [ -n "${tool:-}" ] || continue
            found=1
            case "$tool" in
                none) continue ;;
                pmat) pin="$pmat_pin"; pmat_n=$((pmat_n + 1)) ;;
                bashrs) pin="$bashrs_pin"; bashrs_n=$((bashrs_n + 1)) ;;
                *) printf 'FAIL tools: malformed header in %s\n' "$b" >&2; bad=1; continue ;;
            esac
            [ "$ver" = "$pin" ] || { printf 'FAIL tools: %s %s=%s != %s\n' "$b" "$tool" "$ver" "$pin" >&2; bad=1; }
        done < <(tr '\r' '\n' < "$b" | awk '
            /^[[:space:]]*#[[:space:]]*tool_version=none([[:space:]]|$)/ { print "none ok"; next }
            /^[[:space:]]*#[[:space:]]*tool_version=(pmat|bashrs)[[:space:]]+[0-9]+\.[0-9]+\.[0-9]+([[:space:]]|$)/ { sub(/^[[:space:]]*#[[:space:]]*tool_version=/,""); print $1, $2; next }
            /^[[:space:]]*#[[:space:]]*tool_version=/ { print "BAD line"; next }
            /^[[:space:]]*pmat_version:[[:space:]]*[0-9]+\.[0-9]+\.[0-9]+([[:space:]]|$)/ { print "pmat", $2; next }
            /^[[:space:]]*pmat_version:[[:space:]]*INVALID([[:space:]]|$)/ { print "none ok"; next }
            /^[[:space:]]*pmat_version:/ { print "BAD line"; next }
        ')
        [ "$found" -eq 1 ] || { printf 'FAIL tools: headerless baseline %s\n' "$b" >&2; bad=1; }
    done
    [ "$total" -gt 0 ] && [ "$pmat_n" -gt 0 ] && [ "$bashrs_n" -gt 0 ] || { printf 'FAIL tools: vacuous baselines (total=%s pmat=%s bashrs=%s)\n' "$total" "$pmat_n" "$bashrs_n" >&2; return 1; }
    [ "$bad" -eq 0 ] || return 1
    printf 'ok   tools: pmat=%s (%s) bashrs=%s (%s) across %s baselines\n' "$pmat_pin" "$pmat_n" "$bashrs_pin" "$bashrs_n" "$total"
}
check_version_and_crates_io() {
    local ver=$1 last_tag=$2 last_ver code
    [[ $ver =~ ^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$ ]] || { printf 'FAIL version: bad semver "%s"\n' "$ver" >&2; return 1; }
    [ -n "$last_tag" ] || { printf 'FAIL version: no final vX.Y.Z tag\n' >&2; return 1; }
    last_ver="${last_tag#v}"
    if [ "$ver" = "$last_ver" ] || ! printf '%s\n%s\n' "$last_ver" "$ver" | sort -V -C; then
        printf 'FAIL version: %s <= %s\n' "$ver" "$last_tag" >&2; return 1
    fi
    code=$(curl -sS --max-time 20 -H 'User-Agent: aprender-release-train (https://github.com/paiml/aprender)' \
        -o /dev/null -w '%{http_code}' "https://crates.io/api/v1/crates/aprender/${ver}" 2>/dev/null) || code="000"
    [ "$code" = "404" ] || { printf 'FAIL crates.io: aprender %s HTTP %s (want 404)\n' "$ver" "$code" >&2; return 1; }
    printf 'ok   version: %s > %s (crates.io HTTP 404)\n' "$ver" "$last_tag"
}
check_present_demos_gate() {
    local last_tag=$1 sha=$2 changed wf_state concl
    changed=$(git -C "$REPO_ROOT" diff --name-only "${last_tag}..${sha}" -- 'crates/aprender-present-*') \
        || { printf 'FAIL present-demos: git diff %s..%s failed\n' "$last_tag" "$sha" >&2; return 1; }
    [ -n "$changed" ] || { printf 'ok   present-demos: no aprender-present-* diff since %s\n' "$last_tag"; return 0; }
    wf_state=$(gh api "repos/${DEMOS_REPO}/actions/workflows" \
        --jq '.workflows[] | select(.path == ".github/workflows/ci.yml") | .state' 2>/dev/null) || wf_state=""
    [ "$wf_state" = "active" ] || { printf 'FAIL present-demos: %s ci.yml=%s\n' "$DEMOS_REPO" "${wf_state:-absent}" >&2; return 1; }
    concl=$(gh api "repos/${DEMOS_REPO}/actions/workflows/ci.yml/runs?branch=main&status=completed&per_page=1" \
        --jq '.workflow_runs[0].conclusion // empty' 2>/dev/null) || concl=""
    [ "$concl" = "success" ] || { printf 'FAIL present-demos: %s main=%s\n' "$DEMOS_REPO" "${concl:-none}" >&2; return 1; }
    printf 'ok   present-demos: %s ci.yml active & green\n' "$DEMOS_REPO"
}
check_hw_matrix_receipt() {
    local ver=$1 sha=$2 root=$3 rel="evidence/hw-matrix-parity/v${ver}-receipt.json" tmp_dir rc=0
    git -C "$root" cat-file -e "origin/main:${rel}" 2>/dev/null && git -C "$root" cat-file -e "origin/main:${rel}.sha256" 2>/dev/null || { printf 'FAIL hw-matrix: %s (or .sha256) is not committed in origin/main\n' "$rel" >&2; return 1; }
    git -C "$root" diff --quiet origin/main -- "$rel" "${rel}.sha256" 2>/dev/null || { printf 'FAIL hw-matrix: %s (or .sha256) has uncommitted edits vs origin/main\n' "$rel" >&2; return 1; }
    tmp_dir=$(mktemp -d "${TMPDIR:-/var/tmp}/hw-matrix-head.XXXXXX") || { printf 'FAIL hw-matrix: mktemp failed\n' >&2; return 1; }; git -C "$root" show "origin/main:${rel}" > "${tmp_dir}/v${ver}-receipt.json" && git -C "$root" show "origin/main:${rel}.sha256" > "${tmp_dir}/v${ver}-receipt.json.sha256" && bash "${SCRIPT_DIR}/release/hw_matrix_parity_verify.sh" --expected-sha "$sha" "${tmp_dir}/v${ver}-receipt.json" || rc=$?; rm -rf "${tmp_dir:?}"; return "$rc"
}
run_all_checks() {
    local ver=$1 sha=$2 hw_root=${3:-$(git -C "${SCRIPT_DIR}/.." rev-parse --show-toplevel 2>/dev/null || true)} last_tag
    [ -n "$hw_root" ] && [ -d "$hw_root" ] || { printf 'FAIL hw-matrix: hw_root unavailable\n' >&2; return 1; }
    last_tag=$(git -C "$REPO_ROOT" tag --list 'v[0-9]*' --sort=-v:refname | awk '/^v[0-9]+\.[0-9]+\.[0-9]+$/{print; exit}')
    check_main_sha "$sha" && check_tools_toml && check_version_and_crates_io "$ver" "$last_tag" && check_present_demos_gate "$last_tag" "$sha" && check_hw_matrix_receipt "$ver" "$sha" "$hw_root"
}
self_test() {
    local td sha short_sha nodiff_sha fails=0 n=0; unset RELEASE_TRAIN_ROOT RELEASE_TRAIN_REPO RELEASE_TRAIN_DEMOS_REPO GIT_CEILING_DIRECTORIES; GH_REPO=paiml/aprender; DEMOS_REPO=paiml/apr-present-demos
    td=$(mktemp -d "${TMPDIR:-/var/tmp}/release-train-test.XXXXXX")
    trap 'rm -rf "${td:?}"' RETURN
    mkdir -p "$td/vtmp" "$td/bin" "$td/repo/scripts" "$td/repo/crates/aprender-present-core" "$td/repo/evidence/hw-matrix-parity"; TMPDIR="$td/vtmp" bash "${SCRIPT_DIR}/release/hw_matrix_parity_verify.sh" --self-test >/dev/null && [ -z "$(ls -A "$td/vtmp")" ] || { printf 'FAIL hw_matrix_parity_verify --self-test or scratch leak\n' >&2; return 1; }
    cat > "$td/bin/gh" <<'STUB'
#!/usr/bin/env bash
ep="$2"; jq_expr=""
while [ "$#" -gt 0 ]; do [ "$1" = "--jq" ] && jq_expr="$2"; shift; done
case "$ep" in
  *"workflows/ci.yml/runs?branch=main&head_sha="*) json="{\"workflow_runs\":[{\"id\":100,\"conclusion\":\"failure\"},{\"id\":101,\"conclusion\":\"${FX_CI:-success}\"}]}" ;;
  *"actions/runs/100/jobs"*) json='{"jobs":[{"name":"gate","conclusion":"success"}]}' ;;
  *"actions/runs/101/jobs"*) json="{\"jobs\":[{\"name\":\"lint\",\"conclusion\":\"success\"},{\"name\":\"gate\",\"conclusion\":\"${FX_GATE:-success}\"}]}" ;;
  *"apr-present-demos/actions/workflows"*"runs"*) json="{\"workflow_runs\":[{\"conclusion\":\"${FX_DEMOS_RUN:-success}\"}]}" ;;
  *"apr-present-demos/actions/workflows"*) json="{\"workflows\":[{\"path\":\".github/workflows/pages.yml\",\"state\":\"active\"},{\"path\":\".github/workflows/ci.yml\",\"state\":\"${FX_DEMOS_WF:-active}\"}]}" ;;
  *) exit 1 ;;
esac
printf '%s\n' "$json" | jq -r "$jq_expr"
STUB
    printf '#!/usr/bin/env bash\nprintf "%%s" "${FX_CRATES:-404}"\n' > "$td/bin/curl"
    chmod +x "$td/bin/gh" "$td/bin/curl"
    git -C "$td/repo" -c core.hooksPath=/dev/null init -q
    printf '[pmat]\nversion = "3.44.0"\n[bashrs]\nversion = "7.4.2"\n' > "$td/repo/tools.toml"
    printf '# tool_version=pmat 3.44.0\n0\n' > "$td/repo/scripts/pmat_baseline.txt"
    printf '# tool_version=bashrs 7.4.2\n0\n' > "$td/repo/scripts/bashrs_baseline.txt"
    printf '# tool_version=none (grep)\n0\n' > "$td/repo/scripts/none_baseline.txt"
    printf 'pmat_version: INVALID\n' > "$td/repo/scripts/invalid_baseline.txt"
    printf 'pmat_version: 3.44.0\n' > "$td/repo/scripts/stamped_baseline.txt"
    git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null add -A
    git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -q -m init
    git -C "$td/repo" tag v0.9.0; git -C "$td/repo" tag v0.82.0; git -C "$td/repo" tag v0.100.0
    printf '// change\n' > "$td/repo/crates/aprender-present-core/lib.rs"
    git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null add -A
    git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -q -m present
    sha=$(git -C "$td/repo" rev-parse HEAD); short_sha=$(git -C "$td/repo" rev-parse --short=8 HEAD)
    nodiff_sha=$(git -C "$td/repo" rev-parse v0.100.0)
    seal_receipt() {
        local r="$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json"
        mkdir -p "$td/repo/evidence/hw-matrix-parity"
        printf '{"schema_version":"hw-matrix-parity-v1","git_sha":"%s","cells":[{"host":"gx10","model":"Qwen4","mode":"run","device":"cuda","correctness":"ok","fell_back":false,"apr_tps_100":5600,"llama_tps_100":5530,"status":"PASS","brick_profile":{"source":"apr_profile_json","derived":false,"bricks":[{"name":"moe","ms_per_tok":6.2}]}}]}\n' "$1" > "$r"
        if command -v sha256sum >/dev/null 2>&1; then sha256sum "$r" | awk '{print $1 "  v0.101.0-receipt.json"}' > "${r}.sha256"
        else shasum -a 256 "$r" | awk '{print $1 "  v0.101.0-receipt.json"}' > "${r}.sha256"; fi
        [ "${2:-commit}" = "nocommit" ] || { git -C "$td/repo" add -f "$r" "${r}.sha256" && git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -q -m "receipt" --allow-empty && { [ "${2:-commit}" = "headonly" ] || git -C "$td/repo" update-ref refs/remotes/origin/main HEAD; }; }
    }
    seal_receipt "$sha"
    assert_rc() {
        local want=$1 label=$2 ver=$3 s=${4:-$sha} pat=${5:-} rc=0 out; n=$((n + 1))
        [ -n "$pat" ] || { [ "$want" -eq 0 ] && pat="PASS: hw-matrix-parity" || pat="FAIL "; }
        out=$( export PATH="$td/bin:$PATH"; REPO_ROOT="$td/repo"; run_all_checks "$ver" "$s" "$td/repo" 2>&1 ) || rc=$?
        if [ "$rc" -eq "$want" ] && [[ $out == *"$pat"* ]]; then printf 'ok   row %s (rc=%s) %s\n' "$n" "$rc" "$label"
        else printf 'FAIL row %s (rc=%s want=%s pat=%s) %s :: %s\n' "$n" "$rc" "$want" "$pat" "$label" "$out" >&2; fails=1; fi
    }
    mkdir -p "$td/hwtmp"; TMPDIR="$td/hwtmp" assert_rc 0 "green train (> v0.100.0) + none/INVALID/stamped baselines + present-demos + hw-matrix" 0.101.0; [ -z "$(ls -A "$td/hwtmp")" ] || { printf 'FAIL scratch dir leaked in %s\n' "$td/hwtmp" >&2; fails=1; }
    seal_receipt "$nodiff_sha"
    FX_DEMOS_RUN=failure assert_rc 0 "no aprender-present-* diff skips present-demos even if red" 0.101.0 "$nodiff_sha" "no aprender-present-* diff"
    seal_receipt "$sha"
    assert_rc 1 "hw-matrix receipt sha mismatch fails" 0.101.0 "$nodiff_sha" "receipt predicate failed"
    seal_receipt "$nodiff_sha" nocommit; assert_rc 1 "committed-then-edited hw-matrix receipt fails" 0.101.0 "$nodiff_sha" "has uncommitted edits vs origin/main"; git -C "$td/repo" add -f "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json" "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256"; assert_rc 1 "staged edit to committed hw-matrix receipt fails" 0.101.0 "$nodiff_sha" "has uncommitted edits vs origin/main"; git -C "$td/repo" reset -q HEAD -- evidence/hw-matrix-parity/v0.101.0-receipt.json evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256; git -C "$td/repo" checkout -q HEAD -- evidence/hw-matrix-parity/v0.101.0-receipt.json evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256; printf '0000000000000000000000000000000000000000000000000000000000000000  v0.101.0-receipt.json\n' > "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256"; assert_rc 1 "committed receipt with edited .sha256 fails" 0.101.0 "$sha" "has uncommitted edits vs origin/main"
    git -C "$td/repo" update-index --force-remove evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256 >/dev/null && git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm "drop-seal" && git -C "$td/repo" update-ref refs/remotes/origin/main HEAD; seal_receipt "$sha" nocommit; assert_rc 1 "committed receipt with untracked .sha256 fails" 0.101.0 "$sha" "not committed in origin/main"
    seal_receipt "$sha"; git -C "$td/repo" update-index --force-remove evidence/hw-matrix-parity/v0.101.0-receipt.json >/dev/null && git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm "drop-rcpt" && git -C "$td/repo" update-ref refs/remotes/origin/main HEAD; seal_receipt "$sha" nocommit; assert_rc 1 "committed .sha256 with untracked receipt fails" 0.101.0 "$sha" "not committed in origin/main"; git -C "$td/repo" update-index --force-remove evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256 >/dev/null && git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm "drop" && git -C "$td/repo" update-ref refs/remotes/origin/main HEAD
    seal_receipt "$sha" nocommit; git -C "$td/repo" add -f "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json" "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256"; assert_rc 1 "staged-but-uncommitted hw-matrix receipt fails" 0.101.0 "$sha" "not committed in origin/main"
    rm -f "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json" "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256"
    assert_rc 1 "missing hw-matrix receipt fails" 0.101.0 "$sha" "not committed in origin/main"
    seal_receipt "$sha" headonly; assert_rc 1 "feature-branch HEAD commit not in origin/main fails" 0.101.0 "$sha" "not committed in origin/main"; seal_receipt "$sha"; git -C "$td/repo" update-index --skip-worktree evidence/hw-matrix-parity/v0.101.0-receipt.json evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256; seal_receipt "$nodiff_sha" nocommit; assert_rc 1 "skip-worktree working-tree edit cannot bypass origin/main blob verification" 0.101.0 "$nodiff_sha" "receipt predicate failed"; git -C "$td/repo" update-index --no-skip-worktree evidence/hw-matrix-parity/v0.101.0-receipt.json evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256; git -C "$td/repo" checkout -q HEAD -- evidence/hw-matrix-parity/v0.101.0-receipt.json evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256
    install -d "$td/defrepo/scripts/release"; install -m 755 "$0" "$td/defrepo/scripts/release_train_check.sh"; install -m 755 "${SCRIPT_DIR}/release/hw_matrix_parity_verify.sh" "$td/defrepo/scripts/release/hw_matrix_parity_verify.sh"; git -C "$td/defrepo" -c core.hooksPath=/dev/null init -q; git -C "$td/defrepo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false add -A && git -C "$td/defrepo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm init && git -C "$td/defrepo" update-ref refs/remotes/origin/main HEAD; n=$((n + 1)); local drc=0 dout=""; dout=$( sh -c 'cd "$1" && shift && exec "$@"' _ "$td/repo" env PATH="$td/bin:$PATH" RELEASE_TRAIN_ROOT="$td/repo" bash "$td/defrepo/scripts/release_train_check.sh" 0.101.0 "$sha" 2>&1 ) || drc=$?; [ "$drc" -eq 1 ] && [[ $dout == *"not committed in origin/main"* ]] && printf 'ok   row %s (rc=%s) default hw_root ignores cwd and REPO_ROOT (negative control)\n' "$n" "$drc" || { printf 'FAIL row %s default hw_root neg :: %s\n' "$n" "$dout" >&2; fails=1; }; install -d "$td/defrepo/evidence/hw-matrix-parity"; install -m 644 "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json" "$td/defrepo/evidence/hw-matrix-parity/v0.101.0-receipt.json"; install -m 644 "$td/repo/evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256" "$td/defrepo/evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256"; git -C "$td/defrepo" -c core.hooksPath=/dev/null add -A && git -C "$td/defrepo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm rcpt && git -C "$td/defrepo" update-ref refs/remotes/origin/main HEAD; git -C "$td/repo" update-index --force-remove evidence/hw-matrix-parity/v0.101.0-receipt.json evidence/hw-matrix-parity/v0.101.0-receipt.json.sha256 >/dev/null && git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm drop2 && git -C "$td/repo" update-ref refs/remotes/origin/main HEAD; n=$((n + 1)); drc=0; printf '[bad\n' > "$td/bad.gitconfig"; dout=$( sh -c 'cd "$1" && shift && exec "$@"' _ "$td/repo" env PATH="$td/bin:$PATH" RELEASE_TRAIN_ROOT="$td/repo" GIT_DIR=/nonexistent GIT_WORK_TREE=/nonexistent GIT_INDEX_FILE=/nonexistent GIT_CONFIG_GLOBAL="$td/bad.gitconfig" GIT_CONFIG_SYSTEM="$td/bad.gitconfig" GIT_CONFIG_COUNT=1 GIT_NAMESPACE=evil GIT_COMMON_DIR=/nonexistent GIT_OBJECT_DIRECTORY=/nonexistent bash "$td/defrepo/scripts/release_train_check.sh" 0.101.0 "$sha" 2>&1 ) || drc=$?; [ "$drc" -eq 0 ] && [[ $dout == *"PASS: hw-matrix-parity"* ]] && printf 'ok   row %s (rc=%s) default hw_root uses SCRIPT_DIR/.. even when cwd lacks receipt (positive control)\n' "$n" "$drc" || { printf 'FAIL row %s default hw_root pos :: %s\n' "$n" "$dout" >&2; fails=1; }; seal_receipt "$sha"; printf '#!/usr/bin/env bash\necho "FAIL: stubbed verifier self-test" >&2; exit 1\n' > "$td/defrepo/scripts/release/hw_matrix_parity_verify.sh"; n=$((n + 1)); drc=0; dout=$( bash "$td/defrepo/scripts/release_train_check.sh" --self-test 2>&1 ) || drc=$?; [ "$drc" -eq 1 ] && [[ $dout == *"stubbed verifier self-test"* ]] && printf 'ok   row %s (rc=%s) failing verifier --self-test propagates rc=1\n' "$n" "$drc" || { printf 'FAIL row %s verifier self-test propagation :: %s\n' "$n" "$dout" >&2; fails=1; }; TMPDIR="$td/no_such_tmp_dir" assert_rc 1 "unwritable TMPDIR fails mktemp cleanly" 0.101.0 "$sha" "FAIL hw-matrix: mktemp failed"; install -d "$td/nogit/scripts/release"; install -m 755 "$0" "$td/nogit/scripts/release_train_check.sh"; install -m 755 "${SCRIPT_DIR}/release/hw_matrix_parity_verify.sh" "$td/nogit/scripts/release/hw_matrix_parity_verify.sh"; n=$((n + 1)); drc=0; dout=$( sh -c 'cd "$1" && shift && exec "$@"' _ "$td/repo" env GIT_CEILING_DIRECTORIES="$td" PATH="$td/bin:$PATH" RELEASE_TRAIN_ROOT="$td/repo" bash "$td/nogit/scripts/release_train_check.sh" 0.101.0 "$sha" 2>&1 ) || drc=$?; [ "$drc" -eq 1 ] && [[ $dout == *"hw_root unavailable"* ]] && printf 'ok   row %s (rc=%s) script outside git repo refuses empty hw_root\n' "$n" "$drc" || { printf 'FAIL row %s nogit hw_root :: %s\n' "$n" "$dout" >&2; fails=1; }; ( fails=0; assert_rc 1 "neg-rc" 0.101.0 "$sha" "PASS: hw-matrix-parity" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) && ( fails=0; assert_rc 0 "neg-pat" 0.101.0 "$sha" "NO_SUCH_SUBSTR" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) && ( fails=0; assert_rc 0 "neg-glob" 0.101.0 "$sha" "PASS: hw-matrix-*" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) && ( run_all_checks() { printf 'silent-err\n'; return 1; }; fails=0; assert_rc 1 "neg-def-fail" 0.101.0 "$sha" "" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) && ( run_all_checks() { printf 'silent-ok\n'; return 0; }; fails=0; assert_rc 0 "neg-def-pass" 0.101.0 "$sha" "" >/dev/null 2>&1; [ "$fails" -eq 1 ] ) || { printf 'FAIL assert_rc negative control\n' >&2; fails=1; }
    assert_rc 1 "short sha fails 40-hex regex (revert-sensitive)" 0.101.0 "$short_sha" "FAIL main-sha:"
    FX_CI=failure assert_rc 1 "red main CI fails" 0.101.0 "$sha" "FAIL main-sha:"
    FX_GATE=failure assert_rc 1 "failed gate job fails" 0.101.0 "$sha" "FAIL main-sha:"
    assert_rc 1 "version <= last tag (v0.100.0) fails" 0.100.0 "$sha" "FAIL version:"
    assert_rc 1 "leading-zero version 0.100.00 fails" 0.100.00 "$sha" "FAIL version:"
    assert_rc 1 "oversized semver component fails" 99999999999999999999999.0.0 "$sha" "FAIL version:"; assert_rc 1 "7-digit major fails {0,5}" 1234567.0.0 "$sha" "FAIL version:"; assert_rc 1 "6-digit major passes {0,5} (fails at hw-matrix)" 999999.0.0 "$sha" "not committed in origin/main"; assert_rc 1 "7-digit minor fails {0,5}" 0.1234567.0 "$sha" "FAIL version:"; assert_rc 1 "6-digit minor passes {0,5} (fails at hw-matrix)" 0.999999.0 "$sha" "not committed in origin/main"; assert_rc 1 "7-digit patch fails {0,5}" 0.100.1234567 "$sha" "FAIL version:"; assert_rc 1 "6-digit patch passes {0,5} (fails at hw-matrix)" 0.100.999999 "$sha" "not committed in origin/main"
    assert_rc 1 "0.83.0 < v0.100.0 kills hardcoded v0.82.0 / lexical tag sort" 0.83.0 "$sha" "FAIL version:"; assert_rc 1 "0.9.0 < v0.100.0 numeric semver fails" 0.9.0 "$sha" "FAIL version:"
    FX_CRATES=200 assert_rc 1 "already on crates.io (200) fails" 0.101.0 "$sha" "FAIL crates.io:"; FX_CRATES=429 assert_rc 1 "crates.io 429 fails closed" 0.101.0 "$sha" "FAIL crates.io:"
    FX_CRATES=503 assert_rc 1 "crates.io 503 fails closed" 0.101.0 "$sha" "FAIL crates.io:"
    FX_CRATES=000 assert_rc 1 "crates.io 000 timeout fails closed" 0.101.0 "$sha" "FAIL crates.io:"
    FX_DEMOS_WF=disabled assert_rc 1 "present-demos ci.yml disabled fails" 0.101.0 "$sha" "FAIL present-demos:"
    FX_DEMOS_RUN=failure assert_rc 1 "present-demos red fails" 0.101.0 "$sha" "FAIL present-demos:"; orig_br=$(git -C "$td/repo" rev-parse --abbrev-ref HEAD) && git -C "$td/repo" checkout -qb term-br v0.100.0 && mkdir -p "$td/repo/crates/aprender-present-terminal" && printf '// term\n' > "$td/repo/crates/aprender-present-terminal/lib.rs" && git -C "$td/repo" -c core.hooksPath=/dev/null add crates/aprender-present-terminal/lib.rs && git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm term && term_sha=$(git -C "$td/repo" rev-parse HEAD) && git -C "$td/repo" checkout -qb core-br v0.100.0 && mkdir -p "$td/repo/crates/aprender-core" && printf '// core\n' > "$td/repo/crates/aprender-core/lib.rs" && git -C "$td/repo" -c core.hooksPath=/dev/null add crates/aprender-core/lib.rs && git -C "$td/repo" -c user.name=t -c user.email=t@t -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm core && core_sha=$(git -C "$td/repo" rev-parse HEAD) && git -C "$td/repo" checkout -q "$orig_br"; FX_DEMOS_RUN=failure assert_rc 1 "present-terminal diff triggers present-demos (pathspec glob)" 0.101.0 "$term_sha" "FAIL present-demos:"; seal_receipt "$core_sha"; FX_DEMOS_RUN=failure assert_rc 0 "non-present aprender-core diff skips present-demos (no broadening)" 0.101.0 "$core_sha" "no aprender-present-* diff"; seal_receipt "$sha"; git -C "$td/repo" tag v0.200.0-rc.1; assert_rc 0 "prerelease tag v0.200.0-rc.1 ignored by final-tag regex" 0.101.0 "$sha" "PASS: hw-matrix-parity"; git -C "$td/repo" tag -d v0.200.0-rc.1 >/dev/null; n=$((n + 1)); drc=0; dout=$(bash "$0" 0.101.0 "$sha" extra 2>&1) || drc=$?; [ "$drc" -eq 2 ] && [[ $dout == *"usage:"* ]] && printf 'ok   row %s (rc=%s) extra CLI arg returns usage rc=2\n' "$n" "$drc" || { printf 'FAIL row %s cli extra :: %s\n' "$n" "$dout" >&2; fails=1; }; n=$((n + 1)); drc=0; dout=$(bash "$0" 0.101.0 2>&1) || drc=$?; [ "$drc" -eq 2 ] && [[ $dout == *"usage:"* ]] && printf 'ok   row %s (rc=%s) missing CLI arg returns usage rc=2\n' "$n" "$drc" || { printf 'FAIL row %s cli missing :: %s\n' "$n" "$dout" >&2; fails=1; }
    printf '# tool_version=none\npmat_version: 3.40.0\n' > "$td/repo/scripts/none_baseline.txt"; assert_rc 1 "hidden pmat_version drift after tool_version=none fails" 0.101.0 "$sha" "FAIL tools:"
    printf '# tool_version=none\rpmat_version: 3.40.0\r' > "$td/repo/scripts/none_baseline.txt"; assert_rc 1 "CR-only hidden pmat_version drift fails" 0.101.0 "$sha" "FAIL tools:"
    printf '# tool_version=none (grep)\n0\n' > "$td/repo/scripts/none_baseline.txt"; printf '# tool_version=pmat 3.44.0\npmat_version: 3.40.0\n' > "$td/repo/scripts/pmat_baseline.txt"; assert_rc 1 "second drifted header in same file fails" 0.101.0 "$sha" "FAIL tools:"
    printf '# tool_version=pmat 3.44.0\n  # tool_version=pmat 3.40.0\n' > "$td/repo/scripts/pmat_baseline.txt"; assert_rc 1 "indented drifted tool_version header fails" 0.101.0 "$sha" "FAIL tools:"
    printf '# tool_version=pmat v3.44.0\n0\n' > "$td/repo/scripts/pmat_baseline.txt"; assert_rc 1 "malformed tool_version header fails" 0.101.0 "$sha" "FAIL tools:"
    printf '# tool_version=pmat 3.44.0\n0\n' > "$td/repo/scripts/pmat_baseline.txt"; printf '0\n' > "$td/repo/scripts/headerless_baseline.txt"; assert_rc 1 "headerless baseline fails" 0.101.0 "$sha" "FAIL tools:"
    rm -f "$td/repo/scripts/headerless_baseline.txt" "$td/repo/scripts/pmat_baseline.txt" "$td/repo/scripts/stamped_baseline.txt"; assert_rc 1 "bashrs-only (missing pmat) fails" 0.101.0 "$sha" "FAIL tools:"; printf '# tool_version=pmat 3.44.0\n0\n' > "$td/repo/scripts/pmat_baseline.txt"; rm -f "$td/repo/scripts/bashrs_baseline.txt"; assert_rc 1 "pmat-only (missing bashrs) fails" 0.101.0 "$sha" "FAIL tools:"
    rm -f "$td/repo/scripts/"*baseline*.txt; assert_rc 1 "zero baselines fails (anti-vacuity)" 0.101.0 "$sha" "FAIL tools:"
    git -C "$td/repo" tag -d v0.9.0 v0.82.0 v0.100.0 >/dev/null; printf '# tool_version=pmat 3.44.0\n0\n' > "$td/repo/scripts/pmat_baseline.txt"; printf '# tool_version=bashrs 7.4.2\n0\n' > "$td/repo/scripts/bashrs_baseline.txt"; assert_rc 1 "no final tag fails" 0.101.0 "$sha" "FAIL version:"
    [ "$n" -eq 52 ] || { printf 'SELF-TEST FAILED (n=%s want=52)\n' "$n" >&2; return 1; }; [ "$fails" -eq 0 ] || { printf 'SELF-TEST FAILED (fails=%s)\n' "$fails" >&2; return 1; }
    printf 'SELF-TEST PASSED (%s/%s)\n' "$n" "$n"
}
case "${1:-}" in
    --self-test) self_test ;;
    *) [ "$#" -eq 2 ] || { printf 'usage: %s --self-test | <X.Y.Z> <40-hex-sha>\n' "$0" >&2; exit 2; }; run_all_checks "$1" "$2" ;;
esac
