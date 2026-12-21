#!/usr/bin/env bash
# Daily automated green-train release runner (invoked by .github/workflows/release.yml).
# Pure bash 3.2+ & POSIX awk (zero Python, zero declare -A).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IS_SEMVER_RE='^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$'
IS_CARGO_VER_RE='^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})(-dev)?$'

run_train() {
  local repo="${GITHUB_REPOSITORY:-paiml/aprender}"
  local last_tag last_ver code sha commits cargo_ver version branch existing
  last_tag="$(git tag --list 'v[0-9]*' --sort=-v:refname | awk '/^v[0-9]+\.[0-9]+\.[0-9]+$/{print; exit}')"
  [ -n "$last_tag" ] || { echo "FAIL: no vX.Y.Z tags found" >&2; return 1; }
  last_ver="${last_tag#v}"
  # If latest tag exists in git but is not yet published on crates.io, re-drive publish_only AND stay red until published.
  code="$(curl -sS -o /dev/null -w '%{http_code}' -A 'aprender-release-train' \
    "https://crates.io/api/v1/crates/aprender/${last_ver}" || echo "000")"
  if [ "$code" = "404" ]; then
    echo "FAIL: latest tag ${last_tag} is unpublished on crates.io (HTTP 404); dispatching publish_only and exiting red." >&2
    gh workflow run release.yml --repo "$repo" --ref main \
      -f version="$last_ver" -f publish_only=true -f dry_run=false
    return 1
  fi
  [ "$code" = "200" ] || { echo "FAIL: crates.io lookup for aprender ${last_ver} returned HTTP ${code}" >&2; return 1; }

  sha="$(gh run list --repo "$repo" --workflow ci.yml --branch main --status completed --limit 20 \
    --json conclusion,headSha --jq '[.[] | select(.conclusion == "success")][0].headSha // empty')"
  [ -n "$sha" ] || { echo "No completed green ci.yml run on main; skipping."; return 0; }
  commits="$(git rev-list --count "${last_tag}..${sha}")"
  [ "$commits" -gt 0 ] || { echo "No new commits since ${last_tag}; skipping."; return 0; }

  cargo_ver="$(git show "${sha}:Cargo.toml" | awk '/^\[workspace\.package\]/{i=1;next} /^\[/{i=0} i&&$1=="version"{v=$0;sub(/^[^"]*"/,"",v);sub(/".*$/,"",v);print v;exit}')"
  [ -n "$cargo_ver" ] || { echo "FAIL: missing workspace.package.version in ${sha}:Cargo.toml" >&2; return 1; }
  printf '%s\n' "$cargo_ver" | grep -qE "$IS_CARGO_VER_RE" || { echo "FAIL: malformed workspace version '${cargo_ver}' in ${sha}:Cargo.toml" >&2; return 1; }
  # Only dispatch merged-release when Cargo.toml holds a canonical X.Y.Z (never X.Y.Z-dev).
  if printf '%s\n' "$cargo_ver" | grep -qE "$IS_SEMVER_RE" \
     && [ "v${cargo_ver}" != "$last_tag" ] \
     && ! git rev-parse --verify "refs/tags/v${cargo_ver}" >/dev/null 2>&1; then
    bash "$ROOT/scripts/release_train_check.sh" --self-test
    bash "$ROOT/scripts/release_train_check.sh" "$cargo_ver" "$sha"
    gh workflow run release.yml --repo "$repo" --ref main \
      -f version="$cargo_ver" -f sha="$sha" -f dry_run=false
    return 0
  fi

  version="$(awk -F. '{printf "%d.%d.0", $1, $2+1}' <<< "$last_ver")"
  branch="release/v${version}"
  existing="$(gh pr list --repo "$repo" --head "$branch" --state open --json number --jq '.[0].number // empty')"
  if [ -n "$existing" ]; then
    echo "Release PR #${existing} already open for ${branch}; skipping."
    return 0
  fi
  bash "$ROOT/scripts/release_train_check.sh" --self-test
  bash "$ROOT/scripts/release_train_check.sh" "$version" "$sha"
  git checkout -B "$branch" "$sha"
  bash "$ROOT/scripts/bump-version.sh" "$version"
  git config user.name "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  git add -A
  git commit -m "chore(release): bump version to v${version}"
  git push origin "$branch"
  gh pr create --repo "$repo" --base main --head "$branch" \
    --title "chore(release): v${version}" \
    --body "Automated green-train release PR for \`v${version}\` from green \`main\` commit \`${sha}\` (${commits} commits since \`${last_tag}\`). Verified by \`scripts/release_train_check.sh\`."
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/rel-train-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0 expected=15
  mkdir -p "$td/bin" "$td/repo/scripts/release"
  cp "$0" "$td/repo/scripts/release/release_train_run.sh"
  printf '#!/usr/bin/env bash\nexit "${ST_CHECK_RC:-0}"\n' > "$td/repo/scripts/release_train_check.sh"
  printf '#!/usr/bin/env bash\necho "BUMP $*" >> "$ST_LOG"\n' > "$td/repo/scripts/bump-version.sh"
  chmod +x "$td/repo/scripts/release/release_train_run.sh" "$td/repo/scripts/release_train_check.sh" "$td/repo/scripts/bump-version.sh"
  cat > "$td/bin/curl" <<'STUB'
#!/usr/bin/env bash
[ "${ST_CURL_FAIL:-0}" = "1" ] && exit 7
printf '%s' "${ST_CURL_CODE:-200}"
STUB
  cat > "$td/bin/git" <<'STUB'
#!/usr/bin/env bash
case "${1:-}" in
  tag)
    case "$*" in *--sort=-v:refname*) printf '%s\n' "${ST_LAST_TAG-v0.82.0}" ;; *) printf 'v0.99.0\n' ;; esac ;;
  rev-list) printf '%s\n' "${ST_COMMITS:-3}" ;;
  show) printf '[workspace.package]\nversion = "%s"\n' "${ST_CARGO_VER-0.83.0-dev}" ;;
  rev-parse) exit "${ST_TAG_EXISTS_RC:-1}" ;;
  checkout|config|add|commit|push) echo "GIT $*" >> "$ST_LOG" ;;
  *) exit 1 ;;
esac
STUB
  cat > "$td/bin/gh" <<'STUB'
#!/usr/bin/env bash
case "${1:-} ${2:-}" in
  "run list") printf '%s\n' "${ST_SHA:-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa}" ;;
  "pr list") printf '%s\n' "${ST_OPEN_PR:-}" ;;
  "workflow run") echo "GH_WORKFLOW $*" >> "$ST_LOG" ;;
  "pr create") echo "GH_PR_CREATE $*" >> "$ST_LOG" ;;
  *) exit 1 ;;
esac
STUB
  chmod +x "$td/bin/curl" "$td/bin/git" "$td/bin/gh"

  run_case() {
    local nm="$1" want_rc="$2" want_p1="$3" want_p2="$4"; shift 4
    local log="$td/$nm.log" rc=0
    : > "$log"
    env PATH="$td/bin:$PATH" ST_LOG="$log" "$@" \
      bash "$td/repo/scripts/release/release_train_run.sh" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want_rc" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want_rc" >&2; return 1; }
    [ -z "$want_p1" ] || grep -qF -- "$want_p1" "$log" || { echo "SELF-TEST FAIL [$nm]: missing '$want_p1' in $(cat "$log")" >&2; return 1; }
    [ -z "$want_p2" ] || grep -qF -- "$want_p2" "$log" || { echo "SELF-TEST FAIL [$nm]: missing '$want_p2' in $(cat "$log")" >&2; return 1; }
    [ -n "$want_p1" ] || [ ! -s "$log" ] || { echo "SELF-TEST FAIL [$nm]: unexpected action $(cat "$log")" >&2; return 1; }
    pass=$((pass + 1))
  }

  run_case "unpublished-tag-red-publish-only" 1 "publish_only=true" "dry_run=false" ST_CURL_CODE=404 ST_COMMITS=0
  run_case "crates-io-500-fails" 1 "" "" ST_CURL_CODE=500
  run_case "crates-io-429-fails" 1 "" "" ST_CURL_CODE=429
  run_case "crates-io-curl-err-fails" 1 "" "" ST_CURL_FAIL=1
  run_case "dev-suffix-opens-v0-83-0-pr" 0 "GH_PR_CREATE" "release/v0.83.0" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0-dev
  run_case "cargo-eq-last-tag-opens-pr" 0 "GH_PR_CREATE" "release/v0.83.0" ST_CURL_CODE=200 ST_CARGO_VER=0.82.0
  run_case "semver-sort-v0-100-opens-v0-101" 0 "GH_PR_CREATE" "release/v0.101.0" ST_CURL_CODE=200 ST_LAST_TAG=v0.100.0 ST_CARGO_VER=0.101.0-dev
  run_case "merged-release-dispatches-sha" 0 "sha=aaaa" "dry_run=false" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0 ST_TAG_EXISTS_RC=1
  run_case "check-fails-blocks-dispatch" 1 "" "" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0 ST_CHECK_RC=1
  run_case "check-fails-blocks-pr" 1 "" "" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0-dev ST_CHECK_RC=1
  run_case "empty-cargo-ver-fails" 1 "" "" ST_CURL_CODE=200 ST_CARGO_VER=""
  run_case "malformed-cargo-ver-fails" 1 "" "" ST_CURL_CODE=200 ST_CARGO_VER="not-a-semver"
  run_case "open-pr-skips" 0 "" "" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0-dev ST_OPEN_PR=9999
  run_case "zero-commits-skips" 0 "" "" ST_CURL_CODE=200 ST_COMMITS=0
  run_case "no-tags-fails" 1 "" "" ST_LAST_TAG=""

  [ "$pass" -eq "$expected" ] || { echo "SELF-TEST COUNT MISMATCH: $pass != $expected" >&2; return 1; }
  echo "SELF-TEST PASS ($pass/$expected)"
}

case "${1:-}" in
  --self-test) self_test ;;
  "") run_train ;;
  *) echo "usage: $0 [--self-test]" >&2; exit 2 ;;
esac
