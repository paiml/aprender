#!/usr/bin/env bash
# Daily automated green-train release runner (invoked by .github/workflows/release.yml).
# Pure bash 3.2+ & POSIX awk (zero Python, zero declare -A).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IS_SEMVER_RE='^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})$'

run_train() {
  local repo="${GITHUB_REPOSITORY:-paiml/aprender}"
  local last_tag last_ver code sha commits cargo_ver version branch existing
  last_tag="$(git tag --list 'v[0-9]*' --sort=-v:refname | awk '/^v[0-9]+\.[0-9]+\.[0-9]+$/{print; exit}')"
  [ -n "$last_tag" ] || { echo "FAIL: no vX.Y.Z tags found" >&2; return 1; }
  last_ver="${last_tag#v}"
  # If latest tag exists in git but is not yet published on crates.io, re-drive publish_only.
  code="$(curl -sS -o /dev/null -w '%{http_code}' -A 'aprender-release-train' \
    "https://crates.io/api/v1/crates/aprender/${last_ver}")"
  if [ "$code" = "404" ]; then
    echo "Latest tag ${last_tag} is unpublished on crates.io (HTTP 404); dispatching publish_only."
    gh workflow run release.yml --repo "$repo" --ref main \
      -f version="$last_ver" -f publish_only=true -f dry_run=false
    return 0
  fi
  [ "$code" = "200" ] || { echo "FAIL: crates.io lookup for aprender ${last_ver} returned HTTP ${code}" >&2; return 1; }

  sha="$(gh run list --repo "$repo" --workflow ci.yml --branch main --status completed --limit 20 \
    --json conclusion,headSha --jq '[.[] | select(.conclusion == "success")][0].headSha // empty')"
  [ -n "$sha" ] || { echo "No completed green ci.yml run on main; skipping."; return 0; }
  commits="$(git rev-list --count "${last_tag}..${sha}")"
  [ "$commits" -gt 0 ] || { echo "No new commits since ${last_tag}; skipping."; return 0; }

  cargo_ver="$(git show "${sha}:Cargo.toml" | awk '/^\[workspace\.package\]/{i=1;next} /^\[/{i=0} i&&$1=="version"{v=$0;sub(/^[^"]*"/,"",v);sub(/".*$/,"",v);print v;exit}')"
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
  local pass=0 expected=7
  mkdir -p "$td/bin" "$td/repo/scripts/release"
  cp "$0" "$td/repo/scripts/release/release_train_run.sh"
  printf '#!/usr/bin/env bash\nexit 0\n' > "$td/repo/scripts/release_train_check.sh"
  printf '#!/usr/bin/env bash\necho "BUMP $*" >> "$ST_LOG"\n' > "$td/repo/scripts/bump-version.sh"
  chmod +x "$td/repo/scripts/release/release_train_run.sh" "$td/repo/scripts/release_train_check.sh" "$td/repo/scripts/bump-version.sh"
  cat > "$td/bin/curl" <<'STUB'
#!/usr/bin/env bash
printf '%s' "${ST_CURL_CODE:-200}"
STUB
  cat > "$td/bin/git" <<'STUB'
#!/usr/bin/env bash
case "${1:-}" in
  tag) printf '%s\n' "${ST_LAST_TAG-v0.82.0}" ;;
  rev-list) printf '%s\n' "${ST_COMMITS:-3}" ;;
  show) printf '[workspace.package]\nversion = "%s"\n' "${ST_CARGO_VER:-0.83.0-dev}" ;;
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
    local nm="$1" want_rc="$2" want_pat="$3"; shift 3
    local log="$td/$nm.log" rc=0
    : > "$log"
    env PATH="$td/bin:$PATH" ST_LOG="$log" "$@" \
      bash "$td/repo/scripts/release/release_train_run.sh" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want_rc" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want_rc" >&2; return 1; }
    if [ -n "$want_pat" ] && ! grep -qF -- "$want_pat" "$log"; then
      echo "SELF-TEST FAIL [$nm]: missing '$want_pat' in $(cat "$log")" >&2; return 1
    fi
    if [ -z "$want_pat" ] && [ -s "$log" ]; then
      echo "SELF-TEST FAIL [$nm]: unexpected action $(cat "$log")" >&2; return 1
    fi
    pass=$((pass + 1))
  }

  # 1. Unpublished tag (HTTP 404) -> dispatches publish_only even with 0 new commits
  run_case "unpublished-tag-publish-only" 0 "publish_only=true" ST_CURL_CODE=404 ST_COMMITS=0
  # 2. crates.io HTTP 500 -> fails loud
  run_case "crates-io-500-fails" 1 "" ST_CURL_CODE=500
  # 3. Main Cargo.toml has -dev suffix -> opens release/v0.83.0 PR (does NOT dispatch release)
  run_case "dev-suffix-opens-pr" 0 "GH_PR_CREATE" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0-dev
  # 4. Merged release PR (canonical 0.83.0, untagged) -> dispatches release.yml with sha
  run_case "merged-release-dispatches" 0 "version=0.83.0" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0 ST_TAG_EXISTS_RC=1
  # 5. Open release PR already exists -> skips cleanly
  run_case "open-pr-skips" 0 "" ST_CURL_CODE=200 ST_CARGO_VER=0.83.0-dev ST_OPEN_PR=9999
  # 6. Zero new commits after published tag -> skips cleanly
  run_case "zero-commits-skips" 0 "" ST_CURL_CODE=200 ST_COMMITS=0
  # 7. Anti-vacuity: no tags -> fails loud
  run_case "no-tags-fails" 1 "" ST_LAST_TAG=""

  [ "$pass" -eq "$expected" ] || { echo "SELF-TEST COUNT MISMATCH: $pass != $expected" >&2; return 1; }
  echo "SELF-TEST PASS ($pass/$expected)"
}

case "${1:-}" in
  --self-test) self_test ;;
  "") run_train ;;
  *) echo "usage: $0 [--self-test]" >&2; exit 2 ;;
esac
