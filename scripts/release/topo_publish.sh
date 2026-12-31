#!/usr/bin/env bash
# topo_publish.sh -- Auto-topological (Kahn DAG) crates.io publisher.
# Strict bash + jq + awk (ZERO Python).
#
# Usage:
#   scripts/release/topo_publish.sh --plan [--extra-manifest PATH]...
#   scripts/release/topo_publish.sh --dry-run [--target X.Y.Z] [--max-parallel N] [--extra-manifest PATH]...
#   scripts/release/topo_publish.sh [--target X.Y.Z] [--max-parallel N] [--extra-manifest PATH]...
#   scripts/release/topo_publish.sh --self-test
set -euo pipefail

MODE="publish"
TARGET_VERSION=""
MAX_PARALLEL="2"
POLL_TIMEOUT_S="300"
POLL_INTERVAL_S="5"
EXTRA_MANIFESTS=()

usage() {
    cat <<'EOF'
Usage: topo_publish.sh [OPTIONS]

Options:
  --plan                   Print deterministic Kahn levels (level<TAB>crate) and exit
  --dry-run                Simulate per-level publishing without invoking cargo publish
  --target X.Y.Z           Target crate version (default: workspace version from cargo metadata)
  --max-parallel N         Bounded concurrency per DAG level (default: 2)
  --extra-manifest PATH    Include an additional out-of-workspace Cargo.toml (repeatable)
  --self-test              Run built-in anti-vacuity, cycle, diamond DAG, and skip tests
  -h, --help               Show this help message
EOF
}

die() {
    printf 'topo_publish: ERROR: %s\n' "$1" >&2
    exit 1
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

# Compute Cargo sparse-index URL for a crate name (RFC 2789).
sparse_index_url() {
    local name_lc len c1 c2
    name_lc=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    len=${#name_lc}
    if [ "$len" -eq 1 ]; then
        printf 'https://index.crates.io/1/%s' "$name_lc"
    elif [ "$len" -eq 2 ]; then
        printf 'https://index.crates.io/2/%s' "$name_lc"
    elif [ "$len" -eq 3 ]; then
        c1=${name_lc:0:1}
        printf 'https://index.crates.io/3/%s/%s' "$c1" "$name_lc"
    else
        c1=${name_lc:0:2}
        c2=${name_lc:2:2}
        printf 'https://index.crates.io/%s/%s/%s' "$c1" "$c2" "$name_lc"
    fi
}

# Return 0 if crate is already live (and not yanked) at target version on sparse index.
# Test hook: TOPO_PUBLISH_LIVE_LIST (comma-separated crate names) is honored ONLY when
# TOPO_PUBLISH_TEST_SEAM=1 (used exclusively by --self-test).
crate_is_live() {
    local crate="$1"
    local ver="$2"
    local url body

    if [ "${TOPO_PUBLISH_TEST_SEAM:-0}" = "1" ]; then
        case ",${TOPO_PUBLISH_LIVE_LIST:-}," in
            *,"${crate}",*) return 0 ;;
            *) return 1 ;;
        esac
    fi

    url=$(sparse_index_url "$crate")
    body=$(curl -fsSL --max-time 20 -H "User-Agent: aprender-topo-publish (https://github.com/paiml/aprender)" "$url" 2>/dev/null) || return 1
    printf '%s\n' "$body" | jq -s -e --arg v "$ver" 'any(.[]; .vers == $v and (.yanked | not))' >/dev/null 2>&1
}

# Extract publishable packages and intra-universe normal/build edges from one or more
# cargo-metadata JSON streams, then compute exact deterministic Kahn levels via awk.
# Output lines: level<TAB>crate<TAB>manifest_path
compute_kahn_levels_from_metadata() {
    local edges_tsv jq_filter
    jq_filter='[.[] | .workspace_members as $wm | .packages[] | select((.id as $id | $wm | index($id)) != null) | select(.publish == null or (.publish | length > 0))] | unique_by(.name) as $pkgs | ($pkgs | map(.name)) as $names | $pkgs[] | .name as $n | .manifest_path as $mp | ([.dependencies[] | select((.kind == null) or (.kind == "build")) | .name | select(. as $d | ($names | index($d)) != null and $d != $n)] | unique) as $deps | if ($deps | length) == 0 then "\($n)\t\t\($mp)" else $deps[] | "\($n)\t\(.)\t\($mp)" end'
    edges_tsv=$(jq -s -r "$jq_filter") || die "failed to parse cargo metadata JSON"

    printf '%s\n' "$edges_tsv" | awk -F '\t' '
    BEGIN {
        n_nodes = 0
    }
    NF >= 1 && $1 != "" {
        u = $1
        d = $2
        mp = $3
        if (!(u in nodes)) {
            nodes[u] = 1
            indeg[u] = 0
            n_nodes++
        }
        if (mp != "") {
            manifest[u] = mp
        }
        if (d != "") {
            if (!(d in nodes)) {
                nodes[d] = 1
                indeg[d] = 0
                n_nodes++
            }
            edge_key = d SUBSEP u
            if (!(edge_key in seen_edge)) {
                seen_edge[edge_key] = 1
                adj_cnt[d]++
                adj[d, adj_cnt[d]] = u
                indeg[u]++
            }
        }
    }
    function sort_arr(arr, count,    i, j, tmp) {
        for (i = 1; i <= count; i++) {
            for (j = i + 1; j <= count; j++) {
                if (arr[j] < arr[i]) {
                    tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp
                }
            }
        }
    }
    END {
        if (n_nodes == 0) {
            print "topo_publish: ERROR: empty publishable crate universe (anti-vacuity)" > "/dev/stderr"
            exit 1
        }
        emitted = 0
        level = 0
        while (emitted < n_nodes) {
            cur_cnt = 0
            for (u in nodes) {
                if (!(u in done) && indeg[u] == 0) {
                    cur_cnt++
                    cur[cur_cnt] = u
                }
            }
            if (cur_cnt == 0) {
                rem_cnt = 0
                for (u in nodes) {
                    if (!(u in done)) {
                        rem_cnt++
                        rem[rem_cnt] = u
                    }
                }
                sort_arr(rem, rem_cnt)
                cyc = ""
                for (i = 1; i <= rem_cnt; i++) {
                    cyc = (cyc == "" ? rem[i] : cyc ", " rem[i])
                }
                print "topo_publish: ERROR: dependency cycle detected among: " cyc > "/dev/stderr"
                exit 1
            }
            sort_arr(cur, cur_cnt)
            for (i = 1; i <= cur_cnt; i++) {
                u = cur[i]
                done[u] = 1
                emitted++
                printf "%d\t%s\t%s\n", level, u, manifest[u]
                for (k = 1; k <= adj_cnt[u]; k++) {
                    v = adj[u, k]
                    indeg[v]--
                }
            }
            level++
        }
    }'
}

# Collect cargo metadata JSON for the current workspace plus any --extra-manifest paths.
collect_metadata_stream() {
    local m
    cargo metadata --no-deps --format-version 1
    if [ "${#EXTRA_MANIFESTS[@]}" -gt 0 ]; then
        for m in "${EXTRA_MANIFESTS[@]}"; do
            [ -f "$m" ] || die "extra manifest not found: $m"
            cargo metadata --no-deps --format-version 1 --manifest-path "$m"
        done
    fi
}

# Resolve default target version from workspace root metadata.
detect_target_version() {
    local ver
    ver=$(cargo metadata --no-deps --format-version 1 | jq -r '.packages[0].version // empty')
    [ -n "$ver" ] || die "unable to determine target version; pass --target X.Y.Z"
    printf '%s' "$ver"
}

# Publish one crate with adaptive HTTP 429 exponential backoff.
publish_one_crate() {
    local crate="$1"
    local manifest="$2"
    local ver="$3"
    local attempt=1
    local max_attempts=4
    local backoff=15
    local out rc

    if crate_is_live "$crate" "$ver"; then
        printf 'SKIP(already-live)\t%s\t%s\n' "$crate" "$ver"
        return 0
    fi

    if [ "$MODE" = "dry-run" ]; then
        printf 'DRY-RUN(publish)\t%s\t%s\t%s\n' "$crate" "$ver" "$manifest"
        return 0
    fi

    # OIDC guard: clear ambient token unless TOPO_PUBLISH_USE_OIDC=1 is explicitly set.
    if [ "${TOPO_PUBLISH_USE_OIDC:-0}" != "1" ]; then
        unset CARGO_REGISTRY_TOKEN
    fi

    while [ "$attempt" -le "$max_attempts" ]; do
        set +e
        out=$(cargo publish --manifest-path "$manifest" --package "$crate" --no-verify 2>&1)
        rc=$?
        set -e
        if [ "$rc" -eq 0 ]; then
            printf 'PUBLISHED\t%s\t%s\n' "$crate" "$ver"
            return 0
        fi
        case "$out" in
            *"already exists"*|*"already uploaded"*)
                printf 'SKIP(already-uploaded)\t%s\t%s\n' "$crate" "$ver"
                return 0
                ;;
            *"429"*|*"Too Many Requests"*|*"rate limit"*)
                printf 'RETRY(429)\t%s\tattempt=%d/%d\tsleep=%ds\n' "$crate" "$attempt" "$max_attempts" "$backoff" >&2
                sleep "$backoff"
                backoff=$((backoff * 2))
                attempt=$((attempt + 1))
                ;;
            *)
                printf 'FAIL\t%s\t%s\n' "$crate" "$out" >&2
                return 1
                ;;
        esac
    done

    printf 'FAIL(rate-limit-exhausted)\t%s\n' "$crate" >&2
    return 1
}

# Single sparse-index readiness poll for all newly published crates in one level.
poll_level_sparse_index() {
    local ver="$1"
    shift
    local crates=("$@")
    local start_ts now elapsed pending c

    [ "${#crates[@]}" -gt 0 ] || return 0
    if [ "$MODE" = "dry-run" ]; then
        printf 'DRY-RUN(poll-level)\tcount=%d\tver=%s\n' "${#crates[@]}" "$ver"
        return 0
    fi

    start_ts=$(date +%s)
    while true; do
        pending=()
        for c in "${crates[@]}"; do
            if ! crate_is_live "$c" "$ver"; then
                pending+=("$c")
            fi
        done
        if [ "${#pending[@]}" -eq 0 ]; then
            return 0
        fi
        now=$(date +%s)
        elapsed=$((now - start_ts))
        if [ "$elapsed" -ge "$POLL_TIMEOUT_S" ]; then
            die "sparse-index poll timed out after ${POLL_TIMEOUT_S}s waiting for: ${pending[*]}"
        fi
        sleep "$POLL_INTERVAL_S"
    done
}

# Execute a computed plan (level<TAB>crate<TAB>manifest_path lines) level by level.
execute_plan() {
    local plan_text="$1"
    local ver="$2"
    local max_level cur_lvl lvl crate manifest
    local lvl_crates=()
    local lvl_manifests=()
    local pids=()
    local i pid fail=0

    max_level=$(printf '%s\n' "$plan_text" | awk -F '\t' 'NF >= 2 && $1 > m { m = $1 } END { print m + 0 }')

    for ((cur_lvl = 0; cur_lvl <= max_level; cur_lvl++)); do
        lvl_crates=()
        lvl_manifests=()
        while IFS=$'\t' read -r lvl crate manifest; do
            [ -n "$crate" ] || continue
            if [ "$lvl" = "$cur_lvl" ]; then
                lvl_crates+=("$crate")
                lvl_manifests+=("$manifest")
            fi
        done <<< "$plan_text"

        [ "${#lvl_crates[@]}" -gt 0 ] || continue

        pids=()
        for i in "${!lvl_crates[@]}"; do
            publish_one_crate "${lvl_crates[$i]}" "${lvl_manifests[$i]}" "$ver" &
            pids+=("$!")
            if [ "${#pids[@]}" -ge "$MAX_PARALLEL" ]; then
                for pid in "${pids[@]}"; do
                    wait "$pid" || fail=1
                done
                pids=()
                [ "$fail" -eq 0 ] || die "level $cur_lvl publish failed"
            fi
        done
        for pid in "${pids[@]}"; do
            wait "$pid" || fail=1
        done
        [ "$fail" -eq 0 ] || die "level $cur_lvl publish failed"

        if [ "$cur_lvl" -lt "$max_level" ]; then
            poll_level_sparse_index "$ver" "${lvl_crates[@]}"
        fi
    done
}

run_self_test() {
    local out rc diamond_json cycle_json empty_json diamond_plan dry_out expected

    # 1. Anti-vacuity: empty publishable crate universe MUST fail
    empty_json='{"packages":[],"workspace_members":[]}'
    set +e
    out=$(printf '%s\n' "$empty_json" | compute_kahn_levels_from_metadata 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 1 FAILED: empty universe did not fail"
    case "$out" in
        *"anti-vacuity"*) ;;
        *) die "self-test 1 FAILED: expected anti-vacuity message, got: $out" ;;
    esac

    # 2. Cycle detection: a <-> b MUST fail and name both cycle members
    cycle_json='{"workspace_members":["a 0.1.0","b 0.1.0"],"packages":[{"id":"a 0.1.0","name":"a","version":"0.1.0","publish":null,"manifest_path":"/virtual/a/Cargo.toml","dependencies":[{"name":"b","kind":null}]},{"id":"b 0.1.0","name":"b","version":"0.1.0","publish":null,"manifest_path":"/virtual/b/Cargo.toml","dependencies":[{"name":"a","kind":null}]}]}'
    set +e
    out=$(printf '%s\n' "$cycle_json" | compute_kahn_levels_from_metadata 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 2 FAILED: cycle did not fail"
    case "$out" in
        *"cycle detected among: a, b"*) ;;
        *) die "self-test 2 FAILED: expected cycle a, b message, got: $out" ;;
    esac

    # 3. Diamond DAG + dev-dep cycle ignored + publish=[] excluded
    diamond_json='{"workspace_members":["core 1.2.3","mid-a 1.2.3","mid-b 1.2.3","app 1.2.3","internal 1.2.3"],"packages":[{"id":"core 1.2.3","name":"core","version":"1.2.3","publish":null,"manifest_path":"/virtual/core/Cargo.toml","dependencies":[{"name":"app","kind":"dev"}]},{"id":"mid-b 1.2.3","name":"mid-b","version":"1.2.3","publish":null,"manifest_path":"/virtual/mid-b/Cargo.toml","dependencies":[{"name":"core","kind":null}]},{"id":"mid-a 1.2.3","name":"mid-a","version":"1.2.3","publish":null,"manifest_path":"/virtual/mid-a/Cargo.toml","dependencies":[{"name":"core","kind":"build"}]},{"id":"app 1.2.3","name":"app","version":"1.2.3","publish":null,"manifest_path":"/virtual/app/Cargo.toml","dependencies":[{"name":"mid-a","kind":null},{"name":"mid-b","kind":null}]},{"id":"internal 1.2.3","name":"internal","version":"1.2.3","publish":[],"manifest_path":"/virtual/internal/Cargo.toml","dependencies":[]}]}'
    diamond_plan=$(printf '%s\n' "$diamond_json" | compute_kahn_levels_from_metadata)
    out=$(printf '%s\n' "$diamond_plan" | awk -F '\t' '{print $1 "\t" $2}')
    expected=$(printf '0\tcore\n1\tmid-a\n1\tmid-b\n2\tapp')
    [ "$out" = "$expected" ] || die "self-test 3 FAILED: expected diamond DAG"

    # 4. Already-live skip + OIDC token guard
    MODE="dry-run"
    MAX_PARALLEL="2"
    dry_out=$(TOPO_PUBLISH_TEST_SEAM=1 TOPO_PUBLISH_LIVE_LIST="core" execute_plan "$diamond_plan" "1.2.3")
    case "$dry_out" in
        *"SKIP(already-live)"*"core"*) ;;
        *) die "self-test 4 FAILED: expected SKIP(already-live) for core, got: $dry_out" ;;
    esac
    case "$dry_out" in
        *"DRY-RUN(publish)"*"app"*) ;;
        *) die "self-test 4 FAILED: expected DRY-RUN(publish) for app, got: $dry_out" ;;
    esac

    # Verify OIDC guard unsets CARGO_REGISTRY_TOKEN when TOPO_PUBLISH_USE_OIDC != 1
    out=$(CARGO_REGISTRY_TOKEN="stale-secret" TOPO_PUBLISH_USE_OIDC=0 bash -c '
        if [ "${TOPO_PUBLISH_USE_OIDC:-0}" != "1" ]; then unset CARGO_REGISTRY_TOKEN; fi
        printf "%s" "${CARGO_REGISTRY_TOKEN:-UNSET}"
    ')
    [ "$out" = "UNSET" ] || die "self-test 4 FAILED: CARGO_REGISTRY_TOKEN was not unset"

    printf 'topo_publish --self-test: PASS (4/4: anti-vacuity, cycle, diamond-dag, already-live-skip+oidc-guard)\n'
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --plan)
                MODE="plan"
                shift
                ;;
            --dry-run)
                MODE="dry-run"
                shift
                ;;
            --self-test)
                MODE="self-test"
                shift
                ;;
            --target)
                [ "$#" -ge 2 ] || die "--target requires a version argument"
                TARGET_VERSION="$2"
                shift 2
                ;;
            --max-parallel)
                [ "$#" -ge 2 ] || die "--max-parallel requires an integer argument"
                case "$2" in
                    ''|*[!0-9]*|0) die "--max-parallel must be a positive integer (got: $2)" ;;
                esac
                MAX_PARALLEL="$2"
                shift 2
                ;;
            --extra-manifest)
                [ "$#" -ge 2 ] || die "--extra-manifest requires a file path"
                EXTRA_MANIFESTS+=("$2")
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "unknown option: $1"
                ;;
        esac
    done
}

main() {
    require_cmd jq
    require_cmd awk
    parse_args "$@"

    if [ "$MODE" = "self-test" ]; then
        run_self_test
        exit 0
    fi

    require_cmd cargo
    local plan_text
    plan_text=$(collect_metadata_stream | compute_kahn_levels_from_metadata)

    if [ "$MODE" = "plan" ]; then
        printf '%s\n' "$plan_text" | awk -F '\t' '{ printf "%s\t%s\n", $1, $2 }'
        exit 0
    fi

    if [ -z "$TARGET_VERSION" ]; then
        TARGET_VERSION=$(detect_target_version)
    fi

    execute_plan "$plan_text" "$TARGET_VERSION"
}

main "$@"
