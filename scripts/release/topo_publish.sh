#!/usr/bin/env bash
# topo_publish.sh -- Auto-topological (Kahn DAG) crates.io publisher.
# Strict bash + jq + awk (ZERO Python).
#
# Usage:
#   scripts/release/topo_publish.sh --plan [--target X.Y.Z] [--extra-manifest PATH]...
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
IN_SELF_TEST="0"
ACTIVE_PIDS=()

usage() {
    cat <<'EOF'
Usage: topo_publish.sh [OPTIONS]

Options:
  --plan                   Print deterministic Kahn levels (level<TAB>crate) and exit
  --dry-run                Simulate per-level publishing without invoking cargo publish
  --target X.Y.Z           Validate workspace crate versions match X.Y.Z (fail-closed on mismatch)
  --max-parallel N         Bounded concurrency per DAG level (positive integer, default: 2)
  --extra-manifest PATH    Include an additional out-of-workspace Cargo.toml (repeatable)
  --self-test              Run built-in anti-vacuity, cycle, DAG, OIDC, and CLI tests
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

cleanup_children() {
    local pid
    if [ "${#ACTIVE_PIDS[@]}" -gt 0 ]; then
        for pid in "${ACTIVE_PIDS[@]}"; do
            kill "$pid" 2>/dev/null || true
        done
        for pid in "${ACTIVE_PIDS[@]}"; do
            wait "$pid" 2>/dev/null || true
        done
        ACTIVE_PIDS=()
    fi
}

trap 'cleanup_children; exit 130' INT
trap 'cleanup_children; exit 143' TERM

# Resolve an existing file path (including leaf symlinks) to its physical absolute path.
canonicalize_path() {
    local orig="${1:-}"
    local p="$orig"
    local dir base link hops=0
    [ -n "$p" ] || die "canonicalize_path: empty path"
    [ -e "$p" ] || die "manifest file not found: $orig"
    while [ -L "$p" ]; do
        hops=$((hops + 1))
        [ "$hops" -le 40 ] || die "symlink loop resolving manifest: $orig"
        dir=$(CDPATH='' cd -P -- "$(dirname -- "$p")" >/dev/null 2>&1 && pwd -P)
        link=$(readlink -- "$p")
        case "$link" in
            /*) p="$link" ;;
            *) p="${dir}/${link}" ;;
        esac
    done
    [ -f "$p" ] || die "manifest file not found: $orig"
    dir=$(CDPATH='' cd -P -- "$(dirname -- "$p")" >/dev/null 2>&1 && pwd -P)
    base=$(basename -- "$p")
    printf '%s/%s' "$dir" "$base"
}

# Compute Cargo sparse-index URL for a crate name (RFC 2789).
sparse_index_url() {
    local raw="${1:-}"
    local name_lc len c1 c2
    [ -n "$raw" ] || die "sparse_index_url: empty crate name"
    name_lc=$(printf '%s' "$raw" | LC_ALL=C tr '[:upper:]' '[:lower:]')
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

# OIDC guard: clear ambient static crates.io tokens unless TOPO_PUBLISH_USE_OIDC=1.
sanitize_registry_tokens() {
    if [ "${TOPO_PUBLISH_USE_OIDC:-0}" != "1" ]; then
        unset CARGO_REGISTRY_TOKEN CARGO_REGISTRIES_CRATES_IO_TOKEN
    fi
}

# Return 0 if crate is already live (and explicitly unyanked) at target version on sparse index.
# Test hook is honored ONLY inside --self-test (IN_SELF_TEST=1).
crate_is_live() {
    local crate="$1"
    local ver="$2"
    local url body

    if [ "$IN_SELF_TEST" = "1" ] && [ "${TOPO_PUBLISH_TEST_SEAM:-0}" = "1" ]; then
        case ",${TOPO_PUBLISH_LIVE_LIST:-}," in
            *,"${crate}@${ver}",*|*,"${crate}",*) return 0 ;;
            *) return 1 ;;
        esac
    fi

    url=$(sparse_index_url "$crate")
    body=$(curl -fsSL --max-time 20 -H "User-Agent: aprender-topo-publish (https://github.com/paiml/aprender)" "$url" 2>/dev/null) || return 1
    printf '%s\n' "$body" | jq -s -e --arg v "$ver" 'any(.[]; .vers == $v and .yanked == false)' >/dev/null 2>&1
}

# Filter a cargo-metadata JSON stream strictly to a single --extra-manifest path and
# fail closed if unmatched or if the package is not publishable to crates.io.
filter_extra_manifest_json() {
    local mp="$1"
    jq -c --arg mp "$mp" '([.packages[] | select(.manifest_path == $mp)]) as $raw | if ($raw | length) == 0 then error("no package matched --extra-manifest " + $mp) else ([$raw[] | select(.publish == null or ((.publish | type) == "array" and (.publish | index("crates-io") != null))) | . + {__topo_extra: true}]) as $pub | if ($pub | length) == 0 then error("--extra-manifest package is not publishable to crates.io: " + $mp) else {workspace_members: ($pub | map(.id)), packages: $pub} end end'
}

# Extract publishable crates.io packages and intra-universe normal/build edges from one or more
# cargo-metadata JSON streams, then compute exact deterministic Kahn levels via awk.
# Output lines: level<TAB>crate<TAB>version<TAB>manifest_path<TAB>source_kind
compute_kahn_levels_from_metadata() {
    local edges_tsv jq_filter
    jq_filter='[.[] | .workspace_members as $wm | .packages[] | select((.id as $id | $wm | index($id)) != null) | select(.publish == null or ((.publish | type) == "array" and (.publish | index("crates-io") != null)))] as $pkgs | ($pkgs | group_by(.name) | map(select(length > 1) | .[0].name)) as $dups | if ($dups | length) > 0 then error("duplicate publishable crate name(s): " + ($dups | join(", "))) else . end | if any($pkgs[]; (.version // "") == "") then error("publishable package missing version in cargo metadata") else . end | ($pkgs | map(.name)) as $names | $pkgs[] | .name as $n | .version as $ver | .manifest_path as $mp | (if .__topo_extra == true then "extra" else "workspace" end) as $src | ([.dependencies[] | select((.kind == null) or (.kind == "build")) | .name | select(. as $d | ($names | index($d)) != null)] | unique) as $deps | if ($deps | length) == 0 then "\($n)\t\t\($ver)\t\($mp)\t\($src)" else $deps[] | "\($n)\t\(.)\t\($ver)\t\($mp)\t\($src)" end'
    edges_tsv=$(jq -s -r "$jq_filter") || die "failed to parse cargo metadata JSON"

    printf '%s\n' "$edges_tsv" | LC_ALL=C awk -F '\t' '
    BEGIN {
        n_nodes = 0
    }
    NF >= 1 && $1 != "" {
        u = $1
        d = $2
        v = $3
        mp = $4
        src = $5
        if (!(u in nodes)) {
            nodes[u] = 1
            indeg[u] = 0
            n_nodes++
        }
        if (v != "") {
            pkg_ver[u] = v
        }
        if (mp != "") {
            manifest[u] = mp
        }
        if (src != "") {
            source_kind[u] = src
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
                printf "%d\t%s\t%s\t%s\t%s\n", level, u, pkg_ver[u], manifest[u], source_kind[u]
                for (k = 1; k <= adj_cnt[u]; k++) {
                    w = adj[u, k]
                    indeg[w]--
                }
            }
            level++
        }
    }'
}

# Collect cargo metadata JSON for the current workspace plus any --extra-manifest paths.
# Each --extra-manifest is filtered strictly to its own manifest_path and verified publishable.
collect_metadata_stream() {
    local m canon_m extra_json
    cargo metadata --no-deps --format-version 1 | jq -c '{workspace_members: .workspace_members, packages: [.packages[] | . + {__topo_extra: false}]}'
    if [ "${#EXTRA_MANIFESTS[@]}" -gt 0 ]; then
        for m in "${EXTRA_MANIFESTS[@]}"; do
            canon_m=$(canonicalize_path "$m")
            extra_json=$(cargo metadata --no-deps --format-version 1 --manifest-path "$canon_m" | filter_extra_manifest_json "$canon_m") || die "failed to resolve --extra-manifest: $m"
            printf '%s\n' "$extra_json"
        done
    fi
}

# Validate plan versions: every crate must have a non-empty version, and if --target is set,
# all primary workspace crates must match --target (fail-closed on mismatch). Extra-manifest
# crates retain and poll their own manifest versions.
validate_plan_versions() {
    local plan_text="$1"
    local target_ver="$2"
    local lvl crate ver manifest src
    local mismatches=()

    while IFS=$'\t' read -r lvl crate ver manifest src; do
        [ -n "$crate" ] || continue
        [ -n "$ver" ] || die "crate $crate has empty version in plan"
        if [ -n "$target_ver" ] && [ "$src" = "workspace" ] && [ "$ver" != "$target_ver" ]; then
            mismatches+=("${crate}=${ver}")
        fi
    done <<< "$plan_text"

    if [ "${#mismatches[@]}" -gt 0 ]; then
        die "workspace crate version mismatch against --target ${target_ver}: ${mismatches[*]}"
    fi
}

# Publish one crate with Cargo default verification, tracked child PID cleanup on INT/TERM,
# and adaptive HTTP 429 exponential backoff.
publish_one_crate() {
    local crate="$1"
    local manifest="$2"
    local ver="$3"
    local attempt=1
    local max_attempts=4
    local backoff=15
    local out=""
    local rc=0
    local child_pid=""
    local tmp_out=""

    ACTIVE_PIDS=()

    if crate_is_live "$crate" "$ver"; then
        printf 'SKIP(already-live)\t%s\t%s\n' "$crate" "$ver"
        return 0
    fi

    if [ "$MODE" = "dry-run" ]; then
        printf 'DRY-RUN(publish)\t%s\t%s\t%s\n' "$crate" "$ver" "$manifest"
        return 0
    fi

    sanitize_registry_tokens

    tmp_out=$(mktemp "${TMPDIR:-/tmp}/topo_publish.XXXXXX")
    trap 'if [ -n "${child_pid:-}" ]; then kill "$child_pid" 2>/dev/null || true; wait "$child_pid" 2>/dev/null || true; fi; rm -f -- "${tmp_out:-}"; exit 130' INT
    trap 'if [ -n "${child_pid:-}" ]; then kill "$child_pid" 2>/dev/null || true; wait "$child_pid" 2>/dev/null || true; fi; rm -f -- "${tmp_out:-}"; exit 143' TERM
    trap 'rm -f -- "${tmp_out:-}"' EXIT

    while [ "$attempt" -le "$max_attempts" ]; do
        set +e
        cargo publish --manifest-path "$manifest" --package "$crate" >"$tmp_out" 2>&1 &
        child_pid=$!
        wait "$child_pid"
        rc=$?
        child_pid=""
        set -e
        out=$(cat -- "$tmp_out")
        if [ "$rc" -eq 0 ]; then
            rm -f -- "$tmp_out"
            printf 'PUBLISHED\t%s\t%s\n' "$crate" "$ver"
            return 0
        fi
        case "$out" in
            *"already exists"*|*"already uploaded"*)
                if crate_is_live "$crate" "$ver"; then
                    rm -f -- "$tmp_out"
                    printf 'SKIP(already-uploaded)\t%s\t%s\n' "$crate" "$ver"
                    return 0
                fi
                rm -f -- "$tmp_out"
                printf 'FAIL\t%s\t%s\n' "$crate" "$out" >&2
                return 1
                ;;
            *"status 429"*|*"HTTP 429"*|*"429 Too Many Requests"*|*"Too Many Requests"*|*"too many requests"*|*"rate limit exceeded"*|*"exceeded the rate limit"*)
                if [ "$attempt" -ge "$max_attempts" ]; then
                    break
                fi
                printf 'RETRY(429)\t%s\tattempt=%d/%d\tsleep=%ds\n' "$crate" "$attempt" "$max_attempts" "$backoff" >&2
                sleep "$backoff" &
                child_pid=$!
                wait "$child_pid"
                child_pid=""
                backoff=$((backoff * 2))
                attempt=$((attempt + 1))
                ;;
            *)
                rm -f -- "$tmp_out"
                printf 'FAIL\t%s\t%s\n' "$crate" "$out" >&2
                return 1
                ;;
        esac
    done

    rm -f -- "$tmp_out"
    printf 'FAIL(rate-limit-exhausted)\t%s\t%s\n' "$crate" "$out" >&2
    return 1
}

# Single sparse-index readiness poll for all crates in one level (crate=ver pairs).
poll_level_sparse_index() {
    local lvl_num="$1"
    shift
    local pairs=("$@")
    local start_ts now elapsed pending pair c v

    [ "${#pairs[@]}" -gt 0 ] || return 0
    if [ "$MODE" = "dry-run" ]; then
        printf 'DRY-RUN(poll-level)\tlevel=%s\tcount=%d\tcrates=%s\n' "$lvl_num" "${#pairs[@]}" "${pairs[*]}"
        return 0
    fi

    start_ts=$(date +%s)
    while true; do
        pending=()
        for pair in "${pairs[@]}"; do
            c=${pair%%=*}
            v=${pair#*=}
            if ! crate_is_live "$c" "$v"; then
                pending+=("$pair")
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

# Execute a computed plan (level<TAB>crate<TAB>version<TAB>manifest_path<TAB>source_kind) level by level,
# polling the sparse index after EVERY level including max_level.
execute_plan() {
    local plan_text="$1"
    local target_ver="$2"
    local max_level cur_lvl lvl crate ver manifest src
    local lvl_crates=()
    local lvl_vers=()
    local lvl_manifests=()
    local lvl_pairs=()
    local i pid fail=0

    validate_plan_versions "$plan_text" "$target_ver"

    max_level=$(printf '%s\n' "$plan_text" | LC_ALL=C awk -F '\t' 'NF >= 2 && $1 > m { m = $1 } END { print m + 0 }')

    for ((cur_lvl = 0; cur_lvl <= max_level; cur_lvl++)); do
        lvl_crates=()
        lvl_vers=()
        lvl_manifests=()
        lvl_pairs=()
        while IFS=$'\t' read -r lvl crate ver manifest src; do
            [ -n "$crate" ] || continue
            if [ "$lvl" = "$cur_lvl" ]; then
                lvl_crates+=("$crate")
                lvl_vers+=("$ver")
                lvl_manifests+=("$manifest")
                lvl_pairs+=("${crate}=${ver}")
            fi
        done <<< "$plan_text"

        [ "${#lvl_crates[@]}" -gt 0 ] || continue

        ACTIVE_PIDS=()
        for i in "${!lvl_crates[@]}"; do
            publish_one_crate "${lvl_crates[$i]}" "${lvl_manifests[$i]}" "${lvl_vers[$i]}" &
            ACTIVE_PIDS+=("$!")
            if [ "${#ACTIVE_PIDS[@]}" -ge "$MAX_PARALLEL" ]; then
                for pid in "${ACTIVE_PIDS[@]}"; do
                    wait "$pid" || fail=1
                done
                ACTIVE_PIDS=()
                [ "$fail" -eq 0 ] || die "level $cur_lvl publish failed"
            fi
        done
        if [ "${#ACTIVE_PIDS[@]}" -gt 0 ]; then
            for pid in "${ACTIVE_PIDS[@]}"; do
                wait "$pid" || fail=1
            done
            ACTIVE_PIDS=()
        fi
        [ "$fail" -eq 0 ] || die "level $cur_lvl publish failed"

        poll_level_sparse_index "$cur_lvl" "${lvl_pairs[@]}"
    done
}

run_self_test() {
    local out rc diamond_json cycle_json self_cycle_json dup_json empty_json extra_foreign_json extra_priv_json diamond_plan dry_out dry_p1_out expected poll_cnt
    local tok_var1 tok_var2 sentinel_a sentinel_b
    IN_SELF_TEST="1"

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

    # 2a. Cycle detection: a <-> b MUST fail and name both cycle members
    cycle_json='{"workspace_members":["a 0.1.0","b 0.1.0"],"packages":[{"id":"a 0.1.0","name":"a","version":"0.1.0","publish":null,"manifest_path":"/virtual/a/Cargo.toml","dependencies":[{"name":"b","kind":null}]},{"id":"b 0.1.0","name":"b","version":"0.1.0","publish":null,"manifest_path":"/virtual/b/Cargo.toml","dependencies":[{"name":"a","kind":null}]}]}'
    set +e
    out=$(printf '%s\n' "$cycle_json" | compute_kahn_levels_from_metadata 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 2a FAILED: cycle did not fail"
    case "$out" in
        *"cycle detected among: a, b"*) ;;
        *) die "self-test 2a FAILED: expected cycle a, b message, got: $out" ;;
    esac

    # 2b. Self-cycle detection: self -> self MUST NOT be masked
    self_cycle_json='{"workspace_members":["solo 0.1.0"],"packages":[{"id":"solo 0.1.0","name":"solo","version":"0.1.0","publish":null,"manifest_path":"/virtual/solo/Cargo.toml","dependencies":[{"name":"solo","kind":null}]}]}'
    set +e
    out=$(printf '%s\n' "$self_cycle_json" | compute_kahn_levels_from_metadata 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 2b FAILED: self-cycle did not fail"
    case "$out" in
        *"cycle detected among: solo"*) ;;
        *) die "self-test 2b FAILED: expected cycle solo message, got: $out" ;;
    esac

    # 3. Diamond DAG + dev-dep cycle ignored + publish=[] and publish=["private"] excluded
    #    + publish=["crates-io"] included + per-crate versions preserved
    diamond_json='{"workspace_members":["core 1.2.3","mid-a 1.2.3","mid-b 1.2.3","app 1.2.3","internal 1.2.3","priv 1.2.3","extra-pkg 9.9.9"],"packages":[{"id":"core 1.2.3","name":"core","version":"1.2.3","publish":null,"manifest_path":"/virtual/core/Cargo.toml","dependencies":[{"name":"app","kind":"dev"}]},{"id":"mid-b 1.2.3","name":"mid-b","version":"1.2.3","publish":["crates-io"],"manifest_path":"/virtual/mid-b/Cargo.toml","dependencies":[{"name":"core","kind":null}]},{"id":"mid-a 1.2.3","name":"mid-a","version":"1.2.3","publish":null,"manifest_path":"/virtual/mid-a/Cargo.toml","dependencies":[{"name":"core","kind":"build"}]},{"id":"app 1.2.3","name":"app","version":"1.2.3","publish":null,"manifest_path":"/virtual/app/Cargo.toml","dependencies":[{"name":"mid-a","kind":null},{"name":"mid-b","kind":null}]},{"id":"internal 1.2.3","name":"internal","version":"1.2.3","publish":[],"manifest_path":"/virtual/internal/Cargo.toml","dependencies":[]},{"id":"priv 1.2.3","name":"priv","version":"1.2.3","publish":["private-registry"],"manifest_path":"/virtual/priv/Cargo.toml","dependencies":[]},{"id":"extra-pkg 9.9.9","name":"extra-pkg","version":"9.9.9","publish":null,"__topo_extra":true,"manifest_path":"/virtual/extra/Cargo.toml","dependencies":[{"name":"core","kind":null}]}]}'
    diamond_plan=$(printf '%s\n' "$diamond_json" | compute_kahn_levels_from_metadata)
    out=$(printf '%s\n' "$diamond_plan" | LC_ALL=C awk -F '\t' '{print $1 "\t" $2 "\t" $3 "\t" $5}')
    expected=$(printf '0\tcore\t1.2.3\tworkspace\n1\textra-pkg\t9.9.9\textra\n1\tmid-a\t1.2.3\tworkspace\n1\tmid-b\t1.2.3\tworkspace\n2\tapp\t1.2.3\tworkspace')
    [ "$out" = "$expected" ] || die "self-test 3 FAILED: expected diamond DAG with per-crate versions, got: $out"

    # 4. Duplicate crate name MUST fail closed (no silent deduplication)
    dup_json='{"workspace_members":["dup 1.0.0","dup 2.0.0"],"packages":[{"id":"dup 1.0.0","name":"dup","version":"1.0.0","publish":null,"manifest_path":"/virtual/dup1/Cargo.toml","dependencies":[]},{"id":"dup 2.0.0","name":"dup","version":"2.0.0","publish":null,"manifest_path":"/virtual/dup2/Cargo.toml","dependencies":[]}]}'
    set +e
    out=$(printf '%s\n' "$dup_json" | compute_kahn_levels_from_metadata 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 4 FAILED: duplicate crate name did not fail"
    case "$out" in
        *"duplicate publishable crate name"*) ;;
        *) die "self-test 4 FAILED: expected duplicate error, got: $out" ;;
    esac

    # 5. Already-live skip + ALL-level poll (exact line assertions) + MAX_PARALLEL=1 divisible-level test + --target check
    MODE="dry-run"
    MAX_PARALLEL="2"
    dry_out=$(TOPO_PUBLISH_TEST_SEAM=1 TOPO_PUBLISH_LIVE_LIST="core@1.2.3" execute_plan "$diamond_plan" "1.2.3")
    printf '%s\n' "$dry_out" | grep -Fqx "$(printf 'SKIP(already-live)\tcore\t1.2.3')" || die "self-test 5 FAILED: missing exact SKIP(already-live) line for core@1.2.3"
    printf '%s\n' "$dry_out" | grep -Fqx "$(printf 'DRY-RUN(publish)\textra-pkg\t9.9.9\t/virtual/extra/Cargo.toml')" || die "self-test 5 FAILED: missing exact DRY-RUN(publish) line for extra-pkg 9.9.9"
    printf '%s\n' "$dry_out" | grep -Fqx "$(printf 'DRY-RUN(poll-level)\tlevel=2\tcount=1\tcrates=app=1.2.3')" || die "self-test 5 FAILED: max_level (level=2) was not polled"
    poll_cnt=$(printf '%s\n' "$dry_out" | grep -c '^DRY-RUN(poll-level)' || true)
    [ "$poll_cnt" -eq 3 ] || die "self-test 5 FAILED: expected 3 poll-level lines (levels 0,1,2), got $poll_cnt"

    # Divisible level sizes (MAX_PARALLEL=1 exercises empty ACTIVE_PIDS tail guard on Bash 3.2+)
    MAX_PARALLEL="1"
    dry_p1_out=$(TOPO_PUBLISH_TEST_SEAM=1 TOPO_PUBLISH_LIVE_LIST="core@1.2.3" execute_plan "$diamond_plan" "1.2.3")
    printf '%s\n' "$dry_p1_out" | grep -Fqx "$(printf 'DRY-RUN(poll-level)\tlevel=2\tcount=1\tcrates=app=1.2.3')" || die "self-test 5 FAILED: MAX_PARALLEL=1 run did not complete all levels"

    # Workspace version mismatch against --target MUST fail closed
    set +e
    out=$(validate_plan_versions "$diamond_plan" "9.0.0" 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 5 FAILED: workspace version mismatch did not fail"
    case "$out" in
        *"version mismatch"*) ;;
        *) die "self-test 5 FAILED: expected version mismatch message, got: $out" ;;
    esac

    # 6. Non-vacuous OIDC guard: invokes actual sanitize_registry_tokens helper
    tok_var1="CARGO_REGISTRY_TOKEN"
    tok_var2="CARGO_REGISTRIES_CRATES_IO_TOKEN"
    sentinel_a="self-test-sentinel-a"
    sentinel_b="self-test-sentinel-b"
    out=$(
        export "${tok_var1}=${sentinel_a}"
        export "${tok_var2}=${sentinel_b}"
        TOPO_PUBLISH_USE_OIDC="0"
        sanitize_registry_tokens
        printf '%s|%s' "${CARGO_REGISTRY_TOKEN:-UNSET}" "${CARGO_REGISTRIES_CRATES_IO_TOKEN:-UNSET}"
    )
    [ "$out" = "UNSET|UNSET" ] || die "self-test 6 FAILED: sanitize_registry_tokens did not clear both tokens (got: $out)"

    out=$(
        export "${tok_var1}=${sentinel_a}"
        export "${tok_var2}=${sentinel_b}"
        TOPO_PUBLISH_USE_OIDC="1"
        sanitize_registry_tokens
        printf '%s|%s' "${CARGO_REGISTRY_TOKEN:-UNSET}" "${CARGO_REGISTRIES_CRATES_IO_TOKEN:-UNSET}"
    )
    [ "$out" = "${sentinel_a}|${sentinel_b}" ] || die "self-test 6 FAILED: sanitize_registry_tokens cleared tokens under OIDC=1 (got: $out)"

    # 7. CLI, --extra-manifest filter, & sparse_index_url edge cases (asserting error messages)
    set +e
    out=$(parse_args --max-parallel 00 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: --max-parallel 00 did not fail"
    case "$out" in
        *"positive integer"*) ;;
        *) die "self-test 7 FAILED: unexpected --max-parallel 00 message: $out" ;;
    esac

    set +e
    out=$(parse_args --target "" 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: --target '' did not fail"
    case "$out" in
        *"non-empty version"*) ;;
        *) die "self-test 7 FAILED: unexpected --target '' message: $out" ;;
    esac

    set +e
    out=$(parse_args --target --dry-run 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: --target --dry-run did not fail"
    case "$out" in
        *"non-empty version"*) ;;
        *) die "self-test 7 FAILED: unexpected --target --dry-run message: $out" ;;
    esac

    set +e
    out=$(parse_args --extra-manifest "" 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: --extra-manifest '' did not fail"
    case "$out" in
        *"non-empty file path"*) ;;
        *) die "self-test 7 FAILED: unexpected --extra-manifest '' message: $out" ;;
    esac

    set +e
    out=$(parse_args --extra-manifest --plan 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: --extra-manifest --plan did not fail"
    case "$out" in
        *"non-empty file path"*) ;;
        *) die "self-test 7 FAILED: unexpected --extra-manifest --plan message: $out" ;;
    esac

    set +e
    out=$(canonicalize_path "/nonexistent/topo_publish/Cargo.toml" 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: missing --extra-manifest did not fail"
    case "$out" in
        *"manifest file not found"*) ;;
        *) die "self-test 7 FAILED: unexpected missing-manifest message: $out" ;;
    esac

    # Foreign workspace isolation + non-publishable --extra-manifest rejection
    extra_foreign_json='{"workspace_members":["wanted 1.0.0","bystander 1.0.0"],"packages":[{"id":"wanted 1.0.0","name":"wanted","version":"1.0.0","publish":null,"manifest_path":"/foreign/wanted/Cargo.toml","dependencies":[]},{"id":"bystander 1.0.0","name":"bystander","version":"1.0.0","publish":null,"manifest_path":"/foreign/bystander/Cargo.toml","dependencies":[]}]}'
    out=$(printf '%s\n' "$extra_foreign_json" | filter_extra_manifest_json "/foreign/wanted/Cargo.toml" | jq -r '.packages | map(.name) | join(",")')
    [ "$out" = "wanted" ] || die "self-test 7 FAILED: foreign workspace leaked bystander (got: $out)"

    extra_priv_json='{"workspace_members":["priv 1.0.0"],"packages":[{"id":"priv 1.0.0","name":"priv","version":"1.0.0","publish":["private"],"manifest_path":"/foreign/priv/Cargo.toml","dependencies":[]}]}'
    set +e
    out=$(printf '%s\n' "$extra_priv_json" | filter_extra_manifest_json "/foreign/priv/Cargo.toml" 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: non-publishable --extra-manifest did not fail"
    case "$out" in
        *"not publishable to crates.io"*) ;;
        *) die "self-test 7 FAILED: unexpected non-publishable message: $out" ;;
    esac

    set +e
    out=$(sparse_index_url "" 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "self-test 7 FAILED: sparse_index_url empty string did not fail"
    case "$out" in
        *"empty crate name"*) ;;
        *) die "self-test 7 FAILED: unexpected empty crate name message: $out" ;;
    esac

    [ "$(sparse_index_url "a")" = "https://index.crates.io/1/a" ] || die "self-test 7 FAILED: len-1 URL"
    [ "$(sparse_index_url "ab")" = "https://index.crates.io/2/ab" ] || die "self-test 7 FAILED: len-2 URL"
    [ "$(sparse_index_url "abc")" = "https://index.crates.io/3/a/abc" ] || die "self-test 7 FAILED: len-3 URL"
    [ "$(sparse_index_url "Aprender")" = "https://index.crates.io/ap/re/aprender" ] || die "self-test 7 FAILED: len-4+ URL"

    IN_SELF_TEST="0"
    printf 'topo_publish --self-test: PASS (7/7: anti-vacuity, cycles+self-cycle, diamond+registries, dup-fail, all-level-poll+p1+target-check, oidc-guard, cli+extra-filter+urls)\n'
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
                case "$2" in
                    ''|-*) die "--target requires a non-empty version argument (got: $2)" ;;
                esac
                TARGET_VERSION="$2"
                shift 2
                ;;
            --max-parallel)
                [ "$#" -ge 2 ] || die "--max-parallel requires an integer argument"
                case "$2" in
                    ''|*[!0-9]*|0*) die "--max-parallel must be a positive integer (got: $2)" ;;
                esac
                MAX_PARALLEL="$2"
                shift 2
                ;;
            --extra-manifest)
                [ "$#" -ge 2 ] || die "--extra-manifest requires a file path"
                case "$2" in
                    ''|-*) die "--extra-manifest requires a non-empty file path (got: $2)" ;;
                esac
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
    if [ "$MODE" = "publish" ] || [ "$MODE" = "dry-run" ]; then
        require_cmd curl
    fi

    local plan_text
    plan_text=$(collect_metadata_stream | compute_kahn_levels_from_metadata)
    validate_plan_versions "$plan_text" "$TARGET_VERSION"

    if [ "$MODE" = "plan" ]; then
        printf '%s\n' "$plan_text" | LC_ALL=C awk -F '\t' '{ printf "%s\t%s\n", $1, $2 }'
        exit 0
    fi

    execute_plan "$plan_text" "$TARGET_VERSION"
}

main "$@"
