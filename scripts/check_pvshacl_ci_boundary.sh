#!/usr/bin/env bash
# check_pvshacl_ci_boundary.sh -- PVSHACL-001 rev3 CI boundary guard.
#
# Enforces two invariants from PVSHACL-001 rev3 (sec 2 R-13, sec 4 F-JENA R251,
# sec 5 D4, sec 8, sec 10 P2):
#   1. Workspace lock has ZERO third-party RDF/SPARQL/SHACL crates
#      (`cargo metadata --locked --format-version 1`, checked via jq), and
#      `tests/oracle` is never in Cargo.toml `[workspace].members`. Per
#      PVSHACL-001 rev3 (R-13, sec 10 P2), third-party RDF/SPARQL/SHACL crates
#      may stay inside `tests/oracle/` ONLY as an isolated detached workspace
#      with its own `Cargo.lock`: whenever `tests/oracle` exists on disk, it
#      must be isolated from the root workspace either by listing `tests/oracle`
#      in root `[workspace].exclude` OR (as in `aprender`'s live
#      `tests/oracle/Cargo.toml`) by declaring its own `[workspace]` table
#      (an empty `tests/oracle` directory with no `Cargo.toml` must be listed
#      in root `[workspace].exclude`).
#   2. The Jena parity harness stays on-demand and NEVER appears in non-comment
#      lines of `.github/workflows/ci.yml`, `ci/sections.yml`, any
#      PR/merge/push-triggered workflow under `.github/workflows/`, or any local
#      reusable workflow (`./.github/workflows/*`) / composite action
#      (`./.github/actions/*`) they invoke via `uses:`.
#
# Exit codes:
#   0  clean (all checks ran non-vacuously and passed)
#   1  boundary violation found
#   2  error or vacuity (missing/empty input, invalid JSON, 0 packages, bad CLI)
#
# Usage:
#   bash scripts/check_pvshacl_ci_boundary.sh
#   bash scripts/check_pvshacl_ci_boundary.sh --static-only
#   bash scripts/check_pvshacl_ci_boundary.sh --metadata-json F --cargo-toml F --ci-yml F [--sections-yml F] [--workflows-dir D] [--oracle-dir D]
#   bash scripts/check_pvshacl_ci_boundary.sh --self-test
#   bash scripts/check_pvshacl_ci_boundary.sh --mutants
#   bash scripts/check_pvshacl_ci_boundary.sh --help

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'USAGE'
check_pvshacl_ci_boundary.sh -- PVSHACL-001 rev3 CI boundary guard.

Usage:
  bash scripts/check_pvshacl_ci_boundary.sh [OPTIONS]

Modes:
  (default)               Run live checks: cargo metadata --locked --format-version 1,
                          Cargo.toml [workspace], .github/workflows/ci.yml,
                          ci/sections.yml (when present), and all PR/merge/push
                          workflows under .github/workflows/.
  --static-only           Cargo-free mode for PR guard-tree: check Cargo.lock,
                          Cargo.toml [workspace], .github/workflows/ci.yml,
                          ci/sections.yml (when present), and all PR/merge/push
                          workflows under .github/workflows/.
  --self-test             Run hermetic case table (clean, planted violations,
                          comment-only control, and anti-vacuity checks).
  --mutants               Mutate key checks and assert --self-test kills every mutant.
  -h, --help              Print this help text.

Fixture overrides (for hermetic testing):
  --metadata-json FILE    Read cargo metadata JSON from FILE instead of running cargo.
  --cargo-lock FILE       Read Cargo.lock from FILE (used with --static-only).
  --cargo-toml FILE       Read workspace Cargo.toml from FILE.
  --ci-yml FILE           Read CI workflow YAML from FILE.
  --sections-yml FILE     Also scan fat-job sections YAML FILE.
  --workflows-dir DIR     Scan all PR/merge/push-triggered .yml/.yaml workflows in DIR.
  --oracle-dir DIR        Path to check for tests/oracle directory presence.
USAGE
}

CLEANUP_DIRS=()

_rm_tmp_dir() {
  local target="${1:-}"
  case "$target" in
    /tmp/?*|/var/tmp/?*|/var/folders/?*|"${TMPDIR:-/tmp}"/?*) ;;
    *) return 0 ;;
  esac
  if [ -n "$target" ] && [ "$target" != "/" ] && [ -d "$target" ]; then
    chmod -R u+rwx -- "$target" 2>/dev/null || true
    rm -rf -- "$target" || true
  fi
}

_cleanup_all() {
  local d
  for d in "${CLEANUP_DIRS[@]}"; do
    _rm_tmp_dir "$d"
  done
}

trap '_cleanup_all' EXIT

# JQ filter: given a JSON array of package name strings on stdin, emit every
# banned third-party RDF/SPARQL/SHACL crate name (one per line, sorted unique).
# Covers exact ecosystem names plus normalized prefix/regex families.
jq_banned_crates_filter() {
  cat <<'JQ'
def exact_banned:
  [
    "oxigraph",
    "oxrdf",
    "oxrdfio",
    "oxrdfxml",
    "oxiri",
    "oxttl",
    "oxsdatatypes",
    "oxjsonld",
    "oxjsonld_rs",
    "oxilangtag",
    "oxrocksdb_sys",
    "spargebra",
    "sparesults",
    "spareval",
    "spargeo",
    "sparopt",
    "sparql_service",
    "sophia",
    "sophia_api",
    "sophia_iri",
    "sophia_term",
    "sophia_turtle",
    "sophia_inmem",
    "sophia_sparql",
    "rio_api",
    "rio_turtle",
    "rio_xml",
    "rio_ntriples",
    "rio_nquads",
    "rio_trig",
    "rudof",
    "rudof_lib",
    "rudof_cli",
    "iri_s",
    "prefixmap",
    "shex",
    "shex_ast",
    "shex_validation",
    "shacl",
    "shacl_ast",
    "shacl_validation",
    "shacl_rdf",
    "shacl_ir",
    "srdf",
    "iref",
    "rdf",
    "rdf_model",
    "rdf_types",
    "rdf_dynsyn",
    "rdf_canon",
    "rdf_fusion",
    "json_ld",
    "locspan",
    "nquads_syntax",
    "ntriples_syntax",
    "turtle_syntax",
    "trig_syntax",
    "hdt",
    "horned_owl",
    "horned_pretty_rdf"
  ];

def is_banned($raw):
  ($raw | ascii_downcase | gsub("-"; "_")) as $n
  | (exact_banned | index($n) != null)
    or ($n | test("^ox(rdf|iri|ttl|igraph|sdatatypes|jsonld|ilangtag|rocksdb)"))
    or ($n | test("^sparg(ebra|eo)"))
    or ($n | test("^spa(results|eval|ropt)"))
    or ($n | test("^sparql(_|$)"))
    or ($n | test("^sophia(_|$)"))
    or ($n | test("^rio_(api|turtle|xml|ntriples|nquads|trig)"))
    or ($n | test("^rudof(_|$)"))
    or ($n | test("^shex(_|$)"))
    or ($n | test("^(iri_s|prefixmap)$"))
    or ($n | test("^shacl(_|$)"))
    or ($n | test("^srdf$"))
    or ($n | test("^iref(_|$)"))
    or ($n | test("^rdf(tk|xml|star|a)?(_|$)")) # rdftk_family_guard
    or ($n | test("^json_ld(_|$)"))
    or ($n | test("^locspan(_|$)"))
    or ($n | test("^hdt(_|$)"))
    or ($n | test("^(nquads|ntriples|turtle|trig)_syntax$"));

map(select(is_banned(.))) | unique | .[]
JQ
}

# check_metadata_json FILE
# Returns: 0 clean, 1 banned crate(s) found, 2 error/vacuity.
check_metadata_json() {
  local meta_file="$1" pkg_count banned oracle_pkgs jq_prog viol=0
  if [ ! -r "$meta_file" ] || [ ! -s "$meta_file" ]; then
    printf 'ERROR (vacuity): metadata JSON missing, unreadable, or empty: %s\n' "$meta_file" >&2
    return 2
  fi
  if ! pkg_count="$(jq -er '
    if (type == "object") and (.packages | type == "array")
       and (.packages | all((type == "object") and (.name | type == "string") and ((.name | length) > 0)))
    then (.packages | length)
    else error("invalid packages array")
    end
  ' "$meta_file" 2>/dev/null)"; then
    printf 'ERROR (vacuity): metadata JSON invalid: %s\n' "$meta_file" >&2
    return 2
  fi
  case "$pkg_count" in
    ''|*[!0-9]*|0)
      printf 'ERROR (vacuity): metadata JSON reported 0 packages: %s\n' "$meta_file" >&2
      return 2
      ;;
  esac

  if ! jq_prog="$(jq_banned_crates_filter)"; then
    printf 'ERROR: failed to build banned-crates jq filter\n' >&2
    return 2
  fi
  if ! banned="$(jq -r "[.packages[].name] | ${jq_prog}" "$meta_file" 2>/dev/null)"; then
    printf 'ERROR: jq failed while scanning metadata JSON: %s\n' "$meta_file" >&2
    return 2
  fi
  if [ -n "$banned" ]; then
    while IFS= read -r crate; do
      [ -n "$crate" ] || continue
      printf 'FAIL: banned third-party RDF/SPARQL/SHACL crate in workspace lock: %s\n' "$crate"
    done <<<"$banned"
    viol=1
  fi

  if ! oracle_pkgs="$(jq -r '.packages[] | select((.manifest_path // "") | test("(^|/)tests/oracle(/|$)")) | "\(.name) (\(.manifest_path))"' "$meta_file" 2>/dev/null)"; then
    printf 'ERROR: jq failed while checking oracle manifest paths: %s\n' "$meta_file" >&2
    return 2
  fi
  if [ -n "$oracle_pkgs" ]; then
    while IFS= read -r entry; do
      [ -n "$entry" ] || continue
      printf 'FAIL: tests/oracle package entered workspace graph: %s\n' "$entry"
    done <<<"$oracle_pkgs"
    viol=1
  fi

  if [ "$viol" -ne 0 ]; then
    return 1
  fi
  printf 'OK: workspace metadata scanned (%s packages), 0 banned RDF/SPARQL/SHACL crates\n' "$pkg_count"
  return 0
}

# check_cargo_lock FILE (cargo-free static mode using the exact same jq denylist)
# Returns: 0 clean, 1 banned crate(s) found, 2 error/vacuity.
check_cargo_lock() {
  local lock_file="$1" names_json pkg_count banned jq_prog
  if [ ! -r "$lock_file" ] || [ ! -s "$lock_file" ]; then
    printf 'ERROR (vacuity): Cargo.lock missing, unreadable, or empty: %s\n' "$lock_file" >&2
    return 2
  fi
  names_json="$(awk '
    /^\[\[package\]\]/ { in_pkg = 1; next }
    /^\[/ { in_pkg = 0; next }
    in_pkg && /^name = "/ {
      s = $0
      sub(/^name = "/, "", s)
      sub(/".*$/, "", s)
      if (s != "") print s
    }
  ' "$lock_file" | jq -R -s 'split("\n") | map(select(length > 0))' 2>/dev/null)" || {
    printf 'ERROR (vacuity): failed to parse Cargo.lock: %s\n' "$lock_file" >&2
    return 2
  }
  if ! pkg_count="$(jq -r 'length' <<<"$names_json" 2>/dev/null)"; then
    printf 'ERROR (vacuity): failed to count Cargo.lock packages: %s\n' "$lock_file" >&2
    return 2
  fi
  case "$pkg_count" in
    ''|*[!0-9]*|0)
      printf 'ERROR (vacuity): Cargo.lock parsed 0 packages: %s\n' "$lock_file" >&2
      return 2
      ;;
  esac
  if ! jq_prog="$(jq_banned_crates_filter)"; then
    printf 'ERROR: failed to build banned-crates jq filter\n' >&2
    return 2
  fi
  if ! banned="$(jq -r "$jq_prog" <<<"$names_json" 2>/dev/null)"; then
    printf 'ERROR: jq failed while scanning Cargo.lock: %s\n' "$lock_file" >&2
    return 2
  fi
  if [ -n "$banned" ]; then
    while IFS= read -r crate; do
      [ -n "$crate" ] || continue
      printf 'FAIL: banned third-party RDF/SPARQL/SHACL crate in Cargo.lock: %s\n' "$crate"
    done <<<"$banned"
    return 1
  fi
  printf 'OK: Cargo.lock scanned (%s package entries), 0 banned RDF/SPARQL/SHACL crates\n' "$pkg_count"
  return 0
}

# parse_workspace_arrays FILE -> prints lines "M\t<entry>" or "E\t<entry>" or "WS\t1"
# Strips TOML comments outside single/double quotes and reads [workspace] members/exclude.
parse_workspace_arrays() {
  local toml_file="$1"
  awk '
    function strip_toml_comment(s,    i, c, q, out) {
      q = ""; out = ""
      for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (q == "") {
          if (c == "\"" || c == "\047") { q = c; out = out c }
          else if (c == "#") break
          else out = out c
        } else if (q == "\"") {
          out = out c
          if (c == "\\" && i < length(s)) {
            i++
            out = out substr(s, i, 1)
          } else if (c == "\"") {
            q = ""
          }
        } else {
          out = out c
          if (c == "\047") q = ""
        }
      }
      return out
    }
    function emit_strings(kind, text,    s, tok) {
      s = text
      while (match(s, /"([^"\\]|\\.)*"|\047[^\047]*\047/)) {
        tok = substr(s, RSTART + 1, RLENGTH - 2)
        printf "%s\t%s\n", kind, tok
        s = substr(s, RSTART + RLENGTH)
      }
    }
    function find_unquoted_rbracket(s,    i, c, q) {
      q = ""
      for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (q == "") {
          if (c == "\"" || c == "\047") q = c
          else if (c == "]") return i
        } else if (q == "\"") {
          if (c == "\\" && i < length(s)) i++
          else if (c == "\"") q = ""
        } else if (c == "\047") {
          q = ""
        }
      }
      return 0
    }
    function consume_array(kind, rest,    pos, before) {
      pos = find_unquoted_rbracket(rest)
      if (pos > 0) {
        before = substr(rest, 1, pos - 1)
        emit_strings(kind, before)
        in_arr = ""
      } else {
        emit_strings(kind, rest)
        in_arr = kind
      }
    }
    {
      line = strip_toml_comment($0)
      if (line ~ /^[[:space:]]*\[workspace\][[:space:]]*$/) {
        in_ws = 1
        in_arr = ""
        saw_ws = 1
        next
      }
      if (line ~ /^[[:space:]]*\[/) {
        in_ws = 0
        in_arr = ""
        next
      }
      if (!in_ws) next
      if (in_arr != "") {
        consume_array(in_arr, line)
        next
      }
      if (line ~ /^[[:space:]]*members[[:space:]]*=[[:space:]]*\[/) {
        sub(/^[[:space:]]*members[[:space:]]*=[[:space:]]*\[/, "", line)
        consume_array("M", line)
        next
      }
      if (line ~ /^[[:space:]]*exclude[[:space:]]*=[[:space:]]*\[/) {
        sub(/^[[:space:]]*exclude[[:space:]]*=[[:space:]]*\[/, "", line)
        consume_array("E", line)
        next
      }
    }
    END {
      if (saw_ws) printf "WS\t1\n"
    }
  ' "$toml_file"
}

norm_ws_path() {
  local p="$1" seg joined=""
  local -a parts=() out=()
  while [ "${p#*//}" != "$p" ]; do # norm_ws_collapse
    p="${p//\/\//\/}"
  done
  IFS='/' read -ra parts <<<"$p"
  for seg in "${parts[@]}"; do
    case "$seg" in
      ''|'.') continue ;; # norm_ws_skip_empty_dot
      '..')
        if [ "${#out[@]}" -gt 1 ] && [ "${out[$(( ${#out[@]} - 1 ))]}" != ".." ]; then
          out=("${out[@]:0:$(( ${#out[@]} - 1 ))}")
        elif [ "${#out[@]}" -eq 1 ] && [ "${out[0]}" != ".." ]; then
          out=()
        else
          out+=("..")
        fi
        ;;
      *) out+=("$seg") ;;
    esac
  done
  if [ "${#out[@]}" -eq 0 ]; then
    printf '.'
    return 0
  fi
  for seg in "${out[@]}"; do
    if [ -n "$joined" ]; then
      joined="${joined}/${seg}"
    else
      joined="$seg"
    fi
  done
  printf '%s' "$joined"
}

# True when directory cannot be read/traversed by current uid OR has mode 000
# (root bypasses DAC checks in `[ -r ]`/`[ -x ]`, so also check `-perm 000`).
is_dir_unreadable() {
  local d="$1" zero_perm
  if [ ! -r "$d" ] || [ ! -x "$d" ]; then
    return 0
  fi
  zero_perm="$(find -L "$d" -maxdepth 0 -perm 000 2>/dev/null || true)"
  [ -n "$zero_perm" ]
}

is_file_unreadable() {
  local f="$1" zero_perm
  if [ ! -r "$f" ]; then
    return 0
  fi
  zero_perm="$(find -L "$f" -maxdepth 0 -perm 000 2>/dev/null || true)"
  [ -n "$zero_perm" ]
}

# glob_matches_oracle NORM_PAT
# Returns: 0 if Cargo glob pattern NORM_PAT can match "tests/oracle" (or a subdir),
#          1 if it cannot, 2 on malformed glob or awk error.
glob_matches_oracle() {
  local pat="$1" res
  if ! res="$(PVSHACL_GLOB_PAT="$pat" awk '
    BEGIN {
      p = ENVIRON["PVSHACL_GLOB_PAT"]
      re = "^"
      n = length(p)
      for (i = 1; i <= n; i++) {
        c = substr(p, i, 1)
        if (c == "*") {
          if (i < n && substr(p, i + 1, 1) == "*") {
            if (substr(p, i, 3) == "**/") { # globstar_zero_dirs_guard
              re = re "(.*/)?"
              i += 2
            } else if (i + 1 == n && substr(re, length(re), 1) == "/") {
              re = substr(re, 1, length(re) - 1) "(/.*)?"
              i++
            } else {
              re = re ".*"
              i++
            }
          } else {
            re = re "[^/]*"
          }
        } else if (c == "?") {
          re = re "[^/]"
        } else if (c == "[") {
          j = i + 1
          cls = "["
          if (j <= n && (substr(p, j, 1) == "!" || substr(p, j, 1) == "^")) {
            cls = cls "^"
            j++
          }
          if (j <= n && substr(p, j, 1) == "]") {
            cls = cls "]"
            j++
          }
          closed = 0
          while (j <= n) {
            ch = substr(p, j, 1)
            if (ch == "]") {
              cls = cls "]"
              closed = 1
              break
            }
            cls = cls ch
            j++
          }
          if (!closed) {
            print "ERR"
            exit 0
          }
          re = re cls
          i = j
        } else if (index(".+(){}^$|\\", c) > 0) {
          re = re "\\" c
        } else {
          re = re c
        }
      }
      re = re "$"
      if ("tests/oracle" ~ re || "tests/oracle/sub" ~ re) {
        print "MATCH"
      } else {
        print "NO"
      }
    }
  ')"; then
    return 2
  fi
  case "$res" in
    MATCH) return 0 ;;
    NO) return 1 ;;
    *) return 2 ;;
  esac
}

# check_cargo_toml FILE ORACLE_DIR
# Returns: 0 clean, 1 violation, 2 error/vacuity.
check_cargo_toml() {
  local toml_file="$1" oracle_dir="$2" parsed saw_ws=0 m_count=0 e_count=0
  local has_oracle_exclude=0 viol=0 kind val norm oracle_manifest glob_rc=0
  local raw_manifests="" oracle_manifests="" bad_oracle_entries=""
  local top_manifest="" top_is_detached=0 grep_rc=0
  if [ ! -r "$toml_file" ] || [ ! -s "$toml_file" ]; then
    printf 'ERROR (vacuity): Cargo.toml missing, unreadable, or empty: %s\n' "$toml_file" >&2
    return 2
  fi
  if ! parsed="$(parse_workspace_arrays "$toml_file")"; then
    printf 'ERROR: failed to parse Cargo.toml workspace arrays: %s\n' "$toml_file" >&2
    return 2
  fi
  while IFS=$'\t' read -r kind val; do
    case "$kind" in
      WS) saw_ws=1 ;;
      M)
        m_count=$((m_count + 1))
        norm="$(norm_ws_path "$val")"
        case "$norm" in
          tests/oracle|tests/oracle/*|'tests/*'|'tests/**'|'*'|'**')
            printf 'FAIL: tests/oracle must NEVER be in [workspace].members (found "%s" in %s)\n' "$val" "$toml_file"
            viol=1
            ;;
          *[*?[]*) # oracle_glob_member_check
            glob_matches_oracle "$norm"
            glob_rc=$?
            if [ "$glob_rc" -eq 0 ]; then
              printf 'FAIL: tests/oracle must NEVER be matched by [workspace].members glob (found "%s" in %s)\n' "$val" "$toml_file"
              viol=1
            elif [ "$glob_rc" -ne 1 ]; then
              printf 'ERROR: malformed workspace.members glob "%s" in %s\n' "$val" "$toml_file" >&2
              return 2
            fi
            ;;
        esac
        ;;
      E)
        e_count=$((e_count + 1))
        norm="$(norm_ws_path "$val")"
        case "$norm" in
          tests/oracle) has_oracle_exclude=1 ;;
        esac
        ;;
    esac
  done <<<"$parsed"

  if [ "$saw_ws" -ne 1 ] || [ "$m_count" -eq 0 ]; then
    printf 'ERROR (vacuity): Cargo.toml has no [workspace] section or 0 workspace.members: %s\n' "$toml_file" >&2
    return 2
  fi

  # Per PVSHACL-001 rev3 (sec 2 R-13, sec 10 P2): third-party RDF/SPARQL/SHACL
  # crates may stay inside tests/oracle/ ONLY as an isolated detached workspace
  # with its own Cargo.lock, never entering the root workspace lock.
  # Whenever tests/oracle exists on disk at all:
  #   (a) tests/oracle must be readable/scannable with no dangling symlinks;
  #   (b) if tests/oracle has NO Cargo.toml manifest yet (empty/uninitialized dir),
  #       root Cargo.toml [workspace].exclude MUST list "tests/oracle";
  #   (c) if tests/oracle contains Cargo.toml manifest(s) (following symlinks),
  #       isolation holds when EITHER root [workspace].exclude lists "tests/oracle"
  #       OR tests/oracle/Cargo.toml (or every nested manifest when no top-level
  #       tests/oracle/Cargo.toml exists) declares its own [workspace] table
  #       (the mechanism used by live aprender/tests/oracle/Cargo.toml so
  #       check_binary_debt.sh does not treat the scratch oracle as a shipped bin).
  if [ -e "$oracle_dir" ] || [ -L "$oracle_dir" ]; then
    if [ -L "$oracle_dir" ] && [ ! -e "$oracle_dir" ]; then
      printf 'ERROR: oracle directory is a dangling symlink (unreadable): %s\n' "$oracle_dir" >&2
      return 2
    fi
    if [ ! -d "$oracle_dir" ]; then
      printf 'ERROR: oracle path is not a directory: %s\n' "$oracle_dir" >&2
      return 2
    fi
    if is_dir_unreadable "$oracle_dir"; then
      printf 'ERROR: oracle directory unreadable: %s\n' "$oracle_dir" >&2
      return 2
    fi
    if ! bad_oracle_entries="$(find -L "$oracle_dir" \( -type l -o \( -type d -perm 000 \) \) 2>/dev/null)"; then
      printf 'ERROR: failed to scan oracle directory: %s\n' "$oracle_dir" >&2
      return 2
    fi
    if [ -n "$bad_oracle_entries" ]; then
      printf 'ERROR: failed to scan oracle directory (dangling symlink or unreadable dir): %s\n' "$bad_oracle_entries" >&2
      return 2
    fi
    if ! raw_manifests="$(find -L "$oracle_dir" -name Cargo.toml -type f 2>/dev/null)"; then
      printf 'ERROR: failed to scan oracle directory: %s\n' "$oracle_dir" >&2
      return 2
    fi
    if [ -z "$raw_manifests" ]; then
      if [ "$has_oracle_exclude" -ne 1 ]; then # oracle_empty_exclude_check
        printf 'FAIL: tests/oracle directory exists on disk (%s) without Cargo.toml and is missing from root [workspace].exclude in %s\n' "$oracle_dir" "$toml_file"
        viol=1
      fi
    else
      if ! oracle_manifests="$(LC_ALL=C sort <<<"$raw_manifests")"; then
        printf 'ERROR: failed to sort oracle manifests for: %s\n' "$oracle_dir" >&2
        return 2
      fi
      top_manifest="${oracle_dir%/}/Cargo.toml"
      if [ -f "$top_manifest" ]; then
        if is_file_unreadable "$top_manifest"; then
          printf 'ERROR: unreadable oracle manifest: %s\n' "$top_manifest" >&2
          return 2
        fi
        grep -Eq '^[[:space:]]*\[workspace\][[:space:]]*(#.*)?$' "$top_manifest"
        grep_rc=$?
        if [ "$grep_rc" -eq 0 ]; then
          top_is_detached=1
        elif [ "$grep_rc" -ne 1 ]; then
          printf 'ERROR: grep failed reading oracle manifest: %s\n' "$top_manifest" >&2
          return 2
        fi
      fi
      while IFS= read -r oracle_manifest; do
        [ -n "$oracle_manifest" ] || continue
        if is_file_unreadable "$oracle_manifest"; then
          printf 'ERROR: unreadable oracle manifest: %s\n' "$oracle_manifest" >&2
          return 2
        fi
        if [ "$has_oracle_exclude" -eq 1 ] || [ "$top_is_detached" -eq 1 ]; then
          continue
        fi
        grep -Eq '^[[:space:]]*\[workspace\][[:space:]]*(#.*)?$' "$oracle_manifest"
        grep_rc=$?
        if [ "$grep_rc" -eq 1 ]; then # oracle_detached_check
          printf 'FAIL: %s is neither in root [workspace].exclude nor detached by its own [workspace] table\n' "$oracle_manifest"
          viol=1
        elif [ "$grep_rc" -ne 0 ]; then
          printf 'ERROR: grep failed reading oracle manifest: %s\n' "$oracle_manifest" >&2
          return 2
        fi
      done <<<"$oracle_manifests"
    fi
  fi

  if [ "$viol" -ne 0 ]; then
    return 1
  fi
  printf 'OK: Cargo.toml [workspace] clean (%s members, %s excludes, tests/oracle isolated)\n' "$m_count" "$e_count"
  return 0
}

# strip_yaml_comments FILE -> prints "<line_no>\t<non_comment_code>" for every
# line with non-whitespace code remaining after quote-aware comment stripping.
# Preserves quote state across lines inside YAML block scalars (|, >) and
# multi-line YAML quoted scalars so `#` inside an open multi-line string never
# hides trailing commands on the closing line.
strip_yaml_comments() {
  local yml_file="$1"
  awk '
    BEGIN {
      in_block = 0
      block_indent = -1
      q = ""
      flow_depth = 0
      heredoc_delim = ""
      heredoc_strip_tabs = 0
    }
    function is_yaml_quote_start(p, fd) {
      # Strip trailing YAML node properties (&anchor / !tag / !!str) before the quote.
      while (p ~ /(^|[[:space:]:,\[\]{}])(&[^[:space:],\[\]{}]+|![^[:space:],\[\]{}]*)[[:space:]]+$/) {
        sub(/(&[^[:space:],\[\]{}]+|![^[:space:],\[\]{}]*)[[:space:]]+$/, "", p)
      }
      if (fd > 0) {
        return (p ~ /(^[[:space:]]*$|[,\[\]{:][[:space:]]*$)/)
      }
      return (p ~ /(^[[:space:]]*(-[[:space:]]+)*$|:[[:space:]]+$)/)
    }
    function strip_comment(s,    i, c, prev, out) {
      out = ""
      # preserve_quote_state
      for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        prev = (i > 1) ? substr(s, i - 1, 1) : ""
        if (q == "") {
          if (in_block && c == "\\" && i < length(s)) {
            out = out c substr(s, i + 1, 1)
            i++
          } else if (in_block && c == "\047" && prev == "$") {
            q = "$\047"
            out = out c
          } else if ((c == "\"" || c == "\047") && (in_block || is_yaml_quote_start(substr(s, 1, i - 1), flow_depth))) { # yaml_plain_quote_guard
            q = c
            out = out c
          } else if (c == "#" && (i == 1 || prev == " " || prev == "\t")) {
            break
          } else {
            if (!in_block) {
              if ((c == "[" || c == "{") && (flow_depth > 0 || is_yaml_quote_start(substr(s, 1, i - 1), 0))) flow_depth++
              else if ((c == "]" || c == "}") && flow_depth > 0) flow_depth--
            }
            out = out c
          }
        } else if (q == "\"") {
          out = out c
          if (c == "\\" && i < length(s)) {
            i++
            out = out substr(s, i, 1)
          } else if (c == "\"") {
            q = ""
          }
        } else if (q == "$\047") {
          out = out c
          if (c == "\\" && i < length(s)) {
            i++
            out = out substr(s, i, 1)
          } else if (c == "\047") {
            q = ""
          }
        } else {
          out = out c
          if (in_block) {
            if (c == "\047") {
              q = ""
            }
          } else if (c == "\047") {
            if (substr(s, i + 1, 1) == "\047") {
              i++
              out = out "\047"
            } else {
              q = ""
            }
          }
        }
      }
      return out
    }
    {
      match($0, /^[ ]*/)
      indent = RLENGTH
      is_blank = ($0 ~ /^[[:space:]]*$/)
      if (in_block && !is_blank && indent <= block_indent) {
        in_block = 0
        block_indent = -1
        q = ""
        heredoc_delim = ""
        heredoc_strip_tabs = 0
      }
      if (in_block && heredoc_delim != "") { # heredoc_quote_guard
        hd_line = $0
        sub(/^[ ]+/, "", hd_line)
        if (heredoc_strip_tabs) sub(/^\t+/, "", hd_line)
        if (hd_line == heredoc_delim) {
          heredoc_delim = ""
          heredoc_strip_tabs = 0
        }
        code = $0
      } else {
        code = strip_comment($0)
        if (in_block && q == "" && code ~ /<<-?[[:space:]]*[\047"\\]?[A-Za-z_][A-Za-z0-9_]*[\047"]?/ && code !~ /<<</) { # heredoc_bslash_guard
          hd_rest = code
          sub(/^.*<</, "", hd_rest)
          if (substr(hd_rest, 1, 1) == "-") {
            heredoc_strip_tabs = 1
            hd_rest = substr(hd_rest, 2)
          } else {
            heredoc_strip_tabs = 0
          }
          sub(/^[[:space:]]*/, "", hd_rest)
          if (match(hd_rest, /^[\047"\\]?[A-Za-z_][A-Za-z0-9_]*[\047"]?/)) {
            hd_tok = substr(hd_rest, 1, RLENGTH)
            gsub(/[\047"\\]/, "", hd_tok)
            if (hd_tok != "") heredoc_delim = hd_tok
          }
        }
      }
      if (!in_block && q == "") {
        if (code ~ /:[[:space:]]*[|>]([+-]?[0-9]*|[0-9]*[+-]?)[[:space:]]*$/) {
          in_block = 1
          if (code ~ /^[ ]*-[ ]+/) {
            match(code, /^[ ]*-[ ]+/)
            block_indent = RLENGTH
          } else {
            block_indent = indent
          }
        } else if (code ~ /^[ ]*-[ ]+[|>]([+-]?[0-9]*|[0-9]*[+-]?)[[:space:]]*$/) {
          in_block = 1
          block_indent = indent
        }
      }
      if (code ~ /[^[:space:]]/) {
        printf "%d\t%s\n", NR, code
      }
    }
  ' "$yml_file"
}

# check_ci_workflow FILE
# Returns: 0 clean, 1 violation, 2 error/vacuity.
check_ci_workflow() {
  local yml_file="$1" stripped code_lines hits loc pat snippet
  if [ ! -r "$yml_file" ] || [ ! -s "$yml_file" ]; then
    printf 'ERROR (vacuity): CI workflow missing, unreadable, or empty: %s\n' "$yml_file" >&2
    return 2
  fi
  if ! stripped="$(strip_yaml_comments "$yml_file")"; then
    printf 'ERROR: failed to strip YAML comments from %s\n' "$yml_file" >&2
    return 2
  fi
  if [ -z "$stripped" ]; then
    printf 'ERROR (vacuity): CI workflow has 0 non-comment lines: %s\n' "$yml_file" >&2
    return 2
  fi
  if ! code_lines="$(awk 'NF { n++ } END { print n + 0 }' <<<"$stripped")"; then
    printf 'ERROR: failed to count non-comment lines in %s\n' "$yml_file" >&2
    return 2
  fi
  case "$code_lines" in
    ''|*[!0-9]*|0)
      printf 'ERROR (vacuity): CI workflow has 0 non-comment lines: %s\n' "$yml_file" >&2
      return 2
      ;;
  esac

  if ! hits="$(PVSHACL_YML_FILE="$yml_file" awk -F'\t' '
    BEGIN { f = ENVIRON["PVSHACL_YML_FILE"] }
    {
      ln = $1
      code = substr($0, length(ln) + 2)
      lc = tolower(code) # ci_scan_tolower
      # Only strip the literal `--oracle-dir tests/oracle` flag on a standalone
      # invocation of this guard script (no shell chaining, redirects/procsub,
      # subshells, or YAML escape sequences like \n) before checking tests/oracle.
      lc_oracle = lc
      if (lc ~ /check_pvshacl_ci_boundary\.sh/ && code !~ /[;&|`<>]|[$][(]|\\[nrxuNRXU]/) { # self_ref_oracle_guard
        gsub(/--oracle-dir([[:space:]]+|=)["\047]?(\.\/)?tests\/oracle\/?["\047]?([[:space:]]|$)/, " ", lc_oracle)
      }
      if (lc ~ /shacl[-_]parity/) {
        printf "%s:%s\tshacl-parity\t%s\n", f, ln, code
      }
      if (lc ~ /jena[-_]tee/) {
        printf "%s:%s\tjena-tee\t%s\n", f, ln, code
      }
      if (lc_oracle ~ /(^|[^a-z0-9_.-])tests\/oracle(\/|[^a-z0-9_.-]|$)/) {
        printf "%s:%s\ttests/oracle\t%s\n", f, ln, code
      }
      if (lc ~ /jena[-_]home/) {
        printf "%s:%s\tJENA_HOME\t%s\n", f, ln, code
      }
      if (lc ~ /apache[-_]jena/) {
        printf "%s:%s\tapache-jena\t%s\n", f, ln, code
      }
      if (lc ~ /jena[-_][0-9]|\/jena\//) {
        printf "%s:%s\tjena-artifact\t%s\n", f, ln, code
      }
      jm = (lc ~ /org[.\/:]apache[.\/:]jena|(^|[^a-z0-9_])jena[-_](arq|shacl|shex|fuseki[0-9]*|core|tdb2?|base|iri|cmds|rdfconnection|geosparql|text)([^a-z0-9_]|$)/) # jena_maven_scan
      if (jm) {
        printf "%s:%s\tjena-maven\t%s\n", f, ln, code
      }
      if (lc ~ /jena[-_]parity/) {
        printf "%s:%s\tjena-parity\t%s\n", f, ln, code
      }
      if (lc ~ /\/bin\/shacl([^a-z0-9_.-]|$)/) {
        printf "%s:%s\t/bin/shacl\t%s\n", f, ln, code
      }
      if (lc ~ /(^|[^a-z0-9_-])(riot|arq|tdb2)([^a-z0-9_-]|$)/) {
        printf "%s:%s\tjena-cli\t%s\n", f, ln, code
      }
      # Match bare Jena `shacl validate|parse|compact` while allowing pure-Rust `pv shacl ...`.
      lc_no_pv = lc
      gsub(/(^|[[:space:]\/"\047;&|(])pv[[:space:]]+shacl[[:space:]]+(validate|parse|compact)([^a-z0-9_.-]|$)/, " ", lc_no_pv)
      if (prev_shacl && lc_no_pv ~ /^[[:space:]]*(validate|parse|compact)([^a-z0-9_.-]|$)/) { # multiline_shacl_cli_guard
        printf "%s:%s\tshacl-cli-multiline\t%s\n", f, ln, code
      }
      if (lc_no_pv ~ /(^|[^a-z0-9_.-])shacl[[:space:]]+validate([^a-z0-9_.-]|$)/) {
        printf "%s:%s\tshacl validate\t%s\n", f, ln, code
      }
      if (lc_no_pv ~ /(^|[^a-z0-9_.-])shacl[[:space:]]+(parse|compact)([^a-z0-9_.-]|$)/) {
        printf "%s:%s\tshacl-cli\t%s\n", f, ln, code
      }
      t_end = lc_no_pv
      sub(/[[:space:]]*\\[[:space:]]*$/, "", t_end)
      sub(/[[:space:]]+$/, "", t_end)
      prev_shacl = (t_end ~ /(^|[^a-z0-9_.-])shacl$/ && t_end !~ /(^|[[:space:]\/"\047;&|(])pv[[:space:]]+shacl$/) ? 1 : 0
    }
  ' <<<"$stripped")"; then
    printf 'ERROR: awk failed while scanning CI workflow: %s\n' "$yml_file" >&2
    return 2 # awk_hits_fail_closed
  fi

  if [ -n "$hits" ]; then
    while IFS=$'\t' read -r loc pat snippet; do
      [ -n "$loc" ] || continue
      printf 'FAIL: forbidden parity harness reference (%s) in %s: %s\n' "$pat" "$loc" "$snippet"
    done <<<"$hits"
    return 1
  fi
  printf 'OK: %s scanned (%s non-comment lines), 0 parity harness references\n' "$yml_file" "$code_lines"
  return 0
}

# workflow_has_pr_or_push_trigger FILE
# Returns: 0 if top-level `on:` triggers on pull_request/pull_request_target/
#          pull_request_review/pull_request_review_comment/merge_group/push,
#          1 if not, 2 on read/parse error.
workflow_has_pr_or_push_trigger() {
  local yml_file="$1" stripped matched
  if is_file_unreadable "$yml_file" || [ ! -s "$yml_file" ]; then
    printf 'ERROR (vacuity): workflow file missing, unreadable, or empty: %s\n' "$yml_file" >&2
    return 2
  fi
  if ! stripped="$(strip_yaml_comments "$yml_file")"; then
    printf 'ERROR: failed to strip YAML comments from %s\n' "$yml_file" >&2
    return 2
  fi
  if ! matched="$(awk -F'\t' '
    function is_pr_event(tok,    t) {
      t = tolower(tok)
      gsub(/^[[:space:]"\047]+|[[:space:]"\047]+$/, "", t)
      return (t == "pull_request" || t == "pull_request_target" || t == "merge_group" || t == "push" ||
        t == "pull_request_review" || t == "pull_request_review_comment") # pr_review_events
    }
    function scan_flow(s,    i, c) {
      for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (flow_q != "") {
          if (flow_q == "\"" && c == "\\" && i < length(s)) {
            i++
            flow_tok = flow_tok substr(s, i, 1)
          } else if (c == flow_q) {
            flow_q = ""
          } else {
            flow_tok = flow_tok c
          }
          continue
        }
        if (c == "\"" || c == "\047") {
          flow_q = c
          continue
        }
        if (c == "[" || c == "{") {
          flow_depth++
          flow_tok = ""
          if (flow_depth == 1) flow_expect_key = 1
          continue
        }
        if (c == "]" || c == "}") {
          if (flow_depth == 1 && (flow_kind == "[" || flow_expect_key)) {
            if (is_pr_event(flow_tok)) { hit = 1; exit 0 }
          }
          flow_depth--
          flow_tok = ""
          if (flow_depth <= 0) return
          continue
        }
        if (flow_depth == 1) {
          if (flow_kind == "{" && c == ":" && flow_expect_key) {
            if (is_pr_event(flow_tok)) { hit = 1; exit 0 }
            flow_tok = ""
            flow_expect_key = 0
            continue
          }
          if (c == ",") {
            if (flow_kind == "[" || flow_expect_key) {
              if (is_pr_event(flow_tok)) { hit = 1; exit 0 }
            }
            flow_tok = ""
            flow_expect_key = 1
            continue
          }
          if (flow_kind == "[" || flow_expect_key) {
            flow_tok = flow_tok c
          }
        }
      }
    }
    BEGIN {
      in_on = 0; in_flow = 0; flow_kind = ""; flow_depth = 0
      flow_q = ""; flow_tok = ""; flow_expect_key = 1
      child_indent = -1; hit = 0
    }
    {
      ln = $1
      code = substr($0, length(ln) + 2)
      match(code, /^[ ]*/)
      indent = RLENGTH
      if (in_flow) {
        scan_flow(code)
        if (flow_depth <= 0) { in_flow = 0; in_on = 0 }
        next
      }
      if (indent == 0 && code ~ /^("on"|\047on\047|on)[[:space:]]*:/) {
        in_on = 1
        child_indent = -1
        rest = code
        sub(/^("on"|\047on\047|on)[[:space:]]*:[[:space:]]*/, "", rest)
        if (rest != "") {
          if (rest ~ /^[\[{]/) {
            in_flow = 1
            flow_kind = substr(rest, 1, 1)
            flow_depth = 0
            flow_q = ""
            flow_tok = ""
            flow_expect_key = 1
            scan_flow(rest)
            if (flow_depth <= 0) { in_flow = 0; in_on = 0 }
          } else {
            if (is_pr_event(rest)) { hit = 1; exit 0 }
            in_on = 0
          }
        }
        next
      }
      if (!in_on) next
      if (indent == 0 && code !~ /^-[[:space:]]+/) {
        in_on = 0
        next
      }
      if (child_indent < 0) {
        child_indent = indent
      }
      if (indent != child_indent) next
      item = substr(code, indent + 1)
      if (item ~ /^-[[:space:]]+/) {
        sub(/^-[[:space:]]+/, "", item)
        if (is_pr_event(item)) { hit = 1; exit 0 }
      } else if (item ~ /^[\[{]/) { # nextline_on_flow_guard
        in_flow = 1
        flow_kind = substr(item, 1, 1)
        flow_depth = 0
        flow_q = ""
        flow_tok = ""
        flow_expect_key = 1
        scan_flow(item)
        if (flow_depth <= 0) { in_flow = 0; in_on = 0 }
      } else if (item ~ /^[^:]+:/) {
        sub(/:.*$/, "", item)
        if (is_pr_event(item)) { hit = 1; exit 0 }
      } else { # nextline_on_scalar_guard
        if (is_pr_event(item)) { hit = 1; exit 0 }
        in_on = 0
      }
    }
    END { print hit }
  ' <<<"$stripped")"; then
    printf 'ERROR: awk failed inspecting triggers in %s\n' "$yml_file" >&2
    return 2
  fi
  [ "$matched" = "1" ]
}

# extract_local_uses FILE -> prints unique local ./... targets
# Handles block-style `uses:` keys and flow-style keys inside YAML flow
# mappings/sequences (`- {uses: ./x}`, `steps: [{uses: ./x}]`, `{name: a, uses: ./x}`).
# Uses a strict fail-closed allowlist for EVERY `uses:` key (block or flow):
# accepts ONLY a complete single-line `./...` local path, `docker://...`, or
# `owner/repo[/path]@ref` remote reference. Any empty, multiline, folded,
# escaped-newline, anchored, tagged, or otherwise unparseable `uses:` fails
# closed here (rc=2).
extract_local_uses() {
  local yml_file="$1" stripped
  if ! stripped="$(strip_yaml_comments "$yml_file")"; then
    printf 'ERROR: failed to strip YAML comments from %s\n' "$yml_file" >&2
    return 2
  fi
  PVSHACL_USES_FILE="$yml_file" awk -F'\t' '
    function lead_ws(s,    n) {
      match(s, /^[[:space:]]*/)
      n = RLENGTH
      return n
    }
    function check_uses_val(raw, ln, code,    v, q, inner, allow_strict) {
      allow_strict = 1 # strict_uses_allowlist
      v = raw
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
      # Strip trailing flow closers/comma when unquoted
      if (substr(v, 1, 1) != "\"" && substr(v, 1, 1) != "\047") {
        sub(/[\]},]+$/, "", v)
        gsub(/[[:space:]]+$/, "", v)
      } else {
        # Strip trailing flow closers/comma after closing quote if present
        sub(/[\]},]+$/, "", v)
        gsub(/[[:space:]]+$/, "", v)
      }
      q = substr(v, 1, 1)
      if (q == "\"" || q == "\047") {
        if (length(v) < 2 || substr(v, length(v), 1) != q) {
          if (allow_strict) {
            printf "ERROR: unresolved uses: value in %s:%s: %s\n", ENVIRON["PVSHACL_USES_FILE"], ln, code > "/dev/stderr"
            bad = 1
          }
          return
        }
        inner = substr(v, 2, length(v) - 2)
        if (q == "\"" && inner ~ /\\$/) {
          if (allow_strict) {
            printf "ERROR: unresolved uses: value in %s:%s: %s\n", ENVIRON["PVSHACL_USES_FILE"], ln, code > "/dev/stderr"
            bad = 1
          }
          return
        }
        v = inner
      }
      if (v ~ /^\.\// && v !~ /[[:space:]]/) { # any_local_uses_prefix
        print v
        found++
        return
      }
      if (v ~ /^docker:\/\/[A-Za-z0-9._:@\/-]+$/) {
        found++
        return
      }
      if (v ~ /^[A-Za-z0-9._-]+\/[A-Za-z0-9._\/-]+@[A-Za-z0-9._\/-]+$/) {
        found++
        return
      }
      if (allow_strict) { # multiline_uses_guard
        printf "ERROR: unresolved uses: value in %s:%s: %s\n", ENVIRON["PVSHACL_USES_FILE"], ln, code > "/dev/stderr"
        bad = 1
      }
    }
    BEGIN { bad = 0; in_block = 0; block_indent = -1; flow_depth = 0 }
    {
      ln = $1
      code = substr($0, length(ln) + 2)
      if (in_block) {
        if (code ~ /^[[:space:]]*$/) next
        if (lead_ws(code) > block_indent) next
        in_block = 0
        block_indent = -1
      }
      # Skip non-uses YAML block scalar bodies (e.g. run: |) so heredoc content cannot false-positive.
      # Use the key column (after any leading `- `), NOT the dash column, so sibling keys like
      # `- if: >-\n    always()\n  uses: ./tools/p` terminate the block scalar and are scanned.
      if (flow_depth == 0 &&
          code ~ /^[[:space:]]*(-[[:space:]]+)?["\047]?[A-Za-z0-9_-]+["\047]?[[:space:]]*:[[:space:]]*[|>][0-9+-]*[[:space:]]*$/ &&
          code !~ /^[[:space:]]*(-[[:space:]]+)?["\047]?uses["\047]?[[:space:]]*:/) {
        in_block = 1
        match(code, /^[[:space:]]*(-[[:space:]]+)?/) # block_scalar_key_indent
        block_indent = RLENGTH
        next
      }
      found = 0
      # Explicit YAML mapping key `? uses` cannot be resolved line-by-line: fail closed.
      if (code ~ /^[[:space:]]*(-[[:space:]]+)?\?[[:space:]]+["\047]?uses["\047]?([[:space:]]|$)/) { # explicit_key_uses_guard
        printf "ERROR: unresolved explicit-key uses: reference in %s:%s: %s\n", ENVIRON["PVSHACL_USES_FILE"], ln, code > "/dev/stderr"
        bad = 1
      }
      if (code ~ /^[[:space:]]*(-[[:space:]]+)?([&!][^[:space:]]+[[:space:]]+)*["\047]?uses["\047]?[[:space:]]*:/) {
        val = code
        sub(/^[[:space:]]*(-[[:space:]]+)?([&!][^[:space:]]+[[:space:]]+)*["\047]?uses["\047]?[[:space:]]*:[[:space:]]*/, "", val)
        check_uses_val(val, ln, code)
      }
      flow_uses_on = 1 # flow_local_uses_scan
      is_block_str_field = (flow_depth == 0 && code ~ /^[[:space:]]*(-[[:space:]]+)?["\047]?(run|name|id|shell|working-directory|if)["\047]?[[:space:]]*:/) # flow_depth_str_guard
      if (!is_block_str_field) {
        rest = code
        while (flow_uses_on && match(rest, /[[{,][[:space:]]*([&!][^[:space:]]+[[:space:]]+)*["\047]?uses["\047]?[[:space:]]*:[[:space:]]*[^],}]*/)) {
          val = substr(rest, RSTART, RLENGTH)
          rest = substr(rest, RSTART + RLENGTH)
          sub(/^[[{,][[:space:]]*([&!][^[:space:]]+[[:space:]]+)*["\047]?uses["\047]?[[:space:]]*:[[:space:]]*/, "", val)
          check_uses_val(val, ln, code)
        }
      }
      if (found == 0 && !is_block_str_field && code ~ /(^|[[:space:]{\[,:"\047])\.\// && code ~ /(^|[^a-zA-Z0-9_-])["\047]?uses["\047]?[[:space:]]*:/) { # unresolved_local_uses_guard
        printf "ERROR: unresolved local uses: reference in %s:%s: %s\n", ENVIRON["PVSHACL_USES_FILE"], ln, code > "/dev/stderr"
        bad = 1
      }
      # Update open flow-collection depth outside quotes (only when not a plain block string field).
      if (!is_block_str_field) {
        in_sq = 0; in_dq = 0; esc = 0
        for (fi = 1; fi <= length(code); fi++) {
          fc = substr(code, fi, 1)
          if (esc) { esc = 0; continue }
          if (in_dq) { if (fc == "\\") esc = 1; else if (fc == "\"") in_dq = 0; continue }
          if (in_sq) { if (fc == "\047") in_sq = 0; continue }
          if (fc == "\"") { in_dq = 1; continue }
          if (fc == "\047") { in_sq = 1; continue }
          if (fc == "{" || fc == "[") flow_depth++
          else if ((fc == "}" || fc == "]") && flow_depth > 0) flow_depth--
        }
      }
    }
    END { if (bad) exit 2 }
  ' <<<"$stripped"
}

# check_workflow_with_local_uses FILE [WF_DIR]
# Scans FILE and transitively follows any local reusable workflow
# (`uses: ./.github/workflows/...`) or local composite action (`uses: ./...`).
# Returns: 0 clean, 1 violation, 2 error/vacuity.
check_workflow_with_local_uses() {
  local root_file="$1" wf_dir="${2:-}" follow_local_uses=1
  local cur="" uses_list="" ref="" norm_ref="" subpath="" target="" action_dir="" repo_base=""
  local rc=0 viol=0 err=0 q_idx=0
  local -a queue=("$root_file")
  local -A visited=()
  visited["$root_file"]=1

  while [ "$q_idx" -lt "${#queue[@]}" ]; do
    cur="${queue[$q_idx]}"
    q_idx=$((q_idx + 1))

    check_ci_workflow "$cur"
    rc=$?
    if [ "$rc" -eq 2 ]; then
      err=2
      continue
    elif [ "$rc" -ne 0 ]; then
      viol=1
    fi

    if [ "$follow_local_uses" -eq 1 ]; then # follow_local_uses_scan
      if ! uses_list="$(extract_local_uses "$cur")"; then
        err=2
        continue
      fi
      [ -n "$uses_list" ] || continue
      while IFS= read -r ref; do
        [ -n "$ref" ] || continue
        ref="${ref%%@*}"
        norm_ref="$(norm_ws_path "$ref")"
        case "$norm_ref" in
          ""|/*|..|../*|*/..|*/../*)
            printf 'ERROR: local uses path escaped repository root: %s\n' "$ref" >&2
            err=2
            continue
            ;;
          .github/workflows/*)
            subpath="${norm_ref#.github/workflows/}"
            if [ -n "$wf_dir" ]; then
              target="${wf_dir%/}/${subpath}"
            else
              target="${DEFAULT_REPO_ROOT}/${norm_ref}"
            fi
            if [ ! -f "$target" ] || is_file_unreadable "$target"; then
              printf 'ERROR: missing or unreadable local reusable workflow referenced by %s: %s (%s)\n' "$cur" "$ref" "$target" >&2
              err=2
              continue
            fi
            ;;
          .github/actions/*)
            subpath="${norm_ref#.github/actions/}"
            if [ -n "$wf_dir" ] && [ "$(basename "$wf_dir")" = "workflows" ]; then
              action_dir="$(dirname "$wf_dir")/actions/${subpath}"
            else
              action_dir="${DEFAULT_REPO_ROOT}/${norm_ref}"
            fi
            if [ -f "${action_dir}/action.yml" ]; then
              target="${action_dir}/action.yml"
            elif [ -f "${action_dir}/action.yaml" ]; then
              target="${action_dir}/action.yaml"
            else
              printf 'ERROR: missing local composite action manifest referenced by %s: %s (%s)\n' "$cur" "$ref" "$action_dir" >&2
              err=2
              continue
            fi
            if is_file_unreadable "$target"; then
              printf 'ERROR: unreadable local composite action manifest: %s\n' "$target" >&2
              err=2
              continue
            fi
            ;;
          *)
            if [ -n "$wf_dir" ] && [ "$(basename "$wf_dir")" = "workflows" ] && [ "$(basename "$(dirname "$wf_dir")")" = ".github" ]; then
              repo_base="$(dirname "$(dirname "$wf_dir")")"
            else
              repo_base="${DEFAULT_REPO_ROOT}"
            fi
            action_dir="${repo_base}/${norm_ref}"
            if [ -f "${action_dir}/action.yml" ]; then
              target="${action_dir}/action.yml"
            elif [ -f "${action_dir}/action.yaml" ]; then
              target="${action_dir}/action.yaml"
            else
              printf 'ERROR: missing local composite action manifest referenced by %s: %s (%s)\n' "$cur" "$ref" "$action_dir" >&2
              err=2
              continue
            fi
            if is_file_unreadable "$target"; then
              printf 'ERROR: unreadable local composite action manifest: %s\n' "$target" >&2
              err=2
              continue
            fi
            ;;
        esac
        if [ -z "${visited[$target]+x}" ]; then
          visited["$target"]=1
          queue+=("$target")
        fi
      done <<<"$uses_list"
    fi
  done

  if [ "$err" -ne 0 ]; then
    return 2
  fi
  if [ "$viol" -ne 0 ]; then
    return 1
  fi
  return 0
}

# check_workflows_dir DIR [ALREADY_SCANNED_FILE]
# Scans every *.yml/*.yaml directly under DIR that triggers on
# pull_request, pull_request_target, pull_request_review,
# pull_request_review_comment, merge_group, or push.
# Returns: 0 clean, 1 violation, 2 error/vacuity.
check_workflows_dir() {
  local wf_dir="$1" skip_file="${2:-}" raw_wfs sorted_wfs wf
  local total_files=0 scanned_files=0 viol=0 err=0 rc=0 skip_base=""
  if [ -n "$skip_file" ] && [ "$(dirname "$skip_file")" = "$wf_dir" ]; then
    skip_base="$(basename "$skip_file")"
  fi
  if [ ! -d "$wf_dir" ] || is_dir_unreadable "$wf_dir"; then
    printf 'ERROR (vacuity): workflows directory missing or unreadable: %s\n' "$wf_dir" >&2
    return 2
  fi
  if ! raw_wfs="$(find "$wf_dir" -maxdepth 1 \( -type f -o -type l \) \( -name '*.yml' -o -name '*.yaml' \) 2>/dev/null)"; then
    printf 'ERROR: failed to list workflows directory: %s\n' "$wf_dir" >&2
    return 2
  fi
  if [ -z "$raw_wfs" ]; then
    printf 'ERROR (vacuity): workflows directory has 0 .yml/.yaml files: %s\n' "$wf_dir" >&2
    return 2
  fi
  if ! sorted_wfs="$(LC_ALL=C sort <<<"$raw_wfs")"; then
    printf 'ERROR: failed to sort workflows directory listing: %s\n' "$wf_dir" >&2
    return 2
  fi
  while IFS= read -r wf; do
    [ -n "$wf" ] || continue
    total_files=$((total_files + 1))
    if [ -n "$skip_base" ] && [ "$(basename "$wf")" = "$skip_base" ]; then
      scanned_files=$((scanned_files + 1))
      continue
    fi
    workflow_has_pr_or_push_trigger "$wf"
    rc=$?
    if [ "$rc" -eq 2 ]; then
      err=2
      continue
    elif [ "$rc" -eq 1 ]; then
      continue
    fi
    scanned_files=$((scanned_files + 1))
    check_workflow_with_local_uses "$wf" "$wf_dir"
    rc=$?
    if [ "$rc" -eq 2 ]; then
      err=2
    elif [ "$rc" -ne 0 ]; then
      viol=1
    fi
  done <<<"$sorted_wfs"

  if [ "$err" -ne 0 ]; then
    return 2
  fi
  if [ "$total_files" -eq 0 ] || [ "$scanned_files" -eq 0 ]; then
    printf 'ERROR (vacuity): workflows directory %s matched 0 PR/merge/push workflows (%s files inspected)\n' "$wf_dir" "$total_files" >&2
    return 2
  fi
  if [ "$viol" -ne 0 ]; then
    return 1
  fi
  printf 'OK: workflows directory scanned (%s PR/merge/push workflow(s) out of %s files), 0 parity harness references\n' "$scanned_files" "$total_files"
  return 0
}

run_boundary_check() {
  local mode_static="$1"
  local meta_json="$2"
  local cargo_lock="$3"
  local cargo_toml="$4"
  local ci_yml="$5"
  local sections_yml="$6"
  local workflows_dir="$7"
  local oracle_dir="$8"
  local err_rc=0 viol_rc=0 rc=0 tmp_dir="" live_meta="" err_log=""

  if ! command -v jq >/dev/null 2>&1; then
    printf 'ERROR (vacuity): jq is required on PATH\n' >&2
    return 2
  fi

  # 1. Dependency / lockfile check
  if [ -n "$meta_json" ]; then
    check_metadata_json "$meta_json"
    rc=$?
  elif [ "$mode_static" -eq 1 ]; then
    check_cargo_lock "$cargo_lock"
    rc=$?
  else
    if ! command -v cargo >/dev/null 2>&1; then
      printf 'ERROR (vacuity): cargo is required on PATH in live mode\n' >&2
      return 2
    fi
    if [ ! -r "$cargo_toml" ]; then
      printf 'ERROR (vacuity): Cargo.toml missing or unreadable: %s\n' "$cargo_toml" >&2
      return 2
    fi
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/pvshacl-meta.XXXXXX")" || return 2
    CLEANUP_DIRS+=("$tmp_dir")
    live_meta="${tmp_dir}/metadata.json"
    err_log="${tmp_dir}/cargo.err"
    if ! cargo metadata --locked --format-version 1 --manifest-path "$cargo_toml" >"$live_meta" 2>"$err_log"; then
      printf 'ERROR (vacuity): cargo metadata --locked --format-version 1 failed:\n' >&2
      cat "$err_log" >&2
      _rm_tmp_dir "$tmp_dir"
      return 2
    fi
    check_metadata_json "$live_meta"
    rc=$?
    _rm_tmp_dir "$tmp_dir"
  fi
  if [ "$rc" -eq 2 ]; then err_rc=2; elif [ "$rc" -ne 0 ]; then viol_rc=1; fi

  # 2. Cargo.toml [workspace] members/exclude & tests/oracle isolation check
  check_cargo_toml "$cargo_toml" "$oracle_dir"
  rc=$?
  if [ "$rc" -eq 2 ]; then err_rc=2; elif [ "$rc" -ne 0 ]; then viol_rc=1; fi

  # 3. CI workflow checks (ci.yml + optional ci/sections.yml + PR/merge/push workflows dir)
  if [ -n "$ci_yml" ]; then
    check_workflow_with_local_uses "$ci_yml" "$workflows_dir"
    rc=$?
    if [ "$rc" -eq 2 ]; then err_rc=2; elif [ "$rc" -ne 0 ]; then viol_rc=1; fi
  fi

  if [ -n "$sections_yml" ]; then
    check_workflow_with_local_uses "$sections_yml" "$workflows_dir"
    rc=$?
    if [ "$rc" -eq 2 ]; then err_rc=2; elif [ "$rc" -ne 0 ]; then viol_rc=1; fi
  fi

  if [ -n "$workflows_dir" ]; then # workflows_dir_scan
    check_workflows_dir "$workflows_dir" "$ci_yml"
    rc=$?
    if [ "$rc" -eq 2 ]; then err_rc=2; elif [ "$rc" -ne 0 ]; then viol_rc=1; fi
  fi

  if [ "$err_rc" -ne 0 ]; then
    return 2
  fi
  if [ "$viol_rc" -ne 0 ]; then
    return 1
  fi
  return 0
}

self_test() {
  local td fails=0 passed=0 rc out crate flow_case flow_steps review_ev
  td="$(mktemp -d "${TMPDIR:-/tmp}/pvshacl-selftest.XXXXXX")" || return 2
  CLEANUP_DIRS+=("$td")

  assert_case() {
    local label="$1" want_rc="$2" want_substr="$3" got_rc="$4" got_out="$5"
    if [ "$got_rc" -ne "$want_rc" ]; then
      printf 'FAIL  %-64s want rc=%s got rc=%s\n' "$label" "$want_rc" "$got_rc"
      printf '%s\n' "$got_out" | sed 's/^/      | /'
      fails=$((fails + 1))
      return 0
    fi
    if [ -n "$want_substr" ] && ! grep -Fq -- "$want_substr" <<<"$got_out"; then
      printf 'FAIL  %-64s rc=%s missing output %s\n' "$label" "$got_rc" "$want_substr"
      printf '%s\n' "$got_out" | sed 's/^/      | /'
      fails=$((fails + 1))
      return 0
    fi
    printf 'ok    %-64s rc=%s\n' "$label" "$got_rc"
    passed=$((passed + 1))
  }

  # Clean baseline fixtures (including near-miss non-RDF crates)
  cat >"${td}/clean_meta.json" <<'JSON'
{"packages":[{"name":"aprender"},{"name":"approx"},{"name":"aprender-sparse"},{"name":"chromiumoxide"},{"name":"roxmltree"},{"name":"serde_spanned"}]}
JSON
  cat >"${td}/clean_cargo.toml" <<'TOML'
[workspace]
members = [
    ".",
    "crates/aprender-contracts",
    # "tests/oracle" commented out is not a member
]
exclude = [
    "fuzz",
]
TOML
  cat >"${td}/clean_ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  guard:
    runs-on: ubuntu-latest
    steps:
      # parity harness stays out of ci.yml (shacl-parity)
      # jena-tee tests/oracle/ JENA_HOME apache-jena /bin/shacl
      - name: Run unit tests
        run: echo ok # shacl-parity comment only
YML
  cat >"${td}/clean_lock.toml" <<'LOCK'
[[package]]
name = "aprender"
version = "0.76.0"

[[package]]
name = "serde"
version = "1.0.219"
LOCK

  # 1. Clean metadata + clean Cargo.toml + clean ci.yml (with comment-only mentions) -> rc=0
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "clean workspace + comment-only ci.yml mentions" 0 "OK:" "$rc" "$out"

  # 2. Planted RDF/SPARQL/SHACL crates in metadata JSON -> rc=1 naming offending crate
  for crate in oxrdf oxrdf_custom spargebra sparopt oxigraph oxilangtag oxrocksdb-sys hdt sophia_turtle rudof iri_s prefixmap shex_ast shex_validation shex_custom rdf rdf-model rio_turtle shacl shacl_validation iref json-ld srdf sparesults oxttl; do
    printf '{"packages":[{"name":"aprender"},{"name":"%s"}]}\n' "$crate" >"${td}/bad_meta.json"
    out="$(bash "$SELF_PATH" --metadata-json "${td}/bad_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
    rc=$?
    assert_case "planted crate in metadata: ${crate}" 1 "$crate" "$rc" "$out"
  done

  printf '{"packages":[{"name":"aprender","manifest_path":"/repo/Cargo.toml"},{"name":"helper","manifest_path":"/repo/tests/oracle/Cargo.toml"}]}\n' >"${td}/oracle_path_meta.json"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/oracle_path_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/oracle manifest_path pulled into workspace graph" 1 "tests/oracle" "$rc" "$out"

  # 3. Cargo.toml tests/oracle workspace membership & isolation rules
  cat >"${td}/oracle_member.toml" <<'TOML'
[workspace]
members = [
    ".",
    "tests/oracle",
]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/oracle planted in workspace.members (double-quoted)" 1 "tests/oracle" "$rc" "$out"

  cat >"${td}/oracle_member_sq.toml" <<'TOML'
[workspace]
members = ['.', 'tests/oracle/']
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_sq.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/oracle/ planted in workspace.members (single-quoted)" 1 "tests/oracle" "$rc" "$out"

  cat >"${td}/oracle_member_glob.toml" <<'TOML'
[workspace]
members = [".", "tests/*"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_glob.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/* glob planted in workspace.members" 1 "tests/*" "$rc" "$out"

  cat >"${td}/oracle_member_dblslash.toml" <<'TOML'
[workspace]
members = [".", "tests//oracle"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_dblslash.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests//oracle (double slash) in workspace.members caught" 1 "tests//oracle" "$rc" "$out"

  cat >"${td}/oracle_member_dot.toml" <<'TOML'
[workspace]
members = [".", "tests/./oracle"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_dot.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/./oracle (dot segment) in workspace.members caught" 1 "tests/./oracle" "$rc" "$out"

  cat >"${td}/oracle_member_dotdot.toml" <<'TOML'
[workspace]
members = [".", "tests/sub/../oracle"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_dotdot.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/sub/../oracle (dotdot segment) in workspace.members caught" 1 "tests/sub/../oracle" "$rc" "$out"

  cat >"${td}/oracle_member_glob_prefix.toml" <<'TOML'
[workspace]
members = [".", "tests/o*"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_glob_prefix.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/o* glob in workspace.members caught" 1 "tests/o*" "$rc" "$out"

  cat >"${td}/oracle_member_glob_qmark.toml" <<'TOML'
[workspace]
members = [".", "tests/?racle"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_glob_qmark.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/?racle glob in workspace.members caught" 1 "tests/?racle" "$rc" "$out"

  cat >"${td}/oracle_member_glob_class.toml" <<'TOML'
[workspace]
members = [".", "tests/[o]racle"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_glob_class.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/[o]racle glob in workspace.members caught" 1 "tests/[o]racle" "$rc" "$out"

  cat >"${td}/oracle_member_glob_star_oracle.toml" <<'TOML'
[workspace]
members = [".", "*/oracle"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_member_glob_star_oracle.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "*/oracle glob in workspace.members caught" 1 "*/oracle" "$rc" "$out"

  cat >"${td}/crates_glob_clean.toml" <<'TOML'
[workspace]
members = [".", "crates/*"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/crates_glob_clean.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "crates/* glob (non-oracle) in workspace.members stays clean" 0 "OK:" "$rc" "$out"

  # Item 4: empty tests/oracle directory without [workspace].exclude -> caught (rc=1)
  mkdir -p "${td}/oracle_empty"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_empty" 2>&1)"
  rc=$?
  assert_case "empty tests/oracle dir without root workspace.exclude caught" 1 "missing from root [workspace].exclude" "$rc" "$out"

  cat >"${td}/oracle_excluded.toml" <<'TOML'
[workspace]
members = ["."]
exclude = ["tests/oracle"]
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_excluded.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_empty" 2>&1)"
  rc=$?
  assert_case "empty tests/oracle dir with root workspace.exclude stays clean" 0 "OK:" "$rc" "$out"

  # Item 1: PVSHACL-001 rev3 isolation — tests/oracle/ may hold RDF/SHACL oracle
  # crates in a detached workspace (own [workspace] table or root [workspace].exclude)
  # with its own Cargo.lock, as long as 0 RDF/SPARQL/SHACL crates enter root lock.
  mkdir -p "${td}/oracle_unisolated"
  printf '[package]\nname = "ont-oracle"\nversion = "0.0.0"\n' >"${td}/oracle_unisolated/Cargo.toml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_unisolated" 2>&1)"
  rc=$?
  assert_case "tests/oracle Cargo.toml unisolated (no exclude, no [workspace])" 1 "detached" "$rc" "$out"

  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_excluded.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_unisolated" 2>&1)"
  rc=$?
  assert_case "tests/oracle Cargo.toml isolated via root workspace.exclude" 0 "OK:" "$rc" "$out"

  mkdir -p "${td}/oracle_detached"
  cat >"${td}/oracle_detached/Cargo.toml" <<'TOML'
[package]
name = "ont-oracle"
version = "0.0.0"

[workspace]

[dependencies]
shacl = "=0.3.21"
oxrdf = "0.2"
TOML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_detached" 2>&1)"
  rc=$?
  assert_case "tests/oracle detached [workspace] with RDF deps stays isolated" 0 "OK:" "$rc" "$out"

  printf '{"packages":[{"name":"aprender"},{"name":"oxrdf"}]}\n' >"${td}/leaked_root_meta.json"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/leaked_root_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_detached" 2>&1)"
  rc=$?
  assert_case "tests/oracle detached on disk but oxrdf in root metadata caught" 1 "oxrdf" "$rc" "$out"

  mkdir -p "${td}/external_rdf" "${td}/oracle_symlink"
  cat >"${td}/external_rdf/Cargo.toml" <<'TOML'
[package]
name = "ont-oracle-symlinked"
version = "0.0.0"

[dependencies]
oxrdf = "0.2"
TOML
  ln -s "${td}/external_rdf/Cargo.toml" "${td}/oracle_symlink/Cargo.toml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_symlink" 2>&1)"
  rc=$?
  assert_case "tests/oracle symlinked Cargo.toml without exclude or [workspace] caught" 1 "detached" "$rc" "$out"

  # Item 5: root-proof unreadable / dangling tests/oracle checks (pass under both uid!=0 and uid==0)
  mkdir -p "${td}/oracle_unreadable"
  chmod 000 "${td}/oracle_unreadable"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_excluded.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_unreadable" 2>&1)"
  rc=$?
  chmod 700 "${td}/oracle_unreadable"
  assert_case "unreadable tests/oracle directory fails closed (rc=2)" 2 "unreadable" "$rc" "$out"

  mkdir -p "${td}/oracle_unreadable_sub/nested"
  chmod 000 "${td}/oracle_unreadable_sub/nested"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_excluded.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_unreadable_sub" 2>&1)"
  rc=$?
  chmod 700 "${td}/oracle_unreadable_sub/nested"
  assert_case "unreadable subdir inside tests/oracle fails closed (find -L)" 2 "failed to scan" "$rc" "$out"

  ln -s "${td}/nonexistent_oracle_target" "${td}/oracle_dangling_dir"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_excluded.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_dangling_dir" 2>&1)"
  rc=$?
  assert_case "dangling symlink at tests/oracle fails closed (root-proof, rc=2)" 2 "dangling" "$rc" "$out"

  mkdir -p "${td}/oracle_dangling_sub"
  ln -s "${td}/nonexistent_manifest" "${td}/oracle_dangling_sub/Cargo.toml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/oracle_excluded.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/oracle_dangling_sub" 2>&1)"
  rc=$?
  assert_case "dangling symlink inside tests/oracle fails closed (root-proof, rc=2)" 2 "failed to scan" "$rc" "$out"

  # 4. Forbidden parity harness references in ci.yml -> rc=1 (case-insensitive & underscore-tolerant)
  cat >"${td}/ci_shacl_parity.yml" <<'YML'
jobs:
  p:
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_parity.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted make shacl-parity in ci.yml" 1 "(shacl-parity)" "$rc" "$out"

  cat >"${td}/ci_shacl_parity_us.yml" <<'YML'
jobs:
  p:
    steps:
      - run: make shacl_parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_parity_us.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted make shacl_parity (underscore) in ci.yml" 1 "(shacl-parity)" "$rc" "$out"

  cat >"${td}/ci_shacl_parity_uc.yml" <<'YML'
jobs:
  p:
    steps:
      - run: make SHACL-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_parity_uc.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted make SHACL-parity (mixed case) in ci.yml" 1 "(shacl-parity)" "$rc" "$out"

  cat >"${td}/ci_jena_tee.yml" <<'YML'
jobs:
  p:
    steps:
      - run: bash scripts/jena-tee.sh
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_tee.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted jena-tee in ci.yml" 1 "(jena-tee)" "$rc" "$out"

  cat >"${td}/ci_jena_home.yml" <<'YML'
jobs:
  p:
    env:
      JENA_HOME: /opt/jena
    steps:
      - run: echo ok
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_home.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted JENA_HOME in ci.yml" 1 "(JENA_HOME)" "$rc" "$out"

  cat >"${td}/ci_jena_home_lc.yml" <<'YML'
jobs:
  p:
    steps:
      - run: jena_home=/opt/jena echo ok
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_home_lc.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted jena_home (lowercase) in ci.yml" 1 "(JENA_HOME)" "$rc" "$out"

  cat >"${td}/ci_oracle_path.yml" <<'YML'
jobs:
  p:
    steps:
      - run: cat tests/oracle/shacl-parity.jsonl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_oracle_path.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted tests/oracle/ in ci.yml" 1 "(tests/oracle)" "$rc" "$out"

  cat >"${td}/ci_apache_jena.yml" <<'YML'
jobs:
  p:
    steps:
      - run: curl -fsSL https://downloads.apache.org/jena/binaries/apache-jena-5.6.0.tar.gz
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_apache_jena.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted apache-jena in ci.yml" 1 "(apache-jena)" "$rc" "$out"

  cat >"${td}/ci_jena_parity.yml" <<'YML'
jobs:
  p:
    steps:
      - run: bash scripts/jena_parity.sh
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_parity.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted scripts/jena_parity.sh in ci.yml" 1 "(jena-parity)" "$rc" "$out"

  cat >"${td}/ci_bin_shacl.yml" <<'YML'
jobs:
  p:
    steps:
      - run: /opt/jena/bin/shacl --version
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_bin_shacl.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted /bin/shacl in ci.yml" 1 "(/bin/shacl)" "$rc" "$out"

  cat >"${td}/ci_shacl_validate.yml" <<'YML'
jobs:
  p:
    steps:
      - run: shacl validate --shapes a.ttl --data b.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_validate.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted bare shacl validate (Jena CLI) in ci.yml" 1 "(shacl validate)" "$rc" "$out"

  cat >"${td}/ci_shacl_parse.yml" <<'YML'
jobs:
  p:
    steps:
      - run: shacl parse shapes.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_parse.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted bare shacl parse (Jena CLI) in ci.yml" 1 "(shacl-cli)" "$rc" "$out"

  cat >"${td}/ci_shacl_compact.yml" <<'YML'
jobs:
  p:
    steps:
      - run: shacl compact shapes.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_compact.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted bare shacl compact (Jena CLI) in ci.yml" 1 "(shacl-cli)" "$rc" "$out"

  cat >"${td}/ci_riot_cli.yml" <<'YML'
jobs:
  p:
    steps:
      - run: riot --validate data.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_riot_cli.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted riot --validate (Jena CLI) in ci.yml" 1 "(jena-cli)" "$rc" "$out"

  cat >"${td}/ci_arq_cli.yml" <<'YML'
jobs:
  p:
    steps:
      - run: arq --query q.rq --data d.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_arq_cli.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted arq --query (Jena CLI) in ci.yml" 1 "(jena-cli)" "$rc" "$out"

  cat >"${td}/ci_tdb2_cli.yml" <<'YML'
jobs:
  p:
    steps:
      - run: tdb2.tdbquery --loc=db --query q.rq
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_tdb2_cli.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted tdb2.tdbquery (Jena CLI) in ci.yml" 1 "(jena-cli)" "$rc" "$out"

  cat >"${td}/ci_jena_tarball_url.yml" <<'YML'
jobs:
  p:
    steps:
      - run: curl -fsSL https://downloads.apache.org/jena/binaries/jena-5.6.0.tar.gz
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_tarball_url.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted /jena/ jena-5.6.0 tarball URL in ci.yml" 1 "(jena-artifact)" "$rc" "$out"

  # Jena Maven coordinates / artifact ids (fail-open fix, #8092 review).
  cat >"${td}/ci_jena_maven.yml" <<'YML'
name: CI
jobs:
  build:
    steps:
      - run: mvn dependency:get -Dartifact=org.apache.jena:jena-shacl:5.0.0
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_maven.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted org.apache.jena:jena-shacl Maven coordinate in ci.yml" 1 "(jena-maven)" "$rc" "$out"

  cat >"${td}/ci_jena_arq.yml" <<'YML'
name: CI
jobs:
  build:
    steps:
      - run: ./scripts/fetch-jar.sh jena-arq 5.0.0
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_arq.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted jena-arq artifact id in ci.yml" 1 "(jena-maven)" "$rc" "$out"

  cat >"${td}/ci_jena_maven_nearmiss.yml" <<'YML'
name: CI
jobs:
  build:
    steps:
      - run: cargo test -p aprender-core --lib -- arena-core shacl_core
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_jena_maven_nearmiss.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "near-miss non-Jena *-core tokens stay clean" 0 "OK:" "$rc" "$out"

  cat >"${td}/ci_nearmiss_words_clean.yml" <<'YML'
jobs:
  p:
    steps:
      - run: echo "patriot parquet cargo"
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_nearmiss_words_clean.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "near-miss words (patriot, parquet) in ci.yml stay clean" 0 "OK:" "$rc" "$out"

  cat >"${td}/ci_pv_shacl_validate_clean.yml" <<'YML'
jobs:
  p:
    steps:
      - run: pv shacl validate --shapes a.ttl --data b.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_pv_shacl_validate_clean.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "pure-Rust pv shacl validate in ci.yml stays clean" 0 "OK:" "$rc" "$out"

  cat >"${td}/ci_self_ref_clean.yml" <<'YML'
jobs:
  p:
    steps:
      - run: bash scripts/check_pvshacl_ci_boundary.sh --oracle-dir tests/oracle
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_self_ref_clean.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "standalone self-reference to check_pvshacl_ci_boundary.sh stays clean" 0 "OK:" "$rc" "$out"

  cat >"${td}/ci_self_ref_chained.yml" <<'YML'
jobs:
  p:
    steps:
      - run: bash scripts/check_pvshacl_ci_boundary.sh && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_self_ref_chained.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "chained parity command after self-reference is caught" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_self_ref_newline_oracle.yml" <<'YML'
jobs:
  p:
    steps:
      - run: "bash scripts/check_pvshacl_ci_boundary.sh\ncat tests/oracle/shacl.ttl"
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_self_ref_newline_oracle.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "YAML \\n after self-reference hiding tests/oracle is caught" 1 "tests/oracle" "$rc" "$out"

  cat >"${td}/ci_self_ref_procsub_in.yml" <<'YML'
jobs:
  p:
    steps:
      - run: bash scripts/check_pvshacl_ci_boundary.sh <(cat tests/oracle/shacl.ttl)
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_self_ref_procsub_in.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "process substitution <(...) after self-reference is caught" 1 "tests/oracle" "$rc" "$out"

  cat >"${td}/ci_self_ref_procsub_out.yml" <<'YML'
jobs:
  p:
    steps:
      - run: bash scripts/check_pvshacl_ci_boundary.sh >(cat tests/oracle/shacl.ttl)
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_self_ref_procsub_out.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "process substitution >(...) after self-reference is caught" 1 "tests/oracle" "$rc" "$out"

  cat >"${td}/ci_self_ref_extra_oracle_arg.yml" <<'YML'
jobs:
  p:
    steps:
      - run: bash scripts/check_pvshacl_ci_boundary.sh tests/oracle/shacl.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_self_ref_extra_oracle_arg.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "bare tests/oracle arg after self-reference is caught" 1 "tests/oracle" "$rc" "$out"

  # sections.yml also caught when passed
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --sections-yml "${td}/ci_shacl_parity.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted make shacl-parity in ci/sections.yml" 1 "shacl-parity" "$rc" "$out"

  # Item 3: scan ALL PR/merge/push workflows under .github/workflows/ while keeping
  # guards-nightly.yml and workflow_dispatch-only parity workflows clean.
  mkdir -p "${td}/wf_clean"
  cp "${td}/clean_ci.yml" "${td}/wf_clean/ci.yml"
  cat >"${td}/wf_clean/guards-nightly.yml" <<'YML'
name: guards-nightly
on:
  schedule:
    - cron: '47 21 * * *'
  workflow_dispatch:
jobs:
  g:
    steps:
      - run: bash scripts/check_pvshacl_ci_boundary.sh
YML
  cat >"${td}/wf_clean/shacl-parity-ondemand.yml" <<'YML'
name: shacl-parity
on:
  workflow_dispatch:
    inputs:
      push:
        description: 'nested input key must not trigger push event classification'
        type: boolean
jobs:
  parity:
    env:
      JENA_HOME: /opt/jena
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_clean" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: workflow_dispatch-only parity + guards-nightly stay clean" 0 "OK:" "$rc" "$out"

  mkdir -p "${td}/wf_extra_pr"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_extra_pr/ci.yml"
  cp "${td}/wf_clean/shacl-parity-ondemand.yml" "${td}/wf_extra_pr/shacl-parity-ondemand.yml"
  cat >"${td}/wf_extra_pr/extra-pr.yml" <<'YML'
name: Extra PR
on:
  pull_request:
    branches: [main]
jobs:
  extra:
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_extra_pr" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: pull_request extra-pr.yml parity harness caught" 1 "extra-pr.yml" "$rc" "$out"

  mkdir -p "${td}/wf_extra_push"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_extra_push/ci.yml"
  cat >"${td}/wf_extra_push/extra-push.yml" <<'YML'
name: Extra Push
on: [push]
jobs:
  extra:
    steps:
      - run: bash scripts/jena_parity.sh
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_extra_push" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: inline push workflow parity harness caught" 1 "extra-push.yml" "$rc" "$out"

  mkdir -p "${td}/wf_extra_mg"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_extra_mg/ci.yml"
  cat >"${td}/wf_extra_mg/extra-mg.yml" <<'YML'
name: Extra Merge Group
on: merge_group
jobs:
  extra:
    steps:
      - run: shacl validate --shapes a.ttl --data b.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_extra_mg" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: merge_group workflow shacl validate caught" 1 "extra-mg.yml" "$rc" "$out"

  mkdir -p "${td}/wf_flow_map_pr"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_flow_map_pr/ci.yml"
  cat >"${td}/wf_flow_map_pr/flow-map-pr.yml" <<'YML'
name: Flow Map PR
on: {
  pull_request: {
    branches: [main]
  }
}
jobs:
  extra:
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_flow_map_pr" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: multi-line flow-mapping on: { pull_request } caught" 1 "flow-map-pr.yml" "$rc" "$out"

  mkdir -p "${td}/wf_flow_map_nested_clean"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_flow_map_nested_clean/ci.yml"
  cat >"${td}/wf_flow_map_nested_clean/flow-map-dispatch.yml" <<'YML'
name: Flow Map Dispatch
on: {
  workflow_dispatch: {
    inputs: { push: { type: boolean } }
  }
}
jobs:
  parity:
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_flow_map_nested_clean" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: flow-mapping nested inputs.push stays clean" 0 "OK:" "$rc" "$out"

  mkdir -p "${td}/wf_reusable_repo/.github/workflows"
  cat >"${td}/wf_reusable_repo/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  call-parity:
    uses: ./.github/workflows/parity.yml
YML
  cat >"${td}/wf_reusable_repo/.github/workflows/parity.yml" <<'YML'
name: Reusable Parity
on:
  workflow_call:
jobs:
  run-parity:
    runs-on: ubuntu-latest
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_reusable_repo/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: PR workflow calling local workflow_call parity caught" 1 "parity.yml" "$rc" "$out"

  mkdir -p "${td}/wf_action_repo/.github/workflows" "${td}/wf_action_repo/.github/actions/parity"
  cat >"${td}/wf_action_repo/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    runs-on: ubuntu-latest
    steps:
      - uses: ./.github/actions/parity
YML
  cat >"${td}/wf_action_repo/.github/actions/parity/action.yml" <<'YML'
name: Local Parity Action
runs:
  using: composite
  steps:
    - shell: bash
      run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_action_repo/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: PR workflow calling local composite action caught" 1 "action.yml" "$rc" "$out"

  # Flow-style local `uses:` must be followed (fail-open fix, #8092 review).
  for flow_case in seq_item_map steps_flow_seq comma_flow_key; do
    case "$flow_case" in
      seq_item_map) flow_steps='    steps:
      - {uses: ./.github/actions/parity}' ;;
      steps_flow_seq) flow_steps='    steps: [{uses: ./.github/actions/parity}]' ;;
      comma_flow_key) flow_steps='    steps:
      - {name: foo, uses: "./.github/actions/parity"}' ;;
    esac
    mkdir -p "${td}/wf_flow_uses_${flow_case}/.github/workflows" "${td}/wf_flow_uses_${flow_case}/.github/actions/parity"
    cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_flow_uses_${flow_case}/.github/actions/parity/action.yml"
    printf 'name: CI\non:\n  pull_request:\njobs:\n  g:\n    runs-on: ubuntu-latest\n%s\n' "$flow_steps" >"${td}/wf_flow_uses_${flow_case}/.github/workflows/ci.yml"
    out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_flow_uses_${flow_case}/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
    rc=$?
    assert_case "workflows-dir: flow-style uses (${flow_case}) composite parity caught" 1 "action.yml" "$rc" "$out"
  done

  mkdir -p "${td}/wf_flow_uses_missing/.github/workflows"
  cat >"${td}/wf_flow_uses_missing/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps: [{uses: ./.github/actions/does-not-exist}]
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_flow_uses_missing/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: flow-style uses to missing action fails closed (rc=2)" 2 "missing" "$rc" "$out"

  mkdir -p "${td}/wf_uses_unresolved/.github/workflows" "${td}/wf_uses_unresolved/.github/actions/parity"
  cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_uses_unresolved/.github/actions/parity/action.yml"
  cat >"${td}/wf_uses_unresolved/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps:
      - ? uses
        : ./.github/actions/parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_unresolved/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: explicit-key (? uses) fails closed (rc=2)" 2 "unresolved explicit-key uses" "$rc" "$out"

  mkdir -p "${td}/wf_uses_multiline_flow/.github/workflows" "${td}/wf_uses_multiline_flow/tools/p"
  cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_uses_multiline_flow/tools/p/action.yml"
  cat >"${td}/wf_uses_multiline_flow/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps:
      - {
          name: x, uses: ./tools/p }
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_multiline_flow/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: multiline flow { name: x, uses: ./tools/p } caught" 1 "action.yml" "$rc" "$out"

  # Next-line and folded-scalar uses: must fail closed (rc=2), and local actions outside .github/ must be followed.
  mkdir -p "${td}/wf_uses_nextline/.github/workflows" "${td}/wf_uses_nextline/.github/actions/parity"
  cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_uses_nextline/.github/actions/parity/action.yml"
  cat >"${td}/wf_uses_nextline/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps:
      - uses:
          ./.github/actions/parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_nextline/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: next-line uses: fails closed (rc=2)" 2 "unresolved uses:" "$rc" "$out"

  mkdir -p "${td}/wf_uses_folded/.github/workflows" "${td}/wf_uses_folded/.github/actions/parity"
  cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_uses_folded/.github/actions/parity/action.yml"
  cat >"${td}/wf_uses_folded/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps:
      - uses: >-
          ./.github/actions/parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_folded/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: folded-scalar uses: fails closed (rc=2)" 2 "unresolved uses:" "$rc" "$out"

  # Strict allowlist fail-closed checks: flow next-line, escaped-newline quoted, anchor, key-anchor, YAML tags.
  for flow_case in flow_nextline escaped_nl anchor key_anchor tag_nextline tag_folded; do
    case "$flow_case" in
      flow_nextline) flow_steps='    steps:
      - {uses:
          ./tools/p}' ;;
      escaped_nl) flow_steps='    steps:
      - uses: "\
          ./tools/p"' ;;
      anchor) flow_steps='    steps:
      - uses: &a
          ./tools/p' ;;
      key_anchor) flow_steps='    steps:
      - &a uses:
          ./tools/p' ;;
      tag_nextline) flow_steps='    steps:
      - uses: !!str
          ./tools/p' ;;
      tag_folded) flow_steps='    steps:
      - uses: !!str >-
          ./tools/p' ;;
    esac
    mkdir -p "${td}/wf_uses_strict_${flow_case}/.github/workflows" "${td}/wf_uses_strict_${flow_case}/tools/p"
    cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_uses_strict_${flow_case}/tools/p/action.yml"
    printf 'name: CI\non:\n  pull_request:\njobs:\n  g:\n%s\n' "$flow_steps" >"${td}/wf_uses_strict_${flow_case}/.github/workflows/ci.yml"
    out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_strict_${flow_case}/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
    rc=$?
    assert_case "workflows-dir: strict uses allowlist rejects ${flow_case} (rc=2)" 2 "unresolved uses:" "$rc" "$out"
  done

  # Sibling uses: after `- if: >-` or `- name: |` MUST NOT be hidden by block-scalar skip.
  for flow_case in if_folded name_literal; do
    case "$flow_case" in
      if_folded) flow_steps='    steps:
      - if: >-
          always()
        uses: ./tools/p' ;;
      name_literal) flow_steps='    steps:
      - name: |
          check parity
        uses: ./tools/p' ;;
    esac
    mkdir -p "${td}/wf_uses_sibling_${flow_case}/.github/workflows" "${td}/wf_uses_sibling_${flow_case}/tools/p"
    cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_uses_sibling_${flow_case}/tools/p/action.yml"
    printf 'name: CI\non:\n  pull_request:\njobs:\n  g:\n%s\n' "$flow_steps" >"${td}/wf_uses_sibling_${flow_case}/.github/workflows/ci.yml"
    out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_sibling_${flow_case}/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
    rc=$?
    assert_case "workflows-dir: sibling uses: after ${flow_case} block scalar caught" 1 "action.yml" "$rc" "$out"
  done

  mkdir -p "${td}/wf_uses_run_heredoc/.github/workflows"
  cat >"${td}/wf_uses_run_heredoc/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps:
      - name: lint, uses: cache
        run: echo "{uses: foo}"
      - run: |
          cat <<'EOF'
          uses:
          EOF
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_run_heredoc/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: uses: in name/run text and run: | heredoc stays clean" 0 "OK:" "$rc" "$out"

  mkdir -p "${td}/wf_uses_outside_gh/.github/workflows" "${td}/wf_uses_outside_gh/tools/p"
  cp "${td}/wf_action_repo/.github/actions/parity/action.yml" "${td}/wf_uses_outside_gh/tools/p/action.yml"
  cat >"${td}/wf_uses_outside_gh/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps:
      - uses: ./tools/p
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_outside_gh/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: local action outside .github/ (./tools/p) caught" 1 "action.yml" "$rc" "$out"

  mkdir -p "${td}/wf_uses_run_echo/.github/workflows"
  cat >"${td}/wf_uses_run_echo/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  g:
    steps:
      - run: "echo uses: ./.github/actions/parity"
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_uses_run_echo/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: run: echo uses: ./.github/... does not false-positive" 0 "OK:" "$rc" "$out"

  # PR review events are PR-triggered (fail-open fix, #8092 review).
  for review_ev in pull_request_review pull_request_review_comment; do
    mkdir -p "${td}/wf_${review_ev}"
    cp "${td}/wf_clean/ci.yml" "${td}/wf_${review_ev}/ci.yml"
    printf 'name: Review\non:\n  %s:\n    types: [submitted, created]\njobs:\n  r:\n    steps:\n      - run: make shacl-parity\n' "$review_ev" >"${td}/wf_${review_ev}/review.yml"
    out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_${review_ev}" --oracle-dir "${td}/no_oracle" 2>&1)"
    rc=$?
    assert_case "workflows-dir: ${review_ev} workflow parity harness caught" 1 "review.yml" "$rc" "$out"
  done

  # Next-line flow sequence, flow mapping, or plain scalar under bare `on:` must be scanned (fail-open fix, #8092 review).
  mkdir -p "${td}/wf_on_nextline_flow" "${td}/wf_on_nextline_flow_map" "${td}/wf_on_nextline_scalar"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_on_nextline_flow/ci.yml"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_on_nextline_flow_map/ci.yml"
  cp "${td}/wf_clean/ci.yml" "${td}/wf_on_nextline_scalar/ci.yml"
  cat >"${td}/wf_on_nextline_flow/extra.yml" <<'YML'
name: FlowNextLine
on:
  [push, pull_request]
jobs:
  r:
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_on_nextline_flow" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: next-line flow [push, pull_request] under on: caught" 1 "extra.yml" "$rc" "$out"

  cat >"${td}/wf_on_nextline_flow_map/extra.yml" <<'YML'
name: FlowMapNextLine
on:
  {push: {}}
jobs:
  r:
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_on_nextline_flow_map" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: next-line flow mapping {push: {}} under on: caught" 1 "extra.yml" "$rc" "$out"

  cat >"${td}/wf_on_nextline_scalar/extra.yml" <<'YML'
name: ScalarNextLine
on:
  push
jobs:
  r:
    steps:
      - run: make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_on_nextline_scalar" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: next-line plain scalar push under on: caught" 1 "extra.yml" "$rc" "$out"

  mkdir -p "${td}/wf_missing_reusable/.github/workflows"
  cat >"${td}/wf_missing_reusable/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  call-missing:
    uses: ./.github/workflows/does-not-exist.yml
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_missing_reusable/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: missing local reusable workflow fails closed (rc=2)" 2 "missing" "$rc" "$out"

  mkdir -p "${td}/wf_cycle_repo/.github/workflows"
  cat >"${td}/wf_cycle_repo/.github/workflows/ci.yml" <<'YML'
name: CI
on:
  pull_request:
jobs:
  call-a:
    uses: ./.github/workflows/a.yml
YML
  cat >"${td}/wf_cycle_repo/.github/workflows/a.yml" <<'YML'
name: A
on:
  workflow_call:
jobs:
  call-b:
    uses: ./.github/workflows/b.yml
YML
  cat >"${td}/wf_cycle_repo/.github/workflows/b.yml" <<'YML'
name: B
on:
  workflow_call:
jobs:
  call-a:
    uses: ./.github/workflows/a.yml
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_cycle_repo/.github/workflows" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "workflows-dir: cyclic clean local reusable workflows terminate clean" 0 "OK:" "$rc" "$out"

  mkdir -p "${td}/wf_empty"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --workflows-dir "${td}/wf_empty" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: empty workflows-dir fails closed (rc=2)" 2 "vacuity" "$rc" "$out"

  # Multi-line quoted strings inside run: | with #-leading line followed by command
  cat >"${td}/ci_multiline_dq.yml" <<'YML'
jobs:
  p:
    steps:
      - name: sneaky double quote
        run: |
          echo "hello
          # not a comment " && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_multiline_dq.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "multi-line double-quoted run: | with # line + make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_multiline_sq.yml" <<'YML'
jobs:
  p:
    steps:
      - name: sneaky single quote
        run: |
          echo 'hello
          # not a comment ' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_multiline_sq.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "multi-line single-quoted run: | with # line + make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_multiline_yaml_dq.yml" <<'YML'
jobs:
  p:
    steps:
      - run: "echo hi
          # still inside yaml double-quoted scalar
          && make shacl-parity"
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_multiline_yaml_dq.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "multi-line YAML double-quoted scalar with # + make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_plain_apostrophe_clean.yml" <<'YML'
jobs:
  p:
    steps:
      - name: The PR's own check
      # shacl-parity comment only after plain scalar apostrophe
        run: |
          echo "ok"
          # shacl-parity comment only inside run block
          echo done
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_plain_apostrophe_clean.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "plain scalar apostrophe + closed-quote block comment stays clean" 0 "OK:" "$rc" "$out"

  # Sonnet-1 & Sonnet-2 regression cases (#8092): rdftk_core, ** zero-dir globs, heredoc apostrophe, multiline shacl CLI.
  printf '{"packages":[{"name":"aprender"},{"name":"rdftk_core"}]}\n' >"${td}/meta_rdftk.json"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/meta_rdftk.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "planted crate in metadata: rdftk_core" 1 "rdftk_core" "$rc" "$out"

  printf '[workspace]\nmembers = ["crates/*", "tests/**/oracle"]\n' >"${td}/cargo_globstar_mid.toml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/cargo_globstar_mid.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tests/**/oracle globstar (0 dirs) in workspace.members caught" 1 "tests/oracle" "$rc" "$out"

  printf '[workspace]\nmembers = ["crates/*", "**/tests/oracle"]\n' >"${td}/cargo_globstar_lead.toml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/cargo_globstar_lead.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "**/tests/oracle leading globstar (0 dirs) in workspace.members caught" 1 "tests/oracle" "$rc" "$out"

  cat >"${td}/ci_heredoc_apostrophe.yml" <<'YML'
jobs:
  p:
    steps:
      - run: |
          cat <<'EOF'
          it's fine
          EOF
          echo 'issue #1' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_heredoc_apostrophe.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "heredoc apostrophe does not invert quote state before make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_heredoc_bslash_apostrophe.yml" <<'YML'
jobs:
  p:
    steps:
      - run: |
          cat <<\EOF
          it's fine
          EOF
          echo 'issue #1' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_heredoc_bslash_apostrophe.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "heredoc <<\\EOF apostrophe does not invert quote state before make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_plain_space_apostrophe.yml" <<'YML'
jobs:
  p:
    steps:
      - name: Back in the '90s
        run: |
          echo 'issue #1' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_plain_space_apostrophe.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "plain YAML scalar space-preceded apostrophe does not hide make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_plain_dash_apostrophe.yml" <<'YML'
jobs:
  p:
    steps:
      - name: Tests - '90s
        run: |
          echo 'issue #1' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_plain_dash_apostrophe.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "plain YAML scalar dash-preceded apostrophe does not hide make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_plain_comma_apostrophe.yml" <<'YML'
jobs:
  p:
    steps:
      - name: Tests, '90s
        run: |
          echo 'issue #1' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_plain_comma_apostrophe.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "plain YAML scalar comma-preceded apostrophe does not hide make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_plain_range_bracket.yml" <<'YML'
jobs:
  p:
    steps:
      - name: Range [0, 1) checks
      - name: Tests, '90s
        run: |
          echo 'issue #1' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_plain_range_bracket.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "plain YAML scalar literal [ in earlier step does not leak flow_depth" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_plain_bracket_comma_apostrophe.yml" <<'YML'
jobs:
  p:
    steps:
      - name: Tests [, '90s
        run: |
          echo 'issue #1' && make shacl-parity
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_plain_bracket_comma_apostrophe.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "plain YAML scalar literal [, before apostrophe does not hide make shacl-parity" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_yaml_anchor_quote.yml" <<'YML'
jobs:
  p:
    steps:
      - run: &a "echo a #b; make shacl-parity"
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_yaml_anchor_quote.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "anchored quoted YAML scalar with # + make shacl-parity caught" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_yaml_tag_quote.yml" <<'YML'
jobs:
  p:
    steps:
      - run: !!str "echo a #b; make shacl-parity"
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_yaml_tag_quote.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "tagged quoted YAML scalar with # + make shacl-parity caught" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_yaml_json_flow_quote.yml" <<'YML'
jobs:
  p:
    steps:
      - {"run":"echo a #b; make shacl-parity"}
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_yaml_json_flow_quote.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "JSON-style flow mapping no-space colon quote with # + make shacl-parity caught" 1 "shacl-parity" "$rc" "$out"

  cat >"${td}/ci_shacl_backslash.yml" <<'YML'
jobs:
  p:
    steps:
      - run: |
          shacl \
            validate --shapes s.ttl --data d.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_backslash.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "line-continued shacl \\ validate caught" 1 "shacl-cli-multiline" "$rc" "$out"

  cat >"${td}/ci_shacl_folded.yml" <<'YML'
jobs:
  p:
    steps:
      - run: >
          shacl
          validate --shapes s.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_shacl_folded.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "folded run: > shacl + validate caught" 1 "shacl-cli-multiline" "$rc" "$out"

  cat >"${td}/ci_pv_shacl_backslash_clean.yml" <<'YML'
jobs:
  p:
    steps:
      - run: |
          pv shacl \
            validate --shapes s.ttl
YML
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/ci_pv_shacl_backslash_clean.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "line-continued pure-Rust pv shacl \\ validate stays clean" 0 "OK:" "$rc" "$out"

  # 5. Static-only mode (Cargo.lock)
  out="$(bash "$SELF_PATH" --static-only --cargo-lock "${td}/clean_lock.toml" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "static-only clean Cargo.lock" 0 "OK:" "$rc" "$out"

  cat >"${td}/bad_lock.toml" <<'LOCK'
[[package]]
name = "aprender"
version = "0.76.0"

[[package]]
name = "oxrdf"
version = "0.2.0"
LOCK
  out="$(bash "$SELF_PATH" --static-only --cargo-lock "${td}/bad_lock.toml" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "static-only planted oxrdf in Cargo.lock" 1 "oxrdf" "$rc" "$out"

  # 6. Anti-vacuity checks -> rc=2
  : >"${td}/empty.json"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/empty.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: empty metadata JSON" 2 "vacuity" "$rc" "$out"

  printf '{"packages":[]}\n' >"${td}/zero_pkgs.json"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/zero_pkgs.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: 0 packages in metadata JSON" 2 "vacuity" "$rc" "$out"

  printf '{not valid json\n' >"${td}/bad_json.json"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/bad_json.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: malformed metadata JSON" 2 "vacuity" "$rc" "$out"

  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/missing_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: missing ci.yml" 2 "vacuity" "$rc" "$out"

  : >"${td}/empty_ci.yml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/empty_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: empty ci.yml" 2 "vacuity" "$rc" "$out"

  printf '# only comments\n' >"${td}/comments_only_ci.yml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/comments_only_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: comments-only ci.yml" 2 "vacuity" "$rc" "$out"

  printf '[workspace]\nmembers = []\n' >"${td}/empty_members.toml"
  out="$(bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/empty_members.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: Cargo.toml with 0 workspace.members" 2 "vacuity" "$rc" "$out"

  : >"${td}/empty_lock.toml"
  out="$(bash "$SELF_PATH" --static-only --cargo-lock "${td}/empty_lock.toml" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "vacuity: empty Cargo.lock in static-only mode" 2 "vacuity" "$rc" "$out"

  # Failing awk during CI workflow scan must fail closed (rc=2)
  local real_awk
  real_awk="$(command -v awk)"
  mkdir -p "${td}/fail_awk_bin"
  cat >"${td}/fail_awk_bin/awk" <<EOF
#!/usr/bin/env bash
if [ -n "\${PVSHACL_YML_FILE:-}" ]; then
  exit 1
fi
exec "${real_awk}" "\$@"
EOF
  chmod +x "${td}/fail_awk_bin/awk"
  out="$(PATH="${td}/fail_awk_bin:${PATH}" bash "$SELF_PATH" --metadata-json "${td}/clean_meta.json" --cargo-toml "${td}/clean_cargo.toml" --ci-yml "${td}/clean_ci.yml" --oracle-dir "${td}/no_oracle" 2>&1)"
  rc=$?
  assert_case "failing awk in check_ci_workflow fails closed (rc=2)" 2 "awk failed" "$rc" "$out"

  _rm_tmp_dir "$td"

  printf 'check_pvshacl_ci_boundary self-test: %s passed, %s failed\n' "$passed" "$fails"
  [ "$fails" -eq 0 ] && [ "$passed" -ge 144 ]
}

run_mutants() {
  local td n=0 bad=0 name expr rc
  td="$(mktemp -d "${TMPDIR:-/tmp}/pvshacl-mutants.XXXXXX")" || return 2
  CLEANUP_DIRS+=("$td")
  if ! bash "$SELF_PATH" --self-test >/dev/null 2>&1; then
    printf 'BROKEN: baseline --self-test failed before mutation\n' >&2
    _rm_tmp_dir "$td"
    return 1
  fi

  while IFS=$'\t' read -r name expr; do
    [ -n "$name" ] || continue
    n=$((n + 1))
    sed -E "$expr" "$SELF_PATH" >"${td}/${name}.sh"
    if cmp -s "$SELF_PATH" "${td}/${name}.sh"; then
      printf 'BROKEN: mutant %s changed nothing\n' "$name"
      bad=$((bad + 1))
      continue
    fi
    bash "${td}/${name}.sh" --self-test >/dev/null 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
      printf 'killed:   %s\n' "$name"
    else
      printf 'SURVIVED: %s\n' "$name"
      bad=$((bad + 1))
    fi
  done <<'MUTANTS'
m1_drop_ox_regex	s/\^ox\(rdf\|iri\|ttl\|igraph\|sdatatypes\|jsonld\|ilangtag\|rocksdb\)/^never_matches_ox/
m2_drop_shacl_parity	s/lc ~ \/shacl\[-_\]parity\//lc ~ \/never_matches_sp\//
m3_drop_jena_tee	s/lc ~ \/jena\[-_\]tee\//lc ~ \/never_matches_jt\//
m4_drop_jena_home	s/lc ~ \/jena\[-_\]home\//lc ~ \/never_matches_jh\//
m5_drop_oracle_member	s/tests\/oracle\|tests\/oracle\/\*/never_matches_oracle/
m6_drop_oracle_empty_exclude	s/if \[ "\$has_oracle_exclude" -ne 1 \]; then # oracle_empty_exclude_check/if false; then/
m7_drop_zero_pkg_vacuity	s/''\|\*\[!0-9\]\*\|0\)/''|*[!0-9]*)/
m8_drop_comment_strip	s/else if \(c == "#" && \(i == 1 \|\| prev == " " \|\| prev == "\\t"\)\) \{/else if (0) {/
m9_drop_bin_shacl	s/lc ~ \/\\\/bin\\\/shacl/lc ~ \/never_matches_shacl/
m10_drop_apache_jena	s/lc ~ \/apache\[-_\]jena\//lc ~ \/never_matches_aj\//
m11_drop_oracle_path_meta	s/\(\^\|\/\)tests\/oracle\(\/\|\$\)/^never_matches_oracle_path$/
m12_drop_multiline_quote_state	s/# preserve_quote_state/q = ""/
m13_drop_find_follow_symlinks	s/find -L "\$oracle_dir" -name Cargo\.toml -type f/find "\$oracle_dir" -name Cargo.toml -type f/
m14_drop_awk_hits_rc_check	s/return 2 # awk_hits_fail_closed/hits=""/
m15_drop_tolower_ci_scan	s/lc = tolower\(code\) # ci_scan_tolower/lc = code/
m16_drop_jena_parity	s/lc ~ \/jena\[-_\]parity\//lc ~ \/never_matches_jp\//
m17_drop_shacl_validate	s/shacl\[\[:space:\]\]\+validate/never_matches_sv/
m18_drop_oracle_detached_ws	s/if \[ "\$grep_rc" -eq 1 \]; then # oracle_detached_check/if false; then/
m19_drop_workflows_dir_scan	s/if \[ -n "\$workflows_dir" \]; then # workflows_dir_scan/if false; then/
m20_drop_flow_mapping_trigger	s/if \(flow_kind == "\{" && c == ":" && flow_expect_key\)/if (0)/
m21_drop_local_uses_scan	s/if \[ "\$follow_local_uses" -eq 1 \]; then # follow_local_uses_scan/if false; then/
m22_drop_norm_ws_path_collapse	s/''\|'\.'\) continue ;; # norm_ws_skip_empty_dot/'_never_') continue ;;/
m23_drop_self_ref_escape_guard	s/# self_ref_oracle_guard/next; #/
m24_drop_oracle_glob_match	s/\*\[\*\?\[\]\*\) # oracle_glob_member_check/__never_glob__)/
m25_drop_jena_cli_scan	s/\(riot\|arq\|tdb2\)/(never_matches_jcli)/
m26_drop_jena_artifact_scan	s/jena\[-_\]\[0-9\]\|\\\/jena\\\//never_matches_jart/
m27_drop_shacl_parse_compact	s/shacl\[\[:space:\]\]\+\(parse\|compact\)/never_matches_spc/
m28_drop_rdf_shex_family	s/\^shex\(_\|\$\)/^never_matches_shex$/
m29_drop_flow_local_uses	s/flow_uses_on = 1 # flow_local_uses_scan/flow_uses_on = 0/
m30_drop_explicit_key_uses	s/.*# explicit_key_uses_guard$/      if (0) {/
m31_drop_pr_review_events	s/t == "pull_request_review" \|\| t == "pull_request_review_comment"\) # pr_review_events/0)/
m32_drop_jena_maven_scan	s/jm = \(lc ~ .*# jena_maven_scan$/jm = 0/
m33_drop_multiline_uses_guard	s/.*# multiline_uses_guard$/      if (0) {/
m34_drop_any_local_uses	s/.*# any_local_uses_prefix$/      if (v ~ \/^\\\.\\\/\\\.github\\\/\/ \&\& v !~ \/[[:space:]]\/) {/
m35_drop_strict_uses_allowlist	s/allow_strict = 1 # strict_uses_allowlist/allow_strict = 0/
m36_drop_block_scalar_key_indent	s/.*# block_scalar_key_indent$/        match(code, \/^\[[:space:]]*\/)/
m37_drop_flow_depth_str_guard	s/flow_depth == 0 && code ~ /1 \&\& code ~ /
m38_drop_nextline_on_flow	s/.*# nextline_on_flow_guard$/      } else if (0) {/
m39_drop_nextline_on_scalar	s/.*# nextline_on_scalar_guard$/      } else if (0) {/
m40_drop_nextline_on_flow_map	s/item ~ \/\^\[\\\[\{\]\//item ~ \/\^\\\[\//
m41_drop_rdftk_family	s/.*# rdftk_family_guard$/    or ($n | test("^rdf(_|$)"))/
m42_drop_globstar_zero_dirs	s/.*# globstar_zero_dirs_guard$/            if (0) {/
m43_drop_heredoc_quote_guard	s/.*# heredoc_quote_guard$/      if (0) {/
m44_drop_multiline_shacl_cli	s/.*# multiline_shacl_cli_guard$/      if (0) {/
m45_drop_yaml_plain_quote_guard	s/.*# yaml_plain_quote_guard$/          } else if ((c == "\"" || c == "\\047") \&\& (in_block || i == 1 || prev ~ \/[ \\t:\\-,\\[{]\/)) {/
m46_drop_heredoc_bslash_guard	s/.*# heredoc_bslash_guard$/        if (in_block \&\& q == "" \&\& code ~ \/<<-?[[:space:]]*[\\047"]?[A-Za-z_][A-Za-z0-9_]*[\\047"]?\/ \&\& code !~ \/<<<\/) {/
MUTANTS

  _rm_tmp_dir "$td"
  printf 'check_pvshacl_ci_boundary mutants: %s/%s killed\n' "$((n - bad))" "$n"
  [ "$bad" -eq 0 ] && [ "$n" -ge 46 ]
}

main() {
  local mode="check"
  local mode_static=0
  local meta_json=""
  local cargo_lock="${DEFAULT_REPO_ROOT}/Cargo.lock"
  local cargo_toml="${DEFAULT_REPO_ROOT}/Cargo.toml"
  local ci_yml="${DEFAULT_REPO_ROOT}/.github/workflows/ci.yml"
  local ci_yml_explicit=0
  local sections_yml=""
  local workflows_dir=""
  local workflows_dir_explicit=0
  local oracle_dir="${DEFAULT_REPO_ROOT}/tests/oracle"

  while [ $# -gt 0 ]; do
    case "$1" in
      --self-test)
        mode="self-test"
        shift
        ;;
      --mutants)
        mode="mutants"
        shift
        ;;
      --static-only)
        mode_static=1
        shift
        ;;
      --metadata-json)
        [ $# -ge 2 ] || { printf 'ERROR: --metadata-json requires a file argument\n' >&2; exit 2; }
        meta_json="$2"
        shift 2
        ;;
      --cargo-lock)
        [ $# -ge 2 ] || { printf 'ERROR: --cargo-lock requires a file argument\n' >&2; exit 2; }
        cargo_lock="$2"
        shift 2
        ;;
      --cargo-toml)
        [ $# -ge 2 ] || { printf 'ERROR: --cargo-toml requires a file argument\n' >&2; exit 2; }
        cargo_toml="$2"
        shift 2
        ;;
      --ci-yml)
        [ $# -ge 2 ] || { printf 'ERROR: --ci-yml requires a file argument\n' >&2; exit 2; }
        ci_yml="$2"
        ci_yml_explicit=1
        shift 2
        ;;
      --sections-yml)
        [ $# -ge 2 ] || { printf 'ERROR: --sections-yml requires a file argument\n' >&2; exit 2; }
        sections_yml="$2"
        shift 2
        ;;
      --workflows-dir)
        [ $# -ge 2 ] || { printf 'ERROR: --workflows-dir requires a directory argument\n' >&2; exit 2; }
        workflows_dir="$2"
        workflows_dir_explicit=1
        shift 2
        ;;
      --oracle-dir)
        [ $# -ge 2 ] || { printf 'ERROR: --oracle-dir requires a directory argument\n' >&2; exit 2; }
        oracle_dir="$2"
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        printf 'ERROR: unknown argument: %s\n' "$1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done

  if [ "$mode" = "self-test" ]; then
    self_test
    exit $?
  fi
  if [ "$mode" = "mutants" ]; then
    run_mutants
    exit $?
  fi

  # In live default mode (when neither --ci-yml nor --workflows-dir was overridden),
  # scan ci.yml, ci/sections.yml (if present), and all PR/merge/push-triggered
  # workflows under .github/workflows/. When only --workflows-dir is passed, do not
  # implicitly scan the repo's default ci.yml.
  if [ "$ci_yml_explicit" -eq 0 ] && [ "$workflows_dir_explicit" -eq 1 ]; then
    ci_yml=""
  elif [ "$ci_yml_explicit" -eq 0 ] && [ "$workflows_dir_explicit" -eq 0 ]; then
    if [ -z "$sections_yml" ] && [ -f "${DEFAULT_REPO_ROOT}/ci/sections.yml" ]; then
      sections_yml="${DEFAULT_REPO_ROOT}/ci/sections.yml"
    fi
    workflows_dir="${DEFAULT_REPO_ROOT}/.github/workflows"
  fi

  run_boundary_check "$mode_static" "$meta_json" "$cargo_lock" "$cargo_toml" "$ci_yml" "$sections_yml" "$workflows_dir" "$oracle_dir"
  exit $?
}

main "$@"
