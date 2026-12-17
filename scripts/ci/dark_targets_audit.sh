#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --self-test | [--baseline <file>] [--strict] <repo_root>" >&2
  exit 2
}

run_audit() {
  local repo_root="$1" baseline="${2:-}" strict="${3:-0}"
  local targets_file refs_file total=0 dark=0 new_dark=0 sorted_targets c t is_ref in_base
  targets_file=$(mktemp)
  refs_file=$(mktemp)
  trap 'rm -f "${targets_file:-}" "${refs_file:-}"' RETURN

  if [[ -d "${repo_root}/crates" ]]; then
    local cdir crate f d
    for cdir in "${repo_root}"/crates/*; do
      [[ -d "$cdir" ]] || continue
      crate=$(basename "$cdir")
      if [[ -d "${cdir}/tests" ]]; then
        for f in "${cdir}"/tests/*.rs; do
          [[ -f "$f" ]] && printf '%s\t%s\n' "$crate" "$(basename "$f" .rs)" >>"$targets_file"
        done
        for f in "${cdir}"/tests/*/main.rs; do
          [[ -f "$f" ]] || continue
          d=$(dirname "$f")
          printf '%s\t%s\n' "$crate" "$(basename "$d")" >>"$targets_file"
        done
      fi
      if [[ -f "${cdir}/Cargo.toml" ]]; then
        awk -v c="$crate" '
          function flush() {
            res = (tn != "" ? tn : tp)
            if (in_t && res != "") printf "%s\t%s\n", c, res
            in_t=0; tn=""; tp=""
          }
          /^\[\[test\]\]/ { flush(); in_t=1; next }
          /^\[/ { flush(); next }
          in_t && /^[[:space:]]*name[[:space:]]*=/ {
            tn=$0; sub(/.*name[[:space:]]*=[[:space:]]*"/, "", tn); sub(/".*/, "", tn)
          }
          in_t && /^[[:space:]]*path[[:space:]]*=/ {
            tp=$0; sub(/.*path[[:space:]]*=[[:space:]]*"/, "", tp); sub(/".*/, "", tp)
            sub(/.*\//, "", tp); sub(/\.rs$/, "", tp)
          }
          END { flush() }
        ' "${cdir}/Cargo.toml" >>"$targets_file"
      fi
    done
  fi

  local -a ref_inputs=()
  if [[ -d "${repo_root}/ci/explicit-test-commands.d" ]]; then
    local rf
    for rf in "${repo_root}"/ci/explicit-test-commands.d/*; do
      [[ -f "$rf" ]] && ref_inputs+=("$rf")
    done
  fi
  [[ -f "${repo_root}/ci/sections.yml" ]] && ref_inputs+=("${repo_root}/ci/sections.yml")

  if [[ "${#ref_inputs[@]}" -gt 0 ]]; then
    awk '
      {
        sub(/#.*/, "")
        nc = split($0, cmds, /(&&|\|\||;|\|)/)
        for (k=1; k<=nc; k++) {
          nt = split(cmds[k], tok, /[[:space:]]+/)
          crate=""
          for (i=1; i<=nt; i++) {
            if ((tok[i] == "-p" || tok[i] == "--package") && i < nt) { crate=tok[i+1]; gsub(/["'\'',]/, "", crate) }
            else if (tok[i] ~ /^-p=/) { crate=tok[i]; sub(/^-p=/, "", crate); gsub(/["'\'',]/, "", crate) }
            else if (tok[i] ~ /^--package=/) { crate=tok[i]; sub(/^--package=/, "", crate); gsub(/["'\'',]/, "", crate) }
          }
          if (crate != "") {
            for (i=1; i<nt; i++) {
              if (tok[i] == "--test") {
                t=tok[i+1]; gsub(/["'\'',]/, "", t)
                if (t != "" && t !~ /^-/) printf "%s\t%s\n", crate, t
              }
            }
          }
        }
      }
    ' "${ref_inputs[@]}" | sort -u >"$refs_file"
  fi

  if [[ -s "$targets_file" ]]; then
    sorted_targets=$(sort -u "$targets_file")
    total=$(printf '%s\n' "$sorted_targets" | wc -l | tr -d ' ')
    while IFS=$'\t' read -r c t; do
      [[ -n "$c" && -n "$t" ]] || continue
      is_ref=0
      if grep -Fqx "${c}"$'\t'"${t}" "$refs_file" 2>/dev/null; then
        is_ref=1
      fi
      if [[ "$is_ref" -eq 0 ]]; then
        dark=$((dark + 1))
        in_base=0
        if [[ -n "$baseline" && -f "$baseline" ]]; then
          if grep -Eq "^(DARK[[:space:]]+)?${c}[[:space:]]+${t}$" "$baseline"; then
            in_base=1
          fi
        fi
        if [[ "$in_base" -eq 0 ]]; then
          new_dark=$((new_dark + 1))
          printf 'DARK %s %s\n' "$c" "$t"
        fi
      fi
    done <<<"$sorted_targets"
  fi

  printf 'SUMMARY: total=%d dark=%d new_dark=%d\n' "$total" "$dark" "$new_dark"
  if [[ "$total" -eq 0 ]]; then
    return 2
  fi
  if [[ "$strict" -eq 1 && "$new_dark" -gt 0 ]]; then
    return 1
  fi
  return 0
}

run_self_test() {
  local tmp empty_dir out rc
  tmp=$(mktemp -d)
  trap 'rm -rf "${tmp:-}"' RETURN

  mkdir -p "${tmp}/crates/alpha/tests/submod" "${tmp}/crates/alpha/tests/nested_custom" "${tmp}/crates/beta/tests" "${tmp}/ci/explicit-test-commands.d"
  cat >"${tmp}/crates/alpha/Cargo.toml" <<'EOF'
[package]
name = "alpha"
version = "0.1.0"

[[test]]
name = "custom_t"
path = "tests/custom_t_impl.rs"

[[test]]
path = "tests/nested_custom/nameless_case.rs"
EOF
  : >"${tmp}/crates/alpha/tests/covered_one.rs"
  : >"${tmp}/crates/alpha/tests/submod/main.rs"
  : >"${tmp}/crates/alpha/tests/nested_custom/nameless_case.rs"
  : >"${tmp}/crates/alpha/tests/zz_planted.rs"
  : >"${tmp}/crates/alpha/tests/zz_commented.rs"
  : >"${tmp}/crates/alpha/tests/zz_bare.rs"
  : >"${tmp}/crates/alpha/tests/zz_chain.rs"
  : >"${tmp}/crates/beta/tests/zz_other.rs"
  printf '%s\n' "cargo test -p alpha --test covered_one" "# cargo test -p alpha --test zz_commented" "cargo test --test zz_bare" "cargo test -p alpha && cargo test --test zz_chain" "cargo test -p alpha --test zz_other && cargo test -p beta" >"${tmp}/ci/explicit-test-commands.d/01.cmd"
  printf '%s\n' "  - cargo test -p alpha --test submod" "  - cargo test --package=alpha --test custom_t" >"${tmp}/ci/sections.yml"

  set +e
  out=$(run_audit "$tmp" "" 1)
  rc=$?
  set -e
  [[ "$rc" -eq 1 ]] || { echo "SELF-TEST FAIL: expected rc=1, got $rc" >&2; exit 1; }
  printf '%s\n' "$out" | grep -Fxq "DARK alpha nameless_case" || { echo "SELF-TEST FAIL: missing DARK alpha nameless_case" >&2; exit 1; }
  printf '%s\n' "$out" | grep -Fxq "DARK alpha zz_planted" || { echo "SELF-TEST FAIL: missing DARK alpha zz_planted" >&2; exit 1; }
  printf '%s\n' "$out" | grep -Fxq "DARK alpha zz_commented" || { echo "SELF-TEST FAIL: missing DARK alpha zz_commented" >&2; exit 1; }
  printf '%s\n' "$out" | grep -Fxq "DARK alpha zz_bare" || { echo "SELF-TEST FAIL: missing DARK alpha zz_bare" >&2; exit 1; }
  printf '%s\n' "$out" | grep -Fxq "DARK alpha zz_chain" || { echo "SELF-TEST FAIL: missing DARK alpha zz_chain" >&2; exit 1; }
  printf '%s\n' "$out" | grep -Fxq "DARK beta zz_other" || { echo "SELF-TEST FAIL: missing DARK beta zz_other" >&2; exit 1; }
  printf '%s\n' "$out" | grep -Fxq "SUMMARY: total=9 dark=6 new_dark=6" || { echo "SELF-TEST FAIL: bad summary: $out" >&2; exit 1; }

  empty_dir="${tmp}/empty"
  mkdir -p "$empty_dir"
  set +e
  run_audit "$empty_dir" "" 0 >/dev/null
  rc=$?
  set -e
  [[ "$rc" -eq 2 ]] || { echo "SELF-TEST FAIL: empty dir expected rc=2, got $rc" >&2; exit 1; }

  echo "SELF-TEST PASS"
}

main() {
  local baseline="" strict=0 self_test=0 repo_root=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --self-test) self_test=1; shift ;;
      --baseline) [[ $# -ge 2 ]] || usage; baseline="$2"; shift 2 ;;
      --strict) strict=1; shift ;;
      -h|--help) usage ;;
      -*) usage ;;
      *) repo_root="$1"; shift ;;
    esac
  done
  if [[ "$self_test" -eq 1 ]]; then
    run_self_test
    exit 0
  fi
  [[ -n "$repo_root" ]] || usage
  run_audit "$repo_root" "$baseline" "$strict"
}

main "$@"
