#!/usr/bin/env bash
# FLOW-010 E5: a crate whose Rust can reach OTHER crates' files at run time is a reader edge that cargo metadata
# cannot see. scripts/affected_set.sh must list it in READERS (the only list that puts a crate in a non-ALL set),
# or a change to the crate it reads would skip its tests. RED on a crate with any path-escape form and no entry.
# Over-approximates on purpose: a false positive only adds a crate to READERS (more tests run); a miss skips tests.
# Flagged in any .rs: a string holding `..`, parent(), ancestors(), current_dir, a "crates/" string or "crates",
# CARGO_WORKSPACE_DIR, workspace_path_or_skip, read_dir(...) naming MANIFEST/crates/root/workspace, format!(...)
# naming MANIFEST_DIR or crates/. Comment-only lines and files under a target/ path component are skipped.
# Usage: check_affected_readers.sh [crates-dir] | --self-test | --list
set -euo pipefail
SET="${AFFECTED_SET_SH:-scripts/affected_set.sh}"
# the exact file:line exemptions (a crate-wide exemption hides a later reader in the same crate)
ALLOW="${AFFECTED_READERS_ALLOW:-crates/aprender-bench-tokenizer/src/lib.rs:50}"   # joins ../.. only for <root>/tokenizer.json and <root>/models/
PAT='"\.\."|"[^"]*(\.\./|/\.\.)[^"]*"|\bparent\(\)|ancestors\(\)|current_dir|"[^"]*crates/|"crates"|CARGO_WORKSPACE_DIR|workspace_path_or_skip|read_dir\([^)]*(MANIFEST|crates|root|workspace)|format!\([^)]*(MANIFEST_DIR|crates/)'
EVIDENCE_PAT='"[^"]*evidence/|"[^"]*/evidence"|(join|push|Path::new|PathBuf::from|OsStr::new|rel|read_dir|read_to_string|read|open|metadata|exists|try_exists|canonicalize)\([^;]*"evidence"|[A-Za-z0-9_]+\([[:space:]]*"evidence"|,[[:space:]]*"evidence"[[:space:]]*[,)]|(format|concat)![({[].*"evidence"|(^|[^!])\[([^][]|\[[^]]*\])*"evidence"|\[[^]]*"evidence"[[:space:]]*[],]|=[[:space:]]*"evidence"|^[[:space:]]*"evidence"|"evidence"'
APR_CLI_PAT='crates/apr-cli|apr-cli/|"apr-cli"|-p apr-cli|CARGO_BIN_EXE_apr"|Command::new\("apr"\)|crate_(dir|src_text)\("apr-cli"\)|(join|new|from)\("([^"]*/)?apr-cli/?"\)|cargo_bin!?\("apr"\)|"--bin",[[:space:]]*"apr"|--bin[ =]apr([^A-Za-z0-9_-]|$)|cargo_bin_cmd!\("apr"\)|which(::which)?\("apr"\)'   # apr-cli's files, package or binary, named by a non-comment line
APR_CLI_WRAPPED_PAT='"--bin",[[:space:]]*"apr"'   # the same two arguments on two lines, as rustfmt wraps a long list; matched across lines
# A walk or root over crates/ reads every member's files, apr-cli's included, without naming it. The guard cannot tell a test
# walk from a production one, so every crate that matches this is in APR_CLI_READERS (fail closed, by pattern).
WALK_ROOT_PAT='join\("crates"\)|new\("crates"\)|from\("crates"\)|crates_dir|crates/\*|(join|new|from|read_dir)\("([^"]*/)?crates/?"\)|\.\./\.\./crates"'
g() { local rc=0; grep "$@" || rc=$?; [ "$rc" -le 1 ]; }   # rc 1 (no match) is empty; rc>=2 (unreadable dir, bad regex) is an error and must fail closed (PMAT-6069)
listed() {
  local raw lines
  [ -r "$SET" ] && [ ! -d "$SET" ] || return 2
  raw="$(sed -n 's/^READERS="${AFFECTED_READERS:-\(.*\)}"$/\1/p' "$SET")" || return 2
  [ -n "$raw" ] || return 0
  lines="$(tr ' ' '\n' <<<"$raw")" || return 2
  lines="$(g -v '^$' <<<"$lines")" || return 2
  [ -n "$lines" ] || return 0
  sort -u <<<"$lines" || return 2
}
evidence_listed() {
  local raw lines
  [ -r "$SET" ] && [ ! -d "$SET" ] || return 2
  raw="$(sed -n 's/^EVIDENCE_READERS="${AFFECTED_EVIDENCE_READERS:-\(.*\)}"$/\1/p' "$SET")" || return 2
  [ -n "$raw" ] || return 0
  lines="$(tr ' ' '\n' <<<"$raw")" || return 2
  lines="$(g -v '^$' <<<"$lines")" || return 2
  [ -n "$lines" ] || return 0
  sort -u <<<"$lines" || return 2
}
excluded() { # the root Cargo.toml exclude = [...] entries: separate workspaces, not members; a diff there is unplaceable, so affected_set.sh answers ALL
  local manifest="${AFFECTED_ROOT_MANIFEST:-Cargo.toml}" block clean
  if [ -L "$manifest" ] && [ ! -e "$manifest" ]; then echo "RED: dangling root manifest $manifest (fail closed)" >&2; return 2; fi
  [ -f "$manifest" ] || return 0   # no root manifest = no excludes
  if [ ! -r "$manifest" ]; then echo "RED: unreadable root manifest $manifest (fail closed)" >&2; return 2; fi
  block="$(sed -n '/^exclude *= *\[/,/^\]/p' "$manifest")" || return 2
  [ -n "$block" ] || return 0
  clean="$(g -v '^[[:space:]]*#' <<<"$block")" || return 2
  [ -n "$clean" ] || return 0
  clean="$(g -oE "[\"'][^\"']+[\"']" <<<"$clean")" || return 2
  [ -n "$clean" ] || return 0
  tr -d "\"'" <<<"$clean" || return 2
}
pkg_of() { # $1 = a directory holding a flagged file, $2 = crates dir; prints the cargo PACKAGE name of the nearest Cargo.toml (affected_set.sh READERS holds package names, not directory names)
  local d="$1" ex e pkg
  while [ "$d" != "$2" ] && [ "$d" != . ] && [ "$d" != / ]; do
    if [ -f "$d/Cargo.toml" ] || [ -L "$d/Cargo.toml" ]; then
      ex="$(excluded)" || return 2
      if [ -n "$ex" ]; then
        while IFS= read -r e; do
          [ -n "$e" ] || continue
          case "$d/" in "$e"/*) return 0 ;; esac
        done <<< "$ex"
      fi
      if [ ! -r "$d/Cargo.toml" ]; then
        echo "RED: unreadable Cargo.toml at $d/Cargo.toml (fail closed)" >&2
        return 2
      fi
      pkg="$(awk '/^[[:space:]]*\[package\]([[:space:]]|#|$)/{p=1;next} /^[[:space:]]*\[/{p=0} p && /^[[:space:]]*name[[:space:]]*=[[:space:]]*"[A-Za-z0-9_-]+"/{sub(/^[[:space:]]*name[[:space:]]*=[[:space:]]*"/,""); sub(/".*$/,""); print; exit}' "$d/Cargo.toml")" || {
        echo "RED: failed to parse $d/Cargo.toml (fail closed)" >&2
        return 2
      }
      if [ -z "$pkg" ]; then
        echo "RED: $d/Cargo.toml has no valid [package] name = \"...\" (fail closed)" >&2
        return 2
      fi
      printf '%s\n' "$pkg"
      return 0
    fi
    d="${d%/*}"
  done
  local top="${1#"$2"/}"; echo "${top%%/*}"   # no manifest on the way up: the top directory under the crates dir
}
hits() { # $1 = crates dir; prints package names
  local scan filtered dirs d pkg out="" allow="${AFFECTED_READERS_ALLOW:-$ALLOW}" # every stage runs outside pipelines so grep/awk/sort/pkg_of failures reach check()
  scan="$(g -rEn --include='*.rs' "$PAT" "$1")" || return 2
  [ -n "$scan" ] || return 0
  filtered="$(g -vE '^[^:]*/target/' <<<"$scan")" || return 2
  [ -n "$filtered" ] || return 0
  filtered="$(g -vE '^[^:]+:[0-9]+:[[:space:]]*//' <<<"$filtered")" || return 2
  [ -n "$filtered" ] || return 0
  dirs="$(awk -F: -v allow=" $allow " '{ k = $1 ":" $2; if (index(allow, " " k " ")) next; d = $1; sub("/[^/]*$", "", d); print d }' <<<"$filtered")" || return 2
  [ -n "$dirs" ] || return 0
  dirs="$(sort -u <<<"$dirs")" || return 2
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    pkg="$(pkg_of "$d" "$1")" || return 2
    [ -n "$pkg" ] && out="${out}${pkg}"$'\n'
  done <<< "$dirs"
  if [ -n "$out" ]; then
    sort -u <<<"${out%$'\n'}" || return 2
  fi
  return 0
}
evidence_hits() { # $1 = crates dir; prints package names reading evidence/ (crates/* plus root src/, tests/, examples/, benches/)
  # Every scan, filter, awk, sort, and pkg_of call runs OUTSIDE pipelines so any failure reaches check() (fail-closed).
  local r="${AFFECTED_ROOT_DIR:-.}" sub m scan filtered="" dirs="" d pkg out=""
  scan="$(g -rEn --include='*.rs' "$EVIDENCE_PAT" "$1")" || return 2
  if [ -n "$scan" ]; then
    filtered="$(g -vE '^[^:]*/target/' <<<"$scan")" || return 2
    if [ -n "$filtered" ]; then
      filtered="$(g -vE '^[^:]+:[0-9]+:[[:space:]]*//' <<<"$filtered")" || return 2
    fi
    if [ -n "$filtered" ]; then
      dirs="$(awk -F: '{ d = $1; sub("/[^/]*$", "", d); print d }' <<<"$filtered")" || return 2
    fi
    if [ -n "$dirs" ]; then
      dirs="$(sort -u <<<"$dirs")" || return 2
      while IFS= read -r d; do
        [ -n "$d" ] || continue
        pkg="$(pkg_of "$d" "$1")" || return 2
        [ -n "$pkg" ] && out="${out}${pkg}"$'\n'
      done <<< "$dirs"
    fi
  fi
  [ -d "$r" ] || return 2   # a missing root must fail closed, not skip the root-package scan
  for sub in src tests examples benches; do
    if [ -d "$r/$sub" ]; then
      m="$(g -rEn --include='*.rs' "$EVIDENCE_PAT" "$r/$sub")" || return 2
      if [ -n "$m" ]; then
        m="$(g -vE '^[^:]+:[0-9]+:[[:space:]]*//' <<<"$m")" || return 2
        [ -n "$m" ] && out="${out}aprender"$'\n'
      fi
    fi
  done
  if [ -n "$out" ]; then
    sort -u <<<"${out%$'\n'}" || return 2   # one deduplicated list, after every error return
  fi
  return 0
}
_build_listed_prefix() { # $1 = raw space-separated list, $2 = prefix (e.g. contracts/)
  local lines
  [ -n "$1" ] || return 0
  lines="$(tr ' ' '\n' <<<"$1")" || return 2
  lines="$(g -v '^$' <<<"$lines")" || return 2
  [ -n "$lines" ] || return 0
  sed "s#^#$2#" <<<"$lines" || return 2
}
build_listed() { # full repo-relative paths: contracts/<BUILD_CONTRACTS>, docs/<BUILD_DOCS>, evidence/<BUILD_EVIDENCE>
  local raw part out=""
  [ -r "$SET" ] && [ ! -d "$SET" ] || return 2
  raw="$(sed -n 's/^BUILD_CONTRACTS="\${AFFECTED_BUILD_CONTRACTS:-\(.*\)}"$/\1/p' "$SET")" || return 2
  part="$(_build_listed_prefix "$raw" 'contracts/')" || return 2
  [ -n "$part" ] && out="${out}${part}"$'\n'
  raw="$(sed -n 's/^BUILD_DOCS="\${AFFECTED_BUILD_DOCS:-\(.*\)}"$/\1/p' "$SET")" || return 2
  part="$(_build_listed_prefix "$raw" 'docs/')" || return 2
  [ -n "$part" ] && out="${out}${part}"$'\n'
  raw="$(sed -n 's/^BUILD_EVIDENCE="\${AFFECTED_BUILD_EVIDENCE:-\(.*\)}"$/\1/p' "$SET")" || return 2
  part="$(_build_listed_prefix "$raw" 'evidence/')" || return 2
  [ -n "$part" ] && out="${out}${part}"$'\n'
  [ -n "$out" ] && printf '%s' "$out"
  return 0
}
# Any contracts/**, docs/** or evidence/** file (nested too) that a build.rs names or an include*! macro embeds (the macro may span lines): compiled into a crate, so ALL.
# Over-approximates on purpose (a path anywhere in the 300 chars after the macro name); a file that does not exist is dropped. Paths relative to the repo root = ${AFFECTED_ROOT_DIR:-.}.
existing_only() { # keep the listed paths that exist under AFFECTED_ROOT_DIR
  local r="${AFFECTED_ROOT_DIR:-.}" f
  [ -d "$r" ] && [ -x "$r" ] || return 2
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    [ -f "$r/$f" ] && printf '%s\n' "$f"
  done
  return 0
}
build_inputs() { # $1 = crates dir
  local p='(contracts|docs|evidence)/[^"[:space:]]*[A-Za-z0-9_-]' f r="${AFFECTED_ROOT_DIR:-.}" sub
  local bpat="(contracts|docs|evidence)/|[A-Za-z0-9_-]+\.yaml\"|$EVIDENCE_PAT"
  local dirs=("$1") tmp rc=0 inc_lines="" inc="" inc_join_src="" inc_join="" bfiles="" b1="" b2="" body="" m1="" m2="" ev_m="" ev_m1="" ev_lit="" eline="" elit="" ev_rem="" ev_rem_m="" raw="" raw_sorted="" raw_exist="" dyn_raw=""
  for sub in src tests examples benches; do [ -d "$r/$sub" ] && dirs+=("$r/$sub"); done
  # Capture grep -rzohE output and every downstream stage OUTSIDE pipelines so any failure fails closed (rc 2).
  tmp="$(mktemp)" || return 2
  grep -rzohE --include='*.rs' 'include(_str|_bytes)?![^;]{0,300}' "${dirs[@]}" >"$tmp" || rc=$?
  if [ "$rc" -ge 2 ]; then rm -f -- "$tmp"; return 2; fi
  inc_lines="$(tr '\0' '\n' <"$tmp")" || { rm -f -- "$tmp"; return 2; }
  rm -f -- "$tmp"
  if [ -n "$inc_lines" ]; then
    inc="$(g -oE "$p" <<<"$inc_lines")" || return 2
    # strip // and /* */ comments only outside string literals, so a "//" inside a string cannot drop the rest of the line
    inc_join_src="$(awk '{ out=""; s=0; n=length($0); for (i=1;i<=n;i++) { c=substr($0,i,1); d=substr($0,i+1,1); if (s) { out=out c; if (c=="\\") { out=out d; i++ } else if (c=="\"") s=0; continue } if (c=="\"") { s=1; out=out c; continue } if (c=="/" && d=="/") break; if (c=="/" && d=="*") { j=index(substr($0,i+2),"*/"); if (j==0) break; i=i+2+j; out=out " "; continue } out=out c } print out }' <<<"$inc_lines")" || return 2
    inc_join_src="$(tr '\n' ' ' <<<"$inc_join_src")" || return 2
    if [ -n "$inc_join_src" ]; then
      inc_join_src="$(sed -E 's/"[[:space:]]*,[[:space:]]*"//g' <<<"$inc_join_src")" || return 2
      if [ -n "$inc_join_src" ]; then
        inc_join="$(g -oE "$p" <<<"$inc_join_src")" || return 2
      fi
    fi
  fi
  [ -n "$inc" ] && raw="${raw}${inc}"$'\n'
  [ -n "$inc_join" ] && raw="${raw}${inc_join}"$'\n'
  b1="$(g -rlE --include=build.rs "$bpat" "$1")" || return 2
  [ -n "$b1" ] && bfiles="${bfiles}${b1}"$'\n'
  if [ -f "$r/build.rs" ] || [ -L "$r/build.rs" ]; then
    b2="$(g -lE "$bpat" "$r/build.rs")" || return 2
    [ -n "$b2" ] && bfiles="${bfiles}${b2}"$'\n'
  fi
  if [ -n "$bfiles" ]; then
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      case "$f" in */target/*) continue ;; esac
      body="$(g -vE '^[[:space:]]*//' "$f")" || return 2
      if [ -n "$body" ]; then
        m1="$(g -oE "$p" <<<"$body")" || return 2
        m2="$(g -oE '[A-Za-z0-9_-]+\.yaml"' <<<"$body")" || return 2
        if [ -n "$m2" ]; then
          m2="$(tr -d '"' <<<"$m2")" || return 2
          m2="$(sed 's#^#contracts/#' <<<"$m2")" || return 2
        fi
        [ -n "$m1" ] && raw="${raw}${m1}"$'\n'
        [ -n "$m2" ] && raw="${raw}${m2}"$'\n'
        ev_m="$(g -E "$EVIDENCE_PAT" <<<"$body")" || return 2
        if [ -n "$ev_m" ]; then
          while IFS= read -r eline; do
            [ -n "$eline" ] || continue
            ev_m1="$(g -oE 'evidence/[A-Za-z0-9_./-]*[A-Za-z0-9_-]' <<<"$eline")" || return 2
            ev_rem="$eline"
            if [ -n "$ev_m1" ]; then
              ev_lit="$(existing_only <<<"$ev_m1")" || return 2
              while IFS= read -r elit; do
                [ -n "$elit" ] || continue
                ev_rem="${ev_rem//"$elit"/}"
              done <<< "$ev_lit"
            fi
            ev_rem_m="$(g -E "$EVIDENCE_PAT" <<<"$ev_rem")" || return 2
            [ -z "$ev_rem_m" ] || dyn_raw="${dyn_raw}build.rs:${f}"$'\n'
          done <<< "$ev_m"
        fi
      fi
    done <<< "$bfiles"
  fi
  if [ -n "$raw" ]; then
    raw_sorted="$(sort -u <<<"${raw%$'\n'}")" || return 2
    if [ -n "$raw_sorted" ]; then
      raw_exist="$(existing_only <<<"$raw_sorted")" || return 2
    fi
    if [ -n "$raw_exist" ]; then
      g -vE '(^|/)binding\.yaml$|/model-families/' <<<"$raw_exist" || return 2
    fi
  fi
  if [ -n "$dyn_raw" ]; then
    sort -u <<<"${dyn_raw%$'\n'}" || return 2
  fi
  return 0
}
apr_listed() { # APR_CLI_READERS from $SET (fail closed on an unreadable file)
  local raw lines
  [ -r "$SET" ] && [ ! -d "$SET" ] || return 2
  raw="$(sed -n 's/^APR_CLI_READERS="${AFFECTED_APR_CLI_READERS:-\(.*\)}"$/\1/p' "$SET")" || return 2
  [ -n "$raw" ] || return 0
  lines="$(tr ' ' '\n' <<<"$raw")" || return 2
  lines="$(g -v '^$' <<<"$lines")" || return 2
  [ -n "$lines" ] || return 0
  sort -u <<<"$lines" || return 2
}
pat_hits() { # $1 = ERE, $2 = crates dir; $3 = optional ERE matched across lines; prints package names with a non-comment line matching $1 (apr-cli itself excluded)
  local scan wrapped listed_files f body hit filtered dirs d pkg out=""
  scan="$(g -rEn --include='*.rs' "$1" "$2")" || return 2
  if [ -n "${3:-}" ]; then   # -z reads a whole file as one line; a file that matches without its comment-only lines enters the scan as path:0:
    listed_files="$(g -rzlE --include='*.rs' "$3" "$2")" || return 2
    wrapped=""
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      body="$(g -avE '^[[:space:]]*//' "$f")" || return 2
      hit="$(g -zlE "$3" <<<"$body")" || return 2
      [ -z "$hit" ] || wrapped="$wrapped$f"$'\n'
    done <<<"$listed_files"
    wrapped="${wrapped%$'\n'}"
    if [ -n "$wrapped" ]; then wrapped="$(sed 's/$/:0:/' <<<"$wrapped")" || return 2; scan="${scan:-$wrapped}"$'\n'"$wrapped"; fi
  fi
  [ -n "$scan" ] || return 0
  filtered="$(g -vE '^[^:]*/target/' <<<"$scan")" || return 2
  [ -n "$filtered" ] || return 0
  filtered="$(g -vE '^[^:]+:[0-9]+:[[:space:]]*//' <<<"$filtered")" || return 2   # doc and line comments name apr-cli in prose; they read nothing
  [ -n "$filtered" ] || return 0
  dirs="$(awk -F: '{ d = $1; sub("/[^/]*$", "", d); print d }' <<<"$filtered")" || return 2
  dirs="$(sort -u <<<"$dirs")" || return 2
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    pkg="$(pkg_of "$d" "$2")" || return 2
    [ -n "$pkg" ] || continue   # empty = inside an excluded (separate) workspace, which is not a member; hits() skips it the same way
    if [ "$pkg" != apr-cli ]; then out="$out$pkg"$'\n'; fi
  done <<<"$dirs"
  [ -n "$out" ] || return 0
  sort -u <<<"$out" || return 2
}
apr_hits() { # $1 = crates dir; prints package names with a non-comment reference to apr-cli's files, binary or name (apr-cli itself excluded)
  pat_hits "$APR_CLI_PAT" "$1" "$APR_CLI_WRAPPED_PAT"
}
walk_hits() { # $1 = crates dir; prints packages whose non-comment code walks or roots at crates/ (read_dir, join("crates"), watch); such a walk reads apr-cli's files without naming them
  pat_hits "$WALK_ROOT_PAT" "$1"
}
check() {
  local bad="" l c h bl bi el eh ap ah wk; [ -d "$1" ] || { echo "RED: crates dir '$1' is missing or not a directory (fail closed)"; return 2; }
  l="$(listed)" || { echo "RED: cannot read READERS from $SET (fail closed)"; return 2; }
  h="$(hits "$1")" || { echo "RED: reader scan of '$1' failed (grep rc>=2 or invalid/unreadable Cargo.toml; fail closed)"; return 2; }
  for c in $h; do grep -qx "$c" <<<"$l" || bad="$bad $c"; done
  el="$(evidence_listed)" || { echo "RED: cannot read EVIDENCE_READERS from $SET (fail closed)"; return 2; }
  [ -n "$el" ] || { echo "RED: EVIDENCE_READERS is empty in $SET (fail closed)"; return 2; }
  eh="$(evidence_hits "$1")" || { echo "RED: evidence reader scan of '$1' failed (grep rc>=2 or invalid/unreadable Cargo.toml; fail closed)"; return 2; }
  for c in $eh; do grep -qx "$c" <<<"$el" || bad="$bad $c(EVIDENCE_READERS)"; done
  ap="$(apr_listed)" || { echo "RED: cannot read APR_CLI_READERS from $SET (fail closed)"; return 2; }
  [ -n "$ap" ] || { echo "RED: APR_CLI_READERS is empty in $SET (fail closed)"; return 2; }
  ah="$(apr_hits "$1")" || { echo "RED: apr-cli reader scan of '$1' failed (grep rc>=2 or unreadable Cargo.toml; fail closed)"; return 2; }
  for c in $ah; do grep -qx "$c" <<<"$ap" || bad="$bad $c(APR_CLI_READERS)"; done
  wk="$(walk_hits "$1")" || { echo "RED: crates-walk scan of '$1' failed (grep rc>=2 or unreadable Cargo.toml; fail closed)"; return 2; }
  for c in $wk; do grep -qx "$c" <<<"$ap" || bad="$bad $c(APR_CLI_READERS walk over crates/)"; done
  bl="$(build_listed)" || { echo "RED: cannot read BUILD_CONTRACTS/BUILD_DOCS/BUILD_EVIDENCE from $SET (fail closed)"; return 2; }
  bi="$(build_inputs "$1")" || { echo "RED: build-input scan of '$1' failed, grep rc>=2 (fail closed)"; return 2; }
  for c in $bi; do grep -qx "$c" <<<"$bl" || bad="$bad $c(BUILD_CONTRACTS/BUILD_DOCS/BUILD_EVIDENCE)"; done
  if [ -n "$bad" ]; then echo "RED: crates can reach other crates' files but are not in READERS (scripts/affected_set.sh):$bad"; return 1; fi
  echo "ok: every crate with a path-escape form is in READERS"
}
if [ "${1:-}" = "--list" ]; then hits crates; exit; fi
if [ "${1:-}" = "--self-test" ]; then
  t=$(mktemp -d); trap 'rm -rf -- "${t:?}"' EXIT
  SET="$(pwd)/$SET"; cd "$t"
  fail=0
  fresh() { rm -rf -- "${t:?}/crates"; mkdir -p "$t/crates/$1/src"; }   # one unlisted crate holding $2
  assert_red() { # label expected_needle [set_override] [allow_override]
    local label="$1" needle="$2" set_ov="${3:-}" allow_ov="${4:-}" out="" rc=0
    if [ -n "$set_ov" ] && [ -n "$allow_ov" ]; then
      out="$(SET="$set_ov" AFFECTED_READERS_ALLOW="$allow_ov" check crates 2>&1)" || rc=$?
    elif [ -n "$set_ov" ]; then
      out="$(SET="$set_ov" check crates 2>&1)" || rc=$?
    elif [ -n "$allow_ov" ]; then
      out="$(AFFECTED_READERS_ALLOW="$allow_ov" check crates 2>&1)" || rc=$?
    else
      out="$(check crates 2>&1)" || rc=$?
    fi
    if [ "$rc" -ne 1 ]; then
      echo "FAIL self-test ($label): expected rc=1, got rc=$rc; out=$out"
      fail=1
      return 0
    fi
    if ! grep -q 'RED:' <<<"$out" || ! grep -Fq -- "$needle" <<<"$out"; then
      echo "FAIL self-test ($label): missing RED: or '$needle' in output: $out"
      fail=1
    fi
  }
  expect_red() { # name crate body
    fresh "$2"; printf '%s\n' "fn f() { $3 }" >"$t/crates/$2/src/x.rs"
    assert_red "$1" "$2"
  }
  expect_red 'join("crates/x")' zz-a 'let _ = root.join("crates/x");'
  expect_red 'MANIFEST_DIR.parent().parent()' zz-b 'let _ = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent();'
  expect_red 'root.join("crates/aprender-core")' zz-c 'let _ = root.join("crates/aprender-core");'
  expect_red 'format! with ../../crates' zz-d 'let _ = format!("{}/../../crates/x", env!("CARGO_MANIFEST_DIR"));'
  expect_red 'ancestors().nth(2)' zz-e 'let _ = here.ancestors().nth(2);'
  expect_red 'apr-cli path string (APR_CLI_READERS)' zz-apr 'let _ = root.join("apr-cli");'
  expect_red 'apr-cli cargo -p (APR_CLI_READERS)' zz-apr2 'let _ = Command::new("cargo").args(["run", "-p", "apr-cli"]);'
  expect_red 'apr binary spawn (APR_CLI_READERS)' zz-apr3 'let _ = std::process::Command::new("apr");'
  fresh zz-apr6; printf '%s\n' 'fn f() { let _ = Command::cargo_bin("apr"); }' >"$t/crates/zz-apr6/src/x.rs"
  assert_red 'cargo_bin("apr") binary (APR_CLI_READERS)' 'zz-apr6(APR_CLI_READERS)'
  fresh zz-apr7; printf '%s\n' 'fn f() { let _ = root.join("../apr-cli"); }' >"$t/crates/zz-apr7/src/x.rs"
  assert_red 'root.join("../apr-cli") (APR_CLI_READERS)' 'zz-apr7(APR_CLI_READERS)'
  fresh zz-apr8; printf '%s\n' 'fn f() { let _ = Command::new("cargo").args(["run", "--bin", "apr"]); }' >"$t/crates/zz-apr8/src/x.rs"
  assert_red 'cargo run "--bin", "apr" (APR_CLI_READERS)' 'zz-apr8(APR_CLI_READERS)'
  fresh zz-apr9; printf '%s\n' 'fn f() { let _ = sh("cargo run --bin apr -- --version"); }' >"$t/crates/zz-apr9/src/x.rs"
  assert_red 'cargo run --bin apr in one string (APR_CLI_READERS)' 'zz-apr9(APR_CLI_READERS)'
  fresh zz-apr10; printf '%s\n' 'fn f() { let _ = cargo_bin_cmd!("apr"); }' >"$t/crates/zz-apr10/src/x.rs"
  assert_red 'cargo_bin_cmd!("apr") binary (APR_CLI_READERS)' 'zz-apr10(APR_CLI_READERS)'
  fresh zz-apr11; printf '%s\n' 'fn f() { let _ = which::which("apr"); }' >"$t/crates/zz-apr11/src/x.rs"
  assert_red 'which("apr") on the PATH (APR_CLI_READERS)' 'zz-apr11(APR_CLI_READERS)'
  fresh zz-apr12; printf '%s\n' 'fn f() { let _ = Command::new("cargo").args(["run",' '    "--bin",' '    "apr",' ']); }' >"$t/crates/zz-apr12/src/x.rs"
  assert_red '"--bin" and "apr" on two lines (APR_CLI_READERS)' 'zz-apr12(APR_CLI_READERS)'
  fresh zz-apr13; printf '%s\n' 'fn f() { let _ = Command::new("cargo").args(["run",' '    "--bin",' '    "apr-corpus-ingest",' ']); }' >"$t/crates/zz-apr13/src/x.rs"
  rc=0; out="$(check crates 2>&1)" || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test (a two-line list naming another program is not a reader): rc=$rc out=$out"; fail=1; }
  fresh zz-apr14; printf '%s\n' '// run with cargo: ["--bin", "apr"]' 'fn f() {}' >"$t/crates/zz-apr14/src/x.rs"
  rc=0; out="$(check crates 2>&1)" || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test (\"--bin\", \"apr\" in a comment only is not a reader): rc=$rc out=$out"; fail=1; }
  fresh zz-apr4; printf '%s\n' '//! apr-cli is named in prose: crates/apr-cli/src/main.rs' 'fn f() {}' >"$t/crates/zz-apr4/src/x.rs"
  rc=0; out="$(check crates 2>&1)" || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test (apr-cli comment only is not a reader): rc=$rc out=$out"; fail=1; }
  fresh zz-apr5; printf '%s\n' 'fn f() { let _ = root.join("apr-cli"); }' >"$t/crates/zz-apr5/src/x.rs"
  sed 's/^APR_CLI_READERS="${AFFECTED_APR_CLI_READERS:-\(.*\)}"$/APR_CLI_READERS="${AFFECTED_APR_CLI_READERS:-\1 zz-apr5}"/' "$SET" > "$t/set-listed"
  rc=0; out="$(SET="$t/set-listed" check crates 2>&1)" || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test (listed apr-cli reader passes): rc=$rc out=$out"; fail=1; }
  fresh zz-walk; printf '%s\n' 'fn f() { let _ = std::fs::read_dir(root.join("crates")); }' >"$t/crates/zz-walk/src/x.rs"
  assert_red 'walk over crates/ by an unlisted crate (APR_CLI_READERS walk)' 'zz-walk(APR_CLI_READERS walk over crates/)'
  fresh zz-walk5; printf '%s\n' 'fn f() { let _ = std::fs::read_dir(root.join("../../crates")); }' >"$t/crates/zz-walk5/src/x.rs"
  assert_red 'read_dir(root.join("../../crates")) walk (APR_CLI_READERS walk)' 'zz-walk5(APR_CLI_READERS walk over crates/)'
  fresh zz-walk6; printf '%s\n' 'fn f() { let _ = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates")); }' >"$t/crates/zz-walk6/src/x.rs"
  assert_red 'concat!(.., "/../../crates") walk (APR_CLI_READERS walk)' 'zz-walk6(APR_CLI_READERS walk over crates/)'
  fresh zz-walk7; printf '%s\n' 'fn f() { let _ = std::fs::read_dir("../crates"); }' >"$t/crates/zz-walk7/src/x.rs"
  assert_red 'read_dir("../crates") walk with no join (APR_CLI_READERS walk)' 'zz-walk7(APR_CLI_READERS walk over crates/)'
  fresh zz-walk2; printf '%s\n' 'fn f() { let _ = PathBuf::from("crates"); }' >"$t/crates/zz-walk2/src/x.rs"
  assert_red 'PathBuf::from("crates") root by an unlisted crate' 'zz-walk2(APR_CLI_READERS walk over crates/)'
  fresh zz-walk3; printf '%s\n' 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-walk3/src/x.rs"
  sed -e 's/^READERS="${AFFECTED_READERS:-\(.*\)}"$/READERS="${AFFECTED_READERS:-\1 zz-walk3}"/' -e 's/^APR_CLI_READERS="${AFFECTED_APR_CLI_READERS:-\(.*\)}"$/APR_CLI_READERS="${AFFECTED_APR_CLI_READERS:-\1 zz-walk3}"/' "$SET" > "$t/set-walk"
  rc=0; out="$(SET="$t/set-walk" check crates 2>&1)" || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test (listed crates/ walker passes): rc=$rc out=$out"; fail=1; }
  fresh zz-walk4; printf '%s\n' '//! walks join("crates") in prose only' 'fn f() {}' >"$t/crates/zz-walk4/src/x.rs"
  sed -e 's/^READERS="${AFFECTED_READERS:-\(.*\)}"$/READERS="${AFFECTED_READERS:-\1 zz-walk4}"/' "$SET" > "$t/set-walk4"
  rc=0; out="$(SET="$t/set-walk4" check crates 2>&1)" || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test (a walk named only in a comment is not a walker): rc=$rc out=$out"; fail=1; }
  expect_red 'read_dir("../")' zz-f 'let _ = std::fs::read_dir("../");'
  expect_red 'current_dir().join("..")' zz-g 'let _ = std::env::current_dir().unwrap().join("..");'
  expect_red 'relative read_to_string' zz-h 'let _ = std::fs::read_to_string("../../crates/x/src/lib.rs");'
  expect_red 'MANIFEST_DIR.parent().join(apr-cli)' zz-i 'let _ = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("apr-cli");'
  expect_red 'workspace_path_or_skip!' zz-j 'let _ = workspace_path_or_skip!("crates/x/..");'
  expect_red 'read_dir(workspace_root)' zz-k 'let _ = std::fs::read_dir(workspace_root);'
  expect_red 'CARGO_WORKSPACE_DIR' zz-l 'let _ = env!("CARGO_WORKSPACE_DIR");'
  expect_red 'format! with MANIFEST_DIR' zz-m 'let _ = format!("{}/x", env!("CARGO_MANIFEST_DIR"));'
  expect_red 'a *contracts*/*target* crate name' zz-contracts-target-new 'let _ = root.join("crates/x");'
  expect_red 'a line that mentions target/contracts' zz-n 'let _ = root.join("crates/x"); /* target contracts docs/ */'
  # the bench-tokenizer exemption is the one line, not the crate; verify AFFECTED_READERS_ALLOW overrides ALLOW at call time
  fresh aprender-bench-tokenizer; printf 'fn f() { let _ = root.join("crates/aprender-core"); }\n' >"$t/crates/aprender-bench-tokenizer/src/lib.rs"
  assert_red 'default allow must not exempt line 1' 'aprender-bench-tokenizer'
  (AFFECTED_READERS_ALLOW='crates/aprender-bench-tokenizer/src/lib.rs:1' check crates >/dev/null 2>&1) || { echo "FAIL self-test: AFFECTED_READERS_ALLOW override did not exempt listed line 1"; fail=1; }
  fresh aprender-bench-tokenizer; printf 'fn f() {}\nfn g() { let _ = root.join("crates/aprender-core"); }\n' >"$t/crates/aprender-bench-tokenizer/src/lib.rs"
  assert_red 'allow entry must not exempt a different line' 'aprender-bench-tokenizer' '' 'crates/aprender-bench-tokenizer/src/lib.rs:1'
  # a listed reader, a comment-only mention and a target/ file are green
  fresh aprender-serve; echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/aprender-serve/src/y.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed reader was flagged"; fail=1; }
  fresh zz-o; echo '// root.join("crates")' >"$t/crates/zz-o/src/y.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: a comment-only line was flagged"; fail=1; }
  # the package name, not the directory, is what READERS holds: crates/zz-dir/inner has package zz-pkg
  fresh zz-dir; mkdir -p "$t/crates/zz-dir/inner/src"; printf '[package]\nname = "zz-pkg"\n' >"$t/crates/zz-dir/inner/Cargo.toml"
  echo 'fn f() { let _ = root.join("crates/x"); }' >"$t/crates/zz-dir/inner/src/x.rs"
  assert_red 'package name vs directory name' 'zz-pkg'
  # ...but a root-manifest exclude entry (a separate workspace) is not a member and is skipped
  printf 'exclude = [\n    # a comment "with quotes"\n    "crates/zz-dir",\n]\n' >"$t/Cargo.toml"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: an excluded workspace was flagged"; fail=1; }
  rm -f -- "${t:?}/Cargo.toml"
  # a nested contracts/ or docs/ file that a macro embeds (split over lines too) must be listed
  mkdir -p "$t/contracts/sub" "$t/docs/d"; : >"$t/contracts/sub/n.yaml"; : >"$t/docs/d/m.md"
  fresh zz-p; printf 'const A: &str = include_str!(\n    "contracts/sub/n.yaml");\n' >"$t/crates/zz-p/src/x.rs"
  assert_red 'nested contracts/ include_str! (multi-line)' 'contracts/sub/n.yaml'
  sed 's#^BUILD_CONTRACTS="${AFFECTED_BUILD_CONTRACTS:-#&sub/n.yaml #; s#^BUILD_DOCS="${AFFECTED_BUILD_DOCS:-#&d/m.md #' "$SET" >"$t/set-listed.sh"
  (SET="$t/set-listed.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed nested build input was flagged"; fail=1; }
  fresh zz-q; printf 'const A: &str = include_str!("docs/d/m.md");\n' >"$t/crates/zz-q/src/x.rs"
  assert_red 'include_str!ed docs/ file' 'docs/d/m.md'
  fresh zz-r
  printf 'const A: &str = include_str!("docs/d/m.md");\n' >"$t/crates/zz-r/src/x.rs"
  (SET="$t/set-listed.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed docs build input was flagged"; fail=1; }
  # a second multi-line include_str! whose path straddles the first one's 300-char window must still be read whole
  # (dropping -z misses the multi-line path; dropping the ; boundary truncates it at byte 300)
  mkdir -p "$t/docs/d"; : >"$t/docs/d/second.lock"
  fresh zz-s; { printf 'const A: &str = include_str!(\n  "docs/d/m.md"\n);\n//%*s\n' 240 ''; printf 'const B: &str = include_str!(\n  "docs/d/second.lock"\n);\n'; } >"$t/crates/zz-s/src/x.rs"
  assert_red 'multi-line include_str! path straddling previous 300-char window' 'docs/d/second.lock' "$t/set-listed.sh"
  # evidence/: both compile-time embeds (BUILD_EVIDENCE) and run/test-time readers (EVIDENCE_READERS) must be listed
  mkdir -p "$t/evidence/e"; : >"$t/evidence/e/r.json"
  fresh aprender-serve; printf 'const E: &str = include_str!("../../../evidence/e/r.json");\n' >"$t/crates/aprender-serve/src/x.rs"
  assert_red 'include_str!ed evidence/ file' 'evidence/e/r.json'
  sed 's#^BUILD_EVIDENCE="${AFFECTED_BUILD_EVIDENCE:-#&e/r.json #' "$SET" >"$t/set-ev.sh"
  (SET="$t/set-ev.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed evidence build input was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = root.join("evidence/crux/x.json"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'unlisted EVIDENCE_READERS crate' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-serve; printf 'fn f() { let _ = root.join("evidence/crux/x.json"); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed EVIDENCE_READERS crate was flagged"; fail=1; }
  fresh zz-ev-root; echo 'fn f() {}' >"$t/crates/zz-ev-root/src/x.rs"
  mkdir -p "$t/tests"; printf 'fn f() { let _ = std::fs::read_to_string("evidence/crux/x.json"); }\n' >"$t/tests/ev.rs"
  assert_red 'root tests/ evidence/ reader' 'aprender(EVIDENCE_READERS)'
  rm -rf -- "${t:?}/tests"
  mkdir -p "$t/tests"; printf 'fn f() { let _ = Cfg { dir: "evidence" }; }\n' >"$t/tests/ev2.rs"
  assert_red 'root tests/ struct-field "evidence" reader' 'aprender(EVIDENCE_READERS)'
  rm -rf -- "${t:?}/tests"
  # multi-line join("evidence"), format!("{}/evidence"), and root build.rs
  fresh aprender-viz; printf 'fn f() { let _ = root.join(\n    "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'multi-line join("evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = format!("{}/evidence", root); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'format!("../evidence")' 'aprender-viz(EVIDENCE_READERS)'
  # bare "evidence" literal inside format!(...) (incl. nested parens), array literals, and helper function calls
  fresh aprender-viz; printf 'fn f() { let _ = format!("{}/{}", root, "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'format!("{}/{}", root, "evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-serve; printf 'fn f() { let _ = format!("{}/{}", root, "evidence"); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed reader with format!(..., \"evidence\") was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = format!("{}/{}", root.display(), "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'format! with nested parens and "evidence"' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = PathBuf::from_iter(["evidence", "x"]); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'from_iter(["evidence", "x"])' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-serve; printf 'fn f() { let _ = PathBuf::from_iter(["evidence", "x"]); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed reader with from_iter([\"evidence\", \"x\"]) was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = &["foo", "evidence", "bar"]; }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'array literal &["foo", "evidence", "bar"]' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = PathBuf::from_iter([parts[0], "evidence", "x"]); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'array literal with indexed element and "evidence"' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = vec!["evidence", "x"]; }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'vec!["evidence", "x"]' 'aprender-viz(EVIDENCE_READERS)'
  # helper functions taking bare "evidence" as first or non-first argument (negative + positive)
  fresh aprender-viz; printf 'fn f() { let _ = repo_dir("evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'helper repo_dir("evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = load_dir("evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'helper load_dir("evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = fixture_dir(root, "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'helper fixture_dir(root, "evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = fixture_dir(root, "evidence", "crux"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'helper fixture_dir(root, "evidence", "crux")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-serve; printf 'fn f() { let _ = repo_dir("evidence"); let _ = fixture_dir(root, "evidence"); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed reader with helper(\"evidence\") was flagged"; fail=1; }
  # benign prose/comment containing evidence must not false-positive
  fresh aprender-viz; printf '// format!("{}/{}", root, "evidence")\nfn f() { let _ = format!("error reading evidence: {e}"); let _ = "prose about evidence"; }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: benign evidence prose/comment was flagged"; fail=1; }
  fresh aprender-serve; echo 'fn f() {}' >"$t/crates/aprender-serve/src/x.rs"
  printf 'fn main() { let _ = std::fs::read_to_string("evidence/e/r.json"); }\n' >"$t/build.rs"
  assert_red 'root build.rs evidence/ input' 'evidence/e/r.json'
  rm -f -- "${t:?}/build.rs"
  # PathBuf::push("evidence"), chained .join("evidence"), nested-paren push, array .join("/")
  fresh aprender-viz; printf 'fn f(p: &mut std::path::PathBuf) { p.push("evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'PathBuf::push("evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-serve; printf 'fn f(p: &mut std::path::PathBuf) { p.push("evidence"); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed reader with PathBuf::push(\"evidence\") was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { PathBuf::push(&mut get_root(), "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'PathBuf::push(&mut get_root(), "evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = root.join(sub()).join("evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'chained .join("evidence")' 'aprender-viz(EVIDENCE_READERS)'
  fresh aprender-viz; printf 'fn f() { let _ = ["foo", "evidence"].join("/"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  assert_red 'array ["foo", "evidence"].join("/")' 'aprender-viz(EVIDENCE_READERS)'
  # extensionless embeds (e.g. evidence/parity/EXPECTED_RECEIPTS), concat! embeds, and build.rs reads (literal & dynamic)
  mkdir -p "$t/evidence/parity"; : >"$t/evidence/parity/EXPECTED_RECEIPTS"
  sed 's#^BUILD_EVIDENCE="${AFFECTED_BUILD_EVIDENCE:-#&parity/EXPECTED_RECEIPTS #' "$SET" >"$t/set-extless.sh"
  fresh aprender-serve; printf 'const R: &str = include_str!("../../../evidence/parity/EXPECTED_RECEIPTS");\n' >"$t/crates/aprender-serve/src/x.rs"
  assert_red 'extensionless include_str!(evidence/parity/EXPECTED_RECEIPTS)' 'evidence/parity/EXPECTED_RECEIPTS'
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed extensionless evidence embed was flagged"; fail=1; }
  fresh aprender-serve; printf 'const R: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../evidence", "/parity/EXPECTED_RECEIPTS"));\n' >"$t/crates/aprender-serve/src/x.rs"
  assert_red 'concat! extensionless evidence embed' 'evidence/parity/EXPECTED_RECEIPTS'
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed concat! extensionless evidence embed was flagged"; fail=1; }
  fresh aprender-serve; printf 'const R: &str = include_str!(concat!(\n  env!("CARGO_MANIFEST_DIR"),\n  "/../../evidence",\n  // comment between concat segments\n  "/parity/EXPECTED_RECEIPTS"\n));\n' >"$t/crates/aprender-serve/src/x.rs"
  assert_red 'multi-line concat! with // comment between segments' 'evidence/parity/EXPECTED_RECEIPTS'
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed multi-line concat! with // comment was flagged"; fail=1; }
  fresh aprender-serve; echo 'fn f() {}' >"$t/crates/aprender-serve/src/x.rs"
  printf 'fn main() { let _ = std::fs::read_to_string("../../evidence/parity/EXPECTED_RECEIPTS"); }\n' >"$t/crates/aprender-serve/build.rs"
  assert_red 'crate build.rs extensionless evidence read' 'evidence/parity/EXPECTED_RECEIPTS'
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed crate build.rs extensionless evidence read was flagged"; fail=1; }
  printf 'fn main() { let mut p = std::path::PathBuf::from("."); p.push("evidence"); p.push("parity/EXPECTED_RECEIPTS"); }\n' >"$t/crates/aprender-serve/build.rs"
  assert_red 'crate build.rs push("evidence")' 'build.rs:crates/aprender-serve/build.rs'
  printf 'fn main() { let _ = std::fs::read_to_string("../../evidence/parity/EXPECTED_RECEIPTS"); let mut p = std::path::PathBuf::from("."); p.push("evidence"); }\n' >"$t/crates/aprender-serve/build.rs"
  assert_red 'listed literal must not mask dynamic push("evidence") in build.rs' 'build.rs:crates/aprender-serve/build.rs' "$t/set-extless.sh"
  printf 'fn main() { let _ = std::path::Path::new(".").join("evidence").join("e/r.json"); }\n' >"$t/crates/aprender-serve/build.rs"
  assert_red 'crate build.rs join("evidence")' 'build.rs:crates/aprender-serve/build.rs'
  rm -f -- "$t/crates/aprender-serve/build.rs"
  printf 'fn main() { let mut p = std::path::PathBuf::from("."); p.push("evidence"); }\n' >"$t/build.rs"
  assert_red 'root build.rs push("evidence")' 'build.rs:./build.rs'
  rm -f -- "${t:?}/build.rs"
  # root examples/ and benches/ scans (both runtime evidence_hits and compile-time build_inputs)
  fresh zz-ev-ex; echo 'fn f() {}' >"$t/crates/zz-ev-ex/src/x.rs"
  mkdir -p "$t/examples"; printf 'fn main() { let _ = std::fs::read_to_string("evidence/crux/x.json"); }\n' >"$t/examples/ev.rs"
  assert_red 'root examples/ evidence reader' 'aprender(EVIDENCE_READERS)'
  printf 'const R: &str = include_str!("../evidence/parity/EXPECTED_RECEIPTS");\n' >"$t/examples/ev.rs"
  assert_red 'root examples/ extensionless evidence embed' 'evidence/parity/EXPECTED_RECEIPTS'
  rm -rf -- "${t:?}/examples"
  mkdir -p "$t/benches"; printf 'fn main() { let mut p = std::path::PathBuf::from("."); p.push("evidence"); }\n' >"$t/benches/ev.rs"
  assert_red 'root benches/ evidence reader' 'aprender(EVIDENCE_READERS)'
  printf 'const R: &str = include_str!("../evidence/parity/EXPECTED_RECEIPTS");\n' >"$t/benches/ev.rs"
  assert_red 'root benches/ extensionless evidence embed' 'evidence/parity/EXPECTED_RECEIPTS'
  rm -rf -- "${t:?}/benches"
  # PMAT-6069: grep rc>=2 / missing or non-dir crates fail CLOSED (rc 2), never "no readers"
  rm -rf -- "${t:?}/crates"; rc=0; err_out=$(check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: a missing crates dir did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  : >"$t/crates_file"; rc=0; err_out=$(check "$t/crates_file" 2>&1) || rc=$?; rm -f -- "$t/crates_file"
  [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: regular file as crates dir did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  ln -s "$t/no-such-crates-target" "$t/crates_broken"; rc=0; err_out=$(check "$t/crates_broken" 2>&1) || rc=$?; rm -f -- "$t/crates_broken"
  [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: broken symlink as crates dir did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  fresh zz-root-broken; printf '[package]\nname = "zz-root-broken"\n' >"$t/crates/zz-root-broken/Cargo.toml"; echo 'fn f() { let _ = std::fs::read_dir("../"); }' >"$t/crates/zz-root-broken/src/x.rs"; ln -s /nonexistent/root-manifest "$t/root-broken.toml"; rc=0; err_out=$(AFFECTED_ROOT_MANIFEST="$t/root-broken.toml" check crates 2>&1) || rc=$?; rm -f -- "$t/root-broken.toml"
  [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: dangling root Cargo.toml did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  fresh zz-t; echo 'fn f() {}' >"$t/crates/zz-t/src/x.rs"; rc=0; (check crates >/dev/null 2>&1) || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test: a clean crates dir was not green (rc=$rc)"; fail=1; }
  rc=0; err_out=$(PAT='(' check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: a grep error (bad regex, rc 2) did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  # Root-proof fail-closed tests (run unconditionally, even as uid 0 where chmod 000 is bypassed by kernel DAC)
  mkdir -p "$t/fakebin"
  real_grep="$(command -v grep)"
  real_awk="$(command -v awk)"
  real_sed="$(command -v sed)"
  real_tr="$(command -v tr)"
  real_sort="$(command -v sort)"
  cat >"$t/fakebin/grep" <<EOF
#!/usr/bin/env bash
for arg in "\$@"; do
  if [ "\$arg" = "\${FAKE_GREP_FAIL_MATCH:-}" ]; then
    echo "grep: \$arg: Permission denied" >&2
    exit 2
  fi
done
exec "$real_grep" "\$@"
EOF
  cat >"$t/fakebin/awk" <<EOF
#!/usr/bin/env bash
if [ -n "\${FAKE_AWK_FAIL:-}" ]; then
  echo "awk: simulated failure" >&2
  exit 2
fi
for arg in "\$@"; do
  case "\$arg" in
    */Cargo.toml)
      echo "awk: cannot open \$arg (Permission denied)" >&2
      exit 2
      ;;
  esac
done
exec "$real_awk" "\$@"
EOF
  cat >"$t/fakebin/sed" <<EOF
#!/usr/bin/env bash
for arg in "\$@"; do
  if [ "\$arg" = "\${FAKE_SED_FAIL_MATCH:-}" ]; then
    echo "sed: simulated failure on \$arg" >&2
    exit 2
  fi
done
exec "$real_sed" "\$@"
EOF
  cat >"$t/fakebin/tr" <<EOF
#!/usr/bin/env bash
for arg in "\$@"; do
  if [ "\$arg" = "\${FAKE_TR_FAIL_MATCH:-}" ]; then
    echo "tr: simulated failure on \$arg" >&2
    exit 2
  fi
done
exec "$real_tr" "\$@"
EOF
  cat >"$t/fakebin/sort" <<EOF
#!/usr/bin/env bash
if [ -n "\${FAKE_SORT_FAIL:-}" ]; then
  echo "sort: simulated failure" >&2
  exit 2
fi
exec "$real_sort" "\$@"
EOF
  chmod +x "$t/fakebin/grep" "$t/fakebin/awk" "$t/fakebin/sed" "$t/fakebin/tr" "$t/fakebin/sort"
  # Root-proof unreadable $SET tests (broken symlink and missing file fail [ -r "$SET" ] even as uid 0)
  fresh zz-set-unreadable; echo 'fn f() {}' >"$t/crates/zz-set-unreadable/src/x.rs"
  ln -s /nonexistent/affected_set.sh "$t/set-broken.sh"
  for bad_set in "$t/set-broken.sh" "$t/no-such-affected-set.sh"; do
    rc=0; (SET="$bad_set" listed >/dev/null 2>&1) || rc=$?
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: listed on unreadable SET ($bad_set) did not return rc=2 (rc=$rc)"; fail=1; }
    rc=0; (SET="$bad_set" evidence_listed >/dev/null 2>&1) || rc=$?
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: evidence_listed on unreadable SET ($bad_set) did not return rc=2 (rc=$rc)"; fail=1; }
    rc=0; (SET="$bad_set" build_listed >/dev/null 2>&1) || rc=$?
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: build_listed on unreadable SET ($bad_set) did not return rc=2 (rc=$rc)"; fail=1; }
    rc_chk=0; err_out=$(SET="$bad_set" check crates 2>&1) || rc_chk=$?
    [ "$rc_chk" -eq 2 ] && grep -q 'RED: cannot read READERS' <<<"$err_out" || { echo "FAIL self-test: check on unreadable SET ($bad_set) did not fail closed with cannot read READERS (rc=$rc_chk; out=$err_out)"; fail=1; }
  done
  rm -f -- "$t/set-broken.sh"
  # Root-proof stage failures inside listed(), evidence_listed(), and build_listed() reach check() RED messages
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_SORT_FAIL=1 check crates 2>&1) || rc_chk=$?
  [ "$rc_chk" -eq 2 ] && grep -q 'RED: cannot read READERS' <<<"$err_out" || { echo "FAIL self-test: sort failure in listed() did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_SED_FAIL_MATCH='s/^EVIDENCE_READERS="${AFFECTED_EVIDENCE_READERS:-\(.*\)}"$/\1/p' check crates 2>&1) || rc_chk=$?
  [ "$rc_chk" -eq 2 ] && grep -q 'RED: cannot read EVIDENCE_READERS' <<<"$err_out" || { echo "FAIL self-test: sed failure in evidence_listed() did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  for bl_pat in \
    's/^BUILD_CONTRACTS="\${AFFECTED_BUILD_CONTRACTS:-\(.*\)}"$/\1/p' \
    's/^BUILD_DOCS="\${AFFECTED_BUILD_DOCS:-\(.*\)}"$/\1/p' \
    's/^BUILD_EVIDENCE="\${AFFECTED_BUILD_EVIDENCE:-\(.*\)}"$/\1/p'; do
    rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_SED_FAIL_MATCH="$bl_pat" check crates 2>&1) || rc_chk=$?
    [ "$rc_chk" -eq 2 ] && grep -q 'RED: cannot read BUILD_CONTRACTS/BUILD_DOCS/BUILD_EVIDENCE' <<<"$err_out" || { echo "FAIL self-test: sed failure in build_listed() ($bl_pat) did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  done
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_TR_FAIL_MATCH=' ' build_listed >/dev/null 2>&1) || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: tr failure in build_listed() did not return rc=2 (rc=$rc)"; fail=1; }
  # Root-proof stage failures for EVERY return-2 branch in excluded() (sed, grep -v, grep -oE, tr -d)
  fresh zz-ex-stage
  printf '[package]\nname = "zz-ex-stage"\n' >"$t/crates/zz-ex-stage/Cargo.toml"
  echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-ex-stage/src/x.rs"
  printf 'exclude = [\n    # comment\n    "crates/zz-ex-stage",\n]\n' >"$t/Cargo.toml"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: excluded() stage-test baseline was not green"; fail=1; }
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_SED_FAIL_MATCH='/^exclude *= *\[/,/^\]/p' excluded >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_SED_FAIL_MATCH='/^exclude *= *\[/,/^\]/p' check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] && [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: excluded() sed failure did not fail closed (rc=$rc rc_chk=$rc_chk out=$err_out)"; fail=1; }
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='^[[:space:]]*#' excluded >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='^[[:space:]]*#' check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] && [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: excluded() grep -v failure did not fail closed (rc=$rc rc_chk=$rc_chk out=$err_out)"; fail=1; }
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH="[\"'][^\"']+[\"']" excluded >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH="[\"'][^\"']+[\"']" check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] && [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: excluded() grep -oE failure did not fail closed (rc=$rc rc_chk=$rc_chk out=$err_out)"; fail=1; }
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_TR_FAIL_MATCH="\"'" excluded >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_TR_FAIL_MATCH="\"'" check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] && [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: excluded() tr -d failure did not fail closed (rc=$rc rc_chk=$rc_chk out=$err_out)"; fail=1; }
  rm -f -- "${t:?}/Cargo.toml"
  fresh zz-t; echo 'fn f() {}' >"$t/crates/zz-t/src/x.rs"
  rc=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='crates' check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: root-proof crates grep rc=2 did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  # Root-proof [ ! -r "$d/Cargo.toml" ] branch test: broken symlink is non-readable even as uid 0
  fresh zz-broken-toml; ln -s /nonexistent/target "$t/crates/zz-broken-toml/Cargo.toml"
  echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-broken-toml/src/x.rs"
  rc=0; err_out=$(check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] && grep -q 'RED: unreadable Cargo.toml' <<<"$err_out" || { echo "FAIL self-test: root-proof broken-symlink Cargo.toml did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  fresh zz-unreadable; printf '[package]\nname = "zz-unreadable"\n' >"$t/crates/zz-unreadable/Cargo.toml"
  echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-unreadable/src/x.rs"
  rc=0; err_out=$(PATH="$t/fakebin:$PATH" check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] && grep -q 'RED: failed to parse' <<<"$err_out" || { echo "FAIL self-test: root-proof Cargo.toml parse failure did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  # Stage-level fail-closed tests: awk / grep / existing_only failures inside hits(dirs), evidence_hits(dirs), and build_inputs must return rc=2
  fresh zz-stage-hits; echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-stage-hits/src/x.rs"
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_AWK_FAIL=1 hits crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_AWK_FAIL=1 check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: awk failure in hits(dirs) did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on awk failure in hits(dirs) did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='^[^:]*/target/' hits crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='^[^:]*/target/' check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: grep failure in hits(dirs) did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on grep failure in hits(dirs) did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  fresh zz-stage-ev; echo 'fn f() { let _ = root.join("evidence/crux/x.json"); }' >"$t/crates/zz-stage-ev/src/x.rs"
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_AWK_FAIL=1 evidence_hits crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_AWK_FAIL=1 check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: awk failure in evidence_hits(dirs) did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on awk failure in evidence_hits(dirs) did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='^[^:]*/target/' evidence_hits crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='^[^:]*/target/' check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: grep failure in evidence_hits(dirs) did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on grep failure in evidence_hits(dirs) did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  fresh aprender-serve; printf 'const A: &str = include_str!("contracts/sub/n.yaml");\n' >"$t/crates/aprender-serve/src/x.rs"
  rc=0; (existing_only() { return 2; }; build_inputs crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(existing_only() { return 2; }; check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: existing_only failure in build_inputs did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on existing_only failure in build_inputs did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  rc=0; (AFFECTED_ROOT_DIR="$t/no-such-root" build_inputs crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(AFFECTED_ROOT_DIR="$t/no-such-root" check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: invalid AFFECTED_ROOT_DIR in existing_only did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on invalid AFFECTED_ROOT_DIR did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='(^|/)binding\.yaml$|/model-families/' build_inputs crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='(^|/)binding\.yaml$|/model-families/' check crates 2>&1) || rc_chk=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: grep failure in build_inputs output filter did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on grep failure in build_inputs output filter did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  fresh aprender-serve; echo 'fn f() {}' >"$t/crates/aprender-serve/src/x.rs"
  printf 'fn main() { let _ = std::fs::read_to_string("../../evidence/e/r.json"); }\n' >"$t/crates/aprender-serve/build.rs"
  rc=0; (existing_only() { return 2; }; build_inputs crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(existing_only() { return 2; }; check crates 2>&1) || rc_chk=$?
  rm -f -- "$t/crates/aprender-serve/build.rs"
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: existing_only failure in build.rs literal check did not return rc=2 (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: check on existing_only failure in build.rs literal check did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  fresh zz-bi; echo 'fn f() {}' >"$t/crates/zz-bi/src/x.rs"
  for sub in src tests examples benches; do
    mkdir -p "$t/$sub"; echo 'fn f() {}' >"$t/$sub/f.rs"
    rc=0; (PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH="./$sub" build_inputs crates >/dev/null 2>&1) || rc=$?
    rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH="./$sub" check crates 2>&1) || rc_chk=$?
    rm -rf -- "${t:?}/${sub:?}"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: root-proof build_inputs unreadable root $sub/ did not fail closed (rc=$rc)"; fail=1; }
    [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: root-proof check unreadable root $sub/ did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  done
  printf 'fn main() {}\n' >"$t/build.rs"
  rc=0; (PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='./build.rs' build_inputs crates >/dev/null 2>&1) || rc=$?
  rc_chk=0; err_out=$(PATH="$t/fakebin:$PATH" FAKE_GREP_FAIL_MATCH='./build.rs' check crates 2>&1) || rc_chk=$?
  rm -f -- "${t:?}/build.rs"
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: root-proof build_inputs unreadable root build.rs did not fail closed (rc=$rc)"; fail=1; }
  [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: root-proof check unreadable root build.rs did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  # pkg_of fail-closed: [workspace]-only and name.workspace = true must return rc=2 (never drop the crate)
  fresh zz-ws; printf '[workspace]\nmembers = ["sub"]\n' >"$t/crates/zz-ws/Cargo.toml"
  echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-ws/src/x.rs"
  rc=0; err_out=$(check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: [workspace]-only Cargo.toml did not fail closed (rc=$rc)"; fail=1; }
  grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: [workspace]-only Cargo.toml did not emit RED diagnostic"; fail=1; }
  fresh zz-wsname; printf '[package]\nname.workspace = true\n' >"$t/crates/zz-wsname/Cargo.toml"
  echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-wsname/src/x.rs"
  rc=0; err_out=$(check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: name.workspace = true Cargo.toml did not fail closed (rc=$rc)"; fail=1; }
  grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: name.workspace = true did not emit RED diagnostic"; fail=1; }
  fresh zz-wsname-ev; printf '[package]\nname.workspace = true\n' >"$t/crates/zz-wsname-ev/Cargo.toml"
  echo 'fn f() { let _ = root.join("evidence/crux/x.json"); }' >"$t/crates/zz-wsname-ev/src/x.rs"
  rc=0; err_out=$(check crates 2>&1) || rc=$?
  [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: name.workspace = true in evidence_hits did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
  # Kernel DAC chmod-000 fail-closed checks (in addition to root-proof checks above; explicitly noted when uid 0)
  if [ "$(id -u)" -ne 0 ]; then
    fresh zz-t; echo 'fn f() {}' >"$t/crates/zz-t/src/x.rs"
    chmod 000 "$t/crates/zz-t/src"; rc=0; err_out=$(check crates 2>&1) || rc=$?; chmod 755 "$t/crates/zz-t/src"
    [ "$rc" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: chmod-000 crates subdir did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
    fresh zz-unreadable; printf '[package]\nname = "zz-unreadable"\n' >"$t/crates/zz-unreadable/Cargo.toml"
    echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-unreadable/src/x.rs"
    chmod 000 "$t/crates/zz-unreadable/Cargo.toml"
    rc=0; err_out=$(check crates 2>&1) || rc=$?
    chmod 644 "$t/crates/zz-unreadable/Cargo.toml"
    [ "$rc" -eq 2 ] && grep -q 'RED: unreadable Cargo.toml' <<<"$err_out" || { echo "FAIL self-test: chmod-000 Cargo.toml did not fail closed (rc=$rc; out=$err_out)"; fail=1; }
    fresh zz-bi; echo 'fn f() {}' >"$t/crates/zz-bi/src/x.rs"
    for sub in src tests examples benches; do
      mkdir -p "$t/$sub"; echo 'fn f() {}' >"$t/$sub/f.rs"; chmod 000 "$t/$sub"
      rc=0; (build_inputs crates >/dev/null 2>&1) || rc=$?
      rc_chk=0; err_out=$(check crates 2>&1) || rc_chk=$?
      chmod 755 "$t/$sub"; rm -rf -- "${t:?}/${sub:?}"
      [ "$rc" -eq 2 ] || { echo "FAIL self-test: chmod-000 build_inputs root $sub/ did not fail closed (rc=$rc)"; fail=1; }
      [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: chmod-000 check root $sub/ did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
    done
    printf 'fn main() {}\n' >"$t/build.rs"; chmod 000 "$t/build.rs"
    rc=0; (build_inputs crates >/dev/null 2>&1) || rc=$?
    rc_chk=0; err_out=$(check crates 2>&1) || rc_chk=$?
    chmod 644 "$t/build.rs"; rm -f -- "${t:?}/build.rs"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: chmod-000 build_inputs root build.rs did not fail closed (rc=$rc)"; fail=1; }
    [ "$rc_chk" -eq 2 ] && grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: chmod-000 check root build.rs did not fail closed (rc=$rc_chk; out=$err_out)"; fail=1; }
  else
    echo "note: uid 0 active; chmod-000 DAC checks bypassed by kernel, root-proof fail-closed checks executed for crates, Cargo.toml, src, tests, examples, benches, and build.rs"
  fi
  fresh zz-plus; mkdir -p "$t/contracts"; printf 'x\n' >"$t/contracts/a+b.yaml"
  printf 'const A: &str = include_str!("contracts/a+b.yaml");\n' >"$t/crates/zz-plus/src/x.rs"
  assert_red 'include_str! contracts path with + is read whole, not truncated' 'contracts/a+b.yaml'
  rm -rf -- "${t:?}/contracts"
  fresh aprender-serve; printf 'const R: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), " //", "/../../evidence/parity/EXPECTED_RECEIPTS"));\n' >"$t/crates/aprender-serve/src/x.rs"
  assert_red 'concat! with // inside a string literal does not hide the evidence join' 'evidence/parity/EXPECTED_RECEIPTS'
  fresh aprender-serve; printf 'const R: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../evidence"// c\n, "/parity/EXPECTED_RECEIPTS"));\n' >"$t/crates/aprender-serve/src/x.rs"
  assert_red 'concat! with // glued to a closing quote' 'evidence/parity/EXPECTED_RECEIPTS'
  [ "$fail" -eq 0 ] && echo "ok: self-test"
  exit "$fail"
fi
check "${1:-crates}"
