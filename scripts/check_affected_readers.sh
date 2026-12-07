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
EVIDENCE_PAT='"[^"]*evidence/|"[^"]*/evidence"|(join|push|Path::new|PathBuf::from|OsStr::new|rel|read_dir|read_to_string|read|open|metadata|exists|try_exists|canonicalize)\([^;]*"evidence"|(format|concat)![({[].*"evidence"|(^|[^!])\[([^][]|\[[^]]*\])*"evidence"|\[[^]]*"evidence"[[:space:]]*[],]|=[[:space:]]*"evidence"|^[[:space:]]*"evidence"'
g() { local rc=0; grep "$@" || rc=$?; [ "$rc" -le 1 ]; }   # rc 1 (no match) is empty; rc>=2 (unreadable dir, bad regex) is an error and must fail closed (PMAT-6069)
listed() { sed -n 's/^READERS="${AFFECTED_READERS:-\(.*\)}"$/\1/p' "$SET" | tr ' ' '\n' | g -v '^$' | sort -u; }
evidence_listed() { sed -n 's/^EVIDENCE_READERS="${AFFECTED_EVIDENCE_READERS:-\(.*\)}"$/\1/p' "$SET" | tr ' ' '\n' | g -v '^$' | sort -u; }
excluded() { # the root Cargo.toml exclude = [...] entries: separate workspaces, not members; a diff there is unplaceable, so affected_set.sh answers ALL
  [ -f "${AFFECTED_ROOT_MANIFEST:-Cargo.toml}" ] || return 0   # no root manifest = no excludes
  sed -n '/^exclude *= *\[/,/^\]/p' "${AFFECTED_ROOT_MANIFEST:-Cargo.toml}" | g -v '^[[:space:]]*#' | g -oE "[\"'][^\"']+[\"']" | tr -d "\"'"
}
pkg_of() { # $1 = a directory holding a flagged file, $2 = crates dir; prints the cargo PACKAGE name of the nearest Cargo.toml (affected_set.sh READERS holds package names, not directory names)
  local d="$1" ex e pkg
  while [ "$d" != "$2" ] && [ "$d" != . ] && [ "$d" != / ]; do
    if [ -f "$d/Cargo.toml" ]; then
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
  local scan dirs d pkg out="" # scan and pkg_of run outside pipelines so grep rc>=2 and pkg_of rc=2 reach check()
  scan="$(g -rEn --include='*.rs' "$PAT" "$1")" || return 2
  [ -n "$scan" ] || return 0
  dirs="$(printf '%s\n' "$scan" \
    | g -vE '^[^:]*/target/' | g -vE '^[^:]+:[0-9]+:[[:space:]]*//' \
    | awk -F: -v allow=" $ALLOW " '{ k = $1 ":" $2; if (index(allow, " " k " ")) next; d = $1; sub("/[^/]*$", "", d); print d }' | sort -u)" || return 2
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    pkg="$(pkg_of "$d" "$1")" || return 2
    [ -n "$pkg" ] && out="${out}${pkg}"$'\n'
  done <<< "$dirs"
  [ -n "$out" ] && printf '%s' "$out" | sort -u
  return 0
}
evidence_hits() { # $1 = crates dir; prints package names reading evidence/ (crates/* plus root src/, tests/, examples/, benches/)
  # Every scan and pkg_of call runs OUTSIDE pipelines so grep rc>=2 and pkg_of rc=2 reach check() (fail-closed).
  local r="${AFFECTED_ROOT_DIR:-.}" sub m scan dirs d pkg out=""
  scan="$(g -rEn --include='*.rs' "$EVIDENCE_PAT" "$1")" || return 2
  if [ -n "$scan" ]; then
    dirs="$(printf '%s\n' "$scan" \
      | g -vE '^[^:]*/target/' | g -vE '^[^:]+:[0-9]+:[[:space:]]*//' \
      | awk -F: '{ d = $1; sub("/[^/]*$", "", d); print d }' | sort -u)" || return 2
    while IFS= read -r d; do
      [ -n "$d" ] || continue
      pkg="$(pkg_of "$d" "$1")" || return 2
      [ -n "$pkg" ] && out="${out}${pkg}"$'\n'
    done <<< "$dirs"
  fi
  for sub in src tests examples benches; do
    if [ -d "$r/$sub" ]; then
      m="$(g -rEn --include='*.rs' "$EVIDENCE_PAT" "$r/$sub")" || return 2
      if [ -n "$m" ]; then
        m="$(printf '%s\n' "$m" | g -vE '^[^:]+:[0-9]+:[[:space:]]*//')" || return 2
        [ -n "$m" ] && out="${out}aprender"$'\n'
      fi
    fi
  done
  [ -n "$out" ] && printf '%s' "$out" | sort -u   # one deduplicated list, after every error return
  return 0
}
build_listed() { # full repo-relative paths: contracts/<BUILD_CONTRACTS>, docs/<BUILD_DOCS>, evidence/<BUILD_EVIDENCE>
  sed -n 's/^BUILD_CONTRACTS="\${AFFECTED_BUILD_CONTRACTS:-\(.*\)}"$/\1/p' "$SET" | tr ' ' '\n' | g -v '^$' | sed 's#^#contracts/#'
  sed -n 's/^BUILD_DOCS="\${AFFECTED_BUILD_DOCS:-\(.*\)}"$/\1/p' "$SET" | tr ' ' '\n' | g -v '^$' | sed 's#^#docs/#'
  sed -n 's/^BUILD_EVIDENCE="\${AFFECTED_BUILD_EVIDENCE:-\(.*\)}"$/\1/p' "$SET" | tr ' ' '\n' | g -v '^$' | sed 's#^#evidence/#'
}
# Any contracts/**, docs/** or evidence/** file (nested too) that a build.rs names or an include*! macro embeds (the macro may span lines): compiled into a crate, so ALL.
# Over-approximates on purpose (a path anywhere in the 300 chars after the macro name); a file that does not exist is dropped. Paths relative to the repo root = ${AFFECTED_ROOT_DIR:-.}.
existing_only() { # keep the listed paths that exist under AFFECTED_ROOT_DIR
  local f
  while read -r f; do
    [ -f "${AFFECTED_ROOT_DIR:-.}/$f" ] && echo "$f"
  done
  return 0
}
build_inputs() { # $1 = crates dir
  local p='(contracts|docs|evidence)/[A-Za-z0-9_./-]*[A-Za-z0-9_-]' f r="${AFFECTED_ROOT_DIR:-.}" sub
  local bpat="(contracts|docs|evidence)/|[A-Za-z0-9_-]+\.yaml\"|$EVIDENCE_PAT"
  local dirs=("$1") tmp rc=0 inc="" inc_join="" bfiles="" b1="" b2="" body="" m1="" m2="" ev_m="" ev_m1="" ev_lit="" eline="" elit="" ev_rem="" ev_rem_m="" raw="" dyn_raw=""
  for sub in src tests examples benches; do [ -d "$r/$sub" ] && dirs+=("$r/$sub"); done
  # Capture grep -rzohE output OUTSIDE any pipeline with explicit rc check so grep rc>=2 (e.g. unreadable src/ or tests/) fails closed.
  tmp="$(mktemp)" || return 2
  grep -rzohE --include='*.rs' 'include(_str|_bytes)?![^;]{0,300}' "${dirs[@]}" >"$tmp" || rc=$?
  if [ "$rc" -ge 2 ]; then rm -f -- "$tmp"; return 2; fi
  inc="$(tr '\0' '\n' <"$tmp" | g -oE "$p")" || { rm -f -- "$tmp"; return 2; }
  inc_join="$(tr '\n\0' ' \n' <"$tmp" | sed -E 's/"[[:space:]]*,[[:space:]]*"//g' | g -oE "$p")" || { rm -f -- "$tmp"; return 2; }
  rm -f -- "$tmp"
  [ -n "$inc" ] && raw="${raw}${inc}"$'\n'
  [ -n "$inc_join" ] && raw="${raw}${inc_join}"$'\n'
  b1="$(g -rlE --include=build.rs "$bpat" "$1")" || return 2
  [ -n "$b1" ] && bfiles="${bfiles}${b1}"$'\n'
  if [ -f "$r/build.rs" ]; then
    b2="$(g -lE "$bpat" "$r/build.rs")" || return 2
    [ -n "$b2" ] && bfiles="${bfiles}${b2}"$'\n'
  fi
  if [ -n "$bfiles" ]; then
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      case "$f" in */target/*) continue ;; esac
      body="$(g -vE '^[[:space:]]*//' "$f")" || return 2
      if [ -n "$body" ]; then
        m1="$(printf '%s\n' "$body" | g -oE "$p")" || return 2
        m2="$(printf '%s\n' "$body" | g -oE '[A-Za-z0-9_-]+\.yaml"' | tr -d '"' | sed 's#^#contracts/#')" || return 2
        [ -n "$m1" ] && raw="${raw}${m1}"$'\n'
        [ -n "$m2" ] && raw="${raw}${m2}"$'\n'
        ev_m="$(printf '%s\n' "$body" | g -E "$EVIDENCE_PAT")" || return 2
        if [ -n "$ev_m" ]; then
          while IFS= read -r eline; do
            [ -n "$eline" ] || continue
            ev_m1="$(printf '%s\n' "$eline" | g -oE 'evidence/[A-Za-z0-9_./-]*[A-Za-z0-9_-]')" || return 2
            ev_rem="$eline"
            if [ -n "$ev_m1" ]; then
              ev_lit="$(printf '%s\n' "$ev_m1" | existing_only)"
              while IFS= read -r elit; do
                [ -n "$elit" ] || continue
                ev_rem="${ev_rem//"$elit"/}"
              done <<< "$ev_lit"
            fi
            ev_rem_m="$(printf '%s\n' "$ev_rem" | g -E "$EVIDENCE_PAT")" || return 2
            [ -z "$ev_rem_m" ] || dyn_raw="${dyn_raw}build.rs:${f}"$'\n'
          done <<< "$ev_m"
        fi
      fi
    done <<< "$bfiles"
  fi
  if [ -n "$raw" ]; then
    printf '%s' "$raw" | sort -u | existing_only | g -vE '(^|/)binding\.yaml$|/model-families/' || return 2
  fi
  if [ -n "$dyn_raw" ]; then
    printf '%s' "$dyn_raw" | sort -u
  fi
  return 0
}
check() {
  local bad="" l c h bl bi el eh; [ -d "$1" ] || { echo "RED: crates dir '$1' is missing or not a directory (fail closed)"; return 2; }
  l="$(listed)" || { echo "RED: cannot read READERS from $SET (fail closed)"; return 2; }
  h="$(hits "$1")" || { echo "RED: reader scan of '$1' failed (grep rc>=2 or invalid/unreadable Cargo.toml; fail closed)"; return 2; }
  for c in $h; do grep -qx "$c" <<<"$l" || bad="$bad $c"; done
  el="$(evidence_listed)" || { echo "RED: cannot read EVIDENCE_READERS from $SET (fail closed)"; return 2; }
  [ -n "$el" ] || { echo "RED: EVIDENCE_READERS is empty in $SET (fail closed)"; return 2; }
  eh="$(evidence_hits "$1")" || { echo "RED: evidence reader scan of '$1' failed (grep rc>=2 or invalid/unreadable Cargo.toml; fail closed)"; return 2; }
  for c in $eh; do grep -qx "$c" <<<"$el" || bad="$bad $c(EVIDENCE_READERS)"; done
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
  expect_red() { # name crate body
    fresh "$2"; printf '%s\n' "fn f() { $3 }" >"$t/crates/$2/src/x.rs"
    if (check crates >/dev/null 2>&1); then echo "FAIL self-test: not caught: $1"; fail=1; fi
  }
  expect_red 'join("crates")' zz-a 'let _ = root.join("crates");'
  expect_red 'MANIFEST_DIR.parent().parent()' zz-b 'let _ = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent();'
  expect_red 'root.join("crates/aprender-core")' zz-c 'let _ = root.join("crates/aprender-core");'
  expect_red 'format! with ../../crates' zz-d 'let _ = format!("{}/../../crates/x", env!("CARGO_MANIFEST_DIR"));'
  expect_red 'ancestors().nth(2)' zz-e 'let _ = here.ancestors().nth(2);'
  expect_red 'read_dir("../")' zz-f 'let _ = std::fs::read_dir("../");'
  expect_red 'current_dir().join("..")' zz-g 'let _ = std::env::current_dir().unwrap().join("..");'
  expect_red 'relative read_to_string' zz-h 'let _ = std::fs::read_to_string("../../crates/x/src/lib.rs");'
  expect_red 'MANIFEST_DIR.parent().join(apr-cli)' zz-i 'let _ = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("apr-cli");'
  expect_red 'workspace_path_or_skip!' zz-j 'let _ = workspace_path_or_skip!("crates/x/..");'
  expect_red 'read_dir(workspace_root)' zz-k 'let _ = std::fs::read_dir(workspace_root);'
  expect_red 'CARGO_WORKSPACE_DIR' zz-l 'let _ = env!("CARGO_WORKSPACE_DIR");'
  expect_red 'format! with MANIFEST_DIR' zz-m 'let _ = format!("{}/x", env!("CARGO_MANIFEST_DIR"));'
  expect_red 'a *contracts*/*target* crate name' zz-contracts-target-new 'let _ = root.join("crates");'
  expect_red 'a line that mentions target/contracts' zz-n 'let _ = root.join("crates"); /* target contracts docs/ */'
  # the bench-tokenizer exemption is the one line, not the crate
  fresh aprender-bench-tokenizer; printf 'fn f() {}\nfn g() { let _ = root.join("crates"); }\n' >"$t/crates/aprender-bench-tokenizer/src/lib.rs"
  if (AFFECTED_READERS_ALLOW="crates/aprender-bench-tokenizer/src/lib.rs:1" check crates >/dev/null 2>&1); then echo "FAIL self-test: an allow entry exempted a different line"; fail=1; fi
  # a listed reader, a comment-only mention and a target/ file are green
  fresh aprender-serve; echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/aprender-serve/src/y.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed reader was flagged"; fail=1; }
  fresh zz-o; echo '// root.join("crates")' >"$t/crates/zz-o/src/y.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: a comment-only line was flagged"; fail=1; }
  # the package name, not the directory, is what READERS holds: crates/zz-dir/inner has package zz-pkg
  fresh zz-dir; mkdir -p "$t/crates/zz-dir/inner/src"; printf '[package]\nname = "zz-pkg"\n' >"$t/crates/zz-dir/inner/Cargo.toml"
  echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-dir/inner/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: a reader whose directory is listed but whose package is not was passed"; fail=1; }
  out=$(check crates 2>&1 || true); grep -q 'zz-pkg' <<<"$out" || { echo "FAIL self-test: the RED did not name the package"; fail=1; }
  # ...but a root-manifest exclude entry (a separate workspace) is not a member and is skipped
  printf 'exclude = [\n    # a comment "with quotes"\n    "crates/zz-dir",\n]\n' >"$t/Cargo.toml"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: an excluded workspace was flagged"; fail=1; }
  rm -f -- "${t:?}/Cargo.toml"
  # a nested contracts/ or docs/ file that a macro embeds (split over lines too) must be listed
  mkdir -p "$t/contracts/sub" "$t/docs/d"; : >"$t/contracts/sub/n.yaml"; : >"$t/docs/d/m.md"
  fresh zz-p; printf 'const A: &str = include_str!(\n    "contracts/sub/n.yaml");\n' >"$t/crates/zz-p/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: a nested contracts/ include_str! (multi-line) was passed unlisted"; fail=1; }
  sed 's#^BUILD_CONTRACTS="${AFFECTED_BUILD_CONTRACTS:-#&sub/n.yaml #; s#^BUILD_DOCS="${AFFECTED_BUILD_DOCS:-#&d/m.md #' "$SET" >"$t/set-listed.sh"
  (SET="$t/set-listed.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed nested build input was flagged"; fail=1; }
  fresh zz-q; printf 'const A: &str = include_str!("docs/d/m.md");\n' >"$t/crates/zz-q/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: an include_str!ed docs/ file was passed unlisted"; fail=1; }
  fresh zz-r
  printf 'const A: &str = include_str!("docs/d/m.md");\n' >"$t/crates/zz-r/src/x.rs"
  (SET="$t/set-listed.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed docs build input was flagged"; fail=1; }
  # a second include_str! whose path straddles the first one's 300-char window must still be read whole
  mkdir -p "$t/docs/d"; : >"$t/docs/d/second.lock"
  fresh zz-s; { printf 'const A: &str = include_str!("docs/d/m.md");\n//%*s\n' 246 ''; printf 'const B: &str = include_str!("docs/d/second.lock");\n'; } >"$t/crates/zz-s/src/x.rs"
  out=$(SET="$t/set-listed.sh" check crates 2>&1 || true); grep -q 'second.lock' <<<"$out" || { echo "FAIL self-test: an include_str! path cut by the previous match's window was not read"; fail=1; }
  # evidence/: both compile-time embeds (BUILD_EVIDENCE) and run/test-time readers (EVIDENCE_READERS) must be listed
  mkdir -p "$t/evidence/e"; : >"$t/evidence/e/r.json"
  fresh aprender-serve; printf 'const E: &str = include_str!("../../../evidence/e/r.json");\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: an include_str!ed evidence/ file was passed unlisted"; fail=1; }
  sed 's#^BUILD_EVIDENCE="${AFFECTED_BUILD_EVIDENCE:-#&e/r.json #' "$SET" >"$t/set-ev.sh"
  (SET="$t/set-ev.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed evidence build input was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = root.join("evidence/crux/x.json"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: a crate reading evidence/ without EVIDENCE_READERS entry was passed"; fail=1; }
  fresh aprender-serve; printf 'fn f() { let _ = root.join("evidence/crux/x.json"); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: a listed EVIDENCE_READERS crate was flagged"; fail=1; }
  fresh zz-ev-root; echo 'fn f() {}' >"$t/crates/zz-ev-root/src/x.rs"
  mkdir -p "$t/tests"; printf 'fn f() { let _ = std::fs::read_to_string("evidence/crux/x.json"); }\n' >"$t/tests/ev.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: a root tests/ evidence/ reader was passed unlisted"; fail=1; }
  rm -rf -- "${t:?}/tests"
  # multi-line join("evidence"), format!("{}/evidence"), and root build.rs
  fresh aprender-viz; printf 'fn f() { let _ = root.join(\n    "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: multi-line join(\"evidence\") was passed unlisted"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = format!("{}/evidence", root); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: format!(\"../evidence\") was passed unlisted"; fail=1; }
  # bare "evidence" literal inside format!(...) (incl. nested parens) and array literals
  fresh aprender-viz; printf 'fn f() { let _ = format!("{}/{}", root, "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: format!(\"{}/{}\", root, \"evidence\") was passed unlisted"; fail=1; }
  fresh aprender-serve; printf 'fn f() { let _ = format!("{}/{}", root, "evidence"); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed reader with format!(..., \"evidence\") was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = format!("{}/{}", root.display(), "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: format! with nested parens and \"evidence\" was passed unlisted"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = PathBuf::from_iter(["evidence", "x"]); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: from_iter([\"evidence\", \"x\"]) was passed unlisted"; fail=1; }
  fresh aprender-serve; printf 'fn f() { let _ = PathBuf::from_iter(["evidence", "x"]); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed reader with from_iter([\"evidence\", \"x\"]) was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = &["foo", "evidence", "bar"]; }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: array literal &[\"foo\", \"evidence\", \"bar\"] was passed unlisted"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = PathBuf::from_iter([parts[0], "evidence", "x"]); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: array literal with indexed element and \"evidence\" was passed unlisted"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = vec!["evidence", "x"]; }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: vec![\"evidence\", \"x\"] was passed unlisted"; fail=1; }
  # benign prose/comment containing evidence must not false-positive
  fresh aprender-viz; printf '// format!("{}/{}", root, "evidence")\nfn f() { let _ = format!("error reading evidence: {e}"); let _ = "prose about evidence"; }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: benign evidence prose/comment was flagged"; fail=1; }
  fresh aprender-serve; echo 'fn f() {}' >"$t/crates/aprender-serve/src/x.rs"
  printf 'fn main() { let _ = std::fs::read_to_string("evidence/e/r.json"); }\n' >"$t/build.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: root build.rs evidence/ input was passed unlisted"; fail=1; }
  rm -f -- "${t:?}/build.rs"
  # PathBuf::push("evidence"), chained .join("evidence"), nested-paren push, array .join("/")
  fresh aprender-viz; printf 'fn f(p: &mut std::path::PathBuf) { p.push("evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: PathBuf::push(\"evidence\") was passed unlisted"; fail=1; }
  fresh aprender-serve; printf 'fn f(p: &mut std::path::PathBuf) { p.push("evidence"); }\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed reader with PathBuf::push(\"evidence\") was flagged"; fail=1; }
  fresh aprender-viz; printf 'fn f() { PathBuf::push(&mut get_root(), "evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: PathBuf::push(&mut get_root(), \"evidence\") was passed unlisted"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = root.join(sub()).join("evidence"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: chained .join(\"evidence\") was passed unlisted"; fail=1; }
  fresh aprender-viz; printf 'fn f() { let _ = ["foo", "evidence"].join("/"); }\n' >"$t/crates/aprender-viz/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: array [\"foo\", \"evidence\"].join(\"/\") was passed unlisted"; fail=1; }
  # extensionless embeds (e.g. evidence/parity/EXPECTED_RECEIPTS), concat! embeds, and build.rs reads (literal & dynamic)
  mkdir -p "$t/evidence/parity"; : >"$t/evidence/parity/EXPECTED_RECEIPTS"
  sed 's#^BUILD_EVIDENCE="${AFFECTED_BUILD_EVIDENCE:-#&parity/EXPECTED_RECEIPTS #' "$SET" >"$t/set-extless.sh"
  fresh aprender-serve; printf 'const R: &str = include_str!("../../../evidence/parity/EXPECTED_RECEIPTS");\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: extensionless include_str!(evidence/parity/EXPECTED_RECEIPTS) was passed unlisted"; fail=1; }
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed extensionless evidence embed was flagged"; fail=1; }
  fresh aprender-serve; printf 'const R: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../evidence", "/parity/EXPECTED_RECEIPTS"));\n' >"$t/crates/aprender-serve/src/x.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: concat! extensionless evidence embed was passed unlisted"; fail=1; }
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed concat! extensionless evidence embed was flagged"; fail=1; }
  fresh aprender-serve; echo 'fn f() {}' >"$t/crates/aprender-serve/src/x.rs"
  printf 'fn main() { let _ = std::fs::read_to_string("../../evidence/parity/EXPECTED_RECEIPTS"); }\n' >"$t/crates/aprender-serve/build.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: crate build.rs extensionless evidence read was passed unlisted"; fail=1; }
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) || { echo "FAIL self-test: listed crate build.rs extensionless evidence read was flagged"; fail=1; }
  printf 'fn main() { let mut p = std::path::PathBuf::from("."); p.push("evidence"); p.push("parity/EXPECTED_RECEIPTS"); }\n' >"$t/crates/aprender-serve/build.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: crate build.rs push(\"evidence\") was passed"; fail=1; }
  printf 'fn main() { let _ = std::fs::read_to_string("../../evidence/parity/EXPECTED_RECEIPTS"); let mut p = std::path::PathBuf::from("."); p.push("evidence"); }\n' >"$t/crates/aprender-serve/build.rs"
  (SET="$t/set-extless.sh" check crates >/dev/null 2>&1) && { echo "FAIL self-test: listed literal masked dynamic push(\"evidence\") in build.rs"; fail=1; }
  printf 'fn main() { let _ = std::path::Path::new(".").join("evidence").join("e/r.json"); }\n' >"$t/crates/aprender-serve/build.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: crate build.rs join(\"evidence\") was passed"; fail=1; }
  rm -f -- "$t/crates/aprender-serve/build.rs"
  printf 'fn main() { let mut p = std::path::PathBuf::from("."); p.push("evidence"); }\n' >"$t/build.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: root build.rs push(\"evidence\") was passed"; fail=1; }
  rm -f -- "${t:?}/build.rs"
  # root examples/ and benches/ scans (both runtime evidence_hits and compile-time build_inputs)
  fresh zz-ev-ex; echo 'fn f() {}' >"$t/crates/zz-ev-ex/src/x.rs"
  mkdir -p "$t/examples"; printf 'fn main() { let _ = std::fs::read_to_string("evidence/crux/x.json"); }\n' >"$t/examples/ev.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: root examples/ evidence reader was passed unlisted"; fail=1; }
  printf 'const R: &str = include_str!("../evidence/parity/EXPECTED_RECEIPTS");\n' >"$t/examples/ev.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: root examples/ extensionless evidence embed was passed unlisted"; fail=1; }
  rm -rf -- "${t:?}/examples"
  mkdir -p "$t/benches"; printf 'fn main() { let mut p = std::path::PathBuf::from("."); p.push("evidence"); }\n' >"$t/benches/ev.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: root benches/ evidence reader was passed unlisted"; fail=1; }
  printf 'const R: &str = include_str!("../evidence/parity/EXPECTED_RECEIPTS");\n' >"$t/benches/ev.rs"
  (check crates >/dev/null 2>&1) && { echo "FAIL self-test: root benches/ extensionless evidence embed was passed unlisted"; fail=1; }
  rm -rf -- "${t:?}/benches"
  # PMAT-6069: grep rc>=2 / a missing crates dir fail CLOSED (rc 2), never "no readers"
  rm -rf -- "${t:?}/crates"; rc=0; (check crates >/dev/null 2>&1) || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: a missing crates dir did not fail closed (rc=$rc)"; fail=1; }
  fresh zz-t; echo 'fn f() {}' >"$t/crates/zz-t/src/x.rs"; rc=0; (check crates >/dev/null 2>&1) || rc=$?
  [ "$rc" -eq 0 ] || { echo "FAIL self-test: a clean crates dir was not green (rc=$rc)"; fail=1; }
  if [ "$(id -u)" -ne 0 ]; then chmod 000 "$t/crates/zz-t/src"; rc=0; (check crates >/dev/null 2>&1) || rc=$?; chmod 755 "$t/crates/zz-t/src"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: an unreadable crates subdir did not fail closed (rc=$rc)"; fail=1; }; fi
  rc=0; (PAT='(' check crates >/dev/null 2>&1) || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: a grep error (bad regex, rc 2) did not fail closed (rc=$rc)"; fail=1; }
  # pkg_of fail-closed: unreadable Cargo.toml, [workspace]-only, and name.workspace = true must all return rc=2 (never drop the crate)
  if [ "$(id -u)" -ne 0 ]; then
    fresh zz-unreadable; printf '[package]\nname = "zz-unreadable"\n' >"$t/crates/zz-unreadable/Cargo.toml"
    echo 'fn f() { let _ = root.join("crates"); }' >"$t/crates/zz-unreadable/src/x.rs"
    chmod 000 "$t/crates/zz-unreadable/Cargo.toml"
    rc=0; err_out=$(check crates 2>&1) || rc=$?
    chmod 644 "$t/crates/zz-unreadable/Cargo.toml"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: unreadable Cargo.toml did not fail closed (rc=$rc)"; fail=1; }
    grep -q 'RED:' <<<"$err_out" || { echo "FAIL self-test: unreadable Cargo.toml did not emit RED diagnostic"; fail=1; }
  fi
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
  rc=0; (check crates >/dev/null 2>&1) || rc=$?
  [ "$rc" -eq 2 ] || { echo "FAIL self-test: name.workspace = true in evidence_hits did not fail closed (rc=$rc)"; fail=1; }
  # build_inputs fail-closed: unreadable $AFFECTED_ROOT_DIR/src, tests, or build.rs must return rc=2 (never empty rc=0)
  if [ "$(id -u)" -ne 0 ]; then
    fresh zz-bi; echo 'fn f() {}' >"$t/crates/zz-bi/src/x.rs"
    mkdir -p "$t/src"; echo 'fn f() {}' >"$t/src/lib.rs"; chmod 000 "$t/src"
    rc=0; (build_inputs crates >/dev/null 2>&1) || rc=$?
    rc_chk=0; (check crates >/dev/null 2>&1) || rc_chk=$?
    chmod 755 "$t/src"; rm -rf -- "${t:?}/src"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: build_inputs with unreadable root src/ did not fail closed (rc=$rc)"; fail=1; }
    [ "$rc_chk" -eq 2 ] || { echo "FAIL self-test: check with unreadable root src/ did not fail closed (rc=$rc_chk)"; fail=1; }
    mkdir -p "$t/tests"; echo 'fn f() {}' >"$t/tests/t.rs"; chmod 000 "$t/tests"
    rc=0; (build_inputs crates >/dev/null 2>&1) || rc=$?
    chmod 755 "$t/tests"; rm -rf -- "${t:?}/tests"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: build_inputs with unreadable root tests/ did not fail closed (rc=$rc)"; fail=1; }
    mkdir -p "$t/examples"; echo 'fn f() {}' >"$t/examples/e.rs"; chmod 000 "$t/examples"
    rc=0; (build_inputs crates >/dev/null 2>&1) || rc=$?
    rc_chk=0; (check crates >/dev/null 2>&1) || rc_chk=$?
    chmod 755 "$t/examples"; rm -rf -- "${t:?}/examples"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: build_inputs with unreadable root examples/ did not fail closed (rc=$rc)"; fail=1; }
    [ "$rc_chk" -eq 2 ] || { echo "FAIL self-test: check with unreadable root examples/ did not fail closed (rc=$rc_chk)"; fail=1; }
    mkdir -p "$t/benches"; echo 'fn f() {}' >"$t/benches/b.rs"; chmod 000 "$t/benches"
    rc=0; (build_inputs crates >/dev/null 2>&1) || rc=$?
    rc_chk=0; (check crates >/dev/null 2>&1) || rc_chk=$?
    chmod 755 "$t/benches"; rm -rf -- "${t:?}/benches"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: build_inputs with unreadable root benches/ did not fail closed (rc=$rc)"; fail=1; }
    [ "$rc_chk" -eq 2 ] || { echo "FAIL self-test: check with unreadable root benches/ did not fail closed (rc=$rc_chk)"; fail=1; }
    printf 'fn main() {}\n' >"$t/build.rs"; chmod 000 "$t/build.rs"
    rc=0; (build_inputs crates >/dev/null 2>&1) || rc=$?
    rc_chk=0; (check crates >/dev/null 2>&1) || rc_chk=$?
    chmod 644 "$t/build.rs"; rm -f -- "${t:?}/build.rs"
    [ "$rc" -eq 2 ] || { echo "FAIL self-test: build_inputs with unreadable root build.rs did not fail closed (rc=$rc)"; fail=1; }
    [ "$rc_chk" -eq 2 ] || { echo "FAIL self-test: check with unreadable root build.rs did not fail closed (rc=$rc_chk)"; fail=1; }
  fi
  [ "$fail" -eq 0 ] && echo "ok: self-test"
  exit "$fail"
fi
check "${1:-crates}"
