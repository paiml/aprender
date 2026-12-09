#!/usr/bin/env bash
# check_bio_grammars.sh: verify the BIO-GRAMMAR-001 tables (APR-BIO-NB-001 section 8.2).
#
# Checks, for --dir (default crates/aprender-bio/tables):
#   - the directory and grammars/ exist and hold .abnf files (anti-vacuity);
#   - the seven required grammars exist;
#   - each .abnf: structural check (no duplicate rule case-insensitively, no undefined
#     reference outside RFC 5234 core rules, balanced quotes, parentheses and brackets;
#     does not execute ABNF parsing against sample inputs);
#   - lenient-rules.yaml: every entry is scope: read-only (BIO-Q4);
#   - refusal-codes.yaml: non-empty, unique codes, exit_code in {4, 12, 15}, status is
#     implemented or planned, and every implemented code appears as an exact string
#     literal ("CODE" or "BIO_ERR_CODE") in non-comment Rust source under --src.
#
# Zero dependencies: bash and awk only (no Python).
# Exit: 0 pass, 1 violation, 2 usage, 3 missing input.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$ROOT/scripts/check_bio_grammars.sh"
REQUIRED_GRAMMARS="bed fai fasta fastq gff3 sam vcf"
REAL_SRC="$ROOT/crates/aprender-bio/src"
FAILS=0
SRC=""

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  FAILS=$((FAILS + 1))
}

usage() {
  printf 'usage: %s [--dir DIR] [--src DIR] [--self-test]\n' "$(basename "$0")"
}

# check_abnf FILE: ABNF structure of one grammar. The awk prints one line per violation.
check_abnf() {
  local file=$1 msgs m
  msgs="$(awk -v F="$(basename "$file")" '
    BEGIN {
      n = split("ALPHA BIT CHAR CR CRLF CTL DIGIT DQUOTE HEXDIG HTAB LF LWSP OCTET SP VCHAR WSP", c, " ")
      for (i = 1; i <= n; i++) core[c[i]] = 1
      nr = 0; cur = ""; body = ""; po = 0; pc = 0; bo = 0; bc = 0
    }
    function flush() {
      if (cur == "") return
      nr++; rname[nr] = cur; rbody[nr] = body
      t = body; gsub(/"[^"]*"/, "", t)
      rpo = gsub(/\(/, "", t); rpc = gsub(/\)/, "", t)
      rbo = gsub(/\[/, "", t); rbc = gsub(/\]/, "", t)
      if (rpo != rpc) print "unbalanced parentheses in " F " (rule " cur "): " rpo " open, " rpc " close"
      if (rbo != rbc) print "unbalanced brackets in " F " (rule " cur "): " rbo " open, " rbc " close"
      u = body
      while (match(u, /"[^"]*"/)) {
        lit = substr(u, RSTART, RLENGTH)
        pre = (RSTART >= 3) ? substr(u, RSTART - 2, 2) : ""
        if (lit ~ /[A-Za-z][A-Za-z]/ && pre !~ /%[sSiI]/)
          print "case-insensitive keyword literal " lit " in " F " (rule " cur "): use %s" lit " (RFC 7405)"
        u = substr(u, RSTART + RLENGTH)
      }
      cur = ""; body = ""
    }
    {
      s = ""; inq = 0
      for (i = 1; i <= length($0); i++) {
        ch = substr($0, i, 1)
        if (ch == "\"") inq = 1 - inq
        if (ch == ";" && !inq) break
        s = s ch
      }
      t = s
      if (gsub(/"/, "", t) % 2 == 1) print "unbalanced quotes in " F " line " NR
      if (s ~ /^[ \t]*$/) next
      if (s ~ /^[A-Za-z][A-Za-z0-9-]*[ \t]*=/) {
        flush()
        cur = s; sub(/[ \t]*=.*$/, "", cur)
        body = substr(s, index(s, "=") + 1)
      } else if (s ~ /^[ \t]/ && cur != "") {
        body = body " " s
      }
    }
    END {
      flush()
      for (k = 1; k <= nr; k++) {
        key = tolower(rname[k])
        if (key in seen) print "duplicate ABNF rule " rname[k] " in " F
        seen[key] = 1
      }
      for (k = 1; k <= nr; k++) {
        b = rbody[k]
        gsub(/"[^"]*"/, " ", b)
        gsub(/%[xXdDbB][0-9A-Fa-f.-]*/, " ", b)
        gsub(/%[sSiI]/, " ", b)
        while (match(b, /[A-Za-z][A-Za-z0-9-]*/)) {
          tok = substr(b, RSTART, RLENGTH)
          if (!(tolower(tok) in seen) && !(toupper(tok) in core))
            print "undefined reference " tok " in " F " (rule " rname[k] ")"
          b = substr(b, RSTART + RLENGTH)
        }
      }
    }
  ' "$file")"
  while IFS= read -r m; do
    if [ -n "$m" ]; then fail "$m"; fi
  done <<<"$msgs"
}

# check_lenient FILE: every lenient deviation is read-only (BIO-Q4).
check_lenient() {
  local file=$1 msgs m
  if [ ! -f "$file" ]; then
    fail "missing lenient-rules.yaml: $file"
    return 0
  fi
  msgs="$(awk '
    /^[ \t]*- id:/ { id = $0; sub(/^[ \t]*- id:[ \t]*/, "", id); n++; ids[n] = id; scope[n] = ""; next }
    /^[ \t]*scope:/ { v = $0; sub(/^[ \t]*scope:[ \t]*/, "", v); scope[n] = v; next }
    /^[ \t]*-([ \t]|$)/ { nb++; bad[nb] = $0; next }
    END {
      for (k = 1; k <= nb; k++) print "lenient entry is not written as \"- id:\" (fail closed): " bad[k]
      for (k = 1; k <= n; k++) {
        if (scope[k] == "") print "lenient rule " ids[k] " has no scope"
        else if (scope[k] != "read-only") print "lenient rule " ids[k] " has scope " scope[k] "; BIO-Q4 requires read-only"
      }
    }' "$file")"
  while IFS= read -r m; do
    if [ -n "$m" ]; then fail "$m"; fi
  done <<<"$msgs"
}

# src_emits_code SRC CODE: return 0 iff CODE appears as an exact quoted string literal
# ("CODE" or "BIO_ERR_CODE") in non-comment, non-#[cfg(test)] Rust code under SRC.
# Strips // outside string literals and /* ... */ block comments, understands raw
# strings (r"..." and r#"..."#), and skips each #[cfg(test)] item by brace depth (code
# after it is still scanned) so test-only assertions do not satisfy implemented codes.
src_emits_code() {
  local src=$1 code=$2
  local rs_files=()
  if [ -z "$src" ] || [ ! -d "$src" ]; then
    return 1
  fi
  shopt -s nullglob
  rs_files=("$src"/*.rs "$src"/*/*.rs)
  shopt -u nullglob
  if [ "${#rs_files[@]}" -eq 0 ]; then
    return 1
  fi
  awk -v pat="\"(BIO_ERR_)?${code}\"" '
    FNR == 1 { in_block = 0; in_test = 0; pend = 0; raw = -1; depth = 0 }
    {
      if (!in_test && !pend && !in_block && raw < 0 && $0 ~ /^[ \t]*#\[cfg\(test\)\]/) { pend = 1; next }
      if (pend) {
        if ($0 ~ /^[ \t]*#\[/) next
        if (index($0, "{") > 0) { pend = 0; in_test = 1; depth = 0 }
        else { if (index($0, ";") > 0) pend = 0; next }
      }
      if (in_test) {
        t = $0
        gsub(/"([^"\\]|\\.)*"/, "", t)
        sub(/\/\/.*$/, "", t)
        depth += gsub(/\{/, "", t) - gsub(/\}/, "", t)
        if (depth <= 0) in_test = 0
        next
      }
      out = ""; inq = 0; esc = 0; n = length($0); i = 1
      while (i <= n) {
        c = substr($0, i, 1)
        c2 = (i < n) ? substr($0, i, 2) : ""
        if (raw >= 0) {
          out = out c
          if (c == "\"" && substr($0, i + 1, raw) == hashes) {
            out = out hashes; i += 1 + raw; raw = -1; continue
          }
          i++; continue
        }
        if (!inq && !in_block && c == "r" && (i == 1 || substr($0, i - 1, 1) !~ /[A-Za-z0-9_]/)) {
          j = i + 1
          while (substr($0, j, 1) == "#") j++
          if (substr($0, j, 1) == "\"") {
            raw = j - i - 1; hashes = substr($0, i + 1, raw)
            out = out substr($0, i, j - i + 1); i = j + 1; continue
          }
        }
        if (in_block) {
          if (c2 == "*/") { in_block = 0; i += 2; continue }
          i++; continue
        }
        if (inq) {
          out = out c
          if (esc) { esc = 0 }
          else if (c == "\\") { esc = 1 }
          else if (c == "\"") { inq = 0 }
          i++; continue
        }
        if (c2 == "//") break
        if (c2 == "/*") { in_block = 1; i += 2; continue }
        if (c == "\"") { inq = 1; out = out c; i++; continue }
        out = out c; i++
      }
      if (out ~ pat) { found = 1; exit 0 }
    }
    END { exit(found ? 0 : 1) }
  ' "${rs_files[@]}"
}

# check_refusals FILE: refusal table is non-empty, unique, exit_code in {4, 12, 15},
# valid status, and every implemented code is emitted as a string literal in --src.
check_refusals() {
  local file=$1 rows dupes d row_code row_exit row_status
  if [ ! -f "$file" ]; then
    fail "missing refusal-codes.yaml: $file"
    return 0
  fi
  rows="$(awk '
    /^[ \t]*- code:/ { c = $0; sub(/^[ \t]*- code:[ \t]*/, "", c); n++; code[n] = c; ex[n] = "-"; st[n] = "-"; next }
    /^[ \t]*exit_code:/ { v = $0; sub(/^[ \t]*exit_code:[ \t]*/, "", v); if (v != "") ex[n] = v; next }
    /^[ \t]*status:/ { v = $0; sub(/^[ \t]*status:[ \t]*/, "", v); if (v != "") st[n] = v; next }
    END { for (k = 1; k <= n; k++) print code[k] "\t" ex[k] "\t" st[k] }' "$file")"
  if [ -z "$rows" ]; then
    fail "empty refusal table: $file lists no codes"
    return 0
  fi
  dupes="$(printf '%s\n' "$rows" | cut -f1 | sort | uniq -d)"
  while IFS= read -r d; do
    if [ -n "$d" ]; then fail "duplicate BIO_ERR code $d in $file"; fi
  done <<<"$dupes"
  while IFS=$'\t' read -r row_code row_exit row_status; do
    case "$row_exit" in
      4|12|15) ;;
      *) fail "invalid exit_code for $row_code: '$row_exit' (expected 4, 12, or 15)" ;;
    esac
    case "$row_status" in
      implemented|planned) ;;
      *) fail "invalid status for $row_code: '$row_status'" ;;
    esac
    if [ "$row_status" = implemented ]; then
      if [ -z "$SRC" ]; then
        fail "empty --src cannot verify implemented code $row_code"
      elif ! src_emits_code "$SRC" "$row_code"; then
        fail "implemented code $row_code not emitted as string literal in source $SRC"
      fi
    fi
  done <<<"$rows"
}

# check_dir DIR SRC: run every check. Returns 3 on missing input, 0 otherwise;
# violations are counted in FAILS.
check_dir() {
  local dir=$1 g f name nrules=0 nlen=0 ncodes=0
  local files=()
  SRC="$2"
  if [ ! -d "$dir" ]; then
    printf 'missing directory: %s\n' "$dir" >&2
    return 3
  fi
  g="$dir/grammars"
  if [ ! -d "$g" ]; then
    printf 'missing directory: %s\n' "$g" >&2
    return 3
  fi
  shopt -s nullglob
  files=("$g"/*.abnf)
  shopt -u nullglob
  if [ "${#files[@]}" -eq 0 ]; then
    printf 'no .abnf grammar files in %s\n' "$g" >&2
    return 3
  fi
  for name in $REQUIRED_GRAMMARS; do
    if [ ! -f "$g/$name.abnf" ]; then fail "missing required grammar: $name.abnf"; fi
  done
  for f in "${files[@]}"; do
    check_abnf "$f"
    nrules=$((nrules + $(grep -cE '^[A-Za-z][A-Za-z0-9-]*[[:space:]]*=' "$f" || true)))
  done
  check_lenient "$dir/lenient-rules.yaml"
  check_refusals "$dir/refusal-codes.yaml"
  if [ -f "$dir/lenient-rules.yaml" ]; then
    nlen=$(grep -c '^[[:space:]]*- id:' "$dir/lenient-rules.yaml" || true)
  fi
  if [ -f "$dir/refusal-codes.yaml" ]; then
    ncodes=$(grep -c '^[[:space:]]*- code:' "$dir/refusal-codes.yaml" || true)
  fi
  printf 'checked %d grammar files, %d rule definitions, %d lenient rules, %d refusal codes\n' \
    "${#files[@]}" "$nrules" "$nlen" "$ncodes"
  return 0
}

self_test() {
  local base="$ROOT/crates/aprender-bio/tables" d cases=0 passed=0
  BIO_SELFTEST_TMP="$(mktemp -d)"
  trap '[ -n "${BIO_SELFTEST_TMP:-}" ] && rm -rf "${BIO_SELFTEST_TMP:?}"' EXIT
  local tmp="$BIO_SELFTEST_TMP"

  # fresh NAME: a private copy of the real contract tree, printed as its path.
  fresh() {
    rm -rf "${tmp:?}/$1"
    mkdir -p "$tmp/$1"
    cp -r "$base/." "$tmp/$1/"
    printf '%s' "$tmp/$1"
  }

  # expect NAME WANT_RC TEXT ARGS...: run this script with ARGS; rc and output must match.
  expect() {
    local name=$1 want=$2 text=$3 out rc=0
    shift 3
    cases=$((cases + 1))
    out="$(bash "$SELF" "$@" 2>&1)" || rc=$?
    if [ "$rc" -eq "$want" ] && grep -qF -- "$text" <<<"$out"; then
      passed=$((passed + 1))
    else
      printf 'self-test FAIL: %s: want rc %s with "%s", got rc %s:\n%s\n' \
        "$name" "$want" "$text" "$rc" "$out" >&2
    fi
  }

  expect "real tree passes" 0 "bio grammars: PASS" --dir "$base" --src "$REAL_SRC"
  expect "missing directory" 3 "missing directory" --dir "$tmp/absent" --src "$REAL_SRC"

  d="$(fresh no-grammars)"; rm -f "$d"/grammars/*.abnf
  expect "zero grammar files" 3 "no .abnf grammar files" --dir "$d" --src "$REAL_SRC"

  d="$(fresh no-sam)"; rm -f "$d/grammars/sam.abnf"
  expect "missing required grammar" 1 "missing required grammar: sam.abnf" --dir "$d" --src "$REAL_SRC"

  d="$(fresh dup-rule)"; printf 'zz-dup = SP\nZZ-DUP = SP\n' >>"$d/grammars/fasta.abnf"
  expect "duplicate ABNF rule" 1 "duplicate ABNF rule ZZ-DUP" --dir "$d" --src "$REAL_SRC"

  d="$(fresh undef-ref)"; printf 'zz-ref = no-such-rule\n' >>"$d/grammars/fasta.abnf"
  expect "undefined reference" 1 "undefined reference no-such-rule" --dir "$d" --src "$REAL_SRC"

  d="$(fresh unbal-quote)"; printf 'zz-quote = "abc\n' >>"$d/grammars/fasta.abnf"
  expect "unbalanced quotes" 1 "unbalanced quotes" --dir "$d" --src "$REAL_SRC"

  d="$(fresh unbal-paren)"; printf 'zz-br = ( SP\n' >>"$d/grammars/fasta.abnf"
  expect "unbalanced parentheses" 1 "unbalanced parentheses" --dir "$d" --src "$REAL_SRC"

  d="$(fresh lenient-rw)"; printf '  - id: test.rw\n    scope: read-write\n' >>"$d/lenient-rules.yaml"
  expect "lenient scope read-write" 1 "lenient rule test.rw has scope read-write" --dir "$d" --src "$REAL_SRC"

  d="$(fresh dup-code)"; printf '  - code: BED_COLUMN_COUNT\n    exit_code: 4\n    status: implemented\n' >>"$d/refusal-codes.yaml"
  expect "duplicate BIO_ERR code" 1 "duplicate BIO_ERR code BED_COLUMN_COUNT" --dir "$d" --src "$REAL_SRC"

  d="$(fresh empty-codes)"; printf 'codes: []\n' >"$d/refusal-codes.yaml"
  expect "empty refusal table" 1 "empty refusal table" --dir "$d" --src "$REAL_SRC"

  d="$(fresh zero-exit)"; printf '  - code: ZZ_ZERO\n    exit_code: 0\n    status: planned\n' >>"$d/refusal-codes.yaml"
  expect "zero exit_code" 1 "invalid exit_code for ZZ_ZERO" --dir "$d" --src "$REAL_SRC"

  d="$(fresh double-zero-exit)"; printf '  - code: ZZ_DBLZERO\n    exit_code: 00\n    status: planned\n' >>"$d/refusal-codes.yaml"
  expect "double-zero exit_code" 1 "invalid exit_code for ZZ_DBLZERO" --dir "$d" --src "$REAL_SRC"

  d="$(fresh unknown-exit)"; printf '  - code: ZZ_BADEXIT\n    exit_code: 41\n    status: planned\n' >>"$d/refusal-codes.yaml"
  expect "undocumented exit_code 41" 1 "invalid exit_code for ZZ_BADEXIT" --dir "$d" --src "$REAL_SRC"

  d="$(fresh bad-status)"; printf '  - code: ZZ_STATUS\n    exit_code: 4\n    status: maybe\n' >>"$d/refusal-codes.yaml"
  expect "invalid status" 1 "invalid status for ZZ_STATUS" --dir "$d" --src "$REAL_SRC"

  mkdir -p "$tmp/emptysrc"
  expect "implemented code absent from source" 1 "not emitted as string literal in source" --dir "$base" --src "$tmp/emptysrc"

  mkdir -p "$tmp/prefixsrc"
  printf '// "SAM_INVALID_TAG"\n/* "SAM_INVALID_TAG" */\nconst X: &str = "BIO_ERR_SAM_INVALID_TAG_VALUE";\n#[cfg(test)]\nmod tests { const T: &str = "SAM_INVALID_TAG"; }\n' >"$tmp/prefixsrc/fake.rs"
  d="$(fresh prefix-only)"; printf 'codes:\n  - code: SAM_INVALID_TAG\n    exit_code: 4\n    status: implemented\n' >"$d/refusal-codes.yaml"
  expect "prefix/comment/cfg(test) does not satisfy implemented code" 1 "implemented code SAM_INVALID_TAG not emitted as string literal" --dir "$d" --src "$tmp/prefixsrc"

  d="$(fresh cross-rule-paren)"; printf 'zz-a = ( SP\nzz-b = SP )\n' >>"$d/grammars/fasta.abnf"
  expect "cross-rule unbalanced parens caught per rule" 1 "unbalanced parentheses in fasta.abnf (rule zz-a)" --dir "$d" --src "$REAL_SRC"

  expect "empty --src fails closed" 1 "empty --src cannot verify implemented code" --dir "$base" --src ""

  d="$(fresh lenient-other-key)"; printf '  - name: test.rw\n    scope: read-write\n' >>"$d/lenient-rules.yaml"
  expect "lenient entry with a non-id key fails closed" 1 "lenient entry is not written as" --dir "$d" --src "$REAL_SRC"

  mkdir -p "$tmp/aftersrc"
  printf '#[cfg(test)]\nmod tests {\n    const T: &str = "ZZ_TESTONLY";\n}\nconst P: &str = "BIO_ERR_ZZ_AFTER";\nconst R: &str = r#"ZZ_RAW"#;\n' >"$tmp/aftersrc/fake.rs"
  d="$(fresh after-cfg-test)"; printf 'codes:\n  - code: ZZ_AFTER\n    exit_code: 4\n    status: implemented\n  - code: ZZ_RAW\n    exit_code: 4\n    status: implemented\n' >"$d/refusal-codes.yaml"
  expect "code after a cfg(test) item and in a raw string is found" 0 "bio grammars: PASS" --dir "$d" --src "$tmp/aftersrc"
  d="$(fresh test-only)"; printf 'codes:\n  - code: ZZ_TESTONLY\n    exit_code: 4\n    status: implemented\n' >"$d/refusal-codes.yaml"
  expect "code only inside a cfg(test) item is not found" 1 "implemented code ZZ_TESTONLY not emitted" --dir "$d" --src "$tmp/aftersrc"

  # A message literal that merely starts with the code ("CODE is ...", "CODE: ...") is
  # free text, not the code: only the exact literal "CODE" or "BIO_ERR_CODE" counts.
  mkdir -p "$tmp/msgsrc"
  printf 'const A: &str = "ZZ_MSG is too wide";\nconst B: &str = "BIO_ERR_ZZ_MSG: details";\nconst C: &str = "ZZ_MSG details";\n' >"$tmp/msgsrc/fake.rs"
  d="$(fresh msg-free-text)"; printf 'codes:\n  - code: ZZ_MSG\n    exit_code: 4\n    status: implemented\n' >"$d/refusal-codes.yaml"
  expect "free-text message starting with the code does not satisfy it" 1 "implemented code ZZ_MSG not emitted" --dir "$d" --src "$tmp/msgsrc"
  mkdir -p "$tmp/exactsrc"
  printf 'const A: &str = "ZZ_EXACT";\nconst B: &str = "BIO_ERR_ZZ_PFX";\n' >"$tmp/exactsrc/fake.rs"
  d="$(fresh exact-literal)"; printf 'codes:\n  - code: ZZ_EXACT\n    exit_code: 4\n    status: implemented\n  - code: ZZ_PFX\n    exit_code: 4\n    status: implemented\n' >"$d/refusal-codes.yaml"
  expect "exact CODE and BIO_ERR_CODE literals are found" 0 "bio grammars: PASS" --dir "$d" --src "$tmp/exactsrc"

  # RFC 7405 (spec section 8.2): a keyword literal is case-sensitive, so it is %s"...".
  d="$(fresh kw-plain)"; printf 'zz-kw = "track"\n' >>"$d/grammars/bed.abnf"
  expect "plain keyword literal is case-insensitive" 1 "case-insensitive keyword literal \"track\" in bed.abnf (rule zz-kw)" --dir "$d" --src "$REAL_SRC"
  d="$(fresh kw-sensitive)"; printf 'zz-kw = %%s"track" / %%i"Track"\n' >>"$d/grammars/bed.abnf"
  expect "%s and %i keyword literals are accepted" 0 "bio grammars: PASS" --dir "$d" --src "$REAL_SRC"

  printf 'self-test: %d/%d cases passed\n' "$passed" "$cases"
  [ "$passed" -eq "$cases" ]
}

main() {
  local dir="$ROOT/crates/aprender-bio/tables" src="$REAL_SRC" selftest=0 rc=0
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --dir)
        [ "$#" -ge 2 ] || { usage >&2; exit 2; }
        dir="$2"; shift 2 ;;
      --src)
        [ "$#" -ge 2 ] || { usage >&2; exit 2; }
        src="$2"; shift 2 ;;
      --self-test) selftest=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) usage >&2; exit 2 ;;
    esac
  done
  if [ "$selftest" -eq 1 ]; then
    self_test
    exit $?
  fi
  check_dir "$dir" "$src" || rc=$?
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
  if [ "$FAILS" -ne 0 ]; then
    printf 'bio grammars: %d violation(s)\n' "$FAILS" >&2
    exit 1
  fi
  printf 'bio grammars: PASS\n'
}

main "$@"
