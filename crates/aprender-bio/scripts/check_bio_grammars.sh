#!/usr/bin/env bash
# check_bio_grammars.sh: verify the BIO-GRAMMAR-001 tables (APR-BIO-NB-001 section 8.2).
#
# For --dir (default crates/aprender-bio/tables) and --src (default crates/aprender-bio/src):
#   grammars/*.abnf     the seven text grammars exist; every line is a rule, an indented
#                       continuation or a comment; each file has a rule, no duplicate rule
#                       (names are case-insensitive) and no undefined reference; quotes,
#                       parentheses and brackets balance within each rule; a literal with
#                       two letters in a row is %s"..." or %i"..." (RFC 7405).
#   lenient-rules.yaml  "rules: []", or a block list of unique "- id:" entries that each
#                       have one "scope: read-only" (BIO-Q4). Any other line is refused,
#                       so flow-style or oddly keyed entries cannot slip past.
#   refusal-codes.yaml  a non-empty block list of unique codes, exit_code 4, 12 or 15,
#                       status implemented or planned; every implemented code is a string
#                       literal in the source file of its format (see scan_source).
#
# Limits. It runs no sample input through a grammar: src/abnf_grammar_tests.rs does that.
# It does not look for codes that the source emits and the table lacks. A literal in
# production code counts even when no path reaches it.
#
# No CI workflow runs this. It is not under scripts/check_*.sh, because guard_tree.sh runs
# every file of that name as a pull-request gate.
#
# Needs bash and a POSIX awk. Exit: 0 pass, 1 violation, 2 usage, 3 missing input.

set -euo pipefail
export LC_ALL=C

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"
CRATE="$(dirname "$HERE")"
REQUIRED_GRAMMARS=(bed fai fasta fastq gff3 sam vcf)
TAB="$(printf '\t')"
FAILS=0

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  FAILS=$((FAILS + 1))
}

usage() {
  printf 'usage: check_bio_grammars.sh [--dir DIR] [--src DIR] [--self-test]\n'
}

# fail_lines TEXT: one violation per non-empty line.
fail_lines() {
  local line
  while IFS= read -r line; do
    if [ -n "$line" ]; then fail "$line"; fi
  done <<<"$1"
}

# check_abnf FILE: ABNF structure of one grammar, one line per violation.
check_abnf() {
  awk -v F="$(basename "$1")" '
    function flush(   t, u, lit, po, pc, bo, bc) {
      if (cur == "") return
      nr++; rname[nr] = cur; rbody[nr] = body
      t = body; gsub(/"[^"]*"/, "", t)
      po = gsub(/\(/, "", t); pc = gsub(/\)/, "", t)
      bo = gsub(/\[/, "", t); bc = gsub(/\]/, "", t)
      if (po != pc) print "unbalanced parentheses in " F " (rule " cur "): " po " open, " pc " close"
      if (bo != bc) print "unbalanced brackets in " F " (rule " cur "): " bo " open, " bc " close"
      u = body
      while (match(u, /(%[sSiI])?"[^"]*"/)) {
        lit = substr(u, RSTART, RLENGTH)
        if (lit ~ /^"/ && lit ~ /[A-Za-z][A-Za-z]/)
          print "case-insensitive keyword literal " lit " in " F " (rule " cur "): use %s" lit " (RFC 7405)"
        u = substr(u, RSTART + RLENGTH)
      }
      cur = ""
    }
    BEGIN {
      n = split("ALPHA BIT CHAR CR CRLF CTL DIGIT DQUOTE HEXDIG HTAB LF LWSP OCTET SP VCHAR WSP", c, " ")
      for (i = 1; i <= n; i++) known[tolower(c[i])] = 1
    }
    {
      s = ""; inq = 0
      for (i = 1; i <= length($0); i++) {
        ch = substr($0, i, 1)
        if (ch == "\"") inq = 1 - inq
        if (ch == ";" && !inq) break
        s = s ch
      }
      if (inq) print "unbalanced quotes in " F " line " NR
      if (s ~ /^[ \t]*$/) next
      if (s ~ /^[A-Za-z][A-Za-z0-9-]*[ \t]*=/) {
        flush()
        cur = s; sub(/[ \t]*=.*$/, "", cur)
        body = substr(s, index(s, "=") + 1)
      } else if (s ~ /^[ \t]/ && cur != "") body = body " " s
      else print "not an ABNF rule in " F " line " NR ": " s
    }
    END {
      flush()
      if (nr == 0) print "no ABNF rule in " F
      for (k = 1; k <= nr; k++) {
        if (tolower(rname[k]) in known) print "duplicate ABNF rule " rname[k] " in " F
        known[tolower(rname[k])] = 1
      }
      for (k = 1; k <= nr; k++) {
        b = rbody[k]
        gsub(/(%[sSiI])?"[^"]*"/, " ", b)
        gsub(/%[xXdDbB][0-9A-Fa-f.-]+/, " ", b)
        while (match(b, /[A-Za-z][A-Za-z0-9-]*/)) {
          tok = substr(b, RSTART, RLENGTH)
          if (!(tolower(tok) in known)) print "undefined reference " tok " in " F " (rule " rname[k] ")"
          b = substr(b, RSTART + RLENGTH)
        }
      }
    }' "$1"
}

# check_lenient FILE: one line per violation. Every line must be one this reader knows.
check_lenient() {
  awk '
    function close_entry() {
      if (id != "" && !scoped) print "lenient rule " id " has no scope"
    }
    /^[ \t]*(#|$)/ { next }
    /^rules: \[\]$/ && !top { top = 1; empty = 1; next }
    /^rules:$/ && !top { top = 1; next }
    /^  - id: [A-Za-z0-9._-]+$/ && top && !empty {
      close_entry()
      id = substr($0, 9); scoped = 0; n++
      if (id in seen) print "duplicate lenient rule " id
      seen[id] = 1; next
    }
    /^    scope: / && id != "" {
      if (scoped) print "lenient rule " id " has two scopes"
      scoped = 1; v = substr($0, 12)
      if (v != "read-only") print "lenient rule " id " has scope " v "; BIO-Q4 requires read-only"
      next
    }
    /^    [a-z_]+: ./ && id != "" { next }
    { print "lenient-rules.yaml line " NR " is not a known form (fail closed): " $0 }
    END {
      close_entry()
      if (!top) print "lenient-rules.yaml has no rules key"
      else if (!empty && n == 0) print "lenient-rules.yaml lists no rule and is not \"rules: []\""
    }' "$1"
}

# scan_source FILE: the refusal codes that are string literals in production Rust, one per
# line, or a line starting with "!" when the text cannot be read to its end. A literal
# counts when it is "CODE", "BIO_ERR_CODE" or starts with "BIO_ERR_CODE:". Comments, char
# literals and lifetimes are not strings; raw, byte and C strings are. An item behind an
# attribute that holds the word test (cfg(test), cfg(all(test, ..)), test, even
# cfg(not(test))) is skipped, and #![cfg(test)] skips the rest: an unsure reading hides a
# literal, which turns the check red, never green.
scan_source() {
  awk '
    function ident(x) { return x ~ /^[A-Za-z0-9_]$/ }
    function literal(s) {
      pend = 0
      if (attr || hide || hide_all) return
      if (s ~ /^BIO_ERR_[A-Z0-9_]+:/) s = substr(s, 1, index(s, ":") - 1)
      if (s !~ /^[A-Z][A-Z0-9_]*$/) return
      sub(/^BIO_ERR_/, "", s)
      print s
    }
    # One character of code that is in no comment, string or char literal.
    function code(x) {
      if (attr) {
        if (x == "[") attr++
        else if (x == "]") attr--
        if (attr) { atext = atext x; return }
        if (atext !~ /(^|[^A-Za-z0-9_])test([^A-Za-z0-9_]|$)/) return
        if (inner) hide_all = 1
        else if (!hide) { hide = 1; depth = 0; assigned = 0 }
        return
      }
      if (x == "#") { pend = 1; inner = 0; return }
      if (pend && x == "!") { inner = 1; return }
      if (pend && x == "[") { pend = 0; attr = 1; atext = ""; return }
      if (x !~ /^[ \t\n]$/) pend = 0
      if (!hide) return
      if (x ~ /^[[({]$/) depth++
      else if (x ~ /^[])}]$/) depth--
      else if (x == "=" && depth == 0) assigned = 1
      # The item ends at its ";" or, unless it assigns a value, at its closing brace.
      if (depth < 0 || (depth == 0 && (x == ";" || (x == "}" && !assigned)))) hide = 0
    }
    function stop(why) { print "!" why; i = n + 1 }
    { src = src $0 "\n" }
    END {
      n = length(src); i = 1
      while (i <= n) {
        c = substr(src, i, 1); two = substr(src, i, 2)
        if (two == "//") {
          i += index(substr(src, i), "\n") - 1
        } else if (two == "/*") {
          d = 0
          while (i <= n) {
            two = substr(src, i, 2)
            if (two == "/*") { d++; i += 2 }
            else if (two == "*/") { i += 2; if (--d == 0) break }
            else i++
          }
          if (d) stop("unterminated block comment")
        } else if (c == "\"") {
          for (j = i + 1; j <= n; j++) {
            x = substr(src, j, 1)
            if (x == "\\") j++
            else if (x == "\"") break
          }
          if (j > n) stop("unterminated string")
          else { literal(substr(src, i + 1, j - i - 1)); i = j + 1 }
        } else if (c == "\047") {
          x = substr(src, i + 1, 1); k = 0
          if (x == "\\") k = 3 + index(substr(src, i + 3), "\047")
          else if (substr(src, i + 2, 1) == "\047") k = 3
          else if (x !~ /^[ -~\t\n]$/) k = 1 + index(substr(src, i + 1), "\047")
          pend = 0
          i += (k ? k : 1)
        } else if (c == "r" && match(substr(src, i, 64), /^r#*"/) &&
                   (!ident(p = substr(src, i - 1, 1)) || (p ~ /[bc]/ && !ident(substr(src, i - 2, 1))))) {
          close_by = "\"" substr(src, i + 1, RLENGTH - 2)
          rest = substr(src, i + RLENGTH)
          j = index(rest, close_by)
          if (!j) stop("unterminated raw string")
          else { literal(substr(rest, 1, j - 1)); i += RLENGTH + j - 1 + length(close_by) }
        } else { code(c); i++ }
      }
      if (attr || (hide && depth > 0)) print "!unterminated attribute or test item"
    }' "$1"
}

# read_refusals FILE: "code TAB format TAB exit_code TAB status" per row, and a line that
# starts with "!" per line this reader does not know.
read_refusals() {
  awk '
    function row() { if (n) print f["code"] "\t" f["format_or_kernel"] "\t" f["exit_code"] "\t" f["status"] }
    function start(   k, i, keys) {
      k = split("code format_or_kernel exit_code status", keys, " ")
      for (i = 1; i <= k; i++) f[keys[i]] = "-"
      n++
    }
    /^[ \t]*(#|$)/ { next }
    /^codes:$/ && !top { top = 1; next }
    /^  - code: [A-Z][A-Z0-9_]*$/ && top { row(); start(); f["code"] = substr($0, 11); next }
    /^    (format_or_kernel|exit_code|status): [a-z0-9_]+$/ && n {
      k = $1; sub(/:$/, "", k)
      if (f[k] != "-") print "!" f["code"] " repeats key " k
      f[k] = $2; next
    }
    /^    (reason|planted_defect): ./ && n { next }
    { print "!line " NR " is not a known form (fail closed): " $0 }
    END { row() }' "$1"
}

# check_refusals FILE SRC
check_refusals() {
  local file=$1 src=$2 rows code fmt exit_code status rs found seen=" "
  rows="$(read_refusals "$file")"
  if [ -z "$rows" ]; then
    fail "empty refusal table: $file lists no codes"
    return 0
  fi
  while IFS="$TAB" read -r code fmt exit_code status; do
    case "$code" in
      '!'*) fail "refusal-codes.yaml: ${code#!}"; continue ;;
      *) ;;
    esac
    case "$seen" in
      *" $code "*) fail "duplicate refusal code $code" ;;
      *) seen="$seen$code " ;;
    esac
    case "$exit_code" in
      4 | 12 | 15) ;;
      *) fail "invalid exit_code for $code: '$exit_code' (expected 4, 12 or 15)" ;;
    esac
    case "$status" in
      planned) continue ;;
      implemented) ;;
      *) fail "invalid status for $code: '$status'"; continue ;;
    esac
    case "$fmt" in
      gff3) rs="$src/gff.rs" ;;
      fai) rs="$src/fasta_index.rs" ;;
      *) rs="$src/$fmt.rs" ;;
    esac
    if [ -z "$src" ] || [ ! -f "$rs" ]; then
      fail "implemented code $code: no source file for format $fmt under '$src'"
      continue
    fi
    found="$(scan_source "$rs")"
    case "$found" in
      *'!'*) fail "cannot read $rs: $found" ;;
      *) ;;
    esac
    case "$NL$found$NL" in
      *"$NL$code$NL"*) ;;
      *) fail "implemented code $code is not a string literal in $rs" ;;
    esac
  done <<<"$rows"
}
NL='
'

# check_dir DIR SRC: run every check. Returns 3 on missing input, else 0.
check_dir() {
  local dir=$1 src=$2 name f
  local files=()
  shopt -s nullglob
  files=("$dir"/grammars/*.abnf)
  shopt -u nullglob
  if [ "${#files[@]}" -eq 0 ]; then
    printf 'missing input: no .abnf file in %s\n' "$dir/grammars" >&2
    return 3
  fi
  for name in lenient-rules.yaml refusal-codes.yaml; do
    if [ ! -f "$dir/$name" ]; then
      printf 'missing input: %s\n' "$dir/$name" >&2
      return 3
    fi
  done
  for name in "${REQUIRED_GRAMMARS[@]}"; do
    if [ ! -f "$dir/grammars/$name.abnf" ]; then fail "missing required grammar: $name.abnf"; fi
  done
  for f in "${files[@]}"; do
    fail_lines "$(check_abnf "$f")"
  done
  fail_lines "$(check_lenient "$dir/lenient-rules.yaml")"
  check_refusals "$dir/refusal-codes.yaml" "$src"
  printf 'checked %d grammar files and 2 tables\n' "${#files[@]}"
}

# expect NAME RC TEXT ARGS...: run this script with ARGS; exit code and output must match.
expect() {
  local name=$1 want=$2 text=$3 out rc=0
  shift 3
  CASES=$((CASES + 1))
  out="$(bash "$SELF" "$@" 2>&1)" || rc=$?
  case "$rc:$out" in
    "$want:"*"$text"*) PASSED=$((PASSED + 1)) ;;
    *) printf 'self-test FAIL: %s: want %s "%s", got %s:\n%s\n' "$name" "$want" "$text" "$rc" "$out" >&2 ;;
  esac
}

fresh() {
  rm -rf "${TMP:?}/t" "${TMP:?}/src"
  mkdir -p "$TMP/t" "$TMP/src"
  cp -R "$CRATE/tables/." "$TMP/t/"
}

# plant RC TEXT FILE ADDED: the real tables with ADDED (printf %b) appended to FILE.
plant() {
  fresh
  printf '%b' "$4" >>"$TMP/t/$3"
  expect "$3 + $4" "$1" "$2" --dir "$TMP/t"
}

# whole RC TEXT FILE BODY: the real tables with FILE replaced by BODY.
whole() {
  fresh
  printf '%b' "$4" >"$TMP/t/$3"
  expect "$3 = $4" "$1" "$2" --dir "$TMP/t"
}

# rust RC TEXT BODY: the table is one implemented bed code ZZ; bed.rs is BODY.
rust() {
  fresh
  printf 'codes:\n  - code: ZZ\n    format_or_kernel: bed\n    exit_code: 4\n    status: implemented\n' >"$TMP/t/refusal-codes.yaml"
  printf '%s\n' "$3" >"$TMP/src/bed.rs"
  expect "bed.rs = $3" "$1" "$2" --dir "$TMP/t" --src "$TMP/src"
}

self_test() {
  local ok="bio grammars: PASS" g=grammars/fasta.abnf l=lenient-rules.yaml r=refusal-codes.yaml
  local row='  - code: ZZ\n    format_or_kernel: bed\n' no="code ZZ is not a string literal" rest
  CASES=0 PASSED=0 TMP="$(mktemp -d)"
  trap 'rm -rf "${TMP:?}"' EXIT

  expect "real tree" 0 "$ok"
  expect "unknown flag" 2 usage --bogus
  expect "missing directory" 3 "no .abnf file" --dir "$TMP/absent"
  fresh; rm -f "${TMP:?}"/t/grammars/sam.abnf
  expect "missing grammar" 1 "missing required grammar: sam.abnf" --dir "$TMP/t"
  fresh; rm -f "${TMP:?}/t/${l:?}"
  expect "missing lenient table" 3 "missing input: $TMP/t/${l:?}" --dir "$TMP/t"
  fresh; rm -f "${TMP:?}/t/${r:?}"
  expect "missing refusal table" 3 "missing input: $TMP/t/${r:?}" --dir "$TMP/t"

  plant 1 "duplicate ABNF rule ZZ-D" "$g" 'zz-d = SP\nZZ-D = SP\n'
  plant 1 "undefined reference no-such" "$g" 'zz = no-such\n'
  plant 1 "unbalanced quotes in fasta.abnf" "$g" 'zz = "a\n'
  plant 1 "unbalanced parentheses in fasta.abnf (rule zz-a)" "$g" 'zz-a = ( SP\nzz-b = SP )\n'
  plant 1 "unbalanced brackets in fasta.abnf (rule zz-a)" "$g" 'zz-a = [ SP\nzz-b = SP ]\n'
  plant 1 "case-insensitive keyword literal \"track\"" "$g" 'zz = "track"\n'
  plant 0 "$ok" "$g" 'zz = %s"track" / %i"Track" ; a "comment\n     / "(" / %x41-5A\n'
  plant 1 "not an ABNF rule in fasta.abnf" "$g" '1zz = SP\n'
  whole 1 "no ABNF rule in fasta.abnf" "$g" '; nothing\n'

  whole 0 "$ok" "$l" '# c\nrules:\n  - id: a.b\n    scope: read-only\n    note: x\n'
  whole 1 "lenient rule a.b has scope read-write" "$l" 'rules:\n  - id: a.b\n    scope: read-write\n'
  whole 1 "lenient rule a.b has no scope" "$l" 'rules:\n  - id: a.b\n  - id: c\n    scope: read-only\n'
  whole 1 "lenient rule c has no scope" "$l" 'rules:\n  - id: c\n'
  whole 1 "lenient rule a has two scopes" "$l" 'rules:\n  - id: a\n    scope: read-only\n    scope: read-only\n'
  whole 1 "duplicate lenient rule a" "$l" 'rules:\n  - id: a\n    scope: read-only\n  - id: a\n    scope: read-only\n'
  whole 1 "line 1 is not a known form" "$l" 'rules: [{id: x, scope: read-write}]\n'
  whole 1 "line 2 is not a known form" "$l" 'rules:\n  - name: x\n    scope: read-write\n'
  whole 1 "line 2 is not a known form" "$l" 'rules: []\n  - id: x\n    scope: read-only\n'
  whole 1 "has no rules key" "$l" '# only a comment\n'
  whole 1 "lists no rule" "$l" 'rules:\n'

  whole 1 "empty refusal table" "$r" 'codes:\n'
  whole 1 "line 1 is not a known form" "$r" 'codes: [{code: ZZ}]\n'
  plant 1 "line " "$r" '  - name: ZZ\n'
  plant 1 "duplicate refusal code BED_STRAND" "$r" '  - code: BED_STRAND\n    exit_code: 4\n    status: planned\n'
  plant 1 "invalid exit_code for ZZ: '41'" "$r" "$row"'    exit_code: 41\n    status: planned\n'
  plant 1 "invalid exit_code for ZZ: '00'" "$r" "$row"'    exit_code: 00\n    status: planned\n'
  plant 1 "invalid exit_code for ZZ: '-'" "$r" "$row"'    status: planned\n'
  plant 1 "invalid status for ZZ: 'maybe'" "$r" "$row"'    exit_code: 4\n    status: maybe\n'
  plant 1 "ZZ repeats key status" "$r" "$row"'    exit_code: 4\n    status: planned\n    status: planned\n'
  plant 1 "no source file for format zz" "$r" '  - code: ZZ\n    format_or_kernel: zz\n    exit_code: 4\n    status: implemented\n'
  plant 1 "ZZ is not a string literal" "$r" "$row"'    exit_code: 4\n    status: implemented\n'
  plant 1 "code SAM_INVALID_TAG_X is not a string literal" "$r" '  - code: SAM_INVALID_TAG_X\n    format_or_kernel: sam\n    exit_code: 4\n    status: implemented\n'
  expect "empty --src" 1 "no source file for format sam under ''" --src ""
  expect "absent --src" 1 "no source file" --src "$TMP/absent"

  # Literals that count.
  rust 0 "$ok" 'const A: &str = "ZZ";'
  rust 0 "$ok" 'const A: &str = "BIO_ERR_ZZ";'
  rust 0 "$ok" 'write!(f, "BIO_ERR_ZZ: line {line}")'
  rust 0 "$ok" 'const A: &str = r#"ZZ"#;'
  rust 0 "$ok" 'const A: &str = r##"a "# // /* "##; const B: &[u8] = br"ZZ";'
  rust 0 "$ok" "fn f<'a>(x: &'a str) { m('\"', '\\'', b'\\\\', '{', \"ZZ\") }"
  rust 0 "$ok" "fn f() { m('é','\"', '\\\"', \"a // \\\" /*\", \"ZZ\") }"
  rust 0 "$ok" '/* a /* b */ c */ const A: &str = "ZZ"; // x'
  rust 0 "$ok" '#[derive(Debug)] #[doc = "test"] struct A; const B: &str = "ZZ";'
  rust 0 "$ok" '#[cfg(test)] mod t; const A: &str = "ZZ";'
  rust 0 "$ok" '#[cfg(test)] mod t { fn f() { if x { "}" } else { b } } } const A: &str = "ZZ";'
  rust 0 "$ok" '#[cfg(test)] const T: [u8; 2] = [1; 2]; const A: &str = "ZZ";'

  # Literals that do not count: other text, comments, test code.
  rest='const A: &str = "ZZ";'
  rust 1 "$no" 'const A: &str = "ZZ_LONGER"; const B: &str = "BIO_ERR_ZZ_LONGER: x";'
  rust 1 "$no" 'const A: &str = "ZZ is wide"; const B: &str = "ZZ: x"; const C: &str = "BIO_ERR_ZZ x";'
  rust 1 "$no" "// $rest"
  rust 1 "$no" "/* /* */ $rest */"
  rust 1 "$no" "const Q: char = '\"'; // $rest"
  rust 1 "$no" "const R: &str = r#\"a \"ZZ\" b\"#;"
  rust 1 "$no" "#[cfg(test)] mod t { $rest }"
  rust 1 "$no" "#[cfg(test)] mod t { const C: char = '}'; const B: u8 = b'}'; $rest }"
  rust 1 "$no" "#[cfg(test)] mod t { const R: &str = r#\"}\"#; /* } */ // }
    $rest }"
  rust 1 "$no" "#[cfg(test)] #[allow(dead_code)] mod t { $rest }"
  rust 1 "$no" "#[cfg(all(test, feature = \"x\"))] mod t { $rest }"
  rust 1 "$no" '#[test] fn f() { assert_eq!(x, "ZZ"); }'
  rust 1 "$no" '#[cfg(test)] const A: X = X { a: 1 }.with("ZZ");'
  rust 1 "$no" "#[cfg(test)] mod t { #[test] fn f() {} $rest }"
  rust 1 "$no" "#![cfg(test)] $rest"
  rust 1 "$no" '#[expect(x, reason = "ZZ")] struct A;'

  # Text that cannot be read to its end.
  rust 1 "!unterminated block comment" "$rest /* x"
  rust 1 "!unterminated string" "$rest \"x"
  rust 1 "!unterminated raw string" "$rest r#\"x\""
  rust 1 "!unterminated attribute or test item" "$rest #[cfg(test)] mod t {"

  printf 'self-test: %d/%d cases passed\n' "$PASSED" "$CASES"
  [ "$PASSED" -eq "$CASES" ]
}

main() {
  local dir="$CRATE/tables" src="$CRATE/src" rc=0
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --dir | --src)
        if [ "$#" -lt 2 ]; then usage >&2; exit 2; fi
        if [ "$1" = --dir ]; then dir=$2; else src=$2; fi
        shift 2 ;;
      --self-test) self_test; exit ;;
      -h | --help) usage; exit 0 ;;
      *) usage >&2; exit 2 ;;
    esac
  done
  check_dir "$dir" "$src" || rc=$?
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
  if [ "$FAILS" -ne 0 ]; then
    printf 'bio grammars: %d violation(s)\n' "$FAILS" >&2
    exit 1
  fi
  printf 'bio grammars: PASS\n'
}

main "$@"
