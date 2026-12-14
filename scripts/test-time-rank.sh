#!/usr/bin/env bash
# test-time-rank.sh — rank slowest testcases from JUnit XML files (BP-10, #8485).
# Usage: bash scripts/test-time-rank.sh JUNIT... | --self-test | --help
set -euo pipefail

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    printf 'usage: %s JUNIT... | --self-test | --help\n' "$(basename "$0")"; exit 0
fi
if [ "${1:-}" = "--self-test" ]; then
    exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/test-time-rank-test.sh"
fi
end_opts=0; if [ "${1:-}" = "--" ]; then shift; end_opts=1; fi
if [ "$#" -eq 0 ]; then printf 'not_measured: no junit files provided\n'; exit 2; fi

parse_junit() {
    awk '
BEGIN { RS = "<"; depth = 0; has_root = 0; root_closed = 0; in_ts = 0; in_cd = 0; in_cm = 0; first = 1 }
function die(m) { err = m; exit 1 }
function trim(s) { gsub(/^[ \t\r\n]+|[ \t\r\n]+$/, "", s); return s }
function parse_attrs(tag, a,    i, n, k, q, s, p) {
    split("", a); n = length(tag); i = 1
    while (i <= n && substr(tag, i, 1) != " ") i++
    while (i <= n) {
        if (substr(tag, i, 1) != " ") die("attr")
        while (i <= n && substr(tag, i, 1) == " ") i++
        if (i > n) break
        s = substr(tag, i); if (!match(s, /^[A-Za-z_:][A-Za-z0-9_.:-]*[ ]*=[ ]*/)) die("attr")
        k = substr(s, 1, RLENGTH); sub(/[ ]*=[ ]*$/, "", k)
        i += RLENGTH; q = substr(tag, i, 1); if (q != "\"" && q != "\047") die("attr")
        i++; s = substr(tag, i); p = index(s, q); if (!p) die("attr")
        if (!(k in a)) a[k] = substr(s, 1, p - 1)
        i += p
    }
}
function find_gt(s,    i, n, c, q) {
    q = ""; n = length(s)
    for (i = 1; i <= n; i++) {
        c = substr(s, i, 1)
        if (q != "") { if (c == q) q = "" }
        else if (c == "\"" || c == "\047") q = c
        else if (c == ">") return i
    }
    return 0
}
{
    rec = $0
    if (first) { first = 0; sub(/^\xef\xbb\xbf/, "", rec); if (trim(rec) != "") die("non-xml"); next }
    if (in_cd) { p = index(rec, "]]>"); if (!p) next; in_cd = 0; if (!depth && trim(substr(rec, p + 3)) != "") die("trail"); next }
    if (in_cm) { p = index(rec, "-->"); if (!p) next; in_cm = 0; if (!depth && trim(substr(rec, p + 3)) != "") die("trail"); next }
    if (substr(rec, 1, 8) == "![CDATA[") { if (!depth) die("cdata"); if (!index(rec, "]]>")) in_cd = 1; next }
    if (substr(rec, 1, 3) == "!--") { p = index(rec, "-->"); if (!p) { in_cm = 1; next }; if (!depth && trim(substr(rec, p + 3)) != "") die("trail"); next }
    if (substr(rec, 1, 1) == "?") { p = index(rec, "?>"); if (!p) die("pi"); if (!depth && trim(substr(rec, p + 2)) != "") die("trail"); next }
    if (root_closed) die("trailing")
    gt = find_gt(rec); if (!gt) die("unclosed")
    tag = substr(rec, 1, gt - 1); tail = substr(rec, gt + 1)
    gsub(/[\r\n\t]+/, " ", tag); tag = trim(tag); if (tag == "") die("empty")
    if (substr(tag, 1, 1) == "/") {
        tn = substr(tag, 2)
        if (tn !~ /^[A-Za-z_][A-Za-z0-9_.:-]*$/ || !depth || stack[depth] != tn) die("close")
        if (tn == "testsuite") in_ts--
        depth--; if (!depth) { root_closed = 1; if (trim(tail) != "") die("trail") }
        next
    }
    sc = (substr(tag, length(tag), 1) == "/"); if (sc) tag = trim(substr(tag, 1, length(tag) - 1))
    tn = tag; sub(/[ \t].*$/, "", tn); if (tn !~ /^[A-Za-z_][A-Za-z0-9_.:-]*$/) die("tag")
    if (!depth) { if (tn != "testsuites" && tn != "testsuite") die("root"); has_root = 1 }
    if (tn == "testsuite") {
        parse_attrs(tag, a); cur_s = ("name" in a ? a["name"] : "")
        if (!sc) { in_ts++; sstack[depth + 1] = cur_s }
    } else if (tn == "testcase") {
        if (in_ts <= 0) die("outside")
        parse_attrs(tag, a)
        tcn = ("name" in a ? a["name"] : ""); if (tcn == "") die("name")
        tcc = ("classname" in a ? a["classname"] : "")
        if ("time" in a) {
            tct = a["time"]
            if (tct !~ /^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/) die("time")
        } else tct = "0"
        sn = ""; for (k = depth; k >= 1; k--) if (stack[k] == "testsuite" && sstack[k] != "") { sn = sstack[k]; break }
        if (sn == "") sn = (tcc != "" ? tcc : "unknown")
        gsub(/\t/, " ", sn); gsub(/\t/, " ", tcn); printf "%.9f\t%s\t%s\n", tct + 0, sn, tcn
    }
    if (!sc) stack[++depth] = tn
    else if (!depth) { root_closed = 1; if (trim(tail) != "") die("trail") }
}
END { if (err != "" || in_cd || in_cm || depth || !has_root) exit 1 }
' < "$1"
}

tmp_rows="$(mktemp)"
trap 'rm -f "${tmp_rows:-}"' EXIT
for f in "$@"; do
    if [ "$end_opts" -eq 0 ]; then case "$f" in -*) printf 'not_measured: unexpected option %s\n' "$f"; exit 2 ;; esac; fi
    if [ ! -f "$f" ] || [ ! -r "$f" ]; then printf 'not_measured: %s (missing)\n' "$f"; exit 2; fi
    if [ ! -s "$f" ]; then printf 'not_measured: %s (empty)\n' "$f"; exit 2; fi
    if ! parse_junit "$f" >> "$tmp_rows"; then printf 'not_measured: %s (malformed)\n' "$f"; exit 2; fi
done

LC_ALL=C sort -t$'\t' -k1,1nr -k2,2 -k3,3 "$tmp_rows" | awk -F'\t' '
BEGIN { print "rank\tseconds\tsuite\tname"; tot = 0; top20 = 0; cnt = 0 }
{ cnt++; t = $1 + 0; tot += t; if (cnt <= 20) top20 += t; if (cnt <= 50) printf "%d\t%.3f\t%s\t%s\n", cnt, t, $2, $3 }
END {
    pct = (tot > 0 ? (top20 * 100.0 / tot) : 0.0)
    printf "executed_count: %d\ntotal_seconds: %.3f\ntop20_seconds: %.3f\ntop20_share_pct: %.2f%%\n", cnt, tot, top20, pct
}'
