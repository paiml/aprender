#!/usr/bin/env bash
# check_v079_row_ledger.sh — fail-closed validator & release-notes generator (#8978 I-01).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_LEDGER="$REPO_ROOT/docs/release/v0.79.0-row-ledger.tsv"
die() { printf 'check_v079_row_ledger: error: %s\n' "$*" >&2; exit 2; }

has_code_symbol() {
    [[ "$2" =~ ^[A-Za-z_][A-Za-z0-9_:-]{2,}$ ]] || return 1
    awk -v s="$2" '{ l=$0; out=""; while (length(l) > 0) { if (in_blk) { p=index(l,"*/"); if (!p) { l=""; break } l=substr(l,p+2); in_blk=0 } else { p=index(l,"/*"); if (!p) { out=out l; break } out=out substr(l,1,p-1); l=substr(l,p+2); in_blk=1 } } sub(/\/\/.*$/, "", out); sub(/#.*$/, "", out); if (out ~ ("(^|[^A-Za-z0-9_])" s "([^A-Za-z0-9_]|$)")) { f=1; exit 0 } } END { exit (f ? 0 : 1) }' "$1"
}

valid_text_receipt() {
    awk '{ l=tolower($0); if (l ~ /(^|[^[:alnum:]_])(fail|failed|failure|error|err)([^[:alnum:]_]|$)/ || l ~ /(^|[^[:alnum:]_])(exit_code|exit|rc|status_code)[[:space:]]*[:=][[:space:]]*-?[1-9]/) { bad=1; exit 1 } if ($0 ~ /^[[:space:]]*(MEASURED|PASS)([^[:alnum:]_]|$)/ || $0 ~ /:[[:space:]]*(MEASURED|PASS)[[:space:]]*$/) ok=1 } END { exit (!bad && ok ? 0 : 1) }' "$1"
}

check_ledger() {
    local tsv="$1" root="${2:-$REPO_ROOT}" lineno=0 rows=0 errs=0 line rest tab_only row_id row_key epic state pointer summary fpath sym
    local -A seen=()
    [ -f "$tsv" ] || { printf 'FAIL: ledger not found: %s\n' "$tsv" >&2; return 1; }
    fail() { printf 'FAIL line %d: %s\n' "$lineno" "$*" >&2; errs=$((errs + 1)); }
    while IFS= read -r line || [ -n "$line" ]; do
        lineno=$((lineno + 1)); line="${line%$'\r'}"; [ -z "$line" ] && continue
        tab_only="${line//[^$'\t']/}"
        [ "${#tab_only}" -eq 4 ] || { fail "expected 5 tab-separated columns"; continue; }
        rest="$line"
        row_id="${rest%%$'\t'*}"; rest="${rest#*$'\t'}"
        epic="${rest%%$'\t'*}"; rest="${rest#*$'\t'}"
        state="${rest%%$'\t'*}"; rest="${rest#*$'\t'}"
        pointer="${rest%%$'\t'*}"; summary="${rest#*$'\t'}"
        [ "$lineno" -eq 1 ] && [ "$row_id" = "row_id" ] && continue
        LC_ALL=C grep -qE '^[A-Za-z0-9._-]+$' <<<"$row_id" || { fail "invalid row_id $row_id"; continue; }
        rows=$((rows + 1)); row_key="${row_id^^}"
        [ -z "${seen[$row_key]:-}" ] || fail "duplicate row_id $row_id"
        seen["$row_key"]=1
        case "$state" in SPECIFIED|CODED|WIRED|IN-CI|MEASURED) ;; *) fail "($row_id) invalid state $state"; continue ;; esac
        [ -n "${pointer:-}" ] || { fail "($row_id) empty pointer"; continue; }
        case "$pointer" in *..*|/*) fail "($row_id) forbidden pointer $pointer"; continue ;; esac
        case "$state" in
            SPECIFIED)
                [ -f "$root/$pointer" ] && [ -s "$root/$pointer" ] || fail "($row_id) missing/empty file $pointer"
                ;;
            CODED)
                fpath="${pointer%%:*}"; sym=""; [ "$fpath" != "$pointer" ] && sym="${pointer#*:}"
                case "$fpath" in crates/*|scripts/*|contracts/*|.github/*|Makefile|Cargo.toml) ;; *) fail "($row_id) non-code CODED path $fpath"; continue ;; esac
                if [ ! -f "$root/$fpath" ] || [ ! -s "$root/$fpath" ]; then fail "($row_id) missing/empty file $fpath"
                elif [ -n "$sym" ] && ! has_code_symbol "$root/$fpath" "$sym"; then fail "($row_id) invalid CODED symbol $pointer"
                fi
                ;;
            WIRED|IN-CI)
                fpath="${pointer%%:*}"; sym="${pointer#*:}"
                if [ "$fpath" = "$pointer" ] || [ ! -f "$root/$fpath" ] || [ ! -s "$root/$fpath" ] || ! has_code_symbol "$root/$fpath" "$sym"; then
                    fail "($row_id) invalid $state pointer $pointer"
                fi
                ;;
            MEASURED)
                case "$pointer" in evidence/*) ;; *) fail "($row_id) MEASURED must be under evidence/: $pointer"; continue ;; esac
                if [ ! -f "$root/$pointer" ] || [ ! -s "$root/$pointer" ]; then fail "($row_id) missing/dir/empty receipt $pointer"
                elif [[ "$pointer" == *.json ]] && ! jq -e 'type == "object" and length > 0 and (.state == "MEASURED" or .verdict == "PASS" or .status == "PASS") and (.verdict != "FAIL") and (.status != "FAIL") and (.state != "NOT_MEASURED") and ([to_entries[] | select((.key | test("^(exit(_code)?|rc|status_code)$")) and (.value != 0))] | length == 0)' "$root/$pointer" >/dev/null 2>&1; then fail "($row_id) invalid/failed JSON receipt $pointer"
                elif [[ "$pointer" != *.json ]] && ! valid_text_receipt "$root/$pointer"; then fail "($row_id) invalid/failed text receipt $pointer"
                fi
                ;;
        esac
    done < "$tsv"
    [ "$rows" -gt 0 ] || { printf 'FAIL: anti-vacuity: 0 rows in %s\n' "$tsv" >&2; return 1; }
    [ "$errs" -eq 0 ] || return 1
    printf 'PASS: %s (%d rows verified)\n' "$tsv" "$rows"
}

render_notes() {
    local tsv="${1:-$DEFAULT_LEDGER}"
    check_ledger "$tsv" "$REPO_ROOT" >/dev/null
    printf '# v0.79.0 Release Notes (Generated from Row Ledger)\n\n## Measured & Verified Rows\n\n'
    awk -F'\t' 'NR>1 && $3=="MEASURED" { f=1; printf "- **%s** (%s): %s (`%s`)\n", $1, $2, $5, $4 } END { if (!f) print "- _None yet (all rows NOT_MEASURED at this snapshot)._" }' "$tsv"
    printf '\n## Not Yet Measured (NOT_MEASURED)\n\n'
    awk -F'\t' 'NR>1 && $3!="MEASURED" { printf "- **%s** (%s) [%s]: %s\n", $1, $2, $3, $5 }' "$tsv"
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td notes
    check_ledger "$DEFAULT_LEDGER" "$REPO_ROOT"
    mkdir -p "$work_base"; td="$(mktemp -d "${work_base}/ledger-selftest.XXXXXX")"; trap 'rm -rf -- "${td:-}"' RETURN
    must_fail() {
        local rc=0; printf 'row_id\tepic\tstate\tpointer\tsummary\n%b' "$2" > "$td/$1.tsv"
        check_ledger "$td/$1.tsv" "${3:-$REPO_ROOT}" 2>/dev/null || rc=$?
        [ "$rc" -ne 0 ] || die "self-test failed: $1 passed"
    }
    mkdir -p "$td/root/evidence" "$td/root/crates"
    : > "$td/root/crates/empty.rs"
    printf '"bogus"\n' > "$td/root/evidence/bogus.json"
    printf '{"verdict":"FAIL"}\n' > "$td/root/evidence/fail.json"
    printf '{"verdict":"PASS","exit_code":1}\n' > "$td/root/evidence/rc1.json"
    printf '{"state":"MEASURED","exit":1}\n' > "$td/root/evidence/exit1.json"
    printf 'PASS\nexit_code: 1\n' > "$td/root/evidence/rc1.txt"
    printf 'PASS\nexit=1\n' > "$td/root/evidence/exit1.txt"
    printf '/*\n plan_envelope \n*/\nfn other() {}\n' > "$td/root/crates/blk_comment.rs"
    printf 'BYPASS: 0 of 12 FAILED\n' > "$td/root/evidence/bypass.txt"
    printf 'FAILED 2 checks; PASS not reached\n' > "$td/root/evidence/notreached.txt"
    printf '// plan_envelope\nfn other() {}\n' > "$td/root/crates/comment_only.rs"
    printf 'fn other() {}  // plan_envelope\n' > "$td/root/crates/inline_comment.rs"
    must_fail bad_wired       'J-1\t#8637\tWIRED\tcrates/aprender-train-common/src/jetson_uma.rs:nonexistent_xyz\tbad\n'
    must_fail bad_coded       'J-1\t#8637\tCODED\tcrates/does_not_exist.rs\tbad\n'
    must_fail bad_meas        'J-1\t#8637\tMEASURED\tevidence/missing.json\tbad\n'
    must_fail bad_state       'J-1\t#8637\tSHIPPED\tcrates/aprender-train-common/src/jetson_uma.rs\tbad\n'
    must_fail empty           ''
    must_fail empty_ptr_tab   'J-1\t#8637\tCODED\t\tREADME.md\n'
    must_fail bad_traversal   'J-1\t#8637\tMEASURED\tevidence/../README.md\tbad\n'
    must_fail bad_dir         'J-1\t#8637\tMEASURED\tevidence/\tbad\n' "$td/root"
    must_fail bogus_json      'J-1\t#8637\tMEASURED\tevidence/bogus.json\tbad\n' "$td/root"
    must_fail fail_json       'J-1\t#8637\tMEASURED\tevidence/fail.json\tbad\n' "$td/root"
    must_fail rc1_json        'J-1\t#8637\tMEASURED\tevidence/rc1.json\tbad\n' "$td/root"
    must_fail exit1_json      'J-1\t#8637\tMEASURED\tevidence/exit1.json\tbad\n' "$td/root"
    must_fail rc1_txt         'J-1\t#8637\tMEASURED\tevidence/rc1.txt\tbad\n' "$td/root"
    must_fail exit1_txt       'J-1\t#8637\tMEASURED\tevidence/exit1.txt\tbad\n' "$td/root"
    must_fail bypass_txt      'J-1\t#8637\tMEASURED\tevidence/bypass.txt\tbad\n' "$td/root"
    must_fail notreached_txt  'J-1\t#8637\tMEASURED\tevidence/notreached.txt\tbad\n' "$td/root"
    must_fail empty_coded     'J-1\t#8637\tCODED\tcrates/empty.rs\tbad\n' "$td/root"
    must_fail comment_sym     'J-1\t#8637\tCODED\tcrates/comment_only.rs:plan_envelope\tbad\n' "$td/root"
    must_fail inline_sym      'J-1\t#8637\tCODED\tcrates/inline_comment.rs:plan_envelope\tbad\n' "$td/root"
    must_fail blk_sym         'J-1\t#8637\tCODED\tcrates/blk_comment.rs:plan_envelope\tbad\n' "$td/root"
    must_fail coded_docs      'J-1\t#8637\tCODED\tdocs/specifications/v0.79.0-speed-parity-spec.md\tbad\n'
    must_fail bad_wired_sub   'J-1\t#8637\tWIRED\tREADME.md:e\tbad\n'
    must_fail nbsp_rowid      'J-1\302\240\t#8637\tSPECIFIED\tdocs/specifications/v0.79.0-speed-parity-spec.md\tbad\n'
    must_fail dup_case        'X-1\t#8637\tCODED\tcrates/aprender-train-common/src/jetson_uma.rs\ta\nx-1\t#8637\tCODED\tcrates/aprender-train-common/src/jetson_uma.rs\tb\n'
    must_fail dup_trail_space 'X-1\t#8637\tCODED\tcrates/aprender-train-common/src/jetson_uma.rs\ta\nX-1 \t#8637\tCODED\tcrates/aprender-train-common/src/jetson_uma.rs\tb\n'
    notes="$(render_notes "$DEFAULT_LEDGER")"
    grep -qF 'Not Yet Measured (NOT_MEASURED)' <<<"$notes" || die "self-test failed: render_notes missing NOT_MEASURED"
    printf 'check_v079_row_ledger --self-test: PASS (26/26 + real ledger)\n'; exit 0
}

case "${1:-}" in
    -h|--help) printf 'Usage: %s [--self-test | --check <tsv> | --render-notes [tsv]]\n' "$0"; exit 2 ;;
    --self-test|"") self_test ;;
    --check) check_ledger "${2:?--check requires tsv path}" "$REPO_ROOT" ;;
    --render-notes) render_notes "${2:-$DEFAULT_LEDGER}" ;;
    *) die "unknown argument: $1" ;;
esac
