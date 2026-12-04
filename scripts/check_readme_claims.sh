#!/usr/bin/env bash
# README.md claims, checked against the tree. Bound by `contracts/readme-claims-v1.yaml`.
#
# Usage:
#   bash scripts/check_readme_claims.sh                     # all claims
#   bash scripts/check_readme_claims.sh --claim <name>      # one claim
#   bash scripts/check_readme_claims.sh --regen             # print the measured values
#   bash scripts/check_readme_claims.sh --self-test         # the case table
#
# Claims:
#   no_counts          → README.md states no count at all (FALSIFY-README-001). A count on
#                        the page is a second copy of a number the tree already holds; the
#                        crate, CLI-command, book-chapter, directory and cookbook counts were
#                        removed from the page and their five checks retired with them.
#   contract_count     → if the README authors a contract count or carries a generated
#                        CONTRACT_COUNT block, it must be true (FALSIFY-README-002). With
#                        neither, the claim is derived and the generator must be stable.
#   cookbook_link      → README.md mentions `apr-cookbook`
#   install_line       → the install line advertises no backend the default features lack

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
README="${README_PATH:-$REPO_ROOT/README.md}"   # README_PATH: a fixture, for --self-test
# G-11 (PMAT-1062): the README states no counts; `no_counts` enforces it. Should a contract
# count (or a generated CONTRACT_COUNT block) ever be authored, the comparison is a ratchet, not
# an equality: it may LAG the measured count (a row PR that adds a contract need not touch the
# page) but never OVERSTATE it (claimed > measured). --exact additionally refuses a lag.
EXACT="${README_EXACT:-0}"
compare_count() { # compare_count <falsify id> <name> <claimed> <measured> <what measured is>
  local fid=$1 name=$2 claimed=$3 measured=$4 what=$5
  if [[ "$claimed" -gt "$measured" ]]; then
    echo "FAIL $fid $name: README claims $claimed, $what has $measured — the README may lag, never overstate" >&2; return 1
  fi
  if [[ "$claimed" -lt "$measured" ]]; then
    if [[ "$EXACT" = 1 ]]; then echo "FAIL $fid $name: README claims $claimed, $what has $measured (--exact: the orchestrator docs commit regenerates counts)" >&2; return 1; fi
    echo "PASS $fid $name: $measured (README lags at $claimed; the orchestrator docs commit regenerates it)"; return 0
  fi
  echo "PASS $fid $name: $measured"
}


# The comparand resolver, and it is the ONLY one in this repository (threat
# model A2 / APR-RATCHET-D2-001 §4, docs/audits/threat-model-bse-03-ratchets.md).
# A guard that resolves its own comparand can be told to resolve HEAD; this one
# is shared with every baseline ratchet in the tree and its case table lives in
# scripts/check_baseline_ratchets.sh.
. "$REPO_ROOT/scripts/lib_baseline_ratchet.sh" || exit 1

# BSE-03 phase A (retired): the README states no contract count. The marker pair below is
# still recognised so that a stale block is caught, not silently ignored. They are INLINE (both on one line) because a marker on its own
# line ends a GFM table and opens an HTML block, and the count is stated inside
# README.md's metrics table.
CONTRACT_BLOCK_START='<!-- CONTRACT_COUNT_START -->'
CONTRACT_BLOCK_END='<!-- CONTRACT_COUNT_END -->'

if [[ ! -f "$README" ]]; then
  echo "error: $README not found" >&2
  exit 2
fi

# --- measurements (authoritative, from filesystem / live apr binary) ---

measured_contract_count() {
  # The count is a property of the WORKING TREE, measured with the one definition
  # of "a contract file" that `pv census` (ONT-001 ONT-1) and the lint walker
  # apply (contract_files_only). It used to be read out of the tracked
  # contracts/census.json, but since #3569 that file is a release-train snapshot
  # that no PR may edit, so it lags by design. A README generated from it would
  # lag the tree it describes, and FALSIFY-README-002 holds the block EQUAL to the
  # tree. CENSUS_JSON=<a fresh pv census> reads that census instead; `make
  # contracts` uses it to prove this listing and `pv census` still agree.
  local n
  if [ -n "${CENSUS_JSON:-}" ]; then
    [ -s "$CENSUS_JSON" ] || {
      printf 'FAIL contract_count: CENSUS_JSON=%s is missing or empty. The count is UNMEASURED, which is a failure, not a zero.\n' "$CENSUS_JSON" >&2
      return 1
    }
    n=$(jq -r '.n_files // empty' "$CENSUS_JSON" 2>/dev/null || true)
  else
    n=$(cd "$REPO_ROOT" && { find contracts -type f -name '*.yaml' 2>/dev/null || true; } | contract_files_only | grep -c .) || true
  fi
  case "$n" in
    '' | *[!0-9]*)
      printf 'FAIL contract_count: the contract count read %q, not a number\n' "$n" >&2
      return 1
      ;;
  esac
  [ "$n" -gt 0 ] || {
    printf 'FAIL contract_count: the contract count is 0. A zero count is a broken measurement, not a README to regenerate.\n' >&2
    return 1
  }
  printf '%s' "$n"
}

measured_cookbook_link_present() {
  # True if README mentions apr-cookbook anywhere (link, path, etc.)
  if grep -Fq "apr-cookbook" "$README"; then
    echo 1
  else
    echo 0
  fi
}

# --- claim extractors (read the README) ---

# EVERY contract count the README AUTHORS, one per line, deduplicated. The
# GENERATED block is stripped first, so what this returns is only what a human
# wrote by hand -- the two are judged by different rules (a generated number may
# not lag; an authored one may, G-11).
#
# This used to match only `**M** provable contracts` -- the bold table form --
# and then `head -1`. The README carried THREE different counts and the guard
# saw one of them: 1771 in the table (correct), 1158 at line 225 ("# 1158
# provable YAML contracts", wrong by 613) and 1767 at line 256 ("1767 contracts
# across inference, training..."). A drift detector that reads one of three
# claims reports claim discipline it is not providing.
#
# Now: any number immediately preceding "contract(s)", optionally through one
# qualifier word ("provable YAML contracts"), with markdown bold stripped.
contract_block_strip() {
  # README.md with every generated block REMOVED; what is left is authored prose
  sed -E "s|${CONTRACT_BLOCK_START}[^<]*${CONTRACT_BLOCK_END}||g" "$README"
}

contract_block_counts() {
  # the body of each generated block, one per line, deduplicated
  grep -oE "${CONTRACT_BLOCK_START}[^<]*${CONTRACT_BLOCK_END}" "$README" \
    | sed -E "s|${CONTRACT_BLOCK_START}||; s|${CONTRACT_BLOCK_END}||" \
    | sort -u
}

claimed_contract_counts() {
  contract_block_strip \
    | grep -oiE '[0-9]+\*{0,2}( +[a-z]+){0,2} +contracts?\b' \
    | grep -oE '^[0-9]+' \
    | sort -un
}

# --- check runners ---

# The measurement of ONE revision (BSE-03, D2 / APR-RATCHET-D2-001 §1): the
# count is a property of a TREE, read from the object store. The file on disk is
# never the comparand, and no literal anywhere carries the answer.
#
# `git archive <rev> -- contracts` is the pristine materialisation the normaliser
# names, taken as a tar STREAM rather than extracted to a scratch checkout: the
# count is a property of the listing, extracting 15 MB per revision twice a run
# buys nothing, and a stream cannot be contaminated by the working tree at all.
# ONE definition of "a contract file", the one `provable_contracts::lint`'s walker
# applies and `pv census` (ONT-001 ONT-1) counts: *.yaml, no dotfile, not the
# binding registry, not ONT-1's external-corpora declaration, not ONT-2b's Σ, and nothing under
# legacy/, pipelines/, publish-manifests/ or quarantine/ (kaizen/ counts, #5291). Reading a tar
# listing with a SECOND definition is how the README came to state 1841 while
# every gate measured 1790 — the on-disk reading, the two revisions and the
# README claim are now one instrument.
contract_files_only() {
  grep -E '\.yaml$' \
    | grep -Ev '(^|/)(legacy|pipelines|publish-manifests|quarantine)/' \
    | grep -Ev '(^|/)(binding\.yaml|binding\.yml|external-corpora\.yaml|ontology\.yaml)$' \
    | grep -Ev '(^|/)\.[^/]*$'
}

measure_contract_count_rev() { # measure_contract_count_rev <rev>
  local rev="$1" n=""
  n=$(git -C "$REPO_ROOT" archive --format=tar "$rev" -- contracts 2>/dev/null \
        | tar -tf - 2>/dev/null \
        | contract_files_only \
        | grep -c .) || true
  # 0 is a FAILED measurement, never a count. The preflight has already proved
  # the revision carries contracts/, so an empty listing means the instrument
  # broke -- and "0 violations over 0 files" is this fleet's signature defect.
  if [ -z "$n" ] || [ "$n" -eq 0 ]; then return 1; fi
  printf '%s\n' "$n"
}

# FALSIFY-README-002, BSE-03 phase A. The verdict is a function of
# (comparand SHA, merge SHA) and of the README's claim -- never of a number
# stored anywhere a pull request can rewrite.
#
#   * the count is GENERATED into a CONTRACT_COUNT block by
#     (retired generator), so a block that disagrees with the merge tree is
#     RED by EQUALITY: a generated number cannot legitimately lag;
#   * a number a human wrote outside the block keeps the G-11 ratchet (may lag,
#     may never overstate, --exact for the orchestrator docs commit);
#   * no block and no literal is GREEN only because the generator regenerates it
#     HERE, deterministically, with the bytes printed -- never because a claim
#     is absent (threat model P7);
#   * an unresolvable comparand is RED at PREFLIGHT, before the measurement it
#     would invalidate (P5).
check_contract_count() {
  local resolution mode ref base_sha merge_sha base_count merge_count disk delta
  local blocks literals block nblocks target base_short merge_short base_date p1 p2 pn

  # --- PREFLIGHT: the comparand, before a single file is counted ----------
  resolution=$(baseline_ratchet_resolve "$REPO_ROOT" "$BASELINE_RATCHET_BASE_REF" contracts)
  mode=${resolution%%$'\t'*}
  ref=${resolution##*$'\t'}
  case "$mode" in
    UNRESOLVABLE)
      { printf 'FAIL FALSIFY-README-002 contract_count: PREFLIGHT — cannot resolve the comparand ref <%s>, so the count is UNMEASURED against anything. That is not "no drift", and it is not degraded to comparing this branch against itself.\n' "$ref"
        printf '     In CI, before this guard runs:  %s\n' "$(baseline_ratchet_fetch_hint "$ref")"; } >&2
      return 1 ;;
    ABSENT|BOOTSTRAP)
      printf 'FAIL FALSIFY-README-002 contract_count: PREFLIGHT — <%s> carries no contracts/ tree, so there is no comparand to diff against. A missing comparand is not "no drift".\n' "$ref" >&2
      return 1 ;;
  esac
  base_sha=$(git -C "$REPO_ROOT" rev-parse --verify --quiet "${ref}^{commit}") || base_sha=""
  merge_sha=$(git -C "$REPO_ROOT" rev-parse --verify --quiet 'HEAD^{commit}') || merge_sha=""
  if [ -z "$base_sha" ] || [ -z "$merge_sha" ]; then
    printf 'FAIL FALSIFY-README-002 contract_count: PREFLIGHT — <%s> and HEAD did not both resolve to a commit (base=%q merge=%q).\n' "$ref" "$base_sha" "$merge_sha" >&2
    return 1
  fi

  # --- measurement: ONE instrument, TWO revisions ------------------------
  base_count=$(measure_contract_count_rev "$base_sha") || base_count=""
  merge_count=$(measure_contract_count_rev "$merge_sha") || merge_count=""   # RATCHET-MUTATION-POINT — the tree under test is measured from the OBJECT STORE, never read from a file on disk (the registered mutation of scripts/tests/ratchet_semantics_test.sh replaces exactly this line)
  if [ -z "$base_count" ] || [ -z "$merge_count" ]; then
    printf 'FAIL FALSIFY-README-002 contract_count: MEASUREMENT FAILED (base=%q merge=%q). A tree that could not be counted is a broken check, not a README drift; do not "fix" the README.\n' "$base_count" "$merge_count" >&2
    return 1
  fi
  disk=$(measured_contract_count)
  delta=$(( merge_count - base_count ))
  base_short=$(git -C "$REPO_ROOT" rev-parse --short "$base_sha" 2>/dev/null) || base_short="$base_sha"
  merge_short=$(git -C "$REPO_ROOT" rev-parse --short "$merge_sha" 2>/dev/null) || merge_short="$merge_sha"
  base_date=$(git -C "$REPO_ROOT" show -s --format=%cI "$base_sha" 2>/dev/null) || base_date="<no date>"

  printf 'FALSIFY-README-002 contract_count — D2 comparand diff (BSE-03): the verdict is a function of two REVISIONS and the README claim, of nothing else on disk\n'
  printf '  comparand   %-12s %s  %s\n' "$mode" "$base_short" "$base_date"
  printf '  merge       %-12s %s  (HEAD)\n' 'HEAD' "$merge_short"
  printf '  contracts   base=%s  merge=%s  delta=%s\n' "$base_count" "$merge_count" "$(printf '%+d' "$delta")"
  printf '  polarity    the verdict is about TRUTH, not DIRECTION: a count that FELL vs the comparand is an IMPROVEMENT, and a README stating the fallen count is GREEN. There is no lower bound and nothing to delete.\n'
  if [ "$BASELINE_RATCHET_BASE_REF" != "origin/main" ]; then
    printf '  OVERRIDDEN  comparand set via BASELINE_RATCHET_BASE_REF=%s — NOT a protected ref\n' "$BASELINE_RATCHET_BASE_REF"
  fi
  if [ "$disk" != "$merge_count" ]; then
    printf '  UNCOMMITTED the working tree holds %s contracts/*.yaml, the merge tree %s holds %s. A claim stating the WORKING tree is accepted HERE and re-verified against the merge tree in CI, whose checkout is pristine and where the two are equal by construction.\n' \
      "$disk" "$merge_short" "$merge_count"
  fi

  # Which tree the claim is judged against. Both candidates are TREES; neither
  # is a stored literal, and the working tree is only reachable when it actually
  # differs from the merge commit (never in CI).
  pick_target() { # pick_target <claimed>
    if [ "$disk" != "$merge_count" ] && [ "$1" = "$disk" ]; then printf '%s\n' "$disk"; else printf '%s\n' "$merge_count"; fi
  }

  # An authored literal keeps the G-11 ratchet; there must be at most one.
  check_contract_literals() { # check_contract_literals <literals>
    local lits="$1" nlit=0 tgt
    [ -n "$lits" ] || return 0
    nlit=$(printf '%s' "$lits" | grep -c .) || nlit=0
    if [ "$nlit" -gt 1 ]; then
      printf 'FAIL FALSIFY-README-002 contract_count: the README carries several different authored contract counts: %s — a drift the reader cannot resolve, whatever the tree says.\n' \
        "$(printf '%s' "$lits" | tr '\n' ' ')" >&2
      return 1
    fi
    tgt=$(pick_target "$lits")
    compare_count FALSIFY-README-002 contract_count "$lits" "$tgt" "the merge tree $merge_short (git archive <rev> -- contracts, *.yaml)"
  }

  blocks=$(contract_block_counts) || blocks=""
  literals=$(claimed_contract_counts) || literals=""

  if [ -n "$blocks" ]; then
    nblocks=$(printf '%s' "$blocks" | grep -c .) || nblocks=0
    if [ "$nblocks" -gt 1 ]; then
      printf 'FAIL FALSIFY-README-002 contract_count: the README carries several different CONTRACT_COUNT blocks: %s. One generator, one number.\n' \
        "$(printf '%s' "$blocks" | tr '\n' ' ')" >&2
      return 1
    fi
    block="$blocks"
    if ! printf '%s' "$block" | grep -qE '^[0-9]+$'; then
      printf 'FAIL FALSIFY-README-002 contract_count: the CONTRACT_COUNT block holds %q, which is not a number. It is generated: re-run the generator that wrote the block (the `make readme-sync` target was removed).\n' "$block" >&2
      return 1
    fi
    target=$(pick_target "$block")
    if [ "$block" != "$target" ]; then
      printf 'FAIL FALSIFY-README-002 contract_count: the CONTRACT_COUNT block states %s, the merge tree carries %s — the block is GENERATED, not authored, so this is an EQUALITY and not a ratchet (a generated number cannot legitimately lag). Re-generate the block (the `make readme-sync` target was removed)\n' \
        "$block" "$merge_count" >&2
      return 1
    fi
    check_contract_literals "$literals" || return 1
    printf 'PASS FALSIFY-README-002 contract_count: %s (CONTRACT_COUNT block; %s block(s) agree with the merge tree %s)\n' \
      "$block" "$nblocks" "$merge_short"
    return 0
  fi

  if [ -n "$literals" ]; then
    check_contract_literals "$literals" || return 1
    return 0
  fi

  # No block and no literal: the README states no contract count. The generator that
  # used to derive one (scripts/readme_sync.sh) is retired; the page carries no number
  # at all, and check_no_counts (FALSIFY-README-001) is what keeps it that way.
  printf 'PASS FALSIFY-README-002 contract_count: the README states no contract count (no count marker, no literal)\n'
}

check_cookbook_link() {
  local measured
  measured=$(measured_cookbook_link_present)
  if [[ "$measured" != "1" ]]; then
    echo "FAIL FALSIFY-README-004 cookbook_link: README does not mention apr-cookbook" >&2
    return 1
  fi
  echo "PASS FALSIFY-README-004 cookbook_link: present"
}

# FALSIFY-README-001: the README states no counts. A bold number (`**86**`,
# `**1,825**`) and a generated count block are the two forms the page used. The
# case table (--self-test) plants each form and requires RED, so an empty hit
# list here is a measurement and not a pattern that matches nothing.
# NOUNS mirrors scripts/check_readme_numeric_claims.sh; the two lists must stay equal.
NOUNS='workspace crates|workspace crate|crates|crate|directories|directory|provable contracts|provable contract|contracts|contract|CLI commands|CLI command|commands|command|chapters|chapter|worked examples|worked example|examples|example|recipes|recipe|rungs|rung|model rungs|model rung|subcommands|subcommand'
WRAP_OPEN='(\*\*\*|\*\*|\*|__|<[a-z]+>|`|_|\[)?'
WRAP_CLOSE='(\*\*\*|\*\*|\*|__|</[a-z]+>|`|_|\])?'
COUNT_RE="~?${WRAP_OPEN}[0-9][0-9,]*\+?${WRAP_CLOSE}(:[ ]|[ "$'\t'"-]|"$'\xc2\xa0'")(${WRAP_OPEN}[A-Za-z-]+${WRAP_CLOSE} ){0,2}${WRAP_OPEN}(${NOUNS})${WRAP_CLOSE}([^A-Za-z0-9]|$)|\|[ ]*${WRAP_OPEN}(${NOUNS})${WRAP_CLOSE}[ ]*\|[ ]*~?${WRAP_OPEN}[0-9]"
check_no_counts() {
  local hits
  [[ -f "$README" ]] || { echo "FAIL FALSIFY-README-001 no_counts: README.md is missing, so it cannot be checked for counts" >&2; return 1; }
  local rc=0
  hits=$(grep -niE "\*\*[0-9][0-9,]*\+?\*\*|__[0-9][0-9,]*\+?__|CONTRACT_COUNT_START|${COUNT_RE}" "$README") || rc=$?
  if [[ $rc -gt 1 ]]; then echo "FAIL FALSIFY-README-001 no_counts: README.md could not be read (grep rc=$rc)" >&2; return 1; fi
  if [[ -n "$hits" ]]; then
    echo "FAIL FALSIFY-README-001 no_counts: README.md states a count. Counts live in the tree, not on the page; remove:" >&2
    printf '%s\n' "$hits" | sed 's/^/       L/' >&2
    return 1
  fi
  echo "PASS FALSIFY-README-001 no_counts: README.md states no counts"
}

# --- dispatcher ---

mode="all"
claim=""
for arg in "$@"; do
  case "$arg" in
    --claim) mode="one" ;;
    --regen) mode="regen" ;;
    --exact) EXACT=1 ;;
    --self-test) mode="selftest" ;;
    no_counts|contract_count|cookbook_link|install_line) claim="$arg" ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

# FALSIFY-README-007: the install line may not advertise a backend the DEFAULT
# feature set does not compile in.
#
# README.md said `cargo install aprender  # CPU + wgpu (default)` for three
# releases while root Cargo.toml said `default = ["cli"]` and
# `cli = ["dep:apr-cli"]` -- no GPU backend of any kind. That sentence is why
# #2696 stayed invisible: a user who reads "wgpu (default)" and then passes
# --gpu has every reason to expect it to work, and the published binary silently
# ran on CPU at 15.7 tok/s. The defect was not only that --gpu was ignored, it
# was that the docs promised the backend that would have honoured it.
#
# Read from Cargo.toml, not from a remembered string, so it tracks the manifest
# instead of drifting beside it.
check_install_line() {
  local default_feats install_line backend bad=0
  default_feats=$(sed -n 's/^default = \[\(.*\)\]/\1/p' Cargo.toml | head -1 | tr -d '" ')
  install_line=$(grep -m1 '^cargo install aprender  *#' README.md || true)
  if [ -z "$install_line" ]; then
    echo "FAIL FALSIFY-README-007 install_line: no 'cargo install aprender  #' line found"
    return 1
  fi
  for backend in wgpu cuda gpu metal rocm; do
    case ",$default_feats," in *",$backend,"*) continue ;; esac
    # A NEGATION IS NOT A CLAIM. The honest replacement line reads
    # "no GPU backend is compiled in", which mentions GPU precisely in order to
    # deny it -- and the first version of this check flagged it, which would
    # have forced the docs to avoid the clearest available wording. Only an
    # affirmative mention counts, so a `no <backend>` / `without <backend>` /
    # `not <backend>` is skipped. Both directions are in the case table below.
    if grep -qiE "(no|not|without|never)[[:space:]]+$backend" <<< "$install_line" ; then
      continue
    fi
    if grep -qiE "(^|[^a-z])$backend([^a-z]|$)" <<< "$install_line" ; then
      printf 'FAIL FALSIFY-README-007 install_line: advertises %s, but default = [%s]\n' \
             "$backend" "$default_feats"
      printf '       %s\n' "$install_line"
      bad=1
    fi
  done
  [ "$bad" -eq 0 ] || return 1
  printf 'PASS FALSIFY-README-007 install_line: claims no backend absent from default = [%s]\n' "$default_feats"
}

case "$mode" in
  selftest)
    # Case table: an authored contract count is a ratchet (lag allowed, overstatement
    # RED; --exact for the orchestrator), and the no-counts check fires on every form.
    TD=$(mktemp -d "${TMPDIR:-/tmp}/readme-selftest.XXXXXX")
    safe_rm_scratch() { local victim=${1:-} must=${2:-}; [ -n "$victim" ] || return 0; [ -n "$must" ] || return 0; [ "$victim" != "/" ] || return 0
      case "$victim" in *"$must"*) if [ -n "$victim" ] && [ "$victim" != "/" ]; then rm -rf -- "$victim"; fi ;; *) return 0 ;; esac; }
    cleanup() { safe_rm_scratch "$TD" 'readme-selftest.'; }
    trap cleanup EXIT
    # The verdict compares the claim with the MERGE TREE (the object store), so the
    # fixture is built from that same instrument. One number, one instrument; the
    # tracked census is a release-train snapshot and its lag is reported by name.
    cc=$(measure_contract_count_rev HEAD) || { echo "FAIL self-test: cannot measure the contract count of HEAD" >&2; exit 1; }
    census_cc=$(jq -r '.n_files // empty' "$REPO_ROOT/contracts/census.json" 2>/dev/null) || census_cc=""
    if [ "$census_cc" != "$cc" ]; then
      printf 'info  contracts/census.json .n_files=%s, HEAD carries %s contract file(s): the train snapshot lags, as designed (make census on release/X.Y.Z)\n' "${census_cc:-<unreadable>}" "$cc"
    fi
    fx() { printf '# apr\n\n**%s** provable contracts.\n%s\n' "$1" "${2:-}" > "$TD/README.md"; }
    n=0; red=0
    row() { # row <want rc> <label> <claim> [<extra env>]
      local want=$1 label=$2 claim=$3 env=${4:-} rc=0
      n=$((n + 1))
      env README_PATH="$TD/README.md" $env bash "$0" --claim "$claim" >"$TD/out.$n" 2>&1 || rc=$?
      if [ "$rc" = "$want" ]; then printf 'ok    row %-2s rc=%s  %s\n' "$n" "$rc" "$label"
      else printf 'FAIL  row %-2s rc=%s (wanted %s)  %s\n' "$n" "$rc" "$want" "$label"; sed 's/^/        /' "$TD/out.$n"; red=1; fi
    }
    fx "$cc";             row 0 "authored count equals the measurement: PASS"                      contract_count
    fx "$cc";             row 0 "equal, --exact: PASS"                                             contract_count README_EXACT=1
    fx "$((cc - 1))";     row 0 "authored count lags by one: PASS, lag reported"                   contract_count
    grep -q 'lags at' "$TD/out.$n" || { printf 'FAIL  row %-2s the lag was not reported\n' "$n"; red=1; }
    fx "$((cc - 1))";     row 1 "lags by one under --exact (the orchestrator docs commit): RED"    contract_count README_EXACT=1
    fx "$((cc + 1))";     row 1 "README OVERSTATES the contract count by one: RED (the registered mutation)" contract_count
    fx "$cc" "and $((cc - 1)) contracts elsewhere"; row 1 "two different contract counts in one README: RED (self-contradiction)" contract_count
    # FALSIFY-README-001. Each form the page used to state a count in must be RED,
    # and ordinary prose with digits in it must stay GREEN.
    fxn() { printf '# apr\n\n%s\n' "$1" > "$TD/README.md"; }
    fxn 'A **bold** word, port 8080 and `aprender = "0.75"`.'
    row 0 "no count on the page (bold text and plain digits are not counts): PASS"      no_counts
    fxn '| Workspace crates | **86** workspace crates |'
    row 1 "a bold count in a table row: RED"                                            no_counts
    fxn 'has **1,825** worked examples'
    row 1 "a bold count with a thousands comma: RED"                                    no_counts
    fxn '<!-- CONTRACT_COUNT_START -->7<!-- CONTRACT_COUNT_END --> contracts'
    row 1 "a generated count block: RED"                                                no_counts
    fxn 'It ships 42 recipes.'
    row 1 "a plain count with a noun, no bold: RED"                                     no_counts
    # The PR path runs contract_count (a lag-allowed ratchet) AND no_counts. A lagging authored
    # count PASSES the first, so only the second keeps it off the page: pin both verdicts.
    fx "$((cc - 1))" "The stack ships $((cc - 1)) provable contracts."
    row 0 "lagging authored count: contract_count alone PASSES (why the PR path also runs no_counts)" contract_count
    row 1 "lagging authored count: no_counts is RED (the PR-path row)"                               no_counts
    planted_forms=(
      "Aprender has 1,400+ provable contracts."
      "an 86-crate monorepo"
      "a 104-subcommand CLI"
      "It has **1,400+** contracts."
      "It has 86 crate."
      "The repo has 86 monorepo crates."
      "86 Crates are in the tree."
      "It has 86 **crates**."
      "| Crates | 86 |"
      "Aprender has 86 different crates."
      "| Crates | ~86 |"
      "| Crates | \`86\` |"
      "<b>86</b> crates"
      "<strong>86</strong> crates"
      "86 _crates_"
      "86 \`crates\`"
      "\`86\` crates"
      "86 [crates](https://x.y)"
      "$(printf 'Aprender has 86\tcrates.')"
      "__86__ crates"
      "It has __1,400+__ contracts."
      "86 __crates__"
      "***86*** crates"
      "*86* crates"
      "<em>86</em> crates"
      "The stack has 86 pure-Rust crates."
      "86 Rust-based crates"
      "The stack has 86 **unique** crates."
      "86 <em>unique</em> crates"
      "The stack has 86: crates in it."
      "$(printf '86\xc2\xa0crates')"
    )
    for planted in "${planted_forms[@]}"; do
      fxn "$planted"
      row 1 "measured form: $planted"  no_counts
    done
    printf '%s/%s rows\n' "$((n - red))" "$n"
    [ "$red" = 0 ] || exit 1
    exit 0
    ;;
  regen)
    echo "contracts/ *.yaml:     $(measured_contract_count)"
    echo "apr-cookbook link:     $(measured_cookbook_link_present)"
    ;;
  one)
    case "$claim" in
      no_counts)         check_no_counts ;;
      contract_count)    check_contract_count ;;
      cookbook_link)     check_cookbook_link ;;
      install_line)      check_install_line ;;
      *) echo "--claim requires one of: no_counts, contract_count, cookbook_link, install_line" >&2; exit 2 ;;
    esac
    ;;
  all)
    fail=0
    check_no_counts         || fail=1
    check_contract_count    || fail=1
    check_cookbook_link     || fail=1
    check_install_line      || fail=1
    exit "$fail"
    ;;
esac
