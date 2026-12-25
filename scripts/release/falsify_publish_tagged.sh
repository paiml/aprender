#!/usr/bin/env bash
# falsify_publish_tagged.sh -- case table for scripts/release/publish_tagged.sh (aprender#6886)
#   bash scripts/release/falsify_publish_tagged.sh             # exit 0 = every row held
#   bash scripts/release/falsify_publish_tagged.sh --mutants   # exit 0 = every mutant caught
# Real git, no network: a throwaway bare "origin" with a tagged commit and a nightly-evidence branch, and a
# clone the script runs in. The publish command is a stub that records what it was handed. Nothing real is touched.
# It also holds the full-run check of the hand way, `make publish`: the Makefile's own recipe with cargo stubbed.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 2
SRC="${PUB_TAGGED_SRC:-$HERE/publish_tagged.sh}"
MK="${PUB_TAGGED_MAKEFILE:-$HERE/../../Makefile}"
if [ "${1:-}" = --mutants ]; then
  M=$(mktemp -d) || exit 2; trap 'rm -rf -- "${M:?}"' EXIT; miss=0
  mut() { sed "$2" "$HERE/publish_tagged.sh" > "$M/m.sh"; cmp -s "$HERE/publish_tagged.sh" "$M/m.sh" && { echo "MUTANT $1 did not apply"; miss=$((miss+1)); return; }
    PUB_TAGGED_SRC="$M/m.sh" bash "$0" > /dev/null 2>&1 && { echo "MUTANT $1 SURVIVED"; miss=$((miss+1)); }; }
  # the script calls sha_checks.sh beside itself; CONTROL: an unchanged copy there must pass, or nothing below counts
  cp "$HERE/sha_checks.sh" "$HERE/publish_tagged.sh" "$MK" "$M/" || exit 2
  PUB_TAGGED_SRC="$M/publish_tagged.sh" PUB_TAGGED_MAKEFILE="$M/Makefile" bash "$0" > /dev/null 2>&1 || { echo "CONTROL: the unchanged copy fails the table"; exit 1; }
  mutm() { sed "$2" "$MK" > "$M/Makefile"; cmp -s "$MK" "$M/Makefile" && { echo "MUTANT $1 did not apply"; miss=$((miss+1)); return; }
    PUB_TAGGED_MAKEFILE="$M/Makefile" bash "$0" > /dev/null 2>&1 && { echo "MUTANT $1 SURVIVED"; miss=$((miss+1)); }; }
  mutm make-publish-check-dropped '/^\t\tbash scripts\/release\/sha_checks\.sh --full/d'
  mutm make-publish-dirty-tree-allowed '/^\t\tst=\$\$(git status --porcelain /d'
  mutm make-publish-hidden-files-pass 's/ --untracked-files=normal//'
  mut full-run-check-dropped 's/^  bash "\$HERE\/sha_checks.sh" --full "\$SHA" || die.*$/  :/'
  mut full-run-asked-of-head 's/^  bash "\$HERE\/sha_checks.sh" --full "\$SHA" || die/  bash "$HERE\/sha_checks.sh" --full "$(git rev-parse HEAD)" || die/'
  mut full-run-after-checkout '/^  bash "\$HERE\/sha_checks.sh" --full/{h;d;};/^  git checkout -q --detach "\$SHA"/{G;}'
  mut dirty-tree-allowed 's/^  \[ -z "\$(git status --porcelain .*$/  :/'
  mut hidden-files-pass 's/ --untracked-files=normal//'
  mut tag-fetch-forced 's|"refs/tags/\$T:refs/tags/\$T" \|\| die|"+refs/tags/$T:refs/tags/$T" \|\| die|'
  mut crux-wait-skipped 's/^  \$CRUX_WAIT .*$/  :/'
  mut wait-tries-zeroed 's/^  WAIT_TRIES="\${PUB_TAGGED_WAIT_TRIES:-30}"$/  WAIT_TRIES=0/'
  mut no-checkout 's/^  git checkout -q --detach "\$SHA" || die.*$/  :/'
  mut cert-unchecked 's/^  \[ -s "evidence\/crux\/\$V\/prompt-certification\.json" \] || die.*$/  :/'
  mut dry-run-ignored 's/^  if \[ "\$DRY" = 1 \]; then$/  if false; then/'
  mut crux-dir-not-handed 's/^  export MODEL_LADDER_CRUX_DIR="\$C" /  export /'
  mut cert-not-handed 's/ CRUX_CERT="\$PWD\/evidence\/crux\/\$V\/prompt-certification\.json"$//'
  mut publish-red-swallowed 's/^  \$PUBLISH || die.*$/  $PUBLISH || :/'
  mut publish-skipped 's/^  \$PUBLISH || die.*$/  :/'
  mut scratch-left-behind "s/^  trap 'rm -rf -- .*$/  :/"
  [ "$miss" = 0 ] && { echo "all mutants caught"; exit 0; }; exit 1
fi
[ -f "$SRC" ] || { echo "FAIL publish_tagged.sh missing at $SRC"; exit 1; }
T=$(mktemp -d) || exit 2; trap 'rm -rf -- "${T:?}"' EXIT
G() { git -c user.name=t -c user.email=t@example.invalid -c init.defaultBranch=main -c advice.detachedHead=false "$@"; }
FXV=1.2.3
# bundle DIR SHA VERSION STATE -> writes DIR/models-crux/<SHA>/, checksummed.
bundle() {
  local d="$1/models-crux/$2"; mkdir -p "$d"
  echo '{"host":"lambda"}' > "$d/lambda-gpu.json"; echo '{"host":"gx10"}' > "$d/gx10-gpu.json"
  printf 'commit=%s\nsha9=%s\nversion=%s\nmeasure=crux\nt1_rc=0\nstate=%s\n' "$2" "${2:0:9}" "$3" "$4" > "$d/verdict"
  (cd "$d" && sha256sum gx10-gpu.json lambda-gpu.json verdict > SHA256SUMS)
}
# seed DIR: a bare origin with main (two commits; the first is tagged v1.2.3) and nightly-evidence, and a clone.
#   env: NOTAG NOCERT NOBUNDLE OTHERBUNDLE RELABEL BVERSION BSTATE TAMPER UNCOVERED VERDICTPREFIX
#   INCLONE (as release.yml runs it, FROM the clone): main carries the script and the real sha_checks.sh, and the
#   tagged commit's own sha_checks.sh says yes to anything, so a question asked after the checkout would pass.
seed() {
  local r="$1" sha
  mkdir -p "$r/seed" && G init -q --bare "$r/origin.git" && G init -q "$r/seed" || return 1
  ( cd "$r/seed" || exit 1
    mkdir -p "evidence/crux/$FXV"; echo tagged > marker; echo keep > "evidence/crux/$FXV/.keep"
    [ -n "${NOCERT:-}" ] || echo '{"cert":1}' > "evidence/crux/$FXV/prompt-certification.json"
    if [ -n "${INCLONE:-}" ]; then mkdir -p scripts/release; echo 'exit 0' > scripts/release/sha_checks.sh; fi
    G add -A && G commit -q -m tagged || exit 1
    sha=$(git rev-parse HEAD)
    [ -n "${NOTAG:-}" ] || G tag -a "v$FXV" -m "v$FXV" "$sha"
    echo later > marker
    if [ -n "${INCLONE:-}" ]; then
      cp "$SRC" scripts/release/publish_tagged.sh && cp "$HERE/sha_checks.sh" scripts/release/sha_checks.sh && G add scripts || exit 1
    fi
    G commit -q -am later || exit 1
    G checkout -q --orphan nightly-evidence && G rm -r -f -q . && mkdir -p models-crux || exit 1
    [ -n "${NOBUNDLE:-}" ] || bundle "$PWD" "$sha" "${BVERSION:-$FXV}" "${BSTATE:-green}"
    [ -z "${OTHERBUNDLE:-}" ] || bundle "$PWD" "$OTHERBUNDLE" "$FXV" green
    if [ -n "${RELABEL:-}" ]; then   # another commit's bundle under this sha's path: the path is right, the verdict is not
      bundle "$PWD" "$RELABEL" "$FXV" green; rm -rf -- "models-crux/${sha:?}"; mv "models-crux/$RELABEL" "models-crux/$sha"; fi
    [ -z "${TAMPER:-}" ] || echo '{"host":"other"}' > "models-crux/$sha/lambda-gpu.json"
    [ -z "${UNCOVERED:-}" ] || echo '{"host":"extra"}' > "models-crux/$sha/extra-gpu.json"
    if [ -n "${VERDICTPREFIX:-}" ]; then   # "state=green" only inside a longer line, checksummed honestly
      sed -i 's/^state=green$/prev_state=green\nstate=red/' "models-crux/$sha/verdict"
      (cd "models-crux/$sha" && sha256sum gx10-gpu.json lambda-gpu.json verdict > SHA256SUMS); fi
    echo keep > models-crux/.keep; G add -A && G commit -q -m evidence || exit 1
    G push -q "$r/origin.git" main nightly-evidence --tags ) || return 1
  G clone -q "$r/origin.git" "$r/clone" || return 1
}
fails=0; n=0
row() { # name want_rc want_out_regex want_calls(0|1) dry
  local name=$1 wrc=$2 want=$3 wcalls=$4 dry=$5 r rc tagsha refs0 refs1
  n=$((n+1)); r="$T/$n"; mkdir -p "$r/tmp"
  seed "$r" > "$r/seed.log" 2>&1 || { echo "FAIL $name: fixture did not build: $(tail -n 1 "$r/seed.log")"; fails=$((fails+1)); return; }
  tagsha=$(git -C "$r/origin.git" rev-parse --verify --quiet "refs/tags/v$FXV^{commit}" 2>/dev/null) || tagsha=none
  [ -z "${DIRTY:-}" ] || echo x > "$r/clone/untracked"
  [ -z "${HIDE:-}" ] || git -C "$r/clone" config status.showUntrackedFiles no
  [ -z "${LOCALTAG:-}" ] || G -C "$r/clone" tag -f -a "v$FXV" -m moved origin/main > /dev/null 2>&1
  refs0=$(git -C "$r/origin.git" for-each-ref | sort)
  cat > "$r/publish" <<STUB
#!/usr/bin/env bash
{ echo "head=\$(git rev-parse HEAD)"; echo "marker=\$(cat marker)"; echo "cert=\${CRUX_CERT:-}"; [ -s "\${CRUX_CERT:-/nonexistent}" ] && echo cert_readable=1
  echo "crux_commit=\$(sed -n 's/^commit=//p' "\${MODEL_LADDER_CRUX_DIR:-/nonexistent}/verdict" 2>/dev/null)"; } > "$r/calls"
exit ${PUBRC:-0}
STUB
  chmod +x "$r/publish"
  mkdir -p "$r/bin"
  if [ -n "${DELAYED:-}" ]; then
    G clone -q -b nightly-evidence "$r/origin.git" "$r/prod" >> "$r/seed.log" 2>&1 || { echo "FAIL $name: producer clone failed"; fails=$((fails+1)); return; }
    printf '%s\n%s\n%s\n%s\n%s\n' "$r" "$tagsha" "$FXV" "${DELAYED_AT:-1}" "${DELAYED_STATE:-green}" > "$r/sleep.env"
    cat > "$r/bin/sleep" <<'SLEEPSTUB'
#!/usr/bin/env bash
{ read -r r; read -r sha; read -r fxv; read -r at; read -r st; } < "${0%/*}/../sleep.env"
[ -e "$r/pushed" ] && exit 0
cur=$(cat "$r/polls" 2>/dev/null) || cur=0
if [ "$cur" -ge "$at" ]; then
  : > "$r/pushed"
  (
    # bashrs disable-line=SEC010
    cd "$r/prod" || exit 1
    # bashrs disable-line=SEC010
    mkdir -p "models-crux/$sha"
    echo '{"host":"lambda"}' > "models-crux/$sha/lambda-gpu.json"
    echo '{"host":"gx10"}' > "models-crux/$sha/gx10-gpu.json"
    printf 'commit=%s\nsha9=%s\nversion=%s\nmeasure=crux\nt1_rc=0\nstate=%s\n' "$sha" "${sha:0:9}" "$fxv" "$st" > "models-crux/$sha/verdict"
    # bashrs disable-line=SEC010
    (cd "models-crux/$sha" && sha256sum gx10-gpu.json lambda-gpu.json verdict > SHA256SUMS)
    git -c user.name=t -c user.email=t@example.invalid add -A && git -c user.name=t -c user.email=t@example.invalid commit -q -m delayed && git push -q origin nightly-evidence
  ) >> "$r/seed.log" 2>&1
else
  echo "$(( cur + 1 ))" > "$r/polls"
fi
exit 0
SLEEPSTUB
    chmod +x "$r/bin/sleep"
    echo 1 > "$r/polls"
  fi
  local run=$SRC full="${FULLRUN-schedule}" fake=""   # FAKE_FULL_RUN: the runs exist for the tag commit and no other
  [ -z "${INCLONE:-}" ] || run="$r/clone/scripts/release/publish_tagged.sh"
  [ "$full" = unreadable ] || fake="@sha=$tagsha;$full"
  # bashrs disable-next-line=SEC010
  ( cd "$r/clone" && PATH="$r/bin:$PATH" GH="$HERE/fake_gh_full_run.sh" FAKE_FULL_RUN="$fake" PUB_TAGGED_PUBLISH="$r/publish" PUB_TAGGED_TMP="$r/tmp" PUB_TAGGED_CRUX_WAIT="${CRUXWAIT:-bash $HERE/crux_bundle_wait.sh}" PUB_TAGGED_WAIT_TRIES="${WAITTRIES-0}" PUB_TAGGED_POLL="${WAITPOLL-0}" bash "$run" "${VERARG-$FXV}" "$dry" ) > "$r/out" 2>&1; rc=$?
  [ -z "${DBG:-}" ] || cat "$r/out"
  refs1=$(git -C "$r/origin.git" for-each-ref | sort)
  [ "$rc" = "$wrc" ] || { echo "FAIL $name: rc=$rc want $wrc: $(tail -n 1 "$r/out")"; fails=$((fails+1)); return; }
  grep -q -E -e "$want" "$r/out" || { echo "FAIL $name: output lacks /$want/: $(tail -n 1 "$r/out")"; fails=$((fails+1)); return; }
  if [ -n "${DELAYED:-}" ]; then
    refs0_non_ev=$(printf '%s\n' "$refs0" | grep -v 'refs/heads/nightly-evidence$' || true)
    refs1_non_ev=$(printf '%s\n' "$refs1" | grep -v 'refs/heads/nightly-evidence$' || true)
    [ "$refs0_non_ev" = "$refs1_non_ev" ] || { echo "FAIL $name: a non-evidence ref on origin changed"; fails=$((fails+1)); return; }
  else
    [ "$refs0" = "$refs1" ] || { echo "FAIL $name: a ref on origin changed"; fails=$((fails+1)); return; }
  fi
  [ -z "$(ls -A "$r/tmp")" ] || { echo "FAIL $name: scratch dir left behind"; fails=$((fails+1)); return; }
  if [ "$wcalls" = 0 ]; then
    [ ! -e "$r/calls" ] || { echo "FAIL $name: publish was called"; fails=$((fails+1)); return; }
  else
    grep -q -F -x -e "head=$tagsha" "$r/calls" && grep -q -F -x -e "marker=tagged" "$r/calls" \
      && grep -q -F -x -e "crux_commit=$tagsha" "$r/calls" && grep -q -F -x -e "cert_readable=1" "$r/calls" \
      && grep -q -E -e "^cert=/.*/evidence/crux/$FXV/prompt-certification\.json$" "$r/calls" \
      || { echo "FAIL $name: publish was not handed the tag commit and its receipts: $(tr '\n' ' ' < "$r/calls" 2>/dev/null)"; fails=$((fails+1)); return; }
  fi
  echo "ok   $name"
}
OTHER=3333333333333333333333333333333333333333
row green_publishes_the_tag_commit                   0 'PUBLISHED v1\.2\.3 at [0-9a-f]{40}' 1 0
PUBRC=1 row publish_refusal_is_red                   1 'STOP publish refused or failed' 1 0
row dry_run_uploads_nothing                          0 'WOULD publish v1\.2\.3' 0 1
VERARG=1.2 row bad_version_refuses                   2 'STOP bad version' 0 0
VERARG='' row no_version_refuses                     2 'STOP bad version' 0 0
NOTAG=1 row untagged_version_refuses                 1 'STOP tag v1\.2\.3 is not on origin' 0 0
LOCALTAG=1 row local_tag_elsewhere_refuses           1 'STOP tag v1\.2\.3 is not on origin \(or differs' 0 0
DIRTY=1 row dirty_tree_refuses                       1 'STOP the tree is not clean' 0 0
DIRTY=1 HIDE=1 row dirty_tree_refuses_with_untracked_files_hidden 1 'STOP the tree is not clean' 0 0
NOBUNDLE=1 row no_bundle_refuses                     1 'STOP no CRUX bundle for [0-9a-f]{40}' 0 0
NOBUNDLE=1 OTHERBUNDLE=$OTHER row bundle_of_another_commit_refuses 1 'STOP no CRUX bundle for [0-9a-f]{40}' 0 0
RELABEL=$OTHER row relabelled_bundle_refuses         1 "verdict has no line 'commit=" 0 0
BVERSION=1.2.2 row bundle_of_another_version_refuses 1 "verdict has no line 'version=1\.2\.3'" 0 0
BSTATE=red row red_verdict_refuses                   1 "verdict has no line 'state=green'" 0 0
VERDICTPREFIX=1 row green_as_substring_refuses       1 "verdict has no line 'state=green'" 0 0
TAMPER=1 row tampered_receipt_refuses                1 'SHA256SUMS does not hold' 0 0
UNCOVERED=1 row uncovered_receipt_refuses            1 'extra-gpu\.json is not covered by SHA256SUMS' 0 0
NOCERT=1 row no_committed_cert_refuses               1 'carries no evidence/crux/1\.2\.3/prompt-certification\.json' 0 0
NOBUNDLE=1 DELAYED=1 DELAYED_AT=2 WAITTRIES=3 WAITPOLL=1 row delayed_bundle_arriving_on_poll_publishes 0 'PUBLISHED v1\.2\.3 at [0-9a-f]{40}' 1 0
NOBUNDLE=1 DELAYED=1 DELAYED_AT=2 DELAYED_STATE=red WAITTRIES=3 WAITPOLL=1 row delayed_red_bundle_refuses 1 "verdict has no line 'state=green'" 0 0
NOBUNDLE=1 WAITTRIES=2 WAITPOLL=0 row wait_budget_exhausted_refuses 1 'no CRUX bundle for [0-9a-f]{40} on nightly-evidence after 2 poll\(s\)' 0 0
# a green FULL run of ci.yml on the tag commit, or nothing is checked out and nothing published
FULLRUN=push row quick_push_run_only_refuses        1 'only quick runs \(push\)' 0 0
FULLRUN=push row dry_run_without_a_full_run_refuses 1 'STOP no green full CI run on v1\.2\.3' 0 1
FULLRUN='schedule x86-main=SKIPPED' row full_run_with_a_skipped_job_refuses 1 'x86-main COMPLETED SKIPPED' 0 0
FULLRUN=unreadable row unreadable_full_run_refuses  1 'not measured' 0 0
INCLONE=1 row run_from_the_clone_publishes          0 'PUBLISHED v1\.2\.3 at [0-9a-f]{40}' 1 0
INCLONE=1 FULLRUN=push row released_commits_helper_is_not_asked 1 'STOP no green full CI run' 0 0
# `make publish` by hand, in a throwaway repo: cargo and python3 (the crate list) are stubs that upload nothing.
mkrow() { # name want_out_regex want_cargo(none|upload|dry); env: FULLRUN DIRTY DRYRUN
  local name=$1 want=$2 cargo=$3 r got=none sha
  n=$((n+1)); r="$T/$n"; mkdir -p "$r/repo/scripts/release" "$r/bin"
  printf '#!/usr/bin/env bash\nprintf "demo\\t0.0.0\\t%%s/Cargo.toml\\t%%s\\n" "$PWD" "$PWD"\n' > "$r/bin/python3"
  printf '#!/usr/bin/env bash\necho "$*" >> %q\ncase " $* " in *" --dry-run "*) exit 0 ;; esac\nexit 1\n' "$r/cargo-calls" > "$r/bin/cargo"
  chmod +x "$r/bin/python3" "$r/bin/cargo"
  { cp "$MK" "$r/repo/Makefile" && cp "$HERE/sha_checks.sh" "$r/repo/scripts/release/" && G init -q "$r/repo" \
    && G -C "$r/repo" add -A && G -C "$r/repo" commit -q -m x; } > "$r/seed.log" 2>&1 || { echo "FAIL $name: fixture did not build"; fails=$((fails+1)); return; }
  sha=$(git -C "$r/repo" rev-parse HEAD)
  [ -z "${DIRTY:-}" ] || echo x > "$r/repo/untracked"
  [ -z "${HIDE:-}" ] || git -C "$r/repo" config status.showUntrackedFiles no
  # bashrs disable-next-line=SEC010
  (cd "$r/repo" && PATH="$r/bin:$PATH" GH="$HERE/fake_gh_full_run.sh" FAKE_FULL_RUN="@sha=$sha;${FULLRUN-schedule}" \
    PUBLISH_DRY_RUN="${DRYRUN:-}" MAKEFLAGS='' make --no-print-directory -f Makefile publish CRATE=demo) > "$r/out" 2>&1
  [ ! -s "$r/cargo-calls" ] || got=upload
  ! grep -q -e '--dry-run' "$r/cargo-calls" 2>/dev/null || got=dry
  [ "$got" = "$cargo" ] || { echo "FAIL $name: cargo=$got want $cargo: $(tail -n 2 "$r/out")"; fails=$((fails+1)); return; }
  grep -q -E -e "$want" "$r/out" || { echo "FAIL $name: output lacks /$want/: $(tail -n 2 "$r/out")"; fails=$((fails+1)); return; }
  echo "ok   $name"
}
mkrow make_publish_with_a_full_run_reaches_cargo  'FAIL: cargo publish failed' upload
FULLRUN=push mkrow make_publish_without_a_full_run_uploads_nothing 'FAIL: no green full CI run on HEAD' none
DIRTY=1 mkrow make_publish_from_a_dirty_tree_uploads_nothing 'FAIL: the tree is not clean' none
DIRTY=1 HIDE=1 mkrow make_publish_sees_untracked_files_git_is_set_to_hide 'FAIL: the tree is not clean' none
FULLRUN=push DRYRUN=1 mkrow make_publish_dry_run_asks_nothing 'DRY RUN OK' dry
# the script itself holds no ref-moving or tagging command
if grep -n -E 'git (push|tag)\b|--force|gh release' "$SRC" | grep -v -E '^[0-9]+:\s*#'; then
  echo "FAIL source carries a push, tag or force"; fails=$((fails+1)); else echo "ok   source_has_no_push_tag_or_force"; fi
[ "$fails" = 0 ] && { echo "all rows held"; exit 0; }
echo "$fails row(s) failed"; exit 1
