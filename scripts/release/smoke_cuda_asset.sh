#!/usr/bin/env bash
# smoke_cuda_asset.sh — the released CUDA `apr` is the tag's own, and it sees this box's GPU.
#
#   GH_TOKEN=… GITHUB_REPOSITORY=owner/repo RUNNER_TEMP=… \
#     bash scripts/release/smoke_cuda_asset.sh TAG TARGET HOST
#   bash scripts/release/smoke_cuda_asset.sh --self-test      # the case table, no network, no GPU
#
# It reads the RELEASE, never the build tree: it downloads the archive and its .sha256 from the
# release (a draft too), and checks, in order: the checksum, one apr in the archive, the version
# and commit (asset_version_check.sh, which must stand beside this file), the libcuda loader
# string, the glibc floor, and that `apr gpu --json` names the device nvidia-smi names.
#
# Two callers in binary-release.yml run it, one per release:
#   - build-apr-cuda, right after its own upload, on the gx10 runner that has just built the asset;
#   - smoke-cuda, only when the release already carried every asset (a promoted rc, #4286), so no
#     build job ran.
# It used to be a job of its own on every release. That job asks for the one ephemeral CUDA runner
# a second time, and the 19-second test then waited 458 minutes for it on v0.82.0 (54 on v0.75.0).
#
# Exit: 0 the asset holds, 1 it does not (or could not be read), 2 usage.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROG=smoke_cuda_asset

bad() { echo "::error::$*"; exit 1; }

# glibc_exceeds_max FLOOR MAX_MAJ MAX_MIN -> rc 0 when FLOOR > MAX_MAJ.MAX_MIN (or malformed), 1 when <=
glibc_exceeds_max() {
    local ver maj min rest raw part
    case "$1" in
        GLIBC_[0-9]*) ver="${1#GLIBC_}" ;;
        *) return 0 ;;
    esac
    case "$ver" in
        "" | .* | *. | *..* | *[!0-9.]*) return 0 ;;
    esac
    IFS='.' read -r maj min rest <<< "$ver"
    case "$maj" in "" | *[!0-9]*) return 0 ;; esac
    case "$min" in "" | *[!0-9]*) return 0 ;; esac
    maj="${maj#"${maj%%[!0]*}"}"; maj="${maj:-0}"
    min="${min#"${min%%[!0]*}"}"; min="${min:-0}"
    if [ "${#maj}" -gt 18 ] || [ "${#min}" -gt 18 ]; then return 0; fi
    if [ "$maj" -gt "$2" ]; then return 0; fi
    if [ "$maj" -lt "$2" ]; then return 1; fi
    if [ "$min" -gt "$3" ]; then return 0; fi
    if [ "$min" -lt "$3" ]; then return 1; fi
    while [ -n "$rest" ]; do
        raw="${rest%%.*}"
        case "$raw" in "" | *[!0-9]*) return 0 ;; esac
        part="${raw#"${raw%%[!0]*}"}"; part="${part:-0}"
        if [ "$part" != "0" ]; then return 0; fi
        if [ "$raw" = "$rest" ]; then break; fi
        rest="${rest#*.}"
    done
    return 1
}

smoke() {
    local TAG=$1 T=$2 HOST=$3 D API rel f aid v COMMIT floor uuid BIN apr
    D="$RUNNER_TEMP/apr-cuda-smoke"; rm -rf "${D:?}"; mkdir -p "$D"; cd "$D"
    API="https://api.github.com/repos/${GITHUB_REPOSITORY}"
    # by listing, not releases/tags/: an rc is a DRAFT until every fleet host runs it (#4327),
    # and releases/tags/ never returns a draft
    rel=$(curl -sSf -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" "$API/releases?per_page=100" \
        | python3 -c 'import json,sys; t=sys.argv[1]; print(json.dumps(next(r for r in json.load(sys.stdin) if r["tag_name"]==t)))' "$TAG") \
        || bad "could not read release $TAG"
    for f in "apr-${TAG}-${T}-cuda.tar.gz" "apr-${TAG}-${T}-cuda.tar.gz.sha256"; do
        aid=$(printf '%s' "$rel" | python3 -c 'import json,sys; n=sys.argv[1]; print(next(a["id"] for a in json.load(sys.stdin)["assets"] if a["name"]==n))' "$f") \
            || bad "release $TAG does not carry $f"
        curl -sSfL -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/octet-stream" -o "$f" "$API/releases/assets/$aid" \
            || bad "could not download $f"
    done
    sha256sum -c "apr-${TAG}-${T}-cuda.tar.gz.sha256" || bad "the archive does not match its .sha256"
    tar xzf "apr-${TAG}-${T}-cuda.tar.gz"
    # A promoted final (#4286) is its rc's exact bytes, so the archive's top directory
    # may carry the rc label (apr-vX.Y.Z-rc.N-...). Take the one apr directory it holds.
    apr=("$D"/apr-v*-"${T}"-cuda/apr)
    if [ "${#apr[@]}" -ne 1 ] || [ ! -f "${apr[0]}" ]; then bad "expected exactly one apr binary in the archive, found: ${apr[*]}"; fi
    BIN=${apr[0]}
    v=$("$BIN" --version) || bad "apr --version failed"
    v=${v%%$'\n'*}; echo "$v"
    # #4275: X.Y.Z whole (an rc tag's -rc.N stripped) AND the asset's sha is the tag's commit
    COMMIT=$(curl -sSf -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" "$API/commits/$TAG" \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])') || bad "could not read the commit of $TAG"
    bash "$HERE/asset_version_check.sh" "$TAG" "$COMMIT" "$v" || bad "asset reports '$v', which does not belong to $TAG ($COMMIT)"
    [ "$(grep -ac 'libcuda.so' "$BIN" || true)" -ge 1 ] || bad "downloaded asset is not a CUDA build"
    floor=$(objdump -T "$BIN" 2>/dev/null | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1) || bad "objdump reads no GLIBC version from the asset"
    echo "highest GLIBC symbol version required: $floor"
    if glibc_exceeds_max "$floor" 2 31; then
        bad "asset requires $floor — built outside the bullseye container (floor must be <= GLIBC_2.31)"
    fi
    nvidia-smi -L || bad "nvidia-smi does not run on $HOST"
    "$BIN" gpu --json | tee gpu.json || bad "apr gpu --json failed on $HOST"
    grep -q '"gpu_present": true' gpu.json || bad "apr gpu --json does not see the device on $HOST"
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader) || bad "nvidia-smi names no device on $HOST"
    uuid=${uuid%%$'\n'*}
    # an empty pattern matches every line, so an empty uuid would pass the next check
    [ -n "$uuid" ] || bad "nvidia-smi names no device on $HOST"
    grep -qF -- "$uuid" gpu.json || bad "apr gpu reports a different device than nvidia-smi ($uuid)"
    echo "smoke ok on $HOST: $v sees $uuid"
}

# The case table. curl, objdump and nvidia-smi are stubs on PATH; the archive, its checksum, the
# version check and every decision are the real ones. Each row changes one thing and must turn red
# for that thing's own reason, so a check that stops looking is seen.
self_test() {
    local t fail=0 n=0 c=7ff50ec2a1f671ad031ba427a275b1f983031d66 tgt=aarch64-unknown-linux-gnu
    t=$(mktemp -d)
    mkdir -p "$t/bin"
    cat > "$t/bin/curl" <<'EOF'
#!/usr/bin/env bash
out=""; url=""
while [ $# -gt 0 ]; do case "$1" in -H) shift ;; -o) shift; out=$1 ;; http*) url=$1 ;; esac; shift; done
case "$url" in
    */releases\?*) cat "$FX/releases.json" ;;
    */releases/assets/1) if [ "$BREAK" = download ]; then exit 22; fi; cp "$FX/a.tar.gz" "$out" ;;
    */releases/assets/2) cp "$FX/a.tar.gz.sha256" "$out" ;;
    */commits/*) if [ "$BREAK" = commit ]; then exit 22; fi; printf '{"sha":"%s"}' "$COMMIT_SHA" ;;
    *) echo "curl stub: unexpected $url" >&2; exit 22 ;;
esac
EOF
    printf '#!/usr/bin/env bash\nif [ "$BREAK" = nofloor ]; then exit 1; fi\necho "0 DF *UND* 0 (GLIBC_2.2.5) x"\nif [ -n "$FLOOR" ]; then echo "0 DF *UND* 0 ($FLOOR) y"; fi\n' > "$t/bin/objdump"
    printf '#!/usr/bin/env bash\ncase "$1" in -L) echo "GPU 0: stub"; if [ "$BREAK" = smi ]; then exit 9; fi ;; *) if [ -n "$UUID" ]; then echo "$UUID"; fi; if [ "$BREAK" = uuid ]; then exit 9; fi ;; esac\n' > "$t/bin/nvidia-smi"
    # The image CI runs this in has jq and no python3. The release runners have python3, so there and
    # on a workstation the real one answers; here jq gives the same three reads.
    if ! command -v python3 > /dev/null 2>&1; then
        cat > "$t/bin/python3" <<'EOF'
#!/usr/bin/env bash
case "$2" in
    *'r["tag_name"]==t'*) jq -ce --arg t "$3" 'first(.[] | select(.tag_name == $t))' ;;
    *'a["name"]==n'*) jq -re --arg n "$3" 'first(.assets[] | select(.name == $n)).id' ;;
    *'["sha"]'*) jq -re .sha ;;
    *) echo "python3 stub: unexpected $2" >&2; exit 2 ;;
esac
EOF
    fi
    chmod +x "$t/bin/"*

    # row NAME WANT_RC PATTERN [VAR=VALUE…]: TAG, TOP (the archive's directory label), LINE (what apr
    # prints), LOADER, GPU, UUID, FLOOR, COMMIT_SHA, and BREAK, the one thing that
    # is wrong: sum second missing norelease download version commit nofloor smi gpu uuid
    row() {
        local name=$1 want=$2 pat=$3 rc out d; shift 3
        local TAG=v0.90.0 TOP="" LINE="apr 0.90.0 (7ff50ec2a)" LOADER=libcuda.so.1 GPU='{"gpu_present": true, "uuid": "GPU-aa"}' UUID=GPU-aa FLOOR=GLIBC_2.31 COMMIT_SHA=$c BREAK="" kv
        for kv in "$@"; do local "${kv%%=*}=${kv#*=}"; done
        n=$((n + 1)); d="$t/$n"; mkdir -p "$d/fx" "$d/tmp"
        local top="apr-${TOP:-$TAG}-$tgt-cuda" a="apr-$TAG-$tgt-cuda.tar.gz"
        mkdir -p "$d/fx/$top"
        printf '#!/usr/bin/env bash\n# %s\ncase "$1" in --version) echo "%s"; if [ "$BREAK" = version ]; then exit 3; fi ;; gpu) echo '"'%s'"'; if [ "$BREAK" = gpu ]; then exit 3; fi ;; esac\n' "$LOADER" "$LINE" "$GPU" > "$d/fx/$top/apr"
        chmod +x "$d/fx/$top/apr"
        if [ "$BREAK" = second ]; then cp -r "$d/fx/$top" "$d/fx/apr-v0.0.1-$tgt-cuda"; fi
        (cd "$d/fx" && tar czf a.tar.gz apr-v* && printf '%s  %s\n' "$(sha256sum < a.tar.gz | cut -d' ' -f1)" "$a" > a.tar.gz.sha256)
        if [ "$BREAK" = sum ]; then printf 'x' >> "$d/fx/a.tar.gz"; fi
        case "$BREAK" in
            norelease) echo '[{"tag_name":"v0.0.1","assets":[]}]' ;;
            missing) printf '[{"tag_name":"%s","assets":[{"name":"%s.sha256","id":2}]}]' "$TAG" "$a" ;;
            *) printf '[{"tag_name":"%s","assets":[{"name":"%s","id":1},{"name":"%s.sha256","id":2}]}]' "$TAG" "$a" "$a" ;;
        esac > "$d/fx/releases.json"
        rc=0
        out=$(FX="$d/fx" BREAK="$BREAK" UUID="$UUID" FLOOR="$FLOOR" COMMIT_SHA="$COMMIT_SHA" RUNNER_TEMP="$d/tmp" GH_TOKEN=stub GITHUB_REPOSITORY=o/r \
            PATH="$t/bin:$PATH" bash "${BASH_SOURCE[0]}" "$TAG" "$tgt" gx10 2>&1) || rc=$?
        if [ "$rc" -eq "$want" ] && grep -qF -- "$pat" <<< "$out"; then echo "  ok   $name"
        else echo "  FAIL $name: wanted rc=$want and '$pat', got rc=$rc: $(tail -2 <<< "$out")"; fail=1; fi
    }
    echo "$PROG self-test: case table"
    row "the tag's own CUDA asset, and it sees the GPU" 0 "smoke ok on gx10"
    row "a promoted final carrying its rc's bytes (#4286)" 0 "smoke ok on gx10" TOP=v0.90.0-rc.2 "LINE=apr 0.90.0-rc.2 (7ff50ec2a)"
    row "two devices: the first is the one compared" 0 "smoke ok on gx10" UUID=$'GPU-aa\nGPU-bb'
    row "no such release" 1 "could not read release" BREAK=norelease
    row "the archive is not on the release" 1 "does not carry apr-v0.90.0" BREAK=missing
    row "bytes that do not match the checksum" 1 "does not match its .sha256" BREAK=sum
    row "two apr binaries in one archive" 1 "expected exactly one apr" BREAK=second
    row "another version" 1 "does not belong to" "LINE=apr 0.89.0 (7ff50ec2a)"
    row "another commit" 1 "does not belong to" COMMIT_SHA=0badc0de1ffffffffffffffffffffffffffffff0
    row "a CPU build wearing the cuda name" 1 "not a CUDA build" LOADER=none
    row "a glibc floor above 2.31" 1 "built outside the bullseye container" FLOOR=GLIBC_2.34
    row "a glibc floor of 2.4 is valid (<= 2.31)" 0 "smoke ok on gx10" FLOOR=GLIBC_2.4
    row "a glibc floor of 2.9 is valid (<= 2.31)" 0 "smoke ok on gx10" FLOOR=GLIBC_2.9
    row "a glibc floor of 2.31.1 is above 2.31" 1 "built outside the bullseye container" FLOOR=GLIBC_2.31.1
    row "a glibc floor of 2.32 is above 2.31" 1 "built outside the bullseye container" FLOOR=GLIBC_2.32
    row "a glibc floor of 2.100 is above 2.31" 1 "built outside the bullseye container" FLOOR=GLIBC_2.100
    row "a glibc floor of 3.0 is above 2.31" 1 "built outside the bullseye container" FLOOR=GLIBC_3.0
    row "a glibc floor of 2.31.00 terminates and is valid (<= 2.31)" 0 "smoke ok on gx10" FLOOR=GLIBC_2.31.00
    row "a glibc floor of 2.31.0.00 terminates and is valid (<= 2.31)" 0 "smoke ok on gx10" FLOOR=GLIBC_2.31.0.00
    row "a malformed trailing-dot glibc floor (2.31.) is refused" 1 "built outside the bullseye container" FLOOR=GLIBC_2.31.
    row "a malformed double-dot glibc floor (2.30..) is refused" 1 "built outside the bullseye container" FLOOR=GLIBC_2.30..
    row "an overflowing minor glibc floor (>=2^63) is refused" 1 "built outside the bullseye container" FLOOR=GLIBC_2.99999999999999999999
    row "an overflowing patch glibc floor (>=2^63) is refused" 1 "built outside the bullseye container" FLOOR=GLIBC_2.31.99999999999999999999
    row "apr sees no GPU" 1 "does not see the device" 'GPU={"gpu_present": false}'
    row "apr names another device" 1 "a different device" UUID=GPU-zz
    row "nvidia-smi names no device (an empty pattern matches all)" 1 "names no device" UUID=
    row "the archive does not download" 1 "could not download apr-v0.90.0" BREAK=download
    row "apr --version prints its line, then fails" 1 "apr --version failed" BREAK=version
    row "the tag's commit cannot be read" 1 "could not read the commit" BREAK=commit
    row "objdump reads no floor" 1 "objdump reads no GLIBC version" BREAK=nofloor
    row "nvidia-smi -L fails" 1 "nvidia-smi does not run" BREAK=smi
    row "apr gpu prints its JSON, then fails (tee must not hide it)" 1 "apr gpu --json failed" BREAK=gpu
    row "nvidia-smi prints a uuid, then fails" 1 "names no device" BREAK=uuid
    # The wiring: each caller runs this file, and exactly one of them runs on every release. A build
    # job without the step, or a job smoke-cuda that a build also lets run, is a lost or a doubled test.
    wired() { # wired NAME JOB PATTERN
        n=$((n + 1))
        local body
        body=$(awk -v j="  $2:" '$0 == j { on = 1; next } /^  [A-Za-z0-9_-]+:$/ { on = 0 } on && !/^ *#/' "$WF")
        if grep -qF -- "$3" <<< "$body"; then echo "  ok   $1"
        else echo "  FAIL $1: job $2 of $WF does not hold '$3'"; fail=1; fi
    }
    WF=${SMOKE_CUDA_WORKFLOW:-$HERE/../../.github/workflows/binary-release.yml}
    wired "a release that builds: the build job smokes its own asset" build-apr-cuda 'bash "$RUNNER_TEMP/smoke_cuda_asset.sh" "$TAG"'
    wired "on the gx10 leg" build-apr-cuda "if: matrix.host == 'gx10'"
    wired "a release that builds nothing: job smoke-cuda does" smoke-cuda 'bash scripts/release/smoke_cuda_asset.sh "$TAG"'
    wired "and only then" smoke-cuda "needs.assets.outputs.present != 'false'"
    rm -rf "${t:?}"
    if [ "$fail" -eq 0 ]; then echo "$PROG self-test: PASS ($n rows)"; return 0; fi
    echo "$PROG self-test: FAIL"; return 1
}

case "${1:-}" in
    --self-test) self_test; exit ;;
    -h | --help) sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
esac
if [ "$#" -ne 3 ]; then echo "$PROG: usage: TAG TARGET HOST | --self-test" >&2; exit 2; fi
smoke "$@"
