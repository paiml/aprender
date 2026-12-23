#!/usr/bin/env bash
# Runs inside the image of ./Dockerfile. /ptx holds the PTX as our writer emits it.
# Every row says what Volta must answer; any other answer is red.
set -euo pipefail

cd "$(mktemp -d)"
mkdir ptx mut
# Two changes of text that Volta needs: it keeps the label `exit` for itself, and it
# reads `%x<1>` as declaring no register.
for f in /ptx/*.ptx; do
    sed -E 's/\bbra exit;/bra L_exit;/; s/^exit:/L_exit:/; s/<1>;/<2>;/' "$f" > "ptx/${f##*/}"
done

rows=0
failed=0
# row NAME EXIT-CODE PATTERN volta-arguments...
row() {
    local name="$1" want_rc="$2" want="$3" rc=0 out
    shift 3
    rows=$((rows + 1))
    out=$(timeout 120 volta --no-log-file "$@" --no-profile 2>&1) || rc=$?
    out=$(printf '%s\n' "$out" | sed 's/\x1b\[[0-9;]*m//g')
    if [ "$rc" -eq "$want_rc" ] && grep -qE -- "$want" <<< "$out"; then
        printf 'ok    %-22s %s\n' "$name" "$want"
    else
        printf 'FAIL  %-22s wanted exit %s and "%s", got exit %s:\n' "$name" "$want_rc" "$want" "$rc"
        printf '%s\n' "$out" | tail -n 4 | cut -c1-200
        failed=$((failed + 1))
    fi
}

array() { printf -- '--array\n%s\n' "$1:$2:$3:$4:$5"; }

# Four Q4_K blocks of 144 bytes: the two f16 are inputs, the other bytes are indices.
w1=() w4=() wc=()
for i in 0 1 2 3; do
    at=$((0x200000 + 144 * i))
    d=(--array "wd$i:$(printf '0x%x' "$at"):2:2:in")
    o4=$(printf '0x%x' $((at + 4)))
    o16=$(printf '0x%x' $((at + 16)))
    w1+=("${d[@]}" --array "wb$i:$o4:1:140:index")
    w4+=("${d[@]}" --array "wb$i:$o4:4:35:index")
    wc+=("${d[@]}" --array "ws$i:$o4:4:3:index" --array "wq$i:$o16:1:128:index")
done

mapfile -t add < <(
    array i1 0x100000 4 64 in
    array i2 0x200000 4 64 in
    array o 0x300000 4 64 out
    printf '%s\n' --param ptr:i1 --param ptr:i2 --param ptr:o --param int:64
)
mapfile -t gemv < <(
    array y 0x100000 4 4 out
    array w 0x200000 4 64 in
    array x 0x300000 4 16 in
    printf '%s\n' --param ptr:y --param ptr:w --param ptr:x --param int:16 --param int:4
)
mapfile -t gemm < <(
    array a 0x100000 4 64 in
    array b 0x200000 4 64 in
    array c 0x300000 4 64 out
    printf '%s\n' --param ptr:a --param ptr:b --param ptr:c --param int:8 --param int:8 --param int:8
)
q4k() {
    local -n w="$1"
    printf '%s\n' --array y:0x100000:4:4:out "${w[@]}" --array x:0x300000:4:256:in \
        --param ptr:y --param ptr:wd0 --param ptr:x --param int:256 --param int:4
}
mapfile -t q1 < <(q4k w1)
mapfile -t q4 < <(q4k w4)
mapfile -t qc < <(q4k wc)
clean='^Analysis complete: no data races or deadlocks detected'
# race NAME BLOCK GRID volta-arguments...
race() {
    local name="$1" block="$2" grid="$3"
    shift 3
    row "$name" 0 "$clean" analyze "ptx/$name.ptx" -b "$block" -g "$grid" "$@"
}
race add 64 1 "${add[@]}"
race gemv_f32 32 4 "${gemv[@]}"
race gemm_naive 8,8 1,1 "${gemm[@]}"
race gemm_tiled 4,4 2,2 "${gemm[@]}"
race q4k_basic 32 4 "${q1[@]}"
race q4k_tiled 128 1 "${q1[@]}"
race q4k_coalesced 32 4 "${qc[@]}"
race q4k_mwv 128 4 "${q4[@]}"
mapfile -t args < <(
    array i 0x100000 4 64 in
    array o 0x200000 4 64 out
    array g 0x300000 4 64 in
    printf '%s\n' --param ptr:i --param ptr:o --param ptr:g
)
race rmsnorm 32 1 "${args[@]}"
mapfile -t args < <(
    array p 0x100000 4 64 inout
    array g 0x200000 4 64 in
    array m 0x300000 4 64 inout
    array v 0x400000 4 64 inout
    printf '%s\n' --param ptr:p --param ptr:g --param ptr:m --param ptr:v
    printf -- '--param\nsym:%s\n' lr b1 b2 eps wd bc1 bc2
    printf '%s\n' --param int:64
)
race adamw 64 1 "${args[@]}"
mapfile -t args < <(
    array gc 0x100000 4 16 in
    array b 0x200000 4 16 in
    array ga 0x300000 4 16 out
    printf '%s\n' --param ptr:gc --param ptr:b --param ptr:ga --param int:4 --param int:4 --param int:4
)
race gemm_bwd_a 4,4 1,1 "${args[@]}"
mapfile -t args < <(
    array i 0x100000 4 64 in
    array g 0x200000 4 32 in
    array r 0x300000 4 2 in
    array go 0x400000 4 64 in
    array gi 0x500000 4 64 out
    printf '%s\n' --param ptr:i --param ptr:g --param ptr:r --param ptr:go --param ptr:gi
    printf '%s\n' --param int:2 --param int:32
)
race rmsnorm_bwd 32 2 "${args[@]}"
# Volta has no `ex2` yet. When it does, this row turns red: move softmax to `race`.
row softmax 1 'Unsupported instruction: Ex2' analyze ptx/softmax.ptx -b 32 -g 1 \
    --array i:0x100000:4:32:in --array o:0x200000:4:32:out \
    --param ptr:i --param ptr:o --param int:32

same='^EQUIVALENT$' differs='^NOT EQUIVALENT'
add_at=(-b 1 --block2 64 "${add[@]}" --check-array o)
gemv_at=(-b 1 -g 4 --block2 32 "${gemv[@]}" --check-array y)
gemm_at=(-b "4,4" -g "2,2" "${gemm[@]}" --check-array c)
q4k_at=(-b 32 -g 4 --block2 32 "${q1[@]}" --check-array y)
row add=reference 0 "$same" compare /opt/ref/add_ref.ptx ptx/add.ptx "${add_at[@]}" --verify-numeric
row gemv=reference 0 "$same" compare /opt/ref/gemv_ref.ptx ptx/gemv_f32.ptx "${gemv_at[@]}" --verify-numeric
row gemm_tiled=naive 0 "$same" compare ptx/gemm_naive.ptx ptx/gemm_tiled.ptx "${gemm_at[@]}" --verify-numeric
row q4k_tiled=basic 0 "$same" compare ptx/q4k_basic.ptx ptx/q4k_tiled1.ptx "${q4k_at[@]}" --verify-numeric

# Planted mistakes: they prove that the rows above can fail.
plant() {
    local from="$1" to="$2" edit="$3"
    sed "$edit" "ptx/$from.ptx" > "mut/$to.ptx"
    if cmp -s "ptx/$from.ptx" "mut/$to.ptx"; then
        printf 'FAIL  %-22s the mistake was not planted: the PTX text has changed\n' "$to"
        failed=$((failed + 1))
    fi
}
plant gemv_f32 gemv_index 's/ld.global.f32 %f2, \[%rd8\];/ld.global.f32 %f2, [%rd8+4];/'
plant gemv_f32 gemv_value 's/mov.f32 %f0, 0F00000000;/mov.f32 %f0, 0F3F800000;/'
plant q4k_tiled1 q4k_index 's/mov.u64 %rd37, 16;/mov.u64 %rd37, 17;/'
plant q4k_tiled1 q4k_value 's/mov.u32 %r109, 15;/mov.u32 %r109, 7;/'
plant gemm_tiled no_barrier '/bar.sync 0;/d'
row "planted gemv_index" 1 "$differs" compare /opt/ref/gemv_ref.ptx mut/gemv_index.ptx "${gemv_at[@]}"
row "planted gemv_value" 1 "$differs" compare /opt/ref/gemv_ref.ptx mut/gemv_value.ptx "${gemv_at[@]}"
row "planted q4k_index" 1 "$differs" compare ptx/q4k_basic.ptx mut/q4k_index.ptx "${q4k_at[@]}"
row "planted q4k_value" 1 "$differs" compare ptx/q4k_basic.ptx mut/q4k_value.ptx "${q4k_at[@]}"
row "planted no_barrier" 1 'data race' compare ptx/gemm_naive.ptx mut/no_barrier.ptx "${gemm_at[@]}"

printf '%s rows, %s failed\n' "$rows" "$failed"
[ "$failed" -eq 0 ] && [ "$rows" -gt 0 ]
