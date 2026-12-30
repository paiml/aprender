# The released CUDA asset's smoke test (binary-release.yml, build-apr-cuda and smoke-cuda): 33 rows over stubs, each check turned red for its own reason, and 4 that hold the two callers in place
out=$(bash scripts/release/smoke_cuda_asset.sh --self-test 2>&1); rc=$?; printf '%s\n' "$out"; [ "$rc" -eq 0 ] && [[ "$out" == *"self-test: PASS (37 rows)"* ]]
