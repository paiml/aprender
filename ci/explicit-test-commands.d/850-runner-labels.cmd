# check-pr-runner-labels-test.sh: the judge fixture table (planted defects must turn the guard red; ORDER 146, AC-6475)
out=$(sh scripts/check-pr-runner-labels-test.sh 2>&1); rc=$?; printf '%s\n' "$out"; [ "$rc" -eq 0 ] && ! printf '%s\n' "$out" | grep -q '^FAIL'
