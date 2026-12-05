# GATE-CUT ORDER 222 reversal guard (#7073): workspace-test and its shard run on pull_request and merge_group, and the gate fails a skipped workspace-test on a PR; the guard's own known-bad fixtures must be refused
bash scripts/check_workspace_test_runs_on_pr.sh && bash scripts/check_workspace_test_runs_on_pr.sh --self-test
