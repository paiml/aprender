# pr_runner_labels_bin: the judge binary-spawning target, moved from aprender-contracts to aprender-ci-tools (FALSIFY-MONO-011), wired so a CI lane runs it
cargo test -p aprender-ci-tools --test pr_runner_labels_bin
