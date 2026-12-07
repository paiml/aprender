# #8094 (PVSHACL-001 D0): tree-reader audit fixture test must be wired into CI so check_tree_reader_tests.sh stays green
cargo test -p aprender-contracts --test pvshacl_d0_audit_fixtures
