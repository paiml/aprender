# #8120 (APR-STUDIO-UNIFIED-001): aprender-scene-ir keeps its falsification tests (visual-theme-v1 qa_gate) in tests/, which `--workspace --lib` never runs
cargo test -p aprender-scene-ir --test scene_ir_tests
