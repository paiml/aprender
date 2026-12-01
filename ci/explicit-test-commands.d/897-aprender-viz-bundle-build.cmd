# PMAT-7512: the bundle builder (build.rs, bundle-build feature) is dark unless a fragment enables it; filtered to the bundle::build tests
cargo test -p aprender-viz --lib --features bundle-build bundle::build
