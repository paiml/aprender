# PMAT-7512: the bundle builder and the apr map bundle CLI (bundle::cli) are dark unless a fragment enables them; filtered to the bundle:: tests
cargo test -p aprender-viz --lib --features bundle-build bundle::
