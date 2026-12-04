# PMAT-7512: the aprender-viz bundle feature (parquet decode, src/bundle/) is dark unless a fragment enables it; filtered to the bundle:: tests
cargo test -p aprender-viz --lib --features bundle bundle::
