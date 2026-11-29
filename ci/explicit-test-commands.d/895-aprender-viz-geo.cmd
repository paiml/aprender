# PMAT-7509: the aprender-viz geo feature (projections, GeoJSON/TopoJSON reader, simplification) is dark unless a fragment enables it; whole lib, no filter
cargo test -p aprender-viz --lib --features geo
