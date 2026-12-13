use std::path::Path;
fn main() {
    println!("cargo:rerun-if-changed=../../contracts/apr-recipe-v1.yaml\ncargo:rerun-if-changed=build.rs");
    let p = Path::new("../../contracts/apr-recipe-v1.yaml");
    let c = provable_contracts::schema::parse_contract(p).unwrap_or_else(|e| panic!("{e}"));
    let out = Path::new(&std::env::var("OUT_DIR").unwrap_or_else(|e| panic!("{e}")))
        .join("recipe_contract.rs");
    let body = format!(
        "pub const RECIPE_CONTRACT_VERSION: &str = {:?};\npub const RECIPE_SCHEMA: &str = \"apr-recipe-v1\";\n",
        c.metadata.version
    );
    std::fs::write(out, body).unwrap_or_else(|e| panic!("{e}"));
}
