use std::path::Path;

fn main() {
    // The contract ships inside the package as a copy of the workspace file
    // (contracts/apr-recipe-v1.yaml), kept identical by a unit test in src/lib.rs,
    // so a published build finds it too.
    println!("cargo:rerun-if-changed=contracts/apr-recipe-v1.yaml");
    println!("cargo:rerun-if-changed=build.rs");
    let p = Path::new("contracts/apr-recipe-v1.yaml");
    assert!(p.exists(), "missing contract: {}", p.display());
    let c = provable_contracts::schema::parse_contract(p).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        c.equations.contains_key("recipe_schema"),
        "missing recipe_schema"
    );
    let stem = p.file_stem().and_then(|s| s.to_str());
    let schema = stem.unwrap_or_else(|| panic!("invalid contract filename"));
    let out = Path::new(&std::env::var("OUT_DIR").unwrap_or_else(|e| panic!("{e}")))
        .join("recipe_contract.rs");
    let body = format!(
        "pub const RECIPE_CONTRACT_VERSION: &str = {:?};\npub const RECIPE_SCHEMA: &str = {schema:?};\n",
        c.metadata.version
    );
    std::fs::write(out, body).unwrap_or_else(|e| panic!("{e}"));
}
