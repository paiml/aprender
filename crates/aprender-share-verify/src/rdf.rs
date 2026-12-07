use std::collections::BTreeMap;
use std::fmt::Write as _;

use provable_contracts::ontology::rdf::{ont, Graph, Term, RDF_TYPE};
use provable_contracts::schema::Contract;

use crate::manifest::{has_ext, VerifyManifest};
use crate::notebook::NotebookCellInfo;

/// Percent-encode an arbitrary slug segment so every emitted RDF subject IRI is valid N-Triples.
#[must_use]
pub fn encode_iri_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(*byte, b'-' | b'_' | b'.') {
            out.push(char::from(*byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

fn asset_mime_hint(path: &str) -> &'static str {
    if has_ext(path, "wasm") {
        "wasm"
    } else if has_ext(path, "apr") {
        "apr"
    } else if has_ext(path, "ipynb") {
        "ipynb"
    } else if has_ext(path, "js") {
        "js"
    } else if has_ext(path, "html") || has_ext(path, "htm") {
        "html"
    } else {
        "binary"
    }
}

fn insert_bundle_node(
    graph: &mut Graph,
    manifest: &VerifyManifest,
    bundle_iri: &str,
    contract_iri: &str,
    measured_gzip_bytes: u64,
) {
    graph.insert(bundle_iri, RDF_TYPE, Term::iri(ont("Bundle")));
    graph.insert(bundle_iri, ont("slug"), Term::string(&manifest.slug));
    graph.insert(
        bundle_iri,
        ont("kind"),
        Term::string(manifest.kind.as_str()),
    );
    graph.insert(bundle_iri, ont("version"), Term::string(&manifest.version));
    graph.insert(bundle_iri, ont("rev"), Term::string(&manifest.rev));
    graph.insert(bundle_iri, ont("zeroJs"), Term::boolean(manifest.zero_js));
    graph.insert(bundle_iri, ont("noPanic"), Term::boolean(manifest.no_panic));
    graph.insert(
        bundle_iri,
        ont("maxGzipBytes"),
        Term::integer(manifest.max_gzip_bytes),
    );
    graph.insert(
        bundle_iri,
        ont("measuredGzipBytes"),
        Term::integer(measured_gzip_bytes),
    );
    graph.insert(
        bundle_iri,
        ont("replaySeed"),
        Term::integer(manifest.replay_seed),
    );
    graph.insert(
        bundle_iri,
        ont("replayHash"),
        Term::string(&manifest.replay_hash),
    );
    graph.insert(bundle_iri, ont("title"), Term::string(&manifest.title));
    graph.insert(bundle_iri, ont("summary"), Term::string(&manifest.summary));
    graph.insert(
        bundle_iri,
        ont("canonicalUrl"),
        Term::string(&manifest.canonical_url),
    );
    graph.insert(bundle_iri, ont("ogImage"), Term::string(&manifest.og_image));
    graph.insert(bundle_iri, ont("hasContract"), Term::iri(contract_iri));
}

fn insert_contract_node(
    graph: &mut Graph,
    manifest: &VerifyManifest,
    contract: &Contract,
    contract_iri: &str,
    proof_tier: &str,
) {
    graph.insert(contract_iri, RDF_TYPE, Term::iri(ont("Contract")));
    graph.insert(contract_iri, ont("id"), Term::string(&manifest.slug));
    graph.insert(
        contract_iri,
        ont("kind"),
        Term::string(contract.kind().to_string()),
    );
    graph.insert(
        contract_iri,
        ont("version"),
        Term::string(&contract.metadata.version),
    );
    graph.insert(
        contract_iri,
        ont("equationCount"),
        Term::integer(contract.equations.len() as u64),
    );
    graph.insert(
        contract_iri,
        ont("obligationCount"),
        Term::integer(contract.proof_obligations.len() as u64),
    );
    graph.insert(
        contract_iri,
        ont("falsificationCount"),
        Term::integer(contract.falsification_tests.len() as u64),
    );
    graph.insert(contract_iri, ont("proofTier"), Term::string(proof_tier));
}

/// Extract deterministic RDF triples (`https://ont.paiml.dev/v1alpha1/...`) from a verified bundle.
#[must_use]
pub fn extract_bundle_rdf(
    manifest: &VerifyManifest,
    contract: &Contract,
    proof_tier: &str,
    measured_gzip_bytes: u64,
    asset_sizes: &BTreeMap<String, usize>,
    notebook_cells: &[NotebookCellInfo],
) -> Graph {
    let mut graph = Graph::new();
    let seg = encode_iri_segment(&manifest.slug);
    let bundle_iri = ont(&format!("bundle/{seg}"));
    let contract_iri = ont(&format!("contract/{seg}"));

    insert_bundle_node(
        &mut graph,
        manifest,
        &bundle_iri,
        &contract_iri,
        measured_gzip_bytes,
    );
    insert_contract_node(&mut graph, manifest, contract, &contract_iri, proof_tier);

    for (idx, (path, sha)) in manifest.assets.iter().enumerate() {
        let asset_iri = ont(&format!("asset/{seg}/{idx}"));
        let byte_size = asset_sizes.get(path).copied().unwrap_or(0) as u64;
        graph.insert(&bundle_iri, ont("hasAsset"), Term::iri(&asset_iri));
        graph.insert(&asset_iri, RDF_TYPE, Term::iri(ont("Asset")));
        graph.insert(&asset_iri, ont("path"), Term::string(path));
        graph.insert(&asset_iri, ont("sha256"), Term::string(sha));
        graph.insert(&asset_iri, ont("byteSize"), Term::integer(byte_size));
        graph.insert(
            &asset_iri,
            ont("mimeHint"),
            Term::string(asset_mime_hint(path)),
        );
    }

    for cell in notebook_cells {
        let cell_iri = ont(&format!("notebook_cell/{seg}/{}", cell.index));
        graph.insert(&bundle_iri, ont("hasNotebookCell"), Term::iri(&cell_iri));
        graph.insert(&cell_iri, RDF_TYPE, Term::iri(ont("NotebookCell")));
        graph.insert(
            &cell_iri,
            ont("executionCount"),
            Term::integer(cell.execution_count),
        );
        graph.insert(&cell_iri, ont("cellId"), Term::string(&cell.cell_id));
        graph.insert(
            &cell_iri,
            ont("outputSha256"),
            Term::string(&cell.output_sha256),
        );
    }

    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::BundleKind;
    use provable_contracts::schema::parse_contract_str;

    #[test]
    fn extract_bundle_rdf_emits_bundle_contract_asset_and_notebook_nodes() {
        assert_eq!(encode_iri_segment("a<b"), "a%3Cb");
        let manifest = VerifyManifest {
            slug: "demo-nb".to_string(),
            kind: BundleKind::Notebook,
            version: "1.0.0".to_string(),
            rev: "0".repeat(40),
            archive: None,
            archive_sha256: None,
            assets: BTreeMap::from([
                ("app.wasm".to_string(), "1".repeat(64)),
                ("index.html".to_string(), "2".repeat(64)),
                ("loader.js".to_string(), "3".repeat(64)),
                ("model.apr".to_string(), "4".repeat(64)),
                ("nb.ipynb".to_string(), "5".repeat(64)),
                ("raw.bin".to_string(), "6".repeat(64)),
            ]),
            max_gzip_bytes: 1024,
            replay_seed: 7,
            replay_hash: "a".repeat(64),
            zero_js: true,
            no_panic: true,
            title: "Demo".to_string(),
            summary: "Summary".to_string(),
            canonical_url: "https://example.org/demo".to_string(),
            og_image: "https://example.org/og.png".to_string(),
        };
        let contract = parse_contract_str(
            "metadata:\n  version: \"1.0.0\"\n  kind: notebook\n  description: t\n  references: [\"r\"]\nequations:\n  f:\n    formula: \"y = x\"\n",
        )
        .expect("contract");
        let cells = vec![NotebookCellInfo {
            index: 0,
            execution_count: 1,
            cell_id: "c1".to_string(),
            output_sha256: "b".repeat(64),
        }];
        let g = extract_bundle_rdf(
            &manifest,
            &contract,
            "L1",
            512,
            &BTreeMap::from([("app.wasm".to_string(), 128)]),
            &cells,
        );
        let bundle_iri = ont("bundle/demo-nb");
        let contract_iri = ont("contract/demo-nb");
        let has_triple = |s: &str, p: &str, o: Term| {
            g.iter()
                .any(|t| t.subject == Term::iri(s) && t.predicate == p && t.object == o)
        };
        assert!(has_triple(&bundle_iri, RDF_TYPE, Term::iri(ont("Bundle"))));
        assert!(has_triple(
            &bundle_iri,
            &ont("slug"),
            Term::string("demo-nb")
        ));
        assert!(has_triple(
            &bundle_iri,
            &ont("measuredGzipBytes"),
            Term::integer(512)
        ));
        assert!(has_triple(
            &bundle_iri,
            &ont("hasContract"),
            Term::iri(&contract_iri)
        ));
        assert!(has_triple(
            &contract_iri,
            RDF_TYPE,
            Term::iri(ont("Contract"))
        ));
        assert!(has_triple(
            &contract_iri,
            &ont("proofTier"),
            Term::string("L1")
        ));
        assert!(has_triple(
            &contract_iri,
            &ont("equationCount"),
            Term::integer(1)
        ));
        // Assets are BTreeMap-ordered: 0=app.wasm, 1=index.html, 2=loader.js, 3=model.apr, 4=nb.ipynb, 5=raw.bin
        let expected_mimes = [
            ("app.wasm", "wasm", 128u64),
            ("index.html", "html", 0),
            ("loader.js", "js", 0),
            ("model.apr", "apr", 0),
            ("nb.ipynb", "ipynb", 0),
            ("raw.bin", "binary", 0),
        ];
        for (idx, (path, mime, size)) in expected_mimes.into_iter().enumerate() {
            let asset_iri = ont(&format!("asset/demo-nb/{idx}"));
            assert!(has_triple(
                &bundle_iri,
                &ont("hasAsset"),
                Term::iri(&asset_iri)
            ));
            assert!(has_triple(&asset_iri, RDF_TYPE, Term::iri(ont("Asset"))));
            assert!(has_triple(&asset_iri, &ont("path"), Term::string(path)));
            assert!(has_triple(&asset_iri, &ont("mimeHint"), Term::string(mime)));
            assert!(has_triple(
                &asset_iri,
                &ont("byteSize"),
                Term::integer(size)
            ));
        }
        let cell_iri = ont("notebook_cell/demo-nb/0");
        assert!(has_triple(
            &bundle_iri,
            &ont("hasNotebookCell"),
            Term::iri(&cell_iri)
        ));
        assert!(has_triple(
            &cell_iri,
            RDF_TYPE,
            Term::iri(ont("NotebookCell"))
        ));
        assert!(has_triple(
            &cell_iri,
            &ont("executionCount"),
            Term::integer(1)
        ));
        assert!(has_triple(&cell_iri, &ont("cellId"), Term::string("c1")));
        assert!(has_triple(
            &cell_iri,
            &ont("outputSha256"),
            Term::string("b".repeat(64))
        ));
    }
}
