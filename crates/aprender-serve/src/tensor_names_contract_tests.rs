//! Tests of `contracts/tensor-names-v1.yaml` against `tensor_names_fallback.rs` and the search.

use super::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const RUST: &str = include_str!("tensor_names_fallback.rs");

const GLOBAL: [GlobalTensorRole; 5] = [
    GlobalTensorRole::Embedding,
    GlobalTensorRole::LmHead,
    GlobalTensorRole::OutputNormBias,
    GlobalTensorRole::OutputNormWeight,
    GlobalTensorRole::PositionEmbedding,
];
const LAYER: [LayerTensorRole; 16] = [
    LayerTensorRole::AttnKNormWeight,
    LayerTensorRole::AttnNormBias,
    LayerTensorRole::AttnNormWeight,
    LayerTensorRole::AttnQNormWeight,
    LayerTensorRole::FfnDownWeight,
    LayerTensorRole::FfnGateWeight,
    LayerTensorRole::FfnNormBias,
    LayerTensorRole::FfnNormWeight,
    LayerTensorRole::FfnUpWeight,
    LayerTensorRole::KProjBias,
    LayerTensorRole::KProjWeight,
    LayerTensorRole::OProjWeight,
    LayerTensorRole::QProjBias,
    LayerTensorRole::QProjWeight,
    LayerTensorRole::VProjBias,
    LayerTensorRole::VProjWeight,
];
const FUSED: [FusedTensorRole; 2] = [FusedTensorRole::FusedQkv, FusedTensorRole::FusedQkvBias];

/// (architecture or `_fallback`, role as in the YAML) to its names; empty lists are left out.
type Names = BTreeMap<(String, String), Vec<String>>;

fn workspace_file(path: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn contract() -> Value {
    let text = workspace_file("contracts/tensor-names-v1.yaml");
    serde_saphyr::from_str(&text).expect("the contract is YAML")
}

fn object(v: &Value) -> &serde_json::Map<String, Value> {
    v.as_object().expect("a mapping")
}

fn text(v: &Value) -> String {
    v.as_str().expect("a string").to_string()
}

/// `FfnUpWeight` to `ffn_up_weight`
fn snake(role: &str) -> String {
    let mut out = String::new();
    for c in role.chars() {
        if c.is_ascii_uppercase() && !out.is_empty() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

fn architecture_map(doc: &Value) -> BTreeMap<String, String> {
    let map = object(&doc["architecture_map"]);
    map.iter().map(|(k, v)| (k.clone(), text(v))).collect()
}

/// The names in the YAML of the roles that Rust has, and the roles it lacks with their mapping.
fn yaml_names(doc: &Value) -> (Names, BTreeSet<String>, Vec<(String, Value)>) {
    let (mut names, mut roles, mut elsewhere) = (Names::new(), BTreeSet::new(), Vec::new());
    for (group, field) in [
        ("global_roles", "names"),
        ("layer_roles", "templates"),
        ("fused_roles", "templates"),
    ] {
        for (role, spec) in object(&doc[group]) {
            if spec.get("resolved_by").is_some() {
                elsewhere.push((role.clone(), spec.clone()));
                continue;
            }
            assert!(roles.insert(role.clone()), "{role} is there twice");
            for (arch, list) in object(&spec[field]) {
                let list: Vec<_> = list.as_array().expect("a list").iter().map(text).collect();
                if !list.is_empty() {
                    names.insert((arch.clone(), role.clone()), list);
                }
            }
        }
    }
    (names, roles, elsewhere)
}

/// The string literals in `s`.
fn literals(s: &str) -> Vec<String> {
    s.split('"').skip(1).step_by(2).map(String::from).collect()
}

/// The match arms of `tensor_names_fallback.rs` as written: the architecture keys, and the names.
fn arms_in_source() -> (BTreeMap<String, String>, Names) {
    let (mut keys, mut names) = (BTreeMap::new(), Names::new());
    let code: Vec<&str> = RUST
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect();
    let code = code.join("\n");
    let parts: Vec<&str> = code.split("=>").collect();
    for pair in parts.windows(2) {
        let pattern = pair[0].lines().last().expect("a pattern").trim();
        let quoted = literals(pattern);
        if let Some((_, role)) = pattern.split_once("TensorRole::") {
            let role = snake(role.trim_end_matches(')'));
            let list = pair[1].split(']').next().expect("a list");
            assert!(list.contains("&["), "{pattern}: {list}");
            let arch = quoted.first().map_or("_fallback", String::as_str);
            if !literals(list).is_empty() {
                let old = names.insert((arch.to_string(), role), literals(list));
                assert!(old.is_none(), "{pattern} is there twice");
            }
        } else if !quoted.is_empty() {
            let value = literals(pair[1].split(',').next().expect("a value")).remove(0);
            for key in quoted {
                let old = keys.insert(key, value.clone());
                assert!(old.is_none(), "{pattern} is there twice");
            }
        }
    }
    (keys, names)
}

/// The variants of the three enums as written.
fn variants_in_source() -> BTreeSet<String> {
    let enums = RUST.split("TensorRole {\n").skip(1);
    enums
        .flat_map(|e| e.split("\n}").next().expect("a body").lines())
        .map(str::trim)
        .filter(|l| !l.starts_with("//"))
        .map(|l| snake(l.trim_end_matches(',')))
        .collect()
}

#[test]
fn falsify_tname_001_yaml_and_rust_state_the_same_names() {
    let doc = contract();
    let map = architecture_map(&doc);
    let (yaml, roles, elsewhere) = yaml_names(&doc);

    // The source text: nothing is in one of the two files alone.
    let (keys, names) = arms_in_source();
    assert_eq!(keys, map, "architecture_map");
    assert_eq!(names, yaml, "names");
    assert_eq!(variants_in_source(), roles, "roles");

    // The functions, for every architecture and role.
    for (key, arch) in &map {
        assert_eq!(normalize_architecture(key), arch, "{key}");
    }
    let mut returned = Names::new();
    let mut add = |arch: &str, role: String, list: &[&str]| {
        if !list.is_empty() {
            let list = list.iter().map(ToString::to_string).collect();
            returned.insert((arch.to_string(), snake(&role)), list);
        }
    };
    let archs: BTreeSet<&str> = map.values().map(String::as_str).collect();
    for arch in archs {
        GLOBAL.map(|r| add(arch, format!("{r:?}"), global_names(arch, r)));
        LAYER.map(|r| add(arch, format!("{r:?}"), layer_templates(arch, r)));
        FUSED.map(|r| add(arch, format!("{r:?}"), fused_templates(arch, r)));
    }
    GLOBAL.map(|r| add("_fallback", format!("{r:?}"), global_fallback_names(r)));
    LAYER.map(|r| add("_fallback", format!("{r:?}"), layer_fallback_templates(r)));
    FUSED.map(|r| add("_fallback", format!("{r:?}"), fused_fallback_templates(r)));
    assert_eq!(returned, yaml, "what the functions return");

    // A role that Rust has no variant for: the file that reads it names its GGUF tensor.
    for (role, spec) in elsewhere {
        let source = workspace_file(&text(&spec["resolved_by"]));
        let code: Vec<&str> = source
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect();
        for name in spec["templates"]["_fallback"].as_array().expect("a list") {
            let name = text(name);
            let stem = name.trim_start_matches("blk.{n}.");
            assert!(code.iter().any(|l| l.contains(stem)), "{role}: {name}");
        }
    }
}

#[test]
fn falsify_tname_005_a_key_matches_only_its_exact_spelling() {
    let map = architecture_map(&contract());
    let mut respelled = 0;
    for key in map.keys() {
        for other in [
            key.to_lowercase(),
            key.to_uppercase(),
            format!("{key} "),
            format!(" {key}"),
            key[1..].to_string(),
        ] {
            if !map.contains_key(&other) {
                assert_eq!(normalize_architecture(&other), "llama", "{other}");
                respelled += usize::from(map[key] != "llama");
            }
        }
    }
    assert!(respelled > 100, "{respelled}");
    assert_eq!(normalize_architecture("Qwen2ForCausalLM"), "qwen2");
    assert_eq!(normalize_architecture("qwen2forcausallm"), "llama");
}

/// Tensors whose only value is their number.
struct Source(Vec<(String, f32)>);

impl TensorSource for Source {
    fn get_tensor_auto(&self, name: &str) -> Result<Vec<f32>> {
        let found = self.0.iter().find(|(n, _)| n == name);
        found
            .map(|(_, v)| vec![*v])
            .ok_or_else(|| RealizarError::UnsupportedOperation {
                operation: "get".to_string(),
                reason: name.to_string(),
            })
    }
    fn has_tensor(&self, name: &str) -> bool {
        self.0.iter().any(|(n, _)| n == name)
    }
    fn tensor_names(&self) -> Vec<&str> {
        self.0.iter().map(|(n, _)| n.as_str()).collect()
    }
    fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        self.has_tensor(name).then(|| vec![1])
    }
}

/// The names in the order of the search.
fn search_order(own: &[&str], fallback: &[&str], bare: bool) -> Vec<String> {
    let fill = |t: &&str| t.replace("{n}", "17");
    let mut order: Vec<String> = own.iter().chain(fallback).map(fill).collect();
    if bare {
        let own = own.iter().map(fill);
        order.extend(own.filter_map(|n| n.strip_prefix("model.").map(String::from)));
    }
    order
}

/// Calls `check` with a source for every subset of `order` and the value of the first name in it.
fn for_every_subset(order: &[String], check: impl Fn(&Source, Option<Vec<f32>>)) {
    assert!(order.len() < 10);
    for subset in 0..1u32 << order.len() {
        let present = (0..order.len()).filter(|i| subset >> i & 1 == 1);
        // In reverse, so that the order in the source does not help.
        let present: Vec<usize> = present.rev().collect();
        let first = present.last().map(|&i| vec![i as f32]);
        let mut tensors = vec![("other".to_string(), -1.0)];
        tensors.extend(present.iter().map(|&i| (order[i].clone(), i as f32)));
        check(&Source(tensors), first);
    }
}

#[test]
fn falsify_tname_008_names_are_tried_in_order() {
    let map = architecture_map(&contract());
    let archs: BTreeSet<&str> = map.values().map(String::as_str).collect();
    for arch in archs {
        for role in GLOBAL {
            let order = search_order(global_names(arch, role), global_fallback_names(role), true);
            for_every_subset(&order, |source, first| {
                assert_eq!(has_global(source, arch, role), first.is_some());
                assert_eq!(resolve_global_optional(source, arch, role), first);
                if first.is_none() {
                    let error = resolve_global(source, arch, role).expect_err("no name is there");
                    let tried = format!("Tried: {order:?}.");
                    assert!(error.to_string().contains(&tried), "{error} {tried}");
                }
            });
        }
        for role in LAYER {
            let fallback = layer_fallback_templates(role);
            let order = search_order(layer_templates(arch, role), fallback, true);
            for_every_subset(&order, |source, first| {
                assert_eq!(has_layer(source, arch, 17, role), first.is_some());
                assert_eq!(resolve_layer_optional(source, arch, 17, role), first);
                if first.is_none() {
                    let error = resolve_layer(source, arch, 17, role).expect_err("none is there");
                    let tried = format!("Tried: {order:?}.");
                    assert!(error.to_string().contains(&tried), "{error} {tried}");
                }
            });
        }
        for role in FUSED {
            let fallback = fused_fallback_templates(role);
            let order = search_order(fused_templates(arch, role), fallback, false);
            for_every_subset(&order, |source, first| {
                assert_eq!(has_fused(source, arch, 17, role), first.is_some());
                assert_eq!(resolve_fused(source, arch, 17, role), first);
            });
        }
    }
}
