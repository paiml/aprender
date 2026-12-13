//! Qwen4 (`qwen4_exp`) MTP head validation, skipping, and training refusal (#8638 G5).

use crate::error::{Error, Result};
use aprender::serialization::apr::AprTensorDescriptor;

/// True if `name` addresses a `qwen4_exp` MTP head tensor (`mtp.*`, `nextn.*`, `*.<N>.nextn.*`).
pub fn is_mtp_tensor_name(name: &str) -> bool {
    if name.starts_with("mtp.") || name.starts_with("nextn.") {
        return true;
    }
    name.strip_prefix("blk.")
        .or_else(|| name.strip_prefix("model.layers."))
        .and_then(|r| r.split_once('.'))
        .is_some_and(|(i, r)| {
            !i.is_empty()
                && i.bytes().all(|b| b.is_ascii_digit())
                && r.len() > 6
                && r.starts_with("nextn.")
        })
}

/// True if `name` explicitly targets an MTP head module for training.
pub fn is_mtp_target_name(name: &str) -> bool {
    let k = name.trim().to_ascii_lowercase();
    matches!(k.as_str(), "mtp" | "mtp_head" | "mtp-head" | "nextn" | "nextn_head" | "eh_proj")
        || k.starts_with("mtp_")
        || k.starts_with("nextn_")
        || is_mtp_tensor_name(&k)
}

/// Named refusal error for requesting MTP head training (`#8638` G5).
pub fn refuse_mtp_training(subject: &str) -> Error {
    Error::ConfigError(format!(
        "MTP head training unsupported for qwen4_exp: '{subject}' requests `mtp` head, refused by name"
    ))
}

fn check_mtp_shape(n: &str, shape: &[usize], bytes: usize, src: &str) -> Result<()> {
    if !shape.is_empty() && !shape.contains(&0) && bytes > 0 {
        return Ok(());
    }
    Err(Error::ConfigError(format!("Invalid MTP tensor '{n}' in {src}: shape {shape:?}")))
}

pub(crate) fn validate_st_mtp(
    t: &safetensors::SafeTensors<'_>,
    n: &str,
    p: &std::path::Path,
) -> Result<()> {
    let v =
        t.tensor(n).map_err(|e| Error::ConfigError(format!("Invalid MTP tensor '{n}': {e}")))?;
    check_mtp_shape(n, v.shape(), v.data().len(), &p.display().to_string())
}

pub(crate) fn validate_mtp_skip(skipped: usize, remaining: usize, src: &str) -> Result<()> {
    if skipped == 0 {
        return Ok(());
    }
    eprintln!("  [qwen4_exp] Skipped {skipped} MTP tensor(s) from {src} (mtp unsupported)");
    if remaining > 0 {
        return Ok(());
    }
    Err(Error::ConfigError(format!(
        "Checkpoint {src} has only {skipped} `mtp` tensor(s), no trunk; MTP training unsupported"
    )))
}

pub(crate) fn partition_apr_trunk<'a>(
    descs: &'a [AprTensorDescriptor],
    src: &str,
) -> Result<Vec<&'a AprTensorDescriptor>> {
    let (mtp, trunk): (Vec<_>, Vec<_>) = descs.iter().partition(|d| is_mtp_tensor_name(&d.name));
    for d in &mtp {
        check_mtp_shape(&d.name, &d.shape, d.size, src)?;
    }
    validate_mtp_skip(mtp.len(), trunk.len(), src)?;
    Ok(trunk)
}

/// Validate `config.json` MTP fields: refuse explicit MTP training, skip/log MTP layers.
pub fn validate_hf_mtp_config(hf: &serde_json::Value) -> Result<()> {
    let t = hf.get("text_config").unwrap_or(hf);
    let b = |v: &serde_json::Value, k: &str| v[k].as_bool() == Some(true);
    if b(hf, "train_mtp") || b(hf, "mtp_training") || b(t, "train_mtp") || b(&t["mtp"], "train") {
        return Err(refuse_mtp_training("config.json train_mtp"));
    }
    let mtp = t["mtp_num_hidden_layers"]
        .as_u64()
        .or_else(|| t["num_nextn_predict_layers"].as_u64())
        .or_else(|| t["mtp"]["num_hidden_layers"].as_u64())
        .unwrap_or(0);
    if mtp > 0 && t["num_hidden_layers"].as_u64() == Some(0) {
        return Err(refuse_mtp_training("config.json mtp-only"));
    }
    if mtp > 0 {
        eprintln!("  [qwen4_exp] Skipping {mtp} MTP layer(s) (`mtp`) (unsupported)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::finetune::instruct_pipeline::LoraModule;
    use crate::lora::LoRAConfig;
    use crate::transformer::{
        load_safetensors_weights as load_st, Architecture::Auto, Transformer, TransformerConfig,
    };
    use aprender::serialization::apr::AprWriter;
    use safetensors::{serialize, tensor::Dtype::F32, tensor::TensorView};

    fn assert_mtp(msg: &str) {
        let low = msg.to_ascii_lowercase();
        assert!(low.contains("mtp") && low.contains("unsupported"), "got: {msg}");
    }

    #[test]
    fn mtp_head_refused_by_name_and_skipped_with_validation() {
        for bad in ["mtp", "mtp_head", "nextn", "mtp.eh_proj"] {
            assert_mtp(&LoraModule::parse_list(&["q_proj", bad]).expect_err("r").to_string());
        }
        let lc = LoRAConfig::new(8, 8.0).all_linear_layers();
        assert!(!lc.should_apply("mtp.eh_proj", None) && lc.should_apply("q_proj", Some(0)));
        assert!(!lc.should_apply("blk.40.nextn.eh_proj", Some(40)));

        let (dir, b) = (tempfile::tempdir().expect("tmp"), [0u8; 16]);
        let st = |f: &str, items: &[(&str, &[usize], &[u8])]| {
            let it =
                items.iter().map(|(k, d, p)| (*k, TensorView::new(F32, d.to_vec(), p).expect("v")));
            let p = dir.path().join(f);
            std::fs::write(&p, serialize(it, None).expect("s")).expect("w");
            load_st(&p, Auto)
        };
        let (b1, s1) = (&b[..8], &[2usize][..]);
        let ok = [("model.norm.weight", s1, b1), ("mtp.enorm.weight", s1, b1)];
        let w = st("ok.safetensors", &ok).expect("ok");
        assert!(w.len() == 1 && w.contains_key("model.norm.weight"));
        let st_err = |f, it| st(f, it).expect_err("e").to_string();
        let mtp = [("mtp.eh_proj.weight", &[2usize, 2][..], &b[..])];
        assert_mtp(&st_err("m.safetensors", &mtp));
        let bad = [("model.norm.weight", s1, b1), ("mtp.eh_proj.weight", &[0, 2], &[])];
        assert!(st_err("b.safetensors", &bad).contains("mtp.eh_proj.weight"));

        let (cfg, mut aw, mut am) = (TransformerConfig::tiny(), AprWriter::new(), AprWriter::new());
        for (k, t) in Transformer::new(&cfg).named_parameters() {
            aw.add_tensor_f32(k, vec![t.len()], t.data().as_slice().expect("s"));
        }
        aw.add_tensor_f32("mtp.eh_proj.weight", vec![4], &[1.0; 4]);
        aw.add_tensor_f32("blk.2.nextn.enorm.weight", vec![4], &[1.0; 4]);
        am.add_tensor_f32("mtp.eh_proj.weight", vec![4, 4], &[0.1; 16]);
        let apr = |f: &str, w: AprWriter| {
            let p = dir.path().join(f);
            std::fs::write(&p, w.to_bytes().expect("b")).expect("w");
            Transformer::from_apr(&p, &cfg)
        };
        assert!(apr("ok.apr", aw).is_ok());
        assert_mtp(&apr("m.apr", am).err().expect("r").to_string());
    }
}
