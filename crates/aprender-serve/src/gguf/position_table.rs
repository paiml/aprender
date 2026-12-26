//! The table of learned positions of a model file, for every loader.

use super::types::GGUFModel;
use crate::error::{RealizarError, Result};
use crate::gguf::GGUFConfig;

/// Names of the table: that of GGUF, an older one, and that of the aprender export.
pub(crate) const POSITION_TABLE_NAMES: [&str; 3] = [
    "position_embd.weight",
    "token_pos_embd.weight",
    "model.position_embedding.weight",
];

/// The table of a GGUF file, under the first of its names that the file has.
///
/// # Errors
///
/// For an architecture with absolute positions: if the file has no table, or one that cannot be
/// read or does not hold whole rows.
pub(crate) fn from_gguf(
    model: &GGUFModel,
    data: &[u8],
    config: &GGUFConfig,
) -> Result<Option<Vec<f32>>> {
    let table = POSITION_TABLE_NAMES
        .iter()
        .find(|name| model.tensors.iter().any(|t| t.name == **name))
        .map(|name| model.get_tensor_f32(name, data));
    if config.constraints.uses_absolute_positions() {
        checked(table.transpose()?, config)
    } else {
        Ok(table.and_then(Result::ok))
    }
}

/// `table`, if the architecture can run with it. Without its table a model with absolute positions
/// gives the same embedding to a word wherever it stands, and wrong text without an error.
///
/// # Errors
///
/// For an architecture with absolute positions: if there is no table, or not in whole rows.
pub(crate) fn checked(table: Option<Vec<f32>>, config: &GGUFConfig) -> Result<Option<Vec<f32>>> {
    if !config.constraints.uses_absolute_positions() {
        return Ok(table);
    }
    let len = table.as_ref().map_or(0, Vec::len);
    if len == 0 || config.hidden_dim == 0 || len % config.hidden_dim != 0 {
        return Err(RealizarError::FormatError {
            reason: format!(
                "Architecture '{}' has learned positions, but the file holds {len} values for them \
                 and a row has {} (looked for {})",
                config.architecture,
                config.hidden_dim,
                POSITION_TABLE_NAMES.join(", ")
            ),
        });
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_factory::build_minimal_llama_gguf_with;
    use crate::gguf::{GGUFTransformer, QuantizedGGUFTransformer};

    /// Bytes of a one-layer model of `arch`, 32 wide, with an optional position tensor.
    fn file(arch: &str, table: Option<(&str, &[u64])>) -> Vec<u8> {
        build_minimal_llama_gguf_with(8, 32, 64, 4, 4, |b| {
            let b = b
                .architecture(arch)
                .hidden_dim(arch, 32)
                .num_layers(arch, 1)
                .num_heads(arch, 4)
                .num_kv_heads(arch, 4)
                .context_length(arch, 4)
                .rms_epsilon(arch, 1e-5)
                .ffn_hidden_dim(arch, 64);
            match table {
                Some((name, dims)) => {
                    let len = dims.iter().product::<u64>();
                    let values: Vec<f32> = (0..len).map(|i| i as f32).collect();
                    b.add_f32_tensor(name, dims, &values)
                },
                None => b,
            }
        })
    }

    /// The tables that the f32 and the quantized loader find, or their errors.
    fn load(data: &[u8]) -> [std::result::Result<Option<Vec<f32>>, String>; 2] {
        let model = GGUFModel::from_bytes(data).expect("parses");
        [
            GGUFTransformer::from_gguf(&model, data).map(|t| t.position_embedding),
            QuantizedGGUFTransformer::from_gguf(&model, data).map(|t| t.position_embedding),
        ]
        .map(|r| r.map_err(|e| e.to_string()))
    }

    /// FALSIFY-POS-007: both loaders find the table under each name, the one of GGUF first.
    #[test]
    fn falsify_pos_007_every_loader_finds_the_table() {
        let expected: Vec<f32> = (0..4 * 32).map(|i| i as f32).collect();
        for name in POSITION_TABLE_NAMES {
            for found in load(&file("gpt2", Some((name, &[4, 32])))) {
                assert_eq!(found, Ok(Some(expected.clone())), "{name}");
            }
        }
    }

    /// FALSIFY-POS-008: a GPT-2 file without a table, or with one of broken rows, does not load. A
    /// file whose architecture has no such table does.
    #[test]
    fn falsify_pos_008_no_table_is_an_error() {
        let broken: [(&str, &[u64]); 1] = [(POSITION_TABLE_NAMES[0], &[4, 31])];
        for data in [file("gpt2", None), file("gpt2", Some(broken[0]))] {
            for found in load(&data) {
                let error = found.expect_err("no positions");
                assert!(error.contains("learned positions"), "{error}");
            }
        }
        for found in load(&file("llama", None)) {
            assert_eq!(found, Ok(None));
        }
    }
}
