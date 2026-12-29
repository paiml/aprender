//! GGUF v2/v3 header metadata parser for [`super::header_probe`].

use super::header_probe::{ModelFormat, ModelHeaderMeta};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;

const MAX_GGUF_KV_ENTRIES: u64 = 4096;

/// Parse a GGUF v2/v3 binary header into [`ModelHeaderMeta`].
pub(crate) fn parse_gguf_header(bytes: &[u8], file_size_bytes: u64) -> Result<ModelHeaderMeta> {
    let mut cur = ByteCursor { buf: bytes, pos: 4 };
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {version} (expected 2 or 3)");
    }
    let _tensor_count = cur.read_u64()?;
    let kv_count = cur.read_u64()?;
    if kv_count > MAX_GGUF_KV_ENTRIES {
        bail!("excessive GGUF kv_count {kv_count}");
    }

    let (mut ints, mut strs) = (HashMap::new(), HashMap::new());
    for _ in 0..kv_count {
        let key = cur.read_gguf_str()?;
        let vtype = cur.read_u32()?;
        read_gguf_val(&mut cur, vtype, Some(&key), &mut ints, &mut strs)?;
    }

    let arch = strs
        .get("general.architecture")
        .cloned()
        .context("GGUF missing 'general.architecture'")?;
    let get = |suffix: &str| ints.get(&format!("{arch}.{suffix}")).copied();
    let hidden_size = get("embedding_length").context("GGUF missing embedding_length")?;
    let num_layers = get("block_count").context("GGUF missing block_count")?;
    let heads = get("attention.head_count").unwrap_or(1);

    Ok(ModelHeaderMeta {
        format: ModelFormat::Gguf,
        is_gdn_hybrid: arch.contains("qwen3next") || arch.contains("deltanet"),
        hidden_size,
        num_layers,
        num_attention_heads: heads,
        num_kv_heads: get("attention.head_count_kv").unwrap_or(heads),
        vocab_size: get("vocab_size").unwrap_or(0),
        intermediate_size: get("feed_forward_length"),
        num_experts: get("expert_count"),
        active_experts: get("expert_used_count"),
        quant_bits: None,
        file_size_bytes,
        architecture: arch,
    })
}

fn read_gguf_val(
    cur: &mut ByteCursor<'_>,
    vtype: u32,
    key: Option<&str>,
    ints: &mut HashMap<String, u64>,
    strs: &mut HashMap<String, String>,
) -> Result<()> {
    match vtype {
        0 | 1 | 7 => cur.skip(1),
        2 | 3 => cur.skip(2),
        4 => {
            let v = u64::from(cur.read_u32()?);
            if let Some(k) = key {
                ints.insert(k.to_string(), v);
            }
            Ok(())
        }
        5 | 6 => cur.skip(4),
        8 => {
            let s = cur.read_gguf_str()?;
            if let Some(k) = key {
                strs.insert(k.to_string(), s);
            }
            Ok(())
        }
        9 => {
            let elem_type = cur.read_u32()?;
            let len = cur.read_u64()?;
            for _ in 0..len {
                read_gguf_val(cur, elem_type, None, ints, strs)?;
            }
            Ok(())
        }
        10 => {
            let v = cur.read_u64()?;
            if let Some(k) = key {
                ints.insert(k.to_string(), v);
            }
            Ok(())
        }
        11 | 12 => cur.skip(8),
        other => bail!("unknown GGUF metadata value type {other}"),
    }
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("cursor overflow")?;
        if end > self.buf.len() {
            bail!(
                "truncated binary header at offset {} (need {n} bytes)",
                self.pos
            );
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(|_| ())
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_gguf_str(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        String::from_utf8(self.take(len)?.to_vec()).context("invalid UTF-8 in GGUF string")
    }
}
