
impl LlamaTokenizer {
    /// Load tokenizer from GGUF file bytes.
    ///
    /// Extracts vocabulary from GGUF metadata:
    /// - `tokenizer.ggml.tokens` - vocabulary strings
    /// - `tokenizer.ggml.scores` - token priorities
    /// - `tokenizer.ggml.bos_token_id` - BOS token
    /// - `tokenizer.ggml.eos_token_id` - EOS token
    /// - `tokenizer.ggml.unknown_token_id` - UNK token
    ///
    /// # Errors
    /// Returns error if GGUF is invalid or missing tokenizer data.
    pub fn from_gguf_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 24 {
            return Err(AprenderError::FormatError {
                message: "GGUF data too short".to_string(),
            });
        }

        // Verify magic
        if data.get(0..4) != Some(b"GGUF".as_slice()) {
            return Err(AprenderError::FormatError {
                message: "Invalid GGUF magic".to_string(),
            });
        }

        // Parse header
        let raw_metadata_count = u64::from_le_bytes(
            data[16..24]
                .try_into()
                .map_err(|_| AprenderError::FormatError {
                    message: "Failed to read metadata count".to_string(),
                })?,
        );
        let metadata_count = usize::try_from(raw_metadata_count).unwrap_or(usize::MAX);

        // Parse metadata
        let mut offset = 24usize;
        let mut tokens: Option<Vec<String>> = None;
        let mut scores: Option<Vec<f32>> = None;
        let mut bos_token_id: u32 = 1;
        let mut eos_token_id: u32 = 2;
        let mut unk_token_id: u32 = 0;
        let mut tokenizer_model = TokenizerModel::SentencePiece; // Default

        for _ in 0..metadata_count {
            let (key, val_type, new_offset) = match Self::read_metadata_key(data, offset)? {
                Some(v) => v,
                None => break,
            };
            offset = new_offset;

            offset = Self::apply_metadata_field(
                data, offset, &key, val_type,
                &mut tokens, &mut scores,
                &mut bos_token_id, &mut eos_token_id, &mut unk_token_id,
                &mut tokenizer_model,
            )?;
        }

        let tokens = tokens.ok_or_else(|| AprenderError::FormatError {
            message: "Missing tokenizer.ggml.tokens in GGUF".to_string(),
        })?;

        let scores = scores.unwrap_or_else(|| vec![0.0; tokens.len()]);

        let mut tokenizer = Self::new(tokens, scores, bos_token_id, eos_token_id, unk_token_id)?;
        tokenizer.set_model(tokenizer_model);
        Ok(tokenizer)
    }

    /// Read a GGUF metadata key and value type, returning (key, val_type, new_offset).
    /// `Err` when the key length exceeds the bytes left (checked before any slice arithmetic);
    /// `Ok(None)` on plain truncation.
    fn read_metadata_key(data: &[u8], mut offset: usize) -> Result<Option<(String, u32, usize)>> {
        if !Self::fits(data, offset, 8) { return Ok(None); }
        let key_len = u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap_or([0; 8]));
        offset += 8;
        let remaining = data.len().saturating_sub(offset);
        let key_len = usize::try_from(key_len).unwrap_or(usize::MAX);
        if key_len > remaining {
            return Err(AprenderError::FormatError {
                message: format!(
                    "GGUF metadata key length {key_len} exceeds the {remaining} bytes left"
                ),
            });
        }
        let key = String::from_utf8_lossy(&data[offset..offset + key_len]).to_string();
        offset += key_len;
        if !Self::fits(data, offset, 4) { return Ok(None); }
        let val_type = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4]));
        offset += 4;
        Ok(Some((key, val_type, offset)))
    }

    /// Read a little-endian `u64` at `offset` (caller must ensure `fits(data, offset, 8)`).
    fn read_u64_at(data: &[u8], offset: usize) -> u64 {
        u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap_or([0; 8]))
    }

    /// Parse and bounds-check an array element count at `offset` (requires `fits(data, offset, 8)`).
    fn bounded_array_count(
        data: &[u8],
        offset: usize,
        elem_min_bytes: usize,
        kind: &str,
    ) -> Result<usize> {
        let raw_count = Self::read_u64_at(data, offset);
        let remaining = data.len().saturating_sub(offset + 8);
        usize::try_from(raw_count)
            .ok()
            .filter(|&c| c <= remaining / elem_min_bytes)
            .ok_or_else(|| AprenderError::FormatError {
                message: format!(
                    "GGUF {kind} array count {raw_count} exceeds remaining {remaining} bytes"
                ),
            })
    }

    /// True when `len` bytes starting at `offset` lie inside `data`. Checked, so a hostile
    /// length cannot wrap the addition.
    fn fits(data: &[u8], offset: usize, len: usize) -> bool {
        offset.checked_add(len).is_some_and(|end| end <= data.len())
    }

    /// Read a u32 from GGUF data at offset (val_type == 4).
    fn read_u32_field(data: &[u8], offset: usize, val_type: u32) -> Option<(u32, usize)> {
        if val_type == 4 && Self::fits(data, offset, 4) {
            let val = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4]));
            Some((val, offset + 4))
        } else {
            None
        }
    }

    /// Read a string from GGUF data at offset (val_type == 8).
    fn read_string_field(data: &[u8], offset: usize, val_type: u32) -> Option<(String, usize)> {
        if val_type == 8 && Self::fits(data, offset, 8) {
            let str_len = usize::try_from(Self::read_u64_at(data, offset)).ok()?;
            let new_offset = offset + 8;
            if Self::fits(data, new_offset, str_len) {
                let s = String::from_utf8_lossy(&data[new_offset..new_offset + str_len]).to_string();
                return Some((s, new_offset + str_len));
            }
        }
        None
    }

    /// Try to read a u32 field, writing it to `target` if present. Returns new offset.
    fn try_apply_u32(data: &[u8], offset: usize, val_type: u32, target: &mut u32) -> Option<usize> {
        let (val, off) = Self::read_u32_field(data, offset, val_type)?;
        *target = val;
        Some(off)
    }

    /// Apply a single GGUF metadata field to tokenizer state.
    #[allow(clippy::too_many_arguments)]
    fn apply_metadata_field(
        data: &[u8],
        offset: usize,
        key: &str,
        val_type: u32,
        tokens: &mut Option<Vec<String>>,
        scores: &mut Option<Vec<f32>>,
        bos_token_id: &mut u32,
        eos_token_id: &mut u32,
        unk_token_id: &mut u32,
        tokenizer_model: &mut TokenizerModel,
    ) -> Result<usize> {
        match key {
            "tokenizer.ggml.tokens" if val_type == 9 => {
                let (arr, off) = Self::parse_string_array(data, offset)?;
                *tokens = Some(arr);
                Ok(off)
            }
            "tokenizer.ggml.scores" if val_type == 9 => {
                let (arr, off) = Self::parse_f32_array(data, offset)?;
                *scores = Some(arr);
                Ok(off)
            }
            "tokenizer.ggml.bos_token_id" => Ok(
                Self::try_apply_u32(data, offset, val_type, bos_token_id)
                    .unwrap_or_else(|| Self::skip_value(data, offset, val_type))
            ),
            "tokenizer.ggml.eos_token_id" => Ok(
                Self::try_apply_u32(data, offset, val_type, eos_token_id)
                    .unwrap_or_else(|| Self::skip_value(data, offset, val_type))
            ),
            "tokenizer.ggml.unknown_token_id" => Ok(
                Self::try_apply_u32(data, offset, val_type, unk_token_id)
                    .unwrap_or_else(|| Self::skip_value(data, offset, val_type))
            ),
            "tokenizer.ggml.model" => {
                if let Some((s, off)) = Self::read_string_field(data, offset, val_type) {
                    if s == "gpt2" { *tokenizer_model = TokenizerModel::Gpt2; }
                    return Ok(off);
                }
                Ok(Self::skip_value(data, offset, val_type))
            }
            _ => Ok(Self::skip_value(data, offset, val_type)),
        }
    }

    fn parse_string_array(data: &[u8], mut offset: usize) -> Result<(Vec<String>, usize)> {
        if !Self::fits(data, offset, 12) {
            return Err(AprenderError::FormatError {
                message: "Array header too short".to_string(),
            });
        }

        let elem_type = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4]));
        offset += 4;

        if elem_type != 8 {
            return Err(AprenderError::FormatError {
                message: format!("Expected string array (type 8), got type {elem_type}"),
            });
        }

        let count = Self::bounded_array_count(data, offset, 8, "string")?;
        offset += 8;

        let mut result = Vec::with_capacity(count);

        for _ in 0..count {
            if !Self::fits(data, offset, 8) {
                break;
            }
            let Ok(str_len) = usize::try_from(Self::read_u64_at(data, offset)) else {
                break;
            };
            offset += 8;

            if !Self::fits(data, offset, str_len) {
                break;
            }
            let s = String::from_utf8_lossy(&data[offset..offset + str_len]).to_string();
            offset += str_len;
            result.push(s);
        }

        Ok((result, offset))
    }

    fn parse_f32_array(data: &[u8], mut offset: usize) -> Result<(Vec<f32>, usize)> {
        if !Self::fits(data, offset, 12) {
            return Err(AprenderError::FormatError {
                message: "Array header too short".to_string(),
            });
        }

        let elem_type = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4]));
        offset += 4;

        if elem_type != 6 {
            return Err(AprenderError::FormatError {
                message: format!("Expected f32 array (type 6), got type {elem_type}"),
            });
        }

        let count = Self::bounded_array_count(data, offset, 4, "f32")?;
        offset += 8;
        let mut result = Vec::with_capacity(count);

        for _ in 0..count {
            if !Self::fits(data, offset, 4) {
                break;
            }
            let f = f32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4]));
            offset += 4;
            result.push(f);
        }

        Ok((result, offset))
    }

    /// Return the byte size of a single GGUF scalar value for the given type.
    ///
    /// GH-439 (poka-yoke): Explicit GGUF spec type codes (0-12).
    /// Returns 0 for non-scalar types (string=8, array=9) and unknown types.
    fn gguf_scalar_size(val_type: u32) -> usize {
        match val_type {
            0 | 1 | 7 => 1,   // u8, i8, bool
            2 | 3 => 2,       // u16, i16
            4..=6 => 4,        // u32, i32, f32
            10..=12 => 8,      // u64, i64, f64
            8 | 9 => 0,       // string, array — not scalar, handled separately
            _ => {
                eprintln!(
                    "[GH-439] gguf_scalar_size: unknown GGUF value type {} — \
                     returning 0 (will skip value)",
                    val_type
                );
                0
            }
        }
    }

    /// Skip a GGUF string at `offset`, returning new offset.
    fn skip_gguf_string(data: &[u8], offset: usize) -> usize {
        if !Self::fits(data, offset, 8) {
            return data.len();
        }
        let Ok(len) = usize::try_from(Self::read_u64_at(data, offset)) else {
            return data.len();
        };
        let start = offset + 8;
        if Self::fits(data, start, len) { start + len } else { data.len() }
    }

    /// Skip `count` variable-length elements (each at least `min_bytes`), stopping at `data.len()`.
    fn skip_var_array(
        data: &[u8],
        mut offset: usize,
        count: usize,
        min_bytes: usize,
        step: impl Fn(&[u8], usize) -> usize,
    ) -> usize {
        if count > data.len().saturating_sub(offset) / min_bytes {
            return data.len();
        }
        for _ in 0..count {
            offset = step(data, offset);
            if offset >= data.len() {
                return data.len();
            }
        }
        offset
    }

    /// Skip a GGUF array at `offset`, returning new offset.
    fn skip_gguf_array(data: &[u8], offset: usize) -> usize {
        Self::skip_gguf_array_depth(data, offset, 0)
    }

    fn skip_gguf_array_depth(data: &[u8], mut offset: usize, depth: usize) -> usize {
        const MAX_ARRAY_DEPTH: usize = 32;
        if !Self::fits(data, offset, 12) {
            return data.len();
        }
        let elem_type = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4]));
        offset += 4;
        let Ok(count) = usize::try_from(Self::read_u64_at(data, offset)) else {
            return data.len();
        };
        offset += 8;

        let elem_size = Self::gguf_scalar_size(elem_type);
        if elem_size > 0 {
            return count
                .checked_mul(elem_size)
                .map_or(data.len(), |b| offset.saturating_add(b).min(data.len()));
        }
        match elem_type {
            8 => Self::skip_var_array(data, offset, count, 8, Self::skip_gguf_string),
            9 if depth < MAX_ARRAY_DEPTH => {
                Self::skip_var_array(data, offset, count, 12, |d, o| {
                    Self::skip_gguf_array_depth(d, o, depth + 1)
                })
            }
            9 => data.len(),
            _ => offset,
        }
    }

    /// GH-439 (poka-yoke): Explicit GGUF value type handling.
    /// Unknown types log a warning instead of silently returning unchanged offset.
    fn skip_value(data: &[u8], offset: usize, val_type: u32) -> usize {
        let scalar = Self::gguf_scalar_size(val_type);
        if scalar > 0 { return offset.saturating_add(scalar); }
        match val_type {
            8 => Self::skip_gguf_string(data, offset),
            9 => Self::skip_gguf_array(data, offset),
            _ => {
                eprintln!(
                    "[GH-439] skip_value: unknown GGUF value type {} at offset {} — \
                     cannot determine size, parsing may be corrupted",
                    val_type, offset
                );
                offset
            }
        }
    }
}

// ============================================================================
// Tests (EXTREME TDD - Falsification Tests First)
// ============================================================================

#[cfg(test)]
mod tests;
