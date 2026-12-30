impl GgufReader {
    /// Load and parse a GGUF file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path.as_ref()).map_err(AprenderError::Io)?;
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(AprenderError::Io)?;
        Self::from_bytes(data)
    }

    /// Parse ONLY the GGUF header, metadata KV table, and tensor index without
    /// reading any tensor payload bytes (Q4-VERB-01 / Q4-VERB-01b).
    ///
    /// Uses a 256 KiB `BufReader` to collapse ~500k vocab-string syscalls to ~42
    /// sequential reads (< 30 ms even over SMB).
    pub fn from_file_header<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref()).map_err(AprenderError::Io)?;
        Self::from_reader_header(std::io::BufReader::with_capacity(256 * 1024, file))
    }

    /// Stream ONLY the exact GGUF header, KV metadata, and tensor table from `reader`,
    /// stopping strictly at or before `data_offset` (zero tensor payload bytes read).
    pub fn from_reader_header<R: Read>(mut reader: R) -> Result<Self> {
        let mut buf = Vec::with_capacity(4096);
        read_exact_append(&mut reader, &mut buf, 24)?;
        let (_ver, tensor_count, kv_count) = Self::parse_header(&buf)?;
        for _ in 0..kv_count {
            read_gguf_str_bytes(&mut reader, &mut buf)?;
            let off = read_exact_append(&mut reader, &mut buf, 4)?;
            let vt = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4]));
            read_gguf_val_bytes(&mut reader, &mut buf, vt, 0)?;
        }
        for _ in 0..tensor_count {
            read_gguf_str_bytes(&mut reader, &mut buf)?;
            let off = read_exact_append(&mut reader, &mut buf, 4)?;
            let n_dims =
                u32::from_le_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4])) as usize;
            let tail = n_dims
                .checked_mul(8)
                .and_then(|b| b.checked_add(12))
                .ok_or_else(|| AprenderError::FormatError {
                    message: "GGUF tensor dims overflow".to_string(),
                })?;
            read_exact_append(&mut reader, &mut buf, tail)?;
        }
        Self::from_bytes_keep(buf, false)
    }

    /// Load a GGUF file preserving ALL metadata keys (no architecture
    /// whitelist).
    ///
    /// Used by the sharded-GGUF merge ([`super::merge::merge_gguf_shards`]) so
    /// arbitrary `<arch>.*` config keys (gemma.*, phi3.*, deepseek2.*, …)
    /// survive into the merged file — otherwise the merged model is unloadable
    /// for any architecture outside the parse whitelist.
    pub fn from_file_full<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path.as_ref()).map_err(AprenderError::Io)?;
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(AprenderError::Io)?;
        Self::from_bytes_keep(data, true)
    }

    /// Parse GGUF from bytes (whitelist metadata — back-compat default).
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        Self::from_bytes_keep(data, false)
    }

    /// Parse GGUF from bytes. When `keep_all` is true EVERY metadata key goes to
    /// `metadata`; otherwise only `tokenizer.` / `general.` / known-arch keys do,
    /// and the rest go to `display_only_metadata` (#3733). No key is dropped.
    pub fn from_bytes_keep(data: Vec<u8>, keep_all: bool) -> Result<Self> {
        let mut reader = Self::from_slice_header(&data, keep_all)?;
        reader.data = data;
        Ok(reader)
    }

    /// Parse the header, metadata and tensor table of `raw`, the bytes of a whole GGUF
    /// file, without keeping a copy of it: `data` stays empty, so tensors are read with
    /// [`Self::get_tensor_f32_from_slice`].
    ///
    /// This is the parser behind [`Self::from_bytes_keep`], so a malformed header gives
    /// the same error either way.
    pub fn from_slice_header(raw: &[u8], keep_all: bool) -> Result<Self> {
        let (version, tensor_count, metadata_kv_count) = Self::parse_header(raw)?;
        let (metadata, display_only_metadata, offset) =
            Self::parse_metadata(raw, 24, metadata_kv_count, keep_all)?;
        let (tensors, offset) = Self::parse_tensor_infos(raw, offset, tensor_count)?;

        // Align to GGUF_DEFAULT_ALIGNMENT for tensor data
        let padding = padding_for_alignment(offset, GGUF_DEFAULT_ALIGNMENT);
        let data_offset = offset + padding;

        Ok(Self {
            data: Vec::new(),
            version,
            tensor_count,
            tensors,
            data_offset,
            metadata,
            display_only_metadata,
        })
    }

    /// Check size and magic, then read `(version, tensor_count, metadata_kv_count)`.
    fn parse_header(data: &[u8]) -> Result<(u32, u64, u64)> {
        if data.len() < 24 {
            return Err(AprenderError::FormatError {
                message: "GGUF file too small (< 24 bytes)".to_string(),
            });
        }

        // Check magic (GH-183: Enhanced error message for debugging)
        let magic = read_u32(data, 0)?;
        if magic != GGUF_MAGIC {
            // Show both hex and ASCII for easier debugging
            let magic_bytes = &data[0..4.min(data.len())];
            let magic_ascii: String = magic_bytes
                .iter()
                .map(|&b| if b.is_ascii_graphic() { b as char } else { '.' })
                .collect();
            return Err(AprenderError::FormatError {
                message: format!(
                    "Invalid GGUF magic: 0x{magic:08X} (bytes: {magic_bytes:02X?}, ascii: \"{magic_ascii}\"), \
                     expected 0x{GGUF_MAGIC:08X} (\"GGUF\")"
                ),
            });
        }

        let version = read_u32(data, 4)?;
        let tensor_count = read_u64(data, 8)?;
        let metadata_kv_count = read_u64(data, 16)?;

        // BUG-GGUF-001 FIX: Validate counts before allocation to prevent OOM attacks
        if tensor_count > MAX_TENSOR_COUNT {
            return Err(AprenderError::FormatError {
                message: format!(
                    "GGUF tensor_count {} exceeds maximum allowed {} (possible corrupted/malicious file)",
                    tensor_count, MAX_TENSOR_COUNT
                ),
            });
        }
        if metadata_kv_count > MAX_METADATA_COUNT {
            return Err(AprenderError::FormatError {
                message: format!(
                    "GGUF metadata_kv_count {} exceeds maximum allowed {} (possible corrupted/malicious file)",
                    metadata_kv_count, MAX_METADATA_COUNT
                ),
            });
        }
        Ok((version, tensor_count, metadata_kv_count))
    }

    /// Keys the config accessors read: tokenizer, general and per-arch keys
    /// for full model config.
    fn is_config_key(key: &str) -> bool {
        const PREFIXES: [&str; 9] = [
            "tokenizer.",
            "general.",
            "llama.",
            "qwen2.",
            "qwen3.",
            "phi.",
            "mistral.",
            "gpt2.",
            // APR-EMBED-001 EG-6: else `apr import` reads hidden_dim 0.
            "gemma-embedding2.",
        ];
        PREFIXES.iter().any(|p| key.starts_with(p))
    }

    /// Parse the metadata section. Returns `(metadata, display_only, end_offset)`.
    #[allow(clippy::type_complexity)]
    fn parse_metadata(
        data: &[u8],
        mut offset: usize,
        metadata_kv_count: u64,
        keep_all: bool,
    ) -> Result<(
        BTreeMap<String, GgufValue>,
        BTreeMap<String, GgufValue>,
        usize,
    )> {
        let mut metadata = BTreeMap::new();
        let mut display_only_metadata = BTreeMap::new();
        for _ in 0..metadata_kv_count {
            // Read key
            let (key, key_len) = read_string(data, offset)?;
            offset += key_len;

            // Read value type
            let value_type = read_u32(data, offset)?;
            offset += 4;

            let (value, value_len) = read_metadata_value(data, offset, value_type)?;
            offset += value_len;
            if keep_all || Self::is_config_key(&key) {
                metadata.insert(key, value);
            } else {
                // #3733: kept, not skipped. `apr inspect` must show every key the
                // header carries; only the config accessors are kept to the list.
                display_only_metadata.insert(key, value);
            }
        }
        Ok((metadata, display_only_metadata, offset))
    }

    /// Parse the tensor info section. Returns `(tensors, end_offset)`.
    fn parse_tensor_infos(
        data: &[u8],
        mut offset: usize,
        tensor_count: u64,
    ) -> Result<(Vec<GgufTensorMeta>, usize)> {
        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            // Read name
            let (name, name_len) = read_string(data, offset)?;
            offset += name_len;

            // Read n_dims
            let n_dims = read_u32(data, offset)?;
            offset += 4;

            // BUG-GGUF-001 FIX: Validate n_dims to prevent allocation attacks
            if n_dims > MAX_DIMS {
                return Err(AprenderError::FormatError {
                    message: format!(
                        "Tensor '{}' has {} dimensions, exceeds maximum {} (possible corrupted file)",
                        name, n_dims, MAX_DIMS
                    ),
                });
            }

            // Read dimensions
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(data, offset)?);
                offset += 8;
            }

            // Read dtype
            let dtype = read_u32(data, offset)?;
            offset += 4;

            // Read offset
            let tensor_offset = read_u64(data, offset)?;
            offset += 8;

            tensors.push(GgufTensorMeta {
                name,
                dims,
                dtype,
                offset: tensor_offset,
            });
        }
        Self::refuse_duplicate_names(&tensors)?;
        Ok((tensors, offset))
    }

    /// Refuse a tensor table that names one tensor twice, as the APR v2 reader does.
    ///
    /// A lookup by name returns the first entry, so nothing would ever read or check the
    /// second one, and a conversion would drop it.
    fn refuse_duplicate_names(tensors: &[GgufTensorMeta]) -> Result<()> {
        let mut seen = std::collections::HashSet::with_capacity(tensors.len());
        match tensors.iter().find(|t| !seen.insert(t.name.as_str())) {
            None => Ok(()),
            Some(twice) => Err(AprenderError::FormatError {
                message: format!(
                    "GGUF tensor table names tensor '{}' twice (corrupt file)",
                    twice.name
                ),
            }),
        }
    }

    /// Get vocabulary tokens from metadata
    ///
    /// Returns the token strings indexed by token ID.
    /// Uses "tokenizer.ggml.tokens" key from GGUF metadata.
    #[must_use]
    pub fn vocabulary(&self) -> Option<Vec<String>> {
        if let Some(GgufValue::ArrayString(tokens)) = self.metadata.get("tokenizer.ggml.tokens") {
            if tokens.is_empty() {
                None
            } else {
                Some(tokens.clone())
            }
        } else {
            None
        }
    }

    /// Get tokenizer model type (e.g., "llama", "gpt2")
    #[must_use]
    pub fn tokenizer_model(&self) -> Option<String> {
        if let Some(GgufValue::String(model)) = self.metadata.get("tokenizer.ggml.model") {
            Some(model.clone())
        } else {
            None
        }
    }

    /// Get BOS (beginning of sequence) token ID
    #[must_use]
    pub fn bos_token_id(&self) -> Option<u32> {
        if let Some(GgufValue::Uint32(id)) = self.metadata.get("tokenizer.ggml.bos_token_id") {
            Some(*id)
        } else {
            None
        }
    }

    /// Get EOS (end of sequence) token ID
    #[must_use]
    pub fn eos_token_id(&self) -> Option<u32> {
        if let Some(GgufValue::Uint32(id)) = self.metadata.get("tokenizer.ggml.eos_token_id") {
            Some(*id)
        } else {
            None
        }
    }

    /// Get BPE merge rules from metadata (PMAT-171)
    ///
    /// Returns the merge rules as "token1 token2" strings for BPE encoding.
    /// Uses "tokenizer.ggml.merges" key from GGUF metadata.
    #[must_use]
    pub fn merges(&self) -> Option<Vec<String>> {
        if let Some(GgufValue::ArrayString(merges)) = self.metadata.get("tokenizer.ggml.merges") {
            if merges.is_empty() {
                None
            } else {
                Some(merges.clone())
            }
        } else {
            None
        }
    }

    /// Validate a raw `general.architecture` identifier: must be non-empty ASCII graphic
    /// (`0x21..=0x7E`), rejecting empty, whitespace/padding, control (`Cc`), and invisible
    /// Unicode format (`Cf`/`Zs`: BOM, ZWSP, WJ, NBSP) strings without mutating the value.
    #[must_use]
    pub(crate) fn valid_architecture(raw: &str) -> Option<&str> {
        (!raw.is_empty() && raw.bytes().all(|b| b.is_ascii_graphic())).then_some(raw)
    }

    /// Get general architecture name (e.g., "llama", "qwen2")
    #[must_use]
    pub fn architecture(&self) -> Option<String> {
        if let Some(GgufValue::String(arch)) = self.metadata.get("general.architecture") {
            return Self::valid_architecture(arch).map(str::to_string);
        }
        None
    }

    /// Get model name from metadata
    #[must_use]
    pub fn model_name(&self) -> Option<String> {
        if let Some(GgufValue::String(name)) = self.metadata.get("general.name") {
            Some(name.clone())
        } else {
            None
        }
    }

    // ========================================================================
    // Transformer Model Config (CRITICAL for APR inference)
    // ========================================================================

    /// Get hidden dimension (embedding_length)
    #[must_use]
    pub fn hidden_size(&self) -> Option<usize> {
        let arch = self.architecture()?;
        let key = format!("{arch}.embedding_length");
        match self.metadata.get(&key) {
            Some(GgufValue::Uint32(v)) => Some(*v as usize),
            Some(GgufValue::Uint64(v)) => Some(*v as usize),
            _ => None,
        }
    }

    /// Get number of transformer layers (block_count)
    #[must_use]
    pub fn num_layers(&self) -> Option<usize> {
        let arch = self.architecture()?;
        let key = format!("{arch}.block_count");
        match self.metadata.get(&key) {
            Some(GgufValue::Uint32(v)) => Some(*v as usize),
            Some(GgufValue::Uint64(v)) => Some(*v as usize),
            _ => None,
        }
    }

    /// Get number of attention heads
    #[must_use]
    pub fn num_heads(&self) -> Option<usize> {
        let arch = self.architecture()?;
        let key = format!("{arch}.attention.head_count");
        match self.metadata.get(&key) {
            Some(GgufValue::Uint32(v)) => Some(*v as usize),
            Some(GgufValue::Uint64(v)) => Some(*v as usize),
            _ => None,
        }
    }

    /// Get number of key-value heads (for GQA)
    #[must_use]
    pub fn num_kv_heads(&self) -> Option<usize> {
        let arch = self.architecture()?;
        let key = format!("{arch}.attention.head_count_kv");
        match self.metadata.get(&key) {
            Some(GgufValue::Uint32(v)) => Some(*v as usize),
            Some(GgufValue::Uint64(v)) => Some(*v as usize),
            _ => self.num_heads(), // Default to num_heads if not GQA
        }
    }

    /// Get vocabulary size
    #[must_use]
    pub fn vocab_size(&self) -> Option<usize> {
        // Try architecture-specific key first (never fabricate a default arch)
        if let Some(arch) = self.architecture() {
            let key = format!("{arch}.vocab_size");
            if let Some(GgufValue::Uint32(v)) = self.metadata.get(&key) {
                return Some(*v as usize);
            }
            if let Some(GgufValue::Uint64(v)) = self.metadata.get(&key) {
                return Some(*v as usize);
            }
        }
        // Fall back to vocabulary length
        self.vocabulary().map(|v| v.len())
    }

    /// Get FFN intermediate dimension
    #[must_use]
    pub fn intermediate_size(&self) -> Option<usize> {
        let arch = self.architecture()?;
        let key = format!("{arch}.feed_forward_length");
        match self.metadata.get(&key) {
            Some(GgufValue::Uint32(v)) => Some(*v as usize),
            Some(GgufValue::Uint64(v)) => Some(*v as usize),
            _ => None,
        }
    }

    /// Get maximum context length
    #[must_use]
    pub fn context_length(&self) -> Option<usize> {
        let arch = self.architecture()?;
        let key = format!("{arch}.context_length");
        match self.metadata.get(&key) {
            Some(GgufValue::Uint32(v)) => Some(*v as usize),
            Some(GgufValue::Uint64(v)) => Some(*v as usize),
            _ => None,
        }
    }

    /// Get RoPE theta (frequency base)
    #[must_use]
    pub fn rope_theta(&self) -> Option<f32> {
        let arch = self.architecture()?;
        let key = format!("{arch}.rope.freq_base");
        match self.metadata.get(&key) {
            Some(GgufValue::Float32(v)) => Some(*v),
            Some(GgufValue::Uint32(v)) => Some(*v as f32),
            _ => None,
        }
    }

    /// Get RMS norm epsilon (or standard LayerNorm epsilon for GPT-2)
    #[must_use]
    pub fn rms_norm_eps(&self) -> Option<f32> {
        let arch = self.architecture()?;
        // GH-277: Try RMSNorm key first, then standard LayerNorm key (for GPT-2)
        let rms_key = format!("{arch}.attention.layer_norm_rms_epsilon");
        let ln_key = format!("{arch}.attention.layer_norm_epsilon");
        match self.metadata.get(&rms_key) {
            Some(GgufValue::Float32(v)) => Some(*v),
            _ => match self.metadata.get(&ln_key) {
                Some(GgufValue::Float32(v)) => Some(*v),
                _ => None,
            },
        }
    }

    // ========================================================================
    // GH-253: Tokenizer metadata accessors for GGUF export round-trip
    // ========================================================================

    /// Get per-token type array (tokenizer.ggml.token_type)
    /// Values: 1=normal, 2=unknown, 3=control/special, 4=user_defined, etc.
    #[must_use]
    pub fn token_type(&self) -> Option<Vec<i32>> {
        if let Some(GgufValue::ArrayInt32(types)) = self.metadata.get("tokenizer.ggml.token_type") {
            if types.is_empty() {
                None
            } else {
                Some(types.clone())
            }
        } else {
            None
        }
    }

    /// Get padding token ID (tokenizer.ggml.padding_token_id)
    #[must_use]
    pub fn padding_token_id(&self) -> Option<u32> {
        if let Some(GgufValue::Uint32(id)) = self.metadata.get("tokenizer.ggml.padding_token_id") {
            Some(*id)
        } else {
            None
        }
    }

    /// Get add_bos_token flag (tokenizer.ggml.add_bos_token)
    #[must_use]
    pub fn add_bos_token(&self) -> Option<bool> {
        if let Some(GgufValue::Bool(v)) = self.metadata.get("tokenizer.ggml.add_bos_token") {
            Some(*v)
        } else {
            None
        }
    }

    /// Get chat template (tokenizer.chat_template)
    #[must_use]
    pub fn chat_template(&self) -> Option<String> {
        if let Some(GgufValue::String(tmpl)) = self.metadata.get("tokenizer.chat_template") {
            Some(tmpl.clone())
        } else {
            None
        }
    }

    /// GH-277: Get pre-tokenizer type (tokenizer.ggml.pre)
    #[must_use]
    pub fn pre_tokenizer_type(&self) -> Option<String> {
        if let Some(GgufValue::String(pre)) = self.metadata.get("tokenizer.ggml.pre") {
            Some(pre.clone())
        } else {
            None
        }
    }
}

const MAX_GGUF_HEADER_BYTES: usize = 256 << 20;
const MAX_GGUF_ARRAY_DEPTH: usize = 32;

fn gguf_scalar_size(vtype: u32) -> Option<usize> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_exact_append<R: Read>(r: &mut R, buf: &mut Vec<u8>, n: usize) -> Result<usize> {
    let start = buf.len();
    let end = start
        .checked_add(n)
        .filter(|&e| e <= MAX_GGUF_HEADER_BYTES)
        .ok_or_else(|| AprenderError::FormatError {
            message: format!("GGUF header exceeds {MAX_GGUF_HEADER_BYTES} bytes"),
        })?;
    buf.resize(end, 0);
    r.read_exact(&mut buf[start..end])
        .map_err(|e| AprenderError::FormatError {
            message: format!("Truncated GGUF header: {e}"),
        })?;
    Ok(start)
}

fn read_gguf_str_bytes<R: Read>(r: &mut R, buf: &mut Vec<u8>) -> Result<()> {
    let off = read_exact_append(r, buf, 8)?;
    let len = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap_or([0; 8])) as usize;
    read_exact_append(r, buf, len).map(|_| ())
}

fn read_gguf_val_bytes<R: Read>(r: &mut R, buf: &mut Vec<u8>, vt: u32, depth: usize) -> Result<()> {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        return Err(AprenderError::FormatError {
            message: format!("GGUF array nesting depth exceeds {MAX_GGUF_ARRAY_DEPTH}"),
        });
    }
    if let Some(sz) = gguf_scalar_size(vt) {
        return read_exact_append(r, buf, sz).map(|_| ());
    }
    match vt {
        8 => read_gguf_str_bytes(r, buf),
        9 => {
            let off = read_exact_append(r, buf, 12)?;
            let et = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4]));
            let cnt =
                u64::from_le_bytes(buf[off + 4..off + 12].try_into().unwrap_or([0; 8])) as usize;
            if let Some(sz) = gguf_scalar_size(et) {
                let total = cnt
                    .checked_mul(sz)
                    .ok_or_else(|| AprenderError::FormatError {
                        message: "GGUF array size overflow".to_string(),
                    })?;
                read_exact_append(r, buf, total).map(|_| ())
            } else {
                (0..cnt).try_for_each(|_| read_gguf_val_bytes(r, buf, et, depth + 1))
            }
        }
        _ => Err(AprenderError::FormatError {
            message: format!("Unknown GGUF value type {vt}"),
        }),
    }
}
