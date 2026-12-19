impl GgufReader {

    /// Extract a tensor as F32 data (dequantizing if needed)
    ///
    /// Postcondition: data.len() == shape.iter().product()
    #[ensures(ret.as_ref().map_or(true, |(data, shape)| data.len() == shape.iter().product::<usize>()))]
    pub fn get_tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.get_tensor_f32_from_slice(name, &self.data)
    }

    /// Extract a tensor as F32 data from an external byte slice (e.g. mmap) using a
    /// header-only `GgufReader` (Q4-VERB-02b: zero full-file heap allocation).
    pub fn get_tensor_f32_from_slice(
        &self,
        name: &str,
        raw: &[u8],
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let meta = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| AprenderError::FormatError {
                message: format!("Tensor '{name}' not found in GGUF"),
            })?;

        let shape: Vec<usize> = meta.dims.iter().map(|&d| d as usize).collect();

        // BUG-GGUF-002 FIX: Use checked multiplication to prevent integer overflow
        let num_elements = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| AprenderError::FormatError {
                message: format!(
                    "Tensor '{}' shape {:?} causes integer overflow (malicious file?)",
                    name, shape
                ),
            })?;

        // BUG-GGUF-002 FIX: Validate total elements against reasonable limit
        if num_elements > MAX_TENSOR_ELEMENTS {
            return Err(AprenderError::FormatError {
                message: format!(
                    "Tensor '{}' has {} elements, exceeds max {} (possible malicious file)",
                    name, num_elements, MAX_TENSOR_ELEMENTS
                ),
            });
        }

        let off = usize::try_from(meta.offset).map_err(|_| AprenderError::FormatError {
            message: format!("Tensor '{name}' offset {} overflows usize", meta.offset),
        })?;
        let tensor_start =
            self.data_offset
                .checked_add(off)
                .ok_or_else(|| AprenderError::FormatError {
                    message: format!("Tensor '{name}' start offset overflow"),
                })?;

        let data = match meta.dtype {
            0 => {
                // F32 - direct copy
                // BUG-GGUF-002 FIX: Use checked_mul for byte size calculation
                let byte_size =
                    num_elements
                        .checked_mul(4)
                        .ok_or_else(|| AprenderError::FormatError {
                            message: format!("Tensor '{}' byte size calculation overflow", name),
                        })?;
                let end = tensor_start.checked_add(byte_size).ok_or_else(|| {
                    AprenderError::FormatError {
                        message: format!("Tensor '{name}' end offset overflow"),
                    }
                })?;
                if end > raw.len() {
                    return Err(AprenderError::FormatError {
                        message: format!("Tensor '{name}' data exceeds file size"),
                    });
                }
                let bytes = &raw[tensor_start..end];
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            // F16 (1) and BF16 (30): two bytes per element, each widened exactly.
            1 | 30 => widen_half(raw, tensor_start, num_elements, name, meta.dtype)?,
            // GGML dtype values (from ggml.h):
            // 0=F32, 1=F16, 2=Q4_0, 3=Q4_1, 6=Q5_0, 7=Q5_1, 8=Q8_0, 9=Q8_1
            // 10=Q2_K, 11=Q3_K, 12=Q4_K, 13=Q5_K, 14=Q6_K
            // 16+=IQ variants
            2 => {
                // Q4_0 - dequantize
                super::dequantize_q4_0(raw, tensor_start, num_elements)?
            }
            3 => {
                // Q4_1 - dequantize (blocks of 32 with scale and min)
                super::dequantize_q4_1(raw, tensor_start, num_elements)?
            }
            6 => {
                // Q5_0 - dequantize (blocks of 32 with 5-bit quants)
                super::dequantize_q5_0(raw, tensor_start, num_elements)?
            }
            7 => {
                // Q5_1 - dequantize (blocks of 32 with 5-bit quants + min)
                dequantize_q5_1(raw, tensor_start, num_elements)?
            }
            8 => {
                // Q8_0 - dequantize
                super::dequantize_q8_0(raw, tensor_start, num_elements)?
            }
            10 => {
                // Q2_K - dequantize (super blocks of 256)
                dequantize_q2_k(raw, tensor_start, num_elements)?
            }
            11 => {
                // Q3_K - dequantize (super blocks of 256)
                dequantize_q3_k(raw, tensor_start, num_elements)?
            }
            12 => {
                // Q4_K - dequantize (super blocks of 256 elements, 144 bytes/block)
                dequantize_q4_k(raw, tensor_start, num_elements)?
            }
            13 => {
                // Q5_K - dequantize (super blocks of 256 elements, 176 bytes/block)
                dequantize_q5_k(raw, tensor_start, num_elements)?
            }
            14 => {
                // Q6_K - dequantize (super blocks of 256 elements, 210 bytes/block)
                dequantize_q6_k(raw, tensor_start, num_elements)?
            }
            // #3947: IQ4_NL (20), IQ3_S (21) and IQ4_XS (23) have real decoders in
            // trueno_quant, bit-exact against gguf-py on every IQ tensor of the three
            // #3947 release models. Every other IQ type still reaches the refusal below.
            20 | 21 | 23 => {
                trueno_quant::dequantize_iq_to_f32(
                    meta.dtype,
                    raw.get(tensor_start..).unwrap_or(&[]),
                    num_elements,
                )
                .map_err(|e| AprenderError::FormatError {
                    message: format!("GGUF tensor '{name}': {e}"),
                })?
            }
            // #3656: IQ types (16..=23) used to go to `dequantize_iq_approximate`, which
            // mapped each raw byte to `(b - 128) * 0.01` and returned Ok — `apr convert`
            // wrote those invented weights (std 36.6x the real tensor) and exited 0. With
            // no real dequantizer here, the only honest answer is a refusal.
            _ => {
                let type_name = trueno_quant::GgmlType::from_id(meta.dtype)
                    .map_or("a type ggml does not define", trueno_quant::GgmlType::as_str);
                return Err(AprenderError::FormatError {
                    message: format!(
                        "GGUF tensor '{name}' is {type_name} (ggml type {}): aprender-core has \
                         no dequantizer for it, so it cannot be read as F32. Refusing rather \
                         than approximating, which would invent its weights",
                        meta.dtype
                    ),
                });
            }
        };

        Ok((data, shape))
    }

    /// Get all tensors as F32
    pub fn get_all_tensors_f32(&self) -> Result<TensorDataMap> {
        self.get_all_tensors_f32_with_progress(|_, _, _| {})
    }

    /// Get all tensors as F32 with per-tensor progress callback.
    ///
    /// Contract: GH-692 — progress feedback for large GGUF dequantization.
    /// Callback receives (current_index, total_count, tensor_name).
    pub fn get_all_tensors_f32_with_progress(
        &self,
        progress: impl Fn(usize, usize, &str),
    ) -> Result<TensorDataMap> {
        // #3947 quorum (PR #3958): IQ4_NL / IQ3_S / IQ4_XS decode per tensor so
        // inspection (`apr qa` tensor_contract, validate) can read them, but the ticket
        // asked for inspection only. Every whole-model F32 load (`apr import`'s GH-375
        // fallback, `apr convert`) goes through here, so it keeps refusing them, as it
        // did under #3656. Checked before any decoding so nothing partial is produced.
        if let Some(meta) = self.tensors.iter().find(|t| matches!(t.dtype, 20 | 21 | 23)) {
            let type_name = trueno_quant::GgmlType::from_id(meta.dtype)
                .map_or("an IQ type", trueno_quant::GgmlType::as_str);
            return Err(AprenderError::FormatError {
                message: format!(
                    "GGUF tensor '{}' is {type_name} (ggml type {}): aprender-core decodes it \
                     for inspection only and does not convert IQ models to F32 (#3947)",
                    meta.name, meta.dtype
                ),
            });
        }
        let total = self.tensors.len();
        let mut result = BTreeMap::new();
        for (i, meta) in self.tensors.iter().enumerate() {
            progress(i + 1, total, &meta.name);
            let (data, shape) = self.get_tensor_f32(&meta.name)?;
            result.insert(meta.name.clone(), (data, shape));
        }
        Ok(result)
    }

    /// Get raw tensor bytes without dequantization (preserves Q4K/Q6K)
    ///
    /// Returns (raw_bytes, shape, ggml_dtype) where dtype is the GGML type id. Every
    /// type live in upstream ggml is sized (`trueno_quant::TRAITS`); an id upstream
    /// removed, or one newer than that table, is refused by name.
    pub fn get_tensor_raw(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>, u32)> {
        let meta = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| AprenderError::FormatError {
                message: format!("Tensor '{name}' not found in GGUF"),
            })?;

        let shape: Vec<usize> = meta.dims.iter().map(|&d| d as usize).collect();

        // BUG-GGUF-002 FIX: Use checked multiplication to prevent integer overflow
        let num_elements = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| AprenderError::FormatError {
                message: format!(
                    "Tensor '{}' shape {:?} causes integer overflow (malicious file?)",
                    name, shape
                ),
            })?;

        // BUG-GGUF-002 FIX: Validate total elements against reasonable limit
        if num_elements > MAX_TENSOR_ELEMENTS {
            return Err(AprenderError::FormatError {
                message: format!(
                    "Tensor '{}' has {} elements, exceeds max {} (possible malicious file)",
                    name, num_elements, MAX_TENSOR_ELEMENTS
                ),
            });
        }

        let tensor_start = self.data_offset + meta.offset as usize;

        // #3601: size from ggml's own `type_traits` (`trueno_quant::TRAITS`, extracted
        // from upstream and fixture-checked by PMAT-3430) rather than a hand-typed match.
        // That match knew 15 of ggml's 35 live ids, so every IQ*/TQ* tensor was refused
        // as "Unsupported dtype 23 for raw extraction" — which read as a corrupt file.
        // Sizing a type is not a claim that anything here can dequantize it.
        let ggml_type = trueno_quant::GgmlType::try_from_id(meta.dtype)
            .map_err(|e| unsized_ggml_type_error(name, &e))?;

        // Whole blocks, rounding DOWN: the arithmetic the hand-typed arms used, kept so
        // no id that was already sized changes its byte count.
        // BUG-GGUF-002 FIX: Use checked arithmetic to prevent overflow in byte size calc
        let byte_size = (num_elements / ggml_type.block_size())
            .checked_mul(ggml_type.block_bytes())
            .ok_or_else(|| AprenderError::FormatError {
            message: format!(
                "Tensor '{}' byte size calculation overflow (dtype: {})",
                name, meta.dtype
            ),
        })?;

        if tensor_start + byte_size > self.data.len() {
            return Err(AprenderError::FormatError {
                message: format!("Tensor '{name}' data exceeds file size"),
            });
        }

        let bytes = self.data[tensor_start..tensor_start + byte_size].to_vec();
        Ok((bytes, shape, meta.dtype))
    }

    /// Get all tensors as raw bytes (preserves quantization)
    ///
    /// Returns BTreeMap of name -> (raw_bytes, shape, ggml_dtype)
    pub fn get_all_tensors_raw(&self) -> Result<BTreeMap<String, (Vec<u8>, Vec<usize>, u32)>> {
        let mut result = BTreeMap::new();
        for meta in &self.tensors {
            let (data, shape, dtype) = self.get_tensor_raw(&meta.name)?;
            result.insert(meta.name.clone(), (data, shape, dtype));
        }
        Ok(result)
    }
}

/// #3601: the refusal for a tensor whose ggml type id has no size in `trueno_quant::TRAITS`.
///
/// Every id live upstream is sized, so this is reached only by an id upstream REMOVED or one
/// newer than the pinned table. The message says which — "Unsupported dtype 23" sent readers
/// looking for file corruption when the gap was in apr.
fn unsized_ggml_type_error(tensor: &str, e: &trueno_quant::GgmlTypeError) -> AprenderError {
    let why = match e {
        trueno_quant::GgmlTypeError::Removed { .. } => {
            "no current ggml defines a layout for it, so the file must be re-quantized from \
             its source weights"
        }
        trueno_quant::GgmlTypeError::Unknown { .. } => {
            "it is newer than the ggml type table this apr was built with (pinned by \
             scripts/llama_pin.toml) — a gap in apr, not a corrupt file; please report it at \
             https://github.com/paiml/aprender/issues"
        }
    };
    AprenderError::FormatError {
        message: format!(
            "GGUF tensor '{tensor}': {e}; {why}. The ids apr sizes are listed in \
             contracts/ggml-type-v1.yaml"
        ),
    }
}

/// F16 (ggml type 1) or BF16 (ggml type 30) data widened to F32. Both widen exactly: F16
/// through `f16_to_f32`, BF16 by being the top 16 bits of an F32 (APR-EMBED-001 EG-1, #4900:
/// `apr validate` refused every BF16 tensor of the EmbeddingGemma 2 files).
fn widen_half(
    data: &[u8],
    start: usize,
    num_elements: usize,
    name: &str,
    dtype: u32,
) -> Result<Vec<f32>> {
    // BUG-GGUF-002 FIX: Use checked_mul for byte size calculation
    let byte_size = num_elements
        .checked_mul(2)
        .ok_or_else(|| AprenderError::FormatError {
            message: format!("Tensor '{name}' byte size calculation overflow"),
        })?;
    let bytes = start
        .checked_add(byte_size)
        .and_then(|end| data.get(start..end))
        .ok_or_else(|| AprenderError::FormatError {
            message: format!("Tensor '{name}' data exceeds file size"),
        })?;
    let widen: fn(u16) -> f32 = if dtype == 30 {
        |bits| f32::from_bits(u32::from(bits) << 16)
    } else {
        f16_to_f32
    };
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| widen(u16::from_le_bytes(*c)))
        .collect())
}
