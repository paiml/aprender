impl GGUFModel {
    /// Parse GGUF file from bytes
    ///
    /// # Arguments
    ///
    /// * `data` - Raw GGUF file bytes
    ///
    /// # Errors
    ///
    /// Returns error if:
    /// - Invalid magic number
    /// - Unsupported version
    /// - Malformed data
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// let data = std::fs::read("model.gguf")?;
    /// let model = GGUFModel::from_bytes(&data)?;
    /// println!("Loaded {} tensors", model.tensors.len());
    /// ```
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(data);

        // Parse header
        let header = Self::parse_header(&mut cursor)?;

        // Parse metadata
        let metadata = Self::parse_metadata(&mut cursor, header.metadata_count)?;

        // Parse tensor info
        let tensors = Self::parse_tensor_info(&mut cursor, header.tensor_count)?;

        // Tensor data starts at the header end rounded up to general.alignment (32 when absent)
        let current_pos = cursor.position() as usize;
        let align = usize::try_from(Self::general_alignment_with_op("parse_gguf", &metadata)?)
            .map_err(|_| RealizarError::UnsupportedOperation {
                operation: "parse_gguf".to_string(),
                reason: "general.alignment is too large for this platform".to_string(),
            })?;
        let tensor_data_start = current_pos.checked_next_multiple_of(align).ok_or_else(|| {
            RealizarError::UnsupportedOperation {
                operation: "parse_gguf".to_string(),
                reason: "tensor data start overflows usize".to_string(),
            }
        })?;

        Ok(Self {
            header,
            metadata,
            tensors,
            tensor_data_start,
        })
    }

    /// Resolve `general.alignment` from `metadata`, defaulting to 32 when absent.
    ///
    /// A present value must be an unsigned integer (`UInt8`, `UInt16`, `UInt32`, `UInt64`) and a
    /// power of two of at least 8. Signed integers, non-integers, 0, values below 8, and
    /// non-powers-of-two are refused naming `general.alignment`, never replaced by 32.
    pub(crate) fn general_alignment_with_op(
        operation: &str,
        metadata: &HashMap<String, GGUFValue>,
    ) -> Result<u64> {
        let refuse = |reason: String| RealizarError::UnsupportedOperation {
            operation: operation.to_string(),
            reason,
        };
        let Some(value) = metadata.get("general.alignment") else {
            return Ok(GGUF_ALIGNMENT as u64);
        };
        let align = match value {
            GGUFValue::UInt8(v) => u64::from(*v),
            GGUFValue::UInt16(v) => u64::from(*v),
            GGUFValue::UInt32(v) => u64::from(*v),
            GGUFValue::UInt64(v) => *v,
            _ => {
                return Err(refuse(
                    "general.alignment is present but is not an unsigned integer".to_string(),
                ))
            },
        };
        if align >= 8 && align.is_power_of_two() {
            Ok(align)
        } else {
            Err(refuse(format!(
                "general.alignment {align} is not a power of two of at least 8"
            )))
        }
    }

    /// Parse GGUF header
    fn parse_header(cursor: &mut Cursor<&[u8]>) -> Result<GGUFHeader> {
        let mut buf = [0u8; 4];

        // Read magic
        cursor
            .read_exact(&mut buf)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "read_magic".to_string(),
                reason: e.to_string(),
            })?;
        let magic = u32::from_le_bytes(buf);

        if magic != GGUF_MAGIC {
            return Err(RealizarError::InvalidShape {
                reason: format!("Invalid GGUF magic: 0x{magic:08X}, expected 0x{GGUF_MAGIC:08X}"),
            });
        }

        // Read version
        cursor
            .read_exact(&mut buf)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "read_version".to_string(),
                reason: e.to_string(),
            })?;
        let version = u32::from_le_bytes(buf);

        // GH-310: Accept both v2 and v3 — same format structure, v3 just adds
        // big-endian support (all models in practice are little-endian).
        if version != GGUF_VERSION_V3 && version != GGUF_VERSION_V2 {
            return Err(RealizarError::UnsupportedOperation {
                operation: "parse_gguf".to_string(),
                reason: format!("Unsupported GGUF version: {version}, only v2/v3 supported"),
            });
        }

        // Read tensor_count
        let mut buf8 = [0u8; 8];
        cursor
            .read_exact(&mut buf8)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "read_tensor_count".to_string(),
                reason: e.to_string(),
            })?;
        let tensor_count = u64::from_le_bytes(buf8);

        // Bounds check: Prevent allocation attacks from corrupted headers
        // Reasonable limit: no model has >100,000 tensors
        const MAX_TENSOR_COUNT: u64 = 100_000;
        if tensor_count > MAX_TENSOR_COUNT {
            return Err(RealizarError::UnsupportedOperation {
                operation: "parse_gguf".to_string(),
                reason: format!(
                    "tensor_count {} exceeds maximum allowed {} (corrupted header?)",
                    tensor_count, MAX_TENSOR_COUNT
                ),
            });
        }

        // Read metadata_count
        cursor
            .read_exact(&mut buf8)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "read_metadata_count".to_string(),
                reason: e.to_string(),
            })?;
        let metadata_count = u64::from_le_bytes(buf8);

        // Bounds check: Prevent allocation attacks
        // Reasonable limit: no model has >10,000 metadata entries
        const MAX_METADATA_COUNT: u64 = 10_000;
        if metadata_count > MAX_METADATA_COUNT {
            return Err(RealizarError::UnsupportedOperation {
                operation: "parse_gguf".to_string(),
                reason: format!(
                    "metadata_count {} exceeds maximum allowed {} (corrupted header?)",
                    metadata_count, MAX_METADATA_COUNT
                ),
            });
        }

        Ok(GGUFHeader {
            magic,
            version,
            tensor_count,
            metadata_count,
        })
    }

    /// Parse metadata key-value pairs
    fn parse_metadata(
        cursor: &mut Cursor<&[u8]>,
        count: u64,
    ) -> Result<HashMap<String, GGUFValue>> {
        let mut metadata = HashMap::new();

        for _ in 0..count {
            // Read key (string: u64 length + bytes)
            let key = Self::read_string(cursor)?;

            // Read value type (u32)
            let mut buf = [0u8; 4];
            cursor
                .read_exact(&mut buf)
                .map_err(|e| RealizarError::UnsupportedOperation {
                    operation: "read_metadata_type".to_string(),
                    reason: e.to_string(),
                })?;
            let value_type = u32::from_le_bytes(buf);

            // Read value based on type
            let value = Self::read_value(cursor, value_type, 0)?;

            // GGUF keys are unique; a repeated key is refused rather than silently overwritten.
            if metadata.contains_key(&key) {
                return Err(RealizarError::UnsupportedOperation {
                    operation: "parse_metadata".to_string(),
                    reason: format!("duplicate metadata key '{key}' (corrupted header?)"),
                });
            }
            metadata.insert(key, value);
        }

        Ok(metadata)
    }

    /// Read a string: u64 length + UTF-8 bytes
    fn read_string(cursor: &mut Cursor<&[u8]>) -> Result<String> {
        let mut buf8 = [0u8; 8];
        cursor
            .read_exact(&mut buf8)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "read_string_length".to_string(),
                reason: e.to_string(),
            })?;
        let len_u64 = u64::from_le_bytes(buf8);
        let len = usize::try_from(len_u64).map_err(|_| RealizarError::UnsupportedOperation {
            operation: "convert_string_length".to_string(),
            reason: format!("String length {len_u64} exceeds platform usize limit"),
        })?;

        // Refuse a length past the input before allocating. The reason keeps std's short-read
        // text, which the split reader's probe growth keys on (qwen4_split_reader ran_out_of_bytes).
        let remaining = Self::remaining_bytes(cursor);
        if len > remaining {
            return Err(RealizarError::UnsupportedOperation {
                operation: "read_string_data".to_string(),
                reason: format!(
                    "failed to fill whole buffer: string length {len_u64} exceeds the {remaining} bytes left"
                ),
            });
        }

        let mut string_bytes = vec![0u8; len];
        cursor
            .read_exact(&mut string_bytes)
            .map_err(|e| RealizarError::UnsupportedOperation {
                operation: "read_string_data".to_string(),
                reason: e.to_string(),
            })?;

        String::from_utf8(string_bytes).map_err(|e| RealizarError::UnsupportedOperation {
            operation: "parse_utf8".to_string(),
            reason: e.to_string(),
        })
    }

    /// Bytes left after the cursor position. Every untrusted length is checked against this
    /// before any buffer is reserved for it.
    fn remaining_bytes(cursor: &Cursor<&[u8]>) -> usize {
        let pos = usize::try_from(cursor.position()).unwrap_or(usize::MAX);
        cursor.get_ref().len().saturating_sub(pos)
    }

    /// Read a value based on type. `depth` counts enclosing arrays.
    fn read_value(cursor: &mut Cursor<&[u8]>, value_type: u32, depth: u32) -> Result<GGUFValue> {
        match value_type {
            0 => Ok(GGUFValue::UInt8(Self::read_u8(cursor)?)),
            1 => Ok(GGUFValue::Int8(Self::read_i8(cursor)?)),
            2 => Ok(GGUFValue::UInt16(Self::read_u16(cursor)?)),
            3 => Ok(GGUFValue::Int16(Self::read_i16(cursor)?)),
            4 => Ok(GGUFValue::UInt32(Self::read_u32(cursor)?)),
            5 => Ok(GGUFValue::Int32(Self::read_i32(cursor)?)),
            6 => Ok(GGUFValue::Float32(Self::read_f32(cursor)?)),
            7 => Ok(GGUFValue::Bool(Self::read_bool(cursor)?)),
            8 => Ok(GGUFValue::String(Self::read_string(cursor)?)),
            9 => {
                // Array: element_type (u32) + array_len (u64) + elements
                let element_type = Self::read_u32(cursor)?;
                let array_len = Self::read_u64(cursor)?;

                // Bounds check: Limit array length to prevent allocation attacks
                const MAX_ARRAY_LEN: u64 = 10_000_000; // 10M elements max
                if array_len > MAX_ARRAY_LEN {
                    return Err(RealizarError::InvalidShape {
                        reason: format!(
                            "Array length {} exceeds maximum {} (corrupted?)",
                            array_len, MAX_ARRAY_LEN
                        ),
                    });
                }

                // Arrays nest on the stack; refuse past a fixed depth instead of recursing.
                const MAX_ARRAY_DEPTH: u32 = 8;
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(RealizarError::InvalidShape {
                        reason: format!(
                            "Array nesting depth exceeds maximum {MAX_ARRAY_DEPTH} (corrupted?)"
                        ),
                    });
                }

                // Safely convert array_len to usize
                let len = usize::try_from(array_len).map_err(|_| RealizarError::InvalidShape {
                    reason: format!("Array length too large: {array_len}"),
                })?;

                // Every element occupies at least one byte, so reserve no more than the input can hold.
                let mut elements = Vec::with_capacity(len.min(Self::remaining_bytes(cursor)));
                for _ in 0..array_len {
                    elements.push(Self::read_value(cursor, element_type, depth + 1)?);
                }
                Ok(GGUFValue::Array(elements))
            },
            10 => Ok(GGUFValue::UInt64(Self::read_u64(cursor)?)),
            11 => Ok(GGUFValue::Int64(Self::read_i64(cursor)?)),
            12 => Ok(GGUFValue::Float64(Self::read_f64(cursor)?)),
            _ => Err(RealizarError::UnsupportedOperation {
                operation: "read_value".to_string(),
                reason: format!("Unsupported value type: {value_type}"),
            }),
        }
    }

    // Primitive type readers delegated to io.rs (PMAT-COMPLY)
    fn read_u8(cursor: &mut Cursor<&[u8]>) -> Result<u8> {
        super::io::read_u8(cursor)
    }
    fn read_i8(cursor: &mut Cursor<&[u8]>) -> Result<i8> {
        super::io::read_i8(cursor)
    }
    fn read_u16(cursor: &mut Cursor<&[u8]>) -> Result<u16> {
        super::io::read_u16(cursor)
    }
    fn read_i16(cursor: &mut Cursor<&[u8]>) -> Result<i16> {
        super::io::read_i16(cursor)
    }
    fn read_u32(cursor: &mut Cursor<&[u8]>) -> Result<u32> {
        super::io::read_u32(cursor)
    }
    fn read_i32(cursor: &mut Cursor<&[u8]>) -> Result<i32> {
        super::io::read_i32(cursor)
    }
    fn read_f32(cursor: &mut Cursor<&[u8]>) -> Result<f32> {
        super::io::read_f32(cursor)
    }
    fn read_bool(cursor: &mut Cursor<&[u8]>) -> Result<bool> {
        super::io::read_bool(cursor)
    }
    fn read_u64(cursor: &mut Cursor<&[u8]>) -> Result<u64> {
        super::io::read_u64(cursor)
    }
    fn read_i64(cursor: &mut Cursor<&[u8]>) -> Result<i64> {
        super::io::read_i64(cursor)
    }
    fn read_f64(cursor: &mut Cursor<&[u8]>) -> Result<f64> {
        super::io::read_f64(cursor)
    }

    /// Parse tensor info
    fn parse_tensor_info(cursor: &mut Cursor<&[u8]>, count: u64) -> Result<Vec<TensorInfo>> {
        let mut tensors = Vec::new();

        for _ in 0..count {
            // Read tensor name (string)
            let name = Self::read_string(cursor)?;

            // Read n_dims (u32)
            let n_dims = Self::read_u32(cursor)?;

            // Bounds check: Tensors have at most 8 dimensions (typically 1-4)
            const MAX_DIMS: u32 = 8;
            if n_dims > MAX_DIMS {
                return Err(RealizarError::UnsupportedOperation {
                    operation: "parse_tensor_info".to_string(),
                    reason: format!(
                        "tensor '{}' has {} dimensions, max allowed is {} (corrupted?)",
                        name, n_dims, MAX_DIMS
                    ),
                });
            }

            // Read dimensions array
            // GGUF stores dimensions in GGML order (reversed from standard row-major)
            // We need to reverse them to get the correct shape [out_dim, in_dim]
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(Self::read_u64(cursor)?);
            }
            dims.reverse();

            // Read quantization type (u32)
            let qtype = Self::read_u32(cursor)?;

            // Read offset (u64)
            let offset = Self::read_u64(cursor)?;

            tensors.push(TensorInfo {
                name,
                n_dims,
                dims,
                qtype,
                offset,
            });
        }

        Ok(tensors)
    }
}
