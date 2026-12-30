impl RosettaStone {
    /// Create a new Rosetta Stone converter with default options
    #[must_use]
    pub fn new() -> Self {
        Self {
            options: ConversionOptions::default(),
        }
    }

    /// Create with custom options
    #[must_use]
    pub fn with_options(options: ConversionOptions) -> Self {
        Self { options }
    }

    /// GH-249: Infer architecture from tensor naming patterns when metadata is absent.
    ///
    /// PMAT-546: Extended with GPT-NeoX, OPT, BERT, Mamba, RWKV detection.
    /// Order matters: specific patterns before generic ones.
    fn infer_architecture_from_tensors(tensors: &[TensorInfo]) -> Option<String> {
        let has = |pat: &str| tensors.iter().any(|t| t.name.contains(pat));
        const ANY_RULES: &[(&str, &[&str])] = &[
            ("mamba", &["mixer.in_proj", "mixer.out_proj"]),
            ("rwkv", &["rwkv.blocks.", "blocks.0.att."]),
            ("gpt_neox", &["gpt_neox.", "query_key_value"]),
            ("opt", &["model.decoder.layers."]),
            ("bert", &["bert."]),
            ("gpt2", &["c_attn", "attn.c_proj"]),
        ];
        if let Some((arch, _)) = ANY_RULES.iter().find(|(_, pats)| pats.iter().any(|p| has(p))) {
            return Some((*arch).to_string());
        }
        const ALL_RULES: &[(&str, &[&str])] = &[
            ("qwen2", &["q_proj", "q_proj.bias"]),
            ("llama", &["q_proj", "gate_proj"]),
        ];
        if let Some((arch, _)) = ALL_RULES.iter().find(|(_, pats)| pats.iter().all(|p| has(p))) {
            return Some((*arch).to_string());
        }
        (has("self_attn") || has("attention")).then(|| "transformer".to_string())
    }

    /// Inspect a model file (Genchi Genbutsu - go and see)
    ///
    /// # Errors
    ///
    /// Returns error if file cannot be read or format is unknown
    pub fn inspect<P: AsRef<Path>>(&self, path: P) -> Result<InspectionReport> {
        let path = path.as_ref();

        // Sharded SafeTensors index detection (GH-212, resolved)
        if is_sharded_index(path) {
            return self.inspect_sharded_safetensors(path);
        }

        // GH-346: Fallback for missing single-file SafeTensors (sharded models)
        if let Some(index_path) = try_resolve_sharded_index(path) {
            return self.inspect_sharded_safetensors(&index_path);
        }

        // Detect format from magic bytes first, fall back to extension
        let format = FormatType::from_magic(path).or_else(|_| FormatType::from_extension(path))?;

        let file_size = std::fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);

        match format {
            FormatType::Gguf => self.inspect_gguf(path, file_size),
            FormatType::SafeTensors => self.inspect_safetensors(path, file_size),
            FormatType::Apr => self.inspect_apr(path, file_size),
        }
    }

    /// Validate a model file for physics constraints (GH-175, PMAT-180)
    ///
    /// Checks per APR-SPEC 10.9:
    /// - NaN detection (corruption indicator)
    /// - Inf detection (overflow indicator)
    /// - All-zeros detection (uninitialized weights)
    ///
    /// # Errors
    ///
    /// ALB-099: Metadata-only validation (no dequantization).
    /// Checks tensor count and file readability without loading tensor data.
    /// Used by contract gate in `apr run` to avoid 8 GB heap overhead.
    pub fn validate_metadata_only<P: AsRef<Path>>(&self, path: P) -> Result<ValidationReport> {
        let path = path.as_ref();
        let start = std::time::Instant::now();
        let format = FormatType::from_magic(path).or_else(|_| FormatType::from_extension(path))?;

        let mut report = match format {
            FormatType::Gguf => self.validate_gguf_metadata_only(path)?,
            // GH-471: All formats use header-only validation in metadata_only path.
            // validate_safetensors/validate_apr load+dequantize every tensor — O(file_size).
            FormatType::SafeTensors => self.validate_safetensors_metadata_only(path)?,
            FormatType::Apr => self.validate_apr_metadata_only(path)?,
        };
        report.duration_ms = start.elapsed().as_millis() as u64;
        Ok(report)
    }

    /// Returns error if file cannot be read or format is unknown
    pub fn validate<P: AsRef<Path>>(&self, path: P) -> Result<ValidationReport> {
        let path = path.as_ref();
        let start = std::time::Instant::now();

        // GH-346: Sharded SafeTensors support for validate
        if is_sharded_index(path) {
            let mut report = self.validate_sharded_safetensors(path)?;
            report.duration_ms = start.elapsed().as_millis() as u64;
            return Ok(report);
        }
        if let Some(index_path) = try_resolve_sharded_index(path) {
            let mut report = self.validate_sharded_safetensors(&index_path)?;
            report.duration_ms = start.elapsed().as_millis() as u64;
            return Ok(report);
        }

        // Detect format
        let format = FormatType::from_magic(path).or_else(|_| FormatType::from_extension(path))?;

        // Dispatch to format-specific validation
        let mut report = match format {
            FormatType::Gguf => self.validate_gguf(path)?,
            FormatType::SafeTensors => self.validate_safetensors(path)?,
            FormatType::Apr => self.validate_apr(path)?,
        };

        report.duration_ms = start.elapsed().as_millis() as u64;
        Ok(report)
    }

    /// Convert a model file to a different format
    ///
    /// # Errors
    ///
    /// Returns error if conversion fails
    pub fn convert<P: AsRef<Path>, Q: AsRef<Path>>(
        &self,
        source: P,
        target: Q,
        options: Option<ConversionOptions>,
    ) -> Result<ConversionReport> {
        let source = source.as_ref();
        let target = target.as_ref();
        let opts = options.unwrap_or_else(|| self.options.clone());

        let start = std::time::Instant::now();

        // Sharded SafeTensors index detection (GH-212, resolved)
        if is_sharded_index(source) {
            let target_format = FormatType::from_extension(target)?;
            let source_inspection = self.inspect_sharded_safetensors(source)?;

            self.convert_sharded(source, target, target_format, &opts)?;

            let target_inspection = self.inspect(target)?;
            let duration_ms = start.elapsed().as_millis() as u64;

            return Ok(ConversionReport {
                path: ConversionPath::direct(FormatType::SafeTensors, target_format),
                source_inspection,
                target_inspection,
                warnings: Vec::new(),
                duration_ms,
                modified_tensors: Vec::new(),
                dropped_tensors: Vec::new(),
            });
        }

        // Detect formats
        let source_format =
            FormatType::from_magic(source).or_else(|_| FormatType::from_extension(source))?;
        let target_format = FormatType::from_extension(target)?;

        // Inspect source
        let source_inspection = self.inspect(source)?;

        // Perform conversion
        self.convert_internal(source, target, source_format, target_format, &opts)?;

        // Inspect target
        let target_inspection = self.inspect(target)?;

        let duration_ms = start.elapsed().as_millis() as u64;

        Ok(ConversionReport {
            path: ConversionPath::direct(source_format, target_format),
            source_inspection,
            target_inspection,
            warnings: Vec::new(),
            duration_ms,
            modified_tensors: Vec::new(),
            dropped_tensors: Vec::new(),
        })
    }

    /// Execute a multi-step conversion chain
    ///
    /// # Errors
    ///
    /// Returns error if any step fails or cycle detected
    pub fn chain<P: AsRef<Path>>(
        &self,
        source: P,
        chain: &[FormatType],
        work_dir: &Path,
    ) -> Result<Vec<ConversionReport>> {
        if chain.len() < 2 {
            return Err(AprenderError::FormatError {
                message: "Chain must have at least 2 formats".to_string(),
            });
        }

        // Check for cycles (Popperian: The Infinite Loop test)
        let path = ConversionPath::chain(
            chain[0],
            chain[1..chain.len() - 1].to_vec(),
            chain[chain.len() - 1],
        );
        if path.has_cycle() {
            return Err(AprenderError::FormatError {
                message: "Conversion chain contains a cycle".to_string(),
            });
        }

        let source = source.as_ref();
        let mut reports = Vec::new();
        let mut current_path = source.to_path_buf();

        for (i, window) in chain.windows(2).enumerate() {
            let target_format = window[1];
            let target_path = work_dir.join(format!("step_{i}.{}", target_format.extension()));

            let report = self.convert(&current_path, &target_path, None)?;
            reports.push(report);

            current_path = target_path;
        }

        Ok(reports)
    }

    /// Verify round-trip conversion preserves equivalence
    ///
    /// # Errors
    ///
    /// Returns error if verification fails
    pub fn verify_roundtrip<P: AsRef<Path>>(
        &self,
        source: P,
        intermediate: FormatType,
    ) -> Result<VerificationReport> {
        let source = source.as_ref();
        let source_format =
            FormatType::from_magic(source).or_else(|_| FormatType::from_extension(source))?;

        // Create temp directory for intermediate files
        let temp_dir = std::env::temp_dir().join("rosetta_verify");
        std::fs::create_dir_all(&temp_dir).map_err(|e| AprenderError::FormatError {
            message: format!("Cannot create temp dir: {e}"),
        })?;

        // Source → Intermediate
        let intermediate_path = temp_dir.join(format!("intermediate.{}", intermediate.extension()));
        self.convert(source, &intermediate_path, None)?;

        // Intermediate → Source format (round-trip)
        let roundtrip_path = temp_dir.join(format!("roundtrip.{}", source_format.extension()));
        self.convert(&intermediate_path, &roundtrip_path, None)?;

        // Compare source and round-trip
        self.compare_files(source, &roundtrip_path)
    }

    /// Load a tensor as f32 values from any supported format
    ///
    /// Handles dequantization for quantized formats (Q4_K, Q6_K, etc.)
    ///
    /// Opens the file and parses its header on every call. To read several tensors of one
    /// file, use [`TensorLoader`], which does that once.
    ///
    /// # Errors
    ///
    /// Returns error if file cannot be read, format is unknown, or tensor not found
    pub fn load_tensor_f32<P: AsRef<Path>>(&self, path: P, tensor_name: &str) -> Result<Vec<f32>> {
        let path = path.as_ref();
        let format = FormatType::from_magic(path).or_else(|_| FormatType::from_extension(path))?;

        match format {
            FormatType::Gguf => self.load_tensor_f32_gguf(path, tensor_name),
            FormatType::SafeTensors => self.load_tensor_f32_safetensors(path, tensor_name),
            FormatType::Apr => self.load_tensor_f32_apr(path, tensor_name),
        }
    }

    fn load_tensor_f32_gguf(&self, path: &Path, tensor_name: &str) -> Result<Vec<f32>> {
        OpenModel::open_gguf(path)?.read_f32(tensor_name)
    }

    fn load_tensor_f32_safetensors(&self, path: &Path, tensor_name: &str) -> Result<Vec<f32>> {
        OpenModel::open_safetensors(path)?.read_f32(tensor_name)
    }

    fn load_tensor_f32_apr(&self, path: &Path, tensor_name: &str) -> Result<Vec<f32>> {
        OpenModel::open_apr(path)?.read_f32(tensor_name)
    }

    // ========================================================================
    // Private Methods
    // ========================================================================

    // ------------------------------------------------------------------------
    // Validation Methods (GH-175, PMAT-180)
    // ------------------------------------------------------------------------

    /// ALB-099: Metadata-only GGUF validation — reads only 24-byte header.
    /// Checks magic number and tensor count without loading the file.
    /// Saves 1.1+ GB of heap allocations vs `GgufReader::from_file`.
    fn validate_gguf_metadata_only(&self, path: &Path) -> Result<ValidationReport> {
        use crate::format::gguf::{validate_gguf_header_bounds, GgufReader};

        let file_size = std::fs::metadata(path).map_err(AprenderError::Io)?.len();
        let reader = GgufReader::from_file_header(path)?;
        let extents = validate_gguf_header_bounds(&reader, file_size)?;
        let is_valid = !extents.is_empty();

        Ok(ValidationReport {
            format: FormatType::Gguf,
            file_path: path.display().to_string(),
            is_valid,
            tensor_count: extents.len(),
            failed_tensor_count: 0,
            total_nan_count: 0,
            total_inf_count: 0,
            all_zero_tensors: Vec::new(),
            tensors: Vec::new(),
            duration_ms: 0,
        })
    }

    /// GH-471: Metadata-only SafeTensors validation — reads header JSON only,
    /// no tensor data. The full validate_safetensors loads and dequantizes every
    /// tensor which is O(file_size).
    fn validate_safetensors_metadata_only(&self, path: &Path) -> Result<ValidationReport> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(AprenderError::Io)?;

        // SafeTensors: first 8 bytes = JSON header size (u64 LE)
        let mut size_buf = [0u8; 8];
        file.read_exact(&mut size_buf).map_err(AprenderError::Io)?;
        let header_size = u64::from_le_bytes(size_buf) as usize;

        if header_size < 2 || header_size > 100_000_000 {
            return Ok(ValidationReport {
                format: FormatType::SafeTensors,
                file_path: path.display().to_string(),
                is_valid: false,
                tensor_count: 0,
                failed_tensor_count: 0,
                total_nan_count: 0,
                total_inf_count: 0,
                all_zero_tensors: Vec::new(),
                tensors: Vec::new(),
                duration_ms: 0,
            });
        }

        // Parse JSON header to count tensors (no tensor data loaded)
        let mut header_buf = vec![0u8; header_size];
        file.read_exact(&mut header_buf).map_err(AprenderError::Io)?;
        let header_json: serde_json::Value =
            serde_json::from_slice(&header_buf).map_err(|e| AprenderError::FormatError {
                message: format!("SafeTensors header parse failed: {e}"),
            })?;

        let tensor_count = header_json
            .as_object()
            .map(|m| m.keys().filter(|k| *k != "__metadata__").count())
            .unwrap_or(0);

        Ok(ValidationReport {
            format: FormatType::SafeTensors,
            file_path: path.display().to_string(),
            is_valid: tensor_count > 0,
            tensor_count,
            failed_tensor_count: 0,
            total_nan_count: 0,
            total_inf_count: 0,
            all_zero_tensors: Vec::new(),
            tensors: Vec::new(),
            duration_ms: 0,
        })
    }

    /// GH-471: Metadata-only APR validation — reads only 64-byte header.
    fn validate_apr_metadata_only(&self, path: &Path) -> Result<ValidationReport> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(AprenderError::Io)?;
        let mut header = [0u8; 64];
        file.read_exact(&mut header).map_err(AprenderError::Io)?;

        let magic_ok = header[0..4] == [0x41, 0x50, 0x52, 0x00];
        let tensor_count =
            u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
        let is_valid = magic_ok && tensor_count > 0;

        Ok(ValidationReport {
            format: FormatType::Apr,
            file_path: path.display().to_string(),
            is_valid,
            tensor_count,
            failed_tensor_count: 0,
            total_nan_count: 0,
            total_inf_count: 0,
            all_zero_tensors: Vec::new(),
            tensors: Vec::new(),
            duration_ms: 0,
        })
    }

    fn validate_gguf(&self, path: &Path) -> Result<ValidationReport> {
        use crate::format::gguf::MappedGguf;

        let file = MappedGguf::open(path)?;
        let reader = file.reader();

        // GH-707: Check declared tensor count vs actually parsed tensors
        // A truncated GGUF will have fewer tensors than the header declares
        let declared_count = reader.tensor_count as usize;
        let parsed_count = reader.tensors.len();
        if parsed_count < declared_count {
            return Err(crate::AprenderError::FormatError {
                message: format!(
                    "Truncated GGUF: header declares {} tensors but only {} were parsed \
                     (file may be truncated or corrupted)",
                    declared_count, parsed_count
                ),
            });
        }

        // S1-FIX: Check file size covers the data section.
        // A half-truncated file can have all tensor INFO parsed but DATA missing.
        // The reader successfully parsed tensor metadata (offsets are relative to data_offset).
        // If the file is smaller than data_offset + highest_tensor_offset, it's truncated.
        let file_size = std::fs::metadata(path)
            .map(|m| m.len())
            .unwrap_or(0);
        let data_start = reader.data_offset as u64;
        if let Some(last) = reader.tensors.iter().max_by_key(|t| t.offset) {
            // The last tensor's data starts at data_offset + tensor.offset.
            // We need at least 1 byte of data there for it to be valid.
            let min_required = data_start + last.offset + 1;
            if file_size < min_required {
                return Err(crate::AprenderError::FormatError {
                    message: format!(
                        "Truncated GGUF: file is {} bytes but tensor data starts at byte {} \
                         (file is {} bytes too short)",
                        file_size,
                        min_required - 1,
                        min_required - file_size
                    ),
                });
            }
        }

        let sizes = reader.tensors.iter().map(|t| {
            t.dims
                .iter()
                .fold(1, |n: usize, &d| n.saturating_mul(d as usize))
        });
        let tensors = Self::validate_each(sizes, |i| {
            let name = &reader.tensors[i].name;
            // Uses the reader's dequantization (handles Q4K, Q6K, etc.)
            match file.get_tensor_f32(name) {
                Ok((f32_data, _shape)) => self.compute_tensor_validation(name, &f32_data),
                // A tensor the reader cannot decode is a validation FAILURE, not a
                // tensor to omit from the count. The two guards above catch a
                // truncated FILE; this catches a single tensor whose declared extent
                // overruns it. See `unreadable_tensor_validation`.
                Err(e) => Self::unreadable_tensor_validation(name, &e.to_string()),
            }
        });
        Ok(Self::report_of_tensors(FormatType::Gguf, path, tensors))
    }

    /// Validate tensors `0..sizes.len()` with `validate`, results in that order.
    ///
    /// `sizes` are the element counts. Tensors run in parallel, but only as many at a time
    /// as decode to [`Self::ELEMENTS_IN_FLIGHT`] values (always at least one), so memory
    /// does not grow with the number of cores.
    fn validate_each(
        sizes: impl Iterator<Item = usize>,
        validate: impl Fn(usize) -> TensorValidation + Sync,
    ) -> Vec<TensorValidation> {
        #[cfg(feature = "parallel")]
        use rayon::prelude::*;

        let sizes: Vec<usize> = sizes.collect();
        let mut results = Vec::with_capacity(sizes.len());
        while results.len() < sizes.len() {
            let start = results.len();
            let mut end = start + 1;
            let mut elements = sizes[start];
            while end < sizes.len() {
                elements = elements.saturating_add(sizes[end]);
                if elements > Self::ELEMENTS_IN_FLIGHT {
                    break;
                }
                end += 1;
            }
            #[cfg(feature = "parallel")]
            results.par_extend((start..end).into_par_iter().map(&validate));
            #[cfg(not(feature = "parallel"))]
            results.extend((start..end).map(&validate));
        }
        results
    }

    /// 1 GiB of f32 values.
    const ELEMENTS_IN_FLIGHT: usize = 1 << 28;

    /// The report over per-tensor results. An unreadable tensor has no elements, so it
    /// adds to the failures and to nothing else.
    fn report_of_tensors(
        format: FormatType,
        path: &Path,
        tensors: Vec<TensorValidation>,
    ) -> ValidationReport {
        let failed_tensor_count = tensors.iter().filter(|t| !t.is_valid).count();
        ValidationReport {
            format,
            file_path: path.display().to_string(),
            is_valid: failed_tensor_count == 0,
            tensor_count: tensors.len(),
            failed_tensor_count,
            total_nan_count: tensors.iter().map(|t| t.nan_count).sum(),
            total_inf_count: tensors.iter().map(|t| t.inf_count).sum(),
            all_zero_tensors: tensors
                .iter()
                .filter(|t| t.is_all_zeros())
                .map(|t| t.name.clone())
                .collect(),
            tensors,
            duration_ms: 0, // Set by caller
        }
    }

    fn validate_safetensors(&self, path: &Path) -> Result<ValidationReport> {
        use crate::serialization::safetensors::MappedSafeTensors;

        let mapped = MappedSafeTensors::open(path).map_err(|e| AprenderError::FormatError {
            message: format!("SafeTensors open failed: {e}"),
        })?;

        let names = mapped.tensor_names();
        let sizes = names.iter().map(|name| {
            mapped.get_metadata(name).map_or(0, |t| {
                t.shape.iter().fold(1, |n: usize, &d| n.saturating_mul(d))
            })
        });
        let tensors = Self::validate_each(sizes, |i| {
            // get_tensor returns Result<Vec<f32>, String>
            match mapped.get_tensor(names[i]) {
                Ok(f32_data) => self.compute_tensor_validation(names[i], &f32_data),
                // Same rule as the GGUF and APR paths: unreadable is a failure,
                // not an omission. See `unreadable_tensor_validation`.
                Err(e) => Self::unreadable_tensor_validation(names[i], &e),
            }
        });
        Ok(Self::report_of_tensors(
            FormatType::SafeTensors,
            path,
            tensors,
        ))
    }
}
