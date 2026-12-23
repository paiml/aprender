//! Format conversion utilities (SMED principle).

use crate::OutputFormat;
use entrenar_common::{EntrenarError, Result};
use std::path::Path;

/// Result of a conversion operation.
#[derive(Debug, Clone)]
pub struct ConversionResult {
    /// Input path
    pub input_path: std::path::PathBuf,
    /// Output path
    pub output_path: std::path::PathBuf,
    /// Input size in bytes
    pub input_size: u64,
    /// Output size in bytes
    pub output_size: u64,
    /// Conversion duration in seconds
    pub duration_secs: f64,
}

impl ConversionResult {
    /// Get compression ratio (output/input).
    pub fn compression_ratio(&self) -> f64 {
        if self.input_size == 0 {
            return 1.0;
        }
        self.output_size as f64 / self.input_size as f64
    }

    /// Get size change as percentage.
    pub fn size_change_percent(&self) -> f64 {
        (self.compression_ratio() - 1.0) * 100.0
    }
}

/// Format converter.
pub struct FormatConverter {
    quantize: Option<Quantization>,
}

impl Default for FormatConverter {
    fn default() -> Self {
        Self::new()
    }
}

impl FormatConverter {
    /// Create a new converter.
    pub fn new() -> Self {
        Self { quantize: None }
    }

    /// Enable quantization during conversion.
    pub fn with_quantization(mut self, quantization: Quantization) -> Self {
        self.quantize = Some(quantization);
        self
    }

    /// Convert a model to the specified format. Not implemented: always an error.
    pub fn convert(
        &self,
        input: &Path,
        output: &Path,
        format: OutputFormat,
    ) -> Result<ConversionResult> {
        // Verify input exists
        if !input.exists() {
            return Err(EntrenarError::ModelNotFound {
                path: input.to_path_buf(),
            });
        }

        // #6532: this used to report a size guessed from the input and write
        // nothing. Refuse until there is a writer behind it.
        Err(EntrenarError::ConfigValue {
            field: "convert".to_string(),
            message: format!(
                "conversion to {format:?} (quantization {:?}) is not implemented, {} was not written",
                self.quantize,
                output.display()
            ),
            suggestion: "Use `apr convert`, `apr quantize` or `apr export`".to_string(),
        })
    }
}

/// Quantization options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantization {
    /// 4-bit quantization (GGUF Q4_0)
    Q4_0,
    /// 8-bit quantization (GGUF Q8_0)
    Q8_0,
    /// FP16 (half precision)
    F16,
}

impl std::str::FromStr for Quantization {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "q4_0" | "q4" | "4bit" => Ok(Self::Q4_0),
            "q8_0" | "q8" | "8bit" => Ok(Self::Q8_0),
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "none" => Err("No quantization".to_string()),
            _ => Err(format!("Unknown quantization: {s}. Use: q4_0, q8_0, f16")),
        }
    }
}

/// Convert a model file.
pub fn convert_model(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    format: OutputFormat,
) -> Result<ConversionResult> {
    FormatConverter::new().convert(input.as_ref(), output.as_ref(), format)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_converter_missing_input() {
        let result = convert_model(
            "/tmp/definitely_not_a_real_file_abc123xyz",
            "/tmp/out.safetensors",
            OutputFormat::SafeTensors,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_compression_ratio() {
        let result = ConversionResult {
            input_path: std::path::PathBuf::from("in"),
            output_path: std::path::PathBuf::from("out"),
            input_size: 1000,
            output_size: 250,
            duration_secs: 1.0,
        };

        assert!((result.compression_ratio() - 0.25).abs() < 0.01);
        assert!((result.size_change_percent() - (-75.0)).abs() < 0.1);
    }

    #[test]
    fn test_quantization_parsing() {
        assert_eq!(
            "q4_0"
                .parse::<Quantization>()
                .expect("parsing should succeed"),
            Quantization::Q4_0
        );
        assert_eq!(
            "Q8".parse::<Quantization>()
                .expect("parsing should succeed"),
            Quantization::Q8_0
        );
        assert_eq!(
            "fp16"
                .parse::<Quantization>()
                .expect("parsing should succeed"),
            Quantization::F16
        );
    }

    #[test]
    fn test_quantization_parsing_aliases() {
        assert_eq!(
            "q4".parse::<Quantization>()
                .expect("parsing should succeed"),
            Quantization::Q4_0
        );
        assert_eq!(
            "4bit"
                .parse::<Quantization>()
                .expect("parsing should succeed"),
            Quantization::Q4_0
        );
        assert_eq!(
            "8bit"
                .parse::<Quantization>()
                .expect("parsing should succeed"),
            Quantization::Q8_0
        );
        assert_eq!(
            "half"
                .parse::<Quantization>()
                .expect("parsing should succeed"),
            Quantization::F16
        );
    }

    #[test]
    fn test_quantization_parsing_none() {
        let result = "none".parse::<Quantization>();
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("No quantization"));
    }

    #[test]
    fn test_quantization_parsing_invalid() {
        let result = "q2".parse::<Quantization>();
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Unknown quantization"));
    }

    #[test]
    fn test_format_converter_default() {
        let converter = FormatConverter::default();
        assert!(converter.quantize.is_none());
    }

    #[test]
    fn test_compression_ratio_zero_input() {
        let result = ConversionResult {
            input_path: std::path::PathBuf::from("in"),
            output_path: std::path::PathBuf::from("out"),
            input_size: 0,
            output_size: 1000,
            duration_secs: 1.0,
        };
        assert_eq!(result.compression_ratio(), 1.0);
    }

    #[test]
    fn test_size_change_percent_compression() {
        let result = ConversionResult {
            input_path: std::path::PathBuf::from("in"),
            output_path: std::path::PathBuf::from("out"),
            input_size: 1000,
            output_size: 500,
            duration_secs: 1.0,
        };
        assert!((result.size_change_percent() - (-50.0)).abs() < 0.1);
    }

    #[test]
    fn test_size_change_percent_expansion() {
        let result = ConversionResult {
            input_path: std::path::PathBuf::from("in"),
            output_path: std::path::PathBuf::from("out"),
            input_size: 1000,
            output_size: 1500,
            duration_secs: 1.0,
        };
        assert!((result.size_change_percent() - 50.0).abs() < 0.1);
    }
}

#[cfg(test)]
mod no_pretence_tests {
    use super::*;

    #[test]
    fn convert_does_not_report_a_file_it_never_wrote() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("m.safetensors");
        std::fs::write(&input, [0u8; 5000]).expect("write");
        let output = dir.path().join("out.gguf");
        let result = FormatConverter::new()
            .with_quantization(Quantization::Q4_0)
            .convert(&input, &output, OutputFormat::Gguf);
        assert!(result.is_err(), "reported {result:?} and wrote nothing");
    }
}
