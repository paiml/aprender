//! GGUF binary parsing helpers

use super::types::GgufTensorInfo;
use crate::hf_pipeline::error::FetchError;

/// Read a little-endian u32 from a byte slice at the given offset.
///
/// Returns a truncation error when `pos + 4` overflows `usize` or runs past
/// `data.len()`. `pos` comes from the file being parsed, so it is untrusted.
pub(super) fn read_u32_le(data: &[u8], pos: usize) -> Result<u32, FetchError> {
    let bytes: [u8; 4] = pos
        .checked_add(4)
        .and_then(|end| data.get(pos..end))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| truncation_error(pos))?;
    Ok(u32::from_le_bytes(bytes))
}

/// Read a little-endian u64 from a byte slice at the given offset.
///
/// Returns a truncation error when `pos + 8` overflows `usize` or runs past
/// `data.len()`. `pos` comes from the file being parsed, so it is untrusted.
pub(super) fn read_u64_le(data: &[u8], pos: usize) -> Result<u64, FetchError> {
    let bytes: [u8; 8] = pos
        .checked_add(8)
        .and_then(|end| data.get(pos..end))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| truncation_error(pos))?;
    Ok(u64::from_le_bytes(bytes))
}

/// Parsed GGUF header (magic, version, counts)
pub(super) struct GgufHeader {
    pub(super) version: u32,
    pub(super) tensor_count: u64,
    pub(super) metadata_count: u64,
}

/// Parse and validate the 24-byte GGUF header
pub(super) fn parse_header(data: &[u8]) -> Result<GgufHeader, FetchError> {
    if data.len() < 24 {
        return Err(FetchError::ConfigParseError {
            message: "GGUF file too small: less than 24 bytes".to_string(),
        });
    }

    let magic = data.get(0..4).unwrap_or_default();
    if magic != b"GGUF" {
        return Err(FetchError::ConfigParseError {
            message: format!(
                "Invalid GGUF magic: expected 'GGUF', got '{}'",
                String::from_utf8_lossy(magic)
            ),
        });
    }

    let version = read_u32_le(data, 4)?;
    if version != 3 {
        return Err(FetchError::ConfigParseError {
            message: format!("Unsupported GGUF version: {version} (expected 3)"),
        });
    }

    let tensor_count = read_u64_le(data, 8)?;
    let metadata_count = read_u64_le(data, 16)?;

    Ok(GgufHeader { version, tensor_count, metadata_count })
}

/// Skip over all metadata key-value pairs, returning the position after them
pub(super) fn skip_all_metadata(
    data: &[u8],
    start: usize,
    count: u64,
) -> Result<usize, FetchError> {
    let mut pos = start;
    for _ in 0..count {
        pos = skip_gguf_string(data, pos)?;
        let value_type = read_u32_le(data, pos)?;
        pos += 4;
        pos = skip_gguf_value(data, pos, value_type)?;
    }
    Ok(pos)
}

/// Parse a single tensor info entry, returning (info, new_position)
pub(super) fn parse_tensor_info(
    data: &[u8],
    pos: usize,
) -> Result<(GgufTensorInfo, usize), FetchError> {
    let (name, mut pos) = read_gguf_string(data, pos)?;

    // n_dimensions
    let n_dims = read_u32_le(data, pos)?;
    pos += 4;

    // Dimensions
    let mut shape = Vec::with_capacity(n_dims as usize);
    for _ in 0..n_dims {
        shape.push(read_u64_le(data, pos)?);
        pos += 8;
    }

    // dtype
    let dtype = read_u32_le(data, pos)?;
    pos += 4;

    // offset
    let offset = read_u64_le(data, pos)?;
    pos += 8;

    Ok((GgufTensorInfo { name, shape, dtype, offset }, pos))
}

/// Parse all tensor info entries
pub(super) fn parse_all_tensor_info(
    data: &[u8],
    start: usize,
    count: u64,
) -> Result<Vec<GgufTensorInfo>, FetchError> {
    // Cap the reservation at the bytes left: every entry is at least 24 bytes
    // (name length 8, n_dims 4, dtype 4, offset 8), so a count that exceeds
    // the buffer can only fail on truncation, never fit in it.
    let remaining = data.len().saturating_sub(start);
    let mut tensors =
        Vec::with_capacity(usize::try_from(count).unwrap_or(usize::MAX).min(remaining));
    let mut pos = start;
    for _ in 0..count {
        let (info, new_pos) = parse_tensor_info(data, pos)?;
        tensors.push(info);
        pos = new_pos;
    }
    Ok(tensors)
}

/// Read a GGUF string at the given position, return (string, new_position)
pub(super) fn read_gguf_string(data: &[u8], pos: usize) -> Result<(String, usize), FetchError> {
    let len = read_u64_le(data, pos)?;
    // `read_u64_le` succeeded, so `pos + 8 <= data.len()` and this cannot overflow.
    let start = pos + 8;
    let end = usize::try_from(len)
        .ok()
        .and_then(|len| start.checked_add(len))
        .filter(|&end| end <= data.len())
        .ok_or_else(|| truncation_error(start))?;
    let s = String::from_utf8_lossy(&data[start..end]).to_string();
    Ok((s, end))
}

/// Skip over a GGUF string, returning the new position
pub(super) fn skip_gguf_string(data: &[u8], pos: usize) -> Result<usize, FetchError> {
    let (_, new_pos) = read_gguf_string(data, pos)?;
    Ok(new_pos)
}

/// Maximum nesting depth of GGUF arrays. Real files nest one or two levels; a
/// deeper chain is refused before recursion, so a hostile file cannot overflow
/// the stack.
const MAX_GGUF_ARRAY_DEPTH: usize = 8;

/// Skip a GGUF value based on its type, returning the new position
pub(super) fn skip_gguf_value(
    data: &[u8],
    pos: usize,
    value_type: u32,
) -> Result<usize, FetchError> {
    skip_value_at(data, pos, value_type, 0)
}

/// `enclosing` is the number of arrays that contain this value.
fn skip_value_at(
    data: &[u8],
    pos: usize,
    value_type: u32,
    enclosing: usize,
) -> Result<usize, FetchError> {
    match value_type {
        0 | 1 | 7 => skip_fixed(data, pos, 1), // UINT8, INT8, BOOL
        2 | 3 => skip_fixed(data, pos, 2),     // UINT16, INT16
        4..=6 => skip_fixed(data, pos, 4),     // UINT32, INT32, FLOAT32
        8 => skip_gguf_string(data, pos),      // STRING
        10..=12 => skip_fixed(data, pos, 8),   // UINT64, INT64, FLOAT64
        9 => skip_gguf_array(data, pos, enclosing), // ARRAY
        _ => Err(FetchError::ConfigParseError {
            message: format!("Unknown GGUF metadata type: {value_type}"),
        }),
    }
}

/// Advance over a fixed-width value of `width` bytes. A value that starts at or
/// runs past the end of `data` is a truncation error, so every returned
/// position is `<= data.len()` and later offset arithmetic stays in range.
fn skip_fixed(data: &[u8], pos: usize, width: usize) -> Result<usize, FetchError> {
    pos.checked_add(width).filter(|&end| end <= data.len()).ok_or_else(|| truncation_error(pos))
}

/// Skip a GGUF array value: type(4) + count(8) + values
/// Skip an array nested inside `enclosing` arrays (0 at the top level). Refuses
/// a chain deeper than `MAX_GGUF_ARRAY_DEPTH` before reading anything, so the
/// recursion stays bounded.
pub(super) fn skip_gguf_array(
    data: &[u8],
    pos: usize,
    enclosing: usize,
) -> Result<usize, FetchError> {
    let depth = enclosing + 1;
    if depth > MAX_GGUF_ARRAY_DEPTH {
        return Err(FetchError::ConfigParseError {
            message: format!(
                "GGUF array nesting exceeds depth {MAX_GGUF_ARRAY_DEPTH} at byte offset {pos}"
            ),
        });
    }
    let elem_type = read_u32_le(data, pos)?;
    let count_pos = pos.checked_add(4).ok_or_else(|| truncation_error(pos))?;
    let count = read_u64_le(data, count_pos)?;
    let mut p = pos.checked_add(12).ok_or_else(|| truncation_error(pos))?;
    // Every element occupies at least one byte (fixed-size types 1+, string 8,
    // nested array 12), so a count larger than the bytes left can never fit.
    // Refusing it here bounds the loop below by the buffer length.
    let fits = usize::try_from(count).is_ok_and(|n| n <= data.len().saturating_sub(p));
    if !fits {
        return Err(truncation_error(p));
    }
    for _ in 0..count {
        p = skip_value_at(data, p, elem_type, depth)?;
    }
    Ok(p)
}

/// Create a truncation error
pub(super) fn truncation_error(pos: usize) -> FetchError {
    FetchError::ConfigParseError { message: format!("GGUF file truncated at byte offset {pos}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    // skip_gguf_value match arm coverage for all GGUF metadata type tags

    #[test]
    fn test_skip_gguf_value_variant_0_1_7() {
        let data = [0u8; 16];
        // UINT8 (0)
        assert_eq!(skip_gguf_value(&data, 0, 0).expect("operation should succeed"), 1);
        // INT8 (1)
        assert_eq!(skip_gguf_value(&data, 0, 1).expect("operation should succeed"), 1);
        // BOOL (7)
        assert_eq!(skip_gguf_value(&data, 0, 7).expect("operation should succeed"), 1);
    }

    #[test]
    fn test_skip_gguf_value_variant_2_3() {
        let data = [0u8; 16];
        // UINT16 (2)
        assert_eq!(skip_gguf_value(&data, 0, 2).expect("operation should succeed"), 2);
        // INT16 (3)
        assert_eq!(skip_gguf_value(&data, 0, 3).expect("operation should succeed"), 2);
    }

    #[test]
    fn test_skip_gguf_value_variant_4_to_6() {
        let data = [0u8; 16];
        // UINT32 (4)
        assert_eq!(skip_gguf_value(&data, 0, 4).expect("operation should succeed"), 4);
        // INT32 (5)
        assert_eq!(skip_gguf_value(&data, 0, 5).expect("operation should succeed"), 4);
        // FLOAT32 (6)
        assert_eq!(skip_gguf_value(&data, 0, 6).expect("operation should succeed"), 4);
    }

    #[test]
    fn test_skip_gguf_value_variant_8() {
        // STRING: 8 bytes length (u64 LE) + string bytes
        let mut data = vec![0u8; 16];
        // length = 3 (u64 LE)
        data[0] = 3;
        // 3 bytes of string data
        data[8] = b'a';
        data[9] = b'b';
        data[10] = b'c';
        assert_eq!(skip_gguf_value(&data, 0, 8).expect("operation should succeed"), 11);
    }

    #[test]
    fn test_skip_gguf_value_variant_10_to_12() {
        let data = [0u8; 16];
        // UINT64 (10)
        assert_eq!(skip_gguf_value(&data, 0, 10).expect("operation should succeed"), 8);
        // INT64 (11)
        assert_eq!(skip_gguf_value(&data, 0, 11).expect("operation should succeed"), 8);
        // FLOAT64 (12)
        assert_eq!(skip_gguf_value(&data, 0, 12).expect("operation should succeed"), 8);
    }

    #[test]
    fn test_skip_gguf_value_variant_9() {
        // ARRAY: type(4) + count(8) + values
        // Array of 2 UINT8 values
        let mut data = vec![0u8; 32];
        // elem_type = 0 (UINT8)
        data[0] = 0;
        // count = 2 (u64 LE)
        data[4] = 2;
        assert_eq!(skip_gguf_value(&data, 0, 9).expect("operation should succeed"), 14);
    }

    #[test]
    fn test_read_gguf_string_length_overflow_is_error() {
        // A corrupt length of u64::MAX must be a truncation error, not an
        // arithmetic overflow while computing the string end.
        let mut data = vec![0u8; 16];
        data[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read_gguf_string(&data, 0).is_err());
    }

    #[test]
    fn test_read_gguf_string_length_past_end_is_error() {
        let mut data = vec![0u8; 16];
        data[..8].copy_from_slice(&9u64.to_le_bytes());
        assert!(read_gguf_string(&data, 0).is_err());
    }

    #[test]
    fn test_skip_gguf_value_unknown_type() {
        let data = [0u8; 16];
        assert!(skip_gguf_value(&data, 0, 99).is_err());
    }

    #[test]
    fn test_read_u64_le_offset_near_usize_max_is_error() {
        // A hostile offset near usize::MAX: `pos + 8` overflowed before the fix
        // (panic in debug builds). It must be a truncation error.
        let data = [0u8; 16];
        assert!(read_u64_le(&data, usize::MAX).is_err());
        assert!(read_u64_le(&data, usize::MAX - 7).is_err());
        assert!(read_u64_le(&data, usize::MAX - 1).is_err());
    }

    #[test]
    fn test_read_u64_le_exact_end_is_ok() {
        // Offset exactly at len - 8 is the last valid position.
        let mut data = vec![0u8; 16];
        data[8..16].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(read_u64_le(&data, 8).expect("operation should succeed"), 0x0102_0304_0506_0708);
    }

    #[test]
    fn test_read_u64_le_one_past_end_is_error() {
        // Offset at len - 7 leaves only 7 bytes: must be an error, not a short read.
        let data = [0u8; 16];
        assert!(read_u64_le(&data, 9).is_err());
    }

    #[test]
    fn test_read_u64_le_empty_input_is_error() {
        let data: [u8; 0] = [];
        assert!(read_u64_le(&data, 0).is_err());
    }

    #[test]
    fn test_parse_all_tensor_info_hostile_count_is_error() {
        // The tensor count is file-controlled. A count of u64::MAX must not
        // size the reservation: Vec capacity overflow panics before any entry
        // is read. It must return a truncation error instead.
        let data = [0u8; 8];
        assert!(parse_all_tensor_info(&data, 0, u64::MAX).is_err());
    }

    #[test]
    fn test_read_u32_le_offset_near_usize_max_is_error() {
        // `pos + 4` overflowed before the fix (panic in debug builds).
        let data = [0u8; 16];
        assert!(read_u32_le(&data, usize::MAX).is_err());
        assert!(read_u32_le(&data, usize::MAX - 3).is_err());
        assert!(read_u32_le(&data, usize::MAX - 4).is_err());
    }

    #[test]
    fn test_read_u32_le_exact_end_is_ok() {
        let mut data = vec![0u8; 8];
        data[4..8].copy_from_slice(&0x0102_0304u32.to_le_bytes());
        assert_eq!(read_u32_le(&data, 4).expect("operation should succeed"), 0x0102_0304);
    }

    #[test]
    fn test_read_u32_le_one_past_end_is_error() {
        let data = [0u8; 8];
        assert!(read_u32_le(&data, 5).is_err());
    }

    #[test]
    fn test_skip_gguf_value_fixed_exact_end_is_ok() {
        let data = [0u8; 16];
        assert_eq!(skip_gguf_value(&data, 15, 0).expect("operation should succeed"), 16);
        assert_eq!(skip_gguf_value(&data, 8, 10).expect("operation should succeed"), 16);
    }

    #[test]
    fn test_skip_gguf_value_fixed_past_end_is_error() {
        // A fixed-width value starting at or past the end must be a truncation
        // error, not a position beyond the buffer.
        let data = [0u8; 16];
        assert!(skip_gguf_value(&data, 16, 0).is_err());
        assert!(skip_gguf_value(&data, 9, 10).is_err());
        assert!(skip_gguf_value(&data, 13, 4).is_err());
    }

    #[test]
    fn test_skip_gguf_value_fixed_near_usize_max_is_error() {
        let data = [0u8; 16];
        assert!(skip_gguf_value(&data, usize::MAX, 0).is_err());
        assert!(skip_gguf_value(&data, usize::MAX - 3, 4).is_err());
        assert!(skip_gguf_value(&data, usize::MAX - 7, 10).is_err());
    }

    #[test]
    fn test_skip_gguf_array_pos_near_usize_max_is_error() {
        let data = [0u8; 16];
        assert!(skip_gguf_array(&data, usize::MAX, 0).is_err());
        assert!(skip_gguf_array(&data, usize::MAX - 3, 0).is_err());
    }

    #[test]
    fn test_skip_gguf_array_exact_fit_is_ok() {
        // Two UINT8 elements at pos 0: 12 header bytes + 2 = 14, the exact buffer.
        let mut data = vec![0u8; 14];
        data[4] = 2;
        assert_eq!(skip_gguf_array(&data, 0, 0).expect("operation should succeed"), 14);
    }

    #[test]
    fn test_skip_gguf_array_one_past_fit_is_error() {
        // Same array in 13 bytes: one byte short.
        let mut data = vec![0u8; 13];
        data[4] = 2;
        assert!(skip_gguf_array(&data, 0, 0).is_err());
    }

    #[test]
    fn test_skip_gguf_array_string_elements_past_end_is_error() {
        // Three empty strings need 24 bytes after the 12-byte header; 23 is short.
        let mut data = vec![0u8; 35];
        data[0] = 8;
        data[4] = 3;
        assert!(skip_gguf_array(&data, 0, 0).is_err());
    }

    #[test]
    fn test_skip_gguf_array_huge_count_short_body_is_error() {
        // count = u64::MAX with a 4-byte body. Old code spins through 2^64
        // fixed-size skips without bounds checks; must refuse at once.
        let mut data = vec![0u8; 16];
        data[4..12].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(skip_gguf_array(&data, 0, 0).is_err());
    }

    /// Build `levels` nested arrays. Each header is `[elem_type][count=1]`
    /// (12 bytes); the innermost array holds one UINT8 value.
    fn nested_arrays(levels: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for i in 0..levels {
            let elem_type: u32 = if i + 1 == levels { 0 } else { 9 };
            data.extend_from_slice(&elem_type.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
        }
        data.push(0);
        data
    }

    #[test]
    fn test_skip_gguf_array_depth_max_is_ok() {
        let data = nested_arrays(MAX_GGUF_ARRAY_DEPTH);
        assert_eq!(skip_gguf_value(&data, 0, 9).expect("operation should succeed"), data.len());
    }

    #[test]
    fn test_skip_gguf_array_depth_max_plus_one_is_error() {
        let data = nested_arrays(MAX_GGUF_ARRAY_DEPTH + 1);
        assert!(skip_gguf_value(&data, 0, 9).is_err());
    }

    #[test]
    fn test_skip_gguf_array_hostile_nesting_is_error_without_overflow() {
        // 100_000 levels of [9][1] with no terminator: 1.2 MB of input. Unbounded
        // recursion overflowed the stack (process abort); the depth bound must
        // refuse it at once.
        let mut data = Vec::with_capacity(12 * 100_000 + 1);
        for _ in 0..100_000 {
            data.extend_from_slice(&9u32.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
        }
        data.push(0);
        assert!(skip_gguf_value(&data, 0, 9).is_err());
    }
}
