//! Strict `chr[:start[-end]]` region parser for index queries (`BIO-REGION-001`).
//!
//! Text coordinates are 1-based and inclusive; [`Region`] is 0-based and half-open,
//! so `chr1:100-200` is `start == 99`, `end == Some(200)`. Every refusal carries a
//! stable `BIO_ERR_REGION_*` code.

use std::fmt;

/// A genomic region: a contig plus a 0-based, half-open `[start, end)` span.
/// `end == None` means "to the end of the contig".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    /// The contig (reference) name, exactly as written before the first `:`.
    pub contig: String,
    /// 0-based inclusive start.
    pub start: u64,
    /// 0-based exclusive end, or `None` for an open end.
    pub end: Option<u64>,
}

/// A refusal while parsing a region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionError {
    /// The region text is empty.
    Empty,
    /// The contig name before the first `:` is empty.
    EmptyContig,
    /// More than one `:` separates contig from coordinates.
    ExtraColon,
    /// A coordinate holds a character other than a digit (comma, sign, letter, space).
    BadCoordinate,
    /// A coordinate does not fit in `u64`.
    Overflow,
    /// The 1-based start is `0`.
    ZeroStart,
    /// The 1-based end is before the 1-based start.
    EndBeforeStart,
    /// A coordinate is past `u32::MAX`, the range the BAI query accepts.
    PastU32,
}

impl RegionError {
    /// The stable error code, `BIO_ERR_REGION_*`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Empty => "BIO_ERR_REGION_EMPTY",
            Self::EmptyContig => "BIO_ERR_REGION_EMPTY_CONTIG",
            Self::ExtraColon => "BIO_ERR_REGION_EXTRA_COLON",
            Self::BadCoordinate => "BIO_ERR_REGION_BAD_COORDINATE",
            Self::Overflow => "BIO_ERR_REGION_OVERFLOW",
            Self::ZeroStart => "BIO_ERR_REGION_ZERO_START",
            Self::EndBeforeStart => "BIO_ERR_REGION_END_BEFORE_START",
            Self::PastU32 => "BIO_ERR_REGION_PAST_U32",
        }
    }
}

impl fmt::Display for RegionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let detail = match self {
            Self::Empty => "region text is empty",
            Self::EmptyContig => "contig name before ':' is empty",
            Self::ExtraColon => "region has more than one ':'",
            Self::BadCoordinate => "coordinate holds a character other than a digit",
            Self::Overflow => "coordinate overflows u64",
            Self::ZeroStart => "coordinates are 1-based; start 0 is refused",
            Self::EndBeforeStart => "end is before start",
            Self::PastU32 => "coordinate is past the 32-bit range",
        };
        write!(f, "{}: {detail}", self.code())
    }
}

impl std::error::Error for RegionError {}

/// Parses `chr`, `chr:start`, `chr:start-`, or `chr:start-end` (1-based inclusive).
///
/// Coordinates are plain ASCII digits. Commas (`1,000`), signs, spaces and any
/// other character are refused with [`RegionError::BadCoordinate`]. The 32-bit
/// BAI bound is not applied here; see [`Region::to_u32_range`].
///
/// # Errors
///
/// Returns a [`RegionError`] naming the first rule the text breaks.
pub fn parse_region(text: &str) -> Result<Region, RegionError> {
    if text.is_empty() {
        return Err(RegionError::Empty);
    }
    let (contig, coords) = match text.split_once(':') {
        Some((contig, coords)) => (contig, Some(coords)),
        None => (text, None),
    };
    if coords.is_some_and(|c| c.contains(':')) {
        return Err(RegionError::ExtraColon);
    }
    if contig.is_empty() {
        return Err(RegionError::EmptyContig);
    }
    match coords {
        None => Ok(whole_contig(contig)),
        Some(coords) => coords_region(contig, coords),
    }
}

/// Resolves `text` against the known `contigs` before the plain parse.
///
/// Contig names may hold `:` (`HLA-A*01:01`). The longest known name that equals
/// `text`, or that prefixes it followed by `:`, is the contig; the rest is parsed
/// as coordinates. A match is final: a malformed tail is refused, not re-split
/// against a shorter name. With no match, this is [`parse_region`].
///
/// # Errors
///
/// Returns a [`RegionError`] naming the first rule the text breaks.
pub fn parse_region_with_contigs(text: &str, contigs: &[&str]) -> Result<Region, RegionError> {
    let known = contigs
        .iter()
        .copied()
        .filter(|c| !c.is_empty())
        .filter(|c| text == *c || text.strip_prefix(*c).is_some_and(|r| r.starts_with(':')))
        .max_by_key(|c| c.len());
    match known {
        None => parse_region(text),
        Some(contig) => match text[contig.len()..].strip_prefix(':') {
            Some(coords) => coords_region(contig, coords),
            None => Ok(whole_contig(contig)),
        },
    }
}

fn whole_contig(contig: &str) -> Region {
    Region {
        contig: contig.to_owned(),
        start: 0,
        end: None,
    }
}

/// Parses the `start[-end]` part of a region on a known contig.
fn coords_region(contig: &str, coords: &str) -> Result<Region, RegionError> {
    let (start_text, end_text) = match coords.split_once('-') {
        Some((start, end)) => (start, Some(end)),
        None => (coords, None),
    };
    let start_1 = parse_coord(start_text)?;
    if start_1 == 0 {
        return Err(RegionError::ZeroStart);
    }
    let end = match end_text {
        None | Some("") => None,
        Some(text) => {
            let end_1 = parse_coord(text)?;
            if end_1 < start_1 {
                return Err(RegionError::EndBeforeStart);
            }
            Some(end_1)
        }
    };
    Ok(Region {
        contig: contig.to_owned(),
        start: start_1.saturating_sub(1),
        end,
    })
}

/// Reads one coordinate: plain ASCII digits, or comma-grouped digits. A grouped
/// coordinate is a 1-3 digit leading group followed by groups of exactly three
/// digits (`1,000`, `1,234,567`). Any other shape, character or comma is refused.
fn parse_coord(text: &str) -> Result<u64, RegionError> {
    let mut groups = text.split(',');
    let lead = groups.next().unwrap_or("");
    let rest: Vec<&str> = groups.collect();
    let lead_ok = if rest.is_empty() {
        !lead.is_empty()
    } else {
        (1..=3).contains(&lead.len())
    };
    if !lead_ok || !rest.iter().all(|g| g.len() == 3) {
        return Err(RegionError::BadCoordinate);
    }
    lead.chars()
        .chain(rest.iter().flat_map(|g| g.chars()))
        .try_fold(0_u64, |value, ch| {
            let digit = ch.to_digit(10).ok_or(RegionError::BadCoordinate)?;
            value
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(digit)))
                .ok_or(RegionError::Overflow)
        })
}

impl Region {
    /// The `(beg, end)` pair for `bai::Bai::query_chunks`: `end` defaults to `u32::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`RegionError::PastU32`] when `start` or `end` does not fit in `u32`,
    /// or when `start == u32::MAX`: that is 1-based `2^32`, past the 32-bit range,
    /// and an open end would otherwise collapse to the empty range `[MAX, MAX)`.
    pub fn to_u32_range(&self) -> Result<(u32, u32), RegionError> {
        let beg = u32::try_from(self.start).map_err(|_| RegionError::PastU32)?;
        if beg == u32::MAX {
            return Err(RegionError::PastU32);
        }
        let end = match self.end {
            Some(end) => u32::try_from(end).map_err(|_| RegionError::PastU32)?,
            None => u32::MAX,
        };
        Ok((beg, end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok<T, E: fmt::Debug>(r: Result<T, E>) -> T {
        r.expect("expected Ok")
    }

    fn refused(text: &str) -> RegionError {
        parse_region(text).expect_err("expected Err")
    }

    fn region(contig: &str, start: u64, end: Option<u64>) -> Region {
        Region {
            contig: contig.to_owned(),
            start,
            end,
        }
    }

    #[test]
    fn closed_range_converts_one_based_inclusive_to_half_open() {
        assert_eq!(
            ok(parse_region("chr1:100-200")),
            region("chr1", 99, Some(200))
        );
    }

    #[test]
    fn bare_contig_spans_the_whole_contig() {
        assert_eq!(ok(parse_region("chr1")), region("chr1", 0, None));
    }

    #[test]
    fn single_and_open_ended_starts() {
        assert_eq!(ok(parse_region("chr1:100")), region("chr1", 99, None));
        assert_eq!(ok(parse_region("chr1:100-")), region("chr1", 99, None));
    }

    #[test]
    fn thousands_separators_in_coordinates_are_accepted() {
        assert_eq!(
            ok(parse_region("chr1:1,000-2,000")),
            region("chr1", 999, Some(2000))
        );
        assert_eq!(ok(parse_region("chr1:1,000")), region("chr1", 999, None));
        assert_eq!(
            ok(parse_region("chr1:1,000,000-1,000,005")),
            region("chr1", 999_999, Some(1_000_005))
        );
    }

    #[test]
    fn malformed_comma_use_is_refused() {
        assert_eq!(refused("chr1:,100"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1,,000"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1,000,"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1,000-,2000"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1,000-2,000,"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:,"), RegionError::BadCoordinate);
    }

    #[test]
    fn ungrouped_comma_digits_are_refused() {
        assert_eq!(refused("chr1:1,5-20"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1,2,3"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1,0000"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1234,567"), RegionError::BadCoordinate);
    }

    #[test]
    fn grouped_comma_coordinates_with_leading_group_are_accepted() {
        assert_eq!(
            ok(parse_region("chr1:1,234,567")),
            region("chr1", 1_234_566, None)
        );
        assert_eq!(
            ok(parse_region("chr1:12,345")),
            region("chr1", 12_344, None)
        );
    }

    #[test]
    fn comma_coordinate_overflow_is_still_refused() {
        assert_eq!(
            refused("chr1:18,446,744,073,709,551,616"),
            RegionError::Overflow
        );
    }

    #[test]
    fn contig_with_colon_resolves_against_the_contig_list() {
        let contigs = ["chr1", "HLA-A*01:01"];
        assert_eq!(
            ok(parse_region_with_contigs("HLA-A*01:01", &contigs)),
            region("HLA-A*01:01", 0, None)
        );
        assert_eq!(
            ok(parse_region_with_contigs("HLA-A*01:01:100-200", &contigs)),
            region("HLA-A*01:01", 99, Some(200))
        );
    }

    #[test]
    fn colon_contig_without_a_list_entry_is_still_refused() {
        assert_eq!(refused("HLA-A*01:01:100-200"), RegionError::ExtraColon);
        assert_eq!(
            parse_region_with_contigs("HLA-A*01:01:100-200", &["chr1"]),
            Err(RegionError::ExtraColon)
        );
    }

    #[test]
    fn longest_known_contig_name_wins() {
        let contigs = ["HLA-A*01", "HLA-A*01:01"];
        assert_eq!(
            ok(parse_region_with_contigs("HLA-A*01:01:100-200", &contigs)),
            region("HLA-A*01:01", 99, Some(200))
        );
        assert_eq!(
            ok(parse_region_with_contigs("HLA-A*01:100-200", &contigs)),
            region("HLA-A*01", 99, Some(200))
        );
    }

    #[test]
    fn contig_match_requires_a_colon_boundary() {
        assert_eq!(
            ok(parse_region_with_contigs("chr10:5", &["chr1"])),
            region("chr10", 4, None)
        );
    }

    #[test]
    fn unknown_contig_falls_back_to_plain_parsing() {
        assert_eq!(
            ok(parse_region_with_contigs("chr1:1-2", &["chr2"])),
            region("chr1", 0, Some(2))
        );
    }

    #[test]
    fn empty_contig_list_entry_never_matches() {
        assert_eq!(
            parse_region_with_contigs(":100", &[""]),
            Err(RegionError::EmptyContig)
        );
    }

    #[test]
    fn bad_coordinates_after_a_known_colon_contig_are_refused() {
        let contigs = ["HLA-A*01:01"];
        assert_eq!(
            parse_region_with_contigs("HLA-A*01:01:", &contigs),
            Err(RegionError::BadCoordinate)
        );
        assert_eq!(
            parse_region_with_contigs("HLA-A*01:01:-5", &contigs),
            Err(RegionError::BadCoordinate)
        );
    }

    #[test]
    fn single_base_range_is_one_wide() {
        assert_eq!(ok(parse_region("chr1:5-5")), region("chr1", 4, Some(5)));
    }

    #[test]
    fn refuses_empty_text() {
        assert_eq!(refused(""), RegionError::Empty);
        assert!(refused("").to_string().starts_with("BIO_ERR_REGION_EMPTY:"));
    }

    #[test]
    fn refuses_empty_contig() {
        assert_eq!(refused(":100-200"), RegionError::EmptyContig);
    }

    #[test]
    fn refuses_more_than_one_colon() {
        assert_eq!(refused("chr1:1:2"), RegionError::ExtraColon);
    }

    #[test]
    fn refuses_signs_letters_and_spaces_in_coordinates() {
        assert_eq!(refused("chr1:-100"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:+100"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1e3"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:1 00"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:-"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:"), RegionError::BadCoordinate);
        assert_eq!(refused("chr1:100-1-2"), RegionError::BadCoordinate);
    }

    #[test]
    fn refuses_u64_overflow() {
        assert_eq!(
            refused("chr1:99999999999999999999999"),
            RegionError::Overflow
        );
    }

    #[test]
    fn refuses_zero_start() {
        assert_eq!(refused("chr1:0"), RegionError::ZeroStart);
        assert_eq!(refused("chr1:0-10"), RegionError::ZeroStart);
    }

    #[test]
    fn refuses_end_before_start() {
        assert_eq!(refused("chr1:200-100"), RegionError::EndBeforeStart);
    }

    #[test]
    fn parse_accepts_coordinates_past_u32_and_range_refuses_them() {
        let parsed = ok(parse_region("chr1:5000000000"));
        assert_eq!(parsed, region("chr1", 4_999_999_999, None));
        assert_eq!(parsed.to_u32_range(), Err(RegionError::PastU32));
        let closed = ok(parse_region("chr1:5000000000-5000000001"));
        assert_eq!(closed, region("chr1", 4_999_999_999, Some(5_000_000_001)));
        assert_eq!(closed.to_u32_range(), Err(RegionError::PastU32));
        let wide_end = ok(parse_region("chr1:1-4294967296"));
        assert_eq!(wide_end.to_u32_range(), Err(RegionError::PastU32));
        assert!(ok(parse_region("chr1:5000000000"))
            .to_u32_range()
            .expect_err("expected Err")
            .to_string()
            .starts_with("BIO_ERR_REGION_PAST_U32:"));
    }

    #[test]
    fn parse_overflow_of_u64_is_still_refused() {
        assert_eq!(refused("chr1:18446744073709551616"), RegionError::Overflow);
    }

    #[test]
    fn every_refusal_code_is_stable_and_prefixed() {
        let cases = [
            (RegionError::Empty, "BIO_ERR_REGION_EMPTY"),
            (RegionError::EmptyContig, "BIO_ERR_REGION_EMPTY_CONTIG"),
            (RegionError::ExtraColon, "BIO_ERR_REGION_EXTRA_COLON"),
            (RegionError::BadCoordinate, "BIO_ERR_REGION_BAD_COORDINATE"),
            (RegionError::Overflow, "BIO_ERR_REGION_OVERFLOW"),
            (RegionError::ZeroStart, "BIO_ERR_REGION_ZERO_START"),
            (
                RegionError::EndBeforeStart,
                "BIO_ERR_REGION_END_BEFORE_START",
            ),
            (RegionError::PastU32, "BIO_ERR_REGION_PAST_U32"),
        ];
        for (err, code) in cases {
            assert_eq!(err.code(), code);
            assert!(err.to_string().starts_with(code), "{err}");
            assert!(std::error::Error::source(&err).is_none());
        }
    }

    #[test]
    fn to_u32_range_defaults_end_to_u32_max() {
        assert_eq!(ok(ok(parse_region("chr1")).to_u32_range()), (0, u32::MAX));
        assert_eq!(
            ok(ok(parse_region("chr1:100-200")).to_u32_range()),
            (99, 200)
        );
    }

    #[test]
    fn to_u32_range_refuses_values_past_u32() {
        let wide = region("chr1", u64::from(u32::MAX) + 1, None);
        assert_eq!(wide.to_u32_range(), Err(RegionError::PastU32));
        let wide_end = region("chr1", 0, Some(u64::from(u32::MAX) + 1));
        assert_eq!(wide_end.to_u32_range(), Err(RegionError::PastU32));
    }

    #[test]
    fn open_end_at_2_pow_32_is_refused_not_collapsed() {
        // 1-based 4294967296 is 0-based u32::MAX: past the 32-bit range.
        assert_eq!(
            ok(parse_region("chr1:4294967296")).to_u32_range(),
            Err(RegionError::PastU32)
        );
        assert_eq!(
            ok(parse_region("chr1:4294967296-")).to_u32_range(),
            Err(RegionError::PastU32)
        );
    }

    #[test]
    fn last_1_based_u32_position_keeps_an_open_end() {
        // 1-based 4294967295 is 0-based u32::MAX - 1: the last in-range start.
        assert_eq!(
            ok(ok(parse_region("chr1:4294967295")).to_u32_range()),
            (u32::MAX - 1, u32::MAX)
        );
    }

    #[test]
    fn region_range_queries_the_tiny_bai_fixture() {
        let bai = ok(crate::bai::read_bai(include_bytes!(
            "../tests/fixtures/tiny.bai"
        )));
        let (beg, end) = ok(ok(parse_region("chr1:100-200")).to_u32_range());
        let _chunks = ok(bai.query_chunks(0, beg, end));
    }
}
