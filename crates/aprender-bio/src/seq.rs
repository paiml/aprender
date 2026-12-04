//! Exact round-trip 2-bit packing of nucleotide sequences (`BIO-PACK-001`).
//!
//! Uppercase `A`, `C`, `G`, `T` take two bits each. Every other accepted
//! byte (`N`, the IUPAC ambiguity codes, and lowercase `acgtn`) sets a bit in
//! `non_acgt_mask`, stores `00` in `bases_2bit`, and keeps its raw byte in
//! `aux_bytes`. Unpacking therefore restores the input exactly.

use std::fmt;

const ACGT: [u8; 4] = *b"ACGT";

/// A nucleotide sequence in the packed layout. Only [`pack`] builds one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSeq {
    len: usize,
    bases_2bit: Vec<u8>,
    non_acgt_mask: Vec<u8>,
    aux_bytes: Vec<u8>,
}

impl PackedSeq {
    /// Number of bases in the original sequence.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the original sequence is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Packed 2-bit codes, four bases per byte, base 0 in the low bits.
    pub fn bases_2bit(&self) -> &[u8] {
        &self.bases_2bit
    }

    /// One bit per base; a set bit marks a base outside `ACGT`.
    pub fn non_acgt_mask(&self) -> &[u8] {
        &self.non_acgt_mask
    }

    /// The raw original byte of every masked position, in order.
    pub fn aux_bytes(&self) -> &[u8] {
        &self.aux_bytes
    }
}

/// Refusal raised by [`pack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqError {
    /// A byte outside the accepted grammar, at its zero-based offset.
    NotInGrammar { offset: usize, byte: u8 },
}

impl fmt::Display for SeqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInGrammar { offset, byte } => write!(
                f,
                "BIO_ERR_NOT_IN_GRAMMAR: byte 0x{byte:02x} at offset {offset} is not an accepted nucleotide code"
            ),
        }
    }
}

impl std::error::Error for SeqError {}

/// Packs a nucleotide sequence. Fails on the first byte outside the grammar.
pub fn pack(seq: &[u8]) -> Result<PackedSeq, SeqError> {
    let mut bases_2bit = vec![0u8; seq.len().div_ceil(4)];
    let mut non_acgt_mask = vec![0u8; seq.len().div_ceil(8)];
    let mut aux_bytes = Vec::new();
    for (offset, &byte) in seq.iter().enumerate() {
        let code: u8 = match byte {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            // Lowercase soft-masked bases are masked too: a 1-bit mask cannot
            // tell them from uppercase, and unpacking must restore the case.
            b'N' | b'R' | b'Y' | b'S' | b'W' | b'K' | b'M' | b'B' | b'D' | b'H' | b'V' | b'a'
            | b'c' | b'g' | b't' | b'n' => {
                non_acgt_mask[offset / 8] |= 1 << (offset % 8);
                aux_bytes.push(byte);
                continue;
            }
            _ => return Err(SeqError::NotInGrammar { offset, byte }),
        };
        bases_2bit[offset / 4] |= code << ((offset % 4) * 2);
    }
    Ok(PackedSeq {
        len: seq.len(),
        bases_2bit,
        non_acgt_mask,
        aux_bytes,
    })
}

/// Restores the exact bytes that [`pack`] was given.
pub fn unpack(packed: &PackedSeq) -> Vec<u8> {
    let mut out = Vec::with_capacity(packed.len);
    let mut aux = packed.aux_bytes.iter();
    for offset in 0..packed.len {
        if packed.non_acgt_mask[offset / 8] & (1 << (offset % 8)) != 0 {
            // Invariant: `pack` stores exactly one aux byte per masked position.
            out.push(*aux.next().expect("one aux byte per masked position"));
        } else {
            let code = (packed.bases_2bit[offset / 4] >> ((offset % 4) * 2)) & 0b11;
            out.push(ACGT[usize::from(code)]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const GRAMMAR: &[u8] = b"ACGTNRYSWKMBDHVacgtn";

    #[test]
    fn clean_uppercase_round_trips_with_no_aux_bytes() {
        let seq = b"ACGTACGTTTGA";
        let packed = pack(seq).expect("ACGT is in the grammar");
        assert_eq!(unpack(&packed), seq.to_vec());
        assert!(packed.aux_bytes().is_empty());
        assert!(packed.non_acgt_mask().iter().all(|&b| b == 0));
        assert_eq!(packed.bases_2bit().len(), 3);
    }

    #[test]
    fn codes_are_a_c_g_t_low_bits_first() {
        // A=00 C=01 G=10 T=11; base 0 occupies bits 0..2 of byte 0.
        let packed = pack(b"ACGT").expect("ACGT is in the grammar");
        assert_eq!(packed.bases_2bit(), &[0b11_10_01_00]);
    }

    #[test]
    fn masked_positions_store_zero_bits_and_keep_their_byte() {
        let with_n = pack(b"ANA").expect("N is in the grammar");
        let with_r = pack(b"ARA").expect("R is in the grammar");
        assert_eq!(with_n.bases_2bit(), &[0]);
        assert_eq!(with_r.bases_2bit(), &[0]);
        assert_eq!(with_n.aux_bytes(), b"N");
        assert_eq!(with_r.aux_bytes(), b"R");
    }

    #[test]
    fn lowercase_soft_masked_bases_round_trip() {
        let seq = b"acgtNnACgt";
        let packed = pack(seq).expect("lowercase acgtn is in the grammar");
        assert_eq!(unpack(&packed), seq.to_vec());
    }

    #[test]
    fn empty_sequence_round_trips() {
        let packed = pack(b"").expect("empty is valid");
        assert!(packed.is_empty());
        assert_eq!(unpack(&packed), Vec::<u8>::new());
    }

    #[test]
    fn byte_outside_the_grammar_fails_at_its_offset() {
        let err = pack(b"ACGX").expect_err("X is not an IUPAC code");
        assert_eq!(
            err,
            SeqError::NotInGrammar {
                offset: 3,
                byte: b'X'
            }
        );
    }

    proptest! {
        #[test]
        fn unpack_of_pack_is_identity(
            seq in proptest::collection::vec(proptest::sample::select(GRAMMAR.to_vec()), 0..512)
        ) {
            let packed = pack(&seq).expect("generated bytes are in the grammar");
            prop_assert_eq!(unpack(&packed), seq);
        }
    }
}
