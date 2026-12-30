//! SHA-256 of the running executable, read in chunks.
//!
//! `/health` and the F2 guard receipt both name the build by its bytes. A debug test binary
//! holds hundreds of megabytes, so it is never held in memory whole.

use std::io::{ErrorKind, Read};
use std::sync::OnceLock;

use sha2::{Digest, Sha256};

/// Bytes hashed per read. `std::io::copy` hands the hasher 8 KiB at a time, and the calls
/// around such small updates cost more than the hash itself in an unoptimised build.
const CHUNK_BYTES: usize = 1 << 20;

/// Lower-case hex SHA-256 of the running executable, or `None` when it cannot be read.
///
/// The file is read again on every call. The F2 receipt keys on this one: its test hashes the
/// same executable twice, which would prove nothing about a remembered value.
pub(crate) fn hash_current_exe() -> Option<String> {
    let mut file = std::fs::File::open(std::env::current_exe().ok()?).ok()?;
    sha256_hex(&mut file).ok()
}

/// [`hash_current_exe`], taken once per process, for `/health`.
///
/// The first call decides: a file that replaces the executable on disk later is not the
/// build that is running.
pub(crate) fn current_exe_sha256() -> Option<&'static str> {
    static SHA: OnceLock<Option<String>> = OnceLock::new();
    SHA.get_or_init(hash_current_exe).as_deref()
}

/// Lower-case hex SHA-256 of everything `reader` yields.
fn sha256_hex(reader: &mut impl Read) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_BYTES];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => return Ok(format!("{:x}", hasher.finalize())),
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {},
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunked_digest_equals_the_digest_of_the_whole() {
        let bytes: Vec<u8> = (0..CHUNK_BYTES + 4099).map(|i| (i % 251) as u8).collect();
        for len in [0, 3, CHUNK_BYTES, bytes.len()] {
            let whole = format!("{:x}", Sha256::digest(&bytes[..len]));
            let mut reader = &bytes[..len];
            assert_eq!(sha256_hex(&mut reader).expect("in-memory read"), whole);
        }
    }

    #[test]
    fn an_interrupted_read_is_retried_and_a_failed_one_is_an_error() {
        struct Scripted(Vec<std::io::Result<&'static [u8]>>);
        impl Read for Scripted {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let part = self.0.remove(0)?;
                buf[..part.len()].copy_from_slice(part);
                Ok(part.len())
            }
        }
        let fail = |kind: ErrorKind| Err(std::io::Error::from(kind));
        let mut ok = Scripted(vec![
            Ok(b"a".as_slice()),
            fail(ErrorKind::Interrupted),
            Ok(b"bc".as_slice()),
            Ok(b"".as_slice()),
        ]);
        assert_eq!(
            sha256_hex(&mut ok).expect("the retry succeeds"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut broken = Scripted(vec![Ok(b"a".as_slice()), fail(ErrorKind::Other)]);
        assert!(sha256_hex(&mut broken).is_err());
    }
}
