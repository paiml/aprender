use super::*;
use crate::format::rosetta::RosettaStone;
use std::io::Write;

fn write_sparse_gguf(path: &Path, payload_elems: u64, file_payload_bytes: u64) -> usize {
    let mut f = File::create(path).expect("create sparse gguf");
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    let (k, v) = (b"general.architecture", b"qwen4exp");
    hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(v.len() as u64).to_le_bytes());
    hdr.extend_from_slice(v);
    let tn = b"blk.0.attn_q.weight";
    hdr.extend_from_slice(&(tn.len() as u64).to_le_bytes());
    hdr.extend_from_slice(tn);
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&payload_elems.to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    let unaligned_end = hdr.len();
    let aligned = (unaligned_end + 31) & !31;
    hdr.resize(aligned, 0);
    f.write_all(&hdr).expect("write header");
    f.set_len(aligned as u64 + file_payload_bytes)
        .expect("set sparse len");
    unaligned_end
}

struct CountingReader<R> {
    inner: R,
    bytes_read: std::rc::Rc<std::cell::Cell<u64>>,
}

impl<R: std::io::Read> std::io::Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read.set(self.bytes_read.get() + n as u64);
        Ok(n)
    }
}

#[test]
fn gguf_header_only_reads_zero_tensor_payload_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("sparse_64m.gguf");
    let elems = 16 * 1024 * 1024u64;
    let bytes = elems * 4;
    let exact_hdr_end = write_sparse_gguf(&path, elems, bytes);

    let counter = std::rc::Rc::new(std::cell::Cell::new(0u64));
    let cr = CountingReader {
        inner: File::open(&path).expect("open sparse gguf"),
        bytes_read: std::rc::Rc::clone(&counter),
    };
    let reader = GgufReader::from_reader_header(cr).expect("header-only parse");
    assert_eq!(
        counter.get(),
        exact_hdr_end as u64,
        "must read exact header+table bytes only"
    );
    assert!(counter.get() <= reader.data_offset as u64);

    let report = RosettaStone::new()
        .inspect(&path)
        .expect("header-only inspect");
    assert_eq!(report.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(report.tensors.len(), 1);
    assert_eq!(report.tensors[0].size_bytes, bytes as usize);

    let listed = list_tensors(&path, TensorListOptions::new()).expect("header-only tensors");
    assert_eq!(listed.tensor_count, 1);
    assert_eq!(listed.tensors[0].size_bytes, bytes as usize);
}

#[test]
fn gguf_header_only_still_refuses_truncated_and_oversized_elements() {
    let dir = tempfile::tempdir().expect("tempdir");
    let trunc = dir.path().join("truncated.gguf");
    write_sparse_gguf(&trunc, 16 * 1024 * 1024, 4096);
    assert!(RosettaStone::new().inspect(&trunc).is_err());
    assert!(list_tensors(&trunc, TensorListOptions::new()).is_err());

    // Q4-VERB-01b: 20.48B-element PLE table (Qwen4 shard 2) is accepted in header-only inspect.
    let ple = dir.path().join("ple_20b.gguf");
    let ple_elems = 128u64 * 160_003_584u64;
    write_sparse_gguf(&ple, ple_elems, ple_elems * 4);
    let rep = RosettaStone::new().inspect(&ple).expect("accept 20.48B PLE tensor");
    assert_eq!(rep.tensors[0].size_bytes, (ple_elems * 4) as usize);

    // > 32B elements is still refused.
    let huge = dir.path().join("huge_elems.gguf");
    write_sparse_gguf(&huge, 32_000_000_001, 32_000_000_001 * 4);
    assert!(RosettaStone::new().inspect(&huge).is_err());
}

#[test]
fn gguf_header_only_refuses_deeply_nested_arrays() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
    let k = b"evil.nested";
    buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
    buf.extend_from_slice(k);
    buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    for _ in 0..40 {
        buf.extend_from_slice(&9u32.to_le_bytes()); // elem_type = ARRAY
        buf.extend_from_slice(&1u64.to_le_bytes()); // count = 1
    }
    let err = GgufReader::from_reader_header(std::io::Cursor::new(buf))
        .expect_err("deeply nested GGUF array must fail instead of overflowing stack");
    assert!(err.to_string().contains("depth"), "unexpected error: {err}");
}
