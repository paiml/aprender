//! Seeded read simulation from a reference (`bio.simulate.reads`, `NB-SIM-004`).
//!
//! Substitutions are the only error modelled. Read `i` draws from its own random
//! stream, so it depends on the seed and `i`, not on the read count.

use crate::fasta::FastaRecord;
use crate::fastq::FastqRecord;
use std::collections::BTreeSet;
use std::fmt;

const BASES: [u8; 4] = *b"ACGT";

/// What to simulate. `substitution_rate` is per base.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadModel {
    pub seed: u64,
    pub count: u64,
    pub read_length: usize,
    pub substitution_rate: f64,
}

/// Where one read came from: `reference[start..end]`, 0-based, end exclusive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruthRow {
    pub read: String,
    pub reference: String,
    pub start: usize,
    pub end: usize,
    pub strand: char,
    /// 0-based offset in the read, the reference base on this strand, the read base.
    pub errors: Vec<(usize, char, char)>,
}

/// Tab-separated text. Errors are `offset:from>to` joined by commas, `.` for none.
pub fn truth_tsv(truth: &[TruthRow]) -> String {
    let mut out = String::from("#read\treference\tstart\tend\tstrand\terrors\n");
    for row in truth {
        let text = |(at, from, to): &(usize, char, char)| format!("{at}:{from}>{to}");
        let errors = row.errors.iter().map(text).collect::<Vec<_>>().join(",");
        let errors = if errors.is_empty() { "." } else { &errors };
        let source = format!("{}\t{}", row.read, row.reference);
        let span = format!("{}\t{}\t{}", row.start, row.end, row.strand);
        out.push_str(&format!("{source}\t{span}\t{errors}\n"));
    }
    out
}

/// Refusal raised by [`simulate_reads`]: the rule (no `BIO_ERR_` prefix) and its cause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulateError {
    pub rule: &'static str,
    pub detail: String,
}

impl fmt::Display for SimulateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BIO_ERR_{}: {}", self.rule, self.detail)
    }
}
impl std::error::Error for SimulateError {}

fn refuse<T>(rule: &'static str, detail: String) -> Result<T, SimulateError> {
    Err(SimulateError { rule, detail })
}

/// Simulates `model.count` reads and their truth rows, in the same order. Starts are
/// uniform over every position where a read fits. The quality is always Phred 30.
pub fn simulate_reads(
    reference: &[FastaRecord],
    model: &ReadModel,
) -> Result<(Vec<FastqRecord>, Vec<TruthRow>), SimulateError> {
    check(reference, model)?;
    let starts = |rec: &FastaRecord| rec.seq.len() - model.read_length + 1;
    let total: usize = reference.iter().map(starts).sum();
    let (mut reads, mut truth) = (Vec::new(), Vec::new());
    for index in 0..model.count {
        let mut rng = Stream([0, index], model.seed);
        let (mut source, mut start) = (&reference[0], rng.below(total));
        for rec in reference {
            source = rec;
            if start < starts(rec) {
                break;
            }
            start -= starts(rec);
        }
        let end = start + model.read_length;
        let mut seq = source.seq[start..end].to_vec();
        let strand = if rng.below(2) == 0 { '+' } else { '-' };
        if strand == '-' {
            seq.reverse();
            for base in &mut seq {
                *base = BASES[3 - code(*base)];
            }
        }
        let mut errors = Vec::new();
        for (at, base) in seq.iter_mut().enumerate() {
            let draw = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            if draw < model.substitution_rate {
                let to = BASES[(code(*base) + 1 + rng.below(3)) % 4];
                errors.push((at, char::from(*base), char::from(to)));
                *base = to;
            }
        }
        let (name, qual) = (format!("sim_{}", index + 1), vec![b'?'; seq.len()]);
        truth.push(TruthRow {
            read: name.clone(),
            reference: source.name.clone(),
            start,
            end,
            strand,
            errors,
        });
        reads.push(FastqRecord { name, seq, qual });
    }
    Ok((reads, truth))
}

fn check(reference: &[FastaRecord], model: &ReadModel) -> Result<(), SimulateError> {
    let (rate, length) = (model.substitution_rate, model.read_length);
    if !(0.0..=1.0).contains(&rate) {
        return refuse("SIM_RATE", format!("rate {rate} is outside 0..=1"));
    }
    let shortest = reference.iter().map(|r| r.seq.len()).min().unwrap_or(0);
    if length == 0 || length > shortest {
        let detail = format!("read length {length}, shortest reference {shortest}");
        return refuse("SIM_READ_LENGTH", detail);
    }
    let mut names = BTreeSet::new();
    for FastaRecord { name, seq, .. } in reference {
        let plain = !name.is_empty() && name.bytes().all(|b| b.is_ascii_graphic());
        if !plain || !names.insert(name) {
            return refuse("SIM_REFERENCE", format!("bad or repeated name {name:?}"));
        }
        if let Some(at) = seq.iter().position(|b| !BASES.contains(b)) {
            return refuse("SIM_REFERENCE", format!("{name} offset {at} is not ACGT"));
        }
    }
    Ok(())
}

/// Index in [`BASES`]; [`check`] has refused every other byte.
fn code(base: u8) -> usize {
    BASES.iter().position(|&b| b == base).unwrap_or(0)
}

/// One read's random stream: `[draw, read]` and the seed. `aprender-rand` has the
/// same Philox generator, but this crate's dependency allowlist admits no crate.
struct Stream([u64; 2], u64);

impl Stream {
    fn next_u64(&mut self) -> u64 {
        let half = |x: u64| [x as u32, (x >> 32) as u32];
        let [[d0, d1], [r0, r1]] = self.0.map(half);
        let out = philox4x32_10([d0, d1, r0, r1], half(self.1));
        self.0[0] += 1;
        u64::from(out[0]) | (u64::from(out[1]) << 32)
    }

    /// A number in `0..n` (`n > 0`); the bias is below `n / 2^64`.
    fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }
}

/// Philox 4x32-10 (Salmon et al., SC 2011).
fn philox4x32_10(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let a = u64::from(c[0]) * 0xD251_1F53;
        let b = u64::from(c[2]) * 0xCD9E_8D57;
        let (x, y) = ((b >> 32) as u32 ^ c[1], (a >> 32) as u32 ^ c[3]);
        c = [x ^ k[0], b as u32, y ^ k[1], a as u32];
        k[0] = k[0].wrapping_add(0x9E37_79B9);
        k[1] = k[1].wrapping_add(0xBB67_AE85);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fastq;

    fn rec(name: &str, seq: &[u8]) -> FastaRecord {
        FastaRecord {
            name: name.to_owned(),
            description: None,
            seq: seq.to_vec(),
        }
    }

    fn reference() -> Vec<FastaRecord> {
        vec![
            rec("chr1", b"ACGGTCATTGCAAGCTTAGGCATCCGATAC"),
            rec("chr2", b"TTGACCGTAAGC"),
        ]
    }

    fn model() -> ReadModel {
        ReadModel {
            seed: 42,
            count: 400,
            read_length: 10,
            substitution_rate: 0.1,
        }
    }

    fn run(model: &ReadModel) -> (Vec<FastqRecord>, Vec<TruthRow>) {
        simulate_reads(&reference(), model).expect("valid model")
    }

    /// The FASTQ text followed by the truth text.
    fn text(model: &ReadModel) -> String {
        let (reads, truth) = run(model);
        fastq::format_records(&reads).expect("formats") + &truth_tsv(&truth)
    }

    /// Rebuilds a read from one line of the truth text and the reference alone.
    fn rebuild(line: &str) -> (String, Vec<u8>) {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 6, "{line}");
        let span = cols[2].parse::<usize>().expect("start")..cols[3].parse().expect("end");
        let refs = reference();
        let source = refs
            .iter()
            .find(|r| r.name == cols[1])
            .expect("known record");
        let mut seq = source.seq[span].to_vec();
        match cols[4] {
            "+" => {}
            "-" => {
                seq.reverse();
                for b in &mut seq {
                    *b = match *b {
                        b'A' => b'T',
                        b'C' => b'G',
                        b'G' => b'C',
                        _ => b'A',
                    };
                }
            }
            other => panic!("strand {other}"),
        }
        for error in cols[5].split(',').filter(|&e| e != ".") {
            let (at, change) = error.split_once(':').expect("offset");
            let at: usize = at.parse().expect("offset");
            let (from, to) = change.split_once('>').expect("change");
            assert_eq!(from.as_bytes(), &seq[at..=at], "{line}");
            assert_ne!(from, to, "{line}");
            seq[at] = to.as_bytes()[0];
        }
        (cols[0].to_owned(), seq)
    }

    #[test]
    fn every_truth_row_rebuilds_its_read_from_the_reference() {
        let (reads, truth) = run(&model());
        let reads = fastq::parse(&fastq::format_records(&reads).expect("formats")).expect("parses");
        assert_eq!(reads.len(), 400);
        let tsv = truth_tsv(&truth);
        let mut lines = tsv.lines();
        let header = "#read\treference\tstart\tend\tstrand\terrors";
        assert_eq!(lines.next(), Some(header));
        assert_eq!(lines.clone().count(), reads.len());
        for (line, read) in lines.zip(&reads) {
            assert_eq!(rebuild(line), (read.name.clone(), read.seq.clone()));
            assert_eq!(read.qual, vec![b'?'; 10]);
        }
        for text in [">", ",", "\t-\t", "\t+\t", "\t.\n"] {
            assert!(tsv.contains(text), "{text:?} never appears");
        }
    }

    #[test]
    fn the_output_bytes_are_pinned_for_one_seed() {
        let three = ReadModel {
            count: 3,
            substitution_rate: 0.3,
            ..model()
        };
        assert_eq!(
            text(&three),
            "@sim_1\nAAGATCAGAC\n+\n??????????\n\
             @sim_2\nGTGCAATGGG\n+\n??????????\n\
             @sim_3\nTGCCTAAGCT\n+\n??????????\n\
             #read\treference\tstart\tend\tstrand\terrors\n\
             sim_1\tchr1\t11\t21\t+\t3:C>A,5:T>C,8:G>A\n\
             sim_2\tchr1\t3\t13\t-\t0:T>G,8:A>G,9:C>G\n\
             sim_3\tchr1\t12\t22\t-\t.\n"
        );
    }

    #[test]
    fn same_seed_same_bytes_another_seed_other_bytes() {
        let first = text(&model());
        assert_eq!(text(&model()), first);
        // Seeds that differ only in the low or only in the high 32 bits.
        for seed in [43, 42 | (1 << 32)] {
            let other = ReadModel { seed, ..model() };
            assert_ne!(text(&other), first, "seed {seed}");
        }
    }

    #[test]
    fn a_read_does_not_depend_on_how_many_were_asked_for() {
        let all = run(&model());
        let few = run(&ReadModel {
            count: 7,
            ..model()
        });
        assert_eq!(few.0, all.0[..7]);
        assert_eq!(few.1, all.1[..7]);
    }

    #[test]
    fn reads_start_at_every_position_where_a_read_fits() {
        let seen: BTreeSet<(String, usize)> = run(&model())
            .1
            .into_iter()
            .map(|row| (row.reference, row.start))
            .collect();
        let chr1 = (0..=20).map(|s| ("chr1".to_owned(), s));
        let chr2 = (0..=2).map(|s| ("chr2".to_owned(), s));
        assert_eq!(seen, chr1.chain(chr2).collect());
    }

    #[test]
    fn errors_follow_the_declared_rate() {
        let errors = |substitution_rate| -> usize {
            let sim = run(&ReadModel {
                substitution_rate,
                ..model()
            });
            sim.1.iter().map(|t| t.errors.len()).sum()
        };
        // 4,000 bases; the band is over five standard deviations each side.
        assert_eq!((errors(0.0), errors(1.0)), (0, 4000));
        assert!((300..=500).contains(&errors(0.1)), "{}", errors(0.1));
    }

    #[test]
    fn bad_models_and_references_are_refused_by_name() {
        let ok = reference();
        let rate = |substitution_rate| ReadModel {
            substitution_rate,
            ..model()
        };
        let length = |read_length| ReadModel {
            read_length,
            ..model()
        };
        let two = |a: &[u8], b: &str| vec![rec("chr1", a), rec(b, b"ACGTACGTACGT")];
        let cases = [
            (ok.clone(), rate(-0.1), "SIM_RATE"),
            (ok.clone(), rate(1.1), "SIM_RATE"),
            (ok.clone(), rate(f64::NAN), "SIM_RATE"),
            (ok.clone(), length(0), "SIM_READ_LENGTH"),
            (ok.clone(), length(13), "SIM_READ_LENGTH"),
            (Vec::new(), model(), "SIM_READ_LENGTH"),
            (two(b"ACGTACGTACGN", "b"), model(), "SIM_REFERENCE"),
            (two(b"ACGTACGTACGt", "b"), model(), "SIM_REFERENCE"),
            (two(b"ACGTACGTACGT", "chr1"), model(), "SIM_REFERENCE"),
            (two(b"ACGTACGTACGT", "a\tb"), model(), "SIM_REFERENCE"),
            (two(b"ACGTACGTACGT", ""), model(), "SIM_REFERENCE"),
        ];
        let table = include_str!("../tables/refusal-codes.yaml");
        for (refs, m, want) in &cases {
            let err = simulate_reads(refs, m).expect_err(want);
            assert_eq!(err.rule, *want, "{m:?}");
            assert!(table.contains(&format!("- code: {want}\n")), "{want}");
        }
        assert!(simulate_reads(&ok, &length(12)).is_ok());
        let err = simulate_reads(&ok, &length(13)).expect_err("too long");
        assert_eq!(
            err.to_string(),
            "BIO_ERR_SIM_READ_LENGTH: read length 13, shortest reference 12"
        );
    }

    #[test]
    fn philox_matches_the_random123_known_answers() {
        for (ctr, key, want) in [
            (
                [0; 4],
                [0; 2],
                [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
            ),
            (
                [u32::MAX; 4],
                [u32::MAX; 2],
                [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
            ),
            (
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0],
                [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
            ),
        ] {
            assert_eq!(philox4x32_10(ctr, key), want);
        }
    }
}
