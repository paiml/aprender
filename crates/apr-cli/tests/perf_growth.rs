// Integration tests: expect()/panic!() are idiomatic; strict workspace lints relaxed here.
#![allow(
    clippy::disallowed_methods,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::type_complexity
)]

//! Growth tests: a hot function must not do more work than its complexity class allows.
//!
//!     make perf                 # every case, a few minutes after a clean checkout, seconds after that
//!     make perf CASE=pagerank   # one case
//!
//! Each case runs one function at two sizes and compares the WORK, not the time. Work is the number of
//! instructions valgrind counts between two markers, so a busy machine does not change the answer. If the
//! work grows faster than the case declares, the test fails.
//!
//! Why growth: the slow code this file was written for was correct, and fast on the small inputs of its unit
//! tests. Directed `PageRank` scanned the whole graph for every node. No fixed-size benchmark says so; two
//! sizes do.
//!
//! What this does NOT see: constant factors, cache misses, and the AVX-512 paths (valgrind reports a CPU
//! without them, so dispatch takes AVX2). `make perf-ab BASE=<ref>` times old against new for those.
//!
//! The gate is `#[ignore]`d, so that a run of all tests on a machine without valgrind does not judge times.
//!
//! To add a case, add one entry to `CASES`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

type Op = Box<dyn FnMut()>;

/// What is counted between the two markers.
#[derive(Clone, Copy, PartialEq)]
enum Meter {
    /// Instructions (valgrind), or CPU-bound wall time where valgrind is missing.
    Work,
    /// Bytes read through read(2) and friends. Linux only. Mapped pages are not counted.
    BytesRead,
}

/// How fast the cost may grow from the small size to the large one.
#[derive(Clone, Copy)]
enum Grows {
    Flat,
    Linear,
    Quadratic,
    /// The two sizes are two variants: the second may cost at most this many times the first.
    AtMost(f64),
}

struct Case {
    name: &'static str,
    meter: Meter,
    n: (usize, usize),
    grows: Grows,
    /// Set up the input for size `n` and return the operation to measure.
    build: fn(usize) -> Op,
}

const fn work(name: &'static str, n: (usize, usize), grows: Grows, build: fn(usize) -> Op) -> Case {
    Case {
        name,
        meter: Meter::Work,
        n,
        grows,
        build,
    }
}

const fn reads(
    name: &'static str,
    n: (usize, usize),
    grows: Grows,
    build: fn(usize) -> Op,
) -> Case {
    Case {
        name,
        meter: Meter::BytesRead,
        n,
        grows,
        build,
    }
}

#[rustfmt::skip] // one case per line
const CASES: &[Case] = &[
    // Graphs. n = nodes, about 5 edges each.
    work("pagerank_directed", (200, 800), Grows::Linear, pagerank_directed),
    work("louvain", (120, 480), Grows::Linear, louvain),
    // Clustering and mining. n = points, clusters, features; n = frequent items.
    work("agglomerative_single", (40, 160), Grows::Quadratic, agglomerative_single),
    work("dbscan_one_cluster", (60, 240), Grows::Quadratic, dbscan_one_cluster),
    work("kmeans_init_per_k", (8, 32), Grows::Linear, kmeans_init_per_k),
    work("kmeans_few_clusters_per_d", (64, 256), Grows::Linear, kmeans_few_clusters_per_d),
    work("apriori_pairs", (12, 48), Grows::Quadratic, apriori_pairs),
    // Training. n = sequence length; n = merge rules the tokenizer knows.
    work("attention_backward", (24, 96), Grows::Quadratic, attention_backward),
    work("train_bpe_encode_per_merges", (1000, 4000), Grows::Flat, train_bpe_encode),
    // Serving tokenizers. n = characters of the prompt (and merge rules for BPE); n = vocabulary size.
    work("apr_bpe_encode", (250, 1000), Grows::Linear, apr_bpe_encode),
    work("sentencepiece_encode", (75, 300), Grows::Linear, sentencepiece_encode),
    work("greedy_encode", (1000, 4000), Grows::Linear, greedy_encode),
    work("gguf_decode_per_vocab", (2000, 8000), Grows::Flat, gguf_decode_per_vocab),
    // Data and retrieval. n = rows, samples, chunks; n = k-mer length.
    work("drift_ks", (250, 1000), Grows::Linear, drift_ks),
    work("decontaminate", (15, 60), Grows::Linear, decontaminate),
    work("bm25_add", (600, 2400), Grows::Linear, bm25_add),
    work("bm25_search", (300, 1200), Grows::Linear, bm25_search),
    work("canonical_kmers_per_k", (7, 28), Grows::Flat, canonical_kmers_per_k),
    // Dense kernels. 64 rows against 71: the seven odd rows may cost 0.6 of the 64 full ones.
    work("gemm_odd_rows", (64, 71), Grows::AtMost(1.6), gemm_rows),
    // File reads. n = bytes of the tensors NOT asked for; then: read the corpus once, against extract it.
    reads("gguf_load_one_tensor", (1 << 20, 1 << 22), Grows::Flat, gguf_load_one_tensor),
    reads("pv_extract_corpus", (0, 1), Grows::AtMost(4.0), pv_extract_corpus),
];

/// Planted defects. The gate is only worth running if it refuses these.
#[rustfmt::skip]
const PLANTED: &[Case] = &[
    work("planted_quadratic", (100, 400), Grows::Linear, planted_quadratic),
    work("planted_linear_not_flat", (1000, 4000), Grows::Flat, planted_linear),
    reads("planted_reread", (1 << 18, 1 << 20), Grows::Flat, planted_reread),
];

// ---------------------------------------------------------------------------------------------------------
// The gate
// ---------------------------------------------------------------------------------------------------------

#[test]
#[ignore = "run by `make perf`: a count needs valgrind, and without it a busy machine can fail this"]
fn work_grows_no_faster_than_declared() {
    let filter = std::env::var("APR_PERF_CASE").unwrap_or_default();
    let cases: Vec<&Case> = CASES
        .iter()
        .filter(|c| c.name.contains(&filter))
        .chain(PLANTED)
        .collect();
    assert!(cases.len() > PLANTED.len(), "no case matches {filter:?}");
    let (cases, skipped): (Vec<&Case>, Vec<&Case>) = cases
        .into_iter()
        .partition(|c| c.meter == Meter::Work || cfg!(target_os = "linux"));
    let (counts, by) = measure(&cases);

    let mut table = format!("meter for work: {by}\n");
    for case in skipped {
        let _ = writeln!(
            table,
            "{:<28} NOT MEASURED: bytes read are counted on Linux only",
            case.name
        );
    }
    let _ = writeln!(
        table,
        "{:<28} {:>9} {:>9} {:>8} {:>8}",
        "case", "n", "large n", "grew", "limit"
    );
    let mut wrong = Vec::new();
    for (case, &(small, large)) in cases.iter().zip(&counts) {
        let grew = large / small;
        let limit = limit(case, by);
        let planted = PLANTED.iter().any(|p| p.name == case.name);
        let verdict = match (grew <= limit, planted) {
            (true, false) => "ok",
            (false, true) => "refused, as planted",
            (false, false) => "TOO FAST",
            (true, true) => "NOT REFUSED",
        };
        if (grew <= limit) == planted {
            wrong.push(case.name);
        }
        let _ = writeln!(
            table,
            "{:<28} {:>9} {:>9} {:>7.2}x {:>7.2}x  {verdict}",
            case.name, case.n.0, case.n.1, grew, limit
        );
    }
    println!("{table}");
    assert!(
        wrong.is_empty(),
        "cost grows faster than declared (or a planted defect was not refused): {wrong:?}\n{table}"
    );
}

/// The largest growth a case may show. An n^p cost gets n^(p + slack), which sits between n^p and n^(p+1):
/// room for log factors and lower-order terms, none for another factor of n.
fn limit(case: &Case, by: &str) -> f64 {
    let timed = case.meter == Meter::Work && by == TIME;
    let slack = if timed { 0.5 } else { 0.35 };
    let step = case.n.1 as f64 / case.n.0 as f64;
    match case.grows {
        Grows::Flat => step.powf(slack),
        Grows::Linear => step.powf(1.0 + slack),
        Grows::Quadratic => step.powf(2.0 + slack),
        Grows::AtMost(r) => r * if timed { 1.5 } else { 1.0 },
    }
}

const VALGRIND: &str = "instructions (valgrind)";
const TIME: &str = "best time of 7 (valgrind not found)";

/// The (small, large) cost of every case, in order, and which meter counted the work.
fn measure(cases: &[&Case]) -> (Vec<(f64, f64)>, &'static str) {
    let valgrind = std::env::var_os("APR_PERF_NO_VALGRIND").is_none()
        && Command::new("valgrind")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
    let mut work: HashMap<&str, (f64, f64)> = HashMap::new();
    if valgrind {
        let names: Vec<&str> = cases
            .iter()
            .filter(|c| c.meter == Meter::Work)
            .map(|c| c.name)
            .collect();
        work = count_instructions(&names);
    }
    let costs = cases
        .iter()
        .map(|case| match case.meter {
            Meter::BytesRead => (bytes_read(case, case.n.0), bytes_read(case, case.n.1)),
            Meter::Work if valgrind => work[case.name],
            Meter::Work => (best_time(case, case.n.0), best_time(case, case.n.1)),
        })
        .collect();
    (costs, if valgrind { VALGRIND } else { TIME })
}

// ---------------------------------------------------------------------------------------------------------
// The meters
// ---------------------------------------------------------------------------------------------------------

/// The markers. valgrind zeroes its counters on entry to the first and writes them out on entry to the
/// second. They must stay two real functions with bodies the compiler cannot merge.
#[inline(never)]
fn apr_perf_start() {
    black_box(1);
}

#[inline(never)]
fn apr_perf_stop() {
    black_box(2);
}

/// Run this binary again under valgrind, one process per core, and read back one count per measured call.
fn count_instructions<'a>(names: &[&'a str]) -> HashMap<&'a str, (f64, f64)> {
    let exe = std::env::current_exe().expect("own path");
    let processes = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4)
        .min(names.len());
    let shares: Vec<Vec<&str>> = (0..processes)
        .map(|p| names.iter().skip(p).step_by(processes).copied().collect())
        .collect();
    std::thread::scope(|scope| {
        let runs: Vec<_> = shares
            .iter()
            .map(|share| scope.spawn(|| (share.clone(), run_under_valgrind(&exe, share))))
            .collect();
        runs.into_iter()
            .flat_map(|run| {
                let (share, counts) = run.join().expect("valgrind run");
                share.into_iter().zip(counts).collect::<Vec<_>>()
            })
            .collect()
    })
}

fn run_under_valgrind(exe: &Path, names: &[&str]) -> Vec<(f64, f64)> {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    let run = Command::new("valgrind")
        .args([
            "--tool=callgrind",
            "--zero-before=*apr_perf_start*",
            "--dump-before=*apr_perf_stop*",
        ])
        .arg(format!("--callgrind-out-file={}", out.display()))
        .arg(exe)
        .args(["--ignored", "--exact", "measured_child", "--test-threads=1"])
        .env("APR_PERF_CHILD", names.join(","))
        // Idle workers spin, and valgrind counts that too.
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .expect("valgrind starts");
    assert!(
        run.status.success(),
        "the measured child failed for {names:?}:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let count = |i: usize| -> f64 {
        let dump = format!("{}.{i}", out.display());
        let text =
            std::fs::read_to_string(&dump).unwrap_or_else(|e| panic!("no count in {dump}: {e}"));
        let total = text
            .lines()
            .find_map(|l| l.strip_prefix("totals: "))
            .expect("a totals line");
        total.trim().parse().expect("a number")
    };
    (0..names.len())
        .map(|i| (count(2 * i + 1), count(2 * i + 2)))
        .collect()
}

/// Not a test of its own: the process `run_under_valgrind` starts.
#[test]
#[ignore = "started under valgrind by work_grows_no_faster_than_declared"]
fn measured_child() {
    let Ok(names) = std::env::var("APR_PERF_CHILD") else {
        return;
    };
    for name in names.split(',') {
        let case = CASES
            .iter()
            .chain(PLANTED)
            .find(|c| c.name == name)
            .expect("a known case");
        // Tables and thread pools built on the first call would make the small size look dear.
        (case.build)(case.n.0)();
        for n in [case.n.0, case.n.1] {
            let mut op = (case.build)(n);
            apr_perf_start();
            op();
            apr_perf_stop();
        }
    }
}

/// Seconds, best of 7: noise only ever adds time.
fn best_time(case: &Case, n: usize) -> f64 {
    let mut op = (case.build)(n);
    (0..7)
        .map(|_| {
            let start = Instant::now();
            op();
            start.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Bytes read by one run, plus 64 KiB so that "almost nothing" twice compares as equal.
fn bytes_read(case: &Case, n: usize) -> f64 {
    let mut op = (case.build)(n);
    let before = rchar();
    op();
    (rchar() - before) as f64 + 65536.0
}

/// All bytes this process has read. The gate asks for it on Linux only.
fn rchar() -> u64 {
    let io = std::fs::read_to_string("/proc/self/io").expect("/proc/self/io");
    let line = io
        .lines()
        .find_map(|l| l.strip_prefix("rchar: "))
        .expect("rchar");
    line.trim().parse().expect("a number")
}

/// `make perf-ab`: one line per work case, `name<TAB>seconds`, at the large size.
#[test]
#[ignore = "timing, run by scripts/perf_ab.sh"]
fn print_times() {
    let filter = std::env::var("APR_PERF_CASE").unwrap_or_default();
    for case in CASES
        .iter()
        .filter(|c| c.meter == Meter::Work && c.name.contains(&filter))
    {
        println!("perf-time\t{}\t{:.9}", case.name, best_time(case, case.n.1));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Inputs. Deterministic: the same n gives the same input.
// ---------------------------------------------------------------------------------------------------------

/// A small linear congruential generator, so that inputs need no dependency and no seed file.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n
    }

    fn unit(&mut self) -> f32 {
        self.below(1 << 20) as f32 / (1 << 20) as f32
    }

    fn word(&mut self, len: usize) -> String {
        (0..len)
            .map(|_| char::from(b'a' + self.below(26) as u8))
            .collect()
    }

    fn words(&mut self, count: usize) -> String {
        (0..count)
            .map(|_| self.word(5))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn points(n: usize, d: usize) -> aprender::primitives::Matrix<f32> {
    let mut rng = Lcg(7);
    let data = (0..n * d).map(|_| rng.unit()).collect();
    aprender::primitives::Matrix::from_vec(n, d, data).expect("shape")
}

fn pagerank_directed(n: usize) -> Op {
    use aprender::graph::{Graph, GraphCentrality};
    let mut rng = Lcg(1);
    let edges: Vec<_> = (0..5 * n).map(|i| (i % n, rng.below(n))).collect();
    let graph = Graph::from_edges(&edges, true);
    // A zero tolerance fixes the number of iterations.
    Box::new(move || {
        black_box(graph.pagerank(0.85, 5, 0.0).expect("ranks"));
    })
}

/// Separate cliques of six nodes: the number of passes does not depend on n.
fn louvain(n: usize) -> Op {
    let edges: Vec<_> = (0..n)
        .flat_map(|a| (a + 1..(a / 6 + 1) * 6).map(move |b| (a, b)))
        .filter(|&(_, b)| b < n)
        .collect();
    let graph = aprender::graph::Graph::from_edges(&edges, false);
    Box::new(move || {
        black_box(graph.louvain());
    })
}

fn agglomerative_single(n: usize) -> Op {
    use aprender::cluster::{AgglomerativeClustering, Linkage};
    use aprender::traits::UnsupervisedEstimator as _;
    let x = points(n, 2);
    Box::new(move || {
        AgglomerativeClustering::new(1, Linkage::Single)
            .fit(&x)
            .expect("fit");
    })
}

/// Every point is within eps of every other, so the pairs themselves are n^2.
fn dbscan_one_cluster(n: usize) -> Op {
    use aprender::traits::UnsupervisedEstimator as _;
    let x = points(n, 2);
    Box::new(move || {
        aprender::cluster::DBSCAN::new(10.0, 3)
            .fit(&x)
            .expect("fit");
    })
}

fn kmeans_init_per_k(k: usize) -> Op {
    use aprender::traits::UnsupervisedEstimator as _;
    let x = points(200, 4);
    Box::new(move || {
        let mut model = aprender::cluster::KMeans::new(k)
            .with_max_iter(1)
            .with_random_state(3);
        let _ = black_box(model.fit(&x));
    })
}

/// Three clusters in d dimensions. A layout that pays off for many clusters is a loss here, which the
/// growth does not show and `make perf-ab` does.
fn kmeans_few_clusters_per_d(d: usize) -> Op {
    use aprender::traits::UnsupervisedEstimator as _;
    let x = points(300, d);
    Box::new(move || {
        let mut model = aprender::cluster::KMeans::new(3)
            .with_max_iter(3)
            .with_random_state(3);
        model.fit(&x).expect("fit");
        black_box(model.predict(&x));
    })
}

/// n items that are all frequent alone and never together: n^2 / 2 candidate pairs, no triples. The number
/// of transactions is fixed, because every candidate is counted against all of them.
fn apriori_pairs(n: usize) -> Op {
    let transactions: Vec<Vec<usize>> = (0..48).map(|t| vec![t % n]).collect();
    Box::new(move || {
        let mut model = aprender::mining::Apriori::new().with_min_support(0.01);
        model.fit(&transactions);
        black_box(model.get_frequent_itemsets());
    })
}

fn attention_backward(seq: usize) -> Op {
    use entrenar::autograd::{attention_causal, backward};
    const D: usize = 4;
    let mut rng = Lcg(5);
    let mut tensor =
        || entrenar::Tensor::from_vec((0..seq * D).map(|_| rng.unit()).collect(), true);
    let (q, k, v) = (tensor(), tensor(), tensor());
    let mut out = attention_causal(&q, &k, &v, seq, D, seq, D);
    Box::new(move || backward(&mut out, None))
}

/// The text is fixed and n is the number of merge rules. Encoding must not walk them all.
fn train_bpe_encode(merges: usize) -> Op {
    use entrenar::tokenizer::{BPETokenizer, Tokenizer as _, TokenizerConfig};
    let dir = tempfile::tempdir().expect("tempdir");
    let mut vocab: Vec<String> = ["<unk>", "<s>", "</s>", "<pad>", "<mask>"]
        .map(String::from)
        .to_vec();
    vocab.extend((0..=255u8).map(|b| format!("{b:02x}")));
    // Pairs of bytes that an ASCII text does not hold: no rule applies, whatever their number.
    let pairs: Vec<_> = (0..merges)
        .map(|i| ((0x80 + i / 256) as u8, (i % 256) as u8))
        .collect();
    let mut rules = String::new();
    for (a, b) in pairs {
        let _ = writeln!(rules, "{a:02x} {b:02x}");
        vocab.push(format!("{a:02x}{b:02x}"));
    }
    let ids: HashMap<&str, usize> = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i))
        .collect();
    let (vocab_path, merges_path) = (dir.path().join("vocab.json"), dir.path().join("merges.txt"));
    std::fs::write(&vocab_path, serde_json::to_string(&ids).expect("json")).expect("write");
    std::fs::write(&merges_path, rules).expect("write");
    let path = |p: &Path| p.to_str().expect("utf-8").to_owned();
    let tokenizer = BPETokenizer::from_vocab_merges(
        &path(&vocab_path),
        &path(&merges_path),
        TokenizerConfig::bpe(),
    )
    .expect("tokenizer");
    let text = Lcg(2).words(8);
    // The first encode may build an index over the rules. Every later one is what a corpus pays for.
    tokenizer.encode(&text).expect("ids");
    Box::new(move || {
        black_box(tokenizer.encode(&text).expect("ids"));
    })
}

/// Prompt length and merge rules grow together: O(rules + text) is linear, O(rules x text) is not.
fn apr_bpe_encode(n: usize) -> Op {
    let mut rng = Lcg(4);
    let text = rng.word(n);
    let mut tokens: Vec<String> = (b'a'..=b'z').map(|b| char::from(b).to_string()).collect();
    let mut merge_rules = Vec::new();
    while merge_rules.len() < n {
        let (a, b) = (rng.word(1), rng.word(2));
        tokens.push(format!("{a}{b}"));
        merge_rules.push((a, b));
    }
    let tokenizer = realizar::apr::BpeTokenizer {
        token_to_id: tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect(),
        id_to_token: tokens,
        merge_rules,
        bos_id: None,
        eos_id: None,
        special_tokens: HashMap::new(),
    };
    Box::new(move || {
        black_box(tokenizer.encode(&text));
    })
}

fn sentencepiece_encode(n: usize) -> Op {
    let mut vocab = vec![("<unk>".to_string(), -10.0)];
    vocab.extend((b'a'..=b'z').map(|b| (char::from(b).to_string(), -5.0)));
    vocab.extend(["the", "ing", "tion", "ab", "abc"].map(|p| (p.to_string(), -3.0)));
    let tokenizer =
        realizar::tokenizer::SentencePieceTokenizer::new(vocab, "<unk>").expect("tokenizer");
    let text = Lcg(6).word(n);
    Box::new(move || {
        black_box(tokenizer.encode(&text));
    })
}

fn greedy_encode(n: usize) -> Op {
    let mut vocab = vec!["<unk>".to_string()];
    vocab.extend((b'a'..=b'z').map(|b| char::from(b).to_string()));
    let tokenizer =
        realizar::tokenizer::BPETokenizer::new(vocab, Vec::new(), "<unk>").expect("tokenizer");
    let text = Lcg(8).word(n);
    Box::new(move || {
        black_box(tokenizer.encode(&text));
    })
}

/// Four tokens decoded, whatever the vocabulary holds.
fn gguf_decode_per_vocab(vocab: usize) -> Op {
    use realizar::gguf::{GGUFHeader, GGUFModel, GGUFValue, GGUF_MAGIC};
    let tokens = (0..vocab)
        .map(|i| GGUFValue::String(format!("t{i}")))
        .collect();
    let metadata = HashMap::from([
        (
            "tokenizer.ggml.model".to_string(),
            GGUFValue::String("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            GGUFValue::Array(tokens),
        ),
    ]);
    let header = GGUFHeader {
        magic: GGUF_MAGIC,
        version: 3,
        tensor_count: 0,
        metadata_count: 2,
    };
    let model = GGUFModel {
        header,
        metadata,
        tensors: Vec::new(),
        tensor_data_start: 0,
    };
    Box::new(move || {
        black_box(model.decode(&[1, 5, 9, 11]));
    })
}

fn drift_ks(rows: usize) -> Op {
    use alimentar::{ArrowDataset, DriftDetector, DriftTest};
    let dir = tempfile::tempdir().expect("tempdir");
    let mut rng = Lcg(9);
    let mut dataset = |name: &str| {
        let mut csv = String::from("x\n");
        for _ in 0..rows {
            let _ = writeln!(csv, "{:.6}", rng.unit());
        }
        let path = dir.path().join(name);
        std::fs::write(&path, csv).expect("write");
        ArrowDataset::from_csv(&path).expect("dataset")
    };
    let (reference, current) = (dataset("a.csv"), dataset("b.csv"));
    let detector = DriftDetector::new(reference).with_tests(vec![DriftTest::KolmogorovSmirnov]);
    Box::new(move || {
        black_box(detector.detect(&current).expect("report"));
    })
}

/// n training samples against n references.
fn decontaminate(n: usize) -> Op {
    let mut rng = Lcg(10);
    let mut texts = || (0..n).map(|_| rng.words(12)).collect::<Vec<String>>();
    let (samples, references) = (texts(), texts());
    Box::new(move || {
        let samples: Vec<&str> = samples.iter().map(String::as_str).collect();
        let references: Vec<&str> = references.iter().map(String::as_str).collect();
        black_box(alimentar::quality::check_contamination(
            &samples,
            &references,
            10,
            0.5,
        ));
    })
}

/// Chunks of one common word and some rare ones.
fn chunks(n: usize, rare: usize) -> Vec<aprender_rag::Chunk> {
    let mut rng = Lcg(11);
    let document = aprender_rag::DocumentId::new();
    (0..n)
        .map(|_| aprender_rag::Chunk::new(document, format!("tensor {}", rng.words(rare)), 0, 30))
        .collect()
}

fn bm25_add(n: usize) -> Op {
    use aprender_rag::SparseIndex as _;
    // Short chunks: the cost of the text itself is linear and would hide any work per chunk added.
    let chunks = chunks(n, 1);
    Box::new(move || {
        let mut index = aprender_rag::BM25Index::new();
        for chunk in &chunks {
            index.add(chunk);
        }
        black_box(index.len());
    })
}

/// The query word is in every chunk, so all n are candidates.
fn bm25_search(n: usize) -> Op {
    use aprender_rag::SparseIndex as _;
    let mut index = aprender_rag::BM25Index::new();
    index.add_batch(&chunks(n, 4));
    Box::new(move || {
        assert_eq!(black_box(index.search("tensor", 10)).len(), 10);
    })
}

fn canonical_kmers_per_k(k: usize) -> Op {
    let mut rng = Lcg(12);
    let sequence: Vec<u8> = (0..2000).map(|_| b"ACGT"[rng.below(4)]).collect();
    Box::new(move || {
        black_box(aprender_bio::kmer::canonical_kmers(&sequence, k as u32).expect("k-mers"));
    })
}

/// An inner size of 300 is past the small-matrix paths, so this is the packed kernel.
fn gemm_rows(rows: usize) -> Op {
    let (cols, inner) = (64, 300);
    let mut rng = Lcg(13);
    let a: Vec<f32> = (0..rows * inner).map(|_| rng.unit()).collect();
    let b: Vec<f32> = (0..inner * cols).map(|_| rng.unit()).collect();
    let mut c = vec![0.0; rows * cols];
    Box::new(move || {
        trueno::blis::gemm_blis(rows, cols, inner, &a, &b, &mut c, None).expect("gemm");
        black_box(&c);
    })
}

/// One tensor of 64 floats next to n bytes of others.
fn gguf_load_one_tensor(others: usize) -> Op {
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
    let tensor = |name: &str, floats: usize| GgufTensor {
        name: name.to_string(),
        shape: vec![floats as u64],
        dtype: GgmlType::F32,
        data: vec![0; floats * 4],
    };
    let tensors = [tensor("wanted", 64), tensor("other", others / 4)];
    let metadata = [(
        "general.architecture".to_string(),
        GgufValue::String("llama".to_string()),
    )];
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.gguf");
    let mut file = std::fs::File::create(&path).expect("create");
    export_tensors_to_gguf(&mut file, &tensors, &metadata).expect("gguf");
    Box::new(move || {
        let _keep = &dir;
        let rosetta = aprender::format::rosetta::RosettaStone::new();
        let data = rosetta.load_tensor_f32(&path, "wanted").expect("tensor");
        assert_eq!(data.len(), 64);
    })
}

/// 0 = read every contract of a small corpus once; 1 = extract its graph, which needs each of them once.
fn pv_extract_corpus(extract: usize) -> Op {
    let dir = tempfile::tempdir().expect("tempdir");
    let corpus = dir.path().join("contracts");
    std::fs::create_dir_all(&corpus).expect("mkdir");
    let mut rng = Lcg(14);
    let paths: Vec<_> = (0..12)
        .map(|i| {
            let path = corpus.join(format!("demo-{i}-v1.yaml"));
            let text = format!(
                "metadata:\n  version: \"1.0.0\"\n  kind: schema\n  description: {}\n  references:\n    - \"x\"\n",
                rng.words(4000)
            );
            std::fs::write(&path, text).expect("write");
            path
        })
        .collect();
    Box::new(move || {
        let _keep = &dir;
        if extract == 0 {
            for path in &paths {
                black_box(std::fs::read(path).expect("read"));
            }
        } else {
            let extraction = provable_contracts::ontology::extract::all(&corpus);
            assert!(black_box(extraction).is_ok(), "the corpus is well formed");
        }
    })
}

fn planted_quadratic(n: usize) -> Op {
    let v: Vec<usize> = (0..n).collect();
    Box::new(move || {
        for x in &v {
            black_box(v.iter().filter(|y| *y == black_box(x)).count());
        }
    })
}

fn planted_linear(n: usize) -> Op {
    let v: Vec<usize> = (0..n).collect();
    Box::new(move || {
        black_box(v.iter().map(|x| black_box(*x)).sum::<usize>());
    })
}

fn planted_reread(n: usize) -> Op {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("file");
    std::fs::write(&path, vec![0u8; n]).expect("write");
    Box::new(move || {
        let _keep = &dir;
        black_box(std::fs::read(&path).expect("read"));
    })
}
