//! Deterministic multi-stage mixture sampler over `.aprtok` shards (`PV-PRETRAIN-001`).

use std::collections::BTreeMap;

use super::aprtok::AprtokShard;
use super::config::StageSpec;
use super::cursor::{PretrainCursor, ShardSpec, Xoshiro256PlusPlus};
use super::{Blake3Digest, PretrainError, Result, TokenId};

/// Packed batch with explicit document IDs to prevent cross-document attention leakage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBatch {
    pub input_ids: Vec<TokenId>,
    pub target_ids: Vec<TokenId>,
    pub doc_ids: Vec<u32>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub cursor_after: PretrainCursor,
}

/// Deterministic data loader contract (`PV-PRETRAIN-001`).
pub trait DataLoader: Send {
    fn verify_shards(&self) -> Result<()>;
    fn vocab_hash(&self) -> Blake3Digest;
    fn seq_len(&self) -> usize;
    fn global_batch_tokens(&self) -> usize;
    fn cursor(&self) -> PretrainCursor;
    fn seek_cursor(&mut self, cursor: PretrainCursor) -> Result<()>;
    fn next_batch(&mut self) -> Result<TokenBatch>;
}

/// All `.aprtok` shards belonging to a single curriculum domain.
#[derive(Debug)]
pub struct DomainShardSet {
    pub domain: String,
    pub shards: Vec<AprtokShard>,
}

/// Deterministic multi-stage mixture data loader backed by `.aprtok` shards.
#[derive(Debug)]
pub struct StageMixerLoader {
    domains: BTreeMap<String, Vec<AprtokShard>>,
    stages: Vec<StageSpec>,
    vocab_hash: Blake3Digest,
    seq_len: usize,
    global_batch_tokens: usize,
    cursor_spec: ShardSpec,
    cursor: PretrainCursor,
}

impl StageMixerLoader {
    /// Constructs a validated multi-stage loader over memory-mapped `.aprtok` shards.
    pub fn new(
        domain_sets: Vec<DomainShardSet>,
        stages: Vec<StageSpec>,
        seq_len: usize,
        global_batch_tokens: usize,
        seed: u64,
    ) -> Result<Self> {
        if seq_len == 0 || global_batch_tokens == 0 || global_batch_tokens % seq_len != 0 {
            return Err(PretrainError::InvalidConfig("invalid batch/seq_len".into()));
        }
        if stages.is_empty() || domain_sets.is_empty() {
            return Err(PretrainError::InvalidConfig("empty stages or domains".into()));
        }
        let (domains, vocab_hash, max_shards, min_toks) = collect_domains(domain_sets, seq_len)?;
        if stages.iter().any(|s| s.mixture.keys().any(|d| !domains.contains_key(d))) {
            return Err(PretrainError::InvalidConfig("unknown stage domain".into()));
        }
        let cursor_spec = ShardSpec::new(max_shards, min_toks)?;
        Ok(Self {
            domains,
            stages,
            vocab_hash,
            seq_len,
            global_batch_tokens,
            cursor_spec,
            cursor: PretrainCursor::initial(seed),
        })
    }

    fn sample_domain<'a>(&self, stage: &'a StageSpec, rng: &mut Xoshiro256PlusPlus) -> &'a str {
        let (u, mut acc) = (rng.next_f64(), 0.0_f64);
        stage
            .mixture
            .iter()
            .find_map(|(d, &w)| {
                acc += w;
                (u < acc).then_some(d.as_str())
            })
            .or_else(|| stage.mixture.keys().next_back().map(String::as_str))
            .unwrap_or("")
    }
}

impl DataLoader for StageMixerLoader {
    fn verify_shards(&self) -> Result<()> {
        self.domains.values().flatten().try_for_each(AprtokShard::verify_digest)
    }

    fn vocab_hash(&self) -> Blake3Digest {
        self.vocab_hash
    }
    fn seq_len(&self) -> usize {
        self.seq_len
    }
    fn global_batch_tokens(&self) -> usize {
        self.global_batch_tokens
    }
    fn cursor(&self) -> PretrainCursor {
        self.cursor.clone()
    }

    fn seek_cursor(&mut self, cursor: PretrainCursor) -> Result<()> {
        if cursor.stage_idx >= self.stages.len() {
            return Err(PretrainError::CursorOutOfBounds(format!("stage {}", cursor.stage_idx)));
        }
        let _ = self.cursor_spec.to_linear(&cursor)?;
        self.cursor = cursor;
        Ok(())
    }

    fn next_batch(&mut self) -> Result<TokenBatch> {
        let batch_size = self.global_batch_tokens / self.seq_len;
        let stage = &self.stages[self.cursor.stage_idx];
        let mut rng = Xoshiro256PlusPlus::from_state(self.cursor.rng_state);
        let mut linear = self.cursor_spec.to_linear(&self.cursor)?;
        let cap = batch_size * self.seq_len;
        let (mut input_ids, mut target_ids, mut doc_ids) =
            (Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap));
        for _ in 0..batch_size {
            let shards = &self.domains[self.sample_domain(stage, &mut rng)];
            let shard = &shards[(linear as usize / self.seq_len) % shards.len()];
            let usable = shard.token_count() - 1;
            let start = (linear as usize) % usable;
            let (mut prev_raw, mut seq_doc) = (shard.doc_id_at(start), 0u32);
            for offset in 0..self.seq_len {
                let idx = (start + offset) % usable;
                let cur_raw = shard.doc_id_at(idx);
                if cur_raw != prev_raw {
                    seq_doc += 1;
                    prev_raw = cur_raw;
                }
                input_ids.push(shard.token_at(idx)?);
                target_ids.push(shard.token_at(idx + 1)?);
                doc_ids.push(seq_doc);
            }
            linear = linear.wrapping_add(self.seq_len as u64);
        }
        let mut next = self.cursor_spec.of_linear(linear, self.cursor.stage_idx, rng.state());
        if linear >= stage.tokens && next.stage_idx + 1 < self.stages.len() {
            next.stage_idx += 1;
        }
        self.cursor = next.clone();
        Ok(TokenBatch {
            input_ids,
            target_ids,
            doc_ids,
            batch_size,
            seq_len: self.seq_len,
            cursor_after: next,
        })
    }
}

type DomainTable = (BTreeMap<String, Vec<AprtokShard>>, Blake3Digest, u64, u64);

fn collect_domains(domain_sets: Vec<DomainShardSet>, seq_len: usize) -> Result<DomainTable> {
    let mut domains = BTreeMap::new();
    let (mut vocab_hash, mut min_toks, mut max_shards) = (None, u64::MAX, 1u64);
    for set in domain_sets {
        if set.shards.is_empty() {
            return Err(PretrainError::InvalidConfig(format!("domain '{}' empty", set.domain)));
        }
        max_shards = max_shards.max(set.shards.len() as u64);
        validate_domain_shards(&set.shards, seq_len, &mut vocab_hash, &mut min_toks)?;
        domains.insert(set.domain, set.shards);
    }
    Ok((domains, vocab_hash.unwrap_or([0; 32]), max_shards, min_toks))
}

fn validate_domain_shards(
    shards: &[AprtokShard],
    seq_len: usize,
    vh: &mut Option<Blake3Digest>,
    min_toks: &mut u64,
) -> Result<()> {
    for shard in shards {
        if shard.token_count() <= seq_len {
            return Err(PretrainError::InvalidConfig("shard shorter than seq_len + 1".into()));
        }
        *min_toks = (*min_toks).min(shard.token_count() as u64);
        if *vh.get_or_insert(shard.vocab_hash()) != shard.vocab_hash() {
            return Err(PretrainError::InvalidConfig("vocab_hash mismatch across shards".into()));
        }
    }
    Ok(())
}
