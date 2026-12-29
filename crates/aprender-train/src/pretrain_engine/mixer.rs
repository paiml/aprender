//! Deterministic multi-stage mixture sampler over `.aprtok` shards (`PV-PRETRAIN-001`).

use std::collections::BTreeMap;

use super::aprtok::AprtokShard;
use super::config::StageSpec;
use super::cursor::{PretrainCursor, ShardSpec, Xoshiro256PlusPlus};
pub use super::mixer_types::{can_attend, DataLoader, DomainShardSet, TokenBatch};
use super::{Blake3Digest, PretrainError, Result};

/// Deterministic multi-stage mixture loader over memory-mapped `.aprtok` shards.
#[derive(Debug)]
pub struct StageMixerLoader {
    domains: BTreeMap<String, Vec<AprtokShard>>,
    stages: Vec<StageSpec>,
    stage_ends: Vec<u64>,
    vocab_hash: Blake3Digest,
    seq_len: usize,
    global_batch_tokens: usize,
    cursor_spec: ShardSpec,
    cursor: PretrainCursor,
}

impl StageMixerLoader {
    /// Constructs a validated multi-stage loader.
    pub fn new(
        domain_sets: Vec<DomainShardSet>,
        stages: Vec<StageSpec>,
        seq_len: usize,
        global_batch_tokens: usize,
        seed: u64,
    ) -> Result<Self> {
        let ok = seq_len > 0
            && global_batch_tokens >= seq_len
            && global_batch_tokens % seq_len == 0
            && !stages.is_empty();
        if !ok {
            return Err(PretrainError::InvalidConfig("invalid batch geometry or stages".into()));
        }
        let (domains, vocab_hash, max_shards, max_toks) = collect_domains(domain_sets, seq_len)?;
        let stage_ends = validate_stages(&stages, &domains)?;
        Ok(Self {
            domains,
            stages,
            stage_ends,
            vocab_hash,
            seq_len,
            global_batch_tokens,
            cursor_spec: ShardSpec::new(max_shards, max_toks)?,
            cursor: PretrainCursor::initial(seed),
        })
    }

    fn sample_domain<'a>(&self, stage: &'a StageSpec, rng: &mut Xoshiro256PlusPlus) -> &'a str {
        let (u, mut acc) = (rng.next_f64(), 0.0_f64);
        let picked = stage.mixture.iter().find_map(|(d, &w)| {
            acc += w;
            (u < acc).then_some(d.as_str())
        });
        picked.or_else(|| stage.mixture.keys().next_back().map(String::as_str)).unwrap_or("")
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
        let mut rng = Xoshiro256PlusPlus::try_from_state(self.cursor.rng_state)?;
        let mut linear = self.cursor_spec.to_linear(&self.cursor)?;
        let cap = batch_size * self.seq_len;
        let mut b = TokenBatch {
            input_ids: Vec::with_capacity(cap),
            target_ids: Vec::with_capacity(cap),
            doc_ids: Vec::with_capacity(cap),
            target_valid: Vec::with_capacity(cap),
            batch_size,
            seq_len: self.seq_len,
            cursor_after: self.cursor.clone(),
        };
        for _ in 0..batch_size {
            let shards = &self.domains[self.sample_domain(stage, &mut rng)];
            let shard_idx = ((linear / self.seq_len as u64) % shards.len() as u64) as usize;
            push_sequence(&shards[shard_idx], linear, self.seq_len, &mut b)?;
            linear = linear
                .checked_add(self.seq_len as u64)
                .ok_or_else(|| PretrainError::CursorOutOfBounds("linear batch overflow".into()))?;
        }
        let mut next = self.cursor_spec.of_linear(linear, self.cursor.stage_idx, rng.state());
        while next.stage_idx + 1 < self.stage_ends.len()
            && linear >= self.stage_ends[next.stage_idx]
        {
            next.stage_idx += 1;
        }
        b.cursor_after = next.clone();
        self.cursor = next;
        Ok(b)
    }
}

fn push_sequence(
    shard: &AprtokShard,
    linear: u64,
    seq_len: usize,
    b: &mut TokenBatch,
) -> Result<()> {
    let usable = shard.token_count() - 1;
    let start = (linear % usable as u64) as usize;
    let (mut prev_raw, mut seq_doc) = (shard.doc_id_at(start), 0u32);
    for offset in 0..seq_len {
        let idx = (start + offset) % usable;
        let cur_raw = shard.doc_id_at(idx);
        if (offset > 0 && idx == 0) || cur_raw != prev_raw {
            seq_doc += 1;
            prev_raw = cur_raw;
        }
        b.input_ids.push(shard.token_at(idx)?);
        b.target_ids.push(shard.token_at(idx + 1)?);
        b.doc_ids.push(seq_doc);
        b.target_valid.push(shard.doc_id_at(idx + 1) == cur_raw);
    }
    Ok(())
}

fn validate_stages(
    stages: &[StageSpec],
    domains: &BTreeMap<String, Vec<AprtokShard>>,
) -> Result<Vec<u64>> {
    let mut ends = Vec::with_capacity(stages.len());
    let mut acc = 0u64;
    for st in stages {
        validate_one_stage(st, domains)?;
        acc = acc.checked_add(st.tokens).ok_or_else(|| {
            PretrainError::InvalidConfig("cumulative stage tokens overflow".into())
        })?;
        ends.push(acc);
    }
    Ok(ends)
}

fn validate_one_stage(st: &StageSpec, domains: &BTreeMap<String, Vec<AprtokShard>>) -> Result<()> {
    if st.tokens == 0 || st.mixture.is_empty() {
        return Err(PretrainError::InvalidConfig("stage tokens/mixture invalid".into()));
    }
    let bad =
        st.mixture.iter().any(|(d, &w)| !domains.contains_key(d) || !w.is_finite() || w < 0.0);
    if bad {
        return Err(PretrainError::InvalidConfig("unknown domain or invalid weight".into()));
    }
    if st.mixture.values().sum::<f64>() <= 0.0 {
        return Err(PretrainError::InvalidConfig("stage mixture sum must be > 0".into()));
    }
    Ok(())
}

type DomainTable = (BTreeMap<String, Vec<AprtokShard>>, Blake3Digest, u64, u64);

fn collect_domains(domain_sets: Vec<DomainShardSet>, seq_len: usize) -> Result<DomainTable> {
    let mut domains = BTreeMap::new();
    let (mut vh, mut max_toks, mut max_shards) = (None, 0u64, 1u64);
    for set in domain_sets {
        if set.shards.is_empty() || domains.contains_key(&set.domain) {
            return Err(PretrainError::InvalidConfig(format!("domain '{}' invalid", set.domain)));
        }
        max_shards = max_shards.max(set.shards.len() as u64);
        for s in &set.shards {
            if s.token_count() <= seq_len {
                return Err(PretrainError::InvalidConfig("shard shorter than seq_len + 1".into()));
            }
            max_toks = max_toks.max(s.token_count() as u64);
            if *vh.get_or_insert(s.vocab_hash()) != s.vocab_hash() {
                return Err(PretrainError::InvalidConfig("vocab_hash mismatch".into()));
            }
        }
        domains.insert(set.domain, set.shards);
    }
    Ok((domains, vh.unwrap_or([0; 32]), max_shards, max_toks))
}

#[cfg(test)]
#[path = "mixer_tests.rs"]
mod tests;
