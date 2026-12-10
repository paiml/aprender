#![forbid(unsafe_code)]
//! aprender-bio: first-party bioinformatics formats and sequence kernels.

pub mod bai;
pub mod bai_build;
pub mod bam;
pub mod bcf;
pub mod bed;
pub mod bed12;
pub mod bgzf;
pub mod cli_ops;
pub mod csi;
pub mod csi_build;
pub mod deflate_encode;
pub mod fasta;
pub mod fasta_index;
pub mod fastq;
pub mod featurizer;
pub mod gff;
pub mod gzi;
pub mod interval_overlap;
pub mod kmer;
pub mod minimizer;
pub mod pileup;
pub mod region;
pub mod sam;
pub mod seq;
pub mod sequence_distance;
pub mod simulate_reads;
pub mod tbi;
pub mod tbi_build;
pub mod variant_dosage;
pub mod vcf;
pub mod zlib;

#[cfg(test)]
mod abnf_grammar_tests;
#[cfg(test)]
mod golden_manifest_tests;
#[cfg(test)]
mod layout_table_tests;

#[cfg(test)]
mod refusal_registry_tests;
#[cfg(test)]
mod refusal_source_tests;
#[cfg(test)]
mod rust_literal_scan_tests;
