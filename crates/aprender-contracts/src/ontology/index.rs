//! PVSHACL-001 B1c — immutable, deterministic SPO/POS/OSP triple index over [`Graph`].

use crate::ontology::rdf::{Graph, Term, Triple};
pub use crate::ontology::shapes::{RDFS_SUBCLASS_OF, RDF_NS};
use std::cmp::Ordering;
use std::collections::{BTreeSet, VecDeque};
use std::fmt;

pub const RDFS_NS: &str = "http://www.w3.org/2000/01/rdf-schema#";
pub const RDF_FIRST: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#first";
pub const RDF_REST: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#rest";
pub const RDF_NIL: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#nil";

/// Error returned by [`TripleIndex::rdf_list`] when a list is cyclic or malformed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RdfListError {
    Cycle,
    MissingFirst,
    MultipleFirst,
    MissingRest,
    MultipleRest,
}
impl fmt::Display for RdfListError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cycle => "RDF list contains a cycle",
            Self::MissingFirst => "RDF list cell is missing rdf:first",
            Self::MultipleFirst => "RDF list cell has multiple rdf:first values",
            Self::MissingRest => "RDF list cell is missing rdf:rest",
            Self::MultipleRest => "RDF list cell has multiple rdf:rest values",
        })
    }
}
impl std::error::Error for RdfListError {}

/// Immutable, deterministic SPO / POS / OSP triple index over an RDF [`Graph`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TripleIndex {
    spo: Vec<Triple>,
    pos: Vec<usize>,
    osp: Vec<usize>,
    max_blank_id: Option<u32>,
}
fn range_of<T>(slice: &[T], mut cmp: impl FnMut(&T) -> Ordering) -> &[T] {
    let lo = slice.partition_point(|x| cmp(x) == Ordering::Less);
    let len = slice[lo..].partition_point(|x| cmp(x) == Ordering::Equal);
    &slice[lo..lo + len]
}
fn sp_key(t: &Triple) -> (&Term, &str) {
    (&t.subject, t.predicate.as_str())
}
fn po_key(t: &Triple) -> (&str, &Term) {
    (t.predicate.as_str(), &t.object)
}
fn pos_key(t: &Triple) -> (&str, &Term, &Term) {
    (t.predicate.as_str(), &t.object, &t.subject)
}
fn osp_key(t: &Triple) -> (&Term, &Term, &str) {
    (&t.object, &t.subject, t.predicate.as_str())
}
fn only_one(objs: &[&Term], miss: RdfListError, multi: RdfListError) -> Result<Term, RdfListError> {
    match objs {
        [] => Err(miss),
        [only] => Ok((*only).clone()),
        _ => Err(multi),
    }
}
impl TripleIndex {
    /// Build a deduplicated, canonically ordered index from `graph`.
    #[must_use]
    pub fn from_graph(graph: &Graph) -> Self {
        let mut spo: Vec<Triple> = graph.iter().cloned().collect();
        spo.sort();
        spo.dedup();
        let mut max_blank_id: Option<u32> = None;
        for t in &spo {
            for term in [&t.subject, &t.object] {
                if let Some(id) = term.as_blank() {
                    max_blank_id = Some(max_blank_id.map_or(id, |cur| cur.max(id)));
                }
            }
        }
        let mut pos: Vec<usize> = (0..spo.len()).collect();
        let mut osp = pos.clone();
        pos.sort_unstable_by(|&a, &b| pos_key(&spo[a]).cmp(&pos_key(&spo[b])));
        osp.sort_unstable_by(|&a, &b| osp_key(&spo[a]).cmp(&osp_key(&spo[b])));
        Self {
            spo,
            pos,
            osp,
            max_blank_id,
        }
    }
    /// Maximum blank-node ID appearing in any subject or object of this index (`O(1)`).
    #[must_use]
    pub const fn max_blank_id(&self) -> Option<u32> {
        self.max_blank_id
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.spo.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spo.is_empty()
    }
    #[must_use]
    pub fn triples(&self) -> &[Triple] {
        &self.spo
    }
    fn gather(&self, idxs: &[usize]) -> Vec<&Triple> {
        idxs.iter().map(|&i| &self.spo[i]).collect()
    }
    /// Match triples against `(s, p, o)` in deterministic canonical SPO order.
    #[must_use]
    pub fn match_pattern(
        &self,
        s: Option<&Term>,
        p: Option<&Term>,
        o: Option<&Term>,
    ) -> Vec<&Triple> {
        let p_iri = match p.map(Term::as_iri) {
            Some(None) => return Vec::new(),
            Some(Some(iri)) => Some(iri),
            None => None,
        };
        let (spo, pos, osp) = (&self.spo[..], &self.pos[..], &self.osp[..]);
        match (s, p_iri, o) {
            (None, None, None) => spo.iter().collect(),
            (Some(s), Some(p), Some(o)) => {
                range_of(spo, |t| (sp_key(t), &t.object).cmp(&((s, p), o)))
                    .iter()
                    .collect()
            }
            (Some(s), Some(p), None) => range_of(spo, |t| sp_key(t).cmp(&(s, p))).iter().collect(),
            (Some(s), None, o) => range_of(spo, |t| t.subject.cmp(s))
                .iter()
                .filter(|t| o.is_none_or(|obj| &t.object == obj))
                .collect(),
            (None, Some(p), Some(o)) => {
                self.gather(range_of(pos, |&i| po_key(&spo[i]).cmp(&(p, o))))
            }
            (None, Some(p), None) => {
                let mut r = range_of(pos, |&i| spo[i].predicate.as_str().cmp(p)).to_vec();
                r.sort_unstable();
                self.gather(&r)
            }
            (None, None, Some(o)) => self.gather(range_of(osp, |&i| spo[i].object.cmp(o))),
        }
    }

    /// Objects of `s p ?o` in canonical term order.
    #[must_use]
    pub fn objects_of(&self, s: &Term, p: &Term) -> Vec<&Term> {
        let ms = self.match_pattern(Some(s), Some(p), None);
        ms.into_iter().map(|t| &t.object).collect()
    }
    /// Subjects of `?s p o` in canonical term order.
    #[must_use]
    pub fn subjects_of(&self, p: &Term, o: &Term) -> Vec<&Term> {
        let ms = self.match_pattern(None, Some(p), Some(o));
        ms.into_iter().map(|t| &t.subject).collect()
    }
    /// Reflexive-transitive closure of `class rdfs:subClassOf* ?sup` (cycle-safe).
    #[must_use]
    pub fn superclasses_of(&self, class: &Term) -> BTreeSet<Term> {
        self.subclass_closure(class, true)
    }
    /// Reflexive-transitive closure of `?sub rdfs:subClassOf* class` (cycle-safe).
    #[must_use]
    pub fn subclasses_of(&self, class: &Term) -> BTreeSet<Term> {
        self.subclass_closure(class, false)
    }

    fn subclass_closure(&self, class: &Term, upward: bool) -> BTreeSet<Term> {
        let p = Term::iri(RDFS_SUBCLASS_OF);
        let mut seen = BTreeSet::from([class.clone()]);
        let mut q = VecDeque::from([class.clone()]);
        while let Some(c) = q.pop_front() {
            let ns = if upward {
                self.objects_of(&c, &p)
            } else {
                self.subjects_of(&p, &c)
            };
            q.extend(
                ns.into_iter()
                    .filter(|n| seen.insert((*n).clone()))
                    .cloned(),
            );
        }
        seen
    }
    /// Extract an RDF `rdf:first`/`rdf:rest` list terminated by `rdf:nil`.
    ///
    /// # Errors
    /// Returns [`RdfListError`] on cycles or missing/duplicate `rdf:first` or `rdf:rest`.
    pub fn rdf_list(&self, head: &Term) -> Result<Vec<Term>, RdfListError> {
        use RdfListError as E;
        let (fp, rp) = (Term::iri(RDF_FIRST), Term::iri(RDF_REST));
        let (mut cur, mut seen, mut out) = (head.clone(), BTreeSet::new(), Vec::new());
        while cur.as_iri() != Some(RDF_NIL) {
            if !seen.insert(cur.clone()) {
                return Err(E::Cycle);
            }
            let f = self.objects_of(&cur, &fp);
            out.push(only_one(&f, E::MissingFirst, E::MultipleFirst)?);
            cur = only_one(&self.objects_of(&cur, &rp), E::MissingRest, E::MultipleRest)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "index_tests.rs"]
mod tests;
