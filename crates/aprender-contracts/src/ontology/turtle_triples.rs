//! aprender#8039 — the Turtle parser's statements: directives, triples, `[ … ]` and `( … )`.

use crate::ontology::rdf::{Term, RDF_TYPE, XSD_BOOLEAN, XSD_DOUBLE, XSD_INTEGER};
use crate::ontology::turtle::{Punct, TokenKind};
use crate::ontology::turtle_cursor::{literal, Fail, Parser};

const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";
const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

impl<'t> Parser<'t, '_> {
    pub(super) fn document(&mut self) -> Result<(), Fail> {
        while let Some(kind) = self.peek() {
            match kind {
                TokenKind::AtPrefix | TokenKind::Prefix => {
                    self.next += 1;
                    self.prefix()?;
                    if *kind == TokenKind::AtPrefix {
                        self.dot()?;
                    }
                }
                TokenKind::AtBase | TokenKind::Base => {
                    self.next += 1;
                    self.base = Some(self.iri_ref("the base `<IRI>`")?);
                    if *kind == TokenKind::AtBase {
                        self.dot()?;
                    }
                }
                _ => {
                    self.triples()?;
                    self.dot()?;
                }
            }
        }
        Ok(())
    }

    fn prefix(&mut self) -> Result<(), Fail> {
        let Some(TokenKind::PrefixedName(prefix, local)) = self.peek() else {
            return self.expected("a prefix name ending in `:`");
        };
        if !local.is_empty() {
            return self.expected("a prefix name ending in `:`");
        }
        self.next += 1;
        let namespace = self.iri_ref("the namespace `<IRI>`")?;
        self.prefixes.insert(prefix.clone(), namespace);
        Ok(())
    }

    fn triples(&mut self) -> Result<(), Fail> {
        let (subject, may_stand_alone) = match self.peek() {
            Some(TokenKind::BlankNode(label)) => {
                self.next += 1;
                (self.blanks.label(label), false)
            }
            Some(TokenKind::Punct(Punct::LBracket)) => self.bracket()?,
            Some(TokenKind::Punct(Punct::LParen)) => (self.collection()?, false),
            _ => (Term::Iri(self.iri("a subject")?), false),
        };
        if may_stand_alone && self.peek() == Some(&TokenKind::Punct(Punct::Dot)) {
            return Ok(());
        }
        self.predicate_objects(&subject)
    }

    fn predicate_objects(&mut self, subject: &Term) -> Result<(), Fail> {
        loop {
            let predicate = if self.peek() == Some(&TokenKind::RdfType) {
                self.next += 1;
                RDF_TYPE.to_string()
            } else {
                self.iri("a predicate")?
            };
            loop {
                let object = self.object()?;
                self.graph
                    .insert_term(subject.clone(), predicate.clone(), object);
                if !self.eat(Punct::Comma) {
                    break;
                }
            }
            if !self.eat(Punct::Semi) {
                return Ok(());
            }
            while self.eat(Punct::Semi) {}
            if !matches!(
                self.peek(),
                Some(TokenKind::Iri(_) | TokenKind::PrefixedName(..) | TokenKind::RdfType)
            ) {
                return Ok(());
            }
        }
    }

    fn object(&mut self) -> Result<Term, Fail> {
        let (value, datatype) = match self.peek() {
            Some(TokenKind::Integer(v)) => (v.as_str(), XSD_INTEGER),
            Some(TokenKind::Decimal(v)) => (v.as_str(), XSD_DECIMAL),
            Some(TokenKind::Double(v)) => (v.as_str(), XSD_DOUBLE),
            Some(TokenKind::Bool(true)) => ("true", XSD_BOOLEAN),
            Some(TokenKind::Bool(false)) => ("false", XSD_BOOLEAN),
            Some(TokenKind::StringLit(v)) => return self.string(v),
            Some(TokenKind::BlankNode(label)) => {
                self.next += 1;
                return Ok(self.blanks.label(label));
            }
            Some(TokenKind::Punct(Punct::LBracket)) => return Ok(self.bracket()?.0),
            Some(TokenKind::Punct(Punct::LParen)) => return self.collection(),
            _ => return Ok(Term::Iri(self.iri("an object")?)),
        };
        self.next += 1;
        Ok(literal(value, datatype))
    }

    /// `[]` or `[ predicates ]`; the flag says it had predicates, so it may be a whole statement.
    fn bracket(&mut self) -> Result<(Term, bool), Fail> {
        self.enter()?;
        let node = self.blanks.fresh();
        let filled = !self.eat(Punct::RBracket);
        if filled {
            self.predicate_objects(&node)?;
            if !self.eat(Punct::RBracket) {
                return self.expected("`]`");
            }
        }
        self.depth -= 1;
        Ok((node, filled))
    }

    /// `( … )` as the `rdf:first` / `rdf:rest` chain; its head, or `rdf:nil` when empty.
    fn collection(&mut self) -> Result<Term, Fail> {
        self.enter()?;
        let nil = Term::Iri(format!("{RDF_NS}nil"));
        let mut head = None;
        let mut tail: Option<Term> = None;
        while !self.eat(Punct::RParen) {
            if self.peek().is_none() {
                return self.expected("`)`");
            }
            let item = self.object()?;
            let cell = self.blanks.fresh();
            if let Some(previous) = tail.replace(cell.clone()) {
                self.graph
                    .insert_term(previous, format!("{RDF_NS}rest"), cell.clone());
            }
            head.get_or_insert_with(|| cell.clone());
            self.graph.insert_term(cell, format!("{RDF_NS}first"), item);
        }
        if let Some(last) = tail {
            self.graph
                .insert_term(last, format!("{RDF_NS}rest"), nil.clone());
        }
        self.depth -= 1;
        Ok(head.unwrap_or(nil))
    }
}
