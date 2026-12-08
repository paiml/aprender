//! Bounded pure-math & boolean expression AST with pure-Rust `libm` evaluation.
//!
//! Guarantees:
//! - Maximum AST depth: `16`
//! - Maximum AST nodes: `64`
//! - Zero loops, zero recursion in expressions, zero heap allocation on `eval`
//! - `-0.0` canonicalized to `+0.0`; `NaN`/`±Inf` rejected immediately
//! - All transcendental/sqrt builtins delegate to pure-Rust `libm`

use crate::error::SimYamlError;
use std::collections::BTreeSet;

/// Maximum allowed AST nesting depth.
pub const MAX_EXPR_DEPTH: usize = 16;

/// Maximum allowed AST node count.
pub const MAX_EXPR_NODES: usize = 64;

/// Canonicalize `-0.0` to `+0.0` and reject `NaN`/`±Inf`.
#[inline]
pub fn canonicalize_f64(value: f64, context: &str) -> Result<f64, SimYamlError> {
    if !value.is_finite() {
        return Err(SimYamlError::NonFinite {
            context: context.to_string(),
        });
    }
    if value == 0.0 {
        Ok(0.0)
    } else {
        Ok(value)
    }
}

/// Runtime value produced by an expression node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    /// Finite IEEE-754 f64 with `-0.0` canonicalized to `+0.0`.
    Num(f64),
    /// Boolean value.
    Bool(bool),
}

impl Value {
    /// Extract a finite `f64` or return a type mismatch error.
    pub fn as_num(self, expr: &str) -> Result<f64, SimYamlError> {
        match self {
            Self::Num(v) => Ok(v),
            Self::Bool(_) => Err(SimYamlError::ExprTypeMismatch {
                expr: expr.to_string(),
                reason: "expected numeric value, got boolean".to_string(),
            }),
        }
    }

    /// Extract a `bool` or return a type mismatch error.
    pub fn as_bool(self, expr: &str) -> Result<bool, SimYamlError> {
        match self {
            Self::Bool(b) => Ok(b),
            Self::Num(_) => Err(SimYamlError::ExprTypeMismatch {
                expr: expr.to_string(),
                reason: "expected boolean value, got number".to_string(),
            }),
        }
    }
}

/// Unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Numeric negation (`-x`).
    Neg,
    /// Logical negation (`!b`).
    Not,
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `&&`
    And,
    /// `||`
    Or,
}

/// Built-in pure math/conditional function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    /// `abs(x)`
    Abs,
    /// `min(a, b)`
    Min,
    /// `max(a, b)`
    Max,
    /// `clamp(x, lo, hi)`
    Clamp,
    /// `sqrt(x)`
    Sqrt,
    /// `sin(x)`
    Sin,
    /// `cos(x)`
    Cos,
    /// `ln(x)`
    Ln,
    /// `exp(x)`
    Exp,
    /// `hypot(a, b)`
    Hypot,
    /// `if(cond, then_val, else_val)`
    If,
}

impl Builtin {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "abs" => Some(Self::Abs),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "clamp" => Some(Self::Clamp),
            "sqrt" => Some(Self::Sqrt),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "ln" => Some(Self::Ln),
            "exp" => Some(Self::Exp),
            "hypot" => Some(Self::Hypot),
            "if" => Some(Self::If),
            _ => None,
        }
    }

    fn arity(self) -> usize {
        match self {
            Self::Abs | Self::Sqrt | Self::Sin | Self::Cos | Self::Ln | Self::Exp => 1,
            Self::Min | Self::Max | Self::Hypot => 2,
            Self::Clamp | Self::If => 3,
        }
    }
}

/// Flat AST node stored in `CompiledExpr`.
#[derive(Debug, Clone)]
enum Node {
    Num(f64),
    Bool(bool),
    Sym(usize),
    Unary {
        op: UnaryOp,
        arg: usize,
    },
    Binary {
        op: BinaryOp,
        lhs: usize,
        rhs: usize,
    },
    Call1 {
        func: Builtin,
        a: usize,
    },
    Call2 {
        func: Builtin,
        a: usize,
        b: usize,
    },
    Call3 {
        func: Builtin,
        a: usize,
        b: usize,
        c: usize,
    },
}

/// Compiled bounded expression ready for zero-allocation evaluation.
#[derive(Debug, Clone)]
pub struct CompiledExpr {
    source: String,
    nodes: Vec<Node>,
    root: usize,
    symbols: Vec<String>,
}

impl CompiledExpr {
    /// Parse an expression without restricting symbols.
    pub fn parse(source: &str) -> Result<Self, SimYamlError> {
        let tokens = tokenize(source)?;
        let mut parser = Parser {
            source,
            tokens: &tokens,
            pos: 0,
            nodes: Vec::with_capacity(16),
            heights: Vec::with_capacity(16),
            symbols: Vec::new(),
        };
        let root = parser.parse_or(0)?;
        if parser.pos != parser.tokens.len() {
            return Err(SimYamlError::ExprParse {
                expr: source.to_string(),
                reason: format!("unexpected trailing token at position {}", parser.pos),
            });
        }
        Ok(Self {
            source: source.to_string(),
            nodes: parser.nodes,
            root,
            symbols: parser.symbols,
        })
    }

    /// Parse an expression and statically verify all symbols exist in `allowed`.
    pub fn parse_and_resolve(
        source: &str,
        allowed: &BTreeSet<String>,
    ) -> Result<Self, SimYamlError> {
        let compiled = Self::parse(source)?;
        for sym in &compiled.symbols {
            if !allowed.contains(sym) {
                return Err(SimYamlError::UnknownSymbol {
                    symbol: sym.clone(),
                    expr: source.to_string(),
                });
            }
        }
        Ok(compiled)
    }

    /// Original expression string.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Deduplicated list of symbols referenced by this expression.
    #[must_use]
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }

    /// Lower this compiled AST to compact RPN bytecode for `.simbin` binary IR.
    pub(crate) fn to_binary_ops(
        &self,
        resolve_sym: &dyn Fn(&str) -> Option<u16>,
    ) -> Result<Vec<crate::binary_ir::ExprOp>, &'static str> {
        let mut ops = Vec::with_capacity(self.nodes.len());
        self.emit_node(self.root, resolve_sym, &mut ops)?;
        Ok(ops)
    }

    fn emit_node(
        &self,
        idx: usize,
        resolve_sym: &dyn Fn(&str) -> Option<u16>,
        ops: &mut Vec<crate::binary_ir::ExprOp>,
    ) -> Result<(), &'static str> {
        use crate::binary_ir::ExprOp;
        let node = self.nodes.get(idx).ok_or("invalid AST node index")?;
        match *node {
            Node::Num(v) => ops.push(ExprOp::PushConst(v)),
            Node::Bool(b) => ops.push(ExprOp::PushConst(if b { 1.0 } else { 0.0 })),
            Node::Sym(sym_idx) => {
                let name = self.symbols.get(sym_idx).ok_or("invalid symbol index")?;
                let slot = resolve_sym(name).ok_or("unresolved symbol in binary IR")?;
                ops.push(ExprOp::LoadSlot(slot));
            }
            Node::Unary { op, arg } => {
                self.emit_node(arg, resolve_sym, ops)?;
                ops.push(match op {
                    UnaryOp::Neg => ExprOp::Neg,
                    UnaryOp::Not => ExprOp::Not,
                });
            }
            Node::Binary {
                op: BinaryOp::And,
                lhs,
                rhs,
            } => {
                self.emit_short_circuit_and(lhs, rhs, resolve_sym, ops)?;
            }
            Node::Binary {
                op: BinaryOp::Or,
                lhs,
                rhs,
            } => {
                self.emit_short_circuit_or(lhs, rhs, resolve_sym, ops)?;
            }
            Node::Binary { op, lhs, rhs } => {
                self.emit_node(lhs, resolve_sym, ops)?;
                self.emit_node(rhs, resolve_sym, ops)?;
                ops.push(match op {
                    BinaryOp::Add => ExprOp::Add,
                    BinaryOp::Sub => ExprOp::Sub,
                    BinaryOp::Mul => ExprOp::Mul,
                    BinaryOp::Div => ExprOp::Div,
                    BinaryOp::Lt => ExprOp::Lt,
                    BinaryOp::Le => ExprOp::Le,
                    BinaryOp::Gt => ExprOp::Gt,
                    BinaryOp::Ge => ExprOp::Ge,
                    BinaryOp::Eq => ExprOp::Eq,
                    BinaryOp::Ne => ExprOp::Ne,
                    BinaryOp::And | BinaryOp::Or => unreachable!(),
                });
            }
            Node::Call1 { func, a } => {
                self.emit_node(a, resolve_sym, ops)?;
                ops.push(match func {
                    Builtin::Abs => ExprOp::Abs,
                    Builtin::Sqrt => ExprOp::Sqrt,
                    Builtin::Sin => ExprOp::Sin,
                    Builtin::Cos => ExprOp::Cos,
                    Builtin::Ln => ExprOp::Ln,
                    Builtin::Exp => ExprOp::Exp,
                    _ => return Err("unexpected arity-1 builtin"),
                });
            }
            Node::Call2 { func, a, b } => {
                self.emit_node(a, resolve_sym, ops)?;
                self.emit_node(b, resolve_sym, ops)?;
                ops.push(match func {
                    Builtin::Min => ExprOp::Min,
                    Builtin::Max => ExprOp::Max,
                    Builtin::Hypot => ExprOp::Hypot,
                    _ => return Err("unexpected arity-2 builtin"),
                });
            }
            Node::Call3 {
                func: Builtin::If,
                a,
                b,
                c,
            } => {
                self.emit_short_circuit_if(a, b, c, resolve_sym, ops)?;
            }
            Node::Call3 { func, a, b, c } => {
                self.emit_node(a, resolve_sym, ops)?;
                self.emit_node(b, resolve_sym, ops)?;
                self.emit_node(c, resolve_sym, ops)?;
                ops.push(match func {
                    Builtin::Clamp => ExprOp::Clamp,
                    _ => return Err("unexpected arity-3 builtin"),
                });
            }
        }
        Ok(())
    }

    fn emit_short_circuit_and(
        &self,
        lhs: usize,
        rhs: usize,
        resolve_sym: &dyn Fn(&str) -> Option<u16>,
        ops: &mut Vec<crate::binary_ir::ExprOp>,
    ) -> Result<(), &'static str> {
        use crate::binary_ir::ExprOp;
        self.emit_node(lhs, resolve_sym, ops)?;
        let mut rhs_ops = Vec::new();
        self.emit_node(rhs, resolve_sym, &mut rhs_ops)?;
        let skip = u16::try_from(rhs_ops.len() + 3).map_err(|_| "bytecode jump overflow")?;
        ops.push(ExprOp::JumpIfFalse(skip));
        ops.extend(rhs_ops);
        ops.push(ExprOp::PushConst(0.0));
        ops.push(ExprOp::Ne);
        ops.push(ExprOp::Jump(1));
        ops.push(ExprOp::PushConst(0.0));
        Ok(())
    }

    fn emit_short_circuit_or(
        &self,
        lhs: usize,
        rhs: usize,
        resolve_sym: &dyn Fn(&str) -> Option<u16>,
        ops: &mut Vec<crate::binary_ir::ExprOp>,
    ) -> Result<(), &'static str> {
        use crate::binary_ir::ExprOp;
        self.emit_node(lhs, resolve_sym, ops)?;
        let mut rhs_ops = Vec::new();
        self.emit_node(rhs, resolve_sym, &mut rhs_ops)?;
        let skip = u16::try_from(rhs_ops.len() + 2).map_err(|_| "bytecode jump overflow")?;
        ops.push(ExprOp::JumpIfFalse(2));
        ops.push(ExprOp::PushConst(1.0));
        ops.push(ExprOp::Jump(skip));
        ops.extend(rhs_ops);
        ops.push(ExprOp::PushConst(0.0));
        ops.push(ExprOp::Ne);
        Ok(())
    }

    fn emit_short_circuit_if(
        &self,
        cond: usize,
        then_node: usize,
        else_node: usize,
        resolve_sym: &dyn Fn(&str) -> Option<u16>,
        ops: &mut Vec<crate::binary_ir::ExprOp>,
    ) -> Result<(), &'static str> {
        use crate::binary_ir::ExprOp;
        self.emit_node(cond, resolve_sym, ops)?;
        let mut then_ops = Vec::new();
        self.emit_node(then_node, resolve_sym, &mut then_ops)?;
        let mut else_ops = Vec::new();
        self.emit_node(else_node, resolve_sym, &mut else_ops)?;
        let skip_then = u16::try_from(then_ops.len() + 1).map_err(|_| "bytecode jump overflow")?;
        let skip_else = u16::try_from(else_ops.len()).map_err(|_| "bytecode jump overflow")?;
        ops.push(ExprOp::JumpIfFalse(skip_then));
        ops.extend(then_ops);
        ops.push(ExprOp::Jump(skip_else));
        ops.extend(else_ops);
        Ok(())
    }

    /// Evaluate the expression using a zero-allocation symbol lookup closure.
    pub fn eval<F>(&self, lookup: &F) -> Result<Value, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        self.eval_node(self.root, lookup)
    }

    /// Evaluate as a finite `f64`.
    pub fn eval_f64<F>(&self, lookup: &F) -> Result<f64, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        self.eval(lookup)?.as_num(&self.source)
    }

    /// Evaluate as a `bool`.
    pub fn eval_bool<F>(&self, lookup: &F) -> Result<bool, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        self.eval(lookup)?.as_bool(&self.source)
    }

    /// Evaluate a contract boolean expression and extract `(passed, lhs, rhs, residual)`.
    pub fn eval_contract_detail<F>(&self, lookup: &F) -> Result<(bool, f64, f64, f64), SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        self.eval_contract_node(self.root, lookup)
    }

    fn eval_contract_node<F>(
        &self,
        idx: usize,
        lookup: &F,
    ) -> Result<(bool, f64, f64, f64), SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        match &self.nodes[idx] {
            Node::Binary { op, lhs, rhs } if is_comparison(*op) => {
                let l = self.eval_node(*lhs, lookup)?.as_num(&self.source)?;
                let r = self.eval_node(*rhs, lookup)?.as_num(&self.source)?;
                let passed = eval_cmp(*op, l, r);
                let residual = canonicalize_f64(libm::fabs(l - r), &self.source)?;
                Ok((passed, l, r, residual))
            }
            Node::Binary {
                op: BinaryOp::And,
                lhs,
                rhs,
            } => {
                let left = self.eval_contract_node(*lhs, lookup)?;
                if !left.0 {
                    return Ok(left);
                }
                self.eval_contract_node(*rhs, lookup)
            }
            _ => {
                let passed = self.eval_node(idx, lookup)?.as_bool(&self.source)?;
                let (l, r, res) = if passed {
                    (1.0, 1.0, 0.0)
                } else {
                    (0.0, 1.0, 1.0)
                };
                Ok((passed, l, r, res))
            }
        }
    }

    fn eval_node<F>(&self, idx: usize, lookup: &F) -> Result<Value, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        match &self.nodes[idx] {
            Node::Num(v) => Ok(Value::Num(*v)),
            Node::Bool(b) => Ok(Value::Bool(*b)),
            Node::Sym(sym_idx) => {
                let val = lookup(&self.symbols[*sym_idx])?;
                match val {
                    Value::Num(v) => Ok(Value::Num(canonicalize_f64(v, &self.source)?)),
                    Value::Bool(b) => Ok(Value::Bool(b)),
                }
            }
            Node::Unary { op, arg } => self.eval_unary(*op, *arg, lookup),
            Node::Binary { op, lhs, rhs } => self.eval_binary(*op, *lhs, *rhs, lookup),
            Node::Call1 { func, a } => self.eval_call1(*func, *a, lookup),
            Node::Call2 { func, a, b } => self.eval_call2(*func, *a, *b, lookup),
            Node::Call3 { func, a, b, c } => self.eval_call3(*func, *a, *b, *c, lookup),
        }
    }

    fn eval_unary<F>(&self, op: UnaryOp, arg: usize, lookup: &F) -> Result<Value, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        let val = self.eval_node(arg, lookup)?;
        match op {
            UnaryOp::Neg => Ok(Value::Num(canonicalize_f64(
                -val.as_num(&self.source)?,
                &self.source,
            )?)),
            UnaryOp::Not => Ok(Value::Bool(!val.as_bool(&self.source)?)),
        }
    }

    fn eval_binary<F>(
        &self,
        op: BinaryOp,
        lhs: usize,
        rhs: usize,
        lookup: &F,
    ) -> Result<Value, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        match op {
            BinaryOp::And => {
                let l = self.eval_node(lhs, lookup)?.as_bool(&self.source)?;
                if !l {
                    return Ok(Value::Bool(false));
                }
                Ok(Value::Bool(
                    self.eval_node(rhs, lookup)?.as_bool(&self.source)?,
                ))
            }
            BinaryOp::Or => {
                let l = self.eval_node(lhs, lookup)?.as_bool(&self.source)?;
                if l {
                    return Ok(Value::Bool(true));
                }
                Ok(Value::Bool(
                    self.eval_node(rhs, lookup)?.as_bool(&self.source)?,
                ))
            }
            _ => {
                let l = self.eval_node(lhs, lookup)?.as_num(&self.source)?;
                let r = self.eval_node(rhs, lookup)?.as_num(&self.source)?;
                eval_numeric_binary(op, l, r, &self.source)
            }
        }
    }

    fn eval_call1<F>(&self, func: Builtin, a: usize, lookup: &F) -> Result<Value, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        let x = self.eval_node(a, lookup)?.as_num(&self.source)?;
        let out = match func {
            Builtin::Abs => libm::fabs(x),
            Builtin::Sqrt => libm::sqrt(x),
            Builtin::Sin => libm::sin(x),
            Builtin::Cos => libm::cos(x),
            Builtin::Ln => libm::log(x),
            Builtin::Exp => libm::exp(x),
            _ => {
                return Err(SimYamlError::ExprParse {
                    expr: self.source.clone(),
                    reason: "invalid arity-1 builtin".to_string(),
                });
            }
        };
        Ok(Value::Num(canonicalize_f64(out, &self.source)?))
    }

    fn eval_call2<F>(
        &self,
        func: Builtin,
        a: usize,
        b: usize,
        lookup: &F,
    ) -> Result<Value, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        let x = self.eval_node(a, lookup)?.as_num(&self.source)?;
        let y = self.eval_node(b, lookup)?.as_num(&self.source)?;
        let out = match func {
            Builtin::Min => {
                if x < y {
                    x
                } else {
                    y
                }
            }
            Builtin::Max => {
                if x > y {
                    x
                } else {
                    y
                }
            }
            Builtin::Hypot => libm::hypot(x, y),
            _ => {
                return Err(SimYamlError::ExprParse {
                    expr: self.source.clone(),
                    reason: "invalid arity-2 builtin".to_string(),
                });
            }
        };
        Ok(Value::Num(canonicalize_f64(out, &self.source)?))
    }

    fn eval_call3<F>(
        &self,
        func: Builtin,
        a: usize,
        b: usize,
        c: usize,
        lookup: &F,
    ) -> Result<Value, SimYamlError>
    where
        F: Fn(&str) -> Result<Value, SimYamlError>,
    {
        match func {
            Builtin::If => {
                let cond = self.eval_node(a, lookup)?.as_bool(&self.source)?;
                if cond {
                    self.eval_node(b, lookup)
                } else {
                    self.eval_node(c, lookup)
                }
            }
            Builtin::Clamp => {
                let x = self.eval_node(a, lookup)?.as_num(&self.source)?;
                let lo = self.eval_node(b, lookup)?.as_num(&self.source)?;
                let hi = self.eval_node(c, lookup)?.as_num(&self.source)?;
                let clamped = if x < lo {
                    lo
                } else if x > hi {
                    hi
                } else {
                    x
                };
                Ok(Value::Num(canonicalize_f64(clamped, &self.source)?))
            }
            _ => Err(SimYamlError::ExprParse {
                expr: self.source.clone(),
                reason: "invalid arity-3 builtin".to_string(),
            }),
        }
    }
}

fn is_comparison(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Eq | BinaryOp::Ne
    )
}

fn eval_cmp(op: BinaryOp, l: f64, r: f64) -> bool {
    match op {
        BinaryOp::Lt => l < r,
        BinaryOp::Le => l <= r,
        BinaryOp::Gt => l > r,
        BinaryOp::Ge => l >= r,
        BinaryOp::Eq => (l - r) == 0.0,
        BinaryOp::Ne => (l - r) != 0.0,
        _ => false,
    }
}

fn eval_numeric_binary(op: BinaryOp, l: f64, r: f64, src: &str) -> Result<Value, SimYamlError> {
    if is_comparison(op) {
        return Ok(Value::Bool(eval_cmp(op, l, r)));
    }
    let val = match op {
        BinaryOp::Add => l + r,
        BinaryOp::Sub => l - r,
        BinaryOp::Mul => l * r,
        BinaryOp::Div => {
            if r == 0.0 {
                return Err(SimYamlError::NonFinite {
                    context: format!("division by zero in `{src}`"),
                });
            }
            l / r
        }
        _ => {
            return Err(SimYamlError::ExprParse {
                expr: src.to_string(),
                reason: "unexpected binary operator".to_string(),
            });
        }
    };
    Ok(Value::Num(canonicalize_f64(val, src)?))
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Bang,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    BangEq,
    AndAnd,
    OrOr,
    LParen,
    RParen,
    Comma,
}

fn tokenize(src: &str) -> Result<Vec<Token>, SimYamlError> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b.is_ascii_digit() || (b == b'.' && peek_digit(bytes, i + 1)) {
            let (tok, next) = lex_number(src, bytes, i)?;
            tokens.push(tok);
            i = next;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let (tok, next) = lex_ident(src, bytes, i);
            tokens.push(tok);
            i = next;
        } else {
            let (tok, next) = lex_operator(src, bytes, i)?;
            tokens.push(tok);
            i = next;
        }
    }
    Ok(tokens)
}

fn peek_digit(bytes: &[u8], idx: usize) -> bool {
    bytes.get(idx).is_some_and(u8::is_ascii_digit)
}

fn lex_number(src: &str, bytes: &[u8], start: usize) -> Result<(Token, usize), SimYamlError> {
    let mut i = start;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
        i += 1;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    let slice = &src[start..i];
    let val: f64 = slice.parse().map_err(|_| SimYamlError::ExprParse {
        expr: src.to_string(),
        reason: format!("invalid numeric literal `{slice}`"),
    })?;
    let val = canonicalize_f64(val, src)?;
    Ok((Token::Num(val), i))
}

fn lex_ident(src: &str, bytes: &[u8], start: usize) -> (Token, usize) {
    let mut i = start;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
    {
        i += 1;
    }
    (Token::Ident(src[start..i].to_string()), i)
}

fn lex_operator(src: &str, bytes: &[u8], i: usize) -> Result<(Token, usize), SimYamlError> {
    let next = bytes.get(i + 1).copied();
    let pair = match (bytes[i], next) {
        (b'<', Some(b'=')) => Some((Token::Le, i + 2)),
        (b'>', Some(b'=')) => Some((Token::Ge, i + 2)),
        (b'=', Some(b'=')) => Some((Token::EqEq, i + 2)),
        (b'!', Some(b'=')) => Some((Token::BangEq, i + 2)),
        (b'&', Some(b'&')) => Some((Token::AndAnd, i + 2)),
        (b'|', Some(b'|')) => Some((Token::OrOr, i + 2)),
        _ => None,
    };
    if let Some(res) = pair {
        return Ok(res);
    }
    let single = match bytes[i] {
        b'+' => Token::Plus,
        b'-' => Token::Minus,
        b'*' => Token::Star,
        b'/' => Token::Slash,
        b'!' => Token::Bang,
        b'<' => Token::Lt,
        b'>' => Token::Gt,
        b'(' => Token::LParen,
        b')' => Token::RParen,
        b',' => Token::Comma,
        other => {
            return Err(SimYamlError::ExprParse {
                expr: src.to_string(),
                reason: format!("unexpected character `{}`", other as char),
            });
        }
    };
    Ok((single, i + 1))
}

struct Parser<'a> {
    source: &'a str,
    tokens: &'a [Token],
    pos: usize,
    nodes: Vec<Node>,
    heights: Vec<usize>,
    symbols: Vec<String>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn node_height(&self, node: &Node) -> usize {
        match node {
            Node::Num(_) | Node::Bool(_) | Node::Sym(_) => 1,
            Node::Unary { arg, .. } | Node::Call1 { a: arg, .. } => 1 + self.heights[*arg],
            Node::Binary { lhs, rhs, .. } | Node::Call2 { a: lhs, b: rhs, .. } => {
                1 + self.heights[*lhs].max(self.heights[*rhs])
            }
            Node::Call3 { a, b, c, .. } => {
                1 + self.heights[*a].max(self.heights[*b]).max(self.heights[*c])
            }
        }
    }

    fn push_node(&mut self, node: Node, depth: usize) -> Result<usize, SimYamlError> {
        let height = self.node_height(&node);
        if depth > MAX_EXPR_DEPTH || height > MAX_EXPR_DEPTH {
            return Err(SimYamlError::ExprLimitExceeded {
                expr: self.source.to_string(),
                reason: format!("AST depth/height exceeded maximum {MAX_EXPR_DEPTH}"),
            });
        }
        if self.nodes.len() >= MAX_EXPR_NODES {
            return Err(SimYamlError::ExprLimitExceeded {
                expr: self.source.to_string(),
                reason: format!("AST node count exceeded maximum {MAX_EXPR_NODES}"),
            });
        }
        let idx = self.nodes.len();
        self.nodes.push(node);
        self.heights.push(height);
        Ok(idx)
    }

    fn intern_symbol(&mut self, name: &str) -> usize {
        if let Some(pos) = self.symbols.iter().position(|s| s == name) {
            return pos;
        }
        let idx = self.symbols.len();
        self.symbols.push(name.to_string());
        idx
    }

    /// Refuse to recurse past `MAX_EXPR_DEPTH`.
    ///
    /// `push_node` only sees a depth after the recursion below it has returned,
    /// so `-----…x` or `((((…` would exhaust the native stack before any limit
    /// fired. Every recursive cycle in this parser passes through `parse_or`
    /// (parentheses, call arguments) or `parse_unary` (`-`, `!`), so checking
    /// on entry to those two bounds the recursion. Any node a call at `depth`
    /// pushes sits at `depth` or deeper, so this rejects nothing `push_node`
    /// would have accepted.
    fn enter(&self, depth: usize) -> Result<(), SimYamlError> {
        if depth > MAX_EXPR_DEPTH {
            return Err(SimYamlError::ExprLimitExceeded {
                expr: self.source.to_string(),
                reason: format!("AST depth/height exceeded maximum {MAX_EXPR_DEPTH}"),
            });
        }
        Ok(())
    }

    fn parse_or(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        self.enter(depth)?;
        let mut lhs = self.parse_and(depth)?;
        while self.peek() == Some(&Token::OrOr) {
            self.pos += 1;
            let rhs = self.parse_and(depth + 1)?;
            lhs = self.push_node(
                Node::Binary {
                    op: BinaryOp::Or,
                    lhs,
                    rhs,
                },
                depth + 1,
            )?;
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        let mut lhs = self.parse_equality(depth)?;
        while self.peek() == Some(&Token::AndAnd) {
            self.pos += 1;
            let rhs = self.parse_equality(depth + 1)?;
            lhs = self.push_node(
                Node::Binary {
                    op: BinaryOp::And,
                    lhs,
                    rhs,
                },
                depth + 1,
            )?;
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        let mut lhs = self.parse_comparison(depth)?;
        while let Some(op) = match self.peek() {
            Some(Token::EqEq) => Some(BinaryOp::Eq),
            Some(Token::BangEq) => Some(BinaryOp::Ne),
            _ => None,
        } {
            self.pos += 1;
            let rhs = self.parse_comparison(depth + 1)?;
            lhs = self.push_node(Node::Binary { op, lhs, rhs }, depth + 1)?;
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        let mut lhs = self.parse_term(depth)?;
        while let Some(op) = match self.peek() {
            Some(Token::Lt) => Some(BinaryOp::Lt),
            Some(Token::Le) => Some(BinaryOp::Le),
            Some(Token::Gt) => Some(BinaryOp::Gt),
            Some(Token::Ge) => Some(BinaryOp::Ge),
            _ => None,
        } {
            self.pos += 1;
            let rhs = self.parse_term(depth + 1)?;
            lhs = self.push_node(Node::Binary { op, lhs, rhs }, depth + 1)?;
        }
        Ok(lhs)
    }

    fn parse_term(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        let mut lhs = self.parse_factor(depth)?;
        while let Some(op) = match self.peek() {
            Some(Token::Plus) => Some(BinaryOp::Add),
            Some(Token::Minus) => Some(BinaryOp::Sub),
            _ => None,
        } {
            self.pos += 1;
            let rhs = self.parse_factor(depth + 1)?;
            lhs = self.push_node(Node::Binary { op, lhs, rhs }, depth + 1)?;
        }
        Ok(lhs)
    }

    fn parse_factor(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        let mut lhs = self.parse_unary(depth)?;
        while let Some(op) = match self.peek() {
            Some(Token::Star) => Some(BinaryOp::Mul),
            Some(Token::Slash) => Some(BinaryOp::Div),
            _ => None,
        } {
            self.pos += 1;
            let rhs = self.parse_unary(depth + 1)?;
            lhs = self.push_node(Node::Binary { op, lhs, rhs }, depth + 1)?;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        self.enter(depth)?;
        match self.peek() {
            Some(Token::Minus) => {
                self.pos += 1;
                let arg = self.parse_unary(depth + 1)?;
                self.push_node(
                    Node::Unary {
                        op: UnaryOp::Neg,
                        arg,
                    },
                    depth + 1,
                )
            }
            Some(Token::Bang) => {
                self.pos += 1;
                let arg = self.parse_unary(depth + 1)?;
                self.push_node(
                    Node::Unary {
                        op: UnaryOp::Not,
                        arg,
                    },
                    depth + 1,
                )
            }
            _ => self.parse_primary(depth),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Result<usize, SimYamlError> {
        match self.peek().cloned() {
            Some(Token::Num(v)) => {
                self.pos += 1;
                self.push_node(Node::Num(v), depth)
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                self.parse_ident_or_call(&name, depth)
            }
            Some(Token::LParen) => {
                self.pos += 1;
                let inner = self.parse_or(depth + 1)?;
                if self.peek() != Some(&Token::RParen) {
                    return Err(SimYamlError::ExprParse {
                        expr: self.source.to_string(),
                        reason: "expected closing `)`".to_string(),
                    });
                }
                self.pos += 1;
                Ok(inner)
            }
            _ => Err(SimYamlError::ExprParse {
                expr: self.source.to_string(),
                reason: "expected literal, identifier, or `(`".to_string(),
            }),
        }
    }

    fn parse_ident_or_call(&mut self, name: &str, depth: usize) -> Result<usize, SimYamlError> {
        if self.peek() == Some(&Token::LParen) {
            let func = Builtin::from_name(name).ok_or_else(|| SimYamlError::ExprParse {
                expr: self.source.to_string(),
                reason: format!("unknown builtin function `{name}`"),
            })?;
            return self.parse_call(func, depth);
        }
        match name {
            "true" => self.push_node(Node::Bool(true), depth),
            "false" => self.push_node(Node::Bool(false), depth),
            _ => {
                let sym = self.intern_symbol(name);
                self.push_node(Node::Sym(sym), depth)
            }
        }
    }

    fn parse_call(&mut self, func: Builtin, depth: usize) -> Result<usize, SimYamlError> {
        self.pos += 1; // consume '('
        let mut args = Vec::with_capacity(3);
        if self.peek() != Some(&Token::RParen) {
            loop {
                args.push(self.parse_or(depth + 1)?);
                if self.peek() == Some(&Token::Comma) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if self.peek() != Some(&Token::RParen) {
            return Err(SimYamlError::ExprParse {
                expr: self.source.to_string(),
                reason: "expected `)` after function arguments".to_string(),
            });
        }
        self.pos += 1;
        if args.len() != func.arity() {
            return Err(SimYamlError::ExprParse {
                expr: self.source.to_string(),
                reason: format!(
                    "builtin `{func:?}` expects {} arguments, got {}",
                    func.arity(),
                    args.len()
                ),
            });
        }
        let node = match args.as_slice() {
            [a] => Node::Call1 { func, a: *a },
            [a, b] => Node::Call2 { func, a: *a, b: *b },
            [a, b, c] => Node::Call3 {
                func,
                a: *a,
                b: *b,
                c: *c,
            },
            _ => {
                return Err(SimYamlError::ExprParse {
                    expr: self.source.to_string(),
                    reason: format!("unsupported builtin arity {}", args.len()),
                });
            }
        };
        self.push_node(node, depth + 1)
    }
}

#[cfg(test)]
mod parser_depth_tests {
    use super::{CompiledExpr, MAX_EXPR_DEPTH};
    use crate::error::SimYamlError;

    // 200k levels is far past any test-thread stack (2 MiB): without the
    // entry check in `parse_or`/`parse_unary` these abort the test binary
    // with a stack overflow instead of returning an error.
    const HOSTILE_LEVELS: usize = 200_000;

    fn assert_limit(src: &str) {
        match CompiledExpr::parse(src) {
            Err(SimYamlError::ExprLimitExceeded { .. }) => {}
            other => panic!("expected ExprLimitExceeded, got {other:?}"),
        }
    }

    #[test]
    fn deep_unary_minus_is_rejected_not_overflowed() {
        let src = format!("{}x", "-".repeat(HOSTILE_LEVELS));
        assert_limit(&src);
    }

    #[test]
    fn deep_unary_bang_is_rejected_not_overflowed() {
        let src = format!("{}x", "!".repeat(HOSTILE_LEVELS));
        assert_limit(&src);
    }

    #[test]
    fn deep_parentheses_are_rejected_not_overflowed() {
        let src = format!(
            "{}1{}",
            "(".repeat(HOSTILE_LEVELS),
            ")".repeat(HOSTILE_LEVELS)
        );
        assert_limit(&src);
    }

    #[test]
    fn deep_call_nesting_is_rejected_not_overflowed() {
        let src = format!(
            "{}1{}",
            "abs(".repeat(HOSTILE_LEVELS),
            ")".repeat(HOSTILE_LEVELS)
        );
        assert_limit(&src);
    }

    #[test]
    fn nesting_at_the_limit_still_parses() {
        // A leaf under (MAX_EXPR_DEPTH - 1) negations sits at depth
        // MAX_EXPR_DEPTH - 1; the boundary the old push_node check allowed.
        let ok = format!("{}x", "-".repeat(MAX_EXPR_DEPTH - 1));
        assert!(CompiledExpr::parse(&ok).is_ok(), "{ok}");
        let over = format!("{}x", "-".repeat(MAX_EXPR_DEPTH + 1));
        assert_limit(&over);
    }
}
