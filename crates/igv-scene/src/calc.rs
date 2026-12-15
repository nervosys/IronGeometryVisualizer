//! Field calculator: evaluate an expression per point (or per cell) of a mesh or volume and add the result as a new
//! [`ScalarArray`], so colouring and the other CFD passes can use it.
//!
//! The expression language is small and hand-written (no parser crate):
//!
//! - numbers (`2`, `0.5`, `1e-3`);
//! - array names, bare (`p`, `U`) or quoted for names with spaces or symbols (`"p"`, `'U magnitude'`);
//! - vector components `U.x`, `U.y`, `U.z` and `U[0]`, `U[1]`, `U[2]`;
//! - coordinates `x`, `y`, `z` (the point position, origin included; cell centroids when evaluating per cell);
//! - operators `+ - * / ^` (`^` is right-associative and binds tighter than unary minus, so `-2^2` is `-4`),
//!   unary minus and parentheses;
//! - functions `sqrt abs min max sin cos tan exp log pow mag dot cross` and the vector literal `vec(a, b, c)`;
//! - vector calculus on volumes: `grad(s)` (a vector), `div(v)`, `curl(v)` (vorticity), `Q(v)` (the Q criterion,
//!   `0.5 * (|Omega|^2 - |S|^2)`), `lambda2(v)` (the middle eigenvalue of `S^2 + Omega^2`) and `helicity(v)`
//!   (`v . curl v`), with `S` and `Omega` the symmetric and antisymmetric parts of the velocity gradient.
//!
//! Values are scalars or 3-vectors. `scalar * vector`, `vector * scalar`, `vector / scalar`, `vector +- vector` and
//! unary minus work on vectors; anything else that mixes the two is an error, as is `vector * vector` (use `dot` or
//! `cross`). The result is a scalar array or a 3-component array. Arithmetic is done in `f64` and stored as `f32`;
//! division by zero, `log` of a non-positive number and the like give infinities or NaN rather than errors.
//!
//! Location: every array in an expression must live at one location (point or cell), and coordinates count as
//! point data. Mixing them is an error unless `location` says which; then cell arrays are averaged onto the points
//! (each point takes the mean of the cells that use it) or point arrays onto the cells (mean of the cell's vertices).
//!
//! Vector calculus: the derivative functions need the mesh, not just per-element arithmetic. Their argument is always
//! evaluated at the points (cell arrays inside it are averaged to the points first, as above), and the gradient of
//! that piecewise-linear field is taken per tetrahedron (constant in each, see `calc_vector`). Per cell the result is
//! that tetrahedron's value; per point it is the mean over the tetrahedra around the point, each source cell counted
//! once (the same weighting as the cell-to-point averaging). `Q`, `lambda2` and `helicity` at a point are computed from
//! the averaged gradient, not by averaging per-tetrahedron results. Degenerate (zero-volume) tetrahedra are skipped:
//! their cell result is NaN and they add nothing to the point means (a point touched only by such cells gets NaN).
//! There is no tensor value: `grad` takes a scalar, and the gradient of a vector is reached through `div`, `curl`,
//! `Q`, `lambda2`, `helicity` or per component (`grad(U.x)` is the first row). The derivative functions need a volume;
//! on a surface mesh they are an error (a tangential surface gradient is not implemented).
//!
//! Errors carry the 1-based character position of the problem in the expression; errors of a derivative function
//! point at its name.

use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use crate::volume::VolumeMesh;
use glam::DMat3;
use std::cell::OnceCell;
use std::collections::HashMap;
use std::fmt;

#[path = "calc_vector.rs"]
mod vector;

/// A parse or evaluation error with the 1-based character position in the expression (when there is one).
#[derive(Debug, Clone, PartialEq)]
pub struct CalcError {
    pub message: String,
    pub position: Option<usize>,
}

impl CalcError {
    fn at(pos: usize, message: impl Into<String>) -> Self {
        Self { message: message.into(), position: Some(pos + 1) }
    }
    fn plain(message: impl Into<String>) -> Self {
        Self { message: message.into(), position: None }
    }
}

impl fmt::Display for CalcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.position {
            Some(p) => write!(f, "{} at position {p}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for CalcError {}

/// What a calculation produced.
#[derive(Debug, Clone, PartialEq)]
pub struct CalcInfo {
    pub name: String,
    pub location: ScalarLocation,
    /// 1 for a scalar result, 3 for a vector.
    pub components: u32,
    /// Number of tuples (points or cells).
    pub count: usize,
    /// Range of the result (of the magnitude for a vector), ignoring non-finite values.
    pub range: Option<(f32, f32)>,
}

// ---------------------------------------------------------------------------------------------------------------
// Lexer

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Str(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Dot,
    End,
}

impl Tok {
    fn describe(&self) -> String {
        match self {
            Tok::Num(n) => format!("number {n}"),
            Tok::Ident(s) => format!("'{s}'"),
            Tok::Str(s) => format!("\"{s}\""),
            Tok::Plus => "'+'".into(),
            Tok::Minus => "'-'".into(),
            Tok::Star => "'*'".into(),
            Tok::Slash => "'/'".into(),
            Tok::Caret => "'^'".into(),
            Tok::LParen => "'('".into(),
            Tok::RParen => "')'".into(),
            Tok::LBracket => "'['".into(),
            Tok::RBracket => "']'".into(),
            Tok::Comma => "','".into(),
            Tok::Dot => "'.'".into(),
            Tok::End => "the end of the expression".into(),
        }
    }
}

struct Token {
    tok: Tok,
    pos: usize,
}

fn lex(src: &str) -> Result<Vec<Token>, CalcError> {
    let c: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        let pos = i;
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        let simple = match ch {
            '+' => Some(Tok::Plus),
            '-' => Some(Tok::Minus),
            '*' => Some(Tok::Star),
            '/' => Some(Tok::Slash),
            '^' => Some(Tok::Caret),
            '(' => Some(Tok::LParen),
            ')' => Some(Tok::RParen),
            '[' => Some(Tok::LBracket),
            ']' => Some(Tok::RBracket),
            ',' => Some(Tok::Comma),
            _ => None,
        };
        if let Some(tok) = simple {
            out.push(Token { tok, pos });
            i += 1;
        } else if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(char::is_ascii_digit)) {
            let start = i;
            while i < c.len() && c[i].is_ascii_digit() {
                i += 1;
            }
            if i < c.len() && c[i] == '.' && c.get(i + 1).is_some_and(char::is_ascii_digit) {
                i += 1;
                while i < c.len() && c[i].is_ascii_digit() {
                    i += 1;
                }
            }
            // An exponent only counts when digits follow, so `2e` stays a number followed by a name.
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') {
                let mut j = i + 1;
                if j < c.len() && (c[j] == '+' || c[j] == '-') {
                    j += 1;
                }
                if j < c.len() && c[j].is_ascii_digit() {
                    while j < c.len() && c[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            let text: String = c[start..i].iter().collect();
            let n = text.parse::<f64>().map_err(|_| CalcError::at(pos, format!("bad number '{text}'")))?;
            out.push(Token { tok: Tok::Num(n), pos });
        } else if ch == '.' {
            out.push(Token { tok: Tok::Dot, pos });
            i += 1;
        } else if ch == '"' || ch == '\'' {
            i += 1;
            let start = i;
            while i < c.len() && c[i] != ch {
                i += 1;
            }
            if i >= c.len() {
                return Err(CalcError::at(pos, "unterminated quoted name"));
            }
            let name: String = c[start..i].iter().collect();
            i += 1;
            out.push(Token { tok: Tok::Str(name), pos });
        } else if ch.is_alphabetic() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Token { tok: Tok::Ident(c[start..i].iter().collect()), pos });
        } else {
            return Err(CalcError::at(pos, format!("unexpected character '{ch}'")));
        }
    }
    out.push(Token { tok: Tok::End, pos: c.len() });
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------
// Parser

#[derive(Debug, Clone)]
enum Node {
    Num(f64),
    Coord(usize),
    Array(String),
    Neg(Box<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Call(&'static str, Vec<Expr>),
    Comp(Box<Expr>, usize),
}

#[derive(Debug, Clone)]
struct Expr {
    node: Node,
    pos: usize,
}

/// Function name and argument count.
const FUNCTIONS: &[(&str, usize)] = &[
    ("sqrt", 1),
    ("abs", 1),
    ("min", 2),
    ("max", 2),
    ("sin", 1),
    ("cos", 1),
    ("tan", 1),
    ("exp", 1),
    ("log", 1),
    ("pow", 2),
    ("mag", 1),
    ("dot", 2),
    ("cross", 2),
    ("vec", 3),
    ("grad", 1),
    ("div", 1),
    ("curl", 1),
    ("Q", 1),
    ("lambda2", 1),
    ("helicity", 1),
];

/// The functions that differentiate, so need the mesh topology (a volume).
const DERIVATIVES: &[&str] = &["grad", "div", "curl", "Q", "lambda2", "helicity"];

/// Parsing, evaluating and dropping the tree all recurse, so both limits keep a hostile expression from overflowing
/// the stack (which aborts the process): nesting through signs, parentheses and arguments, and overall length,
/// since a long `1+1+...` chain builds a tree as deep as it is long.
const MAX_NESTING: usize = 128;
const MAX_TOKENS: usize = 1024;

struct Parser {
    toks: Vec<Token>,
    i: usize,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.i].tok
    }
    fn pos(&self) -> usize {
        self.toks[self.i].pos
    }
    fn bump(&mut self) {
        if self.i + 1 < self.toks.len() {
            self.i += 1;
        }
    }
    fn expect(&mut self, tok: Tok, what: &str) -> Result<(), CalcError> {
        if *self.peek() == tok {
            self.bump();
            Ok(())
        } else {
            Err(CalcError::at(self.pos(), format!("expected {what}, found {}", self.peek().describe())))
        }
    }

    fn expr(&mut self) -> Result<Expr, CalcError> {
        let mut lhs = self.term()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => '+',
                Tok::Minus => '-',
                _ => return Ok(lhs),
            };
            let pos = self.pos();
            self.bump();
            let rhs = self.term()?;
            lhs = Expr { node: Node::Bin(op, Box::new(lhs), Box::new(rhs)), pos };
        }
    }

    fn term(&mut self) -> Result<Expr, CalcError> {
        let mut lhs = self.unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => '*',
                Tok::Slash => '/',
                _ => return Ok(lhs),
            };
            let pos = self.pos();
            self.bump();
            let rhs = self.unary()?;
            lhs = Expr { node: Node::Bin(op, Box::new(lhs), Box::new(rhs)), pos };
        }
    }

    fn unary(&mut self) -> Result<Expr, CalcError> {
        if self.depth >= MAX_NESTING {
            return Err(CalcError::at(self.pos(), format!("the expression nests deeper than {MAX_NESTING} levels")));
        }
        self.depth += 1;
        let e = self.unary_inner();
        self.depth -= 1;
        e
    }

    fn unary_inner(&mut self) -> Result<Expr, CalcError> {
        match self.peek() {
            Tok::Minus => {
                let pos = self.pos();
                self.bump();
                let e = self.unary()?;
                Ok(Expr { node: Node::Neg(Box::new(e)), pos })
            }
            Tok::Plus => {
                self.bump();
                self.unary()
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<Expr, CalcError> {
        let base = self.postfix()?;
        if *self.peek() == Tok::Caret {
            let pos = self.pos();
            self.bump();
            // The exponent may carry a sign (`2^-1`) and the operator is right-associative.
            let exp = self.unary()?;
            return Ok(Expr { node: Node::Bin('^', Box::new(base), Box::new(exp)), pos });
        }
        Ok(base)
    }

    fn postfix(&mut self) -> Result<Expr, CalcError> {
        let mut e = self.primary()?;
        loop {
            let pos = self.pos();
            match self.peek() {
                Tok::Dot => {
                    self.bump();
                    let k = match self.peek() {
                        Tok::Ident(s) if s == "x" => 0,
                        Tok::Ident(s) if s == "y" => 1,
                        Tok::Ident(s) if s == "z" => 2,
                        other => {
                            return Err(CalcError::at(
                                self.pos(),
                                format!("expected x, y or z after '.', found {}", other.describe()),
                            ));
                        }
                    };
                    self.bump();
                    e = Expr { node: Node::Comp(Box::new(e), k), pos };
                }
                Tok::LBracket => {
                    self.bump();
                    let k = match self.peek() {
                        Tok::Num(n) if (*n == 0.0 || *n == 1.0 || *n == 2.0) => *n as usize,
                        other => {
                            return Err(CalcError::at(
                                self.pos(),
                                format!("the index must be 0, 1 or 2, found {}", other.describe()),
                            ));
                        }
                    };
                    self.bump();
                    self.expect(Tok::RBracket, "']'")?;
                    e = Expr { node: Node::Comp(Box::new(e), k), pos };
                }
                _ => return Ok(e),
            }
        }
    }

    fn primary(&mut self) -> Result<Expr, CalcError> {
        let pos = self.pos();
        match self.peek().clone() {
            Tok::Num(n) => {
                self.bump();
                Ok(Expr { node: Node::Num(n), pos })
            }
            Tok::Str(s) => {
                self.bump();
                Ok(Expr { node: Node::Array(s), pos })
            }
            Tok::LParen => {
                self.bump();
                let e = self.expr()?;
                self.expect(Tok::RParen, "')'")?;
                Ok(e)
            }
            Tok::Ident(name) => {
                self.bump();
                if *self.peek() == Tok::LParen {
                    let Some(&(f, nargs)) = FUNCTIONS.iter().find(|(f, _)| *f == name) else {
                        let known: Vec<&str> = FUNCTIONS.iter().map(|f| f.0).collect();
                        return Err(CalcError::at(
                            pos,
                            format!("unknown function '{name}' (known: {})", known.join(", ")),
                        ));
                    };
                    self.bump();
                    let mut args = Vec::new();
                    if *self.peek() != Tok::RParen {
                        loop {
                            args.push(self.expr()?);
                            if *self.peek() == Tok::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    let close = self.pos();
                    self.expect(Tok::RParen, "',' or ')'")?;
                    if args.len() != nargs {
                        return Err(CalcError::at(
                            pos,
                            format!(
                                "{f} takes {nargs} argument{} but got {} (the call ends at position {})",
                                if nargs == 1 { "" } else { "s" },
                                args.len(),
                                close + 1
                            ),
                        ));
                    }
                    return Ok(Expr { node: Node::Call(f, args), pos });
                }
                let node = match name.as_str() {
                    "x" => Node::Coord(0),
                    "y" => Node::Coord(1),
                    "z" => Node::Coord(2),
                    _ => Node::Array(name),
                };
                Ok(Expr { node, pos })
            }
            other => Err(CalcError::at(pos, format!("expected a value, found {}", other.describe()))),
        }
    }
}

fn parse(src: &str) -> Result<Expr, CalcError> {
    let toks = lex(src)?;
    if toks.len() > MAX_TOKENS {
        return Err(CalcError::at(toks[MAX_TOKENS].pos, format!("the expression is longer than {MAX_TOKENS} tokens")));
    }
    let mut p = Parser { toks, i: 0, depth: 0 };
    if *p.peek() == Tok::End {
        return Err(CalcError::at(0, "the expression is empty"));
    }
    let e = p.expr()?;
    if *p.peek() != Tok::End {
        return Err(CalcError::at(p.pos(), format!("unexpected {}", p.peek().describe())));
    }
    Ok(e)
}

// ---------------------------------------------------------------------------------------------------------------
// Evaluation

enum Val {
    S(Vec<f64>),
    V(Vec<[f64; 3]>),
}

impl Val {
    fn kind(&self) -> &'static str {
        match self {
            Val::S(_) => "a scalar",
            Val::V(_) => "a vector",
        }
    }
}

struct Ctx<'a> {
    n: usize,
    loc: ScalarLocation,
    coords: Vec<[f64; 3]>,
    /// Array name to (components, values at the evaluation location).
    arrays: HashMap<String, (usize, Vec<f32>)>,
    /// The point-located view that derivative arguments are evaluated in, when this context is per cell and the
    /// expression differentiates. A point context is its own view.
    points: Option<Box<Ctx<'a>>>,
    geo: &'a Geo<'a>,
}

/// The mesh, for the derivative functions, with the per-tetrahedron inverse edge matrices computed on first use.
struct Geo<'a> {
    topo: &'a Topo<'a>,
    inv: OnceCell<Vec<Option<DMat3>>>,
}

impl Geo<'_> {
    fn inverse_edges(&self) -> &[Option<DMat3>] {
        self.inv.get_or_init(|| vector::inverse_edges(self.topo.positions, self.topo.conn))
    }
}

fn scalar_arg(v: Val, f: &str, pos: usize) -> Result<Vec<f64>, CalcError> {
    match v {
        Val::S(s) => Ok(s),
        Val::V(_) => {
            Err(CalcError::at(pos, format!("{f} needs a scalar argument, not a vector (use mag for a length)")))
        }
    }
}

fn vector_arg(v: Val, f: &str, pos: usize) -> Result<Vec<[f64; 3]>, CalcError> {
    match v {
        Val::V(s) => Ok(s),
        Val::S(_) => Err(CalcError::at(pos, format!("{f} needs a vector argument, not a scalar"))),
    }
}

fn eval(e: &Expr, cx: &Ctx<'_>) -> Result<Val, CalcError> {
    match &e.node {
        Node::Num(n) => Ok(Val::S(vec![*n; cx.n])),
        Node::Coord(k) => Ok(Val::S(cx.coords.iter().map(|c| c[*k]).collect())),
        Node::Array(name) => {
            let (comps, vals) = &cx.arrays[name];
            Ok(if *comps == 1 {
                Val::S(vals.iter().map(|v| f64::from(*v)).collect())
            } else {
                Val::V(
                    vals.as_chunks::<3>()
                        .0
                        .iter()
                        .map(|t| [f64::from(t[0]), f64::from(t[1]), f64::from(t[2])])
                        .collect(),
                )
            })
        }
        Node::Neg(a) => Ok(match eval(a, cx)? {
            Val::S(s) => Val::S(s.into_iter().map(|v| -v).collect()),
            Val::V(v) => Val::V(v.into_iter().map(|t| [-t[0], -t[1], -t[2]]).collect()),
        }),
        Node::Comp(a, k) => match eval(a, cx)? {
            Val::V(v) => Ok(Val::S(v.into_iter().map(|t| t[*k]).collect())),
            Val::S(_) => Err(CalcError::at(e.pos, "a scalar has no components")),
        },
        Node::Bin(op, a, b) => {
            let (l, r) = (eval(a, cx)?, eval(b, cx)?);
            let bad = |what: &str| CalcError::at(e.pos, format!("cannot {what} ({} and {})", l.kind(), r.kind()));
            match (op, &l, &r) {
                ('+' | '-' | '*' | '/' | '^', Val::S(x), Val::S(y)) => {
                    let f: fn(f64, f64) -> f64 = match op {
                        '+' => |a, b| a + b,
                        '-' => |a, b| a - b,
                        '*' => |a, b| a * b,
                        '/' => |a, b| a / b,
                        _ => f64::powf,
                    };
                    Ok(Val::S(x.iter().zip(y).map(|(a, b)| f(*a, *b)).collect()))
                }
                ('+' | '-', Val::V(x), Val::V(y)) => {
                    let s = if *op == '+' { 1.0 } else { -1.0 };
                    Ok(Val::V(
                        x.iter().zip(y).map(|(a, b)| [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]).collect(),
                    ))
                }
                ('*', Val::S(x), Val::V(y)) => {
                    Ok(Val::V(x.iter().zip(y).map(|(s, v)| [s * v[0], s * v[1], s * v[2]]).collect()))
                }
                ('*', Val::V(x), Val::S(y)) => {
                    Ok(Val::V(x.iter().zip(y).map(|(v, s)| [s * v[0], s * v[1], s * v[2]]).collect()))
                }
                ('/', Val::V(x), Val::S(y)) => {
                    Ok(Val::V(x.iter().zip(y).map(|(v, s)| [v[0] / s, v[1] / s, v[2] / s]).collect()))
                }
                ('*', Val::V(_), Val::V(_)) => {
                    Err(CalcError::at(e.pos, "cannot multiply two vectors (use dot or cross)"))
                }
                ('+', ..) => Err(bad("add")),
                ('-', ..) => Err(bad("subtract")),
                ('/', ..) => Err(bad("divide")),
                _ => Err(CalcError::at(e.pos, format!("'^' needs two scalars ({} and {})", l.kind(), r.kind()))),
            }
        }
        Node::Call(f, args) if DERIVATIVES.contains(f) => eval_derivative(f, e.pos, &args[0], cx),
        Node::Call(f, args) => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push((eval(a, cx)?, a.pos));
            }
            let mut it = vals.into_iter();
            let (a, ap) = it.next().expect("argument count is checked by the parser");
            let unary = |a: Val, g: fn(f64) -> f64| -> Result<Val, CalcError> {
                Ok(Val::S(scalar_arg(a, f, ap)?.into_iter().map(g).collect()))
            };
            match *f {
                "sqrt" => unary(a, f64::sqrt),
                "abs" => unary(a, f64::abs),
                "sin" => unary(a, f64::sin),
                "cos" => unary(a, f64::cos),
                "tan" => unary(a, f64::tan),
                "exp" => unary(a, f64::exp),
                "log" => unary(a, f64::ln),
                "mag" => Ok(Val::S(match a {
                    Val::S(s) => s.into_iter().map(f64::abs).collect(),
                    Val::V(v) => v.into_iter().map(|t| (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()).collect(),
                })),
                "min" | "max" | "pow" => {
                    let (b, bp) = it.next().expect("argument count is checked by the parser");
                    let x = scalar_arg(a, f, ap)?;
                    let y = scalar_arg(b, f, bp)?;
                    let g: fn(f64, f64) -> f64 = match *f {
                        "min" => f64::min,
                        "max" => f64::max,
                        _ => f64::powf,
                    };
                    Ok(Val::S(x.iter().zip(&y).map(|(a, b)| g(*a, *b)).collect()))
                }
                "dot" | "cross" => {
                    let (b, bp) = it.next().expect("argument count is checked by the parser");
                    let x = vector_arg(a, f, ap)?;
                    let y = vector_arg(b, f, bp)?;
                    Ok(if *f == "dot" {
                        Val::S(x.iter().zip(&y).map(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).collect())
                    } else {
                        Val::V(
                            x.iter()
                                .zip(&y)
                                .map(|(a, b)| {
                                    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
                                })
                                .collect(),
                        )
                    })
                }
                "vec" => {
                    let (b, bp) = it.next().expect("argument count is checked by the parser");
                    let (c, cp) = it.next().expect("argument count is checked by the parser");
                    let x = scalar_arg(a, f, ap)?;
                    let y = scalar_arg(b, f, bp)?;
                    let z = scalar_arg(c, f, cp)?;
                    Ok(Val::V((0..cx.n).map(|i| [x[i], y[i], z[i]]).collect()))
                }
                _ => Err(CalcError::at(e.pos, format!("unknown function '{f}'"))),
            }
        }
    }
}

/// A derivative function: evaluate the argument at the points, take the per-tetrahedron gradient and bring the result
/// to the context's location. Errors point at the function name (`pos`).
fn eval_derivative(f: &str, pos: usize, arg: &Expr, cx: &Ctx<'_>) -> Result<Val, CalcError> {
    let pcx = match cx.loc {
        ScalarLocation::Point => cx,
        ScalarLocation::Cell => cx.points.as_deref().expect("a point view is built when the expression differentiates"),
    };
    let geo = cx.geo;
    let Topo { conn, groups, positions, .. } = *geo.topo;
    let npts = positions.len();
    // Per-tetrahedron gradients of `comps` components, brought to the context's location (NaN where undefined).
    let at_location = |comps: usize, vals: &[f64]| -> Vec<f64> {
        let (g, valid) = vector::tet_gradients(conn, geo.inverse_edges(), comps, vals);
        match cx.loc {
            ScalarLocation::Cell => g,
            ScalarLocation::Point => {
                let k = 3 * comps;
                let (mut avg, cnt) = vector::cells_to_points_f64(conn, 4, groups, npts, k, &g, Some(&valid));
                for (i, v) in avg.iter_mut().enumerate() {
                    if cnt[i / k] == 0 {
                        *v = f64::NAN;
                    }
                }
                avg
            }
        }
    };
    match (f, eval(arg, pcx)?) {
        ("grad", Val::S(s)) => {
            Ok(Val::V(at_location(1, &s).as_chunks::<3>().0.iter().map(|g| [g[0], g[1], g[2]]).collect()))
        }
        ("grad", Val::V(_)) => Err(CalcError::at(
            pos,
            "grad of a vector is a 3x3 tensor, which the calculator has no value for; use div, curl, Q, lambda2 or \
             helicity, or the gradient of one component such as grad(U.x)",
        )),
        (_, Val::S(_)) => Err(CalcError::at(pos, format!("{f} needs a vector argument, not a scalar"))),
        (_, Val::V(v)) => {
            let flat: Vec<f64> = v.iter().flatten().copied().collect();
            let jac = at_location(3, &flat);
            let mats = jac.as_chunks::<9>().0.iter().map(|m| vector::mat(m));
            Ok(match f {
                "div" => Val::S(mats.map(|j| vector::div(&j)).collect()),
                "curl" => Val::V(mats.map(|j| vector::curl(&j)).collect()),
                "Q" => Val::S(mats.map(|j| vector::q_criterion(&j)).collect()),
                "lambda2" => Val::S(mats.map(|j| vector::lambda2(&j)).collect()),
                _ => {
                    // helicity: the vector at the context's location (per cell: the mean of the corners).
                    let at: Vec<[f64; 3]> = match cx.loc {
                        ScalarLocation::Point => v,
                        ScalarLocation::Cell => conn
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|t| {
                                let mut s = [0.0; 3];
                                for &i in t {
                                    let q = v.get(i as usize).copied().unwrap_or([f64::NAN; 3]);
                                    for k in 0..3 {
                                        s[k] += q[k] / 4.0;
                                    }
                                }
                                s
                            })
                            .collect(),
                    };
                    Val::S(
                        mats.zip(at)
                            .map(|(j, u)| {
                                let w = vector::curl(&j);
                                u[0] * w[0] + u[1] * w[1] + u[2] * w[2]
                            })
                            .collect(),
                    )
                }
            })
        }
    }
}

/// The first derivative function call in the expression (leftmost), with its position.
fn first_derivative(e: &Expr) -> Option<(&'static str, usize)> {
    match &e.node {
        Node::Num(_) | Node::Coord(_) | Node::Array(_) => None,
        Node::Neg(a) | Node::Comp(a, _) => first_derivative(a),
        Node::Bin(_, a, b) => first_derivative(a).or_else(|| first_derivative(b)),
        Node::Call(f, args) => {
            if DERIVATIVES.contains(f) {
                Some((f, e.pos))
            } else {
                args.iter().find_map(first_derivative)
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Arrays, locations, entry points

enum RefKind {
    Array(String),
    Coord,
}

fn collect_refs(e: &Expr, out: &mut Vec<(RefKind, usize)>) {
    match &e.node {
        Node::Num(_) => {}
        Node::Coord(_) => out.push((RefKind::Coord, e.pos)),
        Node::Array(n) => out.push((RefKind::Array(n.clone()), e.pos)),
        Node::Neg(a) | Node::Comp(a, _) => collect_refs(a, out),
        Node::Bin(_, a, b) => {
            collect_refs(a, out);
            collect_refs(b, out);
        }
        Node::Call(_, args) => args.iter().for_each(|a| collect_refs(a, out)),
    }
}

fn loc_name(l: ScalarLocation) -> &'static str {
    match l {
        ScalarLocation::Point => "point",
        ScalarLocation::Cell => "cell",
    }
}

/// Mean of each cell's value over the cells touching a point (each source cell once, see `cells_to_points_f64`).
fn cells_to_points(
    conn: &[u32],
    stride: usize,
    groups: Option<&[u32]>,
    npts: usize,
    comps: usize,
    vals: &[f32],
) -> Vec<f32> {
    let vals: Vec<f64> = vals.iter().map(|v| f64::from(*v)).collect();
    let (avg, _) = vector::cells_to_points_f64(conn, stride, groups, npts, comps, &vals, None);
    avg.into_iter().map(|v| v as f32).collect()
}

/// Average a volume's cell array (`comps` per tetrahedron) to its points, each source cell once.
pub(crate) fn volume_cells_to_points(vol: &VolumeMesh, comps: usize, vals: &[f32]) -> Vec<f32> {
    let conn: Vec<u32> = vol.tets.iter().flatten().copied().collect();
    cells_to_points(&conn, 4, Some(&vol.source_cell), vol.positions.len(), comps, vals)
}

/// Mean of a cell's vertex values.
fn points_to_cells(conn: &[u32], stride: usize, comps: usize, vals: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(conn.len() / stride * comps);
    for cell in conn.chunks_exact(stride) {
        for c in 0..comps {
            let s: f64 =
                cell.iter().map(|&p| f64::from(vals.get(p as usize * comps + c).copied().unwrap_or(0.0))).sum();
            out.push((s / stride as f64) as f32);
        }
    }
    out
}

/// The mesh a calculation runs on: `conn` holds the cells' vertex indices, `stride` per cell.
struct Topo<'a> {
    positions: &'a [[f32; 3]],
    origin: [f64; 3],
    conn: &'a [u32],
    stride: usize,
    /// Optional source-cell id per cell (see [`VolumeMesh::source_cell`]).
    groups: Option<&'a [u32]>,
}

/// The shared implementation.
fn calculate_on(
    topo: Topo<'_>,
    scalars: &mut Vec<ScalarArray>,
    expression: &str,
    result_name: &str,
    location: Option<ScalarLocation>,
) -> Result<CalcInfo, CalcError> {
    if result_name.trim().is_empty() {
        return Err(CalcError::plain("result_name must not be empty"));
    }
    let ast = parse(expression)?;
    let derivative = first_derivative(&ast);
    if let (Some((f, pos)), false) = (derivative, topo.stride == 4) {
        return Err(CalcError::at(
            pos,
            format!(
                "{f} needs a volume (tetrahedra): derivatives are not defined on a surface mesh (no tangential \
                 gradient yet); run calculate on a volume"
            ),
        ));
    }
    let differentiates = derivative.is_some();
    let mut refs = Vec::new();
    collect_refs(&ast, &mut refs);
    let Topo { positions, origin, conn, stride, groups } = topo;
    let npts = positions.len();
    let ncells = conn.len() / stride;

    // Pick the source array for each name.
    let mut chosen: HashMap<String, usize> = HashMap::new();
    for (r, pos) in &refs {
        let RefKind::Array(name) = r else { continue };
        if chosen.contains_key(name) {
            continue;
        }
        let cands: Vec<usize> = scalars.iter().enumerate().filter(|(_, s)| s.name == *name).map(|(i, _)| i).collect();
        let pick = match (cands.len(), location) {
            (0, _) => {
                let names: Vec<&str> = scalars.iter().map(|s| s.name.as_str()).collect();
                let avail = if names.is_empty() {
                    "the target has no arrays".to_string()
                } else {
                    format!("available: {}", names.join(", "))
                };
                return Err(CalcError::at(*pos, format!("no array named '{name}' ({avail})")));
            }
            (1, _) => cands[0],
            (_, Some(l)) => cands.iter().copied().find(|&i| scalars[i].location == l).unwrap_or(cands[0]),
            (_, None) => {
                return Err(CalcError::at(
                    *pos,
                    format!("'{name}' exists as both point and cell data; set location to say which"),
                ));
            }
        };
        chosen.insert(name.clone(), pick);
    }

    // Evaluation location.
    let loc_of = |r: &RefKind| match r {
        RefKind::Coord => ScalarLocation::Point,
        RefKind::Array(n) => scalars[chosen[n]].location,
    };
    let eval_loc = match location {
        Some(l) => l,
        None => {
            let base = refs.first().map(|(r, _)| loc_of(r)).unwrap_or(ScalarLocation::Point);
            if let Some((r, pos)) = refs.iter().find(|(r, _)| loc_of(r) != base) {
                let what = |r: &RefKind| match r {
                    RefKind::Coord => "the coordinates are point data".to_string(),
                    RefKind::Array(n) => format!("'{n}' is {} data", loc_name(scalars[chosen[n]].location)),
                };
                return Err(CalcError::at(
                    *pos,
                    format!(
                        "the expression mixes point and cell data ({}, but {}); set location to point or cell",
                        what(&refs[0].0),
                        what(r)
                    ),
                ));
            }
            base
        }
    };
    let n = match eval_loc {
        ScalarLocation::Point => npts,
        ScalarLocation::Cell => ncells,
    };

    // Check the arrays.
    for (name, &idx) in &chosen {
        let a = &scalars[idx];
        let comps = a.components.max(1) as usize;
        let pos = refs.iter().find(|(r, _)| matches!(r, RefKind::Array(m) if m == name)).map_or(0, |r| r.1);
        if comps != 1 && comps != 3 {
            return Err(CalcError::at(
                pos,
                format!("array '{name}' has {comps} components; only scalars and 3-vectors are supported"),
            ));
        }
        let src_n = match a.location {
            ScalarLocation::Point => npts,
            ScalarLocation::Cell => ncells,
        };
        if a.values.len() != src_n * comps {
            return Err(CalcError::at(
                pos,
                format!(
                    "array '{name}' has {} values but {} {} tuples of {comps} were expected",
                    a.values.len(),
                    src_n,
                    loc_name(a.location)
                ),
            ));
        }
    }

    // The arrays and coordinates at a location (coordinates at cells are centroids).
    let uses_coords = refs.iter().any(|(r, _)| matches!(r, RefKind::Coord));
    let arrays_at = |loc: ScalarLocation| -> HashMap<String, (usize, Vec<f32>)> {
        chosen
            .iter()
            .map(|(name, &idx)| {
                let a = &scalars[idx];
                let comps = a.components.max(1) as usize;
                let vals = match (a.location, loc) {
                    (ScalarLocation::Point, ScalarLocation::Cell) => points_to_cells(conn, stride, comps, &a.values),
                    (ScalarLocation::Cell, ScalarLocation::Point) => {
                        cells_to_points(conn, stride, groups, npts, comps, &a.values)
                    }
                    _ => a.values.clone(),
                };
                (name.clone(), (comps, vals))
            })
            .collect()
    };
    let world = |p: [f32; 3]| [origin[0] + f64::from(p[0]), origin[1] + f64::from(p[1]), origin[2] + f64::from(p[2])];
    let coords_at = |loc: ScalarLocation| -> Vec<[f64; 3]> {
        if !uses_coords {
            Vec::new()
        } else if loc == ScalarLocation::Point {
            positions.iter().map(|p| world(*p)).collect()
        } else {
            conn.chunks_exact(stride)
                .map(|cell| {
                    let mut s = [0.0; 3];
                    for &p in cell {
                        let w = world(positions.get(p as usize).copied().unwrap_or([0.0; 3]));
                        for k in 0..3 {
                            s[k] += w[k];
                        }
                    }
                    s.map(|v| v / stride as f64)
                })
                .collect()
        }
    };

    let geo = Geo { topo: &topo, inv: OnceCell::new() };
    let points = (differentiates && eval_loc == ScalarLocation::Cell).then(|| {
        Box::new(Ctx {
            n: npts,
            loc: ScalarLocation::Point,
            coords: coords_at(ScalarLocation::Point),
            arrays: arrays_at(ScalarLocation::Point),
            points: None,
            geo: &geo,
        })
    });
    let cx = Ctx { n, loc: eval_loc, coords: coords_at(eval_loc), arrays: arrays_at(eval_loc), points, geo: &geo };
    let val = eval(&ast, &cx)?;
    let (components, values): (u32, Vec<f32>) = match val {
        Val::S(s) => (1, s.into_iter().map(|v| v as f32).collect()),
        Val::V(v) => (3, v.into_iter().flat_map(|t| t.map(|c| c as f32)).collect()),
    };
    let arr = ScalarArray { name: result_name.to_string(), location: eval_loc, components, values, units: None };
    let range = arr.range(None);
    match scalars.iter_mut().find(|s| s.name == result_name && s.location == eval_loc) {
        Some(existing) => *existing = arr,
        None => scalars.push(arr),
    }
    Ok(CalcInfo { name: result_name.to_string(), location: eval_loc, components, count: n, range })
}

/// Evaluate `expression` on a surface mesh (cells are its triangles) and add the result to `mesh.scalars`. A result
/// with the same name and location replaces the old array.
pub fn calculate_mesh(
    mesh: &mut MeshData,
    expression: &str,
    result_name: &str,
    location: Option<ScalarLocation>,
) -> Result<CalcInfo, CalcError> {
    let whole = mesh.indices.len() / 3 * 3;
    calculate_on(
        Topo { positions: &mesh.positions, origin: mesh.origin, conn: &mesh.indices[..whole], stride: 3, groups: None },
        &mut mesh.scalars,
        expression,
        result_name,
        location,
    )
}

/// Evaluate `expression` on a volume (cells are its tetrahedra) and add the result to `vol.scalars`.
pub fn calculate_volume(
    vol: &mut VolumeMesh,
    expression: &str,
    result_name: &str,
    location: Option<ScalarLocation>,
) -> Result<CalcInfo, CalcError> {
    let conn: Vec<u32> = vol.tets.iter().flatten().copied().collect();
    calculate_on(
        Topo { positions: &vol.positions, origin: vol.origin, conn: &conn, stride: 4, groups: Some(&vol.source_cell) },
        &mut vol.scalars,
        expression,
        result_name,
        location,
    )
}

#[cfg(test)]
#[path = "calc_tests.rs"]
mod tests;
