//! Algebra declarations: the text format shared by the `algebra!` macro and the regeneration tool.
//!
//! ```text
//! algebra pga2d "Plane-based geometric algebra of the Euclidean plane";
//! basis e0 = 0, e1 = 1, e2 = 1;
//! kind Scalar = [1] "A scalar.";
//! kind Line = [e1, e2, e0] "A line `a x + b y + c = 0`.";
//! kind Point = [e20, e01, e12];
//! versor Motor = [1, e12, e20, e01];
//! alias Twist = Point;
//! ```
//!
//! * `basis` lists the basis vectors (named `e` plus one character) and their squares.
//! * `metric ea eb = v;` sets an off-diagonal metric entry (both `ea.eb` and `eb.ea`), which
//!   is how null bases such as CGA's `eo`, `ei` are declared.
//! * `kind` declares a typed subspace with its blade layout; `versor` does the same and also
//!   generates the fused sandwich kernels with it as the versor.
//! * `alias` declares a type alias for an existing kind.
//! * `subalgebra vga3d;` names a standard algebra whose generators are among this one's, with
//!   the same inner products; `subalgebra vga3d as [ex, ey, ez];` where they go by other names
//!   here, listed in the standard algebra's order. Its values then include into this
//!   algebra's kinds (`FromSubalgebra`, ADR-057; `crate::emit_incl`).
//!
//! The format is designed to survive Rust tokenization, so the proc macro can pass its input
//! through `TokenStream::to_string()`.

use crate::algebra::{Algebra, AlgebraError};
use crate::table::Layout;

/// A declared kind.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // four independent properties of a declaration
pub struct KindSpec {
    /// Type name.
    pub name: String,
    /// Blade names as written.
    pub blades: Vec<String>,
    /// Parsed layout.
    pub layout: Layout,
    /// Whether sandwich kernels are generated with this kind as the versor.
    pub versor: bool,
    /// Whether operations may take this kind as their result type. False for a `part`: a
    /// kind reached only by name (casts, constructors, slots), so declaring it changes no
    /// existing result type (a PGA2D translator's log stays a `Point`, not a `Direction`).
    pub result: bool,
    /// Documentation.
    pub doc: String,
    /// Whether the kind's values are intrinsic by default (ADR-051): its constructors make them
    /// so, as PGA's points are. Declared with `intrinsic` after the blade list.
    pub intrinsic: bool,
    /// Whether products and sandwiches take the kind as an operand. False for a `slot`: a part
    /// for slots, maps and forms, casts and binding only (and its unary operations), whose
    /// products go through a cast to a kind holding it, so that declaring it costs no product
    /// tables (ADR-054, amended).
    pub operand: bool,
}

impl KindSpec {
    /// Whether the WGSL modules take the kind: at most [`crate::emit::WGSL_MAX`] coefficients.
    pub fn fits_wgsl(&self) -> bool {
        self.layout.len() <= crate::emit::WGSL_MAX
    }
}

/// A declared type alias of a kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alias {
    /// The alias.
    pub name: String,
    /// The kind it names.
    pub kind: String,
    /// The orientation: `Some(true)` for an intrinsic alias, `Some(false)` extrinsic, `None` the
    /// kind's own default (ADR-051).
    pub orientation: Option<bool>,
}

impl Alias {
    /// The name of the orientation type the alias fixes ([`orientation_name`]), if it fixes one.
    pub fn orientation_name(&self) -> Option<&'static str> {
        self.orientation.map(orientation_name)
    }
}

/// A standard algebra this one holds, declared by `subalgebra` (ADR-057 for a declared algebra):
/// its values include into this algebra's kinds by generator names (`gax::FromSubalgebra`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subalgebra {
    /// The standard algebra's module name (`vga3d`).
    pub name: String,
    /// For each of its generators, in its own order, the suffix of this algebra's generator
    /// that it is: its own name, or the one given by `as [..]`.
    pub generators: Vec<char>,
}

/// The name of the orientation type of `intrinsic` (or extrinsic) values: `Intrinsic` or
/// `Extrinsic` (ADR-051).
pub fn orientation_name(intrinsic: bool) -> &'static str {
    if intrinsic { "Intrinsic" } else { "Extrinsic" }
}

/// A parsed algebra declaration.
#[derive(Clone, Debug)]
pub struct AlgebraSpec {
    /// Module name.
    pub name: String,
    /// Documentation.
    pub doc: String,
    /// The algebra.
    pub algebra: Algebra,
    /// Declared kinds, in order.
    pub kinds: Vec<KindSpec>,
    /// Type aliases, in order.
    pub aliases: Vec<Alias>,
    /// `matrix inverse;`: the inverses without a closed form go by LU through the matrix
    /// representation where the algebra has one, instead of Shirokov's method (ADR-061).
    pub matrix_inverse: bool,
    /// `matrix products;`: which geometric products go through the matrix representation
    /// (ADR-062).
    pub matrix_products: MatrixProducts,
    /// `schemes;`: which coefficient types take a scheme of fewer multiplications for the
    /// products that have one (ADR-065).
    pub schemes: Schemes,
    /// `adjoint kernels;`: a product or a sandwich called on tape values is one entry of the
    /// tape, with a generated adjoint (ADR-070, an experiment).
    pub adjoint_kernels: bool,
    /// `subalgebra vga3d;`: the standard algebras whose values include into this one's kinds.
    pub subalgebras: Vec<Subalgebra>,
}

/// Which coefficient types take a scheme of fewer multiplications, for the products of an
/// algebra that have one (ADR-065, `crate::schemes`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schemes {
    /// None: every product is its table of terms.
    #[default]
    Off,
    /// `schemes;`: the types whose multiplication is dear (`Coef::MUL_COST`), for the
    /// quaternions and the dual quaternions.
    ByCost,
    /// `schemes always;`: every type. For the tests and for the benchmark.
    Always,
}

/// Which geometric products of an algebra go through its matrix representation (ADR-062).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatrixProducts {
    /// None: every product is its table of terms.
    #[default]
    Off,
    /// `matrix products;`: those whose table costs more than the matrices do, by the measured
    /// rule of `emit_matrix`.
    Measured,
    /// `matrix products always;`: every one the representation holds, whatever its size. For
    /// the tests and for the benchmark that the rule comes from.
    Always,
}

/// A kind as declared, before the algebra exists to parse its blades.
#[allow(clippy::struct_excessive_bools)] // as `KindSpec`
struct RawKind {
    name: String,
    blades: Vec<String>,
    versor: bool,
    result: bool,
    operand: bool,
    intrinsic: bool,
    doc: String,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Str(String),
    Punct(char),
}

fn tokenize(src: &str) -> Result<Vec<Tok>, AlgebraError> {
    let mut out = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '"' {
            let mut s = String::new();
            i += 1;
            loop {
                match chars.get(i) {
                    None => return Err(AlgebraError("unterminated string".into())),
                    Some('"') => {
                        i += 1;
                        break;
                    }
                    Some('\\') => {
                        match chars.get(i + 1) {
                            Some('n') => s.push('\n'),
                            Some(&e) => s.push(e),
                            None => return Err(AlgebraError("unterminated string".into())),
                        }
                        i += 2;
                    }
                    Some(&ch) => {
                        s.push(ch);
                        i += 1;
                    }
                }
            }
            out.push(Tok::Str(s));
        } else if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let text: String = chars[start..i].iter().collect();
            let v = text
                .parse::<i64>()
                .map_err(|_| AlgebraError(format!("bad number {text:?}")))?;
            out.push(Tok::Int(v));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Tok::Ident(chars[start..i].iter().collect()));
        } else if "[]=;,-".contains(c) {
            out.push(Tok::Punct(c));
            i += 1;
        } else {
            return Err(AlgebraError(format!("unexpected character {c:?}")));
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }
    fn expect_punct(&mut self, c: char) -> Result<(), AlgebraError> {
        match self.next() {
            Some(Tok::Punct(p)) if p == c => Ok(()),
            other => Err(AlgebraError(format!("expected `{c}`, found {other:?}"))),
        }
    }
    fn ident(&mut self) -> Result<String, AlgebraError> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(AlgebraError(format!("expected a name, found {other:?}"))),
        }
    }
    fn int(&mut self) -> Result<i64, AlgebraError> {
        let neg = if self.peek() == Some(&Tok::Punct('-')) {
            self.pos += 1;
            true
        } else {
            false
        };
        match self.next() {
            Some(Tok::Int(v)) => Ok(if neg { -v } else { v }),
            other => Err(AlgebraError(format!(
                "expected an integer, found {other:?}"
            ))),
        }
    }
    /// Whether the next token is the name `word`, consumed if so.
    fn eat_ident(&mut self, word: &str) -> bool {
        let found = matches!(self.peek(), Some(Tok::Ident(w)) if w == word);
        if found {
            self.pos += 1;
        }
        found
    }
    fn opt_str(&mut self) -> String {
        if let Some(Tok::Str(s)) = self.peek() {
            let s = s.clone();
            self.pos += 1;
            s
        } else {
            String::new()
        }
    }
    fn blade(&mut self) -> Result<String, AlgebraError> {
        match self.next() {
            Some(Tok::Int(1)) => Ok("1".into()),
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(AlgebraError(format!("expected a blade, found {other:?}"))),
        }
    }
}

fn is_type_name(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

impl AlgebraSpec {
    /// Parse a declaration.
    ///
    /// # Errors
    /// For any syntax error, unknown or duplicate names, reserved kind names, an invalid metric,
    /// or an invalid blade.
    #[allow(clippy::too_many_lines)]
    pub fn parse(src: &str) -> Result<AlgebraSpec, AlgebraError> {
        let mut p = Parser {
            toks: tokenize(src)?,
            pos: 0,
        };
        let mut name = None;
        let mut doc = String::new();
        let mut basis: Vec<(char, i64)> = Vec::new();
        let mut basis_declared = false;
        let mut off_diagonal: Vec<(char, char, i64)> = Vec::new();
        let mut raw_kinds: Vec<RawKind> = Vec::new();
        let mut aliases = Vec::new();
        let mut no_multivector = false;
        let mut matrix_inverse = false;
        let mut matrix_products = MatrixProducts::Off;
        let mut schemes = Schemes::Off;
        let mut adjoint_kernels = false;
        let mut raw_subalgebras: Vec<(String, Option<Vec<char>>)> = Vec::new();
        while let Some(tok) = p.next() {
            let Tok::Ident(word) = tok else {
                return Err(AlgebraError(format!(
                    "expected a declaration, found {tok:?}"
                )));
            };
            match word.as_str() {
                "algebra" => {
                    if name.is_some() {
                        return Err(AlgebraError("duplicate `algebra` declaration".into()));
                    }
                    name = Some(p.ident()?);
                    doc = p.opt_str();
                    p.expect_punct(';')?;
                }
                "basis" => {
                    if basis_declared {
                        return Err(AlgebraError("duplicate `basis` declaration".into()));
                    }
                    basis_declared = true;
                    // `basis;`: no vectors, the algebra of the scalars alone, Cl(0,0).
                    if p.peek() == Some(&Tok::Punct(';')) {
                        p.next();
                        continue;
                    }
                    loop {
                        let v = p.ident()?;
                        let suffix = basis_suffix(&v)?;
                        p.expect_punct('=')?;
                        let sq = p.int()?;
                        basis.push((suffix, sq));
                        match p.next() {
                            Some(Tok::Punct(',')) => {}
                            Some(Tok::Punct(';')) => break,
                            other => {
                                return Err(AlgebraError(format!(
                                    "expected `,` or `;`, found {other:?}"
                                )));
                            }
                        }
                    }
                }
                "metric" => {
                    let a = basis_suffix(&p.ident()?)?;
                    let b = basis_suffix(&p.ident()?)?;
                    p.expect_punct('=')?;
                    let v = p.int()?;
                    p.expect_punct(';')?;
                    off_diagonal.push((a, b, v));
                }
                "kind" | "versor" | "part" | "slot" => {
                    let kname = p.ident()?;
                    if !is_type_name(&kname) {
                        return Err(AlgebraError(format!(
                            "kind name {kname:?} must start with an uppercase letter"
                        )));
                    }
                    if crate::emit::RESERVED.contains(&kname.as_str()) {
                        return Err(AlgebraError(format!(
                            "kind name {kname:?} is reserved by gax"
                        )));
                    }
                    p.expect_punct('=')?;
                    p.expect_punct('[')?;
                    let mut blades = vec![p.blade()?];
                    loop {
                        match p.next() {
                            Some(Tok::Punct(',')) => blades.push(p.blade()?),
                            Some(Tok::Punct(']')) => break,
                            other => {
                                return Err(AlgebraError(format!(
                                    "expected `,` or `]`, found {other:?}"
                                )));
                            }
                        }
                    }
                    let intrinsic = p.eat_ident("intrinsic");
                    let doc = p.opt_str();
                    p.expect_punct(';')?;
                    raw_kinds.push(RawKind {
                        name: kname,
                        blades,
                        versor: word == "versor",
                        result: word != "part" && word != "slot",
                        operand: word != "slot",
                        intrinsic,
                        doc,
                    });
                }
                "alias" => {
                    let name = p.ident()?;
                    p.expect_punct('=')?;
                    let kind = p.ident()?;
                    let orientation = if p.eat_ident("intrinsic") {
                        Some(true)
                    } else if p.eat_ident("extrinsic") {
                        Some(false)
                    } else {
                        None
                    };
                    p.expect_punct(';')?;
                    aliases.push(Alias {
                        name,
                        kind,
                        orientation,
                    });
                }
                // `no Multivector;`: no full kind is added (ADR-022, amended 2026-11-01).
                "no" => {
                    let what = p.ident()?;
                    if what != "Multivector" {
                        return Err(AlgebraError(format!(
                            "`no {what}`: only `no Multivector;` is known"
                        )));
                    }
                    p.expect_punct(';')?;
                    no_multivector = true;
                }
                // `matrix inverse;`, `matrix products;`, `matrix products always;`: what goes
                // through the matrix representation (ADR-061, ADR-062).
                "matrix" => {
                    let what = p.ident()?;
                    match what.as_str() {
                        "inverse" => matrix_inverse = true,
                        "products" => {
                            matrix_products = if p.eat_ident("always") {
                                MatrixProducts::Always
                            } else {
                                MatrixProducts::Measured
                            };
                        }
                        _ => {
                            return Err(AlgebraError(format!(
                                "`matrix {what}`: `matrix inverse;`, `matrix products;` and \
                                 `matrix products always;` are known"
                            )));
                        }
                    }
                    p.expect_punct(';')?;
                }
                // `schemes;`, `schemes always;`: products of fewer multiplications (ADR-065).
                "schemes" => {
                    schemes = if p.eat_ident("always") {
                        Schemes::Always
                    } else {
                        Schemes::ByCost
                    };
                    p.expect_punct(';')?;
                }
                // `adjoint kernels;`: one tape entry per kernel call (ADR-070).
                "adjoint" => {
                    if !p.eat_ident("kernels") {
                        return Err(AlgebraError(
                            "`adjoint`: only `adjoint kernels;` is known".into(),
                        ));
                    }
                    p.expect_punct(';')?;
                    adjoint_kernels = true;
                }
                // `subalgebra vga3d;`, `subalgebra vga3d as [ex, ey, ez];`: a standard algebra
                // whose generators are among this one's, by name or as listed (ADR-057).
                "subalgebra" => {
                    let name = p.ident()?;
                    let mut generators = None;
                    if p.eat_ident("as") {
                        p.expect_punct('[')?;
                        let mut list = Vec::new();
                        loop {
                            list.push(basis_suffix(&p.ident()?)?);
                            match p.next() {
                                Some(Tok::Punct(',')) => {}
                                Some(Tok::Punct(']')) => break,
                                other => {
                                    return Err(AlgebraError(format!(
                                        "expected `,` or `]`, found {other:?}"
                                    )));
                                }
                            }
                        }
                        generators = Some(list);
                    }
                    p.expect_punct(';')?;
                    if raw_subalgebras.iter().any(|(n, _)| *n == name) {
                        return Err(AlgebraError(format!("duplicate `subalgebra {name}`")));
                    }
                    raw_subalgebras.push((name, generators));
                }
                other => return Err(AlgebraError(format!("unknown declaration `{other}`"))),
            }
        }
        let name = name.ok_or_else(|| AlgebraError("missing `algebra` declaration".into()))?;
        if !basis_declared {
            return Err(AlgebraError("missing `basis` declaration".into()));
        }
        let n = basis.len();
        let names: String = basis.iter().map(|b| b.0).collect();
        let mut metric = vec![vec![0i64; n]; n];
        for (i, &(_, sq)) in basis.iter().enumerate() {
            metric[i][i] = sq;
        }
        for (a, b, v) in off_diagonal {
            let ia = basis
                .iter()
                .position(|x| x.0 == a)
                .ok_or_else(|| AlgebraError(format!("metric: unknown e{a}")))?;
            let ib = basis
                .iter()
                .position(|x| x.0 == b)
                .ok_or_else(|| AlgebraError(format!("metric: unknown e{b}")))?;
            if ia == ib {
                return Err(AlgebraError(
                    "metric: use `basis` for diagonal entries".into(),
                ));
            }
            metric[ia][ib] = v;
            metric[ib][ia] = v;
        }
        let algebra = Algebra::new(&names, metric)?;
        let mut kinds: Vec<KindSpec> = Vec::new();
        for raw in raw_kinds {
            if kinds.iter().any(|k| k.name == raw.name) {
                return Err(AlgebraError(format!("duplicate kind {}", raw.name)));
            }
            let refs: Vec<&str> = raw.blades.iter().map(String::as_str).collect();
            let layout = Layout::parse(&algebra, &refs)?;
            kinds.push(KindSpec {
                name: raw.name,
                blades: raw.blades,
                layout,
                versor: raw.versor,
                result: raw.result,
                operand: raw.operand,
                doc: raw.doc,
                intrinsic: raw.intrinsic,
            });
        }
        // Every algebra has a scalar kind and a kind holding every blade; add them (in the
        // canonical blade order: by grade, then by index) when the declaration does not.
        if !kinds.iter().any(|k| k.layout.blades == [(0, 1)]) {
            if kinds.iter().any(|k| k.name == "Scalar") {
                return Err(AlgebraError(
                    "a kind named `Scalar` must be the scalar kind `[1]`".into(),
                ));
            }
            kinds.insert(
                0,
                KindSpec {
                    name: "Scalar".into(),
                    blades: vec!["1".into()],
                    layout: Layout {
                        blades: vec![(0, 1)],
                    },
                    versor: false,
                    result: true,
                    operand: true,
                    doc: "A scalar.".into(),
                    intrinsic: false,
                },
            );
        }
        // A full kind, so that every product, dual and inverse has a kind to land in, unless
        // the declaration opts out (a large algebra whose products all close in its kinds):
        // then an operation whose result no declared kind holds is not generated.
        let full = algebra.blade_count();
        // Coefficients are indexed in 16 bits in the tables of the large products.
        if let Some(k) = kinds.iter().find(|k| k.layout.len() > 1 << 16) {
            return Err(AlgebraError(format!(
                "kind {} has {} coefficients, over the 65536 a kind can hold",
                k.name,
                k.layout.len()
            )));
        }
        if !no_multivector && !kinds.iter().any(|k| k.layout.len() == full) {
            if kinds.iter().any(|k| k.name == "Multivector") {
                return Err(AlgebraError(
                    "a kind named `Multivector` must contain every blade".into(),
                ));
            }
            // Nothing dense is added implicitly above 9D (ADR-060): the full kind's product
            // with itself is over the budget of the product kernels.
            if algebra.dim() > crate::emit::IMPLICIT_FULL_MAX_DIM {
                return Err(AlgebraError(format!(
                    "a {}D algebra's `Multivector` has {full} coefficients and a product of {} \
                     pairs of them, over the budget of {} terms (the full product of a 9D \
                     algebra), so none is added: declare `no Multivector;` and the kinds you \
                     compute with (vectors, bivectors, and what their products close over)",
                    algebra.dim(),
                    full as u128 * full as u128,
                    crate::emit::TERMS_MAX
                )));
            }
            let mut masks: Vec<u32> = (0..full as u32).collect();
            masks.sort_by_key(|m| (m.count_ones(), *m));
            kinds.push(KindSpec {
                name: "Multivector".into(),
                blades: masks.iter().map(|&m| algebra.blade_name(m)).collect(),
                layout: Layout {
                    blades: masks.iter().map(|&m| (m, 1)).collect(),
                },
                versor: false,
                result: true,
                operand: true,
                doc: "A general multivector, blades by grade then index.".into(),
                intrinsic: false,
            });
        }
        for Alias {
            name: a, kind: k, ..
        } in &aliases
        {
            if !kinds.iter().any(|x| &x.name == k) {
                return Err(AlgebraError(format!(
                    "alias {a} refers to unknown kind {k}"
                )));
            }
            if kinds.iter().any(|x| &x.name == a) {
                return Err(AlgebraError(format!("alias {a} clashes with a kind")));
            }
        }
        let subalgebras = raw_subalgebras
            .into_iter()
            .map(|(name, generators)| subalgebra(&algebra, name, generators))
            .collect::<Result<_, _>>()?;
        Ok(AlgebraSpec {
            name,
            doc,
            algebra,
            kinds,
            aliases,
            matrix_inverse,
            matrix_products,
            schemes,
            adjoint_kernels,
            subalgebras,
        })
    }

    /// The scalar kind.
    pub fn scalar_kind(&self) -> &KindSpec {
        self.kinds
            .iter()
            .find(|k| k.layout.blades == [(0, 1)])
            .expect("validated")
    }

    /// The declared kind for a result with blades `support`: among the kinds containing it,
    /// one that adds no grade the support lacks if possible (a bivector stays a bivector
    /// kind even when a smaller even kind would hold it), then the smallest, then the first
    /// declared.
    pub fn kind_for_support(&self, support: &std::collections::BTreeSet<u32>) -> Option<&KindSpec> {
        let grades: std::collections::BTreeSet<u32> =
            support.iter().map(|m| m.count_ones()).collect();
        self.kinds
            .iter()
            .filter(|k| k.result && support.is_subset(&k.layout.support()))
            .min_by_key(|k| (!k.layout.grades().is_subset(&grades), k.layout.len()))
    }
}

impl AlgebraSpec {
    /// The smallest declared kind holding `support`, parts included.
    pub fn kind_or_part_for_support(
        &self,
        support: &std::collections::BTreeSet<u32>,
    ) -> Option<&KindSpec> {
        let grades: std::collections::BTreeSet<u32> =
            support.iter().map(|m| m.count_ones()).collect();
        self.kinds
            .iter()
            .filter(|k| support.is_subset(&k.layout.support()))
            .min_by_key(|k| (!k.layout.grades().is_subset(&grades), k.layout.len()))
    }

    /// The result kind of an operation on `operands` whose result has the blades `support`:
    /// where every operand is a part or the scalar kind, and one is a part, the smallest kind
    /// holding it with the parts included, so that the products, sandwiches and unary
    /// operations of parts stay in a part where they close (a moved `Direction` is a
    /// `Direction`, a spin's commutator with an origin plane an `OriginPlane`; ADR-054,
    /// amended); otherwise [`kind_for_support`](Self::kind_for_support), as before parts
    /// existed, so that declaring a part changes no result of the other kinds. For a sandwich
    /// the operand is the passenger.
    pub fn result_kind(
        &self,
        support: &std::collections::BTreeSet<u32>,
        operands: &[&KindSpec],
    ) -> Option<&KindSpec> {
        let scalar = |k: &KindSpec| k.layout.blades.iter().all(|(m, _)| *m == 0);
        let parts =
            operands.iter().all(|k| !k.result || scalar(k)) && operands.iter().any(|k| !k.result);
        if parts {
            self.kind_or_part_for_support(support)
        } else {
            self.kind_for_support(support)
        }
    }
}

/// A `subalgebra` statement checked against the algebra that declares it: the standard
/// algebra exists, is smaller, and each of its generators is one of this algebra's (by its own
/// name, or as listed), with the same inner products.
fn subalgebra(
    algebra: &Algebra,
    name: String,
    generators: Option<Vec<char>>,
) -> Result<Subalgebra, AlgebraError> {
    let Some(standard) = crate::standard::spec(&name) else {
        let known: Vec<&str> = crate::standard::names().collect();
        return Err(AlgebraError(format!(
            "`subalgebra {name}`: not a standard algebra ({})",
            known.join(", ")
        )));
    };
    let own = standard.algebra.basis_suffixes();
    let generators = generators.unwrap_or_else(|| own.to_vec());
    if generators.len() != own.len() {
        return Err(AlgebraError(format!(
            "`subalgebra {name}`: {name} has {} generators, {} are listed",
            own.len(),
            generators.len()
        )));
    }
    crate::emit_incl::generator_indices(&standard.algebra, algebra, &generators)
        .map_err(|e| AlgebraError(format!("`subalgebra {name}`: {e}")))?;
    Ok(Subalgebra { name, generators })
}

fn basis_suffix(name: &str) -> Result<char, AlgebraError> {
    let mut chars = name.chars();
    match (chars.next(), chars.next(), chars.next()) {
        (Some('e'), Some(c), None) => Ok(c),
        _ => Err(AlgebraError(format!(
            "basis vector {name:?} must be named `e` followed by one character"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `no Multivector;` leaves the full kind out; without it, one is added.
    #[test]
    fn no_multivector_opts_out_of_the_full_kind() {
        let src = |opt: &str| {
            format!(
                r#"algebra r3 "r"; basis e1 = 1, e2 = 1, e3 = 1; {opt} kind Vector = [e1, e2, e3];"#
            )
        };
        let full = |s: &AlgebraSpec| s.kinds.iter().any(|k| k.layout.len() == 8);
        assert!(full(&AlgebraSpec::parse(&src("")).expect("parse")));
        assert!(!full(
            &AlgebraSpec::parse(&src("no Multivector;")).expect("parse")
        ));
        assert!(AlgebraSpec::parse(&src("no Vector;")).is_err());
    }

    /// The statements of the matrix representation.
    #[test]
    fn matrix_statements() {
        let src = |opt: &str| format!(r#"algebra r2 "r"; basis e1 = 1, e2 = 1; {opt}"#);
        let parse = |opt: &str| AlgebraSpec::parse(&src(opt));
        let plain = parse("").expect("parse");
        assert!(!plain.matrix_inverse && plain.matrix_products == MatrixProducts::Off);
        assert!(parse("matrix inverse;").expect("parse").matrix_inverse);
        assert_eq!(
            parse("matrix products;").expect("parse").matrix_products,
            MatrixProducts::Measured
        );
        let both = parse("matrix products always; matrix inverse;").expect("parse");
        assert!(both.matrix_inverse && both.matrix_products == MatrixProducts::Always);
        assert!(parse("matrix exponential;").is_err());
        assert!(parse("matrix products sometimes;").is_err());
        assert_eq!(plain.schemes, Schemes::Off);
        assert_eq!(parse("schemes;").expect("parse").schemes, Schemes::ByCost);
        assert_eq!(
            parse("schemes always;").expect("parse").schemes,
            Schemes::Always
        );
        assert!(parse("schemes never;").is_err());
        assert!(!plain.adjoint_kernels);
        assert!(parse("adjoint kernels;").expect("parse").adjoint_kernels);
        assert!(parse("adjoint;").is_err());
        assert!(parse("adjoint products;").is_err());
    }

    /// `subalgebra`: a standard algebra whose generators are among this one's, by their own
    /// names or as listed, with the same inner products.
    #[test]
    fn subalgebra_statements() {
        let parse = |basis: &str, opt: &str| {
            AlgebraSpec::parse(&format!(r#"algebra a "a"; basis {basis}; {opt}"#))
        };
        let r4 = "e1 = 1, e2 = 1, e3 = 1, e4 = 1";
        let r31 = "ex = 1, ey = 1, ez = 1, ew = -1";
        assert_eq!(parse(r4, "").expect("parse").subalgebras, Vec::new());
        // By name: each generator of vga3d is one of this algebra's.
        assert_eq!(
            parse(r4, "subalgebra vga3d;").expect("parse").subalgebras,
            [Subalgebra {
                name: "vga3d".into(),
                generators: vec!['1', '2', '3'],
            }]
        );
        // As listed, in the standard algebra's order; several statements.
        let both = parse(
            r31,
            "subalgebra vga3d as [ex, ey, ez]; subalgebra vga2d as [ez, ex];",
        )
        .expect("parse");
        assert_eq!(both.subalgebras[0].generators, ['x', 'y', 'z']);
        assert_eq!(both.subalgebras[1].generators, ['z', 'x']);
        // What is not an inclusion says why.
        let fails = |basis: &str, opt: &str, why: &str| {
            let e = parse(basis, opt).expect_err(opt).to_string();
            assert!(e.contains(why), "{opt}: {e}");
        };
        fails(r4, "subalgebra r3;", "not a standard algebra");
        fails(r31, "subalgebra vga3d;", "e1 is not a generator");
        fails(r31, "subalgebra vga3d as [ex, ey];", "2 are listed");
        fails(
            r31,
            "subalgebra vga3d as [ex, ey, ex];",
            "ex is named twice",
        );
        fails(
            r31,
            "subalgebra vga3d as [ex, ey, ew];",
            "e3 · e3 is 1 there",
        );
        fails(
            "e1 = 1, e2 = 1, e3 = 1",
            "subalgebra vga3d;",
            "does not hold",
        );
        fails(r4, "subalgebra vga3d; subalgebra vga3d;", "duplicate");
        fails(
            "e1 = 1, e2 = 1, e3 = 1, e4 = 1; metric e2 e4 = 1",
            "subalgebra vga3d;",
            "e2 · e4 is 1",
        );
        fails(r4, "subalgebra vga3d as [e1, e2, e3;", "expected");
        fails(r4, "subalgebra vga3d as e1;", "expected");
    }

    /// A `part` is never chosen as a result type, even where it is the smallest kind that fits.
    #[test]
    fn parts_are_not_results() {
        let s = AlgebraSpec::parse(
            r#"algebra p2 "p"; basis e0 = 0, e1 = 1, e2 = 1;
            versor Point = [e20, e01, e12]; part Direction = [e20, e01];"#,
        )
        .expect("parse");
        let ideal: std::collections::BTreeSet<u32> = [0b101, 0b011].into_iter().collect();
        assert_eq!(s.kind_for_support(&ideal).expect("a kind").name, "Point");
        let d = s
            .kinds
            .iter()
            .find(|k| k.name == "Direction")
            .expect("declared");
        assert!(!d.result && !d.versor);
    }

    const PGA2D: &str = r#"
        algebra pga2d "PGA2D";
        basis e0 = 0, e1 = 1, e2 = 1;
        kind Scalar = [1];
        kind Line = [e1, e2, e0] "A line.";
        kind Point = [e20, e01, e12];
        versor Motor = [1, e12, e20, e01];
        kind Multivector = [1, e0, e1, e2, e01, e20, e12, e012];
        alias Twist = Point;
    "#;

    #[test]
    fn parses_pga2d() {
        let s = AlgebraSpec::parse(PGA2D).unwrap();
        assert_eq!(s.name, "pga2d");
        assert_eq!(s.kinds.len(), 5);
        assert!(s.kinds[3].versor);
        assert_eq!(s.kinds[2].layout.blades[0].1, -1); // e20 = -e02
        assert_eq!(
            s.aliases,
            vec![Alias {
                name: "Twist".into(),
                kind: "Point".into(),
                orientation: None,
            }]
        );
    }

    /// `basis;` declares Cl(0,0), whose one blade is the scalar; leaving `basis` out is an error.
    #[test]
    fn parses_an_empty_basis() {
        let s = AlgebraSpec::parse(r#"algebra r "R"; basis; kind Scalar = [1];"#).unwrap();
        assert_eq!(s.algebra.dim(), 0);
        assert_eq!(s.kinds.len(), 1);
        assert!(AlgebraSpec::parse("algebra r; kind Scalar = [1];").is_err());
        assert!(AlgebraSpec::parse("algebra r; basis; basis; kind Scalar = [1];").is_err());
    }

    #[test]
    fn parses_token_stream_spacing() {
        // What `TokenStream::to_string()` produces.
        let s = "algebra cga1 ; basis e1 = 1 , eo = 0 , ei = 0 ; metric eo ei = - 1 ; kind Scalar = [1] ; \
                 kind Multivector = [1 , e1 , eo , ei , e1o , e1i , eoi , e1oi] ;";
        let spec = AlgebraSpec::parse(s).unwrap();
        assert_eq!(spec.algebra.metric()[1][2], -1);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(AlgebraSpec::parse("algebra x; basis e1 = 1; kind scalar = [1];").is_err());
        // A missing full kind is added.
        let auto =
            AlgebraSpec::parse("algebra x; basis e1 = 1, e2 = 1; kind Vector = [e1, e2];").unwrap();
        assert_eq!(auto.kinds.first().unwrap().name, "Scalar");
        assert_eq!(auto.kinds.last().unwrap().layout.len(), 4);
        assert!(AlgebraSpec::parse("algebra x; basis ex1 = 1;").is_err());
        assert!(
            AlgebraSpec::parse(
                "algebra x; basis e1 = 1; kind S = [1]; kind M = [1, e1]; alias S = M;"
            )
            .is_err()
        );
    }
}
