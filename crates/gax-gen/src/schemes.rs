//! Products with fewer multiplications than their table has terms (docs/design.md, ADR-065):
//! the complex numbers in 3 instead of 4 (Karatsuba), the quaternions in 8 instead of 16, the
//! dual quaternions in 24 instead of 48 (three products of quaternions).
//!
//! A scheme pays for each multiplication it saves with several additions, and its results
//! are differences of larger numbers. So it is an experiment behind the statement `schemes;`,
//! chosen per coefficient type (`Coef::MUL_COST`): a loss for `f32` and `f64`, a gain for
//! some of the types whose multiplication costs several additions.
//!
//! A kind is recognized by its table alone, whatever its blades are called and however they
//! are oriented: [`find`] tries the ways its coefficients can be those of the complex
//! numbers, the quaternions or the dual quaternions, and keeps the first whose program,
//! expanded into polynomials again, is exactly the table.
//!
//! The dual quaternions' scheme is emitted as three uses of a function of the quaternions'
//! (and its program is built the same way, in `of_halves`). For a coefficient type of many
//! numbers, a jet of jets, the three are calls: as one function of 24 products it is
//! compiled badly (2.5 times slower). For a small type they are inlined: there the calls
//! are what costs ([`APART_ABOVE`]; docs/performance.md, "Fewer multiplications").

use crate::emit::kind_literal;
use crate::kernel::snake;
use crate::poly::{Monomial, Poly, Rational, Var};
use crate::slp::{Instr, Operand, Program, Target};
use crate::spec::{AlgebraSpec, KindSpec, Schemes};
use crate::table::Term2;
use std::fmt::Write as _;

/// Which algebra a kind's product is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Two coefficients, `1` and a unit of square `±1`: 3 multiplications for 4.
    Complex,
    /// Four coefficients: 8 multiplications for 16.
    Quaternion,
    /// Eight coefficients, a quaternion and a quaternion times a null unit that commutes
    /// with it: 24 multiplications for 48.
    DualQuaternion,
}

/// A scheme for the product of a kind with itself.
#[derive(Clone, Debug)]
pub struct Found {
    /// Which.
    pub scheme: Scheme,
    /// The product: the left factor's coefficients are the variables `0..n`, the right
    /// factor's `n..2n`, the outputs the product's coefficients.
    pub program: Program,
    /// For the dual quaternions: where the two quaternions are among the coefficients.
    halves: Option<Halves>,
}

/// A dual quaternion `p + ε q` among the eight coefficients of a kind: where the coefficients
/// `[1, i, j, k]` of `p` are and which of them are negated there, and the same for `q`.
#[derive(Clone, Copy, Debug)]
struct Halves {
    real: ([usize; 4], [bool; 4]),
    dual: ([usize; 4], [bool; 4]),
}

/// The product by its table, as a program: each coefficient a balanced sum of its terms, the
/// shape the generated product has (`emit::products`).
pub fn table_program(table: &[Term2], n: usize) -> Program {
    let mut p = Program::default();
    let mut outputs = Vec::with_capacity(n);
    for o in 0..n {
        let mut terms: Vec<(bool, Operand)> = table
            .iter()
            .filter(|t| t.o == o)
            .map(|t| {
                let product = p.push(Instr::Mul(
                    Operand::Var(t.i as Var),
                    Operand::Var((n + t.j) as Var),
                ));
                let scaled = if t.coef.abs() == 1 {
                    product
                } else {
                    let by = Operand::Const(Rational::int(i128::from(t.coef.abs())));
                    p.push(Instr::Mul(product, by))
                };
                (t.coef < 0, scaled)
            })
            .collect();
        terms.sort_by_key(|t| t.0);
        outputs.push(balanced(&mut p, &terms));
    }
    p.outputs = outputs;
    p
}

/// A signed sum as a balanced tree.
fn balanced(p: &mut Program, terms: &[(bool, Operand)]) -> Operand {
    fn go(p: &mut Program, terms: &[(bool, Operand)]) -> (bool, Operand) {
        match terms {
            [] => (false, Operand::Const(Rational::ZERO)),
            [one] => *one,
            _ => {
                let (left, right) = terms.split_at(terms.len().div_ceil(2));
                let ((ln, lv), (rn, rv)) = (go(p, left), go(p, right));
                match (ln, rn) {
                    (false, false) => (false, p.push(Instr::Add(lv, rv))),
                    (false, true) => (false, p.push(Instr::Sub(lv, rv))),
                    (true, false) => (false, p.push(Instr::Sub(rv, lv))),
                    (true, true) => (true, p.push(Instr::Add(lv, rv))),
                }
            }
        }
    }
    match go(p, terms) {
        (true, v) => p.push(Instr::Neg(v)),
        (false, v) => v,
    }
}

/// A value with a sign that is not applied yet.
type Signed = (Operand, bool);

fn add(p: &mut Program, a: Signed, b: Signed) -> Signed {
    match (a.1, b.1) {
        (false, false) => (p.push(Instr::Add(a.0, b.0)), false),
        (false, true) => (p.push(Instr::Sub(a.0, b.0)), false),
        (true, false) => (p.push(Instr::Sub(b.0, a.0)), false),
        (true, true) => (p.push(Instr::Add(a.0, b.0)), true),
    }
}

fn sub(p: &mut Program, a: Signed, b: Signed) -> Signed {
    add(p, a, (b.0, !b.1))
}

fn mul(p: &mut Program, a: Signed, b: Signed) -> Signed {
    (p.push(Instr::Mul(a.0, b.0)), a.1 != b.1)
}

fn applied(p: &mut Program, a: Signed) -> Operand {
    if a.1 { p.push(Instr::Neg(a.0)) } else { a.0 }
}

/// `(a₀ + a₁ u)(b₀ + b₁ u)` with `u² = square`, in three multiplications:
/// `a₀ b₀ + square a₁ b₁` and `(a₀ + a₁)(b₀ + b₁) − a₀ b₀ − a₁ b₁`.
fn complex(p: &mut Program, a: [Signed; 2], b: [Signed; 2], square: i64) -> [Signed; 2] {
    let (m0, m1) = (mul(p, a[0], b[0]), mul(p, a[1], b[1]));
    let (sa, sb) = (add(p, a[0], a[1]), add(p, b[0], b[1]));
    let m2 = mul(p, sa, sb);
    let re = add(p, m0, (m1.0, m1.1 != (square < 0)));
    let cross = sub(p, m2, m0);
    [re, sub(p, cross, m1)]
}

/// Hamilton's product of `a = a₀ + a₁ i + a₂ j + a₃ k` and `b` in eight multiplications (and
/// one halving):
///
/// ```text
/// A₁ = (a₃ + a₁)(b₁ + b₂)    A₃ = (a₀ − a₂)(b₀ + b₃)    A₄ = (a₀ + a₂)(b₀ − b₃)
/// A₂ = A₁ + A₃ + A₄          A₅ = (A₂ + (a₃ − a₁)(b₁ − b₂)) / 2
/// Q₀ = A₅ − A₁ + (a₃ − a₂)(b₂ − b₃)    Q₁ = A₅ − A₂ + (a₁ + a₀)(b₁ + b₀)
/// Q₂ = A₅ − A₃ + (a₀ − a₁)(b₂ + b₃)    Q₃ = A₅ − A₄ + (a₃ + a₂)(b₀ − b₁)
/// ```
fn quaternion(p: &mut Program, a: [Signed; 4], b: [Signed; 4]) -> [Signed; 4] {
    // A product of a sum or difference of two of `a` and one of two of `b`.
    let product = |p: &mut Program,
                   (i, j, minus_a): (usize, usize, bool),
                   (k, l, minus_b): (usize, usize, bool)| {
        let x = if minus_a {
            sub(p, a[i], a[j])
        } else {
            add(p, a[i], a[j])
        };
        let y = if minus_b {
            sub(p, b[k], b[l])
        } else {
            add(p, b[k], b[l])
        };
        mul(p, x, y)
    };
    let a1 = product(p, (3, 1, false), (1, 2, false));
    let a3 = product(p, (0, 2, true), (0, 3, false));
    let a4 = product(p, (0, 2, false), (0, 3, true));
    let m5 = product(p, (3, 1, true), (1, 2, true));
    let m6 = product(p, (3, 2, true), (2, 3, true));
    let m7 = product(p, (1, 0, false), (1, 0, false));
    let m8 = product(p, (0, 1, true), (2, 3, false));
    let m9 = product(p, (3, 2, false), (0, 1, true));
    let a13 = add(p, a1, a3);
    let a2 = add(p, a13, a4);
    let sum = add(p, a2, m5);
    let half = Operand::Const(Rational::new(1, 2));
    let a5 = (p.push(Instr::Mul(sum.0, half)), sum.1);
    let out = |p: &mut Program, less: Signed, more: Signed| {
        let d = sub(p, a5, less);
        add(p, d, more)
    };
    [
        out(p, a1, m6),
        out(p, a2, m7),
        out(p, a3, m8),
        out(p, a4, m9),
    ]
}

/// The one term of a pair of coefficients in a table: its output and its coefficient.
type Entry = Option<(usize, i64)>;

/// The table as structure constants, `c[i][j]` the term of `i` and `j`, if no pair of
/// coefficients has more than one.
fn constants(table: &[Term2], n: usize) -> Option<Vec<Vec<Entry>>> {
    let mut c = vec![vec![None; n]; n];
    for t in table {
        if t.i >= n || t.j >= n || t.o >= n || c[t.i][t.j].is_some() {
            return None;
        }
        c[t.i][t.j] = Some((t.o, t.coef));
    }
    Some(c)
}

/// The polynomials of a table.
fn table_polys(table: &[Term2], n: usize) -> Vec<Poly> {
    let mut polys = vec![Poly::zero(); n];
    for t in table {
        let mut m = vec![t.i as Var, (n + t.j) as Var];
        m.sort_unstable();
        polys[t.o].add_term(Monomial(m), Rational::int(i128::from(t.coef)));
    }
    polys
}

/// The inputs of a factor: its coefficients as variables from `first` on.
fn inputs<const N: usize>(first: usize, at: [usize; N], signs: [bool; N]) -> [Signed; N] {
    core::array::from_fn(|k| (Operand::Var((first + at[k]) as Var), signs[k]))
}

/// The program whose outputs are `values` placed at `at` with `signs`, if it is the table.
fn checked<const N: usize>(
    mut p: Program,
    values: [Signed; N],
    at: [usize; N],
    signs: [bool; N],
    want: &[Poly],
) -> Option<Program> {
    let mut outputs = vec![Operand::Const(Rational::ZERO); N];
    for k in 0..N {
        outputs[at[k]] = applied(&mut p, (values[k].0, values[k].1 != signs[k]));
    }
    p.outputs = outputs;
    (p.to_polys() == want).then_some(p)
}

/// The ways `0..n` without `skip` can be ordered.
fn orders(rest: &[usize]) -> Vec<Vec<usize>> {
    if rest.len() <= 1 {
        return vec![rest.to_vec()];
    }
    let mut out = Vec::new();
    for (k, &first) in rest.iter().enumerate() {
        let mut others = rest.to_vec();
        others.remove(k);
        for mut tail in orders(&others) {
            tail.insert(0, first);
            out.push(tail);
        }
    }
    out
}

/// The scheme for the product of a kind of `n` coefficients with itself, a kind again, whose
/// table is `table`: `None` where it is not the product of one of the three algebras (in any
/// order and orientation of its coefficients). What is returned is the table exactly: its
/// program expands into the table's polynomials.
pub fn find(table: &[Term2], n: usize) -> Option<Found> {
    let c = constants(table, n)?;
    let want = table_polys(table, n);
    // The unit: the coefficient that multiplies as one from both sides.
    let unit =
        (0..n).find(|&e| (0..n).all(|i| c[e][i] == Some((i, 1)) && c[i][e] == Some((i, 1))))?;
    let others: Vec<usize> = (0..n).filter(|&i| i != unit).collect();
    match n {
        2 => {
            let u = others[0];
            let (o, square) = c[u][u]?;
            if o != unit || square.abs() != 1 {
                return None;
            }
            let (at, plus) = ([unit, u], [false; 2]);
            let mut p = Program::default();
            let values = complex(&mut p, inputs(0, at, plus), inputs(n, at, plus), square);
            let program = checked(p, values, at, plus, &want)?;
            Some(Found {
                scheme: Scheme::Complex,
                program,
                halves: None,
            })
        }
        4 => {
            let (at, signs) = quaternion_frame(&c, unit, &others)?;
            let mut p = Program::default();
            let values = quaternion(&mut p, inputs(0, at, signs), inputs(n, at, signs));
            let program = checked(p, values, at, signs, &want)?;
            Some(Found {
                scheme: Scheme::Quaternion,
                program,
                halves: None,
            })
        }
        8 => dual_quaternion(&c, unit, &want),
        _ => None,
    }
}

/// The coefficients `[1, i, j, k]` of a quaternion algebra among `unit` and `others`, with the
/// signs that make `i j = k` Hamilton's: the units square to `−1`, and the first two multiply
/// into the third.
fn quaternion_frame(
    c: &[Vec<Entry>],
    unit: usize,
    others: &[usize],
) -> Option<([usize; 4], [bool; 4])> {
    let &[i, j, k] = others else { return None };
    if [i, j, k].iter().any(|&u| c[u][u] != Some((unit, -1))) {
        return None;
    }
    // i j = ± k: with the sign on k, the rest of the table follows or the check fails.
    let (o, s) = c[i][j]?;
    (o == k && s.abs() == 1).then_some(([unit, i, j, k], [false, false, false, s < 0]))
}

/// The dual quaternions: the coefficients that square to something are a quaternion algebra
/// `Q`, one of the others is a null unit `ε` that commutes with `Q`, and the rest are `ε Q`.
/// `(p + ε q)(r + ε s) = p r + ε (p s + q r)`: three products of quaternions.
fn dual_quaternion(c: &[Vec<Entry>], unit: usize, want: &[Poly]) -> Option<Found> {
    let n = 8;
    let real: Vec<usize> = (0..n).filter(|&i| c[i][i].is_some()).collect();
    let dual: Vec<usize> = (0..n).filter(|&i| c[i][i].is_none()).collect();
    if real.len() != 4 || !real.contains(&unit) {
        return None;
    }
    let others: Vec<usize> = real.iter().copied().filter(|&i| i != unit).collect();
    for order in orders(&others) {
        let Some((at, signs)) = quaternion_frame(c, unit, &order) else {
            continue;
        };
        for &epsilon in &dual {
            // ε times each unit of Q, from the left, and that it commutes.
            let mut dual_at = [0; 4];
            let mut dual_signs = [false; 4];
            let mut ok = true;
            for k in 0..4 {
                match (c[epsilon][at[k]], c[at[k]][epsilon]) {
                    (Some((o, s)), right)
                        if right == Some((o, s)) && s.abs() == 1 && dual.contains(&o) =>
                    {
                        dual_at[k] = o;
                        dual_signs[k] = (s < 0) != signs[k];
                    }
                    _ => ok = false,
                }
            }
            if !ok {
                continue;
            }
            let halves = Halves {
                real: (at, signs),
                dual: (dual_at, dual_signs),
            };
            let program = of_halves(&halves);
            if program.to_polys() == want {
                return Some(Found {
                    scheme: Scheme::DualQuaternion,
                    program,
                    halves: Some(halves),
                });
            }
        }
    }
    None
}

/// Hamilton's product as a program of its own: the variables `0..4` and `4..8` are two
/// quaternions `[1, i, j, k]`, the outputs their product.
fn hamilton() -> Program {
    let (at, plus) = ([0, 1, 2, 3], [false; 4]);
    let mut p = Program::default();
    let values = quaternion(&mut p, inputs(0, at, plus), inputs(4, at, plus));
    let outputs = values.map(|v| applied(&mut p, v));
    p.outputs = outputs.to_vec();
    p
}

/// `callee` on `arguments`, one per variable of it, appended to `p`: its outputs there.
fn inlined(p: &mut Program, callee: &Program, arguments: &[Operand]) -> Vec<Operand> {
    let base = p.instrs.len();
    let at = |o: &Operand| match *o {
        Operand::Var(v) => arguments[v as usize],
        Operand::Temp(k) => Operand::Temp(base + k),
        constant @ Operand::Const(_) => constant,
    };
    for instr in &callee.instrs {
        let next = match instr {
            Instr::Add(a, b) => Instr::Add(at(a), at(b)),
            Instr::Sub(a, b) => Instr::Sub(at(a), at(b)),
            Instr::Mul(a, b) => Instr::Mul(at(a), at(b)),
            Instr::Neg(a) => Instr::Neg(at(a)),
            other => unreachable!("a scheme has no {other:?}"),
        };
        p.instrs.push(next);
    }
    callee.outputs.iter().map(at).collect()
}

/// The product of two dual quaternions laid out as `halves`: `(p + ε q)(r + ε s) =
/// p r + ε (p s + q r)`. Its operations are those of the emitted function, in its order
/// ([`product`]): the quaternions taken out with their signs, Hamilton's product three
/// times ([`hamilton`]), the sum of the dual part, and the signs again.
fn of_halves(halves: &Halves) -> Program {
    let n = 8;
    let hamilton = hamilton();
    let mut program = Program::default();
    let taken = |program: &mut Program, first: usize, (at, signs): ([usize; 4], [bool; 4])| {
        let coefficient = |k: usize| Operand::Var((first + at[k]) as Var);
        core::array::from_fn::<Operand, 4, _>(|k| applied(program, (coefficient(k), signs[k])))
    };
    let (p, q) = (
        taken(&mut program, 0, halves.real),
        taken(&mut program, 0, halves.dual),
    );
    let (r, s) = (
        taken(&mut program, n, halves.real),
        taken(&mut program, n, halves.dual),
    );
    let times = |program: &mut Program, a: [Operand; 4], b: [Operand; 4]| {
        inlined(program, &hamilton, &[a, b].concat())
    };
    let real = times(&mut program, p, r);
    let (ps, qr) = (times(&mut program, p, s), times(&mut program, q, r));
    let mut outputs = vec![Operand::Const(Rational::ZERO); n];
    for k in 0..4 {
        let dual = program.push(Instr::Add(ps[k], qr[k]));
        outputs[halves.real.0[k]] = applied(&mut program, (real[k], halves.real.1[k]));
        outputs[halves.dual.0[k]] = applied(&mut program, (dual, halves.dual.1[k]));
    }
    program.outputs = outputs;
    program
}

/// The size of a coefficient type, in bytes, above which the three products of quaternions
/// of the dual quaternions' scheme are calls, and up to which they are inlined into one
/// function. Timed (docs/performance.md, "Fewer multiplications"): a jet of 7 numbers
/// (56 bytes) is 1.7 times faster inlined, a jet of jets of 16 numbers (128 bytes) 2.5 times
/// faster as calls.
pub const APART_ABOVE: usize = 64;

/// The multiplication cost (`Coef::MUL_COST`) from which a coefficient type takes the scheme
/// of the quaternions or of the dual quaternions under `schemes;`: the timings of
/// docs/performance.md, "Fewer multiplications". (The complex numbers' scheme is only under
/// `schemes always;`.)
pub const MIN_COST: u32 = 3;

/// For the geometric product of a kind with itself under the statement `schemes;`: the
/// function of its scheme, to be written before the impl, and the statements that open the
/// impl's body and return the scheme's result for the coefficient types it is for. `None`
/// without the statement, for a product of two kinds or into another, or without a scheme.
pub(crate) fn product(
    spec: &AlgebraSpec,
    a: &KindSpec,
    b: &KindSpec,
    out: &KindSpec,
    table: &[Term2],
) -> Option<(String, String)> {
    if spec.schemes == Schemes::Off || a.name != b.name || a.name != out.name {
        return None;
    }
    let n = a.layout.len();
    let found = find(table, n)?;
    // By its cost no coefficient type takes Karatsuba's 3 for 4: in the timings it gains and
    // loses without regard to what a multiplication costs (a loss on a jet of jets, ADR-065).
    if spec.schemes == Schemes::ByCost && found.scheme == Scheme::Complex {
        return None;
    }
    let kind = &a.name;
    let helper = format!("{0}_{0}_by_scheme", snake(kind));
    let what = match found.scheme {
        Scheme::Complex => "as of complex numbers, Karatsuba's",
        Scheme::Quaternion => "as of quaternions",
        Scheme::DualQuaternion => {
            "as of dual quaternions `p + ε q`,\n/// `p r + ε (p s + q r)` in three products of quaternions"
        }
    };
    let (before, statements, outputs) = match found.halves {
        None => {
            let (lets, outputs) = function_body(&found.program, n);
            (String::new(), lets, outputs)
        }
        Some(halves) => {
            // Hamilton's product three times, a function of its own: [`of_halves`].
            let quaternions = format!("{0}_{0}_quaternions_by_scheme", snake(kind));
            let (lets, outputs) = function_body(&hamilton(), 4);
            let before = format!(
                "/// Hamilton's product of two quaternions `[1, i, j, k]` in 8 multiplications for 16: what the\n/// product of two `{kind}`s by its scheme is three of (ADR-065).\n#[inline(always)]\nfn {quaternions}_inlined<T: Coef>(a: &[T; 4], b: &[T; 4]) -> [T; 4] {{\n{lets}    [{}]\n}}\n\n/// The same as a call.\n#[inline(never)]\nfn {quaternions}_apart<T: Coef>(a: &[T; 4], b: &[T; 4]) -> [T; 4] {{\n    {quaternions}_inlined(a, b)\n}}\n\n/// The same, as a call for a coefficient type of more than {APART_ABOVE} bytes and inlined for a\n/// smaller one: whichever the three products of the scheme compile better as.\n#[inline(always)]\nfn {quaternions}<T: Coef>(a: &[T; 4], b: &[T; 4]) -> [T; 4] {{\n    if const {{ core::mem::size_of::<T>() > {APART_ABOVE} }} {{\n        {quaternions}_apart(a, b)\n    }} else {{\n        {quaternions}_inlined(a, b)\n    }}\n}}\n\n",
                outputs.join(", "),
            );
            let taken = |from: &str, (at, signs): ([usize; 4], [bool; 4])| {
                let c: Vec<String> = (0..4)
                    .map(|k| format!("{}{from}[{}]", if signs[k] { "-" } else { "" }, at[k]))
                    .collect();
                format!("[{}]", c.join(", "))
            };
            let mut statements = String::new();
            for (names, from) in [("(p, q)", "a"), ("(r, s)", "b")] {
                let _ = writeln!(
                    statements,
                    "    let {names} = ({}, {});",
                    taken(from, halves.real),
                    taken(from, halves.dual)
                );
            }
            let _ = write!(
                statements,
                "    let real = {quaternions}(&p, &r);\n    let (ps, qr) = ({quaternions}(&p, &s), {quaternions}(&q, &r));\n    let dual = [ps[0] + qr[0], ps[1] + qr[1], ps[2] + qr[2], ps[3] + qr[3]];\n"
            );
            let outputs = (0..n)
                .map(|i| {
                    let part = |name: &str, (at, signs): ([usize; 4], [bool; 4])| {
                        let k = at.iter().position(|&x| x == i)?;
                        Some(format!("{}{name}[{k}]", if signs[k] { "-" } else { "" }))
                    };
                    part("real", halves.real)
                        .or_else(|| part("dual", halves.dual))
                        .expect("a coefficient of one of the two quaternions")
                })
                .collect();
            (before, statements, outputs)
        }
    };
    let function = format!(
        "{before}/// `a b` on the coefficients of two `{kind}`s, {what}: {schemed} multiplications for the\n/// table's {plain} (ADR-065), more sums, and results that are differences of larger numbers.\n#[inline]\nfn {helper}<T: Coef>(a: &[T; {n}], b: &[T; {n}]) -> [T; {n}] {{\n{statements}    [{outputs}]\n}}\n\n",
        schemed = multiplications(&found.program),
        plain = table.len(),
        outputs = outputs.join(", "),
    );
    let condition = if spec.schemes == Schemes::Always {
        "true".to_string()
    } else {
        format!("<T as Coef>::MUL_COST >= {MIN_COST}")
    };
    let oo = "gx::orientation::Times<OA, OB>";
    let opening = format!(
        "        if const {{ {condition} }} {{\n            return gx::__private::by_entries(&self, &rhs, |x, y| -> {kind}<(), T, {oo}> {{\n                {literal}\n            }});\n        }}\n",
        literal = kind_literal(kind, &format!("{helper}(&x.c, &y.c)")),
    );
    Some((function, opening))
}

/// The statements and the outputs of a function of `a` and `b`, two arrays of `n`
/// coefficients, that computes `program`. Plain products and sums, as the table's are:
/// nothing is fused, so the bits are the same in every lane and with `Strict` coefficients.
fn function_body(program: &Program, n: usize) -> (String, Vec<String>) {
    let var = |v: Var| {
        let v = v as usize;
        if v < n {
            format!("a[{v}]")
        } else {
            format!("b[{}]", v - n)
        }
    };
    let mut lets = String::new();
    program.emit_lets_to(Target::RustPlain, &var, "t", &mut lets);
    // Statements of a function, not of a method.
    let lets = lets.replace("        let ", "    let ");
    (lets, program.render_outputs(&var, "t"))
}

/// The multiplications of two values that both depend on the inputs (a halving is not one).
pub fn multiplications(p: &Program) -> usize {
    let live = p.live();
    p.instrs
        .iter()
        .zip(live)
        .filter(|(i, live)| {
            *live
                && matches!(i, Instr::Mul(a, b)
                    if !matches!(a, Operand::Const(_)) && !matches!(b, Operand::Const(_)))
        })
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::Algebra;
    use crate::table::{BinOp, Layout, binop_table};

    fn table(alg: &Algebra, blades: &[&str]) -> (Vec<Term2>, usize) {
        let kind = Layout::parse(alg, blades).unwrap();
        (binop_table(alg, BinOp::Gp, &kind, &kind, &kind), kind.len())
    }

    /// The even parts of the plane and of space, the complex numbers with their unit named
    /// either way, the double numbers, and a motor of PGA3D: each found, with the counts of
    /// the module's header.
    #[test]
    fn the_three_algebras() {
        let r2 = Algebra::diagonal("12", &[1, 1]).unwrap();
        let r3 = Algebra::diagonal("123", &[1, 1, 1]).unwrap();
        let r11 = Algebra::diagonal("12", &[1, -1]).unwrap();
        let pga = Algebra::diagonal("0123", &[0, 1, 1, 1]).unwrap();
        for (alg, blades, scheme, schemed, plain) in [
            (&r2, &["1", "e12"][..], Scheme::Complex, 3, 4),
            (&r2, &["e21", "1"][..], Scheme::Complex, 3, 4),
            (&r11, &["1", "e12"][..], Scheme::Complex, 3, 4),
            (
                &r3,
                &["1", "e23", "e31", "e12"][..],
                Scheme::Quaternion,
                8,
                16,
            ),
            (
                &r3,
                &["e12", "e13", "1", "e23"][..],
                Scheme::Quaternion,
                8,
                16,
            ),
            (
                &pga,
                &["1", "e23", "e31", "e12", "e01", "e02", "e03", "e0123"][..],
                Scheme::DualQuaternion,
                24,
                48,
            ),
            (
                &pga,
                &["e0123", "e03", "e12", "e02", "1", "e01", "e32", "e13"][..],
                Scheme::DualQuaternion,
                24,
                48,
            ),
        ] {
            let (t, n) = table(alg, blades);
            let found = find(&t, n).unwrap_or_else(|| panic!("{blades:?}"));
            assert_eq!(found.scheme, scheme, "{blades:?}");
            assert_eq!(multiplications(&found.program), schemed, "{blades:?}");
            let plain_program = table_program(&t, n);
            assert_eq!(multiplications(&plain_program), plain, "{blades:?}");
            // Both are the table, exactly.
            assert_eq!(found.program.to_polys(), table_polys(&t, n));
            assert_eq!(plain_program.to_polys(), table_polys(&t, n));
        }
    }

    /// Kinds that are none of the three: the whole of the plane's algebra (the 2 × 2 real
    /// matrices, whose units do not all square to −1), vectors (not closed: no table of the
    /// kind into itself), the dual numbers (three terms already).
    #[test]
    fn other_kinds_have_none() {
        let r2 = Algebra::diagonal("12", &[1, 1]).unwrap();
        let (t, n) = table(&r2, &["1", "e1", "e2", "e12"]);
        assert!(find(&t, n).is_none());
        let dual = Algebra::diagonal("0", &[0]).unwrap();
        let (t, n) = table(&dual, &["1", "e0"]);
        assert!(find(&t, n).is_none());
    }

    /// The error bounds (`Program::error_bound`, inputs of magnitude one, in units of `u`): a
    /// scheme's are several times the table's, the price of its differences.
    #[test]
    fn schemes_round_more() {
        let r3 = Algebra::diagonal("123", &[1, 1, 1]).unwrap();
        let (t, n) = table(&r3, &["1", "e23", "e31", "e12"]);
        let (plain, schemed) = (table_program(&t, n), find(&t, n).unwrap().program);
        assert!(schemed.error_score() > 2.0 * plain.error_score());
    }
}
