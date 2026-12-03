//! The matrix representation of a non-degenerate Clifford algebra, exact over `ℤ[½]`
//! (docs/design.md, ADR-061).
//!
//! `Cl(p, q)` is the algebra of the `N × N` matrices over the real numbers, the complex numbers
//! or the quaternions, or two copies of one; which, follows from `(p − q) mod 8` ([`classify`]).
//! This module constructs the isomorphism `φ` and proves it, so that generated code can do in
//! matrices what is cheaper there (the inverse by LU: `N³` instead of several products of
//! `4ⁿ` terms).
//!
//! The construction is the classical one, left multiplication on a minimal left ideal:
//!
//! 1. An orthonormal basis. A basis vector of square `±1` is kept; a null pair `eo, ei` with
//!    `eo · ei = c = ±1` becomes `e₊ = eo + (c/2) ei` and `e₋ = eo − (c/2) ei` (squares `+1` and
//!    `−1`). Blades are wedge products, so they change by the exterior powers of this map:
//!    sums of at most two blades per pair, with coefficients `±1` and `±½`.
//! 2. For an even subalgebra, `Cl⁰(p, q) ≅ Cl(p, q − 1)` (or `Cl(0, p − 1)` when `q = 0`): with
//!    `a` a vector of square `−1` (or `+1`), the products `e_x e_a` generate the even part and
//!    are the generators of the smaller algebra. On blades this is a relabelling with signs.
//! 3. A largest set `t₁ … t_k` of basis blades that commute, square to `+1` and are
//!    independent: `f = ∏ (1 + t_j)/2` is a primitive idempotent and `Cl f` a minimal left
//!    ideal, of dimension `2ⁿ⁻ᵏ`. The blades that commute with every `t_j` act on it from the
//!    right as the division algebra `K` (one, two or four of them up to the `t_j`: `ℝ`, `ℂ` or
//!    `ℍ`); the other blades number its rows. A blade then acts from the left as a monomial
//!    matrix over `K`, with entries `±1, ±i, ±j, ±k`.
//! 4. When the pseudoscalar is central and squares to `+1`, the ideal carries half of the
//!    algebra; the other block is the same representation after the grade involution.
//!
//! As code, `φ` is one Walsh–Hadamard transform per coset of the group of the `t_j`: `k 2ⁿ`
//! additions, no multiplication but the halves of a null pair. `φ⁻¹` is the same transform and
//! one scaling by a power of two.
//!
//! **Proofs.** Nothing here is taken on trust. [`Representation::new`] checks, exactly:
//! that the basis change is an algebra homomorphism (`J(e_i e_B) = J(e_i) J(e_B)` for every
//! basis vector and blade, the left product in the declared algebra and the right one in the
//! orthonormal one); that the even relabelling is one; that `φ(e_i) φ(e_B) = φ(e_i e_B)` and
//! `φ(1) = 1` in monomial matrices, which gives `φ(a b) = φ(a) φ(b)` for all `a`, `b` since the
//! vectors generate the algebra; and that the field, size and number of blocks are those of
//! [`classify`]. [`Representation::forward`] and [`Representation::backward`] expand the
//! programs they return into linear forms and compare them with that definition, and with the
//! identity for `φ⁻¹ ∘ φ`. A failed check is a bug of this module and panics.

use crate::algebra::Algebra;
use crate::poly::Rational;
use crate::table::Layout;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

/// The division algebra a representation's matrices are over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    /// `ℝ`.
    Real,
    /// `ℂ`.
    Complex,
    /// `ℍ`.
    Quaternion,
}

impl Field {
    /// Its dimension over the real numbers.
    pub fn dim(self) -> usize {
        match self {
            Field::Real => 1,
            Field::Complex => 2,
            Field::Quaternion => 4,
        }
    }
}

/// What is represented: the whole algebra, or its even subalgebra.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Every blade.
    Whole,
    /// The blades of even grade.
    Even,
}

/// The form of `Cl(p, q)`: the field, the size `N` of its matrices and the number of blocks
/// (one, or two where the algebra is a sum of two matrix algebras), from `(p − q) mod 8`.
pub fn classify(p: usize, q: usize) -> (Field, usize, usize) {
    let (field, blocks, lost) = match (p as i64 - q as i64).rem_euclid(8) {
        0 | 2 => (Field::Real, 1, 0),
        1 => (Field::Real, 2, 1),
        3 | 7 => (Field::Complex, 1, 1),
        4 | 6 => (Field::Quaternion, 1, 2),
        _ => (Field::Quaternion, 2, 3),
    };
    (field, 1 << ((p + q - lost) / 2), blocks)
}

/// The sign of `e_a e_b = ± e_{a ⊕ b}` in an orthonormal basis whose vectors in `negative`
/// square to `−1`.
fn sign(negative: u32, a: u32, b: u32) -> i64 {
    let (mut swaps, mut rest) = (0, a >> 1);
    while rest != 0 {
        swaps += (rest & b).count_ones();
        rest >>= 1;
    }
    if (swaps + (a & b & negative).count_ones()).is_multiple_of(2) {
        1
    } else {
        -1
    }
}

/// Whether two basis blades commute (they commute or anticommute).
fn commute(a: u32, b: u32) -> bool {
    (a.count_ones() * b.count_ones() - (a & b).count_ones()).is_multiple_of(2)
}

/// A multivector with exact coefficients, by blade mask (no zero coefficients).
type Exact = BTreeMap<u32, Rational>;

fn accumulate(into: &mut Exact, mask: u32, c: Rational) {
    let sum = into.get(&mask).copied().unwrap_or(Rational::ZERO) + c;
    if sum.is_zero() {
        into.remove(&mask);
    } else {
        into.insert(mask, sum);
    }
}

/// The orthonormal basis of a metric this module supports.
#[derive(Clone, Debug)]
struct Frame {
    n: usize,
    /// The orthonormal vectors that square to `−1`.
    negative: u32,
    /// The null pairs `(o, i, c)` with `e_o · e_i = c`: the orthonormal vector at `o` is
    /// `e_o + (c/2) e_i`, the one at `i` is `e_o − (c/2) e_i`.
    pairs: Vec<(usize, usize, i64)>,
}

impl Frame {
    /// The frame of an algebra whose basis vectors square to `±1` and are orthogonal, but for
    /// null pairs with inner product `±1`. `None` for any other metric.
    fn of(alg: &Algebra) -> Option<Frame> {
        let (g, n) = (alg.metric(), alg.dim());
        let (mut negative, mut pairs) = (0u32, Vec::new());
        for i in 0..n {
            let others: Vec<usize> = (0..n).filter(|&j| j != i && g[i][j] != 0).collect();
            match (g[i][i], others.as_slice()) {
                (1, []) => {}
                (-1, []) => negative |= 1 << i,
                (0, [j]) if g[*j][*j] == 0 && g[i][*j].abs() == 1 => {
                    let j = *j;
                    // The partner's only other inner product is this one.
                    if (0..n).any(|l| l != i && l != j && g[j][l] != 0) {
                        return None;
                    }
                    if i < j {
                        pairs.push((i, j, g[i][j]));
                        negative |= 1 << j;
                    }
                }
                _ => return None,
            }
        }
        Some(Frame { n, negative, pairs })
    }

    /// The sign a vector picks up when it moves between the places `o` and `i` of the blade
    /// `mask`: one swap per factor strictly between them.
    fn between(mask: u32, o: usize, i: usize) -> bool {
        let inside = ((1u32 << i) - 1) & !((2u32 << o) - 1);
        (mask & inside).count_ones() % 2 == 1
    }

    /// A declared basis vector in the orthonormal basis, or the reverse.
    fn row(&self, v: usize, to_orthonormal: bool) -> Vec<(usize, Rational)> {
        let half = Rational::new(1, 2);
        for &(o, i, c) in &self.pairs {
            let c = Rational::int(i128::from(c));
            if to_orthonormal {
                // e_o = (e₊ + e₋)/2, e_i = c (e₊ − e₋).
                if v == o {
                    return vec![(o, half), (i, half)];
                }
                if v == i {
                    return vec![(o, c), (i, -c)];
                }
            } else {
                // e₊ = e_o + (c/2) e_i, e₋ = e_o − (c/2) e_i.
                if v == o {
                    return vec![(o, Rational::ONE), (i, c * half)];
                }
                if v == i {
                    return vec![(o, Rational::ONE), (i, -(c * half))];
                }
            }
        }
        vec![(v, Rational::ONE)]
    }

    /// A basis blade in the other basis: the wedge of its vectors' rows.
    fn blade(&self, mask: u32, to_orthonormal: bool) -> Exact {
        let mut out: Exact = BTreeMap::from([(0, Rational::ONE)]);
        for v in (0..self.n).filter(|v| mask >> v & 1 == 1) {
            let mut next = Exact::new();
            for (&m, &c) in &out {
                for (j, r) in self.row(v, to_orthonormal) {
                    if m >> j & 1 == 0 {
                        // `e_m ∧ e_j`: one swap per factor of `m` above `j`.
                        let above = (m >> j).count_ones();
                        let term = if above % 2 == 1 { -(c * r) } else { c * r };
                        accumulate(&mut next, m | 1 << j, term);
                    }
                }
            }
            out = next;
        }
        out
    }

    /// The geometric product of two multivectors in the orthonormal basis.
    fn product(&self, a: &Exact, b: &Exact) -> Exact {
        let mut out = Exact::new();
        for (&ma, &ca) in a {
            for (&mb, &cb) in b {
                let c = ca * cb;
                let s = sign(self.negative, ma, mb);
                accumulate(&mut out, ma ^ mb, if s < 0 { -c } else { c });
            }
        }
        out
    }

    /// A multivector of the declared basis in the orthonormal one.
    fn orthonormal(&self, x: &Exact) -> Exact {
        let mut out = Exact::new();
        for (&m, &c) in x {
            for (s, r) in self.blade(m, true) {
                accumulate(&mut out, s, c * r);
            }
        }
        out
    }

    /// The basis change is an isomorphism of algebras: the two directions are inverse, and
    /// `J(e_i e_B) = J(e_i) J(e_B)` for every basis vector and blade.
    fn prove(&self, alg: &Algebra) {
        if self.pairs.is_empty() {
            return;
        }
        for mask in 0..1u32 << self.n {
            let there = self.blade(mask, true);
            let mut back = Exact::new();
            for (&s, &c) in &there {
                for (m, r) in self.blade(s, false) {
                    accumulate(&mut back, m, c * r);
                }
            }
            assert!(
                back == BTreeMap::from([(mask, Rational::ONE)]),
                "representation: the basis change is not invertible on blade {mask:#b}"
            );
            for i in 0..self.n {
                let mut product = Exact::new();
                for &(m, c) in &alg.blade_product(1 << i, mask) {
                    accumulate(&mut product, m, Rational::int(i128::from(c)));
                }
                assert!(
                    self.orthonormal(&product) == self.product(&self.blade(1 << i, true), &there),
                    "representation: the basis change is not a homomorphism at e{i}, {mask:#b}"
                );
            }
        }
    }
}

/// The units `1, i, j, k` of the entries, as indices 0 to 3: the product of two, as a unit and
/// a sign.
fn unit_product(a: usize, b: usize) -> (usize, i64) {
    match (a, b) {
        (0, x) | (x, 0) => (x, 1),
        (x, y) if x == y => (0, -1),
        (1, 2) => (3, 1),
        (2, 3) => (1, 1),
        (3, 1) => (2, 1),
        (2, 1) => (3, -1),
        (3, 2) => (1, -1),
        _ => (2, -1),
    }
}

/// Left multiplication of an orthonormal algebra on a minimal left ideal `Cl f`.
#[derive(Clone, Debug)]
struct Ideal {
    n: usize,
    negative: u32,
    field: Field,
    /// The size `N` of the matrices.
    size: usize,
    blocks: usize,
    /// The commuting blades `t_j` of the idempotent `f = ∏ (1 + t_j)/2`.
    generators: Vec<u32>,
    /// For a blade of the group the `t_j` generate, the set of `j` whose product it is.
    coordinates: HashMap<u32, u32>,
    /// `λ(m)`: with `a` the least blade of the coset of `m` modulo that group and `m = a ⊕ g`,
    /// the sign of `e_m e_r f = λ(m) χ_r(g) e_a e_r f`.
    lambda: Vec<i64>,
    /// The least blade of each coset modulo the group.
    cosets: Vec<u32>,
    /// The blades `e_r` whose `e_r f` are the rows.
    rows: Vec<u32>,
    /// `e_m f = sign · (e_r f) κ` for each blade `m`: the row, the unit of `K` and the sign.
    place: Vec<(usize, usize, i64)>,
    /// For each row, the character `g ↦ ±1` by which the group commutes with `e_r`, as the set
    /// of `j` with `t_j e_r = −e_r t_j`.
    frequency: Vec<u32>,
    /// The `j` whose `t_j` has odd grade: the character of the grade involution.
    odd: u32,
}

/// Commuting blades `t_j`, and the group they generate: for each of its blades `g`, the sign
/// `γ(g)` of `e_g f = γ(g) f` and the set of `j` whose product it is.
type Group = (Vec<u32>, HashMap<u32, i64>, HashMap<u32, u32>);

/// A largest set of commuting, independent basis blades of square `+1`, found greedily (all
/// maximal sets have the same size, which [`Ideal::prove`] checks against the classification),
/// with the group they generate.
fn commuting_blades(n: usize, negative: u32) -> Group {
    let mut generators: Vec<u32> = Vec::new();
    let mut gamma: HashMap<u32, i64> = HashMap::from([(0, 1)]);
    let mut coordinates: HashMap<u32, u32> = HashMap::from([(0, 0)]);
    for m in 1..1u32 << n {
        if sign(negative, m, m) == 1
            && !gamma.contains_key(&m)
            && generators.iter().all(|&t| commute(m, t))
        {
            // e_{g ⊕ m} = σ(g, m) e_g e_m, and e_m f = f.
            let known: Vec<(u32, i64, u32)> = gamma
                .iter()
                .map(|(&g, &s)| (g, s, coordinates[&g]))
                .collect();
            for (g, s, c) in known {
                gamma.insert(g ^ m, s * sign(negative, g, m));
                coordinates.insert(g ^ m, c | 1 << generators.len());
            }
            generators.push(m);
        }
    }
    (generators, gamma, coordinates)
}

impl Ideal {
    /// The ideal of the orthonormal algebra of `n` vectors, those in `negative` of square `−1`.
    fn new(n: usize, negative: u32) -> Ideal {
        let count = 1usize << n;
        let square = |m: u32| sign(negative, m, m);
        let (generators, gamma, coordinates) = commuting_blades(n, negative);
        let k = generators.len();
        // The blades that commute with every generator; modulo the group they are the units
        // of K.
        let central = |m: u32| generators.iter().all(|&t| commute(m, t));
        let mut units: Vec<u32> = vec![0];
        let unit_of =
            |units: &[u32], m: u32| units.iter().position(|&u| gamma.contains_key(&(m ^ u)));
        for m in 1..count as u32 {
            if central(m) && unit_of(&units, m).is_none() {
                match units.len() {
                    1 | 2 => units.push(m),
                    _ => panic!("representation: more than four units of the division algebra"),
                }
                if units.len() == 3 {
                    units.push(units[1] ^ units[2]);
                }
            }
        }
        let field = match units.len() {
            1 => Field::Real,
            2 => Field::Complex,
            _ => Field::Quaternion,
        };
        // The units square to −1 and anticommute (else the set of generators was not maximal).
        for &u in &units[1..] {
            assert!(square(u) == -1, "representation: a unit of square +1");
        }
        if field == Field::Quaternion {
            assert!(
                !commute(units[1], units[2]),
                "representation: commuting units"
            );
        }
        // e_c f for a blade c that commutes with the generators: c = u ⊕ g, e_c = σ(u, g) e_u e_g,
        // and k = i j = σ(u₁, u₂) e_{u₁ ⊕ u₂}.
        let in_k = |c: u32| -> (usize, i64) {
            let unit = unit_of(&units, c).expect("a blade of the centralizer");
            let g = c ^ units[unit];
            let mut s = sign(negative, units[unit], g) * gamma[&g];
            if unit == 3 {
                s *= sign(negative, units[1], units[2]);
            }
            (unit, s)
        };
        // The rows: the blades modulo the centralizer.
        let mut rows: Vec<u32> = Vec::new();
        let mut place = vec![(0usize, 0usize, 0i64); count];
        for m in 0..count as u32 {
            let row = rows
                .iter()
                .position(|&r| central(m ^ r))
                .unwrap_or_else(|| {
                    rows.push(m);
                    rows.len() - 1
                });
            // e_m = σ(r, c) e_r e_c with c = m ⊕ r.
            let c = m ^ rows[row];
            let (unit, s) = in_k(c);
            place[m as usize] = (row, unit, s * sign(negative, rows[row], c));
        }
        let size = rows.len();
        let blocks = count / (size * size * field.dim());
        let frequency: Vec<u32> = rows
            .iter()
            .map(|&r| {
                (0..k)
                    .filter(|&j| !commute(generators[j], r))
                    .fold(0, |w, j| w | 1 << j)
            })
            .collect();
        let odd = (0..k)
            .filter(|&j| generators[j].count_ones() % 2 == 1)
            .fold(0, |w, j| w | 1 << j);
        // The cosets modulo the group, and λ.
        let mut cosets: Vec<u32> = Vec::new();
        let mut lambda = vec![0i64; count];
        for m in 0..count as u32 {
            if lambda[m as usize] == 0 {
                cosets.push(m);
                for (&g, &s) in &gamma {
                    lambda[(m ^ g) as usize] = s * sign(negative, m, g);
                }
            }
        }
        let ideal = Ideal {
            n,
            negative,
            field,
            size,
            blocks,
            generators,
            coordinates,
            lambda,
            cosets,
            rows,
            place,
            frequency,
            odd,
        };
        ideal.prove();
        ideal
    }

    /// `e_x (e_r f) = sign · (e_{r'} f) κ`: the row `r'`, the unit and the sign, for the column
    /// `r`. This is the matrix of the blade `x`: one entry per column.
    fn act(&self, x: u32, column: usize) -> (usize, usize, i64) {
        let r = self.rows[column];
        let (row, unit, s) = self.place[(x ^ r) as usize];
        (row, unit, s * sign(self.negative, x, r))
    }

    /// The representation is one: the classification, `φ(1) = 1`, and
    /// `φ(e_i) φ(e_S) = φ(e_i e_S)` for every basis vector and blade, in monomial matrices.
    fn prove(&self) {
        let q = self.negative.count_ones() as usize;
        assert!(
            (self.field, self.size, self.blocks) == classify(self.n - q, q),
            "representation: Cl({}, {q}) came out as {} block(s) of size {} over {:?}",
            self.n - q,
            self.blocks,
            self.size,
            self.field
        );
        assert!(
            1usize << self.generators.len() == self.size * self.blocks,
            "representation: the characters do not number the rows"
        );
        for column in 0..self.size {
            assert!(
                self.act(0, column) == (column, 0, 1),
                "representation: φ(1) is not 1"
            );
            for s in 0..1u32 << self.n {
                let (middle, u1, s1) = self.act(s, column);
                for i in 0..self.n {
                    let (row, u2, s2) = self.act(1 << i, middle);
                    let (unit, s3) = unit_product(u2, u1);
                    let (row_p, unit_p, sign_p) = self.act(s ^ 1 << i, column);
                    assert!(
                        (row, unit, s1 * s2 * s3)
                            == (row_p, unit_p, sign_p * sign(self.negative, 1 << i, s)),
                        "representation: φ(e{i}) φ(e_{s:#b}) is not φ(e{i} e_{s:#b})"
                    );
                }
            }
        }
    }

    /// The matrix entries of a blade, as `(entry, sign)`: an entry is the index
    /// `((block N + row) N + column) d + unit`.
    fn entries(&self, x: u32) -> Vec<(usize, i64)> {
        let (n, d) = (self.size, self.field.dim());
        let mut out = Vec::with_capacity(n * self.blocks);
        for column in 0..n {
            let (row, unit, s) = self.act(x, column);
            out.push(((row * n + column) * d + unit, s));
            if self.blocks == 2 {
                // The second block: the representation after the grade involution.
                let twisted = if x.count_ones() % 2 == 1 { -s } else { s };
                out.push((((n + row) * n + column) * d + unit, twisted));
            }
        }
        out
    }
}

/// Where a value of a linear program comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Src {
    /// An input.
    In(usize),
    /// The result of step `k`.
    Tmp(usize),
}

/// A step of a linear program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The sum of two values.
    Add(Src, Src),
    /// The first value minus the second.
    Sub(Src, Src),
    /// A value times `2ᵉ`.
    Scale(Src, i32),
}

/// A value while a program is built and at its end: zero, or a source with a sign and a power
/// of two that are not yet applied (a sign costs nothing in a later sum, and a power of two is
/// applied once, where two values of different powers meet or at the output).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Val {
    /// Zero.
    Zero,
    /// `± src · 2^exponent`.
    Term {
        /// The source.
        src: Src,
        /// Whether it is negated.
        negative: bool,
        /// The power of two it is to be multiplied by.
        exponent: i32,
    },
}

impl Val {
    fn input(i: usize, s: i64) -> Val {
        Val::Term {
            src: Src::In(i),
            negative: s < 0,
            exponent: 0,
        }
    }

    /// The value with the sign of `s`.
    fn signed(self, s: i64) -> Val {
        match self {
            Val::Term {
                src,
                negative,
                exponent,
            } if s < 0 => Val::Term {
                src,
                negative: !negative,
                exponent,
            },
            v => v,
        }
    }

    /// The value times `2ᵉ`.
    fn shifted(self, e: i32) -> Val {
        match self {
            Val::Term {
                src,
                negative,
                exponent,
            } => Val::Term {
                src,
                negative,
                exponent: exponent + e,
            },
            Val::Zero => Val::Zero,
        }
    }
}

/// A straight-line program of additions, subtractions and scalings by powers of two: a linear
/// map with coefficients in `ℤ[½]`.
#[derive(Clone, Debug)]
pub struct Linear {
    /// The number of inputs.
    pub inputs: usize,
    /// The steps, in order.
    pub steps: Vec<Step>,
    /// The outputs.
    pub outputs: Vec<Val>,
}

/// A linear form in a program's inputs.
pub type Form = BTreeMap<usize, Rational>;

fn power_of_two(e: i32) -> Rational {
    if e >= 0 {
        Rational::int(1i128 << e)
    } else {
        Rational::new(1, 1i128 << -e)
    }
}

fn combine(a: &Form, b: &Form, minus: bool) -> Form {
    let mut out = a.clone();
    for (&i, &c) in b {
        let sum = out.get(&i).copied().unwrap_or(Rational::ZERO) + if minus { -c } else { c };
        if sum.is_zero() {
            out.remove(&i);
        } else {
            out.insert(i, sum);
        }
    }
    out
}

impl Linear {
    /// The outputs as linear forms, given the inputs as linear forms (of anything).
    pub fn apply(&self, inputs: &[Form]) -> Vec<Form> {
        assert!(inputs.len() == self.inputs, "a form per input");
        let mut temps: Vec<Form> = Vec::with_capacity(self.steps.len());
        let get = |temps: &[Form], s: Src| -> Form {
            match s {
                Src::In(i) => inputs[i].clone(),
                Src::Tmp(k) => temps[k].clone(),
            }
        };
        for step in &self.steps {
            let form = match *step {
                Step::Add(a, b) => combine(&get(&temps, a), &get(&temps, b), false),
                Step::Sub(a, b) => combine(&get(&temps, a), &get(&temps, b), true),
                Step::Scale(a, e) => {
                    let by = power_of_two(e);
                    get(&temps, a)
                        .into_iter()
                        .map(|(i, c)| (i, c * by))
                        .collect()
                }
            };
            temps.push(form);
        }
        self.outputs
            .iter()
            .map(|v| match *v {
                Val::Zero => Form::new(),
                Val::Term {
                    src,
                    negative,
                    exponent,
                } => {
                    let by = power_of_two(exponent);
                    let by = if negative { -by } else { by };
                    get(&temps, src)
                        .into_iter()
                        .map(|(i, c)| (i, c * by))
                        .collect()
                }
            })
            .collect()
    }

    /// The outputs as linear forms in the inputs.
    pub fn forms(&self) -> Vec<Form> {
        let inputs: Vec<Form> = (0..self.inputs)
            .map(|i| Form::from([(i, Rational::ONE)]))
            .collect();
        self.apply(&inputs)
    }

    /// The program without the steps that no output needs.
    fn pruned(self) -> Linear {
        let mut live = vec![false; self.steps.len()];
        let mark = |live: &mut [bool], s: Src| {
            if let Src::Tmp(k) = s {
                live[k] = true;
            }
        };
        for v in &self.outputs {
            if let Val::Term { src, .. } = *v {
                mark(&mut live, src);
            }
        }
        for k in (0..self.steps.len()).rev() {
            if live[k] {
                match self.steps[k] {
                    Step::Add(a, b) | Step::Sub(a, b) => {
                        mark(&mut live, a);
                        mark(&mut live, b);
                    }
                    Step::Scale(a, _) => mark(&mut live, a),
                }
            }
        }
        // The steps that stay, renumbered.
        let mut index = vec![0; self.steps.len()];
        let mut steps = Vec::new();
        let at = |index: &[usize], s: Src| match s {
            Src::Tmp(k) => Src::Tmp(index[k]),
            input @ Src::In(_) => input,
        };
        for (k, step) in self.steps.iter().enumerate().filter(|(k, _)| live[*k]) {
            index[k] = steps.len();
            steps.push(match *step {
                Step::Add(a, b) => Step::Add(at(&index, a), at(&index, b)),
                Step::Sub(a, b) => Step::Sub(at(&index, a), at(&index, b)),
                Step::Scale(a, e) => Step::Scale(at(&index, a), e),
            });
        }
        let outputs = self
            .outputs
            .iter()
            .map(|v| match *v {
                Val::Term {
                    src,
                    negative,
                    exponent,
                } => Val::Term {
                    src: at(&index, src),
                    negative,
                    exponent,
                },
                Val::Zero => Val::Zero,
            })
            .collect();
        Linear {
            inputs: self.inputs,
            steps,
            outputs,
        }
    }

    /// The number of additions and subtractions, and of scalings (those of the outputs
    /// included).
    pub fn cost(&self) -> (usize, usize) {
        let sums = self
            .steps
            .iter()
            .filter(|s| !matches!(s, Step::Scale(..)))
            .count();
        let scalings = self.steps.len() - sums
            + self
                .outputs
                .iter()
                .filter(|v| matches!(v, Val::Term { exponent, .. } if *exponent != 0))
                .count();
        (sums, scalings)
    }

    /// The program as Rust statements `let t<k> = …;`, one per line behind `indent`, and the
    /// expression of each output. `input(i)` is the expression of input `i`; a scaling is a
    /// product with the power of two as `T::from_i64` or `T::from_ratio`, exact in every
    /// coefficient type (a float's is the same constant, folded).
    pub fn emit(&self, indent: &str, input: &dyn Fn(usize) -> String) -> (String, Vec<String>) {
        let name = |s: Src| match s {
            Src::In(i) => input(i),
            Src::Tmp(k) => format!("t{k}"),
        };
        let mut lets = String::new();
        for (k, step) in self.steps.iter().enumerate() {
            let value = match *step {
                Step::Add(a, b) => format!("{} + {}", name(a), name(b)),
                Step::Sub(a, b) => format!("{} - {}", name(a), name(b)),
                Step::Scale(a, e) => format!("{} * {}", name(a), power(e, false)),
            };
            let _ = writeln!(lets, "{indent}let t{k} = {value};");
        }
        let outputs = self
            .outputs
            .iter()
            .map(|v| match *v {
                Val::Zero => "T::zero()".to_string(),
                Val::Term {
                    src,
                    negative,
                    exponent: 0,
                } => format!("{}{}", if negative { "-" } else { "" }, name(src)),
                Val::Term {
                    src,
                    negative,
                    exponent,
                } => format!("{} * {}", name(src), power(exponent, negative)),
            })
            .collect();
        (lets, outputs)
    }
}

/// `± 2ᵉ` as a constant of the coefficient type `T`.
fn power(e: i32, negative: bool) -> String {
    let sign = if negative { "-" } else { "" };
    if e >= 0 {
        format!("T::from_i64({sign}{})", 1i64 << e)
    } else {
        format!("T::from_ratio({sign}1, {})", 1i64 << -e)
    }
}

/// Builds a [`Linear`] program.
#[derive(Default)]
struct Builder {
    steps: Vec<Step>,
    scaled: HashMap<(Src, i32), Src>,
}

impl Builder {
    fn scale(&mut self, src: Src, e: i32) -> Src {
        if e == 0 {
            return src;
        }
        if let Some(&known) = self.scaled.get(&(src, e)) {
            return known;
        }
        self.steps.push(Step::Scale(src, e));
        let made = Src::Tmp(self.steps.len() - 1);
        self.scaled.insert((src, e), made);
        made
    }

    /// `a + b`. Two values of different powers of two meet at the larger one.
    fn add(&mut self, a: Val, b: Val) -> Val {
        let (
            Val::Term {
                src: sa,
                negative: na,
                exponent: ea,
            },
            Val::Term {
                src: sb,
                negative: nb,
                exponent: eb,
            },
        ) = (a, b)
        else {
            return if a == Val::Zero { b } else { a };
        };
        let exponent = ea.max(eb);
        let (sa, sb) = (self.scale(sa, ea - exponent), self.scale(sb, eb - exponent));
        let (step, negative) = match (na, nb) {
            (false, false) => (Step::Add(sa, sb), false),
            (false, true) => (Step::Sub(sa, sb), false),
            (true, false) => (Step::Sub(sb, sa), false),
            (true, true) => (Step::Add(sa, sb), true),
        };
        self.steps.push(step);
        Val::Term {
            src: Src::Tmp(self.steps.len() - 1),
            negative,
            exponent,
        }
    }

    fn sub(&mut self, a: Val, b: Val) -> Val {
        self.add(a, b.signed(-1))
    }

    /// The Walsh–Hadamard transform in place: `out[w] = Σ_c (−1)^{|w ∧ c|} in[c]`.
    fn hadamard(&mut self, values: &mut [Val]) {
        let mut bit = 1;
        while bit < values.len() {
            for w in (0..values.len()).filter(|w| w & bit == 0) {
                let (u, v) = (values[w], values[w | bit]);
                values[w] = self.add(u, v);
                values[w | bit] = self.sub(u, v);
            }
            bit <<= 1;
        }
    }
}

/// An isomorphism of an algebra, or of its even subalgebra, onto matrices: `blocks` matrices of
/// `size × size` entries in `field`.
#[derive(Clone, Debug)]
pub struct Representation {
    /// What is represented.
    pub part: Part,
    /// The field of the entries.
    pub field: Field,
    /// The size `N` of the matrices.
    pub size: usize,
    /// One matrix, or two.
    pub blocks: usize,
    frame: Frame,
    /// For an even subalgebra: the removed vector `a`, and for each blade `S` of the smaller
    /// algebra (its masks without the bit `a`) the even blade `E` and the sign `τ` of
    /// `∏_{x ∈ S} (e_x e_a) = τ e_E`.
    relabel: Option<(usize, Vec<(u32, i64)>)>,
    ideal: Ideal,
}

/// The mask `s` of `n − 1` bits with a zero bit inserted at `a`.
fn expand(s: u32, a: usize) -> u32 {
    let low = s & ((1 << a) - 1);
    low | (s & !((1 << a) - 1)) << 1
}

/// The mask `m` without its bit `a`.
fn compress(m: u32, a: usize) -> u32 {
    let low = m & ((1 << a) - 1);
    low | (m >> (a + 1)) << a
}

impl Representation {
    /// The representation of `alg` or of its even subalgebra, proved. `None` where the metric
    /// is not one this module handles: basis vectors of square `±1`, orthogonal but for null
    /// pairs with inner product `±1` (so no degenerate algebra, whose matrices would not be
    /// all of them).
    ///
    /// # Panics
    /// When a proof fails: a bug of this module.
    pub fn new(alg: &Algebra, part: Part) -> Option<Representation> {
        let frame = Frame::of(alg)?;
        if part == Part::Even && frame.n == 0 {
            return None;
        }
        frame.prove(alg);
        let (n, negative) = (frame.n, frame.negative);
        let (relabel, ideal) = match part {
            Part::Whole => (None, Ideal::new(n, negative)),
            Part::Even => {
                // Cl⁰(p, q) ≅ Cl(p, q − 1) through a vector of square −1, or Cl(0, p − 1)
                // through one of square +1 when there is none.
                let a = (0..n)
                    .rev()
                    .find(|&i| negative >> i & 1 == 1)
                    .unwrap_or(n - 1);
                let keeps = negative >> a & 1 == 1;
                let reduced = if keeps {
                    compress(negative, a)
                } else {
                    (1u32 << (n - 1)) - 1
                };
                // g_x = e_x e_a, and a blade of the smaller algebra is their product in order.
                let image = |s: u32| -> (u32, i64) {
                    let (mut mask, mut tau) = (0u32, 1i64);
                    for x in (0..n - 1).filter(|x| s >> x & 1 == 1) {
                        for v in [expand(1 << x, a), 1 << a] {
                            tau *= sign(negative, mask, v);
                            mask ^= v;
                        }
                    }
                    (mask, tau)
                };
                let table: Vec<(u32, i64)> = (0..1u32 << (n - 1)).map(image).collect();
                // A homomorphism: g_x g_S ↦ (e_x e_a)(τ e_E), with the smaller algebra's signs
                // on the left; and onto the even blades, each once.
                let mut seen = vec![false; 1 << n];
                for (s, &(e, tau)) in table.iter().enumerate() {
                    assert!(
                        e.count_ones() % 2 == 0 && !std::mem::replace(&mut seen[e as usize], true),
                        "representation: the even relabelling is not a bijection"
                    );
                    for x in 0..n - 1 {
                        let (gx, tx) = table[1usize << x];
                        let (target, tt) = table[s ^ 1 << x];
                        assert!(
                            target == gx ^ e
                                && tt * sign(reduced, 1 << x, s as u32)
                                    == tx * tau * sign(negative, gx, e),
                            "representation: the even relabelling is not a homomorphism"
                        );
                    }
                }
                (Some((a, table)), Ideal::new(n - 1, reduced))
            }
        };
        Some(Representation {
            part,
            field: ideal.field,
            size: ideal.size,
            blocks: ideal.blocks,
            frame,
            relabel,
            ideal,
        })
    }

    /// The number of real numbers in the matrices: `blocks · N² · dim(field)`, the dimension of
    /// what is represented.
    pub fn entries(&self) -> usize {
        self.blocks * self.size * self.size * self.field.dim()
    }

    /// The number of commuting blades in the idempotent: `φ⁻¹` scales by `2⁻ᵏ`.
    pub fn idempotents(&self) -> usize {
        self.ideal.generators.len()
    }

    /// Whether a blade of the declared algebra is represented.
    pub fn holds(&self, mask: u32) -> bool {
        self.part == Part::Whole || mask.count_ones().is_multiple_of(2)
    }

    /// `φ` of a basis blade of the declared algebra, by the definition: its matrix entries
    /// (index `((block N + row) N + column) d + unit`) with their exact values.
    pub fn definition(&self, mask: u32) -> Form {
        assert!(self.holds(mask), "representation: a blade outside the part");
        let mut out = Form::new();
        for (m, c) in self.frame.blade(mask, true) {
            let (blade, s) = match &self.relabel {
                None => (m, 1),
                Some((a, table)) => {
                    // The blade of the smaller algebra whose image is ± e_m.
                    let blade = compress(m, *a);
                    let (image, tau) = table[blade as usize];
                    assert!(image == m, "representation: the relabelling's inverse");
                    (blade, tau)
                }
            };
            for (entry, e) in self.ideal.entries(blade) {
                let term = if s * e < 0 { -c } else { c };
                let sum = out.get(&entry).copied().unwrap_or(Rational::ZERO) + term;
                if sum.is_zero() {
                    out.remove(&entry);
                } else {
                    out.insert(entry, sum);
                }
            }
        }
        out
    }

    /// The program of `φ` on the coefficients of a kind: from its coefficients, in the order
    /// of `from`, to the matrix entries. Verified against [`definition`](Self::definition).
    ///
    /// # Panics
    /// When `from` has a blade that is not represented, or the program is wrong (a bug).
    pub fn forward(&self, from: &Layout) -> Linear {
        let n = self.frame.n;
        let mut b = Builder::default();
        // The coefficients by blade of the declared basis.
        let mut values = vec![Val::Zero; 1 << n];
        for (i, &(mask, s)) in from.blades.iter().enumerate() {
            assert!(self.holds(mask), "representation: a blade outside the part");
            values[mask as usize] = Val::input(i, s);
        }
        // The orthonormal basis, a null pair at a time: with ε the sign of moving a vector
        // between the places o and i,
        //   y(… e₊ …) = x(… eo …)/2 + c ε x(… ei …),  y(… e₋ …) = ε x(… eo …)/2 − c x(… ei …),
        //   y(… e₊ … e₋ …) = −c x(… eo … ei …).
        for &(o, i, c) in &self.frame.pairs {
            for m in 0..1u32 << n {
                let (has_o, has_i) = (m >> o & 1 == 1, m >> i & 1 == 1);
                if has_o && has_i {
                    values[m as usize] = values[m as usize].signed(-c);
                } else if has_o {
                    let other = m ^ 1 << o ^ 1 << i;
                    let eps = if Frame::between(m, o, i) { -1 } else { 1 };
                    let (xo, xi) = (values[m as usize].shifted(-1), values[other as usize]);
                    values[m as usize] = b.add(xo, xi.signed(c * eps));
                    values[other as usize] = b.sub(xo.signed(eps), xi.signed(c));
                }
            }
        }
        let values = self.to_ideal(&values);
        // One transform per coset of the idempotent's group.
        let ideal = &self.ideal;
        let (size, d) = (ideal.size, ideal.field.dim());
        let mut outputs = vec![Val::Zero; self.entries()];
        let mut filled = vec![false; self.entries()];
        for &a in &ideal.cosets {
            let mut arr = vec![Val::Zero; 1 << ideal.generators.len()];
            for (&g, &at) in &ideal.coordinates {
                let m = (a ^ g) as usize;
                arr[at as usize] = values[m].signed(ideal.lambda[m]);
            }
            b.hadamard(&mut arr);
            for column in 0..size {
                let (row, unit, s) = ideal.act(a, column);
                let w = ideal.frequency[column];
                let entry = (row * size + column) * d + unit;
                outputs[entry] = arr[w as usize].signed(s);
                assert!(!std::mem::replace(&mut filled[entry], true));
                if ideal.blocks == 2 {
                    let entry = ((size + row) * size + column) * d + unit;
                    let twist = if a.count_ones() % 2 == 1 { -s } else { s };
                    outputs[entry] = arr[(w ^ ideal.odd) as usize].signed(twist);
                    assert!(!std::mem::replace(&mut filled[entry], true));
                }
            }
        }
        assert!(
            filled.iter().all(|&f| f),
            "representation: an entry without a value"
        );
        let program = Linear {
            inputs: from.len(),
            steps: b.steps,
            outputs,
        };
        // The program is φ: entry by entry, the forms of the definition.
        let forms = program.forms();
        let mut expected = vec![Form::new(); self.entries()];
        for (i, &(mask, s)) in from.blades.iter().enumerate() {
            for (entry, c) in self.definition(mask) {
                expected[entry].insert(i, if s < 0 { -c } else { c });
            }
        }
        assert!(
            forms == expected,
            "representation: the program of φ is not φ"
        );
        program
    }

    /// The coefficients of the orthonormal basis as those of the represented algebra: the
    /// same, or the even ones relabelled.
    fn to_ideal(&self, values: &[Val]) -> Vec<Val> {
        match &self.relabel {
            None => values.to_vec(),
            Some((_, table)) => table
                .iter()
                .map(|&(e, tau)| values[e as usize].signed(tau))
                .collect(),
        }
    }

    /// The program of `φ⁻¹`: from the matrix entries to the coefficients of `to`, a kind of
    /// represented blades: all of them (the kind of an inverse), or some (the kind of a
    /// product that has no others; the steps the rest would need are left out). Verified
    /// against [`definition`](Self::definition): of `φ` of a represented blade it gives one
    /// at that blade's coefficient and zero at the others.
    ///
    /// # Panics
    /// When `to` has a blade that is not represented, or the program is wrong (a bug).
    pub fn backward(&self, to: &Layout) -> Linear {
        let n = self.frame.n;
        let ideal = &self.ideal;
        let (size, d, k) = (ideal.size, ideal.field.dim(), ideal.generators.len());
        assert!(
            to.blades.iter().all(|&(m, _)| self.holds(m)),
            "representation: φ⁻¹ onto a blade outside the part"
        );
        let mut b = Builder::default();
        // The coefficients of the represented algebra, a coset at a time.
        let mut inner = vec![Val::Zero; 1 << ideal.n];
        for &a in &ideal.cosets {
            let mut arr = vec![Val::Zero; 1 << k];
            let mut filled = vec![false; 1 << k];
            for column in 0..size {
                let (row, unit, s) = ideal.act(a, column);
                let w = ideal.frequency[column] as usize;
                arr[w] = Val::input((row * size + column) * d + unit, s);
                assert!(!std::mem::replace(&mut filled[w], true));
                if ideal.blocks == 2 {
                    let w = w ^ ideal.odd as usize;
                    let twist = if a.count_ones() % 2 == 1 { -s } else { s };
                    arr[w] = Val::input(((size + row) * size + column) * d + unit, twist);
                    assert!(!std::mem::replace(&mut filled[w], true));
                }
            }
            assert!(
                filled.iter().all(|&f| f),
                "representation: a character without an entry"
            );
            b.hadamard(&mut arr);
            for (&g, &at) in &ideal.coordinates {
                let m = (a ^ g) as usize;
                inner[m] = arr[at as usize]
                    .signed(ideal.lambda[m])
                    .shifted(-(k as i32));
            }
        }
        // The orthonormal basis of the declared algebra.
        let mut values = match &self.relabel {
            None => inner,
            Some((_, table)) => {
                let mut values = vec![Val::Zero; 1 << n];
                for (s, &(e, tau)) in table.iter().enumerate() {
                    values[e as usize] = inner[s].signed(tau);
                }
                values
            }
        };
        // The declared basis, a null pair at a time:
        //   x(… eo …) = y(… e₊ …) + ε y(… e₋ …),  x(… ei …) = (c/2) (ε y(… e₊ …) − y(… e₋ …)),
        //   x(… eo … ei …) = −c y(… e₊ … e₋ …).
        for &(o, i, c) in self.frame.pairs.iter().rev() {
            for m in 0..1u32 << n {
                let (has_o, has_i) = (m >> o & 1 == 1, m >> i & 1 == 1);
                if has_o && has_i {
                    values[m as usize] = values[m as usize].signed(-c);
                } else if has_o {
                    let other = m ^ 1 << o ^ 1 << i;
                    let eps = if Frame::between(m, o, i) { -1 } else { 1 };
                    let (yp, ym) = (values[m as usize], values[other as usize]);
                    values[m as usize] = b.add(yp, ym.signed(eps));
                    values[other as usize] = b.sub(yp.signed(eps), ym).signed(c).shifted(-1);
                }
            }
        }
        let program = Linear {
            inputs: self.entries(),
            steps: b.steps,
            outputs: to
                .blades
                .iter()
                .map(|&(mask, s)| values[mask as usize].signed(s))
                .collect(),
        }
        .pruned();
        // φ⁻¹ ∘ φ: the matrices of every represented blade (`φ` is onto, so these are all the
        // matrices), in forms of the blades, give each coefficient of `to` its own blade.
        let mut images = vec![Form::new(); self.entries()];
        for mask in (0..1u32 << n).filter(|&m| self.holds(m)) {
            for (entry, c) in self.definition(mask) {
                images[entry].insert(mask as usize, c);
            }
        }
        let expected: Vec<Form> = to
            .blades
            .iter()
            .map(|&(mask, s)| {
                let one = if s < 0 { -Rational::ONE } else { Rational::ONE };
                Form::from([(mask as usize, one)])
            })
            .collect();
        assert!(
            program.apply(&images) == expected,
            "representation: the program of φ⁻¹ is not φ⁻¹"
        );
        program
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small cases by hand: the complex numbers, the quaternions, the double numbers and the
    /// 2 × 2 real matrices.
    #[test]
    fn the_smallest_algebras() {
        let of = |squares: &[i64]| {
            let names = &"123456789"[..squares.len()];
            let alg = Algebra::diagonal(names, squares).unwrap();
            let r = Representation::new(&alg, Part::Whole).unwrap();
            (r.field, r.size, r.blocks)
        };
        assert_eq!(of(&[-1]), (Field::Complex, 1, 1));
        assert_eq!(of(&[-1, -1]), (Field::Quaternion, 1, 1));
        assert_eq!(of(&[1]), (Field::Real, 1, 2));
        assert_eq!(of(&[1, 1]), (Field::Real, 2, 1));
        assert_eq!(of(&[1, -1]), (Field::Real, 2, 1));
        assert_eq!(of(&[1, 1, 1]), (Field::Complex, 2, 1));
        assert_eq!(of(&[-1, -1, -1]), (Field::Quaternion, 1, 2));
    }

    #[test]
    fn masks_expand_and_compress() {
        assert_eq!(expand(0b111, 1), 0b1101);
        assert_eq!(compress(0b1101, 1), 0b111);
        assert_eq!(compress(0b1111, 1), 0b111);
        assert!(!Frame::between(0b1111, 1, 2));
        assert!(!Frame::between(0b0110, 0, 3));
        assert!(Frame::between(0b0100, 0, 3));
    }

    /// A degenerate metric, a vector of square 4 and a null vector with two partners have no
    /// representation here.
    #[test]
    fn unsupported_metrics() {
        let pga = Algebra::diagonal("012", &[0, 1, 1]).unwrap();
        assert!(Representation::new(&pga, Part::Whole).is_none());
        let scaled = Algebra::diagonal("12", &[4, 1]).unwrap();
        assert!(Representation::new(&scaled, Part::Whole).is_none());
        let tangled =
            Algebra::new("123", vec![vec![0, 1, 1], vec![1, 0, 0], vec![1, 0, 0]]).unwrap();
        assert!(Representation::new(&tangled, Part::Whole).is_none());
    }
}
