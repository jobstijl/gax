//! Lower bounds on the multiplications of a sandwich kernel, from the ranks of the flattenings
//! of its coefficient tensor (docs/design.md, ADR-064; the column of docs/kernel-costs.md).
//!
//! A kernel `v >> x` computes outputs `P_l = Σ t[i][j][k][l] v_i v_j x_k`: quadratic in the
//! versor's coefficients, linear in the passenger's. Its coefficients are a tensor, and every
//! way of cutting the tensor's indices in two gives a matrix whose rank a program has to build
//! up, a bounded amount per multiplication. The ranks are taken over `ℤ/p`
//! ([`gax_core::fp::Fp`]), where a rank is never above the rational one: what is derived from
//! them stays a lower bound.

use crate::modp;
use crate::poly::{Poly, Var};
use crate::slp::{Instr, Operand, Program};
use gax_core::Coef;
use gax_core::fp::Fp;
use std::collections::BTreeMap;

/// The part of a kernel's outputs that is quadratic in the versor: a term
/// `c v_i v_j x_k` (`i ≤ j`) of output `l` is `(i, j, k, l, c)`. A kernel without a passenger
/// (the entries of a map's matrix) has `k = 0` throughout.
pub struct Tensor {
    /// The terms, `i ≤ j`.
    terms: Vec<(usize, usize, usize, usize, Fp)>,
    /// The numbers of versor coefficients, passenger coefficients and outputs.
    dims: (usize, usize, usize),
}

impl Tensor {
    /// The tensor of the outputs `polys`, polynomials in the versor's coefficients (the
    /// variables below `nv`) and the passenger's (from `nv` on). Terms without the versor (a
    /// unit versor's kernel may keep `x_k` itself, or a constant) cost no multiplication and
    /// are left out. `None` where a term is neither: not a sandwich kernel.
    pub fn new(polys: &[Poly], nv: Var) -> Option<Tensor> {
        let mut terms = Vec::new();
        let (mut nx, mut versor) = (1, 0);
        for (l, p) in polys.iter().enumerate() {
            for (m, &c) in &p.0 {
                let vs: Vec<usize> =
                    m.0.iter()
                        .filter(|&&v| v < nv)
                        .map(|&v| v as usize)
                        .collect();
                let xs: Vec<usize> =
                    m.0.iter()
                        .filter(|&&v| v >= nv)
                        .map(|&v| (v - nv) as usize)
                        .collect();
                match (vs.as_slice(), xs.as_slice()) {
                    ([], [] | [_]) => {}
                    (&[i, j], x @ ([] | [_])) => {
                        let k = x.first().copied().unwrap_or(0);
                        terms.push((i.min(j), i.max(j), k, l, modp::rational(c)));
                        nx = nx.max(k + 1);
                        versor = versor.max(i.max(j) + 1);
                    }
                    _ => return None,
                }
            }
        }
        Some(Tensor {
            terms,
            dims: (versor, nx, polys.len()),
        })
    }

    /// The tensor of what `prog` computes: [`Tensor::new`] of its polynomials, taken from the
    /// program over `ℤ/p` without expanding it over the rationals (which costs a regeneration
    /// several times what the ranks do). `None` as there, and where a value of the program
    /// has a degree above two in the versor or above one in the passenger.
    pub fn of_program(prog: &Program, nv: Var) -> Option<Tensor> {
        let values = expand(prog, nv)?;
        let mut terms = Vec::new();
        let (mut nx, mut versor) = (1, 0);
        for (l, o) in prog.outputs.iter().enumerate() {
            for (&(a, b, x), &c) in value(o, &values, nv).iter() {
                match (a, b) {
                    (0, 0) => {}
                    (0, _) => return None,
                    _ => {
                        let (i, j) = (a as usize - 1, b as usize - 1);
                        let k = (x as usize).saturating_sub(1);
                        terms.push((i, j, k, l, c));
                        nx = nx.max(k + 1);
                        versor = versor.max(j + 1);
                    }
                }
            }
        }
        Some(Tensor {
            terms,
            dims: (versor, nx, prog.outputs.len()),
        })
    }

    /// The ranks of the five flattenings.
    pub fn ranks(&self) -> Ranks {
        let (nv, nx, nout) = self.dims;
        let half = Fp::one() / Fp::from_i64(2);
        // The symmetric form of `c v_i v_j`: `c` on the diagonal, `c / 2` at `(i, j)` and
        // `(j, i)`.
        let both = |f: &mut dyn FnMut(usize, usize, usize, usize, Fp)| {
            for &(i, j, k, l, c) in &self.terms {
                if i == j {
                    f(i, j, k, l, c);
                } else {
                    f(i, j, k, l, c * half);
                    f(j, i, k, l, c * half);
                }
            }
        };
        let pair = |i: usize, j: usize| i * nv + j;
        let mut versor = Vec::new();
        both(&mut |i, j, k, l, c| versor.push((i, (j * nx + k) * nout + l, c)));
        let mut mixed = Vec::new();
        both(&mut |i, j, k, l, c| mixed.push((i * nx + k, j * nout + l, c)));
        let terms = &self.terms;
        Ranks {
            versor: rank(versor),
            passenger: rank(
                terms
                    .iter()
                    .map(|&(i, j, k, l, c)| (k, pair(i, j) * nout + l, c))
                    .collect(),
            ),
            output: rank(
                terms
                    .iter()
                    .map(|&(i, j, k, l, c)| (l, pair(i, j) * nx + k, c))
                    .collect(),
            ),
            quadratic: rank(
                terms
                    .iter()
                    .map(|&(i, j, k, l, c)| (pair(i, j), k * nout + l, c))
                    .collect(),
            ),
            mixed: rank(mixed),
            versor_coefficients: nv,
            passenger_coefficients: nx,
        }
    }
}

/// A monomial of degree at most two in the versor's coefficients and at most one in the
/// passenger's: the versor's variables, each plus one, the smaller first and zero for none,
/// then the passenger's, numbered from one, or zero.
type Low = (u32, u32, u32);

/// A polynomial over `ℤ/p` in such monomials; no coefficient is zero.
type Sparse = BTreeMap<Low, Fp>;

/// The product of two such monomials, if it is one of them.
fn times(a: Low, b: Low) -> Option<Low> {
    let mut versor = [a.0, a.1, b.0, b.1];
    versor.sort_unstable();
    let ((0, passenger) | (passenger, 0)) = (a.2, b.2) else {
        return None;
    };
    (versor[1] == 0).then_some((versor[2], versor[3], passenger))
}

/// An operand's value among those of the instructions before it.
fn value<'a>(o: &Operand, values: &'a [Sparse], nv: Var) -> std::borrow::Cow<'a, Sparse> {
    use std::borrow::Cow;
    let one = |m: Low, c: Fp| {
        Cow::Owned(if c == Fp::zero() {
            Sparse::new()
        } else {
            Sparse::from([(m, c)])
        })
    };
    match o {
        Operand::Temp(k) => Cow::Borrowed(&values[*k]),
        Operand::Var(v) if *v < nv => one((0, v + 1, 0), Fp::one()),
        Operand::Var(v) => one((0, 0, v - nv + 1), Fp::one()),
        Operand::Const(c) => one((0, 0, 0), modp::rational(*c)),
    }
}

/// What every instruction of `prog` that an output depends on computes, over `ℤ/p` (the others
/// are left empty). `None` where a value is outside [`Low`]'s degrees, or not a polynomial.
fn expand(prog: &Program, nv: Var) -> Option<Vec<Sparse>> {
    let live = prog.live();
    let mut values: Vec<Sparse> = Vec::with_capacity(prog.instrs.len());
    // `a + sign b`.
    let sum = |a: &Sparse, b: &Sparse, sign: Fp| {
        let mut out = a.clone();
        for (m, &c) in b {
            let cell = out.entry(*m).or_insert_with(Fp::zero);
            *cell = *cell + sign * c;
            if *cell == Fp::zero() {
                out.remove(m);
            }
        }
        out
    };
    for (at, instr) in prog.instrs.iter().enumerate() {
        if !live[at] {
            values.push(Sparse::new());
            continue;
        }
        let next = match instr {
            Instr::Add(a, b) => sum(&value(a, &values, nv), &value(b, &values, nv), Fp::one()),
            Instr::Sub(a, b) => sum(&value(a, &values, nv), &value(b, &values, nv), -Fp::one()),
            Instr::Neg(a) => sum(&Sparse::new(), &value(a, &values, nv), -Fp::one()),
            Instr::Mul(a, b) => {
                let (a, b) = (value(a, &values, nv), value(b, &values, nv));
                let mut out = Sparse::new();
                for (ma, &ca) in a.iter() {
                    for (mb, &cb) in b.iter() {
                        let cell = out.entry(times(*ma, *mb)?).or_insert_with(Fp::zero);
                        *cell = *cell + ca * cb;
                    }
                }
                out.retain(|_, c| *c != Fp::zero());
                out
            }
            _ => return None,
        };
        values.push(next);
    }
    Some(values)
}

/// The ranks of the flattenings of a kernel's tensor `t[i][j][k][l]`, symmetric in the versor's
/// two indices `i` and `j`; `k` is the passenger's and `l` the output's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ranks {
    /// `i` against `(j, k, l)`: one slot of the versor against everything else.
    pub versor: usize,
    /// `k` against `(i j, l)`: the passenger against everything else.
    pub passenger: usize,
    /// `l` against `(i j, k)`: the outputs, as polynomials, that are linearly independent.
    pub output: usize,
    /// `i j` against `(k, l)`, the versor as one quadratic slot: the entries of the map's
    /// matrix, as quadratic forms, that are linearly independent.
    pub quadratic: usize,
    /// `(i, k)` against `(j, l)`: a slot of the versor with the passenger against the other
    /// slot with the output.
    pub mixed: usize,
    /// The number of the versor's coefficients (up to the last that occurs).
    pub versor_coefficients: usize,
    /// The number of the passenger's coefficients (one for a kernel without a passenger).
    pub passenger_coefficients: usize,
}

impl Ranks {
    /// A lower bound on the multiplications (of two values that both depend on the inputs) of
    /// any program for the kernel in which no value has a degree above two in the versor or
    /// above one in the passenger, which [`in_model`] checks of a program; ADR-064 has the
    /// derivation. Such a program has four kinds of multiplications, by the degrees of their
    /// factors: `A` of two values linear in the versor, `B` of one linear in the versor and one
    /// linear in the passenger, `C` of one quadratic in the versor and one linear in the
    /// passenger, `D` of one linear in the versor and one of the degrees of kind `B`'s
    /// results. The ranks are those of the outputs' part of degree two in the versor (all of
    /// them, but for a `Unit` versor's kernel, which the unit condition has reduced), to which
    /// only the parts of highest degree of the factors contribute. A rank is at most what the
    /// multiplications can add to it:
    ///
    /// * `passenger ≤ B + C` and `output ≤ C + D`;
    /// * `versor ≤ 2 A + B + D`: a product of two linear forms in the versor, which commute,
    ///   is a symmetric form of rank two, so here a multiplication counts twice;
    /// * `quadratic ≤ min(A, C) + D min(B, m, n)` for `m` and `n` coefficients of the versor
    ///   and the passenger;
    /// * `mixed ≤ 2 A C + D (1 + min(B, m, n))`, of which `A + C ≥ √(2 (mixed − D (1 + …)))`
    ///   is used.
    ///
    /// The bound is the least `A + B + C + D` these allow.
    pub fn lower_bound(&self) -> usize {
        let r = self;
        let cap = r.versor_coefficients.min(r.passenger_coefficients);
        // Past these, a larger `B` or `D` loosens no inequality further.
        let b_max = r.passenger.max(r.versor).max(cap);
        let d_max = r.output.max(r.versor).max(r.quadratic).max(r.mixed);
        let mut best = usize::MAX;
        for b in 0..=b_max {
            for d in 0..=d_max {
                // What the quadratic forms of the multiplications of kind C have to span.
                let q = r.quadratic.saturating_sub(d * b.min(cap));
                let c = r
                    .passenger
                    .saturating_sub(b)
                    .max(r.output.saturating_sub(d))
                    .max(q);
                let a = r.versor.saturating_sub(b + d).div_ceil(2).max(q);
                // 2 A C ≥ n gives A + C ≥ 2 √(A C) ≥ √(2 n).
                let n = 2 * r.mixed.saturating_sub(d * (1 + b.min(cap)));
                let root = n.isqrt() + usize::from(n.isqrt().pow(2) < n);
                best = best.min((a + c).max(root) + b + d);
            }
        }
        best
    }

    /// [`lower_bound`](Self::lower_bound) without the inequality of the mixed flattening: to
    /// tell where that one decides.
    pub fn lower_bound_without_mixed(&self) -> usize {
        Ranks { mixed: 0, ..*self }.lower_bound()
    }

    /// The bound for a kernel without a passenger, the matrix of a map: every multiplication
    /// is of two values linear in the versor and adds one quadratic form to what the entries'
    /// quadratic parts span, and two to the rank of the versor's flattening.
    pub fn lower_bound_of_forms(&self) -> usize {
        self.quadratic.max(self.versor.div_ceil(2))
    }
}

/// A kernel's lower bound beside what its program spends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bound {
    /// The lower bound on the multiplications of two values that both depend on the inputs.
    pub at_least: usize,
    /// Those multiplications of the generated program.
    pub multiplications: usize,
    /// The ranks the bound comes from.
    pub ranks: Ranks,
}

impl Bound {
    /// The bound for the kernel that `program` computes, the versor's coefficients being the
    /// variables below `nv`: of a value path ([`Ranks::lower_bound`]) or, with `forms`, of the
    /// entries of a map's matrix ([`Ranks::lower_bound_of_forms`]). `None` where the program
    /// is outside the model ([`in_model`]) or what it computes is not a sandwich's
    /// polynomials.
    ///
    /// # Panics
    /// When the program has fewer multiplications than its bound: a bug of the bound.
    pub fn of(program: &Program, nv: Var, forms: bool) -> Option<Bound> {
        let multiplications = in_model(program, nv)?;
        let ranks = Tensor::of_program(program, nv)?.ranks();
        // The same from the polynomials over the rationals, in the tests.
        debug_assert_eq!(
            Some(ranks),
            Tensor::new(&program.to_polys(), nv).map(|t| t.ranks())
        );
        let at_least = if forms {
            ranks.lower_bound_of_forms()
        } else {
            ranks.lower_bound()
        };
        assert!(
            at_least <= multiplications,
            "bounds: a program of {multiplications} multiplications, under its lower bound of {at_least}"
        );
        Some(Bound {
            at_least,
            multiplications,
            ranks,
        })
    }
}

/// Whether `prog` is in the model of [`Ranks::lower_bound`]: no value that an output depends on
/// has a degree above two in the versor's coefficients (the variables below `nv`) or above one
/// in the other variables, going by the degrees of its operands (a sum has the larger, a
/// product their sum: nothing is taken to cancel), and there is no division or function call.
/// With it, the number of its multiplications of two values that both depend on the inputs:
/// what the bound is a bound on.
pub fn in_model(prog: &Program, nv: Var) -> Option<usize> {
    // The degrees of each value in the versor and in the rest; a constant has none.
    let mut degrees: Vec<(usize, usize)> = Vec::with_capacity(prog.instrs.len());
    let live = prog.live();
    let mut multiplications = 0;
    for (at, instr) in prog.instrs.iter().enumerate() {
        if !live[at] {
            degrees.push((0, 0));
            continue;
        }
        let of = |o: &Operand| match o {
            Operand::Var(v) if *v < nv => (1, 0),
            Operand::Var(_) => (0, 1),
            Operand::Temp(k) => degrees[*k],
            Operand::Const(_) => (0, 0),
        };
        let degree = match instr {
            Instr::Add(a, b) | Instr::Sub(a, b) => {
                let (x, y) = (of(a), of(b));
                (x.0.max(y.0), x.1.max(y.1))
            }
            Instr::Mul(a, b) => {
                let (x, y) = (of(a), of(b));
                multiplications += usize::from(x != (0, 0) && y != (0, 0));
                (x.0 + y.0, x.1 + y.1)
            }
            Instr::Neg(a) => of(a),
            _ => return None,
        };
        if degree.0 > 2 || degree.1 > 1 {
            return None;
        }
        degrees.push(degree);
    }
    Some(multiplications)
}

/// The rank over `ℤ/p` of the sparse matrix with the entries `(row, column, value)`, entries
/// of one place added up. The matrix is split into the blocks its entries connect (a
/// sandwich's flattenings are close to block diagonal: a product of blades is one blade), and
/// a block much wider than high is first multiplied by a fixed pseudo-random matrix down to
/// its height, which keeps the rank but for a chance of about `height / p`, and never raises
/// it.
fn rank(entries: Vec<(usize, usize, Fp)>) -> usize {
    let mut cells: BTreeMap<(usize, usize), Fp> = BTreeMap::new();
    for (r, c, v) in entries {
        let cell = cells.entry((r, c)).or_insert_with(Fp::zero);
        *cell = *cell + v;
    }
    cells.retain(|_, v| *v != Fp::zero());
    // Rows and columns numbered from zero; the columns after the rows in the union-find.
    let number = |keys: Vec<usize>| -> BTreeMap<usize, usize> {
        let mut keys = keys;
        keys.sort_unstable();
        keys.dedup();
        keys.into_iter().enumerate().map(|(n, k)| (k, n)).collect()
    };
    let rows = number(cells.keys().map(|k| k.0).collect());
    let columns = number(cells.keys().map(|k| k.1).collect());
    let mut parent: Vec<usize> = (0..rows.len() + columns.len()).collect();
    for &(r, c) in cells.keys() {
        let (a, b) = (
            find(&mut parent, rows[&r]),
            find(&mut parent, rows.len() + columns[&c]),
        );
        parent[a] = b;
    }
    let mut blocks: BTreeMap<usize, Vec<(usize, usize, Fp)>> = BTreeMap::new();
    for (&(r, c), &v) in &cells {
        let root = find(&mut parent, rows[&r]);
        blocks
            .entry(root)
            .or_default()
            .push((rows[&r], columns[&c], v));
    }
    blocks
        .values()
        .map(|block| block_rank(block.as_slice()))
        .sum()
}

/// The set of `x` in the union-find `parent`, with its path halved on the way.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// The rank of one block of [`rank`].
fn block_rank(entries: &[(usize, usize, Fp)]) -> usize {
    let local = |keys: Vec<usize>| -> BTreeMap<usize, usize> {
        let mut keys = keys;
        keys.sort_unstable();
        keys.dedup();
        keys.into_iter().enumerate().map(|(n, k)| (k, n)).collect()
    };
    let rows = local(entries.iter().map(|e| e.0).collect());
    let columns = local(entries.iter().map(|e| e.1).collect());
    // The smaller side as rows.
    let flip = rows.len() > columns.len();
    let (height, width) = if flip {
        (columns.len(), rows.len())
    } else {
        (rows.len(), columns.len())
    };
    let place = |e: &(usize, usize, Fp)| {
        let (r, c) = (rows[&e.0], columns[&e.1]);
        if flip { (c, r) } else { (r, c) }
    };
    let sketch = width > 2 * height;
    let mut dense = vec![vec![Fp::zero(); if sketch { height } else { width }]; height];
    for e in entries {
        let (r, c) = place(e);
        if sketch {
            // Column `c` times row `c` of the pseudo-random matrix (splitmix64 of the place).
            for (s, cell) in dense[r].iter_mut().enumerate() {
                let mut z = ((c as u64) << 32 | s as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                *cell = *cell + e.2 * Fp::new(z ^ (z >> 31));
            }
        } else {
            dense[r][c] = e.2;
        }
    }
    eliminate(dense)
}

/// The rank of a dense matrix over `ℤ/p`, by elimination.
fn eliminate(mut m: Vec<Vec<Fp>>) -> usize {
    let width = m.first().map_or(0, Vec::len);
    let mut rank = 0;
    for column in 0..width {
        let Some(pivot) = (rank..m.len()).find(|&r| m[r][column] != Fp::zero()) else {
            continue;
        };
        m.swap(rank, pivot);
        let inverse = Fp::one() / m[rank][column];
        let row = m[rank].clone();
        for other in m.iter_mut().skip(rank + 1) {
            if other[column] != Fp::zero() {
                let f = other[column] * inverse;
                for (x, &y) in other.iter_mut().zip(&row).skip(column) {
                    *x = *x - f * y;
                }
            }
        }
        rank += 1;
        if rank == m.len() {
            break;
        }
    }
    rank
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::{Monomial, Rational};

    fn poly(terms: &[(&[Var], i128)]) -> Poly {
        let mut p = Poly::zero();
        for (vars, c) in terms {
            let mut m = vars.to_vec();
            m.sort_unstable();
            p.add_term(Monomial(m), Rational::int(*c));
        }
        p
    }

    /// The ranks of matrices whose rank is known: a permutation, a matrix of rank one spread
    /// over many columns (the sketch), two blocks.
    #[test]
    fn ranks_of_known_matrices() {
        let one = Fp::one();
        assert_eq!(rank((0..7).map(|i| (i, (3 * i) % 7, one)).collect()), 7);
        assert_eq!(
            rank(
                (0..4)
                    .flat_map(|r| (0..40).map(move |c| (
                        r,
                        c,
                        Fp::from_i64((r as i64 + 1) * (c as i64 + 1))
                    )))
                    .collect()
            ),
            1
        );
        let mut two = vec![(0, 0, one), (0, 1, one), (1, 0, one), (1, 1, one)];
        two.extend((0..3).flat_map(|r| {
            (0..3).map(move |c| (5 + r, 9 + c, Fp::from_i64(if r == c { 2 } else { 1 })))
        }));
        assert_eq!(rank(two), 1 + 3);
        // Entries that cancel leave nothing.
        assert_eq!(rank(vec![(0, 0, one), (0, 0, -one)]), 0);
        // A wide block of full rank keeps it under the sketch.
        assert_eq!(
            rank(
                (0..5)
                    .flat_map(|r| (0..60).map(move |c| (
                        r,
                        c,
                        Fp::from_i64(((r * 61 + c * 7 + r * c * c) % 13) as i64)
                    )))
                    .collect()
            ),
            5
        );
    }

    /// A rotation by a quaternion that need not be unit, `x ↦ q x ~q`, as polynomials: the
    /// versor's coefficients are the variables 0 to 3 (`w, a, b, c`), the vector's 4 to 6.
    fn rotation() -> Vec<Poly> {
        let (w, a, b, c) = (0, 1, 2, 3);
        // Row `l`, column `k` of the matrix, as terms of two versor coefficients.
        let entry = |l: usize, k: usize| -> Vec<(Var, Var, i128)> {
            let u = [a, b, c];
            if l == k {
                let mut t = vec![(w, w, 1)];
                t.extend((0..3).map(|n| (u[n], u[n], if n == l { 1 } else { -1 })));
                t
            } else {
                // The third axis, and the sign of the permutation `(l, k, third)`.
                let third = 3 - l - k;
                let sign = if (k + 3 - l) % 3 == 1 { 1 } else { -1 };
                vec![(u[l], u[k], 2), (w, u[third], -2 * sign)]
            }
        };
        (0..3)
            .map(|l| {
                let mut p = Poly::zero();
                for k in 0..3 {
                    for (i, j, coefficient) in entry(l, k) {
                        let mut m = vec![i, j, 4 + k as Var];
                        m.sort_unstable();
                        p.add_term(Monomial(m), Rational::int(coefficient));
                    }
                }
                p
            })
            .collect()
    }

    /// The flattenings of a quaternion's rotation of a vector: each side is of full rank, and
    /// the nine entries of the matrix are independent quadratic forms.
    #[test]
    fn a_quaternion_rotating_a_vector() {
        let ranks = Tensor::new(&rotation(), 4).expect("a sandwich").ranks();
        assert_eq!(
            (ranks.versor, ranks.passenger, ranks.output, ranks.quadratic),
            (4, 3, 3, 9)
        );
        assert_eq!(
            (ranks.versor_coefficients, ranks.passenger_coefficients),
            (4, 3)
        );
        // Three products of the versor with the vector and three more with the versor would
        // satisfy every inequality: the bound does not see that they cannot be the same ones.
        assert_eq!(ranks.lower_bound(), 6);
    }

    /// The matrix alone: nine independent forms take nine multiplications.
    #[test]
    fn the_matrix_of_a_rotation() {
        let entries: Vec<Poly> = rotation()
            .iter()
            .flat_map(|p| {
                (4..7).map(|x| {
                    let mut entry = Poly::zero();
                    for (m, &c) in &p.0 {
                        if let Some(rest) = m.div(&Monomial::var(x)) {
                            entry.add_term(rest, c);
                        }
                    }
                    entry
                })
            })
            .collect();
        let ranks = Tensor::new(&entries, 4).expect("quadratic forms").ranks();
        assert_eq!((ranks.quadratic, ranks.versor), (9, 4));
        assert_eq!(ranks.lower_bound_of_forms(), 9);
    }

    /// Products of sums, `(v₀ + v₁)(v₂ + v₃) x₀`: one multiplication of each kind suffices, and
    /// the bound says two.
    #[test]
    fn a_kernel_of_rank_one() {
        let p = poly(&[
            (&[0, 2, 4], 1),
            (&[0, 3, 4], 1),
            (&[1, 2, 4], 1),
            (&[1, 3, 4], 1),
        ]);
        let ranks = Tensor::new(&[p], 4).expect("a sandwich").ranks();
        assert_eq!(
            (ranks.versor, ranks.passenger, ranks.output, ranks.quadratic),
            (2, 1, 1, 1)
        );
        assert_eq!(ranks.lower_bound(), 2);
        // A term cubic in the versor is no sandwich.
        assert!(Tensor::new(&[poly(&[(&[0, 0, 1], 1)])], 4).is_none());
    }

    /// Programs in and out of the model.
    #[test]
    fn the_model() {
        let mut prog = Program::default();
        let s = prog.push(Instr::Add(Operand::Var(0), Operand::Var(1)));
        let q = prog.push(Instr::Mul(s, Operand::Var(2)));
        let scaled = prog.push(Instr::Mul(q, Operand::Const(Rational::int(2))));
        let out = prog.push(Instr::Mul(scaled, Operand::Var(4)));
        // A value that no output depends on is not looked at.
        prog.push(Instr::Mul(q, q));
        prog.outputs = vec![out];
        assert_eq!(in_model(&prog, 4), Some(2));
        // A unit versor's kernel, `x₀ − 2 (v₀ v₁) x₀`, is in it: its values need not be
        // homogeneous.
        let mut unit = Program::default();
        let q = unit.push(Instr::Mul(Operand::Var(0), Operand::Var(1)));
        let two = unit.push(Instr::Mul(q, Operand::Const(Rational::int(2))));
        let one = unit.push(Instr::Sub(Operand::Const(Rational::ONE), two));
        let out = unit.push(Instr::Mul(one, Operand::Var(4)));
        unit.outputs = vec![out];
        assert_eq!(in_model(&unit, 4), Some(2));
        let polys = unit.to_polys();
        let ranks = Tensor::new(&polys, 4).expect("a sandwich").ranks();
        assert_eq!(Tensor::of_program(&unit, 4).map(|t| t.ranks()), Some(ranks));
        assert_eq!(
            (ranks.versor, ranks.quadratic, ranks.lower_bound()),
            (2, 1, 2)
        );
        // A value cubic in the versor is outside it, and so is a division.
        let mut cubic = Program::default();
        let q = cubic.push(Instr::Mul(Operand::Var(0), Operand::Var(1)));
        let c = cubic.push(Instr::Mul(q, Operand::Var(2)));
        cubic.outputs = vec![c];
        assert_eq!(in_model(&cubic, 4), None);
        assert!(Tensor::of_program(&cubic, 4).is_none());
        let mut divided = Program::default();
        let d = divided.push(Instr::Div(Operand::Var(4), Operand::Var(0)));
        divided.outputs = vec![d];
        assert_eq!(in_model(&divided, 4), None);
    }
}
