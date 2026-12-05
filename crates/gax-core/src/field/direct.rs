//! A sparse direct solver for square field maps and block systems of two fields: LU with
//! partial pivoting after a minimum-degree ordering of the sites.
//!
//! The method is the left-looking LU of Gilbert and Peierls, as in Davis's `CSparse` (`cs_lu`):
//! each column of `L` and `U` comes from a sparse triangular solve whose nonzero pattern is
//! found by a depth-first search in the graph of `L`, so the work is proportional to the
//! arithmetic. The columns are taken site by site in a minimum-degree order of the sites, which
//! keeps the factors of meshes sparse; the rows are chosen by threshold partial pivoting,
//! preferring the diagonal while it is within a factor of 10 of the column's largest candidate.

extern crate std;

use super::solve::{flatten, unflatten};
use super::{Field, SparseMap};
use crate::coef::{Coef, Kept, Real, Rule, Shared};
use crate::kind::{Extensor, Kind};
use core::fmt;
use core::marker::PhantomData;
use core::ops::Range;
use std::vec;
use std::vec::Vec;

/// A diagonal entry within this factor of the column's largest candidate pivot is taken as the
/// pivot: it keeps the order (and so the sparsity) for little loss of stability.
const DIAGONAL_PREFERENCE: f64 = 0.1;

/// The factorization of a field map found no pivot: the map is singular. `site` and `blade` name
/// the unknown (an input site and a coefficient of its kind) whose column had no nonzero left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Singular {
    /// The input site of the column.
    pub site: usize,
    /// The coefficient of the site's kind.
    pub blade: usize,
}

impl fmt::Display for Singular {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the field map is singular: no pivot for site {}, blade {}",
            self.site, self.blade
        )
    }
}

impl core::error::Error for Singular {}

/// A sparse matrix in compressed columns.
#[derive(Clone, Debug)]
struct Csc<T> {
    /// Column `j`'s entries are `p[j]..p[j + 1]`.
    p: Vec<usize>,
    /// Their rows.
    i: Vec<usize>,
    /// Their values.
    x: Vec<T>,
}

/// The factors of `P A Q = L U`, on flattened coefficients.
#[derive(Clone, Debug)]
pub(super) struct Factors<T> {
    /// The columns' order: factor column `k` is unknown `q[k]`.
    q: Vec<usize>,
    /// The rows' order: unknown row `i` is factor row `pinv[i]`.
    pinv: Vec<usize>,
    /// Unit lower triangular, its diagonal stored first in each column, rows in factor order.
    l: Csc<T>,
    /// Upper triangular, its diagonal stored last in each column.
    u: Csc<T>,
    /// On tape values, where the factors were made by their rule (ADR-079): the block of the
    /// tape that keeps them for the pullbacks of their solves. The factors here are then those
    /// of the numbers without their history.
    kept: Option<Shared>,
}

/// The sparse LU factorization of a square field map: `P A Q = L U` on the block matrix of its
/// coefficients. Factor once with [`SparseMap::factor`], then [`solve`](Self::solve) for as
/// many right-hand sides as needed (the steps of an implicit time integration, the columns of
/// a block). The unknowns are values of `K`, the right-hand sides values of `B`: the kind
/// itself for a map of a kind to itself, its complement for a correlation, any kind of the same
/// size for other square cells.
///
/// ```
/// use gax::field::{Field, SparseMap};
/// use gax::pga3d::{Plane, Scalar};
///
/// // A saddle-point system, which conjugate gradients cannot solve: two coupled sites and a
/// // constraint that their sum vanishes, [[2, 1, 1], [1, 3, 1], [1, 1, 0]].
/// let s = Scalar::<(), f64>::new;
/// let w = [[2.0, 1.0, 1.0], [1.0, 3.0, 1.0], [1.0, 1.0, 0.0]];
/// let (mut cells, mut rows, mut cols) = (vec![], vec![], vec![]);
/// for i in 0..3 {
///     for j in 0..3 {
///         if w[i][j] != 0.0 {
///             cells.push(s(w[i][j]) * Plane::slot());
///             rows.push(i);
///             cols.push(j);
///         }
///     }
/// }
/// let map = SparseMap::new(cells, rows, cols, (3, 3));
/// let lu = map.factor().expect("nonsingular");
/// let b = Field::from_fn(3, |i| Plane::new(1.0, i as f64, 0.0, 0.0));
/// let x = lu.solve(&b);
/// let r = &map.of(&x) - &b;
/// assert!(r.dot(&r) < 1e-28);
/// ```
#[derive(Clone, Debug)]
pub struct SparseLu<K: Kind, T, B: Kind = K> {
    sites: usize,
    factors: Factors<T>,
    marker: PhantomData<(K, B)>,
}

impl<K: Kind, T: Real, B: Kind> SparseLu<K, T, B> {
    /// The number of sites.
    #[must_use]
    pub fn sites(&self) -> usize {
        self.sites
    }

    /// The number of stored entries of `L` and `U` together (the fill): a measure of the
    /// factorization's memory and of the cost of a solve.
    #[must_use]
    pub fn fill(&self) -> usize {
        self.factors.fill()
    }

    /// Solve `A x = b` with the factors.
    ///
    /// # Panics
    /// If `b` is not over the map's sites.
    #[must_use]
    #[track_caller]
    pub fn solve(&self, b: &Field<B::Mv<(), T>>) -> Field<K::Mv<(), T>> {
        assert!(
            b.len() == self.sites,
            "a factored field map over {} sites solved against a field over {} sites",
            self.sites,
            b.len()
        );
        unflatten(&self.factors.solve(&flatten(b)))
    }

    /// `A x = b` on flattened coefficients (`site * K::N + blade`).
    pub(super) fn solve_flat(&self, b: &[T]) -> Vec<T> {
        self.factors.solve(b)
    }
}

impl<T: Real> Factors<T> {
    pub(super) fn fill(&self) -> usize {
        self.l.i.len() + self.u.i.len()
    }

    /// `A x = b` on flattened coefficients. With factors made by their rule (tape values,
    /// ADR-079), one call of the tape: the substitutions on the numbers without their history,
    /// and `x` recorded as a function of `b` and of the map's entries.
    pub(super) fn solve(&self, b: &[T]) -> Vec<T> {
        if const { T::RECORDS_RULES }
            && let Some(shared) = self.kept
        {
            let plain: Vec<T> = b.iter().map(|v| v.unrecorded()).collect();
            let mut x = self.substitute(&plain);
            let (values, integers) = (core::iter::empty(), core::iter::empty());
            T::recorded_rule::<Solve>(Some(shared), b.iter().copied(), values, integers, &mut x);
            return x;
        }
        self.substitute(b)
    }

    /// `A x = b` by the two substitutions.
    fn substitute(&self, b: &[T]) -> Vec<T> {
        let n = self.q.len();
        let mut y = vec![T::zero(); n];
        for (i, &v) in b.iter().enumerate() {
            y[self.pinv[i]] = v;
        }
        // L y' = P b, L unit lower triangular.
        for j in 0..n {
            let yj = y[j];
            if yj != T::zero() {
                for p in self.l.p[j] + 1..self.l.p[j + 1] {
                    y[self.l.i[p]] = (-self.l.x[p]).mul_add(yj, y[self.l.i[p]]);
                }
            }
        }
        // U x' = y'.
        for j in (0..n).rev() {
            let last = self.u.p[j + 1] - 1;
            y[j] = y[j] / self.u.x[last];
            let yj = y[j];
            if yj != T::zero() {
                for p in self.u.p[j]..last {
                    y[self.u.i[p]] = (-self.u.x[p]).mul_add(yj, y[self.u.i[p]]);
                }
            }
        }
        // x = Q x'.
        let mut x = vec![T::zero(); n];
        for (k, &col) in self.q.iter().enumerate() {
            x[col] = y[k];
        }
        x
    }

    /// Keep these factors, made from the `entries` `(row, column, value)` of the map without
    /// their history, on the tape for the pullbacks of their solves ([`Solve`]).
    fn keep(&self, entries: &[(usize, usize, T)]) -> Option<Shared> {
        let n = self.q.len();
        let (l, u) = (&self.l, &self.u);
        let sizes = [n, entries.len(), l.i.len(), u.i.len()];
        assert!(
            sizes.iter().all(|&size| u32::try_from(size).is_ok()),
            "a factorization of {sizes:?} unknowns, entries and factor entries is too large for a tape"
        );
        let narrow = |i: &usize| *i as u32;
        let integers = sizes
            .iter()
            .chain(&self.q)
            .chain(&self.pinv)
            .chain(&l.p)
            .chain(&l.i)
            .chain(&u.p)
            .chain(&u.i)
            .chain(entries.iter().map(|(row, _, _)| row))
            .chain(entries.iter().map(|(_, column, _)| column))
            .map(narrow);
        // The pullback multiplies by the pivots' reciprocals.
        let upper = (0..n).flat_map(|j| {
            let last = u.p[j + 1] - 1;
            (u.p[j]..=last).map(move |p| if p == last { u.x[p].recip() } else { u.x[p] })
        });
        T::keep(
            entries.iter().map(|&(_, _, value)| value),
            l.x.iter().copied().chain(upper),
            integers,
        )
    }
}

/// The implicit rule of a direct solve `A x = b` by kept factors (ADR-079): with the outputs'
/// adjoints `w`, `λ = A⁻ᵀ w` by one transposed solve, `b̄ = λ`, and `Ā = −λ ⊗ x` on the
/// entries the map has. Its shared block is [`Factors::keep`]'s: the sizes, the two orders,
/// the factors' patterns and the entries' rows and columns, and the factors' values with the
/// pivots as reciprocals; its own values are the solution `x`.
struct Solve;

impl Rule for Solve {
    fn pull<V: Coef>(shared: Kept<'_, V>, own: Kept<'_, V>, w: &[V], back: &mut [V]) {
        let at = |i: u32| i as usize;
        let (sizes, rest) = shared.integers.split_at(4);
        let [n, entries, lower, upper] = [0, 1, 2, 3].map(|k| at(sizes[k]));
        let (q, rest) = rest.split_at(n);
        let (pinv, rest) = rest.split_at(n);
        let (lp, rest) = rest.split_at(n + 1);
        let (li, rest) = rest.split_at(lower);
        let (up, rest) = rest.split_at(n + 1);
        let (ui, rest) = rest.split_at(upper);
        let (rows, columns) = rest.split_at(entries);
        let (lx, ux) = shared.values.split_at(lower);
        let x = own.values;
        // `Aᵀ = Q Uᵀ Lᵀ P`: `t = Qᵀ w`, then `Uᵀ` forwards and `Lᵀ` backwards, in place.
        let mut t: Vec<V> = q.iter().map(|&column| w[at(column)]).collect();
        for j in 0..n {
            let last = at(up[j + 1]) - 1;
            let mut sum = t[j];
            for p in at(up[j])..last {
                sum = (-ux[p]).mul_add(t[at(ui[p])], sum);
            }
            t[j] = sum * ux[last];
        }
        for j in (0..n).rev() {
            let mut sum = t[j];
            for p in at(lp[j]) + 1..at(lp[j + 1]) {
                sum = (-lx[p]).mul_add(t[at(li[p])], sum);
            }
            t[j] = sum;
        }
        // `λ = Pᵀ t`: the right-hand side's adjoint, and with `x` the entries'.
        let (lambda, cells) = back.split_at_mut(n);
        for (l, &row) in lambda.iter_mut().zip(pinv) {
            *l = t[at(row)];
        }
        for ((cell, &row), &column) in cells.iter_mut().zip(rows).zip(columns) {
            *cell = -(lambda[at(row)] * x[at(column)]);
        }
    }
}

/// A square block matrix being assembled from field maps: its entries by column, and the graph
/// of its sites (the unknowns' sites, each with a range of columns and rows).
pub(super) struct Assembly<T> {
    by_col: Vec<Vec<(usize, T)>>,
    /// Each site's first unknown, and its number of coefficients.
    sites: Vec<(usize, usize)>,
    graph: Vec<Vec<usize>>,
}

impl<T: Real> Assembly<T> {
    /// Sites in groups of `count` sites of `blades` coefficients each, one after the other.
    pub(super) fn new(groups: &[(usize, usize)]) -> Self {
        let mut sites = Vec::new();
        let mut next = 0;
        for &(count, blades) in groups {
            for _ in 0..count {
                sites.push((next, blades));
                next += blades;
            }
        }
        Assembly {
            by_col: (0..next).map(|_| Vec::new()).collect(),
            graph: (0..sites.len()).map(|_| Vec::new()).collect(),
            sites,
        }
    }

    /// The couplings of `map`, its rows at site `rows` onwards and its columns at `cols`.
    pub(super) fn add<C, A>(&mut self, map: &SparseMap<C>, rows: usize, cols: usize)
    where
        C: Extensor<Slots = (A,), Coef = T>,
        A: Kind,
    {
        for (r, c, cell) in map.couplings() {
            let (r, c) = (rows + r, cols + c);
            let (row0, col0) = (self.sites[r].0, self.sites[c].0);
            if r != c {
                self.graph[r].push(c);
                self.graph[c].push(r);
            }
            let cell = cell.coeffs().as_ref();
            for (o, row) in cell.iter().enumerate() {
                for (i, &v) in row.as_ref().iter().enumerate() {
                    if v != T::zero() {
                        self.by_col[col0 + i].push((row0 + o, v));
                    }
                }
            }
        }
    }

    /// The factors, the columns taken site by site in minimum-degree order. On tape values
    /// with the rules on (ADR-079), the factors of the numbers without their history, kept on
    /// the tape with the entries they came from: their solves are then one call each.
    pub(super) fn factor(mut self) -> Result<Factors<T>, Singular> {
        if const { T::RECORDS_RULES } && T::rules() {
            let columns = self.by_col.iter().enumerate();
            let entries: Vec<(usize, usize, T)> = columns
                .flat_map(|(column, rows)| {
                    rows.iter().map(move |&(row, value)| (row, column, value))
                })
                .collect();
            for (_, value) in self.by_col.iter_mut().flatten() {
                *value = value.unrecorded();
            }
            let mut factors = self.eliminate()?;
            factors.kept = factors.keep(&entries);
            return Ok(factors);
        }
        self.eliminate()
    }

    /// The factors by elimination.
    fn eliminate(self) -> Result<Factors<T>, Singular> {
        let Assembly {
            by_col,
            sites,
            mut graph,
        } = self;
        for a in &mut graph {
            a.sort_unstable();
            a.dedup();
        }
        let a = compress(by_col);
        let order = minimum_degree(graph);
        let q: Vec<usize> = order
            .iter()
            .flat_map(|&s| {
                let (start, blades) = sites[s];
                start..start + blades
            })
            .collect();
        let (l, u, pinv) = lu(&a, &q, |col| {
            let site = sites.partition_point(|&(start, _)| start <= col) - 1;
            Singular {
                site,
                blade: col - sites[site].0,
            }
        })?;
        Ok(Factors {
            q,
            pinv,
            l,
            u,
            kept: None,
        })
    }
}

/// Entries by column into compressed columns, duplicates summed.
fn compress<T: Real>(by_col: Vec<Vec<(usize, T)>>) -> Csc<T> {
    let mut p = Vec::with_capacity(by_col.len() + 1);
    let (mut rows, mut vals) = (Vec::new(), Vec::new());
    for mut col in by_col {
        p.push(rows.len());
        col.sort_by_key(|e| e.0);
        for (r, v) in col {
            if rows.len() > *p.last().expect("pushed") && *rows.last().expect("nonempty") == r {
                let last = vals.len() - 1;
                vals[last] = vals[last] + v;
            } else {
                rows.push(r);
                vals.push(v);
            }
        }
    }
    p.push(rows.len());
    Csc {
        p,
        i: rows,
        x: vals,
    }
}

impl<C, A, B, T> SparseMap<C>
where
    C: Extensor<Kind = B, Slots = (A,), Coef = T>,
    A: Kind,
    B: Kind,
    T: Real,
{
    /// The sparse LU factorization of this square map's block matrix, for
    /// [`SparseLu::solve`]: any nonsingular map, symmetric or not, definite or not, such as a
    /// saddle-point system of constraints, and of any square cells: a kind to itself, to its
    /// complement (a correlation), or to any kind of its size. The sites are ordered by minimum
    /// degree, so the factors of meshes stay sparse. For scalar coefficients.
    ///
    /// # Errors
    /// [`Singular`] if a column has no nonzero pivot left: the map is singular. (No relative
    /// tolerance: shift-and-invert eigensolvers factor nearly singular maps on purpose.)
    ///
    /// # Panics
    /// If the map or its cells are not square.
    #[track_caller]
    pub fn factor(&self) -> Result<SparseLu<A, T, B>, Singular> {
        assert!(
            self.shape.0 == self.shape.1 && A::N == B::N,
            "factoring needs a square field map, not {} <- {} sites of {} <- {} coefficients",
            self.shape.0,
            self.shape.1,
            B::N,
            A::N
        );
        let mut assembly = Assembly::new(&[(self.shape.0, A::N)]);
        assembly.add(self, 0, 0);
        Ok(SparseLu {
            sites: self.shape.0,
            factors: assembly.factor()?,
            marker: PhantomData,
        })
    }

    /// Solve `self.of(x) == b` exactly, by [`factor`](Self::factor) and
    /// [`SparseLu::solve`]: any nonsingular square map. Factor once with `factor` to solve for
    /// several right-hand sides.
    ///
    /// ```
    /// use gax::field::{Field, SparseMap};
    /// use gax::pga2d::{Scalar, intrinsic::Pseudoscalar};
    /// // A correlation, potentials to amounts (numga's `Amount- <- Scalar+`: a conductance of two
    /// // sites tied to ground), solved as it is, with no dual taken.
    /// let g = Pseudoscalar::<(), f64>::new(1.0) * Scalar::slot();
    /// let conductance = SparseMap::from_triples(
    ///     [(0, 0, g * 2.0), (0, 1, -g), (1, 0, -g), (1, 1, g * 2.0)],
    ///     (2, 2),
    /// );
    /// let amounts = Field::from_fn(2, |i| Pseudoscalar::new(1.0 + i as f64));
    /// let potentials: Field<Scalar<(), f64>> = conductance.solve_direct(&amounts);
    /// assert!((&conductance.of(&potentials) - &amounts).norm() < 1e-15);
    /// // Conjugate gradients solves it too, in the pairing of amounts with potentials.
    /// assert!((&conductance.solve(&amounts) - &potentials).norm() < 1e-14);
    /// ```
    ///
    /// # Panics
    /// If the map is not square, `b` is not over its sites, or the map is singular.
    #[must_use]
    #[track_caller]
    pub fn solve_direct(&self, b: &Field<B::Mv<(), T>>) -> Field<A::Mv<(), T>> {
        match self.factor() {
            Ok(lu) => lu.solve(b),
            Err(e) => panic!("SparseMap::solve_direct: {e}"),
        }
    }

    /// [`solve_direct`](Self::solve_direct), or `None` where the map is singular (a column with
    /// no nonzero pivot, as [`factor`](Self::factor) finds it) or the solution is not finite.
    ///
    /// ```
    /// use gax::field::{Field, SparseMap};
    /// use gax::vga3d::{Scalar, Vector};
    /// let s = Scalar::<(), f64>::new;
    /// let b = Field::from_fn(2, |_| Vector::new(1.0, 0.0, 0.0));
    /// // Indefinite, which conjugate gradients cannot solve, but regular.
    /// let signs = Field::from_fn(2, |i| s(if i == 0 { 1.0 } else { -1.0 }));
    /// let indefinite = &SparseMap::from_diagonal(&signs) * Vector::slot();
    /// assert!(indefinite.try_solve_direct(&b).is_some());
    /// // Two sites coupled only through their sum: singular.
    /// let sum = SparseMap::new(vec![s(1.0); 4], vec![0, 0, 1, 1], vec![0, 1, 0, 1], (2, 2));
    /// assert!((&sum * Vector::slot()).try_solve_direct(&b).is_none());
    /// ```
    ///
    /// # Panics
    /// If the map is not square, or `b` is not over its sites.
    #[must_use]
    #[track_caller]
    pub fn try_solve_direct(&self, b: &Field<B::Mv<(), T>>) -> Option<Field<A::Mv<(), T>>> {
        let x = self.factor().ok()?.solve(b);
        x.sites().iter().all(Extensor::is_finite).then_some(x)
    }
}

/// The sites in minimum-degree order: one at a time, the site with the fewest neighbours left
/// in the elimination graph, its neighbours then joined into a clique (the fill its
/// elimination makes). Ties go to the lower site, so the order is deterministic.
fn minimum_degree(adj: Vec<Vec<usize>>) -> Vec<usize> {
    use core::cmp::Reverse;
    use std::collections::BinaryHeap;
    let n = adj.len();
    let mut adj = adj;
    let mut eliminated = vec![false; n];
    let mut degree: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..n).map(|v| Reverse((degree[v], v))).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((d, v))) = heap.pop() {
        if eliminated[v] || d != degree[v] {
            continue; // a stale entry
        }
        eliminated[v] = true;
        order.push(v);
        let clique = core::mem::take(&mut adj[v]);
        for &u in &clique {
            // u's neighbours, less v, joined with the rest of the clique.
            let merged = union_without(&adj[u], &clique, u, v);
            degree[u] = merged.len();
            adj[u] = merged;
            heap.push(Reverse((degree[u], u)));
        }
    }
    order
}

/// The sorted union of `a` and `b`, without `skip` and `gone`.
fn union_without(a: &[usize], b: &[usize], skip: usize, gone: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let next = match (a.get(i), b.get(j)) {
            (Some(&x), Some(&y)) if x == y => {
                i += 1;
                j += 1;
                x
            }
            (Some(&x), Some(&y)) if x < y => {
                i += 1;
                x
            }
            (Some(&x), None) => {
                i += 1;
                x
            }
            (Some(_) | None, Some(&y)) => {
                j += 1;
                y
            }
            (None, None) => break,
        };
        if next != skip && next != gone {
            out.push(next);
        }
    }
    out
}

/// Left-looking LU with threshold partial pivoting, the columns of `a` taken in the order `q`:
/// `(L, U, pinv)`. `singular` names the unknown of a column with no pivot.
#[allow(clippy::type_complexity)]
fn lu<T: Real>(
    a: &Csc<T>,
    q: &[usize],
    singular: impl Fn(usize) -> Singular,
) -> Result<(Csc<T>, Csc<T>, Vec<usize>), Singular> {
    let n = q.len();
    let none = usize::MAX;
    let nnz = a.i.len();
    let mut l = Csc {
        p: Vec::with_capacity(n + 1),
        i: Vec::with_capacity(2 * nnz + n),
        x: Vec::with_capacity(2 * nnz + n),
    };
    let mut u = Csc {
        p: Vec::with_capacity(n + 1),
        i: Vec::with_capacity(2 * nnz + n),
        x: Vec::with_capacity(2 * nnz + n),
    };
    let mut pinv = vec![none; n];
    let mut x = vec![T::zero(); n];
    let mut pattern = Vec::with_capacity(n);
    let mut search = Reach::new(n);
    let tol = T::from_f64(DIAGONAL_PREFERENCE);
    for (k, &col) in q.iter().enumerate() {
        l.p.push(l.i.len());
        u.p.push(u.i.len());
        // x = L \ A(:, col) on the rows reachable from the column's pattern.
        search.reach(&l, a, col, &pinv, &mut pattern);
        for p in a.p[col]..a.p[col + 1] {
            x[a.i[p]] = a.x[p];
        }
        // Topological order: a row's column of L is applied before the rows it reaches.
        for &j in pattern.iter().rev() {
            let jj = pinv[j];
            if jj == none {
                continue;
            }
            let xj = x[j];
            if xj == T::zero() {
                continue;
            }
            for p in l.p[jj] + 1..l.p[jj + 1] {
                x[l.i[p]] = (-l.x[p]).mul_add(xj, x[l.i[p]]);
            }
        }
        // The rows already pivotal go to U; of the others, the pivot.
        let (mut pivot_row, mut largest) = (none, T::zero());
        for &i in &pattern {
            if pinv[i] == none {
                let v = x[i].abs();
                if T::all_lt(largest, v) {
                    largest = v;
                    pivot_row = i;
                }
            } else if x[i] != T::zero() {
                u.i.push(pinv[i]);
                u.x.push(x[i]);
            }
        }
        if pivot_row == none {
            return Err(singular(col));
        }
        // The diagonal, if it is close enough to the largest.
        if pinv[col] == none && !T::all_lt(x[col].abs(), tol * largest) {
            pivot_row = col;
        }
        let pivot = x[pivot_row];
        u.i.push(k);
        u.x.push(pivot);
        pinv[pivot_row] = k;
        l.i.push(pivot_row);
        l.x.push(T::one());
        let inv = pivot.recip();
        for &i in &pattern {
            if pinv[i] == none && x[i] != T::zero() {
                l.i.push(i);
                l.x.push(x[i] * inv);
            }
            x[i] = T::zero();
        }
    }
    l.p.push(l.i.len());
    u.p.push(u.i.len());
    // L's rows in factor order.
    for i in &mut l.i {
        *i = pinv[*i];
    }
    Ok((l, u, pinv))
}

/// Depth-first search for the nonzero pattern of a sparse triangular solve.
struct Reach {
    marked: Vec<bool>,
    /// The rows on the path, each with the entries of its column of `L` still to visit.
    stack: Vec<(usize, Range<usize>)>,
}

impl Reach {
    fn new(n: usize) -> Self {
        Reach {
            marked: vec![false; n],
            stack: Vec::new(),
        }
    }

    /// The rows reachable from column `col` of `a` through the columns of `l` already
    /// computed, in reverse topological order (finish order), into `pattern`.
    fn reach<T>(
        &mut self,
        l: &Csc<T>,
        a: &Csc<T>,
        col: usize,
        pinv: &[usize],
        pattern: &mut Vec<usize>,
    ) {
        pattern.clear();
        for &start in &a.i[a.p[col]..a.p[col + 1]] {
            if self.marked[start] {
                continue;
            }
            self.marked[start] = true;
            self.stack.push((start, below(l, pinv, start)));
            while let Some((j, rest)) = self.stack.last_mut() {
                let marked = &mut self.marked;
                // Descend into the next unmarked row, or finish `j`.
                if let Some(p) = rest.find(|&p| !marked[l.i[p]]) {
                    let i = l.i[p];
                    marked[i] = true;
                    self.stack.push((i, below(l, pinv, i)));
                } else {
                    pattern.push(*j);
                    self.stack.pop();
                }
            }
        }
        for &j in pattern.iter() {
            self.marked[j] = false;
        }
    }
}

/// The entries of row `j`'s column of `L` past its diagonal (none if `j` is not pivotal).
fn below<T>(l: &Csc<T>, pinv: &[usize], j: usize) -> Range<usize> {
    match pinv.get(j) {
        Some(&jj) if jj != usize::MAX => l.p[jj] + 1..l.p[jj + 1],
        _ => 0..0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::exact::{Exact, Uniform, by_operations, first, second};
    use crate::tape::{Var, usage};

    /// The matrix with the `entries` `(row, column, value)`, over `sites` sites of `blades`
    /// unknowns each, as the maps' cells would assemble it.
    fn assembly<T: Real>(
        sites: usize,
        blades: usize,
        entries: &[(usize, usize, T)],
    ) -> Assembly<T> {
        let mut assembly = Assembly::new(&[(sites, blades)]);
        for &(row, column, value) in entries {
            assembly.by_col[column].push((row, value));
            let (r, c) = (row / blades, column / blades);
            if r != c {
                assembly.graph[r].push(c);
                assembly.graph[c].push(r);
            }
        }
        assembly
    }

    /// Where the test's matrix of four sites of two unknowns has entries: every site's own
    /// block, some couplings between sites (not symmetric), and one place twice.
    fn pattern() -> Vec<(usize, usize)> {
        let mut at = Vec::new();
        for site in 0..4 {
            for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                at.push((2 * site + a, 2 * site + b));
            }
        }
        for (r, c) in [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (0, 3)] {
            at.push((2 * r, 2 * c + 1));
            at.push((2 * r + 1, 2 * c));
        }
        at.push((3, 3));
        at
    }

    /// A polynomial of the solutions of `A x = b`, `A y = c` and `A z = 1` by one
    /// factorization. The inputs are the entries of `A` at [`pattern`] and then `b` and `c`;
    /// one more entry is a constant.
    fn solved<T: Real>(inputs: &[T]) -> T {
        let at = pattern();
        let (values, sides) = inputs.split_at(at.len());
        let mut entries: Vec<(usize, usize, T)> = at
            .iter()
            .zip(values)
            .map(|(&(row, column), &value)| (row, column, value))
            .collect();
        entries.push((5, 0, T::from_i64(3)));
        let factors = assembly(4, 2, &entries).factor().expect("a regular matrix");
        let (x, y) = (factors.solve(&sides[..8]), factors.solve(&sides[8..]));
        let z = factors.solve(&[T::one(); 8]);
        (0..8).fold(T::zero(), |sum, k| {
            sum + x[k] * y[(k + 3) % 8] * z[k] + x[k] * T::from_i64(k as i64 + 1)
        })
    }

    /// Law T: the tape's derivative through a direct solve by its rule is the derivative of
    /// the elimination recorded operation by operation, exactly over `ℤ/p`, at first and at
    /// second order; with an entry that is zero here and not nearby, an entry in two parts and
    /// a constant one, two recorded right-hand sides and a constant one.
    #[test]
    fn the_rule_is_the_recorded_elimination_exactly() {
        let mut uniform = Uniform(0x00d1_ec75);
        let entries = pattern().len();
        for round in 0..6 {
            let mut x: Vec<Exact> = (0..entries + 16).map(|_| uniform.next()).collect();
            // A coupling, a diagonal entry, a part of the doubled place: zero at this point.
            x[[17, 3, entries - 1, 22, 9, 29][round]] = Exact::zero();
            let v: Vec<Exact> = (0..x.len()).map(|_| uniform.next()).collect();
            let rule = first(solved, &x);
            // The inputs; three calls of eight outputs and an entry; the polynomial's forty.
            assert_eq!(usage::<Exact>().operations, x.len() + 3 * 9 + 40);
            let recorded = by_operations(|| first(solved, &x));
            assert!(usage::<Exact>().operations > 2 * (x.len() + 3 * 9 + 40));
            assert_eq!(rule, recorded);
            assert!(rule.1.iter().filter(|g| **g != Exact::zero()).count() > x.len() - 4);
            assert_eq!(
                second(solved, &x, &v),
                by_operations(|| second(solved, &x, &v))
            );
        }
    }

    /// A singular matrix is the error it is in floats, with the rule and without, and leaves
    /// nothing on the tape.
    #[test]
    fn a_singular_matrix_is_an_error_under_the_rule() {
        // The second column is twice the first: its pivot is exactly zero.
        let failed = |x: &[Var<Exact>]| {
            let entries = [
                (0, 0, x[0]),
                (1, 0, x[1]),
                (0, 1, x[0] + x[0]),
                (1, 1, x[1] + x[1]),
            ];
            let error = assembly(2, 1, &entries).factor().map(|_| ()).unwrap_err();
            assert_eq!(error, Singular { site: 1, blade: 0 });
            x[0]
        };
        let at = [Exact::from_i64(3), Exact::from_i64(5)];
        let (_, slope) = first(failed, &at);
        assert_eq!(slope, [Exact::one(), Exact::zero()]);
        // The two inputs and the two sums.
        assert_eq!(
            (usage::<Exact>().operations, usage::<Exact>().bytes),
            (4, 4 * 40)
        );
        let _ = by_operations(|| first(failed, &at));
        // In floats the same error.
        let entries = [(0, 0, 4.0), (1, 0, 2.0), (0, 1, 8.0), (1, 1, 4.0)];
        let error = assembly(2, 1, &entries).factor().map(|_| ()).unwrap_err();
        assert_eq!(error, Singular { site: 1, blade: 0 });
    }

    /// Numbers without a tape take the substitutions as they are: no block, the same bits.
    #[test]
    fn floats_keep_nothing() {
        let entries = [
            (0, 0, 4.0f64),
            (1, 0, 1.0),
            (0, 1, -2.0),
            (1, 1, 3.0),
            (2, 2, 0.5),
        ];
        let factors = assembly(3, 1, &entries).factor().expect("regular");
        assert_eq!(factors.kept, None);
        let b = [1.0, 2.0, 3.0];
        let (x, again) = (factors.solve(&b), factors.substitute(&b));
        assert!(
            x.iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
