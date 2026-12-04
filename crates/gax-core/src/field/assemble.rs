//! Derivatives of a sum of local terms, assembled (ADR-067): each term differentiated on jets
//! over its own sites' coefficients, and scattered.

extern crate std;

use super::{Field, SparseMap};
use crate::coef::Coef;
use crate::jet::{Dual, IntoScalar, Jet};
use crate::kind::{Extensor, FlatKind, Kind, Retype};
use crate::sites::Sites;
use std::vec;
use std::vec::Vec;

/// The directions of a term over `N` sites of `X`: the coefficients of those sites, site by
/// site.
type Own<X, const N: usize> = Sites<<X as Extensor>::Kind, N>;

/// The coefficients a term over `N` sites of `X` is evaluated on by [`gradient_of_sum`] and
/// [`jacobian_of_terms`]: first-order jets along the coefficients of its own sites.
pub type TermJet<X, const N: usize> = Jet<<X as Extensor>::Coef, Own<X, N>>;

/// The coefficients [`hessian_of_sum`] evaluates a term on: jets of jets along the
/// coefficients of its own sites, `(1 + N · A::N)²` numbers each.
pub type TermJet2<X, const N: usize> = Jet<TermJet<X, N>, Own<X, N>>;

/// The coefficients [`hessian_of_sum_by_columns`] evaluates a term on: first-order jets whose
/// numbers carry one more derivative, along the column being taken; `2 (1 + N · A::N)` numbers
/// each.
pub type TermJetColumn<X, const N: usize> = Jet<Dual<<X as Extensor>::Coef, 1>, Own<X, N>>;

/// The most directions, `N · A::N`, of a term that [`hessian_of_sum`] accepts: a jet of jets
/// along them is `(1 + 12)² = 169` numbers. Chosen from what fits the 2 MB stack of a test
/// thread in an unoptimized build, where every intermediate value of a generated kernel has
/// its own place on the stack. Measured there on VGA3D vectors: a spring (6 directions)
/// takes 75 kB, a triangle's area (9) 155 kB and a hinge's angle of some twenty products (12)
/// 0.7 MB, which leaves a term of twelve directions three times the hinge's size; the stack
/// grows with `(1 + N · A::N)²`, so the same hinge at 24 directions would take 2.6 MB. Larger
/// terms go by columns ([`hessian_of_sum_by_columns`]: the hinge 123 kB, a term of 24
/// directions 251 kB).
pub const HESSIAN_TERM_MAX: usize = 12;

/// The scalar kind of `X`'s algebra with slots `S` and `X`'s coefficients.
type ScalarOf<X, S> =
    <<<X as Extensor>::Kind as Kind>::Scalar as Kind>::Mv<S, <X as Extensor>::Coef>;
/// The coefficients of a value of `X`'s kind.
type Row<X> = <<X as Extensor>::Kind as Kind>::Arr<<X as Extensor>::Coef>;
/// A block of second derivatives between two sites: `[a][b]`, the first site's coefficient
/// then the second's.
type Block<X> = <<X as Extensor>::Kind as Kind>::Arr<Row<X>>;

/// The values of the field at a term's sites, each coefficient `seed`ed with its number and
/// its place among the term's directions.
#[inline]
#[track_caller]
fn seeded<X, C, const N: usize>(
    x: &Field<X>,
    term: usize,
    sites: &[usize; N],
    mut seed: impl FnMut(X::Coef, usize) -> C,
) -> [Retype<X, (), C>; N]
where
    X: Extensor<Slots = ()>,
    C: Coef,
{
    core::array::from_fn(|k| {
        assert!(
            sites[k] < x.len(),
            "term {term} reads site {}, outside the field's {} sites",
            sites[k],
            x.len()
        );
        let site = x.site(sites[k]);
        let c = site.coeffs().as_ref();
        Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|q| {
            seed(c[q], k * <X::Kind as Kind>::N + q)
        }))
    })
}

/// `a + b`, coefficient by coefficient.
#[inline]
fn add_rows<X: Extensor>(a: &Row<X>, b: &Row<X>) -> Row<X> {
    <X::Kind as Kind>::arr_zip(a, b, |&p, &q| p + q)
}

/// A row of first derivatives as the form `Scalar <- (A,)`.
#[inline]
fn form<X: Extensor>(row: Row<X>) -> ScalarOf<X, (X::Kind,)> {
    Extensor::from_coeffs(<<X::Kind as Kind>::Scalar as Kind>::arr_from_fn(|_| row))
}

/// The blocks between pairs of sites as a field map of forms `Scalar <- (A, A)`, the blocks
/// of one pair added in the order given.
#[allow(clippy::type_complexity)]
fn form_map<X: Extensor>(
    mut blocks: Vec<(usize, usize, Block<X>)>,
    sites: usize,
) -> SparseMap<ScalarOf<X, (X::Kind, X::Kind)>> {
    // Stable: the blocks of one pair of sites keep the order of their terms.
    blocks.sort_by_key(|&(i, j, _)| (i, j));
    let mut merged: Vec<(usize, usize, Block<X>)> = Vec::with_capacity(blocks.len());
    for (i, j, block) in blocks {
        match merged.last_mut() {
            Some((pi, pj, sum)) if (*pi, *pj) == (i, j) => {
                *sum = <X::Kind as Kind>::arr_zip(sum, &block, add_rows::<X>);
            }
            _ => merged.push((i, j, block)),
        }
    }
    SparseMap::from_triples(
        merged.into_iter().map(|(i, j, block)| {
            let cell =
                Extensor::from_coeffs(<<X::Kind as Kind>::Scalar as Kind>::arr_from_fn(|_| block));
            (i, j, cell)
        }),
        (sites, sites),
    )
}

/// The value and the gradient of a function of the field `x` that is a sum of local terms,
/// each of `N` sites: the springs of a chain (`N = 2`), the triangles of a mesh (`N = 3`).
/// `terms[t]` are the sites of term `t`, and `f(t, values)` is that term at their values. The
/// gradient is a field of forms `Scalar <- A`, as [`gradient`](super::gradient) returns.
///
/// Each term is evaluated once, on jets along the coefficients of its own sites only
/// ([`TermJet`], `N · A::N` derivatives), and its derivatives are added at its sites: the cost
/// is that of the function with `1 + N · A::N` numbers per coefficient, whatever the number
/// of sites, where [`gradient`](super::gradient) records the whole function on a tape and
/// [`gradient_forward`](super::gradient_forward) evaluates it once per site.
/// The terms are evaluated in order and summed in order. A term may read a site twice (its
/// derivatives add), and sites no term reads have a zero gradient.
///
/// gax starts no threads. The terms are independent, so a caller with threads splits `terms`
/// into bands, calls this on each band (the term's number then counts within the band) and
/// adds the results in order: the same sum up to the grouping of its additions.
///
/// ```
/// use gax::field::{gradient_of_sum, Field};
/// use gax::vga3d::Vector;
/// use gax::Real;
///
/// // A chain of springs of rest length one: a term per spring, of its two ends.
/// fn spring<T: Real>(a: Vector<(), T>, b: Vector<(), T>) -> T {
///     let stretch = (b - a).norm() - T::one();
///     stretch * stretch
/// }
/// let beads = Field::from_fn(4, |i| Vector::<(), f64>::new(1.5 * i as f64, 0.0, 0.0));
/// let springs = [[0, 1], [1, 2], [2, 3]];
/// let (energy, slope) = gradient_of_sum(&springs, |_, [a, b]| spring(a, b), &beads);
/// assert_eq!(energy, 3.0 * 0.25);
/// // The first bead is pulled along +x: the energy falls as it moves there.
/// assert_eq!(slope.site(0).of(Vector::new(1.0, 0.0, 0.0)).s(), -1.0);
/// // The inner beads are in balance.
/// assert_eq!(slope.site(1).of(Vector::new(1.0, 0.0, 0.0)).s(), 0.0);
/// ```
///
/// # Panics
/// If a term reads a site outside the field.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn gradient_of_sum<X, Y, const N: usize>(
    terms: &[[usize; N]],
    mut f: impl FnMut(usize, [Retype<X, (), TermJet<X, N>>; N]) -> Y,
    x: &Field<X>,
) -> (X::Coef, Field<ScalarOf<X, (X::Kind,)>>)
where
    X: Extensor<Slots = (), Kind: FlatKind>,
    Y: IntoScalar<TermJet<X, N>>,
{
    let zero = X::Coef::zero();
    let mut value = zero;
    let mut slopes: Vec<Row<X>> = vec![<X::Kind as Kind>::arr_from_fn(|_| zero); x.len()];
    for (t, sites) in terms.iter().enumerate() {
        let y = f(t, seeded(x, t, sites, Jet::variable)).into_scalar();
        value = value + y.re;
        for (k, &site) in sites.iter().enumerate() {
            slopes[site] = add_rows::<X>(&slopes[site], &y.du.0[k]);
        }
    }
    (value, slopes.into_iter().map(form::<X>).collect())
}

/// The value, the gradient and the Hessian of a function of the field `x` that is a sum of
/// local terms, each of `N` sites (see [`gradient_of_sum`]). The Hessian is a field map of
/// forms `Scalar <- (A, A)`, as [`hessian`](super::hessian) returns, with a cell for every
/// pair of sites that share a term and no other: the sparsity is the terms', whatever the
/// values, so it stays the same from one Newton step to the next. A Newton step solves the
/// one against the other, `hessian.map_cells(Scalar::as_map).solve(&g)` with the gradient's
/// forms read as values.
///
/// Each term is evaluated once, on jets of jets along the coefficients of its own sites
/// ([`TermJet2`], `(1 + N · A::N)²` numbers per coefficient), where
/// [`hessian`](super::hessian) evaluates the whole function for every coefficient of the
/// field and [`hessian_forward`](super::hessian_forward) for every pair of sites. A term
/// of more than [`HESSIAN_TERM_MAX`] directions is refused when compiled:
/// [`hessian_of_sum_by_columns`] takes it.
///
/// ```
/// use gax::field::{hessian_of_sum, Field};
/// use gax::vga3d::Vector;
///
/// // The squared lengths of the steps of a path: a path's Laplacian, twice.
/// let x = Field::from_fn(3, |i| Vector::<(), f64>::new(i as f64, 0.0, 0.0));
/// let (e, _, h) = hessian_of_sum(&[[0, 1], [1, 2]], |_, [a, b]| (b - a).norm_squared(), &x);
/// assert_eq!(e, 2.0);
/// assert_eq!(h.couplings_len(), 7); // neighbours couple, the ends do not
/// let middle = h.couplings().find(|&(r, c, _)| r == 1 && c == 1).unwrap().2;
/// assert_eq!(middle.c[0][0][0], 4.0);
/// ```
///
/// # Panics
/// If a term reads a site outside the field.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn hessian_of_sum<X, Y, const N: usize>(
    terms: &[[usize; N]],
    mut f: impl FnMut(usize, [Retype<X, (), TermJet2<X, N>>; N]) -> Y,
    x: &Field<X>,
) -> (
    X::Coef,
    Field<ScalarOf<X, (X::Kind,)>>,
    SparseMap<ScalarOf<X, (X::Kind, X::Kind)>>,
)
where
    X: Extensor<Slots = (), Kind: FlatKind>,
    Y: IntoScalar<TermJet2<X, N>>,
{
    const {
        assert!(
            N * <X::Kind as Kind>::N <= HESSIAN_TERM_MAX,
            "hessian_of_sum: a term of more than 12 directions (sites times coefficients); its jets of jets may not fit the stack: use hessian_of_sum_by_columns"
        );
    }
    let zero = X::Coef::zero();
    let mut value = zero;
    let mut slopes: Vec<Row<X>> = vec![<X::Kind as Kind>::arr_from_fn(|_| zero); x.len()];
    let mut blocks: Vec<(usize, usize, Block<X>)> = Vec::with_capacity(terms.len() * N * N);
    for (t, sites) in terms.iter().enumerate() {
        let seed = |c, i| Jet::<TermJet<X, N>, Own<X, N>>::variable(Jet::variable(c, i), i);
        let y = f(t, seeded(x, t, sites, seed)).into_scalar();
        value = value + y.re.re;
        for (i, &site) in sites.iter().enumerate() {
            slopes[site] = add_rows::<X>(&slopes[site], &y.re.du.0[i]);
            for (j, &other) in sites.iter().enumerate() {
                // block[a][b] = ∂²f / ∂x_site,a ∂x_other,b.
                let block =
                    <X::Kind as Kind>::arr_map(&y.du.0[i], |row: &TermJet<X, N>| row.du.0[j]);
                blocks.push((site, other, block));
            }
        }
    }
    (
        value,
        slopes.into_iter().map(form::<X>).collect(),
        form_map::<X>(blocks, x.len()),
    )
}

/// [`hessian_of_sum`] for terms of any size: the same value, gradient and Hessian, each
/// term's second derivatives taken one column at a time. A term of `M = N · A::N` directions
/// is evaluated `M` times on first-order jets whose numbers carry the derivative along the
/// column ([`TermJetColumn`], `2 (1 + M)` numbers per coefficient), about twice the
/// arithmetic of the jets of jets (which use the Hessian's symmetry) on a stack `(1 + M) / 2`
/// times smaller.
///
/// # Panics
/// If a term reads a site outside the field.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn hessian_of_sum_by_columns<X, Y, const N: usize>(
    terms: &[[usize; N]],
    mut f: impl FnMut(usize, [Retype<X, (), TermJetColumn<X, N>>; N]) -> Y,
    x: &Field<X>,
) -> (
    X::Coef,
    Field<ScalarOf<X, (X::Kind,)>>,
    SparseMap<ScalarOf<X, (X::Kind, X::Kind)>>,
)
where
    X: Extensor<Slots = (), Kind: FlatKind>,
    Y: IntoScalar<TermJetColumn<X, N>>,
{
    let size = <X::Kind as Kind>::N;
    let zero = X::Coef::zero();
    let mut value = zero;
    let mut slopes: Vec<Row<X>> = vec![<X::Kind as Kind>::arr_from_fn(|_| zero); x.len()];
    let mut blocks: Vec<(usize, usize, Block<X>)> = Vec::with_capacity(terms.len() * N * N);
    let empty: Block<X> =
        <X::Kind as Kind>::arr_from_fn(|_| <X::Kind as Kind>::arr_from_fn(|_| zero));
    for (t, sites) in terms.iter().enumerate() {
        let mut local = [[empty; N]; N];
        // A term of no directions is still evaluated once, for its value.
        for column in 0..(N * size).max(1) {
            let seed = |c, i| {
                let along = if i == column { X::Coef::one() } else { zero };
                Jet::<Dual<X::Coef, 1>, Own<X, N>>::variable(Dual::new(c, [along]), i)
            };
            let y = f(t, seeded(x, t, sites, seed)).into_scalar();
            if column == 0 {
                value = value + y.re.re;
                for (k, &site) in sites.iter().enumerate() {
                    let first = <X::Kind as Kind>::arr_map(&y.du.0[k], |d: &Dual<X::Coef, 1>| d.re);
                    slopes[site] = add_rows::<X>(&slopes[site], &first);
                }
            }
            if size == 0 {
                continue;
            }
            let (j, b) = (column / size, column % size);
            for (i, blocks_of_i) in local.iter_mut().enumerate() {
                let second = y.du.0[i];
                for (a, d) in second.as_ref().iter().enumerate() {
                    blocks_of_i[j].as_mut()[a].as_mut()[b] = d.du[0];
                }
            }
        }
        for (i, &site) in sites.iter().enumerate() {
            for (j, &other) in sites.iter().enumerate() {
                blocks.push((site, other, local[i][j]));
            }
        }
    }
    (
        value,
        slopes.into_iter().map(form::<X>).collect(),
        form_map::<X>(blocks, x.len()),
    )
}

/// The values and the Jacobian of a field of residuals, each a function of `N` sites of the
/// field `x`: `terms[t]` are the sites residual `t` reads, and `f(t, values)` is that
/// residual, a value of any kind `B`. The Jacobian is a field map with cells `B <- A`, row `t`
/// coupled to the sites of `terms[t]` in their order (as
/// [`SparseMap::from_columns`] lays them out; a site read twice has two cells, which add). A
/// Gauss–Newton step is `jacobian.lstsq(&-&residuals)`.
///
/// Each residual is evaluated once, on jets along the coefficients of its own sites
/// ([`TermJet`]).
///
/// ```
/// use gax::field::{jacobian_of_terms, Field};
/// use gax::vga3d::{Scalar, Vector};
///
/// // Points to move until every edge has length one: a residual per edge.
/// let x = Field::from_fn(3, |i| Vector::<(), f64>::new(1.5 * i as f64, 0.0, 0.0));
/// let edges = [[0, 1], [1, 2]];
/// let (r, j) = jacobian_of_terms(
///     &edges,
///     |_, [a, b]| Scalar::new((b - a).norm_squared()) - Scalar::new(1.0.into()),
///     &x,
/// );
/// assert_eq!(r.site(0).s(), 1.25);
/// let step = j.lstsq(&-&r); // the least-norm Gauss–Newton step
/// assert!((step.site(0).e1() + step.site(2).e1()).abs() < 1e-12); // the middle stays
/// ```
///
/// # Panics
/// If a term reads a site outside the field.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn jacobian_of_terms<X, Y, const N: usize>(
    terms: &[[usize; N]],
    mut f: impl FnMut(usize, [Retype<X, (), TermJet<X, N>>; N]) -> Y,
    x: &Field<X>,
) -> (
    Field<Retype<Y, (), X::Coef>>,
    SparseMap<Retype<Y, (X::Kind,), X::Coef>>,
)
where
    X: Extensor<Slots = (), Kind: FlatKind>,
    Y: Extensor<Slots = (), Coef = TermJet<X, N>>,
{
    let mut values = Vec::with_capacity(terms.len());
    let mut cells = Vec::with_capacity(terms.len() * N);
    let mut cols = Vec::with_capacity(terms.len() * N);
    for (t, sites) in terms.iter().enumerate() {
        let y = f(t, seeded(x, t, sites, Jet::variable));
        values.push(Extensor::from_coeffs(<Y::Kind as Kind>::arr_map(
            y.coeffs(),
            |j: &TermJet<X, N>| j.re,
        )));
        for (k, &site) in sites.iter().enumerate() {
            cells.push(Extensor::from_coeffs(<Y::Kind as Kind>::arr_map(
                y.coeffs(),
                |j: &TermJet<X, N>| j.du.0[k],
            )));
            cols.push(site);
        }
    }
    let jacobian = SparseMap {
        cells,
        cols,
        starts: (0..=terms.len()).map(|r| r * N).collect(),
        shape: (terms.len(), x.len()),
    };
    (Field::new(values), jacobian)
}
