//! Derivatives with respect to a whole field (ADR-046, ADR-072): the gradient as a field of
//! forms, the Hessian as a sparse field map of form cells.
//!
//! The plain names are reverse mode, on the tape of [`tape`](crate::tape): [`gradient`] costs
//! a few evaluations of the function whatever the number of sites, [`hessian`] one such
//! sweep per coefficient of the field, and [`hvp`] applies the Hessian to a step without
//! building it. [`gradient_forward`] and [`hessian_forward`] carry jets through the function
//! once per site (per pair of sites): they run over every coefficient type (lanes, complex
//! numbers, symbols), nest, need no tape, and win on fields of a few sites. A sum of local
//! terms is cheapest by [`gradient_of_sum`](super::gradient_of_sum) and
//! [`hessian_of_sum`](super::hessian_of_sum). The function is written once, generic over
//! [`Real`](crate::Real), and runs under each. An energy whose inner unknowns a direct solve
//! has settled has its Hessian from that solve's factorization, by
//! [`hessian_at_equilibrium`] (ADR-079).

extern crate std;

use super::{Field, SparseLu, SparseMap, dot};
use crate::coef::{Coef, Real};
use crate::jet::{Dual, IntoScalar, Jet, variables};
use crate::kind::{Extensor, Kind, Retype};
use crate::tape::{Recorded, Session, TapeFull, Var, field_inputs, form, unwrap};
use std::vec::Vec;

/// First-order jets with respect to `X`'s kind.
type J1<X> = Jet<<X as Extensor>::Coef, <X as Extensor>::Kind>;
/// Second-order jets: jets of jets.
type J2<X> = Jet<J1<X>, <X as Extensor>::Kind>;
/// The scalar kind of `X`'s algebra with slots `S` and `X`'s coefficients.
type ScalarOf<X, S> =
    <<<X as Extensor>::Kind as Kind>::Scalar as Kind>::Mv<S, <X as Extensor>::Coef>;
/// A field of `X` with tape values for coefficients.
type OnTape<X, V> = Field<Retype<X, (), Var<V>>>;

/// The value of `f` and its gradient with respect to the field `x`: a field of linear forms
/// `Scalar <- A`, one per site, numga's `derivative` of a scalar function of `A[n]`. Binding a
/// step at each site and summing over the sites gives the first-order change.
///
/// Reverse mode: `f` is evaluated once, on tape values ([`tape::Var`](crate::tape::Var)), and
/// one sweep back over what it recorded gives every derivative, whatever the number of
/// sites: 28 to 37 evaluations' time for scalar code, 115 to 122 for kernels that vectorize
/// (docs/performance.md, "Derivatives of many inputs"). `f` is written generic over the
/// coefficient type, as for [`jet::gradient`](crate::jet::gradient). The coefficients are
/// those with a tape ([`Recorded`]: `f32`, `f64`, `Strict`, `Fp`).
///
/// A sum of local terms (springs, triangles) is cheaper still term by term, by
/// [`gradient_of_sum`](super::gradient_of_sum). Below about eight sites, over another
/// coefficient type, or inside another derivative on the tape, take [`gradient_forward`].
///
/// ```
/// use gax::field::{gradient, Field};
/// use gax::pga3d::Plane;
/// use gax::Real;
///
/// // The squared lengths of the steps between neighbouring sites.
/// fn bending<T: Real>(x: &Field<Plane<(), T>>) -> T {
///     x.sites().windows(2).fold(T::zero(), |e, w| e + (w[1] - w[0]).norm_squared())
/// }
/// let x = Field::from_fn(3, |i| Plane::<(), f64>::new(i as f64 * i as f64, 0.0, 0.0, 0.0));
/// let (e, g) = gradient(bending, &x);
/// assert_eq!(e, 1.0 + 9.0);
/// // At the middle site: 2 (x1 − x0) − 2 (x2 − x1) along e1.
/// assert_eq!(g.site(1).c[0][0], 2.0 * 1.0 - 2.0 * 3.0);
/// ```
///
/// # Panics
/// If `f` records more than the tape's capacity ([`try_gradient`] returns it;
/// [`tape::set_capacity`](crate::tape::set_capacity) raises it), inside another tape
/// derivative on the same coefficient type, or if `f` uses a tape value of an earlier call.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn gradient<X, Y>(
    f: impl FnOnce(&OnTape<X, X::Coef>) -> Y,
    x: &Field<X>,
) -> (X::Coef, Field<ScalarOf<X, (X::Kind,)>>)
where
    X: Extensor<Slots = (), Coef: Recorded>,
    Y: IntoScalar<Var<X::Coef>>,
{
    unwrap(try_gradient(f, x))
}

/// [`gradient`], with a function that outgrows the tape reported, not a panic.
///
/// # Errors
/// [`TapeFull`] if `f` records more than the tape's capacity.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn try_gradient<X, Y>(
    f: impl FnOnce(&OnTape<X, X::Coef>) -> Y,
    x: &Field<X>,
) -> Result<(X::Coef, Field<ScalarOf<X, (X::Kind,)>>), TapeFull>
where
    X: Extensor<Slots = (), Coef: Recorded>,
    Y: IntoScalar<Var<X::Coef>>,
{
    let size = <X::Kind as Kind>::N;
    let session = Session::open(x.len() * size);
    let y = f(&field_inputs(&session, x, |_, c| c)).into_scalar();
    let slopes = session.pull([(y, X::Coef::one())], |adjoints| {
        Field::from_fn(x.len(), |s| {
            form::<X>(<X::Kind as Kind>::arr_from_fn(|q| adjoints[s * size + q]))
        })
    })?;
    Ok((y.value(), slopes))
}

/// The value of `f`, its gradient, and its Hessian applied to the field of steps `v`: both
/// fields of forms `Scalar <- A` (the second is [`hessian`]'s map applied to `v`), at 1.6 to
/// 1.7 times the cost of [`gradient`]. Forward over reverse: the tape records dual numbers
/// along `v`. What a solver needs that only applies the Hessian (conjugate gradients, a
/// trust region), without building it.
///
/// ```
/// use gax::field::{hvp, Field};
/// use gax::pga3d::Plane;
/// use gax::Real;
///
/// fn bending<T: Real>(x: &Field<Plane<(), T>>) -> T {
///     x.sites().windows(2).fold(T::zero(), |e, w| e + (w[1] - w[0]).norm_squared())
/// }
/// let x = Field::from_fn(3, |i| Plane::<(), f64>::new(i as f64, 0.0, 0.0, 0.0));
/// // A step of the middle site alone: the middle column of a path's Laplacian, twice.
/// let v = Field::from_fn(3, |i| Plane::<(), f64>::new(f64::from(i == 1), 0.0, 0.0, 0.0));
/// let (_, _, hv) = hvp(bending, &x, &v);
/// assert_eq!([0, 1, 2].map(|i| hv.site(i).c[0][0]), [-2.0, 4.0, -2.0]);
/// ```
///
/// # Panics
/// As [`gradient`], and if `v` is not over the sites of `x`.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn hvp<X, Y>(
    f: impl FnOnce(&OnTape<X, Dual<X::Coef, 1>>) -> Y,
    x: &Field<X>,
    v: &Field<X>,
) -> (
    X::Coef,
    Field<ScalarOf<X, (X::Kind,)>>,
    Field<ScalarOf<X, (X::Kind,)>>,
)
where
    X: Extensor<Slots = ()>,
    Dual<X::Coef, 1>: Recorded,
    Y: IntoScalar<Var<Dual<X::Coef, 1>>>,
{
    crate::field::same_sites(x.len(), v.len());
    let size = <X::Kind as Kind>::N;
    let session = Session::<Dual<X::Coef, 1>>::open(x.len() * size);
    let lifted = field_inputs(&session, x, |k, c| {
        Dual::new(c, [v.site(k / size).coeffs().as_ref()[k % size]])
    });
    let y = f(&lifted).into_scalar();
    let (first, second) = unwrap(session.pull([(y, Dual::one())], |adjoints| {
        let part = |pick: fn(&Dual<X::Coef, 1>) -> X::Coef| {
            Field::from_fn(x.len(), |s| {
                form::<X>(<X::Kind as Kind>::arr_from_fn(|q| {
                    pick(&adjoints[s * size + q])
                }))
            })
        };
        (part(|d| d.re), part(|d| d.du[0]))
    }));
    (y.value().re, first, second)
}

/// The value of `f`, its gradient and its Hessian with respect to the field `x`: the gradient
/// as in [`gradient`], the Hessian as a sparse field map of form cells
/// `Scalar <- (A, A)`, one per pair of sites whose block is not identically zero at `x`. A
/// Newton step solves the one against the other: with the cells as maps,
/// `hessian.map_cells(Scalar::as_map).solve(&g)` for the gradient's forms read as values.
///
/// By columns, forward over reverse: `f` is evaluated once per coefficient of the field, on
/// tape values of dual numbers along that coefficient, and each sweep back gives a column
/// (one [`hvp`] each, `A::N` times the sites of them). The map is symmetric exactly: the
/// blocks above the diagonal are the transposes of those below.
///
/// An energy that is a sum of local terms (the springs of a string, the elements of a mesh)
/// has a sparse Hessian that [`hessian_of_sum`](super::hessian_of_sum) assembles term by
/// term, at a cost that does not grow with the field: take that where it applies. On a field
/// of fewer than about a dozen sites of three coefficients, or over a coefficient type
/// without a tape, [`hessian_forward`] is the faster one (docs/performance.md, "A field's
/// Hessian on the tape").
///
/// ```
/// use gax::field::{hessian, Field};
/// use gax::pga3d::{Plane, Scalar};
/// use gax::Real;
///
/// fn bending<T: Real>(x: &Field<Plane<(), T>>) -> T {
///     x.sites().windows(2).fold(T::zero(), |e, w| e + (w[1] - w[0]).norm_squared())
/// }
/// let x = Field::from_fn(3, |i| Plane::<(), f64>::new(i as f64, 0.0, 0.0, 0.0));
/// let (_, _, h) = hessian(bending, &x);
/// // Neighbours couple, the ends do not: a path's Laplacian, twice.
/// assert_eq!(h.couplings_len(), 7);
/// let middle = h.couplings().find(|&(r, c, _)| r == 1 && c == 1).unwrap().2;
/// assert_eq!(middle.c[0][0][0], 4.0);
/// ```
///
/// # Panics
/// As [`gradient`].
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn hessian<X, Y>(
    mut f: impl FnMut(&OnTape<X, Dual<X::Coef, 1>>) -> Y,
    x: &Field<X>,
) -> (
    X::Coef,
    Field<ScalarOf<X, (X::Kind,)>>,
    SparseMap<ScalarOf<X, (X::Kind, X::Kind)>>,
)
where
    X: Extensor<Slots = ()>,
    Dual<X::Coef, 1>: Recorded,
    Y: IntoScalar<Var<Dual<X::Coef, 1>>>,
{
    type S<X> = <<X as Extensor>::Kind as Kind>::Scalar;
    let (n, size) = (x.len(), <X::Kind as Kind>::N);
    let (zero, one) = (X::Coef::zero(), X::Coef::one());
    let mut value = zero;
    let mut slopes: Vec<X::Coef> = Vec::new();
    let mut triples = Vec::new();
    // `columns[b][i * size + a]` is `∂²f / ∂x_i,a ∂x_j,b` for the site `j` at hand, kept for
    // the sites `i <= j`.
    let mut columns: Vec<Vec<X::Coef>> = (0..size).map(|_| Vec::new()).collect();
    for j in 0..n {
        for (b, column) in columns.iter_mut().enumerate() {
            let along = j * size + b;
            let session = Session::<Dual<X::Coef, 1>>::open(n * size);
            let lifted = field_inputs(&session, x, |k, c| {
                Dual::new(c, [if k == along { one } else { zero }])
            });
            let y = f(&lifted).into_scalar();
            unwrap(session.pull([(y, Dual::one())], |adjoints| {
                column.clear();
                column.extend(adjoints[..(j + 1) * size].iter().map(|d| d.du[0]));
                if along == 0 {
                    value = y.value().re;
                    slopes.extend(adjoints.iter().map(|d| d.re));
                }
            }));
        }
        for i in 0..=j {
            // `h[a][b] = ∂²f / ∂x_i,a ∂x_j,b`; the diagonal block's lower half is its upper
            // half's, so that the map is symmetric to the last bit.
            let h = <X::Kind as Kind>::arr_from_fn(|a| {
                <X::Kind as Kind>::arr_from_fn(|b| {
                    if i == j && a > b {
                        columns[a][i * size + b]
                    } else {
                        columns[b][i * size + a]
                    }
                })
            });
            let nonzero = h
                .as_ref()
                .iter()
                .any(|row| row.as_ref().iter().any(|&v| v != zero));
            if nonzero {
                triples.push((
                    i,
                    j,
                    Extensor::from_coeffs(<S<X> as Kind>::arr_from_fn(|_| h)),
                ));
                if i != j {
                    let t = <X::Kind as Kind>::arr_from_fn(|b| {
                        <X::Kind as Kind>::arr_from_fn(|a| h.as_ref()[a].as_ref()[b])
                    });
                    triples.push((
                        j,
                        i,
                        Extensor::from_coeffs(<S<X> as Kind>::arr_from_fn(|_| t)),
                    ));
                }
            }
        }
    }
    if n * size == 0 {
        let session = Session::<Dual<X::Coef, 1>>::open(0);
        value = f(&field_inputs(&session, x, |_, c| Dual::new(c, [zero])))
            .into_scalar()
            .value()
            .re;
        slopes.clear();
    }
    let slopes = Field::from_fn(n, |s| {
        form::<X>(<X::Kind as Kind>::arr_from_fn(|q| slopes[s * size + q]))
    });
    (value, slopes, SparseMap::from_triples(triples, (n, n)))
}

/// [`gradient`] in forward mode: `f` sees the field with [`Jet`] coefficients and is
/// evaluated once per site, each time with derivatives along that site's coefficients only,
/// so the cost is `n` evaluations of `f` carrying `A::N` derivatives.
///
/// It runs over every coefficient type (SIMD lanes, complex numbers, the tracer's symbols,
/// exactly over `Fp`), inside any other derivative, and without a tape; it is the reference
/// the other derivatives of a field are checked against (docs/laws.md, laws T and U); and
/// below about eight sites it is the faster one. Above, take [`gradient`].
///
/// ```
/// use gax::field::{gradient_forward, Field};
/// use gax::pga3d::Plane;
/// use gax::Real;
///
/// fn bending<T: Real>(x: &Field<Plane<(), T>>) -> T {
///     x.sites().windows(2).fold(T::zero(), |e, w| e + (w[1] - w[0]).norm_squared())
/// }
/// let x = Field::from_fn(3, |i| Plane::<(), f64>::new(i as f64 * i as f64, 0.0, 0.0, 0.0));
/// let (e, g) = gradient_forward(bending, &x);
/// assert_eq!(e, 1.0 + 9.0);
/// assert_eq!(g.site(1).c[0][0], 2.0 * 1.0 - 2.0 * 3.0);
/// ```
#[allow(clippy::type_complexity)]
pub fn gradient_forward<X, Y>(
    mut f: impl FnMut(&Field<Retype<X, (), J1<X>>>) -> Y,
    x: &Field<X>,
) -> (X::Coef, Field<ScalarOf<X, (X::Kind,)>>)
where
    X: Extensor<Slots = ()>,
    Y: IntoScalar<J1<X>>,
{
    let constants: Field<Retype<X, (), J1<X>>> = x.map(|v| v.map_coefs(Jet::constant));
    if x.is_empty() {
        return (f(&constants).into_scalar().re, Field::new(Vec::new()));
    }
    let mut value = X::Coef::zero();
    let mut seeded = constants.clone();
    let grad = Field::from_fn(x.len(), |i| {
        seeded.sites_mut()[i] = variables(x.site(i));
        let y = f(&seeded).into_scalar();
        seeded.sites_mut()[i] = constants.site(i);
        value = y.re;
        Extensor::from_coeffs(<<X::Kind as Kind>::Scalar as Kind>::arr_from_fn(|_| y.du))
    });
    (value, grad)
}

/// [`hessian`] in forward mode: `n (n + 1) / 2` evaluations of `f` on jets of jets, each pair
/// of sites seeded once.
///
/// It runs over every coefficient type and without a tape, as [`gradient_forward`] does, and
/// is the reference the other Hessians are checked against. It suits small fields: below
/// about a dozen sites of three coefficients it is the faster one, and on a chain of 512
/// sites [`hessian`] is 41 times faster (docs/performance.md, "A field's Hessian on the
/// tape").
///
/// ```
/// use gax::field::{hessian_forward, Field};
/// use gax::pga3d::Plane;
/// use gax::Real;
///
/// fn bending<T: Real>(x: &Field<Plane<(), T>>) -> T {
///     x.sites().windows(2).fold(T::zero(), |e, w| e + (w[1] - w[0]).norm_squared())
/// }
/// let x = Field::from_fn(3, |i| Plane::<(), f64>::new(i as f64, 0.0, 0.0, 0.0));
/// let (_, _, h) = hessian_forward(bending, &x);
/// assert_eq!(h.couplings_len(), 7);
/// ```
#[allow(clippy::type_complexity)]
pub fn hessian_forward<X, Y>(
    mut f: impl FnMut(&Field<Retype<X, (), J2<X>>>) -> Y,
    x: &Field<X>,
) -> (
    X::Coef,
    Field<ScalarOf<X, (X::Kind,)>>,
    SparseMap<ScalarOf<X, (X::Kind, X::Kind)>>,
)
where
    X: Extensor<Slots = ()>,
    Y: IntoScalar<J2<X>>,
{
    type S<X> = <<X as Extensor>::Kind as Kind>::Scalar;
    let n = x.len();
    // Site `k` seeded with outer derivatives if `k == i` and inner ones if `k == j`.
    let seeded = |i: usize, j: usize| -> Field<Retype<X, (), J2<X>>> {
        Field::from_fn(n, |k| {
            let c = x.site(k);
            let c = c.coeffs().as_ref();
            Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|q| {
                let inner: J1<X> = if k == j {
                    Jet::variable(c[q], q)
                } else {
                    Jet::constant(c[q])
                };
                if k == i {
                    Jet::variable(inner, q)
                } else {
                    Jet::constant(inner)
                }
            }))
        })
    };
    let zero = X::Coef::zero();
    let mut value = zero;
    let mut grad = Vec::with_capacity(n);
    let mut triples = Vec::new();
    for i in 0..n {
        for j in i..n {
            let y = f(&seeded(i, j)).into_scalar();
            if i == j {
                value = y.re.re;
                let g = y.re.du;
                grad.push(Extensor::from_coeffs(<S<X> as Kind>::arr_from_fn(|_| g)));
            }
            // h[a][b] = ∂²f / ∂x_i,a ∂x_j,b.
            let h = <X::Kind as Kind>::arr_map(&y.du, |row: &J1<X>| row.du);
            let nonzero = h
                .as_ref()
                .iter()
                .any(|row| row.as_ref().iter().any(|&v| v != zero));
            if nonzero {
                triples.push((
                    i,
                    j,
                    Extensor::from_coeffs(<S<X> as Kind>::arr_from_fn(|_| h)),
                ));
                if i != j {
                    let t = <X::Kind as Kind>::arr_from_fn(|b| {
                        <X::Kind as Kind>::arr_from_fn(|a| h.as_ref()[a].as_ref()[b])
                    });
                    triples.push((
                        j,
                        i,
                        Extensor::from_coeffs(<S<X> as Kind>::arr_from_fn(|_| t)),
                    ));
                }
            }
        }
    }
    if n == 0 {
        value = f(&Field::new(Vec::new())).into_scalar().re.re;
    }
    (
        value,
        Field::new(grad),
        SparseMap::from_triples(triples, (n, n)),
    )
}

/// The Hessian of an energy whose inner unknowns have settled, from the one factorization
/// that settled them (ADR-079).
///
/// An energy `F(x, p)` of the field `x` and of inner unknowns `p` (induced dipoles, a
/// pressure, the free nodes of a mesh) that sit where `∂F/∂p = 0` is a function of `x`
/// alone, `E(x) = F(x, p(x))`. Its gradient is `∂F/∂x` with `p` held, and its Hessian is
///
/// ```text
/// E″ = ∂²F/∂x² − Jᵀ R⁻¹ J,    R = ∂²F/∂p²,    J = ∂(∂F/∂p)/∂x,
/// ```
///
/// the curvature with `p` held, less the softening as `p` readjusts. The arguments are these
/// parts: `held`, the Hessian of `F` in `x` with `p` held (by
/// [`hessian_of_sum`](super::hessian_of_sum) for a sum of local terms, or [`hessian`]);
/// `response`, the factorization of `R` (the one that solved for `p`: nothing is factored
/// here); and `residual`, the function `x ↦ ∂F/∂p` with `p` held, a field over the
/// response's sites. For an energy quadratic in `p`, `F = ½ p·R(x) p − p·e(x) + G(x)`, the
/// residual is `R(x) p − e(x)`: the response's map applied to the settled `p`.
///
/// `residual` is evaluated once per site of `x`, on [`Jet`]s along that site's coefficients,
/// which gives `J` a block of columns at a time; each column is solved by `response`
/// (`x.len() · A::N` substitutions), and the blocks of `Jᵀ R⁻¹ J` are the columns' pairings
/// with the solved ones. Against [`hessian`] of `E` through the solve, which sweeps the tape
/// and factors once per coefficient of `x`, this is 17 times faster on a lattice of 19
/// dipoles (docs/performance.md, "Derivatives through a direct solve").
///
/// The residual pairs with the inner unknowns coefficient by coefficient: its coefficient
/// `k` at a site is the derivative of `F` along coefficient `k` of `p` there, as the forms
/// of [`gradient`] have it, and `response` maps `p`'s coefficients to these. The response is
/// then symmetric; the upper triangle of the result is computed and the lower one is its
/// mirror, so the softening is symmetric to the last bit. The result holds the cells of
/// `held` and, after them, the softening's, which meet at every pair of sites the settled
/// unknowns connect: all of them, in general.
///
/// ```
/// use gax::field::{hessian_at_equilibrium, Field, SparseMap};
/// use gax::jet::Jet;
/// use gax::pga3d::Scalar;
/// use gax::Real;
///
/// // F(x, p) = ½ (1 + x²) p² − p at one site: p settles at 1 / (1 + x²), and the energy
/// // there is E(x) = −½ / (1 + x²), with E″ = (1 − 3 x²) / (1 + x²)³.
/// fn stiffness<T: Real>(x: &Field<Scalar<(), T>>) -> SparseMap<Scalar<(Scalar,), T>> {
///     let one = Scalar::new(T::one());
///     SparseMap::from_diagonal(&x.map(|x| (one + x * x) * Scalar::slot()))
/// }
/// let x = Field::from_fn(1, |_| Scalar::<(), f64>::new(1.0));
/// let lu = stiffness(&x).factor().expect("regular");
/// let p = lu.solve(&Field::from_fn(1, |_| Scalar::new(1.0)));
/// assert_eq!(p.site(0).s(), 0.5);
/// // With p held, ∂²F/∂x² = p².
/// let held = SparseMap::from_triples([(0, 0, Scalar::from_coeffs([[[0.25]]]))], (1, 1));
/// let curvature = hessian_at_equilibrium(
///     &held,
///     &lu,
///     |x| stiffness(x).of(&p.map(|p| p.map_coefs(Jet::constant))),
///     &x,
/// );
/// let total = curvature.couplings().fold(0.0, |sum, (_, _, cell)| sum + cell.c[0][0][0]);
/// assert_eq!(total, (1.0 - 3.0) / 8.0);
/// ```
///
/// # Panics
/// If `held` is not over the sites of `x`, or the residual is not over the response's sites.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn hessian_at_equilibrium<X, K, B, R>(
    held: &SparseMap<ScalarOf<X, (X::Kind, X::Kind)>>,
    response: &SparseLu<K, X::Coef, B>,
    mut residual: impl FnMut(&Field<Retype<X, (), J1<X>>>) -> Field<R>,
    x: &Field<X>,
) -> SparseMap<ScalarOf<X, (X::Kind, X::Kind)>>
where
    X: Extensor<Slots = (), Coef: Real>,
    K: Kind,
    B: Kind,
    R: Extensor<Kind = B, Slots = (), Coef = J1<X>>,
{
    type S<X> = <<X as Extensor>::Kind as Kind>::Scalar;
    let (n, size) = (x.len(), <X::Kind as Kind>::N);
    assert!(
        held.shape() == (n, n),
        "a Hessian over {:?} sites for a field over {n} sites",
        held.shape()
    );
    // `changes[j * size + b]` is the residual's derivative along coefficient `b` of site `j`,
    // flattened: a column of `J`.
    let constants: Field<Retype<X, (), J1<X>>> = x.map(|v| v.map_coefs(Jet::constant));
    let mut seeded = constants.clone();
    let mut changes: Vec<Vec<X::Coef>> = Vec::with_capacity(n * size);
    for j in 0..n {
        seeded.sites_mut()[j] = variables(x.site(j));
        let image = residual(&seeded);
        seeded.sites_mut()[j] = constants.site(j);
        assert!(
            image.len() == response.sites(),
            "a residual over {} sites for a response factored over {} sites",
            image.len(),
            response.sites()
        );
        for b in 0..size {
            let column = image
                .sites()
                .iter()
                .flat_map(|r| r.coeffs().as_ref().iter().map(move |d| d.du.as_ref()[b]));
            changes.push(column.collect());
        }
    }
    let solved: Vec<Vec<X::Coef>> = changes.iter().map(|c| response.solve_flat(c)).collect();
    let zero = X::Coef::zero();
    let mut triples: Vec<_> = held.couplings().collect();
    for j in 0..n {
        for i in 0..=j {
            // `h[a][b] = −J[·, (i, a)] · R⁻¹ J[·, (j, b)]`; the diagonal block's lower half is
            // its upper half's.
            let entry = |a: usize, b: usize| -dot(&changes[i * size + a], &solved[j * size + b]);
            let h = <X::Kind as Kind>::arr_from_fn(|a| {
                <X::Kind as Kind>::arr_from_fn(|b| {
                    if i == j && a > b {
                        entry(b, a)
                    } else {
                        entry(a, b)
                    }
                })
            });
            let nonzero = h
                .as_ref()
                .iter()
                .any(|row| row.as_ref().iter().any(|&v| v != zero));
            if !nonzero {
                continue;
            }
            triples.push((
                i,
                j,
                Extensor::from_coeffs(<S<X> as Kind>::arr_from_fn(|_| h)),
            ));
            if i != j {
                let t = <X::Kind as Kind>::arr_from_fn(|b| {
                    <X::Kind as Kind>::arr_from_fn(|a| h.as_ref()[a].as_ref()[b])
                });
                triples.push((
                    j,
                    i,
                    Extensor::from_coeffs(<S<X> as Kind>::arr_from_fn(|_| t)),
                ));
            }
        }
    }
    SparseMap::from_triples(triples, (n, n))
}
