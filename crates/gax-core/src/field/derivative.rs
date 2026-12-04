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
//! [`Real`](crate::Real), and runs under each.

extern crate std;

use super::{Field, SparseMap};
use crate::coef::Coef;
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
