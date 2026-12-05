//! Methods of maps and forms: inverse, solve, determinant, trace, SVD, eigenproblems, least
//! squares and the pseudo-inverse.
//!
//! These are blanket traits over every generated kind, so they work for any algebra. The
//! generated types expose them as inherent methods (`map.inverse()`, `form.eigh(metric)`),
//! which forward here. Results are typed: the inverse of a `B <- A` map is an `A <- B` map,
//! singular vectors and eigenvectors are values of the slot kinds.

use crate::cast::SubKind;
use crate::coef::{Coef, Real, Shared};
use crate::complex::Complex;
use crate::fill::SplitLast;
use crate::kind::{Extensor, Kind};
use crate::linalg::{self, Column, SquareArr};
use crate::slots::{Slots, SplitFirst, fold_all_pairs};

/// A map `B <- A` between kinds with the same number of coefficients.
///
/// ```
/// use gax::pga3d::{Motor, Point};
/// let m = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), 0.4);
/// let t: Point<(Point,), f64> = m >> Point::slot();
/// let p = Point::xyz(1.0, 2.0, 3.0);
/// let back = t.solve(t.of(p));
/// assert!((back.e032() - 1.0).abs() < 1e-12);
/// assert!((t.det() - 1.0).abs() < 1e-12);
/// let _undo: Point<(Point,), f64> = t.inverse();
/// ```
pub trait SquareMap: Extensor<Coef: Real> {
    /// The input kind `A`.
    type Input: Kind;
    /// The inverse map `A <- B`.
    type Inverse: Extensor<Kind = Self::Input, Slots = (Self::Kind,), Coef = Self::Coef>;

    /// The inverse map, by LU factorization with partial pivoting. A singular map gives
    /// non-finite coefficients (NaN or infinities); [`try_inverse`](Self::try_inverse) checks.
    fn inverse(self) -> Self::Inverse;
    /// [`inverse`](Self::inverse), or `None` where the map is singular: where a pivot of its
    /// LU factorization is at most `n ε max|aᵢⱼ|` in magnitude (`n` the size, `aᵢⱼ` the
    /// coefficients), or where the inverse is not finite; on SIMD lanes, in any lane.
    ///
    /// ```
    /// use gax::pga3d::{Motor, Plane, Point};
    /// let m = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), 0.4);
    /// let t: Point<(Point,), f64> = m >> Point::slot();
    /// assert_eq!(t.try_inverse(), Some(t.inverse()));
    /// // A central projection onto the floor sends the eye to zero: no inverse.
    /// let (eye, floor) = (Point::xyz(0.0, 0.0, 5.0), Plane::new(0.0, 0.0, 1.0, 0.0));
    /// let projection: Point<(Point,), f64> = (eye & Point::slot()) ^ floor;
    /// assert_eq!(projection.try_inverse(), None);
    /// ```
    fn try_inverse(self) -> Option<Self::Inverse>;
    /// The determinant of the coefficient matrix.
    ///
    /// For a map between different kinds this depends on the blade layouts (orientation and
    /// order); for an endomorphism it is basis independent.
    fn det(self) -> Self::Coef;
    /// The eigenvalues (ascending) and eigenvectors (unit values of the input kind) of the
    /// map's coefficient matrix, taken as symmetric (its symmetric part): numga's `eigh` on a
    /// map. For an endomorphism that is self-adjoint under the coefficient inner product, as
    /// on Euclidean vectors, even elements of VGA or STA spinors; a map self-adjoint under
    /// another metric is better paired with that metric as a form (`Form::eigh`).
    #[allow(clippy::type_complexity)]
    fn eigh(
        self,
    ) -> (
        <Self::Kind as Kind>::Arr<Self::Coef>,
        <Self::Kind as Kind>::Arr<<Self::Input as Kind>::Mv<(), Self::Coef>>,
    );
    /// The eigenvalues, complex in general (conjugate pairs adjacent), sorted by real part,
    /// then imaginary part: the double-shift QR iteration on the coefficient matrix (for an
    /// endomorphism; for a map between different kinds they depend on the layouts, as
    /// [`det`](Self::det) does). Not branch free: for scalar coefficients.
    fn eigvals(self) -> <Self::Kind as Kind>::Arr<Complex<Self::Coef>>;
    /// The eigenvalues, as [`eigvals`](Self::eigvals), and an eigenvector of each, a unit
    /// complex value of the input kind (`self.of(v) = λ v` with complex coefficients), by
    /// inverse iteration. A defective eigenvalue (a Jordan block) has one eigenvector, repeated.
    #[allow(clippy::type_complexity)]
    fn eig(
        self,
    ) -> (
        <Self::Kind as Kind>::Arr<Complex<Self::Coef>>,
        <Self::Kind as Kind>::Arr<<Self::Input as Kind>::Mv<(), Complex<Self::Coef>>>,
    );
    /// Solve `self(x) = rhs` for `x`. A right-hand side with slots of its own keeps them: the
    /// solution is then a map with those slots. (A pairing's [`Pairing::solve`] solves
    /// against one slot of a two-slot form instead.)
    ///
    /// A singular map gives non-finite coefficients; [`try_solve`](Self::try_solve) checks.
    fn solve<X>(self, rhs: X) -> <Self::Input as Kind>::Mv<X::Slots, Self::Coef>
    where
        X: Extensor<Kind = Self::Kind, Coef = Self::Coef>;
    /// [`solve`](Self::solve), or `None` where the map is singular (by the test of
    /// [`try_inverse`](Self::try_inverse)) or the solution is not finite.
    ///
    /// ```
    /// use gax::ApproxEq;
    /// use gax::pga3d::{Motor, Plane, Point};
    /// let m = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), 0.4);
    /// let t: Point<(Point,), f64> = m >> Point::slot();
    /// let p = Point::xyz(1.0, 2.0, 3.0);
    /// assert!(t.try_solve(t.of(p)).is_some_and(|x| x.approx_eq(&p, 1e-12)));
    /// // Every point on the line through the eye and `p` casts the same shadow.
    /// let (eye, floor) = (Point::xyz(0.0, 0.0, 5.0), Plane::new(0.0, 0.0, 1.0, 0.0));
    /// let projection: Point<(Point,), f64> = (eye & Point::slot()) ^ floor;
    /// assert_eq!(projection.try_solve(projection.of(p)), None);
    /// ```
    fn try_solve<X>(self, rhs: X) -> Option<<Self::Input as Kind>::Mv<X::Slots, Self::Coef>>
    where
        X: Extensor<Kind = Self::Kind, Coef = Self::Coef>;
}

/// The number of Jacobi sweeps used for eigen and singular value problems of size `n`.
pub fn sweeps(n: usize) -> usize {
    if n <= 4 {
        8
    } else if n <= 8 {
        10
    } else {
        14
    }
}

fn matrix_from<T: Real, M: SquareArr<T>>(f: impl Fn(usize, usize) -> T) -> M {
    let mut m = M::zero();
    for i in 0..M::N {
        for j in 0..M::N {
            m[i][j] = f(i, j);
        }
    }
    m
}

fn value_from<K: Kind, T: Real>(f: impl Fn(usize) -> T) -> K::Mv<(), T> {
    <K::Mv<(), T> as Extensor>::from_coeffs(K::arr_from_fn(f))
}

impl<M, A> SquareMap for M
where
    M: Extensor<Slots = (A,), Coef: Real>,
    A: Kind,
    <M::Kind as Kind>::Arr<A::Arr<M::Coef>>: SquareArr<M::Coef>,
{
    type Input = A;
    type Inverse = A::Mv<(M::Kind,), M::Coef>;

    fn inverse(self) -> Self::Inverse {
        typed_inverse::<M, A>(&linalg::inverse(self.coeffs()))
    }

    fn try_inverse(self) -> Option<Self::Inverse> {
        let f = linalg::lu(self.coeffs());
        linalg::regular(self.coeffs(), &f)
            .then(|| typed_inverse::<M, A>(&linalg::inverse_lu(&f)))
            .filter(Extensor::is_finite)
    }

    fn det(self) -> M::Coef {
        linalg::det(self.coeffs())
    }

    fn eigh(
        self,
    ) -> (
        <M::Kind as Kind>::Arr<M::Coef>,
        <M::Kind as Kind>::Arr<A::Mv<(), M::Coef>>,
    ) {
        eigh_pairs::<_, _, M::Kind, A>(self.coeffs())
    }

    fn eigvals(self) -> <M::Kind as Kind>::Arr<Complex<M::Coef>> {
        let (re, im) = linalg::eigvals(self.coeffs());
        <M::Kind as Kind>::arr_from_fn(|i| Complex::new(re[i], im[i]))
    }

    fn eig(
        self,
    ) -> (
        <M::Kind as Kind>::Arr<Complex<M::Coef>>,
        <M::Kind as Kind>::Arr<A::Mv<(), Complex<M::Coef>>>,
    ) {
        let a = self.coeffs();
        let (re, im) = linalg::eigvals(a);
        let values = <M::Kind as Kind>::arr_from_fn(|i| Complex::new(re[i], im[i]));
        let vectors = <M::Kind as Kind>::arr_from_fn(|k| {
            let (vr, vi) = linalg::eigvector(a, re[k], im[k]);
            <A::Mv<(), Complex<M::Coef>> as Extensor>::from_coeffs(A::arr_from_fn(|i| {
                Complex::new(vr[i], vi[i])
            }))
        });
        (values, vectors)
    }

    fn solve<X>(self, rhs: X) -> A::Mv<X::Slots, M::Coef>
    where
        X: Extensor<Kind = M::Kind, Coef = M::Coef>,
    {
        if const { <M::Coef as Coef>::RECORDS_RULES } && <M::Coef as Coef>::rules() {
            // On tape values (ADR-079): the factors of the plain numbers, a call per solve.
            let f = linalg::lu(&linalg::unrecorded(self.coeffs()));
            return solve_lu::<M, A, X>(&f, linalg::keep_lu(self.coeffs(), &f), &rhs);
        }
        solve_lu::<M, A, X>(&linalg::lu(self.coeffs()), None, &rhs)
    }

    fn try_solve<X>(self, rhs: X) -> Option<A::Mv<X::Slots, M::Coef>>
    where
        X: Extensor<Kind = M::Kind, Coef = M::Coef>,
    {
        if const { <M::Coef as Coef>::RECORDS_RULES } && <M::Coef as Coef>::rules() {
            let plain = linalg::unrecorded(self.coeffs());
            let f = linalg::lu(&plain);
            return linalg::regular(&plain, &f)
                .then(|| solve_lu::<M, A, X>(&f, linalg::keep_lu(self.coeffs(), &f), &rhs))
                .filter(Extensor::is_finite);
        }
        let f = linalg::lu(self.coeffs());
        linalg::regular(self.coeffs(), &f)
            .then(|| solve_lu::<M, A, X>(&f, None, &rhs))
            .filter(Extensor::is_finite)
    }
}

/// The coefficient matrix of a map `M` from `A`, square where `SquareMap` holds.
type Matrix<M, A> = <<M as Extensor>::Kind as Kind>::Arr<<A as Kind>::Arr<<M as Extensor>::Coef>>;

/// The LU factorization of a matrix of `M`'s coefficients with rows over `R` and columns over
/// `C`: a map's (`R` its output kind) or a pairing's transposed (`R` its second slot).
type MatrixLu<M, R, C> = linalg::Lu<
    <R as Kind>::Arr<<C as Kind>::Arr<<M as Extensor>::Coef>>,
    <<R as Kind>::Arr<<C as Kind>::Arr<<M as Extensor>::Coef>> as SquareArr<
        <M as Extensor>::Coef,
    >>::Vector,
>;

/// The inverse map `A <- K` of a map `M: K <- (A,)`, from its coefficients `inv`.
fn typed_inverse<M, A>(inv: &Matrix<M, A>) -> A::Mv<(M::Kind,), M::Coef>
where
    M: Extensor<Slots = (A,), Coef: Real>,
    A: Kind,
    Matrix<M, A>: SquareArr<M::Coef>,
{
    <A::Mv<(M::Kind,), M::Coef> as Extensor>::from_coeffs(A::arr_from_fn(|i| {
        <M::Kind as Kind>::arr_from_fn(|j| inv[i][j])
    }))
}

/// The `x` with `m.of(x) == rhs`, from the factorization `f` of the map `m: K <- (A,)`; with
/// a factorization `kept` on the tape, each solve one call of it (ADR-079).
fn solve_lu<M, A, X>(
    f: &MatrixLu<M, M::Kind, A>,
    kept: Option<Shared>,
    rhs: &X,
) -> A::Mv<X::Slots, M::Coef>
where
    M: Extensor<Slots = (A,), Coef: Real>,
    A: Kind,
    Matrix<M, A>: SquareArr<M::Coef>,
    X: Extensor<Kind = M::Kind, Coef = M::Coef>,
{
    let cols = rhs.coeffs().as_ref();
    // One solve per entry of the right-hand side's slot arrays, then the solutions'
    // coefficients gathered output first.
    let xs = <X::Slots as Slots>::from_flat(
        &mut |flat| {
            let mut b = <Matrix<M, A> as SquareArr<M::Coef>>::zero_vector();
            for (i, col) in cols.iter().enumerate() {
                b[i] = <X::Slots as Slots>::get_flat(col, flat);
            }
            if const { <M::Coef as Coef>::RECORDS_RULES }
                && let Some(shared) = kept
            {
                let mut x = A::arr_from_fn(|_| <M::Coef as Coef>::zero());
                linalg::lu_solve_recorded(f, shared, &b, x.as_mut());
                return x;
            }
            let x = linalg::lu_solve(f, &b);
            A::arr_from_fn(|i| x[i])
        },
        0,
    );
    let solutions = A::arr_from_fn(|i| <X::Slots as Slots>::map(&xs, &mut |x| x.as_ref()[i]));
    <A::Mv<X::Slots, M::Coef> as Extensor>::from_coeffs(solutions)
}

/// A map from a kind to itself.
///
/// ```
/// use gax::pga3d::Point;
/// assert_eq!(Point::<(), f64>::slot().trace(), 4.0); // the identity on a 4-dimensional kind
/// ```
pub trait Endomorphism: SquareMap {
    /// The trace: the sum of the diagonal, a basis-independent invariant.
    fn trace(self) -> Self::Coef;
}

impl<M> Endomorphism for M
where
    M: SquareMap<Input = <M as Extensor>::Kind>,
{
    fn trace(self) -> M::Coef {
        let c = self.coeffs();
        let n = <M::Kind as Kind>::N;
        let diagonal = |i: usize| <M::Slots as Slots>::get_flat(&c.as_ref()[i], i);
        (1..n).fold(diagonal(0), |t, i| t + diagonal(i))
    }
}

/// A bilinear form `Scalar <- (A, A)`.
///
/// ```
/// use gax::pga2d::{Line, Point, Scalar};
/// // Two positive definite forms on twists (points in PGA2D), from dyads of lines.
/// let mut k: Scalar<(Point, Point), f64> = Scalar::zero();
/// let mut m: Scalar<(Point, Point), f64> = Scalar::zero();
/// for (a, b, c) in [(1.0, 0.0, 0.5), (0.0, 1.0, -0.3), (0.7, 0.7, 0.2)] {
///     let l: Scalar<(Point,), f64> = Line::new(a, b, c) & Point::slot();
///     k += l * l;
///     m += (l * l).gp(2.0);
/// }
/// let (values, modes) = k.eigh(m); // modes are values of the slot kind
/// assert!(values.iter().all(|v| (v - 0.5).abs() < 1e-10));
/// let _: Point<(), f64> = modes[0];
/// ```
///
/// The trait is implemented for every extensor with two slots of one kind, and refuses at
/// compile time one whose output kind is not a scalar (its other coefficients would be
/// ignored):
///
/// ```compile_fail
/// use gax::Form;
/// use gax::pga3d::{Plane, Point};
/// let f = Point::<(Plane, Plane), f64>::zero(); // point-valued
/// let _ = Form::eigh(f, f);
/// ```
pub trait Form: Extensor<Coef: Real> {
    /// The slot kind.
    type Slot: Kind;

    /// Generalized symmetric eigenproblem against a positive definite `metric` form:
    /// `self(x, ·) = λ metric(x, ·)`. Returns the eigenvalues in ascending order and the
    /// eigenvectors as values of the slot kind, normalized to `metric(x, x) = 1`.
    ///
    /// A form's eigenproblem always names its metric: against the identity, the eigenvalues
    /// of a form change with the basis (a form transforms as `Pᵀ F P`, not `P⁻¹ F P`), so
    /// only a metric makes them geometric. This is how vibration modes come out as motions:
    /// `stiffness.eigh(inertia)` returns twists. Where the coefficient basis is orthonormal
    /// (Euclidean vectors, rotors), [`identity`](Self::identity) is that metric. If `metric`
    /// is not positive definite the results are NaN.
    #[allow(clippy::type_complexity)]
    fn eigh(
        self,
        metric: Self,
    ) -> (
        <Self::Slot as Kind>::Arr<Self::Coef>,
        <Self::Slot as Kind>::Arr<<Self::Slot as Kind>::Mv<(), Self::Coef>>,
    );

    /// The identity form `δᵢⱼ` in the coefficient basis, `x, y ↦ Σᵢ xᵢ yᵢ`: the metric of the
    /// coefficient inner product, Euclidean where the layout is orthonormal (VGA vectors and
    /// rotors) and a choice of basis elsewhere. `form.eigh(Scalar::identity())` is the
    /// symmetric eigenproblem of the coefficient matrix, as `form.as_map().eigh()`.
    fn identity() -> Self;

    /// [`eigh`](Self::eigh) against a metric that is only positive *semi*definite
    /// (PGA's point weight, a norm blind to translations): the directions the metric does not
    /// measure have infinite eigenvalues, listed last as `+∞`; the finite ones come first,
    /// ascending, with eigenvectors normalized to `metric(x, x) = 1`. Solved exactly as
    /// `metric(x, ·) = μ (self + σ metric)(x, ·)`, `λ = 1/μ − σ` (infinite modes get `μ = 0`),
    /// which needs `self` positive definite on the metric's null space (numga's `eig` against
    /// the default metric, in fitting, registration and triangulation).
    #[allow(clippy::type_complexity)]
    fn eigh_semidefinite(
        self,
        metric: Self,
    ) -> (
        <Self::Slot as Kind>::Arr<Self::Coef>,
        <Self::Slot as Kind>::Arr<<Self::Slot as Kind>::Mv<(), Self::Coef>>,
    );

    /// Least squares of a symmetric form in a metric: of the `x` with `self(x, ·) == rhs`, the
    /// one smallest in `metric(x, x)`, its modes of little curvature dropped (numga's
    /// `form.lstsq(rhs, metric, rcond=…)`). The form is diagonalized against the metric
    /// ([`eigh`](Self::eigh), which needs the metric positive definite), and each mode solved on
    /// its own, `x = Σ mᵢ rhs(mᵢ) / λᵢ`. A mode whose curvature per unit metric, `|λᵢ|`, is at
    /// most `rcond` times the largest is left out, so the cutoff is a ratio of curvatures,
    /// independent of basis and units: a Gauss–Newton step on a problem with an unobservable
    /// direction (a reconstruction's scale) has no component along it in the metric.
    ///
    /// ```
    /// use gax::Form;
    /// use gax::vga3d::{Scalar, Vector};
    /// // The curvature of an energy flat along z, and a gradient with a part along z: the step
    /// // solves x and y and leaves z at zero.
    /// let e = |x, y, z| Vector::<(), f64>::new(x, y, z) | Vector::slot();
    /// let curvature = e(1.0, 0.0, 0.0) * e(1.0, 0.0, 0.0) + (e(0.0, 1.0, 0.0) * e(0.0, 1.0, 0.0)) * 4.0
    ///     + (e(0.0, 0.0, 1.0) * e(0.0, 0.0, 1.0)) * 1e-9;
    /// let gradient = e(2.0, 8.0, 5.0);
    /// let step = curvature.lstsq_in(gradient, Form::identity(), 1e-6);
    /// assert!((step - Vector::new(2.0, 2.0, 0.0)).norm() < 1e-12);
    /// # let _ = Scalar::<(), f64>::new;
    /// ```
    fn lstsq_in(
        self,
        rhs: <Self::Kind as Kind>::Mv<(Self::Slot,), Self::Coef>,
        metric: Self,
        rcond: Self::Coef,
    ) -> <Self::Slot as Kind>::Mv<(), Self::Coef>;
}

impl<M, A> Form for M
where
    M: Extensor<Slots = (A, A), Coef: Real>,
    A: Kind,
    A::Arr<A::Arr<M::Coef>>: SquareArr<M::Coef>,
{
    type Slot = A;

    fn eigh(self, metric: M) -> (A::Arr<M::Coef>, A::Arr<A::Mv<(), M::Coef>>) {
        scalar_valued::<M>();
        let a = &self.coeffs().as_ref()[0];
        let b = &metric.coeffs().as_ref()[0];
        let n = <A::Arr<A::Arr<M::Coef>> as SquareArr<M::Coef>>::N;
        let (vals, xs) = linalg::eigh_generalized(&symmetrize(a), &symmetrize(b), sweeps(n));
        pairs::<_, _, A, A>(&vals, &xs)
    }

    fn eigh_semidefinite(self, metric: M) -> (A::Arr<M::Coef>, A::Arr<A::Mv<(), M::Coef>>) {
        type T<M> = <M as Extensor>::Coef;
        scalar_valued::<M>();
        let a = symmetrize(&self.coeffs().as_ref()[0]);
        let b = symmetrize(&metric.coeffs().as_ref()[0]);
        let n = <A::Arr<A::Arr<T<M>>> as SquareArr<T<M>>>::N;
        // A shift that makes `a + σ b` comparable in scale with `b`: the ratio of their traces.
        let (ta, tb) = (0..n).fold((T::<M>::zero(), T::<M>::zero()), |(ta, tb), i| {
            (ta + a[i][i].abs(), tb + b[i][i].abs())
        });
        let sigma = if T::<M>::all_lt(T::<M>::zero(), tb) {
            ta / tb
        } else {
            T::<M>::one()
        };
        let shifted: A::Arr<A::Arr<T<M>>> = matrix_from(|i, j| a[i][j] + sigma * b[i][j]);
        // `b x = μ (a + σ b) x`, μ ascending: λ = 1/μ − σ descends; finite λ have μ > 0.
        let (mus, xs) = linalg::eigh_generalized(&b, &shifted, sweeps(n));
        let tiny = T::<M>::epsilon() * T::<M>::from_i64(64);
        let largest = (0..n).fold(T::<M>::zero(), |m, k| m.max(mus[k].abs()));
        let finite = |k: usize| T::<M>::all_lt(tiny * largest, mus[k]);
        let lambda = |k: usize| {
            if finite(k) {
                mus[k].recip() - sigma
            } else {
                T::<M>::from_f64(f64::INFINITY)
            }
        };
        // Ascending λ: the order of descending μ. Eigenvectors rescaled to b(x, x) = 1 where
        // finite (`eigh_generalized` normalizes them to (a + σ b)(x, x) = 1, so b(x, x) = μ).
        let vals = A::arr_from_fn(|r| lambda(n - 1 - r));
        let vecs = A::arr_from_fn(|r| {
            let k = n - 1 - r;
            let scale = if finite(k) {
                mus[k].sqrt().recip()
            } else {
                T::<M>::one()
            };
            value_from::<A, T<M>>(|i| xs[k][i] * scale)
        });
        (vals, vecs)
    }

    fn lstsq_in(
        self,
        rhs: <M::Kind as Kind>::Mv<(A,), M::Coef>,
        metric: M,
        rcond: M::Coef,
    ) -> A::Mv<(), M::Coef> {
        type T<M> = <M as Extensor>::Coef;
        let (values, modes) = Form::eigh(self, metric);
        let (values, modes) = (values.as_ref(), modes.as_ref());
        let largest = values.iter().fold(T::<M>::zero(), |l, v| l.max(v.abs()));
        let r = &rhs.coeffs().as_ref()[0];
        let mut x = A::arr_from_fn(|_| T::<M>::zero());
        for (&value, mode) in values.iter().zip(modes) {
            if T::<M>::all_lt(rcond * largest, value.abs()) {
                let m = mode.coeffs().as_ref();
                let reading = r
                    .as_ref()
                    .iter()
                    .zip(m)
                    .fold(T::<M>::zero(), |s, (a, b)| a.mul_add(*b, s));
                let weight = reading / value;
                for (xi, mi) in x.as_mut().iter_mut().zip(m) {
                    *xi = weight.mul_add(*mi, *xi);
                }
            }
        }
        A::Mv::<(), T<M>>::from_coeffs(x)
    }

    fn identity() -> M {
        scalar_valued::<M>();
        let n = A::N;
        M::from_coeffs(<M::Kind as Kind>::arr_from_fn(|k| {
            <M::Slots as Slots>::from_flat(
                &mut |f| {
                    if k == 0 && f / n == f % n {
                        M::Coef::one()
                    } else {
                        M::Coef::zero()
                    }
                },
                0,
            )
        }))
    }
}

/// A correlation `C(A) <- A`: a map of a kind to its complement, in the opposite orientation
/// (PGA2D's stiffness and inertia from twists to forques, a polarity from points to planes, a
/// Hodge dual). It has no eigenvalues of its own, as an endomorphism has; through the
/// regressive product it is a bilinear form, `⟨c(x), y⟩` (the extrinsic factor first, as
/// [`Complement`](crate::cast::Complement) pairs: symmetric exactly when `c` is its own
/// adjugate), and its spectrum is relative to a second correlation, as a form's is to a second
/// form (ADR-014, amended 2026-11-01).
///
/// ```
/// use gax::pga2d::{Forque, Twist};
/// use gax::ApproxEq;
/// // A stiffness and an inertia from twists (extrinsic points) to forques (intrinsic lines),
/// // from dyads of the lines that read them.
/// let mut k = Forque::<(Twist,)>::zero();
/// let mut m = k;
/// for (a, b, c) in [(1.0, 0.0, 0.5), (0.0, 1.0, -0.3), (0.7, 0.7, 0.2)] {
///     let l = Forque::new(a, b, c);
///     k += l * (l & Twist::slot());
///     m += (l * (l & Twist::slot())).gp(2.0);
/// }
/// let (values, modes) = k.eigh_in(m);
/// assert!(values.iter().all(|v| (v - 0.5).abs() < 1e-10));
/// // Each mode: `k(x) = λ m(x)`, and a unit of the inertia, `⟨m(x) ∨ x⟩₀ = 1`.
/// assert!(k.of(modes[0]).approx_eq(&(m.of(modes[0]) * values[0]), 1e-10));
/// assert!(((m.of(modes[0]) & modes[0]).s() - 1.0).abs() < 1e-10);
/// ```
pub trait Correlation: Extensor<Coef: Real> {
    /// The input kind `A`, whose complement is the output kind.
    type Input: Kind;

    /// The generalized symmetric eigenproblem `self(x) = λ metric(x)` against a definite
    /// correlation `metric` of the same kinds: the eigenvalues ascending and the eigenvectors as
    /// values of the input kind, normalized to `⟨metric(x), x⟩ = ±1` (the metric's sign).
    /// Solved on the forms `⟨self(x), y⟩` and `⟨metric(x), y⟩`, symmetrized, the pairing read
    /// with the extrinsic factor first ([`Complement`](crate::cast::Complement)): the reading
    /// in which a correlation that equals its adjugate is a symmetric form. A metric definite
    /// of the other sign (a negative form) is taken as its negative, so the result does not
    /// depend on a common sign of the two. If `metric` is not definite the results are NaN.
    #[allow(clippy::type_complexity)]
    fn eigh_in(
        self,
        metric: Self,
    ) -> (
        <Self::Input as Kind>::Arr<Self::Coef>,
        <Self::Input as Kind>::Arr<<Self::Input as Kind>::Mv<(), Self::Coef>>,
    );
}

impl<M, A> Correlation for M
where
    M: Extensor<Slots = (A,), Coef: Real>,
    A: crate::cast::Complement<Out = M::Kind>,
    A::Arr<A::Arr<M::Coef>>: SquareArr<M::Coef>,
{
    type Input = A;

    fn eigh_in(self, metric: M) -> (A::Arr<M::Coef>, A::Arr<A::Mv<(), M::Coef>>) {
        type T<M> = <M as Extensor>::Coef;
        // The form `⟨c(x), y⟩` (extrinsic factor first) as a matrix on the input kind: row `j`
        // (the blade of `y`) is the output row `y` pairs with, signed.
        let paired = |c: &M, sign: T<M>| -> A::Arr<A::Arr<T<M>>> {
            let rows = c.coeffs();
            let f: A::Arr<A::Arr<T<M>>> = A::arr_from_fn(|j| {
                let (o, negative) = A::PAIRS[j];
                let s = if negative { -sign } else { sign };
                A::arr_from_fn(|i| <M::Slots as Slots>::get_flat(&rows.as_ref()[o], i) * s)
            });
            symmetrize(&f)
        };
        let g = paired(&metric, T::<M>::one());
        // The metric's sign in this pairing, by its trace.
        let trace = (0..A::N).fold(T::<M>::zero(), |t, i| t + g[i][i]);
        let sign = T::<M>::select_lt(trace, T::<M>::zero(), -T::<M>::one(), T::<M>::one());
        let (a, b) = (paired(&self, sign), paired(&metric, sign));
        let n = <A::Arr<A::Arr<T<M>>> as SquareArr<T<M>>>::N;
        let (vals, xs) = linalg::eigh_generalized(&a, &b, sweeps(n));
        pairs::<_, _, A, A>(&vals, &xs)
    }
}

/// A pairing `Scalar <- (A, B)` between two kinds with the same number of coefficients: a
/// bilinear form, or the regressive product of a plane and a point.
///
/// ```
/// use gax::pga3d::{Motor, Plane, Point, Scalar};
/// let m = Motor::<(), f64>::translation(Point::direction(1.0, 0.0, 0.0));
/// let t: Point<(Point,), f64> = m >> Point::slot();
/// let pairing: Scalar<(Plane, Point), f64> = Plane::slot() & Point::slot();
/// let on_planes: Plane<(Plane,), f64> = pairing.solve(Plane::slot() & t);
/// let (l, p) = (Plane::new(1.0, 0.0, 0.0, -2.0), Point::xyz(3.0, 1.0, 0.0));
/// assert!(((on_planes.of(l) & p).s() - (l & t.of(p)).s()).abs() < 1e-12);
/// ```
///
/// As for [`Form`], an output kind that is not a scalar is refused at compile time:
///
/// ```compile_fail
/// use gax::Pairing;
/// use gax::pga3d::{Plane, Point};
/// let f = Point::<(Plane, Point), f64>::zero(); // point-valued
/// let _ = Pairing::solve(f, Point::<(Point,), f64>::zero());
/// ```
pub trait Pairing: Extensor<Coef: Real> {
    /// The first slot's kind.
    type First: Kind;
    /// The second slot's kind.
    type Second: Kind;

    /// Solve `self(x, ·) == rhs(l, ·)` for `x`, for every value of `rhs`'s leading slots `l`.
    ///
    /// With `rhs` a linear form (one slot) the solution is a value; with leading slots it is
    /// a map on them. The induced map of a point map `t` on planes, which exists even when `t`
    /// is singular, is `(Plane::slot() & Point::slot()).solve(Plane::slot() & t)`. (A square
    /// map's [`SquareMap::solve`] inverts the map itself, `self.of(x) == rhs`.)
    ///
    /// A singular pairing gives non-finite coefficients; [`try_solve`](Self::try_solve) checks.
    fn solve<R>(
        self,
        rhs: R,
    ) -> <Self::First as Kind>::Mv<<R::Slots as SplitLast>::Init, Self::Coef>
    where
        R: Extensor<Kind = Self::Kind, Coef = Self::Coef>,
        R::Slots: SplitLast<Last = Self::Second>;

    /// [`solve`](Self::solve), or `None` where the pairing is singular (by the test of
    /// [`SquareMap::try_inverse`], on its coefficient matrix) or the solution is not finite.
    ///
    /// ```
    /// use gax::pga3d::{Plane, Point, Scalar};
    /// let r = Plane::<(), f64>::new(1.0, 0.0, 0.0, -2.0) & Point::slot();
    /// let joins: Scalar<(Plane, Point), f64> = Plane::slot() & Point::slot();
    /// assert_eq!(joins.try_solve(r), Some(Plane::new(1.0, 0.0, 0.0, -2.0)));
    /// // PGA's metric does not see `e0`: points paired by it cannot be told apart.
    /// let metric: Scalar<(Point, Point), f64> = Point::slot() | Point::slot();
    /// assert_eq!(metric.try_solve(Point::xyz(1.0, 0.0, 0.0) | Point::slot()), None);
    /// ```
    #[allow(clippy::type_complexity)]
    fn try_solve<R>(
        self,
        rhs: R,
    ) -> Option<<Self::First as Kind>::Mv<<R::Slots as SplitLast>::Init, Self::Coef>>
    where
        R: Extensor<Kind = Self::Kind, Coef = Self::Coef>,
        R::Slots: SplitLast<Last = Self::Second>;
}

impl<M, A, B> Pairing for M
where
    M: Extensor<Slots = (A, B), Coef: Real>,
    A: Kind,
    B: Kind,
    A::Arr<B::Arr<M::Coef>>: SquareArr<M::Coef>,
    B::Arr<A::Arr<M::Coef>>: SquareArr<M::Coef>,
{
    type First = A;
    type Second = B;

    fn solve<R>(self, rhs: R) -> A::Mv<<R::Slots as SplitLast>::Init, M::Coef>
    where
        R: Extensor<Kind = M::Kind, Coef = M::Coef>,
        R::Slots: SplitLast<Last = B>,
    {
        scalar_valued::<M>();
        let ft = transposed::<M, A, B>(&self);
        solve_pairing::<M, A, B, R>(&linalg::lu(&ft), &rhs)
    }

    fn try_solve<R>(self, rhs: R) -> Option<A::Mv<<R::Slots as SplitLast>::Init, M::Coef>>
    where
        R: Extensor<Kind = M::Kind, Coef = M::Coef>,
        R::Slots: SplitLast<Last = B>,
    {
        scalar_valued::<M>();
        let ft = transposed::<M, A, B>(&self);
        let f = linalg::lu(&ft);
        linalg::regular(&ft, &f)
            .then(|| solve_pairing::<M, A, B, R>(&f, &rhs))
            .filter(Extensor::is_finite)
    }
}

/// Refuses, at compile time, a form or a pairing whose output kind is not scalar: the blanket
/// impls of [`Form`] and [`Pairing`] take any extensor with two slots, and read coefficient 0
/// only, which for a larger output kind would silently drop the rest (as [`FormAsMap`] refuses).
#[inline(always)]
fn scalar_valued<M: Extensor>() {
    const {
        assert!(
            <M::Kind as Kind>::N == 1,
            "forms and pairings are scalar-valued (`Scalar<(A, B)>`): this extensor has a larger output kind"
        );
    };
}

/// The transposed coefficients `Fᵀ` of a pairing: `form(x, y) = Σ_ij F[i][j] x_i y_j`, so
/// `form(x, ·) = r(·)` is `Fᵀ x = r`.
fn transposed<M, A, B>(form: &M) -> B::Arr<A::Arr<M::Coef>>
where
    M: Extensor<Slots = (A, B), Coef: Real>,
    A: Kind,
    B: Kind,
    A::Arr<B::Arr<M::Coef>>: SquareArr<M::Coef>,
    B::Arr<A::Arr<M::Coef>>: SquareArr<M::Coef>,
{
    let f = &form.coeffs().as_ref()[0];
    matrix_from(|i, j| f[j][i])
}

/// The `x` with `form(x, ·) == rhs(l, ·)`, from the factorization `f` of the pairing's `Fᵀ`.
fn solve_pairing<M, A, B, R>(
    f: &MatrixLu<M, B, A>,
    rhs: &R,
) -> A::Mv<<R::Slots as SplitLast>::Init, M::Coef>
where
    M: Extensor<Slots = (A, B), Coef: Real>,
    A: Kind,
    B: Kind,
    B::Arr<A::Arr<M::Coef>>: SquareArr<M::Coef>,
    R: Extensor<Kind = M::Kind, Coef = M::Coef>,
    R::Slots: SplitLast<Last = B>,
{
    type Init<R> = <<R as Extensor>::Slots as SplitLast>::Init;
    let r = &rhs.coeffs().as_ref()[0];
    let nb = B::N;
    let solve_at = |l: usize| {
        let mut b = <B::Arr<A::Arr<M::Coef>> as SquareArr<M::Coef>>::zero_vector();
        for j in 0..nb {
            b[j] = <R::Slots as Slots>::get_flat(r, l * nb + j);
        }
        linalg::lu_solve(f, &b)
    };
    // One solve per value of the leading slots, then gathered output first.
    let xs = <Init<R> as Slots>::from_flat(
        &mut |l| {
            let x = solve_at(l);
            A::arr_from_fn(|i| x[i])
        },
        0,
    );
    let coeffs = A::arr_from_fn(|i| <Init<R> as Slots>::map(&xs, &mut |x| x.as_ref()[i]));
    <A::Mv<Init<R>, M::Coef> as Extensor>::from_coeffs(coeffs)
}

/// `(F + Fᵀ) / 2`: a form's symmetric part, which is all an eigenproblem sees.
fn symmetrize<T: Real, S: SquareArr<T>>(f: &S) -> S {
    let half = T::from_f64(0.5);
    matrix_from(|i, j| (f[i][j] + f[j][i]) * half)
}

/// Eigenvalues `vals` on `K` and eigenvectors (the rows of `vecs`) as values of `A`.
#[allow(clippy::type_complexity)]
fn pairs<T: Real, S: SquareArr<T>, K: Kind, A: Kind>(
    vals: &S::Vector,
    vecs: &S,
) -> (K::Arr<T>, K::Arr<A::Mv<(), T>>) {
    (
        K::arr_from_fn(|k| vals[k]),
        K::arr_from_fn(|k| value_from::<A, T>(|i| vecs[k][i])),
    )
}

/// The symmetric eigenproblem of `a`'s symmetric part, eigenvalues ascending, as [`pairs`].
#[allow(clippy::type_complexity)]
fn eigh_pairs<T: Real, S: SquareArr<T>, K: Kind, A: Kind>(
    a: &S,
) -> (K::Arr<T>, K::Arr<A::Mv<(), T>>) {
    let (mut vals, mut vecs) = linalg::eigh(&symmetrize(a), sweeps(S::N));
    linalg::sort_pairs(&mut vals, &mut vecs);
    pairs::<T, S, K, A>(&vals, &vecs)
}

/// Contract an extensor's output with its first slot, which must be the output's own kind
/// (numga's `trace(slot)`): a blade-matching contraction with no metric. The result is a
/// scalar with the remaining slots. Use `m.trace_at::<I>()` to trace slot `I`.
pub trait TraceFirst: Extensor {
    /// The result: a scalar extensor with the remaining slots.
    type Output;
    /// `Σ_k m[k][k][rest]`.
    fn trace_first(self) -> Self::Output;
}

impl<M> TraceFirst for M
where
    M: Extensor,
    M::Slots: SplitFirst<Head = M::Kind>,
{
    type Output = <<M::Kind as Kind>::Scalar as Kind>::Mv<<M::Slots as SplitFirst>::Tail, M::Coef>;
    fn trace_first(self) -> Self::Output {
        use crate::slots::SlotArr;
        type Tail<M> = <<M as Extensor>::Slots as SplitFirst>::Tail;
        let c = self.coeffs().as_ref();
        let term = |k: usize| {
            SlotArr::<Tail<M>, M::Coef>(<M::Slots as SplitFirst>::split(&c[k]).as_ref()[k])
        };
        let v = (1..c.len()).fold(term(0), |acc, k| acc + term(k)).0;
        <Self::Output as Extensor>::from_coeffs(<<M::Kind as Kind>::Scalar as Kind>::arr_from_fn(
            |_| v,
        ))
    }
}

/// The two leading slots of an extensor and the rest: `(A, B, Rest)`.
type Second<S> = <<S as SplitFirst>::Tail as SplitFirst>::Head;
/// The slots after the two leading ones.
type Rest<S> = <<S as SplitFirst>::Tail as SplitFirst>::Tail;

/// A two-slot sum's coefficients: the output kind's array over the slots after the first two.
type PairSum<M> = <<M as Extensor>::Kind as Kind>::Arr<
    <Rest<<M as Extensor>::Slots> as Slots>::Arr<<M as Extensor>::Coef>,
>;

/// Sum the leading two slots of `m` over pairs of blades: for each `(i, j, w)` of `pairs`, `w`
/// times the coefficients with blade `i` in the first slot and `j` in the second.
fn sum_pairs<M, I>(m: &M, pairs: &I) -> PairSum<M>
where
    M: Extensor,
    I: Iterator<Item = (usize, usize, M::Coef)> + Clone,
    M::Slots: SplitFirst,
    <M::Slots as SplitFirst>::Tail: SplitFirst,
{
    use crate::slots::SlotArr;
    let c = m.coeffs().as_ref();
    <M::Kind as Kind>::arr_from_fn(|o| {
        let first = <M::Slots as SplitFirst>::split(&c[o]);
        let zero = SlotArr::<Rest<M::Slots>, M::Coef>(<Rest<M::Slots> as Slots>::from_flat(
            &mut |_| M::Coef::zero(),
            0,
        ));
        pairs
            .clone()
            .fold(zero, |acc, (i, j, w)| {
                let second =
                    <<M::Slots as SplitFirst>::Tail as SplitFirst>::split(&first.as_ref()[i]);
                acc + SlotArr::<Rest<M::Slots>, M::Coef>(second.as_ref()[j]).scale(w)
            })
            .0
    })
}

/// The trace of an extensor's first two slots through the regressive product (numga's
/// `trace(1, 2)`; ADR-014, amended 2026-11-01): slots of complementary kinds `(A, B)`, the
/// second the complement of the first in the opposite orientation, summed as `Σₖ m(eₖ, eᵏ)`
/// over the blades `eₖ` of `A` and the `eᵏ` of `B` that pair to `δₗₖ`, the pairing read with
/// the extrinsic factor first: `⟨eₗ ∨ eᵏ⟩₀` for an extrinsic `A`, `⟨eᵏ ∨ eₗ⟩₀` for an intrinsic
/// one (numga's rule since its `4e5f35cc`; [`Complement`](crate::cast::Complement)). So the
/// trace is the same with the two slots exchanged, `m.swap().trace_inputs()`. No metric, so
/// it exists in PGA. The result keeps the output kind and the other slots. On the form that
/// reads a map `f: K <- K` extrinsic first (`f & C::slot()` for an extrinsic `K` and its
/// complement `C`, `C::slot() & f` for an intrinsic one) it is `f.trace()`; move other slots
/// to the front with `at` first (`m.at::<3>().at::<2>()` brings slots 1 and 3).
///
/// ```
/// use gax::Endomorphism;
/// use gax::pga3d::{Motor, Plane, Point, Scalar};
/// let m = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), 0.4);
/// let f: Point<(Point,)> = m >> Point::slot();
/// let form = (Plane::slot() & f).cast::<Scalar>(); // Scalar <- (Plane, Point)
/// assert!((form.trace_inputs().s() - f.trace()).abs() < 1e-12);
/// ```
pub trait TraceInputs: Extensor {
    /// The output kind with the slots after the first two.
    type Output;
    /// `Σₖ m(eₖ, eᵏ, …)` through `∨`.
    fn trace_inputs(self) -> Self::Output;
}

impl<M> TraceInputs for M
where
    M: Extensor,
    M::Slots: SplitFirst,
    <M::Slots as SplitFirst>::Tail: SplitFirst,
    Second<M::Slots>: crate::cast::Complement<Out = <M::Slots as SplitFirst>::Head>,
{
    type Output = <M::Kind as Kind>::Mv<Rest<M::Slots>, M::Coef>;

    fn trace_inputs(self) -> Self::Output {
        // Blade `j` of `B` pairs with blade `i` of `A` to `s`, read with the extrinsic factor
        // first as `Complement` of `B` lists them, so `eⁱ = s Bⱼ`.
        let pairs = <Second<M::Slots> as crate::cast::Complement>::PAIRS
            .iter()
            .enumerate()
            .map(|(j, &(i, negative))| {
                let s = if negative {
                    -M::Coef::one()
                } else {
                    M::Coef::one()
                };
                (i, j, s)
            });
        Self::Output::from_coeffs(sum_pairs(&self, &pairs))
    }
}

/// The contraction of an extensor's first two slots through the metric (numga's `contract(1,
/// 2)`, and `contract()` on a form; ADR-014, amended 2026-11-01): two slots of one kind `A`,
/// summed as `Σₖ m(eₖ, eᵏ)` over its blades and their reciprocals under the metric `⟨a ~b⟩₀`
/// (numga's `dot`, gax's `a.metric(b)`). It needs the metric non-degenerate on `A`
/// ([`Reciprocal`](crate::calculus::Reciprocal)): not on a PGA kind holding `e0`, where
/// [`TraceInputs`] pairs a kind with its complement instead. On a form read from a map,
/// `A::slot().metric(f).contract()` is `f.trace()`; the Cauchy–Green stretch of a deformation
/// `F` is `F.metric(F).contract()`.
///
/// ```
/// use gax::vga3d::{Bivector, Vector};
/// // The stretch of a deformation of the planes (bivectors): the sum of the squared lengths of
/// // the images of an orthonormal basis, through the metric (positive on bivectors).
/// let f = Bivector::<(Bivector,)>::from_images([
///     Bivector::new(2.0, 0.0, 0.0),
///     Bivector::new(0.0, 1.0, 1.0),
///     Bivector::new(0.0, 0.0, 3.0),
/// ]);
/// let stretch = f.metric(f).contract().s();
/// assert!((stretch - (4.0 + 2.0 + 9.0)).abs() < 1e-12);
/// # let _ = Vector::<(), f64>::zero();
/// ```
pub trait Contract: Extensor {
    /// The output kind with the slots after the first two.
    type Output;
    /// `Σₖ m(eₖ, eᵏ, …)` through the metric.
    fn contract(self) -> Self::Output;
}

impl<M, A> Contract for M
where
    M: Extensor,
    M::Slots: SplitFirst<Head = A>,
    <M::Slots as SplitFirst>::Tail: SplitFirst<Head = A>,
    A: crate::calculus::Reciprocal,
{
    type Output = <M::Kind as Kind>::Mv<Rest<M::Slots>, M::Coef>;

    fn contract(self) -> Self::Output {
        // The reciprocal under the metric `⟨a ~b⟩₀` is the scalar product's (`FRAME`), times
        // the reverse's sign of the blade's grade.
        let pairs = (0..A::N).flat_map(|i| {
            let grade = A::BLADES[i].len().saturating_sub(1);
            let reverse = if (grade * grade.saturating_sub(1) / 2) % 2 == 0 {
                1
            } else {
                -1
            };
            A::FRAME[i]
                .iter()
                .map(move |&(k, num, den)| (i, k, M::Coef::from_ratio(reverse * num, den)))
        });
        Self::Output::from_coeffs(sum_pairs(&self, &pairs))
    }
}

/// One column of a least-squares problem in an extensor's layout: an output coefficient array
/// over the slots `S` (the image of one input blade).
pub struct Col<K: Kind, S: Slots, T: Coef>(pub K::Arr<S::Arr<T>>);

#[allow(clippy::expl_impl_clone_on_copy)]
impl<K: Kind, S: Slots, T: Coef> Clone for Col<K, S, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<K: Kind, S: Slots, T: Coef> Copy for Col<K, S, T> {}

impl<K: Kind, S: Slots, T: Coef> PartialEq for Col<K, S, T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<K: Kind, S: Slots, T: Coef> core::fmt::Debug for Col<K, S, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.0.fmt(f)
    }
}

impl<K: Kind, S: Slots, T: Real> Column<T> for Col<K, S, T> {
    #[inline(always)]
    fn dot(&self, other: &Self) -> T {
        let (a, b) = (self.0.as_ref(), other.0.as_ref());
        fold_all_pairs::<S, _, _>(a, b, T::zero(), |s, x, y| x.mul_add(y, s))
    }

    #[inline(always)]
    fn rotate(a: &mut Self, b: &mut Self, c: T, s: T) {
        let na = K::arr_zip(&a.0, &b.0, |x, y| S::zip(x, y, &mut |p, q| c * *p - s * *q));
        let nb = K::arr_zip(&a.0, &b.0, |x, y| S::zip(x, y, &mut |p, q| s * *p + c * *q));
        a.0 = na;
        b.0 = nb;
    }
}

/// `H × H` coefficient matrices.
type Sq<H, T> = <H as Kind>::Arr<<H as Kind>::Arr<T>>;

/// The columns of a map's first slot `H`: the images of `H`'s blades, each a `K` over the
/// remaining slots `R`.
#[inline]
fn first_columns<K, H, R, S, T>(m: &K::Arr<S::Arr<T>>) -> H::Arr<Col<K, R, T>>
where
    K: Kind,
    H: Kind,
    R: Slots,
    S: SplitFirst<Head = H, Tail = R>,
    T: Real,
{
    let rows = m.as_ref();
    H::arr_from_fn(|h| Col(K::arr_from_fn(|k| S::split(&rows[k]).as_ref()[h])))
}

/// The least-squares factorization of the columns `cols` (each a `K` over the slots `R`): the
/// rotated columns, `V`, and the weights `1/σᵢ²` above the cutoff.
#[allow(clippy::type_complexity)]
#[inline]
fn factor<K, R, T, A, V>(cols: &A, rcond: Option<T>) -> (A, V, V::Vector)
where
    K: Kind,
    R: Slots,
    T: Real,
    A: Copy + linalg::Columns<Col<K, R, T>>,
    V: SquareArr<T>,
{
    let n = V::N;
    let (w, v): (A, V) = linalg::orthogonalize(cols, sweeps(n));
    // NumPy's default cutoff for `lstsq`: machine epsilon times the larger dimension.
    let size = (K::N * R::SIZE).max(n);
    let cut = rcond.unwrap_or_else(|| T::epsilon() * T::from_i64(size as i64));
    let weights = linalg::pinv_weights::<T, Col<K, R, T>, A, V>(&w, cut);
    (w, v, weights)
}

/// The Moore–Penrose pseudo-inverse of a map `K <- (H,)` of any shape, by one-sided Jacobi:
/// the map `H <- (K,)` that sends `b` to the minimum-norm least-squares solution of
/// `self.of(x) ≈ b`. Norms are those of the coefficients (as in `numpy.linalg` and numga), not the
/// algebra's metric.
///
/// ```
/// use gax::pga3d::{Line, Point, intrinsic};
/// use gax::ApproxEq;
/// // Points to the lines joining them to `q`: rank 3 of 4 (`q` itself maps to zero).
/// let q = Point::<(), f64>::xyz(0.0, 0.0, 1.0);
/// let through_q: intrinsic::Line<(Point,), f64> = q & Point::slot();
/// let back: Point<(intrinsic::Line,), f64> = through_q.pinv();
/// let l = through_q.of(Point::xyz(1.0, 2.0, 3.0));
/// // The least-norm point whose line through `q` is `l`.
/// let x = back.of(l);
/// assert!(through_q.of(x).approx_eq(&l, 1e-12));
/// ```
pub trait PseudoInverse: Extensor<Coef: Real> {
    /// The pseudo-inverse map, from the output kind back to the slot's.
    type Output: Extensor;
    /// With the default cutoff of `numpy.linalg.lstsq`: singular values at most `ε · max(rows, columns)` times the
    /// largest are treated as zero.
    fn pinv(self) -> Self::Output;
    /// With the cutoff `rcond` relative to the largest singular value.
    fn pinv_with(self, rcond: Self::Coef) -> Self::Output;
}

impl<M, H> PseudoInverse for M
where
    M: Extensor<Slots = (H,), Coef: Real>,
    H: Kind,
    Sq<H, M::Coef>: SquareArr<M::Coef>,
{
    type Output = H::Mv<(M::Kind,), M::Coef>;

    fn pinv(self) -> Self::Output {
        pinv_of(&self, None)
    }

    fn pinv_with(self, rcond: M::Coef) -> Self::Output {
        pinv_of(&self, Some(rcond))
    }
}

/// The singular value decomposition of a map `K <- (H,)` of any shape, by one-sided Jacobi
/// (the factorization [`PseudoInverse`] uses). One singular value per input blade (`H::N` of
/// them, descending; a wide map has at least `H::N − K::N` zeros), with the coefficients' norms
/// as in `numpy.linalg.svd`.
///
/// ```
/// use gax::pga3d::{Line, Point, intrinsic};
/// // Points to the lines joining them to `q`: rank 3, and `q` spans the null space.
/// let q = Point::<(), f64>::xyz(0.0, 0.0, 1.0);
/// let through_q: intrinsic::Line<(Point,), f64> = q & Point::slot();
/// let svd = through_q.svd();
/// assert!(svd.values[3].abs() < 1e-12 && svd.values[2] > 1e-6);
/// let null = svd.inputs[3];
/// assert!(null.c.iter().zip(q.c).all(|(a, b)| (a.abs() - b.abs() / 2f64.sqrt()).abs() < 1e-12));
/// ```
pub trait SingularValues: Extensor<Coef: Real> {
    /// The input kind.
    type Input: Kind;
    /// The singular values, descending.
    fn svdvals(self) -> <Self::Input as Kind>::Arr<Self::Coef>;
    /// The singular value decomposition, one triple per input blade.
    fn svd(self) -> Svd<Self::Input, Self::Kind, Self::Coef>;
}

/// A singular value decomposition of a map `K <- (H,)` ([`SingularValues::svd`]), one triple per
/// input blade: `map.of(inputs[i]) = values[i] * outputs[i]`.
///
/// ```
/// use gax::ApproxEq;
/// use gax::pga3d::{Plane, Point};
/// // A map from points to planes, its rows the planes' coefficients.
/// let t = Plane::<(Point,), f64>::from_coeffs([
///     [2.0, 0.0, 1.0, 0.0],
///     [0.0, 1.0, 0.0, 3.0],
///     [1.0, 0.0, 2.0, 0.0],
///     [0.0, 0.5, 0.0, 1.0],
/// ]);
/// let svd = t.svd();
/// assert!(svd.values.windows(2).all(|w| w[0] >= w[1]));
/// for i in 0..4 {
///     assert!(t.of(svd.inputs[i]).approx_eq(&(svd.outputs[i] * svd.values[i]), 1e-12));
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Svd<H: Kind, K: Kind, T: Coef> {
    /// The singular values, descending.
    pub values: H::Arr<T>,
    /// The right singular vectors: unit values of the input kind, those of zero singular values
    /// spanning the null space.
    pub inputs: H::Arr<H::Mv<(), T>>,
    /// The left singular vectors: unit values of the output kind, zero where the singular value
    /// is.
    pub outputs: H::Arr<K::Mv<(), T>>,
}

impl<M, H> SingularValues for M
where
    M: Extensor<Slots = (H,), Coef: Real>,
    H: Kind,
    Sq<H, M::Coef>: SquareArr<M::Coef>,
{
    type Input = H;

    fn svdvals(self) -> H::Arr<M::Coef> {
        self.svd().values
    }

    fn svd(self) -> Svd<H, M::Kind, M::Coef> {
        svd::<M::Kind, H, M::Coef, Sq<H, M::Coef>>(self.coeffs())
    }
}

/// [`SingularValues::svd`] of the map `K <- (H,)` with coefficient rows `rows`, by one-sided
/// Jacobi on its columns, `V` kept in the square matrix type `V` (`H::N` rows).
fn svd<K: Kind, H: Kind, T: Real, V: SquareArr<T>>(rows: &K::Arr<H::Arr<T>>) -> Svd<H, K, T> {
    let rows = rows.as_ref();
    let cols: H::Arr<Col<K, (), T>> =
        H::arr_from_fn(|h| Col(K::arr_from_fn(|k| rows[k].as_ref()[h])));
    let (mut w, mut v): (H::Arr<Col<K, (), T>>, V) = linalg::orthogonalize(&cols, sweeps(H::N));
    let mut s = H::arr_from_fn(|i| w.as_ref()[i].dot(&w.as_ref()[i]).sqrt());
    // Descending, lane by lane: a bubble sort of selects (as `linalg::sort_pairs`), the values
    // with their right vectors (the rows of `V`) and their columns of `W`.
    let n = H::N;
    for i in 0..n {
        for j in 0..n - 1 - i {
            let (a, b) = (s.as_ref()[j], s.as_ref()[j + 1]);
            let swap = |x: &mut T, y: &mut T| {
                let (p, q) = (*x, *y);
                *x = T::select_lt(a, b, q, p);
                *y = T::select_lt(a, b, p, q);
            };
            let (lo, hi) = s.as_mut().split_at_mut(j + 1);
            swap(&mut lo[j], &mut hi[0]);
            for k in 0..n {
                let (mut p, mut q) = (v[j][k], v[j + 1][k]);
                swap(&mut p, &mut q);
                (v[j][k], v[j + 1][k]) = (p, q);
            }
            let (lo, hi) = w.as_mut().split_at_mut(j + 1);
            for (x, y) in lo[j].0.as_mut().iter_mut().zip(hi[0].0.as_mut()) {
                swap(x, y);
            }
        }
    }
    let right = H::arr_from_fn(|r| value_from::<H, T>(|h| v[r][h]));
    let left = H::arr_from_fn(|r| {
        let len = s.as_ref()[r];
        // A zero singular value has no left vector: zero (in any precision).
        let inv = T::select_lt(T::zero(), len, len.recip(), T::zero());
        value_from::<K, T>(|k| w.as_ref()[r].0.as_ref()[k] * inv)
    });
    Svd {
        values: s,
        inputs: right,
        outputs: left,
    }
}

/// Both slots of a two-slot extensor `M <- (A, B)` filled with maps at once: with
/// `p: A <- (X,)` and `q: B <- (Y,)`, the extensor `M <- (X, Y)` (numga's `form(p, q)`: a form
/// pulled back through two maps, as in a Riccati step's `value(dynamics, actuation)`).
///
/// ```
/// use gax::pga2d::{Line, Point, Scalar};
/// let cost: Scalar<(Point, Point), f64> = Point::slot() | Point::slot();
/// let a = Point::<(Line,), f64>::from_coeffs([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]);
/// let pulled: Scalar<(Line, Line), f64> = cost.of_both(a, a);
/// let l = Line::<(), f64>::new(0.5, 1.0, -1.0);
/// assert!((pulled.of(l).of(l).s() - cost.of(a.of(l)).of(a.of(l)).s()).abs() < 1e-12);
/// ```
pub trait OfBoth<P, Q>: Extensor {
    /// `M <- (X, Y)`.
    type Output: Extensor<Coef = Self::Coef>;
    /// Fill the first slot with `p` and the second with `q`.
    fn of_both(self, p: P, q: Q) -> Self::Output;
}

impl<M, A, B, P, Q, X, Y> OfBoth<P, Q> for M
where
    M: Extensor<Slots = (A, B)>,
    A: Kind,
    B: Kind,
    X: Kind,
    Y: Kind,
    P: Extensor<Kind = A, Slots = (X,), Coef = M::Coef>,
    Q: Extensor<Kind = B, Slots = (Y,), Coef = M::Coef>,
{
    type Output = <M::Kind as Kind>::Mv<(X, Y), M::Coef>;

    fn of_both(self, p: P, q: Q) -> Self::Output {
        let (m, pc, qc) = (
            self.coeffs().as_ref(),
            p.coeffs().as_ref(),
            q.coeffs().as_ref(),
        );
        // Σ_ab m[a][b] p[a][x] q[b][y], for every output coefficient and pair (x, y).
        let c = <M::Kind as Kind>::arr_from_fn(|k| {
            let rows = m[k].as_ref();
            X::arr_from_fn(|x| {
                Y::arr_from_fn(|y| {
                    rows.iter().zip(pc).fold(M::Coef::zero(), |sum, (row, pa)| {
                        let pa = pa.as_ref()[x];
                        row.as_ref()
                            .iter()
                            .zip(qc)
                            .fold(sum, |sum, (&mab, qb)| sum + mab * pa * qb.as_ref()[y])
                    })
                })
            })
        });
        <Self::Output as Extensor>::from_coeffs(c)
    }
}

/// A form (a scalar-valued map with two slots, `Scalar<(A, B)>`) as the map `A <- (B,)` with
/// the same coefficients, for the methods of maps: `svd`, `pinv`, `svdvals`, rank. Only for
/// output kinds of one coefficient.
pub trait FormAsMap: Extensor {
    /// The map.
    type Map: Extensor<Coef = Self::Coef>;
    /// The map with the form's coefficients.
    fn as_map(self) -> Self::Map;
}

impl<M, A, B> FormAsMap for M
where
    M: Extensor<Slots = (A, B)>,
    A: Kind,
    B: Kind,
{
    type Map = A::Mv<(B,), M::Coef>;

    fn as_map(self) -> Self::Map {
        const {
            assert!(
                <M::Kind as Kind>::N == 1,
                "as_map is for forms (scalar-valued)"
            );
        };
        <Self::Map as Extensor>::from_coeffs(self.coeffs().as_ref()[0])
    }
}

/// `P[h][k] = Σᵢ v[i][h] w_i[k] / σᵢ²`.
fn pinv_of<M, H>(m: &M, rcond: Option<M::Coef>) -> H::Mv<(M::Kind,), M::Coef>
where
    M: Extensor<Slots = (H,), Coef: Real>,
    H: Kind,
    Sq<H, M::Coef>: SquareArr<M::Coef>,
{
    M::Coef::vectorize(
        #[inline(always)]
        || {
            let cols = first_columns::<M::Kind, H, (), (H,), M::Coef>(m.coeffs());
            let (w, v, weights) = factor::<M::Kind, (), M::Coef, _, Sq<H, M::Coef>>(&cols, rcond);
            let cols = w.as_ref();
            let p = H::arr_from_fn(|h| {
                <M::Kind as Kind>::arr_from_fn(|k| {
                    let mut s = M::Coef::zero();
                    for (i, col) in cols.iter().enumerate() {
                        s = (v[i][h] * weights[i]).mul_add(col.0.as_ref()[k], s);
                    }
                    s
                })
            });
            <H::Mv<(M::Kind,), M::Coef> as Extensor>::from_coeffs(p)
        },
    )
}

/// Least squares: the `x` minimizing `‖self.of(x) − rhs‖` with the least norm (coefficient
/// norms, as in `numpy.linalg` and numga).
///
/// * For a map `K <- (H,)` of any shape, `rhs` is a `K` (or a smaller kind, embedded) with any
///   slots, which the solution keeps: `m.lstsq(m.of(y)) == y` for a map `y` of full rank too.
/// * For a map with more slots, `K <- (H, R…)`, `rhs` has exactly the remaining slots `R…`, and
///   `x` is the `H` with `self.of(x) ≈ rhs` as maps on `R…`: the least-squares version of a
///   pairing's `solve` (`m.at::<I>()` solves for another slot).
///
/// ```
/// use gax::pga3d::{Line, Plane, Point, Scalar};
/// use gax::ApproxEq;
/// // Planes meeting the floor `z = 0` in a given line: `x ^ floor ≈ l`, 6 equations for 4
/// // unknowns, with the floor itself in the kernel. The least-norm answer is the plane
/// // through `l` orthogonal to the floor.
/// let floor = Plane::<(), f64>::new(0.0, 0.0, 1.0, 0.0);
/// let meet: Line<(Plane,), f64> = Plane::slot() ^ floor;
/// let l = Plane::new(1.0, 0.0, 0.0, -2.0) ^ floor; // the line x = 2 on the floor
/// let x: Plane<(), f64> = meet.lstsq(l);
/// assert!((x ^ floor).approx_eq(&l, 1e-12));
/// assert!(x.approx_eq(&Plane::new(1.0, 0.0, 0.0, -2.0), 1e-12));
///
/// // Two slots: the plane `x` with `x & p == r(p)` for every point `p`.
/// let pairing: Scalar<(Plane, Point), f64> = Plane::slot() & Point::slot();
/// let target = Plane::new(0.0, 1.0, 0.0, 3.0);
/// let found: Plane<(), f64> = pairing.lstsq(target & Point::slot());
/// assert!(found.approx_eq(&target, 1e-12));
/// ```
pub trait LeastSquares<X>: Extensor<Coef: Real> {
    /// The solution: a value of the first slot's kind, with `rhs`'s slots for a one-slot map.
    type Solution: Extensor;
    /// With the default cutoff (see [`PseudoInverse::pinv`]).
    fn lstsq(self, rhs: X) -> Self::Solution;
    /// With the cutoff `rcond` relative to the largest singular value.
    fn lstsq_with(self, rhs: X, rcond: Self::Coef) -> Self::Solution;
}

/// The dispatch behind [`LeastSquares`] on the slot list `(H, R…)` of a map with output kind
/// `K`: one slot takes a right-hand side with any slots, more slots one with exactly `R…`.
pub trait LstsqSlots<K: Kind, T: Real, X>: Slots {
    /// See [`LeastSquares::Solution`].
    type Solution: Extensor;
    /// See [`LeastSquares::lstsq_with`]; `None` for the default cutoff.
    fn lstsq(m: &K::Arr<Self::Arr<T>>, rhs: &X, rcond: Option<T>) -> Self::Solution;
}

impl<M, X> LeastSquares<X> for M
where
    M: Extensor<Coef: Real>,
    M::Slots: LstsqSlots<M::Kind, M::Coef, X>,
{
    type Solution = <M::Slots as LstsqSlots<M::Kind, M::Coef, X>>::Solution;

    fn lstsq(self, rhs: X) -> Self::Solution {
        <M::Slots as LstsqSlots<M::Kind, M::Coef, X>>::lstsq(self.coeffs(), &rhs, None)
    }

    fn lstsq_with(self, rhs: X, rcond: M::Coef) -> Self::Solution {
        <M::Slots as LstsqSlots<M::Kind, M::Coef, X>>::lstsq(self.coeffs(), &rhs, Some(rcond))
    }
}

impl<K, H, T, X> LstsqSlots<K, T, X> for (H,)
where
    K: Kind,
    H: Kind,
    T: Real,
    X: Extensor<Coef = T>,
    X::Kind: SubKind<K>,
    Sq<H, T>: SquareArr<T>,
{
    type Solution = H::Mv<X::Slots, T>;

    fn lstsq(m: &K::Arr<<(H,) as Slots>::Arr<T>>, rhs: &X, rcond: Option<T>) -> Self::Solution {
        T::vectorize(
            #[inline(always)]
            || {
                let p: H::Mv<(K,), T> = pinv_of::<K::Mv<(H,), T>, H>(
                    &<K::Mv<(H,), T> as Extensor>::from_coeffs(*m),
                    rcond,
                );
                let b = crate::cast::cast::<X, K>(rhs);
                let (p, b) = (p.coeffs().as_ref(), b.coeffs().as_ref());
                let zero = <X::Slots as Slots>::from_flat(&mut |_| T::zero(), 0);
                // x = P b, each slot entry of `b` in turn.
                let x = H::arr_from_fn(|h| {
                    p[h].as_ref().iter().zip(b).fold(zero, |s, (&phk, bk)| {
                        <X::Slots as Slots>::zip(&s, bk, &mut |s, x| phk.mul_add(*x, *s))
                    })
                });
                <H::Mv<X::Slots, T> as Extensor>::from_coeffs(x)
            },
        )
    }
}

macro_rules! lstsq_slots {
    ($($R:ident),+) => {
        impl<K, H, $($R,)+ T, X> LstsqSlots<K, T, X> for (H, $($R,)+)
        where
            K: Kind,
            H: Kind,
            $($R: Kind,)+
            T: Real,
            X: Extensor<Coef = T, Slots = ($($R,)+)>,
            X::Kind: SubKind<K>,
            Sq<H, T>: SquareArr<T>,
        {
            type Solution = H::Mv<(), T>;

            fn lstsq(m: &K::Arr<<Self as Slots>::Arr<T>>, rhs: &X, rcond: Option<T>) -> Self::Solution {
                T::vectorize(
                    #[inline(always)]
                    || {
                        let cols = first_columns::<K, H, ($($R,)+), Self, T>(m);
                        let (w, v, weights) = factor::<K, ($($R,)+), T, _, Sq<H, T>>(&cols, rcond);
                        let b = crate::cast::cast::<X, K>(rhs);
                        let x = linalg::pinv_apply(&w, &v, &weights, &Col::<K, ($($R,)+), T>(*b.coeffs()));
                        <H::Mv<(), T> as Extensor>::from_coeffs(H::arr_from_fn(|h| x[h]))
                    },
                )
            }
        }
    };
}

lstsq_slots!(A1);
lstsq_slots!(A1, A2);
lstsq_slots!(A1, A2, A3);
lstsq_slots!(A1, A2, A3, A4);
lstsq_slots!(A1, A2, A3, A4, A5);
lstsq_slots!(A1, A2, A3, A4, A5, A6);
lstsq_slots!(A1, A2, A3, A4, A5, A6, A7);
lstsq_slots!(A1, A2, A3, A4, A5, A6, A7, A8);
lstsq_slots!(A1, A2, A3, A4, A5, A6, A7, A8, A9);
lstsq_slots!(A1, A2, A3, A4, A5, A6, A7, A8, A9, A10);
lstsq_slots!(A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11);

/// Values indexed by a pair of blades `(i, j)` of kinds `A` and `B`, kept nested
/// (`A::Arr<B::Arr<X>>`) and addressed by the flat index `i · B::N + j`: the columns and the
/// right singular vectors of a least-squares problem whose unknown has two slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairArr<A: Kind, B: Kind, X: crate::coef::Elem>(pub A::Arr<B::Arr<X>>);

impl<A: Kind, B: Kind, X: crate::coef::Elem> core::ops::Index<usize> for PairArr<A, B, X> {
    type Output = X;
    #[inline(always)]
    fn index(&self, f: usize) -> &X {
        &self.0.as_ref()[f / B::N].as_ref()[f % B::N]
    }
}

impl<A: Kind, B: Kind, X: crate::coef::Elem> core::ops::IndexMut<usize> for PairArr<A, B, X> {
    #[inline(always)]
    fn index_mut(&mut self, f: usize) -> &mut X {
        &mut self.0.as_mut()[f / B::N].as_mut()[f % B::N]
    }
}

impl<A: Kind, B: Kind, C: crate::coef::Elem> linalg::Columns<C> for PairArr<A, B, C> {
    #[inline(always)]
    fn col(&self, i: usize) -> &C {
        &self[i]
    }
    #[inline(always)]
    fn pair_mut(&mut self, p: usize, q: usize) -> (&mut C, &mut C) {
        let ((p1, p2), (q1, q2)) = ((p / B::N, p % B::N), (q / B::N, q % B::N));
        let outer = self.0.as_mut();
        if p1 == q1 {
            let (lo, hi) = outer[p1].as_mut().split_at_mut(q2);
            (&mut lo[p2], &mut hi[0])
        } else {
            let (lo, hi) = outer.split_at_mut(q1);
            (&mut lo[p1].as_mut()[p2], &mut hi[0].as_mut()[q2])
        }
    }
}

/// The `(A·B) × (A·B)` matrices of [`PairArr`]s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairSq<A: Kind, B: Kind, T: Real>(PairArr<A, B, PairArr<A, B, T>>);

impl<A: Kind, B: Kind, T: Real> core::ops::Index<usize> for PairSq<A, B, T> {
    type Output = PairArr<A, B, T>;
    #[inline(always)]
    fn index(&self, f: usize) -> &PairArr<A, B, T> {
        &self.0[f]
    }
}

impl<A: Kind, B: Kind, T: Real> core::ops::IndexMut<usize> for PairSq<A, B, T> {
    #[inline(always)]
    fn index_mut(&mut self, f: usize) -> &mut PairArr<A, B, T> {
        &mut self.0[f]
    }
}

impl<A: Kind, B: Kind, T: Real> SquareArr<T> for PairSq<A, B, T> {
    const N: usize = A::N * B::N;
    type Vector = PairArr<A, B, T>;
    #[inline(always)]
    fn zero() -> Self {
        let row = Self::zero_vector();
        PairSq(PairArr(A::arr_from_fn(|_| B::arr_from_fn(|_| row))))
    }
    #[inline(always)]
    fn zero_vector() -> PairArr<A, B, T> {
        PairArr(A::arr_from_fn(|_| B::arr_from_fn(|_| T::zero())))
    }
}

/// The dispatch behind [`LeastSquaresDyad`] on a slot list `(A, B, R…)`: the map's columns, one
/// per pair of blades of its first two slots, each a `K` over the remaining slots `R…`.
pub trait PairSlots<K: Kind, T: Real>: Slots {
    /// The first slot.
    type First: Kind;
    /// The second slot.
    type Second: Kind;
    /// The remaining slots.
    type Rest: Slots;
    /// The image of each pair of blades.
    #[allow(clippy::type_complexity)]
    fn columns(
        m: &K::Arr<Self::Arr<T>>,
    ) -> PairArr<Self::First, Self::Second, Col<K, Self::Rest, T>>;
}

macro_rules! pair_slots {
    ($($R:ident),*) => {
        impl<K: Kind, T: Real, A: Kind, B: Kind $(, $R: Kind)*> PairSlots<K, T> for (A, B, $($R,)*) {
            type First = A;
            type Second = B;
            type Rest = ($($R,)*);
            #[inline(always)]
            fn columns(m: &K::Arr<Self::Arr<T>>) -> PairArr<A, B, Col<K, ($($R,)*), T>> {
                let rows = m.as_ref();
                PairArr(A::arr_from_fn(|i| {
                    B::arr_from_fn(|j| {
                        Col(K::arr_from_fn(|k| {
                            let a = <Self as SplitFirst>::split(&rows[k]);
                            <(B, $($R,)*) as SplitFirst>::split(&a.as_ref()[i]).as_ref()[j]
                        }))
                    })
                }))
            }
        }
    };
}

pair_slots!();
pair_slots!(A1);
pair_slots!(A1, A2);
pair_slots!(A1, A2, A3);
pair_slots!(A1, A2, A3, A4);
pair_slots!(A1, A2, A3, A4, A5);
pair_slots!(A1, A2, A3, A4, A5, A6);
pair_slots!(A1, A2, A3, A4, A5, A6, A7);
pair_slots!(A1, A2, A3, A4, A5, A6, A7, A8);
pair_slots!(A1, A2, A3, A4, A5, A6, A7, A8, A9);
pair_slots!(A1, A2, A3, A4, A5, A6, A7, A8, A9, A10);

/// A map `K <- (A, B, R…)` with a two-slot value `x: A<(B,)>` bound into its first two slots:
/// `Σᵢⱼ xᵢⱼ self(aᵢ, bⱼ)`, a `K` over `R…` (numga's binding of a tensor to two slots at once).
pub trait OfDyad: Extensor<Coef: Real> {
    /// The two-slot value, `A<(B,)>`.
    type Dyad: Extensor;
    /// The result, `K` over `R…`.
    type Image: Extensor;
    /// `Σᵢⱼ xᵢⱼ self(aᵢ, bⱼ)`.
    fn of_dyad(self, x: Self::Dyad) -> Self::Image;
}

impl<M> OfDyad for M
where
    M: Extensor<Coef: Real>,
    M::Slots: PairSlots<M::Kind, M::Coef>,
{
    type Dyad = <<M::Slots as PairSlots<M::Kind, M::Coef>>::First as Kind>::Mv<
        (<M::Slots as PairSlots<M::Kind, M::Coef>>::Second,),
        M::Coef,
    >;
    type Image = <M::Kind as Kind>::Mv<<M::Slots as PairSlots<M::Kind, M::Coef>>::Rest, M::Coef>;

    fn of_dyad(self, x: Self::Dyad) -> Self::Image {
        of_dyad::<M::Kind, M::Slots, M::Coef>(self.coeffs(), &x)
    }
}

/// Least squares for an unknown in a map's first *two* slots, as numga's `lstsq` unbinding two
/// slots at once: for `self: K <- (A, B, R…)` and `rhs: K` over `R…`, the `x: A<(B,)>` of least
/// norm with `self.of_dyad(x) ≈ rhs` ([`OfDyad`]). The columns stay nested (no flat array of
/// `A::N · B::N` is needed), and the factorization is [`PseudoInverse::pinv`]'s one-sided
/// Jacobi.
///
/// ```
/// use gax::pga3d::{Line, Point, intrinsic};
/// use gax::ApproxEq;
/// // The dyad `x` on (Point, Point) of least norm whose joins sum to a given line: an
/// // antisymmetric one (a symmetric part joins to zero).
/// let (p, q) = (Point::<(), f64>::xyz(1.0, 0.0, 0.0), Point::xyz(0.0, 2.0, 1.0));
/// let join: intrinsic::Line<(Point, Point), f64> = Point::slot() & Point::slot();
/// let x: Point<(Point,), f64> = join.lstsq_dyad(p & q);
/// assert!(join.of_dyad(x).approx_eq(&(p & q), 1e-12));
/// for i in 0..4 {
///     for j in 0..4 {
///         assert!((x.c[i][j] + x.c[j][i]).abs() < 1e-12);
///     }
/// }
/// ```
pub trait LeastSquaresDyad<X>: OfDyad {
    /// With the default cutoff (see [`PseudoInverse::pinv`]).
    fn lstsq_dyad(self, rhs: X) -> Self::Dyad;
    /// With the cutoff `rcond` relative to the largest singular value.
    fn lstsq_dyad_with(self, rhs: X, rcond: Self::Coef) -> Self::Dyad;
}

impl<M, X> LeastSquaresDyad<X> for M
where
    M: Extensor<Coef: Real>,
    M::Slots: PairSlots<M::Kind, M::Coef>,
    X: Extensor<Coef = M::Coef, Slots = <M::Slots as PairSlots<M::Kind, M::Coef>>::Rest>,
    X::Kind: SubKind<M::Kind>,
{
    fn lstsq_dyad(self, rhs: X) -> Self::Dyad {
        lstsq_dyad::<M::Kind, M::Slots, M::Coef, X>(self.coeffs(), &rhs, None)
    }

    fn lstsq_dyad_with(self, rhs: X, rcond: M::Coef) -> Self::Dyad {
        lstsq_dyad::<M::Kind, M::Slots, M::Coef, X>(self.coeffs(), &rhs, Some(rcond))
    }
}

#[inline]
fn lstsq_dyad<K, S, T, X>(
    m: &K::Arr<S::Arr<T>>,
    rhs: &X,
    rcond: Option<T>,
) -> <S::First as Kind>::Mv<(S::Second,), T>
where
    K: Kind,
    T: Real,
    S: PairSlots<K, T>,
    X: Extensor<Coef = T, Slots = S::Rest>,
    X::Kind: SubKind<K>,
{
    T::vectorize(
        #[inline(always)]
        || {
            let cols = S::columns(m);
            let (w, v, weights) =
                factor::<K, S::Rest, T, _, PairSq<S::First, S::Second, T>>(&cols, rcond);
            let b = crate::cast::cast::<X, K>(rhs);
            let x = linalg::pinv_apply(&w, &v, &weights, &Col::<K, S::Rest, T>(*b.coeffs()));
            <<S::First as Kind>::Mv<(S::Second,), T> as Extensor>::from_coeffs(x.0)
        },
    )
}

#[inline]
fn of_dyad<K, S, T>(
    m: &K::Arr<S::Arr<T>>,
    x: &<S::First as Kind>::Mv<(S::Second,), T>,
) -> K::Mv<S::Rest, T>
where
    K: Kind,
    T: Real,
    S: PairSlots<K, T>,
{
    let cols = S::columns(m);
    let xs = x.coeffs().as_ref();
    let mut acc = K::arr_from_fn(|_| <S::Rest as Slots>::from_flat(&mut |_| T::zero(), 0));
    for (i, xi) in xs.iter().enumerate() {
        for j in 0..<S::Second as Kind>::N {
            let w = <(S::Second,) as Slots>::get_flat(xi, j);
            let c = &cols.0.as_ref()[i].as_ref()[j].0;
            acc = K::arr_zip(&acc, c, |a, b| {
                <S::Rest as Slots>::zip(a, b, &mut |p, q| q.mul_add(w, *p))
            });
        }
    }
    <K::Mv<S::Rest, T> as Extensor>::from_coeffs(acc)
}
