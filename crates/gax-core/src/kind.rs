//! Kinds (typed subspaces) and the [`Extensor`] trait shared by all generated types.

use crate::coef::{Coef, Elem};
use crate::slots::{Slots, fold_all, fold_all_pairs};
use core::fmt::Debug;

/// The identity map on a kind, for generic code (ADR-052): `<K as Slot>::slot()` is a `K` with one
/// open `K` slot, both of `K`'s orientation. Concrete code writes `Line::slot()` or
/// `intrinsic::Line::slot()`, inherent constructors of each orientation.
pub trait Slot: Sized {
    /// The identity map's type.
    type Map;
    /// The identity map.
    fn slot() -> Self::Map;
}

/// A typed subspace of an algebra, such as `Point` or `Motor`: an ordered list of oriented
/// basis blades.
///
/// A kind is written as its multivector type with default parameters, so `Point` is both
/// the type of a point value and the marker for an open point slot in `Line<(Point,)>`.
///
/// ```
/// use gax::pga3d::Point;
/// use gax::Kind;
/// assert_eq!(<Point as Kind>::N, 4);
/// assert_eq!(<Point as Kind>::BLADES, &["e032", "e013", "e021", "e123"]);
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a kind",
    label = "not a kind",
    note = "slot lists name kinds by their bare name, or `intrinsic::Point` and `extrinsic::Point` for an orientation: write `Point<(Point,), f32>`, not `Point<(Point<(), f32>,), f32>`"
)]
pub trait Kind: Copy + Debug + PartialEq + 'static {
    /// Number of coefficients.
    const N: usize;
    /// Name of the kind.
    const NAME: &'static str;
    /// `module_path!()` of the module that defines the kind.
    const MODULE: &'static str;
    /// Blade names in layout order, e.g. `["e032", "e013", "e021", "e123"]`.
    const BLADES: &'static [&'static str];
    /// Coefficient array of this kind: `[X; N]`.
    type Arr<X: Elem>: Elem + AsRef<[X]> + AsMut<[X]>;
    /// The multivector type of this kind with slots `S` and coefficients `T`.
    type Mv<S: Slots, T: Coef>: Extensor<Kind = Self, Slots = S, Coef = T>;
    /// The scalar kind of the same algebra.
    type Scalar: Kind;
    /// The orientation of the kind's values (ADR-051): [`Extrinsic`](crate::Extrinsic) or
    /// [`Intrinsic`](crate::Intrinsic).
    type Orientation: crate::orientation::Orientation;
    /// Whether the kind's default orientation, the one its constructors make and its bare name
    /// means (`Point` for `Point<(), f32, Intrinsic>`), is intrinsic.
    const DEFAULT_INTRINSIC: bool;

    /// Whether [`recorded_of`](Self::recorded_of) has kernels: true for the kinds of an
    /// algebra generated under the statement `adjoint kernels;` (ADR-070, an experiment).
    #[doc(hidden)]
    const APPLIES_AS_CALLS: bool = false;
    /// A map `Self <- (H,)`, as its rows `m` (one per coefficient of `Self`), applied to the
    /// value `x` of the slot's kind, as one recorded call of a generated kernel
    /// ([`Coef::recorded_call`]); `None` where the kind has no kernel for a slot of `H`'s
    /// size, and the caller computes it.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    fn recorded_of<H: Kind, T: Coef>(
        _m: &Self::Arr<H::Arr<T>>,
        _x: &H::Arr<T>,
    ) -> Option<Self::Arr<T>> {
        None
    }

    /// Build an array from its index.
    fn arr_from_fn<X: Elem>(f: impl FnMut(usize) -> X) -> Self::Arr<X>;
    /// Elementwise map.
    fn arr_map<X: Elem, Y: Elem>(a: &Self::Arr<X>, f: impl FnMut(&X) -> Y) -> Self::Arr<Y>;
    /// Elementwise combination.
    fn arr_zip<X: Elem, Y: Elem, Z: Elem>(
        a: &Self::Arr<X>,
        b: &Self::Arr<Y>,
        f: impl FnMut(&X, &Y) -> Z,
    ) -> Self::Arr<Z>;
}

/// A kind whose coefficient array `Arr<X>` is exactly `[X; Self::N]`: every kind the generator
/// emits. Fields over a fixed number of sites ([`Sites`](crate::sites::Sites)) view `N` such
/// arrays side by side as one flat slice, which this layout makes sound.
///
/// # Safety
/// `Arr<X>` must have the layout of `[X; Self::N]` for every `X`.
pub unsafe trait FlatKind: Kind {}

/// The coefficient storage of a multivector type: one slot array per output coefficient.
pub type Coeffs<M> = <<M as Extensor>::Kind as Kind>::Arr<
    <<M as Extensor>::Slots as Slots>::Arr<<M as Extensor>::Coef>,
>;

/// A multivector, map or form of some kind: the common interface of all generated types.
///
/// ```
/// use gax::pga3d::{Line, Point, intrinsic};
/// use gax::Extensor;
/// let m: intrinsic::Line<(Point,), f64> = Point::xyz(0.0, 0.0, 0.0) & Point::slot();
/// // Output first: one array over the slot per output coefficient.
/// let c: &[[f64; 4]; 6] = m.coeffs();
/// assert_eq!(intrinsic::Line::<(Point,), f64>::from_coeffs(*c), m);
/// ```
pub trait Extensor: Copy + Debug + PartialEq + 'static {
    /// The output kind.
    type Kind: Kind;
    /// The open slots.
    type Slots: Slots;
    /// The coefficient type.
    type Coef: Coef;

    /// Construct from output-first coefficients.
    fn from_coeffs(c: Coeffs<Self>) -> Self;
    /// The output-first coefficients.
    fn coeffs(&self) -> &Coeffs<Self>;

    /// Whether every coefficient is finite (no infinity, no NaN): a value that did not blow
    /// up. A coefficient `x` is finite exactly when `x - x` is zero, for plain floats, SIMD lanes
    /// (every lane) and dual numbers alike.
    ///
    /// ```
    /// use gax::Extensor;
    /// use gax::pga3d::Point;
    /// assert!(Point::<(), f64>::xyz(1.0, 2.0, 3.0).is_finite());
    /// assert!(!Point::<(), f64>::new(0.0, f64::NAN, 0.0, 1.0).is_finite());
    /// ```
    fn is_finite(&self) -> bool
    where
        Self::Coef: crate::coef::Real,
    {
        use crate::coef::Real;
        let one = <Self::Coef as crate::coef::Coef>::one();
        fold_all::<Self::Slots, _, _>(self.coeffs().as_ref(), true, |finite, x| {
            #[allow(clippy::eq_op)] // `x - x` is zero exactly when `x` is finite
            let zero_if_finite = x - x;
            finite && Self::Coef::all_lt(zero_if_finite.abs(), one)
        })
    }

    /// Every coefficient mapped by `f`, kind and slots kept: a value or map of `f64` as
    /// `Complex<f64>`, as `Dual<f64, N>` (to differentiate through it), or as `f32`.
    ///
    /// ```
    /// use gax::{Complex, Extensor};
    /// use gax::pga3d::Point;
    /// let p = Point::<(), f64>::xyz(1.0, 2.0, 3.0);
    /// let z: Point<(), Complex<f64>> = p.map_coefs(Complex::real);
    /// assert_eq!(z.c[0], Complex::real(1.0));
    /// ```
    #[inline]
    fn map_coefs<U: Coef>(&self, mut f: impl FnMut(Self::Coef) -> U) -> Retype<Self, Self::Slots, U>
    where
        Self: Sized,
    {
        let c = <Self::Kind as Kind>::arr_map(self.coeffs(), |col| {
            <Self::Slots as Slots>::map(col, &mut |x| f(*x))
        });
        <Retype<Self, Self::Slots, U> as Extensor>::from_coeffs(c)
    }
}

/// Same kind, other slots and coefficients.
pub type Retype<M, S, T> = <<M as Extensor>::Kind as Kind>::Mv<S, T>;

/// `if a < b { x } else { y }`, coefficient by coefficient, for values and maps alike. It is
/// data flow, not a branch (`Real::select_lt` on every coefficient), so it vectorizes on SIMD
/// lanes and traces.
///
/// ```
/// use gax::pga3d::Point;
/// let (near, far) = (Point::<(), f64>::xyz(1.0, 0.0, 0.0), Point::xyz(9.0, 0.0, 0.0));
/// assert_eq!(gax::select_lt(0.2, 0.5, near, far), near);
/// assert_eq!(gax::select_lt(0.7, 0.5, near, far), far);
/// ```
#[inline]
pub fn select_lt<M: Extensor>(a: M::Coef, b: M::Coef, x: M, y: M) -> M
where
    M::Coef: crate::coef::Real,
{
    M::from_coeffs(<M::Kind as Kind>::arr_zip(
        x.coeffs(),
        y.coeffs(),
        |cx, cy| {
            <M::Slots as Slots>::zip(cx, cy, &mut |p, q| {
                <M::Coef as crate::coef::Real>::select_lt(a, b, *p, *q)
            })
        },
    ))
}

/// Approximate equality of values, maps and forms: every coefficient within `tol` of the
/// other's, relative to the larger of 1 and the largest coefficient of the two (so it is an
/// absolute tolerance near zero and a relative one for large values). [`abs_diff_eq`] is
/// absolute at every size, for a tolerance in the units of the coefficients (a distance in
/// pixels, a field strength).
///
/// ```
/// use gax::ApproxEq;
/// use gax::pga3d::{Motor, Point};
/// let m = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), std::f64::consts::FRAC_PI_2);
/// assert!((m >> Point::xyz(1.0, 0.0, 0.0)).approx_eq(&Point::xyz(0.0, 1.0, 0.0), 1e-12));
/// // A NaN coefficient is never close, nor an infinite one.
/// assert!(!Point::<(), f64>::xyz(f64::NAN, 0.0, 0.0).approx_eq(&Point::xyz(0.0, 0.0, 0.0), 1.0));
/// assert!(!Point::<(), f64>::xyz(f64::INFINITY, 0.0, 0.0).approx_eq(&Point::xyz(0.0, 0.0, 0.0), 1.0));
/// // Far from the origin the relative test scales up, the absolute one does not.
/// let (p, q) = (Point::<(), f64>::xyz(1000.0, 0.0, 0.0), Point::xyz(1000.5, 0.0, 0.0));
/// assert!(p.approx_eq(&q, 1e-3) && !p.abs_diff_eq(&q, 1e-3));
/// ```
///
/// A plain number (`f32`, `f64`) compares the same way, as a value of one coefficient: a
/// volume, a norm, an angle.
///
/// ```
/// use gax::ApproxEq;
/// assert!(0.1f64.approx_eq(&(0.3 - 0.2), 1e-15));
/// // Relative for a large number, absolute below 1.
/// assert!(1e9f64.approx_eq(&(1e9 + 1.0), 1e-8) && !1e-9f64.approx_eq(&2e-9, 1e-12));
/// assert_eq!(3.0f64.max_abs_diff(&1.0), 2.0);
/// assert!(f64::NAN.max_abs_diff(&0.0).is_nan() && !f64::NAN.approx_eq(&f64::NAN, 1.0));
/// ```
///
/// So does a complex number, by the modulus of the difference, and with it every value, map
/// and form over [`Complex`](crate::Complex) coefficients:
///
/// ```
/// use gax::pga3d::Point;
/// use gax::{ApproxEq, Complex};
/// let (z, w) = (Complex::new(3.0f64, 4.0), Complex::new(3.0, 4.5));
/// assert_eq!(z.max_abs_diff(&w), 0.5);
/// assert!(z.approx_eq(&w, 0.1) && !z.approx_eq(&w, 0.05)); // relative to |w| ≈ 5.4
/// let p = Point::<(), f64>::xyz(1.0, 2.0, 3.0).map_coefs(Complex::real);
/// let q = Point::<(), f64>::xyz(1.0, 2.0, 3.0).map_coefs(|x| Complex::new(x, 1e-13));
/// assert!(p.approx_eq(&q, 1e-12) && !p.approx_eq(&q, 1e-14));
/// assert!(Complex::new(f64::NAN, 0.0).max_abs_diff(&z).is_nan());
/// ```
///
/// [`abs_diff_eq`]: ApproxEq::abs_diff_eq
pub trait ApproxEq {
    /// Whether every coefficient is within `tol` (relative to the magnitude, see above).
    fn approx_eq(&self, other: &Self, tol: f64) -> bool;
    /// The largest difference of two coefficients (absolute); NaN if any difference is NaN.
    fn max_abs_diff(&self, other: &Self) -> f64;
    /// Whether every coefficient is within `tol` of the other's, absolutely:
    /// [`max_abs_diff`](Self::max_abs_diff) at most `tol` (never for a NaN).
    #[inline]
    fn abs_diff_eq(&self, other: &Self, tol: f64) -> bool {
        self.max_abs_diff(other) <= tol
    }
}

impl<M: Extensor> ApproxEq for M
where
    M::Coef: ApproxEq,
{
    fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        // A coefficient's size is its distance from zero, as its own `ApproxEq` measures it.
        let zero = M::Coef::zero();
        let largest = |m: f64, x: M::Coef| m.max(x.max_abs_diff(&zero));
        let scale = fold_all::<M::Slots, _, _>(self.coeffs().as_ref(), 1.0, largest);
        let scale = fold_all::<M::Slots, _, _>(other.coeffs().as_ref(), scale, largest);
        within(self.max_abs_diff(other), tol, scale)
    }

    fn max_abs_diff(&self, other: &Self) -> f64 {
        let (a, b) = (self.coeffs().as_ref(), other.coeffs().as_ref());
        // NaN propagates (`f64::max` would drop it), so a NaN coefficient is never close.
        fold_all_pairs::<M::Slots, _, _>(a, b, 0.0, |m, x, y| {
            let d = x.max_abs_diff(&y);
            if d.is_nan() || d > m { d } else { m }
        })
    }
}

/// `difference <= tol * scale`, and never for a difference that is not finite: against an
/// infinite coefficient the scale is infinite too, and `∞ <= tol * ∞` holds.
#[inline]
fn within(difference: f64, tol: f64, scale: f64) -> bool {
    difference <= tol * scale && difference < f64::INFINITY
}

/// A plain number compares as a value of one coefficient.
macro_rules! approx_eq_for_number {
    ($($t:ty),*) => {$(
        impl ApproxEq for $t {
            #[inline]
            fn approx_eq(&self, other: &Self, tol: f64) -> bool {
                let (a, b) = (f64::from(*self), f64::from(*other));
                // A NaN is dropped from the scale and kept in the difference: never close.
                within((a - b).abs(), tol, a.abs().max(b.abs()).max(1.0))
            }

            #[inline]
            fn max_abs_diff(&self, other: &Self) -> f64 {
                (f64::from(*self) - f64::from(*other)).abs()
            }
        }
    )*};
}
approx_eq_for_number!(f32, f64);

/// A complex number compares by the modulus of the difference, relative to the larger of 1 and
/// the two moduli.
impl<T: crate::coef::Real + Into<f64>> ApproxEq for crate::complex::Complex<T> {
    #[inline]
    fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        let (a, b): (f64, f64) = (self.abs().into(), other.abs().into());
        within(self.max_abs_diff(other), tol, a.max(b).max(1.0))
    }

    #[inline]
    fn max_abs_diff(&self, other: &Self) -> f64 {
        let d = *self - *other;
        let (re, im): (f64, f64) = (d.re.into(), d.im.into());
        // `Complex::abs` takes the larger part first, which drops a NaN part: keep it.
        if re.is_nan() || im.is_nan() {
            f64::NAN
        } else {
            d.abs().into()
        }
    }
}

/// The zero value, map or form of `M`'s type.
#[inline(always)]
pub fn zero<M: Extensor>() -> M {
    M::from_coeffs(<M::Kind as Kind>::arr_from_fn(|_| {
        <M::Slots as Slots>::from_flat(&mut |_| M::Coef::zero(), 0)
    }))
}

/// `m` with every coefficient multiplied by `c`.
#[inline]
pub(crate) fn scale<M: Extensor>(m: M, c: M::Coef) -> M {
    M::from_coeffs(<M::Kind as Kind>::arr_map(m.coeffs(), |col| {
        <M::Slots as Slots>::map(col, &mut |x| *x * c)
    }))
}
