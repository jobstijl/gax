//! Coefficient traits.
//!
//! Every multivector, map and form is generic over its coefficient type. [`Coef`] is the
//! ring the generated products need; [`Real`] adds what norms, inverses, solvers and
//! exponentials need. `f32` and `f64` implement both; SIMD lane types (feature `wide`) and
//! the symbolic type used by build-time tracing implement them too.

use core::fmt::Debug;
use core::ops::{Add, Div, Mul, Neg, Sub};

/// Marker bound for everything stored in coefficient arrays.
pub trait Elem: Copy + Debug + PartialEq + 'static {}
impl<X: Copy + Debug + PartialEq + 'static> Elem for X {}

/// A generated kernel as a function of coefficient arrays, with its adjoint: what the tape
/// records of a call under the statement `adjoint kernels;` (ADR-070, an experiment).
#[doc(hidden)]
pub trait AdjointKernel<const I: usize, const O: usize> {
    /// The kernel: `O` outputs of `I` inputs.
    fn forward<T: Coef>(x: &[T; I]) -> [T; O];
    /// `Σ w[o] ∂forward(x)[o]/∂x[i]` for every input `i`: the seeds `w` on the outputs pulled
    /// back to the inputs.
    fn adjoint<T: Coef>(x: &[T; I], w: &[T; O]) -> [T; I];
}

/// What a [`Rule`] keeps of a call for its pullback, as a tape stores it: plain numbers and
/// integers.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Kept<'a, V> {
    /// The numbers: of a block, the values given to [`Coef::keep`]; of a call, those given to
    /// [`Coef::recorded_rule`] and then the values of its outputs.
    pub values: &'a [V],
    /// The integers given with them.
    pub integers: &'a [u32],
}

impl<V> Kept<'_, V> {
    /// Nothing kept: what a call without a shared block is pulled back with.
    pub const EMPTY: Self = Kept {
        values: &[],
        integers: &[],
    };
}

/// A block kept on a tape by [`Coef::keep`] and shared by the calls that name it: a
/// factorization, shared by its solves. It belongs to the tape call that recorded it.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shared {
    /// The block's number among the tape's.
    pub block: u32,
    /// The tape call it belongs to.
    pub generation: u32,
}

/// A function with a pullback of its own: what the tape calls when its sweep back reaches a
/// call recorded by [`Coef::recorded_rule`] (a solver's implicit rule, ADR-079).
#[doc(hidden)]
pub trait Rule {
    /// The adjoints `w` of the call's outputs, pulled back to its inputs: written into `back`,
    /// which is zero and has a place for each of the call's own inputs and then one for each
    /// input of the block it shares, in the order they were given. `own` and `shared` are what
    /// the call and the block kept. Only the ring's operations: what a pullback divides by, the
    /// rule keeps as a reciprocal.
    fn pull<V: Coef>(shared: Kept<'_, V>, own: Kept<'_, V>, w: &[V], back: &mut [V]);
}

/// A coefficient ring: what the exact operation tables need.
///
/// Implementations must behave like real numbers under `+`, `-`, `*`: the generated code
/// relies on commutativity and associativity only up to floating-point rounding.
pub trait Coef:
    Elem + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    /// What a multiplication of this type costs, in additions of it, roughly: 1 for `f32`,
    /// `f64` and their SIMD lanes, more for a type whose product is several products of its
    /// parts (`Dual`, `Complex`) or exact arithmetic (`Fp`). A generated product that has a
    /// scheme of fewer multiplications (the statement `schemes;` of `algebra!`, an
    /// experiment: docs/design.md, ADR-065) takes it for the types whose cost is 3 or more:
    /// `Complex<f64>`, `Fp` and jets of jets, not `Dual<f64, N>`, as timed.
    /// The scheme pays for each multiplication with sums, so leave this at 1 for a type whose
    /// sums are not cheap or make its values larger (the tracer's symbolic coefficients).
    const MUL_COST: u32 = 1;
    /// Whether a kernel generated under the statement `adjoint kernels;` of `algebra!` (an
    /// experiment: docs/design.md, ADR-070) hands a call on this type to
    /// [`recorded_call`](Self::recorded_call) as a whole: true for `tape::Var` alone.
    #[doc(hidden)]
    const RECORDS_CALLS: bool = false;
    /// The kernel `K` on its inputs `x`. A type that records calls (`tape::Var`) runs it on
    /// its plain values and remembers the call as one entry, with `K`'s adjoint to pull back
    /// through.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    fn recorded_call<K: AdjointKernel<I, O>, const I: usize, const O: usize>(
        x: &[Self; I],
    ) -> [Self; O] {
        K::forward(x)
    }
    /// Whether a direct solve on this type may be recorded as one call with its implicit rule
    /// (docs/design.md, ADR-079): true for `tape::Var` alone. The solvers ask it in an
    /// `if const`, so for every other type their code is what it is without the rule.
    #[doc(hidden)]
    const RECORDS_RULES: bool = false;
    /// Whether the rules are on now (`tape::set_rules`; they are unless a check or a timing
    /// turned them off to record a solve operation by operation).
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    fn rules() -> bool {
        false
    }
    /// The same number without its history: for `tape::Var`, the constant of its value.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    fn unrecorded(self) -> Self {
        self
    }
    /// Keep a block for the pullbacks of the calls that will share it: `inputs` it was computed
    /// from, and the `values` (taken without their history) and `integers` the pullbacks need.
    /// `None` where nothing records (no tape call in progress, or a full tape).
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    fn keep(
        _inputs: impl Iterator<Item = Self>,
        _values: impl Iterator<Item = Self>,
        _integers: impl Iterator<Item = u32>,
    ) -> Option<Shared> {
        None
    }
    /// Record `outputs`, computed by the caller on numbers without history, as one call of the
    /// rule `R`: a function of `inputs` and of the inputs of the block `shared`, with `values`
    /// and `integers` kept for its pullback (and, after `values`, the outputs' values). The
    /// outputs are replaced by the recorded ones.
    #[doc(hidden)]
    #[inline(always)]
    fn recorded_rule<R: Rule>(
        _shared: Option<Shared>,
        _inputs: impl Iterator<Item = Self>,
        _values: impl Iterator<Item = Self>,
        _integers: impl Iterator<Item = u32>,
        _outputs: &mut [Self],
    ) {
    }
    /// The additive identity.
    fn zero() -> Self;
    /// The multiplicative identity.
    fn one() -> Self;
    /// Convert a small exact integer from an operation table.
    fn from_i64(i: i64) -> Self;
    /// Convert a constant.
    fn from_f64(f: f64) -> Self;
    /// Check that the parts of `u ~u − 1` of a `Unit` versor are zero within `√ε` (the
    /// `check-units` feature calls this whenever a certified kernel consumes a `Unit`). Does
    /// nothing by default; `f32` and `f64` panic when a part is too large.
    #[inline(always)]
    fn check_unit(_deviations: &[Self]) {}
    /// Called by [`Unit::renormalize_fast`](crate::Unit::renormalize_fast). Does nothing for
    /// numbers; the tracer's symbolic coefficients record it, because a traced kernel assumes
    /// its `Unit` arguments are exactly unit, so a renormalization inside it simplifies to
    /// nothing, and the tracer warns.
    #[inline(always)]
    fn note_renormalize() {}
    /// The rational constant `num / den`. Generated code writes non-integer constants this way,
    /// so that exact coefficient types (the symbolic `Sym`) get them exactly; for floating
    /// point it is `from_f64(num / den)`, folded at compile time.
    #[inline(always)]
    fn from_ratio(num: i64, den: i64) -> Self {
        Self::from_f64(num as f64 / den as f64)
    }
    /// `self * a + b`. Fused (one rounding) where the target has a fused multiply-add, which
    /// generated kernels use for every product that feeds a single sum.
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    /// Run `f` where operations on this type compile to its SIMD instructions: for the lanes
    /// of a detected level (`gax::batch`), inside a function compiled for that level; for
    /// every other type, just `f()`. Large generic functions wrap their bodies in it, so that
    /// they stay vectorized when the compiler does not inline them into a batch kernel.
    #[inline(always)]
    fn vectorize<R>(f: impl FnOnce() -> R) -> R {
        f()
    }
}

/// A coefficient type whose zero and one are constants: `f32`, `f64` and the SIMD lanes of
/// `wide`. Named values of the standard algebras are associated consts for these types
/// (`Point::ORIGIN`, `Plane::INFINITY`), beside the functions (`Point::origin()`) that every
/// coefficient type has: the tracer's symbolic coefficients and the jets build their zero at
/// run time, so a function generic over [`Real`] cannot be `const`.
///
/// ```
/// use gax::pga3d::Point;
/// const EYE: Point<(), f32> = Point::ORIGIN;
/// assert_eq!(EYE, Point::origin());
/// ```
pub trait ConstCoef: Coef {
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
}

impl ConstCoef for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
}

impl ConstCoef for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
}

/// A real field with the elementary functions used by norms, inverses, solvers and exp/log.
///
/// For SIMD lane types every function acts lane-wise, and [`Real::select_lt`] replaces
/// branches, so the solvers built on this trait run unchanged across a batch.
///
/// Code written over `T: Real` runs on scalars, on SIMD lanes (feature `wide`) and, at build
/// time, on symbolic coefficients (`gax::trace`):
///
/// ```
/// use gax::pga3d::Point;
/// use gax::Real;
/// fn midpoint<T: Real>(a: Point<(), T>, b: Point<(), T>) -> Point<(), T> {
///     (a + b).gp(T::from_f64(0.5))
/// }
/// assert_eq!(midpoint(Point::xyz(0.0f32, 0.0, 0.0), Point::xyz(2.0, 0.0, 0.0)).to_euclidean(), [1.0, 0.0, 0.0]);
/// ```
pub trait Real: Coef + Div<Output = Self> {
    /// Whether this is a single number (`f32`, `f64`) rather than a batch of lanes. Solvers
    /// branch on scalars where lane types must select.
    const SCALAR: bool = false;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Reciprocal `1 / self`.
    fn recip(self) -> Self {
        Self::one() / self
    }
    /// Absolute value.
    fn abs(self) -> Self;
    /// Sine.
    fn sin(self) -> Self;
    /// Cosine.
    fn cos(self) -> Self;
    /// Sine and cosine together.
    fn sin_cos(self) -> (Self, Self) {
        (self.sin(), self.cos())
    }
    /// Hyperbolic sine.
    fn sinh(self) -> Self;
    /// Hyperbolic cosine.
    fn cosh(self) -> Self;
    /// Four-quadrant arctangent of `self / x`.
    fn atan2(self, x: Self) -> Self;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// `e^x`. The default builds it from the hyperbolic functions without cancellation:
    /// `sinh x + cosh x` for `x ≥ 0` (overflowing to infinity), its reciprocal at `-x` below
    /// (underflowing to zero), so it is correct wherever those are.
    fn exp(self) -> Self {
        let neg = -self;
        let up = self.sinh() + self.cosh();
        let down = (neg.sinh() + neg.cosh()).recip();
        Self::select_lt(self, Self::zero(), down, up)
    }
    /// Lane-wise `if a < b { x } else { y }`.
    fn select_lt(a: Self, b: Self, x: Self, y: Self) -> Self;
    /// Whether `a < b` holds in every lane (for a scalar, whether `a < b`). Iterative solvers
    /// use it to stop once every lane has converged; it is the only branch they take.
    fn all_lt(a: Self, b: Self) -> bool;
    /// Lane-wise maximum.
    fn max(self, o: Self) -> Self {
        Self::select_lt(self, o, o, self)
    }
    /// Lane-wise minimum.
    fn min(self, o: Self) -> Self {
        Self::select_lt(self, o, self, o)
    }
    /// Machine epsilon of the lane type.
    fn epsilon() -> Self;
}

macro_rules! float_impl {
    ($t:ident) => {
        impl Coef for $t {
            #[inline(always)]
            fn zero() -> Self {
                0.0
            }
            #[inline(always)]
            fn one() -> Self {
                1.0
            }
            #[inline(always)]
            fn from_i64(i: i64) -> Self {
                i as $t
            }
            #[inline(always)]
            fn from_f64(f: f64) -> Self {
                f as $t
            }
            fn check_unit(deviations: &[Self]) {
                let tol = libm_shim::$t::sqrt(<$t>::EPSILON);
                for (i, d) in deviations.iter().enumerate() {
                    assert!(
                        libm_shim::$t::abs(*d) <= tol,
                        "check-units: a Unit versor is not unit (part {i} of u ~u - 1 is {d}, tolerance {tol}); renormalize it (Unit::renormalize_fast or normalized)"
                    );
                }
            }
            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                // Only with hardware FMA: the software fallback is much slower than `*` and `+`.
                // With `deterministic`, never fused: results must not depend on the target.
                #[cfg(all(target_feature = "fma", feature = "std", not(feature = "deterministic")))]
                {
                    extern crate std;
                    <$t>::mul_add(self, a, b)
                }
                #[cfg(not(all(target_feature = "fma", feature = "std", not(feature = "deterministic"))))]
                {
                    self * a + b
                }
            }
        }
        impl Real for $t {
            const SCALAR: bool = true;
            #[inline(always)]
            fn sqrt(self) -> Self {
                libm_shim::$t::sqrt(self)
            }
            #[inline(always)]
            fn abs(self) -> Self {
                libm_shim::$t::abs(self)
            }
            #[inline(always)]
            fn sin(self) -> Self {
                elementary::$t::sin(self)
            }
            #[inline(always)]
            fn cos(self) -> Self {
                elementary::$t::cos(self)
            }
            #[inline(always)]
            fn sinh(self) -> Self {
                elementary::$t::sinh(self)
            }
            #[inline(always)]
            fn cosh(self) -> Self {
                elementary::$t::cosh(self)
            }
            #[inline(always)]
            fn atan2(self, x: Self) -> Self {
                elementary::$t::atan2(self, x)
            }
            #[inline(always)]
            fn ln(self) -> Self {
                elementary::$t::ln(self)
            }
            #[inline(always)]
            fn exp(self) -> Self {
                elementary::$t::exp(self)
            }
            #[inline(always)]
            fn select_lt(a: Self, b: Self, x: Self, y: Self) -> Self {
                if a < b { x } else { y }
            }
            #[inline(always)]
            fn all_lt(a: Self, b: Self) -> bool {
                a < b
            }
            #[inline(always)]
            fn max(self, o: Self) -> Self {
                <$t>::max(self, o)
            }
            #[inline(always)]
            fn min(self, o: Self) -> Self {
                <$t>::min(self, o)
            }
            #[inline(always)]
            fn epsilon() -> Self {
                <$t>::EPSILON
            }
        }
    };
}

float_impl!(f32);
float_impl!(f64);

/// The elementary functions of `f32` and `f64`: the platform's (through `std`) by default; with
/// the `deterministic` feature, pure Rust everywhere: those of
/// [`StrictElementary`](crate::strict::StrictElementary) (`crate::math` for `f32`, the functions
/// the SIMD lanes use, and the `libm` crate for `f64`).
pub(crate) mod elementary {
    #[cfg(not(feature = "deterministic"))]
    pub mod f32 {
        pub use super::super::libm_shim::f32::{atan2, cos, cosh, exp, ln, sin, sinh};
    }
    #[cfg(not(feature = "deterministic"))]
    pub mod f64 {
        pub use super::super::libm_shim::f64::{atan2, cos, cosh, exp, ln, sin, sinh};
    }

    #[cfg(feature = "deterministic")]
    macro_rules! strict {
        ($($t:ident),*) => {$(
            pub mod $t {
                use crate::strict::StrictElementary;
                #[inline(always)]
                pub fn sin(x: $t) -> $t {
                    x.strict_sin_cos().0
                }
                #[inline(always)]
                pub fn cos(x: $t) -> $t {
                    x.strict_sin_cos().1
                }
                #[inline(always)]
                pub fn sinh(x: $t) -> $t {
                    x.strict_sinh()
                }
                #[inline(always)]
                pub fn cosh(x: $t) -> $t {
                    x.strict_cosh()
                }
                #[inline(always)]
                pub fn atan2(y: $t, x: $t) -> $t {
                    y.strict_atan2(x)
                }
                #[inline(always)]
                pub fn ln(x: $t) -> $t {
                    x.strict_ln()
                }
                #[inline(always)]
                pub fn exp(x: $t) -> $t {
                    x.strict_exp()
                }
            }
        )*};
    }
    #[cfg(feature = "deterministic")]
    strict!(f32, f64);
}

#[cfg_attr(feature = "deterministic", allow(dead_code))]
mod libm_shim {
    macro_rules! shim {
        ($t:ident, [$($f:ident => $lf:ident ($($a:ident),*)),*]) => {
            pub mod $t {
                $(
                    #[inline(always)]
                    pub fn $f($($a: $t),*) -> $t {
                        #[cfg(feature = "std")]
                        {
                            extern crate std;
                            <$t>::$f($($a),*)
                        }
                        #[cfg(not(feature = "std"))]
                        {
                            libm::Libm::<$t>::$lf($($a),*)
                        }
                    }
                )*
            }
        };
    }
    shim!(f32, [sqrt => sqrt(x), abs => fabs(x), sin => sin(x), cos => cos(x), sinh => sinh(x),
        cosh => cosh(x), atan2 => atan2(y, x), ln => log(x), exp => exp(x)]);
    shim!(f64, [sqrt => sqrt(x), abs => fabs(x), sin => sin(x), cos => cos(x), sinh => sinh(x),
        cosh => cosh(x), atan2 => atan2(y, x), ln => log(x), exp => exp(x)]);
}
