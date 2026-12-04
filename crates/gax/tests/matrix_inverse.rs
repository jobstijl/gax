//! The inverse by LU in the matrix representation (`matrix inverse;`, ADR-061), on algebras of
//! every form the classification has: one or two blocks of real, complex or quaternion
//! matrices, on orthonormal and on null bases, for whole algebras and for even subalgebras.
//!
//! Each algebra is declared twice, without the statement (its general inverse is Shirokov's
//! with Newton–Schulz steps) and with it. The checks, per algebra:
//!
//! - law N's template, `x x⁻¹ = x⁻¹ x = 1` to rounding relative to the condition, in `f64` and
//!   `f32`, and at scales near the ends of the range;
//! - the same inverse as Shirokov's, to rounding relative to the condition;
//! - `try_inverse`: the inverse where there is one, `None` on zero divisors, on zero and on a
//!   value that is not finite, and `None` when any SIMD lane has no inverse;
//! - the same bits on a scalar and in every lane, and with `Strict` coefficients on every SIMD
//!   level (with the `batch` feature).

#![cfg(feature = "macros")]
// Exact comparisons of floats are the point of the lane checks.
#![allow(clippy::float_cmp)]

#[path = "support/rng.rs"]
mod rng;
use rng::{Draw, rng};

/// The largest magnitude among coefficients; NaN if one is (`f64::max` would drop it, and a
/// NaN residual would pass).
fn size<const N: usize>(c: &[f64; N]) -> f64 {
    c.iter()
        .map(|x| x.abs())
        .fold(0.0, |s: f64, x| if x.is_nan() || x > s { x } else { s })
}

/// An algebra twice: `$plain` as declared, `$matrix` with `matrix inverse;`.
macro_rules! both {
    ($plain:ident, $matrix:ident; $($body:tt)*) => {
        gax::algebra! {
            algebra $plain "A test algebra; its general inverse is Shirokov's.";
            $($body)*
        }
        gax::algebra! {
            algebra $matrix "The same algebra; its general inverse is by LU in matrices.";
            $($body)*
            matrix inverse;
        }
    };
}

/// The checks of the module's header for the kind `$kind` of the two algebras; `zero_divisor`
/// lists the coefficients that are one in a value without an inverse (`1 + b` for a blade `b`
/// of square `+1`).
macro_rules! checks {
    ($checks:ident: $plain:ident, $matrix:ident, $kind:ident, zero_divisor: [$($z:expr),*]) => {
        mod $checks {
            use super::*;

            type K<T> = $matrix::$kind<(), T>;
            type P<T> = $plain::$kind<(), T>;

            fn one() -> K<f64> {
                let mut one = K::<f64>::zero();
                one.c[0] = 1.0;
                one
            }

            fn zero_divisor() -> K<f64> {
                let mut z = K::<f64>::zero();
                $(z.c[$z] = 1.0;)*
                z
            }

            /// Law N, the agreement with Shirokov's inverse, and `try_inverse` on values that
            /// have an inverse.
            #[test]
            fn inverses() {
                let mut rng = rng(0x1_a7e5);
                for _ in 0..200 {
                    let x: K<f64> = rng.value(1.0);
                    let inv = x.inverse();
                    let cond = size(&x.c) * size(&inv.c);
                    let tol = 1e-9 * cond.max(1.0);
                    assert!(size(&(x * inv - one()).c) < tol, "x x⁻¹ (condition {cond:e})");
                    assert!(size(&(inv * x - one()).c) < tol, "x⁻¹ x (condition {cond:e})");
                    let want = P::<f64>::from_coeffs(x.c).inverse();
                    for (got, want) in inv.c.iter().zip(want.c) {
                        assert!(
                            (got - want).abs() < tol * size(&inv.c),
                            "{got} by LU, {want} by Shirokov (condition {cond:e})"
                        );
                    }
                    if cond < 1e6 {
                        let checked = x.try_inverse().expect("a value with an inverse");
                        assert!(checked.c == inv.c, "try_inverse is inverse");
                    }
                }
            }

            /// The same at the ends of the range: nothing is squared on the way.
            #[test]
            fn scales() {
                let mut rng = rng(0x5ca1e);
                for scale in [1e-150, 1e150] {
                    for _ in 0..20 {
                        let x: K<f64> = rng.value(1.0);
                        let (inv, scaled) = (x.inverse(), x.gp(scale).inverse());
                        for (a, b) in inv.c.iter().zip(scaled.c) {
                            assert!(
                                (a - b * scale).abs() <= 1e-9 * size(&inv.c),
                                "{a} at scale 1, {} at scale {scale:e}",
                                b * scale
                            );
                        }
                        assert!(x.gp(scale).try_inverse().is_some() || size(&inv.c) > 1e5);
                    }
                }
            }

            #[test]
            fn single_precision() {
                let mut rng = rng(0xf32);
                for _ in 0..100 {
                    let x: K<f64> = rng.value(1.0);
                    let x32 = $matrix::$kind::<(), f32>::from_coeffs(x.c.map(|v| v as f32));
                    let inv = x32.inverse();
                    let cond = size(&x.c) * size(&inv.c.map(f64::from));
                    let r = (x32 * inv).c.map(f64::from);
                    assert!(
                        size(&(K::<f64>::from_coeffs(r) - one()).c) < 1e-4 * cond.max(1.0),
                        "f32 (condition {cond:e})"
                    );
                }
            }

            /// No inverse: `None`, whatever the garbage LU returns for it.
            #[test]
            fn zero_divisors_and_values_that_are_not_finite() {
                let mut rng = rng(0x0d1f);
                for _ in 0..100 {
                    let y: K<f64> = rng.value(1.0);
                    assert!((y * zero_divisor()).try_inverse().is_none(), "y (1 + b)");
                    assert!((zero_divisor() * y).try_inverse().is_none(), "(1 + b) y");
                }
                assert!(zero_divisor().try_inverse().is_none());
                assert!(K::<f64>::zero().try_inverse().is_none());
                for bad in [f64::NAN, f64::INFINITY] {
                    let mut x: K<f64> = rng.value(1.0);
                    let last = x.c.len() - 1;
                    x.c[last] = bad;
                    assert!(x.try_inverse().is_none(), "{bad}");
                }
            }

            /// Four values in the lanes of one: each lane has the bits of its scalar inverse,
            /// and `try_inverse` is `None` as soon as one lane has no inverse.
            #[cfg(feature = "batch")]
            #[test]
            fn lanes() {
                use gax::batch::Lanes;
                type L = Lanes<f64, 4>;
                let mut rng = rng(0x1a9e5);
                for round in 0..50 {
                    let mut xs: [K<f64>; 4] = core::array::from_fn(|_| rng.value(1.0));
                    // Lanes of different sizes pivot differently; every fifth round one lane
                    // has no inverse.
                    xs[1] = xs[1].gp(1e-3);
                    xs[2] = xs[2].gp(1e5);
                    if round % 5 == 4 {
                        xs[3] = xs[3] * zero_divisor();
                    }
                    let x = $matrix::$kind::<(), L>::from_coeffs(core::array::from_fn(|i| {
                        L::new(core::array::from_fn(|l| xs[l].c[i]))
                    }));
                    let inv = x.inverse();
                    for l in 0..4 {
                        let want = xs[l].inverse();
                        for (got, want) in inv.c.iter().zip(want.c) {
                            assert!(
                                got.v[l].to_bits() == want.to_bits()
                                    || (got.v[l].is_nan() && want.is_nan()),
                                "lane {l}: {} for {want}",
                                got.v[l]
                            );
                        }
                    }
                    let all = xs.iter().all(|x| x.try_inverse().is_some());
                    assert!(x.try_inverse().is_some() == all, "try_inverse over the lanes");
                }
            }

            /// `Strict` coefficients: the scalar bits on every SIMD level of this machine.
            #[cfg(feature = "batch")]
            #[test]
            fn strict_on_every_level() {
                use gax::batch::{self, Map};
                use gax::strict::Strict;
                struct Inverse;
                impl Map for Inverse {
                    type X = $matrix::$kind;
                    type Y = $matrix::$kind;
                    #[inline(always)]
                    fn call<T: gax::Real>(&self, x: $matrix::$kind<(), T>) -> $matrix::$kind<(), T> {
                        x.inverse()
                    }
                }
                let mut rng = rng(0x57_1c7);
                let values: Vec<K<f64>> = rng.values(37, 1.0);
                let strict: Vec<K<Strict<f64>>> = values.iter().map(|&x| Strict::wrap(x)).collect();
                let want: Vec<K<Strict<f64>>> = strict.iter().map(|&x| Inverse.call(x)).collect();
                // `Strict` is plain `f64` here: no product is fused, no function is called.
                for (w, x) in want.iter().zip(&values) {
                    assert!(w.c.map(|v| v.0.to_bits()) == x.inverse().c.map(f64::to_bits));
                }
                for level in batch::levels() {
                    batch::with_level(level, || {
                        let mut out = vec![K::<Strict<f64>>::zero(); values.len()];
                        batch::map(&Inverse, &strict, &mut out);
                        for (got, want) in out.iter().zip(&want) {
                            assert!(
                                got.c.map(|v| v.0.to_bits()) == want.c.map(|v| v.0.to_bits()),
                                "{}",
                                batch::level_name(level)
                            );
                        }
                    });
                }
            }
        }
    };
}

// Cl(2,0), the 2 × 2 real matrices.
both! {
    r2, r2_lu;
    basis e1 = 1, e2 = 1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e12];
}
checks!(r2_checks: r2, r2_lu, Multivector, zero_divisor: [0, 1]);

// Cl(1,1) on a null basis, the 2 × 2 real matrices.
both! {
    r11, r11_lu;
    basis eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1];
    kind Multivector = [1, eo, ei, eoi];
}
checks!(r11_checks: r11, r11_lu, Multivector, zero_divisor: [0, 3]);

// Cl(3,0), the 2 × 2 complex matrices.
both! {
    r3, r3_lu;
    basis e1 = 1, e2 = 1, e3 = 1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e3, e12, e13, e23, e123];
}
checks!(r3_checks: r3, r3_lu, Multivector, zero_divisor: [0, 1]);

// Cl(0,3), two copies of the quaternions; `1 + e123` has no inverse.
both! {
    r03, r03_lu;
    basis e1 = -1, e2 = -1, e3 = -1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e3, e12, e13, e23, e123];
}
checks!(r03_checks: r03, r03_lu, Multivector, zero_divisor: [0, 7]);

// Cl(2,1), two blocks of 2 × 2 real matrices.
both! {
    r21, r21_lu;
    basis e1 = 1, e2 = 1, e3 = -1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e3, e12, e13, e23, e123];
}
checks!(r21_checks: r21, r21_lu, Multivector, zero_divisor: [0, 1]);

// Cl(1,3), the 2 × 2 quaternion matrices.
both! {
    r13, r13_lu;
    basis e1 = 1, e2 = -1, e3 = -1, e4 = -1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e3, e4, e12, e13, e14, e23, e24, e34, e123, e124, e134, e234,
        e1234];
}
checks!(r13_checks: r13, r13_lu, Multivector, zero_divisor: [0, 1]);

// Cl(4,0), the 2 × 2 quaternion matrices.
both! {
    r4, r4_lu;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e3, e4, e12, e13, e14, e23, e24, e34, e123, e124, e134, e234,
        e1234];
}
checks!(r4_checks: r4, r4_lu, Multivector, zero_divisor: [0, 1]);

// Cl(3,1) on a null basis (the conformal plane), the 4 × 4 real matrices.
both! {
    c2, c2_lu;
    basis e1 = 1, e2 = 1, eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, eo, ei, e12, e1o, e1i, e2o, e2i, eoi, e12o, e12i, e1oi, e2oi,
        e12oi];
}
checks!(c2_checks: c2, c2_lu, Multivector, zero_divisor: [0, 1]);

// The even part of Cl(5,1), two blocks of 2 × 2 quaternion matrices; `1 + e1234`.
both! {
    e51, e51_lu;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = -1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e23, e24, e25, e26, e34, e35, e36, e45, e46, e56,
        e1234, e1235, e1236, e1245, e1246, e1256, e1345, e1346, e1356, e1456, e2345, e2346,
        e2356, e2456, e3456, e123456];
}
checks!(e51_checks: e51, e51_lu, Even, zero_divisor: [0, 16]);

// The even part of Cl(3,3), two blocks of 4 × 4 real matrices; `1 + e14`.
both! {
    e33, e33_lu;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = -1, e5 = -1, e6 = -1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e23, e24, e25, e26, e34, e35, e36, e45, e46, e56,
        e1234, e1235, e1236, e1245, e1246, e1256, e1345, e1346, e1356, e1456, e2345, e2346,
        e2356, e2456, e3456, e123456];
}
checks!(e33_checks: e33, e33_lu, Even, zero_divisor: [0, 3]);

// The even part of Cl(4,2) on a null basis (conformal spacetime), the 4 × 4 complex matrices;
// `1 + e14`.
both! {
    e42, e42_lu;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = -1, eo = 0, ei = 0;
    metric eo ei = -1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e1o, e1i, e23, e24, e2o, e2i, e34, e3o, e3i, e4o, e4i, eoi,
        e1234, e123o, e123i, e124o, e124i, e12oi, e134o, e134i, e13oi, e14oi, e234o, e234i,
        e23oi, e24oi, e34oi, e1234oi];
}
checks!(e42_checks: e42, e42_lu, Even, zero_divisor: [0, 3]);
