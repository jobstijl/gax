//! Geometric products through the matrix representation (`matrix products;`, ADR-062), on
//! algebras of every form the classification has: one or two blocks of real, complex or
//! quaternion matrices, on orthonormal and on null bases, for whole algebras and for even
//! subalgebras, with factors and results that are only a part of what is represented.
//!
//! Each algebra is declared twice: as it is (every product a table of terms) and with
//! `matrix products always;` (every geometric product a product of matrices, whatever its
//! size). The checks, per pair of kinds:
//!
//! - the same result exactly where neither path rounds: on small integers in `f64` and `f32`,
//!   and at random points of `ℤ/p`, which makes the two the same polynomials;
//! - the bound of docs/numerics.md on the rounding of the matrix path, in `f32` against the
//!   product in `f64`, and in `f64` against the table;
//! - open slots: the maps `a * X`, `X * b` and `X * Y` applied to values;
//! - the same bits on a scalar and in every lane, and with `Strict` coefficients on every SIMD
//!   level (with the `batch` feature).
//!
//! And once: the drift of a product of a thousand unit rotors, against the tolerance of
//! `check-units`; and the product traced with symbolic coefficients (with `trace`).

#![cfg(feature = "macros")]
// Exact comparisons of floats are the point of the exact and of the lane checks.
#![allow(clippy::float_cmp)]

#[path = "support/rng.rs"]
mod rng;
use rng::{Draw, rng};

#[path = "exact/mod.rs"]
mod exact;

/// The larger of two errors, a NaN kept: `f64::max` drops one, and a NaN error would pass.
fn worse(m: f64, d: f64) -> f64 {
    if d.is_nan() || d > m { d } else { m }
}

/// The sum of the magnitudes of the coefficients.
fn norm1<const N: usize>(c: &[f64; N]) -> f64 {
    c.iter().map(|x| x.abs()).sum()
}

/// The constant `K` of the bound `K u ‖a‖₁ ‖b‖₁` on the rounding of a product through `blocks`
/// matrices of `n × n` entries of `d` real numbers, on a basis with `pairs` null pairs
/// (docs/numerics.md): `(N + d − 1 + 3 (k + p)) 8ᵖ`, with `2ᵏ = N · blocks` the number of
/// terms of a sum of `φ`.
fn bound(n: u32, d: u32, blocks: u32, pairs: u32) -> f64 {
    let k = (n * blocks).ilog2();
    f64::from((n + d - 1 + 3 * (k + pairs)) * 8u32.pow(pairs))
}

/// An algebra twice: `$table` as declared, `$matrices` with `matrix products always;`.
macro_rules! both {
    ($table:ident, $matrices:ident; $($body:tt)*) => {
        gax::algebra! {
            algebra $table "A test algebra; its products are tables of terms.";
            $($body)*
        }
        gax::algebra! {
            algebra $matrices "The same algebra; its geometric products are products of matrices.";
            $($body)*
            matrix products always;
        }
    };
}

/// The checks of the module's header for the product of the kinds `$a` and `$b`, a `$out`,
/// with the bound for `matrices: (N, d, blocks, null pairs)`.
macro_rules! checks {
    ($checks:ident: $table:ident, $matrices:ident, $a:ident * $b:ident => $out:ident,
     matrices: ($n:expr, $d:expr, $blocks:expr, $pairs:expr)) => {
        mod $checks {
            use super::*;

            type A<T> = $matrices::$a<(), T>;
            type B<T> = $matrices::$b<(), T>;
            type TableA<T> = $table::$a<(), T>;
            type TableB<T> = $table::$b<(), T>;

            /// The product by the table, in `f64`.
            fn table(a: &A<f64>, b: &B<f64>) -> $table::$out<(), f64> {
                TableA::<f64>::from_coeffs(a.c) * TableB::<f64>::from_coeffs(b.c)
            }

            /// Integers up to 3 in size: no sum or product of either path rounds, in `f64`
            /// or in `f32` (a null basis brings halves, which are exact too).
            #[test]
            fn exact_on_small_integers() {
                let mut rng = rng(0x1e7e_6e25);
                for _ in 0..200 {
                    let mut a: A<f64> = rng.value(3.4);
                    let mut b: B<f64> = rng.value(3.4);
                    (a.c, b.c) = (a.c.map(f64::round), b.c.map(f64::round));
                    let want = table(&a, &b).c;
                    assert!((a * b).c == want, "f64: {:?} for {want:?}", (a * b).c);
                    let a32 = A::<f32>::from_coeffs(a.c.map(|x| x as f32));
                    let b32 = B::<f32>::from_coeffs(b.c.map(|x| x as f32));
                    let got = (a32 * b32).c.map(f64::from);
                    assert!(got == want, "f32: {got:?} for {want:?}");
                }
            }

            /// The two paths are the same polynomials: equal at random points of `ℤ/p`,
            /// where the halves of `φ⁻¹` are exact.
            #[test]
            fn exact_over_fp() {
                use gax::fp::Fp;
                let mut rng = exact::Rng(0xf_90a7);
                for _ in 0..20 {
                    let (a, b): (A<Fp>, B<Fp>) = (rng.point(), rng.point());
                    let want = TableA::<Fp>::from_coeffs(a.c) * TableB::<Fp>::from_coeffs(b.c);
                    assert!((a * b).c == want.c);
                }
            }

            /// The rounding of the matrix path is within `K u ‖a‖₁ ‖b‖₁`: in `f32` against
            /// the product in `f64` of the same values, and in `f64` against the table,
            /// whose own rounding is within one `u ‖a‖₁ ‖b‖₁` per term of a coefficient.
            #[test]
            fn the_bound() {
                let k = bound($n, $d, $blocks, $pairs);
                let mut rng = rng(0xb_007d);
                let (mut worst32, mut worst64) = (0.0f64, 0.0f64);
                for round in 0..2000 {
                    let mut a: A<f64> = rng.value(1.0);
                    let mut b: B<f64> = rng.value(1.0);
                    // Coefficients of very different sizes, every other round.
                    if round % 2 == 1 {
                        a.c = a.c.map(|x| x * (12.0 * rng.next_f64()).exp2());
                        b.c = b.c.map(|x| x * (12.0 * rng.next_f64()).exp2());
                    }
                    let (a32, b32) = (a.c.map(|x| x as f32), b.c.map(|x| x as f32));
                    (a.c, b.c) = (a32.map(f64::from), b32.map(f64::from));
                    let scale = norm1(&a.c) * norm1(&b.c);
                    let want = table(&a, &b).c;
                    let got = (A::<f32>::from_coeffs(a32) * B::<f32>::from_coeffs(b32)).c;
                    for (got, want) in got.iter().zip(want) {
                        let e = (f64::from(*got) - want).abs() / scale;
                        worst32 = crate::worse(worst32, e / f64::from(f32::EPSILON / 2.0));
                    }
                    for (got, want) in (a * b).c.iter().zip(want) {
                        let e = (got - want).abs() / scale;
                        worst64 = crate::worse(worst64, e / (f64::EPSILON / 2.0));
                    }
                }
                let terms = a_len().min(b_len()) as f64;
                // (Shown with `--nocapture`: how much of the bound random values use.)
                println!(
                    "{}: {worst32:.2} of {k} in f32, {worst64:.2} of {} in f64",
                    module_path!(),
                    k + terms
                );
                assert!(
                    worst32 <= 1.01 * k,
                    "f32: {worst32} u ‖a‖₁ ‖b‖₁, the bound is {k}"
                );
                assert!(
                    worst64 <= 1.01 * (k + terms),
                    "f64: {worst64} u ‖a‖₁ ‖b‖₁, the bound is {k} and the table's {terms}"
                );
            }

            fn a_len() -> usize {
                A::<f64>::zero().c.len()
            }

            fn b_len() -> usize {
                B::<f64>::zero().c.len()
            }

            /// Maps: the product entry by entry of the slots, applied to values.
            #[test]
            fn open_slots() {
                let mut rng = rng(0x5_1075);
                for _ in 0..20 {
                    let (a, b): (A<f64>, B<f64>) = (rng.value(1.0), rng.value(1.0));
                    let want = (a * b).c;
                    let tol = 1e-13 * norm1(&a.c) * norm1(&b.c);
                    let close =
                        |got: &[f64]| got.iter().zip(want).all(|(x, y)| (x - y).abs() <= tol);
                    assert!(close(&(a * B::<f64>::slot()).of(b).c), "a * X");
                    assert!(close(&(A::<f64>::slot() * b).of(a).c), "X * b");
                    // (Two slots of 32 entries are a quarter of a megabyte a value: more
                    // than a debug build's temporaries leave of a test thread's stack.)
                    if a_len() * b_len() <= 256 {
                        let both = A::<f64>::slot() * B::<f64>::slot();
                        assert!(close(&both.of(a).of(b).c), "X * Y");
                    }
                }
            }

            /// Four products in the lanes of one: each lane has the bits of its scalar product.
            #[cfg(feature = "batch")]
            #[test]
            fn lanes() {
                use gax::batch::Lanes;
                type L = Lanes<f64, 4>;
                let mut rng = rng(0x1_a9e5);
                for _ in 0..50 {
                    let xs: [A<f64>; 4] = core::array::from_fn(|l| rng.value(10f64.powi(l as i32)));
                    let ys: [B<f64>; 4] = core::array::from_fn(|_| rng.value(1.0));
                    let x = $matrices::$a::<(), L>::from_coeffs(core::array::from_fn(|i| {
                        L::new(core::array::from_fn(|l| xs[l].c[i]))
                    }));
                    let y = $matrices::$b::<(), L>::from_coeffs(core::array::from_fn(|i| {
                        L::new(core::array::from_fn(|l| ys[l].c[i]))
                    }));
                    let product = x * y;
                    for l in 0..4 {
                        let want = xs[l] * ys[l];
                        for (got, want) in product.c.iter().zip(want.c) {
                            assert!(
                                got.v[l].to_bits() == want.to_bits(),
                                "lane {l}: {} for {want}",
                                got.v[l]
                            );
                        }
                    }
                }
            }

            /// `Strict` coefficients: the scalar bits on every SIMD level of this machine, and
            /// they are those of plain `f64` (a matrix product fuses nothing).
            #[cfg(feature = "batch")]
            #[test]
            fn strict_on_every_level() {
                use gax::batch::{self, Map};
                use gax::strict::Strict;
                struct Times(B<f64>);
                impl Map for Times {
                    type X = $matrices::$a;
                    type Y = $matrices::$out;
                    #[inline(always)]
                    fn call<T: gax::Real>(
                        &self,
                        x: $matrices::$a<(), T>,
                    ) -> $matrices::$out<(), T> {
                        x * $matrices::$b::<(), T>::from_coeffs(self.0.c.map(T::from_f64))
                    }
                }
                let mut rng = rng(0x5_71c7);
                let values: Vec<A<f64>> = rng.values(37, 1.0);
                let times = Times(rng.value(1.0));
                let strict: Vec<A<Strict<f64>>> = values.iter().map(|&x| Strict::wrap(x)).collect();
                let want: Vec<_> = strict.iter().map(|&x| times.call(x)).collect();
                for (w, &x) in want.iter().zip(&values) {
                    assert!(w.c.map(|v| v.0.to_bits()) == (x * times.0).c.map(f64::to_bits));
                }
                for level in batch::levels() {
                    batch::with_level(level, || {
                        let mut out =
                            vec![$matrices::$out::<(), Strict<f64>>::zero(); values.len()];
                        batch::map(&times, &strict, &mut out);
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

// Cl(3,0), the 2 × 2 complex matrices; its even part, the quaternions.
both! {
    r3, r3_matrices;
    basis e1 = 1, e2 = 1, e3 = 1;
    kind Scalar = [1];
    kind Vector = [e1, e2, e3];
    kind Rotor = [1, e23, e31, e12];
    kind Multivector = [1, e1, e2, e3, e12, e13, e23, e123];
}
checks!(r3_rotors: r3, r3_matrices, Rotor * Rotor => Rotor, matrices: (1, 4, 1, 0));
checks!(r3_vectors: r3, r3_matrices, Vector * Vector => Rotor, matrices: (2, 2, 1, 0));
checks!(r3_vector_and_all: r3, r3_matrices, Vector * Multivector => Multivector, matrices: (2, 2, 1, 0));
checks!(r3_all: r3, r3_matrices, Multivector * Multivector => Multivector, matrices: (2, 2, 1, 0));
checks!(r3_scalar: r3, r3_matrices, Scalar * Rotor => Rotor, matrices: (1, 4, 1, 0));

// Cl(1,3), the 2 × 2 quaternion matrices; its even part, the 2 × 2 complex matrices.
both! {
    sta, sta_matrices;
    basis e1 = 1, e2 = -1, e3 = -1, e4 = -1;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e23, e24, e34, e1234];
    kind Multivector = [1, e1, e2, e3, e4, e12, e13, e14, e23, e24, e34, e123, e124, e134, e234,
        e1234];
}
checks!(sta_even: sta, sta_matrices, Even * Even => Even, matrices: (2, 2, 1, 0));
checks!(sta_even_and_all: sta, sta_matrices, Even * Multivector => Multivector, matrices: (2, 4, 1, 0));
checks!(sta_all: sta, sta_matrices, Multivector * Multivector => Multivector, matrices: (2, 4, 1, 0));

// Cl(4,1) on a null basis (conformal space), the 4 × 4 complex matrices; its even part, the
// 2 × 2 quaternion matrices.
both! {
    c3, c3_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1];
    kind Vector = [e1, e2, e3, eo, ei];
    kind Even = [1, e23, e31, e12, e1o, e2o, e3o, e1i, e2i, e3i, eoi, e23oi, e31oi, e12oi, e123o,
        e123i];
    kind Multivector = [1, e1, e2, e3, eo, ei, e23, e31, e12, e1o, e2o, e3o, e1i, e2i, e3i, eoi,
        e23o, e31o, e12o, e23i, e31i, e12i, e1oi, e2oi, e3oi, e123, e23oi, e31oi, e12oi, e123o,
        e123i, e123oi];
}
checks!(c3_even: c3, c3_matrices, Even * Even => Even, matrices: (2, 4, 1, 1));
checks!(c3_vectors: c3, c3_matrices, Vector * Vector => Even, matrices: (4, 2, 1, 1));
checks!(c3_all: c3, c3_matrices, Multivector * Multivector => Multivector, matrices: (4, 2, 1, 1));

// Cl(2,1), two blocks of 2 × 2 real matrices; its even part, the 2 × 2 real matrices.
both! {
    r21, r21_matrices;
    basis e1 = 1, e2 = 1, e3 = -1;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e23];
    kind Multivector = [1, e1, e2, e3, e12, e13, e23, e123];
}
checks!(r21_even: r21, r21_matrices, Even * Even => Even, matrices: (2, 1, 1, 0));
checks!(r21_all: r21, r21_matrices, Multivector * Multivector => Multivector, matrices: (2, 1, 2, 0));

// Cl(0,3), two copies of the quaternions.
both! {
    r03, r03_matrices;
    basis e1 = -1, e2 = -1, e3 = -1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e3, e12, e13, e23, e123];
}
checks!(r03_all: r03, r03_matrices, Multivector * Multivector => Multivector, matrices: (1, 4, 2, 0));

// The even part of Cl(5,1), two blocks of 2 × 2 quaternion matrices.
both! {
    e51, e51_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = -1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e23, e24, e25, e26, e34, e35, e36, e45, e46, e56,
        e1234, e1235, e1236, e1245, e1246, e1256, e1345, e1346, e1356, e1456, e2345, e2346,
        e2356, e2456, e3456, e123456];
}
checks!(e51_even: e51, e51_matrices, Even * Even => Even, matrices: (2, 4, 2, 0));

// The even part of Cl(3,3), two blocks of 4 × 4 real matrices.
both! {
    e33, e33_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = -1, e5 = -1, e6 = -1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e23, e24, e25, e26, e34, e35, e36, e45, e46, e56,
        e1234, e1235, e1236, e1245, e1246, e1256, e1345, e1346, e1356, e1456, e2345, e2346,
        e2356, e2456, e3456, e123456];
}
checks!(e33_even: e33, e33_matrices, Even * Even => Even, matrices: (4, 1, 2, 0));

/// A thousand unit rotors of `Cl(3,0)` multiplied up: `P ~P − 1` after the matrix path and
/// after the table. The bound allows `K u ‖a‖₁ ‖b‖₁` a product, `8 u` here (`K = 4`, norms
/// at most 2), which a thousand products keep far below the `√ε` of `check-units` in `f64`
/// and do not in `f32`, where the bound of the table (4 terms a coefficient) does not either;
/// what is measured stays below it in both.
#[test]
fn unit_rotors_drift_as_with_the_table() {
    let mut rng = rng(0xd_21f7);
    let deviation = |c: [f64; 4]| {
        let p = r3::Rotor::<(), f64>::from_coeffs(c);
        let mut d = (p * p.reverse()).c;
        d[0] -= 1.0;
        d.iter().fold(0.0f64, |m, x| worse(m, x.abs()))
    };
    let (mut matrices, mut table) = (
        r3_matrices::Rotor::<(), f64>::from_coeffs([1.0, 0.0, 0.0, 0.0]),
        r3::Rotor::<(), f64>::from_coeffs([1.0, 0.0, 0.0, 0.0]),
    );
    let (mut matrices32, mut table32) = (
        r3_matrices::Rotor::<(), f32>::from_coeffs([1.0, 0.0, 0.0, 0.0]),
        r3::Rotor::<(), f32>::from_coeffs([1.0, 0.0, 0.0, 0.0]),
    );
    for _ in 0..1000 {
        let r: r3::Rotor<(), f64> = rng.value(1.0);
        let size = (r * r.reverse()).c[0].sqrt();
        let r = r.c.map(|x| x / size);
        matrices = matrices * r3_matrices::Rotor::<(), f64>::from_coeffs(r);
        table = table * r3::Rotor::<(), f64>::from_coeffs(r);
        // In `f32`, a rotor as unit as rounding leaves it.
        let r32 = r.map(|x| x as f32);
        matrices32 = matrices32 * r3_matrices::Rotor::<(), f32>::from_coeffs(r32);
        table32 = table32 * r3::Rotor::<(), f32>::from_coeffs(r32);
    }
    let (m, t) = (deviation(matrices.c), deviation(table.c));
    println!("f64: {m:e} by matrices, {t:e} by the table");
    assert!(m <= 1000.0 * 8.0 * f64::EPSILON, "f64 by matrices: {m}");
    assert!(m < f64::EPSILON.sqrt() / 1000.0, "f64 by matrices: {m}");
    assert!(
        m <= 8.0 * t.max(1e-14),
        "f64: {m} by matrices, {t} by the table"
    );
    let (m, t) = (
        deviation(matrices32.c.map(f64::from)),
        deviation(table32.c.map(f64::from)),
    );
    let tol = f64::from(f32::EPSILON.sqrt());
    println!("f32: {m:e} by matrices, {t:e} by the table");
    assert!(
        m < tol && t < tol,
        "f32: {m} by matrices, {t} by the table, tolerance {tol}"
    );
    assert!(
        m <= 8.0 * t.max(1e-5),
        "f32: {m} by matrices, {t} by the table"
    );
}

/// The tracer's symbolic coefficients go through the matrices as numbers do, and what it
/// keeps computes the same product.
#[cfg(feature = "trace")]
#[test]
fn traced_products_are_the_products() {
    use gax::trace::{Sym, Tracer};
    type Even<T> = sta_matrices::Even<(), T>;
    let mut tracer = Tracer::new();
    tracer.kernel("gp", |a: Even<Sym>, b: Even<Sym>| a * b);
    let mut rng = rng(0x7_2ace);
    for _ in 0..20 {
        let (a, b): (Even<f64>, Even<f64>) = (rng.value(3.4), rng.value(3.4));
        let (a, b) = (a.c.map(f64::round), b.c.map(f64::round));
        let want = sta::Even::<(), f64>::from_coeffs(a) * sta::Even::<(), f64>::from_coeffs(b);
        assert_eq!(tracer.eval("gp", &[&a, &b]), want.c);
    }
}
