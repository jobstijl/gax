//! The general inverse by LU in the matrix representation (`matrix inverse;`, ADR-061) against
//! Shirokov's method with Newton–Schulz steps (ADR-037), for the three kinds it is meant for:
//! CGA3D's `Multivector` (4 × 4 complex), CSTA's `Even` (4 × 4 complex) and CSTA's `Multivector`
//! (8 × 8 real); and for the even parts of R(7,0) (8 × 8 real) and R(8,0) (two 8 × 8 real
//! matrices), the dense kinds above 6D.
//!
//! The new inverse is the standard algebras', which declare `matrix inverse;`; the old one is
//! that of copies declared here without the statement, with the same kinds (same blades in the
//! same order), so both run in one binary, in turn.
//!
//! Timings: `RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench matrix`.
//! Accuracy (no timing): the same with `GAX_ACCURACY=1` set, which prints the forward error of
//! both methods on random values and on values of growing condition, in `f64` and `f32`.
#![allow(missing_docs)] // `criterion_group!` generates an undocumented function

use criterion::{Criterion, criterion_group};
use std::hint::black_box;

gax::algebra! {
    algebra cga3d_shirokov "CGA3D as `gax::cga3d` declares it, its scalars and multivectors only, without `matrix inverse;`: Shirokov's inverse.";
    basis e1 = 1, e2 = 1, e3 = 1, eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1];
    kind Multivector = [1, e1, e2, e3, eo, ei, e23, e31, e12, e1o, e2o, e3o, e1i, e2i, e3i, eoi,
        e23o, e31o, e12o, e23i, e31i, e12i, e1oi, e2oi, e3oi, e123, e23oi, e31oi, e12oi, e123o,
        e123i, e123oi];
}

gax::algebra! {
    algebra csta_shirokov "CSTA as `gax::csta` declares it, scalars, even part and multivectors, without `matrix inverse;`: Shirokov's inverse.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = -1, eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1];
    kind Even = [1, e23, e31, e12, e41, e42, e43, e1o, e2o, e3o, e4o, e1i, e2i, e3i, e4i, eoi,
        e1234, e234o, e314o, e124o, e123o, e234i, e314i, e124i, e123i, e23oi, e31oi, e12oi,
        e41oi, e42oi, e43oi, e1234oi];
    kind Multivector = [1, e1, e2, e3, e4, eo, ei, e23, e31, e12, e41, e42, e43, e1o, e2o, e3o,
        e4o, e1i, e2i, e3i, e4i, eoi, e234, e314, e124, e123, e23o, e31o, e12o, e41o, e42o,
        e43o, e23i, e31i, e12i, e41i, e42i, e43i, e1oi, e2oi, e3oi, e4oi, e1234, e234o, e314o,
        e124o, e123o, e234i, e314i, e124i, e123i, e23oi, e31oi, e12oi, e41oi, e42oi, e43oi,
        e234oi, e314oi, e124oi, e123oi, e1234o, e1234i, e1234oi];
}

/// An algebra twice, for the kinds no standard algebra holds: `$plain` with Shirokov's inverse
/// and `$matrix` with the inverse by LU.
macro_rules! both {
    ($plain:ident, $matrix:ident; $($body:tt)*) => {
        gax::algebra! {
            algebra $plain "A benchmark algebra; its general inverse is Shirokov's.";
            $($body)*
        }
        gax::algebra! {
            algebra $matrix "The same algebra; its general inverse is by LU in matrices.";
            $($body)*
            matrix inverse;
        }
    };
}

// R(7,0)'s even part, 64 coefficients.
both! {
    r7_shirokov, r7_lu;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e17, e23, e24, e25, e26, e27, e34, e35, e36, e37,
        e45, e46, e47, e56, e57, e67, e1234, e1235, e1236, e1237, e1245, e1246, e1247, e1256,
        e1257, e1267, e1345, e1346, e1347, e1356, e1357, e1367, e1456, e1457, e1467, e1567,
        e2345, e2346, e2347, e2356, e2357, e2367, e2456, e2457, e2467, e2567, e3456, e3457,
        e3467, e3567, e4567, e123456, e123457, e123467, e123567, e124567, e134567, e234567];
}

// R(8,0)'s even part, 128 coefficients.
both! {
    r8_shirokov, r8_lu;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e17, e18, e23, e24, e25, e26, e27, e28, e34, e35,
        e36, e37, e38, e45, e46, e47, e48, e56, e57, e58, e67, e68, e78, e1234, e1235, e1236,
        e1237, e1238, e1245, e1246, e1247, e1248, e1256, e1257, e1258, e1267, e1268, e1278,
        e1345, e1346, e1347, e1348, e1356, e1357, e1358, e1367, e1368, e1378, e1456, e1457,
        e1458, e1467, e1468, e1478, e1567, e1568, e1578, e1678, e2345, e2346, e2347, e2348,
        e2356, e2357, e2358, e2367, e2368, e2378, e2456, e2457, e2458, e2467, e2468, e2478,
        e2567, e2568, e2578, e2678, e3456, e3457, e3458, e3467, e3468, e3478, e3567, e3568,
        e3578, e3678, e4567, e4568, e4578, e4678, e5678, e123456, e123457, e123458, e123467,
        e123468, e123478, e123567, e123568, e123578, e123678, e124567, e124568, e124578,
        e124678, e125678, e134567, e134568, e134578, e134678, e135678, e145678, e234567,
        e234568, e234578, e234678, e235678, e245678, e345678, e12345678];
}

/// Coefficients of no particular structure, as the `compare` suite's general inverses take.
fn coeffs<const N: usize>() -> [f64; N] {
    core::array::from_fn(|i| ((i as f64 + 1.0) * 0.37).sin())
}

/// `inverse` and `try_inverse` of one kind in one precision, the old method and the new in
/// turn.
macro_rules! pair {
    ($g:ident, $name:literal, $t:ty, $old:ty, $new:ty) => {{
        let c = coeffs().map(|x| x as $t);
        let (old, new) = (<$old>::from_coeffs(c), <$new>::from_coeffs(c));
        $g.bench_function(concat!($name, "::inverse, Shirokov"), |b| {
            b.iter(|| black_box(old).inverse());
        });
        $g.bench_function(concat!($name, "::inverse, LU"), |b| {
            b.iter(|| black_box(new).inverse());
        });
        $g.bench_function(concat!($name, "::try_inverse, Shirokov"), |b| {
            b.iter(|| black_box(old).try_inverse());
        });
        $g.bench_function(concat!($name, "::try_inverse, LU"), |b| {
            b.iter(|| black_box(new).try_inverse());
        });
    }};
}

fn inverse(c: &mut Criterion) {
    let mut g = c.benchmark_group("matrix: general inverse (f64)");
    pair!(
        g,
        "CGA3D Multivector",
        f64,
        cga3d_shirokov::Multivector<(), f64>,
        gax::cga3d::Multivector<(), f64>
    );
    pair!(
        g,
        "CSTA Even",
        f64,
        csta_shirokov::Even<(), f64>,
        gax::csta::Even<(), f64>
    );
    pair!(
        g,
        "CSTA Multivector",
        f64,
        csta_shirokov::Multivector<(), f64>,
        gax::csta::Multivector<(), f64>
    );
    g.finish();
    let mut g = c.benchmark_group("matrix: general inverse (f32)");
    pair!(
        g,
        "CGA3D Multivector",
        f32,
        cga3d_shirokov::Multivector<(), f32>,
        gax::cga3d::Multivector<(), f32>
    );
    pair!(
        g,
        "CSTA Even",
        f32,
        csta_shirokov::Even<(), f32>,
        gax::csta::Even<(), f32>
    );
    pair!(
        g,
        "CSTA Multivector",
        f32,
        csta_shirokov::Multivector<(), f32>,
        gax::csta::Multivector<(), f32>
    );
    g.finish();
    let mut g = c.benchmark_group("matrix: general inverse above 6D (f64)");
    pair!(
        g,
        "R(7,0) Even",
        f64,
        r7_shirokov::Even<(), f64>,
        r7_lu::Even<(), f64>
    );
    pair!(
        g,
        "R(8,0) Even",
        f64,
        r8_shirokov::Even<(), f64>,
        r8_lu::Even<(), f64>
    );
    g.finish();
}

/// xorshift, uniform in `[-1, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

fn largest(c: &[f64]) -> f64 {
    c.iter().fold(0.0, |s, x| s.max(x.abs()))
}

/// The median and the maximum.
fn summary(mut errors: Vec<f64>) -> (f64, f64) {
    errors.sort_by(f64::total_cmp);
    (errors[errors.len() / 2], errors[errors.len() - 1])
}

/// The accuracy of both inverses of one kind: `$kind` of the standard algebra `gax::$algebra`
/// (LU) and of its copy `$copy` (Shirokov's). Values are built in the standard algebra's
/// multivectors, from products of `$factors` vectors; `$blade` is the coefficient there of a
/// blade `b` of square `+1` that the kind holds.
///
/// On values of known inverse: `x = r (1 + a b) s` with `a = 1 − 2⁻ʲ`, so that
/// `x⁻¹ = s⁻¹ (1 − a b) r⁻¹ / (1 − a²)` and the condition grows as `2ʲ`. In `f32` the reference
/// is the `f64` inverse by LU of the rounded value.
macro_rules! accuracy {
    ($name:literal, $algebra:ident, $copy:ident, $kind:ident, $blade:expr, $factors:expr) => {{
        type W = gax::$algebra::Multivector<(), f64>;
        type Old<T> = $copy::$kind<(), T>;
        type New<T> = gax::$algebra::$kind<(), T>;
        let mut rng = Rng(0x00ac_c07a_c1e5);
        let one = {
            let mut one = W::zero();
            one.c[0] = 1.0;
            one
        };
        // A product of vectors and its inverse, the vectors away from the null cone.
        let versor = |rng: &mut Rng| -> (W, W) {
            let (mut r, mut inverse) = (one, one);
            for _ in 0..$factors {
                let v = loop {
                    let v = W::from(gax::$algebra::Vector::<(), f64>::from_coeffs(
                        core::array::from_fn(|_| rng.next()),
                    ));
                    if (v * v).c[0].abs() > 0.2 {
                        break v;
                    }
                };
                r = r * v;
                inverse = v.gp((v * v).c[0].recip()) * inverse;
            }
            (r, inverse)
        };
        let error = |got: &[f64], want: &[f64]| {
            got.iter()
                .zip(want)
                .fold(0.0f64, |e, (g, w)| e.max((g - w).abs()))
                / largest(want)
        };
        let show = |e: Vec<f64>| {
            let (median, max) = summary(e);
            format!("{median:.1e} ({max:.1e})")
        };
        println!(
            "\n{}: forward error max|x⁻¹ − ref| / max|ref|, median (max) of 200 values",
            $name
        );
        println!(
            "{:>8} {:>9} | {:>19} {:>19} | {:>19} {:>19} | rejected by try_inverse",
            "1 − a", "condition", "f64 Shirokov", "f64 LU", "f32 Shirokov", "f32 LU"
        );
        for j in [1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48] {
            let a = 1.0 - 0.5f64.powi(j);
            let mut blade = W::zero();
            blade.c[$blade] = a;
            let mut conds = Vec::new();
            let (mut s64, mut l64, mut s32, mut l32) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut rejected = [0usize; 4];
            for _ in 0..200 {
                let ((r, ri), (s, si)) = (versor(&mut rng), versor(&mut rng));
                let lu: New<f64> = (r * (one + blade) * s).cast::<gax::$algebra::$kind>();
                let reference: New<f64> = (si * (one - blade) * ri)
                    .gp((1.0 - a * a).recip())
                    .cast::<gax::$algebra::$kind>();
                conds.push(largest(&lu.c) * largest(&reference.c));
                let x = Old::<f64>::from_coeffs(lu.c);
                s64.push(error(&x.inverse().c, &reference.c));
                l64.push(error(&lu.inverse().c, &reference.c));
                rejected[0] += usize::from(x.try_inverse().is_none());
                rejected[1] += usize::from(lu.try_inverse().is_none());
                // f32: the value rounded, against its inverse in f64.
                let c32 = x.c.map(|v| v as f32);
                let rounded = New::<f64>::from_coeffs(c32.map(f64::from)).inverse();
                let (old32, new32) = (Old::<f32>::from_coeffs(c32), New::<f32>::from_coeffs(c32));
                s32.push(error(&old32.inverse().c.map(f64::from), &rounded.c));
                l32.push(error(&new32.inverse().c.map(f64::from), &rounded.c));
                rejected[2] += usize::from(old32.try_inverse().is_none());
                rejected[3] += usize::from(new32.try_inverse().is_none());
            }
            println!(
                "{:>8.1e} {:>9.1e} | {:>19} {:>19} | {:>19} {:>19} | {rejected:?}",
                1.0 - a,
                summary(conds).0,
                show(s64),
                show(l64),
                show(s32),
                show(l32)
            );
        }
        // Values of no structure: the residual max|x x⁻¹ − 1|, which needs no reference.
        let residual = |p: &[f64]| {
            p.iter().enumerate().fold(0.0f64, |e, (i, v)| {
                e.max((v - if i == 0 { 1.0 } else { 0.0 }).abs())
            })
        };
        let (mut s64, mut l64, mut s32, mut l32) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..1000 {
            let x = Old::<f64>::from_coeffs(core::array::from_fn(|_| rng.next()));
            let lu = New::<f64>::from_coeffs(x.c);
            s64.push(residual(&(x * x.inverse()).c));
            l64.push(residual(&(lu * lu.inverse()).c));
            let c32 = x.c.map(|v| v as f32);
            let (old32, new32) = (Old::<f32>::from_coeffs(c32), New::<f32>::from_coeffs(c32));
            s32.push(residual(&(old32 * old32.inverse()).c.map(f64::from)));
            l32.push(residual(&(new32 * new32.inverse()).c.map(f64::from)));
        }
        println!(
            "  1000 random values, residual max|x x⁻¹ − 1|, median (max): f64 Shirokov {}, LU {}; f32 Shirokov {}, LU {}",
            show(s64),
            show(l64),
            show(s32),
            show(l32)
        );
    }};
}

fn accuracy() {
    accuracy!(
        "CGA3D Multivector",
        cga3d,
        cga3d_shirokov,
        Multivector,
        1,
        3
    );
    // e41, of square +1, is the coefficient 10 of CSTA's multivector.
    accuracy!("CSTA Even", csta, csta_shirokov, Even, 10, 2);
    accuracy!("CSTA Multivector", csta, csta_shirokov, Multivector, 1, 3);
}

criterion_group!(benches, inverse);

fn main() {
    if std::env::var_os("GAX_ACCURACY").is_some() {
        accuracy();
        return;
    }
    benches();
    Criterion::default().configure_from_args().final_summary();
}
