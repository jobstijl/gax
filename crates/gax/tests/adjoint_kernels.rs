//! Adjoint kernels (`adjoint kernels;`, ADR-070, an experiment): a product, a sandwich or
//! a map applied, called on tape values, is one entry of the tape (a sandwich of a map and a
//! composition one per slot entry), and the sweep runs its generated adjoint.
//!
//! PGA3D and the even part of CGA3D are declared twice: as they are (the tape records every
//! multiplication of a kernel) and with the statement. The checks:
//!
//! - the tape's gradient, its Jacobian and its Hessian on a step are the same with the
//!   statement as without it, and the jets', exactly over the prime field: through products
//!   of every operation, sandwiches by plain and by `Unit` versors, even and odd, of
//!   values and of maps, products with open slots, and maps applied and composed;
//! - in `f64` the value has the bits it has without the statement, and the gradients agree
//!   within the rounding of their sums;
//! - with the statement the tape holds fewer operations and fewer bytes;
//! - `f64`, jets and `Fp` without a tape compile what they compiled: the same results in
//!   both modules, bit for bit.

#![cfg(all(feature = "macros", feature = "std"))]
// Exact comparisons of floats are the point of the checks of bits.
#![allow(clippy::float_cmp)]

use gax::field::{self, Field};
use gax::fp::Fp;
use gax::jet::{self, Dual};
use gax::tape::{self, Var};
use gax::{Coef, Unit};

/// An algebra twice: `$plain` as declared, `$calls` with `adjoint kernels;`.
macro_rules! twice {
    ($plain:ident, $calls:ident; $($body:tt)*) => {
        gax::algebra! {
            algebra $plain "A test algebra; the tape records its kernels one multiplication at a time.";
            $($body)*
        }
        gax::algebra! {
            algebra $calls "The same algebra; a kernel called on tape values is one entry of the tape.";
            $($body)*
            adjoint kernels;
        }
    };
}

twice! { pga, pga_calls;
    basis e0 = 0, e1 = 1, e2 = 1, e3 = 1;
    kind Scalar = [1] "A scalar.";
    versor Plane = [e1, e2, e3, e0] "A plane.";
    versor Line = [e23, e31, e12, e01, e02, e03] "A line.";
    versor Point = [e032, e013, e021, e123] intrinsic "A point.";
    kind Pseudoscalar = [e0123] "The pseudoscalar.";
    versor Rotor = [1, e23, e31, e12] "A rotation about a line through the origin.";
    versor Translator = [1, e01, e02, e03] "A translation.";
    versor Motor = [1, e23, e31, e12, e01, e02, e03, e0123] "A rigid motion.";
    versor Flector = [e1, e2, e3, e0, e032, e013, e021, e123] "An improper rigid motion.";
    kind Multivector = [1, e0, e1, e2, e3, e01, e02, e03, e12, e31, e23, e021, e013, e032, e123, e0123] "A general multivector.";
}

twice! { cga, cga_calls;
    basis e1 = 1, e2 = 1, e3 = 1, eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1] "A scalar.";
    versor Vector = [e1, e2, e3, eo, ei] "A vector.";
    kind Bivector = [e23, e31, e12, e1o, e2o, e3o, e1i, e2i, e3i, eoi] "A bivector.";
    versor Motor = [1, e23, e31, e12, e1i, e2i, e3i, e123i] "A rigid motion.";
    versor Even = [1, e23, e31, e12, e1o, e2o, e3o, e1i, e2i, e3i, eoi, e23oi, e31oi, e12oi, e123o, e123i] "The even subalgebra.";
    no Multivector;
}

/// Numbers of the prime field without structure, from a seed (`SplitMix64`).
struct FieldRng(u64);

impl FieldRng {
    fn next(&mut self) -> Fp {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Fp::new(z ^ (z >> 31))
    }
    fn numbers<const N: usize>(&mut self) -> [Fp; N] {
        core::array::from_fn(|_| self.next())
    }
}

/// A number of no particular structure, in `[-1, 1]`.
fn number(k: usize) -> f64 {
    ((k as f64 + 1.0) * 0.37).sin()
}

/// `Σ k cₖ²` over the coefficients, from `k = first`.
fn weighed<T: Coef, const N: usize>(c: [T; N], first: i64) -> T {
    c.iter()
        .zip(first..)
        .fold(T::zero(), |s, (&c, k)| s + c * c * T::from_i64(k))
}

/// The functions of the checks in one PGA3D module.
macro_rules! in_pga {
    ($functions:ident, $algebra:ident) => {
        mod $functions {
            use super::*;
            use $algebra::{Line, Motor, Multivector, Plane, Point};

            /// The 26 inputs as two motors, a point and a line.
            pub fn arguments<T: Coef>(
                x: [T; 26],
            ) -> (Motor<(), T>, Motor<(), T>, Point<(), T>, Line<(), T>) {
                let of = |from: usize| core::array::from_fn(|k| x[from + k]);
                (
                    Motor::from_coeffs(of(0)),
                    Motor::from_coeffs(of(8)),
                    Point::from_coeffs(core::array::from_fn(|k| x[16 + k])),
                    Line::from_coeffs(core::array::from_fn(|k| x[20 + k])),
                )
            }

            /// A point carried and reflected: sandwiches by a motor (even, with and without
            /// `Unit`), by a line and by a plane (odd), of products.
            pub fn carried<T: Coef>(x: [T; 26]) -> Point<(), T> {
                let (m, n, p, l) = arguments(x);
                let mirror = Plane::<(), T>::from_coeffs([m.c[1], n.c[2], l.c[3], p.c[0]]);
                let q = (m * n) >> p;
                let r = Unit::new_unchecked(n.reverse() * m) >> q;
                (l >> (mirror >> r)) + (m << q)
            }

            /// A polynomial of 26 inputs through products of every operation, sandwiches and
            /// maps with open slots.
            pub fn polynomial<T: Coef>(x: [T; 26]) -> T {
                let (m, n, p, l) = arguments(x);
                let q = carried(x);
                let wide = Multivector::from(m) * Multivector::from(n);
                let joined = (p & q) ^ Plane::<(), T>::from_coeffs([x[3], x[9], x[17], x[25]]);
                let turned = l.commutator(p & q);
                // A product with an open slot, and its map applied: once per slot entry.
                let map = m * Motor::slot() * n.reverse();
                let through = map.of(m * n);
                weighed(q.c, 1)
                    + weighed(wide.c, 2)
                    + weighed(joined.c, 3)
                    + weighed(turned.c, 4)
                    + weighed(through.c, 5)
                    + (l | l).c[0] * x[0]
                    + maps(x)
            }

            /// Sandwiches of maps (a call per slot entry of the map: by a motor, by a
            /// `Unit` one, by its reverse and by a plane, which is odd), the maps composed
            /// and applied, and a map of two slots filled one after the other (a call per
            /// pair of slot entries).
            pub fn maps<T: Coef>(x: [T; 26]) -> T {
                let (m, n, p, l) = arguments(x);
                let q = Point::<(), T>::from_coeffs([l.c[0], m.c[5], n.c[6], p.c[3]]);
                let mirror = Plane::<(), T>::from_coeffs([x[2], x[11], x[19], x[24]]);
                let carry = m >> Point::slot();
                let turn = Unit::new_unchecked(n) >> carry;
                let flip = mirror >> (p & Point::slot());
                let lines = flip.of(turn);
                let both = (Motor::slot() * Motor::slot()).of(m).of(n);
                weighed(lines.of(q).c, 6) + weighed(both.c, 7) + weighed((m << carry).of(p).c, 8)
            }

            /// A chain of products of the field's motors, and the squares of the result.
            pub fn chain<T: Coef>(motors: &Field<Motor<(), T>>) -> T {
                let product = motors.sites()[1..]
                    .iter()
                    .fold(motors.site(0), |p, &m| p * m);
                weighed(product.c, 1)
            }

            /// The motors of a chain: small motions.
            pub fn motors(sites: usize) -> Field<Motor> {
                Field::from_fn(sites, |k| {
                    Motor::from_coeffs(core::array::from_fn(|q| {
                        f64::from(u8::from(q == 0)) + 0.05 * number(8 * k + q)
                    }))
                })
            }
        }
    };
}
in_pga!(plain, pga);
in_pga!(calls, pga_calls);

/// The functions of the checks in one module of CGA3D's even part.
macro_rules! in_cga {
    ($functions:ident, $algebra:ident) => {
        mod $functions {
            use super::*;
            use $algebra::{Even, Motor, Vector};

            /// A polynomial of 37 inputs: a vector carried by a product of even versors and
            /// by a motor (as `Unit`s: without the unit condition the sandwich of an even
            /// element leaves the vectors), and the products' own coefficients.
            pub fn polynomial<T: Coef>(x: [T; 37]) -> T {
                let a: Even<(), T> = Even::from_coeffs(core::array::from_fn(|k| x[k]));
                let b: Even<(), T> = Even::from_coeffs(core::array::from_fn(|k| x[16 + k]));
                let v: Vector<(), T> = Vector::from_coeffs(core::array::from_fn(|k| x[32 + k]));
                let m = Motor::from_coeffs(core::array::from_fn(|k| x[2 * k + 1]));
                let product = a * b.reverse();
                let w = (Unit::new_unchecked(product) >> v) + (Unit::new_unchecked(m) >> v);
                let between = v * w;
                // A sandwich of a map, a call per slot entry, and the map applied.
                let map = Unit::new_unchecked(m) >> (Unit::new_unchecked(a) >> Vector::slot());
                weighed(w.c, 1)
                    + weighed(product.c, 2)
                    + weighed(between.c, 3)
                    + weighed(map.of(w).c, 4)
            }
        }
    };
}
in_cga!(cga_plain, cga);
in_cga!(cga_with_calls, cga_calls);

/// Run `check` on a thread with a stack of 64 MiB: jets of 26 and 37 directions through maps
/// of maps (an 8 x 8 x 8 map of jets is 110 kB, and a debug build keeps a copy per
/// operation) are more than a test thread's 2 MB holds.
fn on_a_large_stack(check: impl FnOnce() + Send + 'static) {
    let run = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(check)
        .unwrap();
    run.join().unwrap();
}

/// Over the prime field the statement changes nothing of what the tape returns, and the
/// jets return the same: the gradient, the Jacobian and the Hessian on a step, in PGA3D.
#[test]
fn exactly_in_pga() {
    on_a_large_stack(|| {
        let mut rng = FieldRng(0x0ad7);
        for _ in 0..4 {
            let x: [Fp; 26] = rng.numbers();
            let with = tape::gradient_array(calls::polynomial, x);
            assert_eq!(with, tape::gradient_array(plain::polynomial, x));
            let forward =
                calls::polynomial(core::array::from_fn(|k| Dual::<Fp, 26>::variable(x[k], k)));
            assert_eq!(with, (forward.re, forward.du));

            // The Jacobian of the carried point, by a pullback per output.
            for seed in 0..4 {
                let row = |f: fn([Var<Fp>; 26]) -> Var<Fp>| tape::gradient_array(f, x);
                let with = row(match seed {
                    0 => |x| calls::carried(x).c[0],
                    1 => |x| calls::carried(x).c[1],
                    2 => |x| calls::carried(x).c[2],
                    _ => |x| calls::carried(x).c[3],
                });
                let without = row(match seed {
                    0 => |x| plain::carried(x).c[0],
                    1 => |x| plain::carried(x).c[1],
                    2 => |x| plain::carried(x).c[2],
                    _ => |x| plain::carried(x).c[3],
                });
                assert_eq!(with, without);
            }

            // Second derivatives: the adjoints run on jets inside the sweep.
            let step: [Fp; 26] = rng.numbers();
            let lifted: [Dual<Fp, 1>; 26] = core::array::from_fn(|k| Dual::new(x[k], [step[k]]));
            assert_eq!(
                tape::gradient_array(calls::polynomial, lifted),
                tape::gradient_array(plain::polynomial, lifted)
            );
        }
    });
}

/// The same in the even part of CGA3D, whose metric is not diagonal.
#[test]
fn exactly_in_cga() {
    on_a_large_stack(|| {
        let mut rng = FieldRng(0xc6a3);
        for _ in 0..4 {
            let x: [Fp; 37] = rng.numbers();
            let with = tape::gradient_array(cga_with_calls::polynomial, x);
            assert_eq!(with, tape::gradient_array(cga_plain::polynomial, x));
            let forward = cga_with_calls::polynomial(core::array::from_fn(|k| {
                Dual::<Fp, 37>::variable(x[k], k)
            }));
            assert_eq!(with, (forward.re, forward.du));
        }
    });
}

/// The 26 inputs in `f64`, the two motors unit: a rotor of unit norm (a Pythagorean quadruple
/// over its length) times a translator. `carried` takes a sandwich by their product as a
/// `Unit`, which `check-units` holds to `u ~u = 1` for floats, for jets and on the tape. Over
/// the prime field nothing is checked and the inputs are any numbers: the kernel is a
/// polynomial there, unit or not.
fn float_inputs() -> [f64; 26] {
    use pga::{Motor, Rotor, Translator};
    let mut x: [f64; 26] = core::array::from_fn(|k| 0.3 * number(k) + 0.1);
    let turns = [
        [1.0, 2.0, 2.0, 4.0].map(|c| c / 5.0),
        [2.0, 4.0, 5.0, 6.0].map(|c| c / 9.0),
    ];
    for (k, turn) in turns.into_iter().enumerate() {
        let at = 8 * k;
        let shift = Translator::<(), f64>::from_coeffs([1.0, x[at + 4], x[at + 5], x[at + 6]]);
        let motor: Motor = Rotor::<(), f64>::from_coeffs(turn) * shift;
        x[at..at + 8].copy_from_slice(&motor.c);
    }
    x
}

/// In `f64`: the value's bits are the kernel's own, the gradients agree within the rounding
/// of their sums, and the types that do not record compute what they computed.
#[test]
fn in_floats() {
    // Jets of 26 directions under the kernels' unit checks (the feature `check-units`) are
    // more than a debug build's 2 MB test thread holds on Windows and macOS.
    let run = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let x = float_inputs();
            let (value, with) = tape::gradient_array(calls::polynomial, x);
            let (plain_value, without) = tape::gradient_array(plain::polynomial, x);
            assert_eq!(value, plain_value);
            assert_eq!(value, calls::polynomial(x));
            assert_eq!(value, plain::polynomial(x));
            let size = without.iter().fold(0.0f64, |s, g| s.max(g.abs()));
            for (a, b) in with.iter().zip(without) {
                assert!((a - b).abs() <= 1e-13 * size, "{a} against {b}");
            }
            // Jets do not record: the same code in both modules.
            assert_eq!(
                jet::gradient_array(calls::polynomial::<Dual<f64, 26>>, x),
                jet::gradient_array(plain::polynomial::<Dual<f64, 26>>, x)
            );
            // A jet under the tape: the Hessian on a step, by either module.
            let lifted: [Dual<f64, 1>; 26] =
                core::array::from_fn(|k| Dual::new(x[k], [number(k + 40)]));
            let (v, with) = tape::gradient_array(calls::polynomial, lifted);
            let (_, without) = tape::gradient_array(plain::polynomial, lifted);
            assert_eq!(v.re, value);
            for (a, b) in with.iter().zip(without) {
                assert!((a.re - b.re).abs() <= 1e-13 * size);
                assert!((a.du[0] - b.du[0]).abs() <= 1e-11 * size);
            }
        })
        .unwrap();
    run.join().unwrap();
}

/// The maps alone: every operation of `maps` on the inputs is inside a call, so the tape
/// holds the outputs of the calls and the sums of the squares, and the same gradient.
#[test]
fn the_maps_are_calls() {
    let x = float_inputs();
    let (value, without) = tape::gradient_array(plain::maps, x);
    let recorded = tape::usage::<f64>();
    let (with_value, with) = tape::gradient_array(calls::maps, x);
    let called = tape::usage::<f64>();
    assert_eq!(value, with_value);
    assert_eq!(value, plain::maps(x));
    let size = without.iter().fold(0.0f64, |s, g| s.max(g.abs()));
    for (a, b) in with.iter().zip(without) {
        assert!((a - b).abs() <= 1e-13 * size, "{a} against {b}");
    }
    println!("maps: {recorded:?} recorded, {called:?} as calls");
    assert!(
        3 * called.operations < recorded.operations,
        "{called:?} against {recorded:?}"
    );
}

/// A chain of a hundred motor products: 88 operations a product without the statement, the
/// entries of one call with it, and the same gradient.
#[test]
fn the_tape_is_shorter() {
    let (x, y) = (plain::motors(100), calls::motors(100));
    let (value, without) = field::gradient(plain::chain, &x);
    let recorded = tape::usage::<f64>();
    let (with_value, with) = field::gradient(calls::chain, &y);
    let called = tape::usage::<f64>();
    assert_eq!(value, with_value);
    let size = without
        .sites()
        .iter()
        .flat_map(|g| g.c[0])
        .fold(0.0f64, |s, g| s.max(g.abs()));
    for (a, b) in with.sites().iter().zip(without.sites()) {
        for (a, b) in a.c[0].iter().zip(b.c[0]) {
            assert!((a - b).abs() <= 1e-13 * size, "{a} against {b}");
        }
    }
    // 99 products: 48 multiplications and 40 additions each, against 8 outputs and a call.
    assert_eq!(recorded.operations - called.operations, 99 * (88 - 9));
    // In bytes 4.2 times fewer: the calls keep their inputs' values and numbers beside the
    // entries.
    assert!(
        4 * called.bytes < recorded.bytes,
        "{called:?} against {recorded:?}"
    );
}
