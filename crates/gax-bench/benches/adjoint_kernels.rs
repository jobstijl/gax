//! Adjoint kernels (`adjoint kernels;`, docs/design.md ADR-070, an experiment): what the
//! tape's gradient costs when a product, a sandwich or a map applied is one entry of the tape
//! and its adjoint is generated code, against the tape that records every multiplication.
//! Hypothesis H6 of Phase 16, and the timings of docs/performance.md, "Adjoint kernels".
//!
//! PGA3D and the even part of CGA3D are declared twice in this binary, without the
//! statement (`tape`) and with it (`calls`), and every function is written once for both:
//!
//! * **A misfit of cameras** (`benches/derivatives.rs`'s, numga's `geometry/camera_fit`), of
//!   6 and of 48 parameters: an exponential, a join, a meet, sandwiches of maps and of
//!   values, a map applied and a division per point. The sandwiches, the maps applied and
//!   the larger products are calls; the exponential, the division and the distances are not.
//! * **A chain of a thousand motor products**, 8 000 inputs, in PGA3D (8 coefficients, 48
//!   multiplications a product) and in CGA3D's even part (16 coefficients, 256): every
//!   operation but the last sum is inside a call.
//!
//! The rows: `value` in `f64`, `tape` and `calls` the gradient. The three are timed in turn,
//! round after round, in three repeats; a repeat starts when the 1-minute load is under 1.5
//! (it waits up to ten minutes and prints the load it started at). The tape's size is
//! printed once per function.
//!
//! `RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench adjoint_kernels`.

use gax::field::{self, Field};
use gax::tape::{self, Var};
use gax::{Coef, Real};
use std::hint::black_box;
use std::time::{Duration, Instant};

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

/// A number of no particular structure, in `[-1, 1]`.
fn number(k: usize) -> f64 {
    ((k as f64 + 1.0) * 0.37).sin()
}

/// `Σ cₖ²` over the coefficients.
fn squares<T: Coef, const N: usize>(c: [T; N]) -> T {
    c.iter().fold(T::zero(), |s, &c| s + c * c)
}

/// The functions in one PGA3D module.
macro_rules! in_pga {
    ($functions:ident, $algebra:ident) => {
        mod $functions {
            use super::*;
            use $algebra::{Line, Motor, Plane, Point};

            /// The world the cameras see: thirty points about the origin.
            pub fn world() -> Vec<Point> {
                (0..30)
                    .map(|k| Point::new(number(3 * k), number(3 * k + 1), number(3 * k + 2), 1.0))
                    .collect()
            }

            /// Where camera `j` stands when its parameters are zero.
            pub fn rig(j: usize) -> Line {
                let s = j as f64 * 0.1;
                Line::new(0.1 + s, -0.2, 0.15 - s, -0.3, 0.1 + s, -2.5)
            }

            /// The images of the world seen from the rig `generator.exp()`, on its screen
            /// `z = 1`: a join, a meet, two sandwiches and a division by the weight per point.
            pub fn image<T: Real>(generator: Line<(), T>, world: &[Point]) -> Vec<Point<(), T>> {
                let c = T::from_f64;
                let origin = Point::new(c(0.0), c(0.0), c(0.0), c(1.0));
                let screen = Plane::new(c(0.0), c(0.0), c(1.0), c(-1.0));
                let camera = (origin & Point::slot()) ^ screen;
                let rig = generator.exp();
                let moved = rig >> camera.of(rig << Point::slot());
                world
                    .iter()
                    .map(|w| {
                        let seen = rig << moved.of(w.map_coefs(T::from_f64));
                        seen.gp(seen.e123().recip())
                    })
                    .collect()
            }

            /// The misfit of `N.div_ceil(6)` cameras as a function of `N` loose parameters,
            /// the first coefficients of their generators in order: the mean squared
            /// distance of the images from those observed.
            pub fn misfit<T: Real, const N: usize>(
                parameters: [T; N],
                world: &[Point],
                observed: &[Vec<Point>],
            ) -> T {
                let c = T::from_f64;
                let mut sum = c(0.0);
                for (j, seen) in observed.iter().enumerate() {
                    let base = rig(j).map_coefs(c);
                    let moved = Line::from_coeffs(core::array::from_fn(|q| {
                        parameters.get(6 * j + q).copied().unwrap_or(c(0.0))
                    }));
                    let images = image(base + moved, world);
                    sum = images.iter().zip(seen).fold(sum, |sum, (a, o)| {
                        let d = (*a - o.map_coefs(c)).c;
                        sum + d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                    });
                }
                sum / c((30 * observed.len()) as f64)
            }

            /// What the cameras observe.
            pub fn observed(cameras: usize) -> Vec<Vec<Point>> {
                let world = world();
                (0..cameras)
                    .map(|j| {
                        image(
                            rig(j) + Line::new(0.02, 0.01, -0.03, 0.02, -0.01, 0.03),
                            &world,
                        )
                    })
                    .collect()
            }

            /// The motors of a chain: small motions.
            pub fn motors(sites: usize) -> Field<Motor> {
                Field::from_fn(sites, |k| {
                    Motor::from_coeffs(core::array::from_fn(|q| {
                        f64::from(u8::from(q == 0)) + 0.02 * number(8 * k + q)
                    }))
                })
            }

            /// The squares of the product of the field's motors, in order.
            pub fn chain<T: Coef>(motors: &Field<Motor<(), T>>) -> T {
                let product = motors.sites()[1..]
                    .iter()
                    .fold(motors.site(0), |p, &m| p * m);
                squares(product.c)
            }
        }
    };
}
in_pga!(plain, pga);
in_pga!(calls, pga_calls);

/// The functions in one module of CGA3D's even part.
macro_rules! in_cga {
    ($functions:ident, $algebra:ident) => {
        mod $functions {
            use super::*;
            use $algebra::Even;

            /// The even versors of a chain: near one.
            pub fn versors(sites: usize) -> Field<Even> {
                Field::from_fn(sites, |k| {
                    Even::from_coeffs(core::array::from_fn(|q| {
                        f64::from(u8::from(q == 0)) + 0.01 * number(16 * k + q)
                    }))
                })
            }

            /// The squares of the product of the field's versors, in order.
            pub fn chain<T: Coef>(versors: &Field<Even<(), T>>) -> T {
                let product = versors.sites()[1..]
                    .iter()
                    .fold(versors.site(0), |p, &m| p * m);
                squares(product.c)
            }
        }
    };
}
in_cga!(cga_plain, cga);
in_cga!(cga_with_calls, cga_calls);

/// What the tape held after the gradient that ran last.
fn report(what: &str) {
    let used = tape::usage::<f64>();
    println!(
        "{what}: the tape records {} operations, {} bytes",
        used.operations, used.bytes
    );
}

/// A function of the table: its name, and the three that are timed in turn (the value, the
/// gradient on the tape, the gradient with calls).
type Row = (String, [Box<dyn FnMut()>; 3]);

/// The cameras' row for `N` parameters.
fn cameras_of<const N: usize>() -> Row {
    let (world, seen) = (plain::world(), plain::observed(N.div_ceil(6)));
    let (world_calls, seen_calls) = (calls::world(), calls::observed(N.div_ceil(6)));
    let at: [f64; N] = core::array::from_fn(|k| 0.05 * number(k + 7));
    let without = tape::gradient_array(|p: [Var<f64>; N]| plain::misfit(p, &world, &seen), at);
    report(&format!("cameras/tape/{N}"));
    let with = tape::gradient_array(
        |p: [Var<f64>; N]| calls::misfit(p, &world_calls, &seen_calls),
        at,
    );
    report(&format!("cameras/calls/{N}"));
    assert_eq!(with.0.to_bits(), without.0.to_bits());
    for (a, b) in with.1.iter().zip(without.1) {
        assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
    }
    let (value_world, value_seen) = (world.clone(), seen.clone());
    (
        format!("cameras/{N}"),
        [
            Box::new(move || {
                black_box(plain::misfit(black_box(at), &value_world, &value_seen));
            }),
            Box::new(move || {
                black_box(tape::gradient_array(
                    |p: [Var<f64>; N]| plain::misfit(p, &world, &seen),
                    black_box(at),
                ));
            }),
            Box::new(move || {
                black_box(tape::gradient_array(
                    |p: [Var<f64>; N]| calls::misfit(p, &world_calls, &seen_calls),
                    black_box(at),
                ));
            }),
        ],
    )
}

/// The rows of the chains of a thousand products.
fn chains() -> [Row; 2] {
    const SITES: usize = 1000;
    let (x, y) = (plain::motors(SITES), calls::motors(SITES));
    let without = field::gradient(plain::chain, &x);
    report("motors/tape/1000");
    let with = field::gradient(calls::chain, &y);
    report("motors/calls/1000");
    assert_eq!(with.0.to_bits(), without.0.to_bits());
    let value = x.clone();
    let motors: Row = (
        format!("motors/{SITES}"),
        [
            Box::new(move || {
                black_box(plain::chain(black_box(&value)));
            }),
            Box::new(move || {
                black_box(field::gradient(plain::chain, black_box(&x)));
            }),
            Box::new(move || {
                black_box(field::gradient(calls::chain, black_box(&y)));
            }),
        ],
    );

    let (x, y) = (cga_plain::versors(SITES), cga_with_calls::versors(SITES));
    let without = field::gradient(cga_plain::chain, &x);
    report("even/tape/1000");
    let with = field::gradient(cga_with_calls::chain, &y);
    report("even/calls/1000");
    assert_eq!(with.0.to_bits(), without.0.to_bits());
    let value = x.clone();
    let even: Row = (
        format!("even/{SITES}"),
        [
            Box::new(move || {
                black_box(cga_plain::chain(black_box(&value)));
            }),
            Box::new(move || {
                black_box(field::gradient(cga_plain::chain, black_box(&x)));
            }),
            Box::new(move || {
                black_box(field::gradient(cga_with_calls::chain, black_box(&y)));
            }),
        ],
    );
    [motors, even]
}

/// The 1-minute load of the machine; not a number where `/proc/loadavg` does not exist.
fn load() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
        .unwrap_or(f64::NAN)
}

/// Wait until the 1-minute load is under 1.5, ten minutes at most: the load at the end.
fn quiet() -> f64 {
    let started = Instant::now();
    loop {
        let now = load();
        if now.is_nan() || now < 1.5 || started.elapsed() > Duration::from_secs(600) {
            return now;
        }
        std::thread::sleep(Duration::from_secs(5));
    }
}

/// The seconds a call of `f` takes, over `calls` of them.
fn sample(calls: u64, f: &mut dyn FnMut()) -> f64 {
    let started = Instant::now();
    for _ in 0..calls {
        f();
    }
    started.elapsed().as_secs_f64() / calls as f64
}

/// How many calls of `f` take 20 ms.
fn calls_of(f: &mut dyn FnMut()) -> u64 {
    let mut calls = 1;
    loop {
        let each = sample(calls, f);
        if each * calls as f64 >= 0.01 {
            return ((0.02 / each) as u64).max(1);
        }
        calls *= 4;
    }
}

/// The median of the samples.
fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// The middle of three, with the smallest and the largest.
fn spread(mut of: [f64; 3]) -> String {
    of.sort_by(f64::total_cmp);
    format!("{:.3e} ({:.3e} to {:.3e})", of[1], of[0], of[2])
}

fn main() {
    /// The rounds of a repeat: the value, the tape and the calls timed in turn in each.
    const ROUNDS: usize = 50;
    // `cargo bench` passes `--bench`; anything else (a test run of the targets) runs every
    // function once and measures nothing.
    let measured = std::env::args().any(|a| a == "--bench");
    let [motors, even] = chains();
    let mut rows = vec![cameras_of::<6>(), cameras_of::<48>(), motors, even];
    if !measured {
        for (_, row) in &mut rows {
            row.iter_mut().for_each(|f| f());
        }
        return;
    }
    // Per function, per repeat: the value, the tape and the calls, in seconds.
    let mut times = vec![[[0.0f64; 3]; 3]; rows.len()];
    for repeat in 0..3 {
        let before = quiet();
        for (at, (name, row)) in rows.iter_mut().enumerate() {
            let calls: Vec<u64> = row.iter_mut().map(|f| calls_of(f)).collect();
            let mut samples = [const { Vec::new() }; 3];
            for _ in 0..ROUNDS {
                for (k, f) in row.iter_mut().enumerate() {
                    samples[k].push(sample(calls[k], f));
                }
            }
            let [value, on_tape, with_calls] = samples.map(median);
            times[at][repeat] = [value, on_tape, with_calls];
            println!(
                "repeat {repeat} {name}: value {value:.3e} s, tape {on_tape:.3e} s, calls {with_calls:.3e} s, tape / calls {:.3}",
                on_tape / with_calls
            );
        }
        println!(
            "repeat {repeat}: the 1-minute load was {before} at its start and {} at its end",
            load()
        );
    }
    for ((name, _), of) in rows.iter().zip(&times) {
        let column = |k: usize| spread(of.map(|t| t[k]));
        println!(
            "{name}: value {} s, tape {} s, calls {} s, tape / calls {}, tape / value {}, calls / value {}",
            column(0),
            column(1),
            column(2),
            spread(of.map(|t| t[1] / t[2])),
            spread(of.map(|t| t[1] / t[0])),
            spread(of.map(|t| t[2] / t[0])),
        );
    }
}
