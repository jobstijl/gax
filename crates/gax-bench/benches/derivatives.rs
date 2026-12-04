//! Derivatives of many inputs (Phase 15, docs/design.md ADR-066 to ADR-068): what a gradient
//! costs against its function, by the number of inputs and by the method. Hypotheses H2 to H4
//! of Phase 15, and the timings of docs/performance.md, "Derivatives of many inputs".
//!
//! The rows: the value in `f64`; `forward`, jets carrying one derivative per input
//! (`gax::jet`, and `gax::field::gradient_forward` and `hessian_forward` on the chain);
//! `assembled`, the sum of local terms differentiated term by term
//! (`gax::field::gradient_of_sum`, `hessian_of_sum`); `tape`, reverse mode (`gax::tape`, and
//! `gax::field::gradient`, `hvp` and `hessian` on the chain), with its Hessian on a step
//! forward over reverse (`tape_hvp`) and reverse over forward (`tape_hvp_jets`, jets inside
//! the tape), and the whole Hessian by such columns (`tape_hessian`).
//!
//! Two functions, each with every method in this one binary:
//!
//! * **A misfit of cameras** (numga's `geometry/camera_fit`, several cameras): the images of
//!   thirty points seen by cameras whose rigs are exponentials of bivectors, against observed
//!   images. Its inputs are the first `N` coefficients of the cameras' generators, six per
//!   camera, for `N` of 1, 3, 6, 12, 24 and 48: a deep function of a few inputs.
//! * **A chain** (numga's `mechanics/hanging_chain`, in space): beads on stiff springs under
//!   their weight, a field of 8, 32, 128 and 512 sites: a sum of local terms over many inputs.
//!
//! `RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench derivatives`.
#![allow(missing_docs)] // `criterion_group!` generates an undocumented function

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use gax::Real;
use gax::field::{Field, gradient_of_sum, hessian_of_sum, hessian_of_sum_by_columns};
use gax::jet::{Dual, gradient_array};
use gax::pga3d::{Line, Plane, Point};
use gax::tape::{self, Var};
use gax::vga3d::Vector;
use std::hint::black_box;
use std::time::Duration;

/// A number of no particular structure, in `[-1, 1]`.
fn number(k: usize) -> f64 {
    ((k as f64 + 1.0) * 0.37).sin()
}

/// The world the cameras see: thirty points about the origin.
fn world() -> Vec<Point> {
    (0..30)
        .map(|k| Point::xyz(number(3 * k), number(3 * k + 1), number(3 * k + 2)))
        .collect()
}

/// Where camera `j` stands when its parameters are zero.
fn rig(j: usize) -> Line {
    let s = j as f64 * 0.1;
    Line::new(0.1 + s, -0.2, 0.15 - s, -0.3, 0.1 + s, -2.5)
}

/// The images of the world seen from the rig `generator.exp()`, on its screen `z = 1`
/// (`camera_fit`'s `image`): a join, a meet, two sandwiches and a unitization per point.
fn image<T: Real>(generator: Line<(), T>, world: &[Point]) -> Vec<Point<(), T>> {
    let c = T::from_f64;
    let origin = Point::xyz(c(0.0), c(0.0), c(0.0));
    let screen = Plane::new(c(0.0), c(0.0), c(1.0), c(-1.0));
    let camera = (origin & Point::slot()) ^ screen;
    let rig = generator.exp();
    let moved = rig >> camera.of(rig << Point::slot());
    world
        .iter()
        .map(|w| (rig << moved.of(w.map_coefs(T::from_f64))).unitized())
        .collect()
}

/// The misfit of `N.div_ceil(6)` cameras as a function of `N` loose parameters, the first
/// coefficients of their generators in order (the others stay where [`rig`] puts them): the
/// mean squared distance of the images from those observed.
fn misfit<T: Real, const N: usize>(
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
            sum + (*a - o.map_coefs(c)).ideal_norm_squared()
        });
    }
    sum / c((30 * observed.len()) as f64)
}

/// The cameras' rows for `N` parameters: the value in `f64`, and the forward gradient on
/// `Dual<f64, N>`.
fn cameras_of<const N: usize>(c: &mut Criterion) {
    let world = world();
    let cameras = N.div_ceil(6);
    let observed: Vec<Vec<Point>> = (0..cameras)
        .map(|j| {
            image(
                rig(j) + Line::new(0.02, 0.01, -0.03, 0.02, -0.01, 0.03),
                &world,
            )
        })
        .collect();
    let at: [f64; N] = core::array::from_fn(|k| 0.05 * number(k + 7));
    tape::gradient_array(|p: [Var<f64>; N]| misfit(p, &world, &observed), at);
    let used = tape::usage::<f64>();
    eprintln!(
        "cameras/{N}: the tape records {} operations, {} bytes",
        used.operations, used.bytes
    );
    let mut group = c.benchmark_group("cameras");
    group.bench_function(BenchmarkId::new("value", N), |b| {
        b.iter(|| misfit(black_box(at), &world, &observed));
    });
    group.bench_function(BenchmarkId::new("forward", N), |b| {
        b.iter(|| {
            gradient_array(
                |p: [Dual<f64, N>; N]| misfit(p, &world, &observed),
                black_box(at),
            )
        });
    });
    group.bench_function(BenchmarkId::new("tape", N), |b| {
        b.iter(|| {
            tape::gradient_array(
                |p: [Var<f64>; N]| misfit(p, &world, &observed),
                black_box(at),
            )
        });
    });
    group.finish();
}

/// One camera as a function of its generator, a kind of six coefficients: the gradient and
/// the second derivatives in both modes.
fn camera(c: &mut Criterion) {
    fn one<T: Real>(generator: Line<(), T>, world: &[Point], observed: &[Point]) -> T {
        let c = T::from_f64;
        let images = image(generator, world);
        let sum = images.iter().zip(observed).fold(c(0.0), |sum, (a, o)| {
            sum + (*a - o.map_coefs(c)).ideal_norm_squared()
        });
        sum / c(30.0)
    }
    let world = world();
    let observed = image(
        rig(0) + Line::new(0.02, 0.01, -0.03, 0.02, -0.01, 0.03),
        &world,
    );
    let (at, step) = (rig(0), Line::new(0.3, -0.1, 0.2, 0.1, 0.4, -0.2));
    let mut group = c.benchmark_group("camera");
    group.bench_function("value", |b| {
        b.iter(|| one(black_box(at), &world, &observed));
    });
    group.bench_function("forward", |b| {
        b.iter(|| gax::jet::gradient(|g| one(g, &world, &observed), black_box(at)));
    });
    group.bench_function("tape", |b| {
        b.iter(|| tape::gradient(|g| one(g, &world, &observed), black_box(at)));
    });
    group.bench_function("forward_hessian", |b| {
        b.iter(|| gax::jet::hessian(|g| one(g, &world, &observed), black_box(at)));
    });
    group.bench_function("tape_hvp", |b| {
        b.iter(|| tape::hvp(|g| one(g, &world, &observed), black_box(at), step));
    });
    group.bench_function("tape_hvp_jets", |b| {
        b.iter(|| {
            tape::gradient(
                |g: Line<(), Var<f64>>| {
                    let lifted = Line::from_coeffs(core::array::from_fn(|i| {
                        Dual::<Var<f64>, 1>::new(g.c[i], [Var::from(step.c[i])])
                    }));
                    one(lifted, &world, &observed).du[0]
                },
                black_box(at),
            )
        });
    });
    group.finish();
}

fn cameras(c: &mut Criterion) {
    cameras_of::<1>(c);
    cameras_of::<3>(c);
    cameras_of::<6>(c);
    cameras_of::<12>(c);
    cameras_of::<24>(c);
    cameras_of::<48>(c);
}

/// A spring's force per unit of strain, its rest length and a bead's weight.
const STIFFNESS: f64 = 1e3;
const REST: f64 = 0.08;
const WEIGHT: f64 = 0.981;

/// One spring's stretch energy, `k / (2 l) (|b - a| - l)²`.
fn spring<T: Real>(a: Vector<(), T>, b: Vector<(), T>) -> T {
    let stretch = (b - a).norm() - T::from_f64(REST);
    stretch * stretch * T::from_f64(STIFFNESS / (2.0 * REST))
}

/// The work of a bead's weight, with its sign in the energy: its height times its weight.
fn lift<T: Real>(a: Vector<(), T>) -> T {
    a.e3() * T::from_f64(WEIGHT)
}

/// The chain's energy: every spring's stretch energy and every bead's height times its weight.
fn energy<T: Real>(beads: &Field<Vector<(), T>>) -> T {
    let springs = beads
        .sites()
        .windows(2)
        .fold(T::zero(), |e, w| e + spring(w[0], w[1]));
    beads.iter().fold(springs, |e, b| e + lift(b))
}

/// A chain of `n` beads along a sagging arc, every spring stretched.
fn chain(n: usize) -> Field<Vector> {
    Field::from_fn(n, |i| {
        let t = i as f64 / n as f64;
        Vector::new(
            0.1 * i as f64,
            0.01 * number(i),
            -0.4 * (core::f64::consts::PI * t).sin(),
        )
    })
}

/// The chain's terms: its springs, each of two beads, and its beads, each alone.
fn terms(n: usize) -> (Vec<[usize; 2]>, Vec<[usize; 1]>) {
    (
        (0..n - 1).map(|i| [i, i + 1]).collect(),
        (0..n).map(|i| [i]).collect(),
    )
}

fn chains(c: &mut Criterion) {
    let mut group = c.benchmark_group("chain");
    for n in [8usize, 32, 128, 512] {
        let beads = chain(n);
        let step = Field::from_fn(n, |i| Vector::new(number(i), number(2 * i), number(3 * i)));
        let (springs, weights) = terms(n);
        gax::field::gradient(energy, &beads);
        let used = tape::usage::<f64>();
        eprintln!(
            "chain/{n}: the tape records {} operations, {} bytes",
            used.operations, used.bytes
        );
        group.bench_function(BenchmarkId::new("energy", n), |b| {
            b.iter(|| energy(black_box(&beads)));
        });
        group.bench_function(BenchmarkId::new("forward_gradient", n), |b| {
            b.iter(|| gax::field::gradient_forward(energy, black_box(&beads)));
        });
        group.bench_function(BenchmarkId::new("assembled_gradient", n), |b| {
            b.iter(|| {
                let beads = black_box(&beads);
                let (e, g) = gradient_of_sum(&springs, |_, [a, b]| spring(a, b), beads);
                let (w, h) = gradient_of_sum(&weights, |_, [a]| lift(a), beads);
                (e + w, &g + &h)
            });
        });
        group.bench_function(BenchmarkId::new("assembled_hessian", n), |b| {
            b.iter(|| {
                let beads = black_box(&beads);
                let (e, g, k) = hessian_of_sum(&springs, |_, [a, b]| spring(a, b), beads);
                let (w, h) = gradient_of_sum(&weights, |_, [a]| lift(a), beads);
                (e + w, &g + &h, k)
            });
        });
        group.bench_function(BenchmarkId::new("assembled_hessian_columns", n), |b| {
            b.iter(|| {
                let beads = black_box(&beads);
                hessian_of_sum_by_columns(&springs, |_, [a, b]| spring(a, b), beads)
            });
        });
        group.bench_function(BenchmarkId::new("tape_gradient", n), |b| {
            b.iter(|| gax::field::gradient(energy, black_box(&beads)));
        });
        group.bench_function(BenchmarkId::new("tape_hvp", n), |b| {
            b.iter(|| gax::field::hvp(energy, black_box(&beads), &step));
        });
    }
    group.finish();
    // The general Hessians: forward, `n (n + 1) / 2` evaluations on jets of jets, seconds at
    // 512 sites; on the tape, a sweep per coefficient of the field. A few samples.
    let mut group = c.benchmark_group("chain");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(3));
    for n in [8usize, 32, 128, 512] {
        let beads = chain(n);
        group.bench_function(BenchmarkId::new("tape_hessian", n), |b| {
            b.iter(|| gax::field::hessian(energy, black_box(&beads)));
        });
        group.bench_function(BenchmarkId::new("forward_hessian", n), |b| {
            b.iter(|| gax::field::hessian_forward(energy, black_box(&beads)));
        });
    }
    group.finish();
}

criterion_group!(benches, cameras, camera, chains);
criterion_main!(benches);
