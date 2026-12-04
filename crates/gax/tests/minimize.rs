//! The minimizer of ADR-069 (`gax::minimize`): against scipy's L-BFGS-B where it ends
//! (`fixtures/scipy_lbfgs.txt`, written by `docs/research/experiments/scipy_lbfgs.py`),
//! against the iteration of numga's freeform port step for step, and what it does when a
//! curvature pair is not positive and when the line search fails.
#![cfg(feature = "vga3d")]

use gax::field::{self, Field, gradient_of_sum};
use gax::minimize::{FormOn, Lbfgs, Stop, Variable, by_coefficients};
use gax::vga3d::Vector;
use gax::{Extensor, Real, jet};

/// One problem of the fixture: scipy's start, where it ended, and the value there.
struct Fixture {
    start: Vec<f64>,
    state: Vec<f64>,
    value: f64,
    solve: Option<Vec<f64>>,
}

fn fixture(name: &str) -> Fixture {
    let text = include_str!("fixtures/scipy_lbfgs.txt");
    let mut lines = text
        .lines()
        .skip_while(|line| *line != format!("problem {name}"))
        .skip(1)
        .take_while(|line| !line.starts_with("problem "));
    let row = |key: &str| -> Option<Vec<f64>> {
        let line = lines.clone().find(|line| line.starts_with(key))?;
        Some(
            line[key.len()..]
                .split_whitespace()
                .map(|v| v.parse().expect("a number"))
                .collect(),
        )
    };
    let fixture = Fixture {
        start: row("start ").expect("start"),
        state: row("state ").expect("state"),
        value: row("value ").expect("value")[0],
        solve: row("solve "),
    };
    assert!(lines.next().is_some());
    fixture
}

/// A field of vectors with the coefficients `c`, three per site.
fn vectors(c: &[f64]) -> Field<Vector> {
    Field::from_fn(c.len() / 3, |s| {
        Vector::new(c[3 * s], c[3 * s + 1], c[3 * s + 2])
    })
}

fn coefficients<T: Real>(x: &Field<Vector<(), T>>) -> Vec<T> {
    x.iter().flat_map(|v| v.c).collect()
}

fn farthest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    // A NaN stays the distance (`f64::max` would drop it).
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(
            0.0,
            |worst, d| if d.is_nan() || d > worst { d } else { worst },
        )
}

/// scipy's tolerances in the fixture.
fn tight() -> Lbfgs<f64> {
    Lbfgs {
        ftol: 1e-14,
        gtol: 1e-9,
        ..Lbfgs::default()
    }
}

/// `Σ d x² / 2 + c Σ (xᵢ₊₁ − xᵢ)² / 2 − b · x` on the coefficients of a field.
fn quadratic<T: Real>(x: &Field<Vector<(), T>>) -> T {
    let c = coefficients(x);
    let own = c.iter().enumerate().fold(T::zero(), |e, (i, &v)| {
        let (d, b) = (1.0 + i as f64, (1.0 + i as f64).sin());
        e + T::from_f64(0.5 * d) * v * v - T::from_f64(b) * v
    });
    c.windows(2).fold(own, |e, w| {
        let step = w[1] - w[0];
        e + T::from_f64(1.5) * step * step
    })
}

/// Rosenbrock's chained valley on the coefficients of a field.
fn valley<T: Real>(x: &Field<Vector<(), T>>) -> T {
    coefficients(x).windows(2).fold(T::zero(), |e, w| {
        let (a, b) = (T::one() - w[0], w[1] - w[0] * w[0]);
        e + a * a + T::from_f64(100.0) * b * b
    })
}

/// A quadratic form's minimum is a linear solve: reached to the tolerance, by the tape's
/// gradient of the whole field, and equal to scipy's.
#[test]
fn a_quadratic_form() {
    let scipy = fixture("quadratic");
    let found = tight().minimize(
        |x| field::gradient(quadratic, x),
        vectors(&scipy.start),
        by_coefficients,
    );
    assert!(
        matches!(found.stop, Stop::Gradient | Stop::Decrease),
        "{:?}",
        found.stop
    );
    let solve = scipy.solve.expect("the solve");
    let state = coefficients(&found.state);
    assert!(farthest(&state, &solve) < 1e-8, "{state:?}");
    assert!(farthest(&state, &scipy.state) < 1e-6);
    assert!((found.value - scipy.value).abs() < 1e-12 * scipy.value.abs().max(1.0));
    // Twelve variables, a memory of ten: a few dozen steps, not hundreds.
    assert!(found.iterations < 60, "{}", found.iterations);
    assert!(found.evaluations > found.iterations);
}

/// A narrow curved valley, by forward jets site by site: scipy's minimum, all ones.
#[test]
fn a_narrow_curved_valley() {
    let scipy = fixture("valley");
    let found = tight().minimize(
        |x| field::gradient_forward(valley, x),
        vectors(&scipy.start),
        by_coefficients,
    );
    assert!(
        matches!(found.stop, Stop::Gradient | Stop::Decrease),
        "{:?}",
        found.stop
    );
    let state = coefficients(&found.state);
    assert!(farthest(&state, &scipy.state) < 1e-6, "{state:?}");
    assert!(farthest(&state, &[1.0; 6]) < 1e-6);
    assert!(found.value < 1e-14 && scipy.value < 1e-14);
    assert!(found.iterations < 200, "{}", found.iterations);
}

const BEADS: usize = 6;
const LEFT: Vector = Vector::new(0.0, 0.0, 0.0);
const RIGHT: Vector = Vector::new(0.5, 0.1, 0.0);

fn spring<T: Real>(a: Vector<(), T>, b: Vector<(), T>) -> T {
    let stretch = (b - a).norm() - T::from_f64(0.08);
    stretch * stretch * T::from_f64(1e3 / (2.0 * 0.08))
}

fn held<T: Real>(a: Vector<(), T>, anchor: Vector) -> T {
    (a - anchor.map_coefs(T::from_f64)).norm_squared() * T::from_f64(500.0)
}

fn lift<T: Real>(a: Vector<(), T>) -> T {
    a.e3() * T::from_f64(0.981)
}

/// The chain's energy and its gradient, assembled term by term (ADR-067).
fn chain(x: &Field<Vector>) -> (f64, Field<FormOn<Vector>>) {
    let springs: Vec<[usize; 2]> = (0..BEADS - 1).map(|i| [i, i + 1]).collect();
    let beads: Vec<[usize; 1]> = (0..BEADS).map(|i| [i]).collect();
    let anchors = [LEFT, RIGHT];
    let (stretch, pull) = gradient_of_sum(&springs, |_, [a, b]| spring(a, b), x);
    let (hold, back) = gradient_of_sum(&[[0], [BEADS - 1]], |t, [a]| held(a, anchors[t]), x);
    let (height, weight) = gradient_of_sum(&beads, |_, [a]| lift(a), x);
    (stretch + hold + height, &(&pull + &back) + &weight)
}

/// A hanging chain, its gradient assembled from its springs: scipy's minimum.
#[test]
fn a_hanging_chain() {
    let scipy = fixture("chain");
    let found = tight().minimize(chain, vectors(&scipy.start), by_coefficients);
    assert!(
        !matches!(found.stop, Stop::Iterations | Stop::NotDownhill),
        "{:?}",
        found.stop
    );
    let state = coefficients(&found.state);
    assert!(farthest(&state, &scipy.state) < 1e-6, "{state:?}");
    assert!((found.value - scipy.value).abs() < 1e-10 * scipy.value.abs().max(1.0));
    // The gradient returned is the one at the state returned.
    assert_eq!(chain(&found.state).1, found.gradient);
}

/// The minimizer of numga's freeform port as it stood before it moved into gax
/// (`examples/numga`, `mechanics_freeform/numerics.rs`, `minimize_state`), on coefficient
/// arrays: the states after every accepted step.
fn freeform_reference(
    initial: &[f64],
    objective: impl Fn(&[f64]) -> (f64, Vec<f64>),
    inverse: impl Fn(&[f64]) -> Vec<f64>,
    iterations: usize,
    tolerance: f64,
) -> Vec<Vec<f64>> {
    struct Pair {
        step: Vec<f64>,
        change: Vec<f64>,
        curvature: f64,
    }
    let work = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let axpy = |a: &[f64], b: &[f64], t: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(a, b)| a + b * t).collect()
    };
    let mut states = Vec::new();
    let mut state = initial.to_vec();
    let (mut energy, mut force) = objective(&state);
    let mut memory: Vec<Pair> = Vec::new();
    for _ in 0..iterations {
        let whitened = inverse(&force);
        if work(&force, &whitened).max(0.0) <= tolerance * tolerance {
            break;
        }
        let mut q = force.clone();
        let mut alphas = Vec::with_capacity(memory.len());
        for pair in memory.iter().rev() {
            let alpha = work(&q, &pair.step) / pair.curvature;
            q = axpy(&q, &pair.change, -alpha);
            alphas.push(alpha);
        }
        let scale = memory.last().map_or(1.0, |pair| {
            pair.curvature / work(&pair.change, &inverse(&pair.change))
        });
        let mut r: Vec<f64> = inverse(&q).iter().map(|v| v * scale).collect();
        for (pair, alpha) in memory.iter().zip(alphas.iter().rev()) {
            let beta = work(&pair.change, &r) / pair.curvature;
            r = axpy(&r, &pair.step, alpha - beta);
        }
        let direction: Vec<f64> = r.iter().map(|v| -v).collect();
        let slope = work(&force, &direction);
        if slope >= 0.0 {
            memory.clear();
            continue;
        }
        let mut length = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let trial = axpy(&state, &direction, length);
            let (e, f) = objective(&trial);
            if e.is_finite() && e <= energy + 1e-4 * length * slope {
                accepted = Some((trial, e, f));
                break;
            }
            length /= 2.0;
        }
        let Some((trial, e, f)) = accepted else {
            break;
        };
        let step = axpy(&trial, &state, -1.0);
        let change = axpy(&f, &force, -1.0);
        let curvature = work(&change, &step);
        let fall = (energy - e) / energy.abs().max(e.abs()).max(1.0);
        (state, energy, force) = (trial, e, f);
        states.push(state.clone());
        if curvature > 0.0 {
            if memory.len() == 10 {
                memory.remove(0);
            }
            memory.push(Pair {
                step,
                change,
                curvature,
            });
        }
        if fall <= tolerance {
            break;
        }
    }
    states
}

/// The iteration is freeform's, step for step: on the chain, with a mass per bead as the
/// metric (freeform's first guess is its mass's inverse), every accepted state is the
/// reference's to rounding, and there are as many.
#[test]
fn freeform_step_for_step() {
    let start = fixture("chain").start;
    let mass = |i: usize| 0.5 + 0.25 * (i / 3) as f64;
    for (iterations, tolerance) in [(30, 1e-7), (200, 1e-12), (4, 1e-7)] {
        let reference = freeform_reference(
            &start,
            |c| {
                let (e, g) = chain(&vectors(c));
                (e, g.iter().flat_map(|form| form.c[0]).collect())
            },
            |force| force.iter().enumerate().map(|(i, f)| f / mass(i)).collect(),
            iterations,
            tolerance,
        );
        let mut states = Vec::new();
        let found = Lbfgs::within(iterations, tolerance).minimize_watched(
            chain,
            vectors(&start),
            |x: &Field<Vector>, force: &Field<FormOn<Vector>>| {
                Field::from_fn(x.len(), |s| {
                    let f = force.site(s).c[0];
                    Vector::new(
                        f[0] / mass(3 * s),
                        f[1] / mass(3 * s + 1),
                        f[2] / mass(3 * s + 2),
                    )
                })
            },
            |_, x, _| states.push(coefficients(x)),
        );
        assert_eq!(states.len(), reference.len(), "{iterations} {tolerance}");
        assert_eq!(found.iterations, states.len());
        assert!(states.len() > 3);
        for (k, (ours, theirs)) in states.iter().zip(&reference).enumerate() {
            let apart = farthest(ours, theirs);
            assert!(apart < 1e-9, "step {k}: {apart:e} apart");
        }
        assert_eq!(coefficients(&found.state), *states.last().expect("a step"));
    }
}

/// A double well, `Σ (x² − 1)²`, started where it curves down: the first pairs have a
/// curvature that is not positive. They are not remembered, the steps stand, and the
/// iteration reaches a minimum.
#[test]
fn a_curvature_pair_that_is_not_positive() {
    fn wells<T: Real>(p: Vector<(), T>) -> T {
        p.c.iter().fold(T::zero(), |e, &x| {
            let w = x * x - T::one();
            e + w * w
        })
    }
    // A cautious first guess: the first steps stay where the function curves down.
    let found = Lbfgs::default().minimize(
        |p| jet::gradient(wells, *p),
        Vector::new(0.2, 0.3, -0.1),
        |x, g| by_coefficients(x, g) * 0.1,
    );
    assert!(found.skipped >= 1, "{}", found.skipped);
    assert!(
        matches!(found.stop, Stop::Gradient | Stop::Decrease),
        "{:?}",
        found.stop
    );
    assert!(found.state.c.iter().all(|x| (x.abs() - 1.0).abs() < 1e-4));
    assert!(found.value < 1e-8);
    // Convex from the start, nothing is skipped.
    let convex = Lbfgs::default().minimize(
        |p| jet::gradient(wells, *p),
        Vector::new(1.2, 0.9, -1.1),
        by_coefficients,
    );
    assert_eq!(convex.skipped, 0);
}

/// A line search that finds no decrease ends the minimization where it stood: here the
/// gradient has the wrong sign, so every step goes uphill.
#[test]
fn a_line_search_that_fails() {
    let start = Vector::new(0.5, -0.25, 1.0);
    let found = Lbfgs::default().minimize(
        |p: &Vector| {
            let (e, g) = jet::gradient(|p: Vector<(), _>| p.norm_squared(), *p);
            (e, -g)
        },
        start,
        by_coefficients,
    );
    assert_eq!(found.stop, Stop::LineSearch);
    assert_eq!((found.iterations, found.evaluations), (0, 1 + 40));
    assert_eq!(found.state, start);
    assert_eq!(found.value, start.norm_squared());
}

/// A step out of the function's domain (a value that is not finite) is halved until it is
/// back inside.
#[test]
fn a_wall_is_backed_away_from() {
    fn walled<T: Real>(p: Vector<(), T>) -> T {
        p.c.iter().fold(T::zero(), |e, &x| {
            let off = x - T::from_f64(0.5);
            e - (T::one() - x * x).ln() + off * off
        })
    }
    let found = Lbfgs::default().minimize(
        |p| jet::gradient(walled, *p),
        Vector::<(), f64>::new(-0.9, 0.0, 0.9),
        by_coefficients,
    );
    assert!(
        matches!(found.stop, Stop::Gradient | Stop::Decrease),
        "{:?}",
        found.stop
    );
    assert!(found.value.is_finite());
    assert!(found.evaluations > found.iterations + 1); // some steps were halved
    let slope = found.gradient.c[0];
    assert!(slope.iter().all(|g| g.abs() < 1e-4), "{slope:?}");
}

/// The other ways to stop: at a minimum already, out of iterations, and a first guess that
/// is not positive.
#[test]
fn the_other_stops() {
    let bowl = |p: &Vector| jet::gradient(|p: Vector<(), _>| p.norm_squared(), *p);
    let rest = Lbfgs::default().minimize(bowl, Vector::new(0.0, 0.0, 0.0), by_coefficients);
    assert_eq!(
        (rest.stop, rest.iterations, rest.evaluations),
        (Stop::Gradient, 0, 1)
    );

    let short = Lbfgs {
        iterations: 3,
        ..tight()
    };
    let start = vectors(&fixture("valley").start);
    let cut = short.minimize(
        |x| field::gradient_forward(valley, x),
        start,
        by_coefficients,
    );
    assert_eq!((cut.stop, cut.iterations), (Stop::Iterations, 3));

    let uphill = Lbfgs::default().minimize(bowl, Vector::new(1.0, 2.0, 3.0), |x, g| {
        -by_coefficients(x, g)
    });
    assert_eq!((uphill.stop, uphill.iterations), (Stop::NotDownhill, 0));
}

/// In `f32`, to its own precision.
#[test]
fn single_precision() {
    fn bowl<T: Real>(p: Vector<(), T>) -> T {
        let off = p - Vector::new(1.0, -2.0, 0.5).map_coefs(T::from_f64);
        off.norm_squared() + off.e1() * off.e2()
    }
    let found = Lbfgs::<f32>::default().minimize(
        |p| jet::gradient(bowl, *p),
        Vector::<(), f32>::new(0.0, 0.0, 0.0),
        by_coefficients,
    );
    assert!(!matches!(found.stop, Stop::Iterations | Stop::NotDownhill));
    assert!((found.state - Vector::new(1.0, -2.0, 0.5)).norm() < 1e-3);
}

/// A state of two kinds, a point in space and a loose angle: `Variable` for a type of the
/// caller's own, its form the pair of the parts' forms.
#[derive(Clone, Debug, PartialEq)]
struct Rig {
    at: Vector,
    turn: f64,
}

impl Variable for Rig {
    type Coef = f64;
    type Form = (FormOn<Vector>, f64);
    fn coefficients(&self, out: &mut Vec<f64>) {
        out.extend(self.at.c);
        out.push(self.turn);
    }
    fn with_coefficients(&self, c: &[f64]) -> Self {
        Rig {
            at: Vector::new(c[0], c[1], c[2]),
            turn: c[3],
        }
    }
    fn form_coefficients(form: &Self::Form, out: &mut Vec<f64>) {
        out.extend(form.0.c[0]);
        out.push(form.1);
    }
    fn form_with_coefficients(&self, c: &[f64]) -> Self::Form {
        (Extensor::from_coeffs([[c[0], c[1], c[2]]]), c[3])
    }
}

#[test]
fn a_state_of_the_callers_own() {
    let target = Vector::new(0.3, -0.4, 1.2);
    let found = Lbfgs::default().minimize(
        |rig: &Rig| {
            let (e, g) = jet::gradient(
                |p: Vector<(), _>| (p - target.map_coefs(Into::into)).norm_squared(),
                rig.at,
            );
            let off = rig.turn.cos() - 0.5;
            (e + off * off, (g, -2.0 * off * rig.turn.sin()))
        },
        Rig {
            at: Vector::new(0.0, 0.0, 0.0),
            turn: 0.8,
        },
        by_coefficients,
    );
    assert!((found.state.at - target).norm() < 1e-5);
    assert!((found.state.turn.cos() - 0.5).abs() < 1e-5);
}
