//! Minimizing a scalar function of a value or of a field (ADR-069): limited-memory BFGS.
//!
//! The function is given with its gradient, `objective(&x) -> (value, gradient)`, and the two
//! are kept apart as they are everywhere in gax: the state and a step are values (of a kind
//! `A`, or a field of them), and the gradient is the linear form on steps, `Scalar <- (A,)`
//! (a field of forms), which is what [`jet::gradient`](crate::jet::gradient),
//! [`tape::gradient`](crate::tape::gradient) and
//! [`field::gradient_of_sum`](crate::field::gradient_of_sum) return. A form does not point
//! anywhere: turning the gradient into a step takes a metric. That is the third argument,
//! `inverse`: a positive-definite map from forms to steps, the first guess of the inverse
//! curvature (a mass's inverse, a stiffness's, or [`by_coefficients`] for want of anything
//! better). The remembered pairs of steps and gradient changes correct it as the iteration
//! goes.
//!
//! ```
//! use gax::minimize::{by_coefficients, Lbfgs, Stop};
//! use gax::vga3d::Vector;
//! use gax::{jet, Real};
//!
//! // A narrow curved valley (Rosenbrock's, with a bowl along the third axis).
//! fn valley<T: Real>(p: Vector<(), T>) -> T {
//!     let (x, y, z) = (p.e1(), p.e2(), p.e3());
//!     let (a, b) = (T::one() - x, y - x * x);
//!     a * a + T::from_f64(100.0) * b * b + z * z
//! }
//! let found = Lbfgs::default().minimize(
//!     |p| jet::gradient(valley, *p),
//!     Vector::new(-1.2, 1.0, 0.5),
//!     by_coefficients,
//! );
//! assert_eq!(found.stop, Stop::Decrease);
//! assert!((found.state - Vector::new(1.0, 1.0, 0.0)).norm() < 1e-4);
//! ```
//!
//! The coefficients are `f32` or `f64` (any [`Real`] that is ordered): the iteration
//! branches on its values, so lanes, [`Fp`](crate::fp::Fp) and the tracer's symbols are not
//! its numbers.

extern crate std;

use crate::coef::Real;
use crate::field::Field;
use crate::kind::{Extensor, Kind};
use core::cmp::Ordering;
use std::vec::Vec;

/// The linear form `Scalar <- (A,)` on the values of `X`'s kind `A`: the gradient of a
/// scalar function of `X`.
pub type FormOn<X> = <<<X as Extensor>::Kind as Kind>::Scalar as Kind>::Mv<
    (<X as Extensor>::Kind,),
    <X as Extensor>::Coef,
>;

/// What a minimizer varies: a value of a kind, a field of values, or a state of your own
/// with these four functions. A state and a step have the same type; [`Form`](Self::Form)
/// is the type of the linear forms on steps, a gradient's. The coefficients of a form are
/// in the order of the state's, so that a form applied to a step is the sum of the products
/// of their coefficients.
pub trait Variable: Clone {
    /// The numbers: `f32` or `f64`.
    type Coef: Real + PartialOrd;
    /// The linear forms on steps.
    type Form: Clone;
    /// Append the coefficients to `out`, in a fixed order.
    fn coefficients(&self, out: &mut Vec<Self::Coef>);
    /// The state of this one's shape with the coefficients `c`.
    #[must_use]
    fn with_coefficients(&self, c: &[Self::Coef]) -> Self;
    /// Append a form's coefficients to `out`, in the order of the state's.
    fn form_coefficients(form: &Self::Form, out: &mut Vec<Self::Coef>);
    /// The form on states of this one's shape with the coefficients `c`.
    fn form_with_coefficients(&self, c: &[Self::Coef]) -> Self::Form;
}

impl<X> Variable for X
where
    X: Extensor<Slots = ()> + Clone,
    X::Coef: Real + PartialOrd,
    FormOn<X>: Clone,
{
    type Coef = X::Coef;
    type Form = FormOn<X>;
    #[inline]
    fn coefficients(&self, out: &mut Vec<X::Coef>) {
        out.extend_from_slice(self.coeffs().as_ref());
    }
    #[inline]
    fn with_coefficients(&self, c: &[X::Coef]) -> Self {
        X::from_coeffs(<X::Kind as Kind>::arr_from_fn(|i| c[i]))
    }
    #[inline]
    fn form_coefficients(form: &FormOn<X>, out: &mut Vec<X::Coef>) {
        out.extend_from_slice(form.coeffs().as_ref()[0].as_ref());
    }
    #[inline]
    fn form_with_coefficients(&self, c: &[X::Coef]) -> FormOn<X> {
        Extensor::from_coeffs(<<X::Kind as Kind>::Scalar as Kind>::arr_from_fn(|_| {
            <X::Kind as Kind>::arr_from_fn(|i| c[i])
        }))
    }
}

impl<X> Variable for Field<X>
where
    X: Extensor<Slots = ()> + Clone,
    X::Coef: Real + PartialOrd,
    FormOn<X>: Clone,
{
    type Coef = X::Coef;
    type Form = Field<FormOn<X>>;
    fn coefficients(&self, out: &mut Vec<X::Coef>) {
        for site in self.iter() {
            out.extend_from_slice(site.coeffs().as_ref());
        }
    }
    fn with_coefficients(&self, c: &[X::Coef]) -> Self {
        let size = <X::Kind as Kind>::N;
        Field::from_fn(self.len(), |s| {
            X::from_coeffs(<X::Kind as Kind>::arr_from_fn(|q| c[s * size + q]))
        })
    }
    fn form_coefficients(form: &Self::Form, out: &mut Vec<X::Coef>) {
        for site in form.iter() {
            out.extend_from_slice(site.coeffs().as_ref()[0].as_ref());
        }
    }
    fn form_with_coefficients(&self, c: &[X::Coef]) -> Self::Form {
        let size = <X::Kind as Kind>::N;
        Field::from_fn(self.len(), |s| {
            Extensor::from_coeffs(<<X::Kind as Kind>::Scalar as Kind>::arr_from_fn(|_| {
                <X::Kind as Kind>::arr_from_fn(|q| c[s * size + q])
            }))
        })
    }
}

/// The step whose coefficients are the form's: the unit metric on the coefficients, as a
/// first guess of the inverse curvature for a function that comes with no metric of its own.
/// It depends on the basis, and on the scale of each coefficient: a minimizer started from
/// it is plain L-BFGS on the coefficients, as scipy's is.
///
/// It needs a state for the shape, so it is the function to pass, not to call:
/// `Lbfgs::default().minimize(objective, initial, by_coefficients)`.
pub fn by_coefficients<S: Variable>(shape: &S, form: &S::Form) -> S {
    let mut c = Vec::new();
    S::form_coefficients(form, &mut c);
    shape.with_coefficients(&c)
}

/// Why a minimization ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The gradient is below `gtol`, measured by the inverse-curvature guess:
    /// `√(g(M⁻¹ g)) <= gtol`.
    Gradient,
    /// The last step lowered the value by no more than `ftol` relative to its size:
    /// `(f − f') / max(|f|, |f'|, 1) <= ftol` (scipy's rule).
    Decrease,
    /// The iterations ran out.
    Iterations,
    /// The line search found no step with a sufficient decrease in `halvings` halvings:
    /// the gradient is wrong, the function is not finite along the step, or its changes
    /// are below the rounding of its value. The state is the last one accepted.
    LineSearch,
    /// The inverse-curvature guess is not positive on the gradient (`g(M⁻¹ g) < 0`, or a
    /// direction from the guess alone that is not downhill): the guess is not
    /// positive-definite, or the gradient is NaN.
    NotDownhill,
}

/// A minimizer's result: where it stopped, and why.
#[derive(Clone, Debug)]
pub struct Minimum<S: Variable> {
    /// The state reached.
    pub state: S,
    /// The function there.
    pub value: S::Coef,
    /// Its gradient there.
    pub gradient: S::Form,
    /// The steps taken.
    pub iterations: usize,
    /// The calls of the objective.
    pub evaluations: usize,
    /// The steps whose pair was not remembered, its curvature not being positive.
    pub skipped: usize,
    /// Why it stopped.
    pub stop: Stop,
}

/// Limited-memory BFGS with a backtracking line search: the settings. The defaults are
/// scipy's for `L-BFGS-B` where it has the same setting.
///
/// One iteration: the direction is the inverse-curvature guess applied to the gradient,
/// corrected by the remembered pairs (the two-loop recursion, the guess scaled by the last
/// pair's curvature); the step along it starts at full length and is halved until the value
/// falls by `decrease` times the slope (Armijo's condition); the step and the change of the
/// gradient are remembered if their pairing is positive.
///
/// * A pair whose curvature `Δg(Δx)` is not positive is not remembered: the memory keeps
///   only pairs that keep the estimate positive-definite, and the step itself stands.
/// * A direction that is not downhill (possible only through remembered pairs in rounding)
///   empties the memory, and the next iteration starts from the guess alone.
/// * A line search that fails ends the minimization ([`Stop::LineSearch`]), at the last
///   accepted state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lbfgs<T> {
    /// The pairs remembered (scipy's `maxcor`, 10).
    pub memory: usize,
    /// The iterations at most (scipy's `maxiter`, 15 000).
    pub iterations: usize,
    /// The relative decrease of the value below which it stops (scipy's `ftol`, `2.2e-9`;
    /// `64 ε` where that is larger: `7.6e-6` in `f32`).
    pub ftol: T,
    /// The size of the gradient below which it stops (scipy's `gtol`, `1e-5`), measured by
    /// the inverse-curvature guess.
    pub gtol: T,
    /// The sufficient decrease of the line search (`1e-4`).
    pub decrease: T,
    /// The halvings of a step at most (40).
    pub halvings: usize,
}

impl<T: Real> Default for Lbfgs<T> {
    fn default() -> Self {
        Lbfgs {
            memory: 10,
            iterations: 15_000,
            ftol: T::from_f64(1e7 * f64::EPSILON).max(T::from_f64(64.0) * T::epsilon()),
            gtol: T::from_f64(1e-5),
            decrease: T::from_f64(1e-4),
            halvings: 40,
        }
    }
}

/// A remembered step and the change of the gradient along it, and their pairing.
struct Pair<T> {
    step: Vec<T>,
    change: Vec<T>,
    curvature: T,
}

/// A form applied to a step: the sum of the products of their coefficients.
#[inline]
fn pairing<T: Real>(form: &[T], step: &[T]) -> T {
    form.iter()
        .zip(step)
        .fold(T::zero(), |sum, (&g, &s)| g.mul_add(s, sum))
}

/// `a + t b`, coefficient by coefficient.
#[inline]
fn along<T: Real>(a: &[T], b: &[T], t: T) -> Vec<T> {
    a.iter().zip(b).map(|(&a, &b)| b.mul_add(t, a)).collect()
}

/// `a > b`; false when either is NaN.
#[inline]
fn above<T: PartialOrd + Copy>(a: T, b: T) -> bool {
    a.partial_cmp(&b) == Some(Ordering::Greater)
}

/// Neither an infinity nor a NaN.
#[inline]
fn finite<T: Real + PartialOrd>(x: T) -> bool {
    above(T::from_f64(f64::INFINITY), x.abs())
}

/// The two-loop recursion: the direction of steepest ascent by the estimate of the inverse
/// curvature, which is the guess `raise` (from a form's coefficients to a step's), scaled by
/// the last pair's curvature and corrected by the remembered pairs.
fn two_loop<T: Real>(
    memory: &[Pair<T>],
    gradient: &[T],
    mut raise: impl FnMut(&[T]) -> Vec<T>,
) -> Vec<T> {
    let mut q = gradient.to_vec();
    let mut alphas = Vec::with_capacity(memory.len());
    for pair in memory.iter().rev() {
        let alpha = pairing(&q, &pair.step) / pair.curvature;
        q = along(&q, &pair.change, -alpha);
        alphas.push(alpha);
    }
    let mut r = raise(&q);
    if let Some(pair) = memory.last() {
        let scale = pair.curvature / pairing(&pair.change, &raise(&pair.change));
        for c in &mut r {
            *c = *c * scale;
        }
    }
    for (pair, &alpha) in memory.iter().zip(alphas.iter().rev()) {
        let beta = pairing(&pair.change, &r) / pair.curvature;
        r = along(&r, &pair.step, alpha - beta);
    }
    r
}

impl<T: Real + PartialOrd> Lbfgs<T> {
    /// These settings with `iterations` at most and both tolerances `tolerance` (as numga's
    /// freeform calls scipy).
    #[must_use]
    pub fn within(iterations: usize, tolerance: T) -> Self {
        Lbfgs {
            iterations,
            ftol: tolerance,
            gtol: tolerance,
            ..Self::default()
        }
    }

    /// Minimize `objective` from `initial`. `objective(&x)` returns the value and the
    /// gradient (a form); `inverse(&x, &form)` is the first guess of the inverse curvature,
    /// a positive-definite map from forms to steps ([`by_coefficients`], or a metric's
    /// solve).
    pub fn minimize<S: Variable<Coef = T>>(
        &self,
        objective: impl FnMut(&S) -> (T, S::Form),
        initial: S,
        inverse: impl FnMut(&S, &S::Form) -> S,
    ) -> Minimum<S> {
        self.minimize_watched(objective, initial, inverse, |_, _, _| {})
    }

    /// [`minimize`](Self::minimize), with `watch(iteration, &state, value)` called after
    /// every accepted step.
    pub fn minimize_watched<S: Variable<Coef = T>>(
        &self,
        mut objective: impl FnMut(&S) -> (T, S::Form),
        initial: S,
        mut inverse: impl FnMut(&S, &S::Form) -> S,
        mut watch: impl FnMut(usize, &S, T),
    ) -> Minimum<S> {
        let flat = |form: &S::Form| {
            let mut c = Vec::new();
            S::form_coefficients(form, &mut c);
            c
        };
        let mut state = initial;
        let mut x = Vec::new();
        state.coefficients(&mut x);
        let (mut value, mut gradient) = objective(&state);
        let mut g = flat(&gradient);
        let mut evaluations = 1;
        let mut memory: Vec<Pair<T>> = Vec::new();
        // The guess applied to the form with coefficients `c`, as coefficients of a step.
        let mut raise = |state: &S, c: &[T]| {
            let mut step = Vec::with_capacity(c.len());
            inverse(state, &state.form_with_coefficients(c)).coefficients(&mut step);
            step
        };
        let (mut iterations, mut attempts, mut skipped) = (0, 0, 0);
        let stop = loop {
            if attempts == self.iterations {
                break Stop::Iterations;
            }
            attempts += 1;
            let whitened = raise(&state, &g);
            let size = pairing(&g, &whitened);
            // Not above the tolerance: a NaN ends it too.
            if !above(size, self.gtol * self.gtol) {
                // A guess that is negative on the gradient is no metric.
                break if size >= T::zero() {
                    Stop::Gradient
                } else {
                    Stop::NotDownhill
                };
            }
            let r = two_loop(&memory, &g, |c| raise(&state, c));
            let slope = -pairing(&g, &r);
            // Not below zero: a NaN ends it too.
            if !above(T::zero(), slope) {
                if memory.is_empty() {
                    break Stop::NotDownhill;
                }
                memory.clear();
                continue;
            }
            let mut length = T::one();
            let mut accepted = None;
            for _ in 0..self.halvings {
                let at = along(&x, &r, -length);
                let trial = state.with_coefficients(&at);
                let (e, f) = objective(&trial);
                evaluations += 1;
                if finite(e) && e <= value + self.decrease * length * slope {
                    accepted = Some((at, trial, e, f));
                    break;
                }
                length = length * T::from_ratio(1, 2);
            }
            let Some((at, trial, e, f)) = accepted else {
                break Stop::LineSearch;
            };
            let after = flat(&f);
            let step = along(&at, &x, -T::one());
            let change = along(&after, &g, -T::one());
            let curvature = pairing(&change, &step);
            let fall = (value - e) / value.abs().max(e.abs()).max(T::one());
            (state, x, value, gradient, g) = (trial, at, e, f, after);
            iterations += 1;
            if !above(curvature, T::zero()) {
                skipped += 1;
            } else if self.memory > 0 {
                if memory.len() == self.memory {
                    memory.remove(0);
                }
                memory.push(Pair {
                    step,
                    change,
                    curvature,
                });
            }
            watch(iterations, &state, value);
            if fall <= self.ftol {
                break Stop::Decrease;
            }
        };
        Minimum {
            state,
            value,
            gradient,
            iterations,
            evaluations,
            skipped,
            stop,
        }
    }
}
