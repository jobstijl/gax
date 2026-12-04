//! What numga takes from scipy: the minimizer of the implicit time step (numga calls scipy's
//! L-BFGS-B in coordinates whitened by the control-space mass; here gax's limited-memory BFGS,
//! `gax::minimize::Lbfgs`, whose first guess of the inverse curvature is the mass's inverse,
//! the same method in the original coordinates; the port's own loop became gax's), and the
//! low-discrepancy sequence of the volume samples (numga's scrambled Sobol; here a Halton
//! sequence with a seeded random shift).

use gax::field::{Field, SparseMap};
use gax::minimize::Lbfgs;
use gax_numga_examples::rng::{Draw, rng};

use super::freeform::{Antivector, Mass, Vector};

/// The pairing of a field of forces with a field of displacements: the work, summed.
pub fn work(force: &Field<Vector>, displacement: &Field<Antivector>) -> f64 {
    force
        .iter()
        .zip(displacement.iter())
        .map(|(f, d)| (f & d).s())
        .sum()
}

/// The state that minimizes `objective` (energy and forces, the forces its gradient), from
/// `initial`, at most `iterations` iterations: gax's limited-memory BFGS (`gax::minimize`),
/// whose first guess of the inverse curvature is the inverse of the positive-definite `metric`,
/// from forces back to displacements, with a backtracking line search. It stops when the energy
/// falls by less than `tolerance` relative to its size (scipy's `ftol`), or when the force
/// measured by the metric's inverse is below `tolerance` (scipy's `gtol` in the whitened
/// coordinates).
pub fn minimize_state(
    initial: &Field<Antivector>,
    objective: impl Fn(&Field<Antivector>) -> (f64, Field<Vector>),
    metric: &SparseMap<Mass>,
    iterations: usize,
    tolerance: f64,
) -> Field<Antivector> {
    // The metric as a map of displacements to themselves, through the dual that takes a force
    // to the point it pairs with, factored once.
    let to_points =
        SparseMap::from_diagonal(&(0..initial.len()).map(|_| Vector::slot().hodge()).collect());
    let lu = to_points
        .compose(metric)
        .factor()
        .expect("a positive-definite metric");
    // The minimizer takes the gradient as what it is, a form on displacements: a force's
    // pairing with them. Its guess reads a form back as the displacement that pairs as it
    // does in the Euclidean metric (the force's dual), and the factored metric scales it.
    let euclidean = Antivector::slot().hodge() & Antivector::slot();
    let minimum = Lbfgs::within(iterations, tolerance).minimize(
        |state: &Field<Antivector>| {
            let (energy, force) = objective(state);
            (energy, force.map(|f| f & Antivector::slot()))
        },
        initial.clone(),
        |_, slope| lu.solve(&slope.map(|g| euclidean.solve(g))),
    );
    minimum.state
}

/// The radical inverse of `index` in `base`: its digits mirrored about the point.
fn radical_inverse(mut index: u64, base: u64) -> f64 {
    let mut value = 0.0;
    let mut unit = 1.0 / base as f64;
    while index > 0 {
        value += (index % base) as f64 * unit;
        index /= base;
        unit /= base as f64;
    }
    value
}

/// A low-discrepancy sequence filling the unit cube: Halton's in bases 2, 3 and 5, shifted by
/// a random offset (modulo one) drawn from `seed`.
pub struct Halton {
    next: u64,
    shift: [f64; 3],
}

impl Halton {
    pub fn new(seed: u64) -> Halton {
        let mut r = rng(seed);
        Halton {
            next: 1,
            shift: [r.uniform(), r.uniform(), r.uniform()],
        }
    }

    /// The next `count` points.
    pub fn take(&mut self, count: usize) -> Vec<[f64; 3]> {
        (0..count)
            .map(|_| {
                let i = self.next;
                self.next += 1;
                let bases = [2, 3, 5];
                core::array::from_fn(|k| (radical_inverse(i, bases[k]) + self.shift[k]).fract())
            })
            .collect()
    }
}
