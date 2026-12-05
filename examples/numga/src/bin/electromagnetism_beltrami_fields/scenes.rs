//! numga's scene: a solid torus of 16 slices of 8 around the tube, its Beltrami modes, and a
//! mix of five relaxing towards the Taylor state.

use super::beltrami::*;
use gax::field::{Field, SparseMap};

pub const MAJOR_RADIUS: f64 = 1.0;
pub const MINOR_RADIUS: f64 = 0.42;
pub const N_MAJOR: usize = 16;
pub const N_MINOR: usize = 8;
/// The modes drawn (numga's negative indices: from the last), the modes mixed and their
/// weights, the frames and the relaxation's span.
pub const SHOWN: [isize; 2] = [-1, -4];
pub const SELECTED: [isize; 5] = [-1, -2, -4, -8, 3];
pub const INITIAL_WEIGHTS: [f64; 5] = [0.45, 0.70, 0.85, 0.85, 0.45];
pub const FRAMES: usize = 46;
pub const RELAXATION_TIME: f64 = 0.025;

/// numga's index into a list, negative from the end.
pub fn at(index: isize, len: usize) -> usize {
    if index < 0 {
        (len as isize + index) as usize
    } else {
        index as usize
    }
}

/// A relaxation: the modes mixed, their eigenvalues, and the amplitudes of each frame.
pub type Relaxation = (Vec<Field<Scalar>>, Vec<f64>, Vec<Vec<f64>>);

/// The torus cavity: its operators, the flux-preserving subspace, the inverse eigenvalues, the
/// modes on the edges, and the gradient directions' count.
pub struct Cavity {
    pub operators: Operators,
    #[cfg_attr(not(test), allow(dead_code))] // the tests check the subspace and the count
    pub free: SparseMap<ScalarMap>,
    pub mu: Vec<f64>,
    pub modes: Vec<Field<Scalar>>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub null: usize,
}

impl Cavity {
    /// The scenario's cavity.
    pub fn new() -> Self {
        Cavity::of(N_MAJOR, N_MINOR)
    }

    /// The cavity of `n_major` slices of `n_minor` around the tube.
    pub fn of(n_major: usize, n_minor: usize) -> Self {
        let (mesh, vertices) = solid_torus(MAJOR_RADIUS, MINOR_RADIUS, n_major, n_minor);
        let free = flux_preserving(&mesh, n_major, n_minor);
        let operators = Operators::new(&mesh, &vertices);
        let (mu, free_modes, null) =
            coexact_helicity_eigh(&free, &operators.stiffness, &operators.helicity);
        let modes = free_modes.iter().map(|m| free.of(m)).collect();
        Cavity {
            operators,
            free,
            mu,
            modes,
            null,
        }
    }

    /// The scenario's selected modes, their eigenvalues `1 / μ`, and the amplitudes of each
    /// frame.
    pub fn relaxation(&self) -> Relaxation {
        self.relaxation_of(&SELECTED, &INITIAL_WEIGHTS, RELAXATION_TIME, FRAMES)
    }

    /// The modes `selected`, their eigenvalues `1 / μ`, and their amplitudes from `weights` at
    /// `frames` even times up to `span`.
    pub fn relaxation_of(
        &self,
        selected: &[isize],
        weights: &[f64],
        span: f64,
        frames: usize,
    ) -> Relaxation {
        let picked: Vec<usize> = selected.iter().map(|&k| at(k, self.mu.len())).collect();
        let modes = picked.iter().map(|&k| self.modes[k].clone()).collect();
        let eigenvalues: Vec<f64> = picked.iter().map(|&k| 1.0 / self.mu[k]).collect();
        let times: Vec<f64> = (0..frames)
            .map(|k| span * k as f64 / (frames - 1) as f64)
            .collect();
        let states = selective_decay(weights, &eigenvalues, &times);
        (modes, eigenvalues, states)
    }
}
