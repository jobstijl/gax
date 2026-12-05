//! numga's four scenarios: a fluxon and an antifluxon collide on a chain of pendula, straight
//! fluxons contract with their speed, a fluxon ring collapses, and an oblique fluxon line
//! reflects from an open boundary.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;
use gax_numga_examples::signal::linspace;

use crate::fluxon::*;
use crate::junction::{Phase, Point, Rate, Scalar, Vector, tilt, time_step, x, x_step, y, y_step};

/// The collision: the fluxons' distance from the middle and their rapidity, the steps, the
/// stride between frames, and the pendula drawn (every so many vertices, this far out).
pub const COLLISION_OFFSET: f64 = 8.0;
pub const COLLISION_RAPIDITY: f64 = 0.6;
pub const N_COLLISION_STEPS: usize = 1500;
pub const COLLISION_STRIDE: usize = 15;
pub const PENDULUM_STEP: usize = 6;
pub const PENDULUM_REACH: f64 = 12.0;
/// The narrow strip, in penetration depths, and its vertices.
pub const STRIP_LENGTH: f64 = 40.0;
pub const STRIP_HEIGHT: f64 = 0.1;
pub const N_STRIP_COLUMNS: usize = 801;
pub const N_STRIP_ROWS: usize = 3;
/// The contraction: the boosts, where the fluxons start, the step and the steps.
pub const RAPIDITIES: [f64; 5] = [0.0, 0.4, 0.8, 1.2, 1.6];
pub const STRIP_ORIGIN: f64 = -12.0;
pub const STRIP_DT: f64 = 0.02;
pub const N_STRIP_STEPS: usize = 800;
/// The collapsing ring on its square junction.
pub const SQUARE_SIDE: f64 = 24.0;
pub const N_SQUARE_SIDE: usize = 97;
pub const RING_RADIUS: f64 = 8.0;
pub const RING_DT: f64 = 0.1;
pub const N_RING_STEPS: usize = 240;
pub const RING_STRIDE: usize = 2;
/// The reflection: the wide junction, the line's tilt, offset and rapidity.
pub const JUNCTION_WIDTH: f64 = 32.0;
pub const JUNCTION_HEIGHT: f64 = 16.0;
pub const N_WIDE_COLUMNS: usize = 129;
pub const N_WIDE_ROWS: usize = 65;
pub const LINE_TILT: f64 = 0.35;
pub const LINE_OFFSET: f64 = 4.0;
pub const LINE_RAPIDITY: f64 = 0.9;
pub const LINE_DT: f64 = 0.1;
pub const N_LINE_STEPS: usize = 360;
pub const LINE_STRIDE: usize = 2;

/// A triangulated junction: its vertices at time zero, its triangles' gradients, and the
/// tension between its phases.
pub struct Junction {
    pub topology: Topology<3>,
    pub vertices: Field<Point>,
    #[cfg_attr(not(test), allow(dead_code))] // numga's check that they are positive
    pub areas: Field<Scalar>,
    pub gradients: [Field<Vector>; 3],
    pub tension: SparseMap<Scalar>,
}

/// A grid of `n_columns` by `n_rows` vertices, evenly spaced and centred at the origin, row by
/// row from the bottom (numga's `junction_grid`), with its operators.
pub fn junction_grid(n_columns: usize, n_rows: usize, width: f64, height: f64) -> Junction {
    let across = linspace(-width / 2.0, width / 2.0, n_columns);
    let up = linspace(-height / 2.0, height / 2.0, n_rows);
    let topology = Topology::<3>::grid([n_rows, n_columns]);
    let vertices = Field::from_fn(n_rows * n_columns, |v| {
        x_step() * across[v % n_columns] + y_step() * up[v / n_columns]
    });
    let (areas, gradients) = simplex_gradients(&topology, &vertices);
    Junction {
        tension: tension_operator(&topology, &areas, &gradients),
        topology,
        vertices,
        areas,
        gradients,
    }
}

/// A fluxon and an antifluxon approach each other along a narrow strip of `n_columns` columns:
/// the pivots of the pendula drawn (vertices of the middle row), and their phases at every
/// frame.
pub fn pendulum_collision(n_columns: usize) -> (Field<Point>, Vec<Field<Phase>>) {
    let strip = junction_grid(n_columns, N_STRIP_ROWS, STRIP_LENGTH, STRIP_HEIGHT);
    let offset = x_step() * COLLISION_OFFSET;
    let pair = |event: Point| {
        fluxon_turn(event + offset, COLLISION_RAPIDITY, 1.0)
            * fluxon_turn(event - offset, -COLLISION_RAPIDITY, -1.0)
    };
    let later = time_step() * STRIP_DT;
    let (phases, rates) = launched(pair, &strip.vertices, later, STRIP_DT);
    let middle = strip
        .vertices
        .iter()
        .enumerate()
        .filter(|(_, v)| (y() & *v).s().abs() < 1e-9 && (x() & *v).s().abs() <= PENDULUM_REACH);
    let pendula: Vec<usize> = middle.map(|(i, _)| i).step_by(PENDULUM_STEP).collect();
    let sampled =
        |field: &Field<Phase>| -> Field<Phase> { pendula.iter().map(|&i| field.site(i)).collect() };
    let frames = phase_frames(
        &strip.tension,
        phases,
        rates,
        STRIP_DT,
        N_COLLISION_STEPS,
        COLLISION_STRIDE,
    );
    let pivots = pendula.iter().map(|&i| strip.vertices.site(i)).collect();
    (pivots, frames.iter().map(sampled).collect())
}

/// A straight fluxon at each of [`RAPIDITIES`], run for `n_steps`: its speed, and the squared
/// field strength on the strip's triangles at the start and at the end.
pub fn lorentz_contraction(
    n_columns: usize,
    n_steps: usize,
) -> [(f64, Field<Scalar>, Field<Scalar>); 5] {
    let strip = junction_grid(n_columns, N_STRIP_ROWS, STRIP_LENGTH, STRIP_HEIGHT);
    let shifted = strip.vertices.map(|v| v - x_step() * STRIP_ORIGIN);
    let later = time_step() * STRIP_DT;
    RAPIDITIES.map(|rapidity| {
        let fluxon = |event: Point| fluxon_turn(event, rapidity, 1.0);
        let (phases, rates) = launched(fluxon, &shifted, later, STRIP_DT);
        let snapshots = phase_frames(&strip.tension, phases, rates, STRIP_DT, n_steps, n_steps);
        let strengths =
            |phases: &Field<Phase>| field_strengths(&strip.topology, &strip.gradients, phases);
        let (first, last) = (&snapshots[0], &snapshots[snapshots.len() - 1]);
        (rapidity.tanh(), strengths(first), strengths(last))
    })
}

/// A circular fluxon loop at rest on a square junction of `n_side` vertices a side: the
/// junction, and the tunnelling current at every frame as the line's tension shrinks the loop.
pub fn collapsing_ring(n_side: usize) -> (Junction, Vec<Field<Rate>>) {
    let square = junction_grid(n_side, n_side, SQUARE_SIDE, SQUARE_SIDE);
    let phases = square
        .vertices
        .map(|v| kink_turn(v.antinorm() - RING_RADIUS) >> crate::junction::a());
    let at_rest = Field::zeros(phases.len());
    let frames = phase_frames(
        &square.tension,
        phases,
        at_rest,
        RING_DT,
        N_RING_STEPS,
        RING_STRIDE,
    );
    let currents = frames.iter().map(|phases| phases.map(tunnelling));
    let currents = currents.collect();
    (square, currents)
}

/// An oblique fluxon line launched toward the open boundary of a wide junction: the junction,
/// and the tunnelling current at every frame. A turn of the junction's plane tilts the line,
/// and the boost in [`fluxon_turn`] launches it.
pub fn edge_reflection(n_columns: usize, n_rows: usize) -> (Junction, Vec<Field<Rate>>) {
    let wide = junction_grid(n_columns, n_rows, JUNCTION_WIDTH, JUNCTION_HEIGHT);
    let tilt = tilt(LINE_TILT);
    let shifted = wide.vertices.map(|v| v - x_step() * LINE_OFFSET);
    let line = |event: Point| fluxon_turn(tilt >> event, LINE_RAPIDITY, 1.0);
    let later = time_step() * LINE_DT;
    let (phases, rates) = launched(line, &shifted, later, LINE_DT);
    let frames = phase_frames(
        &wide.tension,
        phases,
        rates,
        LINE_DT,
        N_LINE_STEPS,
        LINE_STRIDE,
    );
    let currents = frames.iter().map(|phases| phases.map(tunnelling));
    let currents = currents.collect();
    (wide, currents)
}
