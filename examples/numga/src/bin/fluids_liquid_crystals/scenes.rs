//! The scenarios (numga's `scenarios.py`): the film, the pair of opposite half-charge
//! defects with a turn imprinted beside one, and the crowded film of random plane waves. No
//! drawing.

use gax::field::Field;
use gax_numga_examples::rng::{self, Draw};
use gax_numga_examples::shapes;
use gax_numga_examples::signal::linspace;

use crate::nematic::{
    Film, Order, Plane, Point, Scalar, Turn, Wave, alignment, defect_pair, disordered_alignment,
    turned_by, x_axis, xy,
};

/// The film's half width and its vertices along a side; the defects' separation and core
/// radius; the elastic and bulk moduli.
pub const HALF_WIDTH: f64 = 6.0;
pub const N_SIDE: usize = 49;
pub const SEPARATION: f64 = 2.4;
pub const CORE_RADIUS: f64 = 0.45;
pub const ELASTIC: f64 = 0.6;
pub const BULK: f64 = 3.0;
/// The three films' activities: passive, extensile and contractile.
pub const ACTIVITIES: [f64; 3] = [0.0, 0.4, -0.4];
pub const TIME_STEP: f64 = 0.015;
pub const N_SUBSTEPS: usize = 2;
pub const N_FRAMES: usize = 91;
/// The turn imprinted beside the positive defect, the width of its Gaussian probe, and the
/// relaxation by turns from it.
pub const PROBE_WIDTH: f64 = 0.8;
pub const IMPOSED_TURN: f64 = 1.0;
pub const ROTATION_STEP: f64 = TIME_STEP / 2.0;
pub const N_RELAXATION_FRAMES: usize = 61;
pub const N_RELAXATION_SUBSTEPS: usize = 2;
/// The crowded film: its half width and side, the plane waves it starts from, and its
/// activity.
pub const DENSE_HALF_WIDTH: f64 = 8.0;
pub const N_DENSE_SIDE: usize = 65;
pub const N_WAVES: usize = 32;
pub const WAVE_NUMBER: f64 = 1.8;
pub const SOFTNESS: f64 = 0.2;
pub const DENSE_ACTIVITY: f64 = 1.2;
/// The seed of the crowded film's waves: numga's, of the port's stream. No check depends on
/// the draw (the energies are finite and the alignment stays traceless whatever it is).
pub const SEED: u64 = 7;

/// A point of the film from its coordinates (numga's `mv.vector(coordinates).dual()`).
#[must_use]
pub fn place(across: f64, up: f64) -> Point {
    Plane::new(across, up).hodge()
}

/// A square film of `n_side` vertices a side across `[-half_width, half_width]` (numga's
/// `film`, on `shapes::box2`), with the scenario's moduli.
#[must_use]
pub fn film(n_side: usize, half_width: f64) -> Film {
    let axis = linspace(-half_width, half_width, n_side);
    let (topology, coordinates) = shapes::box2([&axis, &axis]);
    Film::new(topology, coordinates.map(|v| v.hodge()), ELASTIC, BULK)
}

/// The two defects' centres, a little off the film's centre and off its vertices.
#[must_use]
pub fn centres() -> [Point; 2] {
    [
        place(-SEPARATION / 2.0 + 0.03, 0.07),
        place(SEPARATION / 2.0 + 0.03, 0.07),
    ]
}

/// The pair of opposite half-charge defects on a film (the `initial` of numga's `main()`).
#[must_use]
pub fn pair(film: &Film) -> Field<Order> {
    defect_pair(&film.vertices, centres(), CORE_RADIUS, xy() * 0.0)
}

/// The turn of the probe at each vertex: a Gaussian about a place beside the positive
/// defect (numga's `probe`).
#[must_use]
pub fn probe(film: &Film) -> Field<Turn> {
    let middle = centres()[0] + place(0.0, PROBE_WIDTH);
    film.vertices.map(|vertex| {
        let offset = vertex - middle;
        xy() * (-offset.norm_squared() / (2.0 * PROBE_WIDTH * PROBE_WIDTH)).exp()
    })
}

/// An alignment field turned at each vertex by the probe's turn times an angle.
#[must_use]
pub fn turned_along(probe: &Field<Turn>, angle: f64, order: &Field<Order>) -> Field<Order> {
    order.zip_with(probe, |order, turn| {
        turned_by((turn * (-angle / 2.0)).exp(), order)
    })
}

/// The pair with a smooth turn imprinted beside one defect, a state with an orientational
/// restoring torque (numga's `strained_order`).
#[must_use]
pub fn strained(film: &Film) -> Field<Order> {
    turned_along(&probe(film), IMPOSED_TURN, &pair(film))
}

/// The plane waves of the crowded film from a seed (the draws of numga's `dense()`, in its
/// order: the wavevectors, the phases, then the bearings of the axes the waves align).
#[must_use]
pub fn random_waves(seed: u64) -> Vec<Wave> {
    let mut rng = rng::rng(seed);
    let wavevectors: Vec<Plane> = (0..N_WAVES)
        .map(|_| Plane::new(rng.normal(), rng.normal()) * WAVE_NUMBER)
        .collect();
    let phases: Vec<f64> = (0..N_WAVES)
        .map(|_| rng.range(0.0, core::f64::consts::TAU))
        .collect();
    let each = Scalar::new(1.0 / N_WAVES as f64).sqrt().s();
    (0..N_WAVES)
        .map(|k| {
            let bearing = xy() * rng.range(0.0, core::f64::consts::PI);
            Wave {
                wavevector: wavevectors[k],
                phase: phases[k],
                amplitude: alignment((bearing * -0.5).exp() >> x_axis(), each),
            }
        })
        .collect()
}

/// The crowded film's first alignment.
#[must_use]
pub fn crowded(film: &Film, seed: u64) -> Field<Order> {
    disordered_alignment(&film.vertices, &random_waves(seed), SOFTNESS)
}

/// The free energy of each state.
#[must_use]
pub fn energies(film: &Film, states: &[Field<Order>]) -> Vec<Scalar> {
    states.iter().map(|order| film.free_energy(order)).collect()
}
