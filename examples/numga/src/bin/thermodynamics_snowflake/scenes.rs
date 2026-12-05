//! numga's scenario: a seed of ice in undercooled water grows into a six-armed snowflake,
//! beside the same seed growing without anisotropy into a bush of fingers. No drawing.
//!
//! Temperatures are measured from the cold water's in units of its undercooling, so ice melts
//! at one. The dish is a disc of staggered rings with no six-fold symmetry of its own: the
//! arms come from the crystal's surface energy.

use gax::field::Field;
use gax::mesh::Topology;
use gax::pga2d;
use gax_numga_examples::mesh::Mesh;

use crate::snow::{Area, Dish, Edge, Point, Scalar, Upright, Water, ice, ice_content, volume};

/// The dish's radius and the rings of its triangulation.
pub const DISH_RADIUS: f64 = 4.5;
pub const N_DIVISIONS: usize = 150;
/// The seed's radius and the width of its smooth rim.
pub const SEED_RADIUS: f64 = 0.1;
pub const SEED_EDGE: f64 = 0.02;
/// The six-fold anisotropy of the edge's width.
pub const ANISOTROPY: f64 = 0.025;
/// The time step, the steps between frames, and the frames in which the snowflake and the
/// isotropic crystal reach nine tenths of the dish.
pub const DT: f64 = 2e-4;
pub const STRIDE: usize = 20;
pub const N_SNOWFLAKE_FRAMES: usize = 75;
pub const N_ISOTROPIC_FRAMES: usize = 111;

/// The scenario's water with the given anisotropy: the crystal's axis up the plane, the
/// edge's mean width 0.0082 and well 1/6, a relaxation time of 3e-4, a latent heat of 1.8,
/// melting at one, and absolute zero at minus five.
pub fn water(anisotropy: f64) -> Water {
    Water {
        edge: Edge {
            crystal_axis: Upright::new(0.0, 1.0),
            mean_width: 0.0082,
            anisotropy,
            regularization: 1.0,
            well_height: 1.0 / 6.0,
        },
        relaxation_time: 3e-4,
        latent_heat: 1.8,
        melting_temperature: 1.0,
        absolute_zero: -5.0,
    }
}

/// A disc of staggered rings of the radius, its triangles and its vertices' places.
pub fn disc(radius: f64, n_divisions: usize) -> (Topology<3>, Field<pga2d::Point>) {
    let mesh = Mesh::concentric_disk(&[radius], n_divisions);
    let topology = Topology::new(mesh.vertices.len(), &mesh.faces);
    // The example crate's meshes are of VGA3D vectors: they enter the plane by their
    // coordinates.
    let places = mesh.vertices.map(|v| pga2d::Point::xy(v.e1(), v.e2()));
    (topology.expect("a triangulated disc"), places)
}

/// The dish on the triangles of the places, the places as points of the algebra.
pub fn dish_on(topology: &Topology<3>, places: &Field<pga2d::Point>) -> Dish {
    Dish::new(topology, &places.map(|place| place.include::<Point>()))
}

/// numga's `seed_phase`: one within the seed's radius of the centre, with a smooth rim.
pub fn seed_phase(place: pga2d::Point) -> Scalar {
    let radius = (place - pga2d::Point::xy(0.0, 0.0)).ideal_norm();
    Scalar::new((1.0 + ((SEED_RADIUS - radius) / SEED_EDGE).tanh()) / 2.0)
}

/// numga's `seeded`: the cold water's parcels with the seed's ice and no heat, and the phase.
pub fn seeded(places: &Field<pga2d::Point>) -> (Field<Point>, Field<Scalar>) {
    let phase = places.map(seed_phase);
    let parcels = phase.map(|p| volume() + ice() * ice_content(p.s()));
    (parcels, phase)
}

/// numga's `frozen`: the parcels and the phase over `n_frames` frames `stride` steps apart,
/// for an anisotropy.
pub fn frozen(
    dish: &Dish,
    parcels: Field<Point>,
    phase: Field<Scalar>,
    anisotropy: f64,
    n_frames: usize,
    stride: usize,
) -> impl Iterator<Item = (Field<Point>, Field<Scalar>)> + '_ {
    let growth = water(anisotropy).growth(dish, DT, parcels, phase, stride);
    growth.take(n_frames)
}

/// numga's `entropies`: the total entropy of each recorded state.
#[cfg_attr(not(test), allow(dead_code))] // the animation reads each state's as it is made
pub fn entropies(dish: &Dish, states: &[(Field<Point>, Field<Scalar>)]) -> Vec<Area> {
    let water = water(ANISOTROPY);
    states
        .iter()
        .map(|(parcels, phase)| water.total_entropy(dish, parcels, phase))
        .collect()
}
