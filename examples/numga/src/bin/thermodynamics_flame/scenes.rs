//! numga's scenario: three sparks in a lean mixture of fuel and air on a triangulated disc
//! spread and merge into a cellular flame front. No drawing.
//!
//! Lengths are in flame thicknesses, times in the flame's transit times across one, and
//! temperatures in units of the adiabatic rise, so that a unit of fuel burns to a unit of
//! heat at unit heat capacity.

use gax::field::Field;
use gax::mesh::Topology;
use gax::pga2d;
use gax_numga_examples::mesh::Mesh;
use gax_numga_examples::rng::{Draw, rng};

use crate::flame::{Flame, Point, Scalar, parcel, triangles};

/// The disc's radius and the rings of its triangulation.
pub const RADIUS: f64 = 28.0;
#[cfg_attr(not(test), allow(dead_code))] // numga's full disc: the tests run it, the animation half
pub const N_RINGS: usize = 187;
/// The Lewis number (thermal over fuel diffusivity, near lean hydrogen in air), the Zeldovich
/// number, and the unburnt temperature.
pub const LEWIS: f64 = 0.3;
pub const ZELDOVICH: f64 = 12.0;
pub const UNBURNT_TEMPERATURE: f64 = 0.25;
/// The sparks' smooth rim, the amplitude of the noise on their radii, and the seed.
pub const KERNEL_EDGE: f64 = 0.5;
pub const ROUGHNESS: f64 = 1.0;
pub const SEED: u64 = 0;
/// The time step, within the explicit limit of the fuel's diffusion on the full disc; the
/// frames, the steps between them, and the first frames left out (the noise smooths in them).
pub const DT: f64 = 0.001;
pub const N_FRAMES: usize = 101;
pub const N_STRIDE: usize = 83;
pub const N_UNSHOWN: usize = 2;

/// The burnt temperature, one adiabatic rise above the unburnt one.
pub fn burnt_temperature() -> f64 {
    UNBURNT_TEMPERATURE + 1.0
}

/// The activation temperature.
pub fn activation() -> f64 {
    ZELDOVICH * burnt_temperature() * burnt_temperature()
}

/// The prefactor that makes the flat flame's speed one in the limit of a high activation
/// energy.
pub fn prefactor() -> f64 {
    ZELDOVICH * ZELDOVICH / (2.0 * LEWIS) * (activation() / burnt_temperature()).exp()
}

/// The sparks: their centres and radii.
pub fn sparks() -> [(pga2d::Point, f64); 3] {
    [
        (pga2d::Point::xy(-5.5, -2.5), 3.0),
        (pga2d::Point::xy(4.0, -4.5), 2.2),
        (pga2d::Point::xy(1.5, 5.5), 1.5),
    ]
}

/// numga's `disc`: the disc of staggered rings, its triangles and its vertices' places.
pub fn disc(n_rings: usize) -> (Topology<3>, Field<pga2d::Point>) {
    let mesh = Mesh::concentric_disk(&[RADIUS], n_rings);
    let topology = Topology::new(mesh.vertices.len(), &mesh.faces);
    // The example crate's meshes are of VGA3D vectors: they enter the plane by their
    // coordinates.
    let places = mesh.vertices.map(|v| pga2d::Point::xy(v.e1(), v.e2()));
    (topology.expect("a triangulated disc"), places)
}

/// The burnt share of a vertex's parcel at the start: one inside the sparks, nothing outside,
/// with a smooth rim; `noise` moves the three rims in and out together.
pub fn burnt_fraction(place: pga2d::Point, noise: f64) -> f64 {
    sparks()
        .into_iter()
        .map(|(centre, radius)| {
            let reach = (place - centre).ideal_norm();
            let edge = radius + ROUGHNESS * noise;
            0.5 * (1.0 - ((reach - edge) / KERNEL_EDGE).tanh())
        })
        .fold(0.0, f64::max)
}

/// numga's `hot_spot`: the burnt shares, the sparks' rims roughened by one normal draw per
/// vertex. (The crate's generator, not numpy's: the rims differ from numga's in detail.)
pub fn hot_spot(places: &Field<pga2d::Point>) -> Vec<f64> {
    let mut rng = rng(SEED);
    places
        .iter()
        .map(|place| burnt_fraction(place, rng.normal()))
        .collect()
}

/// The flame of the scenario's mixture on a disc, stepping by `dt`, with the disc's vertices
/// as points of the algebra.
pub fn flame_on(topology: &Topology<3>, places: &Field<pga2d::Point>, dt: f64) -> Flame {
    let vertices = places.map(|place| place.include::<Point>());
    let (areas, gradients, dual_areas) = triangles(topology, &vertices);
    Flame::new(
        topology,
        &areas,
        &gradients,
        dual_areas,
        1.0 / LEWIS,
        prefactor(),
        activation(),
        UNBURNT_TEMPERATURE,
        dt,
    )
}

/// The parcels and the reaction rates of each frame.
pub type Frames = Vec<(Field<Point>, Field<Scalar>)>;

/// The parcels and the reaction rates at `n_frames` instants `n_stride` steps apart.
pub fn burning(flame: &Flame, parcels: Field<Point>, n_frames: usize, n_stride: usize) -> Frames {
    let mut parcels = parcels;
    let mut frames = Vec::with_capacity(n_frames);
    for frame in 0..n_frames {
        frames.push((parcels.clone(), flame.reaction_rate(&parcels)));
        if frame + 1 < n_frames {
            parcels = flame.advance(&parcels, n_stride);
        }
    }
    frames
}

/// numga's `flame_states`: the disc, and the parcels and reaction rates of the frames shown,
/// the first `N_UNSHOWN` left out.
pub fn flame_states(
    n_rings: usize,
    n_frames: usize,
    n_stride: usize,
) -> (Topology<3>, Field<pga2d::Point>, Frames) {
    let (topology, places) = disc(n_rings);
    let flame = flame_on(&topology, &places, DT);
    let parcels = hot_spot(&places).into_iter().map(parcel).collect();
    let mut frames = burning(&flame, parcels, n_frames, n_stride);
    frames.drain(..N_UNSHOWN);
    (topology, places, frames)
}
