//! numga's scenes: a rod cooled through its transition in an applied field that is then
//! switched off, as a superconductor and as a perfect conductor, and a superconducting ring.
//!
//! Below the transition the superfluid's share follows the two-fluid law `1 − (T / Tc)⁴`.

use gax::field::Field;
use gax::mesh::Topology;
use gax_numga_examples::mesh::Mesh;
use gax_numga_examples::signal::linspace;

use crate::london::*;
use crate::spacetime::{Point, Scalar, Vector, point, y};

pub const OUTER_RADIUS: f64 = 2.0;
#[cfg_attr(not(test), allow(dead_code))] // numga's size: the tests run its checks at it
pub const N_DIVISIONS: usize = 56;
pub const PENETRATION_DEPTH: f64 = 0.12;
/// The steps of the schedule: normal, cooling, held cold, the field switching off, at rest.
pub const N_NORMAL: usize = 10;
pub const N_COOLING: usize = 120;
pub const N_HELD: usize = 20;
pub const N_SWITCHING: usize = 100;
pub const N_REST: usize = 20;
/// The temperature the rod is cooled to, over the critical one.
pub const BASE_TEMPERATURE: f64 = 1.0 / 3.0;
pub const DT: f64 = 2e-3;
pub const N_SUBSTEPS: usize = 3;
/// The half width of the strip along the upper radius that the depth profile reads.
pub const RADIAL_WIDTH: f64 = 0.06;
pub const HOLE_RADIUS: f64 = 0.5;
pub const N_RING_DIVISIONS: usize = 40;
#[cfg_attr(not(test), allow(dead_code))] // numga's check of the flux they carry
pub const TRAPPED_QUANTA: [f64; 3] = [1.0, 2.0, 3.0];
pub const N_CANDIDATES: usize = 6;
pub const N_COOLING_FIELDS: usize = 77;
pub const LARGEST_COOLING_FIELD: f64 = 1.9;

/// The temperature over the critical one at each step.
pub fn temperatures() -> Vec<f64> {
    let cooling = linspace(1.0, BASE_TEMPERATURE, N_COOLING);
    let cold = [BASE_TEMPERATURE].repeat(N_HELD + N_SWITCHING + N_REST);
    [[1.0].repeat(N_NORMAL), cooling, cold].concat()
}

/// The superfluid's share and the applied field at each step (numga's `cooling_schedule`): the
/// two-fluid law of the temperature, and the field switched off once the rod is cold.
pub fn cooling_schedule() -> (Vec<f64>, Vec<f64>) {
    let shares = temperatures()
        .into_iter()
        .map(|temperature| 1.0 - temperature.min(1.0).powi(4));
    let applied_fields = [
        [1.0].repeat(N_NORMAL + N_COOLING + N_HELD),
        linspace(1.0, 0.0, N_SWITCHING),
        [0.0].repeat(N_REST),
    ];
    (shares.collect(), applied_fields.concat())
}

/// A disk of concentric rings of nearly equilateral triangles, the given radii among them, as
/// a topology and the points of the cross-section.
fn disk(boundaries: &[f64], n_divisions: usize) -> (Topology<3>, Field<Point>) {
    let mesh = Mesh::concentric_disk(boundaries, n_divisions);
    let topology = Topology::new(mesh.vertices.len(), &mesh.faces);
    // The example crate's meshes are of VGA3D vectors: they enter the spacetime by their
    // coordinates in the plane.
    let vertices = mesh.vertices.map(|v| point(v.e1(), v.e2()));
    (topology.expect("a triangulated disk"), vertices)
}

/// The vertices within `radius` of the centre.
fn within(vertices: &Field<Point>, radius: f64) -> Vec<bool> {
    let inside = vertices.iter().map(|v| v.antinorm() <= radius + 1e-9);
    inside.collect()
}

/// The disk around the unit rod, and the rod's vertices (numga's `rod_scene`).
pub fn rod_scene(n_divisions: usize) -> (Topology<3>, Field<Point>, Vec<bool>) {
    let (topology, vertices) = disk(&[1.0, OUTER_RADIUS], n_divisions);
    let in_rod = within(&vertices, 1.0);
    (topology, vertices, in_rod)
}

/// The ring's disk, and the vertices of its hole (numga's `ring_scene`).
pub fn ring_scene(n_divisions: usize) -> (Topology<3>, Field<Point>, Vec<bool>) {
    let (topology, vertices) = disk(&[HOLE_RADIUS, 1.0], n_divisions);
    let in_hole = within(&vertices, HOLE_RADIUS);
    (topology, vertices, in_hole)
}

/// A rod's cooling: its triangles, the potential of a unit field, and the recorded states of
/// the superconductor (first) and the perfect conductor.
pub struct CoolingRun {
    #[cfg_attr(not(test), allow(dead_code))] // numga's check that they are positive
    pub areas: Field<Scalar>,
    pub gradients: [Field<Vector>; 3],
    #[cfg_attr(not(test), allow(dead_code))] // numga's checks of the slope and of the core
    pub heights: Field<Scalar>,
    pub states: Vec<[State; 2]>,
}

/// The cooling of both conductors on a triangulated rod scene (numga's `cooling_run`): the
/// superconductor's superfluid is locked to the potential itself, the perfect conductor's to
/// the potential less the applied field's.
pub fn cooling_run(topology: &Topology<3>, vertices: &Field<Point>, in_rod: &[bool]) -> CoolingRun {
    let areas = triangle_areas(topology, vertices);
    let gradients = simplex_gradients(topology, vertices);
    let rod_mask = Field::from_fn(in_rod.len(), |v| Scalar::new(f64::from(in_rod[v])));
    let heights = vertices.map(|v| y() & v);
    let reference_potential = [Field::zeros(heights.len()), heights.clone()];
    let (superfluid_shares, applied_fields) = cooling_schedule();
    let states = cooling_states(
        topology,
        &areas,
        &gradients,
        &rod_mask,
        &heights,
        &reference_potential,
        PENETRATION_DEPTH,
        &superfluid_shares,
        &applied_fields,
        DT,
        N_SUBSTEPS,
    );
    CoolingRun {
        areas,
        gradients,
        heights,
        states,
    }
}

/// The flux of an axial field through the whole disk.
pub fn flux(topology: &Topology<3>, areas: &Field<Scalar>, field: &Field<Scalar>) -> f64 {
    lumped(topology, areas).dot(field)
}
