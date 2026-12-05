//! numga's scene: two oppositely charged conductors, a ring and a tilted rod, in a square
//! whose boundary voltage is an applied uniform field that turns by half a turn.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;
use gax_numga_examples::signal::{linspace, smoothstep};

use crate::sheet::{Point, Scalar, point, x, xy, y};

pub const N_ACROSS: usize = 129;
pub const N_FRAMES: usize = 100;
pub const HALF_WIDTH: f64 = 1.0;
pub const PERMITTIVITY: f64 = 1.0;
pub const FIELD_STRENGTH: f64 = 0.8;
pub const CONDUCTIVITIES: [f64; 2] = [3.0, 3.0];
pub const BODY_CHARGES: [f64; 2] = [-1.0, 1.0];
/// The width of the transition from insulator to metal: six cells of the full grid, whatever
/// the grid of the scene (numga's module constant).
pub const INTERFACE_WIDTH: f64 = 6.0 * HALF_WIDTH / (N_ACROSS - 1) as f64;
pub const FRAME_STEP: f64 = 0.08;
pub const N_SUBSTEPS: usize = 2;
/// The applied field turns between these shares of the run, by this angle.
pub const TURN_START: f64 = 0.25;
pub const TURN_END: f64 = 0.65;
pub const TURN_ANGLE: f64 = core::f64::consts::PI;
pub const RING_CENTRE: [f64; 2] = [-0.40, 0.08];
pub const RING_OUTER: f64 = 0.36;
pub const RING_INNER: f64 = 0.22;
pub const ROD_CENTRE: [f64; 2] = [0.48, -0.08];
/// The rod's tilt, and its half lengths along its two axes.
pub const ROD_ANGLE: f64 = core::f64::consts::PI / 12.0;
pub const ROD_LENGTHS: [f64; 2] = [0.16, 0.48];

/// The scene: the sheet, each body's share of metal at the vertices, the vertices each body's
/// charge is read over, and the boundary voltage of each frame.
pub struct Scene {
    pub topology: Topology<3>,
    pub vertices: Field<Point>,
    pub fractions: [Field<Scalar>; 2],
    pub memberships: [Field<Scalar>; 2],
    pub boundary: Vec<Field<Scalar>>,
}

/// Two isolated conductors with smoothed boundary transitions inside an outer boundary whose
/// applied field turns across `n_frames` frames, on `n_across` by `n_across` vertices.
pub fn conductor_scene(n_across: usize, n_frames: usize) -> Scene {
    let topology = Topology::<3>::grid([n_across, n_across]);
    let stations = linspace(-HALF_WIDTH, HALF_WIDTH, n_across);
    let rows = stations.iter();
    let vertices: Field<Point> = rows
        .flat_map(|&y| stations.iter().map(move |&x| point(x, y)))
        .collect();

    // The distance into each body from its surface, negative outside.
    let ring_centre = point(RING_CENTRE[0], RING_CENTRE[1]);
    let ring_distance = vertices.map(|v| {
        let radius = (v - ring_centre).antinorm();
        Scalar::new((RING_OUTER - radius).min(radius - RING_INNER))
    });
    let rod_centre = point(ROD_CENTRE[0], ROD_CENTRE[1]);
    let rod_turn = (xy() * -ROD_ANGLE).exp();
    let rod_axes = [rod_turn >> x(), rod_turn >> y()];
    // Rectangular level sets keep the corners throughout the conductivity transition.
    let rod_distance = vertices.map(|v| {
        let clearance = |k: usize| ROD_LENGTHS[k] - (rod_axes[k] & (v - rod_centre)).s().abs();
        Scalar::new(clearance(0).min(clearance(1)))
    });
    let fraction = |distance: Scalar| {
        Scalar::new(smoothstep(
            (distance.s() + INTERFACE_WIDTH) / (2.0 * INTERFACE_WIDTH),
        ))
    };
    let fractions = [ring_distance.map(fraction), rod_distance.map(fraction)];

    // The readout region of each body: every vertex touched by one of its conducting triangles.
    let corner_mean = topology.means::<Scalar>(2);
    let touched = |share: Scalar| Scalar::new(f64::from(share.s() > 0.0));
    let memberships = [0, 1].map(|body| {
        let active_faces = corner_mean.weigh(&fractions[body]).map(touched);
        let around = corner_mean.transpose_with(|c| c);
        around.weigh(&active_faces).map(touched)
    });

    let outer = SparseMap::<Scalar>::selection(&topology.exterior(0), vertices.len());
    let onto_boundary = outer.transpose_with(|c| c);
    let boundary = linspace(0.0, 1.0, n_frames)
        .into_iter()
        .map(|progress| {
            let share = ((progress - TURN_START) / (TURN_END - TURN_START)).clamp(0.0, 1.0);
            let turn = (xy() * (-TURN_ANGLE * share / 2.0)).exp();
            let slope = turn >> (x() * -FIELD_STRENGTH);
            onto_boundary.weigh(&outer.weigh(&vertices.map(|v| slope & v)))
        })
        .collect();
    Scene {
        topology,
        vertices,
        fractions,
        memberships,
        boundary,
    }
}

/// The charge of each body: the sum of `charge` over the body's readout region.
pub fn body_sums(charge: &Field<Scalar>, memberships: &[Field<Scalar>; 2]) -> [f64; 2] {
    [0, 1].map(|body| charge.zip_with(&memberships[body], |q, m| q * m).sum().s())
}

/// The negative charge of each body, as a positive amount.
pub fn negative_sums(charge: &Field<Scalar>, memberships: &[Field<Scalar>; 2]) -> [f64; 2] {
    let negative = charge.map(|q| Scalar::new((-q.s()).max(0.0)));
    body_sums(&negative, memberships)
}
