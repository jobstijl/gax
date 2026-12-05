//! numga's scene: a permanent magnet, a soft-iron frame, a copper ring and a coil pair on one
//! triangulated rectangle, and the coil's pulse.

use gax::field::Field;
use gax::mesh::Topology;
use gax_numga_examples::shapes;
use gax_numga_examples::signal::{linspace, smoothstep};

use crate::spacetime::{
    Event, Forque, OriginHyperplane, Scalar, Vector, across, origin, w, x, y, z,
};

pub const N_ACROSS: usize = 97;
pub const N_UP: usize = 73;
pub const N_FRAMES: usize = 100;
pub const HALF_WIDTH: f64 = 1.65;
pub const HALF_HEIGHT: f64 = 1.25;
pub const FRAME_STEP: f64 = 0.06;
/// The width of the transition between a material and the air around it.
pub const INTERFACE_WIDTH: f64 = 0.035;
/// The boxes: the magnet, and the iron frame as an outer box less an inner one; each by its
/// centre along `x` and its half lengths along `x` and `y`.
pub const MAGNET: (f64, [f64; 2]) = (-0.8, [0.15, 0.36]);
pub const IRON_OUTER: (f64, [f64; 2]) = (0.1, [1.0, 0.85]);
pub const IRON_INNER: (f64, [f64; 2]) = (-0.1, [1.0, 0.62]);
pub const COPPER_CENTRE: f64 = 0.15;
pub const COPPER_OUTER_RADIUS: f64 = 0.32;
pub const COPPER_INNER_RADIUS: f64 = 0.20;
pub const RELATIVE_PERMEABILITY: f64 = 35.0;
pub const CONDUCTANCE: f64 = 90.0;
pub const REMANENT_STRENGTH: f64 = 2.0;
/// The two coils, along `x`, with the senses of their currents.
pub const COIL_CENTRES: [f64; 2] = [0.76, 1.24];
pub const COIL_SIGNS: [f64; 2] = [1.0, -1.0];
pub const COIL_RADIUS: f64 = 0.09;
pub const PEAK_COIL_CURRENT: f64 = -0.55;
/// The pulse: it rises between the first two times, holds, and falls between the last two.
pub const PULSE_START: f64 = 0.5;
pub const PULSE_RISE: f64 = 0.8;
pub const PULSE_HOLD: f64 = 2.0;
pub const PULSE_FALL: f64 = 3.4;

/// The scene: the cross-section, the shares of magnet, iron and copper at the vertices, the
/// material constants they give, the two coils' profiles, and the coil current of each frame.
pub struct Scene {
    pub topology: Topology<3>,
    pub vertices: Field<Event>,
    pub fractions: [Field<Scalar>; 3],
    pub permeability: Field<Scalar>,
    pub conductivity: Field<Scalar>,
    pub remanence: Field<Forque>,
    pub coils: [Field<Scalar>; 2],
    pub drive: Vec<f64>,
}

/// A material's share from the distance into it, eased across the interface.
fn share(clearance: f64) -> Scalar {
    Scalar::new(smoothstep(
        (clearance + INTERFACE_WIDTH) / (2.0 * INTERFACE_WIDTH),
    ))
}

/// The coil current of each of `n_frames` frames, `FRAME_STEP` apart.
pub fn pulse(n_frames: usize) -> Vec<f64> {
    let eased = |time: f64, from: f64, to: f64| smoothstep((time - from) / (to - from));
    (0..n_frames)
        .map(|frame| {
            let time = frame as f64 * FRAME_STEP;
            let rise = eased(time, PULSE_START, PULSE_RISE);
            PEAK_COIL_CURRENT * (rise - eased(time, PULSE_HOLD, PULSE_FALL))
        })
        .collect()
}

/// Smooth transitions place the permanent magnet, the iron frame, the copper ring and the coil
/// pair on one triangulated rectangle of `n_across` by `n_up` vertices.
pub fn material_scene(n_across: usize, n_up: usize, n_frames: usize) -> Scene {
    let (topology, coordinates) = shapes::box2([
        &linspace(-HALF_WIDTH, HALF_WIDTH, n_across),
        &linspace(-HALF_HEIGHT, HALF_HEIGHT, n_up),
    ]);
    let vertices = coordinates.map(|c| (c.include::<OriginHyperplane>() + w()).dual());
    let on_axis = |along: f64| origin() + across() * along;
    // The distance into a box from its nearest face, negative outside.
    let box_share = |(centre, half_lengths): (f64, [f64; 2])| {
        let centre = on_axis(centre);
        vertices.map(|v| {
            let offset = v - centre;
            let clearance = |k: usize, axis: Vector| half_lengths[k] - (axis & offset).s().abs();
            share(clearance(0, x()).min(clearance(1, y())))
        })
    };
    let magnet = box_share(MAGNET);
    let iron = box_share(IRON_OUTER).zip_with(&box_share(IRON_INNER), |outer, inner| {
        outer * (Scalar::new(1.0) - inner)
    });
    let copper_centre = on_axis(COPPER_CENTRE);
    let copper = vertices.map(|v| {
        let radius = (v - copper_centre).antinorm();
        share((COPPER_OUTER_RADIUS - radius).min(radius - COPPER_INNER_RADIUS))
    });
    let coils = COIL_CENTRES.map(|centre| {
        let centre = on_axis(centre);
        vertices.map(|v| {
            let reach = (v - centre).antinorm() / COIL_RADIUS;
            Scalar::new((-reach * reach).exp())
        })
    });
    // The magnetization lies along `x`: its excitation is the complement of the plane `zx`.
    let magnetized = (z() ^ x()).dual();
    Scene {
        permeability: iron.map(|iron| Scalar::new(1.0) + iron * (RELATIVE_PERMEABILITY - 1.0)),
        conductivity: &copper * CONDUCTANCE,
        remanence: magnet.map(|magnet| magnetized * (REMANENT_STRENGTH * magnet.s())),
        fractions: [magnet, iron, copper],
        coils,
        drive: pulse(n_frames),
        topology,
        vertices,
    }
}

/// The coils' load at each vertex: each coil's profile carries a unit of current in its sense,
/// spread by the vertices' dual areas.
pub fn coil_load(dual_areas: &Field<Scalar>, coils: &[Field<Scalar>; 2]) -> Field<Scalar> {
    let profile =
        [0, 1].map(|coil| &coils[coil] * (COIL_SIGNS[coil] / dual_areas.dot(&coils[coil])));
    dual_areas.zip_with(&(&profile[0] + &profile[1]), |area, profile| area * profile)
}
