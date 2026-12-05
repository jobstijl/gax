//! numga's scenario: a band clamped at its top row with a weight in its bottom rows, warmed
//! by a lamp, beside the same band pulled down by hand on the same timeline.
//!
//! Lengths are in units of the band's width, temperatures in units of the room's, forces in
//! units of the room-temperature shear modulus times the width; gravity is one.

use gax::field::Field;
use gax::mesh::Topology;
use gax::{vga2d, vga3d};
use gax_numga_examples::mesh::Mesh;

use crate::band::{Band, Frame, Lamp, Plane, Point, Rubber, across, band, constitutive, run, up};

/// The band: vertices across, rows of triangles, and its mass per area.
pub const N_ACROSS: usize = 4;
pub const N_BAND_ROWS: usize = 11;
pub const DENSITY: f64 = 0.25;
/// The weight: the rows under the band, denser and stiffer.
pub const N_WEIGHT_ROWS: usize = 2;
pub const WEIGHT_DENSITY: f64 = 1.0;
pub const WEIGHT_STIFFENING: f64 = 6.0;
/// The room-temperature shear modulus, Poisson's ratio (the band narrows as it stretches) and
/// the first Lamé modulus of plane stress.
pub const LAME_MU: f64 = 1.0;
pub const POISSON_RATIO: f64 = 1.0 / 3.0;
pub const LAME_LAMBDA: f64 = 2.0 * LAME_MU * POISSON_RATIO / (1.0 - POISSON_RATIO);
pub const HEAT_CAPACITY: f64 = 600.0;
pub const CONDUCTIVITY: f64 = 6.0;
pub const ROOM_TEMPERATURE: f64 = 1.0;
pub const GRAVITY: f64 = 1.0;
pub const DRAG: f64 = 0.5;
/// The temperature the lamp holds a cell at its half-intensity reach at (exaggerated, so the
/// lift shows), that reach, and the time a cell takes to warm.
pub const LAMP_TEMPERATURE: f64 = 1.8;
pub const REACH: f64 = 1.0;
pub const WARMING_TIME: f64 = 20.0;
pub const COOLING: f64 = HEAT_CAPACITY / WARMING_TIME;
pub const LAMP_HEAT: f64 = 2.0 * COOLING * (LAMP_TEMPERATURE - ROOM_TEMPERATURE);
/// The lamp's place, beside the middle of the hanging band.
pub const LAMP_ACROSS: f64 = -1.2;
pub const LAMP_UP: f64 = -2.4;
/// The time step, the steps the band settles before the first frame, the steps the lamp is
/// lit and dark, and the steps a frame.
pub const DT: f64 = 0.025;
pub const N_SETTLING: usize = 3000;
pub const N_LIT: usize = 2000;
pub const N_DARK: usize = 2000;
pub const N_STRIDE: usize = 40;
/// The hand's pull per unit weight, the steps it rises and falls over, the temperature swing
/// its picture is tinted over.
pub const HAND_PULL: f64 = 1.0;
pub const N_RISE: usize = 160;
pub const N_HOLD: usize = N_LIT - N_RISE;
pub const PULL_SWING: f64 = 6e-4;

/// The rubber and the room of the scenario.
pub fn rubber() -> Rubber {
    Rubber {
        material: constitutive(LAME_LAMBDA, LAME_MU),
        heat_capacity: HEAT_CAPACITY,
        conductivity: CONDUCTIVITY,
        cooling: COOLING,
        room_temperature: ROOM_TEMPERATURE,
        gravity: GRAVITY,
        drag: DRAG,
        hand_pull: HAND_PULL,
    }
}

/// The lamp of the scenario.
pub fn lamp() -> Lamp {
    Lamp {
        place: across() * LAMP_ACROSS + up() * LAMP_UP,
        heat: LAMP_HEAT,
        reach: REACH,
    }
}

/// The lamp's share of each step: lit, then dark.
pub fn exposure() -> Vec<f64> {
    let mut steps = vec![1.0; N_LIT];
    steps.resize(N_LIT + N_DARK, 0.0);
    steps
}

/// The hand's pull at each step on the lamp's timeline: a quick rise, a hold while the heat
/// leaks to the room, a quick release, and a hold.
#[allow(clippy::disallowed_methods)] // a smooth ramp in time, numga's raised cosine
pub fn pulling() -> Vec<f64> {
    let rise = |k: usize| (1.0 - (core::f64::consts::PI * k as f64 / N_RISE as f64).cos()) / 2.0;
    (0..N_RISE)
        .map(rise)
        .chain(core::iter::repeat_n(1.0, N_HOLD))
        .chain((0..N_RISE).rev().map(rise))
        .chain(core::iter::repeat_n(0.0, N_HOLD))
        .collect()
}

/// The height of a row of the lattice: that of an equilateral triangle on the spacing.
#[allow(clippy::disallowed_methods)] // numga's `sqrt(3) / 2`, a number
fn row_height(n_across: usize) -> f64 {
    3f64.sqrt() / 2.0 / (n_across - 1) as f64
}

/// numga's `lattice`: the staggered vertices of a strip one wide hanging from the origin, in
/// rows an equilateral triangle high; every other row's inner vertices are shifted by half a
/// spacing, so the triangulation favours neither diagonal.
pub fn lattice(n_across: usize, n_rows: usize) -> Vec<vga2d::Vector> {
    let straight: Vec<f64> = (0..n_across)
        .map(|i| -0.5 + i as f64 / (n_across - 1) as f64)
        .collect();
    let shifted: Vec<f64> = core::iter::once(-0.5)
        .chain(straight.windows(2).map(|w| (w[0] + w[1]) / 2.0))
        .chain([0.5])
        .collect();
    (0..=n_rows)
        .flat_map(|row| {
            let height = row_height(n_across) * row as f64;
            let across = if row % 2 == 1 { &shifted } else { &straight };
            across.iter().map(move |&a| vga2d::Vector::new(a, -height))
        })
        .collect()
}

/// The hanging band: its triangles, the unloaded places, which triangles are the weight, and
/// the band assembled.
pub struct Hanging {
    pub topology: Topology<3>,
    pub rest: Field<Point>,
    pub in_weight: Vec<bool>,
    pub band: Band,
}

/// numga's `hanging_band` of a rubber: the Delaunay triangles of the lattice (unique here,
/// so scipy's set), the bottom rows the weight, the top row clamped.
pub fn hanging_band_of(rubber: &Rubber) -> Hanging {
    let coordinates = lattice(N_ACROSS, N_BAND_ROWS + N_WEIGHT_ROWS);
    let flat = coordinates
        .iter()
        .map(|&v| vga3d::Vector::from(v))
        .collect();
    let faces = Mesh::triangulate(flat).faces;
    let topology = Topology::new(coordinates.len(), &faces).unwrap_or_else(|e| panic!("{e}"));
    // A place is the dual of its coordinates' plane.
    let rest: Field<Point> = coordinates
        .iter()
        .map(|v| v.include::<Plane>().dual())
        .collect();
    let band_length = row_height(N_ACROSS) * N_BAND_ROWS as f64;
    let in_weight: Vec<bool> = topology
        .simplices(2)
        .map(|f| f.iter().all(|&v| coordinates[v].e2() < -band_length + 1e-9))
        .collect();
    let held: Vec<usize> = (0..coordinates.len())
        .filter(|&v| coordinates[v].e2() == 0.0)
        .collect();
    let per_face = |weight: f64, rubber: f64| -> Vec<f64> {
        in_weight
            .iter()
            .map(|&w| if w { weight } else { rubber })
            .collect()
    };
    let band = band(
        &topology,
        rest.clone(),
        &held,
        rubber,
        &per_face(WEIGHT_STIFFENING, 1.0),
        &per_face(WEIGHT_DENSITY, DENSITY),
        &per_face(1.0, 0.0),
    );
    Hanging {
        topology,
        rest,
        in_weight,
        band,
    }
}

pub fn hanging_band() -> Hanging {
    hanging_band_of(&rubber())
}

/// numga's `settled`: the points after the unloaded band is let go under the weight for
/// `n_steps`, the room at its temperature and the lamp off.
pub fn settled(band: &Band, rest: &Field<Point>, n_steps: usize) -> Field<Point> {
    let still = vec![0.0; n_steps];
    let frames = run(band, rest, &lamp(), &still, &still, DT, n_steps);
    frames.into_iter().next_back().expect("a frame").points
}

/// numga's `engine_and_pull`: the frames of the band warmed by the lamp and of the band
/// pulled by hand, on one timeline, both from the band settled for `n_steps`.
pub fn engine_and_pull(hanging: &Hanging, n_steps: usize) -> [Vec<Frame>; 2] {
    let band = &hanging.band;
    let start = settled(band, &hanging.rest, n_steps);
    let (exposure, pulling) = (exposure(), pulling());
    let off = vec![0.0; exposure.len()];
    [
        run(band, &start, &lamp(), &exposure, &off, DT, N_STRIDE),
        run(band, &start, &lamp(), &off, &pulling, DT, N_STRIDE),
    ]
}
