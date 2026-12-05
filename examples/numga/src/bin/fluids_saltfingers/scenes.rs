//! numga's scenario: warm salty water over cold fresh water, fingering across the interface.

use gax::field::Field;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::shared::fluids_strip::Strip;

use crate::quantities::{Point, Scalar, y};
use crate::saltfingers::{Constants, State, Tank, fingering, tank_operators};

/// The reference density, the Prandtl number, the thermal expansion per degree and the
/// diffusivity of salt as a share of heat's.
pub const DENSITY: f64 = 1.0;
pub const PRANDTL: f64 = 7.0;
pub const EXPANSION: f64 = 1e-3;
pub const SALT_DIFFUSIVITY: f64 = 0.1;
/// The thermal Rayleigh number, and the density ratio of thermal to haline buoyancy.
pub const RAYLEIGH: f64 = 5e5;
pub const RATIO: f64 = 2.0;
/// The tank's period, and its vertices along and across.
pub const PERIOD: f64 = 2.0;
pub const N_ALONG: usize = 136;
pub const N_ACROSS: usize = 69;
/// The thickness of the interface between the two layers.
pub const THICKNESS: f64 = 0.05;
pub const DT: f64 = 6e-5;
pub const N_STEPS: usize = 360;
pub const N_STRIDE: usize = 2;
/// The states of the flat transient that numga's animation skips.
pub const N_FLAT: usize = 34;
/// The size of the first disturbance of the salinity, and the seed of its noise.
pub const DISTURBANCE: f64 = 4e-2;
pub const SEED: u64 = 1;

/// The liquid's constants in the tank's units: gravity from the Rayleigh number, the
/// contraction by salt from the density ratio.
pub const CONSTANTS: Constants = Constants {
    density: DENSITY,
    expansion: EXPANSION,
    contraction: EXPANSION / RATIO,
    gravity: RAYLEIGH * PRANDTL / EXPANSION,
};

/// The tank: the strip, the opened strip's vertices as points of weight one, and the
/// operators (numga's `plumbing.tank` and the head of its `fingers`).
pub struct Scene {
    pub strip: Strip,
    pub vertices: Field<Point>,
    pub tank: Tank,
}

/// The tank of unit depth and period [`PERIOD`] on `n_along` by `n_across` vertices.
pub fn scene(n_along: usize, n_across: usize) -> Scene {
    let strip = Strip::new(n_along, n_across);
    let places = strip.places(PERIOD);
    let vertices: Field<Point> = places.iter().map(|place| place.include()).collect();
    let tank = tank_operators(
        &strip.closed,
        &strip.opened,
        &vertices,
        DENSITY,
        PRANDTL,
        SALT_DIFFUSIVITY,
    );
    Scene {
        strip,
        vertices,
        tank,
    }
}

impl Scene {
    /// The heights of the closed strip's vertices over the floor.
    pub fn heights(&self) -> Field<Scalar> {
        self.strip.closing(&self.vertices).map(|place| y() & place)
    }

    /// The run from a temperature and a salinity, at rest: a state every `n_stride` steps of
    /// `n_steps`.
    pub fn states(
        &self,
        temperature: Field<Scalar>,
        salinity: Field<Scalar>,
        n_steps: usize,
        n_stride: usize,
    ) -> Vec<State> {
        let interior = self.strip.closed.interior(0);
        fingering(
            &self.tank,
            &interior,
            CONSTANTS,
            temperature,
            salinity,
            DT,
            n_steps,
            n_stride,
        )
    }
}

/// The two layers' profiles across the interface at mid-depth: the temperature a hyperbolic
/// tangent from minus a half below to a half above, and the salinity the same, disturbed
/// around the interface by `disturbance(vertex)` times `size` (numga's `layer_profiles`, the
/// noise given).
pub fn layer_profiles(
    heights: &Field<Scalar>,
    size: f64,
    mut disturbance: impl FnMut(usize) -> f64,
) -> (Field<Scalar>, Field<Scalar>) {
    let profile = heights.map(|height| Scalar::new(((height.s() - 0.5) / THICKNESS).tanh()));
    let temperature = &profile * 0.5;
    let salinity = Field::from_fn(profile.len(), |v| {
        let profile = profile.site(v).s();
        Scalar::new(profile / 2.0 + size * (1.0 - profile * profile) * disturbance(v))
    });
    (temperature, salinity)
}

/// The tank, its first profiles, and its states from the layered start disturbed by noise
/// (numga's `fingers`, which shows the states from `N_FLAT` on). numpy's stream is not
/// reproduced: the noise is drawn from the crate's generator.
pub fn fingers(n_along: usize, n_across: usize) -> (Scene, Vec<State>) {
    let scene = scene(n_along, n_across);
    let mut noise = rng(SEED);
    let (temperature, salinity) = layer_profiles(&scene.heights(), DISTURBANCE, |_| noise.normal());
    let states = scene.states(temperature, salinity, N_STEPS, N_STRIDE);
    (scene, states)
}
