//! numga's scenario: a conducting layer heated from below, disturbed by noise, turns over.

use gax::field::Field;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::shared::fluids_strip::Strip;

use crate::convection::{Constants, Liquid, State, convecting, liquid};
use crate::quantities::{Point, Scalar, y};

/// The reference density, the Prandtl number (viscosity over thermal diffusivity, near
/// water's) and the Boussinesq thermal expansion per degree.
pub const DENSITY: f64 = 1.0;
pub const PRANDTL: f64 = 7.0;
pub const EXPANSION: f64 = 1e-3;
/// The absolute reference temperature in units of one kelvin, near 300 K, and the volumetric
/// heat capacity in the flow's energy units for a layer of water one centimetre deep.
pub const REFERENCE_TEMPERATURE: f64 = 300.0;
pub const HEAT_CAPACITY: f64 = 2e13;
pub const RAYLEIGH: f64 = 2e4;
/// The layer's period, and its vertices along and across.
pub const PERIOD: f64 = 4.0;
pub const N_ALONG: usize = 96;
pub const N_ACROSS: usize = 25;
pub const DT: f64 = 5e-4;
pub const N_STEPS: usize = 300;
pub const N_STRIDE: usize = 2;
/// The size of the first disturbance of the temperature, and the seed of its noise.
pub const DISTURBANCE: f64 = 1e-2;
pub const SEED: u64 = 1;

/// The liquid's constants in the layer's units: gravity from the Rayleigh number.
pub const CONSTANTS: Constants = Constants {
    density: DENSITY,
    expansion: EXPANSION,
    gravity: RAYLEIGH * PRANDTL / EXPANSION,
    reference_temperature: REFERENCE_TEMPERATURE,
    heat_capacity: HEAT_CAPACITY,
};

/// The layer: the strip, the opened strip's vertices as points of weight one, and the
/// operators (numga's `layer` and the head of its `turning_over`).
pub struct Layer {
    pub strip: Strip,
    pub vertices: Field<Point>,
    pub liquid: Liquid,
}

/// The layer of unit depth and period [`PERIOD`] on `n_along` by `n_across` vertices.
pub fn layer(n_along: usize, n_across: usize) -> Layer {
    let strip = Strip::new(n_along, n_across);
    let places = strip.places(PERIOD);
    let vertices: Field<Point> = places.iter().map(|place| place.include()).collect();
    let liquid = liquid(&strip.closed, &strip.opened, &vertices, DENSITY, PRANDTL);
    Layer {
        strip,
        vertices,
        liquid,
    }
}

impl Layer {
    /// The closed strip's vertices.
    pub fn places(&self) -> Field<Point> {
        self.strip.closing(&self.vertices)
    }

    /// Their heights over the floor.
    pub fn heights(&self) -> Field<Scalar> {
        self.places().map(|place| y() & place)
    }

    /// The run from `temperature`, at rest: a state every `n_stride` steps of `n_steps`.
    pub fn states(
        &self,
        temperature: Field<Scalar>,
        n_steps: usize,
        n_stride: usize,
    ) -> Vec<State> {
        convecting(
            &self.liquid,
            &self.strip.closed.interior(0),
            &self.places(),
            CONSTANTS,
            temperature,
            DT,
            n_steps,
            n_stride,
        )
    }
}

/// The conductive profile, linear from a half at the floor to minus a half at the ceiling,
/// disturbed off the walls by `disturbance(vertex)` times `size` (numga's `conducting`, the
/// noise given).
pub fn conducting(
    heights: &Field<Scalar>,
    size: f64,
    mut disturbance: impl FnMut(usize) -> f64,
) -> Field<Scalar> {
    Field::from_fn(heights.len(), |v| {
        let height = heights.site(v).s();
        Scalar::new(0.5 - height + size * height * (1.0 - height) * disturbance(v))
    })
}

/// The layer and its states from the conductive start disturbed by noise (numga's
/// `turning_over`). numpy's stream is not reproduced: the noise is drawn from the crate's
/// generator, and no check depends on the draw.
pub fn turning_over(n_along: usize, n_across: usize) -> (Layer, Vec<State>) {
    let layer = layer(n_along, n_across);
    let mut noise = rng(SEED);
    let temperature = conducting(&layer.heights(), DISTURBANCE, |_| noise.normal());
    let states = layer.states(temperature, N_STEPS, N_STRIDE);
    (layer, states)
}
