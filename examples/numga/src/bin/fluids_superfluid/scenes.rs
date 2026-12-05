//! The scenarios (numga's `scenarios.py`): the tables of saturated helium II, the sound
//! curves, the cavity with its porous wall, the heat pulse and the steady heater, and the
//! readings of the checks of numga's `main()`. No drawing.
//!
//! The properties at saturated vapour pressure are numga's, from the tables of Donnelly and
//! Barenghi (1998): the density (table 1.2), the normal fluid's density (2.3), the first,
//! second and fourth sound (3.3, 4.3, 6.3), the molar heat capacity (7.4) and the entropy per
//! mass (8.5). Lengths are in millimetres, times in milliseconds, speeds in metres per
//! second.

use gax::field::Field;
use gax::pga2d;

use crate::helium::{
    Cavity, Potential, Scalar, State, Stiffness, TwoFluids, cavity, entropy, mass, sound_speeds,
    thermodynamic_stiffness, x,
};

/// The tabulated temperatures, in kelvin.
pub const N_TEMPERATURES: usize = 8;
pub const TEMPERATURES: [f64; N_TEMPERATURES] = [1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9];
/// The liquid's and the normal fluid's density, in kg/m³.
pub const DENSITIES: [f64; N_TEMPERATURES] = [
    145.1151, 145.1215, 145.1373, 145.1646, 145.2071, 145.2686, 145.3538, 145.4684,
];
pub const NORMAL_DENSITIES: [f64; N_TEMPERATURES] =
    [3.75, 6.52, 10.57, 16.17, 23.58, 33.21, 45.54, 61.03];
/// The measured speeds of first, second and fourth sound, in m/s.
pub const FIRST_SOUNDS: [f64; N_TEMPERATURES] =
    [237.3, 236.9, 236.3, 235.5, 234.5, 233.1, 231.3, 229.0];
pub const SECOND_SOUNDS: [f64; N_TEMPERATURES] =
    [18.51, 19.00, 19.56, 20.03, 20.33, 20.33, 19.90, 18.83];
pub const FOURTH_SOUNDS: [f64; N_TEMPERATURES] =
    [234.5, 231.8, 227.8, 222.2, 214.7, 205.1, 192.6, 175.7];
/// The heat capacity in J/(mol K), the molar mass in kg/mol, and the entropy in J/(kg K).
pub const MOLAR_HEAT_CAPACITIES: [f64; N_TEMPERATURES] =
    [1.297, 2.057, 3.092, 4.468, 6.285, 8.678, 11.81, 15.90];
pub const MOLAR_MASS: f64 = 4.0026e-3;
pub const ENTROPIES: [f64; N_TEMPERATURES] =
    [52.04, 85.21, 132.3, 196.5, 282.4, 395.0, 539.9, 725.5];

/// The cavity, in millimetres; the porous wall's middle and half thickness; the heater's
/// place and the pulse's width; the temperature of the runs (1.8 K) and the pulse's rise, a
/// millikelvin.
pub const WIDTH: f64 = 16.0;
pub const HEIGHT: f64 = 8.0;
pub const N_COLUMNS: usize = 65;
pub const N_ROWS: usize = 33;
pub const WALL_MIDDLE: f64 = 9.0;
pub const WALL_HALF_THICKNESS: f64 = 0.75;
pub const PULSE_WIDTH: f64 = 0.5;
pub const CAVITY_INDEX: usize = 6;
pub const PULSE_RISE: f64 = 1e-3;
/// The time step's share of a cell's crossing by first sound, the steps and the steps to a
/// frame, and the heater's mean warming rate of its chamber, in kelvin per millisecond.
pub const COURANT: f64 = 0.5;
pub const N_STEPS: usize = 1400;
pub const STRIDE: usize = 14;
pub const WARMING_RATE: f64 = 1e-3;

/// The heater's place.
#[must_use]
pub fn heater() -> pga2d::Point {
    pga2d::Point::xy(4.0, 4.5)
}

/// The heat capacity per mass at a tabulated temperature, in J/(kg K).
#[must_use]
pub fn heat_capacity(index: usize) -> f64 {
    MOLAR_HEAT_CAPACITIES[index] / MOLAR_MASS
}

/// The superfluid's and the normal fluid's parcels per volume at a tabulated temperature, and
/// their mass densities (numga's `fluid_components`): the superfluid carries no entropy, the
/// normal fluid all of it.
#[must_use]
pub fn fluid_components(index: usize) -> ([State; 2], [f64; 2]) {
    let masses = [
        DENSITIES[index] - NORMAL_DENSITIES[index],
        NORMAL_DENSITIES[index],
    ];
    let held = entropy() * (DENSITIES[index] * ENTROPIES[index]);
    ([mass() * masses[0], mass() * masses[1] + held], masses)
}

/// The liquid's stiffness at a tabulated temperature (numga's `liquid_stiffnesses`).
#[must_use]
pub fn liquid_stiffness(index: usize) -> Stiffness {
    thermodynamic_stiffness(
        DENSITIES[index],
        FIRST_SOUNDS[index],
        TEMPERATURES[index],
        ENTROPIES[index],
        heat_capacity(index),
    )
}

/// The squared sound speeds at each tabulated temperature, ascending, in the open liquid and
/// with the normal fluid clamped (numga's `sound_curves`): there only the superfluid's parcel
/// moves, and one of the two speeds is zero.
#[must_use]
pub fn sound_curves() -> [[[Scalar; 2]; N_TEMPERATURES]; 2] {
    let open = core::array::from_fn(|index| {
        let (parcels, masses) = fluid_components(index);
        sound_speeds(liquid_stiffness(index), &parcels, &masses)
    });
    let clamped = core::array::from_fn(|index| {
        let (parcels, masses) = fluid_components(index);
        sound_speeds(liquid_stiffness(index), &parcels[..1], &masses[..1])
    });
    [open, clamped]
}

/// The temperature a state reads at the runs' temperature: the stiffness of a unit of
/// entropy, by Maxwell's symmetry (numga's `thermometer`).
#[must_use]
pub fn thermometer() -> Potential {
    liquid_stiffness(CAVITY_INDEX).of(entropy())
}

/// The pressure a state reads, by the Gibbs-Duhem relation: the stiffness of the whole
/// liquid's parcel (numga's `barometer`).
#[must_use]
pub fn barometer() -> Potential {
    let ([superfluid, normal], _) = fluid_components(CAVITY_INDEX);
    liquid_stiffness(CAVITY_INDEX).of(superfluid + normal)
}

/// London's fountain pressure per kelvin: the entropy per volume.
#[must_use]
pub fn fountain_per_kelvin() -> f64 {
    DENSITIES[CAVITY_INDEX] * ENTROPIES[CAVITY_INDEX]
}

/// A cavity with its porous wall and the heater's profile (numga's `cavity_scene`).
pub struct Scene {
    pub cavity: Cavity,
    /// Per triangle: whether it lies in the wall of powder.
    pub powder: Vec<bool>,
    /// Per vertex: the pulse's rise of temperature, a Gaussian about the heater.
    pub pulse_profile: Field<Scalar>,
}

/// The cavity on a grid of `n_columns` by `n_rows` vertices: a triangle is powder where its
/// centre lies within the wall.
#[must_use]
pub fn cavity_scene(n_columns: usize, n_rows: usize) -> Scene {
    let cavity = cavity(n_columns, n_rows, WIDTH, HEIGHT);
    let centres = cavity.topology.means::<Scalar>(2).weigh(&cavity.vertices);
    let powder = centres
        .iter()
        .map(|centre| ((x() & centre).s() - WALL_MIDDLE).abs() < WALL_HALF_THICKNESS)
        .collect();
    let pulse_profile = cavity
        .places
        .iter()
        .map(|place| {
            let distance_squared = (place.to_vector() - heater().to_vector()).norm_squared();
            Scalar::new(PULSE_RISE * (-distance_squared / (2.0 * PULSE_WIDTH * PULSE_WIDTH)).exp())
        })
        .collect();
    Scene {
        cavity,
        powder,
        pulse_profile,
    }
}

/// The time step: the share `COURANT` of first sound's crossing of a cell of numga's grid
/// (of its 65 columns, whatever the cavity's own, as numga's module constants have it).
#[must_use]
pub fn time_step() -> f64 {
    COURANT * (WIDTH / (N_COLUMNS - 1) as f64) / FIRST_SOUNDS[CAVITY_INDEX]
}

/// The time of each frame of a run of `n_frames`, in milliseconds.
#[must_use]
pub fn frame_times(n_frames: usize) -> Vec<f64> {
    (0..n_frames)
        .map(|frame| (frame * STRIDE) as f64 * time_step())
        .collect()
}

/// The entropy per volume that raises the temperature by one kelvin at fixed density.
fn entropy_per_kelvin() -> f64 {
    DENSITIES[CAVITY_INDEX] * heat_capacity(CAVITY_INDEX) / TEMPERATURES[CAVITY_INDEX]
}

/// The two fluids of the runs in a scene's cavity, the normal fluid clamped in the powder.
fn fluids(scene: &Scene) -> TwoFluids<'_> {
    let (parcels, masses) = fluid_components(CAVITY_INDEX);
    TwoFluids {
        cavity: &scene.cavity,
        stiffness: liquid_stiffness(CAVITY_INDEX),
        parcels,
        masses,
        clamped: &scene.powder,
    }
}

/// The frames of a heat pulse over `n_steps` (numga's `heat_pulse`): from the entropy that
/// raises the temperature by the pulse's profile at fixed density, with no supply.
#[must_use]
pub fn heat_pulse(scene: &Scene, n_steps: usize) -> Vec<Field<State>> {
    let initial = scene
        .pulse_profile
        .map(|rise| entropy() * (rise.s() * entropy_per_kelvin()));
    let none = Field::zeros(initial.len());
    fluids(scene).states(initial, &none, time_step(), n_steps, STRIDE)
}

/// The frames under a steady heater over `n_steps` (numga's `steady_heater`): from rest,
/// with a supply of entropy shaped like the pulse that warms the heated chamber at
/// `WARMING_RATE` on average. The cell's area is numga's grid's, as the time step is.
#[must_use]
pub fn steady_heater(scene: &Scene, n_steps: usize) -> Vec<Field<State>> {
    let chamber_area = (WALL_MIDDLE - WALL_HALF_THICKNESS) * HEIGHT;
    let cell_area = (WIDTH / (N_COLUMNS - 1) as f64) * (HEIGHT / (N_ROWS - 1) as f64);
    let whole: Scalar = scene.pulse_profile.sum();
    let rate = WARMING_RATE * chamber_area / (whole.s() * cell_area);
    let supply = scene
        .pulse_profile
        .map(|share| entropy() * (share.s() * rate * entropy_per_kelvin()));
    let rest = Field::zeros(supply.len());
    fluids(scene).states(rest, &supply, time_step(), n_steps, STRIDE)
}

/// The weights that read the mean difference between the heated chamber and the far one
/// (numga's `chamber_weights`): each vertex's dual area over its chamber's, the far one's
/// negated, nothing in the wall.
#[must_use]
pub fn chamber_weights(cavity: &Cavity, dual_areas: &Field<Scalar>) -> Field<Scalar> {
    let across: Vec<f64> = cavity.vertices.iter().map(|v| (x() & v).s()).collect();
    let side = |v: usize| -> i8 {
        if across[v] < WALL_MIDDLE - WALL_HALF_THICKNESS {
            1
        } else if across[v] > WALL_MIDDLE + WALL_HALF_THICKNESS {
            -1
        } else {
            0
        }
    };
    let chamber = |sign: i8| -> Scalar {
        (0..across.len())
            .filter(|&v| side(v) == sign)
            .map(|v| dual_areas.site(v))
            .sum()
    };
    let (hot, cold) = (chamber(1), chamber(-1));
    Field::from_fn(across.len(), |v| match side(v) {
        1 => dual_areas.site(v) * hot.inverse(),
        -1 => -dual_areas.site(v) * cold.inverse(),
        _ => Scalar::zero(),
    })
}

/// What a potential reads of a state under vertex weights: the weighted sum of its readings.
#[must_use]
pub fn weighted_reading(
    weights: &Field<Scalar>,
    reading: Potential,
    state: &Field<State>,
) -> Scalar {
    weights
        .iter()
        .zip(state.iter())
        .map(|(weight, held)| weight * (reading & held))
        .sum()
}

/// The whole of a state: each vertex's amount per volume times its dual area, summed.
#[must_use]
#[cfg_attr(not(test), allow(dead_code))] // a check of numga's `main()`, in the tests
pub fn total(dual_areas: &Field<Scalar>, state: &Field<State>) -> State {
    dual_areas
        .iter()
        .zip(state.iter())
        .fold(State::zero(), |sum, (area, held)| sum + held * area.s())
}
