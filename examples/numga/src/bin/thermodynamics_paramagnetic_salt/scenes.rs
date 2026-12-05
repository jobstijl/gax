//! numga's scenario: a slab of a paramagnetic crystal between a bath at 1 K at its near end
//! and a load at 10 mK at its far end, stepped around the refrigeration cycle in six phases;
//! and the builders of the equation of state and of the ideal cycle's chart. No drawing.
//!
//! The phases: magnetize to 4 T with the bath's switch closed, hold while the warmth drains
//! to the bath, demagnetize in isolation toward the load's temperature, demagnetize on to
//! 1 mT with the load's switch closed, hold while heat comes in from the load, and magnetize
//! in isolation back to the bath's temperature. Temperatures are in kelvin, fields in tesla,
//! entropies in Boltzmann's constant per spin, lengths in slab widths.

use gax::field::Field;
use gax::pga2d;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::shapes::box2;
use gax_numga_examples::signal::linspace;

use crate::salt::{
    Frame, Lattice, Magnetic, Potential, Salt, Scalar, Schedule, Sheet, State, entropy,
    magnet_field, magnet_plane, run, spin, spin_entropy, temperature_unit,
};

/// An electron spin's moment (the Bohr magneton, in kelvin per tesla) and the lattice's small
/// heat capacity per spin.
pub const MOMENT: f64 = 0.6717;
pub const HEAT_CAPACITY: f64 = 0.003;
/// The bath's and the load's temperatures; the lattice holds no entropy at the bath's.
pub const BATH_TEMPERATURE: f64 = 1.0;
pub const LOAD_TEMPERATURE: f64 = 0.01;
/// The highest field, held at the bath, and the lowest, held at the load; the halvings that
/// find the adiabats' other ends.
pub const HIGHEST_FIELD: f64 = 4.0;
pub const LOWEST_FIELD: f64 = 0.001;
pub const N_HALVINGS: usize = 20;
/// The shares of magnetization along the equation of state's curve.
pub const N_SHARES: usize = 120;
pub const LARGEST_SHARE: f64 = 0.995;
/// The samples of a curve of constant field on the chart of temperature and entropy, the
/// temperatures the two held fields' curves span, and the ratios of field to temperature
/// along the applied field's curve.
pub const N_LINE_SAMPLES: usize = 80;
pub const LINE_TEMPERATURES: [[f64; 2]; 2] = [[0.45, 1.6], [5e-4, 1.6]];
pub const LINE_RATIOS: [f64; 2] = [1e-4, 15.0];
/// The slab: its length in widths, its grid, the lattice's conductivity and a closed switch's
/// conductance per unit width.
pub const LENGTH: f64 = 2.0;
pub const N_ALONG: usize = 17;
pub const N_ACROSS: usize = 9;
pub const CONDUCTIVITY: f64 = 3.0;
pub const LINK_CONDUCTANCE: f64 = 100.0;
/// The seed of the vertices' spin draws.
pub const SPIN_SEED: u64 = 0;
/// The six phases: the corners of the ideal cycle each starts and ends at, the reservoir whose
/// switch is closed (0 none, 1 the bath, 2 the load), its frames, its duration, the growth
/// of its frames' intervals (a hold's grow as the slab relaxes), and the steps of a frame.
/// The sweeps in contact are faster than the heat diffuses, so fronts of temperature cross
/// the slab.
pub const PHASE_STARTS: [usize; 6] = [0, 1, 1, 2, 3, 3];
pub const PHASE_ENDS: [usize; 6] = [1, 1, 2, 3, 3, 0];
pub const PHASE_RESERVOIRS: [usize; 6] = [1, 1, 0, 2, 2, 0];
pub const N_PHASE_FRAMES: [usize; 6] = [22, 20, 16, 20, 12, 8];
pub const PHASE_TIMES: [f64; 6] = [0.3, 0.6, 0.02, 0.1, 0.045, 0.02];
pub const PHASE_GROWTHS: [f64; 6] = [1.0, 1.06, 1.0, 1.0, 1.03, 1.0];
pub const N_PHASE_STEPS: [usize; 6] = [3, 3, 4, 5, 5, 4];

/// The scenario's salt.
pub fn salt() -> Salt {
    Salt {
        moment: MOMENT,
        heat_capacity: HEAT_CAPACITY,
        reference: BATH_TEMPERATURE,
    }
}

/// The frame at which each phase ends, after the first frame at 0.
pub fn phase_ends() -> [usize; 6] {
    let mut end = 0;
    N_PHASE_FRAMES.map(|frames| {
        end += frames;
        end
    })
}

/// numpy's `geomspace`: `count` values from `from` to `to`, evenly spaced in the logarithm.
fn geomspace(from: f64, to: f64, count: usize) -> Vec<f64> {
    let logs = linspace(from.ln(), to.ln(), count);
    logs.into_iter().map(f64::exp).collect()
}

/// The states along a curve of constant field at the temperatures, with their potentials.
fn isofield(field: Magnetic, temperatures: &[f64]) -> Vec<(State, Potential)> {
    let salt = salt();
    let states = temperatures
        .iter()
        .map(|&t| salt.equilibrium_state(field, Scalar::new(t)));
    states.map(|state| (state, salt.potentials(state))).collect()
}

/// numga's `corners`: the entropies and the temperatures of the ideal cycle's four corners, a
/// rectangle between the bath's and the load's isotherms.
pub fn corners() -> ([Scalar; 4], [Scalar; 4]) {
    let salt = salt();
    let entropy_at = |field: f64, temperature: f64| {
        let state = salt.equilibrium_state(magnet_plane() * field, Scalar::new(temperature));
        temperature_unit() & state
    };
    let high = entropy_at(HIGHEST_FIELD, BATH_TEMPERATURE);
    let low = entropy_at(LOWEST_FIELD, LOAD_TEMPERATURE);
    let (bath, load) = (
        Scalar::new(BATH_TEMPERATURE),
        Scalar::new(LOAD_TEMPERATURE),
    );
    ([low, high, high, low], [bath, bath, load, load])
}

/// numga's `corner_fields`: the applied fields at the four corners of the ideal cycle.
pub fn corner_fields() -> [Magnetic; 4] {
    salt().corner_fields(
        [BATH_TEMPERATURE, LOAD_TEMPERATURE],
        [HIGHEST_FIELD, LOWEST_FIELD],
        N_HALVINGS,
    )
}

/// numga's `lines`: the equilibrium states and potentials along the curves of the highest and
/// of the lowest field.
pub fn lines() -> [Vec<(State, Potential)>; 2] {
    let fields = [HIGHEST_FIELD, LOWEST_FIELD];
    [0, 1].map(|k| {
        let [from, to] = LINE_TEMPERATURES[k];
        isofield(
            magnet_plane() * fields[k],
            &geomspace(from, to, N_LINE_SAMPLES),
        )
    })
}

/// The curve of an applied field on the chart (numga's `scene_frames`): the equilibrium
/// states and potentials at the temperatures `moment * field / ratio` over the ratios.
pub fn field_line(field: Magnetic) -> Vec<(State, Potential)> {
    let strength = (field & spin()).s();
    let temperatures: Vec<f64> = geomspace(LINE_RATIOS[0], LINE_RATIOS[1], N_LINE_SAMPLES)
        .into_iter()
        .map(|ratio| MOMENT * strength / ratio)
        .collect();
    isofield(field, &temperatures)
}

/// numga's `equation_of_state`: the states of no lattice entropy from no magnetization up to
/// the largest share, with their potentials.
pub fn equation_of_state() -> Vec<(State, Potential)> {
    let salt = salt();
    let states = linspace(0.0, LARGEST_SHARE, N_SHARES)
        .into_iter()
        .map(|shares| spin() * (MOMENT * shares) + entropy() * spin_entropy(shares));
    states.map(|state| (state, salt.potentials(state))).collect()
}

/// numga's `slab`: the crystal as a grid of `n_along` by `n_across` vertices, the vertex at
/// column `i` and row `j` numbered `i * n_across + j`.
pub fn slab(n_along: usize, n_across: usize) -> Sheet {
    let axes = [
        linspace(0.0, LENGTH, n_along),
        linspace(0.0, 1.0, n_across),
    ];
    let (topology, places) = box2([&axes[0], &axes[1]]);
    let faces: Vec<[usize; 3]> = topology.simplices(2).map(|f| [f[0], f[1], f[2]]).collect();
    let places = places.iter().map(pga2d::Point::from_vector);
    Sheet::new(places.collect(), &faces)
}

/// numga's `timeline`: the schedule of the six phases on the grid, and the vertices'
/// conductances to a reservoir with no switch closed, with the bath's (the near end's
/// vertices) and with the load's (the far end's). An end's vertices share the switch's
/// conductance by the lengths of the end they stand for, the corners half.
pub fn timeline(n_along: usize, n_across: usize) -> (Schedule, [Field<Scalar>; 3]) {
    let end_weight = |row: usize| {
        let share = if row == 0 || row == n_across - 1 {
            0.5
        } else {
            1.0
        };
        share / (n_across - 1) as f64
    };
    let links = [None, Some(0), Some(n_along - 1)].map(|end| {
        Field::from_fn(n_along * n_across, |v| {
            let (column, row) = (v / n_across, v % n_across);
            let linked = end == Some(column);
            Scalar::new(LINK_CONDUCTANCE * end_weight(row) * f64::from(u8::from(linked)))
        })
    });
    let corners = corner_fields();
    let mut schedule = Schedule {
        fields: Vec::new(),
        linked: Vec::new(),
        durations: Vec::new(),
        steps_per_frame: Vec::new(),
    };
    for phase in 0..6 {
        let (frames, steps) = (N_PHASE_FRAMES[phase], N_PHASE_STEPS[phase]);
        // A hold's intervals grow geometrically and sum to the phase's duration.
        let growths: Vec<f64> = (0..frames)
            .map(|k| PHASE_GROWTHS[phase].powf(k as f64))
            .collect();
        let total: f64 = growths.iter().sum();
        for growth in growths {
            let frame_time = PHASE_TIMES[phase] * growth / total;
            schedule.steps_per_frame.push(steps);
            schedule
                .durations
                .extend(vec![frame_time / steps as f64; steps]);
        }
        let (from, to) = (corners[PHASE_STARTS[phase]], corners[PHASE_ENDS[phase]]);
        for step in 0..frames * steps {
            let progress = (step + 1) as f64 / (frames * steps) as f64;
            schedule.fields.push(magnet_field(from, to, progress));
            schedule.linked.push(PHASE_RESERVOIRS[phase]);
        }
    }
    (schedule, links)
}

/// numga's `reservoirs`: the reservoir each vertex would be linked to, the bath's temperature
/// on the near half of the slab and the load's on the far half.
pub fn reservoirs(n_along: usize, n_across: usize) -> Field<Scalar> {
    Field::from_fn(n_along * n_across, |v| {
        // The column's place along the slab is under half the length.
        if 2 * (v / n_across) < n_along - 1 {
            Scalar::new(BATH_TEMPERATURE)
        } else {
            Scalar::new(LOAD_TEMPERATURE)
        }
    })
}

/// numga's `spin_draws`: a fixed uniform draw per vertex (the crate's generator, not numpy's).
pub fn spin_draws(n_vertices: usize) -> Vec<f64> {
    let mut rng = rng(SPIN_SEED);
    (0..n_vertices).map(|_| rng.uniform()).collect()
}

/// numga's `crystal`: the slab with its vertex cells and its conduction.
pub fn crystal(n_along: usize, n_across: usize) -> (Sheet, Lattice) {
    let sheet = slab(n_along, n_across);
    let lattice = Lattice::new(&sheet, CONDUCTIVITY);
    (sheet, lattice)
}

/// numga's `refrigerator`: the slab, its cells, and the frames of the cycle from the bath's
/// temperature in the first corner's field.
pub fn refrigerator(n_along: usize, n_across: usize) -> (Sheet, Lattice, Vec<Frame>) {
    let (sheet, lattice) = crystal(n_along, n_across);
    let (schedule, links) = timeline(n_along, n_across);
    let salt = salt();
    let initial = salt.equilibrium_state(corner_fields()[0], Scalar::new(BATH_TEMPERATURE));
    let states = Field::from_fn(n_along * n_across, |_| initial);
    let reservoirs = reservoirs(n_along, n_across);
    let frames = run(&salt, &lattice, states, &schedule, &links, &reservoirs);
    (sheet, lattice, frames)
}

/// The slab's total entropy at a frame: the vertices' entropies per spin over their cells.
pub fn total_entropy(lattice: &Lattice, frame: &Frame) -> Scalar {
    let cells = frame
        .states
        .zip_with(&lattice.dual_areas, |x, cell| cell * (temperature_unit() & x));
    cells.sum()
}
