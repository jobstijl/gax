//! numga's scenario: silicon at room temperature as a p-n junction along a bar, a planar
//! MOSFET under an insulated gate, and a period of a solar cell between the fingers of its
//! front contact; their grids, dopings and schedules of voltage and light. No drawing.
//!
//! Energies and potentials are in thermal energies (300 K), densities in the reference
//! doping, lengths in its Debye length and times in the electrons' diffusion time over it.

use gax::field::Field;
use gax::mesh::Topology;
use gax_numga_examples::signal::{haversine, wave};

use crate::devices::{diode, planar};

/// Silicon: the intrinsic density, the band gap (1.12 eV), the electrons' and the holes'
/// mobilities, the permittivity, and the carriers' lifetime.
pub const INTRINSIC: f64 = 1e-6;
pub const GAP: f64 = 43.6;
pub const MOBILITIES: [f64; 2] = [1.0, 1.0 / 3.0];
pub const PERMITTIVITY: f64 = 1.0;
pub const LIFETIME: f64 = 2.0;
/// The bar: the length of each side and the vertices' spacing.
pub const SIDE_LENGTH: f64 = 10.0;
pub const SPACING: f64 = 0.25;
/// The Newton steps: the chemical step that halves a vertex's step, and the one that ends
/// them.
pub const NEWTON: (f64, f64) = (6.0, 0.1);
/// The junction's forming, the sweep of the bias, and the light.
pub const FORMING_DT: f64 = 0.7;
pub const N_FORMING_FRAMES: usize = 100;
pub const FORWARD_BIAS: f64 = 17.5;
pub const REVERSE_BIAS: f64 = -8.0;
pub const N_SWEEP_FRAMES: usize = 100;
pub const GENERATION_RATE: f64 = 1e-5;
pub const N_LIGHTING_FRAMES: usize = 15;
/// The sun's temperature over the device's, and a volt in thermal voltages.
#[cfg_attr(not(test), allow(dead_code))] // the entropy of absorbed sunlight, numga's check
pub const SUN: f64 = 5800.0 / 300.0;
pub const VOLT: f64 = 1.0 / 0.02585;
/// The MOSFET: its half width and depth, the donor wells' edge, depth and spread, the oxide's
/// thickness and the gate's edge, the wells' doping and the oxide's permittivity; the grid's
/// spacings at the surface and at the edges, their growth with distance, and the coarsest
/// across and down.
pub const HALF_WIDTH: f64 = 20.0;
pub const DEPTH: f64 = 20.0;
pub const WELL_EDGE: f64 = 12.0;
pub const WELL_DEPTH: f64 = 4.0;
pub const WELL_SPREAD: f64 = 0.5;
pub const OXIDE_THICKNESS: f64 = 1.0;
pub const GATE_EDGE: f64 = 13.0;
pub const WELL_DOPING: f64 = 20.0;
pub const OXIDE_PERMITTIVITY: f64 = 1.0 / 3.0;
pub const SURFACE_SPACING: f64 = 0.1;
pub const EDGE_SPACING: f64 = 0.8;
pub const GROWTH: f64 = 0.6;
pub const COARSEST_ACROSS: f64 = 4.0;
pub const COARSEST_DOWN: f64 = 5.0;
/// The MOSFET's schedule: the drain's small and largest voltages, the gate's steps, and the
/// frames of the first rise of the gate, of a sweep of the drain and of a later gate step.
pub const SMALL_DRAIN: f64 = 2.0;
pub const GATE_VOLTAGES: [f64; 3] = [70.0, 85.0, 100.0];
pub const LARGEST_DRAIN: f64 = 60.0;
pub const N_RISE_FRAMES: usize = 30;
pub const N_DRAIN_FRAMES: usize = 25;
pub const N_STEP_FRAMES: usize = 6;
/// The solar cell: its depth, the emitter's depth and spread, the fingers' width, the
/// emitter's doping, the back surface's depth and doping, the carriers' lifetime, the pairs
/// the light makes at the surface and the length over which it is absorbed.
pub const CELL_DEPTH: f64 = 160.0;
pub const TOP_DEPTH: f64 = 8.0;
pub const TOP_SPREAD: f64 = 0.5;
pub const FINGER_WIDTH: f64 = 16.0;
pub const TOP_DOPING: f64 = 6.0;
pub const BACK_DEPTH: f64 = 4.0;
pub const BACK_DOPING: f64 = 1000.0;
pub const CELL_LIFETIME: f64 = 2e5;
pub const SURFACE_GENERATION: f64 = 1.5e-4;
pub const ABSORPTION_LENGTH: f64 = 50.0;
/// The cell's grid: the rows' spacing near the junction and how deep it reaches, the columns'
/// at a finger's edge, the coarsest rows and finger columns, and the columns between fingers.
pub const JUNCTION_SPACING: f64 = 0.8;
pub const JUNCTION_REACH: f64 = 12.0;
pub const FINGER_EDGE_SPACING: f64 = 0.8;
pub const COARSEST_CELL_DOWN: f64 = 12.0;
pub const COARSEST_FINGER: f64 = 2.5;
pub const N_GAP_COLUMNS: usize = 16;
/// The fingers' spacings swept, and the lighting: its frames, the highest bias, the frames
/// of the bias's rise, and the step between the three biases that track the power's peak.
pub const FINGER_SPACINGS: (f64, f64, usize) = (40.0, 480.0, 50);
pub const N_LIGHT_FRAMES: usize = 12;
pub const HIGHEST_BIAS: f64 = 26.15;
pub const N_BIAS_FRAMES: usize = 40;
pub const BIAS_STEP: f64 = 1.5;

/// numpy's `linspace`: `count` values from `start` to `stop`, `start + k * step`, the last
/// `stop` itself.
pub fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let step = (stop - start) / (count - 1) as f64;
    let value = |k: usize| {
        if k == count - 1 {
            stop
        } else {
            start + k as f64 * step
        }
    };
    (0..count).map(value).collect()
}

/// numpy's `interp`: the piecewise-linear curve through `(xs, ys)` at `x`, within its ends.
fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let j = xs.iter().rposition(|&knot| knot <= x).unwrap_or(0);
    let slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
    slope * (x - xs[j]) + ys[j]
}

/// numga's `neutral_potentials`: the electrons' chemical potential where the carriers
/// balance the net `doping`, `n - p = 2 intrinsic sinh(mu) = doping` (the holes' is minus it).
pub fn neutral_potential(doping: f64) -> f64 {
    (doping / (2.0 * INTRINSIC)).asinh()
}

/// A uniform field over `count` sites.
fn uniform(count: usize, value: f64) -> Field<diode::Scalar> {
    Field::from_fn(count, |_| diode::Scalar::new(value))
}

// --- the diode -------------------------------------------------------------------------

/// The p-n junction's bar: the device, its two ends held, the vertices' places, the two
/// neutral halves before they meet, and the ends' potentials with the bar wired closed.
pub struct Bar {
    pub device: diode::Device,
    pub held: diode::Held,
    pub places: Vec<f64>,
    pub slab: Field<diode::Potentials>,
    pub wired: Field<diode::Potentials>,
}

/// numga's `bias_sweep`: the bias at each frame, at a steady speed from nothing to the
/// forward bias, into reverse, and back.
pub fn bias_sweep() -> Vec<f64> {
    let turns = [0.0, FORWARD_BIAS, REVERSE_BIAS, 0.0];
    let mut reach = vec![0.0];
    for pair in turns.windows(2) {
        reach.push(reach[reach.len() - 1] + (pair[1] - pair[0]).abs());
    }
    let ends = linspace(0.0, reach[3], N_SWEEP_FRAMES);
    ends.into_iter()
        .map(|x| interp(x, &reach, &turns))
        .collect()
}

/// numga's `lit_bias_sweep`: the light turned on at short circuit, then the sweep in the
/// light: the bias and the share of the light at each frame.
pub fn lit_bias_sweep() -> (Vec<f64>, Vec<f64>) {
    let fractions = linspace(1.0 / N_LIGHTING_FRAMES as f64, 1.0, N_LIGHTING_FRAMES);
    let mut biases = vec![0.0; N_LIGHTING_FRAMES];
    biases.extend(bias_sweep());
    let shares = fractions.into_iter().chain(vec![1.0; N_SWEEP_FRAMES]);
    (biases, shares.collect())
}

/// numga's `bar`, `junction` and `silicon`: a bar of silicon, acceptors on the first half
/// and donors on the second, each half neutral; and the ends' potentials once a wire joins
/// them, the p end lowered by the built-in voltage.
pub fn junction() -> Bar {
    use diode::{Potentials, Scalar, n, p, t, time};
    let n_vertices = (2.0 * SIDE_LENGTH / SPACING).round() as usize;
    let places: Vec<f64> = (0..n_vertices)
        .map(|k| (k as f64 - (n_vertices - 1) as f64 / 2.0) * SPACING)
        .collect();
    let doping: Vec<f64> = places.iter().map(|x| x.signum()).collect();
    let vertices: Field<diode::Point> = places.iter().map(|&x| diode::vertex(x)).collect();
    let topology = Topology::<2>::chains(&[n_vertices]);
    let n_edges = topology.len(1);
    let slab: Field<Potentials> = (doping.iter())
        .map(|&d| (n() - p()) * neutral_potential(d))
        .collect();
    let dopants = doping.iter().map(|&d| time() * d).collect();
    let ends = [0, n_vertices - 1];
    let built_in = neutral_potential(doping[n_vertices - 1]) - neutral_potential(doping[0]);
    let wired = [slab.site(ends[0]) - t() * built_in, slab.site(ends[1])];
    let all = |value: f64| Field::from_fn(n_edges, |_| Scalar::new(value));
    Bar {
        device: diode::Device::new(
            topology,
            &vertices,
            all(PERMITTIVITY),
            all(1.0),
            dopants,
            INTRINSIC,
            MOBILITIES,
            1.0 / LIFETIME,
        ),
        held: diode::Held::new(&[&ends], n_vertices),
        places,
        slab,
        wired: wired.into_iter().collect(),
    }
}

/// numga's `junction_formation`: the potentials as the two neutral halves relax into the
/// junction's equilibrium, the slab first and then `n_frames` implicit steps.
pub fn junction_formation(bar: &Bar, n_frames: usize) -> Vec<Field<diode::Potentials>> {
    let dark = uniform(bar.places.len(), 0.0);
    let mut states = vec![bar.slab.clone()];
    for frame in 0..n_frames {
        let (device, last) = (&bar.device, &states[frame]);
        states.push(device.solved(&bar.held, last, &bar.wired, &dark, FORMING_DT, NEWTON));
    }
    states
}

/// numga's `biased_states`: the steady states over the biases of the p end, each under a
/// uniform generation of pairs, from `start` (which comes first).
pub fn biased_states(
    bar: &Bar,
    start: &Field<diode::Potentials>,
    biases: &[f64],
    generations: &[f64],
) -> Vec<Field<diode::Potentials>> {
    let mut states = vec![start.clone()];
    for (frame, (&bias, &generation)) in biases.iter().zip(generations).enumerate() {
        let contact = [bar.wired.site(0) + diode::t() * bias, bar.wired.site(1)];
        let (contact, lit) = (
            contact.into_iter().collect(),
            uniform(bar.places.len(), generation),
        );
        let device = &bar.device;
        let state = device.solved(
            &bar.held,
            &states[frame],
            &contact,
            &lit,
            f64::INFINITY,
            NEWTON,
        );
        states.push(state);
    }
    states
}

/// The bar's voltage from the p end to the n end and the current entering the n end.
pub fn bar_terminal(
    bar: &Bar,
    potentials: &Field<diode::Potentials>,
) -> (diode::Scalar, diode::Scalar) {
    let last = bar.places.len() - 1;
    bar.device.terminal(&[0], &[last], potentials)
}

// --- the grids of the planar devices -------------------------------------------------------

/// numga's `graded_places`: coordinates from nothing to `stop`, their step `finest[k]` at
/// `fine_places[k]` and growing with the distance from it, at most `coarsest`.
fn graded_places(stop: f64, fine_places: &[f64], finest: &[f64], coarsest: f64) -> Vec<f64> {
    let mut places = vec![0.0];
    while places[places.len() - 1] < stop {
        let position = places[places.len() - 1];
        let steps = fine_places.iter().zip(finest);
        let near = steps.map(|(&place, &fine)| fine + GROWTH * (position - place).abs());
        places.push(position + near.fold(coarsest, f64::min));
    }
    let last = places[places.len() - 1];
    places
        .into_iter()
        .map(|place| place * stop / last)
        .collect()
}

/// A grid of rows and columns as numga's `Simplicial.grid((rows, columns))` with
/// `meshgrid(columns, rows)`: the vertex of row `r` and column `c` is `r * columns + c`.
fn grid(columns: &[f64], rows: &[f64]) -> (Topology<3>, Field<planar::Point>) {
    let vertices = rows.iter().flat_map(|&up| {
        columns
            .iter()
            .map(move |&across| planar::vertex(across, up))
    });
    (
        Topology::<3>::grid([rows.len(), columns.len()]),
        vertices.collect(),
    )
}

/// A planar device's section: the device with its contacts held, the grid's columns and
/// rows, the vertices' points, each contact's vertices, and the neutral potentials.
pub struct Section {
    pub device: planar::Device,
    pub held: planar::Held,
    #[cfg_attr(not(test), allow(dead_code))] // the tests hold the grid against numga's
    pub columns: Vec<f64>,
    #[cfg_attr(not(test), allow(dead_code))] // the tests hold the grid against numga's
    pub rows: Vec<f64>,
    pub vertices: Field<planar::Point>,
    pub contacts: Vec<Vec<usize>>,
    pub neutral: Field<planar::Potentials>,
    /// The net doping at each vertex, and the pairs the full light makes there.
    pub doping: Vec<f64>,
    pub generation: Field<planar::Scalar>,
}

impl Section {
    /// The contacts' potentials with the voltages added along time, a voltage per contact.
    pub fn contact_potentials(&self, voltages: &[f64]) -> Field<planar::Potentials> {
        let held = (self.contacts.iter().zip(voltages)).flat_map(|(contact, &voltage)| {
            (contact.iter()).map(move |&v| self.neutral.site(v) + planar::t() * voltage)
        });
        held.collect()
    }

    /// The steady states over frames of contact voltages and shares of the light, each
    /// from the one before, the first from `start` (which is not among them).
    pub fn steady(
        &self,
        device: &planar::Device,
        start: &Field<planar::Potentials>,
        frames: impl IntoIterator<Item = (Vec<f64>, f64)>,
    ) -> Vec<Field<planar::Potentials>> {
        let mut states: Vec<Field<planar::Potentials>> = Vec::new();
        for (voltages, share) in frames {
            let contact = self.contact_potentials(&voltages);
            let lit = self.generation.map(|pairs| pairs * share);
            let last = states.last().unwrap_or(start);
            let state = device.solved(&self.held, last, &contact, &lit, f64::INFINITY, NEWTON);
            states.push(state);
        }
        states
    }
}

// --- the MOSFET ------------------------------------------------------------------------------

/// numga's `section` and `transistor`: the MOSFET's cross-section, a p substrate with two
/// donor wells under the source and the drain, and an oxide row on top under the gate. The
/// contacts are the source, the drain, the body along the bottom and the gate on the oxide.
pub fn transistor() -> Section {
    use planar::{Scalar, n, p, t, time};
    let half = graded_places(
        HALF_WIDTH,
        &[WELL_EDGE, GATE_EDGE],
        &[EDGE_SPACING, EDGE_SPACING],
        COARSEST_ACROSS,
    );
    let columns: Vec<f64> = (half.iter().skip(1).rev().map(|x| -x))
        .chain(half.iter().copied())
        .collect();
    let depths = graded_places(
        DEPTH,
        &[0.0, WELL_DEPTH],
        &[SURFACE_SPACING, EDGE_SPACING],
        COARSEST_DOWN,
    );
    let rows: Vec<f64> = (depths.iter().rev().map(|d| -d))
        .chain([OXIDE_THICKNESS])
        .collect();
    let (n_rows, n_columns) = (rows.len(), columns.len());
    let (topology, vertices) = grid(&columns, &rows);
    // The top row is the oxide's, the one under it the silicon's surface.
    let place = |v: usize| (v / n_columns, columns[v % n_columns]);
    let oxide: Vec<bool> = (topology.simplices(2))
        .map(|face| face.iter().any(|&v| place(v).0 == n_rows - 1))
        .collect();
    let doping: Vec<f64> = (0..n_rows * n_columns)
        .map(|v| {
            let (row, across) = place(v);
            let up = rows[row].min(0.0);
            let lateral = (1.0 + ((across.abs() - WELL_EDGE) / WELL_SPREAD).tanh()) / 2.0;
            let vertical = (1.0 + ((up + WELL_DEPTH) / WELL_SPREAD).tanh()) / 2.0;
            WELL_DOPING * lateral * vertical - 1.0
        })
        .collect();
    let all = 0..n_rows * n_columns;
    let on = |keep: &dyn Fn(usize, f64) -> bool| -> Vec<usize> {
        all.clone()
            .filter(|&v| keep(place(v).0, place(v).1))
            .collect()
    };
    let contacts = vec![
        on(&|row, across| row >= n_rows - 2 && across <= -GATE_EDGE),
        on(&|row, across| row >= n_rows - 2 && across >= GATE_EDGE),
        on(&|row, _| row == 0),
        on(&|row, across| row == n_rows - 1 && across.abs() < GATE_EDGE),
    ];
    let substrate = neutral_potential(-1.0);
    let neutral = Field::from_fn(doping.len(), |v| {
        if contacts[3].contains(&v) {
            t() * substrate
        } else {
            let chemical = neutral_potential(doping[v]);
            (t() + n() - p()) * chemical
        }
    });
    let filled = |inside: f64, outside: f64| -> Field<Scalar> {
        let values = oxide.iter().map(|&o| if o { inside } else { outside });
        values.map(Scalar::new).collect()
    };
    let device = planar::Device::new(
        topology,
        &vertices,
        filled(OXIDE_PERMITTIVITY, PERMITTIVITY),
        filled(0.0, 1.0),
        doping.iter().map(|&d| time() * d).collect(),
        INTRINSIC,
        MOBILITIES,
        1.0 / LIFETIME,
    );
    let sites: Vec<&[usize]> = contacts.iter().map(Vec::as_slice).collect();
    Section {
        held: planar::Held::new(&sites, doping.len()),
        generation: Field::from_fn(doping.len(), |_| Scalar::new(0.0)),
        device,
        columns,
        rows,
        vertices,
        contacts,
        neutral,
        doping,
    }
}

/// numga's `gate_drain_schedule`: the gate's and the drain's voltages at each frame, and the
/// output curve the frame lies on, if any. The gate steps up three times; after each the
/// drain sweeps, out and back in turn.
pub fn gate_drain_schedule() -> (Vec<f64>, Vec<f64>, Vec<Option<usize>>) {
    let (mut gates, mut drains, mut curves) = (Vec::new(), Vec::new(), Vec::new());
    let ends = [SMALL_DRAIN, LARGEST_DRAIN];
    let mut start = 0.0;
    for (curve, &gate) in GATE_VOLTAGES.iter().enumerate() {
        let n_frames = if curve == 0 {
            N_RISE_FRAMES
        } else {
            N_STEP_FRAMES
        };
        let (near, far) = (ends[curve % 2], ends[1 - curve % 2]);
        gates.extend(linspace(start, gate, n_frames + 1).into_iter().skip(1));
        gates.extend(vec![gate; N_DRAIN_FRAMES]);
        drains.extend(vec![near; n_frames]);
        drains.extend(linspace(near, far, N_DRAIN_FRAMES + 1).into_iter().skip(1));
        curves.extend((0..n_frames).map(|k| (k == n_frames - 1).then_some(curve)));
        curves.extend(vec![Some(curve); N_DRAIN_FRAMES]);
        start = gate;
    }
    (gates, drains, curves)
}

/// numga's `transistor_states`: the MOSFET's steady states over the gate's and the drain's
/// voltages, the source and the body grounded, from the neutral potentials.
pub fn transistor_states(
    section: &Section,
    gates: &[f64],
    drains: &[f64],
) -> Vec<Field<planar::Potentials>> {
    let frames =
        (gates.iter().zip(drains)).map(|(&gate, &drain)| (vec![0.0, drain, 0.0, gate], 0.0));
    section.steady(&section.device, &section.neutral, frames)
}

/// The MOSFET's voltage from the drain to the source and the current entering the source.
pub fn transistor_terminal(
    section: &Section,
    potentials: &Field<planar::Potentials>,
) -> (planar::Scalar, planar::Scalar) {
    let (source, drain) = (&section.contacts[0], &section.contacts[1]);
    section.device.terminal(drain, source, potentials)
}

// --- the solar cell --------------------------------------------------------------------------

/// numga's `finger_spacings`: the periods swept, evenly spaced in the logarithm.
pub fn finger_spacings() -> Vec<f64> {
    let (from, to, count) = FINGER_SPACINGS;
    let logs = linspace(from.ln(), to.ln(), count);
    logs.into_iter().map(f64::exp).collect()
}

/// The columns under half a finger, from its edge outward to its middle at the period's end.
fn finger_columns() -> Vec<f64> {
    let half = FINGER_WIDTH / 2.0;
    let graded = graded_places(half, &[0.0], &[FINGER_EDGE_SPACING], COARSEST_FINGER);
    graded.into_iter().rev().map(|x| half - x).collect()
}

/// numga's `cell_places`: the columns and the rows of one period of the cell at a spacing of
/// the fingers. The rows are fine through the junction under the surface and at the back
/// surface; the columns are graded under the half fingers at both ends and clustered toward
/// them in between.
pub fn cell_axes(finger_spacing: f64) -> (Vec<f64>, Vec<f64>) {
    let n_fine = (JUNCTION_REACH / JUNCTION_SPACING).ceil() as usize;
    let fine_depths: Vec<f64> = (0..n_fine)
        .map(|k| k as f64 * JUNCTION_SPACING)
        .chain([CELL_DEPTH - BACK_DEPTH])
        .collect();
    let finest = vec![JUNCTION_SPACING; fine_depths.len()];
    let depths = graded_places(CELL_DEPTH, &fine_depths, &finest, COARSEST_CELL_DOWN);
    let rows = depths.into_iter().rev().map(|d| -d).collect();
    let half = FINGER_WIDTH / 2.0;
    let under_finger = finger_columns();
    let steps = linspace(0.0, 1.0, N_GAP_COLUMNS + 1);
    let between = (steps[1..N_GAP_COLUMNS].iter())
        .map(|step| haversine(core::f64::consts::PI * step))
        .map(|step| half + (finger_spacing - FINGER_WIDTH) * step);
    let columns = (under_finger.iter().copied())
        .chain(between)
        .chain(under_finger.iter().rev().map(|x| finger_spacing - x));
    (columns.collect(), rows)
}

/// The cell's device on the grid of a spacing: all silicon, with the cell's lifetime.
fn cell_device(
    columns: &[f64],
    rows: &[f64],
    doping: &[f64],
) -> (planar::Device, Field<planar::Point>) {
    let (topology, vertices) = grid(columns, rows);
    let n_faces = topology.len(2);
    let all = |value: f64| Field::from_fn(n_faces, |_| planar::Scalar::new(value));
    let device = planar::Device::new(
        topology,
        &vertices,
        all(PERMITTIVITY),
        all(1.0),
        doping.iter().map(|&d| planar::time() * d).collect(),
        INTRINSIC,
        MOBILITIES,
        1.0 / CELL_LIFETIME,
    );
    (device, vertices)
}

/// numga's `period_grid` and `solar_period`: one period of the solar cell at a spacing of
/// the fingers, a p base under an n emitter with a heavily doped back surface. The contacts
/// are the two half fingers on top and the back; the light makes pairs between the fingers,
/// fewer with depth.
pub fn solar_period(finger_spacing: f64) -> Section {
    use planar::{Scalar, n, p, t};
    let (columns, rows) = cell_axes(finger_spacing);
    let (n_rows, n_columns) = (rows.len(), columns.len());
    let n_finger = finger_columns().len();
    let shadowed = |column: usize| column < n_finger || column >= n_columns - n_finger;
    let doping: Vec<f64> = (0..n_rows * n_columns)
        .map(|v| {
            let up = rows[v / n_columns];
            let top = (1.0 + ((up + TOP_DEPTH) / TOP_SPREAD).tanh()) / 2.0;
            let back = (1.0 - ((up + CELL_DEPTH - BACK_DEPTH) / TOP_SPREAD).tanh()) / 2.0;
            1.0 + BACK_DOPING * back - TOP_DOPING * top
        })
        .collect();
    let (device, vertices) = cell_device(&columns, &rows, &doping);
    let fingers = (0..n_columns).filter(|&c| shadowed(c));
    let contacts = vec![
        fingers.map(|c| (n_rows - 1) * n_columns + c).collect(),
        (0..n_columns).collect(),
    ];
    let neutral = (doping.iter())
        .map(|&d| (t() + n() - p()) * neutral_potential(d))
        .collect();
    let generation = Field::from_fn(doping.len(), |v| {
        let depth_profile = ((planar::y() & vertices.site(v)).s() / ABSORPTION_LENGTH).exp();
        let lit = if shadowed(v % n_columns) { 0.0 } else { 1.0 };
        Scalar::new(lit * SURFACE_GENERATION * depth_profile)
    });
    let sites: Vec<&[usize]> = contacts.iter().map(Vec::as_slice).collect();
    Section {
        held: planar::Held::new(&sites, doping.len()),
        device,
        columns,
        rows,
        vertices,
        contacts,
        neutral,
        doping,
        generation,
    }
}

/// numga's `lighting_biases`: in the dark at short circuit, the light turned on, then the
/// fingers' bias raised to open circuit, eased by a sine: the bias and the light's share at
/// each frame.
pub fn lighting_biases() -> (Vec<f64>, Vec<f64>) {
    let fractions = linspace(1.0 / N_LIGHT_FRAMES as f64, 1.0, N_LIGHT_FRAMES);
    let rise = linspace(0.0, 1.0, N_BIAS_FRAMES + 1);
    let rise = (rise.iter().skip(1)).map(|x| HIGHEST_BIAS * wave(core::f64::consts::FRAC_PI_2 * x));
    let biases = vec![0.0; 1 + N_LIGHT_FRAMES].into_iter().chain(rise);
    let shares = [0.0]
        .into_iter()
        .chain(fractions)
        .chain(vec![1.0; N_BIAS_FRAMES]);
    (biases.collect(), shares.collect())
}

/// numga's `solar_steady`: the cell's steady states over the fingers' biases and the light's
/// shares, the back grounded.
pub fn solar_steady(
    period: &Section,
    device: &planar::Device,
    start: &Field<planar::Potentials>,
    biases: &[f64],
    shares: &[f64],
) -> Vec<Field<planar::Potentials>> {
    let frames = (biases.iter().zip(shares)).map(|(&bias, &share)| (vec![bias, 0.0], share));
    period.steady(device, start, frames)
}

/// numga's `cell_terminal`: the cell's voltage, the fingers above the back, and the current
/// it delivers.
pub fn cell_terminal(
    period: &Section,
    device: &planar::Device,
    potentials: &Field<planar::Potentials>,
) -> (planar::Scalar, planar::Scalar) {
    let (voltage, current) = device.terminal(&period.contacts[0], &period.contacts[1], potentials);
    (voltage, -current)
}

/// numga's `solar_power`: the power delivered per unit length of the front surface.
pub fn solar_power(
    period: &Section,
    device: &planar::Device,
    finger_spacing: f64,
    potentials: &Field<planar::Potentials>,
) -> planar::Scalar {
    let (voltage, current) = cell_terminal(period, device, potentials);
    voltage * current * (1.0 / finger_spacing)
}

/// numga's `power_peak`: the sample of the highest power away from the ends, and the bias of
/// the peak of the parabola through it and its neighbours (within a step and a half).
pub fn power_peak(biases: &[f64], powers: &[planar::Scalar]) -> (usize, f64) {
    let inner = 1..powers.len() - 1;
    let best = inner.fold(1, |best, k| {
        if powers[k].s() > powers[best].s() {
            k
        } else {
            best
        }
    });
    let (low, middle, high) = (powers[best - 1].s(), powers[best].s(), powers[best + 1].s());
    let step = (biases[best + 1] - biases[best - 1]) / 2.0;
    let offset = (low - high) / (2.0 * (low - 2.0 * middle + high));
    (best, biases[best] + step * offset.clamp(-1.5, 1.5))
}

/// A spacing of the sweep: the period's width, the vertices there, near the
/// power's peak the holes' flow in each triangle, and the power the cell delivers.
pub struct Spaced {
    pub finger_spacing: f64,
    pub vertices: Field<planar::Point>,
    pub hole_flow: Field<planar::Along>,
    pub power: planar::Scalar,
}

/// numga's `finger_sweep`: the cell near its maximum power at each spacing of the fingers.
/// The grid keeps its triangles and its doping and stretches between the fingers; three
/// steady states a step of bias apart, each from the one before, give the parabola whose
/// peak is the next spacing's middle bias.
pub fn finger_sweep(
    period: &Section,
    start: &Field<planar::Potentials>,
    mut bias: f64,
    spacings: &[f64],
) -> Vec<Spaced> {
    let mut potentials = start.clone();
    let mut sweep = Vec::with_capacity(spacings.len());
    for &finger_spacing in spacings {
        let (columns, rows) = cell_axes(finger_spacing);
        let (device, vertices) = cell_device(&columns, &rows, &period.doping);
        let trial = [bias - BIAS_STEP, bias, bias + BIAS_STEP];
        let states = solar_steady(period, &device, &potentials, &trial, &[1.0; 3]);
        let power = |state| solar_power(period, &device, finger_spacing, state);
        let powers: Vec<planar::Scalar> = states.iter().map(power).collect();
        bias = power_peak(&trial, &powers).1;
        potentials = states[1].clone();
        let [_, hole_flow] = device.carrier_flows(&potentials);
        sweep.push(Spaced {
            finger_spacing,
            vertices,
            hole_flow,
            power: powers[1],
        });
    }
    sweep
}
