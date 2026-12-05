//! numga's tests of the three devices and the checks of its `main`, and the port's own
//! against the oracle's numbers (`fixtures/numga_semiconductor_devices.txt`, written by
//! `docs/research/experiments/numga_semiconductor_devices.py`).

use gax::ApproxEq;
use gax::field::{Field, jacobian_of_terms};
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::testing::larger;

use crate::scenes::{
    FORMING_DT, GAP, GENERATION_RATE, N_FORMING_FRAMES, N_SWEEP_FRAMES, SUN, Section, bar_terminal,
    bias_sweep, biased_states, cell_terminal, finger_spacings, finger_sweep, gate_drain_schedule,
    junction, junction_formation, lighting_biases, lit_bias_sweep, power_peak, solar_period,
    solar_power, solar_steady, transistor, transistor_states, transistor_terminal,
};

fn fixture() -> Fixture {
    Fixture::parse(include_str!(
        "../../../fixtures/numga_semiconductor_devices.txt"
    ))
}

/// The largest difference of the numbers from the oracle's, each over the oracle's size or
/// over `floor` where it is smaller.
fn off(mine: impl IntoIterator<Item = f64>, oracle: &[f64], floor: f64) -> f64 {
    let mine: Vec<f64> = mine.into_iter().collect();
    assert_eq!(mine.len(), oracle.len());
    let differences = (mine.iter().zip(oracle)).map(|(a, b)| (a - b).abs() / b.abs().max(floor));
    differences.fold(0.0, larger)
}

/// A comparison with the oracle holds: its largest difference is under the tolerance.
#[track_caller]
fn held(what: &str, miss: f64, tolerance: f64) {
    assert!(
        miss < tolerance,
        "{what}: off by {miss:e}, held to {tolerance:e}"
    );
}

/// Whether the whole numbers are the fixture's.
fn same(mine: impl IntoIterator<Item = usize>, oracle: &[f64]) -> bool {
    mine.into_iter()
        .map(|k| k as f64)
        .eq(oracle.iter().copied())
}

/// The body's tests, once for each algebra: the readings the fixture lists, and the tangent
/// against jets.
macro_rules! on_algebra {
    ($algebra:ident) => {
        pub mod $algebra {
            use super::*;
            use crate::devices::$algebra::{
                Device, Flux, N, Parcel, Potentials, Scalar, carriers, counts, heat, light, n, p,
                t, time,
            };

            /// A field of potentials as the fixture lists it: each vertex's electric
            /// potential and its two chemical potentials.
            pub fn readings(potentials: &Field<Potentials>) -> Vec<f64> {
                let [electrons, holes] = counts();
                let read = |x: Potentials| [(x & time()).s(), (x & electrons).s(), (x & holes).s()];
                potentials.iter().flat_map(read).collect()
            }

            /// The units pair to one with the planes they are the duals of, as numga's.
            pub fn units_pair_to_one() {
                let [electrons, holes] = counts();
                assert_eq!((t() & time()).s(), 1.0);
                assert_eq!((n() & electrons).s(), 1.0);
                assert_eq!((p() & holes).s(), 1.0);
                assert_eq!((crate::devices::$algebra::h() & heat()).s(), 1.0);
                assert_eq!((crate::devices::$algebra::l() & light()).s(), 1.0);
                let [electron, hole] = carriers();
                assert_eq!((t() & electron).s(), -1.0);
                assert_eq!((t() & hole).s(), 1.0);
            }

            /// The hand-written tangent against jets of the terms it is the tangent of, at
            /// the potentials: the simplices' fluxes by `jacobian_of_terms` (both applied to
            /// random steps of the potentials), and each cell's own terms by a jet Jacobian
            /// (both applied to the three unit potentials). Returns the largest differences,
            /// each over the largest value compared.
            pub fn tangent_misses(
                device: &Device,
                potentials: &Field<Potentials>,
                dt: f64,
            ) -> [f64; 2] {
                let terms: Vec<[usize; N]> = (0..device.corners.outputs())
                    .map(|f| core::array::from_fn(|k| device.corners.site(f, k)))
                    .collect();
                let (_, by_jets) = jacobian_of_terms(
                    &terms,
                    |f, corners| {
                        device.carrier_flux(f, corners) + device.displacement_flux(f, corners)
                    },
                    potentials,
                );
                let by_hand = device.flux_response(potentials);
                let mut rng = rng(7);
                let (mut miss, mut size) = (0.0, 0.0);
                for _ in 0..3 {
                    let step: Field<Potentials> = (0..potentials.len())
                        .map(|_| Potentials::new(rng.normal(), rng.normal(), rng.normal()))
                        .collect();
                    let (hand, jets) = (by_hand.of(&step), by_jets.of(&step));
                    for (a, b) in hand.iter().zip(jets.iter()) {
                        miss = larger(miss, a.max_abs_diff(&b));
                        size = larger(size, b.max_abs_diff(&Flux::zero()));
                    }
                }
                let cells = device.cell_response(potentials, dt);
                let previous = device.parcels(potentials);
                let (mut cell_miss, mut cell_size) = (0.0, 0.0);
                for v in 0..potentials.len() {
                    let generation = Scalar::new(1e-5);
                    let (_, jets) = gax::jet::jacobian(
                        |x| device.cell_terms(v, x, previous.site(v) * 0.5, generation, dt),
                        potentials.site(v),
                    );
                    for unit in [t(), n(), p()] {
                        let (a, b): (Parcel, Parcel) = (cells.site(v).of(unit), jets.of(unit));
                        cell_miss = larger(cell_miss, a.max_abs_diff(&b));
                        cell_size = larger(cell_size, b.max_abs_diff(&Parcel::zero()));
                    }
                }
                [miss / size, cell_miss / cell_size]
            }
        }
    };
}

on_algebra!(diode);
on_algebra!(planar);

#[test]
fn the_units_pair_to_one() {
    assert_eq!(fixture().numbers("diode_units"), [1.0; 5]);
    diode::units_pair_to_one();
    planar::units_pair_to_one();
}

/// The diode's forming and its dark sweep (which the lit sweep starts from).
fn dark_diode() -> (
    crate::scenes::Bar,
    Vec<Field<crate::devices::diode::Potentials>>,
    Vec<Field<crate::devices::diode::Potentials>>,
) {
    let bar = junction();
    let forming = junction_formation(&bar, N_FORMING_FRAMES);
    let dark = biased_states(
        &bar,
        &forming[N_FORMING_FRAMES],
        &bias_sweep(),
        &[0.0; N_SWEEP_FRAMES],
    );
    (bar, forming, dark)
}

/// numga's `test_diode`: one step of the junction's forming and one steady state at no bias;
/// there transport and recombination make no less entropy than `-1e-12` anywhere and, in the
/// dark, absorption none within `1e-12`; and a frame draws.
#[test]
fn diode() {
    let bar = junction();
    let forming = junction_formation(&bar, 1);
    assert_eq!(forming.len(), 2);
    let states = biased_states(&bar, &forming[1], &[0.0], &[0.0]);
    let dark = Field::from_fn(bar.places.len(), |_| {
        crate::devices::diode::Scalar::new(0.0)
    });
    let (transport, recombination, absorption) =
        bar.device.entropy_production(&states[1], &dark, GAP, SUN);
    assert!(transport.iter().all(|s| s.s() >= -1e-12));
    assert!(recombination.iter().all(|s| s.s() >= -1e-12));
    assert!(absorption.iter().all(|s| s.s().abs() < 1e-12));
    let brief = crate::Lengths {
        forming: 1,
        sweep: 1,
        mosfet: 1,
        lighting: 1,
        spacings: 0,
    };
    let scene = crate::Scene::new(&brief);
    gax_numga_examples::app::assert_draws_with(crate::draw, &scene, 0.0);
}

/// The bar, its neutral halves and its wired ends are numga's.
#[test]
fn the_bar_is_numgas() {
    use crate::devices::diode::{t, x};
    let fixture = fixture();
    let bar = junction();
    held(
        "diode_places",
        off(
            bar.places.iter().copied(),
            fixture.numbers("diode_places"),
            1.0,
        ),
        1e-15,
    );
    let dopants = bar.device.dopants.iter().map(|d| (t() & d).s());
    held(
        "diode_dopants",
        off(dopants, fixture.numbers("diode_dopants"), 1.0),
        1e-15,
    );
    let volumes = bar.device.volumes.iter().map(|v| v.s());
    held(
        "diode_volumes",
        off(volumes, fixture.numbers("diode_volumes"), 1.0),
        1e-14,
    );
    held(
        "diode_slab",
        off(
            diode::readings(&bar.slab),
            fixture.numbers("diode_slab"),
            1.0,
        ),
        1e-15,
    );
    held(
        "diode_wired",
        off(
            diode::readings(&bar.wired),
            fixture.numbers("diode_wired"),
            1.0,
        ),
        1e-15,
    );
    // An edge's gradients read one along it, up at its far corner and down at its near one.
    for f in 0..bar.device.corners.outputs() {
        let along = crate::devices::diode::vertex(1.0) - crate::devices::diode::vertex(0.0);
        let [near, far] = [0, 1].map(|k| (bar.device.gradients[k].site(f) & along).s());
        assert!(
            (far - 4.0).abs() < 1e-12 && (near + 4.0).abs() < 1e-12,
            "{near} {far}"
        );
        assert_eq!((x() & along).s(), 1.0);
    }
}

/// The junction's forming, the dark sweep and the lit one are numga's: the states at chosen
/// frames, the bands of the formed junction, and the terminal's voltage and current at every
/// frame of both sweeps (each over its own size or over `1e-6`: the currents span ten orders
/// of magnitude, and near no bias they are the solver's rounding). The steady states agree to
/// `1e-14`. The first frames of the forming do not, and cannot: from the two halves' jump the
/// first time step's Newton steps are wild (a chemical step of 175 at the second), the
/// densities after it are huge, and the balance's cancellations leave rounding that the rows'
/// weights (one over a density) make the next step's size; the port's first two Newton steps
/// are numga's to `1e-12`, and from the third each goes its own way to the same tolerance of a
/// tenth. The frames differ by 6e-4, 5e-5, 3e-7 and 7e-11 as the junction settles, and are
/// held to ten times that; the dark sweep's first frame is the forming's last, and its small
/// remaining current (6e-7) differs by 2e-6 of itself, held to `1e-5`. The entropy made is
/// compared over its size or over `1e-12`: the transport's differs by 1e-8 where it is that
/// small. The checks of numga's `main` on the diode are here: in the
/// middle of the dark sweep, at forward bias, transport and recombination make entropy
/// everywhere, and at the end of the lit sweep so does the absorption of sunlight.
#[test]
fn the_diode_is_numgas() {
    let fixture = fixture();
    let (bar, forming, dark) = dark_diode();
    for (frame, tolerance) in [(1, 6e-3), (2, 5e-4), (50, 3e-6), (100, 1e-9)] {
        let oracle = fixture.numbers(&format!("diode_forming_{frame}"));
        let miss = off(diode::readings(&forming[frame]), oracle, 1.0);
        held(&format!("forming {frame}"), miss, tolerance);
    }
    let bands = (forming[100].iter())
        .flat_map(|x| crate::devices::diode::band_energies(x, GAP).map(|e| e.s()));
    held(
        "diode_bands_100",
        off(bands, fixture.numbers("diode_bands_100"), 1.0),
        1e-9,
    );
    held(
        "diode_biases",
        off(bias_sweep(), fixture.numbers("diode_biases"), 1.0),
        1e-14,
    );
    let terminals = |states: &[Field<crate::devices::diode::Potentials>]| -> Vec<f64> {
        let readings = states.iter().map(|state| bar_terminal(&bar, state));
        readings
            .flat_map(|(voltage, current)| [voltage.s(), current.s()])
            .collect()
    };
    let (mine, oracle) = (terminals(&dark), fixture.numbers("diode_dark_terminals"));
    let miss = off(mine[..2].iter().copied(), &oracle[..2], 1e-6);
    held("the formed junction's terminal", miss, 1e-5);
    held(
        "dark terminals",
        off(mine[2..].iter().copied(), &oracle[2..], 1e-6),
        1e-9,
    );
    for frame in [1, 50, 100] {
        let oracle = fixture.numbers(&format!("diode_dark_{frame}"));
        let miss = off(diode::readings(&dark[frame]), oracle, 1.0);
        held(&format!("dark {frame}"), miss, 1e-12);
    }
    let (biases, shares) = lit_bias_sweep();
    held(
        "diode_lit_biases",
        off(
            biases.iter().copied(),
            fixture.numbers("diode_lit_biases"),
            1.0,
        ),
        1e-14,
    );
    held(
        "diode_lit_shares",
        off(
            shares.iter().copied(),
            fixture.numbers("diode_lit_shares"),
            1.0,
        ),
        1e-15,
    );
    let generations: Vec<f64> = shares.iter().map(|share| GENERATION_RATE * share).collect();
    let lit = biased_states(&bar, &dark[N_SWEEP_FRAMES], &biases, &generations);
    let miss = off(
        terminals(&lit),
        fixture.numbers("diode_lit_terminals"),
        1e-6,
    );
    held("lit terminals", miss, 1e-8);
    let last = lit.len() - 1;
    let oracle = fixture.numbers(&format!("diode_lit_{last}"));
    held(
        "the last lit state",
        off(diode::readings(&lit[last]), oracle, 1.0),
        1e-12,
    );
    // numga's checks.
    let uniform = |value: f64| {
        Field::from_fn(bar.places.len(), |_| {
            crate::devices::diode::Scalar::new(value)
        })
    };
    let (transport, recombination, _) =
        bar.device
            .entropy_production(&dark[dark.len() / 2], &uniform(0.0), GAP, SUN);
    assert!(transport.iter().all(|s| s.s() >= -1e-12));
    assert!(recombination.iter().all(|s| s.s() >= -1e-12));
    let (_, _, absorption) =
        bar.device
            .entropy_production(&lit[last], &uniform(GENERATION_RATE), GAP, SUN);
    assert!(absorption.iter().all(|s| s.s() >= -1e-12));
    for (key, mine) in [
        ("diode_transport_entropy", &transport),
        ("diode_recombination_entropy", &recombination),
        ("diode_absorption_entropy", &absorption),
    ] {
        let miss = off(mine.iter().map(|s| s.s()), fixture.numbers(key), 1e-12);
        held(key, miss, 1e-6);
    }
}

/// The balance's tangent, written by hand as in numga, is the derivative of the balance: on
/// the bar in the middle of an implicit step of the forming and at a steady state under
/// forward bias, and on the MOSFET's first state.
#[test]
fn the_tangent_is_the_balances_derivative() {
    let (bar, forming, dark) = dark_diode();
    for (state, dt) in [(&forming[2], FORMING_DT), (&dark[30], f64::INFINITY)] {
        let misses = diode::tangent_misses(&bar.device, state, dt);
        assert!(misses.iter().all(|&miss| miss < 1e-12), "{misses:?}");
    }
    let section = transistor();
    let (gates, drains, _) = gate_drain_schedule();
    let states = transistor_states(&section, &gates[..1], &drains[..1]);
    let misses = planar::tangent_misses(&section.device, &states[0], f64::INFINITY);
    assert!(misses.iter().all(|&miss| miss < 1e-12), "{misses:?}");
}

/// A section's grid against the fixture's: its shape, columns and rows, and its first places.
fn grid_is_numgas(fixture: &Fixture, device: &str, section: &Section) {
    use crate::devices::planar::{x, y};
    let key = |name: &str| format!("{device}_{name}");
    let shape = [section.rows.len(), section.columns.len()];
    assert!(same(shape, fixture.numbers(&key("shape"))));
    let columns = section.columns.iter().copied();
    held(
        "columns",
        off(columns, fixture.numbers(&key("columns")), 1.0),
        1e-12,
    );
    held(
        "rows",
        off(
            section.rows.iter().copied(),
            fixture.numbers(&key("rows")),
            1.0,
        ),
        1e-12,
    );
    let places = (section.vertices.iter().take(40)).flat_map(|v| [(x() & v).s(), (y() & v).s()]);
    held(
        "first_places",
        off(places, fixture.numbers(&key("first_places")), 1.0),
        1e-12,
    );
    let sizes = section.contacts.iter().map(Vec::len);
    assert!(same(sizes, fixture.numbers(&key("contact_sizes"))));
    let contacts = section.contacts.iter().flatten().copied();
    assert!(same(contacts, fixture.numbers(&key("contacts"))));
}

/// The MOSFET's section is numga's: the grid and its triangles entry by entry, the oxide,
/// the doping, the contacts, the neutral potentials, the areas, and the schedule.
#[test]
fn the_section_is_numgas() {
    let fixture = fixture();
    let section = transistor();
    grid_is_numgas(&fixture, "mosfet", &section);
    let faces = section.device.topology.simplices(2).flatten().copied();
    assert!(same(faces, fixture.numbers("mosfet_simplices")));
    let oxide = section.device.semiconductor.iter().map(|s| 1.0 - s.s());
    held(
        "mosfet_oxide",
        off(oxide, fixture.numbers("mosfet_oxide"), 1.0),
        1e-15,
    );
    held(
        "mosfet_doping",
        off(
            section.doping.iter().copied(),
            fixture.numbers("mosfet_doping"),
            1.0,
        ),
        1e-12,
    );
    let neutral = planar::readings(&section.neutral);
    held(
        "mosfet_neutral",
        off(neutral, fixture.numbers("mosfet_neutral"), 1.0),
        1e-12,
    );
    let areas = section.device.volumes.iter().map(|a| a.s());
    held(
        "mosfet_areas",
        off(areas, fixture.numbers("mosfet_areas"), 1.0),
        1e-12,
    );
    let (gates, drains, curves) = gate_drain_schedule();
    held(
        "mosfet_gates",
        off(gates, fixture.numbers("mosfet_gates"), 1.0),
        1e-14,
    );
    held(
        "mosfet_drains",
        off(drains, fixture.numbers("mosfet_drains"), 1.0),
        1e-14,
    );
    let curves = curves.iter().map(|curve| curve.map_or(-1.0, |k| k as f64));
    assert!(curves.eq(fixture.numbers("mosfet_curves").iter().copied()));
}

/// numga's `test_mosfet`: the first steady state of the schedule, and a frame draws. numga
/// asserts nothing of the state; here it is the oracle's first reading, a drain at 2 thermal
/// voltages and no current to speak of.
#[test]
fn mosfet() {
    let section = transistor();
    let (gates, drains, _) = gate_drain_schedule();
    let states = transistor_states(&section, &gates[..1], &drains[..1]);
    let (voltage, current) = transistor_terminal(&section, &states[0]);
    assert!((voltage.s() - 2.0).abs() < 1e-9 && current.s().abs() < 1e-9);
}

/// The MOSFET's schedule is numga's through its first frames: the drain's voltage and the
/// current at each (over the oracle's size or `1e-3`: the currents reach 16, and with the
/// channel closed they are the solver's rounding, `1e-12` and less), and the states at the
/// frames named.
fn mosfet_is_numgas(frames: usize, states_held: &[usize]) {
    let fixture = fixture();
    let section = transistor();
    let (gates, drains, _) = gate_drain_schedule();
    let states = transistor_states(&section, &gates[..frames], &drains[..frames]);
    let terminals = (states
        .iter()
        .map(|state| transistor_terminal(&section, state)))
    .flat_map(|(voltage, current)| [voltage.s(), current.s()]);
    let miss = off(
        terminals,
        &fixture.numbers("mosfet_terminals")[..2 * frames],
        1e-3,
    );
    held("terminals", miss, 1e-7);
    for &frame in states_held {
        let oracle = fixture.numbers(&format!("mosfet_state_{frame}"));
        let miss = off(planar::readings(&states[frame]), oracle, 1.0);
        held(&format!("state {frame}"), miss, 1e-11);
    }
}

/// The MOSFET's first 30 steady states are numga's.
#[test]
fn the_mosfet_starts_as_numgas() {
    mosfet_is_numgas(30, &[29]);
}

/// The MOSFET's whole schedule is numga's, all 117 frames.
#[test]
#[ignore = "numga's whole schedule, 117 steady states on 285 vertices: 9 s"]
fn the_mosfet_switches_as_numgas() {
    let frames = gate_drain_schedule().0.len();
    mosfet_is_numgas(frames, &[29, frames - 1]);
}

/// The solar cell's period is numga's: the grid, the doping down a column, the contacts, the
/// light's pairs, the lighting's schedule and the spacings.
#[test]
fn the_period_is_numgas() {
    let fixture = fixture();
    let spacings = finger_spacings();
    held(
        "solar_spacings",
        off(
            spacings.iter().copied(),
            fixture.numbers("solar_spacings"),
            1.0,
        ),
        1e-12,
    );
    let period = solar_period(spacings[0]);
    grid_is_numgas(&fixture, "solar", &period);
    let down = period.doping.iter().step_by(period.columns.len()).copied();
    held(
        "solar_doping_rows",
        off(down, fixture.numbers("solar_doping_rows"), 1.0),
        1e-12,
    );
    let pairs = period.generation.iter().map(|g| g.s());
    held(
        "solar_generation",
        off(pairs, fixture.numbers("solar_generation"), 1.0),
        1e-15,
    );
    let (biases, shares) = lighting_biases();
    held(
        "solar_biases",
        off(biases, fixture.numbers("solar_biases"), 1.0),
        1e-13,
    );
    held(
        "solar_shares",
        off(shares, fixture.numbers("solar_shares"), 1.0),
        1e-15,
    );
}

/// numga's `test_solar_cell`: the dark state at no bias on the first spacing. numga asserts
/// nothing of it; here no current flows.
#[test]
fn solar_cell() {
    let period = solar_period(finger_spacings()[0]);
    let (biases, shares) = lighting_biases();
    let states = solar_steady(
        &period,
        &period.device,
        &period.neutral,
        &biases[..1],
        &shares[..1],
    );
    let (voltage, current) = cell_terminal(&period, &period.device, &states[0]);
    assert!(
        voltage.s().abs() < 1e-9 && current.s().abs() < 1e-9,
        "{voltage:?} {current:?}"
    );
}

/// The lighting's first states on the first spacing, with their biases (all of them: the
/// light's 12 steps and the bias's 40).
fn lit_cell(
    period: &Section,
    frames: usize,
) -> (Vec<f64>, Vec<Field<crate::devices::planar::Potentials>>) {
    let (biases, shares) = lighting_biases();
    let (biases, shares) = (&biases[..frames], &shares[..frames]);
    let states = solar_steady(period, &period.device, &period.neutral, biases, shares);
    (biases.to_vec(), states)
}

/// The cell's lighting is numga's through its first frames: the voltage and the current
/// delivered at each (over the oracle's size or `1e-3`: the dark current is the solver's
/// rounding, 5e-12 in numga), the power at each, and at the full light the state and the
/// holes' flow on the first 200 triangles. Returns the biases and the powers.
fn cell_is_numgas(frames: usize) -> (Vec<f64>, Vec<crate::devices::planar::Scalar>) {
    use crate::devices::planar::{x, y};
    let fixture = fixture();
    let period = solar_period(finger_spacings()[0]);
    let (biases, states) = lit_cell(&period, frames);
    let terminals = (states
        .iter()
        .map(|state| cell_terminal(&period, &period.device, state)))
    .flat_map(|(voltage, current)| [voltage.s(), current.s()]);
    let miss = off(
        terminals,
        &fixture.numbers("solar_terminals")[..2 * frames],
        1e-3,
    );
    held("terminals", miss, 1e-7);
    let miss = off(
        planar::readings(&states[12]),
        fixture.numbers("solar_state_12"),
        1.0,
    );
    held("state 12", miss, 1e-10);
    let [_, holes] = period.device.carrier_flows(&states[12]);
    let flows = (holes.iter().take(200)).flat_map(|flow| [(x() & flow).s(), (y() & flow).s()]);
    let miss = off(flows, fixture.numbers("solar_hole_flow_12"), 1e-6);
    held("the holes' flow", miss, 1e-5);
    let spacing = finger_spacings()[0];
    let powers: Vec<_> = (states.iter())
        .map(|state| solar_power(&period, &period.device, spacing, state))
        .collect();
    let oracle = &fixture.numbers("solar_powers")[..frames];
    held(
        "powers",
        off(powers.iter().map(|p| p.s()), oracle, 1e-6),
        1e-7,
    );
    (biases, powers)
}

/// The cell is numga's as the light comes on, 13 steady states.
#[test]
fn the_cell_lights_as_numgas() {
    cell_is_numgas(13);
}

/// The lit cell's whole sweep of the bias is numga's, and so is the peak of its power.
#[test]
#[ignore = "numga's whole lighting, 53 steady states on 972 vertices: 7 s"]
fn the_lit_cell_delivers_as_numgas() {
    let fixture = fixture();
    let (biases, powers) = cell_is_numgas(lighting_biases().0.len());
    let (best, best_bias) = power_peak(&biases, &powers);
    assert!(same([best], fixture.numbers("solar_best")));
    assert!((best_bias - fixture.numbers("solar_best_bias")[0]).abs() < 1e-6);
}

/// The sweep of the fingers' spacing, with the last checks of numga's `main`: the power is
/// numga's at every spacing, and the best spacing lies inside the sweep, more than a tenth
/// better than either end.
#[test]
#[ignore = "numga's full sweep of the fingers' spacing: 53 + 150 steady states on 972 vertices"]
fn the_finger_sweep_has_a_best_spacing() {
    let fixture = fixture();
    let spacings = finger_spacings();
    let period = solar_period(spacings[0]);
    let (biases, states) = lit_cell(&period, lighting_biases().0.len());
    let powers: Vec<_> = (states.iter())
        .map(|state| solar_power(&period, &period.device, spacings[0], state))
        .collect();
    let (best, best_bias) = power_peak(&biases, &powers);
    let sweep = finger_sweep(&period, &states[best], best_bias, &spacings);
    let powers: Vec<f64> = sweep.iter().map(|spaced| spaced.power.s()).collect();
    let miss = off(
        powers.iter().copied(),
        fixture.numbers("solar_spacing_powers"),
        1.0,
    );
    held("the spacings' powers", miss, 1e-9);
    let best = (0..powers.len()).fold(0, |best, k| if powers[k] > powers[best] { k } else { best });
    assert!(0 < best && best < spacings.len() - 1);
    assert!(powers[0] < 0.9 * powers[best]);
    assert!(powers[powers.len() - 1] < 0.9 * powers[best]);
}
