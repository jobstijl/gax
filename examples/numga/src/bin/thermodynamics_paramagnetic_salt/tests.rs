//! numga's test of the salt and the checks of its `main`, and the port's own against the
//! oracle's numbers (`fixtures/numga_paramagnetic_salt.txt`, written by
//! `docs/research/experiments/numga_paramagnetic_salt.py`).

use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::shared::thermodynamics_transport::{x, y};
use gax_numga_examples::testing::{close, larger};

use crate::salt::{
    Frame, Lattice, Scalar, entropy, field_unit, heat, magnet_plane, spin, temperature_unit,
};
use crate::scenes::{
    BATH_TEMPERATURE, HEAT_CAPACITY, LENGTH, LOAD_TEMPERATURE, MOMENT, N_ACROSS, N_ALONG,
    N_LINE_SAMPLES, N_PHASE_FRAMES, N_SHARES, corner_fields, corners, crystal, equation_of_state,
    lines, phase_ends, refrigerator, salt, timeline, total_entropy,
};

fn fixture() -> Fixture {
    Fixture::parse(include_str!(
        "../../../fixtures/numga_paramagnetic_salt.txt"
    ))
}

/// The largest difference of the numbers from the oracle's, each over its `scale`.
fn off(mine: impl IntoIterator<Item = f64>, oracle: &[f64], scale: impl Fn(f64) -> f64) -> f64 {
    let mine: Vec<f64> = mine.into_iter().collect();
    assert_eq!(mine.len(), oracle.len());
    let differences = mine
        .iter()
        .zip(oracle)
        .map(|(a, b)| (a - b).abs() / scale(*b));
    differences.fold(0.0, larger)
}

/// Relative to the oracle's number, or to one where it is smaller.
fn relative(oracle: f64) -> f64 {
    oracle.abs().max(1.0)
}

/// A frame's states and potentials as the fixture lists them: each vertex's magnetization and
/// entropy, and its field and temperature.
fn readings(frame: &Frame) -> (Vec<f64>, Vec<f64>) {
    let states = frame.states.iter();
    let potentials = frame.potentials.iter();
    (
        states
            .flat_map(|x| [(field_unit() & x).s(), (temperature_unit() & x).s()])
            .collect(),
        potentials
            .flat_map(|p| [(p & spin()).s(), (p & entropy()).s()])
            .collect(),
    )
}

/// numga's `test_salt_runs_and_draws`: the equation of state, the ideal cycle and its curves
/// are built, and a coarse slab of 3 by 3 vertices draws its first two frames. numga asserts
/// that two frames come out; here also that the charts' numbers are finite and the slab
/// starts at the bath's temperature.
#[test]
fn salt_runs_and_draws() {
    let eos = equation_of_state();
    assert_eq!(eos.len(), N_SHARES);
    let (entropies, temperatures) = corners();
    assert!((entropies.iter().chain(&temperatures)).all(|x| x.s().is_finite()));
    for line in lines() {
        assert_eq!(line.len(), N_LINE_SAMPLES);
        assert!(line.iter().all(|&(_, p)| (p & entropy()).s().is_finite()));
    }
    let scene = crate::Scene::new(3, 3);
    assert_eq!(scene.sheet.places.len(), 9);
    assert_eq!(scene.frames.len(), N_PHASE_FRAMES.iter().sum::<usize>() + 1);
    for p in scene.frames[0].potentials.iter() {
        assert!(close((p & entropy()).s(), BATH_TEMPERATURE, 1e-12));
    }
    for frame in 0..2 {
        let t = frame as f32 * crate::FRAME_SECONDS;
        gax_numga_examples::app::assert_draws_with(crate::draw, &scene, t);
    }
}

/// The units pair to one with their own potentials and to nothing across: the first law has
/// no cross-talk between the magnetic work and the heat.
#[test]
fn the_units_pair_without_cross_talk() {
    assert_eq!((field_unit() & spin()).s(), 1.0);
    assert_eq!((temperature_unit() & entropy()).s(), 1.0);
    assert_eq!((field_unit() & entropy()).s(), 0.0);
    assert_eq!((temperature_unit() & spin()).s(), 0.0);
    assert_eq!((magnet_plane() & spin()).s(), 1.0);
    assert_eq!((magnet_plane() & entropy()).s(), 0.0);
    assert_eq!((Scalar::new(1.0) & heat()).s(), 1.0);
}

/// The energy's jets against numga's hand-written derivatives along the equation of state:
/// the potentials are numga's `temperature * (s - spin_slope)`, and the stiffness's four
/// pairings numga's sum of the thermal and the spin-ordering dyads (up to 6000 near
/// saturation, so relative). The temperature is the exponential of the lattice's entropy over
/// a heat capacity of 0.003, so a rounding of the entropy shows 333 times larger: the
/// potentials agree to 1.1e-13 and are held to 1e-12. The first of numga's `main` checks is
/// here too: at a small magnetization its ratio to field over temperature is Curie's
/// `moment²` within a thousandth.
#[test]
fn the_equation_of_state_is_numgas() {
    let fixture = fixture();
    let eos = equation_of_state();
    let states = eos
        .iter()
        .flat_map(|&(x, _)| [(field_unit() & x).s(), (temperature_unit() & x).s()]);
    assert!(off(states, fixture.numbers("eos_states"), |_| 1.0) < 1e-15);
    let potentials = eos
        .iter()
        .flat_map(|&(_, p)| [(p & spin()).s(), (p & entropy()).s()]);
    let miss = off(potentials, fixture.numbers("eos_potentials"), relative);
    assert!(miss < 1e-12, "{miss}");
    let salt = salt();
    let units = [spin(), entropy()];
    let stiffness = eos.iter().flat_map(|&(x, _)| {
        let (_, stiffness) = salt.response(x);
        let pairings = units.map(|a| units.map(|b| (stiffness.of(a) & b).s()));
        pairings.into_iter().flatten()
    });
    let miss = off(stiffness, fixture.numbers("eos_stiffness"), relative);
    assert!(miss < 1e-12, "{miss}");
    let (state, potential) = eos[1];
    let ratio = (potential & spin()).s() / (potential & entropy()).s();
    let curie_slope = (field_unit() & state).s() / ratio;
    assert!(close(curie_slope, MOMENT * MOMENT, 1e-3 * MOMENT * MOMENT));
}

/// The stiffness is symmetric, and its cross term is the magnetocaloric Maxwell relation,
/// the field over the heat capacity; and the jets' potentials at numga's hand-written
/// equilibrium state (the hyperbolic tangent) are the field and the temperature it was
/// made for.
#[test]
fn the_stiffness_is_symmetric_and_the_equilibrium_is_the_energys() {
    let salt = salt();
    for (strength, temperature) in [(0.3, 1.0), (4.0, 1.0), (0.03, 0.01), (0.001, 0.02)] {
        let field = magnet_plane() * strength;
        let state = salt.equilibrium_state(field, Scalar::new(temperature));
        let (potential, stiffness) = salt.response(state);
        assert!(close((potential & spin()).s(), strength, 1e-12 * strength));
        assert!(close(
            (potential & entropy()).s(),
            temperature,
            1e-12 * temperature
        ));
        let cross = [
            (stiffness.of(spin()) & entropy()).s(),
            (stiffness.of(entropy()) & spin()).s(),
        ];
        let maxwell = strength / HEAT_CAPACITY;
        assert!(close(cross[0], cross[1], 1e-12 * maxwell), "{cross:?}");
        assert!(close(cross[0], maxwell, 1e-10 * maxwell), "{cross:?}");
    }
}

/// The ideal cycle's corners are numga's, and its two checks of them: each adiabat's ends
/// have one entropy, to 1e-9.
#[test]
fn the_ideal_cycle_is_numgas() {
    let fixture = fixture();
    let (entropies, _) = corners();
    let miss = off(
        entropies.map(|s| s.s()),
        fixture.numbers("corner_entropies"),
        |_| 1.0,
    );
    assert!(miss < 1e-15, "{miss}");
    let fields = corner_fields().map(|field| (field & spin()).s());
    let miss = off(fields, fixture.numbers("corner_fields"), relative);
    assert!(miss < 1e-13, "{miss}");
    assert!(close(entropies[0].s(), entropies[3].s(), 1e-9));
    assert!(close(entropies[1].s(), entropies[2].s(), 1e-9));
}

/// The oracle's slab of 5 by 4 vertices: the grid's places and triangles are numga's, entry
/// by entry, and so are the vertex cells, the conduction of a probe, the schedule's durations
/// and the switches' conductances.
#[test]
fn the_slab_is_numgas() {
    let fixture = fixture();
    let (sheet, lattice) = crystal(5, 4);
    let places = (sheet.vertices.iter()).flat_map(|p| [(x() & p).s(), (y() & p).s()]);
    assert!(off(places, fixture.numbers("places"), |_| 1.0) < 1e-15);
    let faces: Vec<[usize; 3]> = fixture
        .rows("simplices")
        .map(|face: [f64; 3]| face.map(|v| v as usize))
        .collect();
    assert_eq!(sheet.faces().collect::<Vec<_>>(), faces);
    let cells = lattice.dual_areas.iter().map(|a| a.s());
    assert!(off(cells, fixture.numbers("dual_areas"), |_| 1.0) < 1e-15);
    let probe = fixture.numbers("probe").iter().map(|&t| Scalar::new(t));
    let lost = lattice.conduction.of(&probe.collect());
    let miss = off(
        lost.iter().map(|q| (Scalar::new(1.0) & q).s()),
        fixture.numbers("conduction_of_probe"),
        |_| 1.0,
    );
    assert!(miss < 1e-13, "{miss}");
    let (schedule, links) = timeline(5, 4);
    let miss = off(
        schedule.durations.iter().copied(),
        fixture.numbers("durations"),
        |d| d,
    );
    assert!(miss < 1e-14, "{miss}");
    for (key, links) in [("links_bath", &links[1]), ("links_load", &links[2])] {
        let miss = off(links.iter().map(|l| l.s()), fixture.numbers(key), |_| 1.0);
        assert!(miss < 1e-13, "{key} {miss}");
    }
    assert!(links[0].iter().all(|l| l.s() == 0.0));
}

/// The whole cycle on the oracle's small slab: at the start and at the end of each of the six
/// phases every vertex's state and potentials are numga's (382 implicit steps, each a sparse
/// solve; relative to the oracle's number or to one).
#[test]
fn the_cycle_is_numgas() {
    let fixture = fixture();
    let (_, _, frames) = refrigerator(5, 4);
    let ends = core::iter::once(0).chain(phase_ends());
    for (k, end) in ends.enumerate() {
        let (states, potentials) = readings(&frames[end]);
        let miss = off(states, fixture.numbers(&format!("states_{k}")), |_| 1.0);
        assert!(miss < 1e-9, "states {k}: {miss}");
        let oracle = fixture.numbers(&format!("potentials_{k}"));
        let miss = off(potentials, oracle, f64::abs);
        assert!(miss < 1e-8, "potentials {k}: {miss}");
    }
}

/// numga's full slab of 17 by 9 vertices around the cycle: at every frame its total entropy,
/// its coldest and its warmest vertex and the applied field are numga's; and the checks of
/// numga's `main`. The cells' areas sum to the slab's; the entropy falls on the bath, is
/// kept within a hundredth over the isolated demagnetization, which leaves every vertex
/// under a fiftieth of the coldest it was at the bath; the entropy rises on the load, where
/// the slab ends within a tenth of the load's temperature; and the cycle closes within a
/// hundredth of the entropy it started with.
#[test]
fn the_full_cycle_is_numgas_and_cools() {
    let fixture = fixture();
    let (_, lattice, frames) = refrigerator(N_ALONG, N_ACROSS);
    let area: Scalar = lattice.dual_areas.sum();
    assert!(close(area.s(), LENGTH, 1e-9));
    assert!(close(area.s(), fixture.numbers("full_dual_area")[0], 1e-14));
    let range = |frame: &Frame| {
        let temperatures = frame.potentials.iter().map(|p| (p & entropy()).s());
        temperatures.fold((f64::INFINITY, 0.0), |(low, high), t| {
            (if t < low { t } else { low }, larger(high, t))
        })
    };
    let entropy_of = |lattice: &Lattice, k: usize| total_entropy(lattice, &frames[k]).s();
    let rows = frames.iter().enumerate().flat_map(|(k, frame)| {
        let (coldest, warmest) = range(frame);
        [
            entropy_of(&lattice, k),
            coldest,
            warmest,
            (frame.field & spin()).s(),
        ]
    });
    let miss = off(rows, fixture.numbers("full_frames"), f64::abs);
    assert!(miss < 1e-8, "{miss}");
    let [_, bath_end, demagnetized_end, _, load_end, last] = phase_ends();
    let entropies: Vec<f64> = (0..frames.len()).map(|k| entropy_of(&lattice, k)).collect();
    assert!(entropies[bath_end] < entropies[0]);
    let kept = entropies[demagnetized_end] - entropies[bath_end];
    assert!(kept.abs() < 1e-2 * entropies[bath_end]);
    let (coldest_at_bath, _) = range(&frames[bath_end]);
    let (_, warmest_demagnetized) = range(&frames[demagnetized_end]);
    assert!(warmest_demagnetized < coldest_at_bath / 50.0);
    assert!(entropies[load_end] > entropies[demagnetized_end]);
    let (coldest, warmest) = range(&frames[load_end]);
    for t in [coldest, warmest] {
        assert!(close(t, LOAD_TEMPERATURE, 0.1 * LOAD_TEMPERATURE), "{t}");
    }
    assert_eq!(last + 1, frames.len());
    assert!(close(entropies[last], entropies[0], 1e-2 * entropies[0]));
}
