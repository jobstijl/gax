//! numga's tests of the example, the checks of its `main()`, and the port's own against the
//! oracle's numbers.

use std::collections::BTreeMap;

use gax::ApproxEq;
use gax::field::Field;

use crate::helium::{Drive, Plane, Point, Scalar, State, Upright, entropy, m, mass, push, s, x, y};
use crate::scenes::{
    CAVITY_INDEX, DENSITIES, ENTROPIES, FIRST_SOUNDS, FOURTH_SOUNDS, HEIGHT, N_COLUMNS, N_ROWS,
    N_STEPS, N_TEMPERATURES, SECOND_SOUNDS, STRIDE, WIDTH, barometer, cavity_scene,
    chamber_weights, fluid_components, fountain_per_kelvin, heat_pulse, liquid_stiffness,
    sound_curves, steady_heater, thermometer, total, weighted_reading,
};

/// numga's numbers (`fixture.txt`, written by
/// `docs/research/experiments/numga_fluids_quantum_fixtures.py`): per key, a list.
fn numga() -> BTreeMap<&'static str, Vec<f64>> {
    let lines = include_str!("fixture.txt")
        .lines()
        .filter(|l| !l.starts_with('#'));
    lines
        .map(|l| {
            let mut words = l.split(' ');
            let key = words.next().unwrap();
            (key, words.map(|w| w.parse().unwrap()).collect())
        })
        .collect()
}

/// Whether each number is within `tolerance` of the oracle's, relative to the largest of the
/// oracle's list.
#[track_caller]
fn assert_list(name: &str, ours: impl IntoIterator<Item = Scalar>, theirs: &[f64], tolerance: f64) {
    let ours: Vec<Scalar> = ours.into_iter().collect();
    assert_eq!(ours.len(), theirs.len(), "{name}");
    let size = theirs.iter().fold(0.0f64, |size, v| size.max(v.abs()));
    for (k, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(
            a.abs_diff_eq(&Scalar::new(*b), tolerance * size),
            "{name}[{k}]: {a:?} against {b}, of {size}"
        );
    }
}

/// numga's `test_drives_push_parcels_by_what_they_hold`: a fall of the chemical potential
/// along `x` pushes both components by their mass, a fall of the temperature only the
/// normal fluid, by its entropy (`1e-12`); and on the whole liquid the push and the liquid's
/// own reading of the potential cancel, the Gibbs-Duhem relation (`1e-12`). The push is a
/// spatial direction by its type: the commutator of a `Drive` with a `State` is a `Spatial`.
#[test]
fn drives_push_parcels_by_what_they_hold() {
    let (parcels, masses) = fluid_components(CAVITY_INDEX);
    let drives: [Drive; 2] = [-(x() ^ m()), -(x() ^ s())];
    let held = DENSITIES[CAVITY_INDEX] * ENTROPIES[CAVITY_INDEX];
    let expected = [masses.map(|mass| -mass), [0.0, -held]];
    for (drive, expected) in drives.iter().zip(expected) {
        for (&parcel, expected) in parcels.iter().zip(expected) {
            let force = push(*drive, parcel);
            assert!((x() & force).abs_diff_eq(&Scalar::new(expected), 1e-12));
            assert_eq!((y() & force).s(), 0.0);
        }
    }
    let liquid = parcels[0] + parcels[1];
    for (drive, potential) in drives.iter().zip([m(), s()]) {
        let balance = (x() & push(*drive, liquid)) + (potential & liquid);
        assert!(balance.abs_diff_eq(&Scalar::zero(), 1e-12), "{balance:?}");
    }
}

/// numga's `test_sounds_match_measurements` (and the first three checks of its `main()`): at
/// the eight tabulated temperatures the open liquid's upper speed is the tabulated first
/// sound, squared, to `1e-8` of it; its lower one the measured second sound to 12 %; and the
/// clamped liquid's the measured fourth sound to 2 %.
#[test]
fn sounds_match_measurements() {
    let [bulk, powder] = sound_curves();
    for index in 0..N_TEMPERATURES {
        let [first, second, fourth] =
            [FIRST_SOUNDS, SECOND_SOUNDS, FOURTH_SOUNDS].map(|table| table[index] * table[index]);
        assert!(bulk[index][1].abs_diff_eq(&Scalar::new(first), 1e-8 * first));
        assert!(bulk[index][0].abs_diff_eq(&Scalar::new(second), 0.12 * second));
        assert!(powder[index][1].abs_diff_eq(&Scalar::new(fourth), 0.02 * fourth));
    }
}

/// numga's `test_pulse_steps_one_frame_and_draws`: on the cavity of 5 by 3 vertices the pulse
/// steps a frame, and the frame draws.
#[test]
fn pulse_steps_one_frame_and_draws() {
    let scene = cavity_scene(5, 3);
    let states = heat_pulse(&scene, STRIDE);
    assert_eq!(states.len(), 2);
    let moved = states[0]
        .iter()
        .zip(states[1].iter())
        .any(|(before, after)| !before.abs_diff_eq(&after, 1e-3));
    assert!(moved);
    let finite = |held: State| (m() & held).s().is_finite() && (s() & held).s().is_finite();
    assert!(states[1].iter().all(finite));
    let shown = crate::Shown::new(5, 3, STRIDE);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.0);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.05);
}

/// The port's check: the oracle's numbers. The squared sound speeds at the eight
/// temperatures; and on the cavity of 5 by 3 vertices (numga's grid, vertex for vertex) the
/// dual areas, the thermometer and the barometer, and the pulse's and the heater's states
/// after 14 and 28 steps. Each list to `1e-12` of its largest (the masses to `1e-10`).
#[test]
fn the_small_cavity_is_numgas() {
    let numga = numga();
    let [bulk, powder] = sound_curves();
    assert_list(
        "bulk_sounds",
        bulk.into_iter().flatten(),
        &numga["bulk_sounds"],
        1e-12,
    );
    assert_list(
        "powder_sounds",
        powder.into_iter().flatten(),
        &numga["powder_sounds"],
        1e-12,
    );
    let scene = cavity_scene(5, 3);
    let geometry = scene.cavity.geometry();
    assert_list(
        "dual_areas",
        geometry.dual_areas.iter(),
        &numga["dual_areas"],
        1e-14,
    );
    for (name, reading) in [("thermometer", thermometer()), ("barometer", barometer())] {
        let ours = [reading & mass(), reading & entropy()];
        // The barometer reads no entropy but for rounding (`-4e-17` in numga): each reading
        // against its own size.
        for (ours, theirs) in ours.into_iter().zip(&numga[name]) {
            assert!(
                ours.abs_diff_eq(&Scalar::new(*theirs), 1e-12 * theirs.abs() + 1e-15),
                "{name}: {ours:?} against {theirs}"
            );
        }
    }
    let runs = [
        ("pulse", heat_pulse(&scene, 2 * STRIDE)),
        ("heater", steady_heater(&scene, 2 * STRIDE)),
    ];
    for (name, states) in &runs {
        assert_eq!(states.len(), 3);
        for (frame, state) in states.iter().enumerate() {
            let entropies = &numga[format!("{name}{frame}_entropy").as_str()];
            let masses = &numga[format!("{name}{frame}_mass").as_str()];
            assert_list(
                "entropy",
                state.iter().map(|held| s() & held),
                entropies,
                1e-12,
            );
            // The mass a heat pulse moves is small beside its entropy (second sound is a wave
            // of temperature), `1e-8` where the terms it is left over from are of size one:
            // the lists agree to `2e-12` of their own size, checked at `1e-10`.
            assert_list("mass", state.iter().map(|held| m() & held), masses, 1e-10);
        }
    }
}

/// The remaining checks of numga's `main()`, at its size (65 by 33 vertices, 1 400 steps).
///
/// - The pulse keeps the cavity's mass and its entropy: the totals over the dual cells at
///   the last frame are the first's, to `1e-10`.
/// - The fountain effect: over the second half of the heater's run the mean difference of
///   pressure between the chambers is London's fountain pressure of the mean difference of
///   temperature, the entropy per volume times it, to 15 %.
#[test]
fn the_runs_of_numgas_main() {
    let scene = cavity_scene(N_COLUMNS, N_ROWS);
    let geometry = scene.cavity.geometry();
    let pulse = heat_pulse(&scene, N_STEPS);
    let change =
        total(&geometry.dual_areas, pulse.last().unwrap()) - total(&geometry.dual_areas, &pulse[0]);
    assert!(
        (m() & change).abs_diff_eq(&Scalar::zero(), 1e-10),
        "{change:?}"
    );
    assert!(
        (s() & change).abs_diff_eq(&Scalar::zero(), 1e-10),
        "{change:?}"
    );

    let heater = steady_heater(&scene, N_STEPS);
    let difference = chamber_weights(&scene.cavity, &geometry.dual_areas);
    let late = &heater[heater.len() / 2..];
    let mean = |reading| -> Scalar {
        let sum: Scalar = late
            .iter()
            .map(|state| weighted_reading(&difference, reading, state))
            .sum();
        sum * (1.0 / late.len() as f64)
    };
    let (pressure, fountain) = (
        mean(barometer()),
        mean(thermometer()) * fountain_per_kelvin(),
    );
    assert!(fountain.s() > 0.0, "{fountain:?}");
    assert!(
        pressure.abs_diff_eq(&fountain, 0.15 * fountain.s()),
        "{pressure:?} {fountain:?}"
    );
}

/// The stiffness is symmetric (Maxwell): what a unit of entropy does to the chemical
/// potential, a unit of mass does to the temperature. So the thermometer and the barometer,
/// the stiffness of a state, read any other state as that state's potentials read theirs.
#[test]
fn the_stiffness_is_symmetric() {
    for index in 0..N_TEMPERATURES {
        let stiffness = liquid_stiffness(index);
        let (across, back) = (
            stiffness.of(mass()) & entropy(),
            stiffness.of(entropy()) & mass(),
        );
        assert!(across.approx_eq(&back, 1e-14), "{across:?} {back:?}");
        assert!(across.s() < 0.0);
    }
}

/// A corner's gradient reads one from the facing side to the corner and nothing along that
/// side; the triangles' areas and the dual cells' both fill the cavity.
#[test]
fn a_gradient_reads_one_at_its_corner() {
    let scene = cavity_scene(7, 4);
    let cavity = &scene.cavity;
    let geometry = cavity.geometry();
    let whole = Scalar::new(WIDTH * HEIGHT);
    let areas: Scalar = geometry.areas.sum();
    let dual_areas: Scalar = geometry.dual_areas.sum();
    assert!(areas.approx_eq(&whole, 1e-14) && dual_areas.approx_eq(&whole, 1e-14));
    let vertices: &Field<Point> = &cavity.vertices;
    for (f, face) in cavity.topology.simplices(2).enumerate() {
        let sum = (0..3).fold(Upright::zero(), |sum, k| {
            sum + geometry.gradients[k].site(f)
        });
        assert!(sum.abs_diff_eq(&Upright::zero(), 1e-14));
        for k in 0..3 {
            let gradient = Plane::from(geometry.gradients[k].site(f));
            let corner = vertices.site(face[k]);
            let (a, b) = (
                vertices.site(face[(k + 1) % 3]),
                vertices.site(face[(k + 2) % 3]),
            );
            assert!((gradient & (corner - a)).abs_diff_eq(&Scalar::new(1.0), 1e-13));
            assert!((gradient & (b - a)).abs_diff_eq(&Scalar::zero(), 1e-13));
        }
    }
}
