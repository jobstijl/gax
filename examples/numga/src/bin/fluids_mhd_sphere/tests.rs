//! numga's test of the example, the checks of its `main()`, and the port's own against the
//! oracle's numbers.

use std::collections::BTreeMap;

use gax::field::Field;
use gax_numga_examples::testing::near;

use crate::mhd::{Scalar, State, Surface, surface};
use crate::scenes::{
    DT, N_LEVELS, N_STEPS, RESISTIVITY, Run, STRIDE, VISCOSITY, energies, ideal_invariant_rates,
    initial_state, run, sphere,
};

/// numga's numbers on the sphere of one split (`fixture.txt`, written by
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

/// The coarse sphere of numga's test, its surface and its initial state.
fn coarse() -> (Surface, State) {
    let (topology, _, vertices) = sphere(1);
    let surface = surface(topology, &vertices);
    let initial = initial_state(&surface, &vertices);
    (surface, initial)
}

/// The largest difference of a vertex function from the oracle's list.
fn miss(ours: &Field<Scalar>, theirs: &[f64]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    let each = ours.iter().zip(theirs).map(|(a, &b)| (a.s() - b).abs());
    each.fold(0.0, gax_numga_examples::testing::larger)
}

/// A function's pairing with a density through the mass, or with another function through
/// the stiffness, summed over the vertices.
fn paired(
    form: &gax::field::SparseMap<crate::mhd::Antiscalar<(Scalar,)>>,
    a: &Field<Scalar>,
    b: &Field<Scalar>,
) -> f64 {
    a.zip_with(&form.of(b), |a, m| a & m).sum().s()
}

/// numga's `test_coarse_sphere_step_and_rendering`: on the sphere of one split, a
/// Runge-Kutta step, the energies of the two states, and a frame (numga asserts that one frame
/// came out; the numbers are compared below).
#[test]
fn coarse_sphere_step_and_rendering() {
    let (surface, initial) = coarse();
    let states: Vec<State> = surface
        .evolution(initial, VISCOSITY, RESISTIVITY, DT, 1)
        .collect();
    assert_eq!(states.len(), 2);
    for state in &states {
        assert!(energies(&surface, state).iter().all(|e| e.s() > 0.0));
    }
    let shown = crate::Shown::new(1, 1, 1);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.0);
}

/// The port's check: the oracle's numbers on the same sphere, vertex for vertex
/// (`shapes::sphere` has numga's vertices and triangles in numga's order). The dual areas,
/// the initial state, its stream function and current, its rate, the state after a step, and
/// the energies, each to `1e-12` of its size; the signs of the stiffness, the mass and the
/// bracket are the pairings' own.
#[test]
fn the_coarse_sphere_is_numgas() {
    let numga = numga();
    let (surface, initial) = coarse();
    let rate = surface.rate(&initial, VISCOSITY, RESISTIVITY);
    let stepped = surface
        .evolution(initial.clone(), VISCOSITY, RESISTIVITY, DT, 1)
        .nth(1)
        .unwrap();
    let lists = [
        ("dual_areas", &surface.dual_areas),
        ("initial_vorticity", &initial.vorticity),
        ("initial_flux", &initial.flux),
        ("stream", &surface.stream_function(&initial.vorticity)),
        ("current", &surface.laplacian(&initial.flux)),
        ("rate_vorticity", &rate.vorticity),
        ("rate_flux", &rate.flux),
        ("stepped_vorticity", &stepped.vorticity),
        ("stepped_flux", &stepped.flux),
    ];
    for (key, ours) in lists {
        let theirs = &numga[key];
        let scale = theirs.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let miss = miss(ours, theirs);
        assert!(miss <= 1e-12 * scale, "{key}: {miss:e} of {scale}");
    }
    for (frame, state) in [initial, stepped].iter().enumerate() {
        let [kinetic, magnetic] = energies(&surface, state);
        assert!(near(kinetic, Scalar::new(numga["kinetic"][frame]), 1e-12));
        assert!(near(magnetic, Scalar::new(numga["magnetic"][frame]), 1e-12));
    }
}

/// The checks of numga's `main()` on a run: at a quarter of it the ideal rates of the total
/// energy, the cross helicity and the mean-square flux vanish to `1e-11` of the exchange
/// between flow and field; and with dissipation the total energy falls from every recorded
/// frame to the next.
fn check_main(run: &Run) {
    let n_frames = run.states.len();
    let (rates, exchange) = ideal_invariant_rates(&run.surface, &run.states[n_frames / 4]);
    assert!(exchange.s().abs() > 1e-3, "{exchange:?}");
    for rate in rates {
        assert!(rate.s().abs() < 1e-11 * exchange.s().abs(), "{rate:?}");
    }
    let totals: Vec<f64> = run
        .states
        .iter()
        .map(|state| {
            let [kinetic, magnetic] = energies(&run.surface, state);
            (kinetic + magnetic).s()
        })
        .collect();
    assert!(
        totals.windows(2).all(|pair| pair[1] < pair[0]),
        "{totals:?}"
    );
}

/// numga's `main()` checks on the sphere of three splits (642 vertices) over a tenth of its
/// steps.
#[test]
fn the_ideal_rates_keep_the_invariants_and_the_energy_falls() {
    let run = run(3, 44, 4);
    assert_eq!(run.states.len(), 12);
    check_main(&run);
}

/// numga's `main()` checks at its own size: five splits (10 242 vertices), 450 steps.
#[test]
#[ignore = "numga's size, some seconds"]
fn the_scenario_at_numgas_size() {
    let start = std::time::Instant::now();
    let run = run(N_LEVELS, N_STEPS, STRIDE);
    println!(
        "{} vertices, {} steps: {:.2?}",
        run.surface.topology.len(0),
        N_STEPS,
        start.elapsed()
    );
    assert_eq!(run.states.len(), N_STEPS / STRIDE + 1);
    check_main(&run);
}

/// What the invariants rest on, the port's check: the bracket is antisymmetric under the
/// mass, `∫ f {g, f} = 0` and `∫ f {g, h} = −∫ h {g, f}` for any three vertex functions, and
/// the stiffness is its own adjugate.
#[test]
fn the_bracket_is_antisymmetric_under_the_mass() {
    use gax_numga_examples::rng::{self, Draw};
    let (surface, _) = coarse();
    let mut rng = rng::rng(0);
    let n = surface.topology.len(0);
    let mut draw = || Field::from_fn(n, |_| Scalar::new(rng.normal()));
    let (f, g, h) = (draw(), draw(), draw());
    let mass = &surface.mass;
    assert!(paired(mass, &f, &surface.bracket(&g, &f)).abs() < 1e-13);
    let there = paired(mass, &f, &surface.bracket(&g, &h));
    let back = paired(mass, &h, &surface.bracket(&g, &f));
    assert!(
        (there + back).abs() < 1e-13 && there.abs() > 1e-3,
        "{there} {back}"
    );
    // The flow is the velocity weighted by the triangle's area, tangent to the sphere there.
    let flows = surface.flows(&f);
    let velocities = surface.velocity.of(&f);
    for (k, (flow, velocity)) in flows.iter().zip(velocities.iter()).enumerate() {
        let area = surface.patches.site(k).antinorm();
        assert!(near(flow, velocity * area, 1e-14), "{flow:?}");
    }
    let there = paired(&surface.stiffness, &f, &g);
    let back = paired(&surface.stiffness.adjugate(), &f, &g);
    assert!(
        (there - back).abs() < 1e-13 && there.abs() > 1e-3,
        "{there} {back}"
    );
}
