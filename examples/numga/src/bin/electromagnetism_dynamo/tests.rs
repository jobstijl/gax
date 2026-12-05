//! numga's test of the example, the checks of its `main()`, and the port's own against the
//! oracle's numbers (`fixtures/numga_dynamo.txt`, written by
//! `docs/research/experiments/numga_dynamo.py`).

use gax::field::Field;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::testing::larger;

use crate::dynamo::{
    Bivector, Point, Scalar, State, electric_current, flow_advection, induction_operators,
    superpose, t, time, x, y, z,
};
use crate::scenes::{
    N_LEVELS, N_MODES, N_SCALAR_MODES, N_SHELLS, N_STEPS, STRIDE, Scene, ball_complex,
    helical_flow, outer_core, seed_field,
};

/// The coarse ball of numga's test: one split, three shells, four scalar modes, two flow modes.
fn coarse() -> Scene {
    Scene::new(1, 3, 4, 2)
}

fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_dynamo.txt"
    )))
}

/// A point's place, read by the planes of space (the fixture's readings of a point).
fn coordinates(point: Point) -> [f64; 3] {
    [x(), y(), z()].map(|reading| (reading & point).s())
}

/// A magnetic plane's flux through the patches of two unit directions, `yz zx xy` (the
/// fixture's readings of a plane).
fn by_patches(plane: Bivector) -> [f64; 3] {
    [(y(), z()), (z(), x()), (x(), y())].map(|(a, b)| (plane & (a.hodge() & b.hodge())).s())
}

/// The largest difference of our numbers from the oracle's list, and the oracle's largest.
fn miss(ours: impl IntoIterator<Item = f64>, theirs: &[f64]) -> (f64, f64) {
    let ours: Vec<f64> = ours.into_iter().collect();
    assert_eq!(ours.len(), theirs.len(), "the counts");
    let each = ours.iter().zip(theirs).map(|(a, b)| (a - b).abs());
    let scale = theirs.iter().map(|b| b.abs()).fold(0.0, larger);
    (each.fold(0.0, larger), scale)
}

/// The three checks numga's test and its `main()` make of a state: the modes are orthonormal
/// in the kinetic form, so half the squared amplitudes are the flow's kinetic energy over the
/// tetrahedra; the flow's self-advection does no work; and the magnetic plane has no
/// monopoles. Each to numga's `1e-10` of its scale.
fn check_state(scene: &Scene, state: &State) {
    let Scene {
        operators, modes, ..
    } = scene;
    let [kinetic_energy, _] = scene.energies(state);
    let final_velocity = scene.velocity(state);
    let densities = final_velocity.map(|v| v.hodge() & v);
    let volume_energy = densities.zip_with(&operators.volumes, |d, v| d * v).sum() * 0.5;
    let energy_miss = (volume_energy - kinetic_energy).s().abs();
    assert!(energy_miss < 1e-10 * kinetic_energy.s(), "{energy_miss:e}");

    let target_velocity = superpose(&scene.target_amplitudes, &modes.velocities);
    let State {
        amplitudes,
        potential,
    } = state;
    let (_, advection_rates) =
        flow_advection(operators, modes, &target_velocity, amplitudes, potential);
    let square = |field: &Field<Scalar>| field.map(|a| a * a).sum().s();
    let power = amplitudes
        .zip_with(&advection_rates, |a, rate| a * rate)
        .sum()
        .s();
    // numga compares the power with the root of the product; here their squares.
    let power_scale_squared = square(&advection_rates) * square(amplitudes);
    assert!(power * power < 1e-20 * power_scale_squared, "{power:e}");

    let face_fluxes = &scene.topology.d::<Scalar>(1) * potential;
    let monopoles = &scene.topology.d::<Scalar>(2) * &face_fluxes;
    let largest_flux = face_fluxes.iter().map(|f| f.norm()).fold(0.0, larger);
    let largest_monopole = monopoles.iter().map(|m| m.norm()).fold(0.0, larger);
    assert!(
        largest_monopole < 1e-10 * largest_flux,
        "{largest_monopole:e}"
    );
}

/// numga's `test_dynamo_steps_and_renders`: on the coarse ball, one step; the kinetic form's
/// orthonormal modes, the workless self-advection, the field without monopoles; and a frame.
#[test]
fn dynamo_steps_and_renders() {
    let scene = coarse();
    let states: Vec<State> = scene.states(1).collect();
    assert_eq!(states.len(), 2);
    check_state(&scene, &states[1]);
    let shown = crate::Shown::new(&scene, &states, 1);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.0);
}

/// The port's check: numga's numbers on the same ball (`shapes::ball` has numga's vertices
/// and tetrahedra in numga's order, and `Topology::new` numga's edges).
///
/// What comes off the mesh alone agrees to `1e-12` of its scale: the volumes, the centroids,
/// the seed's potential, its magnetic plane and its Whitney form, the fluid shell, the
/// stirring flow before it is shared out to the modes. What passes through the two
/// eigenproblems is compared where it has no sign of its own (the eigenvalues, the flows
/// summed over the modes, the potentials, the energies) and agrees to `1e-9` (the largest
/// miss is `4.2e-10`, of the kinetic energy; the eigenvalues agree to `5e-13`): the spectra's
/// near triplets are split by parts in a thousand, which is what an eigenvector's last digits
/// are divided by.
#[test]
fn the_coarse_ball_is_numgas() {
    let numga = numga();
    let scene = coarse();
    let Scene {
        topology,
        operators,
        modes,
        ..
    } = &scene;
    let counts: Vec<f64> = (0..4).map(|k| topology.len(k) as f64).collect();
    assert_eq!(counts, numga.numbers("counts"));
    let (ball, vertices) = ball_complex(1, 3);
    let fluid = outer_core(&ball, &vertices);
    let fluid_counts: Vec<f64> = (0..4).map(|k| fluid.topology.len(k) as f64).collect();
    assert_eq!(fluid_counts, numga.numbers("fluid_counts"));
    let in_fluid = fluid.embedding.couplings().map(|(ball, _, _)| ball as f64);
    assert_eq!(
        in_fluid.collect::<Vec<f64>>(),
        numga.numbers("fluid_tetrahedra")
    );

    let seed = &scene.initial_potential;
    let numbers = |field: &Field<Scalar>| -> Vec<f64> { field.iter().map(|v| v.s()).collect() };
    let places =
        |field: &Field<Point>| -> Vec<f64> { field.iter().flat_map(coordinates).collect() };
    let planes =
        |field: &Field<Bivector>| -> Vec<f64> { field.iter().flat_map(by_patches).collect() };
    let seed_whitney = operators.whitney.of(seed).map(|form| form.hodge());
    let helical = helical_flow(&ball, &vertices);
    let target_velocity = superpose(&scene.target_amplitudes, &modes.velocities);
    let target_vorticity = superpose(&scene.target_amplitudes, &modes.vorticities);
    let (conductance, drive) =
        induction_operators(operators, &target_velocity, &scene.conductivity);
    let amounts = |field: Field<crate::dynamo::Antiscalar>| -> Vec<f64> {
        field.iter().map(|a| (Scalar::new(1.0) & a).s()).collect()
    };
    let states: Vec<State> = scene.states(4).collect();
    let energies: Vec<[Scalar; 2]> = states.iter().map(|s| scene.energies(s)).collect();
    let [kinetic, magnetic] = [0, 1].map(|which| energies.iter().map(|e| e[which].s()).collect());
    let target_energy = scene.target_amplitudes.map(|a| a * a).sum().s() / 2.0;

    let exact = 1e-12;
    let through_modes = 1e-9;
    let lists: Vec<(&str, Vec<f64>, f64)> = vec![
        ("volumes", numbers(&operators.volumes), exact),
        ("centres", places(&scene.centres), exact),
        ("seed_potential", numbers(seed), exact),
        ("seed_field", planes(&operators.curl.of(seed)), exact),
        ("seed_whitney", places(&seed_whitney), exact),
        ("helical_flow", places(&helical), exact),
        ("decay_rates", numbers(&modes.decay_rates), through_modes),
        ("target_energy", vec![target_energy], through_modes),
        ("target_velocity", places(&target_velocity), through_modes),
        ("target_vorticity", planes(&target_vorticity), through_modes),
        ("drive_seed", amounts(drive.of(seed)), through_modes),
        ("kinetic_energy", kinetic, through_modes),
        ("magnetic_energy", magnetic, through_modes),
        ("potential_1", numbers(&states[1].potential), through_modes),
        (
            "velocity_1",
            places(&scene.velocity(&states[1])),
            through_modes,
        ),
        ("potential_4", numbers(&states[4].potential), through_modes),
        (
            "velocity_4",
            places(&scene.velocity(&states[4])),
            through_modes,
        ),
    ];
    for (key, ours, tolerance) in lists {
        let (miss, scale) = miss(ours, numga.numbers(key));
        println!("{key}: {:.1e} of its scale", miss / scale);
        assert!(miss <= tolerance * scale, "{key}: {miss:e} of {scale}");
    }
    // The seed is a uniform plane, which drives no conduction current through an edge: the
    // oracle's numbers there are rounding, of the size of ours.
    let seed_conductance = amounts(conductance.of(seed));
    let (miss, _) = miss(seed_conductance, numga.numbers("conductance_seed"));
    assert!(miss < 1e-16, "{miss:e}");
}

/// The port's check of the named elements: the observer's time pairs to one with `t`; a unit
/// conductor at rest carries an electric field's direction as its current, and none for a
/// magnetic plane; and the seed potential's magnetic plane is the seed field in every
/// tetrahedron.
#[test]
fn the_seed_is_uniform_and_only_electric_fields_drive_currents() {
    assert_eq!((t() & time()).s(), 1.0);
    let current = electric_current();
    for (axis, direction) in
        [x(), y(), z()]
            .into_iter()
            .zip([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    {
        let driven = current.of(axis ^ t());
        assert_eq!(coordinates(driven), direction, "{driven:?}");
        assert_eq!((t() & driven).s(), 0.0);
    }
    for plane in [x() ^ y(), y() ^ z(), z() ^ x()] {
        assert_eq!(current.of(plane), Point::zero());
    }
    let scene = coarse();
    let magnetic = scene.operators.curl.of(&scene.initial_potential);
    let largest = magnetic
        .iter()
        .map(|plane| (plane - seed_field()).norm())
        .fold(0.0, larger);
    assert!(largest < 1e-15, "{largest:e}");
}

/// The checks of numga's `main()` on a run: the three of the test at the last state, the
/// magnetic energy grown a hundredfold, and the kinetic energy braked below three quarters of
/// its start.
fn check_main(scene: &Scene, states: &[State]) {
    let last = states.last().expect("a state");
    check_state(scene, last);
    let energies: Vec<[Scalar; 2]> = states.iter().map(|s| scene.energies(s)).collect();
    let [first_kinetic, first_magnetic] = energies[0].map(|e| e.s());
    let [_, last_magnetic] = energies[energies.len() - 1].map(|e| e.s());
    assert!(
        last_magnetic > 100.0 * first_magnetic,
        "{last_magnetic} {first_magnetic}"
    );
    // The least kinetic energy, as the largest of the negatives (a NaN kept).
    let least = -energies
        .iter()
        .map(|e| -e[0].s())
        .fold(f64::NEG_INFINITY, larger);
    assert!(least < 0.75 * first_kinetic, "{least} {first_kinetic}");
}

/// numga's `main()` at its own size: 973 vertices, 5120 tetrahedra, 80 scalar and 60 flow
/// modes, 2400 steps.
#[test]
#[ignore = "numga's size, a minute"]
fn the_scenario_at_numgas_size() {
    let start = std::time::Instant::now();
    let scene = Scene::new(N_LEVELS, N_SHELLS, N_SCALAR_MODES, N_MODES);
    println!("the scene: {:.2?}", start.elapsed());
    let start = std::time::Instant::now();
    let states: Vec<State> = scene.states(N_STEPS).step_by(STRIDE).collect();
    println!(
        "{N_STEPS} steps: {:.2?}, {:.2?} a step",
        start.elapsed(),
        start.elapsed() / N_STEPS as u32
    );
    assert_eq!(states.len(), N_STEPS / STRIDE + 1);
    check_main(&scene, &states);
}
