//! numga's test of the example, the checks of its `main()`, the port's own against the oracle's
//! numbers (`fixtures/numga_articulated.txt`, written by
//! `docs/research/experiments/numga_articulated.py`), and the derivatives numga writes by hand,
//! taken again by jets and by the tape.

use gax::field::{self, Field};
use gax::jet::{self, Dual};
use gax::pga3d::{Forque, Plane, Point, Scalar};
use gax::{ApproxEq, Real, Unit};
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::shared::mechanics_contact::Quadric;
use gax_numga_examples::testing::larger;

use crate::robot::{
    Force, Ground, Inertia, M, Rate, State, active_stops, advance, ball_push, bottoms,
    carried_axes, forward_dynamics, forward_kinematics, ground_contact, inverse_dynamics,
    joint_rates, kinetic_energy, mass_matrix, of_each, overruns, potential_energy, trajectory,
    weights,
};
use crate::scenes::{
    DT, N_FRAMES, N_STEPS, Scene, flight_speeds, flight_state, gravity, home_pose, humanoid,
    initial_drop_state, origin, part_bodies, w, x, y, z,
};

fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_articulated.txt"
    )))
}

/// The fixture's readings. The pairs `wx wy wz xy xz yz` of the planes: a rate is read by the
/// joins of the points dual to a pair, a forque by the pair's meet.
fn pairs() -> [(Plane, Plane); 6] {
    [
        (w(), x()),
        (w(), y()),
        (w(), z()),
        (x(), y()),
        (x(), z()),
        (y(), z()),
    ]
}

fn meets() -> [Rate; 6] {
    pairs().map(|(a, b)| a ^ b)
}

fn joins() -> [Forque; 6] {
    pairs().map(|(a, b)| a.dual() & b.dual())
}

fn point_numbers(point: Point) -> [f64; 4] {
    [x(), y(), z(), w()].map(|plane| (plane & point).s())
}

fn rate_numbers(rate: Rate) -> [f64; 6] {
    joins().map(|join| (rate & join).s())
}

fn forque_numbers(forque: Forque) -> [f64; 6] {
    meets().map(|meet| (meet & forque).s())
}

fn force_number(force: Force) -> f64 {
    (Scalar::new(1.0) & force).s()
}

/// A map from rates to forques, the output's pair first.
fn map_numbers(map: Inertia) -> impl Iterator<Item = f64> {
    let rows = meets().map(|a| meets().map(|b| (a & map.of(b)).s()));
    rows.into_iter().flatten()
}

fn quadric_numbers(surface: Quadric) -> impl Iterator<Item = f64> {
    let duals = [w(), x(), y(), z()].map(|plane| plane.dual());
    let rows = duals.map(|a| duals.map(|b| (surface.of(b) & a).s()));
    rows.into_iter().flatten()
}

/// The origin and the points a unit from it along `x`, `y` and `z`.
fn corners() -> [Point; 4] {
    [
        Point::origin(),
        Point::xyz(1.0, 0.0, 0.0),
        Point::xyz(0.0, 1.0, 0.0),
        Point::xyz(0.0, 0.0, 1.0),
    ]
}

/// A motor by where it carries the corners.
fn motor_numbers(motor: M) -> impl Iterator<Item = f64> {
    let carried = corners().map(|corner| point_numbers(motor >> corner));
    carried.into_iter().flatten()
}

fn state_numbers(state: &State) -> Vec<f64> {
    let angles = state.angles.iter().map(|a| a.s());
    let speeds = state.speeds.iter().map(|s| s.s());
    let root = motor_numbers(state.motor).chain(rate_numbers(state.rate));
    root.chain(angles).chain(speeds).collect()
}

fn fixture_state(fixture: &Fixture, key: &str) -> Vec<f64> {
    let parts = ["motor", "rate", "angles", "speeds"];
    let numbers = parts.map(|part| fixture.numbers(&format!("{key}_{part}")));
    numbers.concat()
}

/// The largest difference of our numbers from the oracle's list, over the larger of one and
/// the oracle's largest: asserted within `tolerance`, and printed (`--nocapture` shows it).
fn agrees(name: &str, ours: impl IntoIterator<Item = f64>, theirs: &[f64], tolerance: f64) {
    let ours: Vec<f64> = ours.into_iter().collect();
    assert_eq!(ours.len(), theirs.len(), "the count of {name}");
    let each = ours.iter().zip(theirs).map(|(a, b)| (a - b).abs());
    let scale = theirs.iter().map(|b| b.abs()).fold(1.0, larger);
    let miss = each.fold(0.0, larger) / scale;
    println!("{name}: off by {miss:.1e} of {scale:.3e}");
    assert!(miss <= tolerance, "{name}: off by {miss:e} of {scale:e}");
}

/// A motor of numbers as one over other coefficients.
fn lift<T: Real>(motor: M) -> M<T> {
    Unit::new_unchecked(motor.into_inner().map_coefs(T::from_f64))
}

/// The dropped humanoid after `n_frames` frames of numga's steps.
fn dropped(scene: &Scene, n_frames: usize) -> State {
    let step = |state: &State, dt: f64| scene.drop_step(state, dt);
    advance(step, initial_drop_state(), DT, N_STEPS * n_frames)
}

/// The humanoid moving in contact: frame 20 of the drop, where the fixture has the dynamics.
fn moving(scene: &Scene) -> State {
    dropped(scene, 20)
}

/// What numga's test and its `main()` both check of a state: the forward dynamics, given the
/// loads the inverse dynamics found for the state's own rates as accelerations, return them.
/// The joints' to numga's `1e-8`; the root's too, which numga does not look at.
fn check_round_trip(scene: &Scene, state: &State) {
    let Scene { robot, gravity, .. } = scene;
    let State {
        motor,
        rate,
        angles,
        speeds,
    } = state;
    let motors = forward_kinematics(robot, *motor, angles);
    let weights = weights(robot, *gravity, &motors);
    let (forque, forces) = inverse_dynamics(robot, &motors, *rate, speeds, *rate, speeds, &weights);
    let mut loaded = weights.clone();
    loaded.sites_mut()[robot.tree.root] += forque;
    let (recovered_rate, recovered) =
        forward_dynamics(robot, &motors, *rate, speeds, &forces, &loaded);
    let joint_miss = recovered.iter().zip(speeds.iter());
    let joint_miss = joint_miss
        .map(|(a, b)| a.max_abs_diff(&b))
        .fold(0.0, larger);
    assert!(joint_miss < 1e-8, "the joints: {joint_miss:e}");
    let root_miss = recovered_rate.max_abs_diff(rate);
    assert!(root_miss < 1e-8, "the root: {root_miss:e}");
}

/// numga's test: the energy at the start is finite, the dynamics invert, one step gives two
/// states, and a frame draws.
#[test]
fn dropped_humanoid_steps_and_draws_frame() {
    let scene = Scene::new();
    let state = initial_drop_state();
    assert!(scene.energy(&state).s().is_finite());
    check_round_trip(&scene, &state);
    let step = |state: &State, dt: f64| scene.drop_step(state, dt);
    assert_eq!(trajectory(step, state, DT, 1, 2).count(), 2);
    let shown = crate::Shown::new(1, 2);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.0);
}

/// The checks of numga's `main()`: the dynamics invert at the last state, the energy never
/// rises by more than 3% of the first between frames, and less than a quarter is left.
#[test]
fn the_drop_settles_as_numga_checks() {
    let scene = Scene::new();
    let step = |state: &State, dt: f64| scene.drop_step(state, dt);
    let states: Vec<State> =
        trajectory(step, initial_drop_state(), DT, N_STEPS, N_FRAMES).collect();
    check_round_trip(&scene, &states[N_FRAMES - 1]);
    let energies: Vec<f64> = states.iter().map(|state| scene.energy(state).s()).collect();
    let rises = energies
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) / energies[0].abs());
    let largest_rise = rises.fold(f64::NEG_INFINITY, larger);
    assert!(largest_rise < 0.03, "{largest_rise}");
    let left = energies[N_FRAMES - 1] / energies[0];
    assert!(left < 0.25, "{left}");
}

/// The readings mean what the fixture's header says: numga's named points, its downward
/// direction and its turn about `z` read the same numbers here.
#[test]
fn the_readings_are_numgas() {
    let fixture = numga();
    assert_eq!(origin(), Point::origin());
    let ours = corners().into_iter().flat_map(point_numbers);
    agrees("corners", ours, fixture.numbers("corners"), 0.0);
    let down = gravity() / 9.81;
    agrees("down", point_numbers(down), fixture.numbers("down"), 1e-15);
    agrees(
        "spin",
        rate_numbers(x() ^ y()),
        fixture.numbers("spin"),
        0.0,
    );
}

/// The model is numga's: the tree, the hinges' axes, the links' inertias and weighted centres,
/// the contact balls and their quadrics. All are sums and products of the tables' numbers; the
/// parts' frames go through a square root of a rotor, so to `1e-13`.
#[test]
fn the_model_is_numgas() {
    let fixture = numga();
    let scene = Scene::new();
    let Scene {
        robot,
        hinges,
        ground,
        ..
    } = &scene;
    let (joints, carriers, _, n_generations) = humanoid();
    let as_numbers =
        |indices: &[usize]| -> Vec<f64> { indices.iter().map(|&i| i as f64).collect() };
    assert_eq!(as_numbers(joints.as_flattened()), fixture.numbers("edges"));
    assert_eq!(as_numbers(&carriers), fixture.numbers("carriers"));
    assert_eq!([n_generations as f64], fixture.numbers("n_generations"));
    let pose = home_pose();
    let axes = robot.home_axes.iter().flat_map(rate_numbers);
    agrees("home_axes", axes, fixture.numbers("home_axes"), 1e-14);
    let inertias = robot.inertias.iter().flat_map(map_numbers);
    agrees("inertias", inertias, fixture.numbers("inertias"), 1e-13);
    let mass_points = robot.mass_points.iter().flat_map(point_numbers);
    agrees(
        "mass_points",
        mass_points,
        fixture.numbers("mass_points"),
        1e-13,
    );
    let centres = pose.centres.iter().copied().flat_map(point_numbers);
    agrees("centres", centres, fixture.numbers("centres"), 1e-14);
    agrees(
        "radii",
        pose.radii.iter().copied(),
        fixture.numbers("radii"),
        0.0,
    );
    let surfaces = ground.surfaces.iter().copied().flat_map(quadric_numbers);
    agrees("surfaces", surfaces, fixture.numbers("surfaces"), 1e-13);
    let hinge = hinges
        .stiffness
        .iter()
        .map(|map| force_number(map.of(Scalar::new(1.0))));
    agrees("hinge", hinge, fixture.numbers("hinge"), 0.0);
}

/// The drop is numga's: its energies and seven of its sixty states. The contact switches on
/// and off along the way and the steps solve a stiff system, so rounding grows: the largest
/// miss is `2.9e-12` (frame 20, after 80 steps), within `1e-10`.
#[test]
fn the_drop_is_numgas() {
    let fixture = numga();
    let scene = Scene::new();
    let step = |state: &State, dt: f64| scene.drop_step(state, dt);
    let states: Vec<State> =
        trajectory(step, initial_drop_state(), DT, N_STEPS, N_FRAMES).collect();
    for frame in [0, 1, 5, 10, 20, 40, 59] {
        let key = format!("frame_{frame}");
        let theirs = fixture_state(&fixture, &key);
        agrees(&key, state_numbers(&states[frame]), &theirs, 1e-10);
    }
    let energies = states.iter().map(|state| scene.energy(state).s());
    agrees("energies", energies, fixture.numbers("energies"), 1e-10);
}

/// The dynamics at the moving state are numga's: the links' motors and weights, the inverse
/// dynamics, the mass matrix's three blocks, the forward dynamics, and the ground's contact.
/// The state is this port's own after 80 steps, `2.9e-12` off numga's, so everything is
/// compared to `1e-10` of its scale; the largest miss is `7.9e-12` (the contact's damping).
#[test]
fn the_dynamics_are_numgas() {
    let fixture = numga();
    let scene = Scene::new();
    let Scene {
        robot,
        gravity,
        ground,
        ..
    } = &scene;
    let state = moving(&scene);
    let theirs = fixture_state(&fixture, "frame_20");
    agrees("the state", state_numbers(&state), &theirs, 1e-10);
    let State {
        motor,
        rate,
        angles,
        speeds,
    } = &state;
    let motors = forward_kinematics(robot, *motor, angles);
    let link_motors = motors.iter().copied().flat_map(motor_numbers);
    agrees(
        "link_motors",
        link_motors,
        fixture.numbers("link_motors"),
        1e-10,
    );
    let weights = weights(robot, *gravity, &motors);
    let weight_numbers = weights.iter().flat_map(forque_numbers);
    agrees("weights", weight_numbers, fixture.numbers("weights"), 1e-10);

    let (forque, forces) = inverse_dynamics(robot, &motors, *rate, speeds, *rate, speeds, &weights);
    let theirs = fixture.numbers("inverse_forque");
    agrees("inverse_forque", forque_numbers(forque), theirs, 1e-10);
    let theirs = fixture.numbers("inverse_forces");
    agrees(
        "inverse_forces",
        forces.iter().map(force_number),
        theirs,
        1e-10,
    );

    let blocks = mass_matrix(robot, &motors);
    let theirs = fixture.numbers("root_block");
    agrees("root_block", map_numbers(blocks.root), theirs, 1e-10);
    let coupling = blocks
        .coupling
        .iter()
        .flat_map(|cell| meets().map(|b| force_number(cell.of(b))));
    agrees("coupling", coupling, fixture.numbers("coupling"), 1e-10);
    let n = speeds.len();
    let columns = (0..n).flat_map(|k| {
        let unit = Field::from_fn(n, |e| Scalar::new(f64::from(u8::from(e == k))));
        let column = blocks.joints.of(&unit);
        column.iter().map(force_number).collect::<Vec<f64>>()
    });
    agrees(
        "joint_block",
        columns,
        fixture.numbers("joint_block"),
        1e-10,
    );

    let (acceleration, accelerations) =
        forward_dynamics(robot, &motors, *rate, speeds, &(&forces * 0.25), &weights);
    let theirs = fixture.numbers("forward_acceleration");
    agrees(
        "forward_acceleration",
        rate_numbers(acceleration),
        theirs,
        1e-10,
    );
    let theirs = fixture.numbers("forward_accelerations");
    let ours = accelerations.iter().map(|a| a.s());
    agrees("forward_accelerations", ours, theirs, 1e-10);

    let joint_rates = joint_rates(&robot.tree, &carried_axes(robot, &motors));
    let rates = joint_rates.of(speeds).map(|r| r + *rate);
    let ours = rates.iter().flat_map(rate_numbers);
    agrees("link_rates", ours, fixture.numbers("link_rates"), 1e-10);
    let contact = ground_contact(&robot.tree.balls, ground, &motors, &rates);
    let pushes = contact.pushes.iter().flat_map(forque_numbers);
    agrees(
        "contact_pushes",
        pushes,
        fixture.numbers("contact_pushes"),
        1e-10,
    );
    let damping = contact.damping_maps.iter().flat_map(map_numbers);
    let theirs = fixture.numbers("contact_damping");
    agrees("contact_damping", damping, theirs, 1e-10);
    let stiffness = contact.stiffness_maps.iter().flat_map(map_numbers);
    let theirs = fixture.numbers("contact_stiffness");
    agrees("contact_stiffness", stiffness, theirs, 1e-10);
}

/// Free flight is numga's: eight steps from the flight state with the joint speeds numpy drew,
/// to `1e-13` (off by `2.1e-15`). The crate's own draws are within numga's bound.
#[test]
fn the_free_flight_is_numgas() {
    let fixture = numga();
    let scene = Scene::new();
    let drawn = fixture.numbers("flight_speeds").iter();
    let drawn: Field<Scalar> = drawn.map(|&speed| Scalar::new(speed)).collect();
    let step = |state: &State, dt: f64| scene.free_step(state, dt);
    let flown = advance(step, flight_state(drawn), DT, 8);
    let theirs = fixture_state(&fixture, "flight_8");
    agrees("flight_8", state_numbers(&flown), &theirs, 1e-13);
    let ours = flight_speeds();
    assert_eq!(ours.len(), 17);
    assert!(ours.iter().all(|speed| speed.s().abs() <= 0.5));
}

type D = Dual<f64, 1>;

/// The links' motors along a motion from a state, over jets in the time: the root's motor
/// turned by `exp(t twist / 2)`, each angle advanced by `t` times its speed.
fn links_in_motion(scene: &Scene, state: &State, twist: Rate, speeds: &Field<Scalar>) -> Vec<M<D>> {
    let time = D::variable(0.0, 0);
    let turn = (twist.map_coefs(D::constant) * (time * D::constant(0.5))).exp();
    let angles = state.angles.zip_with(speeds, |angle, speed| {
        angle.map_coefs(D::constant) + speed.map_coefs(D::constant) * time
    });
    forward_kinematics(&scene.robot, turn * lift(state.motor), &angles)
}

/// A carried point's place and velocity, from its jet.
fn place_and_velocity(motor: M<D>, point: Point) -> (Point, Point) {
    let carried = motor >> point.map_coefs(D::constant);
    (carried.map_coefs(|c| c.re), carried.map_coefs(|c| c.du[0]))
}

/// The joints' speeds with joint `k` alone turning, at unit speed.
fn one_turning(n: usize, k: usize) -> Field<Scalar> {
    Field::from_fn(n, |e| Scalar::new(f64::from(u8::from(e == k))))
}

/// **The joint-rate map is the Jacobian of the forward kinematics.** Along each of the 23
/// directions of motion (the six twists of the root, the seventeen joints), jets through the
/// forward kinematics give the velocity of four corners of every link; numga's map, written
/// from the carried axes and the paths, gives each link's rate, which sweeps a point at
/// `rate × point`.
#[test]
fn the_joint_rate_map_is_the_kinematics_jacobian() {
    let scene = Scene::new();
    let state = moving(&scene);
    let robot = &scene.robot;
    let motors = forward_kinematics(robot, state.motor, &state.angles);
    let joint_rates = joint_rates(&robot.tree, &carried_axes(robot, &motors));
    let n = state.angles.len();
    let root_turns = meets().map(|twist| (twist, Field::<Scalar>::zeros(n)));
    let joint_turns = (0..n).map(|k| (Rate::zero(), one_turning(n, k)));
    let mut largest = 0.0;
    for (twist, speeds) in root_turns.into_iter().chain(joint_turns) {
        let rates = joint_rates.of(&speeds).map(|r| r + twist);
        let links = links_in_motion(&scene, &state, twist, &speeds);
        for (link, rate) in links.iter().zip(rates.iter()) {
            for corner in corners() {
                let (place, velocity) = place_and_velocity(*link, corner);
                let swept = rate.commutator(place);
                largest = larger(largest, velocity.max_abs_diff(&swept));
            }
        }
    }
    println!("the joint-rate map off the jets by {largest:.1e}");
    assert!(largest < 1e-13, "{largest:e}");
}

/// **The mass matrix is the inertias pulled back.** Along the state's own motion, jets give the
/// velocity of each of the point masses the links are made of, and half the masses times their
/// squared speeds is the kinetic energy; numga's is the three blocks of the mass matrix on the
/// root's rate and the joints' speeds.
#[test]
fn the_mass_matrix_gives_the_point_masses_energy() {
    let scene = Scene::new();
    let state = moving(&scene);
    let links = links_in_motion(&scene, &state, state.rate, &state.speeds);
    let (_, carriers, _, _) = humanoid();
    let pose = home_pose();
    let parts = part_bodies().zip(pose.samples.iter().zip(&pose.sample_masses));
    let energy = parts.fold(0.0, |sum, (body, (samples, mass))| {
        let speeds_squared = samples.iter().map(|&sample| {
            let (_, velocity) = place_and_velocity(links[carriers[body]], sample);
            velocity.ideal_norm_squared()
        });
        sum + 0.5 * mass * speeds_squared.sum::<f64>()
    });
    let by_blocks = kinetic_energy(&scene.robot, &state).s();
    let miss = (energy - by_blocks).abs() / by_blocks;
    println!("the kinetic energy {by_blocks:.4}, off the point masses' by {miss:.1e}");
    assert!(miss < 1e-12, "{miss:e}");
}

/// The joints' forces that hold the robot still at a placement against its weights, its
/// springs and its stops, by hand: the weights pulled back through the joint-rate map's
/// adjugate, and each hinge's own force. The gradient of the potential energy in the angles.
fn holding_forces(scene: &Scene, motor: M, angles: &Field<Scalar>) -> Field<Force> {
    let Scene {
        robot,
        gravity,
        hinges,
        ..
    } = scene;
    let motors = forward_kinematics(robot, motor, angles);
    let back = joint_rates(&robot.tree, &carried_axes(robot, &motors)).adjugate();
    let lifted = back.of(&weights(robot, *gravity, &motors).map(|weight| -weight));
    let overruns = overruns(hinges, angles);
    let stops = active_stops(hinges, &overruns);
    lifted + of_each(&hinges.stiffness, angles) + of_each(&stops, &overruns)
}

/// The potential energy with the root's motor turned by a twist first: a function of the
/// twist, for the gradient at the root.
fn turned_energy<T: Real>(scene: &Scene, state: &State, twist: Rate<(), T>) -> T {
    let motor = (twist * T::from_f64(0.5)).exp() * lift(state.motor);
    let angles = state.angles.map(|angle| angle.map_coefs(T::from_f64));
    potential_energy(&scene.robot, scene.gravity, &scene.hinges, motor, &angles)
}

/// **The joints' forces are the potential energy's gradient.** The tape records the energy of
/// the weights, springs and stops once through the forward kinematics and sweeps back to all
/// seventeen angles; jets take the same gradient angle by angle, and the root's along its six
/// twists. By hand they are the holding forces above, which are also what the inverse dynamics
/// returns at rest, and the forque on the root.
#[test]
fn the_holding_forces_are_the_energys_gradient() {
    let scene = Scene::new();
    let state = moving(&scene);
    let Scene {
        robot,
        gravity,
        hinges,
        ..
    } = &scene;
    let (value, slopes) = field::gradient(
        |angles| potential_energy(robot, *gravity, hinges, lift(state.motor), angles),
        &state.angles,
    );
    let (same, forward) = field::gradient_forward(
        |angles| potential_energy(robot, *gravity, hinges, lift(state.motor), angles),
        &state.angles,
    );
    assert!((value - same).abs() < 1e-12 * value.abs());
    let by_hand = holding_forces(&scene, state.motor, &state.angles);
    let one = Scalar::new(1.0);
    let scale = by_hand.iter().map(|force| force_number(force).abs());
    let scale = scale.fold(0.0, larger);
    let mut largest = [0.0; 2];
    for e in 0..by_hand.len() {
        let force = force_number(by_hand.site(e));
        let (taped, jetted) = (slopes.site(e).of(one).s(), forward.site(e).of(one).s());
        largest[0] = larger(largest[0], (taped - force).abs());
        largest[1] = larger(largest[1], (jetted - force).abs());
    }
    println!(
        "the holding forces (largest {scale:.1}) off the tape's by {:.1e}, the jets' by {:.1e}",
        largest[0], largest[1]
    );
    assert!(largest[0] < 1e-12 * scale, "the tape: {:e}", largest[0]);
    assert!(largest[1] < 1e-12 * scale, "the jets: {:e}", largest[1]);

    // The inverse dynamics at rest, loaded with the weights, returns the weights' share.
    let motors = forward_kinematics(robot, state.motor, &state.angles);
    let rest = Field::zeros(by_hand.len());
    let weights = weights(robot, *gravity, &motors);
    let (forque, forces) = inverse_dynamics(
        robot,
        &motors,
        Rate::zero(),
        &rest,
        Rate::zero(),
        &rest,
        &weights,
    );
    let overruns = overruns(hinges, &state.angles);
    let stops = active_stops(hinges, &overruns);
    let hinged = forces + of_each(&hinges.stiffness, &state.angles) + of_each(&stops, &overruns);
    let miss = hinged.iter().zip(by_hand.iter());
    let miss = miss.map(|(a, b)| a.max_abs_diff(&b)).fold(0.0, larger);
    assert!(miss < 1e-12 * scale, "{miss:e}");

    // The root: the energy's gradient in a twist of the whole robot is the root's forque.
    let (_, slope) = jet::gradient(|twist| turned_energy(&scene, &state, twist), Rate::zero());
    let root_scale = forque_numbers(forque).into_iter().map(f64::abs);
    let root_scale = root_scale.fold(0.0, larger);
    let misses = meets().map(|twist| (slope.of(twist) - (twist & forque)).s().abs());
    let root_miss = misses.into_iter().fold(0.0, larger);
    println!("the root's forque (largest {root_scale:.1}) off the jets' by {root_miss:.1e}");
    assert!(root_miss < 1e-12 * root_scale, "{root_miss:e}");
}

/// The forque of the ground's push on a ball about a point held at `bottom`, with the ball's
/// lowest point displaced from there by a twist and the link moving at a rate: the function
/// whose derivatives the contact's two maps are.
fn contact_forque<T: Real>(
    ground: &Ground,
    bottom: Point,
    twist: Rate<(), T>,
    rate: Rate<(), T>,
) -> Forque<(), T> {
    let held = bottom.map_coefs(T::from_f64);
    let displaced = held + twist.commutator(held);
    let stiffness = ground.stiffness.site(0).s();
    let push = ball_push(
        ground.plane,
        displaced,
        rate,
        stiffness,
        ground.damping,
        ground.friction,
    );
    push.force & held
}

/// The ground under one ball alone, with a friction.
fn ground_under(ground: &Ground, ball: usize, friction: f64) -> Ground {
    Ground {
        plane: ground.plane,
        surfaces: vec![ground.surfaces[ball]],
        stiffness: Field::from_fn(1, |_| ground.stiffness.site(ball)),
        damping: ground.damping,
        friction,
    }
}

/// **The contact's maps are the push's derivatives, with what numga holds.** For every ball
/// that the ground pushes at the moving state, jets take the derivative of the push's forque in
/// the link's rate and in a displacement of the lowest point:
///
/// * without friction the derivative in the rate is the damping map, negated (the implicit
///   step moves it to the mass matrix's side);
/// * with friction the damping map leaves out one term, the change of the push that friction
///   scales, `bottom & sliding (ground & swept) friction depth stiffness damping` (`swept` is
///   `bottom × rate`, the point's velocity reversed, so the map is the derivative less it). At
///   numga's friction of 30 that term is larger than the map;
/// * at rest the derivative in the displacement is the stiffness map, negated. In motion numga
///   holds the damper's share of the push and the point's velocity.
#[test]
fn the_contact_maps_are_the_pushs_derivatives() {
    let scene = Scene::new();
    let state = moving(&scene);
    let Scene { robot, ground, .. } = &scene;
    let motors = forward_kinematics(robot, state.motor, &state.angles);
    let joint_rates = joint_rates(&robot.tree, &carried_axes(robot, &motors));
    let rates = joint_rates.of(&state.speeds).map(|r| r + state.rate);
    let still = Field::<Rate>::zeros(motors.len());
    let bottoms = bottoms(&robot.tree.balls, ground, &motors);
    let scale = |map: Inertia| map_numbers(map).map(f64::abs).fold(0.0, larger);
    let mut pushed = 0;
    let (mut largest, mut held_share) = ([0.0; 3], 0.0);
    for (ball, (&link, &bottom)) in robot.tree.balls.iter().zip(&bottoms).enumerate() {
        let rate = rates.site(link);
        let stiffness = ground.stiffness.site(ball).s();
        let (damping, friction) = (ground.damping, ground.friction);
        let push = ball_push(ground.plane, bottom, rate, stiffness, damping, friction);
        if push.push <= 0.0 {
            continue;
        }
        pushed += 1;
        let no_twist = || Rate::zero().map_coefs(jet::Jet::constant);

        let smooth = ground_under(ground, ball, 0.0);
        let by_hand = ground_contact(&[link], &smooth, &motors, &rates);
        let (_, slope): (_, Inertia) = jet::jacobian(
            |rate| contact_forque(&smooth, bottom, no_twist(), rate),
            rate,
        );
        let dampers = by_hand.damping_maps.site(link);
        let miss = slope.max_abs_diff(&-dampers) / scale(dampers);
        largest[0] = larger(largest[0], miss);

        let rough = ground_under(ground, ball, friction);
        let by_hand = ground_contact(&[link], &rough, &motors, &rates);
        let (_, slope): (_, Inertia) = jet::jacobian(
            |rate| contact_forque(&rough, bottom, no_twist(), rate),
            rate,
        );
        let velocity = rate.commutator(bottom);
        let sliding = velocity - ground.plane.dual() * (ground.plane & velocity);
        let swept = bottom.commutator(Rate::slot());
        let held_gain = push.depth * stiffness * damping * friction;
        let held: Inertia = bottom & (sliding * ((ground.plane & swept) * held_gain));
        let dampers = by_hand.damping_maps.site(link);
        let miss = slope.max_abs_diff(&-(dampers - held)) / scale(dampers);
        held_share = larger(held_share, scale(held) / scale(dampers));
        largest[1] = larger(largest[1], miss);

        let by_hand = ground_contact(&[link], &rough, &motors, &still);
        let (_, slope): (_, Inertia) = jet::jacobian(
            |twist| contact_forque(&rough, bottom, twist, no_twist()),
            Rate::zero(),
        );
        let springs = by_hand.stiffness_maps.site(link);
        let miss = slope.max_abs_diff(&-springs) / scale(springs);
        largest[2] = larger(largest[2], miss);
    }
    let [smooth, rough, sprung] = largest;
    println!(
        "{pushed} balls pushed; the maps off the jets' by {smooth:.1e}, {rough:.1e}, {sprung:.1e}"
    );
    println!("the term numga holds is up to {held_share:.1} of the damping map");
    assert!(pushed > 0, "the state is in contact");
    assert!(largest.iter().all(|miss| *miss < 1e-12), "{largest:?}");
}

/// The time of each way to the seventeen joint forces of the potential energy (by hand, on the
/// tape, by jets), and of a step in free flight and on the ground.
#[test]
#[ignore = "timings, a few seconds"]
fn timings() {
    use std::hint::black_box;
    use std::time::Instant;
    let scene = Scene::new();
    let state = moving(&scene);
    let Scene {
        robot,
        gravity,
        hinges,
        ..
    } = &scene;
    let rounds = 2000;
    let per_round = |start: Instant| start.elapsed() / rounds;

    let start = Instant::now();
    for _ in 0..rounds {
        let angles = black_box(&state.angles);
        black_box(holding_forces(&scene, state.motor, angles));
    }
    println!("the holding forces by hand: {:.2?}", per_round(start));
    let start = Instant::now();
    for _ in 0..rounds {
        black_box(field::gradient(
            |angles| potential_energy(robot, *gravity, hinges, lift(state.motor), angles),
            black_box(&state.angles),
        ));
    }
    println!("the holding forces on the tape: {:.2?}", per_round(start));
    let start = Instant::now();
    for _ in 0..rounds {
        black_box(field::gradient_forward(
            |angles| potential_energy(robot, *gravity, hinges, lift(state.motor), angles),
            black_box(&state.angles),
        ));
    }
    println!("the holding forces by jets: {:.2?}", per_round(start));
    let start = Instant::now();
    for _ in 0..rounds {
        let angles = black_box(&state.angles);
        black_box(potential_energy(
            robot,
            *gravity,
            hinges,
            state.motor,
            angles,
        ));
    }
    println!("the potential energy alone: {:.2?}", per_round(start));

    let free = |state: &State, dt: f64| scene.free_step(state, dt);
    let start = Instant::now();
    let flown = advance(free, flight_state(flight_speeds()), DT, rounds as usize);
    println!("a step in free flight: {:.2?}", per_round(start));
    assert!(flown.rate.max_abs_diff(&Rate::zero()).is_finite());
    let drop = |state: &State, dt: f64| scene.drop_step(state, dt);
    let start = Instant::now();
    let landed = advance(drop, initial_drop_state(), DT, rounds as usize);
    println!("a step of the drop: {:.2?}", per_round(start));
    assert!(landed.rate.max_abs_diff(&Rate::zero()).is_finite());
}
