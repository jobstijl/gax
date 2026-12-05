//! The math (numga's `core.py`): the reduced-coordinate dynamics of a branching robot in
//! projective space (`gax::pga3d`). No drawing.
//!
//! A joint's axis per unit speed and a link's rate are extrinsic lines, lines of turn
//! (`Twist`); a link's momentum and a forque on it are intrinsic lines, joined from points
//! (`Forque`). A joint's generalized force is an antiscalar, paired with its scalar speed. One
//! motor sandwich carries axes, rates, momenta, forques and inertias between frames, and the
//! commutator is both rigid-body cross products: `rate × axis` turns a joint's axis with its
//! link, `rate × momentum` transports momentum.
//!
//! **The joint-rate map is the Jacobian, and it is not derived.** Summing joint speeds along
//! each tree path from the root is a sparse map from joint speeds to link rates,
//! `(Twist <- Scalar)[links <- joints]`, whose cells are the carried axes: the link rates are
//! linear in the speeds, so once the axes are placed there is nothing to differentiate. Its
//! adjugate sums each subtree's forques back onto its joint's axis (`axis & forque`). Inverse
//! dynamics runs the map forward for rates and accelerations and its adjugate back for
//! forces; the mass matrix is the link inertias pulled back through it, in three blocks, and
//! forward dynamics eliminates the root's block. The implicit step pulls the damping and the
//! stiffness of the hinges, the stops and the ground back the same way. The tests take the
//! same derivatives by jets and by the tape through the forward kinematics.

use gax::field::{Field, SparseMap};
use gax::pga3d::{self, Direction, Forque, Motor, Plane, Point, Scalar};
use gax::{Real, Unit};
use gax_numga_examples::shared::mechanics_contact::{Quadric, lowest_point, moved};

/// A placement (numga's `Motor`).
pub type M<T = f64> = Unit<Motor<(), T>>;
/// A joint's axis per unit speed, a link's rate or acceleration: an extrinsic line (numga's
/// `Rate+`; gax's `Twist`).
pub type Rate<S = (), T = f64> = pga3d::Line<S, T>;
/// A joint's generalized force, paired with its scalar speed (numga's `Force-`).
pub type Force<S = (), T = f64> = pga3d::intrinsic::Pseudoscalar<S, T>;
/// A link's rate to its momentum; a contact's damping or stiffness on a link (numga's
/// `Inertia`).
pub type Inertia = Forque<(Rate,)>;
/// A joint's speed or angle to its force (numga's `Hinge`).
pub type Hinge = Force<(Scalar,)>;

/// The tree of links (numga's `Tree`): joint `e` turns link `heads[e]` on link `tails[e]`.
pub struct Tree {
    #[cfg_attr(not(test), allow(dead_code))] // numga's test loads the root
    pub root: usize,
    pub tails: Vec<usize>,
    pub heads: Vec<usize>,
    /// One where a joint lies between the root and a link, `[links <- joints]`.
    pub paths: SparseMap<Scalar>,
    /// The link that carries each contact ball.
    pub balls: Vec<usize>,
}

impl Tree {
    pub fn n_links(&self) -> usize {
        self.paths.shape().0
    }

    pub fn n_joints(&self) -> usize {
        self.tails.len()
    }
}

/// The tree of the directed joints `[tail, head]` over `n_links` links, `n_generations` deep
/// (numga's `kinematic_tree`): the paths are the heads' readings turned back, composed with the
/// parents' once for each generation.
///
/// # Panics
/// If a joint's tail is not the root or the head of an earlier joint (the kinematics place the
/// links joint by joint), or there is not one root.
#[must_use]
pub fn kinematic_tree(
    n_links: usize,
    joints: &[[usize; 2]],
    ball_carriers: &[usize],
    n_generations: usize,
) -> Tree {
    let (tails, heads): (Vec<usize>, Vec<usize>) = joints.iter().map(|&[a, b]| (a, b)).unzip();
    let roots: Vec<usize> = (0..n_links).filter(|v| !heads.contains(v)).collect();
    assert_eq!(roots.len(), 1, "a tree has one root");
    for (e, tail) in tails.iter().enumerate() {
        assert!(
            *tail == roots[0] || heads[..e].contains(tail),
            "joint {e} comes before its parent's"
        );
    }
    let onto_heads = SparseMap::<Scalar>::selection(&heads, n_links).reverse();
    let parents = &onto_heads * &SparseMap::<Scalar>::selection(&tails, n_links);
    let mut paths = onto_heads.clone();
    for _ in 1..n_generations {
        paths = &onto_heads + &(&parents * &paths);
    }
    Tree {
        root: roots[0],
        tails,
        heads,
        paths,
        balls: ball_carriers.to_vec(),
    }
}

/// The robot: its tree, the hinges' axes in the home pose, and each link's inertia and
/// weighted centre of mass in the home pose (numga's `humanoid_model`).
pub struct Robot {
    pub tree: Tree,
    pub home_axes: Field<Rate>,
    pub inertias: Field<Inertia>,
    pub mass_points: Field<Point>,
}

/// A robot's state (numga's `State`): the root's motor and rate, and each hinge's angle and
/// speed.
#[derive(Clone, Debug)]
pub struct State {
    pub motor: M,
    pub rate: Rate,
    pub angles: Field<Scalar>,
    pub speeds: Field<Scalar>,
}

/// The hinges' passive springs and dampers and their one-sided stops.
pub struct Hinges {
    pub stiffness: Field<Hinge>,
    pub damping: Field<Hinge>,
    pub low_stops: Field<Scalar>,
    pub high_stops: Field<Scalar>,
    pub stop_stiffness: Field<Hinge>,
}

/// The level ground and the balls that touch it: the upward plane, each ball's quadric in its
/// link's home frame, and the contact's spring, damper and friction.
pub struct Ground {
    pub plane: Plane,
    pub surfaces: Vec<Quadric>,
    pub stiffness: Field<Scalar>,
    pub damping: f64,
    pub friction: f64,
}

/// The links' motors: the root's composed with each joint's turn about its home axis, down
/// the tree (numga's `forward_kinematics`). Over any coefficients, so that jets and the tape
/// differentiate it.
#[must_use]
pub fn forward_kinematics<T: Real>(
    robot: &Robot,
    motor: M<T>,
    angles: &Field<Scalar<(), T>>,
) -> Vec<M<T>> {
    let tree = &robot.tree;
    let mut motors = vec![motor; tree.n_links()];
    for (e, (&tail, &head)) in tree.tails.iter().zip(&tree.heads).enumerate() {
        let axis = robot.home_axes.site(e).map_coefs(T::from_f64);
        let turn = (axis * (angles.site(e) * T::from_f64(0.5))).exp();
        motors[head] = motors[tail] * turn;
    }
    motors
}

/// Each hinge's axis, carried by the link it turns on.
#[must_use]
pub fn carried_axes(robot: &Robot, motors: &[M]) -> Field<Rate> {
    let tails = &robot.tree.tails;
    Field::from_fn(tails.len(), |e| motors[tails[e]] >> robot.home_axes.site(e))
}

/// Joint speeds to link rates, `(Rate <- Scalar)[links <- joints]`: the carried axes along the
/// paths. The Jacobian of the links' motion in the joint angles.
#[must_use]
pub fn joint_rates(tree: &Tree, axes: &Field<Rate>) -> SparseMap<Rate<(Scalar,)>> {
    &tree.paths * &SparseMap::from_diagonal(&axes.map(|axis| axis * Scalar::slot()))
}

/// The links' inertias in the world: `motor >> inertia(motor << Rate)`.
#[must_use]
pub fn world_inertias(robot: &Robot, motors: &[M]) -> Field<Inertia> {
    Field::from_fn(motors.len(), |v| {
        motors[v] >> robot.inertias.site(v).of(motors[v] << Rate::slot())
    })
}

/// The root forque and the joints' generalized forces that balance the links' inertia and
/// momentum transport at these rates and accelerations against the external forques (numga's
/// `inverse_dynamics`, recursive Newton–Euler).
#[must_use]
#[allow(clippy::too_many_arguments)] // numga's signature
pub fn inverse_dynamics(
    robot: &Robot,
    motors: &[M],
    rate: Rate,
    speeds: &Field<Scalar>,
    acceleration: Rate,
    accelerations: &Field<Scalar>,
    external_forques: &Field<Forque>,
) -> (Forque, Field<Force>) {
    let tree = &robot.tree;
    let axes = carried_axes(robot, motors);
    let joint_rates = joint_rates(tree, &axes);
    let world_inertias = world_inertias(robot, motors);
    // Propagate link rates outward; each turning child link adds `rate × axis · speed` down
    // its subtree.
    let rates = joint_rates.of(speeds).map(|r| r + rate);
    let velocity_products = Field::from_fn(tree.n_joints(), |e| {
        rates.site(tree.heads[e]).commutator(axes.site(e)) * speeds.site(e)
    });
    let link_accelerations = (&joint_rates.of(accelerations)
        + &tree.paths.weigh(&velocity_products))
        .map(|a| a + acceleration);
    let forques = Field::from_fn(tree.n_links(), |v| {
        let (inertia, link_rate) = (world_inertias.site(v), rates.site(v));
        let momentum = inertia.of(link_rate);
        inertia.of(link_accelerations.site(v)) + link_rate.commutator(momentum)
            - external_forques.site(v)
    });
    // Sum all link forques onto the root and pull subtree forques back onto each joint axis.
    (forques.sum(), joint_rates.adjugate().of(&forques))
}

/// The mass matrix, in blocks: the root's inertia, the coupling of the root's rate to the
/// joints' forces, and the joints' own block.
pub struct Blocks {
    pub root: Inertia,
    pub coupling: Field<Force<(Rate,)>>,
    pub joints: SparseMap<Hinge>,
}

/// Link maps from rates to forques pulled back through the joint-rate map (numga's
/// `rate_pullback`): the links' inertias give the mass matrix, and a contact's or a damper's
/// map joins it the same way.
#[must_use]
pub fn rate_pullback(
    joint_rates: &SparseMap<Rate<(Scalar,)>>,
    link_maps: &Field<Inertia>,
) -> Blocks {
    let back = joint_rates.adjugate();
    Blocks {
        root: link_maps.sum(),
        coupling: back.of(link_maps),
        joints: back.compose(&SparseMap::from_diagonal(link_maps).compose(joint_rates)),
    }
}

/// The root's rate and the joints' speeds that the blocks send to a forque and joint forces
/// (numga's `coupled_rates`): the root's block is eliminated, and the joints' reduced system
/// solved by one LU.
///
/// # Panics
/// If the root's block or the reduced system is singular.
#[must_use]
pub fn coupled_rates(
    blocks: &Blocks,
    forque: Forque,
    forces: &Field<Force>,
) -> (Rate, Field<Scalar>) {
    let Blocks {
        root,
        coupling,
        joints,
    } = blocks;
    let n = coupling.len();
    let root_inverse = root.inverse();
    let back: Field<Forque<(Scalar,)>> = coupling.map(|cell| cell.adjugate());
    let through_root: Field<Rate<(Scalar,)>> = back.map(|cell| root_inverse.of(cell));
    let pairs = (0..n).flat_map(|i| (0..n).map(move |j| (i, j)));
    let eliminated = pairs.map(|(i, j)| (i, j, coupling.site(i).of(through_root.site(j))));
    let reduced = joints - &SparseMap::from_triples(eliminated, (n, n));
    let root_rate = root_inverse.of(forque);
    let loads = forces.zip_with(coupling, |force, cell| force - cell.of(root_rate));
    let speeds = reduced.solve_direct(&loads);
    let carried = back.zip_with(&speeds, |cell, speed| cell.of(speed)).sum();
    (root_inverse.of(forque - carried), speeds)
}

/// The mass matrix at the links' motors (numga's `mass_matrix`).
#[must_use]
pub fn mass_matrix(robot: &Robot, motors: &[M]) -> Blocks {
    let joint_rates = joint_rates(&robot.tree, &carried_axes(robot, motors));
    rate_pullback(&joint_rates, &world_inertias(robot, motors))
}

/// The root's acceleration and the joints' under joint forces and external forques (numga's
/// `forward_dynamics`): the mass matrix solved against the loads less the bias at no
/// acceleration.
#[must_use]
#[cfg_attr(not(test), allow(dead_code))] // numga's round trip, in the tests
pub fn forward_dynamics(
    robot: &Robot,
    motors: &[M],
    rate: Rate,
    speeds: &Field<Scalar>,
    forces: &Field<Force>,
    external_forques: &Field<Forque>,
) -> (Rate, Field<Scalar>) {
    let rest = Field::zeros(speeds.len());
    let (root_bias, joint_bias) = inverse_dynamics(
        robot,
        motors,
        rate,
        speeds,
        Rate::zero(),
        &rest,
        external_forques,
    );
    coupled_rates(
        &mass_matrix(robot, motors),
        -root_bias,
        &(forces - &joint_bias),
    )
}

/// The ground's push on a ball at its lowest point: how deep the point is, the normal push
/// (never a pull), and the force, with friction against the point's sliding.
pub struct Push<T: Real> {
    pub depth: T,
    pub push: T,
    pub force: Point<(), T>,
}

/// The push at the lowest point `bottom` of a ball on a link moving at `rate`: a spring on the
/// depth, a damper on the sinking speed, and friction in proportion to the push. Over any
/// coefficients: the tests differentiate it by jets.
#[must_use]
pub fn ball_push<T: Real>(
    ground: Plane,
    bottom: Point<(), T>,
    rate: Rate<(), T>,
    stiffness: f64,
    damping: f64,
    friction: f64,
) -> Push<T> {
    let c = T::from_f64;
    let ground = ground.map_coefs(c);
    let up_direction = ground.dual();
    let velocity = rate.commutator(bottom);
    let depth = (-(ground & bottom)).s().max(T::zero());
    let sinking_speed = -(ground & velocity).s();
    // Clamp normal forces nonnegative so rising contacts never pull a ball toward the ground.
    let push = (depth * c(stiffness) * (T::one() + c(damping) * sinking_speed)).max(T::zero());
    let sliding = velocity - up_direction * (ground & velocity);
    Push {
        depth,
        push,
        force: up_direction * push - sliding * (push * c(friction)),
    }
}

/// The ground's contact on the links: the forques, and the maps from a link's rate to the
/// forque its contact's damping and its stiffness answer with.
pub struct Contact {
    pub pushes: Field<Forque>,
    pub damping_maps: Field<Inertia>,
    pub stiffness_maps: Field<Inertia>,
}

/// Each ball's lowest point in the world.
#[must_use]
pub fn bottoms(balls: &[usize], ground: &Ground, motors: &[M]) -> Vec<Point> {
    let up_direction = ground.plane.dual().cast::<Direction>();
    let placed = balls.iter().zip(&ground.surfaces);
    placed
        .map(|(&link, &surface)| lowest_point(moved(motors[link], surface), up_direction))
        .collect()
}

/// The ground's contact at each ball's lowest point, summed onto the links (numga's
/// `ground_contact`). The maps are the push's linearisation at the lowest point held where it
/// is, with the push that friction scales held too: numga's, by hand.
#[must_use]
pub fn ground_contact(
    balls: &[usize],
    ground: &Ground,
    motors: &[M],
    rates: &Field<Rate>,
) -> Contact {
    let up_direction = ground.plane.dual();
    let normal_part = up_direction * (ground.plane & Point::slot());
    let n_links = motors.len();
    let mut contact = Contact {
        pushes: Field::zeros(n_links),
        damping_maps: Field::zeros(n_links),
        stiffness_maps: Field::zeros(n_links),
    };
    let bottoms = bottoms(balls, ground, motors);
    for (ball, (&link, &bottom)) in balls.iter().zip(&bottoms).enumerate() {
        let stiffness = ground.stiffness.site(ball).s();
        let Push { depth, push, force } = ball_push(
            ground.plane,
            bottom,
            rates.site(link),
            stiffness,
            ground.damping,
            ground.friction,
        );
        let dampers = normal_part * (depth * stiffness * ground.damping)
            + (Point::slot() - normal_part) * (push * ground.friction);
        let springs = normal_part * if depth > 0.0 { stiffness } else { 0.0 };
        let swept = bottom.commutator(Rate::slot());
        contact.pushes.sites_mut()[link] += force & bottom;
        contact.damping_maps.sites_mut()[link] += bottom & dampers.of(swept);
        contact.stiffness_maps.sites_mut()[link] += bottom & springs.of(swept);
    }
    contact
}

/// How far each angle is past a stop: positive above the high one, negative below the low.
pub fn overruns<T: Real>(hinges: &Hinges, angles: &Field<Scalar<(), T>>) -> Field<Scalar<(), T>> {
    Field::from_fn(angles.len(), |e| {
        let angle = angles.site(e).s();
        let [low, high] =
            [&hinges.low_stops, &hinges.high_stops].map(|s| T::from_f64(s.site(e).s()));
        Scalar::new((angle - high).max(T::zero()) + (angle - low).min(T::zero()))
    })
}

/// The stops that are overrun, as hinge maps; nothing for the others.
pub fn active_stops(hinges: &Hinges, overruns: &Field<Scalar>) -> Field<Hinge> {
    overruns.zip_with(&hinges.stop_stiffness, |overrun, stop| {
        if overrun.s().abs() > 0.0 {
            stop
        } else {
            Hinge::zero()
        }
    })
}

/// Each hinge map applied to its joint's number.
pub fn of_each(maps: &Field<Hinge>, values: &Field<Scalar>) -> Field<Force> {
    maps.zip_with(values, |map, value| map.of(value))
}

/// The links' weights: gravity joined with the weighted centres of mass.
pub fn weights(robot: &Robot, gravity: Point, motors: &[M]) -> Field<Forque> {
    Field::from_fn(motors.len(), |v| {
        gravity & (motors[v] >> robot.mass_points.site(v))
    })
}

/// The state a linearly implicit Euler step later, from the bias at no acceleration and the
/// maps the implicit forces add to the mass matrix: what `free_step` and `drop_step` share.
#[allow(clippy::too_many_arguments)]
fn implicit_step(
    robot: &Robot,
    motors: &[M],
    joint_rates: &SparseMap<Rate<(Scalar,)>>,
    state: &State,
    external_forques: &Field<Forque>,
    link_maps: &Field<Inertia>,
    hinge_maps: &Field<Hinge>,
    drives: &Field<Force>,
    dt: f64,
) -> State {
    let State {
        motor,
        rate,
        angles,
        speeds,
    } = state;
    let rest = Field::zeros(speeds.len());
    let (root_bias, joint_bias) = inverse_dynamics(
        robot,
        motors,
        *rate,
        speeds,
        Rate::zero(),
        &rest,
        external_forques,
    );
    let mut blocks = rate_pullback(joint_rates, link_maps);
    blocks.joints = &blocks.joints + &SparseMap::from_diagonal(hinge_maps);
    let (rate_change, speed_changes) =
        coupled_rates(&blocks, -root_bias * dt, &((drives - &joint_bias) * dt));
    let (next_rate, next_speeds) = (*rate + rate_change, speeds + &speed_changes);
    let next_turn = (next_rate * (dt / 2.0)).exp();
    State {
        motor: next_turn * *motor,
        rate: next_rate,
        angles: angles + &(&next_speeds * dt),
        speeds: next_speeds,
    }
}

/// A linearly implicit Euler step in free flight, under gravity and the hinges' springs and
/// dampers (numga's `free_step`).
#[must_use]
#[cfg_attr(not(test), allow(dead_code))] // numga's throughput scene, in the tests
pub fn free_step(robot: &Robot, gravity: Point, hinges: &Hinges, state: &State, dt: f64) -> State {
    let State { angles, speeds, .. } = state;
    let motors = forward_kinematics(robot, state.motor, angles);
    let joint_rates = joint_rates(&robot.tree, &carried_axes(robot, &motors));
    let weights = weights(robot, gravity, &motors);
    let ahead = angles + &(speeds * dt);
    let drives = -(of_each(&hinges.stiffness, &ahead) + of_each(&hinges.damping, speeds));
    let hinge_maps = &(&hinges.damping * dt) + &(&hinges.stiffness * (dt * dt));
    let link_maps = world_inertias(robot, &motors);
    implicit_step(
        robot,
        &motors,
        &joint_rates,
        state,
        &weights,
        &link_maps,
        &hinge_maps,
        &drives,
        dt,
    )
}

/// A linearly implicit Euler step under gravity, the hinges' springs and dampers, their
/// one-sided stops, and the ground's contact (numga's `drop_step`).
#[must_use]
pub fn drop_step(
    robot: &Robot,
    gravity: Point,
    hinges: &Hinges,
    ground: &Ground,
    state: &State,
    dt: f64,
) -> State {
    let State { angles, speeds, .. } = state;
    let motors = forward_kinematics(robot, state.motor, angles);
    let joint_rates = joint_rates(&robot.tree, &carried_axes(robot, &motors));
    let rates = joint_rates.of(speeds).map(|r| r + state.rate);
    let contact = ground_contact(&robot.tree.balls, ground, &motors, &rates);
    let weights = weights(robot, gravity, &motors);
    // Shift ground spring forces to end-of-step positions predicted from current link rates.
    let external_forques = Field::from_fn(motors.len(), |v| {
        weights.site(v) + contact.pushes.site(v)
            - contact.stiffness_maps.site(v).of(rates.site(v)) * dt
    });
    let overruns = overruns(hinges, angles);
    let active_stops = active_stops(hinges, &overruns);
    let angle_steps = speeds * dt;
    let drives = -(of_each(&hinges.stiffness, &(angles + &angle_steps))
        + of_each(&active_stops, &(&overruns + &angle_steps))
        + of_each(&hinges.damping, speeds));
    let inertias = world_inertias(robot, &motors);
    let link_maps = Field::from_fn(motors.len(), |v| {
        inertias.site(v)
            + contact.damping_maps.site(v) * dt
            + contact.stiffness_maps.site(v) * (dt * dt)
    });
    let hinge_maps = &(&hinges.damping * dt) + &(&(&hinges.stiffness + &active_stops) * (dt * dt));
    implicit_step(
        robot,
        &motors,
        &joint_rates,
        state,
        &external_forques,
        &link_maps,
        &hinge_maps,
        &drives,
        dt,
    )
}

/// The state `n_steps` steps of `dt` later (numga's `advance`).
#[must_use]
pub fn advance(
    step: impl Fn(&State, f64) -> State,
    state: State,
    dt: f64,
    n_steps: usize,
) -> State {
    (0..n_steps).fold(state, |state, _| step(&state, dt))
}

/// `n_frames` states, `n_steps` steps of `dt` apart, from `state` (numga's `trajectory`).
pub fn trajectory<'a>(
    step: impl Fn(&State, f64) -> State + 'a,
    state: State,
    dt: f64,
    n_steps: usize,
    n_frames: usize,
) -> impl Iterator<Item = State> + 'a {
    let next = move |state: &State| Some(advance(&step, state.clone(), dt, n_steps));
    core::iter::successors(Some(state), next).take(n_frames)
}

/// The kinetic energy, from the mass matrix's blocks.
#[must_use]
pub fn kinetic_energy(robot: &Robot, state: &State) -> Scalar {
    let State {
        motor,
        rate,
        angles,
        speeds,
    } = state;
    let motors = forward_kinematics(robot, *motor, angles);
    let Blocks {
        root,
        coupling,
        joints,
    } = mass_matrix(robot, &motors);
    let through_root = (*rate & root.of(*rate)) * 0.5;
    let coupled = speeds.zip_with(&coupling, |speed, cell| speed & cell.of(*rate));
    let own = speeds.zip_with(&joints.of(speeds), |speed, force| speed & force);
    through_root + coupled.sum() + own.sum() * 0.5
}

/// The energy of the weights and of the hinges' springs and stops at a placement: a function
/// of the root's motor and the joint angles alone, over any coefficients, so that the tape
/// gives its gradient in all of them at once.
#[must_use]
pub fn potential_energy<T: Real>(
    robot: &Robot,
    gravity: Point,
    hinges: &Hinges,
    motor: M<T>,
    angles: &Field<Scalar<(), T>>,
) -> T {
    let c = T::from_f64;
    let motors = forward_kinematics(robot, motor, angles);
    // Dualizing downward gravity gives the upward level plane scaled by the field's strength.
    let level = gravity.dual().map_coefs(c);
    let placed = motors.iter().zip(robot.mass_points.iter());
    let gravitational = placed.fold(T::zero(), |sum, (motor, mass_point)| {
        sum + (level & (*motor >> mass_point.map_coefs(c))).s()
    });
    let overruns = overruns(hinges, angles);
    let half = |map: Hinge, value: Scalar<(), T>| (value & map.map_coefs(c).of(value)).s() * c(0.5);
    (0..angles.len()).fold(gravitational, |sum, e| {
        sum + half(hinges.stiffness.site(e), angles.site(e))
            + half(hinges.stop_stiffness.site(e), overruns.site(e))
    })
}

/// The total mechanical energy (numga's `mechanical_energy`): kinetic, from the mass matrix,
/// with the energy of the weights, the hinges' springs and stops, and the ground's springs.
#[must_use]
pub fn mechanical_energy(
    robot: &Robot,
    gravity: Point,
    hinges: &Hinges,
    ground: &Ground,
    state: &State,
) -> Scalar {
    let motors = forward_kinematics(robot, state.motor, &state.angles);
    let bottoms = bottoms(&robot.tree.balls, ground, &motors);
    let ground_springs = bottoms
        .iter()
        .zip(ground.stiffness.iter())
        .map(|(&bottom, stiffness)| {
            let below = -(ground.plane & bottom);
            let depth = if below.s() > 0.0 {
                below
            } else {
                Scalar::zero()
            };
            stiffness * depth * depth * 0.5
        });
    let potential = potential_energy(robot, gravity, hinges, state.motor, &state.angles);
    kinetic_energy(robot, state) + Scalar::new(potential) + ground_springs.sum::<Scalar>()
}
