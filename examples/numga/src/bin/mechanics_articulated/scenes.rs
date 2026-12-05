//! The scenario (numga's `scenarios.py`): Brax's humanoid of seventeen hinges, its bodies,
//! hinges, capsules and spheres as tabulated there, dropped onto level ground or flying free.
//! No drawing.

use gax::IdealNorm;
use gax::field::Field;
use gax::pga3d::{self, Plane, Point, Scalar};
use gax_numga_examples::rng::{self, Draw};
use gax_numga_examples::shared::mechanics_contact::{Quadric, moved};

use crate::robot::{
    Ground, Hinge, Hinges, Inertia, M, Rate, Robot, State, drop_step, free_step, kinematic_tree,
    mechanical_energy,
};

/// Parent body index and home-pose offset in metres for the torso, waist, pelvis, legs, and
/// arms (the torso has no parent).
const BODY_PARENTS: [usize; 13] = [0, 0, 1, 2, 3, 4, 2, 6, 7, 0, 9, 0, 11];
const BODY_OFFSETS: [[f64; 3]; 13] = [
    [0.0, 0.0, 0.0],
    [-0.01, 0.0, -0.26],
    [0.0, 0.0, -0.165],
    [0.0, -0.1, -0.04],
    [0.0, 0.01, -0.403],
    [0.0, 0.0, -0.45],
    [0.0, 0.1, -0.04],
    [0.0, -0.01, -0.403],
    [0.0, 0.0, -0.45],
    [0.0, -0.17, 0.06],
    [0.18, -0.18, -0.18],
    [0.0, 0.17, 0.06],
    [0.18, 0.18, -0.18],
];
/// Hinge carrier body, pivot offset, axis direction, passive stiffness and damping, and stop
/// bounds in degrees.
const JOINT_BODIES: [usize; 17] = [1, 1, 2, 3, 3, 3, 4, 6, 6, 6, 7, 9, 9, 10, 11, 11, 12];
const JOINT_PIVOTS: [[f64; 3]; 17] = [
    [0.0, 0.0, 0.065],
    [0.0, 0.0, 0.065],
    [0.0, 0.0, 0.1],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.02],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.02],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
];
const JOINT_DIRECTIONS: [[f64; 3]; 17] = [
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [2.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, -1.0, 1.0],
    [2.0, -1.0, 1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, -1.0],
];
const JOINT_STIFFNESS: [f64; 17] = [
    20.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 10.0, 10.0, 20.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0,
];
const JOINT_DAMPING: [f64; 17] = [
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 1.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];
const JOINT_RANGES: [[f64; 2]; 17] = [
    [-45.0, 45.0],
    [-75.0, 30.0],
    [-35.0, 35.0],
    [-25.0, 5.0],
    [-60.0, 35.0],
    [-110.0, 20.0],
    [-160.0, -2.0],
    [-25.0, 5.0],
    [-60.0, 35.0],
    [-110.0, 20.0],
    [-160.0, -2.0],
    [-85.0, 60.0],
    [-85.0, 60.0],
    [-90.0, 50.0],
    [-60.0, 85.0],
    [-60.0, 85.0],
    [-90.0, 50.0],
];
/// Solid capsules and spheres at MuJoCo's default water density (1000 kg / m^3).
pub const CAPSULE_BODIES: [usize; 12] = [0, 0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 12];
const CAPSULE_STARTS: [[f64; 3]; 12] = [
    [0.0, -0.07, 0.0],
    [-0.01, -0.06, -0.12],
    [0.0, -0.06, 0.0],
    [-0.02, -0.07, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.01, 0.01, 0.01],
    [0.0, 0.0, 0.0],
    [0.01, -0.01, 0.01],
];
const CAPSULE_ENDS: [[f64; 3]; 12] = [
    [0.0, 0.07, 0.0],
    [-0.01, 0.06, -0.12],
    [0.0, 0.06, 0.0],
    [-0.02, 0.07, 0.0],
    [0.0, 0.01, -0.34],
    [0.0, 0.0, -0.3],
    [0.0, -0.01, -0.34],
    [0.0, 0.0, -0.3],
    [0.16, -0.16, -0.16],
    [0.17, 0.17, 0.17],
    [0.16, 0.16, -0.16],
    [0.17, -0.17, 0.17],
];
const CAPSULE_RADII: [f64; 12] = [
    0.07, 0.06, 0.06, 0.09, 0.06, 0.049, 0.06, 0.049, 0.04, 0.031, 0.04, 0.031,
];
const SPHERE_BODIES: [usize; 5] = [0, 5, 8, 10, 12];
const SPHERE_CENTRES: [[f64; 3]; 5] = [
    [0.0, 0.0, 0.19],
    [0.0, 0.0, 0.1],
    [0.0, 0.0, 0.1],
    [0.18, 0.18, 0.18],
    [0.18, -0.18, 0.18],
];
const SPHERE_RADII: [f64; 5] = [0.09, 0.075, 0.075, 0.04, 0.04];
const DENSITY: f64 = 1000.0;
const LIMIT_STIFFNESS: f64 = 2500.0;
const GRAVITY_STRENGTH: f64 = 9.81;
const CONTACT_STIFFNESS: f64 = 3e4;
const CONTACT_DAMPING: f64 = 3.0;
const FRICTION: f64 = 30.0;
/// The drop: its height, the roll and the spin about the vertical; the time step, the steps a
/// frame and the frames.
const DROP_HEIGHT: f64 = 1.45;
const DROP_TILT: f64 = 0.15;
const DROP_SPIN: f64 = 1.0;
pub const DT: f64 = 0.01;
pub const N_STEPS: usize = 4;
pub const N_FRAMES: usize = 60;
/// Free flight (numga's throughput scene; the tests fly it): the height, the bound of the
/// joints' speeds, and the seed that draws them.
#[cfg_attr(not(test), allow(dead_code))]
const FLIGHT_HEIGHT: f64 = 1.4;
#[cfg_attr(not(test), allow(dead_code))]
const FLIGHT_SPEED: f64 = 0.5;
#[cfg_attr(not(test), allow(dead_code))]
const FLIGHT_SEED: u64 = 7;

/// The planes `x`, `y`, `z` through the origin, and the plane at infinity `w`.
pub fn x() -> Plane {
    Plane::new(1.0, 0.0, 0.0, 0.0)
}

pub fn y() -> Plane {
    Plane::new(0.0, 1.0, 0.0, 0.0)
}

pub fn z() -> Plane {
    Plane::new(0.0, 0.0, 1.0, 0.0)
}

pub fn w() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 1.0)
}

/// The origin (numga's `mv.w.dual()`).
pub fn origin() -> Point {
    w().dual()
}

/// A table's row as an offset.
fn offset([x, y, z]: [f64; 3]) -> Point {
    Point::direction(x, y, z)
}

/// The motor that shifts the origin to a point: `exp((w ^ (point − origin).dual()) / 2)`.
fn shift(to: Point) -> M {
    ((w() ^ (to - origin()).dual()) * 0.5).exp()
}

/// The square root of a number: of a part's second moments over its mass, in the formulas of
/// the solids' mass properties, not geometry.
#[allow(clippy::disallowed_methods)]
fn root(x: f64) -> f64 {
    x.sqrt()
}

/// The humanoid's links (numga's `humanoid`): a body with several hinges gets a link for
/// each, the last of them carrying the body. The directed joints `[tail, head]`, the link
/// that carries each body, the bodies' origins in the home pose, and the tree's depth.
#[must_use]
pub fn humanoid() -> (Vec<[usize; 2]>, [usize; 13], [Point; 13], usize) {
    let mut origins = [Point::origin(); 13];
    let mut carriers = [0; 13];
    let mut depths = vec![0];
    let mut joints = Vec::new();
    for body in 1..BODY_PARENTS.len() {
        let parent = BODY_PARENTS[body];
        origins[body] = origins[parent] + offset(BODY_OFFSETS[body]);
        let mut link = carriers[parent];
        for _ in JOINT_BODIES.iter().filter(|&&carrier| carrier == body) {
            joints.push([link, depths.len()]);
            depths.push(depths[link] + 1);
            link = depths.len() - 1;
        }
        carriers[body] = link;
    }
    let n_generations = depths.iter().copied().max().expect("a link");
    (joints, carriers, origins, n_generations)
}

/// The standing humanoid (numga's `home_pose`).
pub struct HomePose {
    /// The hinges' axes, lines of turn through their pivots.
    pub axes: Field<Rate>,
    /// Six points for each part (capsules, then spheres), with the part's mass and principal
    /// second moments between them, and the mass of each.
    pub samples: Vec<[Point; 6]>,
    pub sample_masses: Vec<f64>,
    /// The contact balls: the capsules' starts, their ends, then the spheres.
    pub centres: Vec<Point>,
    pub radii: Vec<f64>,
}

/// The parts' bodies, capsules then spheres.
pub fn part_bodies() -> impl Iterator<Item = usize> {
    CAPSULE_BODIES.into_iter().chain(SPHERE_BODIES)
}

#[must_use]
pub fn home_pose() -> HomePose {
    let (_, _, origins, _) = humanoid();
    // Intrinsic unit scalar reorienting an intrinsic point join into the extrinsic line
    // through those points.
    let flip = pga3d::intrinsic::Scalar::new(1.0);
    let axes = (0..JOINT_BODIES.len())
        .map(|joint| {
            let pivot = origins[JOINT_BODIES[joint]] + offset(JOINT_PIVOTS[joint]);
            let direction = offset(JOINT_DIRECTIONS[joint]).with_ideal_norm(1.0);
            (direction & pivot) * flip
        })
        .collect();
    let part_starts = CAPSULE_STARTS.into_iter().chain(SPHERE_CENTRES);
    let part_ends = CAPSULE_ENDS.into_iter().chain(SPHERE_CENTRES);
    let starts: Vec<Point> = part_bodies()
        .zip(part_starts)
        .map(|(body, start)| origins[body] + offset(start))
        .collect();
    let ends: Vec<Point> = part_bodies()
        .zip(part_ends)
        .map(|(body, end)| origins[body] + offset(end))
        .collect();
    let radii: Vec<f64> = CAPSULE_RADII.into_iter().chain(SPHERE_RADII).collect();
    let (mut samples, mut sample_masses) = (Vec::new(), Vec::new());
    for ((&start, &end), &radius) in starts.iter().zip(&ends).zip(&radii) {
        let axis = end - start;
        let length = axis.ideal_norm();
        // A cylinder between the ends and a ball's two halves on them.
        let pi = core::f64::consts::PI;
        let cylinder_mass = DENSITY * pi * radius * radius * length;
        let ball_mass = DENSITY * 4.0 / 3.0 * pi * radius * radius * radius;
        let mass = cylinder_mass + ball_mass;
        let axial_moment =
            cylinder_mass * radius * radius / 2.0 + ball_mass * 2.0 * radius * radius / 5.0;
        let transverse_moment = cylinder_mass * (radius * radius / 4.0 + length * length / 12.0)
            + ball_mass
                * (2.0 * radius * radius / 5.0
                    + length * length / 4.0
                    + 3.0 * length * radius / 8.0);
        let reaches = [
            axial_moment / 2.0,
            axial_moment / 2.0,
            transverse_moment - axial_moment / 2.0,
        ]
        .map(|moment| root(3.0 * moment / mass));
        // The part's frame: `z` turned onto its axis, taken upward, at its middle.
        let upward_axis = if (z() & axis).s() < 0.0 { -axis } else { axis };
        let normal = if length > 0.0 {
            upward_axis
        } else {
            z().dual()
        };
        let facing_plane = [x(), y(), z()]
            .map(|plane| plane * (plane & normal))
            .into_iter()
            .sum::<Plane>()
            .normalized();
        let part_turn: M = (facing_plane * z()).sqrt();
        let part_motor = shift(start.lerp(end, 0.5)) * part_turn;
        let along = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let offsets: [Point; 3] = core::array::from_fn(|k| offset(along[k]) * reaches[k]);
        samples.push(core::array::from_fn(|k| {
            let sample = if k < 3 { offsets[k] } else { -offsets[k - 3] };
            part_motor >> (Point::origin() + sample)
        }));
        sample_masses.push(mass / 6.0);
    }
    let n_capsules = CAPSULE_BODIES.len();
    let centres = starts[..n_capsules]
        .iter()
        .chain(&ends[..n_capsules])
        .chain(&starts[n_capsules..]);
    HomePose {
        axes,
        samples,
        sample_masses,
        centres: centres.copied().collect(),
        radii: CAPSULE_RADII.into_iter().chain(radii).collect(),
    }
}

/// The standing humanoid's tree, home axes, link inertias and weighted link centres of mass
/// (numga's `humanoid_tree` and `humanoid_model`): each part's six samples are point masses,
/// whose inertias (`m p & (p × Rate)`) and weighted points are summed onto the part's link.
#[must_use]
pub fn humanoid_model() -> Robot {
    let (joints, carriers, _, n_generations) = humanoid();
    let n_links = joints.len() + 1;
    let ball_bodies = CAPSULE_BODIES
        .into_iter()
        .chain(CAPSULE_BODIES)
        .chain(SPHERE_BODIES);
    let ball_carriers: Vec<usize> = ball_bodies.map(|body| carriers[body]).collect();
    let tree = kinematic_tree(n_links, &joints, &ball_carriers, n_generations);
    let pose = home_pose();
    let mut inertias: Field<Inertia> = Field::zeros(n_links);
    let mut mass_points: Field<Point> = Field::zeros(n_links);
    let parts = part_bodies().zip(pose.samples.iter().zip(&pose.sample_masses));
    for (body, (samples, &mass)) in parts {
        let link = carriers[body];
        for &sample in samples {
            let weighted = sample * mass;
            inertias.sites_mut()[link] += weighted & sample.commutator(Rate::slot());
            mass_points.sites_mut()[link] += weighted;
        }
    }
    Robot {
        tree,
        home_axes: pose.axes,
        inertias,
        mass_points,
    }
}

/// Gravity: the downward direction, of the field's strength.
#[must_use]
pub fn gravity() -> Point {
    -z().dual() * GRAVITY_STRENGTH
}

/// A number per joint as a hinge map: the number times the dual of the joint's scalar.
fn hinge_maps(numbers: impl IntoIterator<Item = f64>) -> Field<Hinge> {
    numbers
        .into_iter()
        .map(|n| Scalar::slot().dual() * n)
        .collect()
}

/// The hinges' passive stiffness and damping, which pull the joints toward the home pose, and
/// their stops in radians with the stops' one-sided stiffness (numga's `hinge_parameters` and
/// `stop_parameters`).
#[must_use]
pub fn hinges() -> Hinges {
    let stop = |side: usize| -> Field<Scalar> {
        let bounds = JOINT_RANGES.iter().map(|range| range[side].to_radians());
        bounds.map(Scalar::new).collect()
    };
    Hinges {
        stiffness: hinge_maps(JOINT_STIFFNESS),
        damping: hinge_maps(JOINT_DAMPING),
        low_stops: stop(0),
        high_stops: stop(1),
        stop_stiffness: hinge_maps([LIMIT_STIFFNESS; 17]),
    }
}

/// The level ground under the contact balls, each a unit ball's quadric scaled to its radius
/// and shifted to its centre in the home pose (numga's `ground_parameters`).
#[must_use]
pub fn ground() -> Ground {
    let pose = home_pose();
    let slot = Point::slot();
    let surfaces = pose
        .centres
        .iter()
        .zip(&pose.radii)
        .map(|(&centre, &radius)| {
            let round: Quadric = [x(), y(), z()]
                .map(|plane| plane * (plane & slot))
                .into_iter()
                .sum();
            let unit_ball = round / (radius * radius) - w() * (w() & slot);
            moved(shift(centre), unit_ball)
        });
    Ground {
        plane: z(),
        surfaces: surfaces.collect(),
        stiffness: pose
            .radii
            .iter()
            .map(|_| Scalar::new(CONTACT_STIFFNESS))
            .collect(),
        damping: CONTACT_DAMPING,
        friction: FRICTION,
    }
}

/// A humanoid at a height above the ground, rolled by `tilt`, spinning about the vertical
/// (numga's `drop_state`).
#[must_use]
pub fn drop_state(height: f64, tilt: f64, spin: f64) -> State {
    let lift = ((z() ^ w()) * (height / 2.0)).exp();
    let tilt = ((y() ^ z()) * (tilt / 2.0)).exp();
    let angles = Field::zeros(JOINT_BODIES.len());
    State {
        motor: lift * tilt,
        rate: (x() ^ y()) * spin,
        speeds: angles.clone(),
        angles,
    }
}

/// numga's drop: raised, tilted and spinning above the ground.
#[must_use]
pub fn initial_drop_state() -> State {
    drop_state(DROP_HEIGHT, DROP_TILT, DROP_SPIN)
}

/// Joint speeds for the free flight, drawn evenly within the bound (numga's `flight_speeds`;
/// numpy's draws are not the crate's, and nothing depends on them).
#[must_use]
#[cfg_attr(not(test), allow(dead_code))]
pub fn flight_speeds() -> Field<Scalar> {
    let mut rng = rng::rng(FLIGHT_SEED);
    (0..JOINT_BODIES.len())
        .map(|_| Scalar::new(rng.range(-FLIGHT_SPEED, FLIGHT_SPEED)))
        .collect()
}

/// A humanoid at the flight height, at rest but for its joints' speeds (numga's
/// `flight_state`).
#[must_use]
#[cfg_attr(not(test), allow(dead_code))]
pub fn flight_state(speeds: Field<Scalar>) -> State {
    State {
        motor: ((z() ^ w()) * (FLIGHT_HEIGHT / 2.0)).exp(),
        rate: Rate::zero(),
        angles: Field::zeros(speeds.len()),
        speeds,
    }
}

/// The dropped humanoid: the model, its hinges and the ground (what numga's `main()` and its
/// test build before the steps).
pub struct Scene {
    pub robot: Robot,
    pub gravity: Point,
    pub hinges: Hinges,
    pub ground: Ground,
}

impl Scene {
    #[must_use]
    pub fn new() -> Scene {
        Scene {
            robot: humanoid_model(),
            gravity: gravity(),
            hinges: hinges(),
            ground: ground(),
        }
    }

    /// numga's `step_fn` of the drop.
    #[must_use]
    pub fn drop_step(&self, state: &State, dt: f64) -> State {
        drop_step(
            &self.robot,
            self.gravity,
            &self.hinges,
            &self.ground,
            state,
            dt,
        )
    }

    /// numga's `step_fn` of the free flight.
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn free_step(&self, state: &State, dt: f64) -> State {
        free_step(&self.robot, self.gravity, &self.hinges, state, dt)
    }

    /// The mechanical energy of a state.
    #[must_use]
    pub fn energy(&self, state: &State) -> Scalar {
        mechanical_energy(&self.robot, self.gravity, &self.hinges, &self.ground, state)
    }
}
