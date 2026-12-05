//! numga's `mechanics/robot_arm`: a three-joint arm in PGA3D, where joints, rates and the
//! Jacobian are all lines. A joint's configuration is its axis line scaled by the angle, a
//! bivector, and so is its rate. Forward kinematics exponentiates those bivectors in order; the
//! frame in which each joint acts is the product of the joints before it. Carrying the axis lines
//! into those frames gives the Jacobian, so it is never derived: the tip velocity of a twist is
//! its commutator with the tip, and the generalized force a forque exerts on a joint is the
//! pairing of the carried axis with that forque. The animation shows the arm following a tilted
//! loop by least-squares steps, two per target, with the joint angles plotted alongside.

use gax::Unit;
use gax::motions::{Motions, Pga3d};
use gax::pga3d::{Forque, Line, Motor, Plane, Point};

use gax_numga_examples::{
    Align, Anim, Axes, Camera, Canvas, Lens, Light, Marker, Point2, Rect, Scene3, backdrop,
    caption, palette, run_with, signal,
};

mod arm {
    use super::*;

    pub type M = Unit<Motor>;

    /// The number of targets along the loop, one per frame of numga's animation.
    pub const TARGETS: usize = 90;
    /// The rate of each joint in the statics, about its axis.
    pub const JOINT_RATES: [f64; 3] = [0.5, -1.0, 0.25];

    /// The load of the statics: a point of the tip link, and the force on it.
    pub fn load() -> (Point, Point) {
        (Point::xyz(1.0, 0.0, 3.0), Point::direction(0.0, 2.0, -1.0))
    }

    /// The tip pose and the frame before each joint's rotation: the product of the joints
    /// before it.
    pub fn forward_kinematics(joints: &[Line; 3]) -> (M, [M; 3]) {
        let mut pose = Pga3d::identity();
        let mut frames = [pose; 3];
        for (frame, joint) in frames.iter_mut().zip(joints) {
            *frame = pose;
            // numga writes `exp(joint / 2)` about its axes `y ^ x`, ...; gax's motors are
            // `exp(-joint / 2)`, as in `Motor::rotation`, so the same right-handed turn is
            // about the opposite axes, `x ^ y`, ... (see `arm`).
            pose = pose * joint.gp(-0.5).exp();
        }
        (pose, frames)
    }

    /// The tip velocity under joint rates, and the work per unit rate a forque does on each
    /// joint (the joint torques).
    pub fn mechanics(
        joints: &[Line; 3],
        axis: &[Line; 3],
        rates: &[Line; 3],
        tip_home: Point,
        forque: Forque,
    ) -> (Point, [f64; 3]) {
        let (pose, frames) = forward_kinematics(joints);
        let tip = pose >> tip_home;
        // Each joint's rate carried into its frame, summed: the world twist of the tip link.
        // Its commutator with the tip is the tip's velocity (the tip first: the motor is
        // `exp(-twist / 2)`, so the derivative of its sandwich is `tip × twist`).
        let twist: Line = frames.iter().zip(rates).map(|(f, r)| *f >> *r).sum();
        let velocity = tip.commutator(twist);
        // Each carried axis paired with the forque: the work per unit joint rate.
        let torques = core::array::from_fn(|k| ((frames[k] >> axis[k]) & forque).s());
        (velocity, torques)
    }

    /// Least-squares steps towards `target`: the joints, the frame after each joint (the link
    /// motors) and the tip.
    pub fn inverse_kinematics(
        mut joints: [Line; 3],
        axis: &[Line; 3],
        tip_home: Point,
        target: Point,
        iterations: usize,
    ) -> ([Line; 3], [M; 3], Point) {
        for _ in 0..iterations {
            let (pose, frames) = forward_kinematics(&joints);
            let tip = pose >> tip_home;
            // The tip velocity per unit rate of each joint: the Jacobian's columns, as points
            // at infinity. The three joint rates are the components of a `vga3d::Vector`, so
            // the Jacobian is the map from it whose images of the basis are the columns.
            let columns: [Point; 3] =
                core::array::from_fn(|k| tip.commutator(frames[k] >> axis[k]));
            let jacobian = Point::<(gax::vga3d::Vector,)>::from_images(columns);
            // The joint increments whose tip velocities best sum to the remaining error, applied
            // along the home-pose axes.
            let w = jacobian.lstsq(target - tip);
            for ((j, a), rate) in joints.iter_mut().zip(axis).zip(w.c) {
                *j += a.gp(rate);
            }
        }
        let (pose, frames) = forward_kinematics(&joints);
        (joints, [frames[1], frames[2], pose], pose >> tip_home)
    }

    /// The joint axes in the home pose (a yaw about `z` at the base, then two pitch joints about
    /// `y`), the tip in the home pose, and a rest configuration (axes times angles).
    pub fn arm() -> ([Line; 3], Point, [Line; 3]) {
        // Each axis is a line to turn about: the meet of two planes, ordered for a right-handed
        // turn under `exp(-joint / 2)` (numga's `y ^ x` and `x ^ (z - w)` under `exp(joint / 2)`).
        // The pitch axes meet the planes `z = 1` and `z = 2`, through the elbow and the wrist.
        let [x, y] = [
            Plane::new(1.0, 0.0, 0.0, 0.0),
            Plane::new(0.0, 1.0, 0.0, 0.0),
        ];
        let height = |h: f64| Plane::new(0.0, 0.0, 1.0, -h);
        let axis = [x ^ y, height(1.0) ^ x, height(2.0) ^ x];
        let tip_home = Point::xyz(0.0, 0.0, 3.0);
        let rest = [axis[0].gp(0.3), axis[1].gp(0.5), axis[2].gp(0.8)];
        (axis, tip_home, rest)
    }

    /// Target `k` along a loop in front of the arm: a circle of radius 0.5 about the vertical
    /// through `(1, 1)`, traced clockwise from above by turns about that axis, lifted onto the
    /// saddle `z = 1.2 + 2.4 (x - 1) (y - 1)` (so its height swings twice per loop, by 0.3).
    pub fn loop_target(k: usize) -> Point {
        let centre = Point::xyz(1.0, 1.0, 0.0);
        let turn = Motor::rotation(
            centre & Point::direction(0.0, 0.0, 1.0),
            -core::f64::consts::TAU * k as f64 / TARGETS as f64,
        );
        let below = turn >> Point::xyz(1.0, 1.5, 0.0);
        // `(x - 1) (y - 1)`: its signed distances from the planes x = 1 and y = 1, its joins.
        let across = Plane::with_normal(Point::direction(1.0, 0.0, 0.0), 1.0) & below;
        let along = Plane::with_normal(Point::direction(0.0, 1.0, 0.0), 1.0) & below;
        let height = 1.2 + 2.4 * across.s() * along.s();
        below + Point::direction(0.0, 0.0, height)
    }

    /// The corners of slender boxes along `z`, one per unit link, in the home pose; corner
    /// `4 i + 2 j + k` is at `(±width, ±depth, k)` (minus first).
    pub fn link_boxes(width: f64, depth: f64) -> [[Point; 8]; 3] {
        core::array::from_fn(|link| {
            core::array::from_fn(|c| {
                let x = if c & 4 == 0 { -width } else { width };
                let y = if c & 2 == 0 { -depth } else { depth };
                let z = (c & 1) as f64 + link as f64;
                Point::xyz(x, y, z)
            })
        })
    }

    /// The tip velocity and the joint torques at rest, the velocity checked against a finite
    /// difference of forward kinematics.
    pub fn statics() -> (Point, [f64; 3]) {
        let (axis, tip_home, rest) = arm();
        let rates = core::array::from_fn(|k| axis[k].gp(JOINT_RATES[k]));
        // A force at a point is a forque: the join of the point with the weighted direction.
        let (at, force) = load();
        let forque = at & force;
        let (velocity, torques) = mechanics(&rest, &axis, &rates, tip_home, forque);

        // The tip velocity is the derivative of forward kinematics along the joint rates.
        let step = 1e-6;
        let ahead: [Line; 3] = core::array::from_fn(|k| rest[k] + rates[k].gp(step));
        let ahead = forward_kinematics(&ahead).0 >> tip_home;
        let here = forward_kinematics(&rest).0 >> tip_home;
        let predicted = here + velocity.gp(step);
        assert!((ahead & predicted).norm() < 1e-9);
        (velocity, torques)
    }

    /// The angle of each joint: the joint projected on its axis, `(joint | axis) / (axis | axis)`.
    /// A Euclidean line squares to minus its squared norm, `axis | axis == -axis ~axis`.
    pub fn angles(joints: &[Line; 3], axis: &[Line; 3]) -> [f64; 3] {
        core::array::from_fn(|k| -(joints[k] | axis[k]).s() / axis[k].norm_squared())
    }

    /// From rest onto the start of the loop: the remaining tip error and the joint angles.
    pub fn homing() -> (f64, [f64; 3]) {
        let (axis, tip_home, rest) = arm();
        let target = loop_target(0);
        let (joints, _, tip) = inverse_kinematics(rest, &axis, tip_home, target, 8);
        let error = target.distance(tip);
        assert!(error < 1e-8);
        (error, angles(&joints, &axis))
    }

    /// One tracked state: the joints, the link motors, the target and the tip.
    #[derive(Clone, Copy, Debug)]
    pub struct State {
        pub joints: [Line; 3],
        pub links: [M; 3],
        pub target: Point,
        pub tip: Point,
    }

    /// Home onto the loop, then follow it with two steps per target.
    pub fn tracking() -> Vec<State> {
        let (axis, tip_home, rest) = arm();
        let (mut joints, _, _) = inverse_kinematics(rest, &axis, tip_home, loop_target(0), 8);
        (0..TARGETS)
            .map(|k| {
                let target = loop_target(k);
                let (j, links, tip) = inverse_kinematics(joints, &axis, tip_home, target, 2);
                joints = j;
                State {
                    joints,
                    links,
                    target,
                    tip,
                }
            })
            .collect()
    }
}

use arm::*;

/// The loop's length in seconds: a tenth of a second per target.
const SECONDS: f32 = 9.0;

/// The box faces by corner index (`4 i + 2 j + k`).
const FACES: [[usize; 4]; 6] = [
    [0, 1, 3, 2],
    [4, 6, 7, 5],
    [0, 4, 5, 1],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 5, 7, 3],
];

/// The links' colours, from the base out.
const LINK_COLOURS: [Light; 3] = [palette::SKY, palette::BLUE, palette::PURPLE];

/// The arm in 3D at state `i` and `frac` of the way to the next, the camera swinging gently
/// (its azimuth swings with a wave, once per loop): the floor, the loop of targets, the tip's
/// trail, the links as lit boxes, the joints, the tip and its target.
fn draw_arm(c: &mut Canvas, rect: Rect, states: &[State], i: usize, frac: f64, t: f32) {
    let n = states.len();
    let (a, b) = (states[i], states[(i + 1) % n]);
    // Between solves, each link moves along the screw between its two solved poses.
    let links: [M; 3] = core::array::from_fn(|k| Motor::interpolate(a.links[k], b.links[k], frac));
    let target = a.target + (b.target - a.target).gp(frac);
    let (_, tip_home, _) = arm();
    let phase = core::f32::consts::TAU * t / SECONDS;
    let cam = Camera::orbit(
        rect,
        Point::xyz(0.6, 0.2, 1.2),
        6.2,
        -0.87 + 0.35 * signal::wave(phase),
        0.38,
        Lens::Perspective(0.62),
    );
    let mut sc = Scene3::new(cam);
    // The floor: a grid on z = 0.
    let floor = |x: f64, y: f64| Point::xyz(x, y, 0.0);
    for k in 0..=8 {
        let v = f64::from(k) * 0.375;
        let (x, y) = (v - 1.0, v - 1.5);
        let line = palette::GRID.faded(0.6);
        sc.seg(floor(x, -1.5), floor(x, 1.5), 1.0, line);
        sc.seg(floor(-1.0, y), floor(2.0, y), 1.0, line);
    }
    // The loop of targets, faint.
    let lp: Vec<Point> = (0..=n).map(|k| loop_target(k % n)).collect();
    sc.polyline(&lp, 1.0, palette::RED.faded(0.35));
    // The tip's trail over the last half loop, fading.
    let trail = n / 2;
    for back in 0..trail {
        let k1 = (i + n - back) % n;
        let k0 = (k1 + n - 1) % n;
        let strength = 0.9 * (1.0 - back as f32 / trail as f32);
        let tone = palette::YELLOW.faded(strength);
        sc.seg(states[k0].tip, states[k1].tip, 2.0, tone);
    }
    // The links, as lit translucent boxes with their edges.
    let boxes = link_boxes(0.15, 0.06);
    for ((corners, m), colour) in boxes.iter().zip(links).zip(LINK_COLOURS) {
        let p: Vec<Point> = corners.iter().map(|q| m >> *q).collect();
        for f in FACES {
            // The faces cover what is behind them: a dimmer light than the glowing strokes.
            let col = sc.lit(p[f[0]], p[f[1]], p[f[2]], colour.faded(0.5));
            sc.quad(p[f[0]], p[f[1]], p[f[2]], p[f[3]], col, 0.8);
            for e in 0..4 {
                sc.seg(p[f[e]], p[f[(e + 1) % 4]], 1.0, palette::INK.faded(0.35));
            }
        }
    }
    // The joints: the home joint positions carried by the frame of the link they start.
    for (k, m) in [Pga3d::identity(), links[0], links[1]].iter().enumerate() {
        let joint = *m >> Point::xyz(0.0, 0.0, k as f64);
        sc.dot(joint, Marker::Dot, 8.0, palette::INK);
    }
    sc.dot(links[2] >> tip_home, Marker::Dot, 7.0, palette::YELLOW);
    sc.dot(target, Marker::Star, 14.0, palette::RED);
    sc.draw(c);
}

/// The joint angles over the loop, with the current ones marked at `s` states into it, `frac`
/// of the way from state `i` to the next.
fn draw_angles(c: &mut Canvas, rect: Rect, states: &[State], i: usize, s: f32, frac: f64) {
    let n = states.len();
    let (axis, _, _) = arm();
    let all: Vec<[f64; 3]> = states.iter().map(|st| angles(&st.joints, &axis)).collect();
    let (lo, hi) = all
        .iter()
        .flatten()
        .fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let ax = Axes::new(rect, [0.0, 1.0], [(lo - 0.2) as f32, (hi + 0.2) as f32]);
    ax.frame(c, "JOINT ANGLES (RAD)", "FRACTION OF THE LOOP", "");
    let names = ["YAW", "PITCH 1", "PITCH 2"];
    for (k, colour) in LINK_COLOURS.iter().enumerate() {
        let pts: Vec<Point2> = all
            .iter()
            .enumerate()
            .map(|(j, a)| Point2::xy(j as f32 / n as f32, a[k] as f32))
            .collect();
        ax.polyline(c, &pts, 1.8, (*colour).faded(0.9));
        let now = all[i][k] + (all[(i + 1) % n][k] - all[i][k]) * frac;
        let head = Point2::xy(s / n as f32, now as f32);
        ax.scatter(c, &[head], Marker::Dot, 8.0, *colour);
    }
    let legend: Vec<(&str, Light)> = names.iter().copied().zip(LINK_COLOURS).collect();
    ax.legend(c, &legend);
}

/// The statics at rest in text from `first` down, with the homing error and the tracking error
/// of `state`.
fn draw_statics(c: &mut Canvas, first: Point2, state: State) {
    let (velocity, torques) = statics();
    let (error, _) = homing();
    let down = Point2::direction(0.0, 20.0);
    let lines = [
        "AT REST, FORCE (0,2,-1) AT (1,0,3):".to_string(),
        format!(
            "JOINT TORQUES  {:+.3} {:+.3} {:+.3}",
            torques[0], torques[1], torques[2]
        ),
        format!(
            "TIP VELOCITY   {:+.3} {:+.3} {:+.3}",
            velocity.e032(),
            velocity.e013(),
            velocity.e021()
        ),
        format!("HOMING ERROR   {error:.1E}"),
        format!("TRACKING ERROR {:.1E}", state.target.distance(state.tip)),
    ];
    for (k, l) in lines.iter().enumerate() {
        let tone = if k == 0 { palette::GRID } else { palette::INK };
        c.text(l, first + down.gp(k as f32), 10.0, tone, Align::Left);
    }
}

fn draw(c: &mut Canvas, states: &[State], t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let n = states.len();
    let s = (t / SECONDS).rem_euclid(1.0) * n as f32;
    let i = (s.floor() as usize).min(n - 1);
    let frac = f64::from(s - i as f32);
    // The arm on the left, the joint angles and the statics on the right.
    let scene_w = (w * 0.62).floor();
    draw_arm(c, Rect::new(0.0, 0.0, scene_w, h), states, i, frac, t);
    caption(
        c,
        "ROBOT ARM: THE JACOBIAN IS THE JOINT AXES",
        "THREE JOINTS FOLLOW A LOOP BY LEAST SQUARES (PGA3D)",
    );
    let rect = Rect::new(w * 0.62, 0.0, w, h * 0.62).inset(w * 0.05, h * 0.15, w * 0.02, h * 0.075);
    draw_angles(c, rect, states, i, s, frac);
    draw_statics(c, Point2::xy(w * 0.6, h * 0.7), states[i]);
}

fn main() {
    run_with(
        Anim::new("robot arm", SECONDS).size(960, 540),
        tracking,
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::arm::*;
    use gax::motions::{Motions, Pga3d};
    use gax::pga3d::{Line, Plane};
    use gax_numga_examples::testing::larger;

    /// numga's `test_statics_and_homing`: the tip's velocity is a direction, the torques are
    /// numga's (the force's moment about the base's axis `+z` is `1 * 2 - 0 * 0 = +2`), and
    /// homing reaches the target (numga: 1e-6; the port keeps 35797de's 1e-8, which passes).
    /// `statics` also checks the velocity against a finite difference, the port's own since
    /// the head dropped it.
    #[test]
    fn statics_and_homing() {
        let (velocity, torques) = statics();
        assert!((Plane::infinity() & velocity).s().abs() < 1e-8);
        let expected = [2.0, 2.1374, 1.1393];
        for (a, b) in torques.iter().zip(expected) {
            assert!((a - b).abs() < 0.01, "{torques:?}");
        }
        let (error, _) = homing();
        assert!(error < 1e-8);
    }

    /// numga 6e6dbaa4's scenario checks of the statics (1e-8). The tip is a point of weight
    /// one. The torques' power under the joint rates is the pairing of the tip link's twist
    /// with the forque, which holds for either sign of the forque; and it is the velocity of
    /// the link at the load's point dotted with the force, which fixes the sign: a positive
    /// torque drives its joint's right-handed turn.
    #[test]
    fn the_torques_power_is_the_forces() {
        let (axis, tip_home, rest) = arm();
        let (pose, frames) = forward_kinematics(&rest);
        let weight = (Plane::infinity() & (pose >> tip_home)).s();
        assert!((weight - 1.0).abs() < 1e-8);
        let (_, torques) = statics();
        let power: f64 = torques.iter().zip(JOINT_RATES).map(|(t, r)| t * r).sum();
        let twist: Line = (0..3)
            .map(|k| frames[k] >> axis[k].gp(JOINT_RATES[k]))
            .sum();
        let (at, force) = load();
        let paired = (twist & (at & force)).s();
        assert!((power - paired).abs() < 1e-8, "{power} {paired}");
        let pushed = at.commutator(twist).ideal_dot(force);
        assert!((power - pushed).abs() < 1e-8, "{power} {pushed}");
        // The pose is the product of the joints' motors (numga's first check): here the
        // definition of `forward_kinematics`, restated.
        let product = rest
            .iter()
            .fold(Pga3d::identity(), |m, j| m * j.gp(-0.5).exp());
        let off = gax::ApproxEq::max_abs_diff(&pose.into_inner(), &product.into_inner());
        assert!(off < 1e-10, "{off:e}");
    }

    /// The joint angles read back from the joints: the rest configuration's.
    #[test]
    fn angles_read_back() {
        let (axis, _, rest) = arm();
        let a = angles(&rest, &axis);
        for (x, y) in a.iter().zip([0.3, 0.5, 0.8]) {
            assert!((x - y).abs() < 1e-12, "{a:?}");
        }
    }

    /// The loop is numga's, `(1 + 0.5 sin s, 1 + 0.5 cos s, 1.2 + 0.3 sin 2s)`.
    #[test]
    #[allow(clippy::disallowed_methods)] // numga's formula: the reference it is checked against
    fn the_loop_is_numgas() {
        for k in 0..TARGETS {
            let s = core::f64::consts::TAU * k as f64 / TARGETS as f64;
            let expected = [
                1.0 + 0.5 * s.sin(),
                1.0 + 0.5 * s.cos(),
                1.2 + 0.3 * (2.0 * s).sin(),
            ];
            let p = loop_target(k).to_euclidean();
            assert!(
                p.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-12),
                "{p:?}"
            );
        }
    }

    /// Tracking keeps the tip on the loop: two steps per target suffice (numga 6e6dbaa4's
    /// scenario checks: 90 states, the first within 1e-6 of its target, every one within 1e-4).
    #[test]
    fn tracking_follows_the_loop() {
        let states = tracking();
        assert_eq!(states.len(), 90);
        let off = |s: &State| (s.target & s.tip).norm();
        assert!(off(&states[0]) < 1e-6, "{:e}", off(&states[0]));
        let worst = states.iter().map(off).fold(0.0, larger);
        assert!(worst < 1e-4, "{worst:e}");
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &tracking(), 0.5);
    }
}
