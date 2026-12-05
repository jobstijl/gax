//! numga's `elastica/core.py`: rods as chains of cross-sections, in PGA3D.
//!
//! A cross-section's placement is a motor, and a load is a forque, an intrinsic line: a force
//! along it (a join), or a couple (a line at infinity, the dual of a turn's axis). A motion is
//! an extrinsic line: the motor `exp(l / 2)` turns about the line (a meet of planes) and shifts
//! along it, as numga reads it (gax's twist is that line's half).

use gax::field::{Field, gradient_of_sum};
use gax::motions::{Motions, Pga3d};
use gax::pga3d::{Forque, Line, Motor, Plane, Point};
use gax::{Real, Unit};

/// A point of space.
pub type P = Point;
/// A motion: a turn about a line and a shift along it.
pub type L = Line;
/// A load: a force along a line, or a couple.
pub type F = Forque;
/// The placement of a cross-section.
pub type Frame = Unit<Motor>;
/// A placement over other coefficients: the jets a derivative is taken on.
pub type FrameOf<T> = Unit<Motor<(), T>>;
/// A compliance, `Line <- Forque`: a load to the motion per unit length it causes; and a
/// mobility, a momentum to its rate.
pub type Compliance = Line<(Forque,)>;
/// A stiffness, `Forque <- Line`: a joint's deviation per unit length to its load; and an
/// inertia, a rate to its momentum.
pub type Stiffness = Forque<(Line,)>;

/// A plane.
pub type Pl = Plane;

/// The coordinate planes `x = 0`, `y = 0` and `z = 0`, and the plane at infinity: numga's
/// `mv.x`, `mv.y`, `mv.z` and `mv.w`, whose meets are its lines `yz`, `wx` and the rest.
pub const X: Pl = Plane::new(1.0, 0.0, 0.0, 0.0);
pub const Y: Pl = Plane::new(0.0, 1.0, 0.0, 0.0);
pub const Z: Pl = Plane::new(0.0, 0.0, 1.0, 0.0);
pub const W: Pl = Plane::new(0.0, 0.0, 0.0, 1.0);

/// The centre of the cross-section at the rod's start.
pub fn centre() -> P {
    Point::origin()
}

/// The motion carrying a cross-section along the unbent rod per unit length: a shift along
/// `z`, the line at infinity of the planes square to the rod.
pub fn shift_along_rod() -> L {
    Z ^ W
}

/// The axes of a cross-section through its centre, across, up and along the rod, to turn
/// about: the meets of two coordinate planes. The couple about an axis is the turn's dual.
pub fn turn_axes() -> [L; 3] {
    [Y ^ Z, Z ^ X, X ^ Y]
}

/// The same axes as forces along them: the joins of the centre with the directions. The shift
/// along an axis is the force's dual.
pub fn force_axes() -> [F; 3] {
    let along = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    along.map(|[x, y, z]| centre() & Point::direction(x, y, z))
}

/// How a cross-section moves per unit length under a load: about each of its axes, a turn by
/// the load's couple about the axis times the compliance to turning, and along it a shift by
/// the load's force along the axis times the compliance to shifting (zero for a rod that only
/// bends and twists).
pub fn compliance(turning: [f64; 3], shifting: [f64; 3]) -> Compliance {
    let slot = Forque::slot();
    let axes = turn_axes()
        .into_iter()
        .zip(force_axes())
        .zip(turning)
        .zip(shifting);
    axes.map(|(((axis, force), turn), shift)| {
        let shift_along = force.dual();
        axis * (axis & slot) * turn + shift_along * (shift_along & slot) * shift
    })
    .sum()
}

/// The frame of each cross-section of a rod of the given length `[pieces + 1]`, from the start
/// frame along, the rod carrying its load across every cross-section. The load seen from a
/// cross-section turns it, and with the shift moves it along the rod; the motion over each
/// piece is the one seen from halfway along it.
pub fn rod(load: F, flex: Compliance, start: Frame, length: f64, pieces: usize) -> Vec<Frame> {
    let step = length / pieces as f64;
    let motion = |frame: Frame| shift_along_rod() + flex.of(frame << load);
    let next = |&frame: &Frame| {
        let halfway = frame * (motion(frame) * (step / 4.0)).exp();
        Some(frame * (motion(halfway) * (step / 2.0)).exp())
    };
    std::iter::successors(Some(start), next)
        .take(pieces + 1)
        .collect()
}

/// The load a joint carries per unit length of its deviation from rest: about each of the
/// cross-section's axes, a couple for the turn about it times the rigidity against turning,
/// and along it a force for the shift along it times the rigidity against shifting.
pub fn stiffness(turning: [f64; 3], shifting: [f64; 3]) -> Stiffness {
    let slot = Line::slot();
    let axes = turn_axes()
        .into_iter()
        .zip(force_axes())
        .zip(turning)
        .zip(shifting);
    axes.map(|(((axis, force), turn), shift)| {
        let couple = axis.dual();
        couple * (couple & slot) * turn + force * (force & slot) * shift
    })
    .sum()
}

/// A segment's inertia, from its rate to its momentum: its mass spread over its two ends and a
/// ring of the given radius around its middle, each point's momentum its join with its own
/// motion under the rate (`Motions::point_inertia`).
pub fn segment_inertia(mass: f64, length: f64, radius: f64) -> Stiffness {
    let (r, h) = (radius, length / 2.0);
    let spread = [
        [r, 0.0, 0.0],
        [-r, 0.0, 0.0],
        [0.0, r, 0.0],
        [0.0, -r, 0.0],
        [0.0, 0.0, h],
        [0.0, 0.0, -h],
    ];
    let share = mass / spread.len() as f64;
    spread
        .into_iter()
        .map(|[x, y, z]| Pga3d::point_inertia(Point::xyz(x, y, z)) * share)
        .sum()
}

/// A joint's deviation from its rest placement: the line whose motion carries the rest
/// placement onto the relative placement of the frames it joins.
pub fn deviation<T: Real>(rest: FrameOf<T>, before: FrameOf<T>, after: FrameOf<T>) -> Line<(), T> {
    (rest.reverse() * before.reverse() * after).log() * T::from_f64(2.0)
}

/// A placement with its coefficients lifted.
fn lifted<T: Real>(frame: Frame) -> FrameOf<T> {
    Unit::new_unchecked(frame.into_inner().map_coefs(T::from_f64))
}

/// The elastic energy of a joint of length `step` between two frames: half its load, the
/// stiffness applied to its deviation from rest per unit length, paired with that deviation,
/// over its length.
pub fn joint_energy<T: Real>(
    rest: Frame,
    stiff: Stiffness,
    step: f64,
    before: FrameOf<T>,
    after: FrameOf<T>,
) -> T {
    let d = deviation(lifted(rest), before, after);
    (stiff.map_coefs(T::from_f64).of(d) & d).s() * T::from_f64(0.5 / step)
}

/// The forque the joints put on every frame, in the frame itself: minus the derivative of the
/// joints' energy by the frame's own motion. The energy is a sum of terms, each joint's a
/// function of its two frames (`gax::field::gradient_of_sum`), here of the motions `m` that
/// carry them on, `frame exp(-m / 2)`, as a step of [`moving`] carries a frame by its rate.
/// The gradient at no motion is a form on motions, and the forque is the load whose pairing
/// with a motion is minus that form: the work it does is the energy the joints give up.
///
/// numga writes the derivative out, the stiffness applied to the deviation and carried through
/// the exponential's derivative to its second order, `1 - ad / 2 + ad² / 12`
/// (`joint_forques_by_hand`, kept for the tests); the terms left out start at `ad⁴ / 720`, a
/// thousandth of the load where the pulled cord's joints turn by a radian (the test
/// `joint_forques_are_numgas_to_the_fourth_order`).
pub fn joint_forques(frames: &[Frame], rest: Frame, stiff: Stiffness, step: f64) -> Vec<F> {
    let joints: Vec<[usize; 2]> = (1..frames.len()).map(|k| [k - 1, k]).collect();
    let still = Field::<L>::zeros(frames.len());
    let (_, slope) = gradient_of_sum(
        &joints,
        |j, [before, after]| {
            let (before, after) = (moved(frames[j], before), moved(frames[j + 1], after));
            joint_energy(rest, stiff, step, before, after)
        },
        &still,
    );
    let pairing = Forque::slot() & Line::slot();
    slope.iter().map(|form| -pairing.solve(form)).collect()
}

/// A frame carried on by a motion of its own, as a time step carries it by its rate times the
/// step.
fn moved<T: Real>(frame: Frame, motion: Line<(), T>) -> FrameOf<T> {
    lifted(frame) * (motion * T::from_f64(-0.5)).exp()
}

/// numga's joint forques, written out: the load each joint between neighbouring frames puts on
/// the frame after it, its stiffness applied to its deviation from rest, through the derivative
/// of the exponential to its second order, `1 - ad / 2 + ad² / 12` with `ad = [d, ·]`, moved
/// into the world; a frame feels the load of the joint before it less that of the joint after
/// it. The reference [`joint_forques`] is tested and timed against.
#[cfg(test)]
pub fn joint_forques_by_hand(frames: &[Frame], rest: Frame, stiff: Stiffness, step: f64) -> Vec<F> {
    let load = |pair: &[Frame]| {
        let d = deviation(rest, pair[0], pair[1]);
        let load = stiff.of(d * step.recip());
        let load = load - d.commutator(load) * 0.5 + d.commutator(d.commutator(load)) / 12.0;
        pair[1] >> load
    };
    let loads: Vec<F> = frames.windows(2).map(load).collect();
    let last = frames.len() - 1;
    (0..=last)
        .map(|k| match k {
            0 => frames[0] << -loads[0],
            k if k == last => frames[k] << loads[k - 1],
            k => frames[k] << (loads[k - 1] - loads[k]),
        })
        .collect()
}

/// What a segment is: its inertia and the inverse, its weight (a direction of space, as long
/// as the force) and its damping per unit time.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub inertia: Stiffness,
    pub mobility: Compliance,
    pub weight: P,
    pub damping: f64,
}

/// One time step of the segments between the first and last frame, which are held, under the
/// joints' forques on the frames ([`joint_forques`]): each rate changes by the forque on its
/// segment (its two joints', its weight, a line straight down through its centre, and its
/// damping, against its momentum), less the gyroscopic turn of its momentum by the rate; each
/// frame then moves by its rate.
pub fn moving(
    frames: &mut [Frame],
    rates: &mut [L],
    joints: &[F],
    segment: &Segment,
    time_step: f64,
) {
    let inner = frames.len() - 1;
    for ((frame, rate), joint) in frames[1..inner]
        .iter_mut()
        .zip(rates)
        .zip(&joints[1..inner])
    {
        let momentum = segment.inertia.of(*rate);
        let weight = centre() & (*frame << segment.weight);
        let forque = *joint + weight - momentum * segment.damping;
        *rate += segment
            .mobility
            .of(forque - Pga3d::coadjoint(momentum, *rate))
            * time_step;
        *frame = *frame * (*rate * (-time_step / 2.0)).exp();
    }
}

/// Frames between neighbouring frames, each pair joined by its relative motion in `count`
/// equal parts `[(frames - 1) count + 1]`.
pub fn between(frames: &[Frame], count: usize) -> Vec<Frame> {
    let parts = frames.windows(2).flat_map(|pair| {
        let relative = (pair[0].reverse() * pair[1]).log();
        (0..count).map(move |k| pair[0] * (relative * (k as f64 / count as f64)).exp())
    });
    parts.chain(frames.last().copied()).collect()
}
