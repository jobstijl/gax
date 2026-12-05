//! The round three-sphere in `R(4,0)`: its algebra, the frames that carry the origin to every
//! place, and the Hopf circles. No drawing.
//!
//! The four basis planes of the ambient four-space are the vectors; a point of the unit
//! three-sphere is the pole of a plane through the centre, an antivector, intrinsic (numga's
//! `Point-`), read by the coordinate planes: `Plane::new(a, b, c, d).hodge()` is the point whose
//! readings `x & p, …, w & p` are `a, b, c, d`. The origin is the pole of the equator `w`. A
//! tangent step at the origin is a point without `w` (`Step`), the plane that reads it a vector
//! without `w` (`Through`); a rate is a bivector and a motor a rotor.

// numga's math whole; the picture draws from part of it, and the tests run all of it.
#![cfg_attr(not(test), allow(dead_code))]

use gax::Unit;
use std::sync::LazyLock;

gax::algebra! {
    algebra s3 "The algebra of the unit three-sphere, R(4,0,0): planes through the centre are vectors, points their poles.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1;
    subalgebra vga3d;
    kind Scalar = [1];
    versor Vector = [e1, e2, e3, e4];
    part Through = [e1, e2, e3];
    kind Bivector = [e23, e31, e12, e14, e24, e34];
    part Turn = [e23, e31, e12];
    versor Trivector = [e234, e314, e124, e321] intrinsic;
    part Step = [e234, e314, e124] intrinsic;
    kind Pseudoscalar = [e1234];
    versor Rotor = [1, e23, e31, e12, e14, e24, e34, e1234];
}

pub use s3::{Rotor, Step, Through, Turn};

pub type Scalar<S = (), T = f64> = s3::Scalar<S, T>;
/// A plane through the centre: a simplex gradient, a polar plane (numga's `Plane+`).
pub type Plane<S = (), T = f64> = s3::Vector<S, T>;
/// A point of the three-sphere (numga's `Point-`).
pub type Point<S = (), T = f64> = s3::Trivector<S, T>;
/// A rate that moves and turns frames (numga's `Rate+`).
pub type Rate<S = ()> = s3::Bivector<S>;
/// A quantity integrated over a volume: the action's slope, a momentum conjugate to a squared
/// length (numga's `Amount-`).
pub type Amount<S = ()> = s3::intrinsic::Pseudoscalar<S>;
/// The join of four points, a signed volume.
pub type Patch = s3::intrinsic::Scalar;
pub type Motor = Unit<Rotor>;
/// A metric: a point to the plane that reads it (numga's `Plane+ <- Point-`).
pub type Metric<T = f64> = Plane<(Point,), T>;
/// A strain: a step at the origin to the plane that reads its stretch.
pub type Strain = Through<(Step,)>;
/// A connection: a step at the origin to the rate that rolls a frame along it.
pub type Rolling = Rate<(Step,)>;
/// A stretch of the steps at the origin.
pub type Stretching = Step<(Step,)>;
/// A direction at a place, in the place's own axes: a vector of Euclidean three-space.
pub type Tangent = gax::vga3d::Vector;

/// The equatorial plane `w`.
pub fn equator() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 1.0)
}

/// The origin, the pole of the equator.
pub fn origin() -> Point {
    equator().hodge()
}

/// The unit volume of the four-space: it takes a rate to the rate in the orthogonal plane, and
/// splits the turns into left- and right-isoclinic ones.
pub fn pseudoscalar() -> s3::Pseudoscalar {
    s3::Pseudoscalar::new(1.0)
}

/// The amount of `x`: the dual of the scalar.
pub fn amount(x: f64) -> Amount {
    Scalar::new(x).hodge()
}

/// The maps of the origin's tangent space, built once.
struct Maps {
    translating: Step<(Through,)>,
    polar: Strain,
    moving: Rolling,
    turning: Rolling,
}

static MAPS: LazyLock<Maps> = LazyLock::new(|| {
    // The step of the origin across a plane through it.
    let translating = origin()
        .commutator(equator() ^ Through::slot())
        .cast::<Step>();
    let polar = translating.inverse();
    let moving = equator() ^ polar;
    Maps {
        translating,
        polar,
        moving,
        turning: moving * pseudoscalar(),
    }
});

/// The step of the origin across a plane through it.
pub fn translating() -> Step<(Through,)> {
    MAPS.translating
}

/// A step to its polar plane, the duality of the origin's tangent space (the round strain).
pub fn polar() -> Strain {
    MAPS.polar
}

/// The rate that translates the origin along a step: the meet of the equator with the step's
/// polar plane.
pub fn moving() -> Rolling {
    MAPS.moving
}

/// The rate that turns a frame in the plane orthogonal to a step's translating rate.
pub fn turning() -> Rolling {
    MAPS.turning
}

/// The step at the origin along a direction of the tangent space there.
pub fn step_of(direction: Tangent) -> Step {
    translating().of(Through::from_subalgebra(direction))
}

/// The smooth left-isoclinic frame at a place: the motor that carries the origin there by
/// turning equally in the great circle's plane and in the plane orthogonal to it.
pub fn frame(place: Point) -> Motor {
    let volume = pseudoscalar().cast::<Rotor>();
    let one = Scalar::new(1.0);
    let turn = place.normalized() / origin();
    (((one + volume) * turn + (one - volume)) * 0.5).unit()
}

/// The place reached from `place` by rolling its frame a `distance` along `step`, a step at the
/// origin read in the frame.
pub fn rolled(place: Point, step: Step, distance: f64) -> Point {
    (frame(place) * (moving().of(step) * (-0.5 * distance)).exp()) >> origin()
}

/// The tangent step at the origin of the edge from `tail` to `head`: the head pulled back into
/// the tail's frame.
pub fn round_step(tail: Point, head: Point) -> Step {
    (frame(tail).inverse() >> head).cast::<Step>()
}

/// The arc between two points of the sphere, in `[0, π]`: the angle between their polar planes.
pub fn arc(a: Point, b: Point) -> f64 {
    a.hodge().angle_between(b.hodge())
}

/// The angle between two steps at the origin.
pub fn angle(a: Step, b: Step) -> f64 {
    arc(a.into(), b.into())
}

/// The Hopf base point of a place under the turn `circling`: the velocity along its circle
/// pulled into the place's frame, the same step all along the circle.
pub fn base_point(place: Point, circling: Rate) -> Step {
    (frame(place).inverse() >> place.commutator(circling))
        .cast::<Step>()
        .normalized()
}

/// A base tangent `direction` at `base` turned a quarter turn in the plane orthogonal to
/// `base`: the horizontal step across the Hopf circles.
pub fn crossing(base: Step, direction: Step) -> Step {
    turning().of(base).commutator(direction).cast::<Step>()
}

/// A point on the fibre over `base`: the origin moved horizontally across the Hopf circles by
/// half the base angle.
pub fn lift(base: Step, circling: Rate) -> Point {
    let origin_base = base_point(origin(), circling);
    let cosine = polar().of(origin_base) & base;
    let direction = (base - origin_base * cosine).normalized();
    let across = moving().of(crossing(origin_base, direction));
    (across * (-angle(origin_base, base) / 4.0)).exp() >> origin()
}

/// `n_samples` points evenly around the fibre over `base`, which the powers of `turn` close in
/// `n_turns`.
pub fn round_circle(base: Step, turn: Motor, n_turns: usize, n_samples: usize) -> Vec<Point> {
    let circling = turn.log();
    let start = lift(base, circling);
    (0..n_samples)
        .map(|k| (circling * ((k * n_turns) as f64 / n_samples as f64)).exp() >> start)
        .collect()
}
