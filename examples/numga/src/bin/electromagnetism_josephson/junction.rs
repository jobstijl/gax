//! numga's `x+y+t-` times `a+b+`: the spacetime of a planar junction joined with an orthogonal
//! Euclidean plane for the condensate's phase, R(4,1), declared here with `gax::algebra!`. The
//! blades are numga's, in the order of its masks.
//!
//! Vectors are readings (numga's `Plane`): `x` and `y` read an event's place, `t` its time, and
//! the phase plane's `a` and `b` are the phase directions themselves, `a` the zero phase.
//! Events are intrinsic quadvectors (numga's `Point`), the meet of two a patch (an intrinsic
//! trivector), a phase's angular rate the one bivector `ab` of the phase plane. The phase plane
//! commutes with the junction's spacetime: a boost (`[1, xt]`) or a tilt (`[1, xy]`) moves the
//! events and leaves every phase where it is, and a turn (`[1, ab]`) does the reverse.
//!
//! **numga's `dual()` here.** The algebra is not degenerate, so numga's `dual()` is gax's
//! `hodge()`, the complement with the metric: `x`, `y`, `a` and `b` go to the quadvectors they
//! read as one, `t` to the negative of the one it reads as one, which is why numga writes the
//! step in time as `-mv.t.dual()`. The test `the_named_elements_are_numgas` holds each against
//! the oracle's pairings.

use gax::Unit;

gax::algebra! {
    algebra junction "numga's `x+y+t-` times `a+b+`: a planar junction's spacetime joined with the plane of the condensate's phase.";
    basis ex = 1, ey = 1, et = -1, ea = 1, eb = 1;
    no Multivector;
    kind Scalar = [1];
    kind Vector = [ex, ey, et, ea, eb] "A reading of events, or a direction of the phase plane (numga's `Plane`).";
    part Phase = [ea, eb] "A phase difference: a unit direction of the phase plane (numga's `Phase`).";
    kind Bivector = [exy, ext, eyt, exa, eya, eta, exb, eyb, etb, eab] "A gradient wedged with a phase: the junction's magnetic field.";
    part Rate = [eab] "A phase's angular rate, and the tunnelling current `a ^ phase` (numga's `Rate`).";
    part Lift = [ext] "The plane of a boost along `x`.";
    part Spin = [exy] "The plane of the junction, which tilts a line in it.";
    versor Turn = [1, eab] "A turn of the phase plane (numga's `Turn`).";
    versor Boost = [1, ext] "A boost along `x`.";
    versor Tilt = [1, exy] "A turn of the junction's plane.";
    kind Trivector = [exyt, exya, exta, eyta, exyb, extb, eytb, exab, eyab, etab] "Intrinsic, the meet of two events: a triangle's oriented patch.";
    kind Quadvector = [exyta, exytb, exyab, extab, eytab] "Intrinsic, an event or a displacement, the dual of a reading.";
    kind Pseudoscalar = [exytab];
    alias Point = Quadvector intrinsic;
    alias Patch = Trivector intrinsic;
}

pub use junction::{Bivector, Boost, Patch, Phase, Point, Rate, Scalar, Tilt, Turn, Vector};
use junction::{Lift, Spin};

/// The readings of an event's place along `x` and `y`, and its time.
pub fn x() -> Vector {
    Vector::new(1.0, 0.0, 0.0, 0.0, 0.0)
}

pub fn y() -> Vector {
    Vector::new(0.0, 1.0, 0.0, 0.0, 0.0)
}

pub fn t() -> Vector {
    Vector::new(0.0, 0.0, 1.0, 0.0, 0.0)
}

/// The zero phase: the direction every phase is pulled toward by the tunnelling.
pub fn a() -> Phase {
    Phase::new(1.0, 0.0)
}

/// The phase a quarter turn on, along which the tunnelling current is read.
pub fn b() -> Phase {
    Phase::new(0.0, 1.0)
}

/// The phase plane, turning `a` toward `b`.
pub fn ab() -> Rate {
    Rate::new(1.0)
}

/// The unit displacements along the junction's plane and along time (numga's `x_step`,
/// `y_step` and `time_step`): each is read as one by its own reading.
pub fn x_step() -> Point {
    x().hodge()
}

pub fn y_step() -> Point {
    y().hodge()
}

pub fn time_step() -> Point {
    -t().hodge()
}

/// The duality that reads a phase gradient as the supercurrent it drives along the junction
/// (numga's `supercurrent`, `Point- <- Plane+`).
pub fn supercurrent(gradient: Vector) -> Point {
    gradient.hodge()
}

/// The boost along `x` of the given rapidity: `exp(-rapidity/2 xt)`.
pub fn boost(rapidity: f64) -> Unit<Boost> {
    (Lift::new(1.0) * (-rapidity / 2.0)).exp()
}

/// The turn of the junction's plane by `angle`: `exp(angle/2 xy)`.
pub fn tilt(angle: f64) -> Unit<Tilt> {
    (Spin::new(1.0) * (angle / 2.0)).exp()
}
