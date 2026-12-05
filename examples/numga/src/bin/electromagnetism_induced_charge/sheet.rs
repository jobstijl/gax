//! numga's `x+y+t-w0`: the spacetime of a conducting sheet with a projective direction, R(2,1,1),
//! declared here with `gax::algebra!`. The blades are numga's, in the order of its masks, so a
//! value's coefficients read the same in both.
//!
//! Vectors are readings: `x` and `y` read a point's place, `t` its time, `w` its weight. Points
//! are their complements, intrinsic trivectors; the join of two is a side (an intrinsic
//! bivector), an electric field is an extrinsic bivector through time, and the two pair by `&`.
//!
//! **numga's `dual()` here.** The algebra is degenerate, so numga's `dual()` is not gax's
//! `hodge()` (which drops the blades holding `w`): it is the metric-free complement, gax's
//! `dual()`, with a sign on the blades that hold the negative-square `t`. On the four vectors,
//! from the oracle: `x.dual() = ytw`, `y.dual() = −xtw`, `w.dual() = −xyt`, all three gax's
//! `dual()`, and `t.dual() = −xyw`, the negative of gax's. numga writes the observer's time as
//! `-mv.t.dual()`; here it is `t().dual()`. The test `the_named_elements_are_numgas` holds each.

gax::algebra! {
    algebra sheet "numga's `x+y+t-w0`: the plane's spacetime with a projective direction; `x` and `y` square to one, `t` to minus one, `w` to zero.";
    basis ex = 1, ey = 1, et = -1, ew = 0;
    no Multivector;
    kind Scalar = [1];
    kind Vector = [ex, ey, et, ew] "A reading of points: a slope, a clock, the weight.";
    part Upright = [ex, ey] "A reading of places only: a potential's slope, a body's axis (numga's `Upright`).";
    kind Bivector = [exy, ext, eyt, exw, eyw, etw] "Extrinsic, a field: a slope swept through time. Intrinsic, the join of two points.";
    kind Trivector = [exyt, exyw, extw, eytw] "Intrinsic, a point or a direction, the complement of a reading.";
    kind Pseudoscalar = [exytw];
    part Turn = [exy] "The plane of space, which turns it.";
    versor Spin = [1, exy] "A turn of the plane of space.";
    alias Point = Trivector intrinsic;
    alias Excitation = Bivector intrinsic;
}

pub use sheet::{Bivector, Excitation, Point, Scalar, Turn, Upright, Vector};

/// An electric field (numga's `Field+`).
pub type Electric = Bivector;

/// The readings of a point's place along `x` and along `y`.
pub fn x() -> Upright {
    Upright::new(1.0, 0.0)
}

pub fn y() -> Upright {
    Upright::new(0.0, 1.0)
}

/// The clock: it reads a point's time, and a slope swept through it is an electric field.
pub fn t() -> Vector {
    Vector::new(0.0, 0.0, 1.0, 0.0)
}

/// The reading of a point's weight.
pub fn w() -> Vector {
    Vector::new(0.0, 0.0, 0.0, 1.0)
}

/// The plane of space, turning `x` toward `y`.
pub fn xy() -> Turn {
    Turn::new(1.0)
}

/// The origin, of weight one: `w() & origin() = 1`.
pub fn origin() -> Point {
    w().dual()
}

/// The observer's direction in time: `t() & time() = 1` (numga's `-mv.t.dual()`).
pub fn time() -> Point {
    t().dual()
}

/// The directions along `x` and along `y`, each read as one by its own reading.
pub fn axes() -> [Point; 2] {
    [x().dual(), y().dual()]
}

/// The point at `(x, y)`, of weight one, at time zero.
pub fn point(x: f64, y: f64) -> Point {
    let [along, up] = axes();
    origin() + along * x + up * y
}

/// A point's place, or a direction's extent, as its two readings.
pub fn place(p: Point) -> [f64; 2] {
    [(x() & p).s(), (y() & p).s()]
}
