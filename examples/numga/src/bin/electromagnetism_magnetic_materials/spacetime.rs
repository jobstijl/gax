//! numga's `x+y+z+t-w0`: gax's `stap` (`x y z` are `e1 e2 e3`, `t` is `e4`, `w` is `e0`), with
//! numga's named elements.
//!
//! Vectors are readings: `x`, `y` and `z` read an event's place, `t` its time, `w` its weight.
//! Events are their complements, intrinsic quadvectors, and so are currents; a field is an
//! extrinsic bivector, an excitation an intrinsic trivector, and the two pair by `&`.
//!
//! **numga's `dual()` here.** The algebra is degenerate, so numga's `dual()` is not gax's
//! `hodge()` (which drops the blades holding `w`): it is the metric-free complement, gax's
//! `dual()`, with a sign on the blades that hold the negative-square `t`. From the oracle, on
//! the blades this example takes it of: `x`, `y`, `z`, `w`, `xz`, `yz`, `zx` hold no `t`, and
//! numga's dual of each is gax's `dual()`; `t.dual()` is the negative of gax's, and numga writes
//! the observer's time as `-mv.t.dual()`: here `t().dual()`. (The two pseudoscalars agree:
//! `e01234 = w x y z t = x y z t w`, `w` moving past four.) The test
//! `the_named_elements_are_numgas` holds each against the oracle's pairings.

pub use gax::stap::{Bivector, Event, Forque, OriginHyperplane, Scalar, Vector};

/// The hyperplane `a x + b y + c z + d t + δ w`.
fn reading(x: f64, y: f64, z: f64, t: f64, w: f64) -> Vector {
    Vector::new(w, x, y, z, t)
}

/// The readings of an event's place along `x`, `y` and along the axis `z`.
pub fn x() -> Vector {
    reading(1.0, 0.0, 0.0, 0.0, 0.0)
}

pub fn y() -> Vector {
    reading(0.0, 1.0, 0.0, 0.0, 0.0)
}

pub fn z() -> Vector {
    reading(0.0, 0.0, 1.0, 0.0, 0.0)
}

/// The clock.
pub fn t() -> Vector {
    reading(0.0, 0.0, 0.0, 1.0, 0.0)
}

/// The reading of an event's weight.
pub fn w() -> Vector {
    reading(0.0, 0.0, 0.0, 0.0, 1.0)
}

/// The origin, of weight one.
pub fn origin() -> Event {
    w().dual()
}

/// The directions along `x` and along `y`, each read as one by its own reading.
pub fn across() -> Event {
    x().dual()
}

#[cfg_attr(not(test), allow(dead_code))] // the tests read the gradients along it
pub fn up() -> Event {
    y().dual()
}

/// The direction along the axis, out of the cross-section: the direction of every current.
pub fn axis() -> Event {
    z().dual()
}

/// The observer's direction in time (numga's `-mv.t.dual()`).
pub fn time() -> Event {
    t().dual()
}

/// The axis swept through time: what a cross-section's area is measured against.
pub fn sweep() -> Forque {
    axis() & time()
}
