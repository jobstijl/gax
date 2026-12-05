//! numga's `x+y+t-w0` times `v0`: the plane's spacetime with a projective direction, joined
//! with a degenerate direction for volume, R(2,1,2), declared here with `gax::algebra!`.
//!
//! Vectors are readings: `x` and `y` read a point's place, `w` its weight, and the two
//! potentials read what a parcel carries, `t` its charge (the direction of time: a charge at
//! rest is swept along it) and `v` its volume. Points are their complements, intrinsic
//! (ADR-051): a vertex is the origin and a place, a parcel of liquid a unit of volume and its
//! ions' charge along time, a velocity a direction of the plane. The join of two points is a
//! `Flux` (a parcel swept along a velocity, or a triangle's side), a spatial reading wedged with
//! a potential is a `Drive` (an electric field along `t`, a pressure's fall along `v`), and the
//! two pair by `&` into a power.
//!
//! numga derives its kinds from the factor algebras (`within`, `touching`); here each is listed
//! by its blades, a point's in the order of its readings `x y t w v`, so a point's coefficients
//! are what the readings read.
//!
//! **numga's `dual()` here.** As in `electromagnetism_induced_charge`: numga's `dual()` is gax's
//! metric-free `dual()` with a sign on the blades that hold the negative-square `t`. numga
//! writes the direction of time as `-mv.t.dual()`; here it is `t().dual()`, and the other four
//! named points are the `dual()` of their readings in both. The test
//! `the_named_elements_are_numgas` holds each against the oracle.

gax::algebra! {
    algebra channel "numga's `x+y+t-w0` times `v0`: the plane's spacetime with a projective direction, joined with a degenerate direction for volume.";
    basis ex = 1, ey = 1, et = -1, ew = 0, ev = 0;
    subalgebra pga2d as [ew, ex, ey];
    no Multivector;
    kind Scalar = [1];
    kind Vector = [ex, ey, et, ew, ev] "A reading of points: a slope, a clock, the weight, a pressure.";
    part Upright = [ex, ey] "A reading of places only: a gradient (numga's `Upright`).";
    part Potential = [et, ev] "A potential of what a parcel carries: the electric potential along `t`, the pressure along `v`.";
    kind Bivector = [exy, ext, eyt, exw, eyw, etw, exv, eyv, etv, ewv] "Extrinsic, two readings wedged; intrinsic, the join of three points.";
    part Drive = [ext, eyt, exv, eyv] "The fall of a potential: minus its gradient wedged with it (numga's `Drive`).";
    part Rotation = [exy] "The plane of space: a vorticity (numga's `Rotation`).";
    alias Patch = Bivector intrinsic;
    kind Flux = [etwv, ewyv, exwv, eytv, etxv, exyv, etyw, extw, eyxw, exyt] intrinsic "The join of two points, the bivectors' complements: a side, a parcel swept along a velocity, a current.";
    kind Point = [eytwv, etxwv, exywv, eyxtv, exytw] intrinsic "A point, the readings' complements in their order: the duals of `x y t w v`.";
}

pub use channel::{Drive, Flux, Patch, Point, Potential, Rotation, Scalar, Upright, Vector};

/// The readings of a point's place along and across the channel.
pub fn x() -> Upright {
    Upright::new(1.0, 0.0)
}

pub fn y() -> Upright {
    Upright::new(0.0, 1.0)
}

/// The clock: it reads a parcel's charge, and a slope swept through it is an electric field.
pub fn t() -> Potential {
    Potential::new(1.0, 0.0)
}

/// The reading of a parcel's volume: a slope wedged with it is a pressure's fall.
pub fn v() -> Potential {
    Potential::new(0.0, 1.0)
}

/// The reading of a point's weight.
#[allow(dead_code)] // the channel's vertices enter from the plane; the tests read their weight
pub fn w() -> Vector {
    Vector::new(0.0, 0.0, 0.0, 1.0, 0.0)
}

/// The plane of space, turning `x` toward `y`.
pub fn xy() -> Rotation {
    Rotation::new(1.0)
}

/// The origin, of weight one: `w() & origin() = 1`.
#[allow(dead_code)] // as `w`
pub fn origin() -> Point {
    w().dual()
}

/// The directions along and across the channel, each read as one by its own reading (numga's
/// `axis` and `across`).
pub fn directions() -> [Point; 2] {
    [x().dual(), y().dual()]
}

/// The direction along the channel.
pub fn axis() -> Point {
    x().dual()
}

/// The direction of time, a unit of charge at rest: `t() & time() = 1` (numga's
/// `-mv.t.dual()`).
pub fn time() -> Point {
    t().dual()
}

/// A unit of volume.
pub fn volume() -> Point {
    v().dual()
}

/// What the join of two directions of the plane leaves unread: the origin, time and volume
/// joined, so that `a & b & unread()` is twice the signed area that `a` and `b` span.
pub fn unread() -> Patch {
    w().dual() & time() & volume()
}

/// The two experiments (numga's `pump` and `battery`): a unit fall of pressure, and a unit
/// electric field, along the channel.
pub fn pump() -> Drive {
    x() ^ v()
}

pub fn battery() -> Drive {
    x() ^ t()
}
