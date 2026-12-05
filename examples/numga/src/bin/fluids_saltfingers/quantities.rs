//! numga's `x+y+w0` times `v0m0s0n0`: the projective plane joined with four degenerate
//! directions, for volume, mass, entropy and salt, R(2,0,5), declared here with
//! `gax::algebra!`. It is convection's algebra (`fluids_convection/quantities.rs`) with one
//! more quantity, and the kinds are the same one grade up: a point is the complement of a
//! reading, six generators wedged; the join of two points a `Flux`; and the four units joined
//! leave the plane's three generators, which the join of three places pairs with.
//!
//! A point's blades are listed in the order of its readings `x y w v m s n`, so its
//! coefficients are what the readings read. The algebra has no negative generator, so numga's
//! `dual()` is gax's metric-free `dual()` (guide section 17).

gax::algebra! {
    algebra tank "numga's `x+y+w0` times `v0m0s0n0`: the projective plane joined with degenerate directions for volume, mass, entropy and salt.";
    basis ex = 1, ey = 1, ew = 0, ev = 0, em = 0, es = 0, en = 0;
    subalgebra pga2d as [ew, ex, ey];
    no Multivector;
    kind Scalar = [1];
    kind Vector = [ex, ey, ew, ev, em, es, en] "A reading of points: a slope, the weight, a potential.";
    part Upright = [ex, ey] "A reading of places only: a gradient (numga's `Upright`).";
    part Potential = [ev, em, es, en] "A potential of a quantity: the pressure along `v`, the geopotential along `m`, the temperature along `s`, the salinity along `n`.";
    kind Bivector = [exy, exw, eyw, exv, eyv, ewv, exm, eym, ewm, evm, exs, eys, ews, evs, ems, exn, eyn, ewn, evn, emn, esn] "Two readings wedged.";
    part Drive = [exv, exm, exs, exn, eyv, eym, eys, eyn] "The fall of a potential: minus its gradient wedged with it (numga's `Drive`).";
    kind Trivector = [emsn, esvn, ewsn, esyn, exsn, evmn, emwn, eymn, emxn, ewvn, evyn, exvn, eywn, ewxn, exyn, emvs, ewms, emys, exms, evws, eyvs, evxs, ewys, exws, eyxs, ewvm, evym, exvm, eywm, ewxm, exym, ewyv, exwv, eyxv, exyw] intrinsic "The join of four points: the four units of quantity together.";
    kind Quadvector = [evmsn, emwsn, eymsn, emxsn, ewvsn, evysn, exvsn, eywsn, ewxsn, exysn, evwmn, eyvmn, evxmn, ewymn, exwmn, eyxmn, eywvn, ewxvn, exyvn, eyxwn, ewvms, evyms, exvms, eywms, ewxms, exyms, ewyvs, exwvs, eyxvs, exyws, eywvm, ewxvm, exyvm, eyxwm, exywv] intrinsic "The join of three points: a triangle.";
    kind Flux = [ewvmsn, evymsn, exvmsn, eywmsn, ewxmsn, exymsn, ewyvsn, exwvsn, eyxvsn, exywsn, eywvmn, ewxvmn, exyvmn, eyxwmn, exywvn, ewyvms, exwvms, eyxvms, exywms, eyxwvs, exywvm] intrinsic "The join of two points, the bivectors' complements: a side, or a parcel swept along a velocity.";
    kind Point = [eywvmsn, ewxvmsn, exyvmsn, eyxwmsn, exywvsn, eyxwvmn, exywvms] intrinsic "A point, the readings' complements in their order: the duals of `x y w v m s n`.";
}

pub use tank::{Drive, Flux, Point, Potential, Scalar, Trivector, Upright, Vector};

/// The readings of a point's place along and across the tank.
pub fn x() -> Upright {
    Upright::new(1.0, 0.0)
}

pub fn y() -> Upright {
    Upright::new(0.0, 1.0)
}

/// The reading of a point's weight.
#[allow(dead_code)] // the tank's vertices enter from the plane; the tests read their weight
pub fn w() -> Vector {
    Vector::new(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
}

/// The potentials: `v` reads a parcel's volume, `m` its mass, `s` its entropy, `n` its salt.
pub fn v() -> Potential {
    Potential::new(1.0, 0.0, 0.0, 0.0)
}

pub fn m() -> Potential {
    Potential::new(0.0, 1.0, 0.0, 0.0)
}

pub fn s() -> Potential {
    Potential::new(0.0, 0.0, 1.0, 0.0)
}

pub fn n() -> Potential {
    Potential::new(0.0, 0.0, 0.0, 1.0)
}

/// The two readings of a place (numga's `readings`).
pub fn readings() -> [Upright; 2] {
    [x(), y()]
}

/// The origin, of weight one: `w() & origin() = 1`.
#[allow(dead_code)] // as `w`
pub fn origin() -> Point {
    w().dual()
}

/// The directions along and across the tank, each read as one by its own reading (numga's
/// `directions`: `length` and `height`).
pub fn directions() -> [Point; 2] {
    [x().dual(), y().dual()]
}

/// The units of the four quantities.
pub fn volume() -> Point {
    v().dual()
}

pub fn mass() -> Point {
    m().dual()
}

pub fn entropy() -> Point {
    s().dual()
}

pub fn salt() -> Point {
    n().dual()
}

/// The four units joined: what the join of three places leaves unread, so that
/// `a & b & c & unread()` is twice the area of the triangle `a b c`.
pub fn unread() -> Trivector {
    volume() & mass() & entropy() & salt()
}
