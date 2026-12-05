//! numga's `x+y+w0` times `v0m0s0`: the projective plane joined with three degenerate
//! directions, for volume, mass and entropy, R(2,0,4), declared here with `gax::algebra!`.
//!
//! Vectors are readings: `x` and `y` read a point's place, `w` its weight, and `v`, `m`, `s`
//! the volume, the mass and the entropy that a parcel carries. Points are their complements,
//! intrinsic (ADR-051): a vertex is the origin and a place, a parcel a sum of the three units,
//! a velocity a direction of the plane. The join of two points is a `Flux` (a parcel swept
//! along a direction, or the side of a triangle), a spatial reading wedged with a potential is
//! a `Drive`, and the two pair by `&`.
//!
//! numga derives its kinds from the two factor algebras (`within`, `touching`); here each is
//! listed by its blades, a point's in the order of its readings `x y w v m s`, so a point's
//! coefficients are what the readings read. The algebra has no negative generator, so numga's
//! `dual()` is gax's metric-free `dual()` (guide section 17).

gax::algebra! {
    algebra layer "numga's `x+y+w0` times `v0m0s0`: the projective plane joined with degenerate directions for volume, mass and entropy.";
    basis ex = 1, ey = 1, ew = 0, ev = 0, em = 0, es = 0;
    subalgebra pga2d as [ew, ex, ey];
    no Multivector;
    kind Scalar = [1];
    kind Vector = [ex, ey, ew, ev, em, es] "A reading of points: a slope, the weight, a potential.";
    part Upright = [ex, ey] "A reading of places only: a gradient (numga's `Upright`).";
    part Potential = [ev, em, es] "A potential of a quantity: the pressure along `v`, the geopotential along `m`, the temperature along `s`.";
    kind Bivector = [exy, exw, eyw, exv, eyv, ewv, exm, eym, ewm, evm, exs, eys, ews, evs, ems] "Two readings wedged.";
    part Drive = [exv, exm, exs, eyv, eym, eys] "The fall of a potential: minus its gradient wedged with it (numga's `Drive`).";
    kind Trivector = [evms, emws, eyms, emxs, ewvs, evys, exvs, eyws, ewxs, exys, evwm, eyvm, evxm, ewym, exwm, eyxm, eywv, ewxv, exyv, eyxw] intrinsic "The join of three points: a triangle, or the three units of quantity together.";
    kind Flux = [ewvms, evyms, exvms, eywms, ewxms, exyms, ewyvs, exwvs, eyxvs, exyws, eywvm, ewxvm, exyvm, eyxwm, exywv] intrinsic "The join of two points, the bivectors' complements: a side, or a parcel swept along a velocity.";
    kind Point = [eywvms, ewxvms, exyvms, eyxwms, exywvs, eyxwvm] intrinsic "A point, the readings' complements in their order: the duals of `x y w v m s`.";
}

pub use layer::{Drive, Flux, Point, Potential, Scalar, Trivector, Upright, Vector};

/// The readings of a point's place along and across the layer.
pub fn x() -> Upright {
    Upright::new(1.0, 0.0)
}

pub fn y() -> Upright {
    Upright::new(0.0, 1.0)
}

/// The reading of a point's weight.
#[allow(dead_code)] // the layer's vertices enter from the plane; the tests read their weight
pub fn w() -> Vector {
    Vector::new(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
}

/// The potentials: `v` reads a parcel's volume, `m` its mass, `s` its entropy.
pub fn v() -> Potential {
    Potential::new(1.0, 0.0, 0.0)
}

pub fn m() -> Potential {
    Potential::new(0.0, 1.0, 0.0)
}

pub fn s() -> Potential {
    Potential::new(0.0, 0.0, 1.0)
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

/// The directions along and across the layer, each read as one by its own reading (numga's
/// `directions`: `length` and `height`).
pub fn directions() -> [Point; 2] {
    [x().dual(), y().dual()]
}

/// The units of the three quantities.
pub fn volume() -> Point {
    v().dual()
}

pub fn mass() -> Point {
    m().dual()
}

pub fn entropy() -> Point {
    s().dual()
}

/// The three units joined: what the join of three places leaves unread, so that
/// `a & b & c & unread()` is twice the area of the triangle `a b c`.
pub fn unread() -> Trivector {
    volume() & mass() & entropy()
}
