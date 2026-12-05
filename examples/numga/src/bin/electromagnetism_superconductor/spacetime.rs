//! numga's `x+y+z+t-`: gax's `sta`, with numga's named elements.
//!
//! Vectors are readings (numga's `Plane` the ones of space): `x` and `y` read a point's place
//! in the cross-section, `z` along the rod, `t` the time. Points and currents are their duals,
//! intrinsic trivectors; a magnetic field is an extrinsic bivector and its excitation an
//! intrinsic one, and the two pair by `&`.
//!
//! **numga's `dual()` here.** The algebra is not degenerate, so numga's `dual()` is gax's
//! `hodge()`: `x`, `y` and `z` go to the trivectors they read as one, `t` to the negative of
//! the one it reads as one (numga writes the rest frame's clock as `-mv.t.dual()`). The test
//! `the_named_elements_are_numgas` holds each against the oracle's pairings.

pub use gax::sta::{Bivector, Forque, Scalar, Vector};

/// A point of the cross-section, or a current: the dual of a reading (numga's `Point` and
/// `Current`, antivectors).
pub type Point = gax::Oriented<gax::sta::Trivector, gax::Intrinsic>;
/// A current density.
pub type Current = Point;
/// The excitation of a field (numga's `Excitation`, an antibivector).
pub type Excitation = Forque;

/// The readings of a point's place across the section, along the rod, and of the time.
pub fn x() -> Vector {
    Vector::new(1.0, 0.0, 0.0, 0.0)
}

pub fn y() -> Vector {
    Vector::new(0.0, 1.0, 0.0, 0.0)
}

pub fn z() -> Vector {
    Vector::new(0.0, 0.0, 1.0, 0.0)
}

pub fn t() -> Vector {
    Vector::new(0.0, 0.0, 0.0, 1.0)
}

/// The point of the cross-section at `(x, y)`: the dual of its position.
pub fn point(x: f64, y: f64) -> Point {
    Vector::new(x, y, 0.0, 0.0).hodge()
}

/// The direction along the rod, the symmetry of the scene.
pub fn rod_direction() -> Point {
    z().hodge()
}

/// The rest frame's clock (numga's `-mv.t.dual()`).
pub fn time() -> Current {
    -t().hodge()
}

/// The vacuum's constitutive duality: a field to its excitation.
pub fn vacuum(field: Bivector) -> Excitation {
    field.hodge()
}

/// The excitation of a unit axial magnetic field.
pub fn axial_excitation() -> Excitation {
    vacuum(x() ^ y())
}

/// The superfluid's inertia in the rest frame: a current to the momentum it carries, a reading
/// of space.
pub fn inertia(current: Current) -> Vector {
    t() | (current & time()).hodge()
}
