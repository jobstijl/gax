//! The antinorm (numga's `antinorm`, ADR-009), beyond law V of the law suites: numga's values
//! blade by blade, the ideal norm of PGA's points and directions, and the sizes it gives.

#![cfg(all(feature = "pga2d", feature = "pga3d", feature = "sta"))]

mod law_suite;

use gax::{Extrinsic, IdealNorm, Intrinsic, Kind};
use law_suite::{T, fresh, law, reset};

/// numga's `x.dot(x)` of a unit basis blade of PGA, extrinsic and intrinsic (read from numga
/// at `6e6dbaa4` by `docs/research/experiments/numga_antinorm.py`, every grade of `x+y+w0` and
/// `x+y+z+w0`): an extrinsic blade squares to one unless it holds the null vector, and an
/// intrinsic one, measured through its complement, exactly when it does.
fn projective(blade: &str) -> [f64; 2] {
    let null = f64::from(u8::from(blade.contains('0')));
    [1.0 - null, null]
}

/// The same of a blade of STA, `x+y+z+t-` with `t` gax's `e4`: an extrinsic blade squares to
/// minus one when it holds time, and an intrinsic one to the opposite, `I ~I = −1`.
fn spacetime(blade: &str) -> [f64; 2] {
    let square = if blade.contains('4') { -1.0 } else { 1.0 };
    [square, -square]
}

/// Each unit blade of each kind, in both orientations, against numga's table; and the
/// antinorm is the root of the square's absolute value, never NaN.
macro_rules! blades_follow_numga {
    ($algebra:ident, $table:ident: $($kind:ident),+) => {$(
        for i in 0..<gax::$algebra::$kind as Kind>::N {
            let blade = <gax::$algebra::$kind as Kind>::BLADES[i];
            let unit = |k: usize| f64::from(u8::from(k == i));
            let extrinsic = gax::$algebra::oriented::$kind::<(), f64, Extrinsic>::from_coeffs(
                core::array::from_fn(unit),
            );
            let intrinsic = extrinsic.with_orientation::<Intrinsic>();
            let [outside, inside] = $table(blade);
            let name = concat!(stringify!($algebra), "::", stringify!($kind));
            assert_eq!(extrinsic.antinorm_squared(), outside, "extrinsic {name} {blade}");
            assert_eq!(intrinsic.antinorm_squared(), inside, "intrinsic {name} {blade}");
            assert_eq!(extrinsic.antinorm(), outside.abs(), "extrinsic {name} {blade}");
            assert_eq!(intrinsic.antinorm(), inside.abs(), "intrinsic {name} {blade}");
        }
    )+};
}

#[test]
fn every_blade_has_numgas_antinorm() {
    blades_follow_numga!(pga2d, projective: Scalar, Line, Point, Direction, Pseudoscalar, Rotor,
        Translator, Motor, Flector, Multivector, OriginLine);
    blades_follow_numga!(pga3d, projective: Scalar, Plane, Line, Point, Direction, Pseudoscalar,
        Rotor, Translator, Motor, Flector, Multivector, Spin, Moment, OriginPlane, Tilt,
        TiltMoment);
    blades_follow_numga!(sta, spacetime: Scalar, Vector, Bivector, Trivector, Pseudoscalar,
        Phasor, Even, Odd, Multivector, ScreenSlice, Screen);
}

/// On PGA's intrinsic points and directions the antinorm is the ideal norm, exactly (as
/// polynomials in the coefficients): the bulk of a point, the length of a direction.
#[test]
fn the_antinorm_of_points_and_directions_is_the_ideal_norm() {
    reset();
    let p: gax::pga3d::Point<(), T> = fresh();
    let bulk = p.e032() * p.e032() + p.e013() * p.e013() + p.e021() * p.e021();
    law(p.antinorm_squared() == bulk, "pga3d point");
    law(
        p.antinorm_squared() == p.ideal_norm_squared(),
        "pga3d point",
    );
    law(p.antinorm_squared() == p.ideal_dot(p), "pga3d point");
    let d: gax::pga3d::Direction<(), T> = fresh();
    law(
        d.antinorm_squared() == IdealNorm::ideal_norm_squared(d),
        "pga3d direction",
    );
    law(
        d.antinorm_squared() == d.cast::<gax::pga3d::Point>().antinorm_squared(),
        "pga3d direction",
    );

    reset();
    let p: gax::pga2d::Point<(), T> = fresh();
    let bulk = p.e20() * p.e20() + p.e01() * p.e01();
    law(p.antinorm_squared() == bulk, "pga2d point");
    law(
        p.antinorm_squared() == p.ideal_norm_squared(),
        "pga2d point",
    );
    law(p.antinorm_squared() == p.ideal_dot(p), "pga2d point");
    let d: gax::pga2d::Direction<(), T> = fresh();
    law(
        d.antinorm_squared() == IdealNorm::ideal_norm_squared(d),
        "pga2d direction",
    );

    // And in numbers, with the root: `antinorm` is `ideal_norm`.
    let p = gax::pga3d::Point::<(), f64>::new(4.0, 6.0, 12.0, 2.0);
    assert_eq!((p.norm(), p.antinorm(), p.ideal_norm()), (2.0, 14.0, 14.0));
    let d = gax::pga3d::Point::<(), f64>::direction(2.0, 3.0, 6.0);
    assert_eq!((d.norm(), d.antinorm(), d.ideal_norm()), (0.0, 7.0, 7.0));
    let d = gax::pga2d::Direction::<(), f64>::new(3.0, 4.0);
    assert_eq!((d.antinorm(), d.ideal_norm()), (5.0, 5.0));
}

/// What the antinorm measures: of an extrinsic value its norm; of a joined line the size of its
/// moment, where the norm is the size of its direction; and in spacetime the one of the two
/// sizes that numga's `norm` or `antinorm` gives without a NaN.
#[test]
fn the_antinorm_measures_through_the_dual() {
    use gax::pga3d::{Plane, Point};
    let plane = Plane::<(), f64>::new(3.0, 0.0, 4.0, 9.0);
    assert_eq!((plane.norm(), plane.antinorm()), (5.0, 5.0));
    // The line through (0, 2, 0) along 3 x: its direction has length 3, and its moment about
    // the origin is the direction's length times the line's distance, 6.
    let line = Point::<(), f64>::xyz(0.0, 2.0, 0.0) & Point::xyz(3.0, 2.0, 0.0);
    assert_eq!((line.norm(), line.antinorm()), (3.0, 6.0));
    // The same line as a meet of planes is extrinsic: its antinorm is its norm.
    let meet = Plane::<(), f64>::new(0.0, 1.0, 0.0, -2.0) ^ Plane::new(0.0, 0.0, 3.0, 0.0);
    assert_eq!((meet.norm(), meet.antinorm()), (3.0, 3.0));

    // An intrinsic spacelike direction of spacetime: numga's `norm` is NaN and its `antinorm`
    // 5; gax's `norm` and `antinorm` are both 5, and the squares carry the signs.
    let x = gax::sta::intrinsic::Vector::<(), f64>::new(3.0, 0.0, 4.0, 0.0);
    assert_eq!((x.norm_squared(), x.antinorm_squared()), (25.0, -25.0));
    assert_eq!((x.norm(), x.antinorm()), (5.0, 5.0));
    let t = gax::sta::intrinsic::Vector::<(), f64>::new(0.0, 0.0, 0.0, 2.0);
    assert_eq!((t.norm_squared(), t.antinorm_squared()), (-4.0, 4.0));
}
