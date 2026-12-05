//! A standard algebra held by an algebra declared with `algebra!` (`subalgebra`, ADR-057): the
//! image of each kind in both orientations, and the laws of an inclusion on random values. The
//! generator proves the laws exactly on every pair of kinds while the macro expands; this
//! checks the code it writes into a declared module.

#![cfg(all(feature = "macros", feature = "vga2d", feature = "vga3d"))]
// `Multivector::from` of the full kind's own image is the identity in the tables below.
#![allow(clippy::useless_conversion)]

use gax::{ApproxEq, Extensor, Extrinsic, Intrinsic, vga3d};

gax::algebra! {
    algebra sphere "The algebra of the unit sphere, R(3,1): `x`, `y` and `z` square to one, `w` to minus one.";
    basis ex = 1, ey = 1, ez = 1, ew = -1;
    subalgebra vga3d as [ex, ey, ez];
    kind Scalar = [1];
    versor Vector = [ex, ey, ez, ew];
    kind Bivector = [eyz, ezx, exy, exw, eyw, ezw];
    kind Trivector = [eyzw, ezxw, exyw, exyz];
    kind Pseudoscalar = [exyzw];
    versor Rotor = [1, eyz, ezx, exy, exw, eyw, ezw, exyzw];
}

gax::algebra! {
    algebra r4 "Euclidean four-space, R(4,0): it holds `vga3d` and `vga2d` by their generators' own names.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1;
    subalgebra vga3d;
    subalgebra vga2d;
    kind Scalar = [1];
    versor Vector = [e1, e2, e3, e4];
    kind Bivector = [e23, e31, e12, e14, e24, e34];
    kind Trivector = [e234, e314, e124, e321];
    kind Pseudoscalar = [e1234];
    versor Rotor = [1, e23, e31, e12, e14, e24, e34, e1234];
    versor Odd = [e1, e2, e3, e4, e234, e314, e124, e321];
    part Space = [e1, e2, e3] "A vector of the space `e4 = 0`: the image of a `vga3d` vector.";
}

struct Rng(rand::rngs::StdRng);
impl Rng {
    fn value<M: Extensor<Slots = (), Coef = f64>>(&mut self) -> M {
        M::from_coeffs(<M::Kind as gax::Kind>::arr_from_fn(|_| {
            rand::Rng::random_range(&mut self.0, -1.0..1.0)
        }))
    }
}

/// Two values of the target that should be one (taken by value: both are temporaries).
#[allow(clippy::needless_pass_by_value)]
fn same<M: ApproxEq>(what: &str, lhs: M, rhs: M) {
    assert!(
        lhs.approx_eq(&rhs, 1e-12),
        "{what}: off by {:e}",
        lhs.max_abs_diff(&rhs)
    );
}

/// Per `vga3d` kind, the kind of its image as an extrinsic and as an intrinsic value: each
/// image is the image of the value as a full multivector (so the impls of the kinds agree),
/// `ι(x.dual()) == ι(x).dual()` for extrinsic `x` and `ι(y.undual()) == ι(y).undual()` for
/// intrinsic `y`.
macro_rules! images {
    ($test:ident, $m:ident: $($k:ident => $ext:ident, $int:ident;)+) => {
        #[test]
        fn $test() {
            type Full<O> = $m::oriented::Multivector<(), f64, O>;
            let mut rng = Rng(rand::SeedableRng::seed_from_u64(0x57b));
            $(
                let x: vga3d::oriented::$k<(), f64, Extrinsic> = rng.value();
                let image = $m::oriented::$ext::<(), f64, Extrinsic>::from_subalgebra(x);
                let full = vga3d::oriented::Multivector::from(x);
                assert!(
                    Full::<Extrinsic>::from(image).approx_eq(&full.include(), 0.0),
                    concat!(stringify!($k), ", extrinsic")
                );
                assert!(
                    Full::<Intrinsic>::from_subalgebra(full.dual())
                        .approx_eq(&Full::<Extrinsic>::from(image).dual(), 0.0),
                    concat!(stringify!($k), ": dual")
                );
                let y: vga3d::oriented::$k<(), f64, Intrinsic> = rng.value();
                let image = $m::oriented::$int::<(), f64, Intrinsic>::from_subalgebra(y);
                let full = vga3d::oriented::Multivector::from(y);
                assert!(
                    Full::<Intrinsic>::from(image).approx_eq(&full.include(), 0.0),
                    concat!(stringify!($k), ", intrinsic")
                );
                assert!(
                    Full::<Extrinsic>::from_subalgebra(full.undual())
                        .approx_eq(&Full::<Intrinsic>::from(image).undual(), 0.0),
                    concat!(stringify!($k), ": undual")
                );
            )+
        }
    };
}

images!(the_images_in_the_sphere_algebra, sphere:
    Scalar => Scalar, Vector;
    Vector => Vector, Bivector;
    Bivector => Bivector, Trivector;
    Pseudoscalar => Trivector, Pseudoscalar;
    Paravector => Multivector, Multivector;
    Rotor => Rotor, Multivector;
    Odd => Multivector, Rotor;
    Multivector => Multivector, Multivector;
    Horizontal => Vector, Bivector;
    Tilt => Bivector, Trivector;
);

// With an `Odd` kind and the part `Space` declared, the images that have them land there.
images!(the_images_in_four_space, r4:
    Scalar => Scalar, Vector;
    Vector => Space, Bivector;
    Bivector => Bivector, Trivector;
    Pseudoscalar => Trivector, Pseudoscalar;
    Paravector => Multivector, Multivector;
    Rotor => Rotor, Odd;
    Odd => Odd, Rotor;
    Multivector => Multivector, Multivector;
    Horizontal => Space, Bivector;
    Tilt => Bivector, Trivector;
);

/// The laws of ADR-057 on the full multivectors, whose images every kind's image was shown to
/// agree with above: every product of extrinsic values but the join; an extrinsic value's
/// `*`, `^`, `&` and `⌋` with an intrinsic value on its right; the join of intrinsic values.
/// The result takes the orientation ADR-051 gives the product.
macro_rules! laws {
    ($test:ident, $m:ident) => {
        #[test]
        fn $test() {
            type Src<O> = vga3d::oriented::Multivector<(), f64, O>;
            type Full<O> = $m::oriented::Multivector<(), f64, O>;
            let mut rng = Rng(rand::SeedableRng::seed_from_u64(0x1a45));
            let e = |x: Src<Extrinsic>| Full::<Extrinsic>::from_subalgebra(x);
            let i = |x: Src<Intrinsic>| Full::<Intrinsic>::from_subalgebra(x);
            for _ in 0..8 {
                let (a, b): (Src<Extrinsic>, Src<Extrinsic>) = (rng.value(), rng.value());
                same("gp", e(Src::from(a.gp(b))), Full::from(e(a).gp(e(b))));
                same(
                    "wedge",
                    e(Src::from(a.wedge(b))),
                    Full::from(e(a).wedge(e(b))),
                );
                same("lc", e(Src::from(a.lc(b))), Full::from(e(a).lc(e(b))));
                same("rc", e(Src::from(a.rc(b))), Full::from(e(a).rc(e(b))));
                same("dot", e(Src::from(a.dot(b))), Full::from(e(a).dot(e(b))));
                same(
                    "scalar product",
                    e(Src::from(a.scalar_product(b))),
                    Full::from(e(a).scalar_product(e(b))),
                );
                same(
                    "commutator",
                    e(Src::from(a.commutator(b))),
                    Full::from(e(a).commutator(e(b))),
                );
                same(
                    "anticommutator",
                    e(Src::from(a.anticommutator(b))),
                    Full::from(e(a).anticommutator(e(b))),
                );
                let (y, z): (Src<Intrinsic>, Src<Intrinsic>) = (rng.value(), rng.value());
                same(
                    "gp, intrinsic right",
                    i(Src::from(a.gp(y))),
                    Full::from(e(a).gp(i(y))),
                );
                same(
                    "wedge, intrinsic right",
                    i(Src::from(a.wedge(y))),
                    Full::from(e(a).wedge(i(y))),
                );
                same(
                    "lc, intrinsic right",
                    i(Src::from(a.lc(y))),
                    Full::from(e(a).lc(i(y))),
                );
                same(
                    "vee, intrinsic right",
                    e(Src::from(a.vee(y))),
                    Full::from(e(a).vee(i(y))),
                );
                same("join", i(Src::from(y.vee(z))), Full::from(i(y).vee(i(z))));
            }
        }
    };
}

laws!(the_laws_in_the_sphere_algebra, sphere);
laws!(the_laws_in_four_space, r4);

/// What the two ports wrote by coordinates: a vector of space is the vector with no `w`, by
/// the names listed, a rotor of space the rotor of the same planes, and its turn carries over.
#[test]
fn a_vector_of_space_in_the_sphere_algebra() {
    let v = vga3d::Vector::new(1.0, -2.0, 0.5);
    let image: sphere::Vector = v.include();
    assert_eq!(image, sphere::Vector::new(1.0, -2.0, 0.5, 0.0));
    let plane: sphere::Bivector = vga3d::Bivector::new(0.25, 3.0, -1.0).include();
    assert_eq!(plane, sphere::Bivector::new(0.25, 3.0, -1.0, 0.0, 0.0, 0.0));
    let turn = (vga3d::Bivector::new(0.3, -0.2, 0.6) * 0.5).exp();
    let rotor: sphere::Rotor = turn.into_inner().include();
    let turned: sphere::Vector = (turn >> v).include();
    assert!(turned.approx_eq(&(gax::Unit::new_unchecked(rotor) >> image), 1e-15));
    // A reflection, a versor of odd grade, on a passenger of either orientation (ADR-051).
    let mirror = vga3d::Vector::new(0.6, 0.0, 0.8);
    let unit = |m: vga3d::Vector| gax::Unit::new_unchecked(m);
    let mirrored: sphere::Vector = (unit(mirror) >> v).include();
    let in_sphere = gax::Unit::new_unchecked(sphere::Vector::from_subalgebra(mirror));
    assert!(mirrored.approx_eq(&(in_sphere >> image), 1e-15));
    let b = vga3d::intrinsic::Bivector::new(0.25, 3.0, -1.0);
    let carried: sphere::intrinsic::Trivector = (unit(mirror) >> b).include();
    assert!(carried.approx_eq(
        &(in_sphere >> b.include::<sphere::intrinsic::Trivector>()),
        1e-15
    ));
    // As a map: the inclusion with its slot kept.
    let lift = sphere::Vector::from_subalgebra(vga3d::Vector::slot());
    assert_eq!(lift.of(v), image);
}

/// Two standard algebras in one declared algebra, by their own names: a vector of the plane and
/// a vector of space with no third coordinate have one image.
#[test]
fn the_plane_and_space_in_four_space() {
    let image: r4::Space = vga3d::Vector::new(1.0, -2.0, 0.5).include();
    assert_eq!(
        r4::Vector::from(image),
        r4::Vector::new(1.0, -2.0, 0.5, 0.0)
    );
    let flat: r4::Space = gax::vga2d::Vector::new(1.0, -2.0).include();
    assert_eq!(flat, vga3d::Vector::new(1.0, -2.0, 0.0).include());
}
