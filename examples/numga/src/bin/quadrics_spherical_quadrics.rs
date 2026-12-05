//! numga's `quadrics/spherical_quadrics`: a spherical conic in `Cl(3)` (gax's `vga3d`), where the
//! planes through the origin are the vectors and the points of the sphere their poles, the
//! bivectors. A polarity `C` maps each point to its polar plane, and the conic is where a point
//! lies on its own polar, `P ∨ C(P) = 0`: a quadratic cone through the origin, cut by the sphere.
//! The curve is a spherical ellipse, the sum of its geodesic distances to two foci constant. Read
//! through planes instead, the same curve is the envelope of its tangent great circles, the
//! planes with `π ∨ Q(π) = 0` for the inverse `Q`, and the product of the sines of the foci's
//! distances to those circles is constant. The level sets of `P ∨ C(P)` are Poinsot's polhodes.
//! The animation turns the three views about the sphere while a point runs along the oval with
//! its two geodesics to the foci and its tangent great circle.
//!
//! The oval is solved from the polarity, as numga `6e6dbaa4` does (`conic_locus`): along each
//! meridian from the pole of the negative eigenvalue the form `P ∨ C(P)` is a quadratic in the
//! slope toward the equator, and the oval's point is its root. Up to `35797de` the unit (and
//! this port) wrote the oval by the coordinates of an ellipse in its parameter: the same curve,
//! its 200 samples at other places. The foci stay the points of the major meridian at the
//! height that spherical Pythagoras gives, where numga turns the pole by the arc cosine.

use gax::vga3d::{Bivector, Vector, intrinsic};
use gax_colour::Light;
use gax_numga_examples::scene3::panel3;
use gax_numga_examples::{
    Align, Anim, Camera, Canvas, Lens, Marker, ORIGIN3, Point2, Scene3, backdrop, caption,
    colormap, contour, palette, run,
};

mod conic {
    use super::*;
    use gax_numga_examples::measure;

    /// A point of the sphere: the pole of a plane, on `e23`, `e31`, `e12`, the poles of the
    /// planes x, y and z. It is the dual of the vector of its coordinates, which `undual`
    /// recovers, and so intrinsic (ADR-051).
    pub type P = intrinsic::Bivector;
    /// A plane through the origin: a great circle.
    pub type Plane = Vector;
    /// A polarity: a point to its polar plane.
    pub type Polarity = Vector<(intrinsic::Bivector,)>;
    /// A dual polarity: a plane to its pole.
    pub type DualPolarity = intrinsic::Bivector<(Vector,)>;
    pub type R = gax::Unit<gax::vga3d::Rotor>;

    /// The basis planes x, y and z.
    pub fn planes() -> [Plane; 3] {
        [
            Vector::new(1.0, 0.0, 0.0),
            Vector::new(0.0, 1.0, 0.0),
            Vector::new(0.0, 0.0, 1.0),
        ]
    }

    /// The polarity with the given eigenvalues on the basis planes: each plane paired with an
    /// open point, weighted.
    pub fn polarity(eigenvalues: [f64; 3]) -> Polarity {
        let p = P::slot();
        let [a, b, c] = planes();
        (a & p) * a.gp(eigenvalues[0])
            + (b & p) * b.gp(eigenvalues[1])
            + (c & p) * c.gp(eigenvalues[2])
    }

    /// The point at longitude `phi` and polar angle `theta`: the pole `e12` (the dual of z)
    /// turned toward x by the polar angle, then about z by the longitude.
    pub fn sphere(phi: f64, theta: f64) -> P {
        let turn =
            Bivector::new(0.0, 0.0, -phi / 2.0).exp() * Bivector::new(0.0, -theta / 2.0, 0.0).exp();
        turn >> Vector::new(0.0, 0.0, 1.0).dual()
    }

    /// The pole the oval lies about, of the plane z, whose eigenvalue is the negative one; and
    /// the point of the equator at an azimuth from the pole of x toward that of y.
    pub fn pole() -> P {
        planes()[2].dual()
    }
    pub fn equator(azimuth: f64) -> P {
        Bivector::new(0.0, 0.0, -azimuth / 2.0).exp() >> planes()[0].dual()
    }

    /// Where the meridian from the pole toward the point `toward` of the equator crosses the
    /// cone `P ∨ C(P) = 0` of a polarity, as a unit point: along `pole + toward * slope` the
    /// form is a quadratic in the slope, and the crossing on `toward`'s side is its greater
    /// root ([`measure::roots`]). (In principal axes the cross term vanishes, and the slope is
    /// numga's `sqrt(-C(pole, pole) / C(toward, toward))`.)
    pub fn crossing(c: Polarity, toward: P) -> P {
        let pole = pole();
        let form = |a: P, b: P| (a & c.of(b)).s();
        let (middle, half) =
            measure::roots(form(toward, toward), form(toward, pole), form(pole, pole))
                .expect("the meridian crosses the cone");
        (pole + toward * (middle + half)).normalized()
    }

    /// The quadratic cone `P ∨ C(P) = 0` of a polarity, as the point at `radius` along the
    /// line through the oval's point at `azimuth`.
    pub fn cone(c: Polarity, radius: f64, azimuth: f64) -> P {
        crossing(c, equator(azimuth)).gp(radius)
    }

    /// The turn from unit point `start` to unit point `end`, as the logarithm of the rotor
    /// `end / start`: that rotor turns `start` through twice their angle, so the logarithm's norm
    /// is the angle and half of it the turn.
    fn turn(start: P, end: P) -> Bivector {
        (end / start).unit().log()
    }

    /// The great-circle arc from `start` to `end`, at fraction `t` of its length: a fraction of
    /// the turn between them.
    pub fn geodesic(start: P, end: P, t: f64) -> P {
        turn(start, end).gp(t / 2.0).exp() >> start
    }

    /// The great circle of a plane, swept from a point on it by the rotation about the plane's
    /// pole, its dual. The angle of a turn about a point is a sense of turning, intrinsic as
    /// the pole is (numga's `Turn`, the scalar of flipped orientation), so their product is the
    /// turn's generator, extrinsic.
    pub fn great_circle(plane: Plane, through: P, angle: f64) -> P {
        let turn = intrinsic::Scalar::new(angle / 2.0);
        (plane.dual() * turn).exp() >> through
    }

    /// The spherical distance between unit points: the angle of the turn between them.
    pub fn distance(a: P, b: P) -> f64 {
        turn(a, b).norm()
    }

    /// The conic in the world: its forms, its points, its foci and its tangent great circles.
    pub struct Conic {
        pub principal: Polarity,
        pub rotor: R,
        pub c: Polarity,
        pub q: DualPolarity,
        pub curve: Vec<P>,
        pub foci: [P; 2],
        pub theta_a: f64,
        pub tangents: Vec<Plane>,
    }

    /// In principal axes both the polarity `C` and the dual polarity `Q` are diagonal, and one
    /// rotor moves either by the same sandwich. Points along the oval at `n` azimuths (the last
    /// closing the loop on the first), its foci on the major axis, and its semi-major arc.
    pub fn spherical_conic(n: usize) -> Conic {
        let eigenvalues = [1.0, 0.4, -0.8];
        let rotor = Bivector::new(0.15, 0.0, 0.25).exp();
        let principal = polarity(eigenvalues);
        let c = rotor >> principal.of(rotor << P::slot());
        let q = rotor >> principal.solve(rotor << Vector::slot());
        // The oval's vertices toward the poles of x and y, the minor and the major; the
        // semi-major arc is the major one's angle from the pole.
        let [x, y, z] = planes();
        let [minor, major] = [x, y].map(|axis| crossing(principal, axis.dual()).undual());
        let theta_a = z.angle_between(major);
        // Spherical Pythagoras: the focal arc's cosine is the ratio of the semi-axes' cosines,
        // their heights over the equator. The foci are the points of the major meridian at that
        // height: there the meridian meets the sphere where `reach² + height² - 1 = 0`, at the
        // two roots, the one toward +y first.
        let height = (z | major).s() / (z | minor).s();
        let (_, reach) = measure::roots(1.0, 0.0, height * height - 1.0).expect("a real height");
        let foci = [reach, -reach].map(|reach| z.gp(height) + y.gp(reach));
        let curve: Vec<P> = (0..n)
            .map(|k| {
                let azimuth = core::f64::consts::TAU * k as f64 / (n - 1) as f64;
                rotor >> cone(principal, 1.0, azimuth)
            })
            .collect();
        let foci = foci.map(|f| rotor >> f.dual());
        // The polar plane of a point of the oval is its tangent great circle.
        let tangents = curve.iter().map(|p| c.of(*p).normalized()).collect();
        Conic {
            principal,
            rotor,
            c,
            q,
            curve,
            foci,
            theta_a,
            tangents,
        }
    }

    impl Conic {
        /// The potential `P ∨ C(P)` at a point.
        pub fn potential(&self, p: P) -> f64 {
            (p & self.c.of(p)).s()
        }

        /// The dual focal product at a tangent plane: the sines of the foci's distances to the
        /// great circle, multiplied.
        pub fn dual_product(&self, tangent: Plane) -> f64 {
            (self.foci[0] & tangent).s().abs() * (self.foci[1] & tangent).s().abs()
        }
    }
}

use conic::*;

const SECONDS: f32 = 12.0;

/// Where a point of the sphere is drawn: the origin plus the vector whose dual it is.
fn drawn(p: P) -> gax::pga3d::Point {
    gax::pga3d::Point::from_vector(p.undual())
}

/// The oval's gold.
fn gold() -> Light {
    Light::from_srgb(1.0, 0.8, 0.1, 1.7)
}

/// The sphere over the unit square of longitude and polar angle.
fn grid(u: f32, v: f32) -> P {
    sphere(
        f64::from(u) * std::f64::consts::TAU,
        f64::from(v) * std::f64::consts::PI,
    )
}

/// The same at a point of the unit square, where the level lines are found.
fn at(uv: Point2) -> P {
    let [u, v] = uv.to_euclidean();
    grid(u, v)
}

/// The point form: the potential on the sphere (coloured over its range `lo..hi`), the oval,
/// its antipodal loop, the foci, and the geodesics from the running point to both foci.
fn draw_points(
    s: &mut Scene3,
    conic: &Conic,
    oval: &[gax::pga3d::Point],
    sample: P,
    (lo, hi): (f64, f64),
) {
    let pot = |u: f32, v: f32| conic.potential(grid(u, v));
    let on_sphere = |u: f32, v: f32| drawn(grid(u, v));
    s.surface(
        on_sphere,
        36,
        18,
        |u, v| (colormap::coolwarm(((pot(u, v) - lo) / (hi - lo)) as f32)).faded(0.45),
        0.45,
        None,
    );
    s.polyline(oval, 3.0, gold());
    let anti: Vec<_> = conic.curve.iter().map(|p| drawn(-*p)).collect();
    s.polyline(&anti, 1.5, gold().faded(0.6));
    for (f, colour) in conic.foci.iter().zip([palette::GREEN, palette::SKY]) {
        s.dot(drawn(*f), Marker::Dot, 9.0, palette::RED);
        let arc: Vec<_> = (0..=30)
            .map(|j| drawn(geodesic(*f, sample, j as f64 / 30.0)))
            .collect();
        s.polyline(&arc, 2.2, colour);
    }
    s.dot(drawn(sample), Marker::Ring, 11.0, palette::INK);
}

/// The plane form: the envelope of sixteen tangent great circles, the one at the running point
/// `k` of the oval bright with its normal, and the dual conic.
fn draw_planes(s: &mut Scene3, conic: &Conic, oval: &[gax::pga3d::Point], k: usize) {
    let tau = core::f32::consts::TAU;
    let sample = conic.curve[k];
    s.sphere_wire(ORIGIN3, 1.0, 16, palette::GRID.faded(0.25));
    s.polyline(oval, 3.0, gold());
    // The great circle of a tangent plane, through its point of the oval.
    let circle = |idx: usize| -> Vec<_> {
        (0..=90)
            .map(|a| {
                let angle = tau as f64 * a as f64 / 90.0;
                drawn(great_circle(conic.tangents[idx], conic.curve[idx], angle))
            })
            .collect()
    };
    for j in 0..16 {
        let colour = colormap::inferno(0.2 + 0.7 * j as f32 / 15.0);
        s.polyline(&circle(j * 199 / 15), 1.0, colour.faded(0.45));
    }
    s.polyline(&circle(k), 2.4, palette::INK);
    // The tangent plane's normal: the plane itself, a vector.
    s.arrow(
        drawn(sample),
        conic.tangents[k].gp(0.4),
        1.6,
        7.0,
        palette::INK,
    );
    // The dual conic: the normals of the planes with `π ∨ Q(π) = 0`, a level line of the dual
    // form over the sphere of unit normals (each the plane whose pole is that point of the
    // sphere).
    let dual = |uv: Point2| {
        let plane = at(uv).undual();
        (plane & conic.q.of(plane)).s() as f32
    };
    for [a, b] in contour::of_fn(dual, [0.0, 1.0], [0.0, 1.0], 120, 0.0) {
        s.seg(drawn(at(a)), drawn(at(b)), 2.0, palette::PURPLE);
    }
    s.dot(drawn(sample), Marker::Ring, 11.0, palette::INK);
}

/// The cone through the oval, and the polhodes: level lines of the potential, at fractions of
/// its range `lo..hi`.
fn draw_cone(s: &mut Scene3, conic: &Conic, oval: &[gax::pga3d::Point], (lo, hi): (f64, f64)) {
    s.sphere_wire(ORIGIN3, 1.0, 16, palette::GRID.faded(0.25));
    let principal = conic.principal;
    let rotor = conic.rotor;
    s.surface(
        |u, v| {
            let r = 0.1 + 1.15 * f64::from(u);
            drawn(rotor >> cone(principal, r, f64::from(v) * std::f64::consts::TAU))
        },
        12,
        40,
        |_, _| Light::from_srgb(0.94, 0.9, 0.55, 0.4),
        0.3,
        None,
    );
    s.polyline(oval, 3.0, gold());
    let salmon = Light::from_srgb(0.98, 0.5, 0.45, 1.6);
    for (j, fraction) in [0.7, 0.4667, 0.2333].iter().enumerate() {
        for (level, colour) in [
            (lo * fraction, salmon),
            (hi * (0.7 - 0.2333 * j as f64), palette::SKY),
        ] {
            let potential = |uv| conic.potential(at(uv)) as f32;
            let segs = contour::of_fn(potential, [0.0, 1.0], [0.0, 1.0], 90, level as f32);
            for [a, b] in segs {
                s.seg(drawn(at(a)), drawn(at(b)), 1.4, colour.faded(0.85));
            }
        }
    }
}

fn draw(c: &mut Canvas, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let conic = spherical_conic(200);
    let tau = core::f32::consts::TAU;
    let azimuth = 0.6 + tau * t / SECONDS;
    // The panels, side by side under the caption.
    let panels = screen.inset(0.0, screen.height() * 0.12, 0.0, 0.0);
    let titles = [
        "POINTS: D1 + D2 CONSTANT",
        "PLANES: TANGENT GREAT CIRCLES",
        "THE CONE AND THE POLHODES",
    ];
    // The point running along the oval.
    let k = ((t / SECONDS * 2.0).fract() * 199.0) as usize;
    let sample = conic.curve[k];
    let oval: Vec<_> = conic.curve.iter().map(|p| drawn(*p)).collect();
    // The potential's range over the sphere, for its colours and its level lines.
    let pot = |u: f32, v: f32| conic.potential(grid(u, v));
    let range = (0..=60)
        .flat_map(|i| (0..=30).map(move |j| pot(i as f32 / 60.0, j as f32 / 30.0)))
        .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
    for (i, title) in titles.iter().enumerate() {
        let rect = panels.column(i, 3);
        let cam = Camera::orbit(rect, ORIGIN3, 6.0, azimuth, 0.45, Lens::Parallel(1.45));
        panel3(c, rect, cam, |s| match i {
            0 => draw_points(s, &conic, &oval, sample, range),
            1 => draw_planes(s, &conic, &oval, k),
            _ => draw_cone(s, &conic, &oval, range),
        });
        // Sized to fit the panel's width, in its top left corner.
        let size = (rect.width() / 35.0).min(13.0);
        let corner = rect.lo + Point2::direction(size, size * 1.6);
        c.text(title, corner, size, palette::INK, Align::Left);
    }
    let d = distance(sample, conic.foci[0]) + distance(sample, conic.foci[1]);
    caption(
        c,
        "SPHERICAL QUADRICS: A CONE CUT BY THE SPHERE",
        &format!(
            "P V C(P) = 0: D1 + D2 = {d:.4}, 2 THETA_A = {:.4}, SIN PRODUCT {:.4}",
            2.0 * conic.theta_a,
            conic.dual_product(conic.tangents[k])
        ),
    );
}

fn main() {
    run(
        Anim::new("spherical quadrics", SECONDS).size(960, 540),
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::conic::*;
    use gax::ApproxEq;
    use gax::vga3d::Vector;
    use gax_numga_examples::fixture::Fixture;

    /// A point of the sphere is the dual of the vector of its coordinates.
    #[test]
    fn points_are_duals_of_their_coordinates() {
        let p: P = Vector::new(0.36, 0.48, 0.8).dual();
        assert_eq!(p.c, [0.36, 0.48, 0.8]);
        assert_eq!(p.undual(), Vector::new(0.36, 0.48, 0.8));
    }

    /// The polarity maps each basis point to its polar basis plane, scaled by its eigenvalue.
    #[test]
    fn polarity_is_diagonal_on_the_basis() {
        let eigenvalues = [1.0, 0.4, -0.8];
        let c = polarity(eigenvalues);
        for i in 0..3 {
            let mut e = [0.0; 3];
            e[i] = 1.0;
            for (j, plane) in planes().iter().enumerate() {
                let g = (c.of(P::from_coeffs(e)) | *plane).s();
                let want = if i == j { eigenvalues[i] } else { 0.0 };
                assert!((g - want).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn geodesics_and_great_circles_stay_on_the_sphere() {
        let (a, b) = (
            Vector::new(1.0, 0.0, 0.0).dual(),
            Vector::new(0.0, 0.6, 0.8).dual(),
        );
        for k in 0..7 {
            let p = geodesic(a, b, k as f64 / 6.0);
            assert!((-(p | p).s() - 1.0).abs() < 1e-12);
        }
        assert!((-(geodesic(a, b, 1.0) | b).s() - 1.0).abs() < 1e-12);
        let plane = planes()[2];
        for k in 0..9 {
            let p = great_circle(plane, a, core::f64::consts::TAU * k as f64 / 8.0);
            assert!((p & plane).s().abs() < 1e-12);
        }
    }

    /// The longitude-latitude grid, built by rotors as numga's, is the usual parametrization.
    #[test]
    #[allow(clippy::disallowed_methods)] // the reference it is checked against
    fn the_sphere_grid_is_spherical_coordinates() {
        for (phi, theta) in [(0.3f64, 0.7f64), (2.0, 1.2), (4.0, 2.9)] {
            let want = Vector::new(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            );
            assert!(sphere(phi, theta).undual().max_abs_diff(&want) < 1e-14);
        }
    }

    /// The oval against numga's: its points at six of the 200 azimuths (the marked one, the
    /// 25th, among them), the foci, the semi-major arc and the dual focal product.
    #[test]
    fn the_oval_is_numgas() {
        let fixture = Fixture::parse(include_str!("../../fixtures/numga_spherical_quadrics.txt"));
        let conic = spherical_conic(200);
        let near = |p: P, [x, y, z]: [f64; 3]| p.undual().max_abs_diff(&Vector::new(x, y, z));
        let indices = fixture.numbers("indices");
        assert_eq!(indices.len(), 6);
        for (k, want) in indices.iter().zip(fixture.rows::<3>("oval")) {
            // numga's exponential is good to a few 1e-12.
            assert!(near(conic.curve[*k as usize], want) < 1e-11);
        }
        for (focus, want) in conic.foci.iter().zip(fixture.rows::<3>("foci")) {
            assert!(near(*focus, want) < 1e-11);
        }
        assert!((conic.theta_a - fixture.numbers("semi_major")[0]).abs() < 1e-14);
        let product = conic.dual_product(conic.tangents[25]);
        assert!((product - fixture.numbers("dual_product")[0]).abs() < 1e-14);
    }

    /// Off principal axes the meridian's quadratic has its cross term, and the crossing still
    /// lies on the cone: the conic's own polarity, turned, about the pole of z.
    #[test]
    fn a_meridian_crosses_a_turned_cone_on_the_cone() {
        let conic = spherical_conic(2);
        for k in 0..12 {
            let p = crossing(conic.c, equator(core::f64::consts::TAU * k as f64 / 12.0));
            assert!((p & conic.c.of(p)).s().abs() < 1e-14);
            assert!((-(p | p).s() - 1.0).abs() < 1e-14);
            // On the side of the pole of z.
            assert!((planes()[2] & p).s() > 0.0);
        }
    }

    /// The scenario's checks: the oval lies on its cone, the focal sum is twice the semi-major
    /// arc, the tangent planes lie on the dual conic, and the dual focal product is constant.
    /// The foci agree with numga's.
    #[test]
    fn the_spherical_conic_and_its_focal_properties() {
        let conic = spherical_conic(200);
        let product = conic.dual_product(conic.tangents[0]);
        for (p, t) in conic.curve.iter().zip(&conic.tangents) {
            assert!(conic.potential(*p).abs() < 1e-13);
            let sum = distance(*p, conic.foci[0]) + distance(*p, conic.foci[1]);
            assert!((sum - 2.0 * conic.theta_a).abs() < 1e-11);
            assert!((*t & conic.q.of(*t)).s().abs() < 1e-12);
            assert!((conic.dual_product(*t) - product).abs() < 1e-14);
        }
        assert!((conic.theta_a - 0.9553166181245093).abs() < 1e-14);
        assert!((product - 0.26666666666523).abs() < 1e-11);
        let numga = [
            Vector::new(0.35507764519436, 0.747383015023582, 0.561550082122781),
            Vector::new(-0.242143096584461, -0.308517190674206, 0.919882527190074),
        ];
        for (f, want) in conic.foci.iter().zip(numga) {
            assert!(f.undual().max_abs_diff(&want) < 1e-10);
        }
        // The rotor is numga's: it carries the pole e12 to the same place. (numga's exponential
        // is good to a few 1e-12, so these compare to 1e-10.)
        let moved = conic.rotor >> Vector::new(0.0, 0.0, 1.0).dual();
        let numga = Vector::new(0.072898937662932, 0.283286671487454, 0.956260637399548);
        assert!(moved.undual().max_abs_diff(&numga) < 1e-10);
    }

    #[test]
    fn a_frame_draws() {
        let mut draw = super::draw;
        let c = gax_numga_examples::app::frame(
            &gax_numga_examples::Anim::new("t", 1.0).size(480, 270),
            0.5,
            &mut draw,
        );
        assert!(c.mean().luma() > 0.0);
    }
}
