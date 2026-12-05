//! numga's `surfaces/surface_curvature`: the curvature of quadric surfaces in PGA3D, the second
//! fundamental form against the first. A quadric is a polarity, a map `Plane <- Point`, and its
//! surface is where a point lies on its own polar plane, `p & Q(p) = 0`; that polar plane is the
//! tangent plane. Read on directions (ideal points) the same form is the Hessian, and the
//! principal curvatures are its eigenvalues on the tangent plane against the Euclidean metric.
//! The lines of curvature of a central quadric are where it meets its confocal quadrics, and the
//! members of that family through a point are the eigenvalues of one form, the dual quadric read
//! on directions less the point's own dyad. So every pixel of a ray-cast image finds its
//! Gaussian curvature (colour: red positive, blue negative) and its place in the net of
//! curvature lines with two small symmetric eigensolves. The animation turns an ellipsoid and a
//! hyperboloid of one sheet under the view.
//!
//! Directions are the slot kind of the forms: PGA3D's `Direction`, the ideal points, widened
//! into points where a form on points reads them. On directions the metric is definite, so
//! `eigh` applies as in numga's `eigvalsh(metric)`.

use gax::pga3d::{Direction, Motor, Plane, Point, Scalar};
use gax_numga_examples::measure::roots;
use gax_numga_examples::{
    Align, Anim, Camera, Canvas, Lens, Light, ORIGIN3, Point2, Rect, backdrop, caption, colormap,
    palette, run_with,
};

mod curvature {
    use super::*;

    /// A polarity: each point to its polar plane.
    pub type Quadric = Plane<(Point,)>;
    /// A form on directions.
    pub type Form = Scalar<(Direction, Direction)>;

    /// The open direction, as an ideal point.
    pub fn direction() -> Point<(Direction,)> {
        Direction::slot().cast::<Point>()
    }

    /// The metric on directions: the inner product of the planes they are normal to.
    pub fn metric() -> Form {
        let normal = Direction::slot().dual();
        normal.dot(normal)
    }

    /// A central quadric with one weight per axis, a sum of plane dyads less the plane at
    /// infinity's: `Σ wᵢ Aᵢ (Aᵢ & X) - e0 (e0 & X)`.
    pub fn central_quadric(weights: [f64; 3]) -> Quadric {
        let x = Point::slot();
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .map(|n| Plane::with_normal(Point::direction(n[0], n[1], n[2]), 0.0));
        let w = Plane::infinity();
        let dyads: Quadric = axes
            .iter()
            .zip(weights)
            .map(|(a, k)| (*a * (*a & x)).gp(k))
            .sum();
        dyads - w * (w & x)
    }

    /// Of three eigenvalues on directions, the two that are not the one nearest zero, in order.
    pub fn pair(values: [f64; 3]) -> [f64; 2] {
        let mut v = values;
        v.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        let (a, b) = (v[1], v[2]);
        [a.min(b), a.max(b)]
    }

    /// A quadric with what every pixel needs prepared: its form on points, and for the confocal
    /// family its centre and its shape on directions.
    #[derive(Clone, Copy, Debug)]
    pub struct Surface {
        pub q: Quadric,
        /// The form `Point & Q(Point)`.
        pub form: Scalar<(Point, Point)>,
        pub centre: Point,
        /// The poles of the planes through the centre normal to each direction, as the planes
        /// those poles are normal to.
        pub shape: Plane<(Direction,)>,
        pub metric: Form,
    }

    impl Surface {
        pub fn new(q: Quadric) -> Surface {
            let dual = q.inverse();
            let w = Plane::infinity();
            // The pole of the plane at infinity is the centre.
            let pole = dual.of(w);
            let centre = pole.gp(1.0 / (w & pole).s());
            let d = Direction::slot().dual();
            let through_centre = d - w * (d & centre);
            Surface {
                q,
                form: Point::slot() & q,
                centre,
                shape: dual.of(through_centre).dual(),
                metric: metric(),
            }
        }

        /// Where a ray first meets the surface, or `None` where it misses. The form bound to the
        /// ray in both slots is the quadratic `a t² + 2 b t + c` in the distance along it, whose
        /// nearest root ahead is the hit (the ray's origin where both lie behind).
        pub fn hit(&self, origin: Point, heading: Point) -> Option<Point> {
            let f = |x: Point, y: Point| self.form.of(x).of(y).s();
            let (a, b, c) = (f(heading, heading), f(heading, origin), f(origin, origin));
            let (mid, half) = roots(a, b, c)?;
            let t = [mid - half, mid + half]
                .into_iter()
                .filter(|t| *t > 0.0)
                .fold(f64::INFINITY, f64::min);
            let t = if t.is_finite() { t } else { 0.0 };
            Some((origin + heading.gp(t)).unitized())
        }

        /// The two principal curvatures at a point of the surface, in order; convex surfaces
        /// curve positively. The form `Point & Q(Point)` with the projector onto the tangent
        /// plane in both slots is the second fundamental form, up to the length of the gradient;
        /// its eigenvalues against the metric are the principal curvatures and the normal's 0.
        pub fn principal_curvatures(&self, p: Point) -> [f64; 2] {
            let tangent = self.q.of(p);
            // The normal: the tangent plane's dual, as a direction (its weight dropped), and
            // the length of the gradient.
            let normal = tangent.dual().cast::<Direction>();
            let length = tangent.dual().ideal_norm();
            // The projector of directions onto the tangent plane.
            let d = direction();
            let project = d - normal * (tangent & d).gp(1.0 / (tangent & normal).s());
            let second = self
                .form
                .of(project)
                .at::<1>()
                .of(project)
                .gp(-1.0 / length);
            pair(second.eigh(self.metric).0)
        }

        /// The parameters of the confocal quadrics through a point: the eigenvalues of the
        /// shape less the point's own dyad. One is the surface itself; the level sets of the
        /// other two are its lines of curvature.
        pub fn confocal_parameters(&self, p: Point) -> [f64; 2] {
            // The point's offset from the centre, a direction, as the plane it is normal to.
            let position = (p.unitized() - self.centre).dual();
            let through_point =
                Direction::slot() & (self.shape - position * (position & direction()));
            pair(through_point.eigh(self.metric).0)
        }
    }

    pub const SEMI_AXES: [f64; 3] = [3.0, 2.0, 1.2];

    /// The ellipsoid with semi-axes 3, 2 and 1.2.
    pub fn ellipsoid() -> Quadric {
        central_quadric(SEMI_AXES.map(|a| 1.0 / (a * a)))
    }

    /// The hyperboloid of one sheet `x² / 1.6² + y² - z² = 1`.
    pub fn hyperboloid() -> Quadric {
        central_quadric([1.0 / (1.6 * 1.6), 1.0, -1.0])
    }
}

use curvature::*;

/// What a pixel sees: the light on the surface, the principal curvatures and the confocal
/// parameters.
#[derive(Clone, Copy)]
struct Seen {
    light: f32,
    k: [f64; 2],
    t: [f64; 2],
}

/// Where the light comes from for a view along `heading`: from behind the viewer's right
/// shoulder, the heading reversed, turned 22 degrees about the vertical and raised.
fn lamp(heading: Point) -> Point {
    let back = Motor::rotation_about(Point::direction(0.0, 0.0, 1.0), -0.38) >> -heading;
    back + Point::direction(0.0, 0.0, 0.6 * heading.ideal_norm())
}

/// The surface as seen along the ray through the canvas point `q`, cut at `|z| < height`.
fn seen(surface: &Surface, cam: &Camera, q: Point2, height: f64) -> Option<Seen> {
    let f64p = |p: Point<(), f32>| p.map_coefs(f64::from);
    let (o, d) = cam.ray(q);
    let (o, d) = (f64p(o), f64p(d));
    let p = surface.hit(o, d)?;
    if p.to_euclidean()[2].abs() >= height {
        return None;
    }
    // Lit from behind the viewer's shoulder, both sides alike: the cosine between the tangent
    // plane and the plane facing the lamp.
    let tangent = surface.q.of(p).normalized();
    let facing = Plane::orthogonal_to(lamp(d)).normalized();
    Some(Seen {
        light: (0.4 + 0.6 * (tangent | facing).s().abs()) as f32,
        k: surface.principal_curvatures(p),
        t: surface.confocal_parameters(p),
    })
}

/// The range of each confocal parameter over a surface, from a dense sample of its points
/// (fixed, so that the level lines hold still while the view turns).
fn ranges(surface: &Surface, sample: impl Fn(f64, f64) -> Point) -> [[f64; 2]; 2] {
    let mut r = [[f64::MAX, f64::MIN]; 2];
    for i in 0..=60 {
        for j in 0..120 {
            let t = surface.confocal_parameters(sample(i as f64 / 60.0, j as f64 / 120.0));
            for f in 0..2 {
                r[f] = [r[f][0].min(t[f]), r[f][1].max(t[f])];
            }
        }
    }
    r
}

struct Scene {
    surfaces: [Surface; 2],
    ranges: [[[f64; 2]; 2]; 2],
}

/// The two surfaces, and the ranges of their confocal parameters.
fn scene() -> Scene {
    let (e, h) = (Surface::new(ellipsoid()), Surface::new(hyperboloid()));
    let tau = core::f64::consts::TAU;
    // Points of the unit sphere and of the unit hyperboloid `x² + y² - z² = 1`, turned
    // about z by the longitude `v`, then stretched along the axes.
    let turned =
        |v: f64, p: Point| Motor::rotation_about(Point::direction(0.0, 0.0, 1.0), v * tau) >> p;
    // The stretch by `k` along x, y and z, as a map on points (the weight kept).
    let stretch = |[a, b, c]: [f64; 3]| {
        Point::<(Point,)>::from_coeffs([
            [a, 0.0, 0.0, 0.0],
            [0.0, b, 0.0, 0.0],
            [0.0, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    };
    let (to_ellipsoid, to_hyperboloid) = (stretch(SEMI_AXES), stretch([1.6, 1.0, 1.0]));
    let on_ellipsoid = move |u: f64, v: f64| {
        let latitude =
            Motor::rotation_about(Point::direction(0.0, -1.0, 0.0), (u - 0.5) * tau / 2.0);
        to_ellipsoid.of(turned(v, latitude >> Point::xyz(1.0, 0.0, 0.0)))
    };
    let on_hyperboloid = move |u: f64, v: f64| {
        let s = (2.0 * u - 1.0) * 2f64.asinh();
        to_hyperboloid.of(turned(v, Point::xyz(s.cosh(), 0.0, s.sinh())))
    };
    Scene {
        ranges: [ranges(&e, on_ellipsoid), ranges(&h, on_hyperboloid)],
        surfaces: [e, h],
    }
}

const LEVELS: f64 = 14.0;

/// The colour at the canvas point `q`, where `look` sees the surface: Gaussian curvature, lit,
/// darkened on the level lines of the two confocal parameters (a fixed width on the canvas, from
/// the parameter's rate across a canvas unit).
fn shade(
    look: impl Fn(Point2) -> Option<Seen>,
    q: Point2,
    ranges: &[[f64; 2]; 2],
) -> Option<Light> {
    let s = look(q)?;
    // What is seen a canvas unit to each side.
    let step = |x: f32, y: f32| look(q + Point2::direction(x, y));
    let around = [
        step(-1.0, 0.0),
        step(1.0, 0.0),
        step(0.0, -1.0),
        step(0.0, 1.0),
    ];
    let gauss = (s.k[0] * s.k[1] / 1.2).clamp(-1.0, 1.0);
    let mut lit = (colormap::rdbu(0.5 + 0.5 * gauss as f32)).faded(s.light);
    // The level lines cover the surface in near black and dark red.
    let families = [
        Light::from_srgb(0.10, 0.10, 0.10, 1.0),
        Light::from_srgb(0.55, 0.08, 0.08, 1.0),
    ];
    for f in 0..2 {
        let spacing = (ranges[f][1] - ranges[f][0]) / LEVELS;
        let at = |k: usize| around[k].map(|s| s.t[f] / spacing);
        let v = s.t[f] / spacing;
        // Central differences, as numpy.gradient; no line where a neighbour is off the surface.
        let grad = |a: Option<f64>, b: Option<f64>| Some((b? - a?) * 0.5);
        let (Some(dx), Some(dy)) = (grad(at(0), at(1)), grad(at(2), at(3))) else {
            continue;
        };
        let rate = gax::pga2d::Point::direction(dx, dy).ideal_norm() + 1e-9;
        let cover = (1.0 - ((v - v.round()).abs() / rate - 0.5 * 1.2)).clamp(0.0, 1.0) as f32;
        lit = lit.mix_light(families[f], cover);
    }
    Some(lit)
}

const SECONDS: f32 = 16.0;

fn draw(c: &mut Canvas, scene: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let top = (screen.height() * 0.13).floor();
    let turn = core::f32::consts::TAU * t / SECONDS;
    let views = [(25f32, 3.4f32, f64::INFINITY), (18.0, 3.6, 2.0)];
    for (i, (elevation, extent, height)) in views.into_iter().enumerate() {
        let panel = Rect::new(0.0, top, screen.width(), screen.height()).column(i, 2);
        let cam = Camera::orbit(
            panel,
            ORIGIN3,
            10.0 * extent,
            (-60f32).to_radians() + turn,
            elevation.to_radians(),
            Lens::Parallel(extent),
        );
        c.clip(panel);
        let (surface, ranges) = (&scene.surfaces[i], scene.ranges[i]);
        c.shade(1, |q| shade(|q| seen(surface, &cam, q, height), q, &ranges));
        c.unclip();
        let label = ["ELLIPSOID", "HYPERBOLOID OF ONE SHEET"][i];
        let size = (screen.height() / 30.0).clamp(7.0, 12.0);
        let bottom_middle = panel.bottom_middle();
        let at = bottom_middle - Point2::direction(0.0, size * 0.8);
        c.text(label, at, size, palette::INK, Align::Center);
    }
    caption(
        c,
        "QUADRICS: GAUSSIAN CURVATURE, CURVATURE LINES",
        "PER PIXEL: TWO EIGENPROBLEMS ON DIRECTIONS (PGA3D)",
    );
}

fn main() {
    run_with(
        Anim::new("surface curvature", SECONDS)
            .size(480, 270)
            .scale(2),
        scene,
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::curvature::*;
    use gax::pga3d::{Motor, Point};

    /// The ellipsoid's four umbilics, where it curves equally in every direction: in the plane
    /// of its longest and shortest axes.
    #[allow(clippy::disallowed_methods)] // the umbilics' closed form, the reference checked against
    fn umbilics() -> [Point; 4] {
        let [a, b, c] = SEMI_AXES;
        let x = a * ((a * a - b * b) / (a * a - c * c)).sqrt();
        let z = c * ((b * b - c * c) / (a * a - c * c)).sqrt();
        [
            Point::xyz(x, 0.0, z),
            Point::xyz(-x, 0.0, z),
            Point::xyz(x, 0.0, -z),
            Point::xyz(-x, 0.0, -z),
        ]
    }

    /// The quadric conjugated by a motor: the same surface, moved.
    fn placed(q: Quadric, m: gax::Unit<Motor>) -> Quadric {
        m >> q.of(m << Point::slot())
    }

    fn rel(a: f64, b: f64, rtol: f64) -> bool {
        (a - b).abs() <= rtol * b.abs().max(1e-300)
    }

    const TOWARD: [[f64; 3]; 3] = [[10.0, 6.0, 4.0], [-7.0, 9.0, 3.0], [2.0, -8.0, -9.0]];

    /// Where rays toward the centre from a few points meet the surface.
    fn surface_points(s: &Surface) -> Vec<Point> {
        TOWARD
            .iter()
            .map(|t| {
                let from = Point::xyz(t[0], t[1], t[2]);
                s.hit(from, Point::origin() - from)
                    .expect("a ray toward the centre meets the surface")
            })
            .collect()
    }

    /// numga's scenario checks: at the tip of the long axis the principal curvatures are
    /// `a / b²` and `a / c²`; at the umbilics the two curvatures agree, and so do the two
    /// confocal parameters (the net of lines closes up there).
    #[test]
    fn tip_and_umbilics() {
        let s = Surface::new(ellipsoid());
        let [a, b, c] = SEMI_AXES;
        let tip = s.principal_curvatures(Point::xyz(a, 0.0, 0.0));
        assert!(
            rel(tip[0], a / (b * b), 1e-8) && rel(tip[1], a / (c * c), 1e-8),
            "{tip:?}"
        );
        for u in umbilics() {
            let k = s.principal_curvatures(u);
            assert!(rel(k[0], k[1], 1e-8), "{k:?}");
            let t = s.confocal_parameters(u);
            assert!(rel(t[0], t[1], 1e-6), "{t:?}");
        }
    }

    /// `K = 1 / (a b c)² / (x²/a⁴ + y²/b⁴ + z²/c⁴)²` on the ellipsoid with semi-axes a, b, c.
    #[test]
    fn gaussian_curvature_matches_the_ellipsoid_formula() {
        let s = Surface::new(ellipsoid());
        let [a, b, c] = SEMI_AXES;
        for p in surface_points(&s) {
            let k = s.principal_curvatures(p);
            let [x, y, z] = p.to_euclidean();
            let sum = x * x / a.powi(4) + y * y / b.powi(4) + z * z / c.powi(4);
            let expected = 1.0 / (a * b * c).powi(2) / (sum * sum);
            assert!(
                rel(k[0] * k[1], expected, 1e-6),
                "{} {expected}",
                k[0] * k[1]
            );
        }
    }

    /// Moving the quadric and its points by one motor changes neither the curvatures nor the
    /// confocal parameters: nothing refers to an origin.
    #[test]
    fn curvature_and_confocal_parameters_do_not_depend_on_placement() {
        let s = Surface::new(ellipsoid());
        let points = surface_points(&s);
        let m = Motor::rotation_about(Point::direction(0.6, 0.0, 0.8), 0.5)
            * Motor::translation(Point::direction(1.5, 0.0, -0.7));
        let moved = Surface::new(placed(ellipsoid(), m));
        for p in points {
            let q = m >> p;
            let (k, kq) = (s.principal_curvatures(p), moved.principal_curvatures(q));
            let (t, tq) = (s.confocal_parameters(p), moved.confocal_parameters(q));
            for i in 0..2 {
                assert!(rel(kq[i], k[i], 1e-6), "{k:?} {kq:?}");
                assert!(rel(tq[i], t[i], 1e-6), "{t:?} {tq:?}");
                // numga's since `6e6dbaa4`, tighter for parameters of the order of the squared
                // semi-axes.
                assert!((tq[i] - t[i]).abs() < 1e-6, "{t:?} {tq:?}");
            }
        }
    }

    /// The hit lies on the surface and on the ray, and a ray that passes by misses.
    #[test]
    fn rays_hit_the_surface() {
        let s = Surface::new(hyperboloid());
        let p = s
            .hit(Point::xyz(10.0, 0.3, 0.2), Point::direction(-1.0, 0.0, 0.0))
            .expect("the ray meets the hyperboloid");
        assert!(s.form.of(p).of(p).s().abs() < 1e-12);
        let [x, y, z] = p.to_euclidean();
        // On x² / 1.6² + y² - z² = 1 at y = 0.3, z = 0.2.
        #[allow(clippy::disallowed_methods)] // the reference it is checked against
        let expected = 1.6 * (1.0f64 + 0.2 * 0.2 - 0.3 * 0.3).sqrt();
        assert!((x - expected).abs() < 1e-12 && (y - 0.3).abs() < 1e-12 && (z - 0.2).abs() < 1e-12);
        let e = Surface::new(ellipsoid());
        assert!(
            e.hit(Point::xyz(10.0, 5.0, 0.0), Point::direction(-1.0, 0.0, 0.0))
                .is_none()
        );
    }

    #[test]
    fn a_frame_draws() {
        let scene = super::scene();
        let c = gax_numga_examples::app::frame(
            &gax_numga_examples::Anim::new("t", 1.0).size(160, 90),
            0.5,
            &mut |c, t| super::draw(c, &scene, t),
        );
        assert!(c.mean().luma() > 0.0);
    }
}
