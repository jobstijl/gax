//! numga's `quadrics/quadrics`: an ellipsoid as a dual quadric in PGA3D, a linear map from
//! planes to points. It sends each tangent plane to its contact point; its inverse sends the
//! contact point back to the tangent plane (the polar reciprocity), and the plane at infinity to
//! the centre. Moving the ellipsoid by a motor moves the map: pull the plane into the body frame,
//! apply the body map, push the point back out, `M >> Q(M << plane)`. The animation sweeps the
//! tangent plane's normal around the ellipsoid in its body frame (left) and carries the
//! ellipsoid along a screw motion in the world (right); the world map's contact point and the
//! moved body contact point stay one point.

use gax::IdealNorm;
use gax::pga3d::{Motor, Plane, Point};

use gax_numga_examples::signal::{haversine, wave};
use gax_numga_examples::{
    Align, Anim, Camera, Canvas, Lens, Marker, Point2, Rect, Scene3, backdrop, caption, palette,
    run,
};

mod quadrics {
    use gax::pga3d::{Motor, Plane, Point};
    use gax_numga_examples::measure;
    use gax_numga_examples::signal::wave;

    /// A dual quadric: planes to points.
    pub type DualQuadric = Point<(Plane,)>;
    pub type M = gax::Unit<Motor>;

    /// The ellipsoid with the given semi-axes (ideal points) about `centre`: the dyads of the
    /// semi-axes give the shape, and subtracting the centre's dyad closes the envelope of
    /// tangent planes.
    pub fn ellipsoid(semi_axes: &[Point], centre: Point) -> DualQuadric {
        let dyad = |p: Point| p * (Plane::slot() & p);
        let axes: DualQuadric = semi_axes.iter().map(|a| dyad(*a)).sum();
        axes - dyad(centre)
    }

    /// The ellipsoid's tangent plane facing `normal` (its offset is ignored): through the
    /// centre with that normal, then shifted until it contains its own pole.
    pub fn support_plane(quadric: DualQuadric, normal: Plane) -> Plane {
        let inf = Plane::infinity();
        let normal = normal.normalized();
        // The pole of the plane at infinity: the centre.
        let centre = quadric.of(inf);
        let through_centre = normal - inf * ((normal & centre).s() / (inf & centre).s());
        // Shift until `tangent ∨ quadric(tangent) == 0`: on `through_centre - ∞ t` the form is
        // `(∞ ∨ centre) t² + through_centre ∨ quadric(through_centre)`, with no cross term since
        // the plane holds the centre. Its roots lie either side of zero ([`measure::roots`]),
        // and the distance is half theirs, whatever the quadric's scale.
        let radius = measure::roots(
            (inf & centre).s(),
            0.0,
            (through_centre & quadric.of(through_centre)).s(),
        )
        .map_or(f64::NAN, |(_, half)| half);
        through_centre - inf * radius
    }

    /// The ellipsoid with semi-axes 3, 2 and 1 along x, y and z, centred at the origin.
    pub fn rest_ellipsoid() -> DualQuadric {
        ellipsoid(
            &[
                Point::direction(3.0, 0.0, 0.0),
                Point::direction(0.0, 2.0, 0.0),
                Point::direction(0.0, 0.0, 1.0),
            ],
            Point::origin(),
        )
    }

    /// numga's motor `exp(0.5 xw + yw + 1.5 zw) exp(-π/12 xy)`: the translation by `(1, 2, 3)`
    /// after a turn of `π/6` about z.
    pub fn transport_motor() -> M {
        Motor::translation(Point::direction(1.0, 2.0, 3.0))
            * Motor::rotation_about(
                Point::direction(0.0, 0.0, 1.0),
                core::f64::consts::FRAC_PI_6,
            )
    }

    /// The tangent's normal: `(1, 2, 3)` swept around by the phase `t` (radians).
    pub fn normal(t: f64) -> Plane {
        let turn = Motor::rotation_about(Point::direction(0.0, 0.0, 1.0), t)
            * Motor::rotation_about(Point::direction(1.0, 0.0, 0.0), 0.6 * wave(2.0 * t));
        turn >> Plane::new(1.0, 2.0, 3.0, 0.0)
    }

    /// Tangent, contact and the plane recovered from the contact by the inverse map.
    pub fn reciprocity(quadric: DualQuadric, normal: Plane) -> (Plane, Point, Plane) {
        let tangent = support_plane(quadric, normal);
        let contact = quadric.of(tangent);
        (tangent, contact, quadric.solve(contact))
    }

    /// The body moved by `m`: the world map, the world tangent and contact from it, and the
    /// moved body contact.
    pub fn transport(m: M, normal: Plane) -> (DualQuadric, Plane, Point, Point) {
        let local = rest_ellipsoid();
        let tangent = support_plane(local, normal);
        let contact = local.of(tangent);
        // Pull the input plane into the body frame; push the output point into the world.
        let world = m >> local.of(m << Plane::slot());
        let world_tangent = m >> tangent;
        (world, world_tangent, world.of(world_tangent), m >> contact)
    }

    /// The ellipsoid sampled by sweeping the support normal over a sphere: `rows + 1` parallels
    /// of `cols + 1` contact points. The normal is the plane z turned toward x by the polar
    /// angle, then about z by the longitude.
    pub fn surface(quadric: DualQuadric, rows: usize, cols: usize) -> Vec<Vec<Point>> {
        let pole = Plane::new(0.0, 0.0, 1.0, 0.0);
        (0..=rows)
            .map(|i| {
                let polar = core::f64::consts::PI * i as f64 / rows as f64;
                let tilt = Motor::rotation_about(Point::direction(0.0, 1.0, 0.0), polar);
                (0..=cols)
                    .map(|j| {
                        let longitude = core::f64::consts::TAU * j as f64 / cols as f64;
                        let n = (Motor::rotation_about(Point::direction(0.0, 0.0, 1.0), longitude)
                            * tilt)
                            >> pole;
                        quadric.of(support_plane(quadric, n))
                    })
                    .collect()
            })
            .collect()
    }
}

use quadrics::*;

/// One panel: the ellipsoid's wireframe, its centre, the tangent patch and the contact point.
fn panel(
    c: &mut Canvas,
    cam: Camera,
    quadric: DualQuadric,
    tangent: Plane,
    contact: Point,
    ghost: Option<DualQuadric>,
    moved: Option<Point>,
) {
    let mut s = Scene3::new(cam);
    if let Some(g) = ghost {
        for row in surface(g, 12, 32) {
            s.polyline(&row, 1.0, palette::GRID.faded(0.6));
        }
    }
    let rows = surface(quadric, 16, 48);
    for row in &rows {
        s.polyline(row, 1.0, palette::SKY.faded(0.4));
    }
    for j in (0..rows[0].len()).step_by(3) {
        let meridian: Vec<Point> = rows.iter().map(|r| r[j]).collect();
        s.polyline(&meridian, 1.0, palette::SKY.faded(0.4));
    }
    s.dot(
        quadric.of(Plane::infinity()),
        Marker::Dot,
        9.0,
        palette::SKY,
    );
    // A square of the tangent plane about the contact point: a square of the plane z = 0,
    // turned from z to the tangent's normal and carried to the contact point.
    let normal = tangent.normal().with_ideal_norm(1.0);
    let frame = Motor::between(Point::origin(), contact)
        * Motor::rotation_between(Point::direction(0.0, 0.0, 1.0), normal);
    let corner = |u: f64, v: f64| frame >> Point::xyz(1.3 * u, 1.3 * v, 0.0);
    s.quad(
        corner(-1.0, -1.0),
        corner(1.0, -1.0),
        corner(1.0, 1.0),
        corner(-1.0, 1.0),
        palette::RED,
        0.35,
    );
    s.arrow(contact, normal.gp(1.2), 2.0, 9.0, palette::ORANGE);
    s.dot(contact, Marker::Dot, 11.0, palette::RED);
    if let Some(m) = moved {
        s.dot(m, Marker::Ring, 20.0, palette::YELLOW);
    }
    s.draw(c);
}

fn draw(c: &mut Canvas, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let phase = f64::from(t) / 12.0 * core::f64::consts::TAU;
    let azimuth = 0.66 + 0.35 * (wave(phase) as f32);
    let half = (w / 2.0).floor();
    let normal = normal(phase);

    // The body frame, on the left.
    let mut left = c.sub(Rect::new(0.0, 0.0, half, h));
    backdrop(&mut left);
    let cam = Camera::orbit(
        left.rect(),
        Point::xyz(0.0, 0.0, 0.8),
        12.5,
        azimuth,
        0.4,
        Lens::Perspective(0.6),
    );
    let (tangent, contact, _) = reciprocity(rest_ellipsoid(), normal);
    panel(
        &mut left,
        cam,
        rest_ellipsoid(),
        tangent,
        contact,
        None,
        None,
    );
    c.blit(&left, screen.lo);

    // The world frame, on the right: the screw from the identity to numga's motor and back.
    let s = haversine(phase);
    let m = Motor::interpolate(
        Motor::translation(Point::direction(0.0, 0.0, 0.0)),
        transport_motor(),
        s,
    );
    let (world, world_tangent, world_contact, moved) = transport(m, normal);
    let mut right = c.sub(Rect::new(half, 0.0, w, h));
    backdrop(&mut right);
    let cam = Camera::orbit(
        right.rect(),
        Point::xyz(0.5, 1.0, 2.4),
        17.0,
        azimuth,
        0.4,
        Lens::Perspective(0.6),
    );
    panel(
        &mut right,
        cam,
        world,
        world_tangent,
        world_contact,
        Some(rest_ellipsoid()),
        Some(moved),
    );
    c.blit(&right, Point2::xy(half, 0.0));
    let (up, down) = (Point2::direction(0.0, -1.0), Point2::direction(0.0, 1.0));
    let (body_side, world_side) = (screen.column(0, 2), screen.column(1, 2));
    // The divide between the panels, from under the caption to just above the bottom.
    let divide = world_side.lo;
    c.line(
        divide + down.gp(60.0),
        world_side.bottom_left() + up.gp(20.0),
        1.0,
        palette::GRID,
    );

    let label = |c: &mut Canvas, side: Rect, s: &str| {
        let at = side.bottom_middle() + up.gp(18.0);
        c.text(s, at, 11.0, palette::INK, Align::Center);
    };
    label(c, body_side, "BODY FRAME: TANGENT -> CONTACT -> TANGENT");
    label(c, world_side, "WORLD FRAME: M >> Q(M << PLANE)");
    let key = [
        ("CENTRE Q(INFINITY)", palette::SKY),
        ("CONTACT Q(TANGENT)", palette::RED),
        ("M >> CONTACT", palette::YELLOW),
    ];
    // The key, in the bottom right corner: a dot and its name per row.
    for (i, (s, col)) in key.iter().enumerate() {
        let row = screen.hi + Point2::direction(-230.0, -100.0 + 18.0 * i as f32);
        c.disk(row + up.gp(4.0), 4.0, *col);
        let name = row + Point2::direction(10.0, 0.0);
        c.text(
            s,
            name,
            11.0,
            palette::INK.mix_light(*col, 0.3),
            Align::Left,
        );
    }
    caption(
        c,
        "AN ELLIPSOID AS A MAP FROM PLANES TO POINTS",
        "Q = SUM A (PLANE & A) - C (PLANE & C) IN PGA3D, MOVED BY A MOTOR",
    );
}

fn main() {
    run(Anim::new("quadrics", 12.0).size(960, 540), draw);
}

#[cfg(test)]
mod tests {
    use super::quadrics::*;
    use gax::ApproxEq;
    use gax::pga3d::{Line, Motor, Plane, Point};

    /// The motor is numga's product of exponentials (`xw = e1 e0 = -e01`; numga's `xy` is
    /// gax's `e12`).
    #[test]
    fn the_transport_motor_is_numga_s() {
        let numga = Line::from_coeffs([0.0, 0.0, 0.0, -0.5, -1.0, -1.5]).exp()
            * Line::from_coeffs([0.0, 0.0, -core::f64::consts::PI / 12.0, 0.0, 0.0, 0.0]).exp();
        assert!(
            transport_motor()
                .into_inner()
                .approx_eq(&numga.into_inner(), 1e-12)
        );
    }

    /// Every support plane contains its own contact point and keeps the requested
    /// orientation: its Euclidean part is the unit normal.
    #[test]
    fn support_planes_are_tangent_and_face_their_normal() {
        let dual = rest_ellipsoid();
        let normals = [
            Plane::new(1.0, 0.0, 0.0, 0.0),
            Plane::new(0.0, 1.0, 0.0, 0.0),
            Plane::new(-1.0, 2.0, 0.5, 0.0),
            Plane::new(0.3, -0.4, 2.0, 0.0),
        ];
        for n in normals {
            let tangent = support_plane(dual, n);
            assert!((tangent & dual.of(tangent)).s().abs() < 1e-12);
            let unit = n.normalized();
            assert!(((tangent | unit).s() - (unit | unit).s()).abs() < 1e-12);
            // The inverse map recovers the support plane from its contact, scale and all
            // (numga `6e6dbaa4`'s addition).
            assert!(dual.solve(dual.of(tangent)).max_abs_diff(&tangent) < 1e-12);
        }
    }

    /// The scenario's checks: incidence is reciprocal, the inverse map recovers the tangent
    /// from the contact point, and it is the tangent plane again (their meet vanishes).
    #[test]
    fn polar_reciprocity() {
        let (tangent, contact, recovered) =
            reciprocity(rest_ellipsoid(), Plane::new(1.0, 2.0, 3.0, 0.0));
        assert!((tangent & contact).s().abs() < 1e-12);
        assert!((recovered & contact).s().abs() < 1e-12);
        assert!((recovered ^ tangent).c.iter().all(|x| x.abs() < 1e-12));
        // Not only the same plane: the same tangent, coefficient by coefficient (numga
        // `6e6dbaa4`).
        assert!(recovered.max_abs_diff(&tangent) < 1e-12);
        for k in 0..12 {
            let (_, contact, recovered) = reciprocity(rest_ellipsoid(), normal(0.5 * k as f64));
            assert!((recovered & contact).s().abs() < 1e-12);
        }
    }

    /// The scenario's checks: the carried map takes the carried plane to a point on it, the
    /// carried contact point (the line joining them vanishes, every coefficient, numga's 1e-11),
    /// along the whole screw.
    #[test]
    fn motor_transport() {
        let (world, world_tangent, world_contact, moved) =
            transport(transport_motor(), Plane::new(1.0, 2.0, 3.0, 0.0));
        assert!((world_contact & world_tangent).s().abs() < 1e-12);
        // numga `6e6dbaa4`: the two contacts are equal with their weights, and the moved
        // body's centre, the pole of the plane at infinity, sits at the displacement.
        assert!(world_contact.max_abs_diff(&moved) < 1e-11);
        let centre = world.of(Plane::infinity()).unitized();
        assert!(centre.max_abs_diff(&Point::xyz(1.0, 2.0, 3.0)) < 1e-12);
        let joined = world_contact & moved;
        assert!(joined.c.iter().all(|x| x.abs() < 1e-11), "{joined:?}");
        assert!((joined | joined).s().abs() < 1e-20);
        for k in 0..=8 {
            let m = Motor::interpolate(
                Motor::translation(Point::direction(0.0, 0.0, 0.0)),
                transport_motor(),
                k as f64 / 8.0,
            );
            let (_, _, world_contact, moved) = transport(m, normal(0.7 * k as f64));
            let joined = world_contact & moved;
            assert!((joined | joined).s().abs() < 1e-20, "{joined:?}");
        }
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws(super::draw, 0.5);
    }
}
