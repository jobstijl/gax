//! numga's `optics/lens_camera`: a zoom camera with depth of field, from cones pulled through
//! non-rigid maps in PGA3D. An ideal thin lens is a projective collineation of space,
//! `Point + origin (home & Point) / f`; its action on lines, `Line - (origin & (Line ^ home)) / f`,
//! is the join of the images, so the train of two lenses composes either way. The rays a scene
//! point sends through the aperture form a cone: the pupil ball pulled back through the central
//! projection from the point onto the aperture plane. The train carries the cone to the image
//! cone, a pullback through the inverse of its point map, and the sensor cuts the image cone in
//! the point's blur conic. Nothing asks where a point focuses: the cone's vertex is wherever
//! the collineation put it. The animation swings the rear lens to zoom while the focus and the
//! aperture change; the sensor is rasterised from the 60 cones as implicit functions, with a
//! side view of the train and numga's three stills (wide, tele, and tele with a tilted sensor).
//!
//! The blur outline (`cone_section`) follows numga `6e6dbaa4`: the directions of the sensor
//! evenly round without a closing sample, and each sample along its direction from the chief
//! ray's hit. numga writes the step as `(root - b) / a` of the cone's form paired plane first;
//! up to `35797de` it paired point first, which in PGA3D negates the three coefficients, and the
//! same expression was the step against the direction (the same conic, each sample where the
//! opposite direction's belongs). The port takes the positive step whatever the pairing's sign,
//! and a test holds both against numga's numbers (`fixtures/numga_lens_camera.txt`).

use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, palette, run_with,
};

mod lens {
    use gax::Unit;
    use gax::pga3d::{Motor, Plane, Point, intrinsic};
    use gax_numga_examples::measure;

    pub type M = Unit<Motor>;
    /// A collineation maps points to points.
    pub type PointMap = Point<(Point,)>;
    /// A ray: the join of two points, a line oriented along itself (intrinsic).
    pub type Ray = intrinsic::Line;
    /// A map on rays.
    pub type LineMap = intrinsic::Line<(intrinsic::Line,)>;
    /// A primal quadric maps a point to its polar plane.
    pub type Quadric = Plane<(Point,)>;
    /// A dual quadric maps a plane to its pole.
    #[cfg(test)]
    pub type DualQuadric = Point<(Plane,)>;
    /// A camera maps a scene point and a pupil point to a sensor point.
    pub type Camera = Point<(Point, Point)>;

    /// The home plane `x = 0`.
    pub fn home() -> Plane {
        Plane::new(1.0, 0.0, 0.0, 0.0)
    }

    /// A thin lens of focal length `focal` in the home plane, as a collineation of points and as
    /// the induced map on lines.
    pub fn thin_lens_maps(focal: f64) -> (PointMap, LineMap) {
        let p = Point::slot();
        let l = Ray::slot();
        let points = p + Point::origin() * (home() & p).gp(1.0 / focal);
        let lines = l - (Point::origin() & (l ^ home())).gp(1.0 / focal);
        (points, lines)
    }

    /// A ball of the given radius about the origin; its section with the home plane is the
    /// aperture rim. The coordinate planes through the origin, each with its pairing (the
    /// squared distances add up), less the plane at infinity times the squared radius.
    pub fn aperture_ball(radius: f64) -> Quadric {
        let x = Point::slot();
        let infinity = Plane::infinity();
        let mut q = (infinity * (infinity & x)).gp(-radius * radius);
        for normal in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let e = Plane::with_normal(Point::direction(normal[0], normal[1], normal[2]), 0.0);
            q += e * (e & x);
        }
        q
    }

    /// The map on planes induced by a map on points, through incidence: for a plane `p` and a
    /// point `q`, `on_planes(collineation)(p) & q == p & collineation(q)`. It exists for a
    /// singular map too, such as a central projection.
    pub fn on_planes(collineation: PointMap) -> Plane<(Plane,)> {
        (Plane::slot() & Point::slot()).solve(Plane::slot() & collineation)
    }

    /// One exposure: the lens train's collineation, the camera map, the sensor frame, the image
    /// cone of every scene point, the element planes [front, rear, sensor], and a fan of rays
    /// from the subject through the aperture rim, as its points on successive planes; and where
    /// each point's chief ray (through the front lens's centre) meets the sensor, inside its
    /// blur conic.
    pub struct Exposure {
        pub collineation: PointMap,
        // Read by the checks; the drawing uses the chief rays it gave.
        #[cfg_attr(not(test), allow(dead_code))]
        pub cam: Camera,
        pub frame: M,
        pub cones: Vec<Quadric>,
        pub chief: Vec<Point>,
        pub planes: [Plane; 3],
        pub legs: [[Point; 3]; 4],
    }

    /// Place the lenses, focus the sensor, and carry each scene point's aperture cone to the
    /// sensor side.
    #[allow(clippy::too_many_arguments)]
    pub fn camera_exposure(
        scene: &[Point],
        subject: Point,
        focal: [f64; 2],
        placements: [M; 2],
        focus: Point,
        tilt: M,
        radius: f64,
        rim: [Point; 3],
    ) -> Exposure {
        // Place the lenses [front, rear], then compose their point maps and their line maps.
        let lenses = focal.map(thin_lens_maps);
        let points: [PointMap; 2] = core::array::from_fn(|i| {
            placements[i] >> lenses[i].0.of(placements[i] << Point::slot())
        });
        let lines: [LineMap; 2] =
            core::array::from_fn(|i| placements[i] >> lenses[i].1.of(placements[i] << Ray::slot()));
        let [front, rear] = lines;
        let (front_plane, rear_plane) = (placements[0] >> home(), placements[1] >> home());
        let collineation = points[1].of(points[0]);
        let train = rear.of(front);
        let pupil_ball = placements[0] >> aperture_ball(radius).of(placements[0] << Point::slot());

        // The focus point's image places the sensor; the tilt turns it about that image.
        let image = collineation.of(focus).unitized();
        let frame = gax::pga3d::Motor::between(Point::origin(), image) * tilt;
        let sensor = frame >> home();
        // The camera: the train applied to the join of two open points (scene and pupil), met
        // with the sensor. (Written `p & Point::slot()`, as `p & p` trips clippy's `eq_op`.)
        let p = Point::slot();
        let cam: Camera = train.of(p & Point::slot()) ^ sensor;

        // Project through each scene point onto the pupil and pull back the pupil ball; then
        // pull back once more through the inverse lens train for the image cone.
        let back = collineation.inverse();
        let back_on_planes = on_planes(back);
        let cones = scene
            .iter()
            .map(|s| {
                let project: PointMap = (*s & Point::slot()) ^ front_plane;
                let cone = on_planes(project).of(pupil_ball.of(project));
                back_on_planes.of(cone.of(back))
            })
            .collect();

        // The chief rays, through the front lens's centre: the camera with that pupil point bound.
        let centre = placements[0] >> Point::origin();
        let chief = scene.iter().map(|s| cam.of(*s).of(centre)).collect();
        let rays = rim.map(|r| subject & (placements[0] >> r));
        let legs = [
            [subject; 3],
            rays.map(|r| r ^ front_plane),
            rays.map(|r| front.of(r) ^ rear_plane),
            rays.map(|r| rear.of(front.of(r)) ^ sensor),
        ];
        Exposure {
            collineation,
            cam,
            frame,
            cones,
            chief,
            planes: [front_plane, rear_plane, sensor],
            legs,
        }
    }

    /// The unit direction of the sensor at `angle` from its `y` towards its `z`.
    pub fn sensor_direction(frame: M, angle: f64) -> Point {
        let turn = Motor::rotation_about(Point::direction(1.0, 0.0, 0.0), angle);
        frame >> (turn >> Point::direction(0.0, 1.0, 0.0))
    }

    /// The steps from a unit point `start` along the direction `across` to a cone, as their
    /// midpoint and half their distance: along `start + across t` the cone's form is the
    /// quadratic `a t² + 2 b t + c`. At the cone's vertex the roots can miss by rounding: then
    /// the midpoint, where they meet.
    pub fn steps_to_cone(cone: Quadric, start: Point, across: Point) -> (f64, f64) {
        let (a, b, c) = (
            (across & cone.of(across)).s(),
            (across & cone.of(start)).s(),
            (start & cone.of(start)).s(),
        );
        measure::roots(a, b, c).unwrap_or((-b / a, 0.0))
    }

    /// The boundary of the sensor's section of a cone, traced outward from a point inside it
    /// along `samples` directions of the sensor, evenly round: each sample is where its
    /// direction first leaves the section, the positive step to the cone. (Up to numga
    /// `35797de`, and in this port until it followed `6e6dbaa4`, the sample was the negative
    /// step, the boundary on the far side of the start, and the last direction repeated the
    /// first.)
    pub fn cone_section(cone: Quadric, start: Point, frame: M, samples: usize) -> Vec<Point> {
        let start = start.unitized();
        (0..samples)
            .map(|k| {
                let angle = core::f64::consts::TAU * k as f64 / samples as f64;
                let across = sensor_direction(frame, angle);
                let (middle, half) = steps_to_cone(cone, start, across);
                start + across.gp(middle + half)
            })
            .collect()
    }
}

/// The scenes: the same two-lens train on a grid of points at three depths; a setting places
/// the rear lens, picks the point to focus on, tilts the sensor and sets the aperture.
mod scenes {
    use super::lens::*;
    use gax::pga3d::{Motor, Point};
    use gax_numga_examples::signal::{phasor, wave};

    /// Focal lengths of the front and the rear lens. The front lens sits at `x = 1`; the rear
    /// lens moves to zoom.
    pub const FOCAL: [f64; 2] = [1.0, 0.6];
    pub const FRONT_AT: f64 = 1.0;

    /// A grid of points at three depths in front of the camera, `[depth][height][width]`
    /// flattened (index `20 d + 4 h + w`).
    pub fn scene() -> Vec<Point> {
        [-3.2, -2.2, -1.6]
            .into_iter()
            .flat_map(|x| (0..5).flat_map(move |h| (0..4).map(move |w| (x, h, w))))
            .map(|(x, h, w)| Point::xyz(x, -0.8 + 0.4 * h as f64, -0.5 + w as f64 / 3.0))
            .collect()
    }

    /// The subject on the far layer whose rays through the aperture rim are traced.
    pub fn subject() -> Point {
        Point::xyz(-3.2, 0.0, -1.0 / 6.0)
    }

    /// Expose the scene with the rear lens at `rear_at`, focused on the axis at `focus_at`, the
    /// sensor tilted by `tilt` radians, and an aperture of the given radius.
    pub fn camera_setting(rear_at: f64, focus_at: f64, tilt: f64, radius: f64) -> Exposure {
        let placements =
            [FRONT_AT, rear_at].map(|x| Motor::translation(Point::direction(x, 0.0, 0.0)));
        let focus = Point::xyz(focus_at, 0.0, 0.0);
        // The sensor tilts clockwise about the vertical through the focus point's image.
        let turn = Motor::rotation_about(Point::direction(0.0, 0.0, 1.0), -tilt);
        let rim = [radius, 0.0, -radius].map(|y| Point::xyz(0.0, y, 0.0));
        camera_exposure(
            &scene(),
            subject(),
            FOCAL,
            placements,
            focus,
            turn,
            radius,
            rim,
        )
    }

    /// Wide and tele at one focus and aperture, and tele with the sensor tilted 25 degrees.
    pub fn still_exposures() -> [Exposure; 3] {
        [
            camera_setting(1.4, -2.2, 0.0, 0.45),
            camera_setting(1.8, -2.2, 0.0, 0.45),
            camera_setting(1.8, -2.2, 25f64.to_radians(), 0.45),
        ]
    }

    /// The rear lens swings to zoom while the focus and the aperture change, at phase `t`
    /// (radians): the rear lens position, the focus distance, the aperture radius and the
    /// exposure.
    pub fn zoom_state(t: f64) -> (f64, f64, f64, Exposure) {
        let rear_at = 1.6 + 0.2 * wave(t);
        let focus_at = 2.4 - 0.8 * phasor(t).e20();
        let radius = 0.3 + 0.1 * wave(2.0 * t);
        (
            rear_at,
            focus_at,
            radius,
            camera_setting(rear_at, -focus_at, 0.0, radius),
        )
    }
}

/// The sensor rasterised from the image cones as implicit functions.
mod raster {
    use super::lens::{Exposure, Quadric, cone_section};
    use gax::pga2d;
    use gax::pga3d::{Plane, Point};
    use gax_colour::{Light, light};
    use gax_numga_examples::parallel::{par_map, par_rows};

    /// Half extents of the sensor window in its own frame.
    pub const SENSOR: [f64; 2] = [0.225, 0.175];
    /// numga's sensor: 280 x 360 pixels, each 2 x 2 samples.
    const NUMGA_SAMPLES: f64 = 560.0 * 720.0;
    /// numga's logistic edge: two of its samples.
    const EDGE: f64 = 2.0 * SENSOR[0] / 720.0 * 2.0;

    /// A cone cut by the sensor: its form on sensor points (`(y, z)` in the sensor's frame, as
    /// PGA2D points), and the polar plane at each.
    struct Conic {
        form: gax::pga3d::Scalar<(pga2d::Point, pga2d::Point)>,
        polar: Plane<(pga2d::Point,)>,
    }

    fn conic(cone: Quadric, on_sensor: Point<(pga2d::Point,)>) -> Conic {
        let polar = cone.of(on_sensor);
        Conic {
            form: on_sensor & polar,
            polar,
        }
    }

    impl Conic {
        /// The first-order signed distance of a sensor point from the blur disc's edge: the
        /// cone's form over the length of its gradient, twice the polar plane's normal.
        fn distance(&self, p: pga2d::Point) -> f64 {
            let f = self.form.of(p).of(p).s();
            f / (2.0 * self.polar.of(p).norm())
        }

        /// The disc's coverage of a sensor point: a logistic edge two of numga's samples wide,
        /// a crude diffraction limit that spreads a focused point over a few pixels.
        fn coverage(&self, p: pga2d::Point) -> f64 {
            1.0 / (1.0 + (-self.distance(p) / EDGE).exp())
        }
    }

    /// The sensor point at the centre of pixel `(row, col)` of a `rows` x `cols` raster.
    fn sample(row: usize, col: usize, rows: usize, cols: usize) -> pga2d::Point {
        let y = -SENSOR[0] + 2.0 * SENSOR[0] * (col as f64 + 0.5) / cols as f64;
        let z = SENSOR[1] - 2.0 * SENSOR[1] * (row as f64 + 0.5) / rows as f64;
        pga2d::Point::xy(y, z)
    }

    /// The pixel rows and columns a blur disc can light: the bounding box of its conic, traced
    /// by [`cone_section`] from the chief-ray hit, widened by 20 logistic edges (beyond which a
    /// pixel's coverage is below `e^-20`); the whole raster if the trace fails.
    fn reach(exposure: &Exposure, k: usize, rows: usize, cols: usize) -> [usize; 4] {
        let pitch = 2.0 * SENSOR[0] / cols as f64;
        let margin = 20.0 * EDGE / pitch + 1.0;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in cone_section(exposure.cones[k], exposure.chief[k], exposure.frame, 25) {
            let [_, y, z] = (exposure.frame << p).to_euclidean();
            // Column and row, fractional.
            let at = [
                (y + SENSOR[0]) / pitch - 0.5,
                (SENSOR[1] - z) / (2.0 * SENSOR[1] / rows as f64) - 0.5,
            ];
            lo = std::array::from_fn(|i| lo[i].min(at[i]));
            hi = std::array::from_fn(|i| hi[i].max(at[i]));
        }
        if !(lo.iter().chain(&hi).all(|v| v.is_finite())) {
            return [0, rows, 0, cols];
        }
        let clamp = |v: f64, n: usize| v.clamp(0.0, n as f64) as usize;
        [
            clamp((lo[1] - margin).floor(), rows),
            clamp((hi[1] + margin).ceil() + 1.0, rows),
            clamp((lo[0] - margin).floor(), cols),
            clamp((hi[0] + margin).ceil() + 1.0, cols),
        ]
    }

    /// The sensor image, `rows` x `cols` lights row by row: what each pixel collects, channel by
    /// channel, saturating at one and read as sRGB values (as a camera's image is). Each disc deposits the same energy, so a point in
    /// focus is a bright dot and a defocused one a dim wide disc; the points of each depth layer
    /// light one colour channel (far red, middle green, near blue).
    pub fn rasterise(exposure: &Exposure, energy: f64, rows: usize, cols: usize) -> Vec<Light> {
        // Sensor points `(y, z)` in the sensor's own frame, carried into the world.
        let on_sensor = exposure.frame
            >> Point::<(pga2d::Point,)>::from_images([
                Point::new(0.0, 1.0, 0.0, 0.0),
                Point::new(0.0, 0.0, 1.0, 0.0),
                Point::new(0.0, 0.0, 0.0, 1.0),
            ]);
        let conics: Vec<Conic> = exposure
            .cones
            .iter()
            .map(|c| conic(*c, on_sensor))
            .collect();
        let boxes: Vec<[usize; 4]> = (0..conics.len())
            .map(|k| reach(exposure, k, rows, cols))
            .collect();
        // Each disc's total coverage, to share its energy over the pixels it covers.
        let discs: Vec<(&Conic, &[usize; 4])> = conics.iter().zip(&boxes).collect();
        let totals = par_map(&discs, |(conic, [r0, r1, c0, c1])| {
            let cells = (*r0..*r1).flat_map(|row| (*c0..*c1).map(move |col| (row, col)));
            cells
                .map(|(row, col)| conic.coverage(sample(row, col, rows, cols)))
                .sum::<f64>()
        });
        // numga's brightness, 550 per unit share at its resolution, kept at this one.
        let gain = 550.0 * (rows * cols) as f64 / NUMGA_SAMPLES * energy;
        let weights: Vec<f64> = totals.iter().map(|t| gain / t.max(1e-12)).collect();
        let mut image = vec![light(0.0, 0.0, 0.0, 1.0); rows * cols];
        par_rows(&mut image, cols, |first, out| {
            let band = first..(first + out.len() / cols);
            let mut acc = vec![[0.0f64; 3]; out.len()];
            for (j, ((conic, w), [r0, r1, c0, c1])) in
                conics.iter().zip(&weights).zip(&boxes).enumerate()
            {
                for row in (*r0).max(band.start)..(*r1).min(band.end) {
                    for col in *c0..*c1 {
                        let p = sample(row, col, rows, cols);
                        acc[(row - band.start) * cols + col][j / 20] += conic.coverage(p) * w;
                    }
                }
            }
            for (px, rgb) in out.iter_mut().zip(acc) {
                let [r, g, b] = rgb.map(|v| v.clamp(0.0, 1.0) as f32);
                *px = Light::from_srgb(r, g, b, 1.0);
            }
        });
        image
    }
}

use gax::pga2d;
use gax::pga3d::Point;
use lens::Exposure;
use scenes::*;

const SECONDS: f32 = 8.0;
/// The live sensor in canvas pixels, rows by columns (numga's 280 x 360 at 0.9).
const LIVE: [usize; 2] = [252, 324];
/// The stills' thumbnails.
const THUMB: [usize; 2] = [63, 81];

/// Paint a raster `cols` lights wide into the canvas rectangle `rect`, a light a pixel: each
/// pixel shows the light its offset from the rectangle's corner counts to.
fn paint(c: &mut Canvas, image: &[Light], rect: Rect, cols: usize) {
    c.clip(rect);
    c.shade(1, |q| {
        let offset = q - rect.lo;
        let (col, row) = (offset.e20() as usize, offset.e01() as usize);
        image.get(row * cols + col).copied()
    });
    c.unclip();
}

/// The `rows` x `cols` pixels with their top left corner at the pixel corner nearest `corner`.
fn raster_rect(corner: Point2, rows: usize, cols: usize) -> Rect {
    let [x, y] = corner.to_euclidean().map(f32::floor);
    Rect::new(x, y, x + cols as f32, y + rows as f32)
}

/// The stills rasterised as `rows` x `cols` thumbnails.
fn thumbnails_at(rows: usize, cols: usize) -> [Vec<Light>; 3] {
    still_exposures().map(|e| raster::rasterise(&e, 1.0, rows, cols))
}

/// The stills at the full thumbnail size, rasterised once.
fn thumbnails() -> [Vec<Light>; 3] {
    thumbnails_at(THUMB[0], THUMB[1])
}

/// The stills as `rows` x `cols` thumbnails: the full size ones rasterised once, smaller ones
/// (for smaller canvases) each frame.
fn stills_images(
    full: &[Vec<Light>; 3],
    rows: usize,
    cols: usize,
) -> std::borrow::Cow<'_, [Vec<Light>; 3]> {
    if [rows, cols] == THUMB {
        std::borrow::Cow::Borrowed(full)
    } else {
        std::borrow::Cow::Owned(thumbnails_at(rows, cols))
    }
}

/// The side view: points of space seen along `z`, as points of the `x`-`y` plane (PGA2D).
fn side_view() -> pga2d::Point<(Point,)> {
    pga2d::Point::from_images([
        pga2d::Point::new(1.0, 0.0, 0.0),
        pga2d::Point::new(0.0, 1.0, 0.0),
        pga2d::Point::new(0.0, 0.0, 0.0),
        pga2d::Point::new(0.0, 0.0, 1.0),
    ])
}

/// Side view in the `x`-`y` plane: the element planes as segments, the scene layers, and the
/// ray fan leg by leg.
fn side(c: &mut Canvas, ax: &Axes, exposure: &Exposure, radius: f64) {
    let flat = side_view();
    let z = gax::pga3d::Plane::new(0.0, 0.0, 1.0, 0.0);
    let at = |h: f64| gax::pga3d::Plane::new(0.0, 1.0, 0.0, -h);
    let heights = [radius, 0.6, 0.35];
    let names = ["FRONT", "REAR", "SENSOR"];
    for ((plane, h), name) in exposure.planes.iter().zip(heights).zip(names) {
        // Where three planes meet: a corner, used as a place.
        let (top, bottom) = (
            (*plane ^ z ^ at(h)).position(),
            (*plane ^ z ^ at(-h)).position(),
        );
        let colour = if name == "SENSOR" {
            palette::ORANGE
        } else {
            palette::SKY
        };
        let (top, bottom) = (flat.of(top), flat.of(bottom));
        ax.line(c, top, bottom, 2.5, colour);
        // The sensor's name below it, clear of the rear lens's.
        let label = if name == "SENSOR" {
            pga2d::Motor::translation(pga2d::Point::direction(0.0, -0.24)) >> bottom
        } else {
            pga2d::Motor::translation(pga2d::Point::direction(0.0, 0.12)) >> top
        };
        ax.text(c, label, name, 7.0, palette::GRID, Align::Center);
    }
    let pts: Vec<_> = scene().iter().map(|p| flat.of(*p)).collect();
    let layer = [palette::RED, palette::GREEN, palette::BLUE];
    let tone = |k: usize| layer[k].mix_light(palette::INK, 0.3);
    for (k, chunk) in pts.chunks(20).enumerate() {
        ax.scatter(c, chunk, Marker::Dot, 3.5, tone(k));
    }
    // Where the collineation puts each point: its image cone's vertex, the point's focus.
    let images: Vec<_> = scene()
        .iter()
        .map(|p| flat.of(exposure.collineation.of(*p)))
        .collect();
    for (k, chunk) in images.chunks(20).enumerate() {
        ax.scatter(c, chunk, Marker::Cross, 4.0, (tone(k)).faded(0.9));
    }
    for ray in 0..3 {
        let fan: Vec<_> = exposure.legs.iter().map(|leg| flat.of(leg[ray])).collect();
        ax.polyline(c, &fan, 1.0, palette::YELLOW.faded(0.9));
    }
}

fn draw(c: &mut Canvas, thumbnails: &[Vec<Light>; 3], t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let k = (h / 360.0).min(w / 640.0);
    let (right, down) = (Point2::direction(1.0, 0.0), Point2::direction(0.0, 1.0));
    let phase = f64::from(t / SECONDS) * core::f64::consts::TAU;
    let (rear_at, focus_at, radius, exposure) = zoom_state(phase);
    // The live sensor, at the left; smaller canvases get a smaller raster.
    let (rows, cols) = (
        ((LIVE[0] as f32 * k) as usize).max(8),
        ((LIVE[1] as f32 * k) as usize).max(8),
    );
    let live = raster_rect(Point2::xy(12.0 * k, 58.0 * k), rows, cols);
    let energy = (radius / 0.45).powi(2);
    let image = raster::rasterise(&exposure, energy, rows, cols);
    paint(c, &image, live, cols);
    let corners = [live.lo, live.top_right(), live.hi, live.bottom_left()];
    c.polyline(&corners, 1.0, palette::GRID, true);
    let s = 9.0 * k;
    c.text(
        &format!("REAR LENS AT {rear_at:.2}, FOCUSED AT {focus_at:.2}, APERTURE {radius:.2}"),
        live.bottom_left() + down.gp(s * 1.6),
        s * 0.85,
        palette::INK,
        Align::Left,
    );
    // The side view, top right: from beside the sensor to near the canvas's right edge.
    let lo = live.top_right() + right.gp(16.0 * k);
    let width = (screen.hi - lo).e20() - 10.0 * k;
    let view = Rect {
        lo,
        hi: lo + Point2::direction(width, width * 2.4 / 6.2),
    };
    let ax = Axes::new(view, [-3.6, 2.6], [-1.2, 1.2]);
    side(c, &ax, &exposure, radius);
    // The note on two lines, to fit beside the sensor.
    for (k, line) in [
        "SIDE VIEW: LAYERS FAR, MID, NEAR",
        "IN LIGHT RED, GREEN, BLUE",
    ]
    .into_iter()
    .enumerate()
    {
        c.text(
            line,
            view.bottom_left() + down.gp(s * (1.3 + 1.0 * k as f32)),
            s * 0.7,
            palette::GRID,
            Align::Left,
        );
    }
    // The stills, below it, side by side.
    let thumb_size = THUMB.map(|n| (n as f32 * k / 1.5).max(4.0) as usize);
    let stills = stills_images(thumbnails, thumb_size[0], thumb_size[1]);
    let gap = ((width - 3.0 * thumb_size[1] as f32) / 2.0).max(2.0);
    let thumbs: Vec<Rect> = (0..3)
        .map(|i| {
            let corner = view.bottom_left()
                + down.gp(s * 4.6)
                + right.gp(i as f32 * (thumb_size[1] as f32 + gap));
            raster_rect(corner, thumb_size[0], thumb_size[1])
        })
        .collect();
    for ((img, label), thumb) in stills
        .iter()
        .zip(["WIDE", "TELE", "TILTED 25"])
        .zip(&thumbs)
    {
        // Only where the whole thumbnail fits on the canvas.
        let [x, y] = thumb.hi.to_euclidean();
        if x <= w && y <= h {
            paint(c, img, *thumb, thumb_size[1]);
        }
        let below = thumb.bottom_left() + down.gp(s * 1.2);
        c.text(label, below, s * 0.7, palette::INK, Align::Left);
    }
    c.text(
        "STILLS: APERTURE 0.45, FOCUSED AT 2.2",
        thumbs[0].lo - down.gp(s * 0.6),
        s * 0.7,
        palette::GRID,
        Align::Left,
    );
    caption(
        c,
        "LENS CAMERA: A ZOOM WITH DEPTH OF FIELD",
        "APERTURE CONES PULLED THROUGH THE LENS MAPS, CUT BY THE SENSOR (PGA3D)",
    );
}

fn main() {
    run_with(
        Anim::new("lens camera", SECONDS).size(640, 360).scale(2),
        thumbnails,
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::lens::*;
    use super::scenes::*;
    use gax::ApproxEq;
    use gax::pga2d;
    use gax::pga3d::{Plane, Point};
    use gax_numga_examples::fixture::Fixture;

    /// Whether a point is within `tol` of `want`, coordinate by coordinate.
    fn near(p: Point, want: [f64; 3], tol: f64) -> bool {
        p.unitized()
            .max_abs_diff(&Point::xyz(want[0], want[1], want[2]))
            <= tol
    }

    /// numga's checks in `stills`: the train on lines is the join of the collineation's images;
    /// each image cone's vertex is the image of its scene point; the sensor's section of a cone
    /// lies on the conic got the short way; and a point at the focus depth images to a point.
    #[test]
    fn stills_pass_their_checks() {
        let [wide, _, tilted] = still_exposures();
        let scene = scene();
        let Exposure {
            collineation,
            cam,
            frame,
            cones,
            ..
        } = &tilted;
        let place_front =
            gax::pga3d::Motor::translation(gax::pga3d::Point::direction(FRONT_AT, 0.0, 0.0));
        let (sensor, centre) = (*frame >> home(), place_front >> Point::origin());
        // The train on lines is the join of the collineation's images: the lens is a
        // collineation.
        for other in [
            Point::xyz(-1.0, 0.3, 0.1),
            Point::xyz(-1.5, 0.2, -0.4),
            Point::xyz(-2.0, -0.5, 0.6),
        ] {
            let via_cam = cam.of(scene[0]).of(other);
            let joined = (collineation.of(scene[0]) & collineation.of(other)) ^ sensor;
            assert!(
                via_cam.max_abs_diff(&joined) <= 1e-12,
                "{via_cam:?} {joined:?}"
            );
        }
        // The image cone's vertex is the collineation's image of its point.
        for (s, cone) in scene.iter().zip(cones) {
            let v = collineation.of(*s);
            assert!((v & cone.of(v)).c.iter().all(|x| x.abs() < 1e-9));
        }
        // The aperture disc as a flat dual quadric, at the front lens.
        let (dy, dz) = (
            Point::direction(0.0, 1.0, 0.0),
            Point::direction(0.0, 0.0, 1.0),
        );
        let pl = Plane::slot();
        let r2 = 0.45f64 * 0.45;
        let disc =
            (dy * (dy & pl) + dz * (dz & pl)).gp(r2) - Point::origin() * (Point::origin() & pl);
        let pupil = place_front >> disc.of(place_front << Plane::slot());
        // Sensor lines (PGA2D lines in the sensor's frame) as planes, and sensor-frame points
        // as PGA2D points: numga's subspaces `y z w` and `zxw xyw zyx`.
        let lines_in = Plane::<(pga2d::Line,)>::from_images([
            Plane::new(0.0, 1.0, 0.0, 0.0),
            Plane::new(0.0, 0.0, 1.0, 0.0),
            Plane::infinity(),
        ]);
        let drop_x = pga2d::Point::<(Point,)>::from_images([
            pga2d::Point::new(0.0, 0.0, 0.0),
            pga2d::Point::new(1.0, 0.0, 0.0),
            pga2d::Point::new(0.0, 1.0, 0.0),
            pga2d::Point::new(0.0, 0.0, 1.0),
        ]);
        for index in [0, 59] {
            let s = scene[index];
            let start = (collineation.of(s) & collineation.of(centre)) ^ sensor;
            let boundary = cone_section(cones[index], start, *frame, 48);
            // The disc pushed through the pupil-to-sensor collineation of the same point.
            let to_sensor: PointMap = cam.of(s);
            let pushed: DualQuadric = to_sensor.of(pupil.of(on_planes(to_sensor)));
            let section_dual = drop_x.of(*frame << pushed.of(*frame >> lines_in));
            for b in boundary {
                let hit = drop_x.of(*frame << b);
                let line = section_dual.solve(hit);
                assert!((hit & line).s().abs() < 1e-10, "{:?}", (hit & line));
            }
        }
        // A point at the focus depth images to a point: its section collapses onto the
        // chief-ray hit.
        let Exposure {
            collineation,
            frame,
            cones,
            ..
        } = &wide;
        let start = (collineation.of(scene[29]) & collineation.of(centre)) ^ (*frame >> home());
        for b in cone_section(cones[29], start, *frame, 48) {
            assert!(b.unitized().max_abs_diff(&start.unitized()) <= 1e-6);
        }
    }

    /// The stills against numga: the sensor's place, the subject's image, the ray fan, a cone's
    /// vertex, the signed distance inside a blur disc, and a traced section.
    #[test]
    fn stills_agree_with_numga() {
        let [wide, tele, tilted] = still_exposures();
        let scene = scene();
        let cases = [
            (
                &wide,
                1.782417582418,
                [1.761983471074, 0.0, 0.020661157025],
                [1.4, 0.312857142857, 0.015873015873],
                [1.782417582418, -0.017660910518, 0.020931449503],
                [1.802739726027, -0.164383561644, -0.102739726027],
            ),
            (
                &tele,
                2.113043478261,
                [2.076404494382, 0.0, 0.02808988764],
                [1.8, 0.175714285714, 0.031746031746],
                [2.113043478261, -0.023291925466, 0.027605244997],
                [2.147368421053, -0.210526315789, -0.131578947368],
            ),
            (
                &tilted,
                2.113043478261,
                [2.076404494382, 0.0, 0.02808988764],
                [1.8, 0.175714285714, 0.031746031746],
                [2.104665754426, -0.017966086742, 0.027716061449],
                [2.147368421053, -0.210526315789, -0.131578947368],
            ),
        ];
        for (e, sensor_x, image, rear, hit, vertex) in cases {
            assert!(near(
                e.frame >> Point::origin(),
                [sensor_x, 0.0, 0.0],
                1e-11
            ));
            assert!(near(e.collineation.of(subject()), image, 1e-11));
            assert!(near(e.legs[1][0], [1.0, 0.45, 0.0], 1e-12));
            assert!(near(e.legs[2][0], rear, 1e-11));
            assert!(near(e.legs[3][0], hit, 1e-11));
            assert!(near(e.collineation.of(scene[59]), vertex, 1e-11));
        }
        // Inside the far corner's blur disc, at the chief-ray hit, the distance is positive.
        let centre = Point::xyz(FRONT_AT, 0.0, 0.0);
        let col = wide.collineation;
        let start = (col.of(scene[0]) & col.of(centre)) ^ (wide.frame >> home());
        assert!(near(
            start,
            [1.782417582418, 0.100470957614, 0.062794348509],
            1e-11
        ));
        let polar = wide.cones[0].of(start);
        let d = (start & polar).s() / (2.0 * polar.norm());
        assert!((d - 0.04291163382074708).abs() < 1e-10, "{d}");
        // numga's section from there, 8 samples (the head's, without a closing sample).
        let fixture = Fixture::parse(include_str!("../../fixtures/numga_lens_camera.txt"));
        let traced = cone_section(wide.cones[0], start, wide.frame, 8);
        assert_eq!(traced.len(), 8);
        for (b, want) in traced.iter().zip(fixture.rows::<3>("section")) {
            assert!(near(*b, want, 1e-11), "{b:?}");
        }
    }

    /// Each sample of the section lies along its direction from the start, as numga's since
    /// its sweep; the other root of the same quadratic, which numga `35797de` took (and this
    /// port with it), lies against the direction, on the far side of the start. Both against
    /// numga's numbers, and the pin's first sample, the port's oracle before, among them.
    #[test]
    fn the_section_s_samples_lie_along_their_directions() {
        let fixture = Fixture::parse(include_str!("../../fixtures/numga_lens_camera.txt"));
        let [wide, ..] = still_exposures();
        let centre = Point::xyz(FRONT_AT, 0.0, 0.0);
        let col = wide.collineation;
        let start = ((col.of(scene()[0]) & col.of(centre)) ^ (wide.frame >> home())).unitized();
        let [x, y, z]: [f64; 3] = fixture.numbers("start").try_into().expect("a point");
        assert!(near(start, [x, y, z], 1e-11));
        let rows = fixture
            .rows::<3>("directions")
            .zip(fixture.numbers("numga_steps"))
            .zip(fixture.numbers("other_steps"))
            .zip(
                fixture
                    .rows::<3>("section")
                    .zip(fixture.rows::<3>("other_section")),
            );
        for (k, (((direction, along), against), (section, other))) in rows.enumerate() {
            let across = sensor_direction(wide.frame, core::f64::consts::TAU * k as f64 / 8.0);
            let [dx, dy, dz] = direction;
            assert!(across.max_abs_diff(&Point::direction(dx, dy, dz)) < 1e-12);
            let (middle, half) = steps_to_cone(wide.cones[0], start, across);
            // The step along the direction, which the section takes, and the one against it.
            assert!(middle + half > 0.0 && (middle + half - along).abs() < 1e-11);
            assert!(middle - half < 0.0 && (middle - half - against).abs() < 1e-11);
            assert!(near(start + across.gp(middle + half), section, 1e-11));
            assert!(near(start + across.gp(middle - half), other, 1e-11));
        }
        // numga 35797de's first sample, along the sensor's `y`: the far side.
        let pin = [1.782417582418, 0.082810047096, 0.062794348509];
        let other: [f64; 3] = fixture.numbers("other_section")[..3]
            .try_into()
            .expect("a point");
        assert!(near(Point::xyz(other[0], other[1], other[2]), pin, 1e-11));
    }

    /// The thin lens equation, for the point map: a point at distance `d` in front images at
    /// `d f / (d - f)` behind.
    #[test]
    fn a_thin_lens_images_by_the_lens_equation() {
        let (points, lines) = thin_lens_maps(0.8);
        let image = points.of(Point::xyz(-2.0, 0.3, 0.0));
        let [x, _, _] = image.to_euclidean();
        assert!((x - 2.0 * 0.8 / (2.0 - 0.8)).abs() < 1e-14);
        // And on lines: the image of a join is the join of the images.
        let (a, b) = (Point::xyz(-2.0, 0.3, 0.1), Point::xyz(-1.0, -0.2, 0.4));
        let l = lines.of(a & b);
        let j = points.of(a) & points.of(b);
        assert!(l.max_abs_diff(&j) <= 1e-14, "{l:?} {j:?}");
    }

    /// The motion loops, and its frames rasterise to light on every channel.
    #[test]
    fn the_motion_loops_and_rasterises() {
        let (a, b) = (zoom_state(0.0), zoom_state(core::f64::consts::TAU));
        let drift = [a.0 - b.0, a.1 - b.1, a.2 - b.2];
        assert!(drift.iter().all(|d| d.abs() <= 1e-12), "{drift:?}");
        let image = super::raster::rasterise(&a.3, 1.0, 28, 36);
        let sum = image.iter().fold(gax_colour::DARK, |s, p| s + *p);
        let [r, g, b, _] = sum.to_premultiplied();
        assert!([r, g, b].iter().all(|v| *v > 1.0), "{sum:?}");
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::thumbnails(), 0.5);
    }
}
