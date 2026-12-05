//! numga's `relativity/ligo`: gravitational-wave antenna patterns, how strongly an L-shaped
//! interferometer such as LIGO responds to a wave from each direction on the sky, in the
//! spacetime algebra (STA, `x+y+z+t-`; numga `6e6dbaa4`, which at `35797de` wrote it in the
//! algebra of space).
//!
//! A displacement between two free masses, an arm of the detector and a direction on the sky
//! are directions of spacetime that lie in the observer's space, intrinsic trivectors (numga's
//! antivectors, ADR-051): the slice of the observer's time reads them as zero, `t & arm = 0`. A
//! passing gravitational wave stretches space along one direction across its path and squeezes
//! it along the other: a strain, a map from displacements to the slices that read them,
//! `Vector<(Direction,)>`. For a wave from a given direction two strains span them all: plus,
//! `e (e ∨ d) - n (n ∨ d)` with `e` and `n` the slices across the wave's two axes, and cross,
//! `e (n ∨ d) + n (e ∨ d)`, the same turned by an eighth of a turn. An arm along the unit
//! displacement `a` lengthens by the fraction `(S(a) ∨ a) / 2`, and the interferometer reads the
//! difference of its two arms. The responses to a direction's plus and cross strains are the
//! detector's antenna patterns. Turning the axes across the wave by an angle turns the pair of
//! responses by twice that angle (the strain is a spin-two field), so the pair's length does
//! not depend on it: the detector's sensitivity to that direction, one straight overhead and
//! zero for waves in the plane of the arms along the lines halfway between them. Every response
//! is quadratic in the arm and in the two slices, so the numbers are those of space.
//!
//! Places on Earth and directions on the sky share one frame: the spatial rotor that turns the
//! first axis to the point at a latitude and longitude turns the second to east and the third to
//! north there. At a detector's site it gives the level plane its arms lie in; for a direction
//! on the sky, the axes across a wave from there.
//!
//! The animation: a ring of free masses across a wave from straight above Hanford, stretched by
//! the plus strain as its polarization turns half around (left, the strain far beyond any real
//! one so that it shows), beside sky maps (longitude across, latitude up; numga draws them in
//! Mollweide's projection): Hanford's response to that strain, its sensitivity, the two
//! detectors' combined sensitivity, and how alike their readings of one wave are (nearly
//! opposite over most of the sky, as they were built).

use gax_numga_examples::points::circle;
use gax_numga_examples::shared::spacetime;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Marker, ORIGIN2, Point2, Rect, backdrop, caption, colormap,
    palette, plot, run_with,
};
use spacetime::Direction;

mod ligo {
    use super::spacetime::{Bivector, Direction, Even, Vector, x, y, z};
    use gax::Unit;

    /// A frame: the spatial rotor turning the axes to a place's zenith (or a wave's direction),
    /// east and north.
    pub type Frame = Unit<Even>;
    /// A displacement in the observer's space: an arm, the offset of a free mass, a direction
    /// on the sky.
    pub type Offset = Direction;
    /// A strain: from each displacement to the slice that reads its stretch.
    pub type Strain = Vector<(Direction,)>;
    /// A detector's responses to the plus and cross strains of one wave, as a vector of the plane
    /// of polarizations: a turn of the axes across the wave turns it by twice the angle.
    pub type Responses = gax::vga2d::Vector;

    /// The plane two slices cross in, the generator of the turn from the second to the first.
    fn plane(a: Vector, b: Vector) -> Bivector {
        (a ^ b).cast::<Bivector>()
    }

    /// The unit displacement a slice reads as one: square to it, numga's `dual()`.
    pub fn along(slice: Vector) -> Offset {
        slice.hodge()
    }

    /// The frame at a latitude and longitude, in radians: a turn from the equator towards the
    /// pole, then about the pole.
    pub fn earth_frame(latitude: f64, longitude: f64) -> Frame {
        (plane(x(), y()) * (-longitude / 2.0)).exp() * (plane(x(), z()) * (-latitude / 2.0)).exp()
    }

    /// The frame turned about its first axis, the wave's direction, by a polarization angle.
    pub fn polarized_frame(frame: Frame, angle: f64) -> Frame {
        frame * (plane(y(), z()) * (-angle / 2.0)).exp()
    }

    /// The plus and cross strains of a wave from the direction of the frame's first axis, with
    /// its second and third axes across the wave.
    pub fn wave_strains(frame: Frame) -> [Strain; 2] {
        let (east, north) = (frame >> y(), frame >> z());
        // The dyad `a (b ∨ d)`: displacements along `b` to the slice `a`.
        let dyad = |a: Vector, b: Vector| a * (b & Direction::slot());
        [
            dyad(east, east) - dyad(north, north),
            dyad(east, north) + dyad(north, east),
        ]
    }

    /// A detector's arms at its site, from their azimuths in radians clockwise from north: north
    /// turned towards east in the site's level plane.
    pub fn detector_arms(site: Frame, azimuths: [f64; 2]) -> [Offset; 2] {
        let (east, north) = (site >> y(), site >> z());
        azimuths.map(|azimuth| (plane(north, east) * (-azimuth / 2.0)).exp() >> along(north))
    }

    /// The interferometer's reading: the difference of its arms' stretches, each lengthening by
    /// the fraction `(S(a) ∨ a) / 2`.
    pub fn arm_response(arms: [Offset; 2], strain: Strain) -> f64 {
        let stretch = |arm: Offset| (strain.of(arm) & arm).s() / 2.0;
        stretch(arms[0]) - stretch(arms[1])
    }

    /// The detector's responses to the plus and cross strains of a wave from the frame's first
    /// axis.
    pub fn responses(arms: [Offset; 2], frame: Frame) -> Responses {
        let [plus, cross] = wave_strains(frame);
        Responses::new(arm_response(arms, plus), arm_response(arms, cross))
    }

    /// The sensitivity: the length of the pair of responses, the same for every turn of the axes
    /// across the wave.
    pub fn directional_sensitivity(responses: Responses) -> f64 {
        responses.norm()
    }

    // --- the scenes -------------------------------------------------------------------

    /// A detector: its site in degrees and its arms' azimuths in degrees clockwise from north.
    pub struct Detector {
        pub name: &'static str,
        pub latitude: f64,
        pub longitude: f64,
        pub azimuths: [f64; 2],
    }

    impl Detector {
        /// The frame at its site.
        pub fn site(&self) -> Frame {
            earth_frame(self.latitude.to_radians(), self.longitude.to_radians())
        }

        /// Its arms.
        pub fn arms(&self) -> [Offset; 2] {
            detector_arms(self.site(), self.azimuths.map(f64::to_radians))
        }
    }

    /// The two LIGO detectors, at Hanford, Washington, and Livingston, Louisiana.
    pub const DETECTORS: [Detector; 2] = [
        Detector {
            name: "HANFORD",
            latitude: 46.4553,
            longitude: -119.4078,
            azimuths: [324.0, 234.0],
        },
        Detector {
            name: "LIVINGSTON",
            latitude: 30.5631,
            longitude: -90.7744,
            azimuths: [252.0, 162.0],
        },
    ];

    /// Latitudes sampled from pole to pole; twice as many longitudes once around.
    pub const SKY_SAMPLES: usize = 61;
    pub const SKY_COLUMNS: usize = 2 * SKY_SAMPLES - 1;

    /// The latitude of a row of the sky, in degrees.
    pub fn latitude(row: usize) -> f64 {
        -90.0 + 180.0 * row as f64 / (SKY_SAMPLES - 1) as f64
    }

    /// The longitude of a column of the sky, in degrees.
    pub fn longitude(column: usize) -> f64 {
        -180.0 + 360.0 * column as f64 / (SKY_COLUMNS - 1) as f64
    }

    /// The frame of each direction on the sky, row by row from the south pole: its first axis
    /// to the direction, the others across.
    pub fn sky_grid() -> Vec<Frame> {
        (0..SKY_SAMPLES * SKY_COLUMNS)
            .map(|k| {
                let (row, column) = (k / SKY_COLUMNS, k % SKY_COLUMNS);
                earth_frame(latitude(row).to_radians(), longitude(column).to_radians())
            })
            .collect()
    }

    /// The free masses on the ring.
    pub const MASSES: usize = 24;
    /// The strain drawn on the ring, far beyond any real one so that it shows.
    pub const STRAIN_SHOWN: f64 = 0.3;

    /// A ring of free masses across a wave from straight above the site, stretched by the plus
    /// strain at the polarization angle: straight overhead, the axes across the wave are the
    /// site's east and north.
    pub fn ring(site: Frame, angle: f64) -> Vec<Offset> {
        let (east, north) = (site >> y(), site >> z());
        let [overhead, _] = wave_strains(polarized_frame(site, angle));
        (0..MASSES)
            .map(|k| {
                let turn = core::f64::consts::TAU * k as f64 / MASSES as f64;
                let rest = (plane(east, north) * (-turn / 2.0)).exp() >> along(east);
                // The slice that reads the stretch, as the displacement it reads as one.
                rest + along(overhead.of(rest)) * STRAIN_SHOWN
            })
            .collect()
    }
}

use ligo::*;

/// One loop: the polarization turns half around.
const SECONDS: f32 = 6.0;
/// How far the arms reach on the ring.
const ARM_REACH: f64 = 1.25;

/// What the frames share: the sky's frames, and the maps that do not change: Hanford's
/// sensitivity, the network's, and the cosine between the detectors' response pairs.
struct Sky {
    frames: Vec<Frame>,
    hanford: Vec<f64>,
    network: Vec<f64>,
    alike: Vec<f64>,
}

fn sky_maps() -> Sky {
    let frames = sky_grid();
    let arms = DETECTORS.map(|d| d.arms());
    let pairs: Vec<[Responses; 2]> = frames
        .iter()
        .map(|f| arms.map(|a| responses(a, *f)))
        .collect();
    Sky {
        hanford: pairs
            .iter()
            .map(|[h, _]| directional_sensitivity(*h))
            .collect(),
        network: pairs
            .iter()
            .map(|[h, l]| {
                Responses::new(directional_sensitivity(*h), directional_sensitivity(*l)).norm()
            })
            .collect(),
        alike: pairs
            .iter()
            .map(|[h, l]| (h.normalized() | l.normalized()).s())
            .collect(),
        frames,
    }
}

/// A sky map's value at a longitude and latitude in degrees, interpolated between its samples.
fn sample(values: &[f64], longitude_deg: f32, latitude_deg: f32) -> f64 {
    let column = (f64::from(longitude_deg) + 180.0) / 360.0 * (SKY_COLUMNS - 1) as f64;
    let row = (f64::from(latitude_deg) + 90.0) / 180.0 * (SKY_SAMPLES - 1) as f64;
    plot::bilinear(values, SKY_COLUMNS, column, row)
}

/// A map over the sky in `rect`: each value through `colour`, a faint graticule, and the sites.
fn sky_panel(
    c: &mut Canvas,
    rect: Rect,
    title: &str,
    values: &[f64],
    colour: impl Fn(f64) -> Light + Sync,
) {
    let ax = Axes::new(rect, [-180.0, 180.0], [-90.0, 90.0]);
    ax.image(c, 1, |p| {
        let [longitude, latitude] = p.to_euclidean();
        Some(colour(sample(values, longitude, latitude)))
    });
    let faint = palette::INK.faded(0.12);
    let meridians = (-2..=2).map(|k| {
        let lon = 60.0 * k as f32;
        [Point2::xy(lon, -90.0), Point2::xy(lon, 90.0)]
    });
    let parallels = (-1..=1).map(|k| {
        let lat = 45.0 * k as f32;
        [Point2::xy(-180.0, lat), Point2::xy(180.0, lat)]
    });
    let graticule: Vec<[Point2; 2]> = meridians.chain(parallels).collect();
    ax.stroke(c, &graticule, 0.8, faint);
    for d in &DETECTORS {
        let at = Point2::xy(d.longitude as f32, d.latitude as f32);
        ax.scatter(c, &[at], Marker::Star, 9.0, palette::SKY);
    }
    let r = ax.rect;
    c.polyline(
        &[r.lo, r.top_right(), r.hi, r.bottom_left()],
        1.0,
        palette::GRID,
        true,
    );
    let size = (rect.height() / 12.0).clamp(5.0, 11.0);
    let above = r.lo + Point2::direction(0.0, -size * 0.6);
    c.text(title, above, size, palette::INK, Align::Left);
}

/// The signed colour map: blue for minus one, red for plus one.
fn signed(value: f64) -> Light {
    colormap::rdbu((0.5 + 0.5 * value) as f32)
}

/// The ring of free masses across a wave from overhead, at rest and stretched, with the
/// detector's arms, seen from above: east to the right, north up.
fn draw_ring(c: &mut Canvas, rect: Rect, angle: f64) {
    let detector = &DETECTORS[0];
    let site = detector.site();
    // East and north of a displacement at the site: its readings by the site's two slices.
    let (east, north) = (site >> spacetime::y(), site >> spacetime::z());
    let level = |d: Direction| Point2::xy((east & d).s() as f32, (north & d).s() as f32);
    // A square view, so that the stretched ring and the arms fit across as well as up.
    let side = rect.width().min(rect.height());
    let square = Rect::around(rect.centre(), Point2::direction(side / 2.0, side / 2.0));
    let ax = Axes::equal(square, ORIGIN2, 1.5);
    let rest = circle(ORIGIN2, 1.0, 96);
    ax.polyline(c, &rest, 1.0, palette::GRID.faded(1.5));
    for arm in detector.arms() {
        ax.line(c, ORIGIN2, level(arm * ARM_REACH), 4.0, palette::ORANGE);
    }
    let mut masses: Vec<Point2> = ring(site, angle).into_iter().map(level).collect();
    ax.scatter(c, &masses, Marker::Dot, 6.0, palette::SKY);
    masses.push(masses[0]);
    ax.polyline(c, &masses, 1.0, palette::SKY.faded(0.5));
    let size = (rect.height() / 26.0).clamp(6.0, 13.0);
    let below = rect.bottom_middle() + Point2::direction(0.0, -size * 0.5);
    let degrees = angle.to_degrees();
    let readout = format!("POLARIZATION {degrees:5.1} DEG");
    c.text(&readout, below, size, palette::INK, Align::Center);
    let above = rect.top_middle() + Point2::direction(0.0, size * 1.2);
    let title = format!("FREE MASSES ABOVE {}", detector.name);
    c.text(&title, above, size, palette::INK, Align::Center);
}

fn draw(c: &mut Canvas, s: &Sky, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let angle = f64::from(t / SECONDS) * core::f64::consts::PI;
    let top = h * 0.16;
    draw_ring(c, Rect::new(w * 0.02, top, w * 0.34, h - h * 0.04), angle);

    // Hanford's response to the plus strain at the polarization angle, as it turns.
    let arms = DETECTORS[0].arms();
    let plus_responses: Vec<f64> = s
        .frames
        .iter()
        .map(|f| arm_response(arms, wave_strains(polarized_frame(*f, angle))[0]))
        .collect();
    let maps = Rect::new(w * 0.37, top, w * 0.99, h - h * 0.03);
    let cell = |i: usize, j: usize| {
        maps.part(
            0.5 * i as f32,
            0.5 * j as f32,
            0.5 * (i + 1) as f32,
            0.5 * (j + 1) as f32,
        )
        .inset(6.0, 22.0, 6.0, 8.0)
    };
    let sensitive = |v: f64| colormap::inferno(v as f32);
    sky_panel(
        c,
        cell(0, 0),
        "HANFORD, PLUS STRAIN",
        &plus_responses,
        signed,
    );
    sky_panel(c, cell(1, 0), "HANFORD SENSITIVITY", &s.hanford, sensitive);
    // The network's sensitivity is at most the length of two unit sensitivities, √2.
    let most = Responses::new(1.0, 1.0).norm();
    let network = |v: f64| colormap::inferno((v / most) as f32);
    sky_panel(c, cell(0, 1), "NETWORK SENSITIVITY", &s.network, network);
    sky_panel(
        c,
        cell(1, 1),
        "ALIKE: -1 OPPOSITE, +1 SAME",
        &s.alike,
        signed,
    );
    caption(
        c,
        "LIGO: GRAVITATIONAL-WAVE ANTENNA PATTERNS",
        "STA: A STRAIN TAKES OFFSETS TO THEIR READINGS; THE RESPONSES TURN AT TWICE THE POLARIZATION",
    );
}

fn main() {
    run_with(Anim::new("ligo", SECONDS).size(960, 540), sky_maps, draw);
}

#[cfg(test)]
mod tests {
    use super::ligo::*;
    use super::sky_maps;
    use super::spacetime::{t, x};
    use gax_numga_examples::signal::phasor;

    /// For arms along two horizontal axes at the pole, a wave from polar angle `θ` and azimuth
    /// `φ` from the first arm is seen with the squared sensitivity
    /// `((1 + cos²θ) / 2)² cos²2φ + cos²θ sin²2φ` (within the 1e-12 of `35797de`; numga's head
    /// asks 1e-10), and the arms lie in the observer's space, the head's new fact.
    #[test]
    #[allow(clippy::disallowed_methods)] // the closed form it is checked against
    fn the_pole_detector_matches_the_analytic_antenna_pattern() {
        let pole = earth_frame(core::f64::consts::FRAC_PI_2, 0.0);
        let arms = detector_arms(pole, [0.0, 90f64.to_radians()]);
        for i in 0..9 {
            let latitude = (-80.0 + 20.0 * i as f64).to_radians();
            for j in 0..13 {
                let longitude = (-170.0 + 340.0 * j as f64 / 12.0).to_radians();
                let seen =
                    directional_sensitivity(responses(arms, earth_frame(latitude, longitude)));
                let (polar, azimuth) = (core::f64::consts::FRAC_PI_2 - latitude, longitude);
                let (c, c2, s2) = (polar.cos(), (2.0 * azimuth).cos(), (2.0 * azimuth).sin());
                let expected = ((1.0 + c * c) / 2.0).powi(2) * c2 * c2 + c * c * s2 * s2;
                assert!((seen * seen - expected).abs() < 1e-12, "{seen} {expected}");
            }
        }
        for arm in arms {
            assert!((t() & arm).s().abs() < 1e-12);
            assert!((arm.norm() - 1.0).abs() < 1e-12);
        }
    }

    /// The smallest turn that carries the unit displacement `from` to the unit displacement
    /// `to`: the square root of their ratio.
    fn turning(from: Offset, to: Offset) -> Frame {
        (to * from.inverse()).sqrt()
    }

    /// numga's scenario checks: straight overhead each detector the sensitivity is one, and
    /// nowhere is it more; a wave along the line halfway between the arms, in their plane, is
    /// not seen at all; turning the axes across the wave by an angle mixes plus and cross by
    /// twice that angle; over most of the sky the two detectors read a wave with opposite
    /// signs. At the 1e-12 of `35797de` (the head asks 1e-10); the scenario's arms too lie in
    /// the observer's space.
    #[test]
    fn scenes_pass_their_checks() {
        let sky = sky_maps();
        for d in &DETECTORS {
            let arms = d.arms();
            assert!(arms.iter().all(|arm| (t() & *arm).s().abs() < 1e-12));
            assert!((directional_sensitivity(responses(arms, d.site())) - 1.0).abs() < 1e-12);
            let halfway = (arms[0] + arms[1]).normalized();
            let blind = turning(along(x()), halfway);
            // The frame's first axis is the bisector.
            assert!((along(blind >> x()) - halfway).norm() < 1e-12);
            assert!(directional_sensitivity(responses(arms, blind)) < 1e-12);
        }
        assert!(sky.hanford.iter().all(|s| *s <= 1.0 + 1e-12));
        let arms = DETECTORS[0].arms();
        for k in 0..12 {
            let angle = core::f64::consts::PI * k as f64 / 12.0;
            let mix = phasor(2.0 * angle);
            for frame in sky.frames.iter().step_by(37) {
                let [plus, cross] = responses(arms, *frame).c;
                let turned = arm_response(arms, wave_strains(polarized_frame(*frame, angle))[0]);
                assert!((turned - (plus * mix.e20() + cross * mix.e01())).abs() < 1e-12);
            }
        }
        let opposite = sky.alike.iter().filter(|a| **a < -0.5).count();
        assert!(opposite as f64 > 0.9 * sky.alike.len() as f64);
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::sky_maps(), 0.5);
    }
}
