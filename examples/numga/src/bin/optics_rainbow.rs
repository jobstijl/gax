//! numga's `optics/rainbow`: sunlight refracted into a raindrop, reflected inside it once or
//! twice, and refracted out again, in the spacetime of the drop's cross-section (`x+y+t-`).
//!
//! Sunlight entering a spherical drop is bent at its surface, reflected from the back and bent
//! again on the way out, and comes back towards the sun turned by an angle that depends on how
//! far from the centre it entered. That angle has an extreme: light entering near one distance
//! leaves at nearly one angle and piles up into the bow, about 42 degrees from the point
//! opposite the sun. Light reflected twice has its own extreme near 51 degrees, the fainter
//! secondary bow, and none leaves between the two: Alexander's dark band. Water bends blue light
//! more than red, so each colour has its bow at its own angle.
//!
//! Light is its wave's vector, the gradient of its phase: wavenumbers along `x` and `y` and a
//! frequency along `t`, a vector of spacetime, extrinsic. In air it is null, `x - t` for
//! sunlight; in water of index `n` its wavenumber is `n` times its frequency. A face of the
//! drop is a plane of space, a vector too; directions, and the points of the drop's surface as
//! directions from its centre, are their duals, antivectors, intrinsic. At a face the wave's
//! crests match on both sides: the reflection `face >> wave` reverses only the wavenumber across
//! the face, so half the sum of a wave and its reflection is what crossing keeps, the wavenumber
//! along the surface and the frequency at once, and the medium's index fixes the wavenumber
//! across. That is Snell's law without an angle, and Fresnel's coefficients read the same two
//! wavenumbers across. Inside a circle every chord meets the rim at the same angle at both ends,
//! so each point where the light meets the surface, and each wave's vector, is the last one
//! turned about the centre by one rotor: the path inside the drop is the powers of one turn.
//!
//! The animation shows numga's two: light swept across the drop beside the angle each colour
//! leaves at against where it entered, and the double bow on the sky opposite the sun, the light
//! of 4000 rays per colour gathered into rings of a twentieth of a degree and spread over the
//! sun's disc.
//!
//! The formulation is numga `6e6dbaa4`'s; up to `35797de` the unit (and this port) kept unit
//! directions in VGA3D and divided their part along the surface by the index. The directions
//! and the fractions of light are the same numbers (`fixtures/numga_rainbow.txt`). numga's test
//! of Descartes's angles, which the head keeps only in its `main()`, stays a test here.

use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, palette, run_with,
    shared::optics_spectrum as spectrum, signal::frame,
};

mod rainbow {
    use gax::sta2d::{Even, Spatial, Vector, intrinsic};
    use gax::{Unit, vga2d};

    /// A wave's vector, the gradient of its phase: the wavenumbers along `x` and `y`, and the
    /// frequency along `t`.
    pub type Wavevector = Vector;
    /// A plane of space: a face of the drop's surface, by its unit normal.
    pub type Face = Spatial;
    /// A direction, or a point of the drop's surface as the direction from its centre: the dual
    /// of a face, an antivector, intrinsic.
    pub type Direction = intrinsic::Temporal;
    /// A turn about the drop's centre.
    pub type Turn = Unit<Even>;

    /// The planes `x` and `y`, which read a direction's parts.
    pub fn x() -> Face {
        Spatial::new(1.0, 0.0)
    }
    pub fn y() -> Face {
        Spatial::new(0.0, 1.0)
    }

    /// The direction in time of an observer at rest with the drop, numga's `-mv.t.dual()`: a
    /// wave's vector joined with it reads the wave's frequency (as minus it, with `t` negative).
    pub fn time() -> intrinsic::Bivector {
        -Vector::new(0.0, 0.0, 1.0).hodge()
    }

    /// The direction sunlight travels, and the direction up, square to it.
    pub fn forward() -> Direction {
        x().hodge()
    }
    pub fn up() -> Direction {
        y().hodge()
    }

    /// Sunlight of unit frequency: a null wave along `x`.
    pub fn sunlight_wave() -> Wavevector {
        Vector::new(1.0, 0.0, -1.0)
    }

    /// The face across a direction: numga's `dual_inverse`.
    pub fn face(direction: Direction) -> Face {
        direction.hodge_inverse()
    }

    /// The reflection in a face, whatever its size.
    // FINDING: sta2d's `Spatial`, a part of its vectors, is no versor of `>>`: a face reflects
    // as the `Vector` it is cast to.
    pub fn mirror(face: Face) -> Unit<Vector> {
        face.cast::<Vector>().unit()
    }

    /// A direction of space after a reflection in a face or a turn in space.
    // FINDING: sta2d's sandwiches return a `Temporal` as a whole `Bivector` (a boost would
    // leave space), and it has no kind for the rotors of space alone, whose sandwiches would
    // keep the part: the direction is cast back.
    pub fn spatial(moved: intrinsic::Bivector) -> Direction {
        moved.cast::<Direction>()
    }

    /// A direction's parts along `x` and `y`.
    pub fn parts(direction: Direction) -> [f64; 2] {
        [(x() & direction).s(), (y() & direction).s()]
    }

    /// A size from its square: a wavenumber from the medium's law, a leg from the hypotenuse.
    #[allow(clippy::disallowed_methods)] // a scalar law's root, not a length of the geometry
    fn root(squared: f64) -> f64 {
        squared.sqrt()
    }

    /// The wave's vector after crossing the unit `face` into a medium of refractive `index`
    /// (one for air): the wavenumber along the surface and the frequency are kept, and the
    /// wavenumber across, along the face, is what brings the whole to `index` times the
    /// frequency.
    pub fn refracted_wavevector(wave: Wavevector, face: Face, index: f64) -> Wavevector {
        // The reflection reverses the part across the face alone: half the sum is the rest.
        let kept = (wave + (mirror(face) >> wave)) * 0.5;
        let frequency = (wave & time()).s();
        // `kept` squares to its wavenumber squared less the frequency squared.
        let across = root((index * index - 1.0) * frequency * frequency - kept.norm_squared());
        kept + face * across
    }

    /// Where light along the unit `sunlight`, passing the centre of the unit drop at `offset`
    /// square to it, meets the drop: the point on its sunlit side.
    pub fn entry_point(sunlight: Direction, offset: Direction) -> Direction {
        offset - sunlight * root(1.0 - offset.antinorm_squared())
    }

    /// The turn about the drop's centre carrying a point where light meets the surface from
    /// inside, and the wave arriving there, to the next point and the next wave.
    pub fn bounce_rotor(vertex: Direction, wave: Wavevector) -> Turn {
        // The chord the wave runs along, as the plane across it: reflected in it, the point
        // keeps its distance from the chord's middle and lands on the chord's other end.
        let chord = mirror(wave.cast::<Face>());
        let next = spatial(chord >> vertex);
        // The rotor taking one unit direction to the other, in their plane.
        (next * vertex).sqrt()
    }

    /// The fraction of light a face reflects, polarized across and along the plane of incidence
    /// (Fresnel's coefficients), from the wavenumbers across the face of the wave arriving and
    /// of the wave refracted into the medium of refractive `index`.
    pub fn fresnel_reflectances(
        incident: Wavevector,
        refracted: Wavevector,
        face: Face,
        index: f64,
    ) -> (f64, f64) {
        let (arriving, entering) = ((incident | face).s(), (refracted | face).s());
        let across = (arriving - entering) / (arriving + entering);
        let dense = index * index * arriving;
        let along = (dense - entering) / (dense + entering);
        (across * across, along * along)
    }

    /// Light leaving the drop after some reflections inside: where it leaves, the direction it
    /// leaves in, and the fraction of unpolarized sunlight leaving there.
    #[derive(Clone, Copy, Debug)]
    pub struct Exit {
        pub vertex: Direction,
        pub exit: Direction,
        pub passed: f64,
    }

    /// For each number of reflections inside the drop, from none up to `reflections`, the light
    /// leaving, of sunlight of unit frequency entering at `offset`.
    pub fn drop_paths(offset: Direction, index: f64, reflections: usize) -> Vec<Exit> {
        let mut vertex = entry_point(forward(), offset);
        let inward = face(-vertex);
        let mut inside = refracted_wavevector(sunlight_wave(), inward, index);
        // Every chord of a circle meets it at one angle at both ends: each point and wave
        // inside is the last one turned by the same rotor.
        let turn = bounce_rotor(vertex, inside);
        let (across, along) = fresnel_reflectances(sunlight_wave(), inside, inward, index);
        // The light transmitted into the drop and out again, in each polarization.
        let (mut passed_across, mut passed_along) = ((1.0 - across).powi(2), (1.0 - along).powi(2));
        (0..=reflections)
            .map(|_| {
                vertex = spatial(turn >> vertex);
                let leaving = refracted_wavevector(inside, face(vertex), 1.0);
                let exit = Exit {
                    vertex,
                    // In air the wave runs along its wavenumbers, a unit direction.
                    exit: leaving.cast::<Face>().hodge(),
                    passed: (passed_across + passed_along) / 2.0,
                };
                inside = turn >> inside;
                (passed_across, passed_along) = (passed_across * across, passed_along * along);
                exit
            })
            .collect()
    }

    /// The cosine of the angle from the point opposite the sun at which light leaving along
    /// `exit` is seen: looking back against it, from the sunlight's direction.
    pub fn sight_cosine(exit: Direction) -> f64 {
        -(x() & exit).s()
    }

    /// That angle in degrees.
    pub fn sight_angle(exit: Direction) -> f64 {
        // FINDING: sta2d's spatial kinds (`Spatial`, `intrinsic::Temporal`) have no
        // `angle_between`; the plane's own algebra reads it from the parts.
        let [along, across] = parts(-exit);
        vga2d::Vector::new(along, across)
            .angle_between(vga2d::Vector::new(1.0, 0.0))
            .to_degrees()
    }

    // --- scenarios

    /// The sunlight's wavelengths in nm, and the refractive index of water for each: Cauchy's
    /// fit, a constant and a term falling with the wavelength squared (nm²).
    pub const COLOURS: usize = 31;
    pub fn wavelength(colour: usize) -> f64 {
        400.0 + 300.0 * colour as f64 / (COLOURS - 1) as f64
    }
    pub fn index(colour: usize) -> f64 {
        1.3238 + 3140.0 / wavelength(colour).powi(2)
    }
    /// The index the swept light is drawn for, that of yellow light.
    pub const DRAWN_INDEX: f64 = 1.333;
    /// Rays across the drop's radius for the sky, frames of the sweep, rays of the bundle.
    pub const RAYS: usize = 4000;
    pub const FRAMES: usize = 144;
    pub const BUNDLE: usize = 48;
    /// Reflections inside: once for the primary bow, twice for the secondary.
    pub const REFLECTIONS: usize = 2;
    /// The sun's height and the width of its disc, in degrees.
    pub const SUN_ELEVATION: f64 = 12.0;
    pub const SUN_WIDTH: f64 = 0.53;

    /// Offsets at the middle of `count` equal steps across the drop's radius.
    pub fn offsets(count: usize) -> Vec<Direction> {
        (0..count)
            .map(|k| up() * ((k as f64 + 0.5) / count as f64))
            .collect()
    }

    /// The sky: per number of reflections (from one), per colour, per ray, the cosine of the
    /// angle from the point opposite the sun at which the light is seen, the angle in degrees,
    /// and the sunlight it carries, from the ring of offsets of its size.
    pub struct Sky {
        #[cfg_attr(not(test), allow(dead_code))] // numga's check of Descartes's angles
        pub cosines: Vec<Vec<Vec<f64>>>,
        pub angles: Vec<Vec<Vec<f64>>>,
        pub flux: Vec<Vec<Vec<f64>>>,
    }

    pub fn sky_bows(offsets: &[Direction], indices: &[f64]) -> Sky {
        let mut cosines = vec![vec![Vec::new(); indices.len()]; REFLECTIONS];
        let mut angles = cosines.clone();
        let mut flux = cosines.clone();
        for (colour, index) in indices.iter().enumerate() {
            for offset in offsets {
                let bows = drop_paths(*offset, *index, REFLECTIONS);
                for (order, bow) in bows[1..].iter().enumerate() {
                    cosines[order][colour].push(sight_cosine(bow.exit));
                    angles[order][colour].push(sight_angle(bow.exit));
                    flux[order][colour].push(bow.passed * offset.antinorm());
                }
            }
        }
        Sky {
            cosines,
            angles,
            flux,
        }
    }

    /// Every colour's index.
    pub fn indices() -> Vec<f64> {
        (0..COLOURS).map(index).collect()
    }

    /// Light at an offset as drawn: where it enters, and the light leaving after each number of
    /// reflections.
    #[derive(Clone, Debug)]
    pub struct Swept {
        pub entry: Direction,
        pub exits: Vec<Exit>,
    }

    pub fn ray_bundle(offsets: &[Direction]) -> Vec<Swept> {
        let swept = offsets.iter().map(|o| Swept {
            entry: entry_point(forward(), *o),
            exits: drop_paths(*o, DRAWN_INDEX, REFLECTIONS),
        });
        swept.collect()
    }
}

use rainbow::*;

/// The loop: numga's sweep, 144 frames of 40 ms.
const SECONDS: f32 = 5.76;
/// How far light is drawn outside the drop, in drop radii.
const RAY_LENGTH: f64 = 2.4;
/// The sky's rings, in degrees, the half width of its view, and the power its light is raised
/// to for display, brightening faint light more than bright.
const BIN: f64 = 0.05;
const BINS: usize = 1800;
const VIEW_HALF_WIDTH: f32 = 62.0;
const TONE: f32 = 0.65;
/// The intensity of the brightest ring.
const SKY_GAIN: f32 = 0.45;
/// Every so many rays of a colour's angle curve drawn.
const CURVE_STEP: usize = 10;

/// The data, computed once: the sweep and the bundle, each colour's angle curves, and the
/// light of the sky's rings.
struct Scenes {
    swept: Vec<Swept>,
    bundle: Vec<Swept>,
    /// Per order, per colour: (offset, angle in degrees) along the curve.
    curves: Vec<Vec<Vec<Point2>>>,
    /// The bows' extreme angles, in degrees.
    bows: [f64; 2],
    rings: Vec<Light>,
}

fn scenes() -> Scenes {
    let rays = offsets(RAYS);
    let sky = sky_bows(&rays, &indices());
    let curves = sky
        .angles
        .iter()
        .map(|per_colour| {
            per_colour
                .iter()
                .map(|angles| {
                    let along = angles.iter().enumerate().step_by(CURVE_STEP);
                    let points = along.map(|(k, a)| {
                        let height = (k as f64 + 0.5) / RAYS as f64;
                        Point2::xy(height as f32, *a as f32)
                    });
                    points.collect()
                })
                .collect()
        })
        .collect();
    let middle = COLOURS / 2;
    let extreme = |order: usize, pick: fn(f64, f64) -> f64, start: f64| {
        let angles = sky.angles[order][middle].iter().copied();
        angles.fold(start, pick)
    };
    Scenes {
        swept: ray_bundle(&offsets(FRAMES)),
        bundle: ray_bundle(&offsets(BUNDLE)),
        curves,
        bows: [extreme(0, f64::max, 0.0), extreme(1, f64::min, 180.0)],
        rings: rings(&sky),
    }
}

/// The light per solid angle in each ring of the sky about the point opposite the sun, as a
/// light: each colour's rays gathered into rings `BIN` degrees wide, spread over the sun's disc,
/// divided by the ring's size, summed in XYZ over the colours, and toned.
fn rings(sky: &Sky) -> Vec<Light> {
    // The sun's disc across, its profile a half circle.
    let half = (SUN_WIDTH / 2.0 / BIN) as i64;
    let disc: Vec<f64> = (-half..=half)
        .map(|k| {
            let across = 2.0 * k as f64 * BIN / SUN_WIDTH;
            #[allow(clippy::disallowed_methods)] // the sun's disc, a half circle's profile
            let height = (1.0 - across * across).max(0.0).sqrt();
            height
        })
        .collect();
    let total: f64 = disc.iter().sum();
    let mut xyz = vec![[0.0; 3]; BINS];
    for colour in 0..COLOURS {
        let mut ring = vec![0.0; BINS];
        for (angles, flux) in sky.angles.iter().zip(&sky.flux) {
            for (a, f) in angles[colour].iter().zip(&flux[colour]) {
                let bin = (a / BIN) as usize;
                if bin < BINS {
                    ring[bin] += f;
                }
            }
        }
        let matching = spectrum::matching(wavelength(colour));
        for (bin, sum) in xyz.iter_mut().enumerate() {
            let spread: f64 = disc
                .iter()
                .enumerate()
                .filter_map(|(k, d)| {
                    let from = (bin as i64 + k as i64 - half).clamp(-1, BINS as i64);
                    usize::try_from(from)
                        .ok()
                        .and_then(|i| ring.get(i))
                        .map(|r| r * d / total)
                })
                .sum();
            let angle = (bin as f64 + 0.5) * BIN;
            let size = gax_numga_examples::signal::wave(angle.to_radians());
            for (s, m) in sum.iter_mut().zip(matching) {
                *s += spread / size * m;
            }
        }
    }
    let brightest = xyz.iter().map(|c| c[1]).fold(0.0, f64::max);
    xyz.iter()
        .map(|c| {
            let luminance = (c[1] / brightest) as f32;
            let colour = spectrum::of_xyz(c.map(|v| v / brightest));
            // Toned: shown at the luminance raised to the tone's power.
            let gain = luminance.max(1e-6).powf(TONE - 1.0);
            colour.faded(SKY_GAIN * gain)
        })
        .collect()
}

/// The light of the sunlight, of light reflected once and twice, and of the drop.
fn sunlight() -> Light {
    palette::YELLOW
}
/// numga's ground, a dark green.
fn ground() -> Light {
    Light::from_srgb(0.08, 0.33, 0.18, 0.3)
}
fn primary() -> Light {
    palette::ORANGE
}
fn secondary() -> Light {
    palette::SKY
}

/// A point of the drop's cross-section along the sunlight and up, drawn.
fn flat(d: Direction) -> Point2 {
    let [along, across] = parts(d);
    Point2::xy(along as f32, across as f32)
}

/// One ray's path, reflected `order` times inside: from the sun to the drop, the points where it
/// meets the surface, and on past the drop.
fn ray(swept: &Swept, order: usize) -> Vec<Point2> {
    let sunward = swept.entry - forward() * RAY_LENGTH;
    let mut path = vec![flat(sunward), flat(swept.entry)];
    path.extend(swept.exits[..=order].iter().map(|e| flat(e.vertex)));
    let last = swept.exits[order];
    path.push(flat(last.vertex + last.exit * RAY_LENGTH));
    path
}

/// The drop's cross-section: the bundle's light leaving after one and two reflections, and the
/// swept light's paths.
fn draw_drop(c: &mut Canvas, rect: Rect, s: &Scenes, now: usize) {
    let ax = Axes::equal(rect, Point2::xy(0.0, 0.0), (RAY_LENGTH * 0.9) as f32);
    let circle = gax_numga_examples::points::circle(Point2::xy(0.0, 0.0), 1.0, 96);
    ax.fill(c, &circle, palette::BLUE.faded(0.06), 1.0);
    ax.polyline(c, &circle, 1.0, palette::BLUE.faded(0.8));
    for (order, light) in [(1, primary()), (2, secondary())] {
        for swept in &s.bundle {
            let path = ray(swept, order);
            ax.polyline(c, &path[path.len() - 2..], 0.5, light.faded(0.35));
        }
    }
    let swept = &s.swept[now];
    for (order, light) in [(2, secondary()), (1, primary())] {
        ax.polyline(c, &ray(swept, order)[1..], 1.3, light);
    }
    ax.polyline(c, &ray(swept, 1)[..2], 1.3, sunlight());
    c.text(
        "SUNLIGHT",
        ax.px(Point2::xy(-2.0, 1.95)),
        10.0,
        sunlight(),
        Align::Left,
    );
}

/// The angle each colour is seen at against the offset of the light, after one and two
/// reflections, with the swept light's marks.
fn draw_angles(c: &mut Canvas, rect: Rect, s: &Scenes, now: usize) {
    let ax = Axes::new(rect, [0.0, 1.0], [0.0, 90.0]);
    for order_curves in &s.curves {
        for (colour, curve) in order_curves.iter().enumerate() {
            let hue = spectrum::hue(wavelength(colour), 0.75);
            ax.polyline(c, curve, 0.6, hue.faded(0.22));
        }
    }
    for bow in s.bows {
        ax.line(
            c,
            Point2::xy(0.0, bow as f32),
            Point2::xy(1.0, bow as f32),
            0.8,
            palette::GRID,
        );
        let label = format!("{bow:.0}");
        let at = Point2::xy(0.02, bow as f32 + 2.0);
        ax.text(c, at, &label, 9.0, palette::INK, Align::Left);
    }
    let swept = &s.swept[now];
    let height = (now as f32 + 0.5) / FRAMES as f32;
    for (order, light) in [(1, primary()), (2, secondary())] {
        let at = Point2::xy(height, sight_angle(swept.exits[order].exit) as f32);
        ax.scatter(c, &[at], Marker::Dot, 8.0, light.whitened(0.3));
    }
    ax.frame(c, "", "OFFSET OF THE LIGHT", "ANGLE FROM OPPOSITE THE SUN");
}

/// The sky opposite the sun: each pixel the light of the ring at its angle from the point
/// opposite the sun (as on a chart about that point, where the angle is the distance), above
/// the ground, which hides the point by the sun's height.
fn draw_sky(c: &mut Canvas, rect: Rect, s: &Scenes) {
    let elevation = SUN_ELEVATION as f32;
    let (bottom, top) = (elevation - 6.0, elevation + VIEW_HALF_WIDTH * 0.8);
    let half = 0.5 * (top - bottom);
    let ax = Axes::equal(rect, Point2::xy(0.0, bottom + half), half);
    let opposite = Point2::xy(0.0, 0.0);
    let night = palette::BOTTOM.faded(1.5);
    ax.image(c, 1, |q| {
        let [_, height] = q.to_euclidean();
        if height < elevation {
            return Some(ground());
        }
        let angle = f64::from(q.distance(opposite));
        let ring = (angle / BIN) as usize;
        Some(s.rings.get(ring).map_or(night, |l| night + *l))
    });
    let corners = [rect.lo, rect.top_right(), rect.hi, rect.bottom_left()];
    c.polyline(&corners, 1.0, palette::GRID, true);
}

fn draw(c: &mut Canvas, s: &Scenes, t: f32) {
    backdrop(c);
    let now = frame((t / SECONDS).rem_euclid(1.0), FRAMES);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let top = Rect::new(0.0, h * 0.13, w, h * 0.55);
    draw_drop(c, top.column(0, 2).inset(8.0, 4.0, 8.0, 4.0), s, now);
    draw_angles(c, top.column(1, 2).inset(48.0, 18.0, 24.0, 30.0), s, now);
    let sky = Rect::new(w * 0.08, h * 0.6, w * 0.92, h * 0.97);
    draw_sky(c, sky, s);
    let at = sky.top_middle() - Point2::direction(0.0, 5.0);
    let title = "THE DOUBLE BOW OPPOSITE THE SUN, AND ALEXANDER'S DARK BAND BETWEEN";
    c.text(title, at, 10.0, palette::INK, Align::Center);
    caption(
        c,
        "THE RAINBOW: A RAINDROP'S PATHS AS POWERS OF ONE TURN",
        "A FACE KEEPS (K + FACE >> K) / 2 OF A WAVE'S VECTOR; THE INDEX FIXES THE REST (X+Y+T-)",
    );
}

fn main() {
    run_with(Anim::new("rainbow", SECONDS).size(960, 540), scenes, draw);
}

#[cfg(test)]
mod tests {
    use super::rainbow::*;
    use gax::ApproxEq;
    use gax::sta2d::Vector;
    use gax_numga_examples::fixture::Fixture;
    use gax_numga_examples::testing::larger;

    fn planar(direction: Direction, [along, across]: [f64; 2]) -> f64 {
        let [a, b] = parts(direction);
        larger((a - along).abs(), (b - across).abs())
    }

    /// numga's numbers: two rays through a drop of the drawn index, and the sky's cosines and
    /// fluxes of the two bows for the first and the last colour.
    #[test]
    fn paths_are_numgas() {
        let fixture = Fixture::parse(include_str!("../../fixtures/numga_rainbow.txt"));
        let offsets: Vec<Direction> = fixture
            .numbers("offsets")
            .iter()
            .map(|o| up() * *o)
            .collect();
        // numga's time reads sunlight's frequency as minus one.
        assert_eq!(
            (sunlight_wave() & time()).s(),
            fixture.numbers("frequency")[0]
        );
        let mut entries = fixture.rows::<2>("entries");
        let mut waves = fixture.rows::<3>("inside_waves");
        let mut reflectances = fixture.rows::<2>("reflectances");
        let mut vertices = fixture.rows::<2>("vertices");
        let mut exits = fixture.rows::<2>("exits");
        let mut passed = fixture.numbers("passed").iter();
        for offset in &offsets {
            let vertex = entry_point(forward(), *offset);
            assert!(planar(vertex, entries.next().expect("an entry")) < 1e-14);
            let inward = face(-vertex);
            let inside = refracted_wavevector(sunlight_wave(), inward, DRAWN_INDEX);
            let [kx, ky, frequency] = waves.next().expect("a wave");
            let read = [
                (inside & forward()).s(),
                (inside & up()).s(),
                (inside & time()).s(),
            ];
            let miss = [kx, ky, frequency]
                .into_iter()
                .zip(read)
                .map(|(w, r)| (w - r).abs());
            assert!(miss.fold(0.0, larger) < 1e-14);
            let (across, along) =
                fresnel_reflectances(sunlight_wave(), inside, inward, DRAWN_INDEX);
            let [want_across, want_along] = reflectances.next().expect("reflectances");
            assert!((across - want_across).abs() < 1e-14 && (along - want_along).abs() < 1e-14);
            for bow in drop_paths(*offset, DRAWN_INDEX, REFLECTIONS) {
                assert!(planar(bow.vertex, vertices.next().expect("a vertex")) < 1e-13);
                assert!(planar(bow.exit, exits.next().expect("an exit")) < 1e-13);
                assert!((bow.passed - passed.next().expect("a share")).abs() < 1e-14);
            }
        }
        let sky = sky_bows(&offsets, fixture.numbers("sky_indices"));
        let flat = |per_order: &Vec<Vec<Vec<f64>>>| -> Vec<f64> {
            per_order.iter().flatten().flatten().copied().collect()
        };
        for (ours, key) in [(&sky.cosines, "sky_cosines"), (&sky.flux, "sky_flux")] {
            let (ours, numga) = (flat(ours), fixture.numbers(key));
            assert_eq!(ours.len(), numga.len());
            let miss = ours.iter().zip(numga).map(|(a, b)| (a - b).abs());
            assert!(miss.fold(0.0, larger) < 1e-13);
        }
    }

    /// Each bow lies where the angle of the light leaving is stationary, Descartes's angle:
    /// after one reflection the largest from the point opposite the sun, after two the
    /// smallest, for every colour. (numga's test up to `35797de`; the head keeps it in its
    /// `main()`.)
    #[test]
    fn bows_lie_at_descartes_angles() {
        let sky = sky_bows(&offsets(RAYS), &indices());
        for colour in 0..COLOURS {
            let n = index(colour);
            for (order, cosines) in sky.cosines.iter().enumerate() {
                let k = (order + 1) as f64;
                #[allow(clippy::disallowed_methods)] // the closed form, Descartes's
                let deflection = {
                    let incidence = ((n * n - 1.0) / (k * (k + 2.0))).sqrt().acos();
                    let refraction = (incidence.sin() / n).asin();
                    2.0 * (incidence - refraction) + k * (core::f64::consts::PI - 2.0 * refraction)
                };
                #[allow(clippy::disallowed_methods)]
                let expected = -deflection.cos();
                let each = cosines[colour].iter().copied();
                let extreme = if order == 0 {
                    each.fold(1.0, f64::min)
                } else {
                    each.fold(-1.0, larger)
                };
                assert!((extreme - expected).abs() <= 1e-6, "{colour} {order}");
            }
        }
        // Each fraction of sunlight is less after more reflections.
        for colour in 0..COLOURS {
            let (once, twice) = (&sky.flux[0][colour], &sky.flux[1][colour]);
            assert!(once.iter().zip(twice).all(|(a, b)| b < a));
        }
    }

    /// numga's test: each wave inside, turned by the bounce, is the last one reflected off the
    /// surface where they meet, in its wavenumbers and with its frequency untouched, and the
    /// light meets the surface at one angle at both ends of every chord.
    #[test]
    fn internal_bounces_reflect_across_the_surface_and_keep_chord_angles() {
        for k in 0..7 {
            let offset = up() * (0.1 + 0.85 * k as f64 / 6.0);
            let vertex = entry_point(forward(), offset);
            let inward = face(-vertex);
            let inside = refracted_wavevector(sunlight_wave(), inward, 1.333);
            let turn = bounce_rotor(vertex, inside);
            let next_face = face(spatial(turn >> vertex));
            let residual = (turn >> inside) - (mirror(next_face) >> inside);
            assert!(residual.cast::<Face>().norm() < 1e-12);
            assert!((residual & time()).s().abs() < 1e-12);
            let across = |f: Face| (inside | f).s();
            assert!((across(inward) - across(next_face)).abs() < 1e-12);
        }
    }

    /// Crossing a face keeps the frequency and the wavenumber along the surface, and leaves
    /// the wave with the medium's wavenumber, the index times the frequency: Snell's law, the
    /// sines of the angles from the normal in the ratio of the indices. Crossing back out
    /// through the same face gives the sunlight again.
    #[test]
    fn refraction_keeps_the_frequency_and_the_wavenumber_along_the_surface() {
        let n = 1.333;
        for k in 0..7 {
            let offset = up() * (0.1 + 0.85 * k as f64 / 6.0);
            let vertex = entry_point(forward(), offset);
            let inward = face(-vertex);
            let (sun, inside) = (
                sunlight_wave(),
                refracted_wavevector(sunlight_wave(), inward, n),
            );
            assert!(((sun & time()).s() - (inside & time()).s()).abs() < 1e-15);
            // The wavenumber along the surface: the size of the wave's meet with the face.
            let surface = |wave: Vector| (wave.cast::<Face>() ^ inward).norm();
            assert!((surface(sun) - surface(inside)).abs() < 1e-14);
            // Sunlight is null; in water the wave's vector squares to `(n² − 1) frequency²`.
            assert!(sun.norm_squared().abs() < 1e-15);
            assert!((inside.norm_squared() - (n * n - 1.0)).abs() < 1e-13);
            // Snell: the sines of the angles from the normal, the offset on the way in, are as
            // the indices.
            let wavenumber = inside.cast::<Face>().norm();
            assert!((wavenumber - n).abs() < 1e-13);
            let (sine, sine_inside) = (surface(sun), surface(inside) / wavenumber);
            assert!((sine - offset.antinorm()).abs() < 1e-13);
            assert!((sine - n * sine_inside).abs() < 1e-13);
            // The wave runs into the drop, against the point's direction from the centre, and
            // crossing the same face back into air it is sunlight again.
            assert!((inside & vertex).s() < 0.0);
            let back = refracted_wavevector(inside, inward, 1.0);
            assert!(back.max_abs_diff(&sun) < 1e-13);
        }
    }

    /// The light leaving is a unit direction.
    #[test]
    fn the_light_leaving_is_a_unit_direction() {
        for swept in ray_bundle(&offsets(FRAMES)) {
            for e in &swept.exits {
                assert!((e.exit.antinorm_squared() - 1.0).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::scenes(), 0.5);
    }
}
