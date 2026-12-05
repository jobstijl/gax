//! numga's `relativity/kerr`: light around a rotating black hole, in the spacetime algebra
//! (STA, `x+y+z+t-`) and in gauge theory gravity. Events and the directions between them are
//! antivectors; a ray's momentum is a vector, which pairs with a direction to a number. The
//! geometry is a flat background and a position gauge field that carries the directions of a
//! local frame, measured flat, to those of the Kerr geometry: the identity plus the profile
//! `H` times the null dyad, `d ↦ d + H l (l♭ ∨ d)`, whose inverse is the identity less the
//! dyad, as the dyad squares to zero. A ray's Hamiltonian is minus half the flat square of its
//! momentum, raised and carried into the local frame. Its momentum derivative is the ray's
//! tangent, and minus its position derivative the momentum's rate, without component
//! equations: the profile's gradient is a vector, the null direction's derivative a map from
//! a step to its change, and the gradient of `p ∨ l` that map's adjugate applied to `p`. The
//! rotation gauge field is the plane the local frame turns in per step along a direction; its
//! commutator carries the camera's screen along each ray. Units set G and c to one; the spin,
//! intrinsic, the patch of the plane the hole turns in, has magnitude J/M. Ingoing
//! Kerr–Schild coordinates cover the future horizon.
//!
//! A coordinate-static camera traces rays back from its pixels until each is captured or
//! escapes. The disk takes a share of each ray it crosses, by its optical depth along the ray.
//! Each crossing glows as a blackbody at the disk's temperature (Page and Thorne) times the
//! ratio of the frequency the camera sees to the one the orbiting gas emits; the light is
//! polarized across the gas's azimuthal magnetic field, a coherency map from the screen's
//! slices to its directions that an analyzer reads.
//!
//! The animation: on the left, equatorial rays as the spin sweeps from -0.8 M to 0.8 M and
//! back (the dark disc is the horizon); on the right, the camera's view 75° from the spin axis,
//! the disk's gas orbiting (its clumps carried along their orbits) over the lensed sky, and
//! below it the same view through a polarizer whose axis turns half a turn per loop.
//!
//! numga keeps the metric formulation it replaced, the metric and its Christoffel connection,
//! and sets the two side by side in a comparison notebook; here it is `metric.rs`, and the
//! notebook's checks are its tests: the same rays to 1e-8, the same pixels, temperatures and
//! polarization. numga's GPU variant renders the same camera in a WGSL shader; the CPU canvas
//! stands in for it, and its shader tests are not ported.
//!
//! Since `6e6dbaa4` numga has a third formulation, `coframe.rs` here: the coframe (the gauge
//! field's inverse) and its exterior derivative give the Levi-Civita connection by algebra, a
//! map from a direction to the bivector that turns frames along it, built from maps of maps
//! (an adjugate, the outermorphism onto planes, a trace over a pair of slots). A ray is its
//! event and its null heading in the local frame, and the heading and the camera's screen are
//! turned by Lorentz rotors, so they stay null and orthonormal to rounding. Its tests are
//! numga's four, against both other formulations; the small view at the bottom is the same
//! camera traced that way.
//!
//! Differences from numga: numga's screen directions and slices (`X Y` and `x y`) are STA's slot
//! declarations `Screen` and `ScreenSlice`, which take part in no product, so the coherency's
//! output and the polarization are held as trivectors; numga's batched loops become one loop per ray;
//! the colours of the disk are gax-colour's Planckian locus at the visible luminance of
//! Planck's law (numga integrates the spectrum against the CIE matching functions), and the
//! sky is a star catalogue looked up by direction rather than a texture. Reference: Pelle et
//! al., Skylight (2022), equations 24–26,
//! <https://academic.oup.com/mnras/article/515/1/1316/6631564>.
//!
//! `kerr.rs` holds the geometry and the rays, `disk.rs` the disk, `metric.rs` the metric
//! formulation, `coframe.rs` the coframe's, `scenes.rs` numga's two scenes, and `emission.rs`
//! the colours of the disk's and the sky's light.

mod coframe;
mod disk;
mod emission;
mod kerr;
mod metric;
mod scenes;

use disk::{Crossing, Resolution};
use emission::{Clumps, Sky, blackbody, blackbody_colour, emissivity, flowing_waves};
use gax::{vga2d, vga3d};
use gax_numga_examples::points;
use gax_numga_examples::signal::phasor;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, ORIGIN2, Point2, Rect, backdrop, caption, colormap, light,
    palette, par_map, run_with,
};
use kerr::{D, read, space, unit_length, x, y, z};
use scenes::Glint;

/// The loop, numga's 80 frames of 80 ms: the spin sweeps there and back, the polarizer turns
/// half a turn, and the disk's gas turns through [`scenes::FLOW_TIME`].
const SECONDS: f32 = 6.4;
/// The animation's frames per loop, numga's 160: the sweep traces half of them and one more
/// at start-up, as numga's, and plays them forward and back.
const SWEEP_FRAMES: usize = 160;
/// The camera's pixels, numga's: 68 000 rays, traced at start-up.
const CAMERA_SIZE: [usize; 2] = [320, 213];
/// The pixels of the same camera traced by the coframe formulation, for the small view.
const COFRAME_SIZE: [usize; 2] = [96, 64];
/// A star's image is this share of a pixel wide (numga's is that share of a texel of its sky
/// texture).
const STAR_WIDTH: f64 = 0.6;
/// The temperature scale's brightness.
const BAR_LUMINANCE: f32 = 0.25;

/// A disk crossing ready to colour: the pixel it lights, the glint, and its light before the
/// texture.
struct Shine {
    pixel: usize,
    glint: Glint,
    glow: Light,
}

/// A camera's view: its disk crossings, and the sky's light in each pixel.
struct View {
    shines: Vec<Shine>,
    sky: Vec<Light>,
}

/// What the frames share: the sweep's equatorial paths at each spin, as points of the plane,
/// the camera's view, the same by the coframe formulation, and the disk's clumps.
struct Scene {
    sweep: Vec<Vec<Vec<Point2>>>,
    view: View,
    coframe: View,
    clumps: Clumps,
}

/// An event's place in the equatorial plane, for drawing: its readings by the slices `x`
/// and `y`.
fn on_plane(event: D) -> Point2 {
    Point2::xy(read(x(), event) as f32, read(y(), event) as f32)
}

/// The sweep's step at a frame: forward over the first half of the loop, then back.
fn sweep_step(frame: usize) -> usize {
    let half = SWEEP_FRAMES / 2;
    if frame <= half {
        frame
    } else {
        SWEEP_FRAMES - frame
    }
}

/// The sweep's paths, at each of its spins.
fn sweep_paths() -> Vec<Vec<Vec<Point2>>> {
    let steps: Vec<usize> = (0..=SWEEP_FRAMES / 2).collect();
    par_map(&steps, |&k| {
        let paths = scenes::sweep(scenes::sweep_spin(k, SWEEP_FRAMES / 2));
        paths
            .iter()
            .map(|path| path.iter().map(|e| on_plane(*e)).collect())
            .collect()
    })
}

/// A camera's view from what its rays met, in any formulation: each disk crossing's glint and
/// glow, and the light each pixel's escaped ray brings from the sky. `height` is the camera's,
/// in pixels.
fn camera_view<S: Copy + Send + Sync>(
    resolutions: &[Resolution<S>],
    seen: fn(&Crossing<S>) -> Glint,
    height: usize,
) -> View {
    let star_width = STAR_WIDTH * 2.0 * scenes::half_view() / height as f64;
    let sky = Sky::new();
    let skies = par_map(resolutions, |r| {
        // A captured ray, or one the disk absorbed whole, brings no sky.
        r.sky.map_or(light(0.0, 0.0, 0.0, 1.0), |escape| {
            // The direction's part in the lab's space, at unit length.
            let d = unit_length(space(escape.direction));
            let direction = vga3d::Vector::new(read(x(), d), read(y(), d), read(z(), d));
            sky.light(direction, star_width) * escape.weight as f32
        })
    });
    let crossings: Vec<_> = resolutions
        .iter()
        .enumerate()
        .flat_map(|(pixel, r)| r.disk.iter().map(move |c| (pixel, *c)))
        .collect();
    let shines = par_map(&crossings, |(pixel, crossing)| {
        let glint = seen(crossing);
        Shine {
            pixel: *pixel,
            glow: blackbody(glint.temperature) * glint.weight as f32,
            glint,
        }
    });
    View { shines, sky: skies }
}

fn scene() -> Scene {
    let gauge = scenes::camera_resolutions(CAMERA_SIZE);
    let coframe = scenes::coframe_resolutions(COFRAME_SIZE);
    Scene {
        sweep: sweep_paths(),
        view: camera_view(&gauge, scenes::glint, CAMERA_SIZE[1]),
        coframe: camera_view(&coframe, scenes::coframe_glint, COFRAME_SIZE[1]),
        clumps: Clumps::new(),
    }
}

/// A view's pixels at time `t`, as seen and through the polarizer: the sky, and each
/// disk crossing's glow, textured where its gas is. Through the polarizer each crossing
/// passes its transmitted power, doubled to make up for the half of unpolarized light a
/// polarizer stops.
fn camera_lights(view: &View, clumps: &Clumps, t: f32) -> (Vec<Light>, Vec<Light>) {
    let progress = f64::from(t / SECONDS);
    let turn = core::f64::consts::PI * progress;
    // From `x` towards `y`: `exp(−½ turn xy)` in `x+y+z+t-`.
    let analyzer = (kerr::xy() * (-turn / 2.0)).exp() >> x();
    let lit = par_map(&view.shines, |shine| {
        let waves = flowing_waves(clumps, &shine.glint, progress);
        let light = shine.glow * emissivity(shine.glint.radius, waves) as f32;
        let passed = 2.0 * disk::transmitted(shine.glint.coherency, analyzer);
        (light, light * passed as f32)
    });
    let (mut seen, mut polarized) = (view.sky.clone(), view.sky.clone());
    for (shine, (light, passed)) in view.shines.iter().zip(lit) {
        seen[shine.pixel] += light;
        polarized[shine.pixel] += passed;
    }
    (seen, polarized)
}

/// A camera's `width` by `height` pixels over `rect`, blended between pixel centres.
fn draw_view(c: &mut Canvas, rect: Rect, pixels: &[Light], [width, height]: [usize; 2]) {
    let at = |i: isize, j: isize| {
        let (i, j) = (
            i.clamp(0, width as isize - 1),
            j.clamp(0, height as isize - 1),
        );
        pixels[j as usize * width + i as usize]
    };
    c.clip(rect);
    c.shade(2, |p| {
        let offset = p - rect.lo;
        let u = offset.e20() / rect.width() * width as f32 - 0.5;
        let v = offset.e01() / rect.height() * height as f32 - 0.5;
        let (i, j) = (u.floor() as isize, v.floor() as isize);
        let (fu, fv) = (u - u.floor(), v - v.floor());
        let row = |j| at(i, j) * (1.0 - fu) + at(i + 1, j) * fu;
        Some(row(j) * (1.0 - fv) + row(j + 1) * fv)
    });
    c.unclip();
    let corners = [rect.lo, rect.top_right(), rect.hi, rect.bottom_left()];
    c.polyline(&corners, 1.0, palette::GRID, true);
}

/// A camera view with its title above it.
fn titled_view(c: &mut Canvas, rect: Rect, pixels: &[Light], size: [usize; 2], title: &str) {
    draw_view(c, rect, pixels, size);
    let at = rect.lo + Point2::direction(0.0, -7.0);
    c.text(title, at, 12.0, palette::INK, Align::Left);
}

/// The sweep: the equatorial rays at the frame's spin, coloured across the bundle, and the
/// horizon, where a constant oblate radius cuts the equatorial plane in a circle of radius
/// `√(r₊² + a²)`.
fn draw_sweep(c: &mut Canvas, ax: &Axes, s: &Scene, t: f32) {
    let frame = ((t / SECONDS * SWEEP_FRAMES as f32).round() as usize) % SWEEP_FRAMES;
    let step = sweep_step(frame);
    let spin = scenes::sweep_spin(step, SWEEP_FRAMES / 2);
    let paths = &s.sweep[step];
    for (i, path) in paths.iter().enumerate() {
        let shade = 0.05 + 0.9 * i as f32 / (paths.len() - 1) as f32;
        ax.polyline(c, path, 1.0, colormap::coolwarm(shade).faded(0.9));
    }
    let hole = scenes::hole(spin);
    let outline = vga2d::Vector::new(hole.horizon(), spin).norm() as f32;
    let circle = points::circle(ORIGIN2, outline, 96);
    ax.fill(c, &circle, light(0.01, 0.012, 0.03, 1.0), 1.0);
    ax.polyline(c, &circle, 1.0, palette::GRID);
    ax.frame(c, "EQUATORIAL RAYS", "X / M", "Y / M");
    let sense = if spin >= 0.0 {
        "COUNTERCLOCKWISE"
    } else {
        "CLOCKWISE"
    };
    let readout = format!("SPIN {:+.2} M, {sense}", spin / scenes::MASS);
    ax.text(
        c,
        ax.at(0.03, 0.95),
        &readout,
        12.0,
        palette::YELLOW,
        Align::Left,
    );
}

/// The colours of the observed temperatures, at one brightness, with their scale.
fn draw_temperature_bar(c: &mut Canvas, rect: Rect) {
    const RANGE: [f64; 2] = [2000.0, 10_000.0];
    let kelvin = |fraction: f32| RANGE[0] + (RANGE[1] - RANGE[0]) * f64::from(fraction);
    c.clip(rect);
    c.shade(1, |p| {
        let across = (p - rect.lo).e20() / rect.width();
        Some(blackbody_colour(kelvin(across), BAR_LUMINANCE))
    });
    c.unclip();
    let size = 11.0;
    for k in [3000.0, 9000.0] {
        let fraction = ((k - RANGE[0]) / (RANGE[1] - RANGE[0])) as f32;
        let foot = rect.bottom_left() + Point2::direction(fraction * rect.width(), size * 1.4);
        let label = format!("{k:.0}");
        c.text(&label, foot, size, palette::INK, Align::Center);
    }
    let title = rect.lo + Point2::direction(0.0, -size * 0.6);
    let name = "OBSERVED, K";
    c.text(name, title, size, palette::INK, Align::Left);
}

/// The polarizer's axis on the screen, as a line across a ring: `x` right and `y` up.
fn draw_analyzer(c: &mut Canvas, centre: Point2, radius: f32, angle: f32) {
    let axis = phasor(angle);
    let across = Point2::direction(axis.e20(), -axis.e01()).gp(radius);
    c.ring(centre, radius, 1.0, palette::GRID);
    c.line(centre - across, centre + across, 1.5, palette::SKY);
}

fn draw(c: &mut Canvas, s: &Scene, t: f32) {
    backdrop(c);
    let (w, h) = (c.rect().width(), c.rect().height());
    let (size, margin) = (12.0, 20.0);
    let top = h * 0.2;

    // The sweep in a square on the left, with room below for its tick and axis labels.
    let side = h - top - 4.5 * size - margin;
    let square = Rect::new(w * 0.06, top, w * 0.06 + side, top + side);
    draw_sweep(
        c,
        &Axes::equal(square, ORIGIN2, scenes::EXTENT as f32),
        s,
        t,
    );

    // The camera's view on the right, and below it the polarized view and the colours.
    let (seen, polarized) = camera_lights(&s.view, &s.clumps, t);
    let aspect = CAMERA_SIZE[1] as f32 / CAMERA_SIZE[0] as f32;
    let view_width = (h * 0.56) / aspect;
    let left = w - margin - view_width;
    let view = Rect::new(left, top, w - margin, top + view_width * aspect);
    let title = "THE CAMERA, 75 DEG FROM THE SPIN AXIS";
    titled_view(c, view, &seen, CAMERA_SIZE, title);

    let below = view.hi.to_euclidean()[1] + size * 2.0;
    let small_height = h - margin * 0.5 - below;
    let small = Rect::new(
        left,
        below,
        left + small_height / aspect,
        below + small_height,
    );
    titled_view(c, small, &polarized, CAMERA_SIZE, "POLARIZED");

    // The same camera by the coframe formulation, beside it.
    let (by_coframe, _) = camera_lights(&s.coframe, &s.clumps, t);
    let third_left = small.hi.to_euclidean()[0] + size * 1.3;
    let third = Rect::new(
        third_left,
        below,
        third_left + small.width(),
        below + small_height,
    );
    titled_view(c, third, &by_coframe, COFRAME_SIZE, "BY THE COFRAME");

    // The polarizer's axis and the colours, in the corner left.
    let corner = third.hi.to_euclidean()[0] + size * 1.3;
    let glyph = Point2::xy(corner + size, below + size);
    draw_analyzer(c, glyph, size, core::f32::consts::PI * t / SECONDS);
    let bar = Rect::new(corner, below + size * 4.4, w - margin, below + size * 5.8);
    draw_temperature_bar(c, bar);
    caption(
        c,
        "KERR: LIGHT AROUND A ROTATING BLACK HOLE",
        "NULL RAYS IN GAUGE THEORY GRAVITY (STA), FROM THE DERIVATIVES OF THEIR HAMILTONIAN; A THIN DISK AT ITS SHIFTED TEMPERATURE",
    );
}

fn main() {
    run_with(Anim::new("kerr", SECONDS).size(960, 540), scene, draw);
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::scene(), 1.0);
    }
}
