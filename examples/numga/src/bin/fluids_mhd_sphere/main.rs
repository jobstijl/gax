//! numga's `fluids/mhd_sphere`: incompressible magnetohydrodynamics on the unit sphere, a
//! stream function and a magnetic flux function coupled in spacetime (`gax::sta`).
//!
//! At one instant the points of the sphere are spatial directions, and a fluid worldline
//! joins time with a tangent velocity. An incompressible flow on the surface and a
//! source-free tangential field are each the turned gradient of a vertex function, whose
//! contours are the streamlines and the field lines. A triangle's gradient (a plane) met
//! with its patch (the join of two sides) is the area-weighted flow along the contours, and
//! another function's gradient paired with that flow is the two functions' Jacobian
//! integrated over the triangle: the bracket. The vorticity is advected by the flow and
//! pulled by the bracket of the flux with its current (the Lorentz tension of bent field
//! lines); the flux is frozen into the flow and slips by the resistivity times the current.
//!
//! The stiffness is the velocity map's adjugate around the triangles' momentum map, a
//! correlation from vertex functions to amounts on the dual cells; the stream function comes
//! from the vorticity by its sparse LU, factored once and kept over the 1800 solves of the
//! run, as numga keeps `splu`'s factors on its operator. The bracket is antisymmetric under
//! the lumped mass, so without viscosity and resistivity the total energy, the cross helicity
//! and the mean-square flux are kept to round-off: numga's checks, and the tests'.
//!
//! The animation shows numga's run: differential rotation winds a pole-to-pole field into
//! bands until thin current sheets form. The sphere is tinted by the current density (red
//! out of the surface, blue into it, in numga's eight steps) under the field lines, the
//! contours of the flux function; beside it the kinetic and the magnetic energy over time.

mod mhd;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::scene3::panel3;
use gax_numga_examples::signal::frame;
use gax_numga_examples::{
    Anim, Axes, Camera, Canvas, Marker, ORIGIN3, Point2, Point3, backdrop, caption, colormap,
    palette, reach3, run_with,
};

use mhd::Scalar;
use scenes::{Channels, DT, N_LEVELS, N_STEPS, STRIDE, energies, frame_channels, run};

/// numga's animation: a frame of 40 milliseconds for every recorded state.
const FRAME_SECONDS: f32 = 0.04;
/// numga's view of the sphere, elevation and azimuth in degrees.
const VIEW_DEGREES: (f32, f32) = (24.0, 60.0);
/// numga's drawing: the field lines across the initial flux's range, the current that
/// saturates the tint, and the tint's steps.
const N_FIELD_LINES: f32 = 7.0;
const CURRENT_SCALE: f32 = 29.0;
const N_CURRENT_STEPS: f32 = 8.0;

/// What the frames draw: the sphere, each recorded state's channels, and the energies.
pub struct Shown {
    corners: Vec<[Point3; 3]>,
    faces: Vec<[usize; 3]>,
    channels: Vec<Channels>,
    /// The kinetic and the magnetic energy of each recorded state.
    energies: Vec<[Scalar; 2]>,
    /// The time between two recorded states.
    stride_time: f32,
}

impl Shown {
    /// The scenario on the sphere of `n_levels` splits over `n_steps`, every `stride`-th
    /// state recorded.
    fn new(n_levels: usize, n_steps: usize, stride: usize) -> Shown {
        let run = run(n_levels, n_steps, stride);
        let places: Field<Point3> = run.coordinates.map(reach3);
        let faces: Vec<[usize; 3]> = run
            .surface
            .topology
            .simplices(2)
            .map(|f| [f[0], f[1], f[2]])
            .collect();
        Shown {
            corners: faces.iter().map(|f| f.map(|v| places.site(v))).collect(),
            faces,
            channels: run
                .states
                .iter()
                .map(|state| frame_channels(&run.surface, state))
                .collect(),
            energies: run
                .states
                .iter()
                .map(|state| energies(&run.surface, state))
                .collect(),
            stride_time: (stride as f64 * DT) as f32,
        }
    }

    fn seconds(&self) -> f32 {
        self.channels.len() as f32 * FRAME_SECONDS
    }
}

/// The largest less the smallest value of a vertex function.
fn range(values: &Field<Scalar>) -> f32 {
    let (low, high) = values.iter().fold((f64::MAX, f64::MIN), |(low, high), v| {
        (low.min(v.s()), high.max(v.s()))
    });
    (high - low) as f32
}

/// The segments of a triangle on which a function, linear between its corner values, is a
/// whole number: the field lines crossing it.
fn level_lines(corners: [Point3; 3], values: [f32; 3]) -> Vec<[Point3; 2]> {
    let low = values.iter().copied().fold(f32::MAX, f32::min);
    let high = values.iter().copied().fold(f32::MIN, f32::max);
    let levels = (low.ceil() as i32)..=(high.floor() as i32);
    let crossing = |level: f32, a: usize, b: usize| {
        let (va, vb) = (values[a], values[b]);
        ((va - level) * (vb - level) < 0.0)
            .then(|| corners[a].lerp(corners[b], (level - va) / (vb - va)))
    };
    levels
        .filter_map(|level| {
            let level = level as f32;
            let ends: Vec<Point3> = [(0, 1), (1, 2), (2, 0)]
                .into_iter()
                .filter_map(|(a, b)| crossing(level, a, b))
                .collect();
            (ends.len() == 2).then(|| [ends[0], ends[1]])
        })
        .collect()
}

/// The sphere at a recorded state: each triangle facing the viewer tinted by its corners'
/// mean current, in steps, and the field lines over it.
fn draw_sphere(c: &mut Canvas, rect: gax_numga_examples::Rect, shown: &Shown, now: usize) {
    let (elevation, azimuth) = VIEW_DEGREES;
    let scale = 0.5 * rect.height() / 1.08;
    let cam = Camera::parallel(rect, scale, azimuth.to_radians(), elevation.to_radians());
    let channels = &shown.channels[now];
    let line_spacing = range(&shown.channels[0].flux) / N_FIELD_LINES;
    let facing = |corners: &[Point3; 3]| {
        let centre = Point3::centroid(*corners);
        cam.depth(centre) < cam.depth(ORIGIN3)
    };
    let at = |values: &Field<Scalar>, face: &[usize; 3]| face.map(|v| values.site(v).s() as f32);
    panel3(c, rect, cam, |s| {
        for (corners, face) in shown.corners.iter().zip(&shown.faces) {
            if !facing(corners) {
                continue;
            }
            let level = (at(&channels.current, face).iter().sum::<f32>() / 3.0 / CURRENT_SCALE)
                .clamp(-1.0, 1.0);
            let stepped = (level * N_CURRENT_STEPS).round() / N_CURRENT_STEPS;
            let [a, b, d] = *corners;
            let tint = colormap::coolwarm(0.5 + 0.5 * stepped);
            s.tri(a, b, d, s.lit(a, b, d, tint), 1.0);
        }
    });
    panel3(c, rect, cam, |s| {
        for (corners, face) in shown.corners.iter().zip(&shown.faces) {
            if !facing(corners) {
                continue;
            }
            let values = at(&channels.flux, face).map(|v| v / line_spacing);
            s.stroke(&level_lines(*corners, values), 1.0, palette::INK.faded(0.7));
        }
    });
}

/// The two energies over the run, as shares of the initial total, with the state shown.
fn draw_energies(c: &mut Canvas, rect: gax_numga_examples::Rect, shown: &Shown, now: usize) {
    let total = (shown.energies[0][0] + shown.energies[0][1]).s();
    let n = shown.energies.len();
    let curve = |which: usize| -> Vec<Point2> {
        let shares = shown.energies.iter().map(|e| (e[which].s() / total) as f32);
        shares
            .enumerate()
            .map(|(k, share)| Point2::xy(k as f32 * shown.stride_time, share))
            .collect()
    };
    let end = ((n - 1) as f32 * shown.stride_time).max(1e-6);
    let ax = Axes::new(rect, [0.0, end], [0.0, 1.05]);
    ax.frame(c, "ENERGY, OF THE INITIAL TOTAL", "TIME", "");
    let (kinetic, magnetic) = (curve(0), curve(1));
    ax.polyline(c, &kinetic, 1.8, palette::SKY);
    ax.polyline(c, &magnetic, 1.8, palette::ORANGE);
    ax.scatter(c, &[kinetic[now]], Marker::Dot, 6.0, palette::SKY);
    ax.scatter(c, &[magnetic[now]], Marker::Dot, 6.0, palette::ORANGE);
    ax.legend(
        c,
        &[("KINETIC", palette::SKY), ("MAGNETIC", palette::ORANGE)],
    );
}

fn draw(c: &mut Canvas, shown: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let now = frame((t / shown.seconds()).rem_euclid(1.0), shown.channels.len());
    draw_sphere(c, screen.part(0.02, 0.14, 0.58, 0.98), shown, now);
    draw_energies(c, screen.part(0.66, 0.3, 0.96, 0.78), shown, now);
    caption(
        c,
        "MAGNETOHYDRODYNAMICS ON A SPHERE",
        "ROTATION WINDS THE FIELD LINES INTO BANDS; THE TINT IS THE CURRENT DENSITY (STA)",
    );
}

fn main() {
    let seconds = (N_STEPS / STRIDE + 1) as f32 * FRAME_SECONDS;
    run_with(
        Anim::new("mhd_sphere", seconds).size(960, 540),
        || Shown::new(N_LEVELS, N_STEPS, STRIDE),
        draw,
    );
}
