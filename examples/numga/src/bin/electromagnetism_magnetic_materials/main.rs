//! numga's `electromagnetism/magnetic_materials`: a permanent magnet, soft iron and a conductor
//! share one solved magnetic field.
//!
//! One axial potential, a number per vertex of a triangulated cross-section, holds the whole
//! field: its gradient wedged with the axis is the magnetic field, a bivector in a plane
//! through the axis, and its level lines are the field lines. The magnet's remanence drives a
//! bound current on its flanks; the iron's permeability divides the reluctance the field is
//! stored across; the copper's conductivity turns the potential's rate into a current that
//! opposes the change. A coil pair is pulsed, and the copper ring, isolated, carries no net
//! current: its potential's rate enters less its mean over the ring.
//!
//! In numga's `x+y+z+t-w0`, gax's `stap` (`spacetime.rs`): points and currents are events,
//! fields extrinsic bivectors, excitations intrinsic trivectors, and the stiffness is the
//! pairing `field & reluctance(field)` of the corners' fields, summed over the triangles.
//!
//! Left: the field lines, the magnet (red), the iron frame (grey), the copper ring (yellow) and
//! the coils (green), and the axial current density, orange out of the page and sky into it.
//! Right: the coil's current and the heat it leaves in the ring, which decays after each
//! change of the current.

mod magnet;
mod scenes;
mod spacetime;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::points::box_map;
use gax_numga_examples::signal::frame;
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, ORIGIN2, Point2, Rect, backdrop, caption, contour, label_under,
    palette, plot, run_with,
};
use magnet::{Circuit, joule_heating};
use scenes::*;
use spacetime::{Scalar, z};

/// One loop: numga's 100 frames of 40 ms.
const SECONDS: f32 = 4.0;
/// The field lines drawn between the potential's extremes.
const LINES: usize = 24;

/// What the frames are drawn from: per frame the potential and the axial current density on
/// the grid, row by row from the bottom; the materials' shares and the coils once; the heating
/// between frames and the coil's current.
pub struct Shown {
    across: usize,
    up: usize,
    potentials: Vec<Vec<f32>>,
    currents: Vec<Vec<f64>>,
    materials: [Vec<f32>; 3],
    coils: Vec<f32>,
    heating: Vec<f64>,
    drive: Vec<f64>,
    /// The largest potential and current density, for the scales.
    reach: [f64; 2],
}

pub fn shown(n_across: usize, n_up: usize, n_frames: usize) -> Shown {
    let scene = material_scene(n_across, n_up, n_frames);
    let circuit = Circuit::new(
        &scene.topology,
        &scene.vertices,
        &scene.permeability,
        &scene.remanence,
    );
    let load = coil_load(&circuit.dual_areas, &scene.coils);
    let states = circuit.evolution(&scene.conductivity, &load, &scene.drive, FRAME_STEP);
    let (potentials, currents): (Vec<_>, Vec<_>) = states.into_iter().unzip();
    let heating = joule_heating(
        &potentials,
        &circuit.dual_areas,
        &scene.conductivity,
        FRAME_STEP,
    );
    // The mesh numbers its vertices column by column; the pictures read them row by row.
    let by_rows = |field: &Field<Scalar>| -> Vec<f64> {
        let rows = (0..n_up).flat_map(|j| (0..n_across).map(move |i| i * n_up + j));
        rows.map(|v| field.site(v).s()).collect()
    };
    let narrow = |values: Vec<f64>| -> Vec<f32> { values.into_iter().map(|v| v as f32).collect() };
    let largest = |frames: &[Vec<f64>]| {
        let all = frames.iter().flatten();
        all.fold(1e-12f64, |m, v| m.max(v.abs()))
    };
    let potentials: Vec<Vec<f64>> = potentials.iter().map(by_rows).collect();
    let currents: Vec<Vec<f64>> = currents
        .iter()
        .map(|current| by_rows(&current.map(|current| z() & current)))
        .collect();
    let [magnet, iron, copper] = &scene.fractions;
    let [inner, outer] = &scene.coils;
    Shown {
        across: n_across,
        up: n_up,
        reach: [largest(&potentials), largest(&currents)],
        potentials: potentials.into_iter().map(narrow).collect(),
        currents,
        materials: [magnet, iron, copper].map(|share| narrow(by_rows(share))),
        coils: narrow(by_rows(&(inner + outer))),
        heating: heating.iter().map(|h| h.s()).collect(),
        drive: scene.drive,
    }
}

/// The cross-section at frame `k`: the current density, the field lines, the materials.
fn draw_section(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let (half_width, half_height) = (HALF_WIDTH as f32, HALF_HEIGHT as f32);
    let ax = Axes::equal(rect.part(0.0, 0.0, 1.0, 0.92), ORIGIN2, half_height * 1.02);
    // The grid's columns and rows onto the section, and back.
    let last = Point2::xy((s.across - 1) as f32, (s.up - 1) as f32);
    let corners = [
        Point2::xy(-half_width, -half_height),
        Point2::xy(half_width, half_height),
    ];
    let (place, on_grid) = (
        box_map([ORIGIN2, last], corners),
        box_map(corners, [ORIGIN2, last]),
    );
    let [columns, rows] = last.to_euclidean().map(f64::from);
    let (current, scale) = (&s.currents[k], s.reach[1] / 6.0);
    ax.image(c, 1, |p| {
        let [column, row] = on_grid.of(p).to_euclidean().map(f64::from);
        if !(0.0..=columns).contains(&column) || !(0.0..=rows).contains(&row) {
            return None;
        }
        let density = plot::bilinear(current, s.across, column, row);
        let strength = (density.abs() / scale).asinh();
        let saturation = (strength / (1.0 + strength)) as f32;
        let accent = if density > 0.0 {
            palette::ORANGE
        } else {
            palette::SKY
        };
        Some(palette::GRID.faded(0.5) + accent.faded(1.6 * saturation))
    });
    let lines = |values: &[f32], level: f32| -> Vec<[Point2; 2]> {
        contour::segments(values, s.across, s.up, level)
            .into_iter()
            .map(|[a, b]| [place.of(a), place.of(b)])
            .collect()
    };
    let reach = s.reach[0] as f32;
    for i in 0..LINES {
        let level = reach * ((2 * i + 1) as f32 / LINES as f32 - 1.0);
        let segments = lines(&s.potentials[k], level);
        ax.stroke(c, &segments, 0.8, palette::INK.faded(0.4));
    }
    let lights: [Light; 3] = [palette::RED, palette::INK.faded(0.6), palette::YELLOW];
    for (share, light) in s.materials.iter().zip(lights) {
        ax.stroke(c, &lines(share, 0.5), 1.4, light);
    }
    ax.stroke(c, &lines(&s.coils, 0.5), 1.4, palette::GREEN);
    label_under(
        c,
        rect,
        "FIELD LINES; MAGNET (RED), IRON (GREY), COPPER (YELLOW), COILS (GREEN); AXIAL CURRENT",
        24.0,
        0.98,
    );
}

/// A series against time up to frame `k`, the values `offset` frames late (the heating lies
/// between two frames).
fn series(values: &[f64], scale: f64, offset: f32, k: usize) -> Vec<Point2> {
    let upto = values.iter().take(k + 1).enumerate();
    upto.map(|(i, v)| Point2::xy(FRAME_STEP as f32 * (i as f32 + offset), (v / scale) as f32))
        .collect()
}

/// The coil's current and the ring's heating, each over its largest size, up to frame `k`.
fn draw_pulse(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let end = FRAME_STEP as f32 * (s.drive.len() - 1) as f32;
    let ax = Axes::new(rect, [0.0, end], [-1.15, 1.6]);
    ax.frame(c, "PULSE AND RING HEATING", "TIME", "");
    let peak = s.heating.iter().fold(1e-12f64, |m, h| m.max(*h));
    let drive = series(&s.drive, PEAK_COIL_CURRENT.abs(), 0.0, k);
    ax.polyline(c, &drive, 1.4, palette::GREEN);
    let heating = series(&s.heating, peak, 0.5, k.saturating_sub(1));
    ax.polyline(c, &heating, 1.6, palette::ORANGE);
    ax.legend(
        c,
        &[
            ("COIL CURRENT", palette::GREEN),
            ("JOULE HEATING", palette::ORANGE),
        ],
    );
}

pub fn draw(c: &mut Canvas, s: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let k = frame(t / SECONDS, s.potentials.len());
    draw_section(c, Rect::new(w * 0.02, h * 0.16, w * 0.58, h * 0.97), s, k);
    draw_pulse(c, Rect::new(w * 0.65, h * 0.26, w * 0.97, h * 0.84), s, k);
    caption(
        c,
        "MAGNETIC MATERIALS: A COIL PULSE THROUGH A MAGNET, IRON AND COPPER",
        "ONE AXIAL POTENTIAL: REMANENCE DRIVES IT, PERMEABILITY STORES IT, CONDUCTIVITY OPPOSES ITS CHANGE (X+Y+Z+T-W0)",
    );
}

fn main() {
    run_with(
        Anim::new("magnetic materials", SECONDS).size(960, 540),
        || shown(N_ACROSS, N_UP, N_FRAMES),
        draw,
    );
}
