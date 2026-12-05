//! numga's `electromagnetism/superconductor`: London electrodynamics expels the field from a
//! cooled rod, and a ring holds its fluxoid in whole quanta.
//!
//! Below the critical temperature a share of the electrons is a superfluid whose momentum is
//! the gradient of one phase. Its supercurrent is therefore locked to the electromagnetic
//! potential, and a field is pushed out of the metal over the London depth: the Meissner
//! effect. A perfect conductor has no resistance either, but no such lock; it only opposes
//! changes, keeps the field it was cooled in, and holds it when the applied field is switched
//! off. Around a ring the phase closes on itself, so the hole's flux with the supercurrent's
//! circulation around it, the fluxoid, is a whole number of quanta.
//!
//! In numga's `x+y+z+t-`, gax's `sta` (`spacetime.rs`): an axial potential, one number per
//! vertex of a triangulated cross-section, whose gradient wedged with `z` is the magnetic
//! field; each cooling step is one linear system. The ring's unknown is the axial field.
//!
//! Left: the rod as a superconductor and as a perfect conductor, cooled in a field that is
//! then switched off; the field lines (the potential's level lines) and the supercurrent,
//! orange out of the page and sky into it. Right: the cold superconductor's field against the
//! depth below its surface, on the London decay; and the flux a ring keeps against the field
//! it was cooled in, in steps of one quantum.

mod london;
mod scenes;
mod spacetime;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax::mesh::Topology;
use gax_numga_examples::points::circle;
use gax_numga_examples::signal::{frame, linspace};
use gax_numga_examples::{
    Anim, Axes, Canvas, ORIGIN2, Point2, Rect, backdrop, caption, label_under, palette, run_with,
};
use london::{Screening, equilibrium_quanta, magnetic_field, radial_profile};
use scenes::*;
use spacetime::{Point, Scalar, x, y};

/// One loop: numga's 90 frames of 40 ms, slowed.
const SECONDS: f32 = 6.0;
/// The rod is drawn on a disk of fewer divisions than numga's 56: the cooling factors its
/// system once for each of the schedule's 122 superfluid shares, which takes 3 s here and 19 s
/// at numga's size (the tests run both).
const DRAWN_DIVISIONS: usize = 32;
/// The potential between two neighbouring field lines.
const LINE_STEP: f64 = 0.2;

/// What the frames are drawn from: per frame and conductor the field lines and the
/// supercurrent on the rod's triangles; the frame's temperature and applied field; the depth
/// profile of the cold superconductor; and the ring's retained flux against its cooling field.
pub struct Shown {
    lines: Vec<[Vec<[Point2; 2]>; 2]>,
    rod_triangles: Vec<[Point2; 3]>,
    supercurrents: Vec<[Vec<f32>; 2]>,
    largest_current: f32,
    schedule: Vec<(f64, f64)>,
    profile: Vec<Point2>,
    staircase: Vec<Point2>,
}

/// A point of the cross-section on the drawing.
fn on_screen(p: Point) -> Point2 {
    Point2::xy((x() & p).s() as f32, (y() & p).s() as f32)
}

/// The level lines of a potential that is linear on each triangle, every [`LINE_STEP`]: on a
/// triangle a level crosses two sides or none, each where the potential along the side
/// reaches it.
fn level_lines(
    topology: &Topology<3>,
    vertices: &Field<Point>,
    potential: &Field<Scalar>,
) -> Vec<[Point2; 2]> {
    let mut lines = Vec::new();
    for top in topology.simplices(2) {
        let corners = [0, 1, 2].map(|k| (vertices.site(top[k]), potential.site(top[k]).s()));
        let lowest = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
        let highest = corners
            .iter()
            .map(|c| c.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let first = (lowest / LINE_STEP - 0.5).ceil() as i64;
        let last = (highest / LINE_STEP - 0.5).floor() as i64;
        for line in first..=last {
            let level = (line as f64 + 0.5) * LINE_STEP;
            let crossing = |i: usize, j: usize| {
                let ((from, low), (to, high)) = (corners[i], corners[j]);
                ((low < level) != (high < level))
                    .then(|| on_screen(from + (to - from) * ((level - low) / (high - low))))
            };
            let ends: Vec<Point2> = [(0, 1), (1, 2), (2, 0)]
                .into_iter()
                .filter_map(|(i, j)| crossing(i, j))
                .collect();
            if let [a, b] = ends[..] {
                lines.push([a, b]);
            }
        }
    }
    lines
}

pub fn shown(n_divisions: usize, n_ring_divisions: usize) -> Shown {
    let (topology, vertices, in_rod) = rod_scene(n_divisions);
    let run = cooling_run(&topology, &vertices, &in_rod);
    let in_metal: Vec<usize> = (0..topology.len(2))
        .filter(|&f| topology.simplex(2, f).iter().all(|&v| in_rod[v]))
        .collect();
    let means = topology.means::<Scalar>(2);
    let currents = |supercurrent: &Field<Scalar>| -> Vec<f32> {
        let on_triangles = means.weigh(supercurrent);
        in_metal
            .iter()
            .map(|&f| on_triangles.site(f).s() as f32)
            .collect()
    };
    let supercurrents: Vec<[Vec<f32>; 2]> = run
        .states
        .iter()
        .map(|state| state.each_ref().map(|s| currents(&s.supercurrent)))
        .collect();
    let all = supercurrents.iter().flatten().flatten();
    let largest_current = all.fold(1e-12f32, |m, j| m.max(j.abs()));
    let (temperatures, applied_fields) = (temperatures(), cooling_schedule().1);
    let recorded = (0..run.states.len()).map(|k| k * N_SUBSTEPS);

    // The cold superconductor's field along the upper radius.
    let held = &run.states[(N_NORMAL + N_COOLING + N_HELD - 1) / N_SUBSTEPS][0];
    let held_field = magnetic_field(&topology, &run.gradients, &held.potential);
    let width = RADIAL_WIDTH.max(1.5 * OUTER_RADIUS / n_divisions as f64);
    let profile = radial_profile(&topology, &vertices, &held_field, width);

    // The ring: the flux each cooling field leaves.
    let (ring, ring_vertices, in_hole) = ring_scene(n_ring_divisions);
    let areas = london::triangle_areas(&ring, &ring_vertices);
    let gradients = london::simplex_gradients(&ring, &ring_vertices);
    let screening = Screening::new(&ring, &areas, &gradients, &in_hole, PENETRATION_DEPTH);
    let candidates: Vec<f64> = (0..N_CANDIDATES).map(|q| q as f64).collect();
    let cooling_fields = linspace(0.0, LARGEST_COOLING_FIELD, N_COOLING_FIELDS);
    let retained = equilibrium_quanta(
        &ring,
        &areas,
        &gradients,
        &in_hole,
        PENETRATION_DEPTH,
        &screening,
        &candidates,
        &cooling_fields,
    );
    let staircase = cooling_fields
        .iter()
        .zip(&retained)
        .map(|(&field, &quanta)| {
            let kept = flux(&ring, &areas, &screening.field(quanta, 0.0));
            Point2::xy(field as f32, kept as f32)
        });

    Shown {
        lines: run
            .states
            .iter()
            .map(|state| {
                state
                    .each_ref()
                    .map(|s| level_lines(&topology, &vertices, &s.potential))
            })
            .collect(),
        rod_triangles: in_metal
            .iter()
            .map(|&f| [0, 1, 2].map(|k| on_screen(vertices.site(topology.simplex(2, f)[k]))))
            .collect(),
        supercurrents,
        largest_current,
        schedule: recorded
            .map(|step| (temperatures[step], applied_fields[step]))
            .collect(),
        profile: profile
            .into_iter()
            .map(|(depth, strength)| Point2::xy(depth as f32, strength as f32))
            .collect(),
        staircase: staircase.collect(),
    }
}

/// One conductor's cross-section at frame `k`.
fn draw_rod(c: &mut Canvas, rect: Rect, s: &Shown, k: usize, conductor: usize, label: &str) {
    let ax = Axes::equal(
        rect.part(0.0, 0.0, 1.0, 0.92),
        ORIGIN2,
        OUTER_RADIUS as f32 * 1.02,
    );
    let outline = |radius: f64| circle(ORIGIN2, radius as f32, 96);
    ax.fill(c, &outline(OUTER_RADIUS), palette::GRID.faded(0.5), 1.0);
    for (triangle, current) in s.rod_triangles.iter().zip(&s.supercurrents[k][conductor]) {
        let share = current / s.largest_current;
        if share.abs() < 0.02 {
            continue;
        }
        let accent = if share > 0.0 {
            palette::ORANGE
        } else {
            palette::SKY
        };
        let corners = triangle.map(|corner| ax.px(corner));
        c.fill(&corners, accent.faded(1.4 * share.abs()), 1.0);
    }
    ax.stroke(c, &s.lines[k][conductor], 0.9, palette::INK.faded(0.5));
    ax.polyline(c, &outline(1.0), 1.4, palette::YELLOW.faded(0.8));
    label_under(c, rect, label, 22.0, 0.95);
}

/// The cold superconductor's field strength against the depth below its surface.
fn draw_profile(c: &mut Canvas, rect: Rect, s: &Shown) {
    let ax = Axes::new(rect, [0.0, 0.6], [1e-3, 2.0]).log_y();
    ax.frame(c, "FIELD BELOW THE SURFACE", "DEPTH", "");
    let surface = s.profile.iter().map(|p| p.to_euclidean());
    let surface = surface.fold(
        [f32::INFINITY, 1.0],
        |near, p| if p[0] < near[0] { p } else { near },
    );
    let london: Vec<Point2> = linspace(0.0, 0.6, 2)
        .into_iter()
        .map(|depth| {
            let decay = (-(depth - f64::from(surface[0])) / PENETRATION_DEPTH).exp();
            Point2::xy(depth as f32, surface[1] * decay as f32)
        })
        .collect();
    ax.polyline(c, &london, 1.4, palette::ORANGE);
    ax.scatter(
        c,
        &s.profile,
        gax_numga_examples::plot::Marker::Dot,
        4.0,
        palette::SKY,
    );
    ax.legend(
        c,
        &[("LONDON DECAY", palette::ORANGE), ("THE ROD", palette::SKY)],
    );
}

/// The flux a ring keeps against the field it was cooled in.
fn draw_staircase(c: &mut Canvas, rect: Rect, s: &Shown) {
    let ax = Axes::new(rect, [0.0, LARGEST_COOLING_FIELD as f32], [-0.2, 2.4]);
    ax.frame(c, "FLUX A RING KEEPS (QUANTA)", "COOLING FIELD", "");
    ax.scatter(
        c,
        &s.staircase,
        gax_numga_examples::plot::Marker::Dot,
        4.0,
        palette::PURPLE,
    );
}

pub fn draw(c: &mut Canvas, s: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let k = frame(t / SECONDS, s.lines.len());
    let rods = [
        (
            Rect::new(w * 0.02, h * 0.19, w * 0.31, h * 0.75),
            "SUPERCONDUCTOR",
        ),
        (
            Rect::new(w * 0.32, h * 0.19, w * 0.61, h * 0.75),
            "PERFECT CONDUCTOR",
        ),
    ];
    for (conductor, (rect, label)) in rods.into_iter().enumerate() {
        draw_rod(c, rect, s, k, conductor, label);
    }
    let (temperature, applied_field) = s.schedule[k];
    let stage = format!("T / TC = {temperature:.2}   APPLIED FIELD = {applied_field:.2}");
    label_under(
        c,
        Rect::new(w * 0.02, h * 0.77, w * 0.61, h * 0.88),
        &stage,
        5.0,
        0.6,
    );
    draw_profile(c, Rect::new(w * 0.68, h * 0.22, w * 0.97, h * 0.50), s);
    draw_staircase(c, Rect::new(w * 0.68, h * 0.64, w * 0.97, h * 0.90), s);
    caption(
        c,
        "SUPERCONDUCTOR: THE MEISSNER EFFECT AND THE FLUXOID'S QUANTA",
        "LONDON'S SUPERCURRENT IS LOCKED TO THE POTENTIAL; A PERFECT CONDUCTOR ONLY KEEPS THE FIELD IT HAS (X+Y+Z+T-)",
    );
}

fn main() {
    run_with(
        Anim::new("superconductor", SECONDS).size(960, 540),
        || shown(DRAWN_DIVISIONS, N_RING_DIVISIONS),
        draw,
    );
}
