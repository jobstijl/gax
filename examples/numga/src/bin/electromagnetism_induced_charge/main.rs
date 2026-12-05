//! numga's `electromagnetism/induced_charge`: finite conductivity moves conserved charge through
//! an electric potential.
//!
//! Two isolated conductors, a ring charged −1 and a tilted rod charged +1, sit in a square
//! sheet whose boundary voltage is an applied uniform field that turns by half a turn. The
//! state is the charge at each vertex. Gauss's law gives the potential from the charge and the
//! boundary voltage; Ohm's law moves the charge down the potential wherever the sheet conducts.
//! Both are the same pairing of electric fields, `field & response(field)`, weighted once by
//! the permittivity and once by the conductivity: the displacement stores the energy that the
//! conduction dissipates. The conductivity falls to nothing across each body's surface, so
//! each body keeps its own charge while it gathers on the surfaces and the metal relaxes to
//! one potential.
//!
//! In numga's `x+y+t-w0` (`sheet.rs`, declared with `gax::algebra!`): points are intrinsic
//! trivectors, a triangle's area the join of its corners with the observer's time, a corner's
//! electric field its shape function's gradient swept through time.
//!
//! Left: the potential (its level lines), the two bodies' outlines, the charge density on
//! them, sky where negative and orange where positive, and green streaks along the force on a
//! charge at rest, which shorten inside the metal as the field there dies. Right: each body's net charge, which
//! stays, and the negative charge on it, which grows as the field polarizes it.

mod charge;
mod scenes;
mod sheet;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use charge::{State, relaxation_states};
use gax_numga_examples::points::box_map;
use gax_numga_examples::signal::frame;
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, ORIGIN2, Point2, Rect, backdrop, caption, contour, label_under,
    palette, plot, run_with,
};
use scenes::*;
use sheet::{Point, place};

/// One loop: numga's 100 frames of 40 ms.
const SECONDS: f32 = 4.0;
/// The potential's level lines, and the density at which the colour is about half way
/// to full (numga's `charge_scale`: the colour saturates as `asinh` of the density).
const LEVELS: usize = 17;
const DENSITY_SCALE: f64 = 12.0;
/// A force streak every so many grid cells, each way.
const STREAK_STRIDE: usize = 6;

/// What the frames are drawn from: per frame the potential and the charge density on the
/// grid, row by row, the streaks along the force, and each body's net and negative charge;
/// the metal's share once.
pub struct Shown {
    across: usize,
    streaks: Vec<Vec<[Point2; 2]>>,
    potentials: Vec<Vec<f32>>,
    densities: Vec<Vec<f64>>,
    metal: Vec<f32>,
    net: Vec<[f64; 2]>,
    negative: Vec<[f64; 2]>,
}

pub fn shown(n_across: usize, n_frames: usize) -> Shown {
    let scene = conductor_scene(n_across, n_frames);
    let states: Vec<State> = relaxation_states(
        &scene.topology,
        &scene.vertices,
        &scene.fractions,
        &scene.boundary,
        PERMITTIVITY,
        CONDUCTIVITIES,
        BODY_CHARGES,
        FRAME_STEP,
        N_SUBSTEPS,
    );
    let [ring, rod] = &scene.fractions;
    // One streak per block of cells: through a triangle's centre, along the force there, as
    // long as the force is strong against the applied field (and never longer than the block).
    let corners = scene.topology.incidence(2, 0);
    let spacing = 2.0 * HALF_WIDTH / (n_across - 1) as f64;
    let mut taken = BTreeSet::new();
    let sampled: Vec<(usize, Point)> = (0..scene.topology.len(2))
        .filter_map(|f| {
            let [a, b, c] = [0, 1, 2].map(|k| scene.vertices.site(corners.site(f, k)));
            let centre = (a + b + c) * (1.0 / 3.0);
            let cell = place(centre).map(|along| ((along + HALF_WIDTH) / spacing) as usize);
            let middle = cell.iter().all(|i| i % STREAK_STRIDE == STREAK_STRIDE / 2);
            (middle && taken.insert(cell)).then_some((f, centre))
        })
        .collect();
    let reach = 0.45 * STREAK_STRIDE as f64 * spacing;
    let applied = FIELD_STRENGTH / HALF_WIDTH;
    let streaks = |state: &State| -> Vec<[Point2; 2]> {
        let streak = |&(f, centre): &(usize, Point)| {
            let force = state.force.site(f);
            let half = force * (reach / (applied + force.antinorm()));
            [centre - half, centre + half].map(|end| {
                let [x, y] = place(end);
                Point2::xy(x as f32, y as f32)
            })
        };
        sampled.iter().map(streak).collect()
    };
    let charges = states.iter().map(|s| &s.charge);
    Shown {
        across: n_across,
        streaks: states.iter().map(streaks).collect(),
        potentials: states
            .iter()
            .map(|s| s.potential.iter().map(|v| v.s() as f32).collect())
            .collect(),
        densities: states
            .iter()
            .map(|s| s.density.iter().map(|d| d.s()).collect())
            .collect(),
        metal: ring
            .iter()
            .zip(rod.iter())
            .map(|(a, b)| (a + b).s() as f32)
            .collect(),
        net: charges
            .clone()
            .map(|q| body_sums(q, &scene.memberships))
            .collect(),
        negative: charges
            .map(|q| negative_sums(q, &scene.memberships))
            .collect(),
    }
}

/// The sheet at frame `k`: the charge density on the metal, the potential's level lines and
/// the bodies' outlines.
fn draw_sheet(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let half = HALF_WIDTH as f32;
    let ax = Axes::equal(rect.part(0.0, 0.0, 1.0, 0.92), ORIGIN2, half);
    // The grid's columns and rows onto the sheet, and back.
    let last = (s.across - 1) as f32;
    let corners = [Point2::xy(-half, -half), Point2::xy(half, half)];
    let grid = [ORIGIN2, Point2::xy(last, last)];
    let (place, on_grid) = (box_map(grid, corners), box_map(corners, grid));
    let density = &s.densities[k];
    ax.image(c, 1, |p| {
        let [column, row] = on_grid.of(p).to_euclidean().map(f64::from);
        let inside = |v: f64| (0.0..=f64::from(last)).contains(&v);
        if !inside(column) || !inside(row) {
            return None;
        }
        let d = plot::bilinear(density, s.across, column, row);
        let strength = (d.abs() / DENSITY_SCALE).asinh();
        let saturation = (strength / (1.0 + strength)) as f32;
        let accent = if d > 0.0 {
            palette::ORANGE
        } else {
            palette::SKY
        };
        Some(palette::GRID.faded(0.5) + accent.faded(1.6 * saturation))
    });
    let lines = |values: &[f32], level: f32| -> Vec<[Point2; 2]> {
        contour::segments(values, s.across, s.across, level)
            .into_iter()
            .map(|[a, b]| [place.of(a), place.of(b)])
            .collect()
    };
    for i in 0..LEVELS {
        let level = FIELD_STRENGTH as f32 * (2.0 * i as f32 / (LEVELS - 1) as f32 - 1.0) * 0.97;
        ax.stroke(
            c,
            &lines(&s.potentials[k], level),
            0.8,
            palette::INK.faded(0.35),
        );
    }
    ax.stroke(c, &s.streaks[k], 1.0, palette::GREEN.faded(0.45));
    ax.stroke(c, &lines(&s.metal, 0.5), 1.4, palette::INK.faded(0.9));
    label_under(
        c,
        rect,
        "POTENTIAL LINES; FORCE STREAKS; CHARGE DENSITY ON THE RING (-1) AND THE ROD (+1)",
        24.0,
        0.95,
    );
}

/// Each body's net charge and the negative charge on it, up to frame `k`.
fn draw_balance(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let frames = s.net.len();
    let end = FRAME_STEP as f32 * (frames - 1) as f32;
    let ax = Axes::new(rect, [0.0, end], [-1.4, 3.2]);
    ax.frame(c, "CHARGE OF EACH BODY", "TIME", "");
    let series = |values: &[[f64; 2]], body: usize| -> Vec<Point2> {
        let upto = values.iter().take(k + 1).enumerate();
        upto.map(|(i, v)| Point2::xy(FRAME_STEP as f32 * i as f32, v[body] as f32))
            .collect()
    };
    let lights: [Light; 2] = [palette::SKY, palette::ORANGE];
    for (body, light) in lights.into_iter().enumerate() {
        ax.polyline(c, &series(&s.net, body), 1.6, light);
        ax.dashed(c, &series(&s.negative, body), 1.2, 4.0, light.faded(0.7));
    }
    ax.legend(
        c,
        &[
            ("RING, NET", lights[0]),
            ("ROD, NET", lights[1]),
            ("NEGATIVE ON EACH (DASHED)", palette::INK.faded(0.6)),
        ],
    );
}

pub fn draw(c: &mut Canvas, s: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let k = frame(t / SECONDS, s.potentials.len());
    draw_sheet(c, Rect::new(w * 0.03, h * 0.16, w * 0.52, h * 0.97), s, k);
    draw_balance(c, Rect::new(w * 0.6, h * 0.24, w * 0.96, h * 0.86), s, k);
    caption(
        c,
        "INDUCED CHARGE: TWO ISOLATED CONDUCTORS RELAX IN A TURNING FIELD",
        "GAUSS AND OHM WEIGHT ONE PAIRING OF FIELDS; EACH BODY KEEPS ITS CHARGE AS IT GATHERS ON THE SURFACES (X+Y+T-W0)",
    );
}

fn main() {
    run_with(
        Anim::new("induced charge", SECONDS).size(960, 540),
        || shown(N_ACROSS, N_FRAMES),
        draw,
    );
}
