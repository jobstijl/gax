//! numga's `fluids/convection`: a layer of liquid heated from below turns over in
//! Rayleigh–Bénard convection.
//!
//! A layer of liquid between a warm floor and a cool ceiling carries heat up by conduction
//! while it stays still. Warm liquid is lighter, so the still layer is top-heavy; once buoyancy
//! beats viscosity and conduction, as the Rayleigh number measures (2·10⁴ here), the layer
//! turns over in rolls that carry heat up with the flow. The layer has unit depth and is
//! periodic along its length; the state is a stream function and a temperature on the vertices
//! of a triangulated strip, stepped by implicit midpoints with an energy budget that closes to
//! round-off.
//!
//! In numga's `x+y+w0` times `v0m0s0` (`quantities.rs`, declared with `gax::algebra!`): the
//! projective plane joined with three degenerate directions for volume, mass and entropy. A
//! parcel is `volume + (density − expansion · warmth) · mass + warmth · entropy`; a drive is
//! minus a potential's gradient wedged with the potential's reading and pairs with the flux of
//! its quantity. Gravity's drive pulls on the advected mass, the temperature's drive moves
//! entropy through a conductivity.
//!
//! **Where this differs from numga.** numga pairs its closed strip with the opened one by the
//! index of the triangle, and its product sweeps the loop's last edge the other way round, so
//! the triangles of the seam get another triangle's geometry; here the two strips have the
//! same corners triangle by triangle (`shared/fluids_strip.rs`, where the size of the
//! difference is written; the test `numgas_pairing_by_index_heats_the_seam` holds both).
//! The operators are `shared/fluids_layer.rs`, one body for this algebra and salt fingers'.
//!
//! Top: the temperature, red where warm and blue where cool, with the level lines of the
//! stream function, which the flow runs along. Below: the size of the flow, `∫ψ²`, growing out
//! of the noise, and the energy budget: the kinetic and potential energy against what
//! viscosity dissipates and what heat moves, and their sum, which stays where it started.

mod convection;
#[path = "../../shared/fluids_layer.rs"]
mod layer;
mod quantities;
mod scenes;
#[cfg(test)]
mod tests;

use convection::{Budget, State};
use gax::field::Field;
use gax_numga_examples::points::box_map;
use gax_numga_examples::signal::frame;
use gax_numga_examples::{
    Anim, Axes, Canvas, ORIGIN2, Point2, Rect, backdrop, caption, colormap, contour, palette, plot,
    run_with,
};
use quantities::Scalar;
use scenes::*;

/// numga skips the quiet first 80 steps in its animation, and shows the rest at 40 ms a frame.
const N_UNSHOWN: usize = 80;
const FRAME_SECONDS: f32 = 0.04;
/// The spacing of the stream function's level lines (numga's `stream_spacing`).
const STREAM_SPACING: f32 = 3.0;

/// What the frames are drawn from: per state the temperature and the stream function on the
/// opened strip's grid, row by row from the floor, the size of the flow and the budget.
pub struct Shown {
    columns: usize,
    rows: usize,
    temperatures: Vec<Vec<f64>>,
    streams: Vec<Vec<f32>>,
    sizes: Vec<f64>,
    budgets: Vec<Budget>,
    /// The first state the animation shows.
    first: usize,
}

impl Shown {
    /// The frames of the animation.
    pub fn frames(&self) -> usize {
        self.budgets.len() - self.first
    }
}

pub fn shown(n_along: usize, n_across: usize) -> Shown {
    let (layer, states) = turning_over(n_along, n_across);
    let (columns, rows) = (n_along + 1, n_across);
    // The opened strip numbers its vertices column by column; the grids are row by row.
    let on_grid = |field: &Field<Scalar>| -> Vec<f64> {
        let opened = layer.strip.opening(field);
        let cells = (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column)));
        cells
            .map(|(row, column)| opened.site(column * rows + row).s())
            .collect()
    };
    let areas = &layer.liquid.forms.dual_areas;
    let size = |state: &State| areas.dot(&state.stream.map(|stream| stream * stream));
    Shown {
        columns,
        rows,
        temperatures: states.iter().map(|s| on_grid(&s.temperature)).collect(),
        streams: states
            .iter()
            .map(|s| on_grid(&s.stream).iter().map(|&v| v as f32).collect())
            .collect(),
        sizes: states.iter().map(size).collect(),
        budgets: states.iter().map(|s| s.budget).collect(),
        first: (N_UNSHOWN / N_STRIDE).min(states.len() - 2),
    }
}

/// The layer at state `k`: the temperature and the stream function's level lines.
fn draw_layer(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let ax = Axes::new(rect, [0.0, PERIOD as f32], [0.0, 1.0]);
    let last = Point2::xy((s.columns - 1) as f32, (s.rows - 1) as f32);
    let corners = [ORIGIN2, Point2::xy(PERIOD as f32, 1.0)];
    let (place, on_grid) = (
        box_map([ORIGIN2, last], corners),
        box_map(corners, [ORIGIN2, last]),
    );
    let temperature = &s.temperatures[k];
    ax.image(c, 1, |p| {
        let [column, row] = on_grid.of(p).to_euclidean().map(f64::from);
        let warmth = plot::bilinear(temperature, s.columns, column, row);
        Some(colormap::coolwarm(0.5 + warmth as f32).faded(0.8))
    });
    let stream = &s.streams[k];
    let largest = stream.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let lines = (largest / STREAM_SPACING + 0.5) as usize;
    for i in 0..2 * lines {
        let level = (i as f32 - lines as f32 + 0.5) * STREAM_SPACING;
        let segments: Vec<[Point2; 2]> = contour::segments(stream, s.columns, s.rows, level)
            .into_iter()
            .map(|[a, b]| [place.of(a), place.of(b)])
            .collect();
        ax.stroke(c, &segments, 1.0, palette::INK.faded(0.6));
    }
    // The floor and the ceiling in the colours of their temperatures.
    for (height, warmth) in [(0.0, 1.0), (1.0, 0.0)] {
        let wall = [Point2::xy(0.0, height), Point2::xy(PERIOD as f32, height)];
        ax.polyline(c, &wall, 2.0, colormap::coolwarm(warmth));
    }
}

/// The time of state `k`.
fn time(k: usize) -> f32 {
    (k * N_STRIDE) as f32 * DT as f32
}

/// A series of the states up to `k` against time.
fn series(k: usize, value: impl Fn(usize) -> f64) -> Vec<Point2> {
    (0..=k)
        .map(|i| Point2::xy(time(i), value(i) as f32))
        .collect()
}

/// The size of the flow, `∫ψ²`, up to state `k`, on a logarithmic scale.
fn draw_turnover(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let end = time(s.sizes.len() - 1);
    let positive = s.sizes.iter().copied().filter(|&size| size > 0.0);
    let (lo, hi) = positive.fold((f64::INFINITY, 0.0f64), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    });
    if lo >= hi {
        return;
    }
    let ax = Axes::new(rect, [0.0, end], [lo as f32 * 0.5, hi as f32 * 2.0]).log_y();
    ax.frame(c, "THE FLOW'S SIZE", "TIME", "");
    // The first state is at rest: the series starts with the first step.
    let grown: Vec<Point2> = series(k, |i| s.sizes[i]).split_off(1);
    ax.polyline(c, &grown, 1.6, palette::SKY);
}

/// A part of the budget at a state, against the first state.
type Part = fn(&Budget, &Budget) -> f64;

/// The energy budget up to state `k`: the changes of the kinetic and the potential energy,
/// what viscosity has dissipated and, as a loss, what conduction and the walls have moved.
fn draw_budget(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let start = s.budgets[0];
    let parts: [(&str, Part); 5] = [
        ("KINETIC", |b, start| b.kinetic - start.kinetic),
        ("POTENTIAL", |b, start| b.potential - start.potential),
        ("DISSIPATED", |b, _| b.dissipated),
        ("MOVED BY HEAT", |b, _| -b.conducted),
        ("THEIR SUM", |b, start| b.accounted() - start.accounted()),
    ];
    let values = s
        .budgets
        .iter()
        .flat_map(|b| parts.map(|(_, part)| part(b, &start)));
    let (lo, hi) = values.fold((0.0f64, 0.0f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if lo >= hi {
        return;
    }
    let pad = 0.08 * (hi - lo);
    let end = time(s.budgets.len() - 1);
    let ax = Axes::new(rect, [0.0, end], [(lo - pad) as f32, (hi + pad) as f32]);
    ax.frame(c, "THE ENERGY BUDGET", "TIME", "");
    let lights = [
        palette::SKY,
        palette::RED,
        palette::INK.faded(0.6),
        palette::ORANGE,
        palette::GREEN,
    ];
    for ((_, part), light) in parts.iter().zip(lights) {
        ax.polyline(c, &series(k, |i| part(&s.budgets[i], &start)), 1.4, light);
    }
    let entries: Vec<(&str, _)> = parts.iter().map(|(name, _)| *name).zip(lights).collect();
    ax.legend(c, &entries);
}

pub fn draw(c: &mut Canvas, s: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let seconds = s.frames() as f32 * FRAME_SECONDS;
    let k = s.first + frame(t / seconds, s.frames());
    // The layer, four times as long as it is deep.
    let width = (w * 0.94).min(h * 0.36 * PERIOD as f32);
    let left = (w - width) / 2.0;
    let top = h * 0.17;
    draw_layer(
        c,
        Rect::new(left, top, left + width, top + width / PERIOD as f32),
        s,
        k,
    );
    let below = top + width / PERIOD as f32 + h * 0.11;
    draw_turnover(c, Rect::new(w * 0.08, below, w * 0.46, h * 0.9), s, k);
    draw_budget(c, Rect::new(w * 0.56, below, w * 0.94, h * 0.9), s, k);
    caption(
        c,
        "CONVECTION: A LAYER HEATED FROM BELOW TURNS OVER",
        "TEMPERATURE AND STREAMLINES; GRAVITY'S DRIVE PULLS ON MASS, THE TEMPERATURE'S MOVES ENTROPY (X+Y+W0 TIMES V0M0S0)",
    );
}

fn main() {
    let frames = ((N_STEPS - N_UNSHOWN) / N_STRIDE + 1) as f32;
    run_with(
        Anim::new("convection", frames * FRAME_SECONDS).size(960, 540),
        || shown(N_ALONG, N_ACROSS),
        draw,
    );
}
