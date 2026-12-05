//! numga's `fluids/saltfingers`: warm salty water over cold fresh water breaks into salt
//! fingers.
//!
//! Warm water is light and salty water heavy, and with enough warmth on top the tank is
//! stably stratified, lighter water over heavier. Even so the interface breaks into narrow
//! fingers: a salty parcel pushed down loses its warmth sideways to its cooler neighbours far
//! faster than it loses its salt (salt diffuses at a tenth of heat's rate here), becomes
//! heavier than they are and keeps sinking, while a fresh parcel pushed up warms and keeps
//! rising. The tank has unit depth and is periodic along its length; the state is a stream
//! function, a temperature and a salinity on the vertices of a triangulated strip, stepped by
//! implicit Euler in three solves.
//!
//! In numga's `x+y+w0` times `v0m0s0n0` (`quantities.rs`, declared with `gax::algebra!`): the
//! projective plane joined with four degenerate directions for volume, mass, entropy and salt.
//! A parcel is `volume + (density − expansion · warmth + contraction · saltiness) · mass +
//! warmth · entropy + saltiness · salt`; advection carries whole parcels, `velocity & parcels`,
//! and the readings `s` and `n` read the advected entropy and salt out of the one flux.
//!
//! **Where this differs from numga.** As convection: numga pairs its closed strip with the
//! opened one by the index of the triangle, which gives the triangles of the seam another
//! triangle's geometry; here the two strips have the same corners triangle by triangle
//! (`shared/fluids_strip.rs`; the test `numgas_pairing_by_index_diffuses_at_the_seam` holds
//! both). The operators are `shared/fluids_layer.rs`, one body for this algebra and
//! convection's.
//!
//! Top: the temperature, red where warm and blue where cool. Bottom: the salinity, in which
//! the fingers stay sharp while the temperature has already smoothed across them.

#[path = "../../shared/fluids_layer.rs"]
mod layer;
mod quantities;
mod saltfingers;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::points::box_map;
use gax_numga_examples::signal::frame;
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, ORIGIN2, Point2, Rect, backdrop, caption, colormap, label_under,
    plot, run_with,
};
use quantities::Scalar;
use scenes::*;

/// numga shows a state every 40 ms, from the end of the flat transient.
const FRAME_SECONDS: f32 = 0.04;
/// The share of a colormap that the contrast between the layers spans (numga's `span`).
const SPAN: f32 = 0.8;

/// What the frames are drawn from: per state the temperature and the salinity on the opened
/// strip's grid, row by row from the floor.
pub struct Shown {
    columns: usize,
    temperatures: Vec<Vec<f64>>,
    salinities: Vec<Vec<f64>>,
}

impl Shown {
    /// The frames of the animation.
    pub fn frames(&self) -> usize {
        self.temperatures.len()
    }
}

pub fn shown(n_along: usize, n_across: usize) -> Shown {
    let (scene, states) = fingers(n_along, n_across);
    let (columns, rows) = (n_along + 1, n_across);
    // The opened strip numbers its vertices column by column; the grids are row by row.
    let on_grid = |field: &Field<Scalar>| -> Vec<f64> {
        let opened = scene.strip.opening(field);
        let cells = (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column)));
        cells
            .map(|(row, column)| opened.site(column * rows + row).s())
            .collect()
    };
    let first = N_FLAT.min(states.len() - 2);
    let moving = &states[first..];
    Shown {
        columns,
        temperatures: moving.iter().map(|s| on_grid(&s.temperature)).collect(),
        salinities: moving.iter().map(|s| on_grid(&s.salinity)).collect(),
    }
}

/// One quantity over the tank, from minus a half to a half through `map`.
fn draw_tank(c: &mut Canvas, rect: Rect, columns: usize, values: &[f64], map: fn(f32) -> Light) {
    let ax = Axes::new(rect, [0.0, PERIOD as f32], [0.0, 1.0]);
    let rows = values.len() / columns;
    let last = Point2::xy((columns - 1) as f32, (rows - 1) as f32);
    let on_grid = box_map([ORIGIN2, Point2::xy(PERIOD as f32, 1.0)], [ORIGIN2, last]);
    ax.image(c, 1, |p| {
        let [column, row] = on_grid.of(p).to_euclidean().map(f64::from);
        let value = plot::bilinear(values, columns, column, row);
        Some(map(0.5 + SPAN * value as f32).faded(0.85))
    });
    // The floor and the ceiling in the colours of what is held there.
    for (height, value) in [(0.0, -0.5), (1.0, 0.5)] {
        let wall = [Point2::xy(0.0, height), Point2::xy(PERIOD as f32, height)];
        ax.polyline(c, &wall, 2.0, map(0.5 + SPAN * value));
    }
}

pub fn draw(c: &mut Canvas, s: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let seconds = s.frames() as f32 * FRAME_SECONDS;
    let k = frame(t / seconds, s.frames());
    // Two tanks side by side, each twice as long as it is deep.
    let width = (w * 0.46).min(h * 0.6 * PERIOD as f32);
    let depth = width / PERIOD as f32;
    let top = h * 0.54 - depth / 2.0;
    // A panel is its tank with room for a label under it.
    let panel = |left: f32| Rect::new(left, top, left + width, top + depth * 1.2);
    let tank = |panel: Rect| panel.part(0.0, 0.0, 1.0, 1.0 / 1.2);
    let (warm, salty) = (panel(w * 0.25 - width / 2.0), panel(w * 0.75 - width / 2.0));
    draw_tank(
        c,
        tank(warm),
        s.columns,
        &s.temperatures[k],
        colormap::coolwarm,
    );
    draw_tank(
        c,
        tank(salty),
        s.columns,
        &s.salinities[k],
        colormap::viridis,
    );
    label_under(c, warm, "TEMPERATURE: WARM OVER COLD", 14.0, 0.9);
    label_under(c, salty, "SALINITY: SALTY OVER FRESH", 14.0, 0.9);
    caption(
        c,
        "SALT FINGERS: HEAT LEAVES A SINKING PARCEL FASTER THAN ITS SALT",
        "A STABLE LAYERING BREAKS INTO FINGERS; ONE FLUX OF WHOLE PARCELS CARRIES ENTROPY AND SALT (X+Y+W0 TIMES V0M0S0N0)",
    );
}

fn main() {
    let frames = (N_STEPS / N_STRIDE + 1 - N_FLAT) as f32;
    run_with(
        Anim::new("salt fingers", frames * FRAME_SECONDS).size(960, 540),
        || shown(N_ALONG, N_ACROSS),
        draw,
    );
}
