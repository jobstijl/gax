//! numga's `thermodynamics/rubber_band`: a rubber band hung with a weight lifts the weight
//! when a lamp warms it (the Gough-Joule effect), on a triangulated strip in the plane joined
//! with a direction for entropy.
//!
//! A rubber band's tension comes from its entropy: stretching lines up its polymer chains, so
//! a stretched band has less entropy than a slack one at the same temperature, and it pulls
//! back in proportion to its absolute temperature. Warmed under a weight it pulls harder,
//! shortens and lifts the weight; cooling, it lets the weight down again: a heat engine.
//! Stretched quickly it warms; let go, it cools.
//!
//! The algebra is the plane with one degenerate direction `s` for entropy, declared here by
//! `algebra!`. A vertex is one point of it, its place and its entropy together, and the
//! derivative of the energy at a vertex is one plane, `temperature * s - force`. Each step is
//! a reversible move at fixed entropy and then the exchange of heat with the lamp, the room
//! and the neighbouring cells.
//!
//! The animation shows numga's two bands on one timeline: on the left the lamp is lit and
//! then dark; on the right a hand pulls the weight down, holds, and lets go. The triangles
//! are tinted by temperature (red warmer, blue cooler than the room), each band on its own
//! scale: the lamp's swing is a thousand times the pull's.

mod band;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Marker, Point2, backdrop, caption, colormap, palette, run_with,
};

use band::{Frame, Point, Scalar, across, x, y};
use scenes::{
    Hanging, LAMP_TEMPERATURE, N_DARK, N_LIT, N_SETTLING, N_STRIDE, PULL_SWING, ROOM_TEMPERATURE,
    engine_and_pull, hanging_band, lamp,
};

/// numga's animation: a frame every 40 steps, 40 milliseconds each.
const SECONDS: f32 = ((N_LIT + N_DARK) / N_STRIDE) as f32 * 0.04;
/// The pulled band is drawn this far beside the lamp's, under one bar that reaches this far
/// past each.
const BESIDE: f64 = 2.6;
const SUPPORT_REACH: f64 = 0.8;

/// What the frames draw: the band and its two runs.
struct Scene {
    hanging: Hanging,
    runs: [Vec<Frame>; 2],
}

impl Scene {
    /// The two runs from the band settled for `n_settling` steps.
    fn new(n_settling: usize) -> Scene {
        let hanging = hanging_band();
        let runs = engine_and_pull(&hanging, n_settling);
        Scene { hanging, runs }
    }
}

/// A point's place on the picture: its readings by the planes `x` and `y`.
fn seen(p: Point) -> Point2 {
    Point2::xy((x() & p).s() as f32, (y() & p).s() as f32)
}

/// The mean height of the weight's vertices.
fn weight_height(hanging: &Hanging, points: &Field<Point>) -> f64 {
    let faces = hanging.band.faces.iter().zip(&hanging.in_weight);
    let (sum, n) = faces
        .filter(|(_, w)| **w)
        .flat_map(|(f, _)| f.iter())
        .fold((0.0, 0), |(sum, n), &v| {
            (sum + (y() & points.site(v)).s(), n + 1)
        });
    sum / n as f64
}

/// The mean temperature of the rubber's triangles above the room's.
fn band_warmth(hanging: &Hanging, temperatures: &Field<Scalar>) -> f64 {
    let faces = hanging.band.faces.iter().zip(&hanging.in_weight);
    let (sum, n) = faces
        .filter(|(_, w)| !**w)
        .flat_map(|(f, _)| f.iter())
        .fold((0.0, 0), |(sum, n), &v| {
            (sum + temperatures.site(v).s(), n + 1)
        });
    sum / n as f64 - ROOM_TEMPERATURE
}

/// A band hanging at `beside`: the rubber's triangles tinted by their corners' mean
/// temperature over `swing`, the weight dark, and the outlines of both.
fn hanging_panel(c: &mut Canvas, ax: &Axes, sc: &Scene, frame: &Frame, beside: f64, swing: f64) {
    let hanging = &sc.hanging;
    let place = |v: usize| seen(frame.points.site(v) + across() * beside);
    for (face, in_weight) in hanging.band.faces.iter().zip(&hanging.in_weight) {
        let mean = face
            .iter()
            .map(|&v| frame.temperatures.site(v).s())
            .sum::<f64>()
            / 3.0;
        let change = ((mean - ROOM_TEMPERATURE) / swing).clamp(-1.0, 1.0);
        let tint = if *in_weight {
            palette::INK.faded(0.45)
        } else {
            colormap::coolwarm(0.5 + 0.5 * change as f32)
        };
        ax.fill(c, &face.map(place), tint, 1.0);
    }
    let topology = &hanging.topology;
    let border: Vec<[Point2; 2]> = topology
        .exterior(1)
        .into_iter()
        .map(|e| topology.simplex(1, e))
        .map(|e| [place(e[0]), place(e[1])])
        .collect();
    ax.stroke(c, &border, 1.4, palette::INK.faded(0.7));
}

fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let n = sc.runs[0].len();
    let k = ((t / SECONDS * n as f32) as usize).min(n - 1);
    let [lit, pulled] = [&sc.runs[0][k], &sc.runs[1][k]];
    let ax = Axes::equal(
        c.rect().part(0.02, 0.12, 0.98, 0.98),
        Point2::xy(0.7, -2.75),
        3.3,
    );
    // The lamp's glow and its bulb.
    let bulb = seen(lamp().place);
    for ring in 1..=12 {
        let glow = palette::YELLOW.faded(0.035 * lit.lit as f32);
        ax.scatter(c, &[bulb], Marker::Dot, 14.0 * ring as f32, glow);
    }
    hanging_panel(c, &ax, sc, lit, 0.0, LAMP_TEMPERATURE - ROOM_TEMPERATURE);
    hanging_panel(c, &ax, sc, pulled, BESIDE, PULL_SWING);
    let bar = [-SUPPORT_REACH, BESIDE + SUPPORT_REACH].map(|a| seen(across() * a));
    ax.stroke(c, &[bar], 3.5, palette::INK);
    let lamp_tint = if lit.lit > 0.5 {
        palette::YELLOW
    } else {
        palette::INK.faded(0.5)
    };
    ax.scatter(c, &[bulb], Marker::Dot, 9.0, lamp_tint);
    // The readings: how far each weight stands above its start, and the rubber's warmth.
    let starts = [&sc.runs[0][0], &sc.runs[1][0]];
    let titles = [
        if lit.lit > 0.5 {
            "THE LAMP IS LIT"
        } else {
            "THE LAMP IS DARK"
        },
        "A HAND PULLS, HOLDS AND LETS GO",
    ];
    for (i, (frame, start)) in [lit, pulled].into_iter().zip(starts).enumerate() {
        let rise =
            weight_height(&sc.hanging, &frame.points) - weight_height(&sc.hanging, &start.points);
        let warmth = band_warmth(&sc.hanging, &frame.temperatures);
        let lines = [
            titles[i].to_string(),
            format!("WEIGHT {rise:+.3}"),
            format!("RUBBER {warmth:+.4} WARMER"),
        ];
        let beside = if i == 0 { -3.4 } else { BESIDE + 3.1 };
        for (row, line) in lines.iter().enumerate() {
            let at = seen(across() * beside) + Point2::direction(0.0, -0.45 - 0.3 * row as f32);
            let ink = palette::INK.faded(if row == 0 { 1.0 } else { 0.7 });
            ax.text(c, at, line, 10.0, ink, Align::Center);
        }
    }
    caption(
        c,
        "A RUBBER BAND AS A HEAT ENGINE",
        "ITS TENSION IS ENTROPY'S: WARMED IT LIFTS THE WEIGHT, STRETCHED QUICKLY IT WARMS",
    );
}

fn main() {
    run_with(
        Anim::new("rubber band", SECONDS).size(960, 540),
        || Scene::new(N_SETTLING),
        draw,
    );
}
