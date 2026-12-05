//! numga's `electromagnetism/josephson`: fluxons travel through a planar Josephson junction as
//! relativistic strings of magnetic flux.
//!
//! Two superconductors across a thin barrier couple their condensates' phases: the tunnelling
//! supercurrent is the sine of the phase difference, and neighbouring differences pull on each
//! other through the junction's magnetic field. Together they are the sine-Gordon equation,
//! whose kinks, a full turn of the phase, each carry one quantum of flux and move like
//! relativistic particles with the Swihart velocity for the speed of light.
//!
//! The phase difference is a unit direction of a Euclidean plane joined to the junction's
//! spacetime (`junction.rs`, `x+y+t-` times `a+b+`, declared with `gax::algebra!`), its rate a
//! bivector of that plane: the phase wedged with the net pull is the torque, and no angle is
//! unwrapped. The phase plane commutes with spacetime, so a boost launches a fluxon and a turn
//! of the junction's plane tilts it, each acting on the events and leaving the phases alone.
//!
//! Top: a fluxon and an antifluxon collide on a chain of pendula, each hanging along its phase
//! (`a` down) and coloured by its tunnelling current. Bottom: a fluxon ring collapses under its
//! line tension; an oblique fluxon line reflects from the open boundary; and the widths of
//! straight fluxons against their speed, on the Lorentz factor's curve.

mod fluxon;
mod junction;
mod scenes;
#[cfg(test)]
mod tests;

use fluxon::{amplitude, tunnelling};
use gax::field::Field;
use gax_numga_examples::points::box_map;
use gax_numga_examples::signal::{frame, linspace};
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, ORIGIN2, Point2, Rect, backdrop, caption, label_under, palette,
    plot, run_with,
};
use junction::{Phase, Point, Rate, Scalar, Vector, a, b, supercurrent, x};
use scenes::*;

/// One loop: the pendula's 101 frames, the ring's 121 and the line's 181 each run through once.
const SECONDS: f32 = 6.0;
/// The pendula's length, and how far the drawing leans the phase's `b` along the strip.
const PENDULUM_LENGTH: f64 = 3.0;
const SKEW: f64 = 0.5;

/// The tunnelling current over a grid, frame by frame, row by row from the bottom.
struct CurrentMap {
    columns: usize,
    rows: usize,
    half: [f32; 2],
    frames: Vec<Vec<f64>>,
}

impl CurrentMap {
    fn new(columns: usize, rows: usize, size: [f64; 2], currents: &[Field<Rate>]) -> Self {
        let numbers = |frame: &Field<Rate>| frame.iter().map(amplitude).collect();
        CurrentMap {
            columns,
            rows,
            half: size.map(|side| (side / 2.0) as f32),
            frames: currents.iter().map(numbers).collect(),
        }
    }
}

/// What the frames are drawn from: the pendula's rods on the drawing's plane with their
/// tunnelling currents, frame by frame; the two current maps; and the contraction's points,
/// width against speed, at the start and at the end of the run.
pub struct Shown {
    span: f32,
    rods: Vec<Vec<([Point2; 2], f64)>>,
    ring: CurrentMap,
    line: CurrentMap,
    widths: [Vec<Point2>; 2],
}

pub fn shown(n_strip: usize, n_square: usize, n_wide_columns: usize, n_wide_rows: usize) -> Shown {
    // The pendula: an oblique view, `x` and a share of `b` across, `a` down.
    let (pivots, pendula) = pendulum_collision(n_strip);
    let across = x() + b().cast::<Vector>() * SKEW;
    let down = a().cast::<Vector>();
    let rods = |phases: &Field<Phase>| -> Vec<([Point2; 2], f64)> {
        let rod = |(pivot, phase): (Point, Phase)| {
            let displacement = supercurrent(phase.cast::<Vector>());
            let ends = [pivot, pivot + displacement * PENDULUM_LENGTH];
            let ends =
                ends.map(|end| Point2::xy((across & end).s() as f32, -(down & end).s() as f32));
            (ends, amplitude(tunnelling(phase)))
        };
        pivots.iter().zip(phases.iter()).map(rod).collect()
    };
    let span = pivots
        .iter()
        .map(|p| (x() & p).s().abs())
        .fold(1.0, f64::max);

    let (_, ring) = collapsing_ring(n_square);
    let (_, line) = edge_reflection(n_wide_columns, n_wide_rows);

    // The contraction: the resting fluxon's peak field over each boosted one's.
    let runs = lorentz_contraction(n_strip, N_STRIP_STEPS);
    let peak = |strengths: &Field<Scalar>| {
        let largest = strengths.iter().map(|s| s.s()).fold(1e-300, f64::max);
        Scalar::new(largest).sqrt().s()
    };
    let widths = [0, 1].map(|end| {
        let peaks = runs
            .each_ref()
            .map(|(_, first, last)| peak([first, last][end]));
        let points = runs.iter().zip(peaks);
        points
            .map(|((speed, ..), p)| Point2::xy(*speed as f32, (peaks[0] / p) as f32))
            .collect()
    });
    Shown {
        span: span as f32,
        rods: pendula.iter().map(rods).collect(),
        ring: CurrentMap::new(n_square, n_square, [SQUARE_SIDE; 2], &ring),
        line: CurrentMap::new(
            n_wide_columns,
            n_wide_rows,
            [JUNCTION_WIDTH, JUNCTION_HEIGHT],
            &line,
        ),
        widths,
    }
}

/// The light of a tunnelling current: sky where negative, orange where positive, and between
/// them ink of the strength `neutral`.
fn current_light(current: f64, neutral: f32) -> Light {
    let share = current.clamp(-1.0, 1.0) as f32;
    let accent = if share > 0.0 {
        palette::ORANGE
    } else {
        palette::SKY
    };
    palette::INK.faded(neutral * (1.0 - share.abs())) + accent.faded(share.abs())
}

/// The chain of pendula at frame `k`.
fn draw_pendula(c: &mut Canvas, rect: Rect, s: &Shown, k: usize) {
    let length = PENDULUM_LENGTH as f32;
    let ax = Axes::equal(rect.part(0.0, 0.0, 1.0, 0.9), ORIGIN2, length * 1.1);
    let reach = s.span + SKEW as f32 * length;
    ax.line(
        c,
        Point2::xy(-reach, 0.0),
        Point2::xy(reach, 0.0),
        1.2,
        palette::INK.faded(0.4),
    );
    for (ends, current) in &s.rods[k] {
        ax.stroke(c, &[*ends], 1.5, current_light(*current, 0.35));
    }
    label_under(
        c,
        rect,
        "A FLUXON AND AN ANTIFLUXON ON A CHAIN OF PENDULA: THE PHASE HANGS, THE CURRENT COLOURS IT",
        14.0,
        0.9,
    );
}

/// A current map at frame `k`, with its label.
fn draw_map(c: &mut Canvas, rect: Rect, map: &CurrentMap, k: usize, label: &str) {
    let [half_width, half_height] = map.half;
    let ax = Axes::equal(rect.part(0.0, 0.0, 1.0, 0.9), ORIGIN2, half_height);
    let last = Point2::xy((map.columns - 1) as f32, (map.rows - 1) as f32);
    let corners = [
        Point2::xy(-half_width, -half_height),
        Point2::xy(half_width, half_height),
    ];
    let on_grid = box_map(corners, [ORIGIN2, last]);
    let [columns, rows] = last.to_euclidean().map(f64::from);
    let values = &map.frames[k];
    ax.image(c, 1, |p| {
        let [column, row] = on_grid.of(p).to_euclidean().map(f64::from);
        if !(0.0..=columns).contains(&column) || !(0.0..=rows).contains(&row) {
            return None;
        }
        let current = plot::bilinear(values, map.columns, column, row);
        Some(palette::GRID.faded(0.5) + current_light(current, 0.0).faded(1.3))
    });
    label_under(c, rect, label, 16.0, 0.98);
}

/// The fluxons' widths against their speeds, on the Lorentz factor's curve.
fn draw_contraction(c: &mut Canvas, rect: Rect, s: &Shown) {
    let ax = Axes::new(rect, [0.0, 1.0], [0.0, 1.05]);
    ax.frame(c, "WIDTH / REST WIDTH", "SPEED / SWIHART", "");
    let curve: Vec<Point2> = linspace(0.0, 4.0, 120)
        .into_iter()
        .map(|rapidity| Point2::xy(rapidity.tanh() as f32, (1.0 / rapidity.cosh()) as f32))
        .collect();
    ax.polyline(c, &curve, 1.4, palette::ORANGE);
    ax.scatter(c, &s.widths[0], plot::Marker::Ring, 5.0, palette::SKY);
    ax.scatter(c, &s.widths[1], plot::Marker::Cross, 4.0, palette::INK);
}

pub fn draw(c: &mut Canvas, s: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let phase = t / SECONDS;
    let top = Rect::new(w * 0.04, h * 0.14, w * 0.96, h * 0.55);
    draw_pendula(c, top, s, frame(phase, s.rods.len()));
    let ring = Rect::new(w * 0.03, h * 0.6, w * 0.24, h * 0.97);
    let k = frame(phase, s.ring.frames.len());
    draw_map(c, ring, &s.ring, k, "A FLUXON RING COLLAPSES");
    let line = Rect::new(w * 0.26, h * 0.6, w * 0.68, h * 0.97);
    let k = frame(phase, s.line.frames.len());
    draw_map(
        c,
        line,
        &s.line,
        k,
        "AN OBLIQUE FLUXON LINE REFLECTS FROM THE OPEN EDGE",
    );
    let chart = Rect::new(w * 0.75, h * 0.65, w * 0.97, h * 0.9);
    draw_contraction(c, chart, s);
    caption(
        c,
        "JOSEPHSON JUNCTION: FLUXONS AS RELATIVISTIC KINKS OF A PHASE DIRECTION",
        "THE PHASE IS A UNIT DIRECTION OF A PLANE JOINED TO SPACETIME; ITS WEDGE WITH THE PULL IS THE TORQUE (X+Y+T- TIMES A+B+)",
    );
}

fn main() {
    run_with(
        Anim::new("josephson", SECONDS).size(960, 540),
        || shown(N_STRIP_COLUMNS, N_SQUARE_SIDE, N_WIDE_COLUMNS, N_WIDE_ROWS),
        draw,
    );
}
