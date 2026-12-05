//! numga's `fluids/superfluid`: helium below the lambda point as two interpenetrating fluids
//! in a planar cavity, in the projective plane joined with degenerate directions for mass
//! and entropy.
//!
//! A superfluid component carries mass and no entropy; a normal component carries the rest
//! of the mass and all of the entropy. A state is the mass and the entropy per volume at a
//! vertex, a point along the duals of `m` and `s`; the liquid's stiffness, two dyads, reads
//! its chemical potential and its temperature, a vector along `m` and `s`. Minus their
//! gradient, wedged with the potentials, is a bivector drive; its commutator with a
//! component's parcel is the push on it, by the mass and the entropy the parcel holds. A
//! velocity joined with its parcel is a flux, and a corner's gradient wedged with the flux is
//! what leaves that vertex's dual cell.
//!
//! Heat sets the normal fluid moving out and the superfluid in: second sound, a wave of
//! temperature at near constant pressure. A porous wall clamps the normal fluid, and only
//! the superfluid passes: fourth sound, ten times faster, and under a steady heater the
//! fountain pressure, the entropy per volume times the difference of temperature (London).
//! The speeds are the eigenvalues of the parcels' mobility against the compliance.
//!
//! The animation shows numga's two runs, the temperature above the pressure: a heat pulse
//! in banded shades, and a steady heater; beside them the sound speeds against the measured
//! ones, and the pressure across the wall against London's.

mod helium;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_colour::Srgb;
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, colormap, label_above,
    palette, run_with,
};

use helium::{Potential, Scalar, State};
use scenes::{
    FIRST_SOUNDS, FOURTH_SOUNDS, HEIGHT, N_COLUMNS, N_ROWS, N_STEPS, PULSE_RISE, SECOND_SOUNDS,
    TEMPERATURES, WARMING_RATE, WIDTH, barometer, cavity_scene, chamber_weights,
    fountain_per_kelvin, frame_times, heat_pulse, sound_curves, steady_heater, thermometer,
    weighted_reading,
};

/// numga's animations: frames of 40 milliseconds; the bands of the pulse's shades (odd, with
/// a neutral band about zero); the shares of the pulse's rise and of its fountain pressure
/// at which the shades saturate, and the heater's share of its chamber's mean warming.
const FRAME_SECONDS: f32 = 0.04;
const N_BANDS: usize = 9;
const PULSE_TEMPERATURE_SHARE: f64 = 0.2;
const PULSE_PRESSURE_SHARE: f64 = 0.1;
const HEATER_SHARE: f64 = 1.5;

/// What the frames draw: the cavity, the frames of the two runs, the sound curves, and the
/// heater's difference of pressure between the chambers with London's fountain pressure.
pub struct Shown {
    n_columns: usize,
    pulse: Vec<Field<State>>,
    heater: Vec<Field<State>>,
    sounds: [[[Scalar; 2]; 8]; 2],
    times: Vec<f64>,
    pressures: Vec<Scalar>,
    fountain: Vec<Scalar>,
    /// The wall of powder's border and the cavity's, as strokes.
    walls: Vec<[gax::pga2d::Point; 2]>,
}

impl Shown {
    /// The two runs over `n_steps` in a cavity of `n_columns` by `n_rows` vertices.
    fn new(n_columns: usize, n_rows: usize, n_steps: usize) -> Shown {
        let scene = cavity_scene(n_columns, n_rows);
        let pulse = heat_pulse(&scene, n_steps);
        let heater = steady_heater(&scene, n_steps);
        let geometry = scene.cavity.geometry();
        let difference = chamber_weights(&scene.cavity, &geometry.dual_areas);
        let across = |reading: Potential| -> Vec<Scalar> {
            heater
                .iter()
                .map(|state| weighted_reading(&difference, reading, state))
                .collect()
        };
        let fountain = across(thermometer())
            .into_iter()
            .map(|difference| difference * fountain_per_kelvin())
            .collect();
        let topology = &scene.cavity.topology;
        let powder: Vec<usize> = (0..scene.powder.len())
            .filter(|&f| scene.powder[f])
            .collect();
        let borders = [topology.subset::<3>(&powder).border(), topology.border()];
        let walls = borders
            .iter()
            .flat_map(|border| border.simplices(1))
            .map(|edge| [scene.cavity.places[edge[0]], scene.cavity.places[edge[1]]])
            .collect();
        Shown {
            n_columns,
            times: frame_times(heater.len()),
            pressures: across(barometer()),
            fountain,
            sounds: sound_curves(),
            walls,
            pulse,
            heater,
        }
    }
}

/// Purple through white to orange, low to high (matplotlib's `PuOr_r`, numga's choice).
fn pressure_shade(t: f32) -> Light {
    colormap::stops(
        t,
        &[
            Srgb::rgb(0.176, 0.000, 0.294),
            Srgb::rgb(0.600, 0.557, 0.765),
            Srgb::rgb(0.969, 0.969, 0.969),
            Srgb::rgb(0.992, 0.722, 0.388),
            Srgb::rgb(0.498, 0.231, 0.031),
        ],
    )
}

/// How a cavity's panel shades a reading: the potential that reads it, the reading at which
/// the shades saturate, the bands (none: continuous), and the shades.
struct Shading {
    reading: Potential,
    scale: f64,
    n_bands: Option<usize>,
    shades: fn(f32) -> Light,
}

/// The cavity in `rect`, each place shaded by what the reading reads of the state there,
/// between the vertices of its grid cell; the walls stroked over it.
fn draw_cavity(c: &mut Canvas, rect: Rect, shown: &Shown, shading: &Shading, state: &Field<State>) {
    let shares: Vec<f64> = state
        .iter()
        .map(|held| ((shading.reading & held).s() / shading.scale).clamp(-1.0, 1.0))
        .collect();
    let n_rows = shares.len() / shown.n_columns;
    let middle = Point2::xy(0.5 * WIDTH as f32, 0.5 * HEIGHT as f32);
    let ax = Axes::equal(rect, middle, 0.52 * HEIGHT as f32);
    ax.image(c, 1, |q| {
        let [across, up] = q.to_euclidean().map(f64::from);
        if !(0.0..=WIDTH).contains(&across) || !(0.0..=HEIGHT).contains(&up) {
            return None;
        }
        let column = across / WIDTH * (shown.n_columns - 1) as f64;
        let row = up / HEIGHT * (n_rows - 1) as f64;
        let share = gax_numga_examples::plot::bilinear(&shares, shown.n_columns, column, row);
        let share = shading.n_bands.map_or(share, |n| {
            let spacing = 2.0 / (n - 1) as f64;
            (share / spacing).round() * spacing
        });
        Some((shading.shades)(0.5 + 0.5 * share as f32))
    });
    ax.stroke(c, &shown.walls, 1.2, palette::INK.faded(0.6));
}

/// A speed from its square, clipped at zero (the clamped liquid's still mode is zero but
/// for rounding).
#[allow(clippy::disallowed_methods)] // a speed from an eigenvalue, a number's root
fn speed(squared: Scalar) -> f32 {
    squared.s().max(0.0).sqrt() as f32
}

/// The sound speeds over the temperature: the computed curves, and the measured speeds as
/// rings (first sound is the table's own).
fn draw_sounds(c: &mut Canvas, rect: Rect, shown: &Shown) {
    let ax = Axes::new(rect, [1.15, 1.95], [10.0, 400.0]).log_y();
    ax.frame(c, "SOUND SPEEDS", "TEMPERATURE (K)", "M/S");
    let over = |values: &dyn Fn(usize) -> f32| -> Vec<Point2> {
        (0..TEMPERATURES.len())
            .map(|index| Point2::xy(TEMPERATURES[index] as f32, values(index)))
            .collect()
    };
    let [bulk, powder] = &shown.sounds;
    let first = over(&|index| FIRST_SOUNDS[index] as f32);
    let curves = [
        (
            over(&|index| speed(powder[index][1])),
            over(&|index| FOURTH_SOUNDS[index] as f32),
            palette::SKY,
        ),
        (
            over(&|index| speed(bulk[index][0])),
            over(&|index| SECOND_SOUNDS[index] as f32),
            palette::ORANGE,
        ),
    ];
    ax.polyline(c, &first, 1.4, palette::INK.faded(0.6));
    for (computed, measured, shade) in &curves {
        ax.polyline(c, computed, 1.6, *shade);
        ax.scatter(c, measured, Marker::Ring, 6.0, *shade);
    }
    ax.legend(
        c,
        &[
            ("FIRST", palette::INK.faded(0.6)),
            ("FOURTH", palette::SKY),
            ("SECOND", palette::ORANGE),
        ],
    );
}

/// The heater's difference of pressure between the chambers over time, and London's
/// fountain pressure of the difference of temperature, with the frame shown.
fn draw_fountain(c: &mut Canvas, rect: Rect, shown: &Shown, frame: usize) {
    let curve = |values: &[Scalar]| -> Vec<Point2> {
        shown
            .times
            .iter()
            .zip(values)
            .map(|(time, value)| Point2::xy(*time as f32, value.s() as f32))
            .collect()
    };
    let (pressures, fountain) = (curve(&shown.pressures), curve(&shown.fountain));
    let heights = pressures
        .iter()
        .chain(&fountain)
        .map(|p| p.to_euclidean()[1]);
    let (low, high) = heights.fold((-1e-6f32, 1e-6f32), |(low, high), h| {
        (low.min(h), high.max(h))
    });
    let last = shown.times.last().map_or(1.0, |time| time.max(1e-6) as f32);
    let ax = Axes::new(rect, [0.0, last], [1.1 * low, 1.3 * high]);
    ax.frame(c, "ACROSS THE WALL", "TIME (MS)", "PA");
    ax.polyline(c, &fountain, 4.0, palette::ORANGE.faded(0.5));
    ax.polyline(c, &pressures, 1.6, palette::SKY);
    ax.scatter(c, &[pressures[frame]], Marker::Dot, 6.0, palette::SKY);
    ax.legend(
        c,
        &[("PRESSURE", palette::SKY), ("LONDON'S", palette::ORANGE)],
    );
}

fn draw(c: &mut Canvas, shown: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let n_frames = shown.pulse.len();
    let frame = ((t / FRAME_SECONDS) as usize) % n_frames;
    // The heater's shades saturate at a share of its chamber's mean warming by the run's end.
    let warming =
        HEATER_SHARE * WARMING_RATE * shown.times.last().map_or(1.0, |time| time.max(1e-9));
    let runs = [
        (
            "A HEAT PULSE",
            &shown.pulse,
            PULSE_TEMPERATURE_SHARE * PULSE_RISE,
            PULSE_PRESSURE_SHARE * fountain_per_kelvin() * PULSE_RISE,
            Some(N_BANDS),
        ),
        (
            "A STEADY HEATER",
            &shown.heater,
            warming,
            fountain_per_kelvin() * warming,
            None,
        ),
    ];
    for (k, (name, states, temperature_scale, pressure_scale, n_bands)) in
        runs.into_iter().enumerate()
    {
        let x0 = 0.02 + 0.33 * k as f32;
        let above = screen.part(x0, 0.22, x0 + 0.31, 0.52);
        let below = screen.part(x0, 0.62, x0 + 0.31, 0.92);
        let panels = [
            (
                above,
                thermometer(),
                temperature_scale,
                colormap::rdbu as fn(f32) -> Light,
                "TEMPERATURE",
            ),
            (
                below,
                barometer(),
                pressure_scale,
                pressure_shade as fn(f32) -> Light,
                "PRESSURE",
            ),
        ];
        for (rect, reading, scale, shades, quantity) in panels {
            let shading = Shading {
                reading,
                scale,
                n_bands,
                shades,
            };
            draw_cavity(c, rect, shown, &shading, &states[frame]);
            label_above(c, rect, &format!("{name}: {quantity}"), 9.0, 2.0);
        }
    }
    draw_sounds(c, screen.part(0.74, 0.24, 0.97, 0.5), shown);
    draw_fountain(c, screen.part(0.74, 0.64, 0.97, 0.9), shown, frame);
    caption(
        c,
        "SUPERFLUID HELIUM",
        "TWO FLUIDS PUSHED BY A DRIVE'S COMMUTATOR WITH WHAT THEY HOLD; A POROUS WALL PASSES ONLY THE SUPERFLUID",
    );
}

fn main() {
    let frames = N_STEPS / scenes::STRIDE + 1;
    run_with(
        Anim::new("superfluid", frames as f32 * FRAME_SECONDS).size(960, 540),
        || Shown::new(N_COLUMNS, N_ROWS, N_STEPS),
        draw,
    );
}
