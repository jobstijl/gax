//! numga's `thermodynamics/paramagnetic_salt`: adiabatic demagnetization cools a slab of a
//! paramagnetic crystal around a magnetic refrigeration cycle, between a bath at 1 K at one
//! end and a load at 10 mK at the other.
//!
//! The algebra is planar projective spacetime with a degenerate direction for entropy
//! (`shared/thermodynamics_transport.rs`). The salt is spins of two levels in a lattice of
//! small heat capacity. A vertex's cell carries one state, a patch of spin in the turning
//! plane with an entropy, and the conjugate potential is the magnetic field's plane with the
//! temperature; the first law is their pairing. The energy is the lattice's heat alone, so
//! the field that holds the spins aligned is entropic, the spin entropy's slope times the
//! temperature: jets of the energy give the hyperbolic-tangent equation of state, and jets
//! of jets the stiffness whose cross term is the magnetocaloric effect (`salt.rs`). A field
//! applied in isolation moves entropy from the spins into the lattice and warms it; removed,
//! it cools it. The triangles' gradients pull the conductivity back to a conduction on the
//! vertices, and each step solves one heat balance of the cells' capacities, the conduction,
//! the closed switch to a reservoir and the magnetocaloric heat of the field's step.
//!
//! The animation shows the slab in the magnet's gap (greener the stronger the field), tinted
//! by temperature on a logarithmic scale, its spins (dots aligned, rings opposed), and the
//! two reservoirs' bars, flush where the switch is closed; beside it the chart of temperature
//! and entropy with the ideal cycle, the curves of the two held fields and of the applied
//! one, and the states of the slab's middle row; and under that the equation of state, the
//! magnetization against field over temperature, with the same states on it.

mod salt;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, colormap, light,
    palette, run_with,
};

use salt::{Frame, Potential, Sheet, State, entropy, field_unit, spin, temperature_unit};
use scenes::{
    BATH_TEMPERATURE, HIGHEST_FIELD, LENGTH, LOAD_TEMPERATURE, MOMENT, N_ACROSS, N_ALONG,
    N_PHASE_FRAMES, corners, equation_of_state, field_line, lines, phase_ends, refrigerator, salt,
    spin_draws, total_entropy,
};

/// numga's 40 milliseconds a frame.
const FRAME_SECONDS: f32 = 0.04;
/// The temperatures at the ends of the colour scale, and the chart's ranges.
const COLDEST: f32 = 3e-4;
const WARMEST: f32 = 5.0;
const CHART_TEMPERATURES: [f32; 2] = [3e-4, 6.0];
const CHART_ENTROPIES: [f32; 2] = [0.0, 0.76];
/// The magnet's gap around the slab, in slab widths.
const GAP: [[f32; 2]; 2] = [[-0.3, -0.22], [2.3, 1.22]];
/// A spin's marker, dark on the slab's tint; an opposed spin has a pale centre.
const SPIN: Light = light(0.03, 0.03, 0.1, 0.5);

const PHASES: [&str; 6] = [
    "MAGNETIZING ON THE BATH",
    "HELD: THE WARMTH DRAINS TO THE BATH",
    "DEMAGNETIZING, ISOLATED",
    "DEMAGNETIZING ON THE LOAD",
    "HELD: HEAT COMES IN FROM THE LOAD",
    "MAGNETIZING, ISOLATED",
];

/// A state's place on the chart: its potential's temperature and its entropy.
fn charted(state: State, potential: Potential) -> Point2 {
    Point2::xy(
        (potential & entropy()).s() as f32,
        (temperature_unit() & state).s() as f32,
    )
}

/// A curve of states on the chart.
fn curve(line: &[(State, Potential)]) -> Vec<Point2> {
    line.iter().map(|&(x, p)| charted(x, p)).collect()
}

/// A state's place on the equation of state: its field over its temperature, and its share
/// of the saturation magnetization.
fn magnetized(state: State, potential: Potential) -> Point2 {
    Point2::xy(
        ratio(potential),
        ((field_unit() & state).s() / MOMENT) as f32,
    )
}

/// A potential's field over its temperature.
fn ratio(potential: Potential) -> f32 {
    ((potential & spin()).s() / (potential & entropy()).s()) as f32
}

/// A temperature's tint, on the logarithmic scale.
fn tint(temperature: f32) -> Light {
    colormap::coolwarm(((temperature / COLDEST).ln() / (WARMEST / COLDEST).ln()).clamp(0.0, 1.0))
}

/// What the frames draw: the slab, the frames of the cycle with each one's drawn spins and
/// applied field's curve, the vertices off the border and those of the middle row, and the
/// chart's fixed curves.
struct Scene {
    sheet: Sheet,
    frames: Vec<Frame>,
    spins: Vec<Field<State>>,
    field_lines: Vec<Vec<Point2>>,
    interior: Vec<usize>,
    middle_row: Vec<usize>,
    held_lines: [Vec<Point2>; 2],
    cycle: Vec<Point2>,
    equation_of_state: Vec<Point2>,
    largest_ratio: f32,
    entropies: Vec<f64>,
}

impl Scene {
    /// The cycle on a slab of `n_along` by `n_across` vertices.
    fn new(n_along: usize, n_across: usize) -> Scene {
        let (sheet, lattice, frames) = refrigerator(n_along, n_across);
        let n = n_along * n_across;
        let draws = spin_draws(n);
        let salt = salt();
        let on_border = |v: usize| {
            let (column, row) = (v / n_across, v % n_across);
            column == 0 || column == n_along - 1 || row == 0 || row == n_across - 1
        };
        let (entropies, temperatures) = corners();
        let eos = equation_of_state();
        let cycle =
            (0..5).map(|k| Point2::xy(temperatures[k % 4].s() as f32, entropies[k % 4].s() as f32));
        Scene {
            spins: (frames.iter())
                .map(|frame| salt.drawn_spins(&frame.states, &draws))
                .collect(),
            field_lines: (frames.iter())
                .map(|frame| curve(&field_line(frame.field)))
                .collect(),
            interior: (0..n).filter(|&v| !on_border(v)).collect(),
            middle_row: (0..n_along)
                .map(|i| i * n_across + (n_across - 1) / 2)
                .collect(),
            held_lines: lines().map(|line| curve(&line)),
            cycle: cycle.collect(),
            equation_of_state: eos.iter().map(|&(x, p)| magnetized(x, p)).collect(),
            largest_ratio: eos.last().map_or(1.0, |&(_, p)| ratio(p)),
            entropies: (frames.iter())
                .map(|frame| total_entropy(&lattice, frame).s() / LENGTH)
                .collect(),
            sheet,
            frames,
        }
    }
}

/// The slab in `rect`: the magnet's gap washed by the field, the triangles tinted by their
/// corners' mean temperature, the reservoirs' bars and the spins.
fn slab_panel(c: &mut Canvas, rect: Rect, sc: &Scene, index: usize) {
    let frame = &sc.frames[index];
    let centre = Point2::xy(0.5 * LENGTH as f32, 0.5);
    let ax = Axes::equal(rect, centre, 0.85);
    // The square root keeps a field of millitesla visible.
    let strength = (frame.field & spin()).s() / HIGHEST_FIELD;
    let [[x0, y0], [x1, y1]] = GAP;
    let gap = [
        Point2::xy(x0, y0),
        Point2::xy(x1, y0),
        Point2::xy(x1, y1),
        Point2::xy(x0, y1),
    ];
    #[allow(clippy::disallowed_methods)] // a tone curve, not a length: a weak field stays visible
    let glow = 0.3 * strength.sqrt() as f32;
    ax.fill(c, &gap, palette::GREEN, glow);
    let rim: Vec<[Point2; 2]> = (0..4).map(|k| [gap[k], gap[(k + 1) % 4]]).collect();
    ax.stroke(c, &rim, 1.2, palette::GREEN.faded(0.7));
    let temperature = |v: usize| (frame.potentials.site(v) & entropy()).s() as f32;
    for face in sc.sheet.faces() {
        let mean = face.iter().map(|&v| temperature(v).ln()).sum::<f32>() / 3.0;
        ax.fill(c, &face.map(|v| sc.sheet.places[v]), tint(mean.exp()), 1.0);
    }
    // The reservoirs' bars: against the slab's end where the switch is closed, off it where
    // it is open.
    let reservoirs = [BATH_TEMPERATURE, LOAD_TEMPERATURE];
    for (k, reservoir) in reservoirs.into_iter().enumerate() {
        let outward = if k == 0 { -1.0 } else { 1.0 };
        let off = if frame.linked == k + 1 { 0.03 } else { 0.1 };
        let x = k as f32 * LENGTH as f32 + outward * off;
        let (low, high) = (Point2::xy(x, 0.0), Point2::xy(x, 1.0));
        ax.line(c, low, high, 5.0, tint(reservoir as f32));
    }
    let spins = &sc.spins[index];
    let opposed: Vec<usize> = (sc.interior.iter().copied())
        .filter(|&v| (field_unit() & spins.site(v)).s() < 0.0)
        .collect();
    let at = |sites: &[usize]| -> Vec<_> { sites.iter().map(|&v| sc.sheet.places[v]).collect() };
    ax.scatter(c, &at(&sc.interior), Marker::Dot, 8.0, SPIN);
    ax.scatter(c, &at(&opposed), Marker::Dot, 3.5, palette::INK);
}

/// The chart of temperature and entropy in `rect`: the held fields' curves, the ideal cycle,
/// the applied field's curve and the states of the slab's middle row.
fn chart_panel(c: &mut Canvas, rect: Rect, sc: &Scene, index: usize) {
    let ax = Axes::new(rect, CHART_TEMPERATURES, CHART_ENTROPIES).log_x();
    ax.frame(c, "", "TEMPERATURE (K)", "ENTROPY PER SPIN");
    ax.clip(c);
    for line in &sc.held_lines {
        ax.polyline(c, line, 1.0, palette::INK.faded(0.35));
    }
    ax.polyline(c, &sc.cycle, 1.4, palette::INK.faded(0.7));
    ax.polyline(c, &sc.field_lines[index], 2.0, palette::GREEN);
    let frame = &sc.frames[index];
    let dots: Vec<Point2> = (sc.middle_row.iter())
        .map(|&v| charted(frame.states.site(v), frame.potentials.site(v)))
        .collect();
    ax.scatter(c, &dots, Marker::Dot, 4.0, palette::YELLOW);
    c.unclip();
}

/// The equation of state in `rect`: the share of the saturation magnetization against field
/// over temperature, the hyperbolic tangent, with the states of the slab's middle row.
fn state_panel(c: &mut Canvas, rect: Rect, sc: &Scene, index: usize) {
    let ax = Axes::new(rect, [0.0, sc.largest_ratio], [0.0, 1.05]);
    ax.frame(c, "", "FIELD / TEMPERATURE (T/K)", "MAGNETIZATION");
    ax.clip(c);
    ax.polyline(c, &sc.equation_of_state, 1.4, palette::INK.faded(0.7));
    let frame = &sc.frames[index];
    let dots: Vec<Point2> = (sc.middle_row.iter())
        .map(|&v| magnetized(frame.states.site(v), frame.potentials.site(v)))
        .collect();
    ax.scatter(c, &dots, Marker::Dot, 4.0, palette::YELLOW);
    c.unclip();
}

fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let index = ((t / FRAME_SECONDS) as usize).min(sc.frames.len() - 1);
    let slab = screen.part(0.03, 0.2, 0.6, 0.82);
    slab_panel(c, slab, sc, index);
    chart_panel(c, screen.part(0.69, 0.17, 0.97, 0.55), sc, index);
    state_panel(c, screen.part(0.69, 0.68, 0.97, 0.9), sc, index);
    let phase = phase_ends()
        .iter()
        .filter(|&&end| end < index)
        .count()
        .min(5);
    let frame = &sc.frames[index];
    let n = frame.potentials.len() as f64;
    let mean = (frame.potentials.iter())
        .map(|p| (p & entropy()).s().ln())
        .sum::<f64>()
        / n;
    let mean = mean.exp();
    let temperature = if mean < 1.0 {
        format!("{:.1} mK", 1e3 * mean)
    } else {
        format!("{mean:.2} K")
    };
    let labels = [
        PHASES[phase].to_string(),
        format!(
            "FIELD {:.3} T   TEMPERATURE {temperature}   ENTROPY {:.3}",
            (frame.field & spin()).s(),
            sc.entropies[index]
        ),
    ];
    for (row, label) in labels.iter().enumerate() {
        let at = slab.bottom_middle() + Point2::direction(0.0, 14.0 + 15.0 * row as f32);
        c.text(label, at, 10.0, palette::INK, Align::Center);
    }
    caption(
        c,
        "A PARAMAGNETIC SALT",
        "MAGNETIZED ON THE BATH AND DEMAGNETIZED ALONE, THE SPINS COOL THE LATTICE A HUNDREDFOLD",
    );
}

fn main() {
    let seconds = (N_PHASE_FRAMES.iter().sum::<usize>() + 1) as f32 * FRAME_SECONDS;
    run_with(
        Anim::new("paramagnetic salt", seconds).size(960, 540),
        || Scene::new(N_ALONG, N_ACROSS),
        draw,
    );
}
