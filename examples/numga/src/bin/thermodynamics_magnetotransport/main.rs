//! numga's `thermodynamics/magnetotransport`: electrons and holes carry charge and heat across
//! a Hall bar and a Corbino ring in a magnetic field through the plane.
//!
//! The algebra is planar projective spacetime with a degenerate direction for entropy
//! (`shared/thermodynamics_transport.rs`, the thermocouple's). Electrons and holes carry
//! opposite charges and the same entropy, so a fall of the electrochemical potential pushes
//! them opposite ways and a fall of the temperature the same way. The field turns each
//! drifting kind by its Hall angle, opposite charges opposite ways: a carrier's steady drift
//! inverts the scaled rotor `1 - valence * mobility * magnetic`. Reversing the field takes
//! the response `Flux <- Drive` to its adjugate (Onsager and Casimir).
//!
//! Along an insulated bar one kind of carrier builds a Hall voltage across it that cancels
//! the deflection. At compensation the two kinds' transverse charge currents cancel, no Hall
//! voltage forms, the resistance rises with the field, and under a fall of temperature the
//! field parts electrons and holes to opposite edges: the Nernst voltage peaks where the Hall
//! voltage vanishes. Around the ring the rims short the transverse voltage, so the carriers
//! spiral at every balance.
//!
//! The animation sweeps the balance from electrons alone through compensation to holes alone,
//! heat-driven: the bar and the ring tinted by temperature, with the drifts of the electrons
//! (blue) and the holes (orange) weighted by their densities, and the bar's Hall resistance
//! and Nernst signal over the balance.

mod magneto;
mod scenes;
#[cfg(test)]
mod tests;

use gax::pga2d::Point;
use gax_numga_examples::shared::thermodynamics_transport::{entropy, x, y};
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, colormap, palette, run_with,
};

use magneto::{Conductor, Steady};
use scenes::{
    Bar, INNER_RADIUS, LENGTH, N_COLUMNS, N_FRAMES, N_RINGS, N_ROWS, N_SECTORS, Readings,
    TEMPERATURE_FALL, balance, bar, bar_readings, carriers, conductor_state, densities,
    interior_readings, magnetic, ring,
};

/// One of the bar's readings.
type Reading = fn(&Readings) -> f64;

/// numga's animation: 75 frames of 40 milliseconds.
const SECONDS: f32 = N_FRAMES as f32 * 0.04;

/// What the frames draw: the two conductors, their steady states over the balance sweep, the
/// bar's readings, and the same readings from the response alone.
struct Scene {
    bar: Bar,
    ring: Conductor,
    bars: Vec<Steady>,
    rings: Vec<Steady>,
    readings: Vec<Readings>,
    interior: Vec<Readings>,
}

impl Scene {
    /// The balance sweep on a bar and a ring of the given lattices.
    fn new(n_rows: usize, n_columns: usize, n_rings: usize, n_sectors: usize) -> Scene {
        let (bar, ring) = (bar(n_rows, n_columns), ring(n_rings, n_sectors));
        let state = |conductor: &Conductor, span: f64, frame: usize| {
            conductor_state(conductor, span, magnetic(), &carriers(), densities(frame))
        };
        let bars: Vec<Steady> = (0..N_FRAMES)
            .map(|frame| state(&bar.conductor, LENGTH, frame))
            .collect();
        let rings = (0..N_FRAMES)
            .map(|frame| state(&ring, 1.0 - INNER_RADIUS, frame))
            .collect();
        let readings = bars.iter().map(|state| bar_readings(&bar, state)).collect();
        Scene {
            bar,
            ring,
            bars,
            rings,
            readings,
            interior: (0..N_FRAMES).map(interior_readings).collect(),
        }
    }
}

/// A conductor under the fall of temperature: its triangles tinted by temperature over
/// `swing`, its border, and at every `stride`-th triangle the two carriers' drifts, weighted
/// by their densities and drawn `reach` long per unit.
fn conductor_panel(
    c: &mut Canvas,
    ax: &Axes,
    conductor: &Conductor,
    state: &Steady,
    swing: f64,
    (stride, reach): (usize, f64),
) {
    let sheet = &conductor.sheet;
    let temperature = |v: usize| (state.thermal.site(v) & entropy()).s();
    for face in sheet.faces() {
        let mean = face.iter().map(|&v| temperature(v)).sum::<f64>() / 3.0;
        let tint = colormap::coolwarm(0.5 + 0.5 * (mean / swing).clamp(-1.0, 1.0) as f32);
        ax.fill(c, &face.map(|v| sheet.places[v]), tint, 0.8);
    }
    let border: Vec<[Point; 2]> = sheet
        .topology
        .exterior(1)
        .into_iter()
        .map(|e| sheet.topology.simplex(1, e))
        .map(|e| [sheet.places[e[0]], sheet.places[e[1]]])
        .collect();
    ax.stroke(c, &border, 1.2, palette::INK.faded(0.5));
    let inks = [palette::SKY, palette::ORANGE];
    for (f, centre) in sheet.centres().into_iter().enumerate().step_by(stride) {
        for ((drifts, density), ink) in state.thermal_drifts.iter().zip(state.densities).zip(inks) {
            let drift = drifts.site(f) * (reach * density);
            let tip = centre + Point::direction((x() & drift).s(), (y() & drift).s());
            ax.arrow(c, centre, tip, 1.6, 6.0, ink);
        }
    }
}

fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let k = ((t / SECONDS * N_FRAMES as f32) as usize).min(N_FRAMES - 1);
    let half = (0.5 * LENGTH) as f32;
    let bar_rect: Rect = screen.part(0.03, 0.16, 0.56, 0.5);
    let bar_ax = Axes::equal(bar_rect, Point2::xy(half, 0.0), 0.62);
    let bar_swing = TEMPERATURE_FALL * LENGTH / 2.0;
    conductor_panel(
        c,
        &bar_ax,
        &sc.bar.conductor,
        &sc.bars[k],
        bar_swing,
        (13, 0.35),
    );
    let ring_rect: Rect = screen.part(0.03, 0.5, 0.56, 0.98);
    let ring_ax = Axes::equal(ring_rect, Point2::xy(0.0, 0.0), 1.12);
    let ring_swing = TEMPERATURE_FALL * (1.0 - INNER_RADIUS) / 2.0;
    conductor_panel(c, &ring_ax, &sc.ring, &sc.rings[k], ring_swing, (7, 0.3));
    // The bar's readings over the balance: at its probes, and (dashed) from the response
    // alone, the drives inside an endless bar.
    let curve = |readings: &[Readings], reading: Reading| -> Vec<Point2> {
        (0..N_FRAMES)
            .map(|frame| Point2::xy(balance(frame) as f32, reading(&readings[frame]) as f32))
            .collect()
    };
    let ax = Axes::new(
        screen.part(0.64, 0.22, 0.96, 0.86),
        [-1.0, 1.0],
        [-2.8, 8.4],
    );
    ax.frame(c, "THE BAR'S READINGS", "ELECTRONS TO HOLES", "");
    let shown: [(&str, Reading, Light); 3] = [
        ("RESISTANCE", |r| r.resistance, palette::PURPLE),
        ("HALL RESISTANCE", |r| r.hall, palette::GREEN),
        ("NERNST SIGNAL", |r| r.nernst, palette::YELLOW),
    ];
    for (_, reading, ink) in shown {
        ax.dashed(c, &curve(&sc.interior, reading), 1.2, 5.0, ink.faded(0.6));
        let measured = curve(&sc.readings, reading);
        ax.polyline(c, &measured, 1.8, ink);
        ax.scatter(c, &[measured[k]], Marker::Ring, 10.0, palette::INK);
    }
    ax.legend(c, &shown.map(|(name, _, ink)| (name, ink)));
    caption(
        c,
        "ELECTRONS AND HOLES IN A MAGNETIC FIELD",
        "HEAT FLOWS LEFT TO RIGHT AND RIM TO RIM: AT COMPENSATION THE HALL VOLTAGE VANISHES AND THE NERNST VOLTAGE PEAKS",
    );
}

fn main() {
    run_with(
        Anim::new("magnetotransport", SECONDS).size(960, 540),
        || Scene::new(N_ROWS, N_COLUMNS, N_RINGS, N_SECTORS),
        draw,
    );
}
