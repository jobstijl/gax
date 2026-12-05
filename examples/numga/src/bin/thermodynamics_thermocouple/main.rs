//! numga's `thermodynamics/thermocouple`: the Seebeck and Peltier effects on a hairpin of two
//! metals, as coupled transport of charge and entropy on a triangle mesh.
//!
//! The algebra is planar projective spacetime with a degenerate direction for entropy
//! (`shared/thermodynamics_transport.rs`). Conduction electrons carry charge and entropy,
//! lattice vibrations entropy alone, and the electrons of the two metals carry different
//! entropies per charge. A carrier's parcel joined with its velocity is its flux; with a
//! mobility between the flux map and its adjugate, a metal's response from drives to fluxes
//! is its own adjugate. The triangles' gradients pull the responses back to a symmetric
//! conductance on the vertices, the dual cells store entropy, and the potentials settle by
//! backward Euler from equilibrium, one foot held on a cold block.
//!
//! Two runs share the operators. Heat fed into the junction warms the legs and builds a
//! voltage between the feet (Seebeck); current drawn from the second foot cools the junction
//! (Peltier). Because the conductance and the storage are their own adjugates, the voltage per
//! unit heating is the cooling per unit current at every instant (Kelvin's relation): numga's
//! test, to `1e-9`.
//!
//! The animation shows the two hairpins' temperatures as they settle (red warmer, blue
//! cooler than the block, each run on its own scale), the feet and the junction marked, and
//! the two readings over time, one curve under the other.

mod couple;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::shared::thermodynamics_transport::{Potential, Scalar, entropy};
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Marker, Point2, Rect, backdrop, caption, colormap, palette, run_with,
};

use scenes::{HEIGHT, Hairpin, N_FRAMES, SPACING, TIME_STEP, hairpin, operators, readings, states};

/// numga's animation: 75 frames of 40 milliseconds.
const SECONDS: f32 = N_FRAMES as f32 * 0.04;

/// What the frames draw: the hairpin, the two runs' potentials, and their readings.
struct Scene {
    hairpin: Hairpin,
    runs: [Vec<Field<Potential>>; 2],
    voltage: Vec<Scalar>,
    cooling: Vec<Scalar>,
}

impl Scene {
    /// The two runs on the hairpin at `spacing` over `n_frames`.
    fn new(spacing: f64, n_frames: usize) -> Scene {
        let hairpin = hairpin(spacing);
        let (loss, storage) = operators(&hairpin, &hairpin.feet[1]);
        let runs = states(&hairpin, &loss, &storage, n_frames);
        let (voltage, cooling) = readings(&hairpin, &runs);
        Scene {
            hairpin,
            runs,
            voltage,
            cooling,
        }
    }
}

/// A vertex's temperature above the block's: its potential's reading of unit entropy.
fn temperature(potentials: &Field<Potential>, v: usize) -> f32 {
    (potentials.site(v) & entropy()).s() as f32
}

/// The hairpin in `rect`, each triangle tinted by its corners' mean temperature against
/// `scale`, with its border, the junction between the metals, the feet and the junction's
/// vertices.
fn hairpin_panel(
    c: &mut Canvas,
    rect: Rect,
    sc: &Scene,
    potentials: &Field<Potential>,
    scale: f32,
) {
    let ax = Axes::equal(
        rect,
        Point2::xy(0.0, 0.5 * HEIGHT as f32),
        0.55 * HEIGHT as f32,
    );
    let sheet = &sc.hairpin.sheet;
    for face in sheet.faces() {
        let mean = face
            .iter()
            .map(|&v| temperature(potentials, v))
            .sum::<f32>()
            / 3.0;
        let tint = colormap::coolwarm(0.5 + 0.5 * mean / scale);
        ax.fill(c, &face.map(|v| sheet.places[v]), tint, 1.0);
    }
    let border: Vec<[_; 2]> = sheet
        .topology
        .exterior(1)
        .into_iter()
        .map(|e| sheet.topology.simplex(1, e))
        .map(|e| [sheet.places[e[0]], sheet.places[e[1]]])
        .collect();
    ax.stroke(c, &border, 1.2, palette::INK.faded(0.5));
    let top = HEIGHT as f32;
    let seam = [
        Point2::xy(0.0, top - scenes::BRIDGE as f32),
        Point2::xy(0.0, top),
    ];
    ax.dashed(c, &seam, 1.2, 4.0, palette::INK.faded(0.6));
    let at = |sites: &[usize]| -> Vec<_> { sites.iter().map(|&v| sheet.places[v]).collect() };
    for foot in &sc.hairpin.feet {
        ax.scatter(c, &at(foot), Marker::Square, 4.0, palette::YELLOW);
    }
    ax.scatter(c, &at(&sc.hairpin.junction), Marker::Dot, 5.0, palette::INK);
}

/// The largest temperature, up or down, a run reaches at its vertices.
fn swing(run: &[Field<Potential>]) -> f32 {
    run.iter()
        .flat_map(|p| (0..p.len()).map(|v| temperature(p, v).abs()))
        .fold(1e-12, f32::max)
}

fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let n = sc.voltage.len();
    let frame = ((t / SECONDS * n as f32) as usize).min(n - 1);
    let labels = [
        [
            "HEAT INTO THE JUNCTION".to_string(),
            format!("FOOT VOLTAGE {:.3}", sc.voltage[frame].s()),
        ],
        [
            "CURRENT OUT OF A FOOT".to_string(),
            format!("JUNCTION COOLS BY {:.3}", sc.cooling[frame].s()),
        ],
    ];
    for (k, (run, label)) in sc.runs.iter().zip(&labels).enumerate() {
        let rect = screen.part(0.03 + 0.25 * k as f32, 0.15, 0.25 + 0.25 * k as f32, 0.9);
        hairpin_panel(c, rect, sc, &run[frame], swing(run));
        for (row, line) in label.iter().enumerate() {
            let at = rect.bottom_middle() + Point2::direction(0.0, 14.0 + 15.0 * row as f32);
            c.text(line, at, 10.0, palette::INK, Align::Center);
        }
    }
    // The readings over time: the cooling drawn wide under the voltage, which covers it.
    let times: Vec<f32> = (0..n).map(|i| (i as f64 * TIME_STEP) as f32).collect();
    let curve = |values: &[Scalar]| -> Vec<Point2> {
        times
            .iter()
            .zip(values)
            .map(|(t, v)| Point2::xy(*t, v.s() as f32))
            .collect()
    };
    let (voltage, cooling) = (curve(&sc.voltage), curve(&sc.cooling));
    let top = voltage
        .iter()
        .chain(&cooling)
        .map(|p| p.to_euclidean()[1])
        .fold(1e-6, f32::max);
    let ax = Axes::new(
        screen.part(0.58, 0.2, 0.96, 0.84),
        [0.0, times[n - 1].max(1e-6)],
        [0.0, 1.4 * top],
    );
    ax.frame(c, "THE TWO READINGS", "TIME", "");
    ax.polyline(c, &cooling, 5.0, palette::ORANGE.faded(0.5));
    ax.polyline(c, &voltage, 1.6, palette::SKY);
    ax.scatter(c, &[voltage[frame]], Marker::Ring, 10.0, palette::INK);
    ax.legend(
        c,
        &[
            ("FOOT VOLTAGE PER UNIT HEATING", palette::SKY),
            (
                "JUNCTION COOLING PER UNIT CURRENT",
                palette::ORANGE.faded(0.5),
            ),
        ],
    );
    let note = ax.at(0.5, 0.1);
    ax.text(
        c,
        note,
        "EQUAL AT EVERY INSTANT: KELVIN'S RELATION",
        10.0,
        palette::INK.faded(0.6),
        Align::Center,
    );
    caption(
        c,
        "A THERMOCOUPLE",
        "TWO METALS, CHARGE AND ENTROPY CARRIED TOGETHER: THE SEEBECK VOLTAGE IS THE PELTIER COOLING",
    );
}

fn main() {
    run_with(
        Anim::new("thermocouple", SECONDS).size(960, 540),
        || Scene::new(SPACING, N_FRAMES),
        draw,
    );
}
