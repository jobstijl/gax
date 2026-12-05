//! numga's `electromagnetism/dynamo`: a hydromagnetic dynamo in a planet's core, in spacetime
//! (`gax::sta`).
//!
//! A conducting fluid stirred in the outer core stretches and twists a weak seed field until
//! the magnetic force on the conduction current it induces brakes the flow, and the two settle
//! into exchanging energy. The ball is of tetrahedra: an inner core, the fluid shell, and a
//! weakly conducting mantle. Edge potentials give a magnetic plane without monopoles in each
//! tetrahedron through Whitney forms, built from the corners' simplex gradients. The moving
//! fluid meets the magnetic plane in a motional electric field, which drives the conduction
//! current; the magnetic plane paired back with that current is the Lorentz force on the flow.
//!
//! The flow lives in the slowest incompressible modes of the shell (the enstrophy's eigenmodes
//! against the kinetic energy, on seeds projected free of inflow), stirred towards a helical
//! flow of two Chandrasekhar–Kendall spheromaks. The potentials step by Crank–Nicolson with
//! one sparse LU of the induction operator, factored once and kept over the run, as numga
//! keeps `splu`'s factors on its operator.
//!
//! The animation shows numga's run: left, a cut through the axis, tinted by the magnetic
//! field's strength (each frame against its own strongest), with the flow in the cut as
//! arrows; right, the kinetic and the magnetic energy over time, the magnetic one growing by
//! orders of magnitude until it brakes the flow.

mod dynamo;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::plot::bilinear;
use gax_numga_examples::points::circle;
use gax_numga_examples::signal::frame;
use gax_numga_examples::testing::larger;
use gax_numga_examples::{
    Anim, Axes, Canvas, Marker, ORIGIN2, Point2, Rect, backdrop, caption, colormap, palette,
    run_with,
};

use dynamo::{Bivector, Plane, Point, State, x, z};
use scenes::{
    DT, INNER_RADIUS, MANTLE_RADIUS, N_LEVELS, N_MODES, N_SCALAR_MODES, N_SHELLS, N_STEPS, STRIDE,
    Scene,
};

/// numga's animation: a frame of 40 milliseconds for every recorded state.
const FRAME_SECONDS: f32 = 0.04;
/// The cut: a plane through the axis, turned about it as numga's cutaway is; the samples
/// across it, and every which of them carries an arrow.
const CUT_DEGREES: f64 = -120.0;
const N_SAMPLES: usize = 49;
const ARROW_STRIDE: usize = 4;
/// numga's smoothing of the tetrahedra's values at a place: the nearest centroids, weighted
/// by a Gaussian of their distance.
const N_NEIGHBOURS: usize = 16;
const SMOOTHING_REACH: f64 = 0.18;

/// The cut plane's samples: for each, row by row from the bottom, the tetrahedra near it and
/// their weights (none outside the ball).
struct Cut {
    /// The reading of a direction's part across the cut; `z` reads its part along the axis.
    across: Plane,
    samples: Vec<Vec<(usize, f64)>>,
}

impl Cut {
    fn new(centres: &Field<Point>) -> Cut {
        let turn = (x() ^ dynamo::y()) * (-CUT_DEGREES.to_radians() / 2.0);
        let across = turn.exp() >> x();
        let place =
            |k: usize| -MANTLE_RADIUS + 2.0 * MANTLE_RADIUS * k as f64 / (N_SAMPLES - 1) as f64;
        let cells: Vec<(usize, usize)> = (0..N_SAMPLES * N_SAMPLES)
            .map(|i| (i / N_SAMPLES, i % N_SAMPLES))
            .collect();
        let samples = gax_numga_examples::par_map(&cells, |&(row, column)| {
            let point = across.hodge() * place(column) + z().hodge() * place(row);
            if point.antinorm() > MANTLE_RADIUS {
                return Vec::new();
            }
            let mut near: Vec<(usize, f64)> = centres
                .iter()
                .map(|centre| (point - centre).antinorm())
                .enumerate()
                .collect();
            near.select_nth_unstable_by(N_NEIGHBOURS, |a, b| a.1.total_cmp(&b.1));
            near.truncate(N_NEIGHBOURS);
            let weigh = |distance: f64| {
                (-(distance * distance) / (SMOOTHING_REACH * SMOOTHING_REACH)).exp()
            };
            let total: f64 = near.iter().map(|&(_, d)| weigh(d)).sum();
            near.iter().map(|&(k, d)| (k, weigh(d) / total)).collect()
        });
        Cut { across, samples }
    }

    /// The magnetic field's strength at each sample (nothing outside the ball).
    fn strengths(&self, magnetic: &Field<Bivector>) -> Vec<f64> {
        let smoothed = |near: &Vec<(usize, f64)>| {
            let terms = near.iter().map(|&(k, w)| magnetic.site(k) * w);
            terms.fold(Bivector::zero(), |sum, term| sum + term).norm()
        };
        self.samples.iter().map(smoothed).collect()
    }

    /// The flow in the cut at every `ARROW_STRIDE`-th sample: the place, and the parts of the
    /// velocity across and along the axis.
    fn arrows(&self, velocity: &Field<Point>) -> Vec<[Point2; 2]> {
        let place =
            |k: usize| -MANTLE_RADIUS + 2.0 * MANTLE_RADIUS * k as f64 / (N_SAMPLES - 1) as f64;
        let lattice = (0..N_SAMPLES / ARROW_STRIDE + 1).map(|k| k * ARROW_STRIDE);
        let places = lattice
            .clone()
            .flat_map(|row| lattice.clone().map(move |column| (row, column)));
        places
            .filter_map(|(row, column)| {
                let near = &self.samples[row * N_SAMPLES + column];
                let terms = near.iter().map(|&(k, w)| velocity.site(k) * w);
                let flow = terms.fold(Point::zero(), |sum, term| sum + term);
                let parts = [(self.across & flow).s(), (z() & flow).s()];
                (!near.is_empty()).then(|| {
                    [
                        Point2::xy(place(column) as f32, place(row) as f32),
                        Point2::direction(parts[0] as f32, parts[1] as f32),
                    ]
                })
            })
            .collect()
    }
}

/// What the frames draw: of each recorded state the field's strength and the flow in the cut,
/// and the two energies.
pub struct Shown {
    strengths: Vec<Vec<f64>>,
    arrows: Vec<Vec<[Point2; 2]>>,
    /// The kinetic and the magnetic energy of each recorded state.
    energies: Vec<[f64; 2]>,
    /// The time between two recorded states.
    stride_time: f32,
}

impl Shown {
    /// The frames of the recorded `states` of a scene, `stride` steps apart.
    fn new(scene: &Scene, states: &[State], stride: usize) -> Shown {
        let cut = Cut::new(&scene.centres);
        Shown {
            strengths: states
                .iter()
                .map(|state| cut.strengths(&scene.magnetic(state)))
                .collect(),
            arrows: states
                .iter()
                .map(|state| cut.arrows(&scene.velocity(state)))
                .collect(),
            energies: states
                .iter()
                .map(|state| scene.energies(state).map(|e| e.s()))
                .collect(),
            stride_time: (stride as f64 * DT) as f32,
        }
    }

    /// numga's run: the scenario at its size, every `STRIDE`-th state recorded.
    fn run() -> Shown {
        let scene = Scene::new(N_LEVELS, N_SHELLS, N_SCALAR_MODES, N_MODES);
        let states: Vec<State> = scene.states(N_STEPS).step_by(STRIDE).collect();
        Shown::new(&scene, &states, STRIDE)
    }

    fn seconds(&self) -> f32 {
        self.strengths.len() as f32 * FRAME_SECONDS
    }
}

/// The cut at a recorded state: the field's strength against the frame's strongest, the flow
/// as arrows, and the inner core's, the outer core's and the mantle's rims.
fn draw_cut(c: &mut Canvas, rect: Rect, shown: &Shown, now: usize) {
    let reach = MANTLE_RADIUS as f32;
    let ax = Axes::equal(rect, ORIGIN2, 1.06 * reach);
    let strengths = &shown.strengths[now];
    let strongest = strengths.iter().copied().fold(0.0, larger).max(1e-300);
    ax.image(c, 1, |q| {
        let [across, up] = q.to_euclidean();
        let grid = |place: f32| f64::from((place + reach) / (2.0 * reach)) * (N_SAMPLES - 1) as f64;
        let level = bilinear(strengths, N_SAMPLES, grid(across), grid(up)) / strongest;
        (across * across + up * up < reach * reach)
            .then(|| colormap::inferno((level as f32).clamp(0.0, 1.0).powf(0.8)))
    });
    let swiftest = shown.arrows[now]
        .iter()
        .map(|[_, flow]| flow.ideal_norm())
        .fold(1e-30, f32::max);
    for &[from, flow] in &shown.arrows[now] {
        if flow.ideal_norm() > 0.05 * swiftest {
            let to = from + flow.gp(0.22 / swiftest);
            ax.arrow(c, from, to, 1.2, 5.0, palette::SKY.faded(0.8));
        }
    }
    for radius in [INNER_RADIUS as f32, 1.0, reach] {
        ax.polyline(
            c,
            &circle(ORIGIN2, radius, 72),
            1.0,
            palette::INK.faded(0.5),
        );
    }
}

/// The two energies over the run, on a logarithmic scale, with the state shown.
fn draw_energies(c: &mut Canvas, rect: Rect, shown: &Shown, now: usize) {
    let curve = |which: usize| -> Vec<Point2> {
        let energies = shown.energies.iter().map(|e| e[which] as f32);
        energies
            .enumerate()
            .map(|(k, e)| Point2::xy(k as f32 * shown.stride_time, e))
            .collect()
    };
    let (kinetic, magnetic) = (curve(0), curve(1));
    let all = || shown.energies.iter().flatten().map(|&e| e as f32);
    let (least, most) = (
        all().fold(f32::MAX, f32::min),
        all().fold(f32::MIN, f32::max),
    );
    let end = ((shown.energies.len() - 1) as f32 * shown.stride_time).max(1e-6);
    let ax = Axes::new(rect, [0.0, end], [0.5 * least, 8.0 * most]).log_y();
    ax.frame(c, "ENERGY", "TIME", "");
    ax.polyline(c, &kinetic, 1.8, palette::SKY);
    ax.polyline(c, &magnetic, 1.8, palette::ORANGE);
    ax.scatter(c, &[kinetic[now]], Marker::Dot, 6.0, palette::SKY);
    ax.scatter(c, &[magnetic[now]], Marker::Dot, 6.0, palette::ORANGE);
    ax.legend(
        c,
        &[("KINETIC", palette::SKY), ("MAGNETIC", palette::ORANGE)],
    );
}

fn draw(c: &mut Canvas, shown: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let now = frame((t / shown.seconds()).rem_euclid(1.0), shown.strengths.len());
    draw_cut(c, screen.part(0.02, 0.14, 0.56, 0.98), shown, now);
    draw_energies(c, screen.part(0.64, 0.3, 0.96, 0.8), shown, now);
    caption(
        c,
        "A DYNAMO IN A PLANET'S CORE",
        "A STIRRED CONDUCTING FLUID WINDS A SEED FIELD UP UNTIL IT BRAKES THE FLOW (STA); A CUT THROUGH THE AXIS",
    );
}

fn main() {
    let seconds = (N_STEPS / STRIDE + 1) as f32 * FRAME_SECONDS;
    run_with(
        Anim::new("dynamo", seconds).size(960, 540),
        Shown::run,
        draw,
    );
}
