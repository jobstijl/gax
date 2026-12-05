//! numga's `fluids/liquid_crystals`: half-charge defects in a nematic film, relaxing and
//! driven by an active stress, in the algebra of the plane (`gax::vga2d`).
//!
//! A nematic's molecules have an axis and no head: the alignment at a place is a map of
//! points, the mean projector on the axes less half the identity. It is symmetric and
//! traceless, its size is the degree of order, and it vanishes at a defect's core, around
//! which the axis turns by half a turn. The Landau-de Gennes free energy is a well that
//! favours unit order and the elastic energy of the alignment's variation; minus its slope is
//! the molecular field, a map like the alignment, and the slope along a local turn of the
//! molecules is a form on bivectors: the commutator of the alignment with the turn, on both
//! of its sides, traced against the molecular field.
//!
//! In an active film the stress is the activity times the alignment: its divergence, against
//! the substrate's drag, is a velocity, which carries the alignment along and turns it with
//! half its curl. The positive defect has a head and a tail, so the flow it makes carries it:
//! one way in an extensile film, the other in a contractile one. A triangle's winding is the
//! sum of the logarithms of the rotors between its corners' images of a fixed point, so no end
//! of an axis is chosen.
//!
//! The animation shows numga's films: a twist imprinted beside the pair relaxing by turns
//! alone, the pair of opposite defects left to itself, in an extensile and in a contractile
//! film, and a crowded active film; strokes along the molecular axes, the defects marked, and
//! the pair films' free energy.

mod nematic;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, label_above, palette,
    par_map, run_with,
};

use nematic::{Film, Order, Plane, Point, Scalar, x_axis};
use scenes::{
    ACTIVITIES, DENSE_ACTIVITY, DENSE_HALF_WIDTH, HALF_WIDTH, N_DENSE_SIDE, N_FRAMES,
    N_RELAXATION_FRAMES, N_RELAXATION_SUBSTEPS, N_SIDE, N_SUBSTEPS, ROTATION_STEP, SEED, TIME_STEP,
    crowded, energies, film, pair, strained,
};

/// numga's animations: frames of 40 milliseconds.
const FRAME_SECONDS: f32 = 0.04;

/// A film's run: the film, the vertices along its side and its half width, the alignment at
/// each frame, and the defects of each frame.
struct Run {
    film: Film,
    n_side: usize,
    half_width: f64,
    states: Vec<Field<Order>>,
    defects: Vec<Vec<(Point, Scalar)>>,
}

/// The runs shown: the pair with a turn imprinted relaxing by turns alone, the pair at an
/// activity, and the crowded film.
#[derive(Clone, Copy)]
enum Case {
    Relaxing,
    Pair(f64),
    Crowded,
}

impl Run {
    /// The frames of a case on a film of `n_side` vertices a side, `n_frames` at most.
    fn new(case: Case, n_side: usize, n_frames: usize) -> Run {
        let half_width = match case {
            Case::Crowded => DENSE_HALF_WIDTH,
            _ => HALF_WIDTH,
        };
        let film = film(n_side, half_width);
        let states = match case {
            Case::Relaxing => film.turn_relaxation(
                strained(&film),
                ROTATION_STEP,
                n_frames.min(N_RELAXATION_FRAMES),
                N_RELAXATION_SUBSTEPS,
            ),
            Case::Pair(activity) => {
                film.evolution(activity, pair(&film), TIME_STEP, n_frames, N_SUBSTEPS)
            }
            Case::Crowded => film.evolution(
                DENSE_ACTIVITY,
                crowded(&film, SEED),
                TIME_STEP,
                n_frames,
                N_SUBSTEPS,
            ),
        };
        let defects = states
            .iter()
            .map(|order| film.defects(order, x_axis()))
            .collect();
        Run {
            film,
            n_side,
            half_width,
            states,
            defects,
        }
    }
}

/// What the frames draw: the relaxation by turns, the three pair films and the crowded one,
/// and the pair films' free energy at each frame.
pub struct Shown {
    runs: Vec<Run>,
    energies: Vec<Vec<Scalar>>,
}

impl Shown {
    /// The runs on pair films of `n_side` vertices a side and a crowded film of
    /// `n_dense_side`, over `n_frames`.
    fn new(n_side: usize, n_dense_side: usize, n_frames: usize) -> Shown {
        let cases = [
            (Case::Relaxing, n_side),
            (Case::Pair(ACTIVITIES[0]), n_side),
            (Case::Pair(ACTIVITIES[1]), n_side),
            (Case::Pair(ACTIVITIES[2]), n_side),
            (Case::Crowded, n_dense_side),
        ];
        let runs = par_map(&cases, |&(case, n_side)| Run::new(case, n_side, n_frames));
        let energies = runs[1..4]
            .iter()
            .map(|run| energies(&run.film, &run.states))
            .collect();
        Shown { runs, energies }
    }
}

/// Where a point of the film is drawn: its readings by the planes `x` and `y`.
fn at(point: Point) -> Point2 {
    let (across, up) = (Plane::new(1.0, 0.0) & point, Plane::new(0.0, 1.0) & point);
    Point2::xy(across.s() as f32, up.s() as f32)
}

/// The molecular axis of an alignment and its degree of order, if it has any: the alignment
/// turns the reference axis through twice the molecular angle, so the axis bisects the
/// reference and its image.
fn director(order: Order) -> Option<(Point, f64)> {
    let image = order.of(x_axis());
    let strength = 2.0 * image.norm();
    if strength < 1e-6 {
        return None;
    }
    let bisector = x_axis() + image.normalized();
    // An image opposite the reference: the axis is across it.
    let axis = if bisector.norm() < 1e-6 {
        scenes::place(0.0, 1.0)
    } else {
        bisector.normalized()
    };
    Some((axis, strength))
}

/// A film in `rect`: a stroke along the molecular axis at every few vertices, brighter where
/// the order is higher, and the defects, the positive ones orange, the negative ones blue.
fn draw_film(c: &mut Canvas, rect: Rect, run: &Run, frame: usize) {
    let half = run.half_width as f32;
    let ax = Axes::equal(rect, Point2::xy(0.0, 0.0), 1.04 * half);
    let corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
        .map(|(across, up)| Point2::xy(across, up));
    ax.fill(c, &corners, palette::BOTTOM, 0.8);
    // About 24 strokes to a side.
    let stride = (run.n_side / 24).max(1);
    let spacing = 2.0 * run.half_width / (run.n_side - 1) as f64;
    let reach = 0.42 * spacing * stride as f64;
    // A run shorter than the others holds its last frame.
    let frame = frame.min(run.states.len() - 1);
    let order = &run.states[frame];
    for row in (0..run.n_side).step_by(stride) {
        for column in (0..run.n_side).step_by(stride) {
            let v = row * run.n_side + column;
            let Some((axis, strength)) = director(order.site(v)) else {
                continue;
            };
            let (middle, along) = (run.film.vertices.site(v), axis * reach);
            let shade: Light = palette::INK.faded(0.15 + 0.75 * strength.min(1.0) as f32);
            ax.line(c, at(middle - along), at(middle + along), 1.2, shade);
        }
    }
    for (place, charge) in &run.defects[frame] {
        let shade = if charge.s() > 0.0 {
            palette::ORANGE
        } else {
            palette::SKY
        };
        ax.scatter(c, &[at(*place)], Marker::Dot, 6.0, shade);
    }
}

/// The pair films' free energy over time, with the frame shown.
fn draw_energies(c: &mut Canvas, rect: Rect, shown: &Shown, frame: usize) {
    let n = shown.energies[0].len();
    let time = |k: usize| (k * N_SUBSTEPS) as f32 * TIME_STEP as f32;
    let curves: Vec<Vec<Point2>> = shown
        .energies
        .iter()
        .map(|energies| {
            (0..n)
                .map(|k| Point2::xy(time(k), energies[k].s() as f32))
                .collect()
        })
        .collect();
    let heights = curves.iter().flatten().map(|p| p.to_euclidean()[1]);
    let (low, high) = heights.fold((f32::MAX, f32::MIN), |(low, high), h| {
        (low.min(h), high.max(h))
    });
    let margin = 0.08 * (high - low).max(1e-3);
    let ax = Axes::new(
        rect,
        [0.0, time(n - 1).max(1e-3)],
        [low - margin, high + 3.0 * margin],
    );
    ax.frame(c, "FREE ENERGY OF THE PAIR FILMS", "TIME", "");
    let shades = [palette::INK, palette::ORANGE, palette::SKY];
    for (curve, shade) in curves.iter().zip(shades) {
        ax.polyline(c, curve, 1.6, shade);
        ax.scatter(c, &[curve[frame]], Marker::Dot, 5.0, shade);
    }
    ax.legend(
        c,
        &[
            ("PASSIVE", shades[0]),
            ("EXTENSILE", shades[1]),
            ("CONTRACTILE", shades[2]),
        ],
    );
}

fn draw(c: &mut Canvas, shown: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let n_frames = shown.runs[1].states.len();
    let frame = ((t / FRAME_SECONDS) as usize) % n_frames;
    let names = [
        "TURNS RELAX A TWIST",
        "A PAIR, PASSIVE",
        "EXTENSILE",
        "CONTRACTILE",
        "A CROWDED ACTIVE FILM",
    ];
    for (k, (run, name)) in shown.runs.iter().zip(names).enumerate() {
        let x0 = 0.015 + 0.197 * k as f32;
        let rect = screen.part(x0, 0.22, x0 + 0.182, 0.55);
        draw_film(c, rect, run, frame);
        label_above(c, rect, name, 8.0, 4.0);
    }
    draw_energies(c, screen.part(0.08, 0.66, 0.6, 0.92), shown, frame);
    let note = screen.part(0.66, 0.66, 0.98, 0.92).top_middle();
    let lines = [
        "STROKES: THE MOLECULAR AXES",
        "ORANGE: A DEFECT OF PLUS A HALF",
        "BLUE: ONE OF MINUS A HALF",
    ];
    for (row, line) in lines.iter().enumerate() {
        let place = note + Point2::direction(0.0, 14.0 + 16.0 * row as f32);
        c.text(
            line,
            place,
            9.0,
            palette::INK.faded(0.7),
            gax_numga_examples::Align::Center,
        );
    }
    caption(
        c,
        "NEMATIC DEFECTS",
        "THE ALIGNMENT IS A TRACELESS MAP OF POINTS; AN ACTIVE STRESS MAKES THE POSITIVE DEFECT SWIM (VGA2D)",
    );
}

fn main() {
    run_with(
        Anim::new("liquid_crystals", N_FRAMES as f32 * FRAME_SECONDS).size(960, 540),
        || Shown::new(N_SIDE, N_DENSE_SIDE, N_FRAMES),
        draw,
    );
}
