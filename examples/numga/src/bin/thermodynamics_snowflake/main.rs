//! numga's `thermodynamics/snowflake`: a seed of ice in undercooled water grows into a
//! six-armed snowflake by a phase field on a triangulated dish.
//!
//! The algebra is the projective plane joined with degenerate directions for volume, ice and
//! heat (`snow.rs`). Every vertex carries a parcel, a unit of volume with its ice and its
//! heat, and a phase between water (0) and ice (1). The ice's edge has a free energy: over
//! the triangles a gradient energy whose width depends six-fold on how the edge lies against
//! the crystal's axis (the scalar part of the sixth power of `steepness * crystal_axis`, with
//! no angle taken), and over the vertex cells a double well. Each step relaxes the phase up
//! the total entropy at fixed energy (the push to freeze less the edge's slope), moves every
//! parcel along the freezing direction `ice + latent_heat * heat` by the ice its phase now
//! holds, and conducts the heat. A bump of the edge reaches into colder water and sheds its
//! latent heat to more sides, so it outruns the flat edge; the anisotropy steers the fastest
//! tips along six directions.
//!
//! The animation shows the snowflake beside the same seed growing without anisotropy (ice
//! pale, the water lighter where the latent heat has warmed it), and the two crystals' total
//! entropies over time, which only rise. It runs numga's sizes, a dish of 150 rings and
//! 61 625 vertices over 3680 steps, the two crystals on two cores: 13 s before the first
//! frame. (On half the rings it starts in 3 s, but the edge is then narrower than the
//! triangles resolve and the arms come out lopsided.)

mod scenes;
mod snow;
#[cfg(test)]
mod tests;

use gax::pga2d;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, light, palette,
    par_map, run_with,
};

use scenes::{
    ANISOTROPY, DISH_RADIUS, DT, N_DIVISIONS, N_ISOTROPIC_FRAMES, N_SNOWFLAKE_FRAMES, STRIDE, disc,
    dish_on, frozen, seeded, water,
};
use snow::{h, i};

/// The frames the grown crystals are held for, and numga's 40 milliseconds a frame.
const N_HOLD: usize = 15;
const SECONDS: f32 = (N_ISOTROPIC_FRAMES + N_HOLD) as f32 * 0.04;

/// The water at the cold start and at the melting temperature, and the ice.
const COLD: Light = light(0.04, 0.10, 0.22, 0.25);
const WARM: Light = light(0.30, 0.50, 0.75, 0.6);
const ICE: Light = light(0.86, 0.94, 1.0, 1.3);

/// What a frame draws at each vertex: the parcel's ice and its heat.
struct Shown {
    ice: Vec<f32>,
    heat: Vec<f32>,
}

/// A crystal's run: its frames, and its total entropy gained since the start at each.
struct Run {
    frames: Vec<Shown>,
    entropy_gained: Vec<f32>,
}

/// What the frames draw: the dish's triangles and places, and the runs of the snowflake and
/// of the isotropic crystal.
struct Scene {
    faces: Vec<[usize; 3]>,
    places: Vec<pga2d::Point>,
    runs: Vec<Run>,
}

impl Scene {
    /// The two crystals on a dish of `n_divisions` rings, over their frames `stride` steps
    /// apart; the two runs on two cores, each state read as it is made.
    fn new(n_divisions: usize, n_snowflake: usize, n_isotropic: usize, stride: usize) -> Scene {
        let (topology, places) = disc(DISH_RADIUS, n_divisions);
        let dish = dish_on(&topology, &places);
        let (parcels, phase) = seeded(&places);
        let run = |&(anisotropy, n_frames): &(f64, usize)| {
            let water = water(anisotropy);
            let states = frozen(
                &dish,
                parcels.clone(),
                phase.clone(),
                anisotropy,
                n_frames,
                stride,
            );
            let (frames, entropies): (Vec<Shown>, Vec<f64>) = states
                .map(|(parcels, phase)| {
                    let shown = Shown {
                        ice: parcels.iter().map(|p| (i() & p).s() as f32).collect(),
                        heat: parcels.iter().map(|p| (h() & p).s() as f32).collect(),
                    };
                    (shown, water.total_entropy(&dish, &parcels, &phase).s())
                })
                .unzip();
            Run {
                frames,
                entropy_gained: entropies
                    .iter()
                    .map(|s| (s - entropies[0]) as f32)
                    .collect(),
            }
        };
        Scene {
            faces: dish.faces(),
            places: places.into_sites(),
            runs: par_map(&[(ANISOTROPY, n_snowflake), (0.0, n_isotropic)], run),
        }
    }
}

/// The dish in `rect`: each triangle the water's tint at its corners' mean heat, covered by
/// ice where their mean ice passes one half (a soft step, a fifth wide).
fn dish_panel(c: &mut Canvas, rect: Rect, sc: &Scene, frame: &Shown) {
    let ax = Axes::equal(rect, Point2::xy(0.0, 0.0), 1.04 * DISH_RADIUS as f32);
    for face in &sc.faces {
        let mean = |values: &[f32]| face.iter().map(|&v| values[v]).sum::<f32>() / 3.0;
        let water = COLD.mix_light(WARM, mean(&frame.heat).clamp(0.0, 1.0));
        let iced = ((mean(&frame.ice) - 0.4) / 0.2).clamp(0.0, 1.0);
        ax.fill(
            c,
            &face.map(|v| sc.places[v]),
            water.mix_light(ICE, iced),
            1.0,
        );
    }
}

fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let frame = (t / 0.04) as usize;
    let panels = [
        screen.part(0.02, 0.15, 0.36, 0.9),
        screen.part(0.37, 0.15, 0.71, 0.9),
    ];
    let labels = ["SIX-FOLD EDGE ENERGY", "NO ANISOTROPY"];
    let lights = [palette::SKY, palette::ORANGE];
    for ((rect, run), label) in panels.iter().zip(&sc.runs).zip(labels) {
        dish_panel(c, *rect, sc, &run.frames[frame.min(run.frames.len() - 1)]);
        let at = rect.bottom_middle() + Point2::direction(0.0, 14.0);
        c.text(label, at, 10.0, palette::INK, Align::Center);
    }
    // The two crystals' entropies gained over time.
    let step = (DT * STRIDE as f64) as f32;
    let longest = sc
        .runs
        .iter()
        .map(|run| run.frames.len())
        .max()
        .unwrap_or(2);
    let gained = sc.runs.iter().flat_map(|run| run.entropy_gained.iter());
    let top = gained.copied().fold(1e-9, f32::max);
    let ax = Axes::new(
        screen.part(0.78, 0.3, 0.97, 0.75),
        [0.0, (longest.max(2) - 1) as f32 * step],
        [0.0, 1.15 * top],
    );
    ax.frame(c, "ENTROPY GAINED", "TIME", "");
    for (run, light) in sc.runs.iter().zip(lights) {
        let curve: Vec<Point2> = (0..run.entropy_gained.len())
            .map(|k| Point2::xy(k as f32 * step, run.entropy_gained[k]))
            .collect();
        ax.polyline(c, &curve, 1.6, light);
        let now = curve[frame.min(curve.len() - 1)];
        ax.scatter(c, &[now], Marker::Ring, 9.0, palette::INK);
    }
    ax.legend(c, &[("SIX-FOLD", lights[0]), ("ISOTROPIC", lights[1])]);
    caption(
        c,
        "A SNOWFLAKE",
        "ICE GROWS INTO UNDERCOOLED WATER; THE EDGE'S SIX-FOLD ENERGY PICKS SIX ARMS",
    );
}

fn main() {
    run_with(
        Anim::new("snowflake", SECONDS).size(960, 540),
        || Scene::new(N_DIVISIONS, N_SNOWFLAKE_FRAMES, N_ISOTROPIC_FRAMES, STRIDE),
        draw,
    );
}
