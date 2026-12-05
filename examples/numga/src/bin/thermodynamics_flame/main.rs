//! numga's `thermodynamics/flame`: a premixed flame spreads from three sparks through a lean
//! mixture of fuel and air on an insulated disc, and its front breaks into cells.
//!
//! The algebra is the projective plane joined with degenerate directions for volume, fuel and
//! heat (`flame.rs`). Every vertex carries a parcel: a unit of volume with its fuel and its
//! heat. Fuel burns at Arrhenius's rate for the parcel's temperature, which moves the parcel
//! along the reaction's direction `heat - fuel`; heat and fuel spread over the triangles, the
//! fuel more than three times as fast (a Lewis number of 0.3). A bulge of the front then draws
//! fuel from a wider sector than it sheds heat into, burns hotter and runs ahead, and the
//! creases between bulges cool and nearly go out: a smooth front is unstable. The plane
//! `h + f` reads a parcel's enthalpy and nothing of the reaction, so burning keeps it, and it
//! varies only where fuel and heat have spread at their different rates.
//!
//! The animation shows the disc as burning paper (pale where unburnt, dark where burnt,
//! glowing with the reaction rate) beside the enthalpy's departure from the unburnt
//! mixture's, red above and blue below. numga's disc has 187 rings and 95 651 vertices, and
//! its 8300 steps take 26 s here; the animation runs them on 94 rings (24 298 vertices) with
//! the same mixture and time step, which starts in 8 s and shows fewer and larger cells (the
//! README's "Scale"). The tests run numga's sizes.

mod flame;
mod scenes;
#[cfg(test)]
mod tests;

use gax::pga2d;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Point2, Rect, backdrop, caption, colormap, light, palette,
    run_with,
};

use flame::{energy, h};
use scenes::{N_FRAMES, N_STRIDE, N_UNSHOWN, RADIUS, flame_states};

/// The rings of the animation's disc: half of numga's 187.
const SHOWN_RINGS: usize = 94;
/// numga's animation: frames of 40 milliseconds.
const SECONDS: f32 = (N_FRAMES - N_UNSHOWN) as f32 * 0.04;
/// The reaction rate of full glow, the excess heat of a full ember, and the enthalpy's
/// departure at the ends of the colours.
const BRIGHTEST: f32 = 3.0;
const EMBER_SPAN: f32 = 0.3;
const ENERGY_SPAN: f32 = 0.3;

/// The paper's colours: unburnt, charred, and a smouldering ember.
const UNBURNT: Light = light(0.82, 0.78, 0.66, 0.55);
const CHARRED: Light = light(0.10, 0.04, 0.03, 0.05);
const EMBER: Light = light(0.6, 0.1, 0.03, 0.22);

/// What a frame draws at each vertex: the parcel's heat, its reaction rate, and its
/// enthalpy's departure from the unburnt mixture's.
struct Shown {
    heat: Vec<f32>,
    rate: Vec<f32>,
    excess: Vec<f32>,
}

/// What the frames draw: the disc's triangles and places, and each frame's readings.
struct Scene {
    faces: Vec<[usize; 3]>,
    places: Vec<pga2d::Point>,
    frames: Vec<Shown>,
}

impl Scene {
    /// The scenario on a disc of `n_rings` over `n_frames` of `n_stride` steps.
    fn new(n_rings: usize, n_frames: usize, n_stride: usize) -> Scene {
        let (topology, places, frames) = flame_states(n_rings, n_frames, n_stride);
        let shown = |(parcels, rates): &(gax::field::Field<flame::Point>, _)| {
            let rates: &gax::field::Field<flame::Scalar> = rates;
            Shown {
                heat: parcels.iter().map(|p| (h() & p).s() as f32).collect(),
                rate: rates.iter().map(|r| r.s() as f32).collect(),
                excess: parcels
                    .iter()
                    .map(|p| ((energy() & p).s() - 1.0) as f32)
                    .collect(),
            }
        };
        Scene {
            faces: topology.simplices(2).map(|f| [f[0], f[1], f[2]]).collect(),
            places: places.into_sites(),
            frames: frames.iter().map(shown).collect(),
        }
    }
}

/// The paper at a heat and a reaction rate: unburnt to charred with the heat, an ember where
/// the heat exceeds the adiabatic rise, and the reaction's glow over it.
fn paper(heat: f32, rate: f32) -> Light {
    let charred = heat.clamp(0.0, 1.0);
    let smouldering = ((heat - 1.0) / EMBER_SPAN).clamp(0.0, 1.0);
    let glow = (rate / BRIGHTEST).clamp(0.0, 1.0).powf(0.5);
    let base = UNBURNT.mix_light(CHARRED.mix_light(EMBER, smouldering), charred);
    let fire = colormap::inferno(0.45 + 0.5 * glow).faded(1.0 + 1.5 * glow);
    base.mix_light(fire, glow)
}

/// The disc in `rect`, each triangle in the colour of its corners' mean reading.
fn disc_panel(c: &mut Canvas, rect: Rect, sc: &Scene, colour: impl Fn(usize) -> Light) {
    let ax = Axes::equal(rect, Point2::xy(0.0, 0.0), 1.02 * RADIUS as f32);
    for face in &sc.faces {
        // The mean of the three corners' lights, a light itself.
        let [a, b, c3] = face.map(&colour);
        let mean = a.mix_light(b, 0.5).mix_light(c3, 1.0 / 3.0);
        ax.fill(c, &face.map(|v| sc.places[v]), mean, 1.0);
    }
}

fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let n = sc.frames.len();
    let frame = &sc.frames[((t / SECONDS * n as f32) as usize).min(n - 1)];
    let panels = [
        screen.part(0.03, 0.14, 0.49, 0.9),
        screen.part(0.51, 0.14, 0.97, 0.9),
    ];
    disc_panel(c, panels[0], sc, |v| paper(frame.heat[v], frame.rate[v]));
    disc_panel(c, panels[1], sc, |v| {
        colormap::rdbu(0.5 + 0.4 * frame.excess[v] / ENERGY_SPAN)
    });
    let labels = [
        "BURNT (DARK) AND BURNING (GLOW)",
        "ENTHALPY: MORE (RED) OR LESS (BLUE) THAN UNBURNT",
    ];
    for (rect, label) in panels.iter().zip(labels) {
        let at = rect.bottom_middle() + Point2::direction(0.0, 16.0);
        c.text(label, at, 10.0, palette::INK, Align::Center);
    }
    caption(
        c,
        "A CELLULAR FLAME",
        "FUEL SPREADS FASTER THAN HEAT: BULGES OF THE FRONT BURN HOTTER, CREASES GO OUT",
    );
}

fn main() {
    run_with(
        Anim::new("flame", SECONDS).size(960, 540),
        || Scene::new(SHOWN_RINGS, N_FRAMES, N_STRIDE),
        draw,
    );
}
