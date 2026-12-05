//! numga's `quantum/condensate`: a Bose-Einstein condensate stirred by a rotating elliptical
//! trap into a lattice of quantized vortices, in the trap's plane joined with the
//! condensate's internal plane.
//!
//! A condensate's atoms share one wave. Here the wave at a place is a vector of an internal
//! plane `ab`: its norm is the root of the density, its direction the phase, and there is no
//! imaginary unit but the bivector `ab`, which turns the wave by a quarter turn. The trap's
//! plane `xy` turns a place into the velocity of the rotating frame there. The damped
//! Gross-Pitaevskii equation in that frame steps by Crank-Nicolson: the kinetic, trap and
//! drag terms are one sparse operator with wave-to-wave cells, not symmetric, factored once
//! (`SparseMap::factor`) and solved every step; the contact repulsion, less the chemical
//! potential of the moment, is explicit, and one even element `(damping − ab) / (1 +
//! damping²)` carries both the phase's precession and the dissipation.
//!
//! A superfluid cannot turn like a rigid body: circulation enters from the rim as vortices,
//! holes of the density around which the phase winds once. A triangle's winding is the sum of
//! the logarithms of the unit rotors along its edges, a whole number with no angle unwrapped;
//! the settled lattice has Feynman's density, the rotation rate times the radius squared
//! within a radius.
//!
//! The animation shows the wave in the rotating frame, the phase as the hue and the density as
//! the brightness, and beside it the vortices within each radius against Feynman's count.

mod cloud;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax::{pga2d, vga2d};
use gax_numga_examples::{
    Anim, Axes, Canvas, Point2, Rect, backdrop, caption, colormap, label_above, palette, par_map,
    run_with,
};

use cloud::{Trap, Wave, a, b, vortex_counts, x, y};
use scenes::{
    N_RINGS, N_STEPS, RADIUS, STEP, STRIDE, VORTEX_THRESHOLD, counting_radii, feynman_count,
    trap_disk, trap_evolution,
};

/// numga's animation: frames of 40 milliseconds; the half width of the view, in oscillator
/// lengths, with the trap's rim in it.
const FRAME_SECONDS: f32 = 0.04;
const HALF_WIDTH: f32 = 8.3;

/// What the frames draw: the trap, its vertices' places, the wave at each frame, and the
/// vortices within each counting radius at each frame.
pub struct Shown {
    trap: Trap,
    places: Vec<pga2d::Point>,
    frames: Vec<Field<Wave>>,
    counts: Vec<Vec<usize>>,
    stride: usize,
}

impl Shown {
    /// The scenario on a disk of `n_rings` over `n_steps`, a frame every `stride`.
    fn new(n_rings: usize, n_steps: usize, stride: usize) -> Shown {
        let trap = trap_disk(n_rings);
        let frames = trap_evolution(&trap, n_steps, stride);
        let radii = counting_radii();
        let counts = par_map(&frames, |wave| {
            vortex_counts(&trap, wave, &radii, VORTEX_THRESHOLD)
        });
        let places = trap
            .vertices
            .iter()
            .map(|vertex| pga2d::Point::xy((x() & vertex).s(), (y() & vertex).s()))
            .collect();
        Shown {
            trap,
            places,
            frames,
            counts,
            stride,
        }
    }
}

/// The wave over the trap: each triangle tinted by its corners' mean wave, the phase as the
/// hue and the density over the cloud's peak as the brightness, so that a vortex is a dark
/// hole with the colours once around it.
fn draw_wave(c: &mut Canvas, rect: Rect, shown: &Shown, wave: &Field<Wave>) {
    let ax = Axes::equal(rect, Point2::xy(0.0, 0.0), HALF_WIDTH);
    let peak = wave.iter().map(|w| w.norm_squared()).fold(1e-30, f64::max);
    for face in shown.trap.topology.simplices(2) {
        let corners = [face[0], face[1], face[2]];
        let mean = corners
            .iter()
            .fold(Wave::zero(), |sum, &v| sum + wave.site(v))
            * (1.0 / 3.0);
        let share = (mean.norm_squared() / peak) as f32;
        if share < 1e-4 {
            continue;
        }
        let phase = vga2d::Vector::new((a() | mean).s(), (b() | mean).s());
        let turn = vga2d::Vector::new(1.0, 0.0).angle_to(phase) / core::f64::consts::TAU;
        let tint = colormap::hsv(turn.rem_euclid(1.0) as f32).faded(share.min(1.0));
        ax.fill(c, &corners.map(|v| shown.places[v]), tint, 1.0);
    }
    let rim: Vec<Point2> = (0..=96)
        .map(|k| {
            let around = vga2d::Vector::from_angle(core::f64::consts::TAU * f64::from(k) / 96.0);
            Point2::xy((RADIUS * around.e1()) as f32, (RADIUS * around.e2()) as f32)
        })
        .collect();
    ax.clip(c);
    ax.polyline(c, &rim, 1.0, palette::INK.faded(0.4));
    c.unclip();
}

/// The vortices within each radius, a staircase, against Feynman's count.
fn draw_counts(c: &mut Canvas, rect: Rect, counts: &[usize]) {
    let radii = counting_radii();
    let top = feynman_count(*radii.last().expect("a radius")) as f32;
    let ax = Axes::new(
        rect,
        [0.0, *radii.last().expect("a radius") as f32],
        [0.0, top],
    );
    ax.frame(
        c,
        "VORTICES WITHIN A RADIUS",
        "RADIUS / OSCILLATOR LENGTH",
        "",
    );
    let feynman: Vec<Point2> = radii
        .iter()
        .map(|&radius| Point2::xy(radius as f32, feynman_count(radius) as f32))
        .collect();
    // A staircase: each count holds to the next radius.
    let stairs: Vec<Point2> = (0..radii.len())
        .flat_map(|k| {
            let next = radii[(k + 1).min(radii.len() - 1)];
            [radii[k], next].map(|radius| Point2::xy(radius as f32, counts[k] as f32))
        })
        .collect();
    ax.polyline(c, &feynman, 1.6, palette::ORANGE);
    ax.polyline(c, &stairs, 1.8, palette::SKY);
    ax.legend(
        c,
        &[("COUNTED", palette::SKY), ("FEYNMAN'S", palette::ORANGE)],
    );
}

fn draw(c: &mut Canvas, shown: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let frame = ((t / FRAME_SECONDS) as usize) % shown.frames.len();
    let cloud = screen.part(0.05, 0.2, 0.5, 0.97);
    draw_wave(c, cloud, shown, &shown.frames[frame]);
    let time = (frame * shown.stride) as f64 * STEP;
    let title = format!("THE WAVE IN THE ROTATING FRAME, TIME {time:.1}");
    label_above(c, cloud, &title, 9.0, 4.0);
    draw_counts(c, screen.part(0.6, 0.3, 0.95, 0.8), &shown.counts[frame]);
    caption(
        c,
        "A ROTATING CONDENSATE",
        "THE WAVE IS A VECTOR OF ITS OWN PLANE; A STIRRED TRAP FILLS WITH VORTICES (HUE: PHASE, BRIGHTNESS: DENSITY)",
    );
}

fn main() {
    let frames = N_STEPS / STRIDE + 1;
    run_with(
        Anim::new("condensate", frames as f32 * FRAME_SECONDS).size(960, 540),
        || Shown::new(N_RINGS, N_STEPS, STRIDE),
        draw,
    );
}
