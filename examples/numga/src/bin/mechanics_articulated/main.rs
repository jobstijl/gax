//! numga's `mechanics/articulated`: Brax's humanoid in reduced coordinates, in projective
//! space (`gax::pga3d`): a floating root link and a tree of seventeen hinges.
//!
//! Each joint's axis and each link's rate is an extrinsic line, a line of turn; each link's
//! momentum and forque an intrinsic line, joined from points. One motor sandwich carries all
//! of them, and the links' inertias, between frames, and the commutator is both rigid-body
//! cross products. Summing joint speeds along each path from the root is a sparse map from
//! joint speeds to link rates, and its adjugate sums each subtree's forques back onto its
//! joint's axis: inverse dynamics runs the map forward and its adjugate back, the mass matrix
//! is the link inertias pulled back through it, and forward dynamics eliminates the root's
//! block. A linearly implicit Euler step pulls the hinges' springs and dampers, their stops
//! and the ground's contact (a spring, a damper and friction at each ball's lowest point)
//! back through the same map.
//!
//! **The derivatives.** numga writes every one by hand and takes none automatically, and so
//! does the port, since the joint-rate map is the Jacobian and is linear in the speeds. The
//! tests take them again by the tools: the links' rates by jets through the forward
//! kinematics, the mass matrix's kinetic energy the same way, the joints' forces of the
//! weights and springs as the tape's gradient of their energy in the seventeen angles, and
//! the contact's damping and stiffness maps as the jets' Jacobians of the push in a twist.
//!
//! The animation shows numga's drop: the humanoid, raised, tilted and spinning, falls onto
//! the ground and settles; beside it its mechanical energy, which the contact and the hinges
//! take away.

mod robot;
mod scenes;
#[cfg(test)]
mod tests;

use gax::pga3d::Point;
use gax_numga_examples::scene3::panel3;
use gax_numga_examples::signal::frame;
use gax_numga_examples::{
    Anim, Axes, Camera, Canvas, Lens, Marker, Point2, Rect, backdrop, caption, palette, run_with,
};

use robot::{forward_kinematics, trajectory};
use scenes::{CAPSULE_BODIES, DT, N_FRAMES, N_STEPS, Scene, home_pose, initial_drop_state};

/// numga's animation: a frame of 40 milliseconds for every recorded state.
const FRAME_SECONDS: f32 = 0.04;
/// numga's view (elevation and azimuth in degrees) and its ground slab's radius; the half
/// height of the view.
const VIEW_DEGREES: (f32, f32) = (18.0, 30.0);
const GROUND_RADIUS: f64 = 1.3;
const HALF_HEIGHT: f32 = 1.25;

/// What the frames draw: the contact balls' centres of each recorded state, their radii, and
/// the energies.
pub struct Shown {
    centres: Vec<Vec<Point>>,
    radii: Vec<f64>,
    energies: Vec<f64>,
    /// The time between two recorded states.
    stride_time: f32,
}

impl Shown {
    /// `n_frames` states of the drop, `n_steps` steps apart.
    fn new(n_steps: usize, n_frames: usize) -> Shown {
        let scene = Scene::new();
        let pose = home_pose();
        let step = |state: &robot::State, dt: f64| scene.drop_step(state, dt);
        let states: Vec<robot::State> =
            trajectory(step, initial_drop_state(), DT, n_steps, n_frames).collect();
        let placed = |state: &robot::State| -> Vec<Point> {
            let motors = forward_kinematics(&scene.robot, state.motor, &state.angles);
            let carried = scene.robot.tree.balls.iter().zip(&pose.centres);
            carried
                .map(|(&link, &centre)| motors[link] >> centre)
                .collect()
        };
        Shown {
            centres: states.iter().map(placed).collect(),
            radii: pose.radii,
            energies: states.iter().map(|state| scene.energy(state).s()).collect(),
            stride_time: (n_steps as f64 * DT) as f32,
        }
    }

    fn seconds(&self) -> f32 {
        self.centres.len() as f32 * FRAME_SECONDS
    }
}

/// The humanoid at a recorded state: its capsules as rods between their two balls, its
/// spheres, and the ground's disc.
fn draw_humanoid(c: &mut Canvas, rect: Rect, shown: &Shown, now: usize) {
    let (elevation, azimuth) = VIEW_DEGREES;
    let cam = Camera::orbit(
        rect,
        Point::xyz(0.0, 0.0, 0.75),
        8.0,
        azimuth.to_radians(),
        elevation.to_radians(),
        Lens::Parallel(HALF_HEIGHT),
    );
    let pixels = 0.5 * rect.height() / HALF_HEIGHT;
    let centres = &shown.centres[now];
    let n_capsules = CAPSULE_BODIES.len();
    panel3(c, rect, cam, |scene| {
        let rim =
            gax_numga_examples::points::circle(gax::pga2d::Point::origin(), GROUND_RADIUS, 48);
        let rim: Vec<Point> = rim
            .iter()
            .map(|p| Point::xyz(p.e20(), p.e01(), 0.0))
            .collect();
        let (middle, slab): (Point, _) = (Point::origin(), palette::BLUE.faded(0.25));
        for side in rim.windows(2) {
            scene.tri(middle, side[0], side[1], slab, 0.5);
        }
        scene.polyline(&rim, 1.2, palette::INK.faded(0.5));
        for capsule in 0..n_capsules {
            let (start, end) = (centres[capsule], centres[n_capsules + capsule]);
            let width = 2.0 * shown.radii[capsule] as f32 * pixels;
            scene.seg(start, end, width, palette::SKY.faded(0.45));
        }
        for (centre, radius) in centres.iter().zip(&shown.radii).skip(2 * n_capsules) {
            let size = 2.4 * *radius as f32 * pixels;
            scene.dot(*centre, Marker::Dot, size, palette::ORANGE.faded(0.6));
        }
    });
}

/// The mechanical energy over the drop, with the state shown.
fn draw_energy(c: &mut Canvas, rect: Rect, shown: &Shown, now: usize) {
    let curve: Vec<Point2> = shown
        .energies
        .iter()
        .enumerate()
        .map(|(k, e)| Point2::xy(k as f32 * shown.stride_time, *e as f32))
        .collect();
    let end = ((curve.len() - 1) as f32 * shown.stride_time).max(1e-6);
    let top = 1.1 * shown.energies[0] as f32;
    let ax = Axes::new(rect, [0.0, end], [0.0, top]);
    ax.frame(c, "MECHANICAL ENERGY", "TIME", "");
    ax.polyline(c, &curve, 1.8, palette::ORANGE);
    ax.scatter(c, &[curve[now]], Marker::Dot, 6.0, palette::ORANGE);
}

fn draw(c: &mut Canvas, shown: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let now = frame((t / shown.seconds()).rem_euclid(1.0), shown.centres.len());
    draw_humanoid(c, screen.part(0.02, 0.14, 0.6, 0.98), shown, now);
    draw_energy(c, screen.part(0.68, 0.3, 0.96, 0.8), shown, now);
    caption(
        c,
        "AN ARTICULATED HUMANOID DROPPED ON THE GROUND",
        "SEVENTEEN HINGES ON A FLOATING ROOT; JOINT SPEEDS TO LINK RATES, AND THE ADJUGATE BACK (PGA3D)",
    );
}

fn main() {
    let seconds = N_FRAMES as f32 * FRAME_SECONDS;
    run_with(
        Anim::new("articulated", seconds).size(960, 540),
        || Shown::new(N_STEPS, N_FRAMES),
        draw,
    );
}
