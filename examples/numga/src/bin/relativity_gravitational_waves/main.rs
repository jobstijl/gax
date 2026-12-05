//! numga's `relativity/gravitational_waves`: the linear gravitational waves of a closed
//! universe, a round three-sphere triangulated by the 600-cell, in spherical Regge calculus,
//! seen from inside by an eye that flies through it.
//!
//! The algebra is `R(4,0)`, declared in `sphere.rs`: the planes through the centre of the
//! four-space are the vectors, the points of the three-sphere their poles, and a smooth field
//! of left-isoclinic frames carries the origin to every place, so that a strain, a heading or a
//! velocity anywhere is read at the origin. The unknowns are the changes of the 720 squared
//! edge lengths (`regge.rs`). A tetrahedron's lengths make a cone metric from the centre, its
//! dihedral angles sum round every edge to a deficit, and the action's slope is the deficits
//! weighted by the dual areas; its change with the lengths is the stiffness, linearized by hand
//! (jets check it), and the kinetic supermetric gives the masses. A projection orthogonal in
//! the masses takes out the changes that only move vertices, and a leapfrog steps what is left:
//! the slowest wave swings at a squared frequency of 7.845 where the continuum's quadrupole has
//! 8 (numga's check, with its two others in `tests.rs`).
//!
//! The history becomes a smooth strain field (`waves.rs`): light bends through it, spring-bound
//! masses ring in it, and the stretch of a Hopf circle is the same all along it. What numga
//! leaves to its shaders is here on the CPU, in the same kinds (`walk.rs`): a sight line walks
//! from tetrahedron to tetrahedron backward in light-travel time while the wave's connection
//! turns it; the camera's own time runs slow by its speed, and its sight lines are aberrated by
//! the boost; what it meets it sees where that was when the light left.
//!
//! The 600-cell's tetrahedra come out of a four-dimensional convex hull upstream, so the mesh
//! is read from the oracle's fixture (`scenes.rs`), and with it numga's own numbers on that
//! mesh, which the tests compare entry by entry.
//!
//! The animation is the view from inside, traced on the CPU: the 600-cell's vertices as beads
//! on twelve great decagons, each its own hue, their struts swimming as the wave bends the
//! sight lines; and three tetrahedral crystals, soft, tuned and stiff against the wave, their
//! bonds red where stretched and blue where squeezed. The eye coasts once round a great circle
//! in six swings of the wave, through the middle crystal, at 0.47 of light's speed.

mod regge;
mod scenes;
mod sphere;
#[cfg(test)]
mod tests;
mod walk;
mod waves;

use core::f64::consts::{PI, TAU};
use gax::field::Field;
use gax_numga_examples::points::box_map;
use gax_numga_examples::{
    Anim, Canvas, Light, Point2, backdrop, caption, colormap, palette, run_with,
};
use regge::{gravitational_waves, root};
use scenes::{
    CRYSTAL_STEP, N_GUARDRAIL_SIDES, N_SETTLING_SWINGS, circle_target, circle_turn, crystal,
    crystal_places, crystals, eye, fixture, guardrails, locator, six_hundred_cell, squash_history,
};
use sphere::{Point, Scalar, Tangent, origin};
use walk::{
    Camera, Controls, Kept, Leg, Tet, WAVE_STEP, ball_facing, ball_share, camera_step, rod_share,
    seen, sight, sight_line, tets, wave_leg,
};
use waves::Waves;

const SECONDS: f32 = 24.0;
/// The eye's lap of the great circle takes this many swings of the wave.
const N_FLIGHT_SWINGS: usize = 6;
const N_FLIGHT_STEPS: usize = 1440;
/// The pinhole's half height at unit depth (numga's).
const HALF_HEIGHT: f64 = 0.8;
/// The sight lines reach to the eye's antipode.
const REACH: f64 = PI;
/// The picture's midpoint substeps to a whole step of a sight line; the shader takes eight.
const N_VIEW_ROLLS: usize = 2;
/// Nothing nearer than this is drawn.
const NEAR: f64 = 0.02;
/// The light of a thing at this arc has faded by `1 / e`.
const FADING: f64 = 1.4;
const BEAD: f64 = 0.03;
const STRUT: f64 = 0.008;
const ATOM: f64 = 0.012;
const BOND: f64 = 0.004;
/// A crystal's atoms and bonds stay within this of its middle.
const CRYSTAL_BOUND: f64 = 0.13;
/// The bonds' strain at the ends of the colour scale.
const STRAIN_SCALE: f64 = 0.04;

/// What the frames draw from.
struct Scene {
    tets: Vec<Tet>,
    waves: Waves,
    /// The lights of each tetrahedron's corner beads, and its struts: the pairs of its corners
    /// that are neighbours on a decagon.
    beads: Vec<[Light; 4]>,
    struts: Vec<Vec<([usize; 2], Light)>>,
    /// The coasting eye after each step of its own time `dt`.
    flight: Vec<Camera>,
    dt: f64,
    /// The crystals' atoms and their bonds' strains at kept moments, their bonds, and where the
    /// crystals sit.
    kept: Kept,
    strains: Vec<Field<Scalar>>,
    bonds: Vec<[usize; 2]>,
    middles: [Point; 3],
}

impl Scene {
    fn new() -> Scene {
        let fixture = fixture();
        let (topology, vertices) = six_hundred_cell(&fixture);
        let lattice = gravitational_waves(&topology, &vertices);
        // The lattice's frequency is over √7.5 (numga's check): its period is under this.
        let longest_period = TAU / root(7.5);
        let (waves, frequency) =
            squash_history(&lattice, &vertices, N_FLIGHT_SWINGS as f64 * longest_period);
        let locator = locator(&lattice);
        let tets = tets(&topology, &vertices, &lattice.space.gradients);

        // The decagons: each vertex's and the vertex after it on it.
        let turn = circle_turn(&vertices, circle_target(&vertices, N_GUARDRAIL_SIDES));
        let rails = guardrails(&vertices, turn, N_GUARDRAIL_SIDES);
        let (mut rail_of, mut after) = (vec![0; vertices.len()], vec![0; vertices.len()]);
        for (k, rail) in rails.iter().enumerate() {
            for (i, &v) in rail.iter().enumerate() {
                (rail_of[v], after[v]) = (k, rail[(i + 1) % rail.len()]);
            }
        }
        let hue = |v: usize| colormap::hsv(rail_of[v] as f32 / rails.len() as f32);
        let corners =
            |t: usize| -> [usize; 4] { core::array::from_fn(|j| topology.simplex(3, t)[j]) };
        let beads = (0..tets.len())
            .map(|t| corners(t).map(|v| hue(v).whitened(0.45).faded(1.5)))
            .collect();
        let struts = (0..tets.len())
            .map(|t| {
                let c = corners(t);
                let pairs = (0..4).flat_map(|i| (i + 1..4).map(move |j| [i, j]));
                pairs
                    .filter(|&[i, j]| after[c[i]] == c[j] || after[c[j]] == c[i])
                    .map(|pair| (pair, hue(c[pair[0]]).faded(1.2)))
                    .collect()
            })
            .collect();

        // The crystals, at rest eight swings before the first moment that the eye can see.
        let period = TAU / frequency;
        let (bonds, atoms) = crystals(&crystal_places());
        let keep = 5.0 * CRYSTAL_STEP;
        let start = -(REACH + keep);
        let n_settling = (N_SETTLING_SWINGS as f64 * period / CRYSTAL_STEP).ceil();
        let mut masses = crystal(&bonds, &atoms, frequency, start - n_settling * CRYSTAL_STEP);
        let n_kept = ((N_FLIGHT_SWINGS as f64 * period - start) / keep).ceil() as usize + 2;
        let times: Vec<f64> = (0..n_kept).map(|k| start + keep * k as f64).collect();
        let states = masses.states(&locator, &waves, CRYSTAL_STEP, &times);
        let (places, strains) = states.into_iter().unzip();

        // The eye laps the great circle in whole swings, so the animation closes (but for the
        // second order of the wave, which moves the eye's path).
        let speed = frequency / N_FLIGHT_SWINGS as f64;
        let dt = TAU / speed * root(1.0 - speed * speed) / N_FLIGHT_STEPS as f64;
        let coasting = Controls {
            dt,
            ..Controls::default()
        };
        let rest = Camera {
            motor: eye(),
            speed,
            clock: 0.0,
            tet: locator.tet(eye() >> origin()),
        };
        let steps = core::iter::successors(Some(rest), |camera| {
            Some(camera_step(&tets, &waves, *camera, coasting))
        });
        Scene {
            flight: steps.take(N_FLIGHT_STEPS + 1).collect(),
            dt,
            beads,
            struts,
            kept: Kept {
                start,
                step: keep,
                places,
            },
            strains,
            bonds: bonds.simplices(1).map(|b| [b[0], b[1]]).collect(),
            middles: crystal_places().map(|frame| frame >> origin()),
            tets,
            waves,
        }
    }

    /// The eye a share `lap` of the way round.
    fn camera(&self, lap: f64) -> Camera {
        let steps = lap.rem_euclid(1.0) * N_FLIGHT_STEPS as f64;
        let whole = steps.floor();
        let rest = Controls {
            dt: self.dt * (steps - whole),
            ..Controls::default()
        };
        camera_step(&self.tets, &self.waves, self.flight[whole as usize], rest)
    }

    /// The light that arrives along the sight line `pixel`, in the eye's own axes.
    fn light(&self, camera: &Camera, pixel: Tangent) -> Option<Light> {
        let heading = camera.heading(sight(pixel, camera.speed));
        let legs = sight_line(
            camera.place(),
            heading,
            camera.tet,
            REACH,
            |p, h, t, e, travelled| {
                let time = camera.clock - travelled;
                wave_leg(
                    &self.tets,
                    &self.waves,
                    p,
                    h,
                    t,
                    e,
                    time,
                    WAVE_STEP,
                    N_VIEW_ROLLS,
                )
            },
        );
        // A sight line along an edge can cross the tetrahedra round it without getting on.
        let mut legs = legs.take(400);
        legs.find_map(|(tet, travelled, leg)| {
            self.met(tet, &leg, travelled, camera.clock - travelled)
        })
    }

    /// The light of the first thing that a leg across tetrahedron `tet` meets, the leg starting
    /// an arc `travelled` from the eye at `time`.
    fn met(&self, tet: usize, leg: &Leg, travelled: f64, time: f64) -> Option<Light> {
        let mut first: Option<(f64, Light)> = None;
        let mut offer = |share: f64, facing: f64, light: Light| {
            let nearer = first.is_none_or(|(nearest, _)| share < nearest);
            if share <= 1.0 && travelled + share * leg.length > NEAR && nearer {
                first = Some((share, light.faded((0.2 + 0.8 * facing.max(0.0)) as f32)));
            }
        };
        let here = &self.tets[tet];
        for (place, bead) in here.places.iter().zip(self.beads[tet]) {
            if let Some(share) = ball_share(leg, *place, BEAD * BEAD) {
                offer(share, ball_facing(leg, *place, share), bead);
            }
        }
        for &([i, j], strut) in &self.struts[tet] {
            if let Some((share, facing)) =
                rod_share(leg, here.places[i], here.places[j], STRUT * STRUT)
            {
                offer(share, facing, strut);
            }
        }
        // The crystals are seen where they were when the light left them.
        let (early, late, blend) = self.kept.moments(time - 0.5 * leg.length);
        for (k, middle) in self.middles.iter().enumerate() {
            if ball_share(leg, *middle, CRYSTAL_BOUND * CRYSTAL_BOUND)
                .is_none_or(|share| share > 1.0)
            {
                continue;
            }
            for i in 4 * k..4 * k + 4 {
                let atom = |time: f64| self.kept.atom_at(i, time);
                if let Some((share, seen_time)) = seen(leg, time, ATOM * ATOM, atom) {
                    offer(
                        share,
                        ball_facing(leg, atom(seen_time), share),
                        palette::INK,
                    );
                }
            }
            for (e, bond) in self
                .bonds
                .iter()
                .enumerate()
                .filter(|(_, bond)| bond[0] / 4 == k)
            {
                let [tail, head] = bond.map(|i| self.kept.atom_at(i, time - 0.5 * leg.length));
                if let Some((share, facing)) = rod_share(leg, tail, head, BOND * BOND) {
                    let strain = self.strains[early].site(e).s() * (1.0 - blend)
                        + self.strains[late].site(e).s() * blend;
                    let shade = colormap::coolwarm((0.5 + 0.5 * strain / STRAIN_SCALE) as f32);
                    offer(share, facing, shade.faded(1.6));
                }
            }
        }
        let (share, light) = first?;
        let distance = travelled + share * leg.length;
        Some(light.faded((-distance / FADING).exp() as f32))
    }
}

fn draw(c: &mut Canvas, scene: &Scene, t: f32) {
    backdrop(c);
    let camera = scene.camera(f64::from(t / SECONDS));
    let screen = c.rect();
    let half_width = HALF_HEIGHT * f64::from(screen.width() / screen.height());
    let to_pinhole = box_map(
        [screen.lo, screen.hi],
        [Point2::xy(-1.0, 1.0), Point2::xy(1.0, -1.0)],
    );
    c.shade(1, |q| {
        let [u, v] = to_pinhole.of(q).to_euclidean();
        let pixel = Tangent::new(f64::from(u) * half_width, f64::from(v) * HALF_HEIGHT, 1.0);
        scene.light(&camera, pixel)
    });
    caption(
        c,
        "GRAVITATIONAL WAVES IN THE 600-CELL",
        &format!(
            "INSIDE A CLOSED UNIVERSE AT {:.2} OF LIGHT'S SPEED, TIME {:.2}",
            camera.speed, camera.clock
        ),
    );
}

fn main() {
    run_with(
        Anim::new("gravitational waves", SECONDS)
            .size(320, 180)
            .scale(3),
        Scene::new,
        draw,
    );
}
