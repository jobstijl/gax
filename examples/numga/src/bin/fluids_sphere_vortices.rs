//! numga's `fluids/sphere_vortices`: point vortices on the sphere, in the geometric algebra of
//! the sphere (VGA3D, whose vectors are the great circles).
//!
//! A vortex is one bivector: the turn about a point of the sphere, the meet of two great
//! circles, scaled by its circulation. Its rotor turns the sphere about the point, and the turn
//! leaves two places fixed, the antipodal pair the bivector stands for; negating both the
//! orientation and the circulation leaves the same element. The flow of a vortex turns every
//! place about the vortex at one over `2π` times the squared norm of the join of the two unit
//! points, `A & B`, the great circle through them, whose norm is the sine of the angle between
//! them: along each circle about the vortex the speed is the circulation over `2π` over the
//! circle's radius, so the flow is irrotational away from the vortex's two points. It is the
//! plane's formula, where the join of two points is their distance; only the signature changed.
//! A core radius softens the rate near the points.
//!
//! The flow at a place is the sum of the other vortices, each weighted by its rate there: the
//! generator of the turn the fluid makes there. Two vortices alone turn rigidly about their
//! sum. Two steps follow: the explicit one turns the vortices pair by pair, each pair by its
//! exact rotor, over the rounds of a round-robin schedule and back; the implicit one turns every
//! vortex by the rotor of the flow at the middle of its step, found by a few sweeps of
//! fixed-point iteration. The pairs keep the impulse, the sum of the vortices, exactly; the
//! midpoint turns closely.
//!
//! The midpoint step differs from numga's (`6e6dbaa4`). numga takes the flow of the plain
//! averages `(vortices + successors) / 2`, and the average of two bivectors an angle `θ` apart
//! is shorter than either by `cos(θ / 2)`: during the step every vortex induces with a little
//! less than its circulation. The port takes vortices of their full circulation at the middles,
//! the averages scaled back to the vortices' sizes, which is what numga computed while it kept
//! the circulations beside unit bivectors (`35797de`). The two differ at the order of the
//! midpoint rule's own error, `dt³` a step: 1e-5 after one step of the leapfrogging pairs and
//! 6e-4 after a hundred, on a travel of 1.8. The tests hold numga's numbers for both and for
//! the pairs' rotors (`fixtures/numga_sphere_vortices.txt`), and show the size of the difference.
//!
//! The animation shows numga's three: rings of five, six and seven equal vortices around the
//! pole (the ring of seven, neutral in the plane, breaks up on the sphere); a dipole and two
//! leapfrogging pairs travelling around the equator by midpoint turns; and the leapfrogging
//! pairs by the rotors of pairs beside them (numga's first hundred steps, here the whole run).
//! Every vortex is drawn at both its points; what lies behind a sphere is hidden by it, and its
//! antipode in front shows it.

use gax_numga_examples::scene3::panel3;
use gax_numga_examples::{
    Align, Anim, Camera, Canvas, Light, Marker, ORIGIN3, Point2, Point3, Rect, backdrop, caption,
    on_sphere, palette, reach3, run_with, signal::frame,
};

mod vortices {
    use core::f64::consts::{PI, TAU};
    use gax::vga3d::Bivector;
    use gax_numga_examples::testing::larger;

    /// A point of the sphere as the meet of two great circles, oriented by the turn about it:
    /// scaled by its circulation, a vortex; summed over the vortices by their rates, the flow
    /// at a place.
    pub type Pivot = Bivector;

    /// The softened rate of the turn about one vortex at another, `1 / (2π (|a & b|² + core²))`
    /// with the join of the two unit points: its norm is the sine of the angle between them,
    /// the same from either point of an antipodal pair.
    fn rate(a: Pivot, b: Pivot, core_radius: f64) -> f64 {
        let join = a.normalized() & b.normalized();
        1.0 / (TAU * (join.norm_squared() + core_radius * core_radius))
    }

    /// The flow of the other vortices at each vortex: their bivectors, each weighted by its
    /// rate there. No vortex is moved by its own flow.
    pub fn flow(vortices: &[Pivot], core_radius: f64) -> Vec<Pivot> {
        let at = |(k, place): (usize, &Pivot)| {
            let others = vortices.iter().enumerate().filter(|(j, _)| *j != k);
            others
                .map(|(_, vortex)| *vortex * rate(*place, *vortex, core_radius))
                .sum()
        };
        vortices.iter().enumerate().map(at).collect()
    }

    /// A vortex at the middle of its step: the average of the vortex and its successor, scaled
    /// back to the vortex's circulation (the plain average of two bivectors an angle apart is
    /// shorter than either; numga's step keeps it so, see the header).
    pub fn middle(vortex: Pivot, successor: Pivot) -> Pivot {
        ((vortex + successor) * 0.5).normalized() * vortex.norm()
    }

    /// The vortices one step later, each turned by the rotor of the flow of the others at the
    /// middle of its step, the middles found by `sweeps` of fixed-point iteration.
    pub fn midpoint_step(
        vortices: &[Pivot],
        core_radius: f64,
        dt: f64,
        sweeps: usize,
    ) -> Vec<Pivot> {
        let mut successors = vortices.to_vec();
        for _ in 0..sweeps {
            let middles: Vec<Pivot> = (vortices.iter().zip(&successors))
                .map(|(vortex, successor)| middle(*vortex, *successor))
                .collect();
            let turned = flow(&middles, core_radius).into_iter().zip(vortices);
            successors = turned
                .map(|(flow, vortex)| (flow * (-dt / 2.0)).exp() >> *vortex)
                .collect();
        }
        successors
    }

    /// The vortices one step later by the exact rotors of pairs: through the rounds of partners
    /// for half the step and back for the other half. A vortex its own partner sits the round
    /// out: the turn about itself leaves it in place.
    pub fn pair_step(
        vortices: &[Pivot],
        partners: &[Vec<usize>],
        core_radius: f64,
        dt: f64,
    ) -> Vec<Pivot> {
        let mut vortices = vortices.to_vec();
        for partner in partners.iter().chain(partners.iter().rev()) {
            let turned = vortices.iter().zip(partner).map(|(vortex, j)| {
                let other = vortices[*j];
                // Two vortices alone keep the angle between them and turn rigidly about their
                // sum, weighted by the rate.
                let both = (*vortex + other) * rate(*vortex, other, core_radius);
                (both * (-dt / 4.0)).exp() >> *vortex
            });
            vortices = turned.collect();
        }
        vortices
    }

    // --- scenarios

    /// Rings of equal vortices around the pole: their numbers, the angle from the pole, and the
    /// core, small against the ring.
    pub const RING_COUNTS: [usize; 3] = [5, 6, 7];
    pub const RING_ANGLE: f64 = 25.0 * PI / 180.0;
    pub const RING_CORE: f64 = 0.02;
    /// A dipole and two leapfrogging pairs on the first meridian, each an angle from the
    /// equator, positive vortices to the north.
    pub const DIPOLE_ANGLES: [f64; 2] = [0.3, -0.3];
    pub const DIPOLE_CIRCULATIONS: [f64; 2] = [1.0, -1.0];
    pub const LEAPFROG_ANGLES: [f64; 4] = [0.5, -0.5, 0.275, -0.275];
    pub const LEAPFROG_CIRCULATIONS: [f64; 4] = [1.0, -1.0, 1.0, -1.0];
    pub const PAIR_CORE: f64 = 0.05;
    /// How far each place of a ring is turned off at random, and the seed. numga's stream
    /// (numpy's, seed 0) cannot be reproduced, and the check does not need it: the ring of
    /// seven, neutral in the plane, is linearly unstable on the sphere (Polvani and Dritschel,
    /// 1993), so a nudge grows exponentially whatever its direction, and the time it takes to
    /// reach the ring's size depends on the draw only through the logarithm of its part along
    /// the growing modes. With this seed the ring of seven's squared chords change by 0.58
    /// (0.55 to 0.96 over seeds 0 to 7) against numga's bound of 0.2; the rings of five and six,
    /// stable this close to the pole, stay below 0.002 and 0.004.
    pub const DISTURBANCE: f64 = 1e-4;
    pub const SEED: u64 = 0;
    /// The time step, the midpoint step's sweeps, the steps of the rings and of the
    /// travelling pairs, and the steps compared between the two time steps.
    pub const DT: f64 = 0.05;
    pub const SWEEPS: usize = 3;
    pub const RING_STEPS: usize = 320;
    pub const TRAVEL_STEPS: usize = 640;
    #[cfg_attr(not(test), allow(dead_code))] // numga's check of the two steps
    pub const COMPARED_STEPS: usize = 100;

    /// The vortices at every step, the first the start.
    pub fn history(
        vortices: Vec<Pivot>,
        step: impl Fn(&[Pivot]) -> Vec<Pivot>,
        steps: usize,
    ) -> Vec<Vec<Pivot>> {
        let states = core::iter::successors(Some(vortices), |now| Some(step(now)));
        states.take(steps + 1).collect()
    }

    /// The point at an angle from the pole and around it: the pole, the meet of the great
    /// circles `x = 0` and `y = 0`, turned about the point `(0, 1, 0)`, then about itself.
    pub fn sphere_point(colatitude: f64, longitude: f64) -> Pivot {
        let (pole, across) = (Bivector::new(0.0, 0.0, 1.0), Bivector::new(0.0, 1.0, 0.0));
        let tilted = (across * (-colatitude / 2.0)).exp() >> pole;
        (pole * (-longitude / 2.0)).exp() >> tilted
    }

    /// Rings of five, six and seven equal vortices of unit circulation around the pole at
    /// every step, each vortex turned a little off its place at random.
    pub fn rings() -> Vec<Vec<Vec<Pivot>>> {
        use gax_numga_examples::rng::{self, Draw};
        let mut rng = rng::rng(SEED);
        let ring = |&size: &usize| {
            let nudged = |k: usize| {
                let place = sphere_point(RING_ANGLE, TAU * k as f64 / size as f64);
                (rng.direction::<Pivot>() * DISTURBANCE).exp() >> place
            };
            let vortices = (0..size).map(nudged).collect();
            let step = |now: &[Pivot]| midpoint_step(now, RING_CORE, DT, SWEEPS);
            history(vortices, step, RING_STEPS)
        };
        RING_COUNTS.iter().map(ring).collect()
    }

    /// Vortices on the first meridian at angles from the equator, each its point scaled by its
    /// circulation.
    fn on_meridian(angles: &[f64], circulations: &[f64]) -> Vec<Pivot> {
        let places = angles.iter().map(|a| sphere_point(PI / 2.0 - a, 0.0));
        places.zip(circulations).map(|(p, g)| p * *g).collect()
    }

    /// The two leapfrogging pairs at their start.
    pub fn leapfrogs() -> Vec<Pivot> {
        on_meridian(&LEAPFROG_ANGLES, &LEAPFROG_CIRCULATIONS)
    }

    /// A dipole and two leapfrogging pairs travelling around the equator, at every step, by
    /// midpoint turns.
    pub fn travelling_pairs(steps: usize) -> [Vec<Vec<Pivot>>; 2] {
        let dipole = on_meridian(&DIPOLE_ANGLES, &DIPOLE_CIRCULATIONS);
        let step = |now: &[Pivot]| midpoint_step(now, PAIR_CORE, DT, SWEEPS);
        [dipole, leapfrogs()].map(|vortices| history(vortices, step, steps))
    }

    /// The two leapfrogging pairs at every step, by the exact rotors of pairs.
    pub fn leapfrogs_by_pair_rotors(steps: usize) -> Vec<Vec<Pivot>> {
        let rounds = schedule(LEAPFROG_ANGLES.len());
        let step = |now: &[Pivot]| pair_step(now, &rounds, PAIR_CORE, DT);
        history(leapfrogs(), step, steps)
    }

    /// The largest change of any squared chord between two vortices over the steps.
    #[cfg_attr(not(test), allow(dead_code))] // numga's check of the rings
    pub fn chord_change(history: &[Vec<Pivot>]) -> f64 {
        let chords = |vortices: &[Pivot]| -> Vec<f64> {
            let pairs = vortices
                .iter()
                .flat_map(|a| vortices.iter().map(move |b| (*a, *b)));
            pairs.map(|(a, b)| (a - b).norm_squared()).collect()
        };
        let first = chords(&history[0]);
        let changes = history.iter().flat_map(|p| {
            let now = chords(p);
            now.into_iter()
                .zip(first.clone())
                .map(|(a, b)| (a - b).abs())
        });
        changes.fold(0.0, larger)
    }

    // --- plumbing

    /// A round robin over `count` vortices by the circle method: every vortex's partner in
    /// every round, each pair meeting once. For an odd count every vortex sits one round out, as
    /// its own partner.
    pub fn schedule(count: usize) -> Vec<Vec<usize>> {
        let seats = count + count % 2; // an empty seat for odd counts
        (0..seats - 1)
            .map(|shift| {
                let order: Vec<usize> = (0..seats)
                    .map(|i| {
                        if i == 0 {
                            0
                        } else {
                            1 + (i - 1 + shift) % (seats - 1)
                        }
                    })
                    .collect();
                let mut partner: Vec<usize> = (0..=count).collect();
                for i in 0..seats / 2 {
                    let (a, b) = (order[i], order[seats - 1 - i]);
                    partner[a] = b;
                    partner[b] = a;
                }
                // A vortex facing the empty seat keeps itself.
                (0..count)
                    .map(|k| if partner[k] == count { k } else { partner[k] })
                    .collect()
            })
            .collect()
    }
}

use vortices::*;

/// numga's frames: 320 of 40 ms, a step each for the rings and two for the travelling pairs.
const FRAMES: usize = RING_STEPS + 1;
const SECONDS: f32 = 12.8;
/// The trails' lengths in steps: numga's 120 for the travelling pairs; the rings' a quarter of
/// that, since 120 steps take a ring once round and its trails would close into one white loop.
const TRAIL: usize = 120;
const RING_TRAIL: usize = 30;
/// The width of a trail and the size of a dot.
const TRAIL_WIDTH: f32 = 1.6;
const DOT: f32 = 6.0;
/// The views as numga's (elevation, azimuth), in degrees: the rings from above the pole, the
/// travelling pairs from just above the equator.
const RING_VIEW: (f32, f32) = (70.0, -60.0);
const TRAVEL_VIEW: (f32, f32) = (20.0, 0.0);
/// The reach of a panel's view from its centre to its top, the sphere and a margin.
const REACH: f32 = 1.12;

/// The histories, computed once: the rings; the dipole, the leapfrogging pairs by midpoint
/// turns, and the same pairs by the rotors of pairs.
struct Scenes {
    rings: Vec<Vec<Vec<Pivot>>>,
    travelling: [Vec<Vec<Pivot>>; 3],
}

fn scenes() -> Scenes {
    let [dipole, frogs] = travelling_pairs(TRAVEL_STEPS);
    Scenes {
        rings: rings(),
        travelling: [dipole, frogs, leapfrogs_by_pair_rotors(TRAVEL_STEPS)],
    }
}

/// The light of the sphere.
fn sphere() -> Light {
    palette::BLUE.faded(0.12)
}

/// The light of a vortex: one per vortex, repeating.
fn strand(k: usize) -> Light {
    palette::series(k)
}

/// The point of the unit sphere a vortex stands for, its antipode for `-1`: the direction the
/// unit bivector's metric dual points in.
fn place(vortex: Pivot, end: f64) -> Point3 {
    reach3((vortex.normalized() * end).hodge())
}

/// A panel's parallel camera at numga's (elevation, azimuth) in degrees.
fn camera(rect: Rect, (elevation, azimuth): (f32, f32)) -> Camera {
    let scale = 0.5 * rect.height() / REACH;
    Camera::parallel(rect, scale, azimuth.to_radians(), elevation.to_radians())
}

/// One sphere at a step: the sphere lit, then each vortex at both its points, its trail
/// through the last steps fading into the sphere, only on the side facing the viewer.
fn draw_sphere(
    c: &mut Canvas,
    rect: Rect,
    history: &[Vec<Pivot>],
    (now, trail): (usize, usize),
    view: (f32, f32),
) {
    let cam = camera(rect, view);
    panel3(c, rect, cam, |s| {
        let at = |u: f32, v: f32| {
            use core::f32::consts::{PI, TAU};
            reach3(on_sphere(TAU * u, PI * (v - 0.5)))
        };
        s.surface(at, 36, 18, |_, _| sphere(), 0.95, None);
    });
    let facing = |p: Point3| cam.depth(p) < cam.depth(ORIGIN3);
    let first = now.saturating_sub(trail);
    panel3(c, rect, cam, |s| {
        let vortices = history[0].len();
        for (k, colour) in (0..vortices).map(|k| (k, strand(k))) {
            for end in [1.0, -1.0] {
                for step in first..now {
                    let (a, b) = (
                        place(history[step][k], end),
                        place(history[step + 1][k], end),
                    );
                    if facing(a) && facing(b) {
                        let age = (step + 1 - first) as f32 / (now - first) as f32;
                        s.seg(a, b, TRAIL_WIDTH, sphere().blend(colour.faded(0.45), age));
                    }
                }
                let p = place(history[now][k], end);
                if facing(p) {
                    s.dot(p, Marker::Dot, DOT, colour.whitened(0.3));
                }
            }
        }
    });
}

fn draw(c: &mut Canvas, s: &Scenes, t: f32) {
    backdrop(c);
    let now = frame((t / SECONDS).rem_euclid(1.0), FRAMES);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let rings = Rect::new(0.0, h * 0.13, w, h * 0.55);
    let names = ["FIVE: KEEP THEIR RING", "SIX: NEARLY", "SEVEN: BREAK UP"];
    for (k, (history, name)) in s.rings.iter().zip(names).enumerate() {
        let rect = rings.column(k, 3).inset(6.0, 16.0, 6.0, 0.0);
        draw_sphere(c, rect, history, (now, RING_TRAIL), RING_VIEW);
        let at = rect.top_middle() - Point2::direction(0.0, 4.0);
        c.text(name, at, 11.0, palette::INK, Align::Center);
    }
    let travel = Rect::new(0.0, h * 0.57, w, h);
    let names = [
        "A DIPOLE",
        "TWO PAIRS LEAPFROGGING",
        "THE PAIRS BY PAIR ROTORS",
    ];
    for (k, (history, name)) in s.travelling.iter().zip(names).enumerate() {
        let rect = travel.column(k, 3).inset(6.0, 16.0, 6.0, 4.0);
        draw_sphere(c, rect, history, (2 * now, TRAIL), TRAVEL_VIEW);
        let at = rect.top_middle() - Point2::direction(0.0, 4.0);
        c.text(name, at, 11.0, palette::INK, Align::Center);
    }
    caption(
        c,
        "VORTICES ON THE SPHERE",
        "A VORTEX IS A BIVECTOR SCALED BY ITS CIRCULATION; IT TURNS A PLACE AT 1 / 2PI |A & B|^2 (VGA3D)",
    );
}

fn main() {
    run_with(
        Anim::new("sphere_vortices", SECONDS).size(960, 540),
        scenes,
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::vortices::*;
    use core::f64::consts::{PI, TAU};
    use gax::ApproxEq;
    use gax::vga3d::{Bivector, Vector};
    use gax_numga_examples::fixture::Fixture;
    use gax_numga_examples::rng::{self, Draw};
    use gax_numga_examples::testing::larger;

    /// The largest coefficient of the difference of two lists of vortices.
    fn apart(a: &[Pivot], b: &[Pivot]) -> f64 {
        let each = a.iter().zip(b).map(|(p, q)| p.max_abs_diff(q));
        each.fold(0.0, larger)
    }

    /// The largest size of the difference of two lists of vortices.
    fn parting(a: &[Pivot], b: &[Pivot]) -> f64 {
        let each = a.iter().zip(b).map(|(p, q)| (*p - *q).norm());
        each.fold(0.0, larger)
    }

    /// The impulse: the sum of the vortices.
    fn impulse(vortices: &[Pivot]) -> Pivot {
        vortices.iter().copied().sum()
    }

    /// The squared sine of the angle between two vortices: the squared norm of the join of
    /// their unit points.
    fn squared_sine(a: Pivot, b: Pivot) -> f64 {
        (a.normalized() & b.normalized()).norm_squared()
    }

    /// numga's midpoint step (`core.midpoint_step` at `6e6dbaa4`): the flow of the plain
    /// averages, which are shorter than the vortices.
    fn numga_midpoint_step(
        vortices: &[Pivot],
        core_radius: f64,
        dt: f64,
        sweeps: usize,
    ) -> Vec<Pivot> {
        let mut successors = vortices.to_vec();
        for _ in 0..sweeps {
            let averages: Vec<Pivot> = (vortices.iter().zip(&successors))
                .map(|(vortex, successor)| (*vortex + *successor) * 0.5)
                .collect();
            let turned = flow(&averages, core_radius).into_iter().zip(vortices);
            successors = turned
                .map(|(flow, vortex)| (flow * (-dt / 2.0)).exp() >> *vortex)
                .collect();
        }
        successors
    }

    /// The circulation around every circle about the vortex is the vortex's own.
    #[test]
    fn a_vortex_flow_is_irrotational_away_from_its_two_points() {
        let vortex = Bivector::new(0.0, 0.0, 1.0);
        for angle in [0.2, 1.0, PI / 2.0, 2.6] {
            // The place at the angle from the vortex, towards x; the sine of the angle is the
            // norm of their join.
            let place = sphere_point(angle, 0.0);
            let sine = (place & vortex).norm();
            let rate = vortex * (1.0 / (TAU * (place & vortex).norm_squared()));
            let speed = place.commutator(rate).norm();
            assert!((speed * TAU * sine - 1.0).abs() <= 1e-12, "{angle}");
        }
    }

    /// The pair's rotor keeps the angle between two vortices and their impulse, over a long
    /// step.
    #[test]
    fn two_vortices_alone_turn_rigidly() {
        let pair = [
            Bivector::new(1.0, 0.0, 0.3).normalized(),
            Bivector::new(1.0, 0.4, -0.2).normalized() * 0.6,
        ];
        let successors = pair_step(&pair, &schedule(2), 0.05, 3.0);
        let sines = [&successors[..], &pair[..]].map(|v| squared_sine(v[0], v[1]));
        assert!((sines[0] - sines[1]).abs() <= 1e-12);
        // numga bounds the norm by 1e-12; the port keeps its 1e-14 on every coefficient.
        assert!(impulse(&successors).max_abs_diff(&impulse(&pair)) <= 1e-14);
        // The vortices did move.
        assert!(apart(&successors, &pair) > 0.1);
    }

    /// One step of five vortices by the pairs' rotors keeps their impulse to round-off, the
    /// midpoint turns closely.
    #[test]
    fn the_steps_keep_the_impulse() {
        let mut rng = rng::rng(1);
        let circulations = [1.0, -0.7, 0.5, 1.2, -1.0];
        let vortices: Vec<Pivot> = (circulations.iter())
            .map(|g| rng.direction::<Pivot>() * *g)
            .collect();
        let start = impulse(&vortices);
        let by_pairs = pair_step(&vortices, &schedule(5), 0.05, 0.1);
        let by_pairs = (impulse(&by_pairs) - start).norm();
        assert!(by_pairs < 1e-12, "{by_pairs}");
        let by_midpoints = midpoint_step(&vortices, 0.05, 0.1, 4);
        let by_midpoints = (impulse(&by_midpoints) - start).norm();
        assert!(by_midpoints < 1e-3, "{by_midpoints}");
        // numga's own step, with its shorter middles, passes its bound too.
        let by_numga = numga_midpoint_step(&vortices, 0.05, 0.1, 4);
        let by_numga = (impulse(&by_numga) - start).norm();
        assert!(by_numga < 1e-3, "{by_numga}");
    }

    /// The round robin: each pair meets once, a vortex sits out only for an odd count. (The
    /// port's own.)
    #[test]
    fn the_schedule_meets_every_pair_once() {
        for count in 2..9 {
            let rounds = schedule(count);
            let mut met = vec![vec![0; count]; count];
            for partner in &rounds {
                for (k, j) in partner.iter().enumerate() {
                    assert_eq!(partner[*j], k);
                    if *j != k {
                        met[k][*j] += 1;
                    }
                }
            }
            for (k, row) in met.iter().enumerate() {
                assert!(
                    row.iter()
                        .enumerate()
                        .all(|(j, m)| *m == usize::from(j != k))
                );
            }
        }
    }

    /// numga's scenario checks: the ring of five keeps its shape, the ring of six nearly; the
    /// ring of seven, neutral in the plane, breaks up on the sphere.
    #[test]
    fn the_ring_of_seven_breaks_up() {
        let changes: Vec<f64> = rings().iter().map(|h| chord_change(h)).collect();
        assert!(
            changes[0] < 0.01 && changes[1] < 0.05 && changes[2] > 0.2,
            "{changes:?}"
        );
    }

    /// The dipole keeps the angle between its vortices closely (the midpoint turns follow the
    /// pair's rigid turn to second order); the mirror in the equator takes each positive vortex
    /// of the leapfrogging pairs onto the negative one beside it.
    #[test]
    fn the_dipole_keeps_its_angle_and_the_pairs_their_mirror() {
        let [dipole, frogs] = travelling_pairs(TRAVEL_STEPS);
        let first = squared_sine(dipole[0][0], dipole[0][1]);
        let kept = |v: &Vec<Pivot>| (squared_sine(v[0], v[1]) / first - 1.0).abs() < 1e-2;
        assert!(dipole.iter().all(kept));
        let equator = Vector::new(0.0, 0.0, 1.0);
        for vortices in &frogs {
            for k in [0, 2] {
                let mirrored = equator >> vortices[k];
                assert!((mirrored - vortices[k + 1]).norm() < 1e-8);
            }
        }
    }

    /// The pairs keep the impulse to round-off, the midpoint turns closely, and both steps
    /// agree closely, being of second order. The midpoint side is the travelling run's first
    /// steps.
    #[test]
    fn the_steps_compare() {
        let by_pairs = leapfrogs_by_pair_rotors(COMPARED_STEPS);
        let [_, frogs] = travelling_pairs(COMPARED_STEPS);
        // numga bounds the pairs' impulse by 1e-10 (1e-12 at `35797de`, which the port keeps).
        for (history, tolerance) in [(&by_pairs, 1e-12), (&frogs, 1e-2)] {
            let first = impulse(&history[0]);
            let kept = |v: &Vec<Pivot>| (impulse(v) - first).norm() < tolerance;
            assert!(history.iter().all(kept));
        }
        let last = COMPARED_STEPS;
        let apart = parting(&by_pairs[last], &frogs[last]);
        let travel = parting(&frogs[last], &frogs[0]);
        assert!(apart < 0.05 * travel, "{apart} {travel}");
    }

    /// numga's numbers for the leapfrogging pairs, written by
    /// `docs/research/experiments/numga_sphere_vortices.py`.
    fn oracle() -> Fixture {
        Fixture::parse(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/fixtures/numga_sphere_vortices.txt"
        )))
    }

    /// The vortices of a fixture's line: each by the point of the sphere it stands for, scaled
    /// by its circulation, its dual in numga and its metric dual here.
    fn vortices_of(oracle: &Fixture, key: &str) -> Vec<Pivot> {
        let points = oracle.rows::<3>(key);
        points
            .map(|[x, y, z]| Vector::new(x, y, z).hodge().with_orientation())
            .collect()
    }

    /// The three steps on the leapfrogging pairs.
    type Step<'a> = &'a dyn Fn(&[Pivot]) -> Vec<Pivot>;

    /// Against numga after 1, 10 and 100 steps of the leapfrogging pairs: the pairs' rotors;
    /// the port's midpoint step against numga's with its middles scaled back to the
    /// circulations; and numga's own midpoint step, written out above.
    #[test]
    fn the_steps_are_numgas_and_its_midpoint_with_full_circulations() {
        let oracle = oracle();
        let start = leapfrogs();
        assert!(apart(&start, &vortices_of(&oracle, "start")) <= 1e-15);
        let rounds = schedule(start.len());
        let steps: [(&str, Step); 3] = [
            ("pairs", &|v| pair_step(v, &rounds, PAIR_CORE, DT)),
            ("renormalized", &|v| midpoint_step(v, PAIR_CORE, DT, SWEEPS)),
            ("midpoint", &|v| {
                numga_midpoint_step(v, PAIR_CORE, DT, SWEEPS)
            }),
        ];
        for (key, step) in steps {
            let states = history(start.clone(), step, 100);
            for count in [1, 10, 100] {
                let theirs = vortices_of(&oracle, &format!("{key}_{count}"));
                let miss = apart(&states[count], &theirs);
                assert!(miss <= 1e-12, "{key} {count} {miss}");
            }
        }
    }

    /// How numga's midpoint step differs from the port's, and by how much. The plain average of
    /// a vortex and its successor an angle `θ` apart is shorter than the vortex by
    /// `cos(θ / 2)`, so it induces `θ² / 8` less during the step; the port's middle has the
    /// vortex's size. The steps then differ at third order in the time step, the order of the
    /// midpoint rule's own error: 1e-5 after one step of the leapfrogging pairs, 6e-4 after a
    /// hundred, on a travel of 1.8.
    #[test]
    fn numgas_midpoint_induces_less_than_the_circulation_at_third_order() {
        let start = leapfrogs();
        let ours = |dt: f64, sweeps: usize| midpoint_step(&start, PAIR_CORE, dt, sweeps);
        let theirs = |dt: f64, sweeps: usize| numga_midpoint_step(&start, PAIR_CORE, dt, sweeps);
        for (vortex, successor) in start.iter().zip(ours(DT, SWEEPS)) {
            let average = (*vortex + successor) * 0.5;
            let shortfall = 1.0 - average.norm() / vortex.norm();
            // `1 - cos(θ / 2)` is `sin²(θ) / 8` up to the fourth order of a small angle: within
            // `0.3 θ²` of it, 1.1e-3 for the faster pair (which turns 0.06 in the step and
            // falls short by 4.6e-4; the slower pair by 2.5e-5).
            let eighth = squared_sine(*vortex, successor) / 8.0;
            assert!(shortfall > 2e-5 && (shortfall / eighth - 1.0).abs() < 2e-3);
            assert!((middle(*vortex, successor).norm() - vortex.norm()).abs() <= 1e-15);
        }
        // Along the scene's run.
        let step = |now: &[Pivot]| midpoint_step(now, PAIR_CORE, DT, SWEEPS);
        let numga_step = |now: &[Pivot]| numga_midpoint_step(now, PAIR_CORE, DT, SWEEPS);
        let run = history(start.clone(), step, 100);
        let numga_run = history(start.clone(), numga_step, 100);
        let sizes = [1, 10, 100].map(|k| parting(&run[k], &numga_run[k]));
        let travel = parting(&run[100], &run[0]);
        assert!((0.9e-5..1.1e-5).contains(&sizes[0]), "{sizes:?}");
        assert!((8e-5..1e-4).contains(&sizes[1]), "{sizes:?}");
        assert!((5e-4..7e-4).contains(&sizes[2]), "{sizes:?}");
        assert!((1.7..1.9).contains(&travel), "{travel}");
        // Third order: at half the time step the steps differ by an eighth (the sweeps taken
        // to convergence, so that the fixed point's own error does not enter).
        let difference = |dt: f64| parting(&ours(dt, 24), &theirs(dt, 24));
        let ratio = difference(DT) / difference(DT / 2.0);
        assert!((7.5..8.5).contains(&ratio), "{ratio}");
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::scenes(), 0.5);
    }
}
