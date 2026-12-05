//! The physics that numga has only as shader code (WGSL), on the CPU in gax's kinds: the walk
//! of a sight line from tetrahedron to tetrahedron, round and through the waves; the flying
//! camera; the aberration of its sight lines; and the retarded places of what it sees. No
//! drawing.
//!
//! On each tetrahedron's chart hyperplane (the plane through its four corners, which reads one
//! on all of them) great circles project to straight segments and the corner weights vary
//! linearly, so a leg leaves through the first facet whose opposite corner's weight runs out.
//! A sight line is light run backward: the walk through the waves traces backward in
//! light-travel time from the eye, so what a leg meets is seen where it was when the light left.

// numga's math whole; the picture draws from part of it, and the tests run all of it.
#![cfg_attr(not(test), allow(dead_code))]

use crate::sphere::{
    Motor, Plane, Point, Rate, Step, Tangent, Through, Turn, arc, frame, origin, rolled, step_of,
};
use crate::waves::Wavefield;
use gax::field::Field;
use gax::mesh::Topology;

/// The longest leg of the round walk.
pub const ROUND_REACH: f64 = 0.6;
/// The longest leg through the waves, and the midpoint substeps a whole one takes.
pub const WAVE_STEP: f64 = 0.16;
pub const N_ROLLS: usize = 8;
/// The camera's speed limit, as a share of light's.
pub const FASTEST: f64 = 0.95;

/// One tetrahedron of the walk's table.
#[derive(Clone, Debug)]
pub struct Tet {
    /// The tetrahedron across the facet facing each corner.
    pub neighbours: [usize; 4],
    /// The corner of that neighbour which faces the shared facet.
    pub entries: [usize; 4],
    pub gradients: [Plane; 4],
    /// The chart hyperplane, the gradients' sum.
    pub unit: Plane,
    /// The corners' places.
    pub places: [Point; 4],
}

/// The walk's table of a closed triangulation (numga's `topology.neighbours` and `tet_table`).
pub fn tets(topology: &Topology<4>, vertices: &Field<Point>, gradients: &[[Plane; 4]]) -> Vec<Tet> {
    // The two tetrahedra at each triangle, each with its corner off the triangle.
    let mut beside: Vec<Vec<(usize, usize)>> = vec![Vec::new(); topology.len(2)];
    for t in 0..topology.len(3) {
        for (corner, &(facet, _)) in topology.faces(3, t).iter().enumerate() {
            beside[facet].push((t, corner));
        }
    }
    let across = |t: usize, corner: usize| {
        let facet = topology.faces(3, t)[corner].0;
        let other = beside[facet].iter().find(|side| side.0 != t);
        *other.expect("a closed triangulation: two tetrahedra at every triangle")
    };
    (0..topology.len(3))
        .map(|t| {
            let sides = [0, 1, 2, 3].map(|corner| across(t, corner));
            let g = gradients[t];
            Tet {
                neighbours: sides.map(|side| side.0),
                entries: sides.map(|side| side.1),
                gradients: g,
                unit: g[0] + g[1] + g[2] + g[3],
                places: core::array::from_fn(|j| vertices.site(topology.simplex(3, t)[j])),
            }
        })
        .collect()
}

/// One leg of a sight line across a tetrahedron.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    /// The chart hyperplane of the tetrahedron crossed.
    pub plane: Plane,
    /// Where the leg starts, on the chart hyperplane.
    pub chart: Point,
    /// From there to its end, on the chart hyperplane.
    pub segment: Point,
    /// Its arc length.
    pub length: f64,
    /// The heading at its end, in the frame there.
    pub heading: Step,
    /// The tetrahedron the next leg crosses, and the corner whose facet it enters through.
    pub tet: usize,
    pub entry: Option<usize>,
}

impl Leg {
    /// The place a `share` of the way along the leg.
    pub fn at(&self, share: f64) -> Point {
        (self.chart + self.segment * share).normalized()
    }

    /// Where the leg ends.
    pub fn end(&self) -> Point {
        self.at(1.0)
    }
}

/// A place on a chart hyperplane: scaled until the plane reads one.
pub fn charted(unit: Plane, place: Point) -> Point {
    place * (unit & place).s().recip()
}

/// The share of a segment from `chart` where the first corner weight runs out, and that corner;
/// the facet entered through does not count.
fn first_exit(
    tet: &Tet,
    chart: Point,
    segment: Point,
    entry: Option<usize>,
) -> (f64, Option<usize>) {
    let mut exit = (1.0, None);
    for (corner, gradient) in tet.gradients.iter().enumerate() {
        let change = (*gradient & segment).s();
        if Some(corner) != entry && change < 0.0 {
            let run_out = (-(*gradient & chart).s() / change).max(0.0);
            if run_out < exit.0 {
                exit = (run_out, Some(corner));
            }
        }
    }
    exit
}

/// The next leg on the round sphere from `place` in tetrahedron `tet` along `heading` (numga's
/// `round_walk_source`): the straight segment toward a step of [`ROUND_REACH`], cut where it
/// leaves the tetrahedron. The heading of a great circle is the same step in every frame along
/// it.
pub fn round_leg(
    tets: &[Tet],
    place: Point,
    heading: Step,
    tet: usize,
    entry: Option<usize>,
) -> Leg {
    let here = &tets[tet];
    let chart = charted(here.unit, place);
    let reach_end = rolled(place, heading, ROUND_REACH);
    let segment = charted(here.unit, reach_end) - chart;
    let (share, exit) = first_exit(here, chart, segment, entry);
    let end = (chart + segment * share).normalized();
    Leg {
        plane: here.unit,
        chart,
        segment: segment * share,
        length: arc(place, end),
        heading,
        tet: exit.map_or(tet, |corner| here.neighbours[corner]),
        entry: exit.map(|corner| here.entries[corner]),
    }
}

/// The next leg through the waves, backward in light-travel time from `time` (numga's
/// `wave_legs_source`): the crossing is found as on the round sphere, with a step of `step` at
/// most, and walked in midpoint substeps, `n_rolls` for a whole step, each rolling the frame
/// along the round step of the heading while the wave's connection turns the heading.
#[allow(clippy::too_many_arguments)] // the shader's arguments and its two uniforms
pub fn wave_leg<W: Wavefield + ?Sized>(
    tets: &[Tet],
    waves: &W,
    place: Point,
    heading: Step,
    tet: usize,
    entry: Option<usize>,
    time: f64,
    step: f64,
    n_rolls: usize,
) -> Leg {
    let here = &tets[tet];
    let chart = charted(here.unit, place);
    let start = waves.local(tet, place, time);
    let step_end = rolled(place, start.round_step(heading), step);
    let step_segment = charted(here.unit, step_end) - chart;
    let (share, exit) = first_exit(here, chart, step_segment, entry);
    let length = arc(place, (chart + step_segment * share).normalized());
    let n_leg_rolls = ((n_rolls as f64 * share).ceil() as usize).max(1);
    let roll = length / n_leg_rolls as f64;
    let (mut end, mut end_heading) = (place, heading);
    for k in 0..n_leg_rolls {
        let roll_time = time - roll * k as f64;
        let local = waves.local(tet, end, roll_time);
        let half_heading =
            (end_heading + local.sight_change(end_heading) * (0.5 * roll)).normalized();
        let half_place = rolled(end, local.round_step(end_heading), 0.5 * roll);
        let half = waves.local(tet, half_place, roll_time - 0.5 * roll);
        end = rolled(end, half.round_step(half_heading), roll);
        end_heading = (end_heading + half.sight_change(half_heading) * roll).normalized();
    }
    Leg {
        plane: here.unit,
        chart,
        segment: charted(here.unit, end) - chart,
        length,
        heading: end_heading,
        tet: exit.map_or(tet, |corner| here.neighbours[corner]),
        entry: exit.map(|corner| here.entries[corner]),
    }
}

/// A sight line walked leg by leg until `reach`: each leg with the tetrahedron it crosses and
/// the arc travelled before it. `next` is the walk: the place, the heading, the tetrahedron, the
/// corner whose facet was entered through, and the arc travelled so far, to the next leg.
pub fn sight_line(
    place: Point,
    heading: Step,
    tet: usize,
    reach: f64,
    mut next: impl FnMut(Point, Step, usize, Option<usize>, f64) -> Leg,
) -> impl Iterator<Item = (usize, f64, Leg)> {
    let mut state = (place, heading, tet, None, 0.0);
    core::iter::from_fn(move || {
        let (place, heading, tet, entry, travelled) = state;
        (travelled < reach).then(|| {
            let leg = next(place, heading, tet, entry, travelled);
            state = (
                leg.end(),
                leg.heading,
                leg.tet,
                leg.entry,
                travelled + leg.length,
            );
            (tet, travelled, leg)
        })
    })
}

/// The tetrahedron holding `place`, found from `tet` by crossing the facet of the lowest
/// negative corner weight, eight times at most (the camera's own tracking).
pub fn holding(tets: &[Tet], mut tet: usize, place: Point) -> usize {
    for _ in 0..8 {
        let weights = tets[tet].gradients.map(|g| (g & place).s());
        let lowest = (0..4).fold(None, |lowest: Option<usize>, corner| {
            let below = weights[corner] < lowest.map_or(0.0, |l| weights[l]);
            if below { Some(corner) } else { lowest }
        });
        match lowest {
            Some(exit) => tet = tets[tet].neighbours[exit],
            None => break,
        }
    }
    tet
}

/// The flying camera: its motor, its speed along its forward axis as a share of light's, the
/// lattice's time at it, and the tetrahedron it is in.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub motor: Motor,
    pub speed: f64,
    pub clock: f64,
    pub tet: usize,
}

/// One frame's controls: the camera's own time `dt`, the thrust (a change of speed), the turns
/// about its axes, and the braking (the share of the speed lost).
#[derive(Clone, Copy, Debug, Default)]
pub struct Controls {
    pub dt: f64,
    pub thrust: f64,
    pub roll: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub braking: f64,
}

impl Camera {
    /// Where the camera is.
    pub fn place(&self) -> Point {
        self.motor >> origin()
    }

    /// The camera's turn about its own place, read in the frame there.
    pub fn view(&self) -> Motor {
        frame(self.place()).inverse() * self.motor
    }

    /// The steps at the origin of the camera's right, up and forward axes, in its place's frame.
    pub fn axes(&self) -> [Step; 3] {
        let view = self.view();
        [
            Tangent::new(1.0, 0.0, 0.0),
            Tangent::new(0.0, 1.0, 0.0),
            Tangent::new(0.0, 0.0, 1.0),
        ]
        .map(|axis| (view >> step_of(axis)).cast::<Step>())
    }

    /// The heading of a sight line given in the camera's axes.
    pub fn heading(&self, sight: Tangent) -> Step {
        (self.view() >> step_of(sight)).cast::<Step>().normalized()
    }
}

/// One step of the flying camera through the waves (numga's `camera_step`): `dt` of its own
/// time is `dt / √(1 − speed²)` of the lattice's; it rolls its place's frame along the round
/// step of its velocity, follows the frames' own roll with its view, and turns by the controls.
pub fn camera_step<W: Wavefield + ?Sized>(
    tets: &[Tet],
    waves: &W,
    state: Camera,
    controls: Controls,
) -> Camera {
    let eye = state.place();
    let view = state.view();
    let speed =
        ((state.speed + controls.thrust) * (1.0 - controls.braking)).clamp(-FASTEST, FASTEST);
    let step = controls.dt / crate::regge::root(1.0 - speed * speed);
    let local = waves.local(state.tet, eye, state.clock);
    let velocity = (view >> (step_of(Tangent::new(0.0, 0.0, 1.0)) * speed)).cast::<Step>();
    let round = local.round_step(velocity);
    let frames_roll = local.connection().of(round);
    let moved = rolled(eye, round, step).normalized();
    let following = (Rate::from(frames_roll.cast::<Turn>()) * (0.5 * step)).exp();
    let (x, y, z) = (
        Through::new(1.0, 0.0, 0.0),
        Through::new(0.0, 1.0, 0.0),
        Through::new(0.0, 0.0, 1.0),
    );
    let turn = (z ^ x) * controls.yaw + (z ^ y) * controls.pitch + (y ^ x) * controls.roll;
    let aiming = (Rate::from(turn) * -0.5).exp();
    Camera {
        motor: frame(moved) * (following * view * aiming),
        speed,
        clock: state.clock + step,
        tet: holding(tets, state.tet, moved),
    }
}

/// The sight line in the lattice's frame of an eye that moves along its forward axis `z` at
/// `speed`, for the sight line `rest` in its own frame (numga's `sight_source`): the light that
/// arrives along it is a null vector of spacetime at the eye, the boost to the lattice's frame
/// acts on it, and its part in space is the line again. A boost keeps null rays null, so the
/// backward light time still runs one for one with the arc; aberration swings the sight lines
/// forward.
pub fn sight(rest: Tangent, speed: f64) -> Tangent {
    use gax::sta;
    let axis = |x: f64, y: f64, z: f64, t: f64| sta::Vector::new(x, y, z, t);
    let time = -axis(0.0, 0.0, 0.0, 1.0).hodge();
    let ahead = axis(0.0, 0.0, 1.0, 0.0).hodge();
    // The light arrives against the sight line.
    let pixel = -sta::Vector::from_subalgebra(rest).hodge();
    let arrival = pixel + time * rest.norm();
    let rapidity = 0.5 * ((1.0 + speed) / (1.0 - speed)).ln();
    let boost = ((ahead & time).hodge() * (0.5 * rapidity)).exp();
    let seen = boost >> arrival;
    let in_space = seen - time * (axis(0.0, 0.0, 0.0, 1.0) & seen);
    Tangent::new(
        -(axis(1.0, 0.0, 0.0, 0.0) & in_space).s(),
        -(axis(0.0, 1.0, 0.0, 0.0) & in_space).s(),
        -(axis(0.0, 0.0, 1.0, 0.0) & in_space).s(),
    )
}

/// The kept moments of some atoms: their places at evenly spaced times (numga's
/// `crystals_kept_source`).
pub struct Kept {
    pub start: f64,
    pub step: f64,
    pub places: Vec<Field<Point>>,
}

impl Kept {
    /// The two kept moments around `time` and the share of the later one; outside the kept
    /// span, its nearest end.
    pub fn moments(&self, time: f64) -> (usize, usize, f64) {
        let last = self.places.len() - 1;
        let level = ((time - self.start) / self.step).clamp(0.0, last as f64);
        let early = level.floor() as usize;
        (early, (early + 1).min(last), level - level.floor())
    }

    /// Where atom `i` was at `time`: the kept places around it, blended.
    pub fn atom_at(&self, i: usize, time: f64) -> Point {
        let (early, late, share) = self.moments(time);
        (self.places[early].site(i) * (1.0 - share) + self.places[late].site(i) * share)
            .normalized()
    }
}

/// The page's ring of kept moments (numga's `record` and `moving_view_source`): level `k` is
/// kept in slot `k mod n` until `n` levels later, and the newest moment is the eye's own time,
/// between two levels.
pub struct Ring {
    pub first_time: f64,
    pub level_step: f64,
    pub slots: Vec<Field<Point>>,
}

impl Ring {
    /// Keep the atoms' places as level `level`.
    pub fn record(&mut self, level: usize, places: &Field<Point>) {
        let slot = level % self.slots.len();
        self.slots[slot] = places.clone();
    }

    /// The slots of the two moments around `time` and the share of the later one, for an eye at
    /// `eye_time`: the level after the newest whole one is the eye's own moment.
    pub fn moments(&self, time: f64, eye_time: f64) -> (usize, usize, f64) {
        let newest = ((eye_time - self.first_time) / self.level_step).floor();
        let level = ((time - self.first_time) / self.level_step)
            .floor()
            .min(newest);
        let early_time = self.first_time + level * self.level_step;
        let span = if level == newest {
            eye_time - early_time
        } else {
            self.level_step
        };
        let share = ((time - early_time) / span.max(1e-6)).clamp(0.0, 1.0);
        let n = self.slots.len();
        (level as usize % n, (level as usize + 1) % n, share)
    }

    pub fn atom_at(&self, i: usize, time: f64, eye_time: f64) -> Point {
        let (early, late, share) = self.moments(time, eye_time);
        (self.slots[early].site(i) * (1.0 - share) + self.slots[late].site(i) * share).normalized()
    }
}

/// The share of a leg where it enters the ball of points within the angle whose squared sine is
/// `radius_squared` of the unit `centre`: the cap `(centre · p)² ≥ (1 − r²) |p|²` along
/// `p = chart + segment · share`, one cap in every tetrahedron's chart. `None` for a miss; a
/// leg that starts inside entered at the facet.
pub fn ball_share(leg: &Leg, centre: Point, radius_squared: f64) -> Option<f64> {
    let cosine_squared = 1.0 - radius_squared;
    let (start, along) = (centre.metric(leg.chart).s(), centre.metric(leg.segment).s());
    let a = along * along - cosine_squared * leg.segment.norm_squared();
    let b = start * along - cosine_squared * leg.chart.metric(leg.segment).s();
    let c = start * start - cosine_squared * leg.chart.norm_squared();
    if c >= 0.0 && start > 0.0 {
        return Some(0.0);
    }
    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    // The root where the cap's reading rises through its edge.
    let share = (crate::regge::root(disc) - b) / a;
    (share >= 0.0 && start + along * share > 0.0).then_some(share)
}

/// The share of a leg nearest to `centre`, on the leg's chart.
pub fn ball_nearest(leg: &Leg, centre: Point) -> f64 {
    let reading = (leg.plane & centre).s();
    if reading <= 0.0 {
        return 0.0;
    }
    let offset = leg.chart - centre * reading.recip();
    (-offset.metric(leg.segment).s() / leg.segment.norm_squared()).clamp(0.0, 1.0)
}

/// Where a leg that starts at `leg_time` (backward from the eye) meets a ball of
/// `radius_squared` that moves, `atom` its centre at each time: the share of the leg and the
/// time the light left, found in two passes as the shader does, the ball first where it was
/// when the leg passed nearest, then where it was at the first hit.
pub fn seen(
    leg: &Leg,
    leg_time: f64,
    radius_squared: f64,
    atom: impl Fn(f64) -> Point,
) -> Option<(f64, f64)> {
    let near_time = leg_time - ball_nearest(leg, atom(leg_time)) * leg.length;
    let first = ball_share(leg, atom(near_time), radius_squared).filter(|share| *share <= 1.0)?;
    let seen_time = leg_time - first * leg.length;
    let share = ball_share(leg, atom(seen_time), radius_squared)?;
    Some((share, seen_time))
}

/// How squarely a leg meets the ball about `centre` where it enters it at `share`: the cosine
/// of the angle between the leg and the ball's inward normal there, on the leg's chart.
pub fn ball_facing(leg: &Leg, centre: Point, share: f64) -> f64 {
    let normal = leg.chart + leg.segment * share - charted(leg.plane, centre);
    let sizes = normal.norm_squared() * leg.segment.norm_squared();
    -normal.metric(leg.segment).s() / crate::regge::root(sizes)
}

/// Where a leg enters the rod about the straight segment from `tail` to `head` on the leg's
/// chart, of the chart radius whose square is `radius_squared`: the share of the leg, and how
/// squarely it meets the rod there (as [`ball_facing`]). `None` for a miss, and for a leg that
/// starts inside the rod.
pub fn rod_share(leg: &Leg, tail: Point, head: Point, radius_squared: f64) -> Option<(f64, f64)> {
    let tail = charted(leg.plane, tail);
    let axis = charted(leg.plane, head) - tail;
    let dot = |a: Point, b: Point| a.metric(b).s();
    let length_squared = dot(axis, axis);
    // The parts across the axis: the rod is a disc there.
    let across = |p: Point| p - axis * (dot(p, axis) / length_squared);
    let (from, along) = (across(leg.chart - tail), across(leg.segment));
    let (a, b, c) = (
        dot(along, along),
        dot(from, along),
        dot(from, from) - radius_squared,
    );
    let disc = b * b - a * c;
    if disc < 0.0 || a <= 0.0 {
        return None;
    }
    let share = (-b - crate::regge::root(disc)) / a;
    let on_axis = dot(leg.chart + leg.segment * share - tail, axis) / length_squared;
    let normal = from + along * share;
    let sizes = radius_squared * leg.segment.norm_squared();
    let facing = -dot(normal, leg.segment) / crate::regge::root(sizes);
    (share >= 0.0 && (0.0..=1.0).contains(&on_axis)).then_some((share, facing))
}
