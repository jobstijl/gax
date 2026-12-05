//! numga's scenarios: the 600-cell placed in the three-sphere, its decagons and the Hopf turn
//! along them, the squash patterns and the histories stepped from them, the crystals ahead of
//! the eye, the triangle gauges across the circles and the fan of light. No drawing.
//!
//! The 600-cell's tetrahedra come out of scipy's 4-D convex hull upstream, so the mesh is read
//! from the oracle's fixture (`fixtures/numga_gravitational_waves.txt`, written by
//! `docs/research/experiments/numga_gravitational_waves.py`): numga's coordinates and
//! tetrahedra as printed, centred and placed here.

// numga's math whole; the picture draws from part of it, and the tests run all of it.
#![cfg_attr(not(test), allow(dead_code))]

use crate::regge::{Lattice, root};
use crate::sphere::{
    Motor, Plane, Point, Rate, Scalar, Step, Tangent, Through, angle, base_point, crossing,
    equator, frame, lift, moving, origin, polar, round_step, step_of,
};
use crate::waves::{Crystal, Locator, Waves, circle_gap};
use gax::Unit;
use gax::field::Field;
use gax::mesh::Topology;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::signal::{linspace, phasor};

pub const N_GUARDRAIL_SIDES: usize = 10;
pub const WAVE_SWING: f64 = 0.12;
/// Three tetrahedral crystals ahead of the eye, with soft, tuned and stiff springs.
pub const CRYSTAL_DISTANCE: f64 = 0.55;
pub const CRYSTAL_SPACING: f64 = 0.26;
pub const CRYSTAL_HALF_SIZE: f64 = 0.05;
pub const TUNINGS: [f64; 3] = [1.0 / 16.0, 1.0, 16.0];
pub const CRITICAL_SHARE: f64 = 1.0 / 3.0;
pub const CRYSTAL_STEP: f64 = 0.01;
pub const N_STEPS_PER_SWING: usize = 40;
pub const N_SETTLING_SWINGS: usize = 8;
pub const N_CIRCLE_SAMPLES: usize = 7;
/// The swing of the circularly polarized quadrupole.
pub const SWING: f64 = 0.085;
pub const QUADRUPOLE_LAGS: [f64; 2] = [0.0, core::f64::consts::FRAC_PI_2];
pub const GAUGE_SHARE: f64 = 0.4;
pub const GAUGE_CRITICAL_SHARE: f64 = 1.0 / 8.0;
pub const N_RAYS: usize = 7;
pub const LIGHT_STEP: f64 = 0.02;
/// The fan's spread, 18 degrees.
pub const LIGHT_SPREAD: f64 = core::f64::consts::PI / 10.0;

/// The light's steps over a quarter of a great circle.
pub fn n_light_steps() -> usize {
    (core::f64::consts::FRAC_PI_2 / LIGHT_STEP) as usize
}

/// The oracle's fixture.
pub fn fixture() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_gravitational_waves.txt"
    )))
}

/// The whole numbers of a fixture's key, in rows of `N`.
pub fn indices<const N: usize>(fixture: &Fixture, key: &str) -> Vec<[usize; N]> {
    fixture
        .rows::<N>(key)
        .map(|row| row.map(|v| v as usize))
        .collect()
}

/// The points of a fixture's key, each written as its readings by the coordinate planes.
pub fn points(fixture: &Fixture, key: &str) -> Field<Point> {
    let rows = fixture.rows::<4>(key);
    rows.map(|[x, y, z, w]| Plane::new(x, y, z, w).hodge())
        .collect()
}

/// The rate `a x∧w + b y∧w + c z∧w`.
fn through_equator(a: f64, b: f64, c: f64) -> Rate {
    Through::new(a, b, c) ^ equator()
}

/// The turn that keeps the 600-cell's vertices off the origin and its antipode.
pub fn cell_placement() -> Motor {
    through_equator(0.21, 0.13, 0.08).exp()
}

/// The eye inside the 600-cell.
pub fn eye() -> Motor {
    through_equator(0.37, 0.11, 0.23).exp()
}

/// An eighth of a turn from `x` to `y`, about `z`.
pub fn eighth() -> Motor {
    let (x, y) = (Through::new(1.0, 0.0, 0.0), Through::new(0.0, 1.0, 0.0));
    (Rate::from(x ^ y) * (-core::f64::consts::FRAC_PI_8)).exp()
}

/// The 600-cell, its first vertex centred at the origin and the whole placed by
/// [`cell_placement`] (numga's `six_hundred_cell`).
pub fn six_hundred_cell(fixture: &Fixture) -> (Topology<4>, Field<Point>) {
    let vertices = points(fixture, "cell_coordinates");
    let centring = frame(vertices.site(0)).inverse();
    let placed = vertices.map(|v| cell_placement() >> (centring >> v));
    let tetrahedra = indices::<4>(fixture, "cell_tetrahedra");
    let topology = Topology::new(placed.len(), &tetrahedra).expect("the 600-cell");
    (topology, placed)
}

/// The irregular triangulation of the three-sphere that numga relaxes from random orbits of
/// the binary icosahedral group, as the oracle printed it.
#[cfg(test)]
pub fn irregular_three_sphere(fixture: &Fixture) -> (Topology<4>, Field<Point>) {
    let vertices = points(fixture, "irregular_vertices");
    let tetrahedra = indices::<4>(fixture, "irregular_tetrahedra");
    let topology = Topology::new(vertices.len(), &tetrahedra).expect("the irregular sphere");
    (topology, vertices)
}

/// The vertex nearest to a place.
pub fn nearest(vertices: &Field<Point>, place: Point) -> usize {
    let cosines = vertices.iter().map(|v| v.metric(place).s());
    let best = cosines
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |best, (v, cosine)| {
            if cosine > best.1 { (v, cosine) } else { best }
        });
    best.0
}

/// The vertex that generates the circle turn: one whose arc from the origin's vertex is a side
/// of a great `n_sides`-gon. Twelve vertices are, alike to rounding, and this is the first of
/// them (numga's `argmin` takes whichever rounding favours).
pub fn circle_target(vertices: &Field<Point>, n_sides: usize) -> usize {
    let cosine = phasor(core::f64::consts::TAU / n_sides as f64).e20();
    let unplacing = cell_placement().inverse();
    let misses: Vec<f64> = vertices
        .iter()
        .map(|v| ((equator() & (unplacing >> v)).s() - cosine).abs())
        .collect();
    let least = misses.iter().copied().fold(f64::INFINITY, f64::min);
    let found = misses.iter().position(|miss| *miss < least + 1e-9);
    found.expect("a vertex")
}

/// The Hopf-circle rotor that carries the 600-cell's vertices onto themselves in as many steps
/// as the great polygon through the origin's vertex and vertex `target` has sides.
pub fn circle_turn(vertices: &Field<Point>, target: usize) -> Motor {
    let unplaced = cell_placement().inverse() >> vertices.site(target);
    cell_placement() * frame(unplaced) * cell_placement().inverse()
}

/// The 600-cell's vertices in disjoint great `n_sides`-gons, the orbits of `turn`: each from
/// its lowest vertex, in the order of those.
pub fn guardrails(vertices: &Field<Point>, turn: Motor, n_sides: usize) -> Vec<Vec<usize>> {
    let following: Vec<usize> = vertices
        .iter()
        .map(|v| nearest(vertices, turn >> v))
        .collect();
    let orbit = |start: usize| -> Vec<usize> {
        let steps = core::iter::successors(Some(start), |v| Some(following[*v]));
        steps.take(n_sides).collect()
    };
    (0..vertices.len())
        .map(orbit)
        .filter(|polygon| polygon.iter().min() == Some(&polygon[0]))
        .collect()
}

/// The decagons projected down `circling` to the base sphere: twelve corners of an icosahedron.
pub fn decagon_bases(vertices: &Field<Point>, rails: &[Vec<usize>], circling: Rate) -> Field<Step> {
    let firsts = rails.iter().map(|rail| vertices.site(rail[0]));
    firsts.map(|v| base_point(v, circling)).collect()
}

/// The quadrupole pattern of squared-length changes that stretches along `stretched` and
/// squeezes along `squeezed`, planes read on the edges' steps in their tails' frames.
pub fn squash(
    topology: &Topology<4>,
    vertices: &Field<Point>,
    stretched: Plane,
    squeezed: Plane,
) -> Field<Scalar> {
    topology
        .simplices(1)
        .map(|edge| {
            let (tail, head) = (vertices.site(edge[0]), vertices.site(edge[1]));
            let step = round_step(tail, head);
            let (along, against) = ((stretched & step).s(), (squeezed & step).s());
            let share = (along * along - against * against) / (polar().of(step) & step).s();
            Scalar::new(2.0 * (head - tail).antinorm_squared() * share)
        })
        .collect()
}

/// The waves stepped from `patterns` with their `lags` of phase, from before the crystals
/// settle to `reach` past one period, and their frequency: the Rayleigh quotient of the
/// stiffness over the masses on the projected patterns (numga's `stepped_history`).
pub fn stepped_history(
    lattice: &Lattice,
    vertices: &Field<Point>,
    patterns: &[Field<Scalar>],
    lags: &[f64],
    swing: f64,
    reach: f64,
) -> (Waves, f64) {
    let patterns: Vec<Field<Scalar>> = patterns.iter().map(|p| lattice.onto_waves.of(p)).collect();
    let over = |response: &crate::regge::Response| -> f64 {
        let pairings = patterns.iter().map(|p| lattice.pairing(p, &response.of(p)));
        pairings.sum()
    };
    let frequency = root(over(&lattice.stiffness) / over(&lattice.masses));
    let period = core::f64::consts::TAU / frequency;
    let step = period / N_STEPS_PER_SWING as f64;
    let first = -((N_SETTLING_SWINGS + 1) as f64) * period - core::f64::consts::PI;
    let n_levels = ((period + reach - first) / step).ceil() as usize + 2;
    let phases = lags.iter().map(|lag| phasor(frequency * first - lag));
    let zero = Field::zeros(lattice.rest.len());
    let (changes, rates) = patterns.iter().zip(phases).fold(
        (zero.clone(), zero),
        |(changes, rates), (pattern, phase)| {
            (
                &changes + &pattern.scaled(swing * phase.e20()),
                &rates + &pattern.scaled(-swing * frequency * phase.e01()),
            )
        },
    );
    let levels = lattice.waves_stepped(&changes, &rates, step, n_levels);
    (
        Waves::new(&lattice.space, vertices, &levels, first, step),
        frequency,
    )
}

/// The slowest wave from one squash, `x` stretched and `y` squeezed, kept until `reach` past
/// one period (numga's `waves` keeps one period: a reach of zero).
pub fn squash_history(lattice: &Lattice, vertices: &Field<Point>, reach: f64) -> (Waves, f64) {
    let (x, y) = (
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 1.0, 0.0, 0.0),
    );
    let pattern = squash(&lattice.space.topology, vertices, x, y);
    stepped_history(lattice, vertices, &[pattern], &[0.0], WAVE_SWING, reach)
}

/// A circularly polarized travelling quadrupole from two squash patterns an eighth of a turn
/// apart, a quarter period apart in phase (numga's `quadrupole_history`).
pub fn quadrupole_history(lattice: &Lattice, vertices: &Field<Point>, reach: f64) -> (Waves, f64) {
    let (x, y) = (
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 1.0, 0.0, 0.0),
    );
    let topology = &lattice.space.topology;
    let patterns = [
        squash(topology, vertices, x, y),
        squash(topology, vertices, eighth() >> x, eighth() >> y),
    ];
    stepped_history(lattice, vertices, &patterns, &QUADRUPOLE_LAGS, SWING, reach)
}

/// The rates that move the origin along the three axes.
fn axis_rates() -> [Rate; 3] {
    [
        Tangent::new(1.0, 0.0, 0.0),
        Tangent::new(0.0, 1.0, 0.0),
        Tangent::new(0.0, 0.0, 1.0),
    ]
    .map(|axis| moving().of(step_of(axis)))
}

/// The frames of three crystals side by side ahead of the eye.
pub fn crystal_places() -> [Motor; 3] {
    let [across, _, ahead] = axis_rates();
    let forward = (ahead * (-CRYSTAL_DISTANCE / 2.0)).exp();
    [-1.0, 0.0, 1.0].map(|k| eye() * forward * (across * (-CRYSTAL_SPACING * k / 2.0)).exp())
}

/// A tetrahedral crystal of four bonded atoms around each frame: alternate corners of a cube.
pub fn crystals(frames: &[Motor]) -> (Topology<4>, Field<Point>) {
    let rates = axis_rates();
    let corners = [
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0],
    ];
    let atoms: Field<Point> = frames
        .iter()
        .flat_map(|frame| {
            corners.map(|[a, b, c]| {
                let rate = rates[0] * a + rates[1] * b + rates[2] * c;
                (*frame * (rate * (-CRYSTAL_HALF_SIZE / 2.0)).exp()) >> origin()
            })
        })
        .collect();
    let cells: Vec<[usize; 4]> = (0..frames.len())
        .map(|k| [4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3])
        .collect();
    (
        Topology::new(atoms.len(), &cells).expect("the crystals"),
        atoms,
    )
}

/// One value per bond, the bonds in as many equal groups as there are values.
fn per_bond(values: [f64; 3], n_bonds: usize) -> Field<Scalar> {
    Field::from_fn(n_bonds, |e| Scalar::new(values[e * 3 / n_bonds]))
}

/// The crystals at rest at `start`, soft, tuned and stiff against the wave's `frequency`
/// (numga's `crystal_states`, which starts them [`N_SETTLING_SWINGS`] before the first time).
pub fn crystal<'a>(
    bonds: &'a Topology<4>,
    atoms: &Field<Point>,
    frequency: f64,
    start: f64,
) -> Crystal<'a, 4> {
    let stiffnesses = TUNINGS.map(|tuning| frequency * frequency / 2.0 * tuning);
    let dampings = stiffnesses.map(|k| CRITICAL_SHARE * root(2.0 * k));
    let rest: Field<Scalar> = bonds
        .simplices(1)
        .map(|b| Scalar::new(round_step(atoms.site(b[0]), atoms.site(b[1])).norm()))
        .collect();
    Crystal {
        bonds,
        stiffness: per_bond(stiffnesses, rest.len()),
        damping: per_bond(dampings, rest.len()),
        circling: None,
        positions: atoms.clone(),
        velocities: Field::zeros(atoms.len()),
        lengths: rest.clone(),
        rest,
        time: start,
    }
}

/// One horizontal triangle of bonded gauge atoms lifted over each of three faces of the
/// icosahedron of `bases`, each face its three corners among the bases (numga takes faces 18,
/// 19 and 13 of scipy's hull of them).
pub fn triangle_gauges(
    bases: &Field<Step>,
    circling: Rate,
    faces: &[[usize; 3]],
) -> (Topology<2>, Field<Point>) {
    let atoms: Field<Point> = faces
        .iter()
        .flat_map(|face| {
            let corners = face.map(|v| bases.site(v));
            let middle = (corners[0] + corners[1] + corners[2]).normalized();
            let lifted = frame(lift(middle, circling));
            corners.map(|corner| {
                let base = (middle + (corner - middle) * GAUGE_SHARE).normalized();
                // Across the Hopf circles a displacement turns by half the base sphere's angle.
                let cosine = polar().of(middle) & base;
                let direction = (base - middle * cosine).normalized();
                let across = moving().of(crossing(middle, direction));
                (lifted * (across * (-angle(middle, base) / 4.0)).exp()) >> origin()
            })
        })
        .collect();
    (Topology::loops(&vec![3; faces.len()]), atoms)
}

/// The gauges at rest at `start`, moving across the Hopf circles of `circling`: the crystals'
/// tunings of the stiffness that puts a triangle's shear mode at the wave's `frequency` (unit
/// masses on an equilateral triangle shear at a squared frequency of three halves the bond
/// stiffness), each damped at [`GAUGE_CRITICAL_SHARE`] of critical.
pub fn gauges<'a>(
    bonds: &'a Topology<2>,
    atoms: &Field<Point>,
    circling: Rate,
    frequency: f64,
    start: f64,
) -> Crystal<'a, 2> {
    let shears = TUNINGS.map(|tuning| root(tuning) * frequency);
    let rest: Field<Scalar> = bonds
        .simplices(1)
        .map(|b| {
            let (gap, tail_fibre) = circle_gap(atoms.site(b[0]), atoms.site(b[1]), circling);
            Scalar::new((gap - tail_fibre * (polar().of(tail_fibre) & gap)).norm())
        })
        .collect();
    Crystal {
        bonds,
        stiffness: per_bond(shears.map(|w| 2.0 / 3.0 * w * w), rest.len()),
        damping: per_bond(
            shears.map(|w| 2.0 / 3.0 * (2.0 * GAUGE_CRITICAL_SHARE * w)),
            rest.len(),
        ),
        circling: Some(circling),
        positions: atoms.clone(),
        velocities: Field::zeros(atoms.len()),
        lengths: rest.clone(),
        rest,
        time: start,
    }
}

/// A fan of horizontal rays from the fibre over `z` toward `y`: each ray's start and heading.
pub fn light_fan(circling: Rate) -> Vec<(Point, Step)> {
    let source = step_of(Tangent::new(0.0, 0.0, 1.0));
    let target = step_of(Tangent::new(0.0, 1.0, 0.0));
    let start = lift(source, circling);
    let aim = (target - source * (polar().of(source) & target)).normalized();
    let (x, y) = (Through::new(1.0, 0.0, 0.0), Through::new(0.0, 1.0, 0.0));
    linspace(-LIGHT_SPREAD / 2.0, LIGHT_SPREAD / 2.0, N_RAYS)
        .into_iter()
        .map(|spread| {
            let fan: Motor = (Rate::from(x ^ y) * (-spread / 2.0)).exp();
            (
                start,
                crossing(source, (fan >> aim).cast::<Step>()).normalized(),
            )
        })
        .collect()
}

/// The locator of a lattice's tetrahedra.
pub fn locator(lattice: &Lattice) -> Locator {
    Locator::new(&lattice.space)
}

/// The identity motor.
pub fn identity() -> Motor {
    Unit::identity()
}
