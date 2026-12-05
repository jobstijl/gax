//! The tests: numga's three checks of the wave physics (`scenarios.main()`), the CPU forms of
//! its three tests of the shaders' physics (camera, aberration, retarded crystals; its fourth
//! counts a page's storage buffers), numga's own numbers on its own mesh entry by entry (the
//! fixture `fixtures/numga_gravitational_waves.txt`), and the physics that upstream has only
//! as shader code, each as a statement that can fail.

use crate::regge::{
    Lattice, Space, angle_changes, dihedral_angles, gravitational_waves, squared_chords,
};
use crate::scenes::*;
use crate::sphere::*;
use crate::walk::{
    Camera, Controls, Kept, Leg, N_ROLLS, ROUND_REACH, Ring, Tet, WAVE_STEP, ball_facing,
    ball_share, camera_step, rod_share, round_leg, seen, sight, sight_line, tets, wave_leg,
};
use crate::waves::{
    Local, Locator, QUADRUPOLE_FREQUENCY_SQUARED, Quadrupole, Still, Wavefield, Waves, light,
    quadrupole_pattern, stretch,
};
use core::f64::consts::{PI, TAU};
use gax::field::Field;
use gax::mesh::Topology;
use gax::{ApproxEq, Unit};
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::shared::simplicial::icosphere;
use gax_numga_examples::testing::larger;

// --- readings, as the fixture's script takes them --------------------------------------------

/// The steps at the origin dual to `x`, `y` and `z`.
fn steps() -> [Step; 3] {
    [
        Tangent::new(1.0, 0.0, 0.0),
        Tangent::new(0.0, 1.0, 0.0),
        Tangent::new(0.0, 0.0, 1.0),
    ]
    .map(step_of)
}

/// A point by the four coordinate planes.
fn by_planes(p: Point) -> [f64; 4] {
    [
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 1.0, 0.0, 0.0),
        Plane::new(0.0, 0.0, 1.0, 0.0),
        Plane::new(0.0, 0.0, 0.0, 1.0),
    ]
    .map(|plane| (plane & p).s())
}

/// A rate by its metric with `y∧z, z∧x, x∧y, x∧w, y∧w, z∧w`.
fn by_blades(rate: Rate) -> [f64; 6] {
    let axis =
        |k: usize| -> Plane { Plane::from_coeffs(core::array::from_fn(|i| f64::from(i == k))) };
    [(1, 2), (2, 0), (0, 1), (0, 3), (1, 3), (2, 3)]
        .map(|(a, b)| rate.metric(axis(a) ^ axis(b)).s())
}

/// An amount in units of the dual of the scalar one.
fn in_amounts(a: Amount) -> f64 {
    (Scalar::new(1.0) & a).s()
}

/// A strain: row `i`, column `j` is `strain(step_j) & step_i`.
fn strain_numbers(strain: Strain) -> impl Iterator<Item = f64> {
    let rows = steps().map(|read| steps().map(|step| (strain.of(step) & read).s()));
    rows.into_iter().flatten()
}

/// A stretch of steps: the image of each step, as a point.
fn stretch_numbers(stretch: Stretching) -> impl Iterator<Item = f64> {
    let images = steps().map(|step| by_planes(stretch.of(step).into()));
    images.into_iter().flatten()
}

/// A connection: the image of each step, as a rate.
fn rolling_numbers(rolling: Rolling) -> impl Iterator<Item = f64> {
    let images = steps().map(|step| by_blades(rolling.of(step)));
    images.into_iter().flatten()
}

/// The largest difference between numbers and the fixture's under `key`.
#[track_caller]
fn miss(fixture: &Fixture, key: &str, values: impl IntoIterator<Item = f64>) -> f64 {
    let (values, expected): (Vec<f64>, _) = (values.into_iter().collect(), fixture.numbers(key));
    assert_eq!(values.len(), expected.len(), "`{key}`");
    let differences = values.iter().zip(expected).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, larger)
}

/// The same for points.
#[track_caller]
fn points_miss(fixture: &Fixture, key: &str, places: impl IntoIterator<Item = Point>) -> f64 {
    miss(fixture, key, places.into_iter().flat_map(by_planes))
}

// --- the scenes the tests share ----------------------------------------------------------------

/// The 600-cell with its lattice, its locator and the walk's table.
struct Cell {
    fixture: Fixture,
    topology: Topology<4>,
    vertices: Field<Point>,
    lattice: Lattice,
    locator: Locator,
    tets: Vec<Tet>,
}

fn cell() -> Cell {
    let fixture = fixture();
    let (topology, vertices) = six_hundred_cell(&fixture);
    let lattice = gravitational_waves(&topology, &vertices);
    Cell {
        locator: locator(&lattice),
        tets: tets(&topology, &vertices, &lattice.space.gradients),
        fixture,
        topology,
        vertices,
        lattice,
    }
}

impl Cell {
    /// The quadrupole's history at numga's size, and its frequency.
    fn quadrupole(&self) -> (Waves, f64) {
        let reach = n_light_steps() as f64 * LIGHT_STEP;
        quadrupole_history(&self.lattice, &self.vertices, reach)
    }

    /// The Hopf turn through the vertex that numga's `argmin` took, and its rate.
    fn circling(&self) -> (Motor, Rate) {
        let target = self.fixture.numbers("circle_target")[0] as usize;
        let turn = circle_turn(&self.vertices, target);
        (turn, turn.log())
    }

    /// A camera at rest at numga's eye.
    fn camera(&self) -> Camera {
        let motor = eye();
        Camera {
            motor,
            speed: 0.0,
            clock: 0.0,
            tet: self.locator.tet(motor >> origin()),
        }
    }
}

// --- conventions and the mesh ------------------------------------------------------------------

/// The algebra's readings are numga's: the origin, the sign of a point's dual on the point
/// itself, the maps of the origin's tangent space, and the left-isoclinic frame.
#[test]
fn conventions_match_numga() {
    let fixture = fixture();
    assert_eq!(by_planes(origin()), fixture.numbers("origin"));
    let axes = [
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 1.0, 0.0, 0.0),
        Plane::new(0.0, 0.0, 1.0, 0.0),
        Plane::new(0.0, 0.0, 0.0, 1.0),
    ];
    let duals = axes.map(|plane| (plane.hodge().hodge() & plane.hodge()).s());
    assert_eq!(miss(&fixture, "point_duals", duals), 0.0);
    assert_eq!(miss(&fixture, "moving", rolling_numbers(moving())), 0.0);
    assert_eq!(miss(&fixture, "turning", rolling_numbers(turning())), 0.0);
    let through = [
        Through::new(1.0, 0.0, 0.0),
        Through::new(0.0, 1.0, 0.0),
        Through::new(0.0, 0.0, 1.0),
    ];
    let translated = through.map(|plane| translating().of(plane).into());
    assert_eq!(points_miss(&fixture, "translating", translated), 0.0);
    // The step of the origin across a plane through it is the plane's dual.
    for plane in through {
        assert_eq!(
            Point::from(translating().of(plane)),
            Plane::from(plane).hodge()
        );
    }
    let sample = points(&fixture, "frame_sample").site(0);
    let images = axes.map(|plane| frame(sample) >> plane.hodge());
    assert!(points_miss(&fixture, "frame_images", images) < 1e-15);
    // The frame carries the origin to its place.
    assert!((frame(sample) >> origin()).max_abs_diff(&sample) < 1e-15);
}

/// The mesh read from the oracle is the 600-cell, by what does not depend on any numbering:
/// 120 vertices on the unit sphere, 720 edges of one length (a chord of 36 degrees), 1200
/// triangles and 600 tetrahedra, five tetrahedra around every edge and twenty at every vertex,
/// closed. gax numbers its edges as numga does, and the walk's table of neighbours is numga's.
#[test]
fn the_fixture_s_mesh_is_the_600_cell() {
    let cell = cell();
    let (topology, vertices, fixture) = (&cell.topology, &cell.vertices, &cell.fixture);
    let counts = [0, 1, 2, 3].map(|k| topology.len(k));
    assert_eq!(counts, [120, 720, 1200, 600]);
    assert_eq!(topology.euler_characteristic(), 0);
    assert!(topology.is_pseudomanifold() && topology.boundary().is_empty());
    assert!(topology.coface_counts(2).iter().all(|n| *n == 2));
    let mut around = vec![0; 720];
    for t in 0..600 {
        for &e in topology.incidence(3, 1).sites_of(t) {
            around[e] += 1;
        }
    }
    assert!(around.iter().all(|n| *n == 5));
    assert!(vertices.iter().all(|v| (v.norm() - 1.0).abs() < 1e-15));
    // The squared chord of an arc of 36 degrees: (3 − √5) / 2, the golden ratio's inverse squared.
    let chord = 1.0 / (gax_numga_examples::measure::GOLDEN * gax_numga_examples::measure::GOLDEN);
    let chord_miss = cell
        .lattice
        .rest
        .iter()
        .map(|l| (l.s() - chord).abs())
        .fold(0.0, larger);
    // numga's coordinates are products of the group's generators: good to 1e-13.
    assert!(chord_miss < 1e-12, "{chord_miss:e}");
    assert!(miss(fixture, "rest", cell.lattice.rest.iter().map(|l| l.s())) < 1e-14);
    // numga's centring and placement, and its numbering of the edges.
    assert!(points_miss(fixture, "cell_vertices", vertices.iter()) < 1e-15);
    let edges: Vec<[usize; 2]> = topology.simplices(1).map(|e| [e[0], e[1]]).collect();
    assert_eq!(edges, indices::<2>(fixture, "cell_edges"));
    let neighbours: Vec<[usize; 4]> = cell.tets.iter().map(|t| t.neighbours).collect();
    let entries: Vec<[usize; 4]> = cell.tets.iter().map(|t| t.entries).collect();
    assert_eq!(neighbours, indices::<4>(fixture, "cell_neighbours"));
    assert_eq!(entries, indices::<4>(fixture, "cell_entries"));
}

// --- the lattice -------------------------------------------------------------------------------

/// numga's numbers on the 600-cell: the simplex gradients, the flat volumes, the stiffness and
/// the masses applied to the squash pattern, the pattern projected onto the waves, and the
/// deficits and the action's slopes at lengths stretched off the round sphere.
#[test]
fn the_lattice_s_geometry_is_numga_s() {
    let cell = cell();
    let (fixture, lattice, space) = (&cell.fixture, &cell.lattice, &cell.lattice.space);
    let axes = steps().map(Point::from).into_iter().chain([origin()]);
    let dual_points: Vec<Point> = axes.collect();
    let gradients = space.gradients[0].into_iter().flat_map(|g| {
        dual_points
            .iter()
            .map(move |p| (g & *p).s())
            .collect::<Vec<_>>()
    });
    assert!(miss(fixture, "gradients_0", gradients) < 1e-13);
    let volumes = space.volumes(&lattice.rest);
    assert!(miss(fixture, "volumes", volumes.iter().map(|v| v.s())) < 1e-15);
    let (x, y) = (
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 1.0, 0.0, 0.0),
    );
    let pattern = squash(&cell.topology, &cell.vertices, x, y);
    assert!(miss(fixture, "squash", pattern.iter().map(|c| c.s())) < 1e-14);
    let restoring = lattice.stiffness.of(&pattern);
    assert!(
        miss(
            fixture,
            "stiffness_squash",
            restoring.iter().map(in_amounts)
        ) < 1e-12
    );
    let carried = lattice.masses.of(&pattern);
    assert!(miss(fixture, "masses_squash", carried.iter().map(in_amounts)) < 1e-14);
    // The projection solves an operator that is singular but for a share of 1e-10 on its
    // diagonal: the solution's part along the rigid motions depends on the solver at that
    // scale, and what is left of the pattern on it only through rounding.
    // numga's number is the largest coupling of the settled operator: within the share.
    let scale = (
        lattice.onto_waves.scale,
        fixture.numbers("reach_largest")[0],
    );
    assert!(
        (scale.0 - scale.1).abs() < 2.0 * crate::regge::SETTLING * scale.0,
        "{scale:?}"
    );
    let projected = lattice.onto_waves.of(&pattern);
    let projection_miss = miss(fixture, "projected_squash", projected.iter().map(|c| c.s()));
    assert!(projection_miss < 1e-9, "{projection_miss:e}");
    let stretched = &lattice.rest + &pattern.scaled(0.05);
    let dynamics = space.dynamics(&stretched);
    assert!(
        miss(
            fixture,
            "stretched_deficits",
            dynamics.deficits.iter().map(|d| d.s())
        ) < 1e-13
    );
    assert!(
        miss(
            fixture,
            "stretched_slopes",
            dynamics.slopes.iter().map(in_amounts)
        ) < 1e-13
    );
}

/// The stiffness is a derivative taken by hand: jets through the cone metric's inverse and the
/// angle give the same six by six changes of the dihedral angles with the squared lengths, on
/// every tetrahedron; and assembled, it is the change of the action's slopes with the lengths
/// at the round sphere, against a central difference.
#[test]
fn the_stiffness_is_the_derivative_of_the_angles() {
    let cell = cell();
    let (lattice, space) = (&cell.lattice, &cell.lattice.space);
    let edges = cell.topology.incidence(3, 1);
    let mut worst = 0.0;
    for t in 0..cell.topology.len(3) {
        let rest: [f64; 6] = core::array::from_fn(|k| lattice.rest.site(edges.site(t, k)).s());
        let (gradients, radial, basis) =
            (&space.gradients[t], space.radial[t], &space.cone_basis[t]);
        let (angles, by_jets) =
            gax::jet::jacobian_array(|l| dihedral_angles(gradients, radial, basis, l), rest);
        // Five tetrahedra meet at every edge of the 600-cell: a fifth of a turn each.
        assert!(angles.iter().all(|a| (a - TAU / 5.0).abs() < 1e-13));
        let by_hand = angle_changes(gradients, space.cone(t, &lattice.rest));
        for k in 0..6 {
            for l in 0..6 {
                worst = larger(worst, (by_jets[k][l] - by_hand[k][l]).abs());
            }
        }
    }
    assert!(worst < 1e-12, "{worst:e}");
    let (x, y) = (
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 1.0, 0.0, 0.0),
    );
    let pattern = squash(&cell.topology, &cell.vertices, x, y);
    let h = 1e-5;
    let slopes = |sign: f64| {
        space
            .dynamics(&(&lattice.rest + &pattern.scaled(sign * h)))
            .slopes
    };
    let (ahead, behind) = (slopes(1.0), slopes(-1.0));
    let differences = ahead.zip_with(&behind, |a, b| (a - b) * (0.5 / h));
    let assembled = lattice.stiffness.of(&pattern);
    let worst = differences
        .iter()
        .zip(assembled.iter())
        .map(|(a, b)| (in_amounts(a) - in_amounts(b)).abs())
        .fold(0.0, larger);
    // The difference's own error is of the order h² times the third derivative.
    assert!(worst < 1e-8, "{worst:e}");
}

/// numga's first check: the lattice's squared frequency of the quadrupole lies between 7.5 and
/// 8, the continuum's value. It is numga's number, and so are the histories' first times,
/// steps and counts of levels.
#[test]
fn the_quadrupole_s_frequency_lies_under_the_continuum_s() {
    let cell = cell();
    let (quadrupole, frequency) = cell.quadrupole();
    assert!(7.5 < frequency * frequency && frequency * frequency < QUADRUPOLE_FREQUENCY_SQUARED);
    let (squashed, squash_frequency) = squash_history(&cell.lattice, &cell.vertices, 0.0);
    let squared = [squash_frequency * squash_frequency, frequency * frequency];
    assert!(miss(&cell.fixture, "frequency_squared", squared) < 1e-12);
    let history = [&squashed, &quadrupole]
        .map(|w| [w.first_time, w.level_step, w.strains.len() as f64])
        .into_iter()
        .flatten();
    assert!(miss(&cell.fixture, "history", history) < 1e-12);
}

/// The leapfrog and the strain field, forty levels on: the squared lengths' changes and their
/// rates, the vertex strains, their rates and traces, and the tetrahedra's curl turns are
/// numga's.
#[test]
fn the_history_is_numga_s() {
    let cell = cell();
    let (fixture, lattice) = (&cell.fixture, &cell.lattice);
    let (x, y) = (
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 1.0, 0.0, 0.0),
    );
    let pattern = lattice
        .onto_waves
        .of(&squash(&cell.topology, &cell.vertices, x, y));
    let (waves, frequency) = squash_history(lattice, &cell.vertices, 0.0);
    let phase = gax_numga_examples::signal::phasor(frequency * waves.first_time);
    let levels = lattice.waves_stepped(
        &pattern.scaled(WAVE_SWING * phase.e20()),
        &pattern.scaled(-WAVE_SWING * frequency * phase.e01()),
        waves.level_step,
        41,
    );
    let (changes, rates) = &levels[40];
    let changes_miss = miss(fixture, "level_40_changes", changes.iter().map(|c| c.s()));
    let rates_miss = miss(fixture, "level_40_rates", rates.iter().map(|c| c.s()));
    assert!(
        changes_miss < 1e-10 && rates_miss < 1e-10,
        "{changes_miss:e} {rates_miss:e}"
    );
    let strains = waves.strains[40].iter().flat_map(strain_numbers);
    let strains_miss = miss(fixture, "strains_40", strains);
    let strain_rates = waves.strain_rates[40].iter().flat_map(strain_numbers);
    let strain_rates_miss = miss(fixture, "strain_rates_40", strain_rates);
    let traces_miss = miss(fixture, "traces_40", waves.traces[40].iter().map(|t| t.s()));
    let turns = waves.turns[40].iter().take(40).flat_map(rolling_numbers);
    let turns_miss = miss(fixture, "turns_40", turns);
    assert!(
        strains_miss < 1e-10
            && strain_rates_miss < 1e-10
            && traces_miss < 1e-10
            && turns_miss < 1e-10,
        "{strains_miss:e} {strain_rates_miss:e} {traces_miss:e} {turns_miss:e}"
    );
}

/// The wave at six places between the stored levels: the brute-force locator finds numga's
/// tetrahedra, and the connection, the stretch and the squeeze there are numga's.
#[test]
fn the_fields_at_places_are_numga_s() {
    let cell = cell();
    let fixture = &cell.fixture;
    let (quadrupole, _) = cell.quadrupole();
    let places = points(fixture, "places");
    let found: Vec<usize> = places.iter().map(|p| cell.locator.tet(p)).collect();
    let expected: Vec<usize> = indices::<1>(fixture, "places_tetrahedra")
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(found, expected);
    let time = fixture.numbers("at_time")[0];
    let locals: Vec<Local> = places
        .iter()
        .zip(&found)
        .map(|(p, t)| quadrupole.local(*t, p, time))
        .collect();
    let connection = locals.iter().flat_map(|l| rolling_numbers(l.connection()));
    let connection_miss = miss(fixture, "at_connection", connection);
    let stretches = locals.iter().flat_map(|l| stretch_numbers(l.stretch()));
    let stretch_miss = miss(fixture, "at_stretch", stretches);
    let squeezes = locals.iter().flat_map(|l| stretch_numbers(l.squeeze()));
    let squeeze_miss = miss(fixture, "at_squeeze", squeezes);
    assert!(
        connection_miss < 1e-10 && stretch_miss < 1e-10 && squeeze_miss < 1e-10,
        "{connection_miss:e} {stretch_miss:e} {squeeze_miss:e}"
    );
}

/// numga's second check: the round sphere's own chords leave no deficit on an irregular
/// triangulation, numga's of 720 vertices and 4200 tetrahedra as the oracle relaxed it (its
/// relaxation runs a 4-D convex hull per step from seeds of numpy's stream: the mesh is read
/// from the fixture). The same holds for the 600-cell with every vertex pushed along the
/// sphere by a tenth of an edge, in directions of this crate's stream.
#[test]
fn round_chords_leave_no_deficit_on_an_irregular_triangulation() {
    let fixture = fixture();
    let (topology, vertices) = irregular_three_sphere(&fixture);
    assert_eq!([0, 3].map(|k| topology.len(k)), [720, 4200]);
    let deficits = |topology: &Topology<4>, vertices: &Field<Point>| {
        let dynamics = Space::new(topology, vertices).dynamics(&squared_chords(topology, vertices));
        dynamics
            .deficits
            .iter()
            .map(|d| d.s().abs())
            .fold(0.0, larger)
    };
    assert!(deficits(&topology, &vertices) < 1e-12);
    // The edges are not of one length: this triangulation is irregular.
    let chords = squared_chords(&topology, &vertices);
    let (shortest, longest) = chords.iter().fold((f64::INFINITY, 0.0), |(lo, hi), c| {
        (f64::min(lo, c.s()), f64::max(hi, c.s()))
    });
    assert!(longest > 2.0 * shortest);
    let (topology, vertices) = six_hundred_cell(&fixture);
    let mut rng = rng(7);
    let pushed = vertices.map(|v| rolled(v, rng.direction::<Step>(), 0.06));
    assert!(deficits(&topology, &pushed) < 1e-12);
    // And off the round sphere there are deficits: the check can fail.
    let stretched = squared_chords(&topology, &pushed).map(|l| l * 1.01);
    let dynamics = Space::new(&topology, &pushed).dynamics(&stretched);
    let off = dynamics.deficits.iter().map(|d| d.s().abs());
    let (least, most) = off.fold((f64::INFINITY, 0.0), |(lo, hi), d| {
        (f64::min(lo, d), f64::max(hi, d))
    });
    assert!(least > 5e-4 && most < 5e-3, "{least:e} {most:e}");
}

// --- Hopf circles, light and masses ------------------------------------------------------------

/// The Hopf turn along the decagons: numga's `argmin` took one of twelve vertices that are
/// alike to rounding, and the port's rule takes another of them; through numga's, the turn's
/// rate, the twelve decagons, their base points, the lifts and a circle's samples are numga's.
#[test]
fn the_decagons_and_their_circles_are_numga_s() {
    let cell = cell();
    let (fixture, vertices) = (&cell.fixture, &cell.vertices);
    let target = fixture.numbers("circle_target")[0] as usize;
    let unplacing = cell_placement().inverse();
    let reading = |v: usize| (equator() & (unplacing >> vertices.site(v))).s();
    let own = circle_target(vertices, N_GUARDRAIL_SIDES);
    assert!((reading(target) - reading(own)).abs() < 1e-14);
    assert!((reading(own) - gax_numga_examples::measure::GOLDEN / 2.0).abs() < 1e-14);
    let (turn, circling) = cell.circling();
    assert!(miss(fixture, "circling", by_blades(circling)) < 1e-14);
    // Ten steps of the turn close: it carries every vertex round its decagon.
    let round = (0..N_GUARDRAIL_SIDES).fold(vertices.site(5), |v, _| turn >> v);
    assert!(
        round.max_abs_diff(&vertices.site(5)) < 1e-12,
        "{:e}",
        round.max_abs_diff(&vertices.site(5))
    );
    let rails = guardrails(vertices, turn, N_GUARDRAIL_SIDES);
    let listed: Vec<usize> = rails.iter().flatten().copied().collect();
    let expected: Vec<usize> = indices::<1>(fixture, "guardrails")
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(listed, expected);
    let bases = decagon_bases(vertices, &rails, circling);
    assert!(points_miss(fixture, "bases", bases.iter().map(Point::from)) < 1e-13);
    // The base point is the same all along a circle.
    for rail in &rails {
        let along = rail.iter().map(|v| base_point(vertices.site(*v), circling));
        let first = base_point(vertices.site(rail[0]), circling);
        assert!(along.map(|b| b.max_abs_diff(&first)).fold(0.0, larger) < 1e-13);
    }
    let lifts = bases.iter().map(|b| lift(b, circling));
    assert!(points_miss(fixture, "lifts", lifts) < 1e-13);
    // A lift lies on its base's fibre.
    for base in bases.iter() {
        assert!(base_point(lift(base, circling), circling).max_abs_diff(&base) < 1e-13);
    }
    let third = bases
        .iter()
        .map(|b| round_circle(b, turn, N_GUARDRAIL_SIDES, 7)[3]);
    let circles_miss = points_miss(fixture, "circles_3", third);
    // The rate of the turn carries the 1e-13 of the coordinates of numga, thirty sevenths of it.
    assert!(circles_miss < 1e-12, "{circles_miss:e}");
}

/// numga's third check: the stretch along a base direction read at one point of a Hopf circle
/// equals its average over seven, within 1e-6 of the largest, on the 642 points of the base
/// sphere (the crate's icosphere; numga's is another subdivision, and the check compares two
/// readings on the same points). On the twelve decagon bases the stretches are numga's.
#[test]
fn the_stretch_is_the_same_all_along_a_hopf_circle() {
    let cell = cell();
    let (quadrupole, _) = cell.quadrupole();
    let (turn, circling) = cell.circling();
    let read = |base: Step, n_samples: usize| {
        let n_turns = N_GUARDRAIL_SIDES;
        stretch(
            &quadrupole,
            &cell.locator,
            base,
            base,
            turn,
            n_turns,
            n_samples,
            0.0,
        )
    };
    let rails = guardrails(&cell.vertices, turn, N_GUARDRAIL_SIDES);
    let bases = decagon_bases(&cell.vertices, &rails, circling);
    for n_samples in [1, N_CIRCLE_SAMPLES] {
        let stretches = bases.iter().map(|b| read(b, n_samples));
        let stretch_miss = miss(&cell.fixture, &format!("stretches_{n_samples}"), stretches);
        assert!(stretch_miss < 1e-10, "{stretch_miss:e}");
    }
    let (_, sphere) = icosphere(3);
    assert_eq!(sphere.len(), 642);
    let readings: Vec<(f64, f64)> = sphere
        .iter()
        .map(step_of)
        .map(|base| (read(base, 1), read(base, N_CIRCLE_SAMPLES)))
        .collect();
    let largest = readings.iter().map(|r| r.1.abs()).fold(0.0, larger);
    let worst = readings.iter().map(|r| (r.0 - r.1).abs()).fold(0.0, larger);
    assert!(
        largest > 0.05 && worst < 1e-6 * largest,
        "{worst:e} of {largest:e}"
    );
}

/// Light through the quadrupole's history, numga's fan of seven rays over a quarter of a great
/// circle: the places after ten steps and at the end are numga's.
#[test]
fn light_s_paths_are_numga_s() {
    let cell = cell();
    let fixture = &cell.fixture;
    let (quadrupole, _) = cell.quadrupole();
    let (_, circling) = cell.circling();
    let fan = light_fan(circling);
    assert!(points_miss(fixture, "light_starts", fan.iter().map(|ray| ray.0)) < 1e-13);
    assert!(
        points_miss(
            fixture,
            "light_headings",
            fan.iter().map(|ray| ray.1.into())
        ) < 1e-13
    );
    let paths: Vec<Vec<Point>> = fan
        .iter()
        .map(|&(start, heading)| {
            light(
                &cell.locator,
                &quadrupole,
                start,
                heading,
                0.0,
                LIGHT_STEP,
                n_light_steps(),
            )
        })
        .collect();
    assert_eq!(n_light_steps(), 78);
    let early_miss = points_miss(fixture, "light_10", paths.iter().map(|p| p[9]));
    let end_miss = points_miss(fixture, "light_end", paths.iter().map(|p| p[77]));
    assert!(
        early_miss < 1e-10 && end_miss < 1e-10,
        "{early_miss:e} {end_miss:e}"
    );
}

/// numga's three crystals ahead of the eye, stepped through the squash wave from rest half a
/// unit of time before, read at two times: the atoms, the bonds and their rest lengths, the
/// positions and the bonds' strains are numga's.
#[test]
fn the_crystals_states_are_numga_s() {
    let cell = cell();
    let fixture = &cell.fixture;
    let (waves, frequency) = squash_history(&cell.lattice, &cell.vertices, 0.0);
    let (bonds, atoms) = crystals(&crystal_places());
    let listed: Vec<[usize; 2]> = bonds.simplices(1).map(|b| [b[0], b[1]]).collect();
    assert_eq!(listed, indices::<2>(fixture, "crystal_bonds"));
    assert!(points_miss(fixture, "crystal_atoms", atoms.iter()) < 1e-14);
    let [settle, first, second] = fixture.numbers("crystal_run") else {
        panic!("the run's times");
    };
    let mut crystal = crystal(&bonds, &atoms, frequency, first - settle);
    assert!(miss(fixture, "crystal_rest", crystal.rest.iter().map(|l| l.s())) < 1e-14);
    let states = crystal.states(&cell.locator, &waves, CRYSTAL_STEP, &[*first, *second]);
    for (k, (positions, strains)) in states.iter().enumerate() {
        let positions_miss =
            points_miss(fixture, &format!("crystal_positions_{k}"), positions.iter());
        let strains = strains.iter().map(|s| s.s());
        let strains_miss = miss(fixture, &format!("crystal_strains_{k}"), strains);
        assert!(
            positions_miss < 1e-10 && strains_miss < 1e-9,
            "{positions_miss:e} {strains_miss:e}"
        );
    }
    // The wave strains the bonds: the tuned crystal's by percents.
    assert!(states[0].1.iter().map(|s| s.s().abs()).fold(0.0, larger) > 0.01);
}

/// numga's three triangle gauges, which move only across the Hopf circles, in the quadrupole:
/// the atoms lifted over three faces of the bases' icosahedron (numga's faces 18, 19 and 13 of
/// scipy's hull, read from the fixture as their corners), the bonds' gaps between the atoms'
/// circles, and the states at two times are numga's.
#[test]
fn the_gauges_states_are_numga_s() {
    let cell = cell();
    let fixture = &cell.fixture;
    let (quadrupole, frequency) = cell.quadrupole();
    let (turn, circling) = cell.circling();
    let rails = guardrails(&cell.vertices, turn, N_GUARDRAIL_SIDES);
    let bases = decagon_bases(&cell.vertices, &rails, circling);
    let faces = indices::<3>(fixture, "gauge_corners");
    let (bonds, atoms) = triangle_gauges(&bases, circling, &faces);
    let listed: Vec<[usize; 2]> = bonds.simplices(1).map(|b| [b[0], b[1]]).collect();
    assert_eq!(listed, indices::<2>(fixture, "gauge_bonds"));
    assert!(points_miss(fixture, "gauge_atoms", atoms.iter()) < 1e-13);
    let gaps = listed
        .iter()
        .map(|b| crate::waves::circle_gap(atoms.site(b[0]), atoms.site(b[1]), circling).0);
    assert!(points_miss(fixture, "gauge_gaps", gaps.map(Point::from)) < 1e-13);
    let [settle, first, second] = fixture.numbers("crystal_run") else {
        panic!("the run's times");
    };
    let mut gauges = gauges(&bonds, &atoms, circling, frequency, first - settle);
    let states = gauges.states(&cell.locator, &quadrupole, CRYSTAL_STEP, &[*first, *second]);
    for (k, (positions, strains)) in states.iter().enumerate() {
        let positions_miss =
            points_miss(fixture, &format!("gauge_positions_{k}"), positions.iter());
        let strains = strains.iter().map(|s| s.s());
        let strains_miss = miss(fixture, &format!("gauge_strains_{k}"), strains);
        assert!(
            positions_miss < 1e-10 && strains_miss < 1e-9,
            "{positions_miss:e} {strains_miss:e}"
        );
    }
}

// --- the physics that upstream has only in its shaders ----------------------------------------

/// The lattice's slowest wave is the continuum's quadrupole, which the shaders use in closed
/// form: at the history's first level the vertex strains are the pattern `x x − y y` at twice
/// the swing times the phase's cosine, within the lattice's coarseness (36 degrees to an
/// edge), and its squared frequency is within 2% of 8.
#[test]
fn the_lattice_s_wave_is_the_exact_quadrupole() {
    let cell = cell();
    let (waves, frequency) = squash_history(&cell.lattice, &cell.vertices, 0.0);
    assert!((frequency * frequency / QUADRUPOLE_FREQUENCY_SQUARED - 1.0).abs() < 0.02);
    let phase = gax_numga_examples::signal::phasor(frequency * waves.first_time);
    let exact = quadrupole_pattern() * (2.0 * WAVE_SWING * phase.e20());
    let size = exact.max_abs_diff(&gax::kind::zero());
    let worst = waves.strains[0]
        .iter()
        .map(|s| s.max_abs_diff(&exact))
        .fold(0.0, larger);
    assert!(worst < 0.12 * size, "{worst:e} of {size:e}");
    // The closed form at the same phase.
    let closed = Quadrupole { swing: WAVE_SWING };
    let local = closed.local(0, origin(), 0.3);
    let angle = crate::regge::root(QUADRUPOLE_FREQUENCY_SQUARED) * 0.3;
    let expected =
        quadrupole_pattern() * (2.0 * WAVE_SWING * gax_numga_examples::signal::phasor(angle).e20());
    assert!(local.strain.max_abs_diff(&expected) < 1e-15);
    // Its rate is the strain's derivative in time.
    let h = 1e-6;
    let difference = (closed.local(0, origin(), 0.3 + h).strain
        - closed.local(0, origin(), 0.3 - h).strain)
        * (0.5 / h);
    assert!(local.strain_rate.max_abs_diff(&difference) < 1e-9);
}

/// The legs of a sight line on the round sphere, each with the tetrahedron it crosses and the
/// arc before it.
fn round_walk(cell: &Cell, place: Point, heading: Step, reach: f64) -> Vec<(usize, f64, Leg)> {
    let tet = cell.locator.tet(place);
    sight_line(place, heading, tet, reach, |p, h, t, e, _| {
        round_leg(&cell.tets, p, h, t, e)
    })
    .collect()
}

/// A sight line on the round sphere leaves each tetrahedron where it should: its legs lie on
/// the great circle from the eye along its heading, end to start; each stays inside the
/// tetrahedron it crosses and ends on the facet shared with the next, the one that the
/// convex-hull locator finds just past the end; no leg is longer than the reach; and after a
/// whole turn the line is back at the eye, in the eye's tetrahedron.
#[test]
fn a_round_sight_line_is_a_great_circle_through_the_tetrahedra() {
    let cell = cell();
    let place = eye() >> origin();
    for direction in [Tangent::new(0.3, -0.5, 0.8), Tangent::new(-0.9, 0.2, 0.1)] {
        let heading = step_of(direction).normalized();
        let legs = round_walk(&cell, place, heading, TAU);
        assert!(legs.len() > 30);
        for (tet, travelled, leg) in &legs {
            // A share is a share of the chart's straight segment, which the circle projects to.
            let on_circle = |share: f64| rolled(place, heading, travelled + share * leg.length);
            for share in [0.0, 0.3, 1.0] {
                let along = arc(leg.at(0.0), leg.at(share));
                let on_the_way = rolled(place, heading, travelled + along);
                assert!(leg.at(share).max_abs_diff(&on_the_way) < 1e-12);
            }
            assert!(leg.end().max_abs_diff(&on_circle(1.0)) < 1e-12);
            assert!(leg.length <= ROUND_REACH + 1e-12 && leg.heading == heading);
            let weights = |p: Point| cell.tets[*tet].gradients.map(|g| (g & p).s());
            assert!(weights(leg.at(0.5)).iter().all(|w| *w > 0.0));
            if let Some(entry) = leg.entry {
                // The end is on the facet between the two tetrahedra: nothing of the corner
                // that faces it, on either side.
                assert!((cell.tets[leg.tet].gradients[entry] & leg.end()).s().abs() < 1e-12);
                assert!(
                    weights(leg.end())
                        .iter()
                        .fold(f64::INFINITY, |a, b| a.min(*b))
                        .abs()
                        < 1e-12
                );
                assert_eq!(
                    cell.locator.tet(on_circle(1.0 + 1e-6 / leg.length)),
                    leg.tet
                );
                assert_eq!(cell.tets[leg.tet].neighbours[entry], *tet);
            } else {
                assert_eq!(leg.tet, *tet);
            }
        }
        let (_, travelled, last) = legs.last().expect("legs");
        assert!(travelled + last.length >= TAU);
        let home = legs
            .iter()
            .find(|(_, s, leg)| *s <= TAU && TAU < s + leg.length);
        assert_eq!(
            home.expect("the leg through a whole turn").0,
            cell.locator.tet(place)
        );
    }
}

/// The legs of a sight line through waves from the eye's `time`, backward.
fn wave_walk<W: Wavefield>(
    cell: &Cell,
    waves: &W,
    place: Point,
    heading: Step,
    time: f64,
    reach: f64,
    (step, n_rolls): (f64, usize),
) -> Vec<(f64, Leg)> {
    let tet = cell.locator.tet(place);
    let legs = sight_line(place, heading, tet, reach, |p, h, t, e, travelled| {
        wave_leg(
            &cell.tets,
            waves,
            p,
            h,
            t,
            e,
            time - travelled,
            step,
            n_rolls,
        )
    });
    legs.map(|(_, travelled, leg)| (travelled, leg)).collect()
}

/// Without a wave the walk through the waves is the round walk: the same legs, tetrahedron by
/// tetrahedron, with the heading unchanged.
#[test]
fn a_sight_line_through_no_wave_is_the_round_one() {
    let cell = cell();
    let place = eye() >> origin();
    let heading = step_of(Tangent::new(0.3, -0.5, 0.8)).normalized();
    let round = round_walk(&cell, place, heading, PI);
    let still = wave_walk(
        &cell,
        &Still,
        place,
        heading,
        0.0,
        PI,
        (ROUND_REACH, N_ROLLS),
    );
    assert_eq!(round.len(), still.len());
    for ((_, _, a), (_, b)) in round.iter().zip(&still) {
        assert_eq!((a.tet, a.entry), (b.tet, b.entry));
        assert!(a.end().max_abs_diff(&b.end()) < 1e-12 && (a.length - b.length).abs() < 1e-12);
        assert!(b.heading.max_abs_diff(&heading) < 1e-12);
    }
}

/// The walk conserves what a sight line must: it is null. A roll of arc `r` takes `r` of time,
/// and its round step is a unit of the wave's own length to first order in the strain, where
/// the heading itself is off by the strain; so the light time runs one for one with the wave's
/// own distance. And the walk is light run backward: `light`, the forward integrator of numga's
/// CPU side, started where the walk ended, against its last heading, at the time it reached,
/// comes back to the eye, the closer the finer both step. Both are numga's schemes as they
/// are: a midpoint step whose heading is renormalized after a change that is not tangent to
/// the unit headings, which leaves them of the first order (the miss halves with the step;
/// with the change's part along the heading taken out, `light` converges at the second).
#[test]
fn a_sight_line_through_the_wave_is_light_run_backward() {
    let cell = cell();
    let waves = Quadrupole { swing: SWING };
    let place = eye() >> origin();
    let heading = step_of(Tangent::new(0.3, -0.5, 0.8)).normalized();
    let (eye_time, reach) = (0.7, 1.2);
    // The wave's own squared length of a step: the round duality and the strain, on the step.
    let local = waves.local(0, place, eye_time);
    let own_length = |step: Step| ((polar() + local.strain).of(step) & step).s();
    let stretched = step_of(Tangent::new(1.0, 0.0, 0.0));
    let first_order = (own_length(stretched) - 1.0).abs();
    let second_order = (own_length(local.round_step(stretched)) - 1.0).abs();
    assert!(
        first_order > 0.05 && second_order < first_order * first_order,
        "{first_order} {second_order}"
    );

    let back = |(step, n_rolls): (f64, usize)| {
        let legs = wave_walk(
            &cell,
            &waves,
            place,
            heading,
            eye_time,
            reach,
            (step, n_rolls),
        );
        let (travelled, last) = legs.last().expect("legs");
        let arc = travelled + last.length;
        // The rolls of the legs are a fortieth to an eightieth of a radian; light steps as fine.
        let n_steps = (arc * n_rolls as f64 / step).ceil() as usize;
        let path = light(
            &cell.locator,
            &waves,
            last.end(),
            -last.heading,
            eye_time - arc,
            arc / n_steps as f64,
            n_steps,
        );
        (
            last.end(),
            crate::sphere::arc(*path.last().expect("steps"), place),
        )
    };
    let (end, coarse) = back((WAVE_STEP, N_ROLLS));
    let (_, fine) = back((WAVE_STEP, 2 * N_ROLLS));
    let (_, finer) = back((WAVE_STEP, 4 * N_ROLLS));
    assert!(
        coarse < 1e-4 && fine < 0.55 * coarse && finer < 0.55 * fine,
        "{coarse:e} {fine:e} {finer:e}"
    );
    // The wave bends the line: on the round sphere it would end elsewhere, by far more.
    let round = round_walk(&cell, place, heading, reach);
    let travelled: f64 = round.iter().map(|(_, _, leg)| leg.length).sum();
    let bent = crate::sphere::arc(end, rolled(place, heading, travelled));
    assert!(bent > 100.0 * coarse, "{bent:e}");
}

/// numga's test of the camera, on the CPU: one step along the forward axis through no wave, at
/// 0.6 of light's speed for 0.05 of the camera's own time, moves its motor by the forward
/// rate over the lattice's time `dt / √(1 − speed²)`. That the view comes out unturned is the
/// frames' roll followed exactly: a left-isoclinic frame turns about the direction of travel.
#[test]
fn the_camera_steps_along_its_forward_axis_through_the_round_sphere() {
    let cell = cell();
    let (speed, dt) = (0.6, 0.05);
    let controls = Controls {
        dt,
        thrust: speed,
        ..Controls::default()
    };
    let camera = camera_step(&cell.tets, &Still, cell.camera(), controls);
    let step = dt / crate::regge::root(1.0 - speed * speed);
    let forward = step_of(Tangent::new(0.0, 0.0, 1.0));
    let moved: Motor = eye() * (moving().of(forward * speed) * (-step / 2.0)).exp();
    assert!(camera.motor.into_inner().max_abs_diff(&moved.into_inner()) < 1e-14);
    assert!((camera.clock - step).abs() < 1e-15 && camera.speed == speed);
    // Without following the frames' roll the view would turn by the speed times the step.
    let unfollowed = frame(camera.place()) * cell.camera().view();
    assert!(unfollowed.into_inner().max_abs_diff(&moved.into_inner()) > 0.5 * speed * step / 2.0);
}

/// A camera that coasts flies a great circle and comes home: after a whole turn of its own
/// time over its speed, dilated, it is where it started, looking the same way, in the
/// tetrahedron it left; on the way it is in the tetrahedron that the locator finds. Its
/// controls turn it about its own axes: a yaw swings the forward axis toward the right one.
#[test]
fn the_camera_coasts_round_a_great_circle() {
    let cell = cell();
    let (speed, n_steps) = (0.8, 400);
    let gamma = 1.0 / crate::regge::root(1.0 - speed * speed);
    // The lattice's time of a whole turn at this speed is 2π / speed.
    let dt = TAU / speed / gamma / n_steps as f64;
    let mut camera = cell.camera();
    camera.speed = speed;
    let start = camera;
    for k in 0..n_steps {
        camera = camera_step(
            &cell.tets,
            &Still,
            camera,
            Controls {
                dt,
                ..Controls::default()
            },
        );
        assert_eq!(camera.tet, cell.locator.tet(camera.place()), "step {k}");
    }
    assert!((camera.clock - TAU / speed).abs() < 1e-12);
    // A whole turn of a motor is minus the motor: the same camera.
    let home = -camera.motor.into_inner();
    assert!(home.max_abs_diff(&start.motor.into_inner()) < 1e-11);
    assert_eq!(camera.tet, start.tet);
    let yaw = 0.3;
    let turned = camera_step(
        &cell.tets,
        &Still,
        cell.camera(),
        Controls {
            yaw,
            ..Controls::default()
        },
    );
    let ([right, _, forward], [_, up_after, forward_after]) = (cell.camera().axes(), turned.axes());
    assert!(turned.place().max_abs_diff(&start.place()) < 1e-15);
    assert!((angle(forward, forward_after) - yaw).abs() < 1e-14);
    assert!((polar().of(right) & forward_after).s() > 0.0);
    assert!(up_after.max_abs_diff(&cell.camera().axes()[1]) < 1e-14);
}

/// numga's test of the sight lines, on the CPU (its grid of 6 by 9 pixels, half height 0.8,
/// speed 0.7): at rest the sight lines are the pinhole's; moving, the angle from the forward
/// axis obeys `cos' = (cos − v) / (1 − v cos)` and the bearing about it stays. Aberration is
/// the boost's action on a direction: two boosts along the axis compose by the addition of
/// velocities.
#[test]
fn sight_lines_are_the_pinhole_s_at_rest_and_aberrated_moving() {
    let (rows, columns, half_height, speed) = (6, 9, 0.8, 0.7);
    let forward = Tangent::new(0.0, 0.0, 1.0);
    let cosine = |d: Tangent| (d | forward).s() / d.norm();
    for row in 0..rows {
        for column in 0..columns {
            let (across, up) = (column as f64 + 0.5, row as f64 + 0.5);
            let rest = Tangent::new(
                (across * 2.0 - columns as f64) / rows as f64 * half_height,
                (1.0 - up * 2.0 / rows as f64) * half_height,
                1.0,
            );
            assert!(sight(rest, 0.0).max_abs_diff(&rest) < 1e-15);
            let moving = sight(rest, speed);
            let expected = (cosine(rest) - speed) / (1.0 - speed * cosine(rest));
            assert!((cosine(moving) - expected).abs() < 1e-14);
            // The bearing: the part across the axis keeps its direction.
            let side = |d: Tangent| (d - forward * (d | forward).s()).normalized();
            assert!(side(moving).max_abs_diff(&side(rest)) < 1e-14);
            let (first, second) = (0.5, 0.4);
            let composed = (first + second) / (1.0 + first * second);
            let twice = sight(sight(rest, first), second);
            assert!(
                twice
                    .normalized()
                    .max_abs_diff(&sight(rest, composed).normalized())
                    < 1e-14
            );
        }
    }
    // Looking sideways at rest is looking backward at speed: the view swings forward.
    assert!(cosine(sight(Tangent::new(1.0, 0.0, 0.0), speed)) < -0.69);
}

/// numga's test of the retarded crystals, on the CPU: for kept moments of the crystals' atoms
/// (numga's, each turned a little further), the notebook's reading and the page's ring both
/// return the kept places around the time the light left, blended and normalized, at numga's
/// four probes. The ring's newest moment is the eye's own time.
#[test]
fn an_atom_is_read_at_the_time_its_light_left() {
    let (_, atoms) = crystals(&crystal_places());
    let period = TAU / crate::regge::root(QUADRUPOLE_FREQUENCY_SQUARED);
    let level_step = period / N_STEPS_PER_SWING as f64;
    let first_time = -(PI + level_step);
    let n_levels = (PI / level_step).ceil() as usize + 3;
    assert_eq!(n_levels, 60);
    let turned = |level: f64| {
        let turn: Motor =
            ((Through::new(1.0, 0.0, 0.0) ^ equator()) * (0.3 * level / n_levels as f64)).exp();
        atoms.map(|a| (turn >> a).normalized())
    };
    let places: Vec<Field<Point>> = (0..n_levels).map(|level| turned(level as f64)).collect();
    let kept = Kept {
        start: first_time,
        step: level_step,
        places: places.clone(),
    };
    let ring = Ring {
        first_time,
        level_step,
        slots: places.clone(),
    };
    let eye_time = first_time + level_step * (n_levels as f64 - 1.5);
    for probe in [0.25, 3.5, 17.75, n_levels as f64 - 3.4] {
        let (early, share) = (probe.floor() as usize, probe - probe.floor());
        let time = first_time + level_step * probe;
        for i in 0..atoms.len() {
            let blended = (places[early].site(i) * (1.0 - share)
                + places[early + 1].site(i) * share)
                .normalized();
            assert!(kept.atom_at(i, time).max_abs_diff(&blended) < 1e-15);
            assert!(ring.atom_at(i, time, eye_time).max_abs_diff(&blended) < 1e-15);
            // The blend is the atom's place at that time, to the square of a level's turn.
            assert!(blended.max_abs_diff(&turned(probe).site(i)) < 1e-5);
        }
    }
    // Recorded as the level after the newest whole one, the eye's own moment is read back at
    // the eye's time, and half way to it from the newest level, half way between the two.
    let mut ring = ring;
    let newest = n_levels - 2;
    ring.record(newest + 1, &turned(n_levels as f64 - 1.5));
    assert!(
        ring.atom_at(0, eye_time, eye_time)
            .max_abs_diff(&turned(n_levels as f64 - 1.5).site(0))
            < 1e-15
    );
    let between = ring.atom_at(0, eye_time - 0.25 * level_step, eye_time);
    assert!(between.max_abs_diff(&turned(n_levels as f64 - 1.75).site(0)) < 1e-5);
}

/// Retardation is the light-travel time. An atom crosses the line of sight at a tenth of
/// light's speed, a radian away: the sight line aimed at where the atom was a light-travel
/// time ago meets its ball there, at the arc that the light took, and the atom of the eye's
/// own moment, a tenth of a radian further on, is nowhere near the line.
#[test]
fn a_moving_atom_is_seen_where_it_was_when_its_light_left() {
    let cell = cell();
    let place = eye() >> origin();
    let (eye_time, distance, speed, radius) = (0.4, 1.0, 0.1, 0.012);
    let ahead = step_of(Tangent::new(0.3, -0.5, 0.8)).normalized();
    let side = crossing(ahead, step_of(Tangent::new(0.0, 1.0, 0.0))).normalized();
    // The atom's path: through the point a radian ahead, across the line of sight.
    let crossing_point = rolled(place, ahead, distance);
    let side_there =
        (frame(crossing_point).inverse() >> (frame(place) >> Point::from(side))).cast::<Step>();
    let atom = |time: f64| {
        rolled(
            crossing_point,
            side_there.normalized(),
            speed * (time - 0.1),
        )
    };
    // Where it was when the light that reaches the eye now left it: a fixed point of the
    // light-travel time.
    let left = (0..40).fold(eye_time - distance, |time, _| {
        eye_time - arc(place, atom(time))
    });
    let seen_at = atom(left);
    let heading = round_step(place, seen_at).normalized();
    let radius_squared = radius * radius;
    let legs = round_walk(&cell, place, heading, PI);
    let hits: Vec<(f64, f64, Point)> = legs
        .iter()
        .filter_map(|(_, travelled, leg)| {
            let (share, time) = seen(leg, eye_time - travelled, radius_squared, atom)?;
            (share <= 1.0).then(|| (travelled + share * leg.length, time, leg.at(share)))
        })
        .collect();
    let (travelled, time, hit) = hits.first().copied().expect("the atom is seen");
    // The light left the hit a light-travel time ago, and the hit is on the ball of then.
    // The two passes leave the time off by the second order of the atom's speed.
    assert!((eye_time - time - arc(place, hit)).abs() < speed * speed * radius);
    assert!((arc(hit, atom(time)) - radius).abs() < 1e-6);
    assert!((travelled - (arc(place, seen_at) - radius)).abs() < 1e-4);
    // The atom of the eye's own moment has moved on by its speed times the travel time.
    let now = atom(eye_time);
    assert!(arc(now, seen_at) > 5.0 * radius);
    assert!(legs.iter().all(|(_, _, leg)| ball_share(leg, now, radius_squared).is_none_or(|share| share > 1.0)));
}

/// The frames turn nothing that is not there: an identity motor's camera sits at the origin.
#[test]
fn the_identity_camera_sits_at_the_origin() {
    let camera = Camera {
        motor: Unit::identity(),
        speed: 0.0,
        clock: 0.0,
        tet: 0,
    };
    assert_eq!(camera.place(), origin());
    assert_eq!(camera.axes().map(Point::from), steps().map(Point::from));
    assert!(
        identity()
            .into_inner()
            .max_abs_diff(&camera.view().into_inner())
            < 1e-15
    );
}

/// The picture's rods: a sight line aimed across the middle of a rod, a radian away, enters it
/// at the rod's radius before its axis, squarely; aimed past its end, or by more than its
/// radius beside it, it misses; and a ball is met squarely by the line through its centre.
#[test]
fn a_sight_line_meets_a_rod_at_its_radius() {
    let cell = cell();
    let place = eye() >> origin();
    let ahead = step_of(Tangent::new(0.3, -0.5, 0.8)).normalized();
    let side = crossing(ahead, step_of(Tangent::new(0.0, 1.0, 0.0))).normalized();
    let (distance, radius) = (1.0, 0.01);
    // The rod's ends, 0.05 to either side of the point a radian ahead, and a sight line to a
    // point of the rod's axis or beside it.
    let aim = |along: f64, beside: f64| {
        let other = crossing(ahead, side).normalized();
        let target = rolled(place, ahead + side * along + other * beside, distance);
        round_step(place, target).normalized()
    };
    let (tail, head) = (
        rolled(place, ahead - side * 0.05, distance),
        rolled(place, ahead + side * 0.05, distance),
    );
    let met = |heading: Step| {
        let legs = round_walk(&cell, place, heading, 1.5);
        let hits = legs.iter().filter_map(|(_, travelled, leg)| {
            let (share, facing) = rod_share(leg, tail, head, radius * radius)?;
            (share <= 1.0).then(|| (arc(place, leg.at(share)), facing, *travelled))
        });
        hits.fold(None, |first: Option<(f64, f64, f64)>, hit| {
            first.or(Some(hit))
        })
    };
    let (reached, facing, _) = met(aim(0.0, 0.0)).expect("the rod is met");
    assert!((reached - (distance - radius)).abs() < 2e-4, "{reached}");
    assert!(facing > 0.999);
    assert!(met(aim(0.03, 0.007)).is_some_and(|hit| hit.1 < 0.9));
    assert!(met(aim(0.07, 0.0)).is_none() && met(aim(0.0, 0.015)).is_none());
    let centre = rolled(place, ahead, distance);
    let legs = round_walk(&cell, place, ahead, 1.5);
    let squarely = legs.iter().find_map(|(_, _, leg)| {
        let share = ball_share(leg, centre, radius * radius).filter(|share| *share <= 1.0)?;
        Some(ball_facing(leg, centre, share))
    });
    assert!(squarely.expect("the ball is met") > 0.9999);
}

/// The eye's flight closes: after its lap of six swings it is back where it started, to the
/// second order of the wave. And a frame draws.
#[test]
fn a_frame_draws() {
    let scene = crate::Scene::new();
    let (start, end) = (scene.flight[0], scene.flight[scene.flight.len() - 1]);
    assert!(
        arc(start.place(), end.place()) < 0.05,
        "{}",
        arc(start.place(), end.place())
    );
    gax_numga_examples::app::assert_draws_with(crate::draw, &scene, 1.0);
}
