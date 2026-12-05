//! numga's test of the example (coarse grids exercise the four scenarios), the checks of its
//! `main` at its sizes, and the oracle's numbers on the test's scenes: the grids are numbered as
//! numga numbers them, so every vertex and triangle compares entry by entry.
//!
//! The oracle's values are read by pairings and inner products (an event by the five readings,
//! a phase by `a` and `b`, a current against the phase plane's dual), so no blade order or sign
//! convention enters the comparison.

use super::fluxon::*;
use super::scenes::*;
use crate::junction::{
    Phase, Point, Scalar, Vector, a, ab, b, boost, supercurrent, t, tilt, time_step, x, x_step, y,
    y_step,
};
use gax::field::Field;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::testing::close;

/// numga's numbers (`numga_josephson.py`).
fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_josephson.txt"
    )))
}

/// The five readings `x y t a b`.
fn readings() -> [Vector; 5] {
    let phase = |a: f64, b: f64| Vector::new(0.0, 0.0, 0.0, a, b);
    [x(), y(), t(), phase(1.0, 0.0), phase(0.0, 1.0)]
}

/// An event or a displacement by the five readings.
fn by_readings(point: Point) -> [f64; 5] {
    readings().map(|reading| (reading & point).s())
}

/// A phase by the two directions of its plane.
fn by_directions(phase: Phase) -> [f64; 2] {
    [(a() | phase).s(), (b() | phase).s()]
}

fn all_close(ours: &[f64], theirs: &[f64], tol: f64, what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(close(*a, *b, tol), "{what} {i}: {a} against {b}");
    }
}

fn scalars_are(ours: &Field<Scalar>, theirs: &[f64], tol: f64, what: &str) {
    let ours: Vec<f64> = ours.iter().map(|s| s.s()).collect();
    all_close(&ours, theirs, tol, what);
}

/// The first `count` frames of phases, by their directions, one after the other.
fn phases_of(frames: &[Field<Phase>], count: usize) -> Vec<f64> {
    let sites = frames[..count].iter().flat_map(Field::iter);
    sites.flat_map(by_directions).collect()
}

/// The first `count` frames of currents as numbers, one after the other.
fn currents_of(frames: &[Field<crate::junction::Rate>], count: usize) -> Vec<f64> {
    let sites = frames[..count].iter().flat_map(Field::iter);
    sites.map(amplitude).collect()
}

#[test]
fn the_named_elements_are_numgas() {
    let numga = numga();
    assert_eq!(by_readings(x_step()), numga.numbers("x_step"));
    assert_eq!(by_readings(y_step()), numga.numbers("y_step"));
    assert_eq!(by_readings(time_step()), numga.numbers("time_step"));
    let duals = readings().map(|reading| by_readings(supercurrent(reading)));
    assert_eq!(duals.as_flattened(), numga.numbers("supercurrent"));
    assert_eq!(amplitude(ab()), numga.numbers("unit_rate")[0]);
    // The rotors: a boost and a tilt move the steps, a turn the phases.
    let boost = boost(0.6);
    let boosted = [x_step(), time_step()].map(|step| by_readings(boost >> step));
    all_close(
        boosted.as_flattened(),
        numga.numbers("boosted"),
        1e-15,
        "boosted",
    );
    let tilt = tilt(0.35);
    let tilted = [x_step(), y_step()].map(|step| by_readings(tilt >> step));
    all_close(
        tilted.as_flattened(),
        numga.numbers("tilted"),
        1e-15,
        "tilted",
    );
    let turned = (ab() * -0.35).exp() >> a();
    all_close(
        &by_directions(turned),
        numga.numbers("turned"),
        1e-15,
        "turned",
    );
    let turning = amplitude(tunnelling(turned));
    assert!(close(turning, numga.numbers("turning")[0], 1e-15));
    let strength = ((x() * 2.0) ^ turned).norm_squared();
    assert!(close(strength, numga.numbers("strength")[0], 1e-14));
    let distance = (x_step() * 3.0 + y_step() * 4.0).antinorm();
    assert_eq!(distance, numga.numbers("distance")[0]);
    // The phase plane commutes with the junction's spacetime.
    assert!(((boost >> a()) - a()).norm() < 1e-15);
    assert!(((tilt >> b()) - b()).norm() < 1e-15);
}

#[test]
fn a_fluxons_phase_is_numgas() {
    let numga = numga();
    let places = [(-1.5, 0.0), (0.25, 0.7), (2.0, -0.4)];
    let events = places.map(|(along, time)| x_step() * along + y_step() * 0.3 + time_step() * time);
    let cases = [
        ("fluxon_rest", 0.0, 1.0),
        ("fluxon_fast", 0.6, 1.0),
        ("antifluxon", -0.6, -1.0),
    ];
    for (key, rapidity, sense) in cases {
        let phases = events.map(|event| by_directions(fluxon_turn(event, rapidity, sense) >> a()));
        all_close(phases.as_flattened(), numga.numbers(key), 1e-14, key);
    }
    // Far behind the kink the phase is zero, far ahead it has come round, and on its line it
    // points the other way.
    assert!(((kink_turn(-40.0) >> a()) - a()).norm() < 1e-14);
    assert!(((kink_turn(40.0) >> a()) - a()).norm() < 1e-14);
    assert!(((kink_turn(0.0) >> a()) + a()).norm() < 1e-14);
}

#[test]
fn the_strip_and_its_operators_are_numgas() {
    let numga = numga();
    let strip = junction_grid(41, N_STRIP_ROWS, STRIP_LENGTH, STRIP_HEIGHT);
    let tops = strip.topology.simplices(2).flatten();
    let theirs = numga.numbers("strip_simplices").iter().map(|&v| v as usize);
    assert!(tops.copied().eq(theirs), "the strip's triangles");
    let vertices = strip.vertices.iter().zip(numga.rows::<5>("strip_vertices"));
    for (i, (ours, theirs)) in vertices.enumerate() {
        all_close(&by_readings(ours), &theirs, 1e-14, &format!("vertex {i}"));
    }
    scalars_are(&strip.areas, numga.numbers("strip_areas"), 1e-15, "areas");
    let slopes = strip.gradients.iter().flat_map(Field::iter);
    let slopes: Vec<f64> = slopes
        .flat_map(|g| [(g & x_step()).s(), (g & y_step()).s()])
        .collect();
    all_close(
        &slopes,
        numga.numbers("strip_gradients"),
        1e-11,
        "gradients",
    );
    let probe = Field::from_fn(123, |v| Scalar::new((v * 37 % 11) as f64 / 11.0 - 0.5));
    let tensed = strip.tension.weigh(&probe);
    let theirs = numga.numbers("strip_tension_of_probe");
    scalars_are(&tensed, theirs, 1e-9, "tension");
}

#[test]
fn the_scenarios_are_numgas() {
    let numga = numga();
    let (pivots, pendula) = pendulum_collision(41);
    let ours: Vec<f64> = pivots.iter().flat_map(by_readings).collect();
    all_close(&ours, numga.numbers("pendulum_pivots"), 1e-14, "pivots");
    all_close(
        &phases_of(&pendula, 4),
        numga.numbers("pendula"),
        1e-11,
        "pendula",
    );

    let chained = |runs: &[(f64, Field<Scalar>, Field<Scalar>); 5], last: bool| -> Vec<f64> {
        let fields = runs
            .iter()
            .map(|(_, first, end)| if last { end } else { first });
        fields.flat_map(Field::iter).map(|s| s.s()).collect()
    };
    let one = lorentz_contraction(41, 1);
    let speeds = one.each_ref().map(|(speed, ..)| *speed);
    all_close(
        &speeds,
        numga.numbers("contraction_speeds"),
        1e-15,
        "speeds",
    );
    let theirs = numga.numbers("contraction_initial");
    all_close(&chained(&one, false), theirs, 1e-13, "initial strengths");
    let theirs = numga.numbers("contraction_after_1");
    all_close(
        &chained(&one, true),
        theirs,
        1e-13,
        "strengths after a step",
    );
    let twenty = lorentz_contraction(41, 20);
    let theirs = numga.numbers("contraction_after_20");
    all_close(
        &chained(&twenty, true),
        theirs,
        1e-12,
        "strengths after twenty",
    );

    let (square, currents) = collapsing_ring(9);
    scalars_are(
        &square.areas,
        numga.numbers("ring_areas"),
        1e-13,
        "ring areas",
    );
    let theirs = numga.numbers("ring_currents");
    all_close(&currents_of(&currents, 4), theirs, 1e-13, "ring currents");

    let (wide, currents) = edge_reflection(9, 5);
    let tops = wide.topology.simplices(2).flatten();
    let theirs = numga.numbers("wide_simplices").iter().map(|&v| v as usize);
    assert!(tops.copied().eq(theirs), "the wide junction's triangles");
    let vertices = wide.vertices.iter().zip(numga.rows::<5>("wide_vertices"));
    for (i, (ours, theirs)) in vertices.enumerate() {
        all_close(&by_readings(ours), &theirs, 1e-14, &format!("vertex {i}"));
    }
    let theirs = numga.numbers("wide_currents");
    all_close(&currents_of(&currents, 4), theirs, 1e-13, "line currents");
}

/// numga's `test_josephson_scenarios_and_render`, less its drawing (`it_draws`): on coarse
/// grids the first pendula are unit phases to `1e-12`, the first field strengths are not
/// negative, and the ring's triangles have positive areas; the reflection runs.
#[test]
fn josephson_scenarios() {
    let (pivots, pendula) = pendulum_collision(41);
    assert_eq!(pivots.len(), pendula[0].len());
    assert!(pendula[0].iter().all(|p| (p.norm() - 1.0).abs() < 1e-12));
    let contraction = lorentz_contraction(41, 1);
    let initial = contraction
        .iter()
        .flat_map(|(_, initial, _)| initial.iter());
    assert!(initial.into_iter().all(|s| s.s() >= 0.0));
    let (square, currents) = collapsing_ring(9);
    assert!(square.areas.iter().all(|area| area.s() > 0.0));
    assert_eq!(currents.len(), N_RING_STEPS / RING_STRIDE + 1);
    let (_, currents) = edge_reflection(9, 5);
    assert_eq!(currents.len(), N_LINE_STEPS / LINE_STRIDE + 1);
}

/// numga's `main`, the pendula: after the collision at full size every phase is still a unit
/// direction to `1e-12`, and a pendulum has swung past the top (`a | phase < -0.9`).
#[test]
fn the_collision_swings_a_pendulum_over_the_top() {
    let (_, pendula) = pendulum_collision(N_STRIP_COLUMNS);
    assert_eq!(pendula.len(), N_COLLISION_STEPS / COLLISION_STRIDE + 1);
    let last = &pendula[pendula.len() - 1];
    assert!(last.iter().all(|p| (p.norm() - 1.0).abs() < 1e-12));
    let lowest = last.iter().map(|p| (a() | p).s()).fold(1.0, f64::min);
    assert!(lowest < -0.9, "{lowest}");
}

/// numga's `main`, the contraction: at the start and after 800 steps the peak field of each
/// boosted fluxon stands to the resting one's as the Lorentz factor, within 3 %.
#[test]
fn a_fluxon_contracts_by_the_lorentz_factor() {
    let runs = lorentz_contraction(N_STRIP_COLUMNS, N_STRIP_STEPS);
    for last in [false, true] {
        let peaks = runs.each_ref().map(|(_, first, end)| {
            let strengths = if last { end } else { first };
            Scalar::new(
                strengths
                    .iter()
                    .map(|s| s.s())
                    .fold(0.0, gax_numga_examples::testing::larger),
            )
            .sqrt()
        });
        for (peak, rapidity) in peaks.iter().zip(RAPIDITIES) {
            let lorentz_factor = 1.0 / rapidity.cosh();
            let width = peaks[0].s() / peak.s();
            assert!(
                (width - lorentz_factor).abs() < 0.03 * lorentz_factor,
                "rapidity {rapidity}: {width} against {lorentz_factor}"
            );
        }
    }
}

/// numga's `main`, the ring: the farthest vertex with a tunnelling current above a half is
/// more than two penetration depths nearer the centre at frame 30 than at the start.
#[test]
fn the_ring_shrinks() {
    let (square, currents) = collapsing_ring(N_SQUARE_SIDE);
    let radius = |frame: usize| {
        let strong = currents[frame].iter().zip(square.vertices.iter());
        let strong = strong.filter(|(current, _)| current.norm() > 0.5);
        strong
            .map(|(_, v)| v.antinorm())
            .fold(0.0, gax_numga_examples::testing::larger)
    };
    let (first, later) = (radius(0), radius(30));
    assert!(later < first - 2.0, "{first} to {later}");
}

/// numga's `main`, the reflection: along the middle row the tunnelling current's largest and
/// smallest values have changed sides between the first frame and the last.
#[test]
fn the_line_turns_back_at_the_boundary() {
    let (wide, currents) = edge_reflection(N_WIDE_COLUMNS, N_WIDE_ROWS);
    let middle: Vec<(usize, f64)> = wide
        .vertices
        .iter()
        .enumerate()
        .filter(|(_, v)| (y() & *v).s().abs() < 1e-9)
        .map(|(i, v)| (i, (x() & v).s()))
        .collect();
    assert_eq!(middle.len(), N_WIDE_COLUMNS);
    let span = |frame: usize| {
        let current = |&(i, _): &(usize, f64)| amplitude(currents[frame].site(i));
        let most = middle
            .iter()
            .max_by(|p, q| current(p).total_cmp(&current(q)));
        let least = middle
            .iter()
            .min_by(|p, q| current(p).total_cmp(&current(q)));
        most.unwrap().1 - least.unwrap().1
    };
    let (start, end) = (span(0), span(currents.len() - 1));
    assert!(start * end < 0.0, "{start} and {end}");
}

#[test]
fn it_draws() {
    let shown = super::shown(81, 25, 33, 17);
    gax_numga_examples::app::assert_draws_with(super::draw, &shown, 0.3);
}
