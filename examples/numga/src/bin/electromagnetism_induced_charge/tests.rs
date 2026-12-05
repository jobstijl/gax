//! numga's test of the example (the charge is conserved, each body holds its own), the checks
//! of its `main`, and the oracle's numbers on the test's scene: the grid is numbered as numga
//! numbers it, so every vertex and triangle compares entry by entry.

use super::charge::*;
use super::scenes::*;
use crate::sheet::{self, Electric, Point, Scalar, Vector, axes, origin, point, t, time, w, x, y};
use gax::ApproxEq;
use gax::field::Field;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::testing::close;

/// numga's states of `conductor_scene(9, 2)`, one substep (`numga_induced_charge.py`).
fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_induced_charge.txt"
    )))
}

fn states(scene: &Scene, n_substeps: usize) -> Vec<State> {
    relaxation_states(
        &scene.topology,
        &scene.vertices,
        &scene.fractions,
        &scene.boundary,
        PERMITTIVITY,
        CONDUCTIVITIES,
        BODY_CHARGES,
        FRAME_STEP,
        n_substeps,
    )
}

/// A field of numbers against the oracle's list.
fn scalars_are(ours: &Field<Scalar>, theirs: &[f64], tol: f64, what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(close(a.s(), *b, tol), "{what} {i}: {} against {b}", a.s());
    }
}

#[test]
fn the_named_elements_are_numgas() {
    // numga's duals of the four readings, read from the oracle: gax's `dual()` on `x`, `y` and
    // `w`, its negative on `t`, which squares to minus one.
    let [along, up] = axes();
    assert_eq!(along, Point::new(0.0, 0.0, 0.0, 1.0));
    assert_eq!(up, Point::new(0.0, 0.0, -1.0, 0.0));
    assert_eq!(origin(), Point::new(-1.0, 0.0, 0.0, 0.0));
    assert_eq!(time(), Point::new(0.0, 1.0, 0.0, 0.0));
    assert_eq!(-t().dual(), Point::new(0.0, -1.0, 0.0, 0.0));
    // Each reading reads its own direction as one and the others as nothing.
    let readings = [Vector::from(x()), Vector::from(y()), t(), w()];
    let directions = [along, up, time(), origin()];
    for (i, reading) in readings.iter().enumerate() {
        for (j, direction) in directions.iter().enumerate() {
            assert_eq!((*reading & *direction).s(), f64::from(i == j), "{i} {j}");
        }
    }
    // A difference of points is a direction, and its antinorm its length.
    assert_eq!((point(3.0, 4.0) - origin()).antinorm(), 5.0);
    assert_eq!(sheet::place(point(0.25, -1.5)), [0.25, -1.5]);
}

#[test]
fn the_response_is_numgas() {
    let numga = numga();
    let response = electric_response();
    let units = (0..6).map(|i| Electric::from_coeffs(core::array::from_fn(|j| f64::from(i == j))));
    for (unit, theirs) in units.zip(numga.rows::<6>("electric_response")) {
        assert_eq!(response.of(unit).c, theirs);
    }
    // A field along `x` stores the energy of its square, in numga's sign.
    let field = -(x() ^ t());
    assert_eq!((field & response.of(field)).s(), 1.0);
}

#[test]
fn the_scene_and_its_triangles_are_numgas() {
    let numga = numga();
    let scene = conductor_scene(9, 2);
    let tops = scene.topology.simplices(2).flatten();
    let theirs = numga.numbers("simplices").iter().map(|&v| v as usize);
    assert!(tops.copied().eq(theirs), "the grid's triangles");
    for (ours, theirs) in scene.vertices.iter().zip(numga.rows("vertices")) {
        assert!(ours.abs_diff_eq(&Point::from_coeffs(theirs), 1e-15));
    }
    let both = |fields: &[Field<Scalar>]| -> Field<Scalar> {
        fields.iter().flat_map(Field::iter).collect()
    };
    scalars_are(
        &both(&scene.fractions),
        numga.numbers("fractions"),
        1e-13,
        "fractions",
    );
    scalars_are(
        &both(&scene.memberships),
        numga.numbers("memberships"),
        0.0,
        "memberships",
    );
    scalars_are(
        &both(&scene.boundary),
        numga.numbers("boundary"),
        1e-15,
        "boundary",
    );

    let triangles = triangle_geometry(&scene.topology, &scene.vertices);
    scalars_are(&triangles.areas, numga.numbers("areas"), 1e-15, "areas");
    scalars_are(
        &triangles.dual_areas,
        numga.numbers("dual_areas"),
        1e-15,
        "dual areas",
    );
    let fields = triangles.corner_fields.iter().flat_map(Field::iter);
    for (i, (ours, theirs)) in fields.zip(numga.rows("corner_fields")).enumerate() {
        assert!(
            ours.abs_diff_eq(&Electric::from_coeffs(theirs), 1e-13),
            "corner field {i}"
        );
    }
}

#[test]
fn the_relaxation_is_numgas() {
    let numga = numga();
    let scene = conductor_scene(9, 2);
    for (frame, state) in states(&scene, 1).iter().enumerate() {
        let key = |name: &str| format!("{name}_{frame}");
        scalars_are(
            &state.potential,
            numga.numbers(&key("potential")),
            1e-13,
            "potential",
        );
        scalars_are(
            &state.charge,
            numga.numbers(&key("charge")),
            1e-13,
            "charge",
        );
        for (i, (ours, theirs)) in state
            .force
            .iter()
            .zip(numga.rows(&key("force")))
            .enumerate()
        {
            assert!(
                ours.abs_diff_eq(&Point::from_coeffs(theirs), 1e-12),
                "force {frame} {i}"
            );
        }
    }
}

/// numga's `test_charge_relaxation`: on nine by nine vertices, two frames and one substep, the
/// total charge is conserved and each body's region holds its initial charge.
#[test]
fn charge_relaxation() {
    let scene = conductor_scene(9, 2);
    let states = states(&scene, 1);
    assert_eq!(states.len(), 2);
    let total: f64 = BODY_CHARGES.iter().sum();
    assert!(close(states[1].charge.sum().s(), total, 1e-8));
    let net = body_sums(&states[0].charge, &scene.memberships);
    assert!(close(net[0], BODY_CHARGES[0], 1e-8) && close(net[1], BODY_CHARGES[1], 1e-8));
    // The density is the charge per dual area, and the dual areas tile the square.
    let area: f64 = 4.0 * HALF_WIDTH * HALF_WIDTH;
    let triangles = triangle_geometry(&scene.topology, &scene.vertices);
    assert!(close(triangles.dual_areas.sum().s(), area, 1e-13));
    let spread = states[1]
        .density
        .zip_with(&triangles.dual_areas, |d, a| d * a);
    assert!(close(spread.sum().s(), total, 1e-8));
}

/// A linear potential has its own slope as its field on every triangle, and Gauss's law finds
/// it from its boundary values with no charge anywhere: the corner fields are the gradients of
/// the shape functions.
#[test]
fn a_uniform_field_holds_no_charge() {
    let scene = conductor_scene(9, 2);
    let triangles = triangle_geometry(&scene.topology, &scene.vertices);
    let operators = surface_operators(
        &scene.topology,
        &triangles,
        &scene.fractions,
        PERMITTIVITY,
        CONDUCTIVITIES,
    );
    let slope = x() * -FIELD_STRENGTH;
    let linear = scene.vertices.map(|v| slope & v);
    let potential = operators.potential(&Field::zeros(81), &scene.boundary[0]);
    assert!(
        potential
            .iter()
            .zip(linear.iter())
            .all(|(a, b)| a.abs_diff_eq(&b, 1e-14))
    );
    // Its field on every triangle is minus the slope swept through time.
    let corners = scene.topology.incidence(2, 0);
    for f in 0..scene.topology.len(2) {
        let corner =
            |k: usize| triangles.corner_fields[k].site(f) * linear.site(corners.site(f, k));
        let field = corner(0) + corner(1) + corner(2);
        assert!(field.abs_diff_eq(&-(slope ^ t()), 1e-13), "triangle {f}");
    }
    // The charge map is symmetric and sums to nothing: a constant potential holds no charge.
    let ones = Field::from_fn(81, |_| Scalar::new(1.0));
    assert!(
        (&operators.charge_map * &ones)
            .iter()
            .all(|q| q.s().abs() < 1e-13)
    );
    assert!(
        (&operators.outflow_map * &ones)
            .iter()
            .all(|q| q.s().abs() < 1e-13)
    );
}

/// The checks of numga's `main`, at its size (129 by 129 vertices, 100 frames of two substeps):
/// each body keeps its charge within a hundredth through the whole turn, and more of each
/// body's surface is negative at the end than at the start.
#[test]
fn each_body_keeps_its_charge_while_it_polarizes() {
    let scene = conductor_scene(N_ACROSS, N_FRAMES);
    let states = states(&scene, N_SUBSTEPS);
    assert_eq!(states.len(), N_FRAMES);
    for state in &states {
        let net = body_sums(&state.charge, &scene.memberships);
        assert!(close(net[0], BODY_CHARGES[0], 0.01) && close(net[1], BODY_CHARGES[1], 0.01));
    }
    let first = negative_sums(&states[0].charge, &scene.memberships);
    let last = negative_sums(&states[N_FRAMES - 1].charge, &scene.memberships);
    assert!(
        last[0] > first[0] && last[1] > first[1],
        "{first:?} {last:?}"
    );
}

#[test]
fn it_draws() {
    let shown = super::shown(33, 6);
    gax_numga_examples::app::assert_draws_with(super::draw, &shown, 0.5);
}
