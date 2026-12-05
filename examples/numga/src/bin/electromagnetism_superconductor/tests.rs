//! numga's test of the example (coarse disks exercise the rod's cooling, its radial profile and
//! the ring's quanta), the checks of its `main` at its sizes, and the oracle's numbers on the
//! test's scenes.
//!
//! The disks are Delaunay triangulations, scipy's in numga and the example crate's own here:
//! the same vertices and the same triangles, in another order, but for the diagonals of a few
//! quadrilaterals whose corners lie on one circle, where either diagonal is Delaunay
//! (`the_disks_are_numgas`). The fixture carries numga's triangles, and the comparisons build
//! their topology from them, so every vertex and triangle compares entry by entry. The oracle's values are read by pairings (a
//! point by the four readings, an excitation by the six planes), so no blade order or sign
//! convention enters.

use super::london::*;
use super::scenes::*;
use crate::spacetime::{
    Bivector, Excitation, Point, Scalar, Vector, axial_excitation, inertia, point, rod_direction,
    t, time, vacuum, x, y, z,
};
use gax::field::Field;
use gax::mesh::Topology;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::signal::linspace;
use gax_numga_examples::testing::close;
use std::collections::BTreeSet;

/// numga's numbers (`numga_superconductor.py`).
fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_superconductor.txt"
    )))
}

fn readings() -> [Vector; 4] {
    [x(), y(), z(), t()]
}

/// The planes of two readings, in the fixture's order.
fn planes() -> [Bivector; 6] {
    let r = readings();
    [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)].map(|(i, j)| r[i] ^ r[j])
}

/// A point or a current by the four readings.
fn by_readings(point: Point) -> [f64; 4] {
    readings().map(|reading| (reading & point).s())
}

/// An excitation by the six planes.
fn by_planes(excitation: Excitation) -> [f64; 6] {
    planes().map(|plane| (plane & excitation).s())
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

/// Several fields of numbers, one after the other.
fn chained<'a>(fields: impl IntoIterator<Item = &'a Field<Scalar>>) -> Field<Scalar> {
    fields.into_iter().flat_map(Field::iter).collect()
}

/// numga's disk of the fixture (`rod` or `ring`): its triangles, its vertices, and its mask.
fn numgas_scene(
    numga: &Fixture,
    scene: &str,
    mask: &str,
) -> (Topology<3>, Field<Point>, Vec<bool>) {
    let tops = numga.rows::<3>(&format!("{scene}_simplices"));
    let tops: Vec<[usize; 3]> = tops.map(|top| top.map(|v| v as usize)).collect();
    let vertices = numga.rows::<4>(&format!("{scene}_vertices"));
    let vertices: Field<Point> = vertices.map(|[x, y, ..]| point(x, y)).collect();
    let mask = numga.numbers(mask).iter().map(|&m| m == 1.0).collect();
    let topology = Topology::new(vertices.len(), &tops).expect("numga's disk");
    (topology, vertices, mask)
}

/// The triangles of a topology, each as its sorted corners.
fn triangle_set(topology: &Topology<3>) -> BTreeSet<[usize; 3]> {
    let sorted = topology.simplices(2).map(|top| {
        let mut corners = [top[0], top[1], top[2]];
        corners.sort_unstable();
        corners
    });
    sorted.collect()
}

/// The slopes `Σ gradient · value at the corner` less `expected`, at their largest.
fn largest_slope_error(
    topology: &Topology<3>,
    gradients: &[Field<Vector>; 3],
    values: &Field<Scalar>,
    expected: Vector,
) -> f64 {
    let corners = topology.incidence(2, 0);
    let errors = (0..topology.len(2)).map(|f| {
        let corner = |k: usize| gradients[k].site(f) * values.site(corners.site(f, k));
        (corner(0) + corner(1) + corner(2) - expected).norm()
    });
    errors.fold(0.0, gax_numga_examples::testing::larger)
}

#[test]
fn the_named_elements_are_numgas() {
    let numga = numga();
    assert_eq!(by_readings(rod_direction()), numga.numbers("rod_direction"));
    assert_eq!(by_readings(time()), numga.numbers("time"));
    assert_eq!(by_readings(point(0.25, -1.5)), [0.25, -1.5, 0.0, 0.0]);
    assert_eq!(point(3.0, 4.0).antinorm(), 5.0);
    let excitations = planes().map(|plane| by_planes(vacuum(plane)));
    assert_eq!(excitations.as_flattened(), numga.numbers("vacuum"));
    assert_eq!(
        by_planes(axial_excitation()),
        numga.numbers("axial_excitation")
    );
    // The inertia of the current along each reading's dual, read by the duals.
    let momenta = readings().map(|reading| {
        let momentum = inertia(reading.hodge());
        readings().map(|dual| (momentum & dual.hodge()).s())
    });
    assert_eq!(momenta.as_flattened(), numga.numbers("inertia"));
}

#[test]
fn the_disks_are_numgas() {
    let numga = numga();
    let ours = [rod_scene(8), ring_scene(8)];
    let theirs = [("rod", "rod_mask"), ("ring", "ring_hole")];
    for ((topology, vertices, mask), (scene, key)) in ours.iter().zip(theirs) {
        let (their_topology, their_vertices, their_mask) = numgas_scene(&numga, scene, key);
        assert_eq!(vertices.len(), their_vertices.len(), "{scene}");
        for (i, (v, w)) in vertices.iter().zip(their_vertices.iter()).enumerate() {
            // The two libraries turn their spokes each in its own way: up to 1.5e-15 apart.
            all_close(
                &by_readings(v),
                &by_readings(w),
                1e-14,
                &format!("{scene} vertex {i}"),
            );
        }
        assert_eq!(mask, &their_mask, "{scene}");
        // As many triangles, and all but a few the same: where four vertices lie on one
        // circle the two triangulations may take either diagonal (two triangles each).
        let (ours, theirs) = (triangle_set(topology), triangle_set(&their_topology));
        assert_eq!(ours.len(), theirs.len(), "{scene}");
        let other = ours.difference(&theirs).count();
        assert!(
            other % 2 == 0 && 50 * other <= ours.len(),
            "{scene}: {other} others"
        );
    }
}

#[test]
fn the_rods_cooling_is_numgas() {
    let numga = numga();
    let (topology, vertices, in_rod) = numgas_scene(&numga, "rod", "rod_mask");
    let run = cooling_run(&topology, &vertices, &in_rod);
    scalars_are(&run.areas, numga.numbers("rod_areas"), 1e-15, "areas");
    let (across, up) = (x().hodge(), y().hodge());
    let slopes = run.gradients.iter().flat_map(Field::iter);
    let slopes: Vec<f64> = slopes
        .flat_map(|g| [(g & across).s(), (g & up).s()])
        .collect();
    all_close(&slopes, numga.numbers("rod_gradients"), 1e-12, "gradients");
    let (shares, applied_fields) = cooling_schedule();
    all_close(&shares, numga.numbers("superfluid_shares"), 1e-15, "shares");
    all_close(
        &applied_fields,
        numga.numbers("applied_fields"),
        1e-15,
        "applied fields",
    );

    assert_eq!(run.states.len() as f64, numga.numbers("recorded")[0]);
    let chosen = [0, 5, 20, 45, run.states.len() - 1].map(|i| &run.states[i]);
    let potentials = chosen
        .iter()
        .flat_map(|state| state.iter().map(|s| &s.potential));
    scalars_are(
        &chained(potentials),
        numga.numbers("potentials"),
        1e-12,
        "potentials",
    );
    // The supercurrent is the potential over the squared depth, 69 times its rounding.
    let supercurrents = chosen
        .iter()
        .flat_map(|state| state.iter().map(|s| &s.supercurrent));
    scalars_are(
        &chained(supercurrents),
        numga.numbers("supercurrents"),
        1e-10,
        "supercurrents",
    );

    let field_of =
        |state: usize| magnetic_field(&topology, &run.gradients, &run.states[state][0].potential);
    let first = field_of(0);
    let (xz, yz) = (vacuum(x() ^ z()), vacuum(y() ^ z()));
    let parts: Vec<f64> = first
        .iter()
        .flat_map(|b| [(b & xz).s(), (b & yz).s()])
        .collect();
    all_close(
        &parts,
        numga.numbers("first_field"),
        1e-12,
        "the first field",
    );
    let held = field_of((N_NORMAL + N_COOLING + N_HELD - 1) / N_SUBSTEPS);
    for (field, depths, strengths) in [
        (&first, "profile_depths", "profile_strengths"),
        (&held, "held_depths", "held_strengths"),
    ] {
        let profile = radial_profile(&topology, &vertices, field, 0.25);
        let (ours_depths, ours_strengths): (Vec<f64>, Vec<f64>) = profile.into_iter().unzip();
        all_close(&ours_depths, numga.numbers(depths), 1e-14, depths);
        all_close(&ours_strengths, numga.numbers(strengths), 1e-12, strengths);
    }
}

#[test]
fn the_rings_quanta_are_numgas() {
    let numga = numga();
    let (topology, vertices, in_hole) = numgas_scene(&numga, "ring", "ring_hole");
    let areas = triangle_areas(&topology, &vertices);
    let gradients = simplex_gradients(&topology, &vertices);
    scalars_are(&areas, numga.numbers("ring_areas"), 1e-15, "areas");
    let screening = Screening::new(&topology, &areas, &gradients, &in_hole, PENETRATION_DEPTH);
    let trapped = TRAPPED_QUANTA.map(|quanta| screening.field(quanta, 0.0));
    scalars_are(
        &chained(&trapped),
        numga.numbers("trapped_fields"),
        1e-12,
        "trapped fields",
    );
    let applied = [(0.0, 0.5), (1.0, 0.5), (2.0, 1.0)].map(|(q, field)| screening.field(q, field));
    let theirs = numga.numbers("applied_ring_fields");
    scalars_are(
        &chained(&applied),
        theirs,
        1e-12,
        "fields in an applied field",
    );
    let flux_of = |field: &Field<Scalar>| flux(&topology, &areas, field);
    all_close(
        &trapped.each_ref().map(flux_of),
        numga.numbers("trapped_flux"),
        1e-12,
        "flux",
    );

    let candidates: Vec<f64> = (0..N_CANDIDATES).map(|q| q as f64).collect();
    let retained = equilibrium_quanta(
        &topology,
        &areas,
        &gradients,
        &in_hole,
        PENETRATION_DEPTH,
        &screening,
        &candidates,
        &linspace(0.0, 1.5, 5),
    );
    assert_eq!(retained, numga.numbers("retained_quanta"));
    let fluxes: Vec<f64> = retained
        .iter()
        .map(|&q| flux_of(&screening.field(q, 0.0)))
        .collect();
    all_close(
        &fluxes,
        numga.numbers("retained_flux"),
        1e-12,
        "retained flux",
    );
}

/// numga's `test_rod_and_ring_scenarios`, less its drawing (`it_draws`): on disks of eight
/// divisions the areas are positive, the gradients give the heights their slope `y` to
/// `1e-10`, the first state's profile has depths and strengths above zero, and no cooling
/// field leaves a negative flux in the ring.
#[test]
fn rod_and_ring_scenarios() {
    let (topology, vertices, in_rod) = rod_scene(8);
    let run = cooling_run(&topology, &vertices, &in_rod);
    assert!(run.areas.iter().all(|area| area.s() > 0.0));
    assert!(largest_slope_error(&topology, &run.gradients, &run.heights, y()) < 1e-10);
    let field = magnetic_field(&topology, &run.gradients, &run.states[0][0].potential);
    let profile = radial_profile(&topology, &vertices, &field, 0.25);
    assert!(!profile.is_empty());
    assert!(
        profile
            .iter()
            .all(|&(depth, strength)| depth >= 0.0 && strength > 0.0)
    );

    let (topology, vertices, in_hole) = ring_scene(8);
    let areas = triangle_areas(&topology, &vertices);
    let gradients = simplex_gradients(&topology, &vertices);
    let screening = Screening::new(&topology, &areas, &gradients, &in_hole, PENETRATION_DEPTH);
    let candidates: Vec<f64> = (0..N_CANDIDATES).map(|q| q as f64).collect();
    let retained = equilibrium_quanta(
        &topology,
        &areas,
        &gradients,
        &in_hole,
        PENETRATION_DEPTH,
        &screening,
        &candidates,
        &linspace(0.0, 1.5, 5),
    );
    let retained_flux = retained
        .iter()
        .map(|&q| flux(&topology, &areas, &screening.field(q, 0.0)));
    assert!(retained_flux.into_iter().all(|flux| flux >= -1e-6));
}

/// The checks of numga's `main` on the rod of `n_divisions`: the gradients give the heights
/// their slope; the cold superconductor's field decays from the surface over the London depth,
/// within a tenth; and at the end, the field off, the superconductor's core holds no potential
/// and the perfect conductor's holds the field it was cooled in (both to 0.02).
fn the_superconductor_expels_what_the_perfect_conductor_keeps(n_divisions: usize) {
    let (topology, vertices, in_rod) = rod_scene(n_divisions);
    let run = cooling_run(&topology, &vertices, &in_rod);
    assert!(largest_slope_error(&topology, &run.gradients, &run.heights, y()) < 1e-10);

    let held_index = (N_NORMAL + N_COOLING + N_HELD - 1) / N_SUBSTEPS;
    let held_field = magnetic_field(
        &topology,
        &run.gradients,
        &run.states[held_index][0].potential,
    );
    let profile = radial_profile(&topology, &vertices, &held_field, RADIAL_WIDTH);
    let shallow: Vec<(f64, f64)> = profile
        .into_iter()
        .filter(|(depth, _)| *depth > 0.05 && *depth < 0.4)
        .map(|(depth, strength)| (depth, strength.ln()))
        .collect();
    let count = shallow.len() as f64;
    let mean_depth = shallow.iter().map(|p| p.0).sum::<f64>() / count;
    let mean_log = shallow.iter().map(|p| p.1).sum::<f64>() / count;
    let offsets = shallow
        .iter()
        .map(|(depth, log)| (depth - mean_depth, log - mean_log));
    let (square, cross) = offsets.fold((0.0, 0.0), |(square, cross), (d, l)| {
        (square + d * d, cross + d * l)
    });
    let decay_length = -square / cross;
    assert!(
        (decay_length - PENETRATION_DEPTH).abs() < 0.1 * PENETRATION_DEPTH,
        "{decay_length}"
    );

    let [superconductor, perfect_conductor] = &run.states[run.states.len() - 1];
    for (v, vertex) in vertices.iter().enumerate() {
        if vertex.antinorm() < 0.6 {
            assert!(superconductor.potential.site(v).s().abs() < 0.02);
            let kept = perfect_conductor.potential.site(v) - run.heights.site(v);
            assert!(kept.s().abs() < 0.02);
        }
    }
}

/// numga's `main`, the rod, at half numga's divisions: there the cooling takes two seconds (the
/// decay length comes to 0.127 against the depth of 0.12).
#[test]
fn the_rod_expels_the_field_at_half_size() {
    the_superconductor_expels_what_the_perfect_conductor_keeps(N_DIVISIONS / 2);
}

/// numga's `main`, the rod, at numga's size: 8687 vertices, and one factorization for each of
/// the 122 superfluid shares of the schedule, 0.15 s each.
#[test]
#[ignore = "19 s: 122 sparse factorizations of 8382 unknowns"]
fn the_rod_expels_the_field_at_numgas_size() {
    the_superconductor_expels_what_the_perfect_conductor_keeps(N_DIVISIONS);
}

/// numga's `main`, the ring at its size: one, two and three trapped quanta carry their flux
/// through the disk to 2 %, and the cooling fields up to 1.9 leave none, one or two quanta.
#[test]
fn the_ring_holds_whole_quanta() {
    let (topology, vertices, in_hole) = ring_scene(N_RING_DIVISIONS);
    let areas = triangle_areas(&topology, &vertices);
    let gradients = simplex_gradients(&topology, &vertices);
    let screening = Screening::new(&topology, &areas, &gradients, &in_hole, PENETRATION_DEPTH);
    for quanta in TRAPPED_QUANTA {
        let trapped_flux = flux(&topology, &areas, &screening.field(quanta, 0.0));
        assert!(
            (trapped_flux - quanta).abs() < 0.02 * quanta,
            "{quanta}: {trapped_flux}"
        );
    }
    let candidates: Vec<f64> = (0..N_CANDIDATES).map(|q| q as f64).collect();
    let retained = equilibrium_quanta(
        &topology,
        &areas,
        &gradients,
        &in_hole,
        PENETRATION_DEPTH,
        &screening,
        &candidates,
        &linspace(0.0, LARGEST_COOLING_FIELD, N_COOLING_FIELDS),
    );
    let kinds: BTreeSet<u8> = retained.iter().map(|&q| q as u8).collect();
    assert_eq!(kinds, BTreeSet::from([0, 1, 2]));
    assert!(
        retained.is_sorted(),
        "a stronger field leaves no fewer quanta"
    );
}

#[test]
fn it_draws() {
    let shown = super::shown(10, 10);
    gax_numga_examples::app::assert_draws_with(super::draw, &shown, 0.3);
}
