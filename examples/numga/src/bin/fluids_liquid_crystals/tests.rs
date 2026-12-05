//! numga's test of the example, the checks of its `main()` and `dense()`, and the port's own
//! against the oracle's numbers and against gax's derivative.

use std::collections::BTreeMap;

use gax::field::{Field, gradient_of_sum};
use gax::{ApproxEq, Real, vga2d};

use crate::nematic::{
    Film, Order, Plane, Point, Scalar, Turn, Wave, alignment, disordered_alignment, squared_order,
    turn_slope, x_axis, xy,
};
use crate::scenes::{
    ACTIVITIES, BULK, DENSE_ACTIVITY, DENSE_HALF_WIDTH, ELASTIC, HALF_WIDTH, N_DENSE_SIDE,
    N_FRAMES, N_RELAXATION_FRAMES, N_RELAXATION_SUBSTEPS, N_SIDE, N_SUBSTEPS, ROTATION_STEP, SEED,
    SOFTNESS, TIME_STEP, WAVE_NUMBER, crowded, energies, film, pair, place, strained,
};

/// numga's numbers on the film of 7 by 7 vertices (`fixture.txt`, written by
/// `docs/research/experiments/numga_fluids_quantum_fixtures.py`): per key, a list.
fn numga() -> BTreeMap<&'static str, Vec<f64>> {
    let lines = include_str!("fixture.txt")
        .lines()
        .filter(|l| !l.starts_with('#'));
    lines
        .map(|l| {
            let mut words = l.split(' ');
            let key = words.next().unwrap();
            (key, words.map(|w| w.parse().unwrap()).collect())
        })
        .collect()
}

/// The point across the plane `y = 0`.
fn y_axis() -> Point {
    place(0.0, 1.0)
}

/// A list of the oracle's as points, each by its readings `x &` and `y &`.
fn points_of(list: &[f64]) -> Field<Point> {
    let (pairs, _) = list.as_chunks::<2>();
    pairs
        .iter()
        .map(|&[across, up]| place(across, up))
        .collect()
}

/// A list of the oracle's as alignments, each by the readings of its images of the two axes.
fn orders_of(list: &[f64]) -> Field<Order> {
    let (fours, _) = list.as_chunks::<4>();
    let (across, up) = (Plane::new(1.0, 0.0), Plane::new(0.0, 1.0));
    let orders = fours.iter().map(|&[xx, yx, xy, yy]| {
        place(xx, yx) * (across & <Point>::slot()) + place(xy, yy) * (up & <Point>::slot())
    });
    orders.collect()
}

/// A list of the oracle's as numbers.
fn scalars_of(list: &[f64]) -> Field<Scalar> {
    list.iter().map(|&v| Scalar::new(v)).collect()
}

/// The largest difference between two fields' sites.
#[track_caller]
fn largest_difference<X: gax::Extensor + ApproxEq>(ours: &Field<X>, theirs: &Field<X>) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    let sites = ours.iter().zip(theirs.iter());
    sites.fold(0.0, |most, (p, q)| most.max(p.max_abs_diff(&q)))
}

/// Whether two fields' sites are within `tolerance` of each other.
#[track_caller]
fn assert_near<X: gax::Extensor + ApproxEq>(ours: &Field<X>, theirs: &Field<X>, tolerance: f64) {
    let miss = largest_difference(ours, theirs);
    assert!(miss < tolerance, "a miss of {miss:e}");
}

/// The one wave of numga's test: along `x`, of the scenario's wave number, aligning `x`.
fn one_wave() -> [Wave; 1] {
    [Wave {
        wavevector: Plane::new(WAVE_NUMBER, 0.0),
        phase: 0.0,
        amplitude: alignment(x_axis(), 1.0),
    }]
}

/// numga's `test_one_step_runs_and_draws`: on a film of 3 by 3 vertices the pair's free
/// energy is finite, its windings are taken, a step of the relaxation by turns and a step of
/// the passive evolution of the one-wave film run, and frames draw.
#[test]
fn one_step_runs_and_draws() {
    let film = film(3, HALF_WIDTH);
    let pair_order = pair(&film);
    let disordered = disordered_alignment(&film.vertices, &one_wave(), SOFTNESS);
    assert!(film.free_energy(&pair_order).s().is_finite());
    assert_eq!(film.windings(&pair_order, x_axis()).len(), 8);
    let turned = film.turn_relaxation(pair_order, ROTATION_STEP, 2, 1);
    let driven = film.evolution(ACTIVITIES[0], disordered, TIME_STEP, 2, 1);
    assert_eq!((turned.len(), driven.len()), (2, 2));
    let shown = crate::Shown::new(3, 3, 2);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.0);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.05);
}

/// The port's check: the oracle's numbers on the film of 7 by 7 vertices
/// (`shapes::box2` has numga's vertices and triangles in numga's order). The pair's
/// alignment and the one-wave film's, the dual areas, and of the pair the free energy, the
/// molecular field, the slope along the unit turn, the windings (minus a half and plus a
/// half at the two defects' triangles, none elsewhere), a step of the relaxation by turns,
/// the active velocity, the rate and a midpoint step at activity 0.4, each to `1e-14`.
#[test]
fn the_small_film_is_numgas() {
    let numga = numga();
    let film = film(7, HALF_WIDTH);
    assert_near(&film.vertices, &points_of(&numga["vertices"]), 1e-15);
    // numga's pair, through its logarithm and exponential in JAX, is traceless to `7e-14`,
    // and the port's is `8.5e-14` from it.
    assert_near(&pair(&film), &orders_of(&numga["pair"]), 1e-12);
    // What follows starts from numga's own pair, so that each number is of the same
    // alignment: the misses are below `3e-16`.
    let order = orders_of(&numga["pair"]);
    let disordered = disordered_alignment(&film.vertices, &one_wave(), SOFTNESS);
    assert_near(&disordered, &orders_of(&numga["disordered"]), 1e-14);
    assert_near(&film.dual_areas, &scalars_of(&numga["dual_areas"]), 1e-14);
    let energy = film.free_energy(&order);
    assert!(
        energy.abs_diff_eq(&Scalar::new(numga["energy"][0]), 1e-13),
        "{energy:?}"
    );
    let molecular = film.molecular_field(&order);
    assert_near(&molecular, &orders_of(&numga["molecular"]), 1e-14);
    let slopes = order.zip_with(&molecular, |order, molecular| {
        turn_slope(order, molecular).of(xy())
    });
    assert_near(&slopes, &scalars_of(&numga["turn_slope"]), 1e-14);
    let charges = film.charges(&order, x_axis());
    assert_near(&charges, &scalars_of(&numga["windings"]), 1e-14);
    let wound: Vec<f64> = charges
        .iter()
        .map(|q| q.s())
        .filter(|q| q.abs() > 0.25)
        .collect();
    assert_eq!(wound.len(), 2);
    assert!((wound[0] + 0.5).abs() < 1e-14 && (wound[1] - 0.5).abs() < 1e-14);
    let turned = film.turn_relaxation(order.clone(), ROTATION_STEP, 2, 1);
    assert_near(&turned[1], &orders_of(&numga["turned"]), 1e-14);
    let velocity = film.active_velocity(0.4, &order);
    assert_near(&velocity, &points_of(&numga["velocity"]), 1e-14);
    let rate = film.rate(0.4, &order);
    assert_near(&rate, &orders_of(&numga["rate"]), 1e-14);
    let driven = film.evolution(0.4, order, TIME_STEP, 2, 1);
    assert_near(&driven[1], &orders_of(&numga["driven"]), 1e-14);
}

/// The checks of numga's `main()`, at its size (49 by 49 vertices).
///
/// - Relaxing by turns from the imprinted turn, the free energy never rises from a frame to
///   the next (61 frames), and the order's strength is kept: `tr Q²` at every vertex, `1e-6`.
/// - The passive film's energy never rises (91 frames), and at its end no triangle winds
///   (below 0.01 of a turn): the pair has met and annihilated.
#[test]
fn the_runs_of_numgas_main() {
    let film = film(N_SIDE, HALF_WIDTH);
    let never_rises = |states: &[Field<Order>]| {
        let energies = energies(&film, states);
        energies.windows(2).all(|pair| pair[1].s() <= pair[0].s())
    };
    let relaxing = film.turn_relaxation(
        strained(&film),
        ROTATION_STEP,
        N_RELAXATION_FRAMES,
        N_RELAXATION_SUBSTEPS,
    );
    assert!(never_rises(&relaxing));
    let (first, last) = (&relaxing[0], relaxing.last().unwrap());
    let kept = first.iter().zip(last.iter());
    assert!(
        kept.fold(0.0f64, |most, (p, q)| most
            .max((squared_order(p) - squared_order(q)).abs()))
            < 1e-6
    );

    let passive = film.evolution(ACTIVITIES[0], pair(&film), TIME_STEP, N_FRAMES, N_SUBSTEPS);
    assert!(never_rises(&passive));
    assert_eq!(film.defects(&passive[0], x_axis()).len(), 2);
    let windings = film.windings(passive.last().unwrap(), x_axis());
    assert!(windings.iter().all(|winding| winding.norm() < 0.01));
}

/// The checks of numga's `dense()`, at its size (65 by 65 vertices, 91 frames at activity
/// 1.2): the energies are finite, and the last alignment is traceless at every vertex,
/// `1e-6`. The crowded film starts with many defects of both charges, whose charges sum to
/// the winding of its rim.
#[test]
fn the_crowded_film() {
    let film = film(N_DENSE_SIDE, DENSE_HALF_WIDTH);
    let initial = crowded(&film, SEED);
    let defects = film.defects(&initial, x_axis());
    assert!(defects.len() > 10, "{}", defects.len());
    assert!(
        defects
            .iter()
            .all(|(_, charge)| (charge.s().abs() - 0.5).abs() < 1e-9)
    );
    let states = film.evolution(DENSE_ACTIVITY, initial, TIME_STEP, N_FRAMES, N_SUBSTEPS);
    assert!(
        energies(&film, &states)
            .iter()
            .all(|energy| energy.s().is_finite())
    );
    let last = states.last().unwrap();
    assert!(last.iter().all(|order| order.trace().abs() < 1e-6));
}

/// The image of the reference axis: all of a symmetric traceless alignment, `Q(p) = u p̄`
/// in complex numbers.
fn axes_of(order: &Field<Order>) -> Field<Point> {
    order.map(|order| order.of(x_axis()))
}

// FINDING: `field::gradient_of_sum` takes fields of slotless sites only, so the energy is not
// differentiated over the alignments (maps) themselves but over their axis images
// `u = Q(x*)`, which hold all of a symmetric traceless map of the plane.
/// A vertex's bulk well over any number, of the alignment's axis image `u`:
/// `tr Q² = 2 |u|²`.
fn well<T: Real>(u: vga2d::intrinsic::Vector<(), T>, area: f64) -> T {
    let departure = u.norm_squared() * T::from_f64(2.0) - T::from_f64(0.5);
    departure * departure * T::from_f64(BULK * area / 2.0)
}

/// A triangle's elastic energy over any number, of its corners' axis images:
/// `tr(Q_i Q_j) = 2 u_i · u_j`, coupled by the triangle's stiffness.
fn distortion<T: Real>(us: [vga2d::intrinsic::Vector<(), T>; 3], couplings: [[f64; 3]; 3]) -> T {
    let mut sum = T::from_f64(0.0);
    for i in 0..3 {
        for j in 0..3 {
            let paired = (us[i].hodge_inverse() & us[j]).s();
            sum = sum + paired * T::from_f64(ELASTIC * couplings[i][j]);
        }
    }
    sum
}

/// Each triangle's corners and its stiffness couplings, area times the gradients' pairing.
fn triangles_of(film: &Film) -> (Vec<[usize; 3]>, Vec<[[f64; 3]; 3]>) {
    let faces: Vec<[usize; 3]> = film
        .topology
        .simplices(2)
        .map(|f| [f[0], f[1], f[2]])
        .collect();
    let couplings = (0..faces.len())
        .map(|f| {
            let gradients = [0, 1, 2].map(|k| film.gradients[k].site(f));
            gradients.map(|to| gradients.map(|from| ((to & from.hodge()) * film.areas.site(f)).s()))
        })
        .collect();
    (faces, couplings)
}

/// The molecular field numga writes out by hand is minus the free energy's slope per area,
/// by `field::gradient_of_sum` (jets over each vertex's well and each triangle's distortion,
/// as functions of the alignments' axis images): along any change `δu` of an image the
/// energy's slope is `−2 A H(x*) · δu`, the trace of the field with the alignment's change.
#[test]
fn the_molecular_field_is_minus_the_energys_slope() {
    let film = film(9, HALF_WIDTH);
    let order = strained(&film);
    let axes = axes_of(&order);
    let sites: Vec<[usize; 1]> = (0..axes.len()).map(|v| [v]).collect();
    let (faces, couplings) = triangles_of(&film);
    let (wells, well_slopes) =
        gradient_of_sum(&sites, |v, [u]| well(u, film.dual_areas.site(v).s()), &axes);
    let (elastic, elastic_slopes) =
        gradient_of_sum(&faces, |f, us| distortion(us, couplings[f]), &axes);
    let energy = film.free_energy(&order).s();
    assert!(
        (wells + elastic - energy).abs() < 1e-12 * energy.abs(),
        "{wells} {elastic} {energy}"
    );
    let molecular = film.molecular_field(&order);
    let mut largest = 0.0f64;
    for v in 0..axes.len() {
        let field = molecular.site(v).of(x_axis()).hodge_inverse();
        for along in [x_axis(), y_axis()] {
            let slope = well_slopes.site(v).of(along) + elastic_slopes.site(v).of(along);
            let by_hand = (field & along) * (-2.0 * film.dual_areas.site(v).s());
            assert!(slope.abs_diff_eq(&by_hand, 1e-12), "{slope:?} {by_hand:?}");
            largest = largest.max(slope.s().abs());
        }
    }
    assert!(largest > 0.01, "{largest}");
}

/// numga's `turn_slope` is the free energy's slope along a local turn of the molecules, per
/// area, by `field::gradient_of_sum` over a turn at each vertex (numga only draws this
/// comparison, against a sweep of virtual turns). A turn `B` moves the alignment by the
/// rotor `exp(−B / 2)` on both of its sides, so its axis image by `exp(−B)`.
#[test]
fn the_turn_slope_is_the_energys_slope_along_a_turn() {
    let film = film(9, HALF_WIDTH);
    let order = strained(&film);
    let axes = axes_of(&order);
    let turns: Field<Turn> = Field::zeros(axes.len());
    let sites: Vec<[usize; 1]> = (0..axes.len()).map(|v| [v]).collect();
    let (faces, couplings) = triangles_of(&film);
    fn turned<T: Real>(u: Point, turn: vga2d::Bivector<(), T>) -> vga2d::intrinsic::Vector<(), T> {
        (-turn).exp() >> u.map_coefs(T::from_f64)
    }
    let (_, well_slopes) = gradient_of_sum(
        &sites,
        |v, [turn]| well(turned(axes.site(v), turn), film.dual_areas.site(v).s()),
        &turns,
    );
    let (_, elastic_slopes) = gradient_of_sum(
        &faces,
        |f, turns| {
            let us = [0, 1, 2].map(|k| turned(axes.site(faces[f][k]), turns[k]));
            distortion(us, couplings[f])
        },
        &turns,
    );
    let molecular = film.molecular_field(&order);
    let mut largest = 0.0f64;
    for v in 0..axes.len() {
        let slope = well_slopes.site(v).of(xy()) + elastic_slopes.site(v).of(xy());
        let by_hand =
            turn_slope(order.site(v), molecular.site(v)).of(xy()) * film.dual_areas.site(v);
        assert!(slope.abs_diff_eq(&by_hand, 1e-12), "{slope:?} {by_hand:?}");
        largest = largest.max(slope.s().abs());
    }
    assert!(largest > 0.01, "{largest}");
}

/// A corner's gradient reads one from the facing side to the corner and nothing along that
/// side, and the triangles' areas fill the film.
#[test]
fn a_gradient_reads_one_at_its_corner() {
    let film = film(5, HALF_WIDTH);
    let whole: Scalar = film.areas.sum();
    assert!(whole.approx_eq(&Scalar::new(4.0 * HALF_WIDTH * HALF_WIDTH), 1e-14));
    for (f, face) in film.topology.simplices(2).enumerate() {
        for k in 0..3 {
            let gradient = film.gradients[k].site(f);
            let corner = film.vertices.site(face[k]);
            let (a, b) = (
                film.vertices.site(face[(k + 1) % 3]),
                film.vertices.site(face[(k + 2) % 3]),
            );
            assert!((gradient & (corner - a)).abs_diff_eq(&Scalar::new(1.0), 1e-14));
            assert!((gradient & (b - a)).abs_diff_eq(&Scalar::zero(), 1e-14));
        }
    }
}
