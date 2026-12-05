//! numga's two tests of the example, the oracle's numbers on a tank of 5 by 4 vertices (the
//! strips are numbered as numga numbers them, so every vertex and triangle compares entry by
//! entry), what numga's own pairing of the strips does at the seam, and the checks of numga's
//! `main` on the run.

use super::quantities::*;
use super::saltfingers::*;
use super::scenes::*;
use gax::ApproxEq;
use gax::field::{Field, SparseMap};
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::signal::{phasor, wave};
use gax_numga_examples::testing::{close, larger};

/// numga's operators and states on `tank(5, 4)`, its `tank_operators` and `fingering` run on
/// the strips paired by position (`numga_saltfingers.py`).
fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_saltfingers.txt"
    )))
}

/// A field of numbers against the oracle's list, each within `tol` times the list's largest.
fn scalars_are(ours: &Field<Scalar>, theirs: &[f64], tol: f64, what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    let scale = theirs.iter().map(|x| x.abs()).fold(1.0, larger);
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(
            close(a.s(), *b, tol * scale),
            "{what} {i}: {} against {b}",
            a.s()
        );
    }
}

/// A field of points against the oracle's readings `x y w v m s n` of each.
fn points_are(ours: &Field<Point>, theirs: impl Iterator<Item = [f64; 7]>, tol: f64, what: &str) {
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(
            a.abs_diff_eq(&Point::from_coeffs(b), tol),
            "{what} {i}: {a:?} against {b:?}"
        );
    }
}

/// A vertex form against the oracle's matrix, row after row.
fn form_is(ours: &SparseMap<Scalar>, theirs: &[f64], tol: f64, what: &str) {
    let (rows, columns) = ours.shape();
    let mut dense = vec![0.0; rows * columns];
    for (row, column, cell) in ours.couplings() {
        dense[row * columns + column] += cell.s();
    }
    let scale = theirs.iter().map(|x| x.abs()).fold(1.0, larger);
    assert_eq!(dense.len(), theirs.len(), "{what}");
    for (i, (a, b)) in dense.iter().zip(theirs).enumerate() {
        assert!(close(*a, *b, tol * scale), "{what} {i}: {a} against {b}");
    }
}

/// A field on the vertices that is no special case.
fn waves(vertices: usize, value: impl Fn(f64) -> f64) -> Field<Scalar> {
    Field::from_fn(vertices, |v| Scalar::new(value(v as f64)))
}

#[test]
fn the_named_elements_are_numgas() {
    let numga = numga();
    // A point's coefficients are its readings, in the order `x y w v m s n`.
    let p = Point::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let read = [
        x() & p,
        y() & p,
        w() & p,
        v() & p,
        m() & p,
        s() & p,
        n() & p,
    ];
    assert_eq!(read.map(|r| r.s()), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let units = [
        (volume(), "volume"),
        (mass(), "mass"),
        (entropy(), "entropy"),
        (salt(), "salt"),
    ];
    for (unit, name) in units {
        assert_eq!(unit.c, numga.numbers(name), "{name}");
    }
    // The join of the origin and the two directions with the four units, in numga's sign.
    let [length, height] = directions();
    let joined = origin() & length & height & unread();
    assert_eq!([joined.s()], numga.numbers("unread_joined"));
    let scene = scene(5, 4);
    points_are(&scene.vertices, numga.rows("vertices"), 1e-15, "vertices");
}

/// numga's `test_gravity_pulls_mass_alone`: gravity's drive pulls a unit of mass down and
/// leaves volume, entropy and salt alone.
#[test]
fn gravity_pulls_mass_alone() {
    let pull = -(y() ^ m());
    let parts = [
        (mass(), -1.0),
        (volume(), 0.0),
        (entropy(), 0.0),
        (salt(), 0.0),
    ];
    for (part, expected) in parts {
        let reading = (y() & pull.commutator(part)).s();
        assert!((reading - expected).abs() < 1e-12, "{reading} {expected}");
    }
}

#[test]
fn the_operators_are_numgas() {
    let numga = numga();
    let scene = scene(5, 4);
    let Tank {
        forms,
        conduction,
        diffusion,
    } = &scene.tank;
    scalars_are(
        &forms.dual_areas,
        numga.numbers("dual_areas"),
        1e-15,
        "dual areas",
    );
    form_is(&forms.kinetic, numga.numbers("kinetic"), 1e-14, "kinetic");
    // numga writes this form as `kinetic · vorticity`, convection as the vorticity's square
    // over the dual cells: the kinetic form is symmetric, so they are one.
    form_is(&forms.viscous, numga.numbers("viscous"), 1e-14, "viscous");
    form_is(conduction, numga.numbers("conduction"), 1e-14, "conduction");
    form_is(diffusion, numga.numbers("diffusion"), 1e-14, "diffusion");
    // The outflow of whole parcels, read in all seven readings.
    let stream = waves(20, |i| wave(1.0 + i));
    let warmth = forms
        .corner_mean
        .weigh(&waves(20, |i| phasor(0.5 * i).e20()));
    let saltiness = forms.corner_mean.weigh(&waves(20, |i| wave(0.7 * i)));
    let parcels = warmth.zip_with(&saltiness, |warmth, saltiness| {
        CONSTANTS.parcel(warmth, saltiness)
    });
    points_are(&parcels, numga.rows("parcels"), 1e-15, "parcels");
    let velocity = forms.stream_velocity.of(&stream);
    let flux = velocity.zip_with(&parcels, |velocity, parcel| velocity & parcel);
    let outflow = forms.cell_outflow.of(&flux);
    points_are(&outflow, numga.rows("cell_outflow"), 1e-13, "outflow");
}

#[test]
fn the_run_is_numgas() {
    let numga = numga();
    let scene = scene(5, 4);
    let (temperature, salinity) = layer_profiles(&scene.heights(), DISTURBANCE, |v| {
        phasor(3.0 * v as f64).e20()
    });
    let states = scene.states(temperature, salinity, 4, 2);
    assert_eq!(states.len(), 3);
    for (frame, state) in states.iter().enumerate() {
        let theirs = |name: &str| numga.numbers(&format!("{name}_{frame}")).to_vec();
        // The stream function misses by 1.1·10⁻¹¹ of its 2·10⁻³: its load is a sum of the
        // corners' works, each of gravity's size (3.5·10⁹), which cancels to that times
        // round-off, and numga sums the corners in another order.
        scalars_are(&state.stream, &theirs("stream"), 1e-10, "stream");
        scalars_are(
            &state.temperature,
            &theirs("temperature"),
            1e-13,
            "temperature",
        );
        scalars_are(&state.salinity, &theirs("salinity"), 1e-13, "salinity");
    }
}

/// The diffusion of the height on the free vertices: nothing where the strips are paired by
/// position, and numga's numbers at the seam where they are paired by index as numga pairs
/// them (`shared/fluids_strip.rs`).
#[test]
fn numgas_pairing_by_index_diffuses_at_the_seam() {
    let numga = numga();
    let scene = scene(5, 4);
    let interior = scene.strip.closed.interior(0);
    let heights = scene.heights();
    let on_free = |diffusion: &SparseMap<Scalar>| {
        let spreading = diffusion * &heights;
        Field::from_fn(interior.len(), |i| spreading.site(interior[i]))
    };
    let paired = on_free(&scene.tank.diffusion);
    assert!(paired.iter().all(|x| x.s().abs() < 1e-15), "{paired:?}");
    let by_index = tank_operators(
        &scene.strip.numga_closed(),
        &scene.strip.opened,
        &scene.vertices,
        DENSITY,
        PRANDTL,
        SALT_DIFFUSIVITY,
    );
    let theirs = numga.numbers("numga_seam");
    scalars_are(&on_free(&by_index.diffusion), theirs, 1e-15, "by index");
    let largest = theirs.iter().map(|x| x.abs()).fold(0.0, larger);
    assert!(largest > 0.03, "{largest}");
}

/// numga's `test_the_tank_steps_one_frame_and_draws`: the smallest tank steps and draws.
#[test]
fn the_tank_steps_one_frame_and_draws() {
    let shown = super::shown(3, 3);
    assert!(shown.frames() >= 2);
    gax_numga_examples::app::assert_draws_with(super::draw, &shown, 0.5);
}

/// The variance of a list of numbers about their mean.
fn variance(values: &[f64]) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64
}

/// The checks of numga's `main` on the last state of its run (136 by 69 vertices, 360 steps):
/// along the mid-depth line the salinity ranges over more than 0.9 of the contrast between
/// the layers, the fingers reaching through, and the temperature's variance there is under a
/// quarter of the salinity's, heat having leaked out of the fingers sideways. Both depend on
/// the noise, which is the crate's generator here and not numpy's, and both have room: with
/// this draw the range is 0.993 and the temperature's variance 0.11 of the salinity's.
#[test]
fn the_fingers_reach_through_the_interface_and_lose_their_heat() {
    let (scene, states) = fingers(N_ALONG, N_ACROSS);
    assert_eq!(states.len(), N_STEPS / N_STRIDE + 1);
    let last = &states[N_STEPS / N_STRIDE];
    let heights = scene.heights();
    let middle: Vec<usize> = (0..heights.len())
        .filter(|&v| (heights.site(v).s() - 0.5).abs() < 1e-12)
        .collect();
    assert_eq!(middle.len(), N_ALONG);
    let along =
        |field: &Field<Scalar>| -> Vec<f64> { middle.iter().map(|&v| field.site(v).s()).collect() };
    let (salinities, temperatures) = (along(&last.salinity), along(&last.temperature));
    let highest = salinities.iter().copied().fold(f64::NEG_INFINITY, larger);
    let lowest = -salinities
        .iter()
        .map(|s| -s)
        .fold(f64::NEG_INFINITY, larger);
    let (heat, salt) = (variance(&temperatures), variance(&salinities));
    let message = format!("range {}, variances {heat} {salt}", highest - lowest);
    assert!(highest - lowest > 0.9, "{message}");
    assert!(heat < salt / 4.0, "{message}");
    // The stream function is held at zero on the walls, and everything stayed finite.
    assert!(last.stream.iter().all(|x| x.s().is_finite()), "{message}");
}
