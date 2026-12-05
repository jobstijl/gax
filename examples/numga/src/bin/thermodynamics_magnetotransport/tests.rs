//! numga's tests of magnetotransport, the checks of its `main()`, and the port's own against
//! the oracle's numbers.

use gax::ApproxEq;
use gax::pga2d::Point;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::shared::thermodynamics_transport::{
    Bivector, Drive, Response, t, time, transport, x, y, y_direction,
};
use gax_numga_examples::testing::{close, near};

use crate::magneto::{Conductor, drift, hall_rotor, response, spin_plane, xs, xt, ys, yt};
use crate::scenes::{
    Bar, CONDUCTIVITY, INNER_RADIUS, LENGTH, N_COLUMNS, N_FRAMES, N_RINGS, N_ROWS, N_SECTORS,
    Readings, STRENGTH, bar, bar_readings, carriers, conductor_state, densities, interior_readings,
    magnetic, reversal, ring, ring_resistance, spin_carriers, spin_densities,
};

/// The carriers in equal densities.
const COMPENSATED: [f64; 2] = [0.5, 0.5];
/// numga's coarse bar.
const COARSE: (usize, usize) = (4, 12);

/// A drive's dissipation in a response, `drive & flux`.
fn dissipation(drive: Drive, response: Response) -> f64 {
    (drive & response.of(drive)).s()
}

/// numga's `test_each_kind_turns_by_its_own_rotor`: the scaled Hall rotors turn the electrons
/// and the holes by opposite Hall angles; at compensation a drive along the bar carries
/// charge along it and none across, and entropy across it and none along, more entropy
/// than charge.
#[test]
fn each_kind_turns_by_its_own_rotor() {
    for carrier in carriers() {
        let rotor = hall_rotor(magnetic(), &carrier).unit();
        let angle = rotor.log().scalar_product(spin_plane().reverse()).s();
        let expected = -carrier.valence * (carrier.mobility * STRENGTH).atan();
        assert!(close(angle, expected, 1e-12), "{angle} {expected}");
    }
    let flux = response(magnetic(), &carriers(), COMPENSATED, CONDUCTIVITY).of(xt());
    let (charge_along, charge_across) = ((xt() & flux).s(), (yt() & flux).s());
    let (entropy_along, entropy_across) = ((xs() & flux).s(), (ys() & flux).s());
    assert!(charge_across.abs() < 1e-12 * charge_along.abs());
    assert!(entropy_along.abs() < 1e-12 * entropy_across.abs());
    assert!(entropy_across.abs() > charge_along.abs());
}

/// numga's `compensated_bar`: the coarse bar at compensation under the current, with its
/// response.
fn compensated_bar() -> (Bar, Response, crate::magneto::Steady) {
    let bar = bar(COARSE.0, COARSE.1);
    let state = conductor_state(&bar.conductor, LENGTH, magnetic(), &carriers(), COMPENSATED);
    let transport_map = response(magnetic(), &carriers(), COMPENSATED, CONDUCTIVITY);
    (bar, transport_map, state)
}

/// numga's `test_moving_observer_reads_another_electric_field_and_the_same_dissipation`: an
/// observer moving along the bar reads the electric field across it mixed with the magnetic
/// field as Lorentz says, and the same dissipation on every triangle.
#[test]
#[allow(clippy::disallowed_methods)] // the Lorentz factors the reading is checked against
fn a_moving_observer_reads_another_electric_field_and_the_same_dissipation() {
    let (bar, transport_map, state) = compensated_bar();
    let conductor = &bar.conductor;
    let rapidity = 0.3f64;
    // FINDING: a versor `Boost = [1, ext]` declared in this algebra gets `>>` onto `Boost`,
    // `Magnetic` and `Scalar` only, not onto `Bivector` or `Trivector`, and without a
    // Multivector `boost * x * ~boost` has no kind to land in. The stand-in: the sandwich of
    // numga's rotor `exp(xt * rapidity / 2)` is `exp(rapidity * ad)` of the commutator with
    // its plane `xt`, which squares to one, so `ad³ = ad` and the series closes.
    macro_rules! boosted {
        ($x:expr) => {{
            let once = xt().commutator($x);
            $x + once * rapidity.sinh() + xt().commutator(once) * (rapidity.cosh() - 1.0)
        }};
    }
    let swept_across = y_direction() & time();
    // The electric field: the fall of the potentials' electrochemical part alone.
    let electric = conductor.drives(&state.electric.map(|p| t() * (p & time()).s()));
    for field in electric.iter() {
        let spacetime_field = Bivector::from(field) + Bivector::from(magnetic());
        let rest_reading = (spacetime_field & swept_across).s();
        let moving_reading = (boosted!(spacetime_field) & swept_across).s();
        let lorentz_reading = rapidity.cosh() * rest_reading + rapidity.sinh() * STRENGTH;
        assert!(close(moving_reading, lorentz_reading, 1e-10));
    }
    for drive in conductor.drives(&state.electric).iter() {
        let flux = transport::intrinsic::Trivector::from(transport_map.of(drive));
        let moving = (boosted!(Bivector::from(drive)) & boosted!(flux)).s();
        assert!(close(moving, (Bivector::from(drive) & flux).s(), 1e-10));
    }
}

/// numga's `test_hall_bar_at_compensation`: over five field strengths the coarse bar at
/// compensation shows no Hall voltage, and a resistance that rises with the field to more
/// than twice its value without one.
#[test]
fn hall_bar_at_compensation() {
    let bar = bar(COARSE.0, COARSE.1);
    let readings: Vec<Readings> = (0..5)
        .map(|k| spin_plane() * (STRENGTH * k as f64 / 4.0))
        .map(|field| conductor_state(&bar.conductor, LENGTH, field, &carriers(), COMPENSATED))
        .map(|state| bar_readings(&bar, &state))
        .collect();
    let largest = readings.iter().map(|r| r.resistance).fold(0.0, f64::max);
    assert!(readings.iter().all(|r| r.hall.abs() < 1e-12 * largest));
    assert!(
        readings
            .windows(2)
            .all(|w| w[1].resistance > w[0].resistance)
    );
    assert!(readings[4].resistance > 2.0 * readings[0].resistance);
}

/// numga's `test_response_reversed_in_the_field_is_its_adjugate`: the response in the field
/// is the adjugate of the response in the reversed field, and its own without a field; the
/// dissipation of 64 random drives is positive in all three, and the part of the response
/// that is odd in the field dissipates nothing.
#[test]
fn the_response_reversed_in_the_field_is_its_adjugate() {
    let mixed = [0.3, 0.7];
    let [reversed_field, zero_field, forward_field] = [-1.0, 0.0, 1.0].map(|sign| {
        response(
            spin_plane() * (sign * STRENGTH),
            &carriers(),
            mixed,
            CONDUCTIVITY,
        )
    });
    let scale = forward_field.max_abs_diff(&Response::zero());
    assert!(near(
        forward_field,
        reversed_field.adjugate(),
        1e-12 * scale
    ));
    assert!(near(zero_field, zero_field.adjugate(), 1e-12 * scale));
    let mut rng = rng(0);
    let drives: Vec<Drive> = (0..64)
        .map(|_| Drive::new(rng.normal(), rng.normal(), rng.normal(), rng.normal()))
        .collect();
    let mut largest = 0.0f64;
    for response in [reversed_field, zero_field, forward_field] {
        for &drive in &drives {
            assert!(dissipation(drive, response) > 0.0);
            largest = largest.max(dissipation(drive, response));
        }
    }
    let antisymmetric_part = (forward_field - reversed_field) * 0.5;
    for &drive in &drives {
        assert!(dissipation(drive, antisymmetric_part).abs() < 1e-12 * largest);
    }
}

/// numga's `test_readings_at_one_place`: the readings of an endless bar from the response
/// alone. One kind of carrier shows its Hall resistance `strength / valence` and unit
/// resistance; at compensation the Hall resistance vanishes and the Nernst signal peaks;
/// the Righi-Leduc ratio vanishes at both ends and at compensation.
#[test]
fn readings_at_one_place() {
    let readings: Vec<Readings> = (0..N_FRAMES).map(interior_readings).collect();
    let (middle, last) = (N_FRAMES / 2, N_FRAMES - 1);
    for (frame, carrier) in [0, last].into_iter().zip(carriers()) {
        assert!(close(
            readings[frame].hall,
            STRENGTH / carrier.valence,
            1e-9
        ));
        assert!(close(readings[frame].resistance, 1.0, 1e-9));
    }
    assert!(readings[middle].hall.abs() < 1e-9);
    assert_eq!(peak(&readings, |r| r.nernst.abs()), middle);
    for frame in [0, middle, last] {
        assert!(readings[frame].righi_leduc.abs() < 1e-10);
    }
}

/// The frame at which a reading is largest (the first, as numpy's `argmax`).
fn peak(readings: &[Readings], reading: impl Fn(&Readings) -> f64) -> usize {
    (0..readings.len()).fold(0, |best, k| {
        if reading(&readings[k]) > reading(&readings[best]) {
            k
        } else {
            best
        }
    })
}

/// The oracle's coarse bar and ring at three balances of the sweep (electrons alone, a
/// quarter of the way, compensation): the numbers of their triangles, the bar's five
/// readings and the ring's resistance.
fn fixture() -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let mut lines = include_str!("fixture.txt")
        .lines()
        .filter(|l| !l.starts_with('#'));
    let mut block = |name: &str| -> Vec<Vec<f64>> {
        let head = lines.next().expect("a block");
        let count: usize = head
            .strip_prefix(name)
            .unwrap_or_else(|| panic!("expected {name}, found {head}"))
            .trim()
            .parse()
            .expect("a count");
        let numbers = |l: &str| l.split(' ').map(|x| x.parse().expect("a number")).collect();
        lines.by_ref().take(count).map(numbers).collect()
    };
    let faces = block("faces").remove(0);
    let bar = block("bar");
    let ring = block("ring").into_iter().map(|r| r[0]).collect();
    (faces, bar, ring)
}

/// The crate's triangles of the two staggered lattices are as many as scipy's, and on them
/// the bar's readings and the ring's resistance are numga's at three balances, to `1e-10`
/// of values up to 3.4 (the Delaunay triangulations are unique, so the triangles are the
/// same set in another order). The port's check against the oracle.
#[test]
fn the_readings_are_numgas() {
    let (faces, bar_rows, ring_rows) = fixture();
    let (bar, ring) = (bar(COARSE.0, COARSE.1), ring(3, 16));
    assert_eq!(bar.conductor.sheet.topology.len(2), faces[0] as usize);
    assert_eq!(ring.sheet.topology.len(2), faces[1] as usize);
    let frames = [0, N_FRAMES / 4, N_FRAMES / 2];
    for ((frame, expected), resistance) in frames.into_iter().zip(bar_rows).zip(ring_rows) {
        let state = |conductor: &Conductor, span: f64| {
            conductor_state(conductor, span, magnetic(), &carriers(), densities(frame))
        };
        let found = bar_readings(&bar, &state(&bar.conductor, LENGTH)).all();
        for (found, expected) in found.into_iter().zip(expected) {
            assert!(close(found, expected, 1e-10), "{frame}: {found} {expected}");
        }
        let found = ring_resistance(&ring, &state(&ring, 1.0 - INNER_RADIUS));
        assert!(
            close(found, resistance, 1e-10),
            "{frame}: {found} {resistance}"
        );
    }
}

/// The checks of numga's `main()` on the balance sweep, at its size (a bar of 409 vertices
/// and a ring of 336, 75 frames).
#[test]
#[allow(clippy::disallowed_methods)] // the ring's resistance in closed form, a logarithm
fn the_balance_sweep_reads_as_numgas_main_checks() {
    let (bar, ring) = (bar(N_ROWS, N_COLUMNS), ring(N_RINGS, N_SECTORS));
    let state = |conductor: &Conductor, span: f64, frame: usize| {
        conductor_state(conductor, span, magnetic(), &carriers(), densities(frame))
    };
    let readings: Vec<Readings> = (0..N_FRAMES)
        .map(|frame| bar_readings(&bar, &state(&bar.conductor, LENGTH, frame)))
        .collect();
    let (middle, last) = (N_FRAMES / 2, N_FRAMES - 1);
    for (frame, carrier) in [0, last].into_iter().zip(carriers()) {
        assert!(close(readings[frame].resistance, 1.0, 1e-2));
        assert!(close(
            readings[frame].hall,
            STRENGTH / carrier.valence,
            2e-2 * STRENGTH
        ));
    }
    assert!(readings[middle].hall.abs() < 1e-12 * STRENGTH);
    assert_eq!(peak(&readings, |r| r.nernst.abs()), middle);
    for frame in [0, middle, last] {
        assert!(readings[frame].righi_leduc.abs() < 1e-10);
    }
    assert!(readings[middle / 2].righi_leduc * readings[last - middle / 2].righi_leduc < 0.0);
    // The ring's resistance is Corbino's at every balance.
    let corbino = (1.0 + STRENGTH * STRENGTH) * (1.0 / INNER_RADIUS).ln() / core::f64::consts::TAU;
    for frame in 0..N_FRAMES {
        let found = ring_resistance(&ring, &state(&ring, 1.0 - INNER_RADIUS, frame));
        assert!(
            close(found, corbino, 1e-2 * corbino),
            "{frame}: {found} {corbino}"
        );
    }
    // The readings from the response alone are the bar's, to a tenth.
    for (frame, measured) in readings.iter().enumerate() {
        let found = interior_readings(frame).all();
        for (found, measured) in found.into_iter().zip(measured.all()) {
            assert!(close(found, measured, 0.1), "{frame}: {found} {measured}");
        }
    }
}

/// The checks of numga's `main()` on the magnetization sweep, without a field: the
/// anomalous Hall resistance is the skew's tangent at full magnetization and nothing
/// without one, where the resistance peaks (the spin Hall effect); no Nernst signal; and
/// the response at the reversed magnetization is the adjugate.
#[test]
fn the_magnetization_sweep_reads_as_numgas_main_checks() {
    let bar = bar(N_ROWS, N_COLUMNS);
    let no_field = spin_plane() * 0.0;
    let readings: Vec<Readings> = (0..N_FRAMES)
        .map(|frame| {
            conductor_state(
                &bar.conductor,
                LENGTH,
                no_field,
                &spin_carriers(),
                spin_densities(frame),
            )
        })
        .map(|state| bar_readings(&bar, &state))
        .collect();
    let (middle, last) = (N_FRAMES / 2, N_FRAMES - 1);
    for (frame, carrier) in [0, last].into_iter().zip(spin_carriers()) {
        assert!(close(readings[frame].hall, carrier.skew, 2e-2));
    }
    assert!(readings[middle].hall.abs() < 1e-12);
    assert_eq!(peak(&readings, |r| r.resistance), middle);
    assert!(readings.iter().all(|r| r.nernst.abs() < 1e-10));
    let responses: Vec<Response> = (0..N_FRAMES)
        .map(|frame| {
            response(
                no_field,
                &spin_carriers(),
                spin_densities(frame),
                CONDUCTIVITY,
            )
        })
        .collect();
    let scale = responses
        .iter()
        .map(|r| r.max_abs_diff(&Response::zero()))
        .fold(0.0, f64::max);
    for (forward, backward) in responses.iter().zip(responses.iter().rev()) {
        assert!(near(*backward, forward.adjugate(), 1e-12 * scale));
    }
}

/// The reversal sweep that numga animates at compensation, as numbers (the port's check):
/// reversing the field reverses the Nernst signal and keeps the resistance, and the drifts
/// of a kind in the two fields are mirror images across the bar's axis.
#[test]
fn reversing_the_field_reverses_the_nernst_signal() {
    let bar = bar(COARSE.0, COARSE.1);
    let reading = |frame: usize| {
        let state = conductor_state(
            &bar.conductor,
            LENGTH,
            reversal(frame),
            &carriers(),
            COMPENSATED,
        );
        bar_readings(&bar, &state)
    };
    let (forward, none, backward) = (reading(0), reading(N_FRAMES / 2), reading(N_FRAMES - 1));
    assert!(forward.nernst.abs() > 1.0);
    assert!(close(forward.nernst, -backward.nernst, 1e-10));
    assert!(close(forward.resistance, backward.resistance, 1e-10));
    assert!(none.nernst.abs() < 1e-10 && none.resistance < forward.resistance);
    let electron = carriers()[0];
    let push = drift(magnetic(), &electron).of(xt());
    let mirrored = drift(spin_plane() * -STRENGTH, &electron).of(xt());
    assert!(close((x() & push).s(), (x() & mirrored).s(), 1e-15));
    assert!(close((y() & push).s(), -(y() & mirrored).s(), 1e-15));
    assert!((y() & push).s().abs() > 0.1);
}

/// What numga's current-driven animation shows at compensation, as numbers (the port's
/// check): in the middle of the bar the electrons and the holes drift opposite ways along
/// it and to the same edge across it (the Ettingshausen effect: both carry entropy there).
#[test]
fn at_compensation_both_kinds_drift_to_the_same_edge() {
    let (bar, _, state) = compensated_bar();
    let middle = Point::xy(LENGTH / 2.0, 0.0);
    let centres = bar.conductor.sheet.centres();
    let mut n_middle = 0;
    for (f, centre) in centres.iter().enumerate() {
        let offset = centre.to_vector() - middle.to_vector();
        if offset.e1().abs() > 0.5 || offset.e2().abs() > 0.25 {
            continue;
        }
        n_middle += 1;
        let [electrons, holes] = state
            .electric_drifts
            .each_ref()
            .map(|drifts| drifts.site(f));
        assert!((x() & electrons).s() < -0.1 && (x() & holes).s() > 0.1);
        assert!((y() & electrons).s() * (y() & holes).s() > 0.01);
    }
    assert!(n_middle > 8);
}

#[test]
fn a_frame_draws() {
    // numga's coarse scenes, a bar of 2 by 6 and a ring of 2 by 8.
    let scene = crate::Scene::new(2, 6, 2, 8);
    gax_numga_examples::app::assert_draws_with(crate::draw, &scene, 0.1);
}
