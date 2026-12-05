//! numga's two tests of the example, the oracle's numbers on a layer of 5 by 4 vertices (the
//! strips are numbered as numga numbers them, so every vertex and triangle compares entry by
//! entry), what numga's own pairing of the strips does at the seam, and the checks of the run.

use super::convection::*;
use super::quantities::*;
use super::scenes::*;
use gax::ApproxEq;
use gax::field::{Field, SparseMap};
use gax::pga2d;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::signal::{phasor, wave};
use gax_numga_examples::testing::{close, larger};

/// numga's operators and states on `layer(5, 4)`, its `forms` and `convecting` run on the
/// strips paired by position (`numga_convection.py`).
fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_convection.txt"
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

/// A field of points against the oracle's readings `x y w v m s` of each.
fn points_are(ours: &Field<Point>, theirs: impl Iterator<Item = [f64; 6]>, tol: f64, what: &str) {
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
    // A point's coefficients are its readings, in the order `x y w v m s`.
    let p = Point::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
    let read = [x() & p, y() & p, w() & p, v() & p, m() & p, s() & p];
    assert_eq!(read.map(|r| r.s()), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    for (unit, name) in [
        (volume(), "volume"),
        (mass(), "mass"),
        (entropy(), "entropy"),
    ] {
        assert_eq!(unit.c, numga.numbers(name), "{name}");
    }
    let [length, height] = directions();
    assert_eq!(length, Point::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    assert_eq!(height, Point::new(0.0, 1.0, 0.0, 0.0, 0.0, 0.0));
    // The join of the origin and the two directions with the three units, in numga's sign.
    let joined = origin() & length & height & unread();
    assert_eq!([joined.s()], numga.numbers("unread_joined"));
    // A place of the plane enters as numga builds a vertex, `(place + w).dual()`.
    let place = pga2d::Point::xy(0.75, -2.5);
    let vertex: Point = place.include();
    assert_eq!(vertex, (x() * 0.75 + y() * -2.5 + w()).dual());
    // Two points of weight one differ by a direction of the plane.
    let step = vertex - origin();
    assert_eq!(step, length * 0.75 + height * -2.5);
}

/// numga's `test_gravity_pulls_mass_alone`: gravity's drive, minus the geopotential's gradient
/// wedged with mass, pulls a unit of mass down and leaves volume and entropy alone.
#[test]
fn gravity_pulls_mass_alone() {
    let pull = -(y() ^ m());
    let readings = [mass(), volume(), entropy()].map(|part| (y() & pull.commutator(part)).s());
    for (reading, expected) in readings.into_iter().zip([-1.0, 0.0, 0.0]) {
        assert!(close(reading, expected, 1e-12), "{readings:?}");
    }
}

#[test]
fn the_strips_and_the_vertices_are_numgas() {
    let numga = numga();
    let layer = layer(5, 4);
    let listed = |key: &str| -> Vec<usize> {
        let numbers = numga.numbers(key).iter();
        numbers.map(|&v| v as usize).collect()
    };
    let corners = |topology: &gax::mesh::Topology<3>| -> Vec<usize> {
        topology.simplices(2).flatten().copied().collect()
    };
    assert_eq!(corners(&layer.strip.opened), listed("opened"));
    assert_eq!(corners(&layer.strip.numga_closed()), listed("numga_closed"));
    assert_eq!(layer.strip.closed.interior(0), listed("interior"));
    points_are(&layer.vertices, numga.rows("vertices"), 1e-15, "vertices");
}

#[test]
fn the_operators_are_numgas() {
    let numga = numga();
    let layer = layer(5, 4);
    let Liquid { forms, conduction } = &layer.liquid;
    scalars_are(
        &forms.dual_areas,
        numga.numbers("dual_areas"),
        1e-15,
        "dual areas",
    );
    let flows: Field<Point> = forms.flows.iter().flat_map(Field::iter).collect();
    points_are(&flows, numga.rows("flows"), 1e-15, "flows");
    form_is(&forms.kinetic, numga.numbers("kinetic"), 1e-14, "kinetic");
    form_is(&forms.viscous, numga.numbers("viscous"), 1e-14, "viscous");
    form_is(conduction, numga.numbers("conduction"), 1e-14, "conduction");
    // The two maps, on a stream function and a temperature that are no special case.
    let stream = waves(20, |i| wave(1.0 + i));
    let warmth = forms
        .corner_mean
        .weigh(&waves(20, |i| phasor(0.5 * i).e20()));
    let velocity = forms.stream_velocity.of(&stream);
    points_are(&velocity, numga.rows("stream_velocity"), 1e-13, "velocity");
    let flux = velocity.zip_with(&warmth, |velocity, warmth| velocity & (entropy() * warmth));
    let outflow = forms.cell_outflow.of(&flux);
    points_are(&outflow, numga.rows("cell_outflow"), 1e-13, "outflow");
}

#[test]
fn the_run_is_numgas() {
    let numga = numga();
    let layer = layer(5, 4);
    let temperature = conducting(&layer.heights(), DISTURBANCE, |v| {
        phasor(3.0 * v as f64).e20()
    });
    let states = layer.states(temperature, 4, 2);
    assert_eq!(states.len(), 3);
    for (frame, state) in states.iter().enumerate() {
        let key = |name: &str| format!("{name}_{frame}");
        scalars_are(
            &state.stream,
            numga.numbers(&key("stream")),
            1e-11,
            "stream",
        );
        let theirs = numga.numbers(&key("temperature"));
        scalars_are(&state.temperature, theirs, 1e-13, "temperature");
        let Budget {
            kinetic,
            potential,
            dissipated,
            conducted,
            produced,
        } = state.budget;
        let ours = [kinetic, potential, dissipated, conducted, produced];
        for (part, (a, b)) in ours.iter().zip(numga.numbers(&key("budget"))).enumerate() {
            assert!(
                close(*a, *b, 1e-9 * b.abs()),
                "budget {frame} {part}: {a} against {b}"
            );
        }
    }
}

/// The conduction of the linear profile on the free vertices: nothing where the strips are
/// paired by position, and numga's numbers at the seam where they are paired by index as numga
/// pairs them (`shared/fluids_strip.rs`): the still, conducting layer is no steady state of
/// numga's operators.
#[test]
fn numgas_pairing_by_index_heats_the_seam() {
    let numga = numga();
    let layer = layer(5, 4);
    let interior = layer.strip.closed.interior(0);
    let profile = conducting(&layer.heights(), 0.0, |_| 0.0);
    let on_free = |conduction: &SparseMap<Scalar>| {
        let heating = conduction * &profile;
        Field::from_fn(interior.len(), |i| heating.site(interior[i]))
    };
    let paired = on_free(&layer.liquid.conduction);
    assert!(
        paired.iter().all(|heating| heating.s().abs() < 1e-14),
        "{paired:?}"
    );
    scalars_are(&paired, numga.numbers("paired_seam"), 1e-14, "paired");
    let by_index = liquid(
        &layer.strip.numga_closed(),
        &layer.strip.opened,
        &layer.vertices,
        DENSITY,
        PRANDTL,
    );
    let theirs = numga.numbers("numga_seam");
    scalars_are(&on_free(&by_index.conduction), theirs, 1e-14, "by index");
    let largest = theirs.iter().map(|x| x.abs()).fold(0.0, larger);
    assert!(close(largest, 0.4694444444444446, 1e-15));
    // The same seam bends a shear along the layer, the stream function `y (1 − y)`: its
    // velocity has no part across the layer but in numga's seam triangles.
    let shear = layer.heights().map(|h| h * (Scalar::new(1.0) - h));
    let across = |liquid: &Liquid| {
        let velocity = liquid.forms.stream_velocity.of(&shear);
        velocity
            .iter()
            .map(|v| (y() & v).s().abs())
            .fold(0.0, larger)
    };
    assert!(across(&layer.liquid) < 1e-14);
    assert!(across(&by_index) > 0.1, "{}", across(&by_index));
}

/// What the pullbacks promise: the forms are symmetric, a constant stream function moves
/// nothing and a constant temperature conducts nothing, and the dual cells tile the layer.
#[test]
fn the_forms_are_symmetric_and_constants_are_in_their_kernels() {
    let layer = layer(12, 7);
    let Liquid { forms, conduction } = &layer.liquid;
    let vertices = layer.strip.closed.len(0);
    let (a, b) = (
        waves(vertices, |i| wave(1.0 + i)),
        waves(vertices, |i| phasor(0.3 * i).e20()),
    );
    let ones = waves(vertices, |_| 1.0);
    for (form, name) in [
        (&forms.kinetic, "kinetic"),
        (&forms.viscous, "viscous"),
        (conduction, "conduction"),
    ] {
        let (ab, ba) = (a.dot(&(form * &b)), b.dot(&(form * &a)));
        assert!(
            close(ab, ba, 1e-12 * ab.abs().max(1.0)),
            "{name}: {ab} {ba}"
        );
        let largest = (form * &ones).iter().map(|x| x.s().abs()).fold(0.0, larger);
        assert!(largest < 1e-9, "{name}: {largest}");
        assert!(a.dot(&(form * &a)) > 0.0, "{name}");
    }
    assert!(close(forms.dual_areas.sum().s(), PERIOD, 1e-13));
    assert!(close(forms.areas.sum().s(), PERIOD, 1e-13));
}

/// The still, conducting layer is a steady state: with no disturbance nothing moves. The load
/// on the stream function is a sum of the corners' works, each of gravity's size (1.4·10⁸), so
/// it cancels to that times round-off, and the stream function is 1.3·10⁻¹¹ after twenty
/// steps, against 10 in the developed flow (the layer is unstable at this Rayleigh number, so
/// this grows; numga's operators give `NaN` within a hundred steps of the same start).
#[test]
fn the_still_layer_stays_still() {
    let layer = layer(N_ALONG, N_ACROSS);
    let start = conducting(&layer.heights(), 0.0, |_| 0.0);
    let states = layer.states(start.clone(), 20, 20);
    let last = &states[1];
    let moved = last.stream.iter().map(|x| x.s().abs()).fold(0.0, larger);
    assert!(moved < 1e-9, "{moved}");
    let pairs = last.temperature.iter().zip(start.iter());
    let warmed = pairs
        .map(|(now, then)| now.max_abs_diff(&then))
        .fold(0.0, larger);
    assert!(warmed < 1e-11, "{warmed}");
}

/// The facts of numga's charts, at its size (96 by 25 vertices, 300 steps): the flow grows out
/// of the noise, the budget's residual against the energy dissipated stays at round-off
/// (numga's chart of it runs from 1e-15 to 1e-10), and the entropy produced never falls.
#[test]
fn the_layer_turns_over_and_the_budget_closes() {
    let (layer, states) = turning_over(N_ALONG, N_ACROSS);
    assert_eq!(states.len(), N_STEPS / N_STRIDE + 1);
    let size = |state: &State| {
        let squared = state.stream.map(|stream| stream * stream);
        layer.liquid.forms.dual_areas.dot(&squared)
    };
    let (first, last) = (&states[1], &states[N_STEPS / N_STRIDE]);
    assert!(
        size(last) > 1e4 * size(first),
        "{} {}",
        size(first),
        size(last)
    );
    let dissipated = last.budget.dissipated;
    assert!(dissipated > 0.0);
    let start = states[0].budget.accounted();
    let residuals = states
        .iter()
        .map(|state| ((state.budget.accounted() - start) / dissipated).abs());
    let residual = residuals.fold(0.0, larger);
    assert!(residual < 1e-10, "{residual}");
    for pair in states.windows(2) {
        assert!(pair[1].budget.produced >= pair[0].budget.produced);
        assert!(pair[1].budget.dissipated >= pair[0].budget.dissipated);
    }
}

/// numga's `test_the_layer_steps_one_frame_and_draws`: the smallest layer steps and draws.
#[test]
fn the_layer_steps_one_frame_and_draws() {
    let shown = super::shown(3, 3);
    assert!(shown.frames() >= 2);
    gax_numga_examples::app::assert_draws_with(super::draw, &shown, 0.5);
}
