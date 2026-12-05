//! numga's test of the example (one coarse pulse step keeps the net axial current at zero and
//! the heating non-negative), the checks of its `main`, and the oracle's numbers on the test's
//! scene and on a finer one: the rectangle is numbered as numga numbers it, so every vertex and
//! triangle compares entry by entry.
//!
//! The oracle's values are read by pairings (a point by the five readings, an excitation by
//! the ten planes of two readings), so no blade order or sign convention enters the comparison.

use super::magnet::*;
use super::scenes::*;
use crate::spacetime::{
    Bivector, Event, Forque, Scalar, Vector, across, axis, origin, sweep, t, time, up, w, x, y, z,
};
use gax::field::Field;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::testing::close;

/// numga's numbers (`numga_magnetic_materials.py`).
fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_magnetic_materials.txt"
    )))
}

fn readings() -> [Vector; 5] {
    [x(), y(), z(), t(), w()]
}

/// The planes of two readings, in the fixture's order.
fn planes() -> [Bivector; 10] {
    let r = readings();
    let pairs = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 3),
        (2, 4),
        (3, 4),
    ];
    pairs.map(|(i, j)| r[i] ^ r[j])
}

/// A point or a current by the five readings.
fn by_readings(point: Event) -> [f64; 5] {
    readings().map(|reading| (reading & point).s())
}

/// An excitation by the ten planes.
fn by_planes(excitation: Forque) -> [f64; 10] {
    planes().map(|plane| (plane & excitation).s())
}

fn all_close(ours: &[f64], theirs: &[f64], tol: f64, what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(close(*a, *b, tol), "{what} {i}: {a} against {b}");
    }
}

/// A field of numbers against the oracle's list.
fn scalars_are(ours: &Field<Scalar>, theirs: &[f64], tol: f64, what: &str) {
    let ours: Vec<f64> = ours.iter().map(|s| s.s()).collect();
    all_close(&ours, theirs, tol, what);
}

/// Several fields of numbers, one after the other.
fn chained<'a>(fields: impl IntoIterator<Item = &'a Field<Scalar>>) -> Field<Scalar> {
    fields.into_iter().flat_map(Field::iter).collect()
}

/// The circuit of a scene, its coils' load, and its states under `drive`.
struct Run {
    scene: Scene,
    circuit: Circuit,
    load: Field<Scalar>,
    potentials: Vec<Field<Scalar>>,
    currents: Vec<Field<Event>>,
}

impl Run {
    fn new(scene: Scene, drive: &[f64]) -> Self {
        let circuit = Circuit::new(
            &scene.topology,
            &scene.vertices,
            &scene.permeability,
            &scene.remanence,
        );
        let load = coil_load(&circuit.dual_areas, &scene.coils);
        let states = circuit.evolution(&scene.conductivity, &load, drive, FRAME_STEP);
        let (potentials, currents) = states.into_iter().unzip();
        Run {
            scene,
            circuit,
            load,
            potentials,
            currents,
        }
    }

    /// The current along the axis at each vertex of each frame, as `z` reads it.
    fn axial_currents(&self) -> Vec<Field<Scalar>> {
        let read = |current: &Field<Event>| current.map(|current| z() & current);
        self.currents.iter().map(read).collect()
    }

    /// The net current along the axis of each frame.
    fn net_currents(&self) -> Vec<f64> {
        let net = |axial: &Field<Scalar>| self.circuit.dual_areas.dot(axial);
        self.axial_currents().iter().map(net).collect()
    }

    fn heating(&self) -> Vec<Scalar> {
        let (areas, conductivity) = (&self.circuit.dual_areas, &self.scene.conductivity);
        joule_heating(&self.potentials, areas, conductivity, FRAME_STEP)
    }
}

#[test]
fn the_named_elements_are_numgas() {
    let numga = numga();
    assert_eq!(by_readings(origin()), numga.numbers("origin"));
    assert_eq!(by_readings(axis()), numga.numbers("axis"));
    assert_eq!(by_readings(time()), numga.numbers("time"));
    assert_eq!(by_readings(across()), [1.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(by_readings(up()), [0.0, 1.0, 0.0, 0.0, 0.0]);
    assert_eq!(by_planes(sweep()), numga.numbers("sweep"));
    let magnetic = [(x() ^ z()).dual(), (y() ^ z()).dual()].map(by_planes);
    assert_eq!(magnetic.as_flattened(), numga.numbers("magnetic_planes"));
    let magnetized = by_planes((z() ^ x()).dual());
    assert_eq!(magnetized, numga.numbers("remanence_direction"));
    // The two maps, on each plane of two readings.
    let (response, conduction) = (magnetic_response(), conduction());
    let responses = planes().map(|plane| by_planes(response.of(plane)));
    assert_eq!(responses.as_flattened(), numga.numbers("magnetic_response"));
    let currents = planes().map(|plane| by_readings(conduction.of(plane)));
    assert_eq!(currents.as_flattened(), numga.numbers("conduction"));
    // A field in a plane through the axis stores the energy of its square; an electric field
    // along the axis dissipates the power of its square.
    let field = x() ^ z();
    assert_eq!((field & response.of(field)).s(), 1.0);
    let electric = t() ^ z();
    assert_eq!((electric & (conduction.of(electric) & time())).s(), 1.0);
}

#[test]
fn the_scene_is_numgas() {
    let numga = numga();
    let scene = material_scene(9, 7, 2);
    let tops = scene.topology.simplices(2).flatten();
    let theirs = numga.numbers("simplices").iter().map(|&v| v as usize);
    assert!(tops.copied().eq(theirs), "the rectangle's triangles");
    for (i, (ours, theirs)) in scene
        .vertices
        .iter()
        .zip(numga.rows::<5>("vertices"))
        .enumerate()
    {
        all_close(&by_readings(ours), &theirs, 1e-15, &format!("vertex {i}"));
    }
    scalars_are(
        &chained(&scene.fractions),
        numga.numbers("fractions"),
        1e-13,
        "fractions",
    );
    scalars_are(
        &scene.permeability,
        numga.numbers("permeability"),
        1e-12,
        "permeability",
    );
    scalars_are(
        &scene.conductivity,
        numga.numbers("conductivity"),
        1e-12,
        "conductivity",
    );
    for (i, (ours, theirs)) in scene
        .remanence
        .iter()
        .zip(numga.rows::<10>("remanence"))
        .enumerate()
    {
        all_close(&by_planes(ours), &theirs, 1e-13, &format!("remanence {i}"));
    }
    scalars_are(
        &chained(&scene.coils),
        numga.numbers("coils"),
        1e-15,
        "coils",
    );
    all_close(&pulse(100), numga.numbers("pulse"), 1e-15, "pulse");
}

#[test]
fn the_operators_are_numgas() {
    let numga = numga();
    let run = Run::new(material_scene(9, 7, 2), &[0.0, PEAK_COIL_CURRENT]);
    let circuit = &run.circuit;
    scalars_are(&circuit.areas, numga.numbers("areas"), 1e-14, "areas");
    scalars_are(
        &circuit.dual_areas,
        numga.numbers("dual_areas"),
        1e-14,
        "dual areas",
    );
    let slopes = circuit.gradients.iter().flat_map(Field::iter);
    let slopes: Vec<f64> = slopes
        .flat_map(|g| [(g & across()).s(), (g & up()).s()])
        .collect();
    all_close(&slopes, numga.numbers("gradients"), 1e-13, "gradients");
    let probe = Field::from_fn(63, |v| Scalar::new((v * 37 % 11) as f64 / 11.0 - 0.5));
    let stiff = &circuit.stiffness * &probe;
    scalars_are(
        &stiff,
        numga.numbers("stiffness_of_probe"),
        1e-13,
        "stiffness",
    );
    scalars_are(&circuit.source, numga.numbers("source"), 1e-14, "source");
    scalars_are(&run.load, numga.numbers("coil_load"), 1e-14, "coil load");
}

#[test]
fn the_pulse_steps_are_numgas() {
    let numga = numga();
    let run = Run::new(material_scene(9, 7, 2), &[0.0, PEAK_COIL_CURRENT]);
    scalars_are(
        &chained(&run.potentials),
        numga.numbers("potentials"),
        1e-13,
        "potentials",
    );
    let axial = run.axial_currents();
    scalars_are(
        &chained(&axial),
        numga.numbers("axial_currents"),
        1e-11,
        "currents",
    );
    let heating: Vec<f64> = run.heating().iter().map(|h| h.s()).collect();
    all_close(&heating, numga.numbers("heating"), 1e-13, "heating");
    let (topology, gradients) = (&run.scene.topology, &run.circuit.gradients);
    let field = magnetic_field(topology, gradients, &run.potentials[1]);
    let permeability = topology.means::<Scalar>(2).weigh(&run.scene.permeability);
    let energy = field.zip_with(&permeability, |b, mu| b & reluctance(mu).of(b));
    scalars_are(&energy, numga.numbers("final_energy"), 1e-13, "energy");

    // The finer scene, where the ring is several vertices and heats. The induced current is
    // the potential's rate (a difference over the step of 0.06) times the conductance of 90,
    // so it carries 1500 times the potentials' rounding. The potentials themselves come out
    // of two different factorizations (SuperLU there, gax's here) of an operator whose cells
    // span the iron's permeability of 35 and the copper's 90 / 0.06: the largest difference is
    // 1.1e-13 on a potential of 0.54, so they compare to 1e-12.
    let peak = PEAK_COIL_CURRENT;
    let run = Run::new(material_scene(17, 13, 3), &[0.0, peak, peak / 2.0]);
    let theirs = numga.numbers("fine_potentials");
    scalars_are(&chained(&run.potentials), theirs, 1e-12, "potentials");
    let axial = run.axial_currents();
    scalars_are(
        &chained(&axial),
        numga.numbers("fine_axial_currents"),
        1e-10,
        "currents",
    );
    let heating: Vec<f64> = run.heating().iter().map(|h| h.s()).collect();
    all_close(&heating, numga.numbers("fine_heating"), 1e-12, "heating");
    assert!(
        heating.iter().all(|h| *h > 1e-3),
        "the ring heats: {heating:?}"
    );
}

/// numga's `test_material_field_and_pulse_step`: on nine by seven vertices, one pulse step
/// keeps the potentials finite, the stored energy and the heating non-negative, the magnet's
/// bound current and the net axial current of every frame at zero.
#[test]
fn material_field_and_pulse_step() {
    let run = Run::new(material_scene(9, 7, 2), &[0.0, PEAK_COIL_CURRENT]);
    assert_eq!(run.potentials.len(), 2);
    assert!(
        run.potentials
            .iter()
            .flat_map(Field::iter)
            .all(|p| p.s().is_finite())
    );
    let (topology, gradients) = (&run.scene.topology, &run.circuit.gradients);
    let final_field = magnetic_field(topology, gradients, &run.potentials[1]);
    let permeability = topology.means::<Scalar>(2).weigh(&run.scene.permeability);
    let energy = final_field.zip_with(&permeability, |b, mu| b & reluctance(mu).of(b));
    assert!(energy.iter().all(|e| e.s() >= 0.0));
    assert!(run.circuit.source.sum().s().abs() < 1e-8);
    assert!(run.net_currents().iter().all(|net| net.abs() < 1e-8));
    assert!(run.heating().iter().all(|h| h.s() >= 0.0));
}

/// The gradients are the shape functions': a linear potential has its own slope wedged with
/// the axis as its field on every triangle, and a triangle's three gradients sum to nothing,
/// which is why the magnet's bound current sums to zero.
#[test]
fn the_gradients_reproduce_a_slope() {
    let scene = material_scene(9, 7, 2);
    let gradients = simplex_gradients(&scene.topology, &scene.vertices);
    let slope = x() * 0.3 - y() * 1.1;
    let potential = scene.vertices.map(|v| slope & v);
    let field = magnetic_field(&scene.topology, &gradients, &potential);
    let uniform = slope ^ z();
    assert!(field.iter().all(|b| (b - uniform).norm() < 1e-13));
    for f in 0..scene.topology.len(2) {
        let sum = gradients[0].site(f) + gradients[1].site(f) + gradients[2].site(f);
        assert!(sum.norm() < 1e-13, "triangle {f}");
    }
}

/// The checks of numga's `main`, at its size (97 by 73 vertices, 100 frames): the potentials
/// stay finite, the heating is never negative, and the net axial current of every frame is
/// zero to `1e-8`; and the pulse does heat the ring.
#[test]
fn the_ring_carries_no_net_current_through_the_pulse() {
    let scene = material_scene(N_ACROSS, N_UP, N_FRAMES);
    let drive = scene.drive.clone();
    let run = Run::new(scene, &drive);
    assert_eq!(run.potentials.len(), N_FRAMES);
    assert!(
        run.potentials
            .iter()
            .flat_map(Field::iter)
            .all(|p| p.s().is_finite())
    );
    let heating = run.heating();
    assert!(heating.iter().all(|h| h.s() >= 0.0));
    assert!(run.net_currents().iter().all(|net| net.abs() < 1e-8));
    let peak = heating
        .iter()
        .map(|h| h.s())
        .fold(0.0, gax_numga_examples::testing::larger);
    assert!(peak > 1e-3, "{peak}");
}

#[test]
fn it_draws() {
    let shown = super::shown(25, 19, 12);
    gax_numga_examples::app::assert_draws_with(super::draw, &shown, 0.3);
}
