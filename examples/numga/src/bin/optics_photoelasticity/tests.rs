//! numga's tests of the example (`tests/examples/optics/test_photoelasticity.py`), the scenes
//! and the pile against numga's numbers, and the port's own checks.

use core::f64::consts::{PI, TAU};

use gax::ApproxEq;
use gax::sta::{Bivector, Vector};
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::signal::wave;
use gax_numga_examples::testing::larger;

use super::photoelasticity::*;
use super::pile::{
    Beads, Contact, LitBead, Near, Pile, advance, contact_deviator, contacts, lit_beads,
    rim_deviator,
};
use super::scenes::*;

/// The pin's tolerance; numga's head has `1e-9`, which the port does not need.
const ROUND_OFF: f64 = 1e-10;

fn fixture() -> Fixture {
    Fixture::parse(include_str!("../../../fixtures/numga_photoelasticity.txt"))
}

/// A uniform symmetric stress from its normal stresses along `x` and `y` and its shear.
fn uniform_stress(along_x: f64, along_y: f64, shear: f64) -> Stress {
    let (x, y) = (x().hodge(), y().hodge());
    dyad(x, x) * along_x + dyad(y, y) * along_y + (dyad(x, y) + dyad(y, x)) * shear
}

/// A stress turned with the plate.
fn turned(stress: Stress, turn: Rotor) -> Stress {
    turn >> stress.of(turn << Cut::slot())
}

#[test]
fn free_rims_and_stress_concentrations() {
    let (radius, tension, load, samples) = (1.4, 2.3, 3.0, 8);
    let remote = uniform_stress(1.7, -0.4, 0.6);
    // The cuts along the rim, facing out, and the rim points across them.
    let cuts: Vec<Cut> = (0..samples)
        .map(|k| turn(TAU * f64::from(k) / f64::from(samples) + 0.1) >> x())
        .collect();
    // The hole's rim is free of traction.
    for cut in &cuts {
        let traction = kirsch_stress(cut.hodge() * radius, radius, remote).of(*cut);
        assert!(traction.antinorm() < ROUND_OFF);
    }
    // The hoop stress at the rim: minus the tension where the load leaves it, three times
    // it at the sides.
    for (end_cut, expected) in [(x(), -tension), (y(), 3.0 * tension)] {
        let tangent_cut = quarter_turn() >> end_cut;
        let rim = kirsch_stress(
            end_cut.hodge() * radius,
            radius,
            uniform_stress(tension, 0.0, 0.0),
        );
        assert!(((tangent_cut & rim.of(tangent_cut)).s() - expected).abs() < ROUND_OFF);
    }

    // Three loads toward the centre with a tangential part each, in balance of force and
    // moment.
    let turns = [0.3, 2.0, 4.1].map(turn);
    let pressing = [1.0, 0.284_320_42, 0.232_556_72];
    let sliding = [0.3, -0.600_539_92, 0.300_539_92];
    let contacts = turns.map(|t| (t >> x().hodge()) * radius);
    let forces: [Cut; 3] = core::array::from_fn(|k| {
        let (inward, along) = (-(turns[k] >> x()), (quarter_turn() * turns[k]) >> x());
        (inward * pressing[k] + along * sliding[k]) * load
    });
    // The disk's rim is free of traction, as far as the eight digits of the loads balance.
    for cut in &cuts {
        let rim = cut.hodge() * (radius * (1.0 - 1e-12));
        let traction = disk_stress(rim, radius, &contacts, &forces).of(*cut);
        assert!(traction.antinorm() < 1e-6);
    }
    // Two opposite loads leave a tension of load / (pi radius) across the loaded diameter at
    // the centre.
    let squeezed = disk_stress(
        Planar::zero(),
        radius,
        &[y().hodge() * radius, y().hodge() * -radius],
        &[y() * -load, y() * load],
    );
    // numga's bound here is 1e-9.
    assert!(((x() & squeezed.of(x())).s() - load / (PI * radius)).abs() < ROUND_OFF);
}

#[test]
fn polariscopes_follow_the_retardance_law_and_ignore_the_mean_stress() {
    let orientations = 5;
    let retardances = [0.0, 0.83, PI, 7.1];
    let axis = x().hodge();
    let (linear, circular) = (Polariscope::linear(axis), Polariscope::circular(axis));
    for k in 0..orientations {
        let angle = PI * f64::from(k) / f64::from(orientations);
        for retardance in retardances {
            let stress = turned(uniform_stress(1.0, 0.0, 0.0), turn(angle)) * retardance;
            let (principal, directions) = principal_stresses(stress);
            let linear_power = transmitted(principal, linear.paths(directions), 1.0);
            let circular_paths = circular.paths(directions);
            let circular_power = transmitted(principal, circular_paths, 1.0);
            let shifted_power = transmitted(principal.map(|p| p + 3.7), circular_paths, 1.0);
            let phase_intensity = wave(retardance / 2.0).powi(2);
            let expected_linear = wave(2.0 * angle).powi(2) * phase_intensity;
            assert!((linear_power - expected_linear).abs() < ROUND_OFF);
            assert!((circular_power - phase_intensity).abs() < ROUND_OFF);
            assert!((shifted_power - circular_power).abs() < ROUND_OFF);
        }
    }
}

// --- the pin's tests that numga's head dropped: the port's own -----------------------------

#[test]
fn stress_rotates_with_load_and_positions_and_recovers_remote_field() {
    let (radius, far_distance) = (0.8, 1e7 * 0.8);
    let turn = turn(0.74);
    let remote = uniform_stress(2.1, 0.3, -0.5);
    let moved_remote = turned(remote, turn);
    let cuts = [x() + y() * 0.3, y() - x() * 1.2];
    for p in [planar(1.2, 0.4), planar(-1.6, 0.7), planar(0.3, -2.1)] {
        let stress = kirsch_stress(p, radius, remote);
        let moved = kirsch_stress(turn >> p, radius, moved_remote);
        assert!(moved.max_abs_diff(&turned(stress, turn)) < ROUND_OFF);
        // Symmetric: the stress form reads two cuts the same either way round.
        let form = |a: Vector, b: Vector| (a & stress.of(b)).s();
        assert!((form(cuts[0], cuts[1]) - form(cuts[1], cuts[0])).abs() < ROUND_OFF);
        let far = kirsch_stress(p * (far_distance / p.antinorm()), radius, remote);
        assert!(far.max_abs_diff(&remote) < ROUND_OFF);
    }
}

/// The divergence of a stress at a position, by central differences of `step` along `x*` and
/// `y*`, read by the cuts across them, paired with no metric.
fn divergence(stress: impl Fn(Planar) -> Stress, p: Planar, step: f64) -> Planar {
    [x(), y()].into_iter().fold(Planar::zero(), |sum, cut| {
        let d = cut.hodge();
        let change = stress(p + d * step) - stress(p - d * step);
        sum + change.of(cut) * (1.0 / (2.0 * step))
    })
}

#[test]
fn stress_has_zero_divergence_away_from_the_hole() {
    let (radius, step) = (0.7, 1e-4 * 0.7);
    let remote = uniform_stress(1.8, -0.2, 0.4);
    for p in [planar(1.1, 0.3), planar(-1.3, 0.8), planar(0.4, -1.7)] {
        // This tolerance tests the centred derivative's truncation error.
        let residual = divergence(|q| kirsch_stress(q, radius, remote), p, step);
        assert!(residual.antinorm() < 1e-7);
    }
}

/// The port's own: the disk's stress is in equilibrium inside it and symmetric, for numga's
/// two disks.
#[test]
fn disk_stress_has_zero_divergence_and_is_symmetric() {
    let step = 1e-4 * DISK_RADIUS;
    let disks: [(&[f64], f64); 2] = [
        (&SQUEEZE_ANGLES, SQUEEZE_LOAD),
        (&TRIPLE_ANGLES, TRIPLE_LOAD),
    ];
    for (angles, load) in disks {
        let (contacts, forces) = rim_loads(angles, load);
        let stress = |q: Planar| disk_stress(q, DISK_RADIUS, &contacts, &forces);
        for p in [planar(3.0, 4.0), planar(-11.0, 6.5), planar(0.4, -15.0)] {
            // The stress is of the order of load / radius = 4 MPa; the centred difference's
            // truncation is the bound.
            assert!(divergence(stress, p, step).antinorm() < 1e-6);
            let form = |a: Vector, b: Vector| (a & stress(p).of(b)).s();
            assert!((form(x(), y()) - form(y(), x())).abs() < ROUND_OFF);
        }
    }
}

/// The stressed plate as one optical map, the pin's `retarder`: the field along each principal
/// direction delayed by its principal stress times `delay_per_stress`.
fn retarder(stress: Stress, delay_per_stress: f64) -> OpticalMap {
    let (principal, directions) = principal_stresses(stress);
    let delayed = principal
        .into_iter()
        .zip(directions)
        .map(|(p, d)| complex(polarizer(d, d)).gp(delay(p * delay_per_stress)));
    delayed.sum()
}

/// The share of light a polariscope passes through a plate given as an optical map: the pin's
/// `intensity`.
fn through(view: &Polariscope, plate: OpticalMap) -> f64 {
    let leaving = view.exit_optics.of(plate.of(view.incident));
    (leaving & swept(view.analyser).map_coefs(C::real))
        .s()
        .norm_sqr()
}

/// The two paths, each delayed and added, are the plate's optical map between the polariscope's
/// optics: the head's formulation against the pin's.
#[test]
fn the_paths_add_to_the_plate_s_optical_map() {
    let delay_per_stress = 13.7;
    for stress in [
        uniform_stress(2.4, -0.8, 0.5),
        uniform_stress(-0.3, 1.9, -1.1),
        kirsch_stress(planar(1.2, 0.4), 0.8, uniform_stress(2.1, 0.3, -0.5)),
    ] {
        let (principal, directions) = principal_stresses(stress);
        for view in polariscopes(POLARIZER_ANGLES.map(axis)) {
            let by_paths = transmitted(principal, view.paths(directions), delay_per_stress);
            let by_map = through(&view, retarder(stress, delay_per_stress));
            assert!((by_paths - by_map).abs() < ROUND_OFF);
        }
    }
}

#[test]
fn mean_stress_delays_every_direction_alike() {
    let delay_per_stress = 83.0 * PI + 0.41;
    let mean = 3.7;
    let base = uniform_stress(2.4, -0.8, 0.5);
    // An isotropic stress: the mean times the metric, the traction straight across every
    // cut.
    let isotropic = Cut::slot().hodge() * mean;
    let plates = [base, base + isotropic, isotropic].map(|s| retarder(s, delay_per_stress));
    let delayed = delay(delay_per_stress * mean);
    let (x, y) = (x().hodge(), y().hodge());
    // The polarizers along both directions of the plate together pass every field in it.
    let unstressed = complex(polarizer(x, x) + polarizer(y, y));

    // The mean stress only delays the whole field, and alone leaves its polarization as it
    // was.
    assert!(plates[1].max_abs_diff(&plates[0].gp(delayed)) < ROUND_OFF);
    assert!(plates[2].max_abs_diff(&unstressed.gp(delayed)) < ROUND_OFF);
}

#[test]
fn loading_cycle_returns_to_dark_and_matches_the_loaded_plate() {
    let (radius, delay_per_stress) = (0.8, 13.7);
    let loads = [0.0, 0.5, 1.0, 0.5, 0.0];
    let remote = uniform_stress(2.1, 0.3, -0.5);
    let circular = Polariscope::circular(x().hodge());
    for p in [planar(1.2, 0.4), planar(-1.6, 0.7), planar(0.3, -2.1)] {
        // The animation's reading: the paths read once, the principal stresses scaled.
        let (principal, directions) = principal_stresses(kirsch_stress(p, radius, remote));
        let paths = circular.paths(directions);
        let frames = loads.map(|l| transmitted(principal.map(|s| s * l), paths, delay_per_stress));
        // Recompute the stress at every remote load, rather than scaling the reference one.
        let expected = loads.map(|l| {
            let scaled = kirsch_stress(p, radius, remote * l);
            let (principal, directions) = principal_stresses(scaled);
            transmitted(principal, circular.paths(directions), delay_per_stress)
        });
        for (k, f) in frames.iter().enumerate() {
            assert!((f - expected[k]).abs() < ROUND_OFF);
            assert!((f - frames[loads.len() - 1 - k]).abs() < ROUND_OFF);
        }
        assert!(frames[0].abs() < ROUND_OFF);
    }
}

/// The optics' pieces: a polarizer keeps what it passes, the field along a unit direction
/// pairs to one with the plane it sweeps, a direction's cut is across it, and the plate's
/// directions have their lengths.
#[test]
fn polarizers_project_and_directions_pair() {
    let axis = turn(0.3) >> x().hodge();
    let p = polarizer(axis, axis);
    assert!(p.of(p).max_abs_diff(&p) < ROUND_OFF);
    assert!(((axis_field(axis) & swept(axis)).s() - 1.0).abs() < ROUND_OFF);
    let cut = across(axis);
    assert!(cut.hodge().max_abs_diff(&axis) < ROUND_OFF);
    assert!(((cut & axis).s() - 1.0).abs() < ROUND_OFF);
    assert!((planar(3.0, 4.0).antinorm() - 5.0).abs() < ROUND_OFF);
    // A field across the axis does not pass.
    let across_field = axis_field(quarter_turn() >> axis);
    assert!(p.of(across_field).max_abs_diff(&Bivector::zero()) < ROUND_OFF);
}

// --- the scenes against numga's numbers ---------------------------------------------------

/// The fixture's samples of each window, `[row, column]` of its 600 x 600 sample centres.
const SAMPLES: [[usize; 2]; 5] = [[300, 300], [310, 402], [95, 250], [511, 170], [40, 40]];

/// The three plates at numga's sizes against numga's numbers at five samples each: the
/// positions, the principal stresses, the three polariscopes at 550 nm, the circular
/// polariscope's spectrum, and its white light.
#[test]
fn scenes_match_numga() {
    let fixture = fixture();
    let side = PIXELS * SUPERSAMPLE;
    let white = gax_numga_examples::shared::optics_spectrum::White::new(wavelengths());
    let axes = POLARIZER_ANGLES.map(axis);
    let plates = [
        (
            "squeezed_disk",
            pressed_disk(&SQUEEZE_ANGLES, SQUEEZE_LOAD, side),
        ),
        (
            "triple_disk",
            pressed_disk(&TRIPLE_ANGLES, TRIPLE_LOAD, side),
        ),
        ("hole", pulled_plate(side)),
    ];
    for (name, plate) in plates {
        let key = |quantity: &str| format!("{name}_{quantity}");
        let grid = sample_grid(plate.extent, side);
        let mut positions = fixture.rows::<2>(&key("positions"));
        let mut principal = fixture.rows::<2>(&key("principal"));
        let mut monochrome = fixture.rows::<3>(&key("monochrome"));
        let mut spectra = fixture.rows::<31>(&key("circular_spectra"));
        let mut lights = fixture.rows::<3>(&key("circular_light"));
        for [row, column] in SAMPLES {
            let k = row * side + column;
            let [across, up] = positions.next().expect("a sample");
            assert!(grid[k].max_abs_diff(&planar(across, up)) < 1e-12);
            // The principal stresses reach 6 MPa; numga's eigenvalues are LAPACK's.
            let expected = principal.next().expect("a sample");
            let errors = (0..2).map(|i| (plate.principal[k][i] - expected[i]).abs());
            assert!(errors.fold(0.0, larger) < 1e-10);
            let paths = polariscope_paths(plate.directions[k], axes);
            let share = |view: usize, w: f64| {
                transmitted(plate.principal[k], paths[view], delay_per_stress(w))
            };
            let expected = monochrome.next().expect("a sample");
            let errors = (0..3).map(|view| (share(view, MONOCHROME) - expected[view]).abs());
            assert!(errors.fold(0.0, larger) < 1e-9);
            let expected = spectra.next().expect("a sample");
            let errors = wavelengths()
                .zip(expected)
                .map(|(w, e)| (share(2, w) - e).abs());
            assert!(errors.fold(0.0, larger) < 1e-9);
            // The light's coordinates are single precision, and gax_colour's map from XYZ has
            // more digits than numga's four: the largest difference of the fifteen is 9.0e-5.
            let [r, g, b, _] = white.through(|w| share(2, w)).to_premultiplied();
            let expected = lights.next().expect("a sample");
            let errors = [r, g, b]
                .into_iter()
                .zip(expected)
                .map(|(l, e)| (f64::from(l) - e).abs());
            assert!(errors.fold(0.0, larger) < 2e-4);
        }
    }
}

/// The chart of the pile's light at sixteen stress differences, against numga's.
#[test]
fn the_chart_matches_numga() {
    let fixture = fixture();
    let chart = difference_chart(16);
    let differences = fixture.numbers("chart_differences");
    assert!((chart.step - differences[1]).abs() < 1e-12);
    for (light, expected) in chart.lights.iter().zip(fixture.rows::<3>("chart_light")) {
        let [r, g, b, _] = light.to_premultiplied();
        let errors = [r, g, b]
            .into_iter()
            .zip(expected)
            .map(|(l, e)| (f64::from(l) - e).abs());
        // As in `scenes_match_numga`: single precision and another map from XYZ.
        assert!(errors.fold(0.0, larger) < 2e-4);
    }
    // Between its entries the chart is read in proportion, and past its end at its end.
    let between = chart.light(1.25 * chart.step).to_premultiplied();
    let (below, above) = (
        chart.lights[1].to_premultiplied(),
        chart.lights[2].to_premultiplied(),
    );
    for i in 0..3 {
        assert!((between[i] - (0.75 * below[i] + 0.25 * above[i])).abs() < 1e-6);
    }
    assert_eq!(chart.light(1e3), chart.lights[15]);
}

// --- the pile -----------------------------------------------------------------------------

/// The fixture's small pile: five beads in a narrow box.
fn small_pile(fixture: &Fixture) -> (Pile, Beads) {
    let radii = fixture.numbers("pile_radii").to_vec();
    let masses: Vec<f64> = radii
        .iter()
        .map(|r| PI * r * r * THICKNESS * BEAD_DENSITY)
        .collect();
    let (mut pile, mut beads) = poured(radii.len(), radii.len());
    beads.inertias = masses
        .iter()
        .zip(&radii)
        .map(|(m, r)| m * r * r / 2.0)
        .collect();
    beads.radii = radii;
    beads.masses = masses;
    beads.half_width = fixture.numbers("pile_half_width")[0];
    let directions =
        |key: &str| -> Vec<Planar> { fixture.rows::<2>(key).map(|[a, b]| planar(a, b)).collect() };
    pile.positions = directions("pile_0_positions");
    pile.velocities = directions("pile_0_velocities");
    pile.spins = fixture.numbers("pile_0_spins").to_vec();
    [pile.lid, pile.lid_rate] = fixture
        .numbers("pile_0_lid")
        .try_into()
        .expect("two numbers");
    (pile, beads)
}

/// The largest differences between a pile and the fixture's after `count` steps of the run
/// `run` (`pile`: as numga steps; `repaired`: with no stretch where nothing touches): of the
/// beads' places, and of everything else (velocities, spins, the lid and its rate, and every
/// contact's push, friction and stretch over one more step, in numga's rows over the other
/// beads, the floor, the walls and the lid).
fn pile_miss(fixture: &Fixture, run: &str, count: usize, pile: &Pile, beads: &Beads) -> [f64; 2] {
    let key = |quantity: &str| format!("{run}_{count}_{quantity}");
    let n = pile.positions.len();
    let directions = |values: &[Planar], quantity: &str| {
        let expected = fixture.rows::<2>(&key(quantity));
        let errors = values
            .iter()
            .zip(expected)
            .map(|(v, [a, b])| v.max_abs_diff(&planar(a, b)));
        errors.fold(0.0, larger)
    };
    let numbers = |values: &[f64], expected: &[f64]| {
        assert_eq!(values.len(), expected.len());
        let errors = values.iter().zip(expected).map(|(v, e)| (v - e).abs());
        errors.fold(0.0, larger)
    };
    let lists = contacts(pile, beads, DT, &Near::of(pile, beads));
    let dense = |read: fn(&Contact) -> f64| -> Vec<f64> {
        let mut rows = vec![0.0; n * (n + 4)];
        for (i, list) in lists.iter().enumerate() {
            for contact in list {
                rows[i * (n + 4) + contact.with] = read(contact);
            }
        }
        rows
    };
    // numga leaves a stretch where nothing touches (the defect the oracle script describes):
    // the stretches are compared where something does.
    let stretches: Vec<f64> = fixture
        .numbers(&key("stretches"))
        .iter()
        .zip(dense(|c| c.pressing))
        .map(|(s, pressing)| if pressing > 0.0 { *s } else { 0.0 })
        .collect();
    let rest = [
        directions(&pile.velocities, "velocities"),
        numbers(&pile.spins, fixture.numbers(&key("spins"))),
        numbers(&[pile.lid, pile.lid_rate], fixture.numbers(&key("lid"))),
        numbers(&dense(|c| c.pressing), fixture.numbers(&key("pressing"))),
        numbers(&dense(|c| c.friction), fixture.numbers(&key("friction"))),
        numbers(&dense(|c| c.stretch), &stretches),
    ];
    [
        directions(&pile.positions, "positions"),
        rest.into_iter().fold(0.0, larger),
    ]
}

/// The engine against numga's on a small pile in a narrow box, through beads on beads, on the
/// floor, on both walls and under the lid, friction holding and sliding, under a rising load:
/// after 1 and 50 steps. Between the 50th step and the 1000th a bead falls onto another, and
/// numga's new contact starts from the stretch it leaves where nothing touches: there the port
/// follows numga's engine with that line repaired, and differs from numga's own by 0.09 mm in
/// a bead's place.
#[test]
fn the_pile_steps_as_numga_s() {
    let fixture = fixture();
    let (mut pile, beads) = small_pile(&fixture);
    let loads: [f64; 2] = fixture.numbers("pile_loads").try_into().expect("two loads");
    let largest = |miss: [f64; 2]| miss.into_iter().fold(0.0, larger);
    assert!(largest(pile_miss(&fixture, "pile", 0, &pile, &beads)) < 1e-12);
    let mut steps = 0;
    for count in [1, 50, 1000] {
        advance(&mut pile, &beads, loads, GRAVITY, DT, count - steps);
        steps = count;
        let numga = pile_miss(&fixture, "pile", count, &pile, &beads);
        let repaired = pile_miss(&fixture, "repaired", count, &pile, &beads);
        // Forces reach 370 N and the sums run in another order than numga's.
        assert!(largest(repaired) < 1e-9, "{count}");
        if count <= 50 {
            assert!(largest(numga) < 1e-9, "{count}");
        } else {
            assert!((numga[0] - 0.0909).abs() < 1e-4, "{numga:?}");
        }
    }

    // The beads' strongest contacts as the light reads them, against numga's (which fills a
    // bead's list up to four with contacts of no force).
    let lit = lit_beads(&pile, &beads, DT, 4, THICKNESS);
    let mut rims = fixture.rows::<2>("light_contacts");
    let mut forces = fixture.rows::<2>("light_forces");
    for bead in &lit {
        for slot in 0..4 {
            let ([rim_x, rim_y], [force_x, force_y]) = (
                rims.next().expect("a contact"),
                forces.next().expect("a force"),
            );
            let Some((rim, force)) = bead.loads.get(slot) else {
                assert_eq!([force_x, force_y], [0.0; 2]);
                continue;
            };
            assert!(rim.max_abs_diff(&planar(rim_x, rim_y)) < 1e-9);
            let read = [x().hodge(), y().hodge()].map(|d| (*force & d).s());
            assert!((read[0] - force_x).abs() < 1e-9 && (read[1] - force_y).abs() < 1e-9);
        }
    }
}

/// The beads' light: the sum the shader of numga writes, here on the CPU, against numga's
/// values of the same sum, and against the difference of the principal stresses of the disk's
/// stress for the same contacts, which numga does not compare (the port's own). The rim's
/// frozen stress added, against numga's.
#[test]
fn the_deviator_s_norm_is_the_principal_difference() {
    let fixture = fixture();
    let radii = fixture.numbers("pile_radii");
    let mut rims = fixture.rows::<2>("light_contacts");
    let mut forces = fixture.rows::<2>("light_forces");
    let mut norms = fixture.numbers("light_deviator_norm").iter();
    let mut rimmed = fixture.numbers("light_rimmed_norm").iter();
    // The places of each bead, in radii from its centre.
    let places = [[0.05, -0.02], [0.3, 0.1], [-0.2, 0.5], [0.1, -0.6]];
    for radius in radii {
        let loads: Vec<(Planar, Cut)> = (0..4)
            .map(|_| {
                let ([rim_x, rim_y], [force_x, force_y]) = (
                    rims.next().expect("a contact"),
                    forces.next().expect("a force"),
                );
                (planar(rim_x, rim_y), x() * force_x + y() * force_y)
            })
            .collect();
        let (contacts, pushes): (Vec<Planar>, Vec<Cut>) = loads.iter().copied().unzip();
        let bead = LitBead {
            centre: Planar::zero(),
            radius: *radius,
            loads,
        };
        for [across, up] in places {
            let offset = planar(across, up) * *radius;
            let deviator = contact_deviator(&bead, offset);
            assert!((deviator.norm() - norms.next().expect("a norm")).abs() < 1e-12);
            let stress = disk_stress(offset, *radius, &contacts, &pushes);
            let (principal, _) = principal_stresses(stress);
            assert!((deviator.norm() - (principal[1] - principal[0])).abs() < 1e-12);
            let with_rim = deviator + rim_deviator(&bead, offset, EDGE_STRESS, EDGE_POWER);
            assert!((with_rim.norm() - rimmed.next().expect("a norm")).abs() < 1e-12);
        }
    }
}

/// The port's own: a bead laid on the floor comes to rest pressed by its weight, sunk into the
/// floor by its weight over the contact's stiffness, without friction or spin.
#[test]
fn a_bead_rests_on_the_floor_under_its_weight() {
    let (mut pile, beads) = poured(1, 1);
    let (radius, weight) = (beads.radii[0], beads.masses[0] * GRAVITY);
    pile.positions[0] = planar(0.0, radius);
    advance(&mut pile, &beads, [0.0; 2], GRAVITY, DT, 1000);
    let lists = contacts(&pile, &beads, DT, &Near::of(&pile, &beads));
    let [floor] = lists[0][..] else {
        panic!("the bead touches the floor alone")
    };
    assert_eq!(floor.with, 1);
    assert!((floor.pressing - weight).abs() < 1e-12);
    assert!(floor.friction.abs() < 1e-12 && pile.spins[0].abs() < 1e-12);
    let rest = planar(0.0, radius - weight / CONTACT_STIFFNESS);
    assert!(pile.positions[0].max_abs_diff(&rest) < 1e-12);
    assert!(pile.velocities[0].antinorm() < 1e-12);
}

/// The lid's load rises from nothing to its peak in the middle of the press, returns as it
/// rose, and rests at nothing.
#[test]
fn the_lid_s_load_rises_to_its_peak_and_returns() {
    let press = Press::NUMGA;
    let loads = press.loads();
    assert_eq!(loads.len(), press.press_frames + press.rest_frames + 1);
    assert_eq!(loads[0], 0.0);
    assert!((loads[press.press_frames / 2] - PEAK_LID_LOAD).abs() < 1e-12);
    for frame in 0..=press.press_frames {
        assert!((loads[frame] - loads[press.press_frames - frame]).abs() < 1e-12);
        assert!(loads[frame] <= PEAK_LID_LOAD);
    }
    assert!(loads[press.press_frames..].iter().all(|l| *l == 0.0));
    // A steady rate away from the peak.
    let rate = loads[11] - loads[10];
    assert!((loads[51] - loads[50] - rate).abs() < 1e-12);
}

/// numga's `test_pile_steps_and_lights_its_beads` and `test_render_plates`: a small pile is
/// poured, pressed and lit, the plates are sampled coarsely, and a frame draws.
#[test]
fn a_frame_draws() {
    let sizes = super::Sizes {
        side: 16,
        supersample: 2,
        n_beads: 4,
        n_columns: 2,
        press: Press {
            frame_steps: 5,
            settle_frames: 2,
            press_frames: 4,
            rest_frames: 1,
            shakedown_cycles: 1,
        },
        n_chart: 16,
    };
    let scenes = super::scenes_of(&sizes);
    assert_eq!(scenes.pile.len(), 5);
    gax_numga_examples::app::assert_draws_with(super::draw, &scenes, 0.5);
}

/// The time of the pile's steps at numga's size: `cargo test --release -- --ignored --nocapture`.
#[test]
#[ignore = "a timing, not a check"]
fn time_the_pile() {
    let (mut pile, beads) = poured(N_BEADS, N_POURED_COLUMNS);
    let falling = Beads {
        lid_damping: 0.0,
        ..beads.clone()
    };
    let start = std::time::Instant::now();
    advance(&mut pile, &falling, [0.0; 2], GRAVITY, DT, 20_000);
    let settling = start.elapsed().as_secs_f64() / 20_000.0;
    let start = std::time::Instant::now();
    advance(&mut pile, &beads, [0.0, 400.0], GRAVITY, DT, 20_000);
    let pressing = start.elapsed().as_secs_f64() / 20_000.0;
    println!(
        "a step of {N_BEADS} beads: {:.1} us settling, {:.1} us pressed",
        settling * 1e6,
        pressing * 1e6
    );
}
