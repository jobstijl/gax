//! The tests of the electrostriction example: numga's one test at `6e6dbaa4` (the loading and
//! the turning on a patch of one ring) and the facts its `main()` asserts; the five mathematical
//! tests numga had at `35797de` and dropped, which still test what the port computes and stay
//! as the port's own (variational polarization, the typed derivatives, the readjustment's
//! softening, stable and even equilibria, covariance under a turn); the chain rule's
//! derivatives against those through the solve; and the readjustment written out by hand, as
//! the port had it, against the library's.

use super::lattice::*;
use super::pairs::is_self_adjoint;
use gax::ApproxEq;
use gax::Real;
use gax::field::{Field, SparseLu, SparseMap, gradient, hessian};
use gax::jet::Dual;
use gax::vga2d::{Pseudoscalar, Scalar, Vector};
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::testing::larger;
use std::sync::OnceLock;

const ROUND_OFF: f64 = 1e-12;
/// Newton steps converge quadratically; seven reach round-off at the strongest field.
const CONVERGED_STEPS: usize = 7;

/// The lattice relaxed in no field, in the strongest field and in its reverse: numga's module
/// fixture, shared by the tests.
struct Loading {
    lattice: Lattice,
    fields: [V; 3],
    positions: [Field<V>; 3],
}

fn loading() -> &'static Loading {
    static LOADING: OnceLock<Loading> = OnceLock::new();
    LOADING.get_or_init(|| {
        let lattice = lattice();
        let fields = [0.0, FIELD, -FIELD].map(|s| X * s);
        let positions = fields.map(|f| lattice.mechanical_equilibrium(f, CONVERGED_STEPS));
        Loading {
            lattice,
            fields,
            positions,
        }
    })
}

/// The largest coefficient of a field of vectors.
fn largest(field: &Field<V>) -> f64 {
    field
        .iter()
        .flat_map(|v| v.c)
        .fold(0.0, |m, x| larger(m, x.abs()))
}

/// numga's `assert_allclose`: `|actual - desired| <= atol + rtol |desired|`.
fn close(actual: f64, desired: f64, atol: f64, rtol: f64) -> bool {
    (actual - desired).abs() <= atol + rtol * desired.abs()
}

/// A field of linear forms bound to a displacement field, summed over the sites.
fn bound(gradient: &Field<Form>, step: &Field<V>) -> f64 {
    gradient
        .iter()
        .zip(step.iter())
        .map(|(g, d)| g.of(d).s())
        .sum()
}

/// The curvature as a map on displacement fields.
fn stiffness(curvature: &SparseMap<Form2>) -> FieldMap<f64> {
    curvature.map_cells(Scalar::as_map)
}

/// The identity on fields over `n` sites.
fn identity(n: usize) -> FieldMap<f64> {
    SparseMap::from_diagonal(&Field::from_fn(n, |_| V::slot()))
}

/// The lowest eigenvalue of a symmetric field map.
fn lowest(map: &FieldMap<f64>) -> f64 {
    map.eigh(&identity(map.shape().0), 1).0[0]
}

/// The derivatives through the dipoles' solve: gax's field derivatives of the energy.
fn through_the_solve(lattice: &Lattice, positions: &Field<V>, applied: V) -> Derivatives {
    let (_, gradient, curvature) = hessian(|x| lattice.energy(x, applied), positions);
    Derivatives {
        gradient,
        curvature,
    }
}

/// A field of `f64` values as one of coefficients `T`.
fn lifted<T: Real>(field: &Field<V>) -> Field<Vt<T>> {
    field.map(lift::<T>)
}

/// A random displacement field, `scale` large.
fn displacement(seed: u64, n: usize, scale: f64) -> Field<V> {
    let mut draws = rng(seed);
    Field::from_fn(n, |_| V::new(draws.normal(), draws.normal()) * scale)
}

#[test]
fn the_chain_rule_gives_the_derivatives_through_the_solve() {
    let lattice = lattice();
    // A shape off its equilibrium, in a field off the lattice's axes.
    let positions = &lattice.rest + &displacement(5, lattice.particles(), 0.05);
    let applied = V::from_angle(0.4) * FIELD;
    let chained = lattice.derivatives(&positions, applied);
    let solved = through_the_solve(&lattice, &positions, applied);
    let difference = |a: &Field<Form>, b: &Field<Form>| {
        a.iter()
            .zip(b.iter())
            .map(|(f, g)| f.max_abs_diff(&g))
            .fold(0.0, larger)
    };
    assert!(difference(&chained.gradient, &solved.gradient) < 1e-11);
    for seed in 0..3 {
        let step = displacement(seed, lattice.particles(), 1.0);
        let a = stiffness(&chained.curvature).of(&step);
        let b = stiffness(&solved.curvature).of(&step);
        assert!(largest(&(&a - &b)) < 1e-10);
    }
}

#[test]
fn polarization_minimizes_the_full_electrical_energy() {
    let Loading {
        lattice,
        fields,
        positions,
    } = loading();
    for (field, position) in fields.iter().zip(positions) {
        let response = lattice.dipole_response(position);
        let dipoles = lattice.dipoles(position, *field);
        let applied = Field::from_fn(lattice.particles(), |_| *field);
        assert!(largest(&(&response.of(&dipoles) - &applied)) < ROUND_OFF);
        assert!(is_self_adjoint(&response, ROUND_OFF));
        // The electrical energy of any dipoles at this shape, least at the solved ones.
        let electrical = |p: &Field<Vt<_>>| held_energy(lattice, &lifted(position), p, *field);
        let (_, stationary) = gradient(electrical, &dipoles);
        assert!(
            stationary
                .iter()
                .all(|g| g.max_abs_diff(&Form::zero()) < ROUND_OFF)
        );
        let reduced = lattice.energy(position, *field) - lattice.elastic_energy(position);
        let held = held_energy(lattice, position, &dipoles, *field);
        assert!((held - reduced).abs() < ROUND_OFF);
        assert!(lowest(&response) > 20.0);
    }
}

/// The electrical energy of dipoles held at `dipoles` at a shape: their cost and mutual
/// interaction, half their pairing with the response's image of them, less their pairing with
/// the applied field.
fn held_energy<T: Real>(
    lattice: &Lattice,
    shape: &Field<Vt<T>>,
    dipoles: &Field<Vt<T>>,
    field: V,
) -> T {
    let image = lattice.dipole_response(shape).of(dipoles);
    let field = lift::<T>(field);
    let half = T::from_f64(0.5);
    dipoles
        .iter()
        .zip(image.iter())
        .fold(T::zero(), |e, (p, r)| {
            e + (p | r).s() * half - (field | p).s()
        })
}

/// numga's test of the typed derivatives, at the strongest field: a displacement and another,
/// both small, and the central differences' increment.
struct Probe<'a> {
    lattice: &'a Lattice,
    position: &'a Field<V>,
    field: V,
    step: Field<V>,
    other: Field<V>,
    increment: f64,
}

impl Probe<'_> {
    fn new() -> Probe<'static> {
        let Loading {
            lattice,
            fields,
            positions,
        } = loading();
        let n = lattice.particles();
        Probe {
            lattice,
            position: &positions[1],
            field: fields[1],
            step: displacement(2, n, 0.01),
            other: displacement(3, n, 0.01),
            increment: 1e-3,
        }
    }

    /// The shape moved by the increment along the displacement, forward and back.
    fn shifted(&self) -> [Field<V>; 2] {
        [1.0, -1.0].map(|sign| self.position + &self.step.scaled(sign * self.increment))
    }

    /// The central difference of a field along the displacement.
    fn change(&self, f: impl Fn(&Field<V>) -> Field<V>) -> Field<V> {
        let [upper, lower] = self.shifted();
        (&f(&upper) - &f(&lower)).scaled(0.5 / self.increment)
    }
}

/// numga's `assert_allclose` of two fields of vectors, with its central-difference bounds.
fn all_close(actual: &Field<V>, desired: &Field<V>) -> bool {
    let pairs = actual.iter().zip(desired.iter());
    pairs
        .flat_map(|(a, d)| a.c.into_iter().zip(d.c))
        .all(|(a, d)| close(a, d, 3e-9, 1e-6))
}

#[test]
fn typed_derivatives_predict_changes_of_energy_and_response() {
    let probe = Probe::new();
    let (lattice, field, step) = (probe.lattice, probe.field, &probe.step);
    let Derivatives {
        gradient,
        curvature,
    } = lattice.derivatives(probe.position, field);
    // These bounds test central-difference accuracy rather than round-off.
    let [upper, lower] = probe.shifted();
    let energy = |x: &Field<V>| lattice.energy(x, field);
    let energy_change = (energy(&upper) - energy(&lower)) / (2.0 * probe.increment);
    assert!(close(bound(&gradient, step), energy_change, 3e-9, 1e-6));
    let k = stiffness(&curvature);
    let symmetric = step.dot(&k.of(&probe.other)) - probe.other.dot(&k.of(step));
    assert!(symmetric.abs() < ROUND_OFF);

    // The response's change with the shape, bound to the dipoles and a displacement: along the
    // displacement as the derivatives' one direction.
    let dipoles = lattice.dipoles(probe.position, field);
    let moving: Field<Vt<Dual<f64, 1>>> = Field::from_fn(lattice.particles(), |i| {
        let (p, d) = (probe.position.site(i), step.site(i));
        Vt::new(Dual::new(p.c[0], [d.c[0]]), Dual::new(p.c[1], [d.c[1]]))
    });
    let image = lattice
        .dipole_response(&moving)
        .of(&lifted::<Dual<f64, 1>>(&dipoles));
    let predicted = image.map(|v| v.map_coefs(|d| d.du[0]));
    let measured = probe.change(|x| lattice.dipole_response(x).of(&dipoles));
    assert!(all_close(&predicted, &measured));
}

/// numga's check that the curvature bound to the displacement is the gradient's change.
#[test]
fn the_curvature_predicts_the_change_of_the_gradient() {
    let probe = Probe::new();
    let (lattice, field) = (probe.lattice, probe.field);
    let curvature = lattice.derivatives(probe.position, field).curvature;
    let predicted = stiffness(&curvature).of(&probe.step);
    let measured = probe.change(|x| lattice.derivatives(x, field).gradient.map(through_metric));
    assert!(all_close(&predicted, &measured));
}

#[test]
fn dipole_readjustment_changes_stiffness_but_not_the_stationary_first_derivative() {
    let Loading {
        lattice,
        fields,
        positions,
    } = loading();
    let (position, field) = (&positions[1], fields[1]);
    let dipoles = lattice.dipoles(position, field);
    // The energy with the dipoles held at their equilibrium for this shape.
    let (_, relaxed) = gradient(|x| lattice.energy(x, field), position);
    let (_, fixed) = gradient(
        |x| lattice.elastic_energy(x) + held_energy(lattice, x, &lifted(&dipoles), field),
        position,
    );
    for (a, b) in relaxed.iter().zip(fixed.iter()) {
        assert!(a.max_abs_diff(&b) < ROUND_OFF);
    }
    let (_, _, full) = hessian(|x| lattice.energy(x, field), position);
    let (_, _, frozen) = hessian(
        |x| lattice.elastic_energy(x) + held_energy(lattice, x, &lifted(&dipoles), field),
        position,
    );
    let compression = position.map(|p| -X * (X | p).s());
    let pair =
        |curvature: &SparseMap<Form2>| compression.dot(&stiffness(curvature).of(&compression));
    // Allowing an internal degree of freedom to relax softens the mechanical response.
    assert!(pair(&frozen) - pair(&full) > 0.1);
}

#[test]
fn mechanical_equilibria_are_stable_and_even_in_the_field() {
    let Loading {
        lattice,
        fields,
        positions,
    } = loading();
    for (field, position) in fields.iter().zip(positions) {
        let solved = through_the_solve(lattice, position, *field);
        assert!(
            solved
                .gradient
                .iter()
                .all(|g| g.max_abs_diff(&Form::zero()) < ROUND_OFF)
        );
        assert!(lowest(&stiffness(&solved.curvature)) > 0.05);
    }
    assert!(largest(&(&positions[0] - &lattice.rest)) < ROUND_OFF);
    assert!(largest(&(&positions[1] - &positions[2])) < ROUND_OFF);
    let dipoles = [1, 2].map(|k| lattice.dipoles(&positions[k], fields[k]));
    assert!(largest(&(&dipoles[0] + &dipoles[1])) < ROUND_OFF);
    assert!(axial_strain(&positions[1], &lattice.rest, X) < -0.05);
}

#[test]
fn rotating_the_lattice_and_field_carries_the_whole_response() {
    let Loading {
        lattice,
        fields,
        positions,
    } = loading();
    let turn = Pseudoscalar::new(-0.37).exp();
    let turned = Lattice {
        rest: lattice.rest.map(|p| turn >> p),
        ..lattice.clone()
    };
    for (field, position) in fields.iter().zip(positions) {
        let moved = position.map(|p| turn >> p);
        let change = turned.energy(&moved, turn >> *field) - lattice.energy(position, *field);
        assert!(change.abs() < ROUND_OFF);
        let dipoles = lattice.dipoles(position, *field).map(|p| turn >> p);
        let rotated = turned.dipoles(&moved, turn >> *field);
        assert!(largest(&(&rotated - &dipoles)) < ROUND_OFF);
    }
}

/// The scenario's checks: the relaxation of numga's four Newton steps has converged at the
/// strongest field (the port's own since numga dropped it from `main()`), the unloaded lattice
/// rests at its reference sites (to round-off; numga's bound is now `1e-6`), and the lattice
/// contracts along the field and widens across it; and numga's numbers at the strongest field.
#[test]
fn the_loading_matches_numga() {
    let Loading {
        lattice,
        fields,
        positions,
    } = loading();
    let quick = lattice.mechanical_equilibrium(fields[1], NEWTON_STEPS);
    let (_, residual) = gradient(|x| lattice.energy(x, fields[1]), &quick);
    assert!(
        residual
            .iter()
            .all(|g| g.max_abs_diff(&Form::zero()) < 1e-3)
    );
    assert!(
        largest(&(&lattice.mechanical_equilibrium(X * 0.0, NEWTON_STEPS) - &lattice.rest))
            < ROUND_OFF
    );
    assert!(axial_strain(&quick, &lattice.rest, X) < 0.0);
    assert!(axial_strain(&quick, &lattice.rest, Y) > 0.0);
    // numga: strains -0.0752077 along and 0.0017998 across, energy -3.4760410.
    assert!((axial_strain(&positions[1], &lattice.rest, X) + 0.075_207_671_507).abs() < 1e-9);
    assert!((axial_strain(&positions[1], &lattice.rest, Y) - 0.001_799_822_048).abs() < 1e-9);
    assert!((lattice.energy(&positions[1], fields[1]) + 3.476_040_95).abs() < 1e-7);
}

/// numga's `main()`: electrostriction is quadratic in the field, so doubling a weak field
/// quadruples the strain along it (the loading curve's samples 1 and 2 of 25).
#[test]
fn the_strain_is_quadratic_in_a_weak_field() {
    let lattice = lattice();
    let loading = lattice.loading_curve(FIELD, LOAD_SAMPLES, NEWTON_STEPS);
    let parallel = |k: usize| axial_strain(&loading[k].1.positions, &lattice.rest, X);
    assert!((parallel(2) / parallel(1) - 4.0).abs() < 0.05);
}

/// The largest distance between the sites of two fields.
fn farthest(a: &Field<V>, b: &Field<V>) -> f64 {
    (a - b).iter().map(|d| d.norm()).fold(0.0, larger)
}

/// numga's `main()`: half a turn of the field restores the shape and reverses the dipoles.
/// The frames are a continuation: the first takes its four Newton steps from the reference
/// lattice, the one half a turn on from the frame before it.
#[test]
fn half_a_turn_of_the_field_restores_the_shape_and_reverses_the_dipoles() {
    let lattice = lattice();
    let states: Vec<State> = lattice
        .turning_states(FIELD, FRAMES, NEWTON_STEPS)
        .take(FRAMES / 2 + 1)
        .collect();
    let (initial, opposite) = (&states[0], &states[FRAMES / 2]);
    assert!(opposite.applied.approx_eq(&-initial.applied, ROUND_OFF));
    assert!(farthest(&opposite.positions, &initial.positions) < 1e-3);
    assert!(farthest(&opposite.dipoles, &-&initial.dipoles) < 1e-3);
}

/// The continuation is what it says: a frame is the Newton steps from the frame before it, and
/// the first frame is the equilibrium from the reference lattice.
#[test]
fn each_turning_frame_continues_the_one_before() {
    let lattice = lattice();
    let states: Vec<State> = lattice.turning_states(FIELD, FRAMES, 2).take(3).collect();
    let first = lattice.mechanical_equilibrium(states[0].applied, 2);
    assert!(farthest(&states[0].positions, &first) == 0.0);
    for pair in states.windows(2) {
        let continued = lattice.relaxed(pair[0].positions.clone(), pair[1].applied, 2);
        assert!(farthest(&pair[1].positions, &continued) == 0.0);
        let dipoles = lattice.dipoles(&pair[1].positions, pair[1].applied);
        assert!(farthest(&pair[1].dipoles, &dipoles) == 0.0);
    }
    // After two steps a frame from rest is another shape than the continued one.
    let from_rest = lattice.mechanical_equilibrium(states[2].applied, 2);
    assert!(farthest(&states[2].positions, &from_rest) > 1e-6);
}

/// numga's test at `6e6dbaa4`: a patch of one ring, loaded in two samples of two Newton steps
/// and turned in two frames.
#[test]
fn electrostriction_loading_and_turning_on_one_ring() {
    let lattice = reference_lattice(1);
    let loading = lattice.loading_curve(FIELD, 2, 2);
    let (unloaded, loaded) = (&loading[0].1, &loading[1].1);
    // numga: 1e-6. Without a field the Newton steps leave the reference lattice where it is.
    assert!(farthest(&unloaded.positions, &lattice.rest) < ROUND_OFF);
    assert!(axial_strain(&loaded.positions, &lattice.rest, X) < 0.0);
    assert!(axial_strain(&loaded.positions, &lattice.rest, Y) > 0.0);
    assert_eq!(lattice.turning_states(FIELD, 2, 2).count(), 2);
}

/// The softening as the dipoles readjust, `-Jᵀ R⁻¹ J`, written out by hand as the port had
/// it before `gax::field::hessian_at_equilibrium`: `J` the change of the response's image of
/// the dipoles as each coordinate of each site moves, solved by the response's factorization
/// `lu`, every block from its four pairings.
fn readjustment_by_hand(
    lattice: &Lattice,
    positions: &Field<V>,
    dipoles: &Field<V>,
    lu: &SparseLu<Vector, f64>,
) -> SparseMap<Form2> {
    let n = lattice.particles();
    let changes: Vec<[Field<V>; 2]> = (0..n)
        .map(|k| response_change(lattice, positions, dipoles, k))
        .collect();
    let solved: Vec<[Field<V>; 2]> = changes
        .iter()
        .map(|columns| columns.each_ref().map(|c| lu.solve(c)))
        .collect();
    let between = |i: usize, k: usize| {
        let entry = |a: usize, c: usize| -changes[i][a].dot(&solved[k][c]);
        let rows = [0, 1].map(|a| [0, 1].map(|c| entry(a, c)));
        (i, k, Form2::from_coeffs([rows]))
    };
    SparseMap::from_triples((0..n * n).map(|q| between(q / n, q % n)), (n, n))
}

/// How the response's image of the dipoles changes as site `k` moves along `x` and `y`: two
/// fields over the particles, from one evaluation with the site's coordinates as the
/// derivatives' directions.
fn response_change(
    lattice: &Lattice,
    positions: &Field<V>,
    dipoles: &Field<V>,
    k: usize,
) -> [Field<V>; 2] {
    type D = Dual<f64, 2>;
    let seeded: Field<Vt<D>> = Field::from_fn(positions.len(), |i| {
        let v = positions.site(i);
        let coefficient = |c: usize| {
            if i == k {
                D::variable(v.c[c], c)
            } else {
                D::constant(v.c[c])
            }
        };
        Vt::<D>::new(coefficient(0), coefficient(1))
    });
    let image = lattice.response_image(&seeded, dipoles);
    [0, 1].map(|c| image.map(|v| v.map_coefs(|d| d.du[c])))
}

/// The energy's derivatives with the readjustment by hand.
fn derivatives_by_hand(lattice: &Lattice, positions: &Field<V>, applied: V) -> Derivatives {
    let Held {
        response,
        dipoles,
        derivatives,
    } = lattice.held(positions, applied);
    let softening = readjustment_by_hand(lattice, positions, &dipoles, &response);
    Derivatives {
        gradient: derivatives.gradient,
        curvature: &derivatives.curvature + &softening,
    }
}

/// The library's Hessian at the dipoles' equilibrium is the one written out by hand.
#[test]
fn the_readjustment_is_the_one_by_hand() {
    let lattice = lattice();
    let positions = &lattice.rest + &displacement(5, lattice.particles(), 0.05);
    let applied = V::from_angle(0.4) * FIELD;
    let ours = lattice.derivatives(&positions, applied).curvature;
    let by_hand = derivatives_by_hand(&lattice, &positions, applied).curvature;
    let mut size = 0.0;
    for seed in 0..3 {
        let step = displacement(seed, lattice.particles(), 1.0);
        let (a, b) = (stiffness(&ours).of(&step), stiffness(&by_hand).of(&step));
        assert!(largest(&(&a - &b)) < ROUND_OFF);
        size = larger(size, largest(&b));
    }
    assert!(size > 1.0);
}

/// The 1-minute load of the machine.
fn load() -> f64 {
    let text = std::fs::read_to_string("/proc/loadavg").expect("the load");
    text.split_whitespace()
        .next()
        .and_then(|first| first.parse().ok())
        .expect("a number")
}

/// Wait until the 1-minute load is under 1.5, for ten minutes at most: the load a timing
/// starts at, and whether it fell that far.
fn a_quiet_machine() -> (f64, bool) {
    let start = std::time::Instant::now();
    loop {
        let now = load();
        if now < 1.5 || start.elapsed().as_secs() >= 600 {
            return (now, now < 1.5);
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
}

/// The time of a call of `f` in seconds, over a batch of `calls` calls: kept in `best` where
/// it is the least so far.
fn timed<R>(best: &mut f64, calls: usize, mut f: impl FnMut() -> R) {
    let start = std::time::Instant::now();
    for _ in 0..calls {
        std::hint::black_box(f());
    }
    *best = best.min(start.elapsed().as_secs_f64() / calls as f64);
}

/// H5's measurement (docs/design.md, ADR-079): the energy's gradient through the dipoles'
/// solve on the tape, with the solve recorded operation by operation and as one call with its
/// rule; and the energy's Hessian with the readjustment by hand, by
/// `gax::field::hessian_at_equilibrium`, and by the tape's columns either way. Old and new
/// interleaved, the best of seven batches, three times over; started once the machine's
/// 1-minute load is under 1.5. With them, what the gradient is made of: the energy's value
/// and the dipoles' solve alone in `f64`, and the Hessian of the energy with the dipoles
/// held by the tape's columns (what a second-order function that took the energy whole
/// would pay for its explicit part).
#[test]
#[ignore = "a timing"]
fn time_the_derivatives_through_the_solve() {
    let Loading {
        lattice,
        fields,
        positions,
    } = loading();
    let (position, field) = (&positions[1], fields[1]);
    let (started, quiet) = a_quiet_machine();
    println!(
        "the 1-minute load at the start: {started:.2}{}",
        if quiet {
            ""
        } else {
            " (it did not fall under 1.5 in ten minutes)"
        }
    );
    let recorded = |on: bool, f: &dyn Fn()| {
        let rules = gax::tape::set_rules(on);
        f();
        gax::tape::set_rules(rules);
    };
    let slope = || {
        std::hint::black_box(gradient(
            |x| lattice.energy(x, field),
            std::hint::black_box(position),
        ));
    };
    let columns = || {
        std::hint::black_box(hessian(
            |x| lattice.energy(x, field),
            std::hint::black_box(position),
        ));
    };
    recorded(false, &slope);
    let entries = gax::tape::usage::<f64>();
    recorded(true, &slope);
    let with_rule = gax::tape::usage::<f64>();
    println!(
        "one recording of the energy: {} entries ({} bytes) by operations, {} ({} bytes) with the rule",
        entries.operations, entries.bytes, with_rule.operations, with_rule.bytes
    );
    let dipoles = lattice.dipoles(position, field);
    for repeat in 0..3 {
        // The gradient by operations and by the rule; the Hessian by hand and by the library;
        // the tape's Hessian by operations and by the rule; the value, the solve, and the
        // held energy's Hessian by the tape.
        let mut best = [f64::INFINITY; 9];
        for _ in 0..7 {
            timed(&mut best[0], 200, || recorded(false, &slope));
            timed(&mut best[1], 200, || recorded(true, &slope));
            timed(&mut best[2], 200, || {
                derivatives_by_hand(lattice, std::hint::black_box(position), field)
            });
            timed(&mut best[3], 200, || {
                lattice.derivatives(std::hint::black_box(position), field)
            });
            timed(&mut best[4], 3, || recorded(false, &columns));
            timed(&mut best[5], 3, || recorded(true, &columns));
            timed(&mut best[6], 200, || {
                lattice.energy(std::hint::black_box(position), field)
            });
            timed(&mut best[7], 200, || {
                lattice.dipoles(std::hint::black_box(position), field)
            });
            timed(&mut best[8], 3, || {
                hessian(
                    |x| {
                        lattice.elastic_energy(x)
                            + held_energy(lattice, x, &lifted(&dipoles), field)
                    },
                    std::hint::black_box(position),
                )
            });
        }
        let us = best.map(|t| t * 1e6);
        println!(
            "run {repeat}: the gradient {:.1} µs by operations, {:.1} µs by the rule (ratio {:.2}); \
             the Hessian {:.1} µs by hand, {:.1} µs by hessian_at_equilibrium (ratio {:.2}); \
             the tape's Hessian {:.0} µs by operations, {:.0} µs by the rule (ratio {:.2}); load {:.2}",
            us[0],
            us[1],
            us[0] / us[1],
            us[2],
            us[3],
            us[3] / us[2],
            us[4],
            us[5],
            us[4] / us[5],
            load()
        );
        println!(
            "run {repeat}: the energy's value {:.1} µs, of which the dipoles' solve {:.1} µs; \
             the held energy's Hessian by the tape {:.0} µs",
            us[6], us[7], us[8]
        );
    }
}

/// The time of a Newton step of the scenario's lattice, at the strongest field's equilibrium.
#[test]
#[ignore = "a timing"]
fn time_a_newton_step() {
    let Loading {
        lattice,
        fields,
        positions,
    } = loading();
    let (position, field) = (&positions[1], fields[1]);
    let (started, quiet) = a_quiet_machine();
    println!(
        "the 1-minute load at the start: {started:.2}{}",
        if quiet {
            ""
        } else {
            " (it did not fall under 1.5 in ten minutes)"
        }
    );
    let mut best = [f64::INFINITY; 2];
    for _ in 0..7 {
        let start = std::time::Instant::now();
        for _ in 0..200 {
            std::hint::black_box(lattice.newton_step(std::hint::black_box(position), field));
        }
        best[0] = best[0].min(start.elapsed().as_secs_f64() / 200.0);
        let start = std::time::Instant::now();
        for _ in 0..200 {
            std::hint::black_box(lattice.derivatives(std::hint::black_box(position), field));
        }
        best[1] = best[1].min(start.elapsed().as_secs_f64() / 200.0);
    }
    println!(
        "a Newton step: {:.1} µs, of which its derivatives {:.1} µs (the best of 7 runs of 200)",
        best[0] * 1e6,
        best[1] * 1e6
    );
}

#[test]
fn a_frame_draws() {
    gax_numga_examples::app::assert_draws_with(super::draw, &super::scene(), 1.0);
}
