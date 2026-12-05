//! numga's test of the example, the checks of its `main()`, and the port's own against the
//! oracle's numbers and against gax's derivative.

use std::collections::BTreeMap;

use gax::field::{Field, gradient_of_sum};
use gax::{ApproxEq, Real, vga3d};
use gax_numga_examples::rng;

use crate::magnet::{Magnetic, Rotor, Scalar, Spin, film};
use crate::scenes::{
    CRYSTAL_FIELD, DAMPING, DRIFT_SPEED, N_CRYSTAL_FRAMES, N_SITES, N_SMOOTHING, SEED,
    SWEEP_TEMPERATURE, SWEEP_TURNING_FRAMES, TIME_STEP, current_drive, decomposed_energy, drives,
    field_sweep, relaxation, reversed_domains, smoothed, smoothed_noise, sweep_schedule,
    torus_lattice, total_charge,
};

/// numga's numbers on the torus of 4 by 4 sites (`fixture.txt`, written by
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

/// A list of the oracle's as spins, three coefficients each (on `x y z`).
fn spins_of(list: &[f64]) -> Field<Spin> {
    let (triples, _) = list.as_chunks::<3>();
    triples
        .iter()
        .map(|&[x, y, z]| Spin::new(x, y, z))
        .collect()
}

/// A list of the oracle's as fields, three coefficients each (on `yz zx xy`).
fn fields_of(list: &[f64]) -> Field<Magnetic> {
    let (triples, _) = list.as_chunks::<3>();
    let fields = triples
        .iter()
        .map(|&[yz, zx, xy]| Magnetic::new(yz, zx, xy));
    fields.collect()
}

/// Whether every site of `a` is within `tolerance` of `b`'s.
fn all_near<X: gax::Extensor + ApproxEq>(a: &Field<X>, b: &Field<X>, tolerance: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(p, q)| p.abs_diff_eq(&q, tolerance))
}

/// numga's `test_one_step_runs_and_draws`: on the torus of 4 by 4 sites, two frames of one
/// substep at the sweep's temperature under a drift. The spins keep unit norm to `1e-10`,
/// the energies are finite, and the total charge of each frame is a whole number,
/// `|sin(π Q)| < 1e-7`; and a frame draws.
#[test]
fn one_step_runs_and_draws() {
    let (magnet, _) = torus_lattice(4);
    let spins = smoothed_noise(&magnet, N_SMOOTHING, SEED);
    let drives = drives(&[CRYSTAL_FIELD; 2], &[DRIFT_SPEED; 2], &[TIME_STEP; 2]);
    let mut rng = rng::rng(SEED);
    let states = magnet.dynamics(spins, &drives, DAMPING, SWEEP_TEMPERATURE, 1, &mut rng);
    assert_eq!(states.len(), 2);
    assert!(states[1].iter().all(|s| (s.norm() - 1.0).abs() < 1e-10));
    assert!(!all_near(&states[0], &states[1], 1e-3));
    for state in &states {
        assert!(magnet.energy(drives[0].applied, state).s().is_finite());
        let charge = total_charge(&magnet, state).s();
        assert!(
            (charge - charge.round()).abs() < 1e-7 / core::f64::consts::PI,
            "{charge}"
        );
    }
    let shown = crate::Shown::new(4, 3);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.0);
}

/// The port's check: the oracle's numbers on the same torus, site for site
/// (`shapes::flat_torus` has numga's vertices, bonds and triangles in numga's order), from
/// numga's own random draws. The smoothed spins, the carriers, the energy, the effective
/// field, the triangles' charges, and the spins after a cold rotor step under the drift.
#[test]
fn the_small_torus_is_numgas() {
    let numga = numga();
    let (magnet, _) = torus_lattice(4);
    let spins = smoothed(&magnet, &fields_of(&numga["noise"]), N_SMOOTHING);
    assert!(all_near(&spins, &spins_of(&numga["spins"]), 1e-14));
    let (carriers, _) = numga["carriers"].as_chunks::<4>();
    assert_eq!(carriers.len(), magnet.carriers.len());
    for (ours, &[s, yz, zx, xy]) in magnet.carriers.iter().zip(carriers) {
        let theirs = vga3d::Rotor::new(s, yz, zx, xy);
        assert!(ours.into_inner().abs_diff_eq(&theirs, 1e-14), "{ours:?}");
    }
    let applied = film() * CRYSTAL_FIELD;
    let energy = magnet.energy(applied, &spins);
    assert!(energy.abs_diff_eq(&Scalar::new(numga["energy"][0]), 1e-13));
    let field = magnet.effective_field(applied, &spins);
    assert!(all_near(
        &field,
        &fields_of(&numga["effective_field"]),
        1e-13
    ));
    let charges: Field<Scalar> = numga["charges"].iter().map(|&q| Scalar::new(q)).collect();
    assert!(all_near(&magnet.charges(&spins), &charges, 1e-14));
    let drives = drives(&[CRYSTAL_FIELD; 2], &[DRIFT_SPEED; 2], &[TIME_STEP; 2]);
    let mut rng = rng::rng(SEED);
    let states = magnet.dynamics(spins, &drives, DAMPING, 0.0, 1, &mut rng);
    assert!(all_near(&states[1], &spins_of(&numga["stepped"]), 1e-13));
}

/// A bond's exchange energy, over any number: the tail's spin carried across the bond,
/// as a field, paired with the head's, negated.
fn bond_energy<T: Real>(
    carrier: Rotor,
    tail: vga3d::intrinsic::Vector<(), T>,
    head: vga3d::intrinsic::Vector<(), T>,
) -> T {
    let carrier = carrier.into_inner().map_coefs(T::from_f64);
    -((carrier >> tail).hodge() & head).s()
}

/// A site's Zeeman energy, over any number: the applied field's pairing with the spin,
/// negated.
fn zeeman_energy<T: Real>(applied: Magnetic, spin: vga3d::intrinsic::Vector<(), T>) -> T {
    -(applied.map_coefs(T::from_f64) & spin).s()
}

/// The effective field numga writes out by hand is minus the energy's slope, by
/// `field::gradient_of_sum` (jets over each bond's two spins and over each site's own): the
/// slope along any change of a spin is minus the field's pairing with it.
#[test]
fn the_effective_field_is_minus_the_energys_slope() {
    let (magnet, _) = torus_lattice(5);
    let spins = smoothed_noise(&magnet, N_SMOOTHING, 3);
    let applied = film() * CRYSTAL_FIELD;
    let bonds: Vec<[usize; 2]> = magnet.topology.simplices(1).map(|e| [e[0], e[1]]).collect();
    let sites: Vec<[usize; 1]> = (0..spins.len()).map(|v| [v]).collect();
    let (exchange, bond_slopes) = gradient_of_sum(
        &bonds,
        |e, [tail, head]| bond_energy(magnet.carriers[e], tail, head),
        &spins,
    );
    let (zeeman, site_slopes) =
        gradient_of_sum(&sites, |_, [spin]| zeeman_energy(applied, spin), &spins);
    let energy = magnet.energy(applied, &spins).s();
    assert!((exchange + zeeman - energy).abs() < 1e-12 * energy.abs());
    let field = magnet.effective_field(applied, &spins);
    let mut largest = 0.0f64;
    for v in 0..spins.len() {
        for along in [
            Spin::new(1.0, 0.0, 0.0),
            Spin::new(0.0, 1.0, 0.0),
            Spin::new(0.0, 0.0, 1.0),
        ] {
            let slope = bond_slopes.site(v).of(along) + site_slopes.site(v).of(along);
            let by_hand = -(field.site(v) & along);
            assert!(slope.abs_diff_eq(&by_hand, 1e-13), "{slope:?} {by_hand:?}");
            largest = largest.max(slope.s().abs());
        }
    }
    assert!(largest > 1.0, "{largest}");
}

/// The checks of numga's `main()`, at its size (48 by 48 sites, 140 and twice 100 frames of
/// 12 substeps).
///
/// - Cold and undriven, the crystallization's energy never rises from a frame to the next
///   (`1e-10` of the first).
/// - The rotor steps keep unit norm through the sweep and the drive, `1e-9`.
/// - The crystal's total charge is minus its count of reversed domains, `1e-7`: every
///   domain is one skyrmion (see `SEED`).
/// - Above the collapse field every skyrmion has unwound: no charge on the sweep's plateau,
///   `1e-7`. numga takes the frames from the top of the ramp to the start of the fall; in
///   its own run the first of them, where the field first reaches its top, still holds two
///   skyrmions (charge −2, the others 0 to `1e-15`), so its assertion fails at its head. The
///   port's run holds four there (charge −4) and none from the next frame, from which it
///   checks the plateau.
/// - The bonds' exchange is Heisenberg exchange, the Dzyaloshinskii-Moriya twist and the
///   bond anisotropy, with the Zeeman term the total, `1e-9` of it (each bond at its own
///   angle; see `decomposed_energy`).
#[test]
fn the_runs_of_numgas_main() {
    let (magnet, _) = torus_lattice(N_SITES);
    let applied = film() * CRYSTAL_FIELD;
    let crystal_states = relaxation(&magnet, CRYSTAL_FIELD, N_CRYSTAL_FRAMES);
    let energies: Vec<f64> = crystal_states
        .iter()
        .map(|spins| magnet.energy(applied, spins).s())
        .collect();
    let rise = energies.windows(2).map(|pair| pair[1] - pair[0]);
    assert!(rise.fold(f64::MIN, gax_numga_examples::testing::larger) <= 1e-10 * energies[0].abs());
    let crystal = crystal_states.last().unwrap();

    let sweep_states = field_sweep(&magnet, crystal);
    let drive_states = current_drive(&magnet, crystal);
    assert_eq!(sweep_states.len(), sweep_schedule().len());
    for last in [sweep_states.last().unwrap(), drive_states.last().unwrap()] {
        assert!(last.iter().all(|spin| (spin.norm() - 1.0).abs() < 1e-9));
    }

    let (charge, domains) = (
        total_charge(&magnet, crystal).s(),
        reversed_domains(&magnet, crystal),
    );
    assert_eq!(domains, 14);
    assert!((charge + domains as f64).abs() < 1e-7, "{charge} {domains}");

    let plateau = &sweep_states[SWEEP_TURNING_FRAMES[2] + 1..SWEEP_TURNING_FRAMES[3]];
    for spins in plateau {
        let charge = total_charge(&magnet, spins).s();
        assert!(charge.abs() < 1e-7, "{charge}");
    }

    let total = magnet.energy(applied, crystal);
    let parts = decomposed_energy(&magnet, applied, crystal);
    let decomposed = parts
        .into_iter()
        .fold(Scalar::zero(), |sum, part| sum + part);
    assert!(
        total.abs_diff_eq(&decomposed, 1e-9 * total.s().abs()),
        "{total:?} {parts:?}"
    );
}

/// The drift term carries the texture along the current: a cold crystal under a drift moves
/// its reversed domains, keeping their count and its charge.
#[test]
fn a_current_keeps_the_charge() {
    let (magnet, _) = torus_lattice(24);
    let crystal_states = relaxation(&magnet, CRYSTAL_FIELD, N_CRYSTAL_FRAMES);
    let crystal = crystal_states.last().unwrap();
    let driven = current_drive(&magnet, crystal);
    let last = driven.last().unwrap();
    let (before, after) = (
        total_charge(&magnet, crystal).s(),
        total_charge(&magnet, last).s(),
    );
    assert!(
        before.abs() > 0.5 && (before - after).abs() < 1e-7,
        "{before} {after}"
    );
    assert!(!all_near(crystal, last, 0.1));
}
