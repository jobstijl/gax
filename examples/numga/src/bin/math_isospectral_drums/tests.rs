//! numga's tests of `35797de`, at their sizes and tolerances: the transplantation is invertible
//! and intertwines the wave operators and the seams at every lattice size; independent
//! eigensolves of the two drums give the same frequencies, and the transplanted modes are the
//! target's (since `6e6dbaa4` numga tests 4 subdivisions at 1e-9, and 6 subdivisions and 6 modes
//! at 1e-8). And the scenario's checks, numga's `main()` at `6e6dbaa4`.

use super::drums::*;
use super::scenes::*;
use gax::field::{Field, SparseMap};
use gax_numga_examples::testing::larger;
use std::collections::HashMap;

const ROUND_OFF: f64 = 1e-10;

/// The largest size of a field's numbers.
fn largest(field: &Field<Scalar>) -> f64 {
    field.iter().map(|x| x.s().abs()).fold(0.0, larger)
}

/// The largest entry of `a − b`, their couplings summed site by site.
fn largest_difference(a: &SparseMap<ScalarMap>, b: &SparseMap<ScalarMap>) -> f64 {
    let mut sums = HashMap::new();
    for (r, c, cell) in a.couplings() {
        *sums.entry((r, c)).or_insert(0.0) += cell.of(Scalar::new(1.0)).s();
    }
    for (r, c, cell) in b.couplings() {
        *sums.entry((r, c)).or_insert(0.0) -= cell.of(Scalar::new(1.0)).s();
    }
    sums.values().map(|x: &f64| x.abs()).fold(0.0, larger)
}

#[test]
fn transplantation_is_invertible_and_intertwines_every_field() {
    for n in [4, 5, 6, 7, 8] {
        let source = Drum::new(&SOURCE, LATTICE, n);
        let target = Drum::new(&TARGET, LATTICE, n);
        let mixing = tile_mixing(&CONTRIBUTORS, &SIGNS, tile_samples(n));
        let transplant = target
            .assembly
            .compose(&mixing.compose(&source.restriction));
        let (source_laplacian, target_laplacian) = (source.laplacian(n), target.laplacian(n));

        // Every nodal impulse comes back, so no field lies in the transplant's kernel: one
        // factorization, solved for each.
        let sites = source.interior.len();
        let lu = transplant.factor().expect("the transplant is invertible");
        for i in 0..sites {
            let impulse = Field::from_fn(sites, |k| Scalar::new(f64::from(u8::from(k == i))));
            let restored = lu.solve(&transplant.of(&impulse));
            let worst = restored
                .iter()
                .zip(impulse.iter())
                .map(|(a, b)| (a - b).s().abs())
                .fold(0.0, larger);
            assert!(worst < ROUND_OFF, "n = {n}, impulse {i}: {worst}");
        }
        let commutator = largest_difference(
            &target_laplacian.compose(&transplant),
            &transplant.compose(&source_laplacian),
        );
        assert!(commutator < ROUND_OFF, "n = {n}: {commutator}");
        let seams = largest_difference(
            &target.restriction.compose(&transplant),
            &mixing.compose(&source.restriction),
        );
        assert!(seams < ROUND_OFF, "n = {n}: {seams}");
    }
}

#[test]
fn independent_eigensolves_and_transplanted_modes_have_the_same_frequencies() {
    let (n, modes) = (12, 10);
    let source = Drum::new(&SOURCE, LATTICE, n);
    let target = Drum::new(&TARGET, LATTICE, n);
    let transplant = target
        .assembly
        .compose(&tile_mixing(&CONTRIBUTORS, &SIGNS, tile_samples(n)).compose(&source.restriction));
    let (source_laplacian, target_laplacian) = (source.laplacian(n), target.laplacian(n));
    let identity = identity(source.interior.len());
    let (source_values, source_modes) = source_laplacian.eigh(&identity, modes);
    let (target_values, _) = target_laplacian.eigh(&identity, modes);
    for (a, b) in source_values.iter().zip(&target_values) {
        assert!((a - b).abs() < ROUND_OFF, "{a} {b}");
    }
    for (mode, value) in source_modes.iter().zip(&source_values) {
        let moved = transplant.of(mode);
        let residual = &target_laplacian.of(&moved) - &moved.map(|x| x * *value);
        assert!(residual.iter().all(|r| r.s().abs() < ROUND_OFF));
    }
}

/// Every tile of both drums has doubled area one, either way round.
#[test]
fn the_tiles_have_unit_doubled_area() {
    for tiles in [&SOURCE, &TARGET] {
        for [a, b, c] in lattice_tiles(tiles, LATTICE) {
            let doubled = ((b - a) & (c - a)).s();
            assert!((doubled * doubled - 1.0).abs() < 1e-9, "{doubled}");
        }
    }
}

/// The transplant carries the scene's waves across the wave operators (1e-6), and on them the
/// target's tiles are the mixed source tiles (1e-9).
#[test]
fn the_scenarios_transplant_carries_the_waves_across() {
    let pair = Pair::new(SUBDIVISIONS, MODES);
    for mode in &pair.modes {
        let a = pair.target_laplacian.of(&pair.transplant.of(mode));
        let b = pair.transplant.of(&pair.source_laplacian.of(mode));
        assert!(largest(&(&a - &b)) < 1e-6);
        let tiles = pair.target.restriction.of(&pair.transplant.of(mode));
        let mixed = pair.mixing.of(&pair.source.restriction.of(mode));
        let seams = largest(&(&tiles - &mixed));
        assert!(seams < 1e-9, "{seams}");
    }
}

/// On every frame of the vibration the transplanted field has twice the source field's sum of
/// squares over the vertices, and both fields vanish on the rim.
#[test]
fn the_transplant_doubles_the_squared_norm_and_keeps_the_rim_still() {
    let pair = Pair::new(SUBDIVISIONS, MODES);
    let rims = [&pair.source, &pair.target].map(|drum| drum.mesh.exterior(0));
    for frame in 0..FRAMES {
        let [source, target] = pair.vibration(frame as f64 / FRAMES as f64);
        let (source_norm, target_norm) = (source.dot(&source), target.dot(&target));
        let law = target_norm - 2.0 * source_norm;
        assert!(law.abs() < 1e-9, "frame {frame}: {law} of {source_norm}");
        for (field, rim) in [&source, &target].into_iter().zip(&rims) {
            assert!(!rim.is_empty());
            assert!(rim.iter().all(|&v| field.site(v).s().abs() < 1e-9));
        }
    }
}

#[test]
fn frames_draw() {
    let shown = super::shown();
    for t in [0.0, 1.4] {
        gax_numga_examples::app::assert_draws_with(super::draw, &shown, t);
    }
}
