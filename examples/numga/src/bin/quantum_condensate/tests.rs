//! numga's test of the example, the checks of its `main()`, and the port's own against the
//! oracle's numbers.

use std::collections::{BTreeMap, BTreeSet};

use gax::field::Field;
use gax::mesh::Topology;
use gax::{ApproxEq, vga2d};

use crate::cloud::{
    Scalar, Trap, Wave, a, b, phase_element, phase_response, triangle_windings, vortex_counts,
    wave_at,
};
use crate::scenes::{
    N_RINGS, N_STEPS, STRIDE, VORTEX_THRESHOLD, counting_radii, evolution, feynman_count,
    initial_cloud, initial_wave, trap_disk, trap_evolution, trap_on,
};

/// numga's numbers on the disk of 6 rings (`fixture.txt`, written by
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

/// The oracle's disk: its coordinates, and the trap on its triangles (scipy's Delaunay).
fn numgas_trap(numga: &BTreeMap<&'static str, Vec<f64>>) -> (Vec<vga2d::Vector>, Trap) {
    let (pairs, _) = numga["coordinates"].as_chunks::<2>();
    let coordinates: Vec<vga2d::Vector> = pairs
        .iter()
        .map(|&[x, y]| vga2d::Vector::new(x, y))
        .collect();
    let (corners, _) = numga["faces"].as_chunks::<3>();
    let faces: Vec<[usize; 3]> = corners
        .iter()
        .map(|face| face.map(|v| v as usize))
        .collect();
    let topology = Topology::new(coordinates.len(), &faces).unwrap();
    let trap = trap_on(topology, &coordinates);
    (coordinates, trap)
}

/// A list of the oracle's as waves, two coefficients each (on `a b`).
fn waves_of(list: &[f64]) -> Field<Wave> {
    let (pairs, _) = list.as_chunks::<2>();
    pairs
        .iter()
        .map(|&[on_a, on_b]| Wave::new(on_a, on_b))
        .collect()
}

/// A list of the oracle's as numbers.
fn scalars_of(list: &[f64]) -> Field<Scalar> {
    list.iter().map(|&v| Scalar::new(v)).collect()
}

/// The largest difference between two fields' sites.
fn largest_difference<X: gax::Extensor + ApproxEq>(ours: &Field<X>, theirs: &Field<X>) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    let sites = ours.iter().zip(theirs.iter());
    sites.fold(0.0, |most, (p, q)| most.max(p.max_abs_diff(&q)))
}

/// A triangle's corners from its least, in its sense: what two triangulations share.
fn canonical(face: [usize; 3]) -> [usize; 3] {
    let first = (0..3).min_by_key(|&k| face[k]).unwrap();
    [face[first], face[(first + 1) % 3], face[(first + 2) % 3]]
}

/// numga's `test_condensate_step_and_rendering`: on a disk of 2 rings one step keeps one
/// atom, `1e-10`; two frames draw; and the vortices are counted.
#[test]
fn condensate_step_and_rendering() {
    let trap = trap_disk(2);
    let states = trap_evolution(&trap, 1, 1);
    assert_eq!(states.len(), 2);
    let settled = states.last().unwrap();
    assert!(
        trap.atom_count(settled)
            .abs_diff_eq(&Scalar::new(1.0), 1e-10)
    );
    let counts = vortex_counts(&trap, settled, &counting_radii(), VORTEX_THRESHOLD);
    assert_eq!(counts.len(), counting_radii().len());
    let shown = crate::Shown::new(2, 1, 1);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.0);
    gax_numga_examples::app::assert_draws_with(crate::draw, &shown, 0.05);
}

/// The port's check: the oracle's numbers on its disk of 6 rings, on its own triangles and
/// from its own draws. The dual areas; the wave of numga's amplitudes and angles at one
/// atom; the wave after 2 and 4 steps, through the kept LU of the implicit operator; and, of
/// a wave that turns once about a place between the vertices, the triangles' windings and the
/// counts within three radii. numga's sense: that wave, turning from `a` to `b` as the place
/// goes round from `x` to `y`, winds by plus one.
#[test]
fn the_small_trap_is_numgas() {
    let numga = numga();
    let (coordinates, trap) = numgas_trap(&numga);
    assert!(largest_difference(&trap.dual_areas, &scalars_of(&numga["dual_areas"])) < 1e-13);
    let wave = initial_wave(
        &trap,
        &scalars_of(&numga["amplitudes"]),
        &scalars_of(&numga["angles"]),
    );
    assert!(largest_difference(&wave, &waves_of(&numga["wave0"])) < 1e-15);
    let states = evolution(&trap, wave, 4, 2);
    assert_eq!(states.len(), 3);
    assert!(largest_difference(&states[1], &waves_of(&numga["wave1"])) < 1e-13);
    assert!(largest_difference(&states[2], &waves_of(&numga["wave2"])) < 1e-13);

    let centre = vga2d::Vector::new(0.2, 0.3);
    let vortex: Field<Wave> = coordinates
        .iter()
        .map(|&at| {
            let angle = vga2d::Vector::new(1.0, 0.0).angle_to(at - centre);
            wave_at(Scalar::new(1.0), Scalar::new(angle))
        })
        .collect();
    let turns = triangle_windings(&trap.topology, &vortex);
    assert!(largest_difference(&turns, &scalars_of(&numga["vortex_turns"])) < 1e-13);
    let wound: Vec<f64> = turns
        .iter()
        .map(|turn| turn.s())
        .filter(|turn| turn.abs() > 0.5)
        .collect();
    assert_eq!(wound.len(), 1);
    assert!((wound[0] - 1.0).abs() < 1e-13, "{wound:?}");
    let counts = vortex_counts(&trap, &vortex, &[0.1, 1.0, 8.0], VORTEX_THRESHOLD);
    let theirs: Vec<usize> = numga["vortex_counts"].iter().map(|&n| n as usize).collect();
    assert_eq!(counts, theirs);
}

/// The crate's disk is numga's: the same vertices in the same order (to `1.4e-14` at radius
/// 8, the two libraries' cosines; checked at `1e-13`), and its Delaunay triangles are scipy's
/// set.
#[test]
fn the_crates_disk_is_numgas() {
    let numga = numga();
    let (_, theirs) = numgas_trap(&numga);
    let ours = trap_disk(6);
    assert!(largest_difference(&ours.vertices, &theirs.vertices) < 1e-13);
    let set = |trap: &Trap| -> BTreeSet<[usize; 3]> {
        let faces = trap.topology.simplices(2);
        faces.map(|f| canonical([f[0], f[1], f[2]])).collect()
    };
    assert_eq!(set(&ours), set(&theirs));
}

/// The checks of numga's `main()`, at its size (36 rings, 3 626 vertices, 700 steps).
///
/// - The settled wave holds one atom, `1e-10`.
/// - The phase winds by minus one around every vortex triangle and not at all around the
///   others, `1e-6`: the frame turns from `x` to `y`, and the wave's phase falls around a
///   vortex of that sense.
/// - The vortices within radius 4 are Feynman's count there, `Ω r² = 14.4`, to 20 %: 12 of
///   them, as in numga's lattice. That holds for the draw, not for the model (see `SEED`).
#[test]
fn the_run_of_numgas_main() {
    let trap = trap_disk(N_RINGS);
    assert_eq!(trap.topology.len(0), 3626);
    let states = trap_evolution(&trap, N_STEPS, STRIDE);
    let settled = states.last().unwrap();
    assert!(
        trap.atom_count(settled)
            .abs_diff_eq(&Scalar::new(1.0), 1e-10)
    );
    let turns = triangle_windings(&trap.topology, settled);
    for turn in turns.iter() {
        let vortex = turn.s().abs() > VORTEX_THRESHOLD;
        let expected = if vortex { -1.0 } else { 0.0 };
        assert!(turn.abs_diff_eq(&Scalar::new(expected), 1e-6), "{turn:?}");
    }
    let within = vortex_counts(&trap, settled, &[4.0], VORTEX_THRESHOLD)[0];
    let feynman = feynman_count(4.0);
    assert!(
        (within as f64 - feynman).abs() <= 0.2 * feynman,
        "{within} of {feynman}"
    );
    assert_eq!(within, 12);
}

/// The cloud at rest is the Thomas-Fermi profile of one atom: before it is scaled, the
/// profile of the circular trap's chemical potential holds one atom in the elliptical trap
/// but for the ellipse's area (`1 / √(1 − ε²)`, half a percent), the perturbation and the
/// mesh, within 2 %. And a wave at a phase angle turns from `a` toward `b`.
#[test]
fn the_cloud_at_rest_holds_one_atom() {
    let trap = trap_disk(N_RINGS);
    let [amplitudes, angles] = initial_cloud(&trap, 3);
    let raw = amplitudes.zip_with(&angles, wave_at);
    let count = trap.atom_count(&raw);
    assert!(count.abs_diff_eq(&Scalar::new(1.0), 0.02), "{count:?}");
    let quarter = wave_at(Scalar::new(2.0), Scalar::new(core::f64::consts::FRAC_PI_2));
    assert!(quarter.abs_diff_eq(&(b() * 2.0), 1e-15), "{quarter:?}");
    assert!(wave_at(Scalar::new(1.0), Scalar::zero()).abs_diff_eq(&a(), 0.0));
}

/// The phase response's map is the product with the even element (see the note at
/// `phase_response`): damped, it shrinks a wave and turns it back from `b` toward `a`.
#[test]
fn the_phase_response_is_the_even_elements_product() {
    let wave = Wave::new(0.3, -1.1);
    for damping in [0.0, 0.2, 1.5] {
        let by_map = phase_response(damping).of(wave);
        let by_product = (wave * phase_element(damping)).cast::<Wave>();
        assert!(
            by_map.abs_diff_eq(&by_product, 1e-16),
            "{by_map:?} {by_product:?}"
        );
    }
    assert!(phase_response(0.0).of(b()).abs_diff_eq(&a(), 0.0));
}
