//! numga's test of the rubber band draws one frame and asserts nothing, and its `main()`
//! checks nothing either. The port's checks: the oracle's states, the potentials against the
//! energy's derivative, what the scheme keeps, and what the scenario shows.

use gax::Real;
use gax::field::{Field, gradient_of_sum};
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::testing::close;

use crate::band::{
    Band, Frame, Lamp, Point, Rubber, Scalar, State, across, entropy, exchange, potentials, s,
    step, temperatures, up, x, y,
};
use crate::scenes::{
    DT, Hanging, N_DARK, N_LIT, N_RISE, N_SETTLING, N_STRIDE, engine_and_pull, hanging_band,
    hanging_band_of, lamp, rubber,
};

/// The steps numga's test settles the band for, times five: the fixture's.
const FIXTURE_SETTLING: usize = 5;

/// The oracle's band: scipy's triangles with their share in the weight, and the states of the
/// lamp's and the hand's runs at the first three frames, a vertex a row: its place across and
/// up, its entropy and its temperature.
struct Fixture {
    faces: Vec<([usize; 3], bool)>,
    frames: Vec<[Vec<[f64; 4]>; 2]>,
}

fn fixture() -> Fixture {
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
    let faces = block("faces")
        .iter()
        .map(|f| ([f[0] as usize, f[1] as usize, f[2] as usize], f[3] == 1.0))
        .collect();
    let mut state = |name: String| -> Vec<[f64; 4]> {
        block(&name)
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3]])
            .collect()
    };
    let frames = (0..3)
        .map(|k| [state(format!("lamp{k}")), state(format!("hand{k}"))])
        .collect();
    Fixture { faces, frames }
}

/// A triangle from its least corner on, its sense kept.
fn from_least(face: [usize; 3]) -> [usize; 3] {
    let k = (0..3).min_by_key(|&k| face[k]).expect("a corner");
    [face[k], face[(k + 1) % 3], face[(k + 2) % 3]]
}

/// The crate's triangles of the staggered lattice are scipy's (the Delaunay triangulation is
/// unique here), wound the same way, with the same triangles in the weight; and both runs'
/// places, entropies and temperatures are numga's at the first three frames, from the band
/// settled for five steps: 85 steps of a band in free fall, stretching by a third.
#[test]
fn the_runs_are_numgas() {
    let fixture = fixture();
    let hanging = hanging_band();
    let mut ours: Vec<_> = hanging
        .band
        .faces
        .iter()
        .zip(&hanging.in_weight)
        .map(|(f, w)| (from_least(*f), *w))
        .collect();
    let mut theirs: Vec<_> = fixture
        .faces
        .iter()
        .map(|(f, w)| (from_least(*f), *w))
        .collect();
    ours.sort_unstable();
    theirs.sort_unstable();
    assert_eq!(ours, theirs);
    let runs = engine_and_pull(&hanging, FIXTURE_SETTLING);
    let mut miss = [0.0f64; 4];
    for (k, expected) in fixture.frames.iter().enumerate() {
        for (run, rows) in runs.iter().zip(expected) {
            let frame = &run[k];
            assert_eq!(frame.points.len(), rows.len());
            for (v, row) in rows.iter().enumerate() {
                let point = frame.points.site(v);
                let found = [
                    (x() & point).s(),
                    (y() & point).s(),
                    (s() & point).s(),
                    frame.temperatures.site(v).s(),
                ];
                for i in 0..4 {
                    miss[i] = miss[i].max((found[i] - row[i]).abs());
                }
            }
        }
    }
    // Places up to 5 and temperatures near 1 to a few ulps (the misses are 4e-15 and 4e-16).
    // Entropies up to 3e-5 are sums of `capacity * ln(1 + heat)` with `heat` near 1e-8, each
    // rounded at 1e-8 of itself; the miss is 5e-14.
    assert!(miss[0] < 1e-11 && miss[1] < 1e-11, "{miss:?}");
    assert!(miss[2] < 1e-12, "{miss:?}");
    assert!(miss[3] < 1e-12, "{miss:?}");
}

/// A triangle's internal energy at its corners' points: its heat capacity times its
/// temperature, the room's times the warmth of its mean entropy density and its stretch.
/// The energy numga's `potentials` are the derivative of, written here over any number.
fn triangle_energy<T: Real>(band: &Band, f: usize, corners: [Point<(), T>; 3]) -> T {
    let c = T::from_f64;
    let face = band.faces[f];
    let read = s().map_coefs(c);
    let entropies = corners.map(|p| (read & p).s());
    let shifts: [Point<(), T>; 3] = core::array::from_fn(|k| {
        corners[k] - entropy().map_coefs(c).gp(entropies[k]) - band.rest.site(face[k]).map_coefs(c)
    });
    let mut stretch = T::zero();
    let mut density = T::zero();
    for a in 0..3 {
        for b in 0..3 {
            let force = band.elastic[f][a][b].map_coefs(c).of(shifts[b]);
            stretch = stretch + (force & shifts[a]).s() * c(0.5);
        }
        density = density + entropies[a] * c(1.0 / (3.0 * band.dual_areas.site(face[a]).s()));
    }
    let area = band.areas.site(f).s();
    let warmth = ((density + stretch * c(1.0 / (area * band.room_temperature)))
        * c(1.0 / band.heat_capacity))
    .exp();
    warmth * c(band.heat_capacity * area * band.room_temperature)
}

/// The band's energy: the triangles' internal energy, the vertices' kinetic energy, and their
/// height in gravity.
fn energy(band: &Band, state: &State) -> f64 {
    let (internal, _) = gradient_of_sum(
        &band.faces,
        |f, p| triangle_energy(band, f, p),
        &state.points,
    );
    let moving = (0..state.points.len())
        .map(|v| {
            let (velocity, point) = (state.velocities.site(v), state.points.site(v));
            let mass = band.masses.site(v).s();
            mass * ((velocity.undual() & velocity).s() / 2.0 - (band.pull & point).s())
        })
        .sum::<f64>();
    internal + moving
}

/// The potentials numga writes out by hand are the slopes of the triangles' energies, by
/// `field::gradient_of_sum` (jets over each triangle's corners), on a stretched, warmed
/// band: along a vertex's place they are minus the force, along its entropy its temperature.
#[test]
fn the_potentials_are_the_energys_slopes() {
    let hanging = hanging_band();
    let band = &hanging.band;
    let runs = engine_and_pull(&hanging, FIXTURE_SETTLING);
    let points = &runs[0][2].points;
    let by_hand = potentials(band, points);
    let (_, slopes) = gradient_of_sum(&band.faces, |f, p| triangle_energy(band, f, p), points);
    let mut miss = 0.0f64;
    let mut largest = 0.0f64;
    for v in 0..points.len() {
        for along in [across(), up(), entropy()] {
            let (found, expected) = ((by_hand.site(v) & along).s(), slopes.site(v).of(along).s());
            miss = miss.max((found - expected).abs());
            largest = largest.max(expected.abs());
        }
    }
    assert!(largest > 0.5 && miss < 1e-12, "{miss} of {largest}");
}

/// The conduction map moves heat and makes none: it is symmetric, it reads nothing of a
/// uniform temperature, the heat it takes from the cells sums to nothing, and no cell's
/// neighbour pushes heat uphill (the lattice has no obtuse triangle), so with the lamp and
/// the room away the cells' entropy never falls in sum.
#[test]
fn conduction_keeps_heat_and_makes_entropy() {
    let hanging = hanging_band_of(&Rubber {
        cooling: 0.0,
        ..rubber()
    });
    let band = &hanging.band;
    let n = hanging.rest.len();
    let mut rng = rng(7);
    let mut field = || Field::from_fn(n, |_| Scalar::new(rng.range(0.7, 1.6)));
    let uniform = Field::from_fn(n, |_| Scalar::new(1.0));
    let flat = &band.conduction * &uniform;
    assert!(flat.iter().all(|q| q.s().abs() < 1e-12));
    for (i, j, cell) in band.conduction.couplings() {
        assert!(i == j || cell.s() < 1e-12, "{i} {j} {cell:?}");
    }
    for _ in 0..8 {
        let (a, b) = (field(), field());
        let (out_a, out_b) = (&band.conduction * &a, &band.conduction * &b);
        assert!(close(a.dot(&out_b), b.dot(&out_a), 1e-11));
        assert!(a.dot(&out_a) > 0.0);
        assert!(out_a.sum().s().abs() < 1e-11);
        let gained = exchange(
            band,
            &hanging.rest,
            &a,
            &Lamp {
                heat: 0.0,
                ..lamp()
            },
            0.0,
            DT,
        );
        assert!(gained.sum().s() > 0.0);
    }
}

/// The scheme's balances on a closed band (no drag, no lamp, no cooling, no conduction),
/// let go from rest into free fall: a move keeps every vertex's entropy exactly, and the
/// energy to second order in the step: halving the step quarters its drift.
#[test]
fn a_closed_band_keeps_its_entropy_and_its_energy() {
    let closed = Rubber {
        drag: 0.0,
        cooling: 0.0,
        conductivity: 0.0,
        ..rubber()
    };
    let hanging = hanging_band_of(&closed);
    let band = &hanging.band;
    let dark = Lamp {
        heat: 0.0,
        ..lamp()
    };
    let drift = |dt: f64, n_steps: usize| -> f64 {
        let mut state = State {
            points: hanging.rest.clone(),
            velocities: Field::zeros(hanging.rest.len()),
        };
        let start = energy(band, &state);
        let mut worst = 0.0f64;
        for _ in 0..n_steps {
            state = step(band, &state, &dark, 0.0, 0.0, dt);
            worst = worst.max((energy(band, &state) - start).abs());
        }
        assert!(state.points.iter().all(|p| (s() & p).s() == 0.0));
        // The band has fallen and stretched: the energy exchanged dwarfs the drift.
        let fallen = (0..state.points.len())
            .map(|v| {
                band.masses.site(v).s()
                    * (band.pull & (state.points.site(v) - hanging.rest.site(v))).s()
            })
            .sum::<f64>();
        assert!(fallen > 1.0);
        worst
    };
    let (coarse, fine) = (drift(DT, 400), drift(DT / 2.0, 800));
    assert!(coarse < 1e-3);
    assert!((3.5..4.5).contains(&(coarse / fine)), "{coarse} {fine}");
}

/// The mean height of the weight's vertices and the rubber's mean temperature above the
/// room's.
fn readings(hanging: &Hanging, frame: &Frame) -> (f64, f64) {
    (
        crate::weight_height(hanging, &frame.points),
        crate::band_warmth(hanging, &frame.temperatures),
    )
}

/// What numga's animation shows, at its size (63 vertices, 3000 steps to settle, 4000 on the
/// timeline), as numbers. The settled band is in balance at the room's temperature. The lamp
/// warms the rubber by 0.43 and the weight rises by 0.34, a third of the stretch its load
/// gave the band, and in the dark it comes most of the way down again. The hand's pull
/// lowers the weight by 0.65 and warms the rubber by 4e-4; held, the heat leaks to the room;
/// let go, the rubber is as much colder than the room.
#[test]
fn the_lamp_lifts_the_weight_and_a_pull_warms_the_rubber() {
    let hanging = hanging_band();
    let band = &hanging.band;
    let [lit, pulled] = engine_and_pull(&hanging, N_SETTLING);
    let at = |run: &[Frame], step: usize| readings(&hanging, &run[step / N_STRIDE]);
    // Settled: the forces on every free vertex balance its weight, and nothing has warmed.
    let settled = potentials(band, &lit[0].points);
    let forces = settled.zip_with(&temperatures(&settled), |p, t| s() * t.s() - p);
    for v in (0..forces.len()).filter(|&v| band.free[v]) {
        let unbalanced = forces.site(v) + band.pull * band.masses.site(v).s();
        assert!(unbalanced.norm() < 1e-6, "{unbalanced:?}");
    }
    let (start, start_warmth) = at(&lit, 0);
    assert!(start_warmth.abs() < 1e-4);
    let stretch = crate::weight_height(&hanging, &hanging.rest) - start;
    assert!(close(stretch, 1.15, 0.01), "{stretch}");
    // The lamp.
    let (height, warmth) = at(&lit, N_LIT);
    assert!(warmth > 0.4 && height - start > 0.3, "{warmth} {height}");
    let (height, warmth) = at(&lit, N_LIT + N_DARK);
    assert!(warmth < 0.05 && height - start < 0.05, "{warmth} {height}");
    // The hand.
    let (height, warmth) = at(&pulled, N_RISE);
    assert!(warmth > 3e-4 && start - height > 0.6, "{warmth} {height}");
    let (_, held) = at(&pulled, N_LIT);
    assert!(held.abs() < warmth / 5.0, "{held}");
    let (height, released) = at(&pulled, N_LIT + N_RISE);
    assert!(
        released < -3e-4 && (height - start).abs() < 0.05,
        "{released} {height}"
    );
}

#[test]
fn a_frame_draws() {
    // The band settled for a few steps: the drawing reads no more.
    let scene = crate::Scene::new(FIXTURE_SETTLING);
    gax_numga_examples::app::assert_draws_with(crate::draw, &scene, 0.1);
}
