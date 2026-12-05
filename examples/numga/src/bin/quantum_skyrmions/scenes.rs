//! The scenarios (numga's `scenarios.py`): the torus lattice and its carriers, the smoothed
//! random spins, the four runs, and the checks of numga's `main()`. No drawing.

use gax::field::Field;
use gax::vga3d;
use gax_numga_examples::rng::{self, Draw};
use gax_numga_examples::shapes::{self, FlatTorus};
use gax_numga_examples::signal::linspace;

use crate::magnet::{Drive, Magnet, Magnetic, Point, Scalar, Spin, exchange, film};

/// numga's lattice and stepping: the sites along each period, the angle a spin turns across
/// a bond of unit length, the Gilbert damping, the time step and the substeps of a frame.
pub const N_SITES: usize = 48;
pub const TWIST_ANGLE: f64 = 0.55;
pub const DAMPING: f64 = 0.5;
pub const TIME_STEP: f64 = 0.2;
pub const N_SUBSTEPS: usize = 12;
/// Crystallization: the field, the frames, and the first of the geometrically growing time
/// steps, so that the early gathering and the late settling advance evenly over the frames.
pub const CRYSTAL_FIELD: f64 = 0.4;
pub const N_CRYSTAL_FRAMES: usize = 140;
pub const FIRST_TIME_STEP: f64 = 0.014;
pub const N_SMOOTHING: usize = 1;
/// The fields of the three regimes: none, the crystal's, and one above the collapse.
pub const REGIME_FIELDS: [f64; 3] = [0.0, CRYSTAL_FIELD, 1.0];
/// The field sweep: down, up past the skyrmions' collapse, and to zero, with weak thermal
/// kicks from which stripes grow.
pub const SWEEP_TURNING_FRAMES: [usize; 5] = [0, 20, 55, 67, 99];
pub const SWEEP_TURNING_FIELDS: [f64; 5] = [0.4, 0.15, 0.95, 0.0, 0.0];
pub const SWEEP_TEMPERATURE: f64 = 0.02;
/// The current drive: the crystal at rest, then under a drift along `x`.
pub const DRIFT_SPEED: f64 = 0.2;
pub const N_STILL_FRAMES: usize = 10;
pub const N_DRIVEN_FRAMES: usize = 90;
/// The seed of the initial spins and of the sweep's thermal kicks. numga's is 2, of numpy's
/// and JAX's streams, which cannot be reproduced; its check that the crystal's charge is
/// minus its count of reversed domains needs every domain to be one whole skyrmion after the
/// anneal, which holds for most draws and not for all. With this seed of the port's stream
/// the crystal has 14 skyrmions (numga's has 18), each a domain of its own.
pub const SEED: u64 = 2;

/// A step of the film as numga writes it: the dual of the plane with these coordinates.
fn step(v: gax::vga2d::Vector) -> Point {
    vga3d::Vector::from(v).hodge()
}

/// The direction of the current: the step along `x` (numga's `current_direction`).
#[must_use]
pub fn current_direction() -> Point {
    vga3d::Vector::new(1.0, 0.0, 0.0).hodge()
}

/// A flat torus of `n` by `n` sites of a triangular lattice with its chiral bond rotors
/// (numga's `torus_lattice`): the magnet, and the shape it was made of, for the drawing.
/// Each bond's carrier turns a spin about the bond by the twist angle per unit of length:
/// `exp(−twist · bond / 2)`, with the twist an intrinsic number, so that its product with
/// the bond is a turning plane.
#[must_use]
pub fn torus_lattice(n: usize) -> (Magnet, FlatTorus) {
    let flat = shapes::flat_torus(n, n);
    let bonds = flat.steps.map(step);
    let twist = vga3d::Pseudoscalar::new(1.0).hodge() * TWIST_ANGLE;
    let carriers = bonds.iter().map(|bond| (twist * bond * -0.5).exp());
    let magnet = Magnet::new(flat.topology.clone(), bonds.clone(), carriers.collect());
    (magnet, flat)
}

/// Unit spins from random fields, smoothed over the bonds by `n_rounds` of Laplacian
/// averaging (numga's `smoothed_noise`, from its draws): a spin is a field's dual.
#[must_use]
pub fn smoothed(magnet: &Magnet, noise: &Field<Magnetic>, n_rounds: usize) -> Field<Spin> {
    let d = magnet.topology.d::<Scalar>(0);
    let mut spins = noise.map(|field| field.hodge());
    for _ in 0..n_rounds {
        spins = &spins - &(d.reverse().weigh(&d.weigh(&spins)) * (1.0 / 12.0));
    }
    spins.map(|spin| spin.normalized())
}

/// The smoothed random spins of a seed (numga's `smoothed_noise`).
#[must_use]
pub fn smoothed_noise(magnet: &Magnet, n_rounds: usize, seed: u64) -> Field<Spin> {
    let mut rng = rng::rng(seed);
    let noise = Field::from_fn(magnet.topology.len(0), |_| {
        Magnetic::new(rng.normal(), rng.normal(), rng.normal())
    });
    smoothed(magnet, &noise, n_rounds)
}

/// `count` values from `first` to `last` in equal ratios (numpy's `geomspace`).
#[must_use]
pub fn geomspace(first: f64, last: f64, count: usize) -> Vec<f64> {
    linspace(first.ln(), last.ln(), count)
        .into_iter()
        .map(f64::exp)
        .collect()
}

/// The drives of frames under fields across the film, drifts along the current and time
/// steps (the schedules of numga's `trajectory`).
#[must_use]
pub fn drives(field_strengths: &[f64], speeds: &[f64], time_steps: &[f64]) -> Vec<Drive> {
    let frames = field_strengths.iter().zip(speeds).zip(time_steps);
    frames
        .map(|((&strength, &speed), &time_step)| Drive {
            applied: film() * strength,
            drift: current_direction() * speed,
            time_step,
        })
        .collect()
}

/// The frames of a run from `spins` under the drives at a temperature (numga's
/// `trajectory`), the thermal kicks from the scenario's seed.
#[must_use]
pub fn trajectory(
    magnet: &Magnet,
    spins: Field<Spin>,
    drives: &[Drive],
    temperature: f64,
) -> Vec<Field<Spin>> {
    let mut rng = rng::rng(SEED);
    magnet.dynamics(spins, drives, DAMPING, temperature, N_SUBSTEPS, &mut rng)
}

/// Smoothed noise relaxing under a field across the film, cold, over the crystallization's
/// growing time steps (numga's `crystallization` at the crystal's field, and one case of its
/// `regime_comparison`).
#[must_use]
pub fn relaxation(magnet: &Magnet, field_strength: f64, n_frames: usize) -> Vec<Field<Spin>> {
    let time_steps = geomspace(FIRST_TIME_STEP, TIME_STEP, n_frames);
    let drives = drives(
        &vec![field_strength; n_frames],
        &vec![0.0; n_frames],
        &time_steps,
    );
    let initial = smoothed_noise(magnet, N_SMOOTHING, SEED);
    trajectory(magnet, initial, &drives, 0.0)
}

/// The sweep's field at each frame: straight between its turning points (numpy's `interp`).
#[must_use]
pub fn sweep_schedule() -> Vec<f64> {
    let turns = SWEEP_TURNING_FRAMES
        .windows(2)
        .zip(SWEEP_TURNING_FIELDS.windows(2));
    let mut schedule = vec![SWEEP_TURNING_FIELDS[0]];
    for (frames, fields) in turns {
        let n = frames[1] - frames[0];
        schedule.extend((1..=n).map(|k| fields[0] + (fields[1] - fields[0]) * k as f64 / n as f64));
    }
    schedule
}

/// The crystal under the sweep's field, with weak thermal kicks (numga's `field_sweep`).
#[must_use]
pub fn field_sweep(magnet: &Magnet, crystal: &Field<Spin>) -> Vec<Field<Spin>> {
    let schedule = sweep_schedule();
    let n = schedule.len();
    let drives = drives(&schedule, &vec![0.0; n], &vec![TIME_STEP; n]);
    trajectory(magnet, crystal.clone(), &drives, SWEEP_TEMPERATURE)
}

/// The crystal held still, then set drifting by a current (numga's `current_drive`).
#[must_use]
pub fn current_drive(magnet: &Magnet, crystal: &Field<Spin>) -> Vec<Field<Spin>> {
    let n = N_STILL_FRAMES + N_DRIVEN_FRAMES;
    let speeds: Vec<f64> = (0..n)
        .map(|frame| {
            if frame < N_STILL_FRAMES {
                0.0
            } else {
                DRIFT_SPEED
            }
        })
        .collect();
    let drives = drives(&vec![CRYSTAL_FIELD; n], &speeds, &vec![TIME_STEP; n]);
    trajectory(magnet, crystal.clone(), &drives, 0.0)
}

/// The total topological charge of the spins.
#[must_use]
pub fn total_charge(magnet: &Magnet, spins: &Field<Spin>) -> Scalar {
    magnet.charges(spins).sum()
}

/// The number of reversed domains: the connected pieces of the triangles whose mean spin
/// reads against the film's field (the count in numga's `main()`).
#[must_use]
#[cfg_attr(not(test), allow(dead_code))] // a check of numga's `main()`, in the tests
pub fn reversed_domains(magnet: &Magnet, spins: &Field<Spin>) -> usize {
    let means = magnet.topology.means::<Scalar>(2).weigh(spins);
    let reversed: Vec<usize> = (0..means.len())
        .filter(|&f| (film() & means.site(f)).s() < 0.0)
        .collect();
    let pieces = magnet.topology.subset::<3>(&reversed).components();
    pieces.iter().max().map_or(0, |last| last + 1)
}

/// The energy as numga's `main()` decomposes it: Heisenberg exchange, the
/// Dzyaloshinskii-Moriya twist, the bond anisotropy of second order, and the Zeeman term.
/// A carrier turns the tail's spin about the bond by the bond's angle `θ`, so the bond's
/// exchange is `cos θ` of the two spins' pairing, `sin θ` of their wedge's reading along the
/// bond, and `1 − cos θ` of the product of their readings along it.
///
/// The angle is the twist angle times the bond's length. numga takes the twist angle
/// itself, for bonds of length one; on its flat torus the diagonals of the cells from the
/// last ring back to the first are of length `√3` (`shapes::flat_torus`), and with one angle
/// for all the four terms miss its own total by `1.8e-4` of it (numga's assertion asks
/// `1e-9`, and fails at its head). With each bond's own angle they sum to the total.
#[must_use]
#[cfg_attr(not(test), allow(dead_code))] // a check of numga's `main()`, in the tests
pub fn decomposed_energy(magnet: &Magnet, applied: Magnetic, spins: &Field<Spin>) -> [Scalar; 4] {
    let twist = vga3d::Pseudoscalar::new(1.0).hodge() * TWIST_ANGLE;
    let ends = magnet.topology.incidence(1, 0);
    let (tails, heads) = (ends.pick(0, spins), ends.pick(1, spins));
    let mut parts = [Scalar::zero(); 3];
    for (e, bond) in magnet.bonds.iter().enumerate() {
        let (tail, head) = (tails.site(e), heads.site(e));
        let turning = twist * bond;
        // The cosine and the sine of the bond's angle: the direction at that angle.
        let angle = gax::vga2d::Vector::from_angle(turning.norm());
        let plane = turning.normalized();
        parts[0] += (exchange().of(tail) & head) * -angle.e1();
        parts[1] += ((head ^ tail) & plane.hodge()) * angle.e2();
        parts[2] += (plane & tail) * (plane & head) * -(1.0 - angle.e1());
    }
    let zeeman: Scalar = spins.iter().map(|spin| applied & spin).sum();
    [parts[0], parts[1], parts[2], -zeeman]
}
