//! numga's `relativity/curvature`: a gravitational plane wave's curvature as a map on
//! bivectors in the spacetime algebra (STA), and the tides it produces in a ring of beads.
//!
//! In a vacuum plane wave the curvature is a nonzero bivector-to-bivector map whose
//! composition with itself vanishes: its image is null bivectors containing the wave's
//! direction, and that image lies in its kernel. All six eigenvalues vanish, yet the map does
//! not. Bind an observer twice, `u·R(u ∧ s)` with the separation `s` left open, and the result
//! is the tidal map from separation to relative acceleration: a composition of different
//! maps, not a similarity, so its eigenvalues are `±a` and zero. The cross polarization is the
//! dual of plus, `-I R`, the pattern turned an eighth of a turn: a spin-two field.
//!
//! The animation integrates a ring of beads through a Gaussian wave packet in the plus, cross
//! and circular polarizations (displacements magnified 4000 times), with the tidal
//! acceleration arrows; below, the packet's strain, the curvature map at one event (a
//! spacetime ribbon, its null image and the tidal readout), and the Doppler scaling of the
//! tide seen by observers boosted along the wave.
//!
//! numga wrote this in its old STA, `t+x-y-z-` (`R(u ∧ s)·u`); gax's STA is `x+y+z+t-`, where
//! a product of two vectors changes sign, so contractions and rotors' generators carry that sign
//! (each noted where it is); the tides and their numbers are the same.
//!
//! The beads' accelerations are integrated twice by numga's symmetric cubic rule (`6e6dbaa4`;
//! at `35797de` it was scipy's cumulative Simpson's rule). numga now asks 1e-7 of the ring
//! against the strain's prediction, a fifth of the displacements; the rule lands within 7e-13,
//! and the port keeps the 1e-12 of before.

use gax::sta::Vector;

use gax::pga2d::Point;
use gax::{sta, vga3d};
use gax_numga_examples::scene3::panel3;
use gax_numga_examples::{
    Align, Anim, Axes, Camera, Canvas, Dir3, Lens, Light, Marker, ORIGIN2, ORIGIN3, Point2, Rect,
    backdrop, caption, palette, run_with, signal::wave,
};

mod curvature {
    use core::ops::{Add, Mul};
    use gax::sta::{Bivector, Odd, Pseudoscalar, Vector};
    use gax_numga_examples::signal::linspace;

    /// A scalar plus a pseudoscalar: an amplitude and a phase.
    pub type Phasor = gax::sta::Phasor;
    /// Area bivector to curvature bivector.
    pub type Curvature = Bivector<(Bivector,)>;
    /// Separation to relative acceleration.
    pub type Tidal = Vector<(Vector,)>;
    /// Rest separation to displacement.
    pub type Strain = Vector<(Vector,)>;

    pub fn t() -> Vector {
        Vector::new(0.0, 0.0, 0.0, 1.0)
    }
    pub fn x() -> Vector {
        Vector::new(1.0, 0.0, 0.0, 0.0)
    }
    pub fn y() -> Vector {
        Vector::new(0.0, 1.0, 0.0, 0.0)
    }
    pub fn z() -> Vector {
        Vector::new(0.0, 0.0, 1.0, 0.0)
    }
    /// The time-first unit volume `t ∧ x ∧ y ∧ z = −e1234` (numga's `I` in its old signature):
    /// it squares to minus one and commutes with every bivector.
    pub fn i() -> Pseudoscalar {
        Pseudoscalar::new(-1.0)
    }
    /// The bivector `e12 = x ∧ y`.
    pub fn xy() -> Bivector {
        Bivector::new(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    }

    /// Vacuum plane-wave curvature along the null direction `k`, polarized on the transverse
    /// pair `(a, b)`. The null bivectors `k ∧ a` and `k ∧ b` are mutually orthogonal, so their
    /// dyads compose to zero and the map is nilpotent; opposite weights cancel the Ricci
    /// contraction.
    pub fn plane_wave_curvature(k: Vector, a: Vector, b: Vector) -> Curvature {
        let (na, nb) = (k ^ a, k ^ b);
        na * (na | Bivector::slot()) - nb * (nb | Bivector::slot())
    }

    /// Unit plus and cross curvature maps for a wave travelling along `+z`. The cross
    /// polarization is the dual of plus, `-I plus`: a quarter duality turn turns the stretch
    /// and squeeze pattern of a null curvature by an eighth turn about the axis.
    pub fn polarizations() -> (Curvature, Curvature) {
        let plus = plane_wave_curvature(t() + z(), x(), y());
        (plus, -(i() * plus))
    }

    /// Bind the observer twice and leave the separation open: `u ∧ s` sweeps a separation
    /// into a spacetime ribbon, the curvature maps it to a bivector, and the observer's
    /// commutator with it reads it out as a vector (numga's `R(u ∧ s)·u` in its old signature,
    /// where the contraction of a vector had the other sign).
    pub fn tidal_map(curvature: Curvature, observer: Vector) -> Tidal {
        observer.commutator(curvature.of(observer ^ Vector::slot()))
    }

    /// Four-velocities of observers boosted along a spatial direction, one per rapidity.
    pub fn boosted_observers(rapidities: &[f64], direction: Vector) -> Vec<Vector> {
        rapidities
            .iter()
            .map(|r| gax::sta::Even::boost(direction, *r) >> t())
            .collect()
    }

    /// Unit plus and cross strain maps for a wave along `+z`: plus stretches along `x` and
    /// squeezes along `y`; cross is the same turned by an eighth, by the transverse plane `xy`
    /// acting on each output (it makes the turn that the duality `-I` makes on the curvature).
    /// Space squares to one here: `x (x·s)` is the part of `s` along `x` (numga's old signature
    /// wrote `y (y·s) − x (x·s)` and `xy·v`, both with the other sign).
    pub fn strain_patterns() -> (Strain, Strain) {
        let plus = x() * (x() | Vector::slot()) - y() * (y() | Vector::slot());
        (plus, plus | xy())
    }

    /// Weak-wave strain in the plus, cross and circular polarizations: half the profile times
    /// the unit strain maps. `plus + I cross` pairs the patterns the way the phasor pairs its
    /// parts; the vector part of the product is the strain.
    pub fn polarized_strain(plus: Strain, cross: Strain, profile: Phasor) -> [Strain; 3] {
        let analytic = plus.cast::<Odd>() + (i() * cross).cast::<Odd>();
        [
            analytic * profile.s(),
            profile.cast::<Pseudoscalar>() * analytic,
            profile * analytic,
        ]
        .map(|w| w.cast::<Vector>() * 0.5)
    }

    // Used by the tests (part of numga's core).
    #[cfg_attr(not(test), allow(dead_code))]
    /// Curvature as a map on pairs of vectors (the plane's edges, in order), from the strain's
    /// second derivative along the wave: `(k·a) k ∧ s''(b) − k ∧ s''(a) (k·b)` (numga's
    /// `k ∧ s''(a) (k·b) − (k·a) k ∧ s''(b)` in its old signature, where `k·a` had the other
    /// sign).
    pub fn curvature_of_strain(k: Vector, second: Strain) -> Bivector<(Vector, Vector)> {
        (k | Vector::slot()) * (k ^ second) - (k ^ second) * (k | Vector::slot())
    }

    /// The strain profile and its second derivative as phasors at the given times: a Gaussian
    /// about the middle of the window, a twelfth of it wide, times the carrier
    /// `exp(-I b s)`. Its rate is the phasor `-s / σ² - I b`, and its second derivative
    /// `(rate² - 1 / σ²) profile`.
    pub fn wave_packet(
        time: &[f64],
        duration: f64,
        cycles: f64,
        amplitude: f64,
    ) -> (Vec<Phasor>, Vec<Phasor>) {
        let sigma = duration / 12.0;
        let b = core::f64::consts::TAU * cycles / duration;
        time.iter()
            .map(|t| {
                let s = t - duration / 2.0;
                let envelope = amplitude * (-s * s / (2.0 * sigma * sigma)).exp();
                let profile = i().gp(-b * s).exp() * envelope;
                let rate = Phasor::new(-s / (sigma * sigma), 0.0) + i().gp(-b).cast::<Phasor>();
                let curving = rate * rate - Phasor::new(1.0 / (sigma * sigma), 0.0);
                (profile, curving * profile)
            })
            .unzip()
    }

    /// Weak-wave curvature in the plus, cross and circular polarizations: minus half the
    /// profile's second derivative times the unit map. The circular wave is the phasor times
    /// plus; its scalar part alone is the plus wave, its pseudoscalar part alone the cross.
    pub fn polarized_waves(plus: Curvature, second: Phasor) -> [Curvature; 3] {
        [
            plus * second.s(),
            second.cast::<Pseudoscalar>() * plus,
            second * plus,
        ]
        .map(|w| w * -0.5)
    }

    /// Unit reference separations in the plane transverse to the wave, from `x` towards `y`:
    /// the turn `exp(−½ angle x ∧ y)`, as in Euclidean space (numga's old signature turned
    /// that way with the other sign).
    pub fn detector_ring(count: usize) -> Vec<Vector> {
        (0..count)
            .map(|k| {
                let angle = core::f64::consts::TAU * k as f64 / count as f64;
                (xy() * (-angle / 2.0)).exp() >> x()
            })
            .collect()
    }

    /// numga's `cumulative_integral`: the running integral from zero of samples an even `step`
    /// apart, each interval by the cubic through its four nearest samples (the first and the
    /// last interval from the four at their end). Works on anything linear.
    pub fn cumulative_integral<T>(step: f64, values: &[T]) -> Vec<T>
    where
        T: Copy + Add<Output = T> + Mul<f64, Output = T>,
    {
        let (v, n) = (values, values.len());
        assert!(n >= 4, "the cubic rule needs four samples");
        let piece = |i: usize| {
            let four = if i == 0 {
                v[0] * 9.0 + v[1] * 19.0 + v[2] * -5.0 + v[3]
            } else if i == n - 2 {
                v[n - 4] + v[n - 3] * -5.0 + v[n - 2] * 19.0 + v[n - 1] * 9.0
            } else {
                v[i - 1] * -1.0 + v[i] * 13.0 + v[i + 1] * 13.0 + v[i + 2] * -1.0
            };
            four * (step / 24.0)
        };
        let mut out = vec![v[0] * 0.0];
        for i in 0..n - 1 {
            out.push(out[i] + piece(i));
        }
        out
    }

    /// Four corners of a simple area element, drawn from a unit spacelike edge in its plane.
    pub fn plane_patch(area: Bivector, edge: Vector) -> [Vector; 4] {
        let other = area.commutator(edge) * 0.5;
        let edge = edge * 0.6;
        [-edge - other, -edge + other, edge + other, edge - other]
    }

    // --- the scenes -------------------------------------------------------------------

    /// The packet window; the carrier wavelength is `DURATION / CYCLES`, two thirds.
    pub const DURATION: f64 = 6.0;
    pub const CYCLES: f64 = 9.0;
    /// Peak strain.
    pub const AMPLITUDE: f64 = 1e-4;
    pub const SAMPLES: usize = 1201;
    /// Detector radius, much smaller than the wavelength.
    pub const RADIUS: f64 = 0.01;
    pub const BEADS: usize = 24;
    /// Display magnification of the displacements.
    pub const AMPLIFICATION: f64 = 4000.0;

    /// The bead ring's response: `[polarization][time][bead]` accelerations, integrated twice
    /// from rest into displacements.
    pub struct Detector {
        pub time: Vec<f64>,
        pub reference: Vec<Vector>,
        pub displacement: Vec<Vec<Vec<Vector>>>,
        pub acceleration: Vec<Vec<Vec<Vector>>>,
        pub strain: Vec<Phasor>,
    }

    /// Accelerations of the beads, `[polarization][time][bead]`, from the tidal maps of the
    /// three polarized waves at each time.
    pub fn accelerations(time: &[f64], cycles: f64, reference: &[Vector]) -> Vec<Vec<Vec<Vector>>> {
        let (plus, _) = polarizations();
        let (_, second) = wave_packet(time, DURATION, cycles, AMPLITUDE);
        let mut out: Vec<Vec<Vec<Vector>>> =
            (0..3).map(|_| Vec::with_capacity(time.len())).collect();
        for s in &second {
            for (p, wave) in polarized_waves(plus, *s).into_iter().enumerate() {
                let response = tidal_map(wave, t());
                out[p].push(reference.iter().map(|r| response.of(*r)).collect());
            }
        }
        out
    }

    /// Integrate each bead's acceleration twice along the evenly sampled time, starting at rest.
    pub fn integrate(time: &[f64], acceleration: &[Vec<Vec<Vector>>]) -> Vec<Vec<Vec<Vector>>> {
        let step = time[1] - time[0];
        acceleration
            .iter()
            .map(|per_time| {
                let beads = per_time[0].len();
                let columns: Vec<Vec<Vector>> = (0..beads)
                    .map(|b| {
                        let a: Vec<Vector> = per_time.iter().map(|row| row[b]).collect();
                        cumulative_integral(step, &cumulative_integral(step, &a))
                    })
                    .collect();
                (0..time.len())
                    .map(|k| columns.iter().map(|c| c[k]).collect())
                    .collect()
            })
            .collect()
    }

    /// The ring of beads through the packet in the plus, cross and circular polarizations.
    pub fn detector_scenario() -> Detector {
        let time = linspace(0.0, DURATION, SAMPLES);
        let reference: Vec<Vector> = detector_ring(BEADS)
            .into_iter()
            .map(|r| r * RADIUS)
            .collect();
        let acceleration = accelerations(&time, CYCLES, &reference);
        let displacement = integrate(&time, &acceleration);
        let (strain, _) = wave_packet(&time, DURATION, CYCLES, AMPLITUDE);
        Detector {
            time,
            reference,
            displacement,
            acceleration,
            strain,
        }
    }

    /// The tidal amplitude of the unit plus wave seen by observers boosted along the wave: the
    /// tidal map's largest singular value.
    pub fn doppler_scenario() -> (Vec<f64>, Vec<f64>) {
        let (plus, _) = polarizations();
        let rapidities = linspace(-0.7, 0.7, 15);
        let amplitudes = boosted_observers(&rapidities, z())
            .into_iter()
            .map(|o| tidal_map(plus, o).svdvals()[0])
            .collect();
        (rapidities, amplitudes)
    }
}

use curvature::*;

const SECONDS: f32 = 9.0;

fn tracking() -> [Light; 4] {
    [
        Light::from_srgb(0.82, 0.35, 0.40, 1.7),
        Light::from_srgb(0.85, 0.65, 0.20, 1.7),
        Light::from_srgb(0.15, 0.70, 0.60, 1.7),
        Light::from_srgb(0.65, 0.45, 0.85, 1.7),
    ]
}

/// The detector read out for drawing: bead positions and acceleration arrows in units of the
/// ring's radius, `[polarization][time][bead]`, displacements magnified.
struct Rings {
    reference: Vec<Vector>,
    profile: Vec<Phasor>,
    positions: Vec<Vec<Vec<Vector>>>,
    arrows: Vec<Vec<Vec<Vector>>>,
    limit: f32,
    /// Plus and cross strain over time, in units of `1e-4`.
    strain: Vec<[f64; 2]>,
    time: Vec<f64>,
    doppler: (Vec<f64>, Vec<f64>),
}

/// The point a separation reaches from the ring's centre, in the plane transverse to the wave
/// (the ring panels' axes): its part along the wave dropped.
fn transverse(v: Vector) -> Point {
    Point::origin() + Point::direction(v.e1(), v.e2())
}

/// `[polarization][time][bead]` values, each mapped by `f`.
fn per_bead(values: &[Vec<Vec<Vector>>], f: impl Fn(Vector) -> Vector) -> Vec<Vec<Vec<Vector>>> {
    values
        .iter()
        .map(|per_time| {
            per_time
                .iter()
                .map(|row| row.iter().map(|v| f(*v)).collect())
                .collect()
        })
        .collect()
}

fn rings() -> Rings {
    let d = detector_scenario();
    let positions = d
        .displacement
        .iter()
        .map(|per_time| {
            per_time
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(&d.reference)
                        .map(|(u, r)| (*r + *u * AMPLIFICATION) * (1.0 / RADIUS))
                        .collect()
                })
                .collect()
        })
        .collect::<Vec<Vec<Vec<Vector>>>>();
    // One arrow scale for the whole animation: the largest arrow is 0.31 radii long.
    let largest = d
        .acceleration
        .iter()
        .flatten()
        .flatten()
        .map(|a| a.norm())
        .fold(0.0, f64::max)
        .max(1e-300);
    let arrows = per_bead(&d.acceleration, |a| a * (0.31 / largest));
    let limit = positions
        .iter()
        .flatten()
        .flatten()
        .map(|p| p.e1().abs().max(p.e2().abs()))
        .fold(1.35 - 0.31, f64::max)
        + 0.31;
    Rings {
        reference: d.reference.clone(),
        profile: d.strain.clone(),
        positions,
        arrows,
        limit: limit as f32,
        strain: d
            .strain
            .iter()
            .map(|p| {
                // Plus is the phasor's scalar part, cross its pseudoscalar part turned back
                // by `I`: the scalar part of `p I`.
                let turned = *p * i();
                [p.s() * 1e4, turned.s() * 1e4]
            })
            .collect(),
        time: d.time.clone(),
        doppler: doppler_scenario(),
    }
}

/// One ring of beads at sample `k`, with the trails of four tracked beads and the tidal
/// acceleration arrows.
fn ring(c: &mut Canvas, ax: &Axes, r: &Rings, polarization: usize, k: usize) {
    let blue = palette::SKY;
    let closed = |mut pts: Vec<Point>| {
        pts.push(pts[0]);
        pts
    };
    let circle = closed(detector_ring(120).into_iter().map(transverse).collect());
    ax.dashed(c, &circle, 1.0, 4.0, palette::GRID);
    // The panel's axes: the transverse directions x and y, through the centre.
    for axis in [x(), y()] {
        let reach = axis * 1.08;
        let (from, to) = (transverse(-reach), transverse(reach));
        ax.line(c, from, to, 0.8, palette::GRID.faded(0.5));
    }
    // The weak-wave prediction, the strain map applied to the rest separations: the integrated
    // beads land on it.
    let (plus, cross) = strain_patterns();
    let strain = polarized_strain(plus, cross, r.profile[k])[polarization];
    let predicted = closed(
        r.reference
            .iter()
            .map(|s| transverse((*s + strain.of(*s) * AMPLIFICATION) * (1.0 / RADIUS)))
            .collect(),
    );
    ax.dashed(c, &predicted, 1.0, 3.0, palette::INK.faded(0.3));
    let beads = &r.positions[polarization][k];
    let now: Vec<Point> = beads.iter().map(|p| transverse(*p)).collect();
    ax.polyline(c, &closed(now.clone()), 1.2, blue.faded(0.3));
    let tracked = [0, 6, 12, 18];
    let first = k.saturating_sub(r.time.len() / 7);
    for (j, bead) in tracked.iter().enumerate() {
        let trail: Vec<Point> = r.positions[polarization][first..=k]
            .iter()
            .map(|row| transverse(row[*bead]))
            .collect();
        ax.polyline(c, &trail, 1.6, tracking()[j].faded(0.6));
    }
    for (p, a) in beads.iter().zip(&r.arrows[polarization][k]).step_by(3) {
        ax.arrow(c, transverse(*p), transverse(*p + *a), 1.4, 6.0, blue);
    }
    // The tracked beads in their own colours, the others blue (lights add, so not both).
    let untracked: Vec<_> = (0..now.len())
        .filter(|i| !tracked.contains(i))
        .map(|i| now[i])
        .collect();
    ax.scatter(c, &untracked, Marker::Dot, 5.0, blue);
    for (j, bead) in tracked.iter().enumerate() {
        ax.scatter(c, &[now[*bead]], Marker::Dot, 8.0, tracking()[j].faded(1.5));
    }
    ax.scatter(c, &[ORIGIN2], Marker::Dot, 5.0, palette::ORANGE);
}

/// The curvature-map view of spacetime: `x` across, `z` along and `t` up, as a map to the
/// space the camera sees (`y`, the other transverse direction, drops out).
fn view() -> vga3d::Vector<(sta::Vector,)> {
    vga3d::Vector::from_images([
        vga3d::Vector::new(1.0, 0.0, 0.0),
        vga3d::Vector::new(0.0, 0.0, 0.0),
        vga3d::Vector::new(0.0, 1.0, 0.0),
        vga3d::Vector::new(0.0, 0.0, 1.0),
    ])
}

/// The curvature map at one event: the ribbon `t ∧ x`, its image under the plus curvature (a
/// null plane containing the wave direction), and the readout of that image by the observer.
fn curvature_map(c: &mut Canvas, rect: Rect, azimuth: f32) {
    let (plus, _) = polarizations();
    let (observer, wave, edge) = (t(), t() + z(), x());
    let incoming = observer ^ edge;
    let outgoing = plus.of(incoming);
    let readout = observer.commutator(outgoing);
    let cam = Camera::orbit(rect, ORIGIN3, 20.0, azimuth, 0.3, Lens::Parallel(1.25));
    let view = view();
    // The point of the drawing a spacetime vector reaches from the event.
    let at = |v: Vector| ORIGIN3 + view.of(v).dir3();
    panel3(c, rect, cam, |s| {
        for axis in [x(), z(), t()] {
            s.arrow(ORIGIN3, view.of(axis) * 1.05, 1.0, 6.0, palette::GRID);
        }
        let ribbon = plane_patch(incoming, edge).map(at);
        let image = plane_patch(outgoing, edge).map(at);
        for (corners, colour, opacity) in
            [(ribbon, palette::SKY, 0.2), (image, palette::ORANGE, 0.12)]
        {
            let [a, b, c, d] = corners;
            s.quad(a, b, c, d, colour, opacity);
            s.polyline(&[a, b, c, d, a], 1.4, colour);
        }
        s.arrow(ORIGIN3, view.of(observer), 2.0, 8.0, palette::INK);
        s.arrow(ORIGIN3, view.of(wave), 2.0, 8.0, palette::YELLOW);
        s.arrow(ORIGIN3, view.of(readout), 2.6, 8.0, palette::RED);
    });
}

/// The three rings of beads, plus, cross and circular, at sample `k`.
fn draw_rings(c: &mut Canvas, row: Rect, r: &Rings, k: usize, size: f32) {
    for (p, title) in ["PLUS", "CROSS", "CIRCULAR"].into_iter().enumerate() {
        let rect = row.column(p, 3).inset(10.0, 18.0, 10.0, 0.0);
        let ax = Axes::equal(rect, ORIGIN2, r.limit);
        ring(c, &ax, r, p, k);
        c.text(
            title,
            rect.top_middle(),
            size * 1.1,
            palette::INK,
            Align::Center,
        );
    }
}

/// The packet: plus and cross strain, with the present.
fn draw_strain(c: &mut Canvas, rect: Rect, r: &Rings, now: f64) {
    let ax = Axes::new(rect, [0.0, 6.0], [-1.15, 1.15]);
    for (part, colour) in [palette::SKY, palette::ORANGE].into_iter().enumerate() {
        let curve: Vec<Point> = r
            .time
            .iter()
            .zip(&r.strain)
            .map(|(t, s)| Point::xy(*t, s[part]))
            .collect();
        ax.polyline(c, &curve, 1.3, colour.faded(0.9));
    }
    let cursor = palette::YELLOW.faded(0.9);
    ax.line(c, Point::xy(now, -1.15), Point::xy(now, 1.15), 1.2, cursor);
    ax.frame(c, "STRAIN / 1E-4: PLUS, CROSS", "TIME (C = 1)", "");
}

/// The curvature map at one event, the view turning, with the names of its parts.
fn draw_curvature(c: &mut Canvas, rect: Rect, phase: f32, size: f32) {
    curvature_map(c, rect, -1.2 + 0.6 * wave(phase * core::f32::consts::TAU));
    let names = rect.top_middle() + Point2::direction(0.0, size);
    let left = Point2::direction(-size, 0.0);
    c.text(
        "RIBBON T^X",
        names + left.gp(4.5),
        size * 0.8,
        palette::SKY,
        Align::Right,
    );
    c.text(
        "ITS NULL IMAGE",
        names + left.gp(3.5),
        size * 0.8,
        palette::ORANGE,
        Align::Left,
    );
    let bottom_middle = rect.bottom_middle();
    c.text(
        "TIDAL READOUT",
        bottom_middle + Point2::direction(size * 4.0, -size * 0.4),
        size * 0.8,
        palette::RED,
        Align::Left,
    );
}

/// The Doppler check: tidal amplitude against `exp(-2 rapidity)`.
fn draw_doppler(c: &mut Canvas, rect: Rect, r: &Rings) {
    // Wide enough in rapidity for ticks every half, which fit the narrow panel.
    let ax = Axes::new(rect, [-0.9, 0.9], [0.2, 5.0]).log_y();
    let fine: Vec<Point2> = (0..=100)
        .map(|j| {
            let q = -0.7 + 1.4 * j as f32 / 100.0;
            Point2::xy(q, (-2.0 * q).exp())
        })
        .collect();
    ax.polyline(c, &fine, 1.3, palette::INK.faded(0.9));
    let dots: Vec<Point> = r
        .doppler
        .0
        .iter()
        .zip(&r.doppler.1)
        .map(|(q, a)| Point::xy(*q, *a))
        .collect();
    ax.scatter(c, &dots, Marker::Dot, 6.0, palette::SKY);
    ax.frame(c, "TIDE VS BOOST", "RAPIDITY", "");
}

fn draw(c: &mut Canvas, r: &Rings, t_now: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let size = (h / 40.0).clamp(7.0, 13.0);
    let phase = (t_now / SECONDS).rem_euclid(1.0);
    let k = ((phase * (r.time.len() - 1) as f32).round() as usize).min(r.time.len() - 1);
    let (top, bottom) = (h * 0.13, h * 0.6);
    draw_rings(c, Rect::new(0.0, top, w, bottom), r, k, size);
    let (row_top, row_bottom) = (bottom + h * 0.06, h - size * 3.0);
    let row = |x0: f32, x1: f32| Rect::new(w * x0, row_top, w * x1, row_bottom);
    let strain = row(0.0, 0.42).inset(50.0, 18.0, 10.0, 0.0);
    draw_strain(c, strain, r, r.time[k]);
    // The curvature map reaches a little lower.
    draw_curvature(
        c,
        row(0.44, 0.72).inset(0.0, 0.0, 0.0, -size * 2.0),
        phase,
        size,
    );
    draw_doppler(c, row(0.74, 1.0).inset(40.0, 18.0, 14.0, 0.0), r);
    caption(
        c,
        "CURVATURE OF A GRAVITATIONAL PLANE WAVE",
        "STA: A NILPOTENT MAP ON BIVECTORS, READ OUT AS TIDES (BEADS 4000X)",
    );
}

fn main() {
    run_with(Anim::new("curvature", SECONDS).size(960, 560), rings, draw);
}

#[cfg(test)]
// The `[polarization][time][bead]` tables are read at neighbouring times and middles by index.
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::curvature::*;
    use gax::ApproxEq;
    use gax::motions::Linear;
    use gax::sta::{Bivector, Vector};
    use gax_numga_examples::testing::{larger, near};

    /// numga draws normals from `np.random.default_rng(seed)`, which cannot be reproduced; the
    /// identities hold for any vectors.
    use gax_numga_examples::rng::{Draw, Rng, rng};
    use gax_numga_examples::signal::linspace;

    /// A vector of four standard normal coefficients.
    fn vector(draws: &mut Rng) -> Vector {
        Vector::from_coeffs(core::array::from_fn(|_| draws.normal()))
    }

    /// The largest coefficient of a value or map, in magnitude.
    fn largest<X: Linear<f64>>(x: X) -> f64 {
        x.max_abs_diff(&X::zero())
    }

    /// The reciprocal Lorentz basis: `basis[i] · reciprocal[j] = δij` (time squares to minus
    /// one).
    fn frames() -> ([Vector; 4], [Vector; 4]) {
        ([t(), x(), y(), z()], [-t(), x(), y(), z()])
    }

    #[test]
    fn nonzero_curvature_has_rank_two_and_annihilates_its_image() {
        let (plus, cross) = polarizations();
        for (a, b) in [(1.0, 0.0), (0.0, 1.0), (0.6, -0.8)] {
            let curvature = plus * a + cross * b;
            let sigma = curvature.svd().values;
            let rank = sigma.iter().filter(|s| **s > sigma[0] * 1e-12).count();
            assert_eq!(rank, 2, "{sigma:?}");
            assert!(largest(curvature.of(curvature)) <= 1e-14);
            // Null output planes are nonzero even though their Lorentz norms vanish.
            let image = curvature.of(t() ^ x());
            assert!(largest(image) > 0.5);
            assert!(image.norm_squared().abs() < 1e-14);
        }
    }

    #[test]
    fn riemann_pair_symmetry_bianchi_identity_and_vacuum_ricci() {
        let (plus, cross) = polarizations();
        let curvature = plus * 1.3 - cross * 0.7;
        let mut draws = rng(7);
        let [a, b, c, d] = core::array::from_fn(|_| vector(&mut draws));
        let (ab, cd) = (a ^ b, c ^ d);
        assert!(((ab | curvature.of(cd)).s() - (curvature.of(ab) | cd).s()).abs() < 1e-13);
        let cyclic = curvature.of(ab).commutator(c)
            + curvature.of(b ^ c).commutator(a)
            + curvature.of(c ^ a).commutator(b);
        assert!(largest(cyclic) <= 1e-13);
        // Contract one curvature slot with the reciprocal Lorentz basis.
        let (basis, reciprocal) = frames();
        let ricci = |r: Curvature| -> Tidal {
            basis
                .iter()
                .zip(&reciprocal)
                .map(|(e, f)| r.of(*e ^ Vector::slot()).commutator(*f))
                .sum()
        };
        assert!(largest(ricci(curvature)) <= 1e-13);
        // Frame-free: the Ricci form is the trace of the curvature against its wedge slot, with
        // the inner-product slot and the separation left open.
        let ricci_form = |r: Curvature| {
            Vector::slot()
                .commutator(r.of(Vector::slot() ^ Vector::slot()))
                .trace_at::<1>()
        };
        assert!(largest(ricci_form(curvature)) <= 1e-13);
        // The same trace on a non-vacuum curvature reproduces the frame contraction as a form.
        let tx = t() ^ x();
        let dyad = curvature + tx * (tx | Bivector::slot()) * 0.7;
        let frame_map = ricci(dyad);
        let mut draws = rng(11);
        let (a, b) = (vector(&mut draws), vector(&mut draws));
        let form = ricci_form(dyad).of(a).of(b).s();
        assert!((form - (a | frame_map.of(b)).s()).abs() < 1e-13);
        assert!(form.abs() > 1e-3);
    }

    /// The traces of the first four powers of a map on vectors: its eigenvalues' power sums,
    /// which fix the characteristic polynomial (numga compares `np.linalg.eigvals`).
    fn power_traces(m: Tidal) -> [f64; 4] {
        let m2 = m.of(m);
        [m.trace(), m2.trace(), m2.of(m).trace(), m2.of(m2).trace()]
    }

    #[test]
    fn observer_sees_opposite_transverse_tides_and_doppler_scaling() {
        let curvature = plane_wave_curvature(t() + z(), x(), y());
        for rapidity in [-0.7f64, 0.0, 0.5] {
            let observer = t() * rapidity.cosh() + z() * rapidity.sinh();
            let response = tidal_map(curvature, observer);
            // A chasing observer sees the frequency redshifted; curvature has two time slots,
            // so the tide scales with the frequency squared. Eigenvalues `[-a, 0, 0, a]`.
            let a = (-2.0 * rapidity).exp();
            let expected = [0.0, 2.0 * a * a, 0.0, 2.0 * a.powi(4)];
            let traces = power_traces(response);
            assert!(
                traces
                    .iter()
                    .zip(expected)
                    .all(|(p, e)| (p - e).abs() <= 1e-12)
            );
            assert!(largest(response.of(observer)) <= 1e-13);
            assert!(largest(response.of(t() + z())) <= 1e-13);
        }
        let (rapidities, amplitudes) = doppler_scenario();
        for (r, a) in rapidities.iter().zip(&amplitudes) {
            assert!((a - (-2.0 * r).exp()).abs() < 1e-12);
        }
    }

    #[test]
    fn curvature_and_observer_binding_are_lorentz_covariant() {
        let (plus, cross) = polarizations();
        // The duality turn -I is the eighth turn about the wave axis, from `x` towards `y`.
        let eighth = (xy() * (-core::f64::consts::PI / 8.0)).exp();
        let turned = eighth >> plus.of(eighth << Bivector::slot());
        assert!(near(cross, turned, 1e-9));
        // numga's `exp(tx * .31) exp(yz * -.23)` in its old signature, carried over by the
        // isomorphism of the even subalgebras, which negates every bivector (`tx` is `e14`
        // here, `yz` is `-e23`).
        let rotor = Bivector::new(0.0, 0.0, 0.0, 0.31, 0.0, 0.0).exp()
            * Bivector::new(0.23, 0.0, 0.0, 0.0, 0.0, 0.0).exp();
        let transformed = plane_wave_curvature(rotor >> (t() + z()), rotor >> x(), rotor >> y());
        let conjugated = rotor >> plus.of(rotor << Bivector::slot());
        assert!(near(transformed, conjugated, 1e-13));
        let observer_response = tidal_map(transformed, rotor >> t());
        let transformed_response = rotor >> tidal_map(plus, t()).of(rotor << Vector::slot());
        assert!(near(observer_response, transformed_response, 1e-13));
    }

    #[test]
    fn packet_acceleration_matches_the_strain_second_derivative() {
        let time = linspace(-0.5, 6.5, 2801);
        let (h, a) = wave_packet(&time, 6.0, 3.0, 1e-4);
        let dt = time[1] - time[0];
        for k in 2..time.len() - 2 {
            if time[k] > 0.1 && time[k] < 5.9 {
                // A five-point stencil, on the phasors.
                let numerical = (-h[k - 2] + h[k - 1] * 16.0 - h[k] * 30.0 + h[k + 1] * 16.0
                    - h[k + 2])
                    * (1.0 / (12.0 * dt * dt));
                assert!(near(numerical, a[k], 1e-11));
            }
        }
        // Outside the window only the Gaussian's tails remain.
        for (k, t) in time.iter().enumerate() {
            if *t <= 0.0 || *t >= 6.0 {
                assert!(largest(h[k]) <= 1e-11 && largest(a[k]) <= 1e-9);
            }
        }
        assert!(near(h[time.len() / 2], Phasor::new(1e-4, 0.0), 1e-16));
    }

    /// The independent prediction: half the strain applied to the separation, for the three
    /// polarizations, from the packet's envelope and carrier.
    #[allow(clippy::disallowed_methods)] // the reference it is checked against
    fn expected(time: &[f64], reference: &[Vector]) -> Vec<Vec<Vec<Vector>>> {
        (0..3)
            .map(|p| {
                time.iter()
                    .map(|t| {
                        let envelope = 1e-4 * (-(t - 3.0).powi(2) / (2.0 * 0.25)).exp();
                        let hp = envelope * (core::f64::consts::PI * (t - 3.0)).cos();
                        let hc = envelope * (core::f64::consts::PI * (t - 3.0)).sin();
                        let (hp, hc) = [(hp, 0.0), (0.0, hc), (hp, hc)][p];
                        reference
                            .iter()
                            .map(|r| {
                                let (rx, ry) = (r.e1(), r.e2());
                                let (dx, dy) = (hp * rx + hc * ry, hc * rx - hp * ry);
                                Vector::new(0.5 * dx, 0.5 * dy, 0.0, 0.0)
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    /// The ring integrated at two resolutions against half the strain applied to the rest
    /// separations: fourth-order convergence, within the 2e-9 of `35797de` (numga's head asks
    /// 1e-8). The rest before and after the packet and the unreset final frame are the port's
    /// own, kept from `35797de`.
    #[test]
    fn integrated_detector_response_converges_to_weak_wave_displacements() {
        let reference = detector_ring(12);
        let mut errors = vec![];
        let mut last = None;
        for count in [321, 641] {
            let time = linspace(-1.0, 7.0, count);
            let acceleration = accelerations(&time, 3.0, &reference);
            let displacement = integrate(&time, &acceleration);
            let prediction = expected(&time, &reference);
            let error = (displacement.iter().flatten().flatten())
                .zip(prediction.iter().flatten().flatten())
                .map(|(d, want)| d.max_abs_diff(want))
                .fold(0.0, larger);
            errors.push(error);
            last = Some((time, acceleration, displacement));
        }
        // Fourth-order integration convergence.
        assert!(errors[1] < errors[0] / 10.0, "{errors:?}");
        assert!(errors[1] < 2e-9, "{errors:?}");
        let (time, acceleration, displacement) = last.expect("ran");
        let dt = time[1] - time[0];
        for p in 0..3 {
            for (k, t) in time.iter().enumerate() {
                for b in 0..reference.len() {
                    let d = displacement[p][k][b];
                    // At rest before the packet, and after it, to within the Gaussian's tails.
                    if *t <= 0.0 {
                        assert!(largest(d) <= 1e-11);
                    }
                    if *t >= 6.0 {
                        assert!(largest(d) <= 2e-10);
                        if k + 1 < time.len() {
                            let rate = (displacement[p][k + 1][b] - d) * (1.0 / dt);
                            assert!(largest(rate) <= 1e-10);
                        }
                    }
                }
            }
        }
        // Stopping the calculation halfway through the pulse keeps the nonzero displacement:
        // the integrator does not reset its final frame. The port's own check (numga dropped
        // it at `6e6dbaa4`); the shorter run's last interval is the rule's one-sided cubic, so
        // the two agree to that interval's error, 1.5e-12 of a displacement of 4e-5.
        let middle = time.len() / 2;
        let prefix_accel: Vec<Vec<Vec<Vector>>> = acceleration
            .iter()
            .map(|per_time| per_time[..=middle].to_vec())
            .collect();
        let prefix = integrate(&time[..=middle], &prefix_accel);
        let mut biggest = 0.0f64;
        for p in 0..3 {
            for b in 0..reference.len() {
                let (a, d) = (prefix[p][middle][b], displacement[p][middle][b]);
                assert!(near(a, d, 1e-11));
                biggest = larger(biggest, largest(a));
            }
        }
        assert!(biggest > 4e-5);
    }

    #[test]
    fn strain_map_predicts_the_ring_and_its_second_derivative_is_the_curvature() {
        let (plus_strain, cross_strain) = strain_patterns();
        // Stretch along x, squeeze along y, nothing along time or the wave.
        for (separation, image) in [(x(), x()), (y(), -y()), (t(), t() * 0.0), (z(), z() * 0.0)] {
            assert!(near(plus_strain.of(separation), image, 1e-15));
        }
        let time = linspace(-1.0, 7.0, 641);
        let (strain, second) = wave_packet(&time, 6.0, 3.0, 1e-4);
        let reference = detector_ring(12);
        let displacement = integrate(&time, &accelerations(&time, 3.0, &reference));
        let (plus, _) = polarizations();
        let edge = vector(&mut rng(5));
        let mut biggest = 0.0f64;
        for k in 0..time.len() {
            let predicted = polarized_strain(plus_strain, cross_strain, strain[k]);
            let waves = polarized_waves(plus, second[k]);
            let acceleration_map = polarized_strain(plus_strain, cross_strain, second[k]);
            for p in 0..3 {
                for (b, r) in reference.iter().enumerate() {
                    let pr = predicted[p].of(*r);
                    assert!(near(displacement[p][k][b], pr, 2e-9));
                    biggest = biggest.max(largest(pr));
                }
                // The tidal map is the strain's second time derivative as a map on separations.
                assert!(near(tidal_map(waves[p], t()), acceleration_map[p], 1e-12));
                // Wedged with the wave vector, that second derivative is the curvature on pairs
                // of vectors.
                let two_form = curvature_of_strain(t() + z(), acceleration_map[p]);
                let bound = two_form.of(edge);
                let direct = waves[p].of(edge ^ Vector::slot());
                assert!(near(bound, direct, 1e-12));
            }
        }
        assert!(biggest > 4e-5);
    }

    /// The scenario checks: the curvature is nonzero and squares to zero, and the integrated
    /// ring lands on the strain map applied to the rest separations.
    #[test]
    fn scenarios_pass_their_checks() {
        let (plus, _) = polarizations();
        assert!(largest(plus.of(plus)) <= 1e-14);
        assert!(largest(plus) > 0.0);
        let d = detector_scenario();
        let (plus_strain, cross_strain) = strain_patterns();
        for (k, s) in d.strain.iter().enumerate() {
            let predicted = polarized_strain(plus_strain, cross_strain, *s);
            for p in 0..3 {
                for (b, r) in d.reference.iter().enumerate() {
                    assert!(near(d.displacement[p][k][b], predicted[p].of(*r), 1e-12));
                }
            }
        }
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::rings(), 0.5);
    }
}
