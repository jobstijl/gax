//! numga's `orientation/wu_experiment`: the electrons from polarized cobalt-60, the mirror
//! image of the experiment, and that mirror image built for real, in VGA3D.
//!
//! In 1957 Chien-Shiung Wu polarized cobalt-60 nuclei with the current in a coil and counted the
//! electrons their decay emits: more left against the nuclear spin than along it. A spin is an
//! angular momentum, intrinsic like every momentum (ADR-051): the patch the coil's current
//! circulates around, the dual of the coil's plane, an intrinsic vector (numga's antibivector),
//! which reverses with the current. A direction is an intrinsic bivector (numga's antivector).
//! The rate of electrons along a unit direction is one plus the decay's asymmetry times the
//! spin's pairing with the direction, `spin & direction`. Both are intrinsic, so their pairing
//! is an intrinsic scalar, and for the rate to be an ordinary number the asymmetry is an
//! intrinsic scalar too: a constant with a sense of its own, measured against a handedness.
//!
//! A mirror held upright beside the apparatus, the plane `x = 0`, reflects every part of the
//! apparatus with `>>`, and shows electrons leaving along the spin. Built for real, the mirrored
//! apparatus keeps the decay law, whose constant no mirror of the apparatus reverses, and sends
//! them against its spin, as the original does: the decay tells the two apart. Reflecting the
//! asymmetry along with the apparatus (`mirror >> asymmetry`, which negates an intrinsic scalar)
//! would give the mirror image back.
//!
//! The animation shows numga's three panels, the apparatus, its mirror image and the mirrored
//! apparatus built for real: the rate along each direction as a polar curve in the plane that
//! holds the coil's axis, the coil where that plane cuts it (its current going into the page
//! through the wire with the cross, out through the one with the dot), and electrons streaming
//! out along each direction as often as the rate says.

use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Marker, ORIGIN2, Point2, Rect, backdrop, caption, label_under,
    palette, run_with,
};

mod wu {
    use gax::vga3d::{Bivector, Vector, intrinsic};

    /// A direction: an intrinsic bivector, numga's antivector.
    pub type Direction = intrinsic::Bivector;
    /// A spin, the patch its current circulates around: an intrinsic vector, numga's
    /// antibivector.
    pub type Spin = intrinsic::Vector;
    /// A constant of the decay with a sense of its own: an intrinsic scalar.
    pub type Asymmetry = intrinsic::Scalar;
    /// A mirror, by its normal.
    pub type Mirror = Vector;

    /// The decay's asymmetry: minus one for cobalt-60, times the electrons' speed over light's,
    /// taken as 0.6, measured against the lab's handedness `x ^ y ^ z`.
    pub const DECAY_ASYMMETRY: f64 = -0.6;
    /// The directions around the plane holding the spin's axis, evenly round it (numga
    /// `6e6dbaa4`; up to `35797de` a 181st repeated the first).
    pub const DIRECTIONS: usize = 180;

    /// The decay's asymmetry.
    pub fn asymmetry() -> Asymmetry {
        Asymmetry::new(DECAY_ASYMMETRY)
    }

    /// Straight up: the direction along `z`, the dual of the plane `z = 0`.
    pub fn up() -> Direction {
        Vector::new(0.0, 0.0, 1.0).dual()
    }

    /// The patch the coil's current circulates around, counterclockwise seen from above: the
    /// dual of the plane `xy`.
    pub fn spin() -> Spin {
        Bivector::new(0.0, 0.0, 1.0).dual()
    }

    /// The mirror: the plane `x = 0`, holding the coil's axis.
    pub fn mirror() -> Mirror {
        Vector::new(1.0, 0.0, 0.0)
    }

    /// The direction at `angle` from up, turned from `z` toward `x`, around the plane that holds
    /// the spin's axis.
    pub fn direction(angle: f64) -> Direction {
        Bivector::new(0.0, 1.0, 0.0).gp(-angle / 2.0).exp() >> up()
    }

    /// The rate of electrons along a unit direction: that of unpolarized nuclei, one, departed
    /// from by the asymmetry times the spin's pairing with the direction.
    pub fn emission_rate(asymmetry: Asymmetry, spin: Spin, direction: Direction) -> f64 {
        1.0 + (asymmetry * (spin & direction)).s()
    }

    /// The three cases: the apparatus, its mirror image, and the mirrored apparatus built for
    /// real.
    pub struct Experiment {
        /// Each case's spin.
        pub spins: [Spin; 3],
        /// The directions around the plane.
        pub directions: Vec<Direction>,
        /// The rate along each direction, `[case][direction]`.
        pub rates: [Vec<f64>; 3],
    }

    /// What each case sends along a direction: the apparatus; its mirror image, which is what
    /// the apparatus sends along the direction's mirror image; and the mirrored apparatus, its
    /// coil the mirror image, the decay law the same.
    pub fn case_rate(case: usize, direction: Direction) -> f64 {
        let (asymmetry, spin, mirror) = (asymmetry(), spin(), mirror());
        match case {
            0 => emission_rate(asymmetry, spin, direction),
            1 => emission_rate(asymmetry, spin, mirror >> direction),
            _ => emission_rate(asymmetry, mirror >> spin, direction),
        }
    }

    /// numga's scenario: the three cases along each direction around the plane.
    pub fn wu_comparison() -> Experiment {
        let spin = spin();
        let directions: Vec<Direction> = (0..DIRECTIONS)
            .map(|k| core::f64::consts::TAU * k as f64 / DIRECTIONS as f64)
            .map(direction)
            .collect();
        let rates = [0, 1, 2].map(|case| directions.iter().map(|d| case_rate(case, *d)).collect());
        Experiment {
            spins: [spin, mirror() >> spin, mirror() >> spin],
            directions,
            rates,
        }
    }
}

use gax::vga3d::Vector;
use wu::*;

/// One loop of the electrons' streams.
const SECONDS: f32 = 6.0;
/// The coil's radius, in the panels' units of rate.
const COIL_RADIUS: f32 = 0.55;
/// No electron is drawn nearer the nucleus than this, a share of the coil's radius.
const CLEARING: f32 = COIL_RADIUS * 0.4;
/// The streams of electrons drawn, around the plane.
const STREAMS: usize = 36;
/// Electrons along a stream per loop for a rate of one.
const ELECTRONS: f64 = 6.0;

/// A direction or a polar curve's point in the panel's plane: across along `x`, up along `z`,
/// read by pairing it with the planes `x = 0` and `z = 0`.
fn planar(d: Direction) -> Point2 {
    let read = |n: Vector| (n & d).s() as f32;
    Point2::xy(
        read(Vector::new(1.0, 0.0, 0.0)),
        read(Vector::new(0.0, 0.0, 1.0)),
    )
}

/// The sense of a spin's current: its pairing with up, one where it circulates
/// counterclockwise seen from above.
fn sense(spin: Spin) -> f32 {
    (spin & up()).s() as f32
}

/// The electrons of case `k` drawn at time `t`, out to `reach`: along each stream as many per
/// loop as the rate there says, moving out at one speed, so that they crowd where the rate is
/// high. Those within [`CLEARING`] of the nucleus, where every stream starts, are left out.
fn electrons(k: usize, t: f32, reach: f32) -> Vec<Point2> {
    (0..STREAMS)
        .flat_map(|s| {
            let angle = core::f64::consts::TAU * s as f64 / STREAMS as f64;
            let d = direction(angle);
            let count = (case_rate(k, d) * ELECTRONS).round().max(1.0);
            let phase = (f64::from(t / SECONDS) * count).fract();
            (0..count as usize).map(move |j| d.gp((j as f64 + phase) / count * f64::from(reach)))
        })
        .map(planar)
        // Two points of weight one differ by a direction, whose ideal norm is their distance
        // (a point's `norm()` is its weight).
        .filter(|p| (*p - ORIGIN2).ideal_norm() > CLEARING)
        .collect()
}

/// One case in `rect`: its emission curve, the coil's axis, the coil's wires, and the electrons
/// streaming out at time `t`.
fn case_panel(c: &mut Canvas, rect: Rect, ex: &Experiment, k: usize, t: f32, reach: f32) {
    let ax = Axes::equal(rect, ORIGIN2, reach);
    // The curve's loop, closed on its first direction.
    let around = ex.directions.iter().zip(&ex.rates[k]);
    let curve: Vec<Point2> = around
        .clone()
        .chain(around.take(1))
        .map(|(d, r)| planar(d.gp(*r)))
        .collect();
    ax.dashed(
        c,
        &[Point2::xy(0.0, -reach), Point2::xy(0.0, reach)],
        1.0,
        5.0,
        palette::GRID.faded(2.5),
    );
    ax.fill(c, &curve, palette::ORANGE, 0.25);
    ax.polyline(c, &curve, 1.8, palette::ORANGE);
    let electrons = electrons(k, t, reach);
    ax.scatter(c, &electrons, Marker::Dot, 2.4, palette::SKY.faded(0.6));
    // With x to the right and z up, +y runs into the page: a current counterclockwise seen from
    // above goes into the page at +x and comes out of it at -x.
    let inward = sense(ex.spins[k]).signum() * COIL_RADIUS;
    let wire = 0.08 * reach;
    let scale = ax.scale();
    for at in [Point2::xy(inward, 0.0), Point2::xy(-inward, 0.0)] {
        c.disk(ax.px(at), wire * scale, palette::BOTTOM);
        c.ring(ax.px(at), wire * scale, 1.6, palette::INK);
    }
    gax_numga_examples::plot::mark(
        c,
        ax.px(Point2::xy(inward, 0.0)),
        Marker::Cross,
        wire * scale * 1.1,
        palette::INK,
    );
    c.disk(
        ax.px(Point2::xy(-inward, 0.0)),
        wire * scale * 0.3,
        palette::INK,
    );
}

fn draw(c: &mut Canvas, ex: &Experiment, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let largest = ex
        .rates
        .iter()
        .flatten()
        .fold(0.0f64, |m, r| m.max(r.abs()));
    let reach = 1.25 * largest as f32;
    let names = [
        "THE APPARATUS",
        "ITS MIRROR IMAGE",
        "THE MIRRORED APPARATUS, BUILT",
    ];
    for (k, name) in names.into_iter().enumerate() {
        let rect = screen
            .part(k as f32 / 3.0, 0.13, (k + 1) as f32 / 3.0, 0.84)
            .inset(10.0, 4.0, 10.0, 4.0);
        case_panel(c, rect, ex, k, t, reach);
        label_under(c, rect, name, 20.0, 0.9);
    }
    let rates = |k: usize| {
        let [up, down] = [up(), -up()].map(|d| case_rate(k, d));
        format!("UP {up:.1}, DOWN {down:.1}")
    };
    for k in 0..3 {
        let rect = screen.part(k as f32 / 3.0, 0.9, (k + 1) as f32 / 3.0, 1.0);
        let at = rect.top_middle() + Point2::direction(0.0, 22.0);
        c.text(&rates(k), at, 11.0, palette::YELLOW, Align::Center);
    }
    caption(
        c,
        "THE WU EXPERIMENT",
        "SPIN & DIRECTION IS INTRINSIC, SO THE ASYMMETRY IS TOO: NO MIRROR OF THE APPARATUS REVERSES IT (VGA3D)",
    );
}

fn main() {
    run_with(
        Anim::new("wu experiment", SECONDS).size(960, 540),
        wu_comparison,
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::wu::*;
    use gax_numga_examples::testing::{close, larger, near};

    /// numga's test: around the circle the rate averages to that of unpolarized nuclei, the
    /// mirror image is the original read backwards from its first direction, and the mirrored
    /// apparatus differs from the mirror image by more than one somewhere.
    #[test]
    fn emission_and_mirror_image() {
        let ex = wu_comparison();
        let [original, image, built] = &ex.rates;
        assert_eq!(original.len(), DIRECTIONS);
        let mean = original.iter().sum::<f64>() / DIRECTIONS as f64;
        assert!(close(mean, 1.0, 1e-12), "{mean}");
        for (k, i) in image.iter().enumerate() {
            assert!(close(*i, original[(DIRECTIONS - k) % DIRECTIONS], 1e-12));
        }
        let largest = built
            .iter()
            .zip(image)
            .fold(0.0f64, |m, (b, i)| larger(m, (b - i).abs()));
        assert!(largest > 1.0, "{largest}");
    }

    /// numga's scenario checks: with the asymmetry mirrored along, the mirrored apparatus gives
    /// the mirror image; as it is, it sends electrons where the mirror image does not; the
    /// original sends them mostly downward, against its spin, the mirrored apparatus upward.
    #[test]
    fn the_decay_law_holds_an_intrinsic_constant() {
        let ex = wu_comparison();
        let [_, image, built] = &ex.rates;
        let (m, spin) = (mirror(), spin());
        for ((d, i), b) in ex.directions.iter().zip(image).zip(built) {
            let mirrored_law = emission_rate(m >> asymmetry(), m >> spin, *d);
            assert!(close(mirrored_law, *i, 1e-12));
            assert!(close(b + i, 2.0, 1e-12));
        }
        let [original_down, original_up] =
            [-up(), up()].map(|d| emission_rate(asymmetry(), spin, d));
        let [built_down, built_up] =
            [-up(), up()].map(|d| emission_rate(asymmetry(), m >> spin, d));
        assert!(original_down > original_up && built_up > built_down);
    }

    /// numga's numbers: the spins `[1, -1, -1]` along `z`, the directions and the rates (two
    /// degrees apart at both revisions, so the samples keep their places).
    #[test]
    fn rates_are_numgas() {
        let ex = wu_comparison();
        for (spin, z) in ex.spins.iter().zip([1.0, -1.0, -1.0]) {
            assert!(near(*spin, Spin::new(0.0, 0.0, z), 1e-12), "{spin:?}");
        }
        for (k, rates) in [
            (0, [0.4, 0.4, 1.6]),
            (10, [0.43618443, 0.43618443, 1.56381557]),
            (45, [1.0, 1.0, 1.0]),
            (90, [1.6, 1.6, 0.4]),
            (135, [1.0, 1.0, 1.0]),
        ] {
            for (case, r) in rates.into_iter().enumerate() {
                assert!(close(ex.rates[case][k], r, 1e-8), "{k} {case}");
            }
        }
        let numga = [
            (0, [0.0, 1.0]),
            (10, [0.342020143, 0.939692621]),
            (45, [1.0, 0.0]),
        ];
        for (k, [yz, xy]) in numga {
            assert!(near(ex.directions[k], Direction::new(yz, 0.0, xy), 1e-9));
        }
    }

    /// The electrons are drawn outside the clearing about the nucleus only: every stream starts
    /// one at the nucleus itself when the loop does, and none of those is drawn, while the
    /// streams beyond the clearing are. (The filter once read the points' `norm()`, their
    /// weight, which is one wherever the point lies, and removed none.)
    #[test]
    fn no_electron_is_drawn_at_the_nucleus() {
        use gax_numga_examples::ORIGIN2;
        let reach = 2.0;
        for case in 0..3 {
            let streamed: f64 = (0..super::STREAMS)
                .map(|s| core::f64::consts::TAU * s as f64 / super::STREAMS as f64)
                .map(|angle| case_rate(case, direction(angle)) * super::ELECTRONS)
                .map(|count| count.round().max(1.0))
                .sum();
            for t in [0.0, 1.0, 2.5] {
                let drawn = super::electrons(case, t, reach);
                assert!(drawn.iter().all(|p| p.distance(ORIGIN2) > super::CLEARING));
                assert!(
                    !drawn.is_empty() && drawn.len() < streamed as usize,
                    "{case} {t}"
                );
            }
        }
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &wu_comparison(), 1.0);
    }
}
