//! numga's `estimation/pose_diffusion`: how far a station-keeping vessel wanders from its set
//! point, in PGA2D. Gusts push the vessel off; the controller pushes it back in proportion to the
//! error. The error is a twist, and its covariance a map from lines to twists,
//! `Covariance = Twist <- Line`: for a line `l`, `l & covariance(l)` is the variance of the
//! error's reading by `l`. The covariance grows from zero as gusts accumulate and levels off where
//! the controller balances them; the level is found both by integrating the growth and by solving
//! directly for the map at which growth stops (the continuous Lyapunov equation, written with the
//! covariance as a dyad left open in three slots). The same solve over sixty controller gains
//! gives the gain that holds the vessel within a tolerance (numga's gain sweep, since
//! `6e6dbaa4`), and the 2σ ellipse is also a quadric on points, `position_ellipsoid`.
//!
//! The animation shows two fleets of two thousand simulated vessels spreading about the set
//! point, each from its own seed, still on the left and turning in the middle, with the
//! predicted 2σ ellipse (solid) growing to the settled one (dashed). The gusts hit the side much
//! harder than the bow; turning spreads them over every direction. On the right the settled
//! ellipse's two half-widths against the controller's gain, and the least gain of the sweep
//! that keeps the longer one within two metres.

use gax::pga2d::{self, Forque, Line, Motor, Point, Scalar};
use gax::{Unit, vga2d};

use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, ORIGIN2, Point2, Rect, backdrop, caption, palette, run_with,
};

mod station {
    use super::*;

    /// A position error: the small motion from the set point to the pose, a bivector, a turn
    /// about a point (extrinsic).
    pub type Twist = pga2d::Twist;
    /// A line reads out a twist, `line & twist`: an intrinsic line, numga's `antibivector`.
    pub type Readout = Forque;
    /// A measurement line to the correlated twist.
    pub type Covariance = pga2d::Twist<(Forque,)>;
    /// The rate of change of a position error.
    pub type Dynamics = pga2d::Twist<(pga2d::Twist,)>;
    /// The same rate of change, acting on measurement lines.
    pub type Readouts = Forque<(Forque,)>;
    /// The covariance of two position measurements, by lines that read a position (extrinsic:
    /// their pairing with the moved point matches the twist readouts' with the twist).
    pub type Spread = Scalar<(Line, Line)>;
    /// White noise to a gust's push on the vessel.
    pub type Kicks = pga2d::Twist<(Forque,)>;
    /// A quadric on points, as the polar map `Line <- Point` (numga's `Plane <- Point`).
    #[cfg(test)]
    pub type Quadric = Line<(Point,)>;
    pub type M = Unit<Motor>;

    /// The controller gain, per second.
    pub const RELAXATION: f64 = 0.6;

    /// numga's PGA2D basis twists by name: `yw = e20`, `wx = e01`, `xy = e12`, which are gax's
    /// `Point` coefficients in order. A `yw` twist slides the set point along `y`, sideways; a
    /// `wx` twist along `x`, along the bow; `xy` turns it.
    pub fn yw(a: f64) -> Twist {
        Twist::from_coeffs([a, 0.0, 0.0])
    }
    pub fn wx(a: f64) -> Twist {
        Twist::from_coeffs([0.0, a, 0.0])
    }
    pub fn xy(a: f64) -> Twist {
        Twist::from_coeffs([0.0, 0.0, a])
    }

    /// The turning rate of each scene: still, and turning at two radians per second.
    pub fn rates() -> [(&'static str, Twist); 2] {
        [("STILL", xy(0.0)), ("TURNING", xy(2.0))]
    }

    /// The rate of change of a position error. Turning on the spot turns the error with it,
    /// the commutator with the turning rate; the controller removes the relaxation's share of
    /// the error per second.
    pub fn drift(rate: Twist, relaxation: f64) -> Dynamics {
        let t = Twist::slot();
        t.commutator(rate) - t.gp(relaxation)
    }

    /// The rate of change as a map on measurement lines: reading the changed error with `l` is
    /// reading the error itself with `on_readouts(l)`. The dynamics' adjugate, the map the
    /// pairing of twists with their readouts induces; in matrix notation, the transpose.
    pub fn on_readouts(dynamics: Dynamics) -> Readouts {
        dynamics.adjugate()
    }

    /// The rate of change of the covariance: the dynamics on its twists, on its lines, and the
    /// gusts' covariance per second.
    pub fn growth(dynamics: Dynamics, covariance: Covariance, noise: Covariance) -> Covariance {
        dynamics.of(covariance) + covariance.of(on_readouts(dynamics)) + noise
    }

    /// The basis lines.
    pub fn basis() -> [Readout; 3] {
        [
            Readout::from_coeffs([1.0, 0.0, 0.0]),
            Readout::from_coeffs([0.0, 1.0, 0.0]),
            Readout::from_coeffs([0.0, 0.0, 1.0]),
        ]
    }

    /// The gusts' covariance per second: white noise has unit variance on each basis line and
    /// none between them, so the sum of the dyads of each basis line's kick.
    pub fn gust_covariance(kicks: Kicks) -> Covariance {
        basis()
            .iter()
            .map(|b| kicks.of(*b) * (kicks.of(*b) & Readout::slot()))
            .sum()
    }

    /// The map from white noise to gust twists, from the standard deviations per square root of
    /// a second of the sideways, forward and turning gusts, in the body frame.
    pub fn shaping(sideways: f64, forward: f64, turning: f64) -> Kicks {
        let l = Readout::slot();
        yw(sideways) * (yw(1.0) & l) + wx(forward) * (wx(1.0) & l) + xy(turning) * (xy(1.0) & l)
    }

    /// Mostly sideways.
    pub fn kicks() -> Kicks {
        shaping(0.35, 0.08, 0.15)
    }

    /// One explicit Euler step of length `dt` for an error; the kick is already scaled by
    /// `sqrt(dt)`, as white noise integrated over the step.
    pub fn step_error(dynamics: Dynamics, error: Twist, kick: Twist, dt: f64) -> Twist {
        error + dynamics.of(error).gp(dt) + kick
    }

    /// The same step for the predicted covariance.
    pub fn step_covariance(
        dynamics: Dynamics,
        noise: Covariance,
        covariance: Covariance,
        dt: f64,
    ) -> Covariance {
        covariance + growth(dynamics, covariance, noise).gp(dt)
    }

    /// The covariance at which growth stops. Write it as a sum of dyads `t (s & l)` and leave
    /// all three open: growth with zero noise becomes a map on `(t, s, l)`, linear in the dyad.
    /// Matching its line input against the noise and solving for the coefficients on the two
    /// twist inputs gives the settled covariance, `sum x_ij e_i (e_j & l)`.
    ///
    /// Solved for both twist slots at once with `lstsq_dyad`, as numga's `lstsq` does: the
    /// dyad coefficients `x` with `lyapunov.of_dyad(x) = −noise`, put back together by the map
    /// that builds the dyads.
    pub fn steady_covariance(dynamics: Dynamics, noise: Covariance) -> Covariance {
        let (t, l) = (Twist::slot(), Readout::slot());
        // Twist <- (Twist, Twist, Line): the dynamics applied to t, and applied to s.
        let lyapunov = dynamics.of(t) * (t & l) + t * (dynamics.of(t) & l);
        let x: Dynamics = lyapunov.lstsq_dyad(-noise);
        let dyads = t * (t & l);
        dyads.of_dyad(x)
    }

    /// How an error moves the set point, by its commutator with it, and the readout of that
    /// motion: reading the displacement with a line is reading the twist with a readout line,
    /// the motion's adjugate.
    fn shift_and_readout() -> (Point<(Twist,)>, Forque<(Line,)>) {
        let shift = Twist::slot().commutator(Point::origin());
        (shift, shift.adjugate())
    }

    /// The covariance of readings of the vessel's position. Pairing two readouts of the set
    /// point's motion through the covariance gives a symmetric form on lines, whose eigenpairs
    /// are the ellipse's axes.
    pub fn position_spread(covariance: Covariance) -> Spread {
        let (_, readout) = shift_and_readout();
        readout & covariance.of(readout)
    }

    /// The ellipse `sigmas` standard deviations out as a quadric on points (numga's
    /// `position_ellipsoid`): the covariance pushed through the set point's motion is the
    /// position's covariance, a map from lines to displacements; with the set point's own dyad
    /// it is the position's second moment, whose inverse, paired twice with a point of unit
    /// weight, is one plus the squared number of standard deviations to it. Zero on the
    /// ellipse, negative inside. A covariance that leaves the position certain along some line
    /// (the zero one of the start) has no such quadric.
    #[cfg(test)]
    pub fn position_ellipsoid(covariance: Covariance, sigmas: f64) -> Quadric {
        let origin = Point::origin();
        let (shift, readout) = shift_and_readout();
        let moment = origin * (Line::slot() & origin) + shift.of(covariance.of(readout));
        let w = Line::infinity();
        moment.inverse() - (w * (w & Point::slot())).gp(1.0 + sigmas * sigmas)
    }

    /// The spread's variances and principal axes. The offset of a readout line reads no
    /// position, so the spread is read on the lines through the origin (VGA2D's vectors), where
    /// the line metric is the Euclidean one.
    fn principal(spread: Spread) -> ([f64; 2], [vga2d::Vector; 2]) {
        let through: Line<(vga2d::Vector,)> = Line::from(vga2d::Vector::slot());
        spread
            .of(through)
            .at::<1>()
            .of(through)
            .eigh(Scalar::identity())
    }

    /// The 2σ ellipse of the position's readings, as a ring of `n` points about the set point:
    /// the unit circle, turned out step by step, through the map that stretches each principal
    /// axis to twice its deviation, a sum of dyads.
    pub fn ellipse(spread: Spread, n: usize) -> Vec<Point> {
        let (variances, axes) = principal(spread);
        gax_numga_examples::plot::ellipse(Point::origin(), variances, axes, n)
    }

    /// The half-widths of the ellipse `sigmas` standard deviations out, the longer first.
    pub fn half_widths(spread: Spread, sigmas: f64) -> [f64; 2] {
        let ([a, b], _) = principal(spread);
        #[allow(clippy::disallowed_methods)] // standard deviations from variances
        let (a, b) = (sigmas * a.max(0.0).sqrt(), sigmas * b.max(0.0).sqrt());
        if a >= b { [a, b] } else { [b, a] }
    }

    /// How far out the ellipses lie, in standard deviations.
    pub const SIGMAS: f64 = 2.0;
    /// The half-width the vessel is to stay within, in metres.
    pub const TOLERANCE: f64 = 2.0;

    /// The controller gains of the sweep: numga's sixty, evenly from 0.02 to 0.5 per second.
    pub fn gains() -> Vec<f64> {
        (0..60).map(|k| 0.02 + 0.48 * f64::from(k) / 59.0).collect()
    }

    /// The settled ellipse's half-widths under a controller of each gain, holding a heading.
    pub fn gain_sweep(kicks: Kicks, gains: &[f64], sigmas: f64) -> Vec<[f64; 2]> {
        let noise = gust_covariance(kicks);
        (gains.iter())
            .map(|gain| {
                let limit = steady_covariance(drift(xy(0.0), *gain), noise);
                half_widths(position_spread(limit), sigmas)
            })
            .collect()
    }

    /// The least of the gains (given rising) whose longer half-width is within the tolerance.
    pub fn least_gain(gains: &[f64], widths: &[[f64; 2]], tolerance: f64) -> Option<f64> {
        let within = widths.iter().position(|w| w[0] <= tolerance)?;
        Some(gains[within])
    }

    /// A run: snapshots of the bodies' errors and of the predicted covariance every few steps,
    /// and the settled covariance.
    pub struct Diffusion {
        pub errors: Vec<Vec<Twist>>,
        pub predicted: Vec<Covariance>,
        pub limit: Covariance,
    }

    /// The pose of a body: the exponential of half its error twist, a motor.
    pub fn pose(error: Twist) -> M {
        error.gp(0.5).exp()
    }

    /// Simulate many bodies holding the commanded pose, and integrate their predicted
    /// covariance. All start at the commanded pose with zero covariance; every step each body
    /// gets an independent gust and the prediction advances with the same dynamics.
    pub fn fleet_diffusion(
        rate: Twist,
        kicks: Kicks,
        seconds: f64,
        dt: f64,
        bodies: usize,
        every: usize,
        seed: u64,
    ) -> Diffusion {
        let (dynamics, noise) = (drift(rate, RELAXATION), gust_covariance(kicks));
        let limit = steady_covariance(dynamics, noise);
        let mut rng = rng(seed);
        let mut errors = vec![Twist::zero(); bodies];
        let mut predicted = Covariance::zero();
        let (mut snapshots, mut covariances) = (Vec::new(), Vec::new());
        // A kick over a step grows with the root of its duration, as a random walk's.
        #[allow(clippy::disallowed_methods)] // a random walk's deviation, not geometry
        let root = dt.sqrt();
        for count in 0..(seconds / dt).round() as usize {
            if count % every == 0 {
                snapshots.push(errors.clone());
                covariances.push(predicted);
            }
            for e in &mut errors {
                let white = Readout::from_coeffs([rng.normal(), rng.normal(), rng.normal()]);
                let white = white.gp(root);
                *e = step_error(dynamics, *e, kicks.of(white), dt);
            }
            predicted = step_covariance(dynamics, noise, predicted, dt);
        }
        snapshots.push(errors);
        covariances.push(predicted);
        Diffusion {
            errors: snapshots,
            predicted: covariances,
            limit,
        }
    }

    /// The sample covariance of the bodies' errors.
    pub fn empirical(errors: &[Twist]) -> Covariance {
        let sum: Covariance = errors.iter().map(|e| *e * (*e & Readout::slot())).sum();
        sum.gp(1.0 / errors.len() as f64)
    }
}

use station::*;

const SECONDS: f64 = 8.0;
const DT: f64 = 0.01;
const EVERY: usize = 5;
const EXTENT: f32 = 1.0;

/// The seed of the first fleet's gusts; each fleet draws from its own, the seed plus its number
/// (numga since `6e6dbaa4`; before, both drew the same gusts).
const SEED: u64 = 0;

/// Both fleets, simulated, and the gain sweep.
struct Scenes {
    runs: [(String, Diffusion); 2],
    gains: Vec<f64>,
    widths: Vec<[f64; 2]>,
}

fn scenes() -> Scenes {
    let mut fleet = 0;
    let runs = rates().map(|(name, rate)| {
        let seed = SEED + fleet;
        fleet += 1;
        let run = fleet_diffusion(rate, kicks(), SECONDS, DT, 2000, EVERY, seed);
        (name.to_string(), run)
    });
    let gains = gains();
    let widths = gain_sweep(kicks(), &gains, SIGMAS);
    Scenes {
        runs,
        gains,
        widths,
    }
}

/// The settled ellipse's half-widths against the controller's gain, with the tolerance and the
/// least gain that meets it.
fn draw_sweep(c: &mut Canvas, rect: Rect, scenes: &Scenes) {
    let (gains, widths) = (&scenes.gains, &scenes.widths);
    let (last, tallest) = (gains[gains.len() - 1] as f32, widths[0][0] as f32 * 1.05);
    let ax = Axes::new(rect, [0.0, last], [0.0, tallest]);
    ax.frame(c, "SETTLED 2 SIGMA", "GAIN (1/S)", "HALF-WIDTH (M)");
    for (axis, light) in [(0, palette::RED), (1, palette::SKY)] {
        let curve: Vec<Point2> = (gains.iter().zip(widths))
            .map(|(g, w)| Point2::xy(*g as f32, w[axis] as f32))
            .collect();
        ax.polyline(c, &curve, 2.0, light);
    }
    let level = TOLERANCE as f32;
    let across = [Point2::xy(0.0, level), Point2::xy(last, level)];
    ax.dashed(c, &across, 1.2, 5.0, palette::GRID);
    if let Some(gain) = least_gain(gains, widths, TOLERANCE) {
        let up = [
            Point2::xy(gain as f32, 0.0),
            Point2::xy(gain as f32, tallest),
        ];
        ax.dashed(c, &up, 1.2, 2.0, palette::GRID);
        ax.text(
            c,
            Point2::xy(gain as f32 + 0.012, tallest * 0.68),
            &format!("GAIN {gain:.3}"),
            11.0,
            palette::INK,
            Align::Left,
        );
    }
    ax.legend(c, &[("SIDEWAYS", palette::RED), ("FORWARD", palette::SKY)]);
}

fn draw(c: &mut Canvas, scenes: &Scenes, t: f32) {
    backdrop(c);
    let runs = &scenes.runs;
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let frames = runs[0].1.errors.len();
    let index = ((t / (DT as f32 * EVERY as f32)) as usize).min(frames - 1);
    let seconds = index as f32 * DT as f32 * EVERY as f32;
    let top = (h / 30.0).clamp(10.0, 22.0) * 5.2;
    let clouds = w * 0.7;
    draw_sweep(
        c,
        Rect::new(clouds, top, w, h).inset(w * 0.055, h * 0.12, w * 0.02, h * 0.2),
        scenes,
    );
    for (k, (name, run)) in runs.iter().enumerate() {
        let rect = Rect::new(0.0, top, clouds, h).column(k, 2).inset(
            w * 0.06,
            h * 0.05,
            w * 0.015,
            h * 0.13,
        );
        // A square about the set point, as numga's panels are.
        let side = rect.width().min(rect.height()) * 0.5;
        let rect = Rect::around(rect.centre(), Point2::direction(side, side));
        let ax = Axes::equal(rect, ORIGIN2, EXTENT);
        ax.frame(
            c,
            &format!("{name}, T = {seconds:.1} S"),
            "FORWARD (M)",
            "SIDEWAYS (M)",
        );
        // Each vessel as a short dash through its position along its heading: the set point
        // and a point a little ahead of it, moved by the vessel's pose. The swarm is one
        // stroke, so where the vessels crowd it does not burn white.
        let ahead = Point::xy(0.08 * f64::from(EXTENT), 0.0);
        let dashes: Vec<[Point; 2]> = run.errors[index]
            .iter()
            .map(|error| {
                let pose = pose(*error);
                let here = pose >> Point::origin();
                let half = ((pose >> ahead) - here).gp(0.5);
                [here - half, here + half]
            })
            .collect();
        ax.stroke(c, &dashes, 1.0, palette::SKY.faded(0.6));
        let ring = |cov: Covariance| ellipse(position_spread(cov), 96);
        ax.dashed(c, &ring(run.limit), 1.8, 6.0, palette::RED);
        let sample = ring(empirical(&run.errors[index]));
        ax.polyline(c, &sample, 1.4, palette::YELLOW.faded(0.9));
        ax.polyline(c, &ring(run.predicted[index]), 2.2, palette::RED);
        if k == 0 {
            ax.legend(
                c,
                &[
                    ("VESSELS", palette::SKY),
                    ("PREDICTED 2 SIGMA", palette::RED),
                    ("SAMPLE 2 SIGMA", palette::YELLOW),
                ],
            );
        }
    }
    caption(
        c,
        "POSE DIFFUSION: A STATION-KEEPING VESSEL",
        "COVARIANCE AS A MAP FROM LINES TO TWISTS (PGA2D). DASHED: THE SETTLED ONE",
    );
    c.text(
        "GUSTS MOSTLY SIDEWAYS, TURNING SPREADS THEM",
        screen.hi - Point2::direction(12.0, 8.0),
        11.0,
        palette::GRID,
        Align::Right,
    );
}

fn main() {
    run_with(
        Anim::new("pose diffusion", 9.0).size(960, 540),
        scenes,
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::station::*;
    use gax::ApproxEq;
    use gax_numga_examples::testing::larger;

    /// The largest coefficient of a covariance.
    fn max_abs(c: Covariance) -> f64 {
        c.max_abs_diff(&Covariance::zero())
    }

    /// The largest coefficient difference of two covariances.
    fn max_diff(a: Covariance, b: Covariance) -> f64 {
        a.max_abs_diff(&b)
    }

    /// The settled covariance zeroes the growth, in every scene.
    #[test]
    fn settled_covariance_zeroes_the_growth() {
        for (_, rate) in rates() {
            let dynamics = drift(rate, RELAXATION);
            let noise = gust_covariance(kicks());
            let limit = steady_covariance(dynamics, noise);
            assert!(max_abs(growth(dynamics, limit, noise)) < 1e-10);
            assert!(max_abs(limit) > 1e-3);
        }
    }

    /// A short run passes the scenario's checks: the integrated prediction converges to the
    /// settled covariance, and the bodies' sample covariance matches it within sampling error.
    #[test]
    fn a_short_run_settles() {
        for (_, rate) in rates() {
            let run = fleet_diffusion(rate, kicks(), 8.0, 0.02, 800, 100, 1);
            let (dynamics, noise) = (drift(rate, RELAXATION), gust_covariance(kicks()));
            assert!(max_abs(growth(dynamics, run.limit, noise)) < 1e-10);
            let scale = max_abs(run.limit);
            let last = *run.predicted.last().expect("a snapshot");
            assert!(max_diff(last, run.limit) < 0.05 * scale);
            let errors = run.errors.last().expect("a snapshot");
            assert!(max_diff(empirical(errors), run.limit) < 0.25 * scale);
            assert_eq!(run.errors.len(), run.predicted.len());
        }
    }

    /// The scenario's own runs, at their full size, each fleet from its own seed.
    #[test]
    fn the_scenario_run_settles() {
        for (k, (_, run)) in super::scenes().runs.iter().enumerate() {
            let scale = max_abs(run.limit);
            let last = *run.predicted.last().expect("a snapshot");
            assert!(max_diff(last, run.limit) < 0.05 * scale, "scene {k}");
            let errors = run.errors.last().expect("a snapshot");
            assert!(max_diff(empirical(errors), run.limit) < 0.25 * scale);
        }
    }

    /// The ellipse reaches across each line through the set point as far as twice the
    /// deviation of the position's reading by that line (its support function).
    #[test]
    fn the_ellipse_is_two_sigma_along_every_line() {
        for (_, rate) in rates() {
            let limit = steady_covariance(drift(rate, RELAXATION), gust_covariance(kicks()));
            let spread = position_spread(limit);
            let ring = ellipse(spread, 720);
            for k in 0..12 {
                let turn = gax::pga2d::Motor::rotation(gax::pga2d::Point::origin(), 0.5 * k as f64);
                let line = turn >> gax::pga2d::Line::new(1.0, 0.0, 0.0);
                let reach = ring
                    .iter()
                    .fold(0.0f64, |m, p| larger(m, (line & *p).s().abs()));
                #[allow(clippy::disallowed_methods)] // a standard deviation from a variance
                let sigma = spread.of(line).of(line).s().sqrt();
                assert!(
                    (reach - 2.0 * sigma).abs() < 1e-4 * sigma,
                    "{reach} {sigma}"
                );
            }
        }
    }

    /// Still, the vessel wanders mostly sideways: the ellipse is longer along y than along x.
    /// Turning, it spreads more evenly.
    #[test]
    fn still_is_sideways_and_turning_spreads() {
        let ratio = |rate| {
            let limit = steady_covariance(drift(rate, RELAXATION), gust_covariance(kicks()));
            let ring = ellipse(position_spread(limit), 64);
            let (mut x, mut y) = (0.0f64, 0.0f64);
            for p in ring {
                let [px, py] = p.to_euclidean();
                x = x.max(px.abs());
                y = y.max(py.abs());
            }
            y / x
        };
        let [(_, still), (_, turning)] = rates();
        let (a, b) = (ratio(still), ratio(turning));
        assert!(a > 2.0, "{a}");
        assert!(b < a * 0.6, "{a} {b}");
    }

    /// The readout of a twist's rate of change and of the set point's motion are adjugates:
    /// they satisfy the pairings they were solved from before gax's adjugate read a pairing as
    /// numga's does (ADR-075).
    #[test]
    fn the_readouts_are_the_pairings_adjugates() {
        use gax::pga2d::{Line, Point};
        let [(_, _), (_, turning)] = rates();
        let dynamics = drift(turning, RELAXATION);
        let (t, l) = (Twist::slot(), Readout::slot());
        let solved: Readouts = (l & t).solve(l & dynamics);
        assert!(on_readouts(dynamics).max_abs_diff(&solved) < 1e-15);
        // The set point's motion: the spread is the covariance read by the solved readout.
        let shift = t.commutator(Point::origin());
        let readout: gax::pga2d::Forque<(Line,)> = (l & t).solve(Line::slot() & shift);
        let limit = steady_covariance(dynamics, gust_covariance(kicks()));
        let spread: Spread = readout & limit.of(readout);
        assert!(position_spread(limit).max_abs_diff(&spread) < 1e-15);
    }

    /// The quadric of `position_ellipsoid` is the ellipse drawn (the port's own check; numga
    /// draws the quadric): zero on the ring of the 2σ ellipse, minus the squared number of
    /// standard deviations at the set point, and its polar line of the set point is the line
    /// at infinity, so the set point is its centre.
    #[test]
    fn the_position_ellipsoid_is_the_two_sigma_ellipse() {
        use gax::pga2d::Point;
        for (_, rate) in rates() {
            let limit = steady_covariance(drift(rate, RELAXATION), gust_covariance(kicks()));
            let quadric = position_ellipsoid(limit, SIGMAS);
            let value = |p: Point| (quadric.of(p) & p).s();
            let on_the_ring = (ellipse(position_spread(limit), 96).into_iter())
                .map(|p| value(p).abs())
                .fold(0.0, larger);
            assert!(on_the_ring < 1e-9, "{on_the_ring}");
            assert!((value(Point::origin()) + SIGMAS * SIGMAS).abs() < 1e-9);
            assert!(quadric.of(Point::origin()).norm() < 1e-9);
            // Another level is another ellipse: a point of the 2σ ring lies inside the 3σ one.
            let wider = position_ellipsoid(limit, 3.0);
            let p = ellipse(position_spread(limit), 96)[5];
            assert!(((wider.of(p) & p).s() + 5.0).abs() < 1e-9);
        }
    }

    /// The gain sweep (numga's, drawn there and not checked; the checks are the port's): a
    /// controller that holds a heading and pulls every error back at one rate settles at the
    /// gusts' covariance over twice the gain, so the half-widths are the sideways and forward
    /// gust strengths times `sigmas / sqrt(2 gain)`, and the least of the sixty gains that
    /// keeps the vessel within two metres is the seventh, 0.0688 (the oracle's `min_gain`).
    #[test]
    fn the_gain_sweep_follows_the_closed_form() {
        let gains = gains();
        assert_eq!(gains.len(), 60);
        assert!((gains[0] - 0.02).abs() < 1e-15 && (gains[59] - 0.5).abs() < 1e-15);
        let noise = gust_covariance(kicks());
        let widths = gain_sweep(kicks(), &gains, SIGMAS);
        for (gain, [long, short]) in gains.iter().zip(&widths) {
            let limit = steady_covariance(drift(xy(0.0), *gain), noise);
            assert!(max_diff(limit, noise.gp(0.5 / gain)) < 1e-12);
            #[allow(clippy::disallowed_methods)] // a deviation from a variance
            let scale = SIGMAS / (2.0 * gain).sqrt();
            assert!((long - 0.35 * scale).abs() < 1e-12, "{gain}: {long}");
            assert!((short - 0.08 * scale).abs() < 1e-12, "{gain}: {short}");
        }
        // numga's numbers at 6e6dbaa4: 3.5 and 0.8 at the first gain, 0.7 and 0.16 at the last.
        assert!((widths[0][0] - 3.5).abs() < 1e-12 && (widths[59][1] - 0.16).abs() < 1e-12);
        let least = least_gain(&gains, &widths, TOLERANCE).expect("a gain within the tolerance");
        assert_eq!(least, gains[6]);
        assert!((least - 0.068_813_559_322_033_9).abs() < 1e-15);
        assert_eq!(least_gain(&gains, &widths, 0.5), None);
    }

    /// A frame of the fleets, and the sweep beside them.
    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::scenes(), 2.5);
    }
}
