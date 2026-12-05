//! numga's `estimation/kalman`: an extended Kalman filter on PGA2D motors. The state is a motor,
//! its error a right perturbation `estimate exp(δ / 2)` by a bivector `δ`, and the covariance a
//! map from readouts to bivectors: a linear readout of a bivector is a line, so the covariance is
//! `Bivector <- Line`, the twist correlated with each readout. Prediction moves it like any map,
//! pulling the readout through the step and pushing the twist back (`step << Σ(step >> Line)`);
//! the update solves with the map inverse. The Jacobians of the matrix EKF are never written
//! down. The animation drives a meandering path with sparse noisy pose readings: the filter's
//! 2σ position ellipse grows while it dead-reckons and shrinks at each reading, and the error
//! plot fills in beside it.
//!
//! numga draws the position ellipse as a quadric on points, its `position_ellipsoid`: the
//! inverse of the position's second moment, less the level on the weight. The port has it too,
//! and draws the ellipse from its principal variances and axes, which the error plot also
//! reads: the form on readout lines against the line metric, which measures a line's normal and
//! not its offset. Both forms vanish on the offset, so they are restricted to the lines through
//! the origin, the image of VGA2D's vectors in PGA2D, where the line metric is the Euclidean
//! one: a symmetric eigenproblem (`eigh`), with no infinite mode to discard. A test holds the
//! drawn ring on the quadric.

use gax::pga2d::{Forque, Line, Motor, Point, Scalar, Twist};
use gax::{Unit, vga2d};

use gax_numga_examples::rng::{Draw, Rng, rng};
use gax_numga_examples::signal::wave;
use gax_numga_examples::{
    Anim, Axes, Canvas, Marker, Point2, Rect, backdrop, caption, palette, run,
};

mod kalman {
    use super::*;

    pub type M = Unit<Motor>;
    /// A linear readout of a twist: a line, paired with the twist by the join, oriented along
    /// itself (intrinsic) as numga's `antibivector` readouts are.
    pub type Readout = Forque;
    /// A covariance: each readout line to the twist correlated with it.
    pub type Covariance = Twist<(Forque,)>;

    /// One state of the filter: after a prediction step, or after an update at a reading.
    #[derive(Clone, Copy, Debug)]
    pub struct State {
        pub estimate: M,
        pub sigma: Covariance,
        pub updated: bool,
    }

    /// The Kalman filter on motors, driven by body-frame steps and noisy full-pose readings, each
    /// paired with the steps since the previous one. Every state is returned: the predictions
    /// and, after each group, the corrected pose and covariance.
    pub fn kalman_filter(
        mut estimate: M,
        mut sigma: Covariance,
        steps: &[Vec<M>],
        measurements: &[M],
        motion_noise: Covariance,
        measurement_noise: Covariance,
    ) -> Vec<State> {
        let mut states = Vec::new();
        for (group, measured) in steps.iter().zip(measurements) {
            for step in group {
                // A perturbation on the right is carried through the step by `step << δ`, so the
                // covariance moves like any map: pull the readout through the step, push the
                // twist back. Then the step's own noise adds. (numga writes
                // `step << sigma(step >> Line) + motion_noise`, which Python, like Rust, reads as
                // `step << (… + motion_noise)`: the noise conjugated on one side only, and the
                // covariance no longer symmetric.)
                estimate = estimate * *step;
                sigma = (*step << sigma.of(*step >> Readout::slot())) + motion_noise;
                states.push(State {
                    estimate,
                    sigma,
                    updated: false,
                });
            }
            (estimate, sigma) = filter_update(estimate, sigma, *measured, measurement_noise);
            states.push(State {
                estimate,
                sigma,
                updated: true,
            });
        }
        states
    }

    /// The update at a noisy pose reading with the covariance `measurement_noise` of its error
    /// on the right: the innovation is the log of the relative motor, the gain a ratio of
    /// covariance maps, and the correction is exponentiated.
    pub fn filter_update(
        estimate: M,
        sigma: Covariance,
        reading: M,
        measurement_noise: Covariance,
    ) -> (M, Covariance) {
        let innovation = (estimate.inverse() * reading).log().gp(2.0);
        let gain = sigma.of((sigma + measurement_noise).inverse());
        let correction = gain.of(innovation).gp(0.5).exp();
        (estimate * correction, sigma - gain.of(sigma))
    }

    /// How the estimated position moves with a body-frame twist of the pose, and the readout of
    /// the twist that a line reading the position's motion makes: the motion's adjugate. The
    /// lines are extrinsic, as `Line::new` makes them: the moved point is intrinsic, so their
    /// pairing with it is of the twist readouts' (forques) orientation.
    fn shift_and_readout(estimate: M) -> (Point<(Twist,)>, Forque<(Line,)>) {
        let here = estimate >> Point::origin();
        let shift = Twist::slot().commutator(here).of(estimate >> Twist::slot());
        (shift, shift.adjugate())
    }

    /// The form of position readouts at the estimate: a readout of position along a line `l`,
    /// `l & shift(δ)`, is a readout of the twist; the covariance of those readouts is a form on
    /// lines.
    pub fn position_form(estimate: M, sigma: Covariance) -> Scalar<(Line, Line)> {
        let (_, readout) = shift_and_readout(estimate);
        readout & sigma.of(readout)
    }

    /// A quadric on points, as the polar map `Line <- Point`.
    pub type Quadric = Line<(Point,)>;

    /// numga's `position_ellipsoid`: the quadric that vanishes `sigmas` standard deviations out
    /// from the estimated position. The covariance pushed forward through the position's motion
    /// adds to the position's own dyad, its second moment; the moment's inverse, paired twice
    /// with a point of unit weight, is one plus the squared number of deviations to it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn position_ellipsoid(estimate: M, sigma: Covariance, sigmas: f64) -> Quadric {
        let here = estimate >> Point::origin();
        let (shift, readout) = shift_and_readout(estimate);
        let moment = here * (Line::slot() & here) + shift.of(sigma.of(readout));
        let w = Line::infinity();
        moment.inverse() - (w * (w & Point::slot())).gp(1.0 + sigmas * sigmas)
    }

    /// The estimated position and its principal variances and axes (unit vectors), ascending.
    /// The offset of a readout line has no variance, so the form is read on the lines through
    /// the origin (VGA2D's vectors), where the line metric is the Euclidean one.
    pub fn position_ellipse(
        estimate: M,
        sigma: Covariance,
    ) -> (Point, [f64; 2], [vga2d::Vector; 2]) {
        let through: Line<(vga2d::Vector,)> = Line::from(vga2d::Vector::slot());
        let form = position_form(estimate, sigma)
            .of(through)
            .at::<1>()
            .of(through);
        let (variances, axes) = form.eigh(Scalar::identity());
        (estimate >> Point::origin(), variances, axes)
    }

    /// The 2σ position ellipse of a state, as a ring of `n` points: the unit circle, turned out
    /// step by step, through the map that stretches each axis to twice its deviation (a sum of
    /// dyads), about the estimate.
    pub fn ellipse(state: &State, n: usize) -> Vec<Point> {
        let (centre, variances, axes) = position_ellipse(state.estimate, state.sigma);
        gax_numga_examples::plot::ellipse(centre, variances, axes, n)
    }

    /// Body-frame noise: isotropic translation, and rotation about the body origin.
    pub fn body_covariance(translation_std: f64, rotation_std: f64) -> Covariance {
        let dyad = |b: Twist| b * (b & Readout::slot());
        let unit = |e20, e01, e12| Twist::from_coeffs([e20, e01, e12]);
        (dyad(unit(1.0, 0.0, 0.0)) + dyad(unit(0.0, 1.0, 0.0)))
            .gp(translation_std * translation_std)
            + dyad(unit(0.0, 0.0, 1.0)).gp(rotation_std * rotation_std)
    }

    /// One bivector drawn from a covariance: readouts orthonormal in the covariance's own form
    /// carry independent unit normal draws, and the twists they select have covariance `cov`.
    pub fn twist_sample(cov: Covariance, rng: &mut Rng) -> Twist {
        let readouts = Readout::slot() & cov;
        let (_, lines) = readouts.eigh(readouts);
        lines.iter().map(|l| cov.of(*l).gp(rng.normal())).sum()
    }

    /// Simulate noisy motion and a pose measurement after each group of increments: the true
    /// and dead-reckoned poses at every step, and the measurements.
    pub fn simulate_motion(
        initial: M,
        increments: &[Vec<Twist>],
        motion_noise: Covariance,
        measurement_noise: Covariance,
        rng: &mut Rng,
    ) -> (Vec<M>, Vec<M>, Vec<M>) {
        let (mut truth, mut dead) = (initial, initial);
        let (mut true_path, mut dead_path, mut measurements) = (vec![], vec![], vec![]);
        for group in increments {
            for inc in group {
                truth = truth * (*inc + twist_sample(motion_noise, rng)).gp(0.5).exp();
                dead = dead * inc.gp(0.5).exp();
                true_path.push(truth);
                dead_path.push(dead);
            }
            measurements.push(truth * twist_sample(measurement_noise, rng).gp(0.5).exp());
        }
        (true_path, dead_path, measurements)
    }

    pub const DT: f64 = 0.1;
    pub const READINGS: usize = 12;
    pub const STEPS_PER_READING: usize = 25;

    /// The tracking scene.
    pub struct Tracking {
        pub truth: Vec<M>,
        pub dead: Vec<M>,
        pub measurements: Vec<M>,
        pub states: Vec<State>,
    }

    impl Tracking {
        /// The states after each reading.
        pub fn updates(&self) -> Vec<State> {
            self.states.iter().copied().filter(|s| s.updated).collect()
        }
        /// The position errors at the readings, dead reckoning and filtered: the distance
        /// between two unit points is the norm of the line joining them.
        pub fn errors(&self) -> (Vec<f64>, Vec<f64>) {
            let at = |k: usize| (k + 1) * STEPS_PER_READING - 1;
            let ups = self.updates();
            (0..READINGS)
                .map(|k| {
                    let t = self.truth[at(k)] >> Point::origin();
                    (
                        (t & (self.dead[at(k)] >> Point::origin())).norm(),
                        (t & (ups[k].estimate >> Point::origin())).norm(),
                    )
                })
                .unzip()
        }
    }

    /// The seed of the scene's noise.
    pub const SEED: u64 = 1;

    /// Drive at 1 m/s along the body's x axis while the turn rate wanders, so that the path
    /// meanders; read the pose every 25 steps. The noise is drawn from `seed`.
    pub fn tracking(seed: u64) -> Tracking {
        let mut rng = rng(seed);
        let increments: Vec<Vec<Twist>> = (0..READINGS)
            .map(|r| {
                (0..STEPS_PER_READING)
                    .map(|s| {
                        let k = (r * STEPS_PER_READING + s) as f64;
                        let turn = 0.9 * wave(0.2 * k * DT);
                        // The twist whose half exponential is the step.
                        (Twist::translation(Point::direction(1.0, 0.0))
                            + Twist::rotation(Point::origin(), turn))
                        .gp(2.0 * DT)
                    })
                    .collect()
            })
            .collect();
        // The noise of a step grows with the root of its duration, as a random walk's.
        #[allow(clippy::disallowed_methods)] // a random walk's deviation, not geometry
        let motion_noise = body_covariance(0.05 * DT.sqrt(), 0.12 * DT.sqrt());
        let measurement_noise = body_covariance(0.3, 0.1);
        let initial = M::identity();
        let (truth, dead, measurements) = simulate_motion(
            initial,
            &increments,
            motion_noise,
            measurement_noise,
            &mut rng,
        );
        let steps: Vec<Vec<M>> = increments
            .iter()
            .map(|g| g.iter().map(|b| b.gp(0.5).exp()).collect())
            .collect();
        let states = kalman_filter(
            initial,
            body_covariance(0.0, 0.0),
            &steps,
            &measurements,
            motion_noise,
            measurement_noise,
        );
        Tracking {
            truth,
            dead,
            measurements,
            states,
        }
    }
}

use kalman::*;

const SECONDS: f32 = 12.0;

/// The paths over the first `shown` steps: the truth, dead reckoning, the pose readings and
/// the filtered estimate with its 2 sigma ellipses at the readings and its live one now.
fn draw_paths(c: &mut Canvas, rect: Rect, scene: &Tracking, shown: usize) {
    let path = |ms: &[M]| -> Vec<Point> { ms.iter().map(|m| *m >> Point::origin()).collect() };
    let (truth, dead) = (path(&scene.truth), path(&scene.dead));
    let filtered: Vec<Point> = scene
        .states
        .iter()
        .map(|s| s.estimate >> Point::origin())
        .collect();
    // The axes hold every path at every time.
    let every = truth.iter().chain(&dead).chain(&filtered).copied();
    let ax = Axes::fitting(rect, every, 1.12);
    ax.frame(c, "PATHS AND 2 SIGMA ELLIPSES", "", "");
    // The states up to the cursor: a prediction per step, plus an update at each reading.
    let readings_seen = shown / STEPS_PER_READING;
    let states_seen = shown + readings_seen;
    for s in scene.states[..states_seen].iter().filter(|s| s.updated) {
        ax.polyline(c, &ellipse(s, 40), 1.0, palette::SKY.faded(0.6));
    }
    ax.polyline(c, &dead[..shown], 1.3, palette::RED.faded(0.9));
    ax.polyline(c, &truth[..shown], 2.0, palette::INK);
    ax.polyline(c, &filtered[..states_seen], 1.3, palette::SKY);
    let measured = path(&scene.measurements[..readings_seen]);
    ax.scatter(c, &measured, Marker::Cross, 8.0, palette::GREEN.faded(0.8));
    // The live ellipse at the cursor.
    let now = &scene.states[states_seen - 1];
    ax.polyline(c, &ellipse(now, 40), 2.0, palette::YELLOW);
    let here = filtered[states_seen - 1];
    ax.scatter(c, &[here], Marker::Dot, 7.0, palette::YELLOW);
    ax.legend(
        c,
        &[
            ("TRUTH", palette::INK),
            ("DEAD RECKONING", palette::RED),
            ("FILTERED", palette::SKY),
            ("POSE READINGS", palette::GREEN),
        ],
    );
}

/// The errors at the readings so far: dead reckoning's and the filter's, with the filter's own
/// 2 sigma, and a cursor at the step shown.
fn draw_errors(c: &mut Canvas, rect: Rect, scene: &Tracking, shown: usize) {
    let readings_seen = shown / STEPS_PER_READING;
    let (dead_err, filt_err) = scene.errors();
    let updates = scene.updates();
    // Twice the deviation along the ellipse's major axis, the root of its variance.
    #[allow(clippy::disallowed_methods)] // a standard deviation from a variance
    let sigma2: Vec<f32> = updates
        .iter()
        .map(|s| 2.0 * position_ellipse(s.estimate, s.sigma).1[1].sqrt() as f32)
        .collect();
    let times: Vec<f32> = (1..=READINGS)
        .map(|k| (k * STEPS_PER_READING) as f32 * DT as f32)
        .collect();
    let top = dead_err.iter().fold(0.0f64, |m, v| m.max(*v)) as f32 * 1.1;
    let ex = Axes::new(rect, [0.0, times[READINGS - 1] + 1.0], [0.0, top]);
    ex.frame(c, "ERROR AT THE READINGS", "TIME", "");
    // The chart's points: (time, error).
    let series = |v: &[f64]| -> Vec<Point2> {
        times
            .iter()
            .zip(v)
            .take(readings_seen)
            .map(|(t, e)| Point2::xy(*t, *e as f32))
            .collect()
    };
    let (d, f) = (series(&dead_err), series(&filt_err));
    let s2: Vec<Point2> = times
        .iter()
        .zip(&sigma2)
        .take(readings_seen)
        .map(|(t, e)| Point2::xy(*t, *e))
        .collect();
    let own = palette::SKY.mix_light(palette::INK, 0.4);
    ex.polyline(c, &d, 1.5, palette::RED);
    ex.scatter(c, &d, Marker::Dot, 5.0, palette::RED);
    ex.polyline(c, &f, 1.5, palette::SKY);
    ex.scatter(c, &f, Marker::Dot, 5.0, palette::SKY);
    ex.dashed(c, &s2, 1.2, 4.0, own);
    let now_t = shown as f32 * DT as f32;
    let cursor = [Point2::xy(now_t, 0.0), Point2::xy(now_t, top)];
    ex.line(c, cursor[0], cursor[1], 1.0, palette::GRID);
    ex.legend(
        c,
        &[
            ("DEAD RECKONING", palette::RED),
            ("FILTERED", palette::SKY),
            ("FILTER'S OWN 2 SIGMA", own),
        ],
    );
}

fn draw(c: &mut Canvas, t: f32) {
    backdrop(c);
    let screen = c.rect();
    // A column of the screen by fractions of its width, inset for the frame's labels: the
    // paths on the left, the errors on the right.
    let (w, h) = (screen.width(), screen.height());
    let column =
        |x0: f32, x1: f32| Rect::new(x0 * w, 0.0, x1 * w, h).inset(50.0, 104.0, 16.0, 46.0);
    let scene = tracking(SEED);
    let n = scene.truth.len();
    // The cursor runs over the drive in the first 85% of the loop, then holds.
    let shown = (((t / SECONDS) / 0.85).min(1.0) * n as f32).ceil().max(1.0) as usize;
    draw_paths(c, column(0.0, 0.58), &scene, shown);
    draw_errors(c, column(0.58, 1.0), &scene, shown);
    caption(
        c,
        "KALMAN FILTER ON MOTORS: COVARIANCE, LINE TO TWIST",
        "PREDICT BY CONJUGATING THE MAP, UPDATE BY ITS INVERSE (PGA2D)",
    );
}

fn main() {
    run(Anim::new("kalman", SECONDS).size(960, 540), draw);
}

#[cfg(test)]
mod tests {
    use super::kalman::*;
    use gax::ApproxEq;

    /// How far a covariance may be from symmetric: numga's 1e-14 until `6e6dbaa4`, 1e-13
    /// since; the port keeps the tighter (it misses by 5.6e-17 over the scenario's states).
    const SYMMETRY: f64 = 1e-14;
    use gax::pga2d::Point;
    use gax_numga_examples::testing::larger;

    /// Sparse noisy pose readings keep the filtered path far closer to the truth than the
    /// dead-reckoned one (numga's bound of a quarter, in its tests until `6e6dbaa4` and in its
    /// scenario since), and closer than the readings themselves. Pooled over a number of
    /// draws, as the dead reckoning's drift varies much from one draw to the next.
    #[test]
    fn filter_beats_dead_reckoning_and_the_readings() {
        let (mut dead, mut filtered, mut read) = (0.0, 0.0, 0.0);
        for seed in 0..16 {
            let scene = tracking(seed);
            let (d, f) = scene.errors();
            dead += d.iter().sum::<f64>();
            filtered += f.iter().sum::<f64>();
            for (k, m) in scene.measurements.iter().enumerate() {
                let truth = scene.truth[(k + 1) * STEPS_PER_READING - 1] >> Point::origin();
                read += (truth & (*m >> Point::origin())).norm();
            }
        }
        assert!(filtered < 0.25 * dead, "{filtered} vs {dead}");
        assert!(filtered < read, "{filtered} vs {read}");
    }

    /// numga's test: prediction sandwiches the covariance through each step and the update
    /// subtracts a symmetric gain term, so the covariance stays symmetric as a form on
    /// readouts. Three steps and one reading, numga's (its twists `xy turn - wx` are gax's
    /// coefficients `[0, -1, turn]`).
    #[test]
    fn covariance_stays_symmetric() {
        let symmetric = |sigma: Covariance| {
            let form = Readout::slot() & sigma;
            form.max_abs_diff(&form.swap())
        };
        let twist = |turn: f64| gax::pga2d::Twist::from_coeffs([0.0, -1.0, turn]);
        let noise = body_covariance(0.1, 0.2);
        let (mut estimate, mut sigma) = (M::identity(), noise);
        for turn in [0.3, -0.2, 0.5] {
            let step = twist(turn).gp(0.05).exp();
            estimate = estimate * step;
            sigma = (step << sigma.of(step >> Readout::slot())) + noise;
            assert!(symmetric(sigma) < SYMMETRY, "{:e}", symmetric(sigma));
        }
        let reading = twist(0.2).gp(0.5).exp();
        let (_, sigma) = filter_update(estimate, sigma, reading, body_covariance(0.3, 0.1));
        assert!(symmetric(sigma) < SYMMETRY, "{:e}", symmetric(sigma));
    }

    /// The covariance is symmetric as a form on readouts, and stays so through the scenario's
    /// predictions and updates; the position form vanishes on the readout line's offset, which
    /// is why the ellipse may be read on the lines through the origin.
    #[test]
    fn covariances_stay_symmetric_and_offsets_carry_no_variance() {
        let scene = tracking(SEED);
        for s in &scene.states {
            let form = Readout::slot() & s.sigma;
            assert!(form.max_abs_diff(&form.swap()) < SYMMETRY, "{form:?}");
            let offset = gax::pga2d::Line::infinity();
            let p = position_form(s.estimate, s.sigma).of(offset);
            assert!(p.max_abs_diff(&gax::pga2d::Scalar::zero()) < 1e-12);
            let (_, values, _) = position_ellipse(s.estimate, s.sigma);
            assert!(values[0] >= -1e-12 && values[0] <= values[1]);
        }
    }

    /// The drawn ellipse reaches across each line through the estimate as far as twice the
    /// deviation of the position's reading by that line (its support function).
    #[test]
    fn the_ellipse_is_two_sigma_along_every_line() {
        let scene = tracking(SEED);
        for s in scene.states.iter().step_by(37) {
            let ring = ellipse(s, 720);
            let here = s.estimate >> Point::origin();
            let form = position_form(s.estimate, s.sigma);
            for k in 0..12 {
                let turn = gax::pga2d::Motor::rotation(here, 0.5 * k as f64);
                // A unit line through the estimate, the line `x = 0` carried there and turned
                // (the form reads no offset).
                let [x, y] = here.to_euclidean();
                let carried = gax::pga2d::Motor::translation(gax::pga2d::Point::direction(x, y))
                    >> gax::pga2d::Line::new(1.0, 0.0, 0.0);
                let line = turn >> carried;
                let reach = ring
                    .iter()
                    .fold(0.0f64, |m, p| larger(m, (line & *p).s().abs()));
                #[allow(clippy::disallowed_methods)] // a standard deviation from a variance
                let sigma = form.of(line).of(line).s().sqrt();
                assert!(
                    (reach - 2.0 * sigma).abs() < 1e-4 * sigma,
                    "{reach} {sigma}"
                );
            }
        }
    }

    /// The drawn ring lies on numga's quadric: `position_ellipsoid` at two deviations
    /// vanishes on the ellipse drawn from the principal variances and axes, where its two
    /// terms are each five (one plus the squared deviations); they cancel within 5.8e-13.
    #[test]
    fn the_drawn_ellipse_lies_on_the_position_ellipsoid() {
        let scene = tracking(SEED);
        for s in scene.states.iter().step_by(37) {
            let quadric = position_ellipsoid(s.estimate, s.sigma, 2.0);
            for p in ellipse(s, 60) {
                let level = (quadric.of(p) & p).s();
                assert!(level.abs() < 1e-10, "{level}");
            }
        }
    }

    /// A covariance built from noise levels reads them back: the translation readouts (lines
    /// through the origin, offset 0) have the translation variance and the rotation readout the
    /// rotation variance.
    #[test]
    fn covariance_reads_back_its_variances() {
        let cov = body_covariance(0.3, 0.1);
        let form = Readout::slot() & cov;
        let along = |e1, e2, e0| {
            let l = Readout::from_coeffs([e1, e2, e0]);
            form.of(l).of(l).s()
        };
        assert!((along(1.0, 0.0, 0.0) - 0.09).abs() < 1e-12);
        assert!((along(0.0, 1.0, 0.0) - 0.09).abs() < 1e-12);
        assert!((along(0.0, 0.0, 1.0) - 0.01).abs() < 1e-12);
        // At the start the position ellipse is a circle of the translation variance.
        let start = M::identity();
        let (here, values, _) = position_ellipse(start, cov);
        assert!(here.to_euclidean().iter().all(|v| v.abs() < 1e-12));
        assert!(
            values.iter().all(|v| (v - 0.09).abs() < 1e-12),
            "{values:?}"
        );
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws(super::draw, 0.5);
    }
}
