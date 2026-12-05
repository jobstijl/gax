//! numga's `estimation/odometry`: the most likely poses of a robot's lap, and how uncertain each
//! one is (pose-graph SLAM). The robot reads, at every stop, how far it moved since the last one;
//! back at the start it recognises it and reads one more relative pose, closing the loop.
//!
//! A small error of a pose is a twist on its right, `pose * (twist / 2).exp()`, and its
//! uncertainty a covariance, `Covariance = Twist <- Forque`, whose inverse, the information, is a
//! quadric on twists. A reading's mismatch is the twist from what was read to the relative pose
//! of the two poses it links, twice the logarithm of their quotient. How the mismatches change
//! with the poses' errors is their Jacobian, a sparse field map with a cell `Twist <- Twist`
//! from each pose a mismatch reads. The mismatches pull on the poses through its adjugate (the
//! gradient), the pull of what a correction measures is the curvature, applied but never
//! assembled; conjugate gradients solve it and Gauss-Newton moves the poses. Each pose's own
//! uncertainty is the solve of the pull of every unit error a reading or an anchor allows.
//!
//! The Jacobian is taken by `gax::field::jacobian_of_terms`: each mismatch is evaluated once on
//! jets along the errors of its tail and its head, so nothing is linearized by hand. numga
//! writes it out, and leaves the logarithm's derivative out of it: a reading measures the twist
//! at its head minus the twist at its tail carried there, `relative << twist`, which is exact
//! only where the mismatch vanishes. The port keeps numga's as `Jacobian::Truncated`, for its
//! tests: with it the three full steps reproduce numga's own iterates on numga's own graphs
//! (fixture `numga_odometry.txt`) within 3e-13. The run uses the exact one, because its steps
//! end where the objective's own gradient vanishes; numga's end 9e-4 of a standard deviation
//! from there on the planar lap and 3e-4 on the spatial one, where the gradient's
//! covariance-weighted square is 3e-15 and 1.4e-14 of dead reckoning's (within numga's bound of
//! 1e-12, and nothing in the picture moves). The exact one costs little: both converge at the
//! same rate (the weighted square falls about ten thousandfold a step, since mismatches remain
//! at the optimum; one step meets numga's bound and seven reach rounding with either), and a
//! full step takes 223 µs against 214 µs on the planar lap (111 unknowns; the linearization is
//! 13.5 µs against 5.5 µs, the rest conjugate gradients) and 74 µs against 60 µs in space.
//!
//! The core is written once, as a macro instantiated for PGA2D and for PGA3D (numga instantiates
//! one module per algebra). The animation closes the lap a fifth of the way at a time: in the
//! plane on the left with each pose's 2σ ellipse, and a short lap in space on the right.

use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::signal::smoothstep;
use gax_numga_examples::{
    Align, Anim, Axes, Camera, Canvas, Lens, Marker, Point2, Rect, Scene3, backdrop, caption,
    palette, run_with,
};

/// How far a step reading and the closing reading are trusted, how well the first pose is known,
/// and how vaguely the others are known before any reading, as translation and rotation standard
/// deviations.
const READING: (f64, f64) = (0.03, 0.01);
const CLOSING: (f64, f64) = (0.001, 0.0003);
const KNOWN: (f64, f64) = (0.01, 0.01);
const VAGUE: (f64, f64) = (100.0, 30.0);

/// The odometry core over one algebra: `gax::$ga`'s `Motor`, `Twist` and `Forque` (numga's
/// `Line`, the antibivector that reads a twist). Everything else is the same text for the plane
/// and for space.
macro_rules! odometry_core {
    ($ga:ident) => {
        use super::{CLOSING, Draw, KNOWN, READING, VAGUE, rng};
        use gax::field::{Field, SparseMap, jacobian_of_terms};
        use gax::$ga::{Forque, Motor, Twist};
        use gax::{ApproxEq, Kind, Real, Unit};
        use gax_numga_examples::testing::larger;

        pub type M = Unit<Motor>;
        pub type Tw = Twist;
        pub type Fq = Forque;
        /// A twist's uncertainty: `Twist <- Forque`.
        pub type Covariance = Twist<(Forque,)>;
        /// Its inverse, a quadric on twists: `Forque <- Twist`.
        pub type Information = Forque<(Twist,)>;
        /// The number of a twist's coefficients: 3 in the plane, 6 in space.
        pub const SIZE: usize = <Twist as Kind>::N;

        /// The open twist and the open forque.
        pub fn twists() -> Twist<(Twist,)> {
            Tw::slot()
        }
        pub fn forques() -> Forque<(Forque,)> {
            Fq::slot()
        }

        /// The basis twist `i`.
        pub fn basis(i: usize) -> Tw {
            Tw::from_coeffs(<Twist as Kind>::arr_from_fn(
                |k| if k == i { 1.0 } else { 0.0 },
            ))
        }

        /// The pose after a small error on its right. Generic over the coefficients, as
        /// `mismatch` is, so that jets carry a mismatch's derivative by the errors.
        pub fn nudged<T: Real>(
            pose: Unit<Motor<(), T>>,
            twist: Twist<(), T>,
        ) -> Unit<Motor<(), T>> {
            pose * twist.gp(T::from_f64(0.5)).exp()
        }

        /// A pose or a reading, a constant, among the coefficients of a derivative.
        fn constant<T: Real>(motor: M) -> Unit<Motor<(), T>> {
            Unit::new_unchecked(motor.into_inner().map_coefs(T::from_f64))
        }

        // --- problem ------------------------------------------------------------------------

        /// How far a relative motor is from what was read: a twist on the right of the reading.
        pub fn mismatch<T: Real>(
            reading: Unit<Motor<(), T>>,
            relative: Unit<Motor<(), T>>,
        ) -> Twist<(), T> {
            let r = (reading.inverse() * relative).log();
            r.gp(T::from_f64(2.0))
        }

        /// The covariance of a reading with isotropic translation noise and rotation noise
        /// about its head: a basis twist turns if its blade has no `e0`, and slides if it has.
        pub fn body_covariance(translation_std: f64, rotation_std: f64) -> Covariance {
            (0..SIZE)
                .map(|i| {
                    let turning = !<Twist as Kind>::BLADES[i].contains('0');
                    let std = if turning {
                        rotation_std
                    } else {
                        translation_std
                    };
                    basis(i) * (basis(i) & forques()) * (std * std)
                })
                .sum()
        }

        /// Twists whose outer products sum to an uncertainty: its images of lines orthonormal
        /// in its own form.
        pub fn covariance_modes(uncertainty: Covariance) -> Vec<Tw> {
            let spread = forques() & uncertainty;
            let (_, lines) = spread.eigh(spread);
            lines.as_ref().iter().map(|l| uncertainty.of(*l)).collect()
        }

        /// How the mismatches' derivative by the poses' errors is taken.
        #[derive(Clone, Copy, PartialEq, Debug)]
        pub enum Jacobian {
            /// By `gax::field::jacobian_of_terms`: each mismatch on jets along the errors of
            /// the poses it reads, the logarithm's derivative included.
            Exact,
            /// numga's, written out: a reading measures the error at its head less the error
            /// at its tail carried there, an anchor the error itself. It leaves the
            /// logarithm's derivative out, which is the identity where the mismatch vanishes.
            #[cfg_attr(not(test), allow(dead_code))]
            Truncated,
        }

        /// The readings and their covariances and the poses they link (a reading reads its
        /// head from its tail: `edges[k]` is its tail and its head), and every pose's anchor
        /// and prior.
        #[derive(Clone)]
        pub struct Problem {
            pub readings: Vec<M>,
            pub noises: Vec<Covariance>,
            pub weights: Vec<Information>,
            pub edges: Vec<[usize; 2]>,
            pub anchors: Vec<M>,
            pub priors: Vec<Covariance>,
            pub anchor_weights: Vec<Information>,
            pub jacobian: Jacobian,
        }

        /// The mismatches at some poses and how they change with a small error of each pose:
        /// the residuals of the readings and of the anchors, their Jacobians (field maps with
        /// a cell `Twist <- Twist` from each pose a residual reads), and the pull of a
        /// mismatch on the poses, its weight carried back by the Jacobian's adjugate (cells
        /// `Forque <- Twist` from each residual to the poses it reads).
        pub struct Linearization {
            pub at_readings: Field<Tw>,
            pub at_anchors: Field<Tw>,
            pub by_readings: SparseMap<Twist<(Twist,)>>,
            pub by_anchors: SparseMap<Twist<(Twist,)>>,
            pub pull_of_readings: SparseMap<Information>,
            pub pull_of_anchors: SparseMap<Information>,
        }

        /// The pull of a residual on the poses it reads: its weight, then the adjugate of the
        /// Jacobian's cell.
        fn pull(
            jacobian: &SparseMap<Twist<(Twist,)>>,
            weights: &[Information],
        ) -> SparseMap<Information> {
            let (residuals, poses) = jacobian.shape();
            let cells = jacobian.couplings();
            SparseMap::from_triples(
                cells.map(|(r, pose, cell)| (pose, r, cell.adjugate().of(weights[r]))),
                (poses, residuals),
            )
        }

        impl Problem {
            /// The same problem with only the first `count` readings (the tests use it in
            /// space only).
            #[allow(dead_code)]
            pub fn first(&self, count: usize) -> Problem {
                Problem {
                    readings: self.readings[..count].to_vec(),
                    noises: self.noises[..count].to_vec(),
                    weights: self.weights[..count].to_vec(),
                    edges: self.edges[..count].to_vec(),
                    ..self.clone()
                }
            }

            /// Each reading's head, from its tail.
            pub fn relative(&self, poses: &[M]) -> Vec<M> {
                (self.edges.iter())
                    .map(|[tail, head]| poses[*tail].inverse() * poses[*head])
                    .collect()
            }

            /// The mismatches at the poses with their derivatives by a small error on the
            /// right of every pose, taken as `self.jacobian` says.
            pub fn linearization(&self, poses: &[M]) -> Linearization {
                let (at_readings, by_readings, at_anchors, by_anchors) = match self.jacobian {
                    Jacobian::Exact => {
                        // The errors are the unknowns, a field of twists, zero at the poses.
                        let errors = Field::<Tw>::zeros(poses.len());
                        let (at_readings, by_readings) = jacobian_of_terms(
                            &self.edges,
                            |k, [tail, head]| {
                                let [from, to] = self.edges[k];
                                let seen = nudged(constant(poses[from]), tail).inverse()
                                    * nudged(constant(poses[to]), head);
                                mismatch(constant(self.readings[k]), seen)
                            },
                            &errors,
                        );
                        let sites: Vec<[usize; 1]> = (0..poses.len()).map(|i| [i]).collect();
                        let (at_anchors, by_anchors) = jacobian_of_terms(
                            &sites,
                            |i, [error]| {
                                mismatch(
                                    constant(self.anchors[i]),
                                    nudged(constant(poses[i]), error),
                                )
                            },
                            &errors,
                        );
                        (at_readings, by_readings, at_anchors, by_anchors)
                    }
                    Jacobian::Truncated => {
                        let relative = self.relative(poses);
                        let at_readings = Field::from_fn(relative.len(), |k| {
                            mismatch(self.readings[k], relative[k])
                        });
                        let by_readings =
                            SparseMap::from_columns(&self.edges, poses.len(), |k, end| {
                                if end == 0 {
                                    -(relative[k] << twists())
                                } else {
                                    twists()
                                }
                            });
                        let at_anchors =
                            Field::from_fn(poses.len(), |i| mismatch(self.anchors[i], poses[i]));
                        let by_anchors =
                            SparseMap::from_diagonal(&Field::from_fn(poses.len(), |_| twists()));
                        (at_readings, by_readings, at_anchors, by_anchors)
                    }
                };
                Linearization {
                    pull_of_readings: pull(&by_readings, &self.weights),
                    pull_of_anchors: pull(&by_anchors, &self.anchor_weights),
                    at_readings,
                    at_anchors,
                    by_readings,
                    by_anchors,
                }
            }

            /// The gradient of half the squared mismatches of every reading and of every pose
            /// from its anchor, each measured by its covariance: their pull.
            pub fn objective_gradient(&self, poses: &[M]) -> Field<Fq> {
                let at = self.linearization(poses);
                at.pose_forques(&at.at_readings, &at.at_anchors)
            }

            /// One damped Gauss-Newton step: solve the information at the poses for the
            /// correction the gradient asks for, and move by the damping's share of it.
            pub fn gauss_newton_step(&self, poses: &[M], damping: f64) -> Vec<M> {
                let at = self.linearization(poses);
                let descent = -at.pose_forques(&at.at_readings, &at.at_anchors);
                let correction = self.conjugate_gradients(&at, &descent);
                (poses.iter().zip(correction.iter()))
                    .map(|(p, c)| nudged(*p, c.gp(damping)))
                    .collect()
            }

            /// How sharply the objective curves as each pose moves alone: over the residuals
            /// that read it, their weights met through the Jacobian's cell and carried back
            /// by its adjugate (an anchor's weight, every reading's at its head, and the
            /// weight carried back to its tail).
            pub fn diagonal_information(&self, at: &Linearization) -> Vec<Information> {
                let mut alone = vec![Forque::zero(); at.by_anchors.shape().1];
                for (jacobian, weights) in [
                    (&at.by_readings, &self.weights),
                    (&at.by_anchors, &self.anchor_weights),
                ] {
                    for (residual, pose, cell) in jacobian.couplings() {
                        alone[pose] += cell.adjugate().of(weights[residual].of(cell));
                    }
                }
                alone
            }

            /// The correction the information sends to the given pull, by conjugate gradients
            /// preconditioned by each pose's curvature alone; exact after as many steps as
            /// there are unknowns. Stops early only if the residual vanishes exactly.
            pub fn conjugate_gradients(&self, at: &Linearization, right: &Field<Fq>) -> Field<Tw> {
                let alone = self.diagonal_information(at);
                let pair = |a: &Field<Fq>, b: &Field<Tw>| -> f64 {
                    a.iter().zip(b.iter()).map(|(f, t)| (f & t).s()).sum()
                };
                let solve = |r: &Field<Fq>| -> Field<Tw> {
                    Field::from_fn(r.len(), |i| alone[i].solve(r.site(i)))
                };
                let mut correction = Field::<Tw>::zeros(right.len());
                let mut residual = right.clone();
                let mut direction = solve(&residual);
                let mut aligned = pair(&residual, &direction);
                for _ in 0..SIZE * right.len() {
                    let pushed = at.information_product(&direction);
                    let curv = pair(&pushed, &direction);
                    if aligned == 0.0 || curv == 0.0 {
                        break;
                    }
                    let step = aligned / curv;
                    correction = correction + &direction * step;
                    residual = residual - &pushed * step;
                    let preconditioned = solve(&residual);
                    let realigned = pair(&residual, &preconditioned);
                    direction = preconditioned + direction * (realigned / aligned);
                    aligned = realigned;
                }
                correction
            }

            /// Each pose's uncertainty under dead reckoning, along the readings from each pose
            /// to the next: the first pose's prior and each reading's noise entering at the
            /// pose it reaches, summed in the world frame, and read at every pose.
            pub fn dead_reckoning_covariances(&self, poses: &[M]) -> Vec<Covariance> {
                let mut summed = Twist::zero();
                let mut out = Vec::new();
                for (i, p) in poses.iter().enumerate() {
                    let entering = if i == 0 {
                        self.priors[0]
                    } else {
                        self.noises[i - 1]
                    };
                    summed += *p >> entering.of(*p << forques());
                    out.push(*p << summed.of(*p >> forques()));
                }
                out
            }

            /// Each pose's own uncertainty: the correction the pull of every unit error a
            /// reading or an anchor allows asks for, the outer products summed at each pose.
            /// The unit errors are solved for independently, on all cores.
            pub fn marginal_covariances(&self, poses: &[M]) -> Vec<Covariance> {
                let at = self.linearization(poses);
                let (readings, count) = (self.readings.len(), poses.len());
                let sites: Vec<(usize, Tw)> = self
                    .noises
                    .iter()
                    .chain(&self.priors)
                    .enumerate()
                    .flat_map(|(s, c)| covariance_modes(*c).into_iter().map(move |m| (s, m)))
                    .collect();
                let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
                let parts: Vec<_> = sites.chunks(sites.len().div_ceil(threads).max(1)).collect();
                let partial = gax_numga_examples::par_map(&parts, |part| {
                    let mut sum = vec![Twist::zero(); count];
                    for (site, mode) in *part {
                        let mut at_readings = Field::<Tw>::zeros(readings);
                        let mut at_anchors = Field::<Tw>::zeros(count);
                        if *site < readings {
                            at_readings.sites_mut()[*site] = *mode;
                        } else {
                            at_anchors.sites_mut()[*site - readings] = *mode;
                        }
                        let right = at.pose_forques(&at_readings, &at_anchors);
                        let errors = self.conjugate_gradients(&at, &right);
                        for (s, e) in sum.iter_mut().zip(errors.iter()) {
                            *s += e * (e & forques());
                        }
                    }
                    sum
                });
                let mut total = vec![Twist::zero(); count];
                for part in partial {
                    for (t, p) in total.iter_mut().zip(part) {
                        *t += p;
                    }
                }
                total
            }
        }

        impl Linearization {
            /// What mismatches at the readings and at the anchors pull on every pose: each
            /// weighted by the inverse of its covariance and carried back to the poses it
            /// reads (with the truncated Jacobian: a reading's pull at its head, and carried
            /// to its tail with the opposite sign; an anchor's at its pose).
            pub fn pose_forques(
                &self,
                at_readings: &Field<Tw>,
                at_anchors: &Field<Tw>,
            ) -> Field<Fq> {
                self.pull_of_readings.of(at_readings) + self.pull_of_anchors.of(at_anchors)
            }

            /// The information applied to a correction of every pose: the pull of what the
            /// readings and the anchors measure of it. Applied, never assembled.
            pub fn information_product(&self, twists: &Field<Tw>) -> Field<Fq> {
                self.pose_forques(&self.by_readings.of(twists), &self.by_anchors.of(twists))
            }
        }

        /// The pose graph of a lap from its first pose and its readings, every step and then
        /// the last pose from the first: dead reckoning's poses, and the problem. The first
        /// pose is known, the others only vaguely, near where dead reckoning puts them.
        pub fn pose_graph(first: M, readings: Vec<M>) -> (Vec<M>, Problem) {
            let n = readings.len() - 1;
            let mut dead = vec![first];
            for k in 0..n {
                dead.push(dead[k] * readings[k]);
            }
            let noises = reading_noises(n);
            let mut priors = vec![body_covariance(KNOWN.0, KNOWN.1)];
            priors.extend(vec![body_covariance(VAGUE.0, VAGUE.1); n]);
            let problem = Problem {
                weights: noises.iter().map(|c| c.inverse()).collect(),
                anchor_weights: priors.iter().map(|c| c.inverse()).collect(),
                edges: (0..n).map(|k| [k, k + 1]).chain([[0, n]]).collect(),
                anchors: dead.clone(),
                readings,
                noises,
                priors,
                jacobian: Jacobian::Exact,
            };
            (dead, problem)
        }

        /// The covariances of a lap's `n` step readings and of its closing one.
        fn reading_noises(n: usize) -> Vec<Covariance> {
            let mut noises = vec![body_covariance(READING.0, READING.1); n];
            noises.push(body_covariance(CLOSING.0, CLOSING.1));
            noises
        }

        /// A lap along the true steps: the true and dead-reckoned poses, and the problem. Every
        /// step is read, then the last pose from the first, each with an error drawn from its
        /// covariance.
        pub fn lap_survey(steps: &[M], seed: u64) -> (Vec<M>, Vec<M>, Problem) {
            let n = steps.len();
            let mut rng = rng(seed);
            // Each step composes on the right, in the robot's own frame.
            let mut truth = vec![M::identity()];
            for s in steps {
                let last = *truth.last().expect("a pose");
                truth.push(last * *s);
            }
            let ends = (0..n).map(|k| [k, k + 1]).chain([[0, n]]);
            let readings: Vec<M> = (ends.zip(reading_noises(n)))
                .map(|([tail, head], noise)| {
                    let error: Tw = covariance_modes(noise)
                        .into_iter()
                        .map(|m| m.gp(rng.normal()))
                        .sum();
                    nudged(truth[tail].inverse() * truth[head], error)
                })
                .collect();
            let (dead, problem) = pose_graph(truth[0], readings);
            (truth, dead, problem)
        }

        /// A run of damped Gauss-Newton from dead reckoning with each pose's uncertainty along
        /// it: the poses of each step keep the rest of their error, so the rest's square of
        /// their uncertainty beyond what every reading allows there.
        pub struct Run {
            pub truth: Vec<M>,
            pub dead: Vec<M>,
            /// Dead reckoning's uncertainties (drawn for the plane).
            #[allow(dead_code)]
            pub reckoned: Vec<Covariance>,
            pub problem: Problem,
            /// The poses and their uncertainties: dead reckoning's, then after each step.
            pub iterates: Vec<(Vec<M>, Vec<Covariance>)>,
        }

        pub fn damped_closing_states(
            steps: &[M],
            damping: f64,
            iterations: usize,
            seed: u64,
        ) -> Run {
            let (truth, dead, problem) = lap_survey(steps, seed);
            let reckoned = problem.dead_reckoning_covariances(&dead);
            let mut iterates = vec![(dead.clone(), reckoned.clone())];
            for _ in 0..iterations {
                let (poses, uncertainty) = iterates.last().expect("a state");
                let poses = problem.gauss_newton_step(poses, damping);
                let posterior = problem.marginal_covariances(&poses);
                let keep = (1.0 - damping) * (1.0 - damping);
                let uncertainty = posterior
                    .iter()
                    .zip(uncertainty)
                    .map(|(p, u)| *p + (*u - *p).gp(keep))
                    .collect();
                iterates.push((poses, uncertainty));
            }
            Run {
                truth,
                dead,
                reckoned,
                problem,
                iterates,
            }
        }

        /// The largest coefficient of a field of forques (the drawing's note, in the plane).
        #[allow(dead_code)]
        pub fn max_abs(v: &Field<Fq>) -> f64 {
            v.iter()
                .map(|f| f.max_abs_diff(&Fq::zero()))
                .fold(0.0, larger)
        }

        /// The most likely poses given every reading, by full Gauss-Newton steps from dead
        /// reckoning; the last state's uncertainties are the marginals there.
        #[cfg_attr(not(test), allow(dead_code))]
        pub fn closed_lap_solution(steps: &[M], iterations: usize, seed: u64) -> Run {
            damped_closing_states(steps, 1.0, iterations, seed)
        }

        /// The size of a gradient in the measure of the poses' uncertainties: the largest, over
        /// the poses, of the pose's forque paired with the twist its covariance sends it to. A
        /// squared size, so a millionth of an amplitude is `1e-12` of it.
        #[cfg_attr(not(test), allow(dead_code))]
        pub fn weighted_square(uncertainty: &[Covariance], gradient: &Field<Fq>) -> f64 {
            (uncertainty.iter().zip(gradient.iter()))
                .map(|(u, g)| (u.of(g) & g).s())
                .fold(f64::NEG_INFINITY, larger)
        }

        /// The gradient's sizes at dead reckoning and at a run's last poses, both in the
        /// measure of the uncertainties at the last poses. The scenario's check since numga
        /// `6e6dbaa4`: at the most likely poses the second is below `1e-12` of the first
        /// (before, the gradient's largest coefficient below a millionth of dead reckoning's).
        #[cfg_attr(not(test), allow(dead_code))]
        pub fn endpoint_gradients(run: &Run) -> (f64, f64) {
            let (poses, uncertainty) = run.iterates.last().expect("a state");
            let at =
                |poses: &[M]| weighted_square(uncertainty, &run.problem.objective_gradient(poses));
            (at(&run.dead), at(poses))
        }

        /// The size of an uncertainty: its trace against the information of unit deviations
        /// (numga's `uncertainty(unit_info).trace(0, 1)`), the sum of its variances along the
        /// basis twists (the scenario reads it in the plane).
        #[allow(dead_code)]
        pub fn total_variance(uncertainty: Covariance) -> f64 {
            let unit_information = body_covariance(1.0, 1.0).inverse();
            uncertainty.of(unit_information).trace_at::<0>().s()
        }
    };
}

/// The lap in the plane, and its drawing.
mod plane {
    odometry_core!(pga2d);
    use gax::pga2d::{Line, Point};
    use gax_numga_examples::measure::roots;
    use gax_numga_examples::signal::phasor;

    /// A point of the plane.
    pub type P = Point;

    /// The steps of a lap in the plane.
    pub const STEPS: usize = 36;

    /// Where a pose carries the origin.
    pub fn position(pose: M) -> P {
        pose >> Point::origin()
    }

    /// A lap of 36 steps of 0.7 m, turning counterclockwise faster and slower twice a lap, and
    /// slipping sideways a little, one way and back twice a lap, which leaves the lap closed.
    /// Each step is a screw: the exponential of its twist, the sum of a translation and a
    /// rotation twist (numga's lap, mirrored to turn counterclockwise).
    pub fn planar_lap_steps(steps: usize) -> Vec<M> {
        (0..steps)
            .map(|k| {
                let phase = core::f64::consts::TAU * k as f64 / steps as f64;
                // Twice a lap: the phasor at twice the phase, its height for the turn and its
                // reach across for the slip.
                let twice = phasor(2.0 * phase);
                let turn = (1.0 + 0.4 * twice.e01()) * core::f64::consts::TAU / steps as f64;
                let slip = -0.1 * twice.e20();
                (Twist::translation(Point::direction(0.7, slip))
                    + Twist::rotation(Point::origin(), turn))
                .exp()
            })
            .collect()
    }

    /// How far out the ellipses lie, in standard deviations.
    pub const SIGMAS: f64 = 2.0;
    /// A quadric on points, as the polar map `Line <- Point`.
    pub type Quadric = Line<(Point,)>;

    /// The quadric `sigmas` standard deviations out within which a pose carries the origin. A
    /// twist moves the carried point by its commutator with it; reading that motion with a line
    /// is reading the twist with a forque, the motion's adjugate. So the twist's uncertainty
    /// gives the point's; its second moment's inverse, paired twice with a point of unit
    /// weight, is one plus the squared number of standard deviations to it.
    pub fn position_ellipsoid(pose: M, uncertainty: Covariance, sigmas: f64) -> Quadric {
        let here = position(pose);
        let shift = twists().commutator(here).of(pose >> twists());
        let readout = shift.adjugate();
        let moment = here * (Line::slot() & here) + shift.of(uncertainty.of(readout));
        let w = Line::infinity();
        moment.inverse() - (w * (w & Point::slot())).gp(1.0 + sigmas * sigmas)
    }

    /// The zero level of a quadric as a ring of points: along rays from its centre `here` (unit
    /// directions, turned round) the quadric is a quadratic in the distance, whose positive root
    /// (the centre lies inside, so the roots straddle it) lies on the ellipse.
    pub fn ring(quadric: Quadric, here: P, n: usize) -> Vec<P> {
        let value = |a: P, b: P| (quadric.of(a) & b).s();
        let h = here.unitized();
        let c = value(h, h);
        (0..=n)
            .map(|i| {
                let angle = core::f64::consts::TAU * i as f64 / n as f64;
                let d = Point::direction_from_angle(angle);
                let (a, b) = (value(d, d), 0.5 * (value(h, d) + value(d, h)));
                let s = roots(a, b, c).map_or(0.0, |(mid, half)| mid + half);
                h + d.gp(s)
            })
            .collect()
    }
}

/// The short lap in space.
mod space {
    odometry_core!(pga3d);
    use gax::pga3d::Point;
    use gax_numga_examples::signal::phasor;

    /// The steps of the lap in space.
    pub const STEPS: usize = 6;

    /// Where a pose carries the origin.
    pub fn position(pose: M) -> Point {
        pose >> Point::origin()
    }

    /// A turn of six steps of 0.7 m, pitching and rolling once a lap, and slipping sideways and
    /// rising and falling twice a lap, which leaves the lap closed to 4 mm. Each step is the screw of a
    /// translation twist plus a rotation twist about the axis of its angular velocity (numga's
    /// lap, mirrored to turn counterclockwise).
    pub fn spatial_lap_steps(steps: usize) -> Vec<M> {
        let origin = Point::origin();
        (0..steps)
            .map(|k| {
                let phase = core::f64::consts::TAU * k as f64 / steps as f64;
                let turn = core::f64::consts::TAU / steps as f64;
                // The angular velocity leans 0.1 off the vertical, the lean turned round the
                // vertical with the phase; the sideways and vertical slips swing twice a lap.
                let lean = Motor::rotation_about(Point::direction(0.0, 0.0, 1.0), phase);
                let spin = lean >> Point::direction(0.0, -0.1, turn);
                let twice = phasor(2.0 * phase);
                let velocity = Twist::translation(Point::direction(
                    0.7,
                    -0.1 * twice.e20(),
                    0.05 * twice.e01(),
                ));
                (velocity + Twist::rotation(origin & spin, spin.ideal_norm())).exp()
            })
            .collect()
    }
}

/// The full Gauss-Newton steps that reach the most likely poses (numga's three).
#[cfg(test)]
const FULL_STEPS: usize = 3;
/// Seconds per Gauss-Newton step in the animation, the steps, and the pause at the end.
const PER_STEP: f32 = 0.45;
const ITERATIONS: usize = 20;
const HOLD: f32 = 2.5;

/// Both laps, closed a fifth of the way at a time.
fn runs() -> (plane::Run, space::Run) {
    (
        plane::damped_closing_states(&plane::planar_lap_steps(plane::STEPS), 0.2, ITERATIONS, 9),
        space::damped_closing_states(&space::spatial_lap_steps(space::STEPS), 0.2, ITERATIONS, 9),
    )
}

/// The state between two iterates: poses interpolated along the motor between them, and
/// uncertainties linearly.
fn between<P: Copy, C: Copy + core::ops::Add<Output = C> + core::ops::Sub<Output = C>>(
    iterates: &[(Vec<P>, Vec<C>)],
    t: f32,
    interpolate: impl Fn(P, P, f64) -> P,
    scale: impl Fn(C, f64) -> C,
) -> (Vec<P>, Vec<C>, usize) {
    let s = (t / PER_STEP).max(0.0);
    let k = (s as usize).min(iterates.len() - 1);
    let f = if k + 1 < iterates.len() {
        f64::from(s - k as f32)
    } else {
        0.0
    };
    let (a, b) = (&iterates[k], &iterates[(k + 1).min(iterates.len() - 1)]);
    // Ease in and out within a step.
    let f = smoothstep(f);
    let poses =
        a.0.iter()
            .zip(&b.0)
            .map(|(p, q)| interpolate(*p, *q, f))
            .collect();
    let unc =
        a.1.iter()
            .zip(&b.1)
            .map(|(u, v)| *u + scale(*v - *u, f))
            .collect();
    (poses, unc, k)
}

/// The plane, left: truth, dead reckoning with its ellipses, and the poses with theirs. Returns
/// the step under way.
fn draw_plane(c: &mut Canvas, left: Rect, lap: &plane::Run, t: f32) -> usize {
    let (poses, uncertainty, k) =
        between(&lap.iterates, t, gax::pga2d::Motor::interpolate, |c, f| {
            c.gp(f)
        });
    let positions =
        |ps: &[plane::M]| -> Vec<plane::P> { ps.iter().map(|p| plane::position(*p)).collect() };
    let (truth, dead) = (positions(&lap.truth), positions(&lap.dead));
    let margin = 10.0;
    let ax = Axes::fitting(
        left.inset(margin, margin, margin, margin),
        truth.iter().chain(&dead).copied(),
        1.15,
    );
    ax.polyline(c, &truth, 4.0, palette::GRID);
    ax.dashed(c, &dead, 1.5, 5.0, palette::ORANGE.faded(0.9));
    for ((p, u), at) in lap.dead.iter().zip(&lap.reckoned).zip(&dead) {
        let ring = plane::ring(plane::position_ellipsoid(*p, *u, plane::SIGMAS), *at, 64);
        ax.polyline(c, &ring, 1.0, palette::ORANGE.faded(0.35));
    }
    let likely = positions(&poses);
    for ((p, u), at) in poses.iter().zip(&uncertainty).zip(&likely) {
        let ring = plane::ring(plane::position_ellipsoid(*p, *u, plane::SIGMAS), *at, 64);
        ax.polyline(c, &ring, 1.2, palette::SKY.faded(0.85));
    }
    ax.polyline(c, &likely, 1.4, palette::SKY);
    ax.scatter(c, &likely, Marker::Dot, 4.0, palette::SKY);
    ax.scatter(c, &truth[..1], Marker::Dot, 9.0, palette::INK);
    ax.legend(
        c,
        &[
            ("TRUTH", palette::GRID),
            ("DEAD RECKONING", palette::ORANGE),
            ("MOST LIKELY", palette::SKY),
        ],
    );
    k
}

/// Space, right: the short lap seen from an orbiting camera, on its own backdrop.
fn draw_space(c: &mut Canvas, rect: Rect, space_lap: &space::Run, t: f32) {
    let (sposes, _, _) = between(
        &space_lap.iterates,
        t,
        gax::pga3d::Motor::interpolate,
        |c, f| c.gp(f),
    );
    let h = c.rect().height();
    let (x0, y0) = (rect.lo.e20(), rect.lo.e01());
    let mut sub = c.sub(rect);
    sub.backdrop(
        palette::TOP.mix_light(palette::BOTTOM, y0 / h),
        palette::BOTTOM,
    );
    let positions = |ps: &[space::M]| -> Vec<gax::pga3d::Point> {
        ps.iter().map(|p| space::position(*p)).collect()
    };
    let truth = positions(&space_lap.truth);
    // The camera circles the centre of the true lap: the sum of its points, unitized.
    let centre = truth.iter().copied().sum::<gax::pga3d::Point>().unitized();
    let cam = Camera::orbit(
        sub.rect(),
        centre,
        2.6,
        -1.2 + 0.25 * t,
        0.55,
        Lens::Perspective(0.8),
    );
    let mut scene = Scene3::new(cam);
    scene.polyline(&truth, 3.5, palette::GRID);
    let dead = positions(&space_lap.dead);
    scene.polyline(&dead, 1.4, palette::ORANGE.faded(0.9));
    let spath = positions(&sposes);
    scene.polyline(&spath, 1.6, palette::SKY);
    for (p, q) in sposes.iter().zip(&spath) {
        scene.dot(*q, Marker::Dot, 5.0, palette::SKY);
        // Each pose's heading, a short arrow along its local x.
        let ahead = *p >> gax::pga3d::Point::xyz(0.25, 0.0, 0.0);
        scene.seg(*q, ahead, 1.4, palette::YELLOW.faded(0.9));
    }
    scene.dot(truth[0], Marker::Dot, 8.0, palette::INK);
    scene.draw(&mut sub);
    sub.text(
        "A SHORT LAP IN SPACE (PGA3D)",
        sub.rect().lo + Point2::direction(8.0, 16.0),
        11.0,
        palette::INK,
        Align::Left,
    );
    c.blit(&sub, Point2::xy(x0, y0));
}

/// The gradient at the iterate the animation is leaving, step `k`, and the step, in the bottom
/// right corner of the plane's side.
fn draw_step(c: &mut Canvas, left: Rect, lap: &plane::Run, k: usize) {
    let gradient = plane::max_abs(&lap.problem.objective_gradient(&lap.iterates[k].0));
    c.text(
        &format!("GRADIENT {gradient:.1e}"),
        left.hi - Point2::direction(12.0, 32.0),
        12.0,
        palette::GRID,
        Align::Right,
    );
    c.text(
        &format!("STEP {} / {ITERATIONS}, DAMPED TO 1/5", k.min(ITERATIONS)),
        left.hi - Point2::direction(12.0, 14.0),
        12.0,
        palette::INK,
        Align::Right,
    );
}

fn draw(c: &mut Canvas, runs: &(plane::Run, space::Run), t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let (lap, space_lap) = runs;
    let left = Rect::new(0.0, 50.0, w * 0.6, h);
    let k = draw_plane(c, left, lap, t);
    draw_space(c, Rect::new((w * 0.6).floor(), 60.0, w, h), space_lap, t);
    caption(
        c,
        "ODOMETRY: CLOSING THE LAP",
        "POSE-GRAPH GAUSS-NEWTON BY CONJUGATE GRADIENTS, 2 SIGMA ELLIPSES",
    );
    // The notes over the plane's side last, as they may reach under the space's backdrop.
    draw_step(c, left, lap, k);
}

fn main() {
    let seconds = PER_STEP * ITERATIONS as f32 + HOLD;
    run_with(Anim::new("odometry", seconds).size(960, 540), runs, draw);
}

#[cfg(test)]
mod tests {
    use super::{FULL_STEPS, plane, space};
    use gax::field::SparseMap;
    use gax::{ApproxEq, Extensor, Unit};
    use gax_numga_examples::fixture::Fixture;
    use gax_numga_examples::testing::larger;

    /// Each pose's block of the inverse of the objective's curvature in the twists of every
    /// pose (42 unknowns for the lap in space), by central differences of its gradient.
    fn inverse_curvature(problem: &space::Problem, poses: &[space::M]) -> Vec<[[f64; 6]; 6]> {
        const N: usize = 42;
        let count = poses.len();
        assert_eq!(count * space::SIZE, N);
        let mut h = [[0.0f64; N]; N];
        for pose in 0..count {
            for coefficient in 0..space::SIZE {
                let nudge = space::basis(coefficient).gp(1e-6);
                let moved = |sign: f64| -> Vec<f64> {
                    let mut ps = poses.to_vec();
                    ps[pose] = space::nudged(ps[pose], nudge.gp(sign));
                    problem
                        .objective_gradient(&ps)
                        .iter()
                        .flat_map(|g| g.coeffs().to_vec())
                        .collect()
                };
                let (up, down) = (moved(1.0), moved(-1.0));
                for (row, (u, d)) in up.iter().zip(&down).enumerate() {
                    h[row][pose * space::SIZE + coefficient] = (u - d) / 2e-6;
                }
            }
        }
        let inverse = gax::__private::linalg::inverse(&h);
        (0..count)
            .map(|p| {
                core::array::from_fn(|i| core::array::from_fn(|j| inverse[p * 6 + i][p * 6 + j]))
            })
            .collect()
    }

    fn assert_blocks(got: &[space::Covariance], expected: &[[[f64; 6]; 6]], atol: f64) {
        for (g, e) in got.iter().zip(expected) {
            for (row, erow) in g.coeffs().iter().zip(e) {
                for (a, b) in row.iter().zip(erow) {
                    assert!((a - b).abs() <= atol, "{a} vs {b}");
                }
            }
        }
    }

    /// Each pose's uncertainty, from dead reckoning and from the information, is its block of
    /// the inverse curvature of the objective. (The port's own since numga dropped the test at
    /// `6e6dbaa4`.)
    #[test]
    fn uncertainties_are_the_inverse_curvature() {
        let steps = space::spatial_lap_steps(space::STEPS);
        let (_, dead, problem) = space::lap_survey(&steps, 0);
        // The step readings alone: dead reckoning's uncertainty, up to the other poses' vague
        // priors.
        let along = problem.first(steps.len());
        let expected = inverse_curvature(&along, &dead);
        assert_blocks(&problem.dead_reckoning_covariances(&dead), &expected, 1e-5);
        // Every reading: at the most likely poses the marginals are the Gauss-Newton ones; the
        // full curvature differs by what the remaining mismatches bend.
        let run = space::damped_closing_states(&steps, 1.0, 6, 0);
        let (poses, _) = run.iterates.last().expect("a state");
        let expected = inverse_curvature(&run.problem, poses);
        assert_blocks(&run.problem.marginal_covariances(poses), &expected, 1e-5);
    }

    /// The largest difference between the cells of two field maps with the same couplings.
    fn cells_apart<C: Copy + ApproxEq>(a: &SparseMap<C>, b: &SparseMap<C>) -> f64 {
        assert_eq!(a.couplings_len(), b.couplings_len());
        (a.couplings().zip(b.couplings()))
            .map(|((row, column, cell), (other_row, other_column, other))| {
                assert_eq!((row, column), (other_row, other_column));
                cell.max_abs_diff(&other)
            })
            .fold(0.0, larger)
    }

    /// The two Jacobians on a lap, and the lap against numga on numga's own graph of it (the
    /// fixture `numga_odometry.txt`, written by `docs/research/experiments/numga_odometry.py`:
    /// numga draws its readings from numpy's stream, so the port reads them). `$probe` is the
    /// point the fixture moved by its motors, to check how the port reads them.
    macro_rules! against_numga {
        ($lap:ident, $key:literal, $steps:expr, $probe:expr) => {{
            use $lap::{Jacobian, M, Problem, SIZE, Tw};
            // Where every mismatch vanishes the logarithm's derivative is the identity, and the
            // Jacobian by jets is numga's written-out one: on a lap read without error, at the
            // poses the readings give. (Their cells differ by rounding: 1.8e-15 in the plane,
            // 4.4e-16 in space.)
            let steps: Vec<M> = $steps;
            let around = steps.iter().fold(M::identity(), |pose, step| pose * *step);
            let unerring = steps.iter().copied().chain([around]).collect();
            let (poses, exact) = $lap::pose_graph(M::identity(), unerring);
            let truncated = Problem {
                jacobian: Jacobian::Truncated,
                ..exact.clone()
            };
            let (by_jets, written) = (exact.linearization(&poses), truncated.linearization(&poses));
            assert!(cells_apart(&by_jets.by_readings, &written.by_readings) < 1e-13);
            assert!(cells_apart(&by_jets.by_anchors, &written.by_anchors) < 1e-13);

            let fixture = Fixture::parse(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/numga_odometry.txt"
            )));
            let numbers = |name: &str| fixture.numbers(&format!("{}_{name}", $key)).to_vec();
            // A motor is stored as the logarithm of whichever of it and its negative has the
            // positive scalar part, and that sign: the planar lap turns once around, and at -1
            // the logarithm of the motor itself loses half its digits.
            let motors = |name: &str| -> Vec<M> {
                (fixture.rows::<SIZE>(&format!("{}_{name}s", $key)))
                    .zip(numbers(&format!("{name}_signs")))
                    .map(|(logarithm, sign)| {
                        let motor: M = Tw::from_coeffs(logarithm).exp();
                        if sign < 0.0 {
                            Unit::new_unchecked(-motor.into_inner())
                        } else {
                            motor
                        }
                    })
                    .collect()
            };
            // How far the probe moved by each motor lands from where numga's did.
            let probes_apart = |motors: &[M], name: &str| -> f64 {
                let theirs = numbers(name);
                (motors
                    .iter()
                    .zip(theirs.chunks(theirs.len() / motors.len())))
                .flat_map(|(motor, row)| {
                    let moved = (*motor >> $probe).to_euclidean();
                    moved.into_iter().zip(row.to_vec())
                })
                .map(|(ours, theirs)| (ours - theirs).abs())
                .fold(0.0, larger)
            };
            let apart = |a: &[M], b: &[M]| -> f64 {
                (a.iter().zip(b))
                    .map(|(x, y)| x.into_inner().max_abs_diff(&y.into_inner()))
                    .fold(0.0, larger)
            };
            let readings = motors("reading");
            assert!(probes_apart(&readings, "reading_probes") < 1e-14);
            let (dead, exact) = $lap::pose_graph(M::identity(), readings);
            let truncated = Problem {
                jacobian: Jacobian::Truncated,
                ..exact.clone()
            };
            // With noise the two Jacobians differ by the logarithm's derivative, most at the
            // closing reading, whose mismatch at dead reckoning is the lap's whole drift: a
            // cell by 0.24 in the plane and by 0.031 in space.
            let (by_jets, written) = (exact.linearization(&dead), truncated.linearization(&dead));
            assert!(cells_apart(&by_jets.by_readings, &written.by_readings) > 1e-2);

            // numga's Jacobian reproduces numga's three full steps. The poses miss by 3.4e-14
            // in the plane and 2.7e-13 in space (the information's weights span ten orders of
            // magnitude, between the vague priors and the closing reading); the bounds leave
            // room for another platform's `sin` and `cos`.
            let theirs = motors("iterate");
            let mut poses = dead.clone();
            for step in theirs.chunks(dead.len()) {
                poses = truncated.gauss_newton_step(&poses, 1.0);
                assert!(apart(&poses, step) < 1e-11, "{:e}", apart(&poses, step));
            }
            assert!(probes_apart(&poses, "optimum_probes") < 1e-11);
            // The marginal covariances there are numga's (within 2.9e-13 of their sizes), and
            // so are the gradient's sizes in their measure: dead reckoning's (within 7.3e-14
            // of it), and the last iterate's, a rest 1e-20 of that (within 7.2e-7 of the rest).
            let uncertainty = truncated.marginal_covariances(&poses);
            for (ours, theirs) in uncertainty.iter().zip(numbers("variances")) {
                let ours = $lap::total_variance(*ours);
                assert!((ours - theirs).abs() < 1e-11 * theirs, "{ours} {theirs}");
            }
            let size = |problem: &Problem, poses: &[M]| {
                $lap::weighted_square(&uncertainty, &problem.objective_gradient(poses))
            };
            let scales = numbers("gradient_scales");
            let (at_dead, at_last) = (size(&truncated, &dead), size(&truncated, &poses));
            assert!((at_dead - scales[0]).abs() < 1e-11 * scales[0], "{at_dead}");
            assert!((at_last - scales[1]).abs() < 1e-4 * scales[1], "{at_last}");

            // The Jacobian by jets ends elsewhere: where the objective's own gradient
            // vanishes. Three steps bring its square below 1e-18 of dead reckoning's (3.9e-20
            // in the plane, 5.1e-22 in space); at numga's last poses it is 3.0e-15 and
            // 1.4e-14, no smaller for more of numga's steps, and within numga's 1e-12. The two
            // optima lie 8.8e-4 of a standard deviation apart in the plane and 3.0e-4 in
            // space, in the measure of the poses' own uncertainties.
            let mut ours = dead.clone();
            for _ in 0..FULL_STEPS {
                ours = exact.gauss_newton_step(&ours, 1.0);
            }
            let at_dead = size(&exact, &dead);
            let (own, numgas) = (size(&exact, &ours), size(&exact, &poses));
            assert!(own < 1e-18 * at_dead, "{}", own / at_dead);
            assert!(numgas > 1e-15 * at_dead && numgas < 1e-12 * at_dead);
            let deviations = (ours.iter().zip(&poses).zip(&uncertainty))
                .map(|((p, q), u)| {
                    let between = $lap::mismatch(*q, *p);
                    (u.inverse().of(between) & between).s()
                })
                .fold(0.0, larger);
            assert!(
                deviations > 1e-4 * 1e-4 && deviations < 2e-3 * 2e-3,
                "{deviations}"
            );
        }};
    }

    #[test]
    fn the_planar_lap_against_numga() {
        against_numga!(
            plane,
            "plane",
            plane::planar_lap_steps(plane::STEPS),
            gax::pga2d::Point::xy(1.0, 2.0)
        );
    }

    #[test]
    fn the_spatial_lap_against_numga() {
        against_numga!(
            space,
            "space",
            space::spatial_lap_steps(space::STEPS),
            gax::pga3d::Point::xyz(1.0, 2.0, 3.0)
        );
    }

    /// The lap closes in the plane, every pose's ellipse lies two standard deviations out from
    /// the point it carries, and a damped run yields a state per step. (The level and the gap
    /// are the port's own checks: numga's test of the planar lap only draws since `6e6dbaa4`.)
    #[test]
    fn the_lap_closes_in_the_plane() {
        let run = plane::closed_lap_solution(&plane::planar_lap_steps(plane::STEPS), FULL_STEPS, 0);
        let (dead, optimum) = plane::endpoint_gradients(&run);
        assert!(optimum < 1e-12 * dead, "{optimum} {dead}");
        let (poses, uncertainty) = run.iterates.last().expect("a state");
        for (p, u) in poses.iter().zip(uncertainty) {
            let here = plane::position(*p);
            let q = plane::position_ellipsoid(*p, *u, plane::SIGMAS);
            let level = (q.of(here) & here).s();
            assert!(
                (level + plane::SIGMAS * plane::SIGMAS).abs() < 1e-6,
                "{level}"
            );
        }
        // The closed lap ends where it started, far closer than dead reckoning.
        let gap = |ps: &[plane::M]| {
            (plane::position(ps[0]) - plane::position(ps[ps.len() - 1])).ideal_norm()
        };
        assert!(
            gap(poses) < 0.01 && gap(&run.dead) > 0.05,
            "{} {}",
            gap(poses),
            gap(&run.dead)
        );
        let damped =
            plane::damped_closing_states(&plane::planar_lap_steps(plane::STEPS), 0.2, 2, 0);
        assert_eq!(damped.iterates.len(), 3);
    }

    /// The same core in space: a short lap that pitches and rolls reaches its most likely
    /// poses in numga's three full steps, the gradient's covariance-weighted square below
    /// `1e-12` of dead reckoning's. Its twists have six coefficients, the plane's three.
    #[test]
    fn spatial_lap_reaches_optimum() {
        let run =
            space::closed_lap_solution(&space::spatial_lap_steps(space::STEPS), FULL_STEPS, 0);
        let (dead, optimum) = space::endpoint_gradients(&run);
        assert!(optimum < 1e-12 * dead, "{optimum} {dead}");
        assert_eq!(space::SIZE, 6);
        assert_eq!(plane::SIZE, 3);
    }

    /// numga's scenario checks, on the scenario's seed: both laps reach their most likely poses
    /// in three full steps, and (since `6e6dbaa4`) ten steps damped to three tenths bring the
    /// last pose's uncertainty below a hundredth of dead reckoning's.
    #[test]
    fn the_scenario_closes_both_laps() {
        let lap = plane::planar_lap_steps(plane::STEPS);
        let (dead, optimum) =
            plane::endpoint_gradients(&plane::closed_lap_solution(&lap, FULL_STEPS, 9));
        assert!(optimum < 1e-12 * dead, "{optimum} {dead}");
        let in_space = space::spatial_lap_steps(space::STEPS);
        let (dead, optimum) =
            space::endpoint_gradients(&space::closed_lap_solution(&in_space, FULL_STEPS, 9));
        assert!(optimum < 1e-12 * dead, "{optimum} {dead}");
        let run = plane::damped_closing_states(&lap, 0.3, 10, 9);
        let (_, uncertainty) = run.iterates.last().expect("a state");
        let last = plane::total_variance(uncertainty[plane::STEPS]);
        let reckoned = plane::total_variance(run.reckoned[plane::STEPS]);
        assert!(last < 0.01 * reckoned, "{last} {reckoned}");
        // An isotropic covariance's size is its variances summed: two slides and a turn.
        let unit = plane::total_variance(plane::body_covariance(2.0, 3.0));
        assert!((unit - (4.0 + 4.0 + 9.0)).abs() < 1e-12, "{unit}");
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::runs(), 1.0);
    }
}
