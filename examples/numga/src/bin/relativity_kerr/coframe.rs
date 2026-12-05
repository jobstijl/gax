//! numga's `kerr/coframe.py` (new at `6e6dbaa4`): the same light a third way, from a coframe,
//! its exterior derivative, and the bivector connection that derivative fixes.
//!
//! The gravitational coframe is the identity less the Kerr–Schild null dyad, and the frame,
//! its exact inverse, the identity plus it: [`crate::kerr`]'s `gauge_inverse` and `gauge`, read
//! here as maps between coordinate directions and those of a local orthonormal frame. The
//! coframe pulls the flat metric back to the curved one. Its exterior derivative, pulled back
//! through the frame, is the coframe's field strength, a map from the slices that read a
//! direction of the local frame to the planes that direction's coframe field curls in; lowered
//! by the curved metric, it gives the torsion-free Levi-Civita connection by algebra alone:
//! half of itself and of its trace against one more direction ([`connection`]). Carried into
//! the local frame ([`local_connection`]) that is the plane the frame turns in per step along a
//! direction, [`crate::kerr::rotation`] of gauge theory gravity.
//!
//! A ray is its event and its null *heading* in the local frame; a camera ray carries its
//! screen too. The heading and the screen are turned by the same Lorentz rotors, the
//! exponentials of the connection along the ray ([`lie_runge_kutta`]), so the heading stays
//! null and the screen orthonormal to rounding at any step size, where the other two
//! formulations keep them to the integrator's accuracy.
// numga's coframe description in full: the checks use it, the animation only its camera.
#![cfg_attr(not(test), allow(dead_code))]

use crate::kerr::{
    B, D, DirectionMap, Field, Hole, RayState, Rotor, ScreenFrame, Step, V, camera_boost,
    camera_steps, clock, field, gauge, gauge_inverse, sightline_screen, sightlines, time,
};
use crate::metric::Metric;
use core::ops::{Add, Mul};
use gax::sta::Bivector;

/// The Levi-Civita connection and the local spin connection: from a direction to the Lorentz
/// bivector that turns frames along it (numga's `Bivector <- Antivector`).
pub type Connection = Bivector<(D,)>;
/// The coframe's field strength: from a slice of the local frame to the plane its coframe
/// field curls in (numga's `Bivector <- Vector`).
pub type FieldStrength = Bivector<(V,)>;

/// The gravitational coframe, from a coordinate direction to the local orthonormal frame's:
/// the identity less the weighted null dyad.
pub fn local_coframe(geometry: &Field) -> DirectionMap {
    gauge_inverse(geometry)
}

/// The frame, the coframe's exact inverse: the identity plus the dyad, which squares to zero.
pub fn local_frame(geometry: &Field) -> DirectionMap {
    gauge(geometry)
}

/// The curved metric: the flat one, `d ↦ −d*`, pulled back through the coframe.
pub fn curved_metric(geometry: &Field) -> Metric {
    let coframe = local_coframe(geometry);
    -coframe.adjugate().of(coframe.hodge())
}

/// The coframe's field strength: the exterior derivative of the coframe's adjugate (which
/// carries the local frame's slices to coordinate covectors), pulled back through the
/// frame's. The dyad `H l (l♭ ∨ ·)` has the adjugate `H l♭ (· ∨ l)`; its derivative is the
/// gradient of the weight `H (· ∨ l)` wedged with `l♭`, and the weight times the curl of `l♭`.
pub fn coframe_field(geometry: &Field) -> FieldStrength {
    let null_plane = geometry.null_plane();
    // A slice's reading of the null direction.
    let overlap = V::slot() & geometry.null;
    let weight_gradient =
        geometry.profile_gradient * overlap + geometry.null_gradient.adjugate() * geometry.profile;
    let derivative: FieldStrength =
        -(weight_gradient ^ null_plane) - geometry.null_curl * overlap * geometry.profile;
    derivative.of(local_frame(geometry).adjugate())
}

/// The torsion-free Levi-Civita connection, by algebra from the coframe's field strength
/// lowered with the curved metric: half the lowered field along the direction, and half its
/// trace over the slices wedged with the field's meet with the direction.
pub fn connection(geometry: &Field) -> Connection {
    let lowered: Connection = coframe_field(geometry).of(curved_metric(geometry));
    // `Σₖ eᵏ ∧ (lowered(Eₖ) ∨ d)`: the slices pair with the lowered field's own direction.
    let exchanged: Connection = (V::slot() ^ (lowered & D::slot())).trace_inputs();
    (lowered + exchanged) * 0.5
}

/// The connection's plane carried into the local frame: through the outermorphism of the
/// frame's adjugate, which takes slices, and so the planes they span, the other way.
fn into_local(geometry: &Field) -> Bivector<(B,)> {
    local_frame(geometry).adjugate().outermorphism::<Bivector>()
}

/// The local spin connection: the Levi-Civita connection read from and to the local
/// orthonormal frame. It is gauge theory gravity's rotation gauge field.
pub fn local_connection(geometry: &Field) -> Connection {
    into_local(geometry)
        .of(connection(geometry))
        .of(local_frame(geometry))
}

/// A ray's coordinate tangent and the plane its local frame turns in, per unit of its affine
/// parameter, from its event and its heading in the local frame.
pub fn flow(event: D, heading: D, hole: Hole) -> (D, B) {
    let geometry = field(event, hole);
    let tangent = local_frame(&geometry).of(heading);
    let turn = into_local(&geometry).of(connection(&geometry).of(tangent));
    (tangent, turn)
}

/// The same per unit of decreasing coordinate time, for a camera's past-directed rays.
pub fn camera_flow(event: D, heading: D, hole: Hole) -> (D, B) {
    let (tangent, turn) = flow(event, heading, hole);
    let per_time = clock(tangent).recip();
    (tangent * per_time, turn * per_time)
}

/// A local heading's canonical covector momentum: lowered flat, `−h*`, and pulled back
/// through the coframe.
fn lowered(geometry: &Field, heading: D) -> V {
    -local_coframe(geometry).adjugate().of(heading.hodge())
}

/// The coordinate covector momentum of a ray at `event` with the local `heading`.
pub fn covector_momentum(event: D, heading: D, hole: Hole) -> V {
    lowered(&field(event, hole), heading)
}

/// A future null heading with the given unit spatial direction, at unit coordinate energy.
pub fn initial_heading(position: D, direction: D, hole: Hole) -> D {
    let local_null = time() + direction;
    let energy = (covector_momentum(position, local_null, hole) & time()).s();
    local_null * energy.recip()
}

/// What a ray's local frame carries along: its heading, and whatever turns with it. The
/// values add and scale, so a crossing of the disk is read between two of them.
pub trait Carried: Copy + Add<Output = Self> + Mul<f64, Output = Self> {
    fn heading(&self) -> D;
    /// Turned by a Lorentz rotor.
    fn turned(self, rotor: Rotor) -> Self;
}

impl Carried for D {
    fn heading(&self) -> D {
        *self
    }
    fn turned(self, rotor: Rotor) -> D {
        rotor >> self
    }
}

/// A camera ray's heading with its screen.
#[derive(Clone, Copy, Debug)]
pub struct Polarized {
    pub heading: D,
    pub screen: ScreenFrame,
}

impl Add for Polarized {
    type Output = Polarized;
    fn add(self, other: Polarized) -> Polarized {
        Polarized {
            heading: self.heading + other.heading,
            screen: self.screen + other.screen,
        }
    }
}

impl Mul<f64> for Polarized {
    type Output = Polarized;
    fn mul(self, k: f64) -> Polarized {
        Polarized {
            heading: self.heading * k,
            screen: self.screen * k,
        }
    }
}

impl Carried for Polarized {
    fn heading(&self) -> D {
        self.heading
    }
    fn turned(self, rotor: Rotor) -> Polarized {
        Polarized {
            heading: rotor >> self.heading,
            screen: rotor >> self.screen,
        }
    }
}

/// A ray in the coframe formulation: its event, and what its local frame carries (its null
/// heading, with the screen for a camera ray).
#[derive(Clone, Copy, Debug)]
pub struct LocalRay<C = D> {
    pub event: D,
    pub carried: C,
}

impl<C: Carried> Add for LocalRay<C> {
    type Output = LocalRay<C>;
    fn add(self, other: LocalRay<C>) -> LocalRay<C> {
        LocalRay {
            event: self.event + other.event,
            carried: self.carried + other.carried,
        }
    }
}

impl<C: Carried> Mul<f64> for LocalRay<C> {
    type Output = LocalRay<C>;
    fn mul(self, k: f64) -> LocalRay<C> {
        LocalRay {
            event: self.event * k,
            carried: self.carried * k,
        }
    }
}

impl<C: Carried> RayState for LocalRay<C> {
    fn event(&self) -> D {
        self.event
    }
    fn momentum(&self, hole: Hole) -> V {
        covector_momentum(self.event, self.carried.heading(), hole)
    }
    fn tangent(&self, hole: Hole) -> D {
        local_frame(&field(self.event, hole)).of(self.carried.heading())
    }
}

/// One fourth-order Lie step of a ray along `flow`, which gives the tangent and the turning
/// plane at an event and a heading. The event advances as in Runge–Kutta; what the frame
/// carries is turned by Lorentz rotors, the exponentials of the stages' planes (the frame's
/// rate along the ray is minus its commutator with the plane, so a step `s` turns by
/// `exp(−½ s plane)`), and so keeps its squares and products to rounding.
pub fn lie_runge_kutta<C: Carried>(
    flow: impl Fn(D, D) -> (D, B),
    state: LocalRay<C>,
    step: f64,
) -> LocalRay<C> {
    let LocalRay { event, carried } = state;
    let (first_velocity, first_turn) = flow(event, carried.heading());
    let second = carried.turned((first_turn * (-0.25 * step)).exp());
    let (second_velocity, second_turn) =
        flow(event + first_velocity * (0.5 * step), second.heading());
    let third = carried.turned((second_turn * (-0.25 * step)).exp());
    let (third_velocity, third_turn) =
        flow(event + second_velocity * (0.5 * step), third.heading());
    let fourth = second.turned(((third_turn - first_turn * 0.5) * (-0.5 * step)).exp());
    let (fourth_velocity, fourth_turn) = flow(event + third_velocity * step, fourth.heading());
    let velocity = first_velocity + (second_velocity + third_velocity) * 2.0 + fourth_velocity;
    // The step's turn as two rotors, whose planes weigh the stages to the fourth order
    // without a commutator of them.
    let middle = (second_turn + third_turn) * 2.0;
    let left = (middle - first_turn + fourth_turn * 3.0) * (step / 12.0);
    let right = (middle + first_turn * 3.0 - fourth_turn) * (step / 12.0);
    let rotor = (left * -0.5).exp() * (right * -0.5).exp();
    LocalRay {
        event: event + velocity * (step / 6.0),
        carried: carried.turned(rotor),
    }
}

/// A ray's states at fourth-order Lie steps of its affine parameter, the first its start, as
/// [`crate::kerr::trace`]: the step shrinks only inside the horizon.
pub fn trace_rotor(
    start: LocalRay,
    hole: Hole,
    step_size: f64,
    steps: usize,
    stop_fraction: f64,
    flow: fn(D, D, Hole) -> (D, B),
) -> impl Iterator<Item = LocalRay> {
    let horizon = hole.horizon();
    std::iter::successors(Some(start), move |ray| {
        let radius = field(ray.event, hole).radius;
        let slowed = ((radius / horizon - stop_fraction) / (1.0 - stop_fraction)).clamp(0.0, 1.0);
        Some(lie_runge_kutta(
            |event, heading| flow(event, heading, hole),
            *ray,
            step_size * slowed,
        ))
    })
    .take(steps + 1)
}

/// Fourth-order Lie steps of a camera ray, each a fraction of its oblate radius, as
/// [`crate::kerr::camera_trace`]; [`crate::disk::resolve`] reads them (numga's
/// `resolve_rotor`).
pub fn camera_trace_rotor<C: Carried>(
    start: LocalRay<C>,
    hole: Hole,
    step_fraction: f64,
    steps: usize,
) -> impl Iterator<Item = Step<LocalRay<C>>> {
    let along = move |event, heading| camera_flow(event, heading, hole);
    let advance = move |state, size| lie_runge_kutta(along, state, size);
    camera_steps(start, hole, step_fraction, steps, advance)
}

/// A coordinate-static camera's rays at `eye`, along its [`sightlines`]: past-directed null
/// headings at unit coordinate energy, each with its transverse screen.
pub fn camera_state(
    eye: D,
    orientation: Rotor,
    size: [usize; 2],
    half_view: f64,
    hole: Hole,
) -> Vec<LocalRay<Polarized>> {
    let geometry = field(eye, hole);
    let boost = camera_boost(&geometry);
    sightlines(orientation, size, half_view)
        .map(|direction| {
            // The future photon arrives opposite the direction the camera looks; reversed, it
            // is the heading the ray is traced back along.
            let arriving = boost >> (time() - direction);
            let energy = (lowered(&geometry, arriving) & time()).s();
            LocalRay {
                event: eye,
                carried: Polarized {
                    heading: -arriving * energy.recip(),
                    screen: sightline_screen(boost, direction, orientation),
                },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::{
        Disk, coherency, disk_temperature, frequency_ratio, innermost_stable_orbit, resolve,
        transmitted,
    };
    use crate::kerr::tests::{directions, largest, slices};
    use crate::kerr::{
        PolarizedRay, Ray, along_x, along_y, along_z, camera_rays, camera_screen, camera_trace,
        event, initial_momentum, local, polarized_rates, rates, rotation, squared, trace, x, xy, y,
        z,
    };
    use crate::metric::{self, screen_axes};
    use gax::ApproxEq;
    use gax_numga_examples::rng::{Draw, Rng, rng};
    use gax_numga_examples::testing::larger;

    /// numga's tolerance of the identities that hold to rounding.
    const EXACT: f64 = 1e-14;

    /// How far a screen is from two unit axes square to each other: the largest of its axes'
    /// squares less one and of their product.
    fn screen_defect(screen: ScreenFrame) -> f64 {
        let [right, up] = screen_axes(screen);
        [squared(right) - 1.0, squared(up) - 1.0, right.dot(up).s()]
            .into_iter()
            .map(f64::abs)
            .fold(0.0, larger)
    }

    /// A direction with standard normal coordinates.
    fn normal_direction(draws: &mut Rng) -> D {
        let c: [f64; 4] = core::array::from_fn(|_| draws.normal());
        event(c[0], c[1], c[2], c[3])
    }

    /// numga's `test_analytic_coframe_connection_matches_gauge_rotation_to_machine_precision`:
    /// at six drawn events and four spins up to 0.99, the frame inverts the coframe, the
    /// pulled-back metric is the metric formulation's and symmetric, the connection has no
    /// torsion (Cartan's first structure identity), and carried into the local frame it is
    /// gauge theory gravity's rotation gauge field. numpy's stream is not reproduced: the
    /// identities hold at any event off the ring, and the seed is numga's.
    #[test]
    fn analytic_coframe_connection_matches_gauge_rotation_to_machine_precision() {
        let mut draws = rng(11);
        let positions: Vec<D> = (0..6)
            .map(|_| normal_direction(&mut draws) + event(0.0, 3.5, -2.5, 1.5))
            .collect();
        let headings: Vec<D> = (0..6).map(|_| normal_direction(&mut draws)).collect();
        let mut worst = [0.0; 5];
        for spin_magnitude in [0.0, 0.5, 0.9, 0.99] {
            let hole = Hole {
                spin: ((xy() * 0.6 + (y() ^ z()) * 0.8) * spin_magnitude).hodge(),
                mass: 1.0,
            };
            for (position, heading) in positions.iter().zip(&headings) {
                let geometry = field(*position, hole);
                let (coframe, frame) = (local_coframe(&geometry), local_frame(&geometry));
                worst[0] = larger(worst[0], frame.of(coframe).max_abs_diff(&D::slot()));

                let pulled = curved_metric(&geometry);
                worst[1] = larger(worst[1], pulled.max_abs_diff(&metric::metric(&geometry)));
                worst[2] = larger(worst[2], pulled.max_abs_diff(&pulled.adjugate()));

                // Cartan's first structure identity: the connection's two readings of a pair
                // of directions differ by the coframe's field on the pair, lowered.
                let levi_civita = connection(&geometry);
                let on_pairs = coframe_field(&geometry).adjugate();
                for a in directions() {
                    for b in directions() {
                        let torsion = (levi_civita.of(a) & b) - (levi_civita.of(b) & a)
                            + pulled.of(on_pairs.of(a & b));
                        worst[3] = larger(worst[3], largest(torsion));
                    }
                }

                let turn = local_connection(&geometry).of(*heading);
                worst[4] = larger(worst[4], turn.max_abs_diff(&rotation(&geometry, *heading)));
            }
        }
        assert!(worst.into_iter().all(|e| e < EXACT), "{worst:?}");
    }

    /// numga's `test_position_heading_and_screen_rates_match_hamiltonian_and_christoffel_flows`:
    /// a momentum's local heading lowers back to it; the three formulations give one tangent
    /// and one momentum rate; the heading turns as the Hamiltonian's rates push it; and the
    /// camera's screens and their rates are gauge theory gravity's.
    #[test]
    fn position_heading_and_screen_rates_match_hamiltonian_and_christoffel_flows() {
        let mut draws = rng(23);
        let positions: Vec<D> = (0..5)
            .map(|_| normal_direction(&mut draws) + event(0.0, -3.0, 2.5, -1.8))
            .collect();
        let momenta: Vec<V> = (0..5)
            .map(|_| slices().into_iter().map(|s| s * draws.normal()).sum())
            .collect();
        let orientation = ((z() ^ x()) * 0.25 - (y() ^ z()) * 0.15).exp();
        let mut worst = [0.0; 8];
        for spin_magnitude in [0.0, 0.6, 0.95] {
            let hole = Hole {
                spin: ((xy() * 0.8 - (z() ^ x()) * 0.6) * spin_magnitude).hodge(),
                mass: 1.0,
            };
            for (position, momentum) in positions.iter().zip(&momenta) {
                let geometry = field(*position, hole);
                let heading = local(&geometry, *momentum);
                let recovered = covector_momentum(*position, heading, hole);
                worst[0] = larger(worst[0], recovered.max_abs_diff(momentum));

                let (tangent, turn) = flow(*position, heading, hole);
                let ray = Ray {
                    event: *position,
                    momentum: *momentum,
                };
                let (gauge_rate, metric_rate) = (rates(ray, hole), metric::rates(ray, hole));
                worst[1] = larger(worst[1], tangent.max_abs_diff(&gauge_rate.event));
                worst[2] = larger(worst[2], tangent.max_abs_diff(&metric_rate.event));
                worst[3] = larger(
                    worst[3],
                    gauge_rate.momentum.max_abs_diff(&metric_rate.momentum),
                );

                // The heading is the frame's image of the raised momentum: its rate is the
                // frame's change along the tangent on the raised momentum, and the frame's
                // image of the raised momentum rate.
                let null_plane = geometry.null_plane();
                let raw = -momentum.hodge();
                let null_change = geometry.null_gradient.of(gauge_rate.event);
                let reading = (null_plane & raw).s();
                let frame_rate_on_raw = geometry.null
                    * ((geometry.profile_gradient & gauge_rate.event).s() * reading)
                    + null_change * (geometry.profile * reading)
                    + geometry.null * (geometry.profile * (-null_change.hodge() & raw).s());
                let expected =
                    frame_rate_on_raw + local_frame(&geometry).of(-gauge_rate.momentum.hodge());
                worst[4] = larger(
                    worst[4],
                    (-turn.commutator(heading)).max_abs_diff(&expected),
                );
            }

            let (eye, size, half_view) = (positions[0], [5, 1], 0.3);
            let gauge_rays = camera_rays(eye, orientation, size, half_view, hole);
            let coframe_rays = camera_state(eye, orientation, size, half_view, hole);
            for (ray, local_ray) in gauge_rays.into_iter().zip(coframe_rays) {
                let gauge_ray = PolarizedRay {
                    ray,
                    screen: camera_screen(ray, orientation, hole),
                };
                let Polarized { heading, screen } = local_ray.carried;
                worst[5] = larger(worst[5], screen.max_abs_diff(&gauge_ray.screen));
                let (tangent, turn) = camera_flow(eye, heading, hole);
                let gauge_rate = polarized_rates(gauge_ray, hole);
                worst[6] = larger(worst[6], tangent.max_abs_diff(&gauge_rate.ray.event));
                worst[7] = larger(
                    worst[7],
                    (-turn.commutator(screen)).max_abs_diff(&gauge_rate.screen),
                );
            }
        }
        assert!(worst.into_iter().all(|e| e < EXACT), "{worst:?}");
    }

    /// numga's `test_lie_rotor_stepping_preserves_exact_nullity_and_matches_three_way_trajectories`.
    #[test]
    fn lie_rotor_stepping_preserves_exact_nullity_and_matches_three_way_trajectories() {
        let hole = Hole::about_z(0.8, 1.0);
        let origins = [-8.0, -6.5, 7.0, 8.0].map(|offset| along_x() * -12.0 + along_y() * offset);
        let screens = camera_state(origins[0], Rotor::identity(), [origins.len(), 1], 0.3, hole);

        // One Lie step keeps the heading null and the screen orthonormal to rounding.
        let (mut null_error, mut screen_error) = (0.0, 0.0);
        for (origin, camera_ray) in origins.into_iter().zip(screens) {
            let start = LocalRay {
                event: origin,
                carried: Polarized {
                    heading: initial_heading(origin, along_x(), hole),
                    screen: camera_ray.carried.screen,
                },
            };
            let stepped = lie_runge_kutta(|e, h| flow(e, h, hole), start, 0.2);
            null_error = larger(null_error, squared(stepped.carried.heading).abs());
            screen_error = larger(screen_error, screen_defect(stepped.carried.screen));
        }
        assert!(
            null_error < EXACT && screen_error < EXACT,
            "{null_error:e} {screen_error:e}"
        );

        let (step_size, steps, stop_fraction) = (0.05, 40, 0.8);
        let (mut null_error, mut metric_error, mut coframe_error) = (0.0, 0.0, 0.0);
        for origin in origins {
            let start = Ray {
                event: origin,
                momentum: initial_momentum(origin, along_x(), hole),
            };
            let local_start = LocalRay {
                event: origin,
                carried: initial_heading(origin, along_x(), hole),
            };
            let gauge_path = trace(start, hole, step_size, steps, stop_fraction, rates);
            let metric_path = trace(start, hole, step_size, steps, stop_fraction, metric::rates);
            let coframe_path =
                trace_rotor(local_start, hole, step_size, steps, stop_fraction, flow);
            for ((a, b), c) in gauge_path.zip(metric_path).zip(coframe_path) {
                null_error = larger(null_error, squared(c.carried).abs());
                metric_error = larger(metric_error, a.event.max_abs_diff(&b.event));
                coframe_error = larger(coframe_error, a.event.max_abs_diff(&c.event));
            }
        }
        assert!(null_error < 1e-12, "{null_error:e}");
        assert!(metric_error < 1e-13, "{metric_error:e}");
        // The Lie steps and the Runge–Kutta steps differ in the fourth order.
        assert!(coframe_error < 1e-8, "{coframe_error:e}");
    }

    /// numga's comparison camera, 28 M from the hole and 1.2 rad from its spin axis, at the
    /// test's 6 x 4 pixels: the hole, the camera's orientation and eye, and the disk.
    fn comparison_camera() -> (Hole, Rotor, D, Disk) {
        let hole = Hole::about_z(0.8, 1.0);
        let orientation = ((z() ^ x()) * -0.6).exp();
        let disk = Disk {
            normal: z(),
            orbit: xy(),
            inner_radius: innermost_stable_orbit(xy(), hole),
            outer_radius: 12.0,
            depth: 4.0,
        };
        (hole, orientation, (orientation >> along_z()) * 28.0, disk)
    }

    /// The camera's rays as each formulation starts them: gauge theory gravity's with their
    /// local screens, the metric's with their coordinate screens, the coframe's.
    #[allow(clippy::type_complexity)]
    fn camera_starts(
        size: [usize; 2],
        half_view: f64,
    ) -> (
        Vec<PolarizedRay>,
        Vec<PolarizedRay>,
        Vec<LocalRay<Polarized>>,
    ) {
        let (hole, orientation, eye, _) = comparison_camera();
        let gauge_rays: Vec<_> = camera_rays(eye, orientation, size, half_view, hole)
            .into_iter()
            .map(|ray| PolarizedRay {
                ray,
                screen: camera_screen(ray, orientation, hole),
            })
            .collect();
        let metric_rays = metric::camera_rays(eye, orientation, size, half_view, hole)
            .into_iter()
            .map(|ray| PolarizedRay {
                ray,
                screen: metric::camera_screen(ray, orientation, hole),
            })
            .collect();
        let coframe_rays = camera_state(eye, orientation, size, half_view, hole);
        (gauge_rays, metric_rays, coframe_rays)
    }

    /// numga's `test_polarized_camera_images_and_three_panel_renders_agree_across_all_three_formulations`,
    /// without its drawings: the 6 x 4 camera by the three formulations, 180 steps of a tenth
    /// of the radius. The escaped rays' headings are null and their screens orthonormal to
    /// rounding; the same pixels meet the disk and the sky; the temperatures and the power
    /// through four analyzers agree to the steps' accuracy.
    #[test]
    fn polarized_camera_images_agree_across_all_three_formulations() {
        let (hole, _, eye, disk) = comparison_camera();
        let (step_fraction, steps, capture, escape) = (0.1, 180, 1.68, 60.0);
        let (gauge_rays, metric_rays, coframe_rays) = camera_starts([6, 4], 0.35);
        let analyzers: [V; 4] = core::array::from_fn(|k| {
            let angle = core::f64::consts::PI * k as f64 / 4.0;
            (xy() * (-angle / 2.0)).exp() >> x()
        });
        let seen = |event: D, momentum: V, radius: f64| {
            frequency_ratio(event, momentum, eye, xy(), hole)
                * disk_temperature(radius, xy(), hole, 58_500.0)
        };
        let (mut null_error, mut screen_error) = (0.0, 0.0);
        let (mut metric_temperature, mut coframe_temperature) = (0.0, 0.0);
        let (mut metric_power, mut coframe_power) = (0.0, 0.0);
        let (mut crossings, mut escaped) = (0, 0);
        for ((a, b), c) in gauge_rays.into_iter().zip(metric_rays).zip(coframe_rays) {
            let first = camera_trace(a, hole, step_fraction, steps, polarized_rates);
            let second = camera_trace(b, hole, step_fraction, steps, metric::polarized_rates);
            let third = camera_trace_rotor(c, hole, step_fraction, steps);
            let (gauge_image, _) = resolve(first, &disk, escape, capture, hole);
            let (metric_image, _) = resolve(second, &disk, escape, capture, hole);
            let (coframe_image, end) = resolve(third, &disk, escape, capture, hole);

            if coframe_image.sky.is_some() {
                let heading = end.carried.heading;
                let energy = (crate::kerr::t() & heading).s();
                null_error = larger(null_error, (squared(heading) / (energy * energy)).abs());
                screen_error = larger(screen_error, screen_defect(end.carried.screen));
                escaped += 1;
            }

            // The same pixels meet the disk, as often, and the sky.
            assert_eq!(gauge_image.disk.len(), metric_image.disk.len());
            assert_eq!(gauge_image.disk.len(), coframe_image.disk.len());
            assert_eq!(gauge_image.sky.is_some(), coframe_image.sky.is_some());

            let triples = gauge_image.disk.iter().zip(&metric_image.disk);
            for ((p, q), r) in triples.zip(&coframe_image.disk) {
                let (gauge_ray, metric_ray) = (p.state.ray, q.state.ray);
                let Polarized { heading, screen } = r.state.carried;
                let momentum = covector_momentum(r.state.event, heading, hole);
                let gauge_seen = seen(gauge_ray.event, gauge_ray.momentum, p.radius);
                let metric_seen = seen(metric_ray.event, metric_ray.momentum, q.radius);
                let coframe_seen = seen(r.state.event, momentum, r.radius);
                metric_temperature = larger(metric_temperature, (gauge_seen - metric_seen).abs());
                coframe_temperature =
                    larger(coframe_temperature, (gauge_seen - coframe_seen).abs());

                let gauge_heading = local(&field(gauge_ray.event, hole), gauge_ray.momentum);
                let gauge_light =
                    coherency(gauge_ray.event, gauge_heading, p.state.screen, z(), 0.8);
                let metric_light = metric::disk_coherency(
                    metric_ray.event,
                    metric_ray.momentum,
                    q.state.screen,
                    z(),
                    hole,
                    0.8,
                );
                let coframe_light = coherency(r.state.event, heading, screen, z(), 0.8);
                for analyzer in analyzers {
                    let passed = transmitted(gauge_light, analyzer);
                    metric_power = larger(
                        metric_power,
                        (passed - transmitted(metric_light, analyzer)).abs(),
                    );
                    coframe_power = larger(
                        coframe_power,
                        (passed - transmitted(coframe_light, analyzer)).abs(),
                    );
                }
                crossings += 1;
            }
        }
        // The camera sees both: the checks below are not empty.
        assert!(crossings > 0 && escaped > 0, "{crossings} {escaped}");
        assert!(
            null_error < 1e-12 && screen_error < 1e-12,
            "{null_error:e} {screen_error:e}"
        );
        // K: the first two take the same steps in other variables, the Lie steps other ones.
        assert!(metric_temperature < 1e-4, "{metric_temperature:e}");
        assert!(coframe_temperature < 20.0, "{coframe_temperature:e}");
        assert!(metric_power < 2e-3, "{metric_power:e}");
        assert!(coframe_power < 5e-3, "{coframe_power:e}");
    }

    /// The time the three formulations take for one camera frame, at the scene's steps (a
    /// fifth of the radius, at most 720) and 48 x 32 pixels, on one thread.
    #[test]
    #[ignore = "a measurement, printed with --nocapture, not a check"]
    fn time_per_frame_of_the_three_formulations() {
        use std::time::Instant;
        let (hole, _, _, disk) = comparison_camera();
        let (step_fraction, steps, escape) = (0.2, 720, 100.0);
        let capture = 1.05 * hole.horizon();
        let (gauge_rays, metric_rays, coframe_rays) = camera_starts([48, 32], 0.35);
        let mut times = [f64::INFINITY; 3];
        let mut counts = [0; 3];
        for _ in 0..3 {
            let clock = Instant::now();
            counts[0] = gauge_rays
                .iter()
                .map(|ray| camera_trace(*ray, hole, step_fraction, steps, polarized_rates))
                .map(|trace| resolve(trace, &disk, escape, capture, hole).0.disk.len())
                .sum();
            times[0] = times[0].min(clock.elapsed().as_secs_f64());
            let clock = Instant::now();
            counts[1] = metric_rays
                .iter()
                .map(|ray| camera_trace(*ray, hole, step_fraction, steps, metric::polarized_rates))
                .map(|trace| resolve(trace, &disk, escape, capture, hole).0.disk.len())
                .sum();
            times[1] = times[1].min(clock.elapsed().as_secs_f64());
            let clock = Instant::now();
            counts[2] = coframe_rays
                .iter()
                .map(|ray| camera_trace_rotor(*ray, hole, step_fraction, steps))
                .map(|trace| resolve(trace, &disk, escape, capture, hole).0.disk.len())
                .sum();
            times[2] = times[2].min(clock.elapsed().as_secs_f64());
        }
        println!(
            "48 x 32 rays, best of 3: gauge {:.1} ms, metric {:.1} ms, coframe {:.1} ms; crossings {counts:?}",
            times[0] * 1e3,
            times[1] * 1e3,
            times[2] * 1e3,
        );
    }
}
