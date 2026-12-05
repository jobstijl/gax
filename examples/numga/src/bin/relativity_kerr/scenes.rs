//! numga's `kerr/scenarios.py`: equatorial rays as the spin sweeps, and a coordinate-static
//! camera looking at a thin disk around a spinning hole.

use crate::coframe::{self, LocalRay, Polarized};
use crate::disk::{
    Coherency, Crossing, Disk, Resolution, coherency, disk_coherency, disk_temperature,
    frequency_ratio, innermost_stable_orbit, resolve,
};
use crate::kerr::{
    D, Hole, PolarizedRay, Ray, Rotor, V, along_x, along_y, along_z, camera_rays, camera_screen,
    camera_trace, initial_momentum, polarized_rates, rates, trace, x, xy, z,
};
use gax_numga_examples::par_map;
use gax_numga_examples::signal::{phasor, tangent};

pub const MASS: f64 = 1.0;
pub const MAX_SPIN: f64 = 0.8 * MASS;
/// The sweep's rays start this far left of the hole, and the view reaches as far.
pub const EXTENT: f64 = 12.0 * MASS;
pub const RAYS: usize = 31;
/// The rays start up to this far to either side of the hole.
const SPREAD: f64 = 8.0 * MASS;
const STEP_SIZE: f64 = 0.1 * MASS;
const STEPS: usize = 400;
/// Captured rays slow down towards this share of the horizon.
const STOP_FRACTION: f64 = 0.8;

pub const CAMERA_SPIN: f64 = 0.8 * MASS;
pub const CAMERA_DISTANCE: f64 = 28.0 * MASS;
/// The camera's tilt from the spin axis, degrees.
const INCLINATION: f64 = 75.0;
/// Half the camera's vertical field of view, degrees.
const HALF_VIEW: f64 = 19.0;
/// Each camera step, as a share of the ray's oblate radius.
const STEP_FRACTION: f64 = 0.2;
const CAMERA_STEPS: usize = 720;
const DISK_OUTER_RADIUS: f64 = 12.0 * MASS;
/// The disk's optical depth straight through its thickness, at its inner edge.
const DISK_DEPTH: f64 = 4.0;
/// `(accretion rate c⁶ / (σ G² M²))^(1/4)`, K.
const DISK_TEMPERATURE_SCALE: f64 = 58_500.0;
const ESCAPE_RADIUS: f64 = 100.0 * MASS;
const POLARIZATION_DEGREE: f64 = 0.8;
/// The coordinate time the disk turns through in one loop of the animation.
pub const FLOW_TIME: f64 = 50.0 * MASS;

/// The hole with spin `spin` in the plane `x ∧ y`.
pub fn hole(spin: f64) -> Hole {
    Hole::about_z(spin, MASS)
}

/// The hole the camera looks at.
pub fn camera_hole() -> Hole {
    hole(CAMERA_SPIN)
}

/// The spin of step `step` of the sweep's `steps`: one sweep from `-MAX_SPIN` to `MAX_SPIN`,
/// which the animation plays forward and back.
pub fn sweep_spin(step: usize, steps: usize) -> f64 {
    let angle = core::f64::consts::PI * step as f64 / steps as f64;
    -MAX_SPIN * phasor(angle).e20()
}

/// The paths of the equatorial rays at one spin: starting at `x = -EXTENT`, heading along
/// `+x`, spread across.
pub fn sweep(spin: f64) -> Vec<Vec<D>> {
    let hole = hole(spin);
    (0..RAYS)
        .map(|i| {
            let offset = -SPREAD + 2.0 * SPREAD * i as f64 / (RAYS - 1) as f64;
            let event = along_x() * -EXTENT + along_y() * offset;
            let start = Ray {
                event,
                momentum: initial_momentum(event, along_x(), hole),
            };
            trace(start, hole, STEP_SIZE, STEPS, STOP_FRACTION, rates)
                .map(|ray| ray.event)
                .collect()
        })
        .collect()
}

/// The camera's orientation: tilted from the spin axis in the plane `z ∧ x`, from `z`
/// towards `x`.
fn orientation() -> Rotor {
    ((z() ^ x()) * -(INCLINATION.to_radians() / 2.0)).exp()
}

/// Where the camera is: on its own `Z` axis.
pub fn eye() -> D {
    (orientation() >> along_z()) * CAMERA_DISTANCE
}

/// The tangent of half the camera's vertical field of view.
pub fn half_view() -> f64 {
    tangent(HALF_VIEW.to_radians())
}

/// The disk in the equatorial plane, its gas orbiting with the hole: the thin disk ends at
/// the innermost stable orbit.
pub fn disk(hole: Hole) -> Disk {
    Disk {
        normal: z(),
        orbit: xy(),
        inner_radius: innermost_stable_orbit(xy(), hole),
        outer_radius: DISK_OUTER_RADIUS,
        depth: DISK_DEPTH,
    }
}

/// Captured inside every photon orbit, where no ray turns back out.
fn capture_radius(hole: Hole) -> f64 {
    1.05 * hole.horizon()
}

/// What each camera pixel's ray met, row by row, its screen transported along.
pub fn camera_resolutions(size: [usize; 2]) -> Vec<Resolution<PolarizedRay>> {
    let hole = camera_hole();
    let disk = disk(hole);
    let rays = camera_rays(eye(), orientation(), size, half_view(), hole);
    par_map(&rays, |ray| {
        let start = PolarizedRay {
            ray: *ray,
            screen: camera_screen(*ray, orientation(), hole),
        };
        let steps = camera_trace(start, hole, STEP_FRACTION, CAMERA_STEPS, polarized_rates);
        resolve(steps, &disk, ESCAPE_RADIUS, capture_radius(hole), hole).0
    })
}

/// A disk crossing as the camera sees it: where (its event and oblate radius), the share
/// of its pixel's light it gives, its observed temperature in K, and its coherency.
#[derive(Clone, Copy, Debug)]
pub struct Glint {
    pub event: D,
    pub radius: f64,
    pub weight: f64,
    pub temperature: f64,
    pub coherency: Coherency,
}

/// The crossing as the camera sees it. The gas orbits with the hole in its equatorial
/// plane, and a blackbody shifted in frequency is a blackbody at the shifted temperature.
pub fn glint(crossing: &Crossing<PolarizedRay>) -> Glint {
    let PolarizedRay { ray, screen } = crossing.state;
    let light = disk_coherency(
        ray.event,
        ray.momentum,
        screen,
        z(),
        camera_hole(),
        POLARIZATION_DEGREE,
    );
    seen(crossing, ray.event, ray.momentum, light)
}

/// A crossing at an event with a momentum and its light's coherency, as the camera sees it.
fn seen<S>(crossing: &Crossing<S>, event: D, momentum: V, coherency: Coherency) -> Glint {
    let hole = camera_hole();
    let shift = frequency_ratio(event, momentum, eye(), xy(), hole);
    let temperature = disk_temperature(crossing.radius, xy(), hole, DISK_TEMPERATURE_SCALE);
    Glint {
        event,
        radius: crossing.radius,
        weight: crossing.weight,
        temperature: shift * temperature,
        coherency,
    }
}

/// What each camera pixel's ray met in the coframe formulation: the same camera, its rays
/// their local null headings, stepped by Lorentz rotors.
pub fn coframe_resolutions(size: [usize; 2]) -> Vec<Resolution<LocalRay<Polarized>>> {
    let hole = camera_hole();
    let disk = disk(hole);
    let rays = coframe::camera_state(eye(), orientation(), size, half_view(), hole);
    par_map(&rays, |ray| {
        let steps = coframe::camera_trace_rotor(*ray, hole, STEP_FRACTION, CAMERA_STEPS);
        resolve(steps, &disk, ESCAPE_RADIUS, capture_radius(hole), hole).0
    })
}

/// A crossing of the coframe's ray as the camera sees it: its heading lowered to the momentum
/// the gas reads, its coherency from the heading and the screen as they are.
pub fn coframe_glint(crossing: &Crossing<LocalRay<Polarized>>) -> Glint {
    let LocalRay { event, carried } = crossing.state;
    let momentum = coframe::covector_momentum(event, carried.heading, camera_hole());
    let light = coherency(
        event,
        carried.heading,
        carried.screen,
        z(),
        POLARIZATION_DEGREE,
    );
    seen(crossing, event, momentum, light)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::tests::shares;

    /// numga's checks of its camera, at 48 x 32 pixels rather than 320 x 213 (the animation's
    /// test traces those): each pixel's light is shared at most once between the disk and the
    /// sky, all of it when its ray escapes; where the rays cross the disk they stay null, to
    /// the integrator's accuracy, and their temperatures are finite and not negative (numga's
    /// GPU notebook's check of its pixels).
    #[test]
    fn scenes_pass_their_checks() {
        let image = camera_resolutions([48, 32]);
        for ((disk, sky), r) in shares(&image).iter().zip(&image) {
            assert!(disk + sky <= 1.0 + 1e-13);
            if r.sky.is_some() {
                assert!((disk + sky - 1.0).abs() < 1e-13);
            }
        }
        let hole = camera_hole();
        for crossing in image.iter().flat_map(|r| &r.disk) {
            let ray = crossing.state.ray;
            // numga's tolerance: the camera's steps are a fifth of the oblate radius.
            assert!((ray.momentum & rates(ray, hole).event).s().abs() < 7e-2);
            let seen = glint(crossing);
            assert!(seen.temperature.is_finite() && seen.temperature >= 0.0);
        }
    }

    /// The same checks of the coframe's view, at the animation's 96 x 64 pixels (the port's
    /// own: numga's scenes do not trace by the coframe). The rotors keep a heading null at the
    /// ends of its steps, but a crossing is read between two of them, and a blend of two null
    /// headings is not null: the same tolerance as the gauge view's, for the same steps.
    #[test]
    fn the_coframe_view_passes_the_scenes_checks() {
        let image = coframe_resolutions([96, 64]);
        for ((disk, sky), r) in shares(&image).iter().zip(&image) {
            assert!(disk + sky <= 1.0 + 1e-13);
            if r.sky.is_some() {
                assert!((disk + sky - 1.0).abs() < 1e-13);
            }
        }
        let hole = camera_hole();
        assert!(image.iter().any(|r| !r.disk.is_empty()));
        let mut nullity = 0.0;
        for crossing in image.iter().flat_map(|r| &r.disk) {
            let LocalRay { event, carried } = crossing.state;
            let ray = Ray {
                event,
                momentum: coframe::covector_momentum(event, carried.heading, hole),
            };
            let defect = (ray.momentum & rates(ray, hole).event).s().abs();
            nullity = gax_numga_examples::testing::larger(nullity, defect);
            let seen = coframe_glint(crossing);
            assert!(seen.temperature.is_finite() && seen.temperature >= 0.0);
        }
        assert!(nullity < 7e-2, "{nullity}");
    }
}
