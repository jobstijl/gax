//! numga's `orientation/spinning_wheel`: a wheel of three rim masses turning under a push at
//! its rim, beside its mirror image, once in the plane (VGA2D) and once tilted in space
//! (VGA3D).
//!
//! A mass's place relative to the hub and a push are intrinsic antivectors (ADR-051): in the
//! plane an intrinsic vector, in space an intrinsic bivector. The wheel's rate of turning is a
//! `Twist`, the extrinsic bivector of its turning plane, and a mass moves with its place's
//! commutator with the rate. Joining each place to its mass-weighted velocity, the rate left
//! open, sums the inertia, a map `Forque <- Twist`; the momentum is the inertia of the rate,
//! the energy half its pairing with the rate, the torque the handle joined to the push, and
//! the power the torque paired with the rate. A `Forque` is the antibivector: in the plane one
//! number (an intrinsic scalar), in space an intrinsic vector.
//!
//! numga writes this once and instantiates the module for each algebra; here the body is one
//! `macro_rules!`, expanded for `vga2d` and for `vga3d`, because the kinds that play each role
//! differ in size and Rust has no module to instantiate. Both give the same energy and the
//! same power, and the mirror carries each momentum and torque to the mirrored wheel's while
//! the pairings stay: gax's `>>` gives a forque and a twist opposite signs under a reflection.
//!
//! The animation turns the four wheels once: the plane's above, space's below (seen along
//! `-z`, as numga draws it), each beside its mirror image, with the masses' velocities, the
//! push at the handle, and each wheel's momentum, energy and power.

use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Dir2, Dir3, Light, Marker, Point2, Rect, backdrop, caption,
    from_above, palette, run_with,
};

mod wheels {
    use gax::{vga2d, vga3d};

    /// numga's wheel: the rim masses and their angles around the rim, in radians.
    pub const MASSES: [f64; 3] = [1.0, 1.5, 0.5];
    pub const MASS_ANGLES: [f64; 3] = [0.0, 2.1, 4.0];
    /// The strength of the push at the handle, the rate of turning, and the tilt of the wheel
    /// in space out of `xy`.
    pub const PUSH_STRENGTH: f64 = 1.5;
    pub const SPEED: f64 = 3.0;
    pub const TILT_ANGLE: f64 = 0.9;

    /// The time of one turn.
    pub fn period() -> f64 {
        core::f64::consts::TAU / SPEED
    }

    /// numga's `core.py` for one algebra: `$point` is the kind of its antivectors.
    macro_rules! core {
        ($module:ident, $algebra:ident, $point:ident, $what:literal) => {
            #[doc = $what]
            pub mod $module {
                use super::{MASS_ANGLES, PUSH_STRENGTH, SPEED};
                use gax::$algebra::{Forque, Scalar, Twist, Vector, intrinsic};

                /// A place relative to the hub, a velocity or a push: numga's antivector.
                pub type Point = intrinsic::$point;
                /// The map from rates to momenta.
                pub type Inertia = Forque<(Twist,)>;

                /// A wheel: its masses' places, the handle, the push on it and the rate.
                #[derive(Clone, Copy, Debug)]
                pub struct Wheel {
                    pub points: [Point; 3],
                    pub handle: Point,
                    pub push: Point,
                    pub rate: Twist,
                }

                /// What numga's `readings` returns for one wheel.
                #[derive(Clone, Copy, Debug)]
                pub struct Readings {
                    pub momentum: Forque,
                    pub energy: Scalar,
                    pub torque: Forque,
                    pub power: Scalar,
                }

                /// The inertia of point masses: each place joined to its mass-weighted
                /// velocity, the rate left open.
                pub fn inertia(points: &[Point], masses: &[f64]) -> Inertia {
                    points
                        .iter()
                        .zip(masses)
                        .fold(Inertia::zero(), |sum, (p, m)| {
                            sum + (*p & p.commutator(Twist::slot()).gp(*m))
                        })
                }

                /// The wheel's angular momentum, kinetic energy, torque and mechanical power.
                pub fn readings(wheel: &Wheel, masses: &[f64]) -> Readings {
                    let momentum = inertia(&wheel.points, masses).of(wheel.rate);
                    // The handle joined to the push is the torque, paired against the rate.
                    let torque = wheel.handle & wheel.push;
                    Readings {
                        momentum,
                        energy: (momentum & wheel.rate).gp(0.5),
                        torque,
                        power: torque & wheel.rate,
                    }
                }

                /// The velocity of a mass at `place` on a wheel turning at `rate`.
                pub fn velocity(place: Point, rate: Twist) -> Point {
                    place.commutator(rate)
                }

                /// The wheel after turning at its rate for `time` (numga's `turning`): the
                /// places, the handle and the push carried by the turn.
                pub fn turned(wheel: &Wheel, time: f64) -> Wheel {
                    let turn = wheel.rate.gp(-time / 2.0).exp();
                    Wheel {
                        points: wheel.points.map(|p| turn >> p),
                        handle: turn >> wheel.handle,
                        push: turn >> wheel.push,
                        rate: wheel.rate,
                    }
                }

                /// The image of a wheel in the mirror.
                pub fn reflected(mirror: Vector, wheel: &Wheel) -> Wheel {
                    Wheel {
                        points: wheel.points.map(|p| mirror >> p),
                        handle: mirror >> wheel.handle,
                        push: mirror >> wheel.push,
                        rate: mirror >> wheel.rate,
                    }
                }

                /// numga's `mirrored_wheels`: the wheel turning in `wheel_plane`, its masses
                /// seated around the rim from `spoke`, pushed at the first mass along its
                /// motion; and its image in `mirror`.
                pub fn mirrored_wheels(
                    wheel_plane: Twist,
                    spoke: Point,
                    mirror: Vector,
                ) -> [Wheel; 2] {
                    let points =
                        MASS_ANGLES.map(|angle| wheel_plane.gp(-angle / 2.0).exp() >> spoke);
                    let handle = points[0];
                    let wheel = Wheel {
                        points,
                        handle,
                        push: velocity(handle, wheel_plane).gp(PUSH_STRENGTH),
                        rate: wheel_plane.gp(SPEED),
                    };
                    [wheel, reflected(mirror, &wheel)]
                }
            }
        };
    }

    core!(plane, vga2d, Vector, "The wheel in the plane, VGA2D.");
    core!(space, vga3d, Bivector, "The wheel in space, VGA3D.");

    /// The mirror of the plane: the line `x = 0`, by its normal.
    pub fn plane_mirror() -> vga2d::Vector {
        vga2d::Vector::new(1.0, 0.0)
    }

    /// The mirror of space: the plane `x = 0`, by its normal.
    pub fn space_mirror() -> vga3d::Vector {
        vga3d::Vector::new(1.0, 0.0, 0.0)
    }

    /// The wheel of the plane beside its reflection across `x = 0`: it turns in `xy`, its
    /// first mass at the dual of `x`.
    pub fn wheel_in_the_plane() -> [plane::Wheel; 2] {
        let x = plane_mirror();
        plane::mirrored_wheels(vga2d::Pseudoscalar::new(1.0), x.dual(), x)
    }

    /// The same wheel in space, tilted out of `xy` by `TILT_ANGLE` in `yz`, beside its
    /// reflection across `x = 0`.
    pub fn wheel_in_space() -> [space::Wheel; 2] {
        let x = space_mirror();
        let tilt = vga3d::Bivector::new(1.0, 0.0, 0.0)
            .gp(-TILT_ANGLE / 2.0)
            .exp();
        space::mirrored_wheels(tilt >> vga3d::Bivector::new(0.0, 0.0, 1.0), x.dual(), x)
    }
}

use wheels::*;

/// numga's animation: 81 frames of 40 milliseconds for one turn.
const SECONDS: f32 = 81.0 * 0.04;
/// The samples of a rim.
const RIM: usize = 96;
/// The layout, in rim radii: a hub's distance from the mirror (numga's is 1.3; farther here,
/// for the readings under each wheel), the half height of a panel, and numga's reach of the
/// longest arrow and push's tail beyond the rim.
const SEPARATION: f32 = 2.4;
const HALF_HEIGHT: f32 = 1.6;
const ARROW_REACH: f32 = 0.45;
const PUSH_OFFSET: f32 = 0.12;
/// The masses' colours.
const COLOURS: [Light; 3] = [palette::ORANGE, palette::SKY, palette::PURPLE];

/// A place or a push as the picture shows it: the displacement in the picture's plane.
trait Seen: Copy {
    fn seen(self) -> Point2;
}

impl Seen for plane::Point {
    fn seen(self) -> Point2 {
        self.undual().dir2()
    }
}

impl Seen for space::Point {
    /// From above, along `-z`.
    fn seen(self) -> Point2 {
        from_above(self.undual().dir3())
    }
}

/// One wheel of a panel: its rim, and at the frame's time the masses' places and velocities,
/// the push, and its readings.
struct Side {
    rim: Vec<Point2>,
    places: [Point2; 3],
    velocities: [Point2; 3],
    push: Point2,
    readings: [String; 3],
}

/// The sides of a pair of wheels at `time`, for either algebra.
macro_rules! sides {
    ($name:ident, $module:ident) => {
        fn $name(wheels: &[$module::Wheel; 2], time: f64) -> [Side; 2] {
            wheels.map(|wheel| {
                let now = $module::turned(&wheel, time);
                let r = $module::readings(&wheel, &MASSES);
                let rim = (0..=RIM)
                    .map(|i| period() * i as f64 / RIM as f64)
                    .map(|at| $module::turned(&wheel, at).points[0].seen())
                    .collect();
                Side {
                    rim,
                    places: now.points.map(Seen::seen),
                    velocities: now.points.map(|p| $module::velocity(p, now.rate).seen()),
                    push: now.push.seen(),
                    readings: [
                        format!("MOMENTUM {:+.2?}", r.momentum.c),
                        format!("TORQUE {:+.2?}", r.torque.c),
                        format!("ENERGY {:.2}  POWER {:+.2}", r.energy.s(), r.power.s()),
                    ],
                }
            })
        }
    };
}

sides!(plane_sides, plane);
sides!(space_sides, space);

/// The four wheels: the plane's and space's, each with its mirror image.
struct Scene {
    plane: [plane::Wheel; 2],
    space: [space::Wheel; 2],
}

fn scene() -> Scene {
    Scene {
        plane: wheel_in_the_plane(),
        space: wheel_in_space(),
    }
}

/// A pair of wheels in `rect`: the mirror dashed, each wheel's rim, spokes, masses (sized by
/// mass), their velocities, and the push at the handle.
fn panel(c: &mut Canvas, rect: Rect, title: &str, sides: &[Side; 2]) {
    let ax = Axes::equal(rect, Point2::xy(0.0, 0.0), HALF_HEIGHT);
    ax.dashed(
        c,
        &[ax.at(0.5, 0.0), ax.at(0.5, 1.0)],
        1.5,
        7.0,
        palette::INK.faded(0.35),
    );
    ax.text(
        c,
        ax.at(0.5, 0.93),
        title,
        11.0,
        palette::INK.faded(0.6),
        Align::Center,
    );
    // The arrows' scale: the longest velocity and the longest push reach `ARROW_REACH`.
    let longest = |arrows: &mut dyn Iterator<Item = Point2>| {
        arrows.map(gax::IdealNorm::ideal_norm).fold(1e-12, f32::max)
    };
    let fastest = longest(&mut sides.iter().flat_map(|s| s.velocities));
    let hardest = longest(&mut sides.iter().map(|s| s.push));
    for (k, side) in sides.iter().enumerate() {
        let hub = Point2::xy(SEPARATION * (2.0 * k as f32 - 1.0), 0.0);
        let rim: Vec<Point2> = side.rim.iter().map(|p| hub + *p).collect();
        ax.polyline(c, &rim, 1.4, palette::GRID.faded(2.5));
        let spokes: Vec<[Point2; 2]> = side.places.iter().map(|p| [hub, hub + *p]).collect();
        ax.stroke(c, &spokes, 1.5, palette::INK.faded(0.3));
        ax.scatter(c, &[hub], Marker::Ring, 8.0, palette::INK.faded(0.6));
        for (((place, velocity), mass), colour) in side
            .places
            .iter()
            .zip(side.velocities)
            .zip(MASSES)
            .zip(COLOURS)
        {
            let at = hub + *place;
            ax.arrow(
                c,
                at,
                at + velocity.gp(ARROW_REACH / fastest),
                2.2,
                8.0,
                colour,
            );
            ax.scatter(c, &[at], Marker::Dot, 8.0 + 6.0 * mass as f32, colour);
        }
        let tail = hub + side.places[0].gp(1.0 + PUSH_OFFSET);
        let tip = tail + side.push.gp(ARROW_REACH / hardest);
        ax.arrow(c, tail, tip, 2.2, 8.0, palette::YELLOW);
        for (row, reading) in side.readings.iter().enumerate() {
            let under = hub - Point2::direction(0.0, 1.18 + 0.17 * row as f32);
            ax.text(c, under, reading, 10.0, palette::INK, Align::Center);
        }
    }
}

fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let time = period() * f64::from(t / SECONDS);
    panel(
        c,
        screen.part(0.02, 0.13, 0.98, 0.55),
        "IN THE PLANE (VGA2D)",
        &plane_sides(&sc.plane, time),
    );
    panel(
        c,
        screen.part(0.02, 0.56, 0.98, 0.98),
        "TILTED IN SPACE, FROM ABOVE (VGA3D)",
        &space_sides(&sc.space, time),
    );
    caption(
        c,
        "A SPINNING WHEEL IN A MIRROR",
        "MOMENTUM AND TORQUE ARE FORQUES AND REVERSE; ENERGY AND POWER, THEIR PAIRINGS WITH \
         THE TWIST, STAY (PUSH IN YELLOW)",
    );
}

fn main() {
    run_with(
        Anim::new("spinning wheel", SECONDS).size(960, 540),
        scene,
        draw,
    );
}

#[cfg(test)]
mod tests {
    use super::wheels::*;
    use gax::vga3d;
    use gax_numga_examples::testing::near;

    /// numga's test for one scene, and after it the checks of its `main()` on that scene.
    macro_rules! checks {
        ($module:ident, $wheels:expr, $mirror:expr) => {{
            let (wheels, mirror) = ($wheels, $mirror);
            let [r, image] = wheels.map(|w| $module::readings(&w, &MASSES));
            // numga's test: the energy is `Σm speed² / 2` on the unit rim and the power
            // `push · speed`, for the wheel and its image, and the mirror carries the momentum
            // and the torque to the image's. A forque's `antinorm` is its norm here.
            let energy = MASSES.iter().sum::<f64>() * SPEED * SPEED / 2.0;
            for r in [r, image] {
                assert!((r.energy.s() - energy).abs() < 1e-9, "{:?}", r.energy);
                assert!(
                    (r.power.s() - PUSH_STRENGTH * SPEED).abs() < 1e-9,
                    "{:?}",
                    r.power
                );
            }
            assert!((image.momentum - (mirror >> r.momentum)).norm() < 1e-9);
            assert!((image.torque - (mirror >> r.torque)).norm() < 1e-9);
            // numga's `main()`: the energy is half the masses times their squared speeds and
            // the power the push along the handle's velocity (numga's `dot` of intrinsic
            // values is gax's `metric`), and both are the same for the wheel and its image.
            for (wheel, r) in wheels.iter().zip([r, image]) {
                let velocities = wheel.points.map(|p| $module::velocity(p, wheel.rate));
                let half_mass_speeds: f64 = velocities
                    .iter()
                    .zip(MASSES)
                    .map(|(v, m)| m * v.metric(*v).s() / 2.0)
                    .sum();
                assert!((r.energy.s() - half_mass_speeds).abs() < 1e-9);
                assert!((r.power.s() - wheel.push.metric(velocities[0]).s()).abs() < 1e-9);
            }
            assert!(near(image.energy, r.energy, 1e-9));
            assert!(near(image.power, r.power, 1e-9));
            [r, image]
        }};
    }

    /// numga's `test_wheels_in_the_plane_and_in_space` with the checks of its `main()`, the
    /// last of them that the plane's energies and powers, included in space, are space's.
    #[test]
    fn wheels_in_the_plane_and_in_space() {
        let flat = checks!(plane, wheel_in_the_plane(), plane_mirror());
        let deep = checks!(space, wheel_in_space(), space_mirror());
        for (flat, deep) in flat.iter().zip(deep) {
            let energy: vga3d::Scalar = flat.energy.include();
            let power: vga3d::Scalar = flat.power.include();
            assert!(near(deep.energy, energy, 1e-9));
            assert!(near(deep.power, power, 1e-9));
        }
    }

    /// The readings do not change as the wheel turns, and the image of the turned wheel is
    /// the image turned: numga's `turning` yields the same states for both. The port's own
    /// check, at numga's 81 frames.
    #[test]
    fn the_turned_wheels_keep_their_readings() {
        let wheels = wheel_in_space();
        let [start, _] = wheels.map(|w| space::readings(&w, &MASSES));
        for k in 0..81 {
            let time = period() * f64::from(k) / 81.0;
            let [now, image] = wheels.map(|w| space::turned(&w, time));
            let r = space::readings(&now, &MASSES);
            assert!(near(r.momentum, start.momentum, 1e-12));
            assert!(near(r.energy, start.energy, 1e-12));
            assert!(near(r.power, start.power, 1e-12));
            let mirrored = space::reflected(space_mirror(), &now);
            for (p, q) in image.points.iter().zip(mirrored.points) {
                assert!(near(*p, q, 1e-12));
            }
            assert!(near(image.push, mirrored.push, 1e-12));
        }
    }

    #[test]
    fn a_frame_draws() {
        gax_numga_examples::app::assert_draws_with(super::draw, &super::scene(), 1.0);
    }
}
