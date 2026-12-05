//! The plates' stress and the light through them: numga's `core.py`.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use gax::sta::{Bivector, Even, Vector, intrinsic};
use gax::{Complex, Unit, vga2d};

/// Each coefficient's pair of amplitudes, the field now and a quarter period later.
pub type C = Complex<f64>;
/// A direction in the plate (numga's `Planar`): a position, or the traction across a cut;
/// an antivector, intrinsic, of the blades `yzt zxt`.
pub type Planar = intrinsic::Trivector;
/// A cut through the plate: a plane, extrinsic, of the blades `x y`. A force is a form of the
/// same kind, which reads the work it does along a direction.
pub type Cut = Vector;
/// The stress: the traction across each cut.
pub type Stress = intrinsic::Trivector<(Vector,)>;
/// The electric field, with its two amplitudes.
pub type Field = Bivector<(), C>;
/// An optical component: a map on fields.
pub type OpticalMap = Bivector<(Bivector,), C>;
/// A real map on fields, before its delays.
pub type Projector = Bivector<(Bivector,)>;
pub type Rotor = Unit<Even>;

pub fn x() -> Cut {
    Vector::new(1.0, 0.0, 0.0, 0.0)
}
pub fn y() -> Cut {
    Vector::new(0.0, 1.0, 0.0, 0.0)
}
pub fn t() -> Vector {
    Vector::new(0.0, 0.0, 0.0, 1.0)
}

/// A direction in the plate from its coordinates along `x*` and `y*`.
pub fn planar(along_x: f64, along_y: f64) -> Planar {
    x().hodge() * along_x + y().hodge() * along_y
}

/// The direction in time of an observer at rest with the plate, `−t*`, which pairs to one
/// with `t`.
pub fn time() -> intrinsic::Trivector {
    -t().hodge()
}

/// A turn in the plate by `angle`, from `x` towards `y`.
pub fn turn(angle: f64) -> Rotor {
    ((x() ^ y()) * (-angle / 2.0)).exp()
}

/// An eighth and a quarter of a turn in the plate.
pub fn eighth_turn() -> Rotor {
    turn(FRAC_PI_4)
}
pub fn quarter_turn() -> Rotor {
    turn(FRAC_PI_2)
}

/// The plate's cuts in spacetime: VGA2D's `e1, e2` as `x, y`, the inclusion of the plane's
/// algebra by generator names (ADR-057). The principal stresses are an eigenproblem of the
/// plate's two cuts, not of all of spacetime's vectors.
pub fn plate_cuts() -> Vector<(vga2d::Vector,)> {
    Vector::from_subalgebra(vga2d::Vector::slot())
}

/// The dyad `a (cut ∨ b)`, the cut left open.
pub fn dyad(a: Planar, b: Planar) -> Stress {
    a * (Cut::slot() & b)
}

/// The cut across a direction: numga's `dual_inverse`, the inverse of the Hodge dual.
pub fn across(direction: Planar) -> Cut {
    direction.hodge_inverse()
}

/// The stress of a disk of the given radius about the origin, pressed at the rim points
/// `contacts` by the point loads `forces` (per unit of thickness), which are in balance: the sum
/// of Flamant's spreads, one per load, and an isotropic tension. Each direction away from a
/// load carries a traction along itself, in proportion to the work `force ∨ radial` the force
/// does along it and falling off as the distance. On the rim each spread presses in proportion
/// to the chord from its load, so loads in balance leave a uniform pressure there, which the
/// tension takes away.
pub fn disk_stress(position: Planar, radius: f64, contacts: &[Planar], forces: &[Cut]) -> Stress {
    let loads = contacts.iter().zip(forces);
    let spreads: Stress = loads
        .clone()
        .map(|(contact, force)| {
            let offset = position - *contact;
            let distance = offset.antinorm();
            let radial = offset * distance.recip();
            dyad(radial, radial) * (-(2.0 / PI) * (*force & radial).s() / distance)
        })
        .sum();
    let work: f64 = loads.map(|(contact, force)| (*force & *contact).s()).sum();
    // The isotropic stress: the traction straight across every cut.
    spreads + Cut::slot().hodge() * (-work / (TAU * radius * radius))
}

/// Kirsch's stress at a position outside a circular hole of the given radius about the origin,
/// under any uniform symmetric remote stress. At the rim the radial traction vanishes; far away
/// the stress is the remote one.
pub fn kirsch_stress(position: Planar, radius: f64, remote: Stress) -> Stress {
    let distance = position.antinorm();
    let radial = position * distance.recip();
    let tangent = quarter_turn() >> radial;
    let ratio = (radius / distance).powi(2);
    // The cuts across the radial and tangential directions: where the metric enters.
    let (radial_cut, tangent_cut) = (across(radial), across(tangent));
    // The remote traction map resolved on those cuts; the mean is half the stress form's
    // trace, read on the plate's orthonormal cuts.
    let reading = |a: Cut, b: Cut| (a & remote.of(b)).s();
    let mean = (reading(x(), x()) + reading(y(), y())) / 2.0;
    let anisotropy = reading(radial_cut, radial_cut) - mean;
    let shear = reading(radial_cut, tangent_cut);
    let radial_stress =
        mean * (1.0 - ratio) + anisotropy * (1.0 - 4.0 * ratio + 3.0 * ratio * ratio);
    let tangential_stress = mean * (1.0 + ratio) - anisotropy * (1.0 + 3.0 * ratio * ratio);
    let shear_stress = shear * (1.0 + 2.0 * ratio - 3.0 * ratio * ratio);
    dyad(radial, radial) * radial_stress
        + dyad(tangent, tangent) * tangential_stress
        + (dyad(radial, tangent) + dyad(tangent, radial)) * shear_stress
}

/// The principal stresses, from least to greatest, and their directions: the eigenvectors of
/// the stress form against the metric, on the plate's cuts, are the principal cuts, and the
/// directions are across them.
pub fn principal_stresses(stress: Stress) -> ([f64; 2], [Planar; 2]) {
    let cuts = plate_cuts();
    let form = (Cut::slot() & stress.of(Cut::slot())).of_both(cuts, cuts);
    let metric = (Cut::slot() | Cut::slot()).of_both(cuts, cuts);
    let (principal, principal_cuts) = form.eigh(metric);
    (principal, principal_cuts.map(|c| cuts.of(c).hodge()))
}

/// The plane a direction sweeps through the observer's time, which reads the field along it.
pub fn swept(direction: Planar) -> intrinsic::Bivector {
    direction & time()
}

/// The field along a direction, the dual of the plane the direction sweeps in time: the
/// vacuum's identification of a direction with the field along it, pairing to one with that
/// plane for a unit direction.
pub fn axis_field(direction: Planar) -> Bivector {
    swept(direction).hodge()
}

/// The field along `a`, weighted by the field's pairing with the plane `b` sweeps in time;
/// with a unit axis twice, the polarizer that keeps the field's component along the axis.
pub fn polarizer(a: Planar, b: Planar) -> Projector {
    axis_field(a) * (Bivector::slot() & swept(b))
}

/// A real map on fields with its two amplitudes.
pub fn complex(m: Projector) -> OpticalMap {
    m.map_coefs(C::real)
}

/// The optics that leave every field as it is.
pub fn no_optics() -> OpticalMap {
    complex(Bivector::slot())
}

/// A delay by an angle of the period: it turns both amplitudes alike.
pub fn delay(angle: f64) -> C {
    (C::i() * C::real(angle)).exp()
}

/// Crossed quarter-wave plates an eighth of a turn from a polarizer along `axis`: the plate
/// before the specimen, which makes the polarizer's light circular, and the plate after it,
/// with the fast and slow axes exchanged, which undoes that. A quarter-wave plate delays the
/// field along its slow axis by a quarter period.
pub fn quarter_wave_plates(axis: Planar) -> (OpticalMap, OpticalMap) {
    let fast = eighth_turn() >> axis;
    let slow = quarter_turn() >> fast;
    let plate =
        |fast, slow| complex(polarizer(fast, fast)) + complex(polarizer(slow, slow)).gp(C::i());
    (plate(fast, slow), plate(slow, fast))
}

/// The amplitude of each of the plate's two paths: the `incident` field splits over the
/// principal `directions`, `exit_optics` carries each part on, and the analyser along
/// `analyser` reads it. The paths do not depend on the load or on the wavelength, only on where
/// the principal directions lie.
pub fn principal_paths(
    directions: [Planar; 2],
    incident: Field,
    exit_optics: OpticalMap,
    analyser: Planar,
) -> [C; 2] {
    let read = swept(analyser).map_coefs(C::real);
    directions.map(|d| {
        let principal_field = complex(polarizer(d, d)).of(incident);
        (exit_optics.of(principal_field) & read).s()
    })
}

/// The share of the light the analyser passes: each path's amplitude delayed by its principal
/// stress times `delay_per_stress`, the angle of the period a unit of stress delays the light of
/// one wavelength by, and the two added. The intensity is the sum of the squares of the field
/// now and a quarter period later, so only the difference of the delays reaches it.
pub fn transmitted(principal: [f64; 2], paths: [C; 2], delay_per_stress: f64) -> f64 {
    let [a, b] = [0, 1].map(|k| paths[k] * delay(principal[k] * delay_per_stress));
    (a + b).norm_sqr()
}
