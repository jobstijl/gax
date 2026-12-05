//! The math: a carrier's drift under a drive in a magnetic field, the response of a mix of
//! carriers, the drives inside an endless bar, and the steady potentials of a triangulated
//! conductor between two contacts. No drawing.
//!
//! A carrier is a `Parcel`, its charge along time and its entropy. The magnetic bivector and
//! the drive commuted with a moving carrier, `(magnetic + drive).commutator(parcel + valence *
//! velocity)`, are the electric push, the thermal push and the Lorentz turning in one, and the
//! turning does no work; Drude's steady drift inverts the scaled rotor `1 - valence * mobility
//! * magnetic - skew * spin_plane` of the plane. A velocity joined with its parcel is the
//! flux of charge and entropy. Reversing the field reverses the rotors and takes the response
//! to its adjugate (Onsager and Casimir), and the dissipation `drive & flux` stays positive.

use gax::field::{Field, SparseMap};
use gax_numga_examples::shared::thermodynamics_transport::{
    Cell, Drive, Flux, Magnetic, Parcel, Potential, Response, Scalar, Sheet, Spatial, Turn,
    Upright, entropy, outflow, s, t, time, x, x_direction, y,
};

/// A carrier's drift from the drive on it (numga's `DriftMap`).
pub type DriftMap = Spatial<(Drive,)>;

/// A kind of carrier: its charge, its entropy per charge, its mobility, and the tangent of
/// the angle its skew scattering turns it by in the spin plane.
#[derive(Clone, Copy, Debug)]
pub struct Carrier {
    pub valence: f64,
    pub entropy_per_charge: f64,
    pub mobility: f64,
    pub skew: f64,
}

impl Carrier {
    /// The carrier as an amount: its charge along time, with its entropy.
    pub fn parcel(&self) -> Parcel {
        (time() + entropy() * self.entropy_per_charge) * self.valence
    }
}

/// The plane of the field and of the spins, `xy`.
pub fn spin_plane() -> Magnetic {
    Magnetic::new(1.0)
}

/// The basis drives: a fall of the electrochemical potential or of the temperature along `x`
/// or `y`.
pub fn xt() -> Drive {
    x() ^ t()
}

pub fn xs() -> Drive {
    x() ^ s()
}

pub fn yt() -> Drive {
    y() ^ t()
}

pub fn ys() -> Drive {
    y() ^ s()
}

/// A carrier's scaled Hall rotor: the collisions' drag, the magnetic turning and the skew
/// scattering in one.
pub fn hall_rotor(magnetic: Magnetic, carrier: &Carrier) -> Turn {
    let turning = magnetic * (carrier.valence * carrier.mobility) + spin_plane() * carrier.skew;
    Turn::new(1.0, 0.0) - turning.cast::<Turn>()
}

/// numga's `drifts`: the steady balance of the collisions' drag, the Lorentz turning and the
/// skew scattering, a drive to the carrier's drift.
pub fn drift(magnetic: Magnetic, carrier: &Carrier) -> DriftMap {
    // The drive commuted with the parcel at rest is the push on it; the field commuted with
    // its drift is the turning, which the rotor holds.
    let rest_push = Drive::slot().commutator(carrier.parcel());
    (hall_rotor(magnetic, carrier).inverse() * (rest_push * carrier.mobility)).cast::<Spatial>()
}

/// numga's `response`: the carriers' drifts joined with their parcels, weighted by their
/// densities, with the lattice's conduction of heat.
pub fn response(
    magnetic: Magnetic,
    carriers: &[Carrier; 2],
    densities: [f64; 2],
    conductivity: f64,
) -> Response {
    let lattice = (Drive::slot().commutator(entropy()) & entropy()) * conductivity;
    carriers
        .iter()
        .zip(densities)
        .map(|(carrier, density)| (drift(magnetic, carrier) & carrier.parcel()) * density)
        .fold(lattice.cast::<Flux>(), |sum, r| sum + r.cast::<Flux>())
}

/// numga's `interior`: the drives inside an endless insulated bar under a unit current
/// without a fall of temperature along it, and under a unit fall of temperature without a
/// current: four readings of a drive (the charge flux and the thermal fall along the bar, the
/// charge and the entropy flux across it) are one map on drives, solved for each.
pub fn interior(response: Response) -> [Drive; 2] {
    let flux = response.of(Drive::slot());
    let conditions = xt() * (xt() & flux)
        + xs() * (Drive::slot() & (x_direction() & entropy()))
        + yt() * (yt() & flux)
        + ys() * (ys() & flux);
    [conditions.solve(xt()), conditions.solve(xs())]
}

/// numga's `steady_potentials`: the vertex potentials with no net outflow of charge or
/// entropy from the free dual cells, under a `current` at one temperature and under a
/// `temperature_difference` with the circuit open. A unit fall of each potential between
/// the contacts gives two states; the charge leaving the high contact's cells in each is its
/// current, and the two combine to the current asked for, or to none.
pub fn steady_potentials(
    vertex_outflow: &SparseMap<Cell>,
    high_contacts: &[usize],
    low_contacts: &[usize],
    current: f64,
    temperature_difference: f64,
) -> [Field<Potential>; 2] {
    let (n, _) = vertex_outflow.shape();
    let sign = |v: usize| {
        f64::from(u8::from(high_contacts.contains(&v)))
            - f64::from(u8::from(low_contacts.contains(&v)))
    };
    let free: Vec<usize> = (0..n).filter(|&v| sign(v) == 0.0).collect();
    // The free potentials put at their vertices; its adjugate reads the free cells' parcels.
    let put = SparseMap::from_triples(
        free.iter()
            .enumerate()
            .map(|(k, &v)| (v, k, Potential::slot())),
        (n, free.len()),
    );
    let read = put.adjugate();
    let factors = read
        .compose(&vertex_outflow.compose(&put))
        .factor()
        .expect("a conductor between two contacts");
    let basis = [t(), s()].map(|unit| {
        let contacts = Field::from_fn(n, |v| unit * (sign(v) / 2.0));
        let load = read.of(&vertex_outflow.of(&contacts)).map(|p| -p);
        let potentials = &contacts + &put.of(&factors.solve(&load));
        let leaving = vertex_outflow.of(&potentials);
        let entering: f64 = high_contacts
            .iter()
            .map(|&v| (t() & leaving.site(v)).s())
            .sum();
        (potentials, entering)
    });
    let [
        (unit_electric, electric_current),
        (unit_thermal, thermal_current),
    ] = basis;
    let open = unit_thermal.zip_with(&unit_electric, |thermal, electric| {
        (thermal - electric * (thermal_current / electric_current)) * temperature_difference
    });
    [
        unit_electric.map(|p| p * (current / electric_current)),
        open,
    ]
}

/// A steady state of a conductor: the carriers' densities, and under the current and under
/// the heating the vertex potentials and each carrier's drift on every triangle.
pub struct Steady {
    pub densities: [f64; 2],
    pub electric: Field<Potential>,
    #[cfg_attr(not(test), allow(dead_code))] // the drawing is heat-driven; the tests read these
    pub electric_drifts: [Field<Spatial>; 2],
    pub thermal: Field<Potential>,
    pub thermal_drifts: [Field<Spatial>; 2],
}

/// A conductor between two contacts, with its triangles' areas and gradients.
pub struct Conductor {
    pub sheet: Sheet,
    pub areas: Field<Scalar>,
    pub gradients: [Field<Upright>; 3],
    pub high_contacts: Vec<usize>,
    pub low_contacts: Vec<usize>,
}

impl Conductor {
    pub fn new(sheet: Sheet, high_contacts: Vec<usize>, low_contacts: Vec<usize>) -> Conductor {
        let (areas, gradients) = sheet.triangles();
        Conductor {
            sheet,
            areas,
            gradients,
            high_contacts,
            low_contacts,
        }
    }

    /// The drive on each triangle from the vertex potentials: minus their gradient.
    pub fn drives(&self, potentials: &Field<Potential>) -> Field<Drive> {
        let at = self.sheet.topology.incidence(2, 0);
        let corners = [0, 1, 2].map(|k| at.pick(k, potentials));
        Field::from_fn(at.outputs(), |f| {
            let gradient = |k: usize| self.gradients[k].site(f) ^ corners[k].site(f);
            -(gradient(0) + gradient(1) + gradient(2))
        })
    }

    /// numga's `steady_states`, a frame of it: the steady state in the field `magnetic` of
    /// the carriers at their densities, under the `current` and under the
    /// `temperature_difference`.
    pub fn steady(
        &self,
        magnetic: Magnetic,
        carriers: &[Carrier; 2],
        densities: [f64; 2],
        conductivity: f64,
        current: f64,
        temperature_difference: f64,
    ) -> Steady {
        let uniform = response(magnetic, carriers, densities, conductivity);
        let responses = Field::from_fn(self.areas.len(), |_| uniform);
        let vertex_outflow = outflow(&self.sheet, &self.areas, &self.gradients, &responses);
        let [electric, thermal] = steady_potentials(
            &vertex_outflow,
            &self.high_contacts,
            &self.low_contacts,
            current,
            temperature_difference,
        );
        let drifts = carriers.each_ref().map(|carrier| drift(magnetic, carrier));
        let carried = |potentials: &Field<Potential>| {
            let drives = self.drives(potentials);
            drifts.map(|d| drives.map(|drive| d.of(drive)))
        };
        Steady {
            densities,
            electric_drifts: carried(&electric),
            thermal_drifts: carried(&thermal),
            electric,
            thermal,
        }
    }
}
