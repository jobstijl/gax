//! The math: the cross-section's triangles and their gradients, the magnetic stiffness of an
//! axial potential across a reluctance, the bound current of a remanence, and the induction
//! steps of a coil pulse with an isolated conductor. No drawing.
//!
//! The potential is axial, `A = potential · z`, one number per vertex, so its magnetic field on
//! a triangle is the potential's gradient wedged with `z`: a bivector in a plane through the
//! axis. The magnetic response sends such a field to its excitation (an intrinsic trivector),
//! and `field & response(field)` over the permeability is the stored energy's density; the
//! conduction map sends an electric field along the axis to the current it drives.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;

use crate::spacetime::{
    Bivector, Event, Forque, OriginHyperplane, Scalar, axis, sweep, t, time, x, y, z,
};

/// A field to its excitation (numga's `Excitation- <- Field+`).
pub type Reluctance = Forque<(Bivector,)>;
/// A field to the current it drives (numga's `Current- <- Field+`).
pub type Conduction = Event<(Bivector,)>;

/// The magnetic response of the vacuum to a field in the planes through the axis: each of the
/// two planes reads the field's part in it, and answers along itself.
pub fn magnetic_response() -> Reluctance {
    let planes = [(x() ^ z()).dual(), (y() ^ z()).dual()];
    let [across, up] = planes.map(|plane| plane * (Bivector::slot() & plane));
    across + up
}

/// The response of a material of the given permeability: the vacuum's over the permeability.
pub fn reluctance(permeability: Scalar) -> Reluctance {
    magnetic_response() * permeability.inverse()
}

/// Ohm's law along the axis, for a unit conductivity: the axial electric field read against
/// the axis swept through time, as a current along the axis.
pub fn conduction() -> Conduction {
    axis() * (Bivector::slot() & sweep())
}

/// Each triangle's cross-sectional area: its corners joined with the axis swept through time.
pub fn triangle_areas(topology: &Topology<3>, vertices: &Field<Event>) -> Field<Scalar> {
    let corners = topology.incidence(2, 0);
    (0..topology.len(2))
        .map(|f| {
            let [a, b, c] = [0, 1, 2].map(|k| vertices.site(corners.site(f, k)));
            Scalar::new((a & b & c & sweep()).norm() / 2.0)
        })
        .collect()
}

/// The gradient of each corner's shape function on each triangle: the reading that vanishes on
/// the facing side (its join with the swept axis) and reads one at the corner.
pub fn simplex_gradients(
    topology: &Topology<3>,
    vertices: &Field<Event>,
) -> [Field<OriginHyperplane>; 3] {
    let corners = topology.incidence(2, 0);
    let facing = topology.off(2, 0);
    [0, 1, 2].map(|k| {
        (0..topology.len(2))
            .map(|f| {
                let ends = [0, 1].map(|end| vertices.site(facing[end].site(f, k)));
                let side = (ends[0] & ends[1]) & sweep();
                let height = side & vertices.site(corners.site(f, k));
                (side * height.inverse()).cast::<OriginHyperplane>()
            })
            .collect()
    })
}

/// The magnetic field of a unit potential at corner `k` of triangle `f`.
fn corner_field(gradients: &[Field<OriginHyperplane>; 3], k: usize, f: usize) -> Bivector {
    gradients[k].site(f) ^ z()
}

/// The magnetic field of a potential on each triangle.
#[cfg_attr(not(test), allow(dead_code))] // numga's check of the stored energy
pub fn magnetic_field(
    topology: &Topology<3>,
    gradients: &[Field<OriginHyperplane>; 3],
    potential: &Field<Scalar>,
) -> Field<Bivector> {
    let corners = topology.incidence(2, 0);
    (0..topology.len(2))
        .map(|f| {
            let corner =
                |k: usize| corner_field(gradients, k, f) * potential.site(corners.site(f, k));
            corner(0) + corner(1) + corner(2)
        })
        .collect()
}

/// The magnetic stiffness (`V <- V`): the corners' fields paired across each triangle's
/// reluctance, the permeability of a triangle the mean of its corners'.
pub fn magnetic_stiffness(
    topology: &Topology<3>,
    areas: &Field<Scalar>,
    gradients: &[Field<OriginHyperplane>; 3],
    permeability: &Field<Scalar>,
) -> SparseMap<Scalar> {
    let corners = topology.incidence(2, 0);
    let triangle_permeability = topology.means::<Scalar>(2).weigh(permeability);
    let pairs = (0..topology.len(2)).flat_map(|f| (0..9).map(move |ab| (f, ab / 3, ab % 3)));
    let cells = pairs.map(|(f, a, b)| {
        let response = reluctance(triangle_permeability.site(f));
        let stored = corner_field(gradients, a, f) & response.of(corner_field(gradients, b, f));
        (
            corners.site(f, a),
            corners.site(f, b),
            areas.site(f) * stored,
        )
    });
    SparseMap::from_triples(cells, (topology.len(0), topology.len(0)))
}

/// The load of a permanent magnetization at each vertex: its bound current, integrated. The
/// remanence of a triangle is the mean of its corners'.
pub fn remanent_source(
    topology: &Topology<3>,
    areas: &Field<Scalar>,
    gradients: &[Field<OriginHyperplane>; 3],
    remanence: &Field<Forque>,
) -> Field<Scalar> {
    let corners = topology.incidence(2, 0);
    let triangle_remanence = topology.means::<Scalar>(2).weigh(remanence);
    let loads = (0..3).map(|k| {
        let load: Field<Scalar> = (0..topology.len(2))
            .map(|f| areas.site(f) * (corner_field(gradients, k, f) & triangle_remanence.site(f)))
            .collect();
        corners.map::<Scalar>(k).transpose_with(|c| c).weigh(&load)
    });
    loads.fold(Field::zeros(topology.len(0)), |sum, load| sum + load)
}

/// Two fields of numbers multiplied site by site.
fn times(a: &Field<Scalar>, b: &Field<Scalar>) -> Field<Scalar> {
    a.zip_with(b, |a, b| a * b)
}

/// A cross-section's operators: the triangles' areas and gradients, the vertices' dual areas,
/// the stiffness, the magnet's load, and the reading of the interior vertices.
pub struct Circuit {
    #[cfg_attr(not(test), allow(dead_code))] // the tests hold it against numga's
    pub areas: Field<Scalar>,
    pub dual_areas: Field<Scalar>,
    #[cfg_attr(not(test), allow(dead_code))] // numga's check of the stored energy
    pub gradients: [Field<OriginHyperplane>; 3],
    pub stiffness: SparseMap<Scalar>,
    pub source: Field<Scalar>,
    /// The interior vertices read from all of them (`V_interior <- V`).
    pub reading: SparseMap<Scalar>,
}

impl Circuit {
    pub fn new(
        topology: &Topology<3>,
        vertices: &Field<Event>,
        permeability: &Field<Scalar>,
        remanence: &Field<Forque>,
    ) -> Self {
        let areas = triangle_areas(topology, vertices);
        let around = topology.means::<Scalar>(2).transpose_with(|c| c);
        let gradients = simplex_gradients(topology, vertices);
        Circuit {
            dual_areas: around.weigh(&areas),
            stiffness: magnetic_stiffness(topology, &areas, &gradients, permeability),
            source: remanent_source(topology, &areas, &gradients, remanence),
            reading: SparseMap::selection(&topology.interior(0), topology.len(0)),
            areas,
            gradients,
        }
    }

    /// The potential and the axial current at each vertex across a coil pulse: the static
    /// field of the magnet and the first drive, then one Crank–Nicolson step of
    /// `σ ∂A/∂t + K A = load` per following drive, `step` apart. The conductor is isolated: it
    /// redistributes charge until its net axial current vanishes, so the potential's rate
    /// enters less its mean over the conductor.
    pub fn evolution(
        &self,
        conductivity: &Field<Scalar>,
        coil_load: &Field<Scalar>,
        drive: &[f64],
        step: f64,
    ) -> Vec<(Field<Scalar>, Field<Event>)> {
        let (stiffness, source, reading) = (&self.stiffness, &self.source, &self.reading);
        let extension = reading.transpose_with(|c| c);
        let factored = |operator: &SparseMap<Scalar>| {
            let interior = &(reading * operator) * &extension;
            let factors = (&interior * Scalar::slot()).factor();
            factors.expect("a definite operator on the interior vertices")
        };
        let along_axis = |load: &Field<Scalar>| -> Field<Event> {
            load.zip_with(&self.dual_areas, |load, area| {
                axis() * (load * area.inverse())
            })
        };
        let conductance_mass = times(&self.dual_areas, conductivity);
        let bound_current = along_axis(source);
        let coil_current = along_axis(coil_load);

        let initial = factored(stiffness);
        let mut potential =
            extension.weigh(&initial.solve(&reading.weigh(&(source + coil_load * drive[0]))));
        let mut states = vec![(potential.clone(), &bound_current + &coil_current * drive[0])];

        let storage = SparseMap::from_diagonal(&(&conductance_mass * (1.0 / step)));
        let half = stiffness.scaled(0.5);
        let implicit = factored(&(&storage + &half));
        let explicit = &storage - &half;
        // An isolated conductor redistributes charge until its net axial current vanishes.
        let uniform =
            extension.weigh(&implicit.solve(&reading.weigh(&(&conductance_mass * (1.0 / step)))));
        let total_conductance = conductance_mass.sum().s();
        let mean = |field: &Field<Scalar>| conductance_mass.dot(field) / total_conductance;
        let normalization = 1.0 - mean(&uniform);
        let conduction = conduction();
        for drives in drive.windows(2) {
            let midpoint_load = source + coil_load * ((drives[0] + drives[1]) / 2.0);
            let held = &conductance_mass * (mean(&potential) / step);
            let load = &(&explicit * &potential) + &midpoint_load - held;
            let particular = extension.weigh(&implicit.solve(&reading.weigh(&load)));
            let mean_following = mean(&particular) / normalization;
            let following = &particular + &uniform * mean_following;
            let rate = (&following - &potential) * (1.0 / step);
            let mean_rate = mean(&rate);
            let induced_current = rate.zip_with(conductivity, |rate, conductivity| {
                let electric = (t() * (rate.s() - mean_rate)) ^ z();
                conduction.of(electric) * conductivity
            });
            potential = following;
            let current = &(&bound_current + &coil_current * drives[1]) + &induced_current;
            states.push((potential.clone(), current));
        }
        states
    }
}

/// The resistive power between each two successive potentials, `step` apart: the axial
/// electric field paired with the current it drives, over the conductor.
pub fn joule_heating(
    potentials: &[Field<Scalar>],
    dual_areas: &Field<Scalar>,
    conductivity: &Field<Scalar>,
    step: f64,
) -> Vec<Scalar> {
    let conductance_mass = times(dual_areas, conductivity);
    let conduction = conduction();
    let power = |pair: &[Field<Scalar>]| {
        let rate = (&pair[1] - &pair[0]) * (1.0 / step);
        let mean_rate = conductance_mass.dot(&rate) / conductance_mass.sum().s();
        let density = rate.zip_with(conductivity, |rate, conductivity| {
            let electric = (t() * (rate.s() - mean_rate)) ^ z();
            let induced_current = conduction.of(electric) * conductivity;
            electric & (induced_current & time())
        });
        times(dual_areas, &density).sum()
    };
    potentials.windows(2).map(power).collect()
}
