//! The math: the cross-section's triangles and their gradients, the cooling of a rod under the
//! London equations, and the quantized fluxoid of a ring. No drawing.
//!
//! The rod. The potential is axial, one number per vertex, and its magnetic field on a triangle
//! is its gradient wedged with `z`: its level lines are the field lines. Each cooling step
//! balances the Ampère stiffness of that field against the normal fluid's Ohmic conduction and
//! the superfluid's London current, which is locked to the potential less a reference: zero
//! for a superconductor, the field's own potential for a perfect conductor that only keeps what
//! it has.
//!
//! The ring. The axial field is the unknown, uniform across the hole; its Ampère currents'
//! kinetic energy in the ring screens it over the London depth, and the fluxoid, the hole's
//! flux with the screening's reaction around the inner edge, is a whole number of quanta.

use gax::field::{Field, SparseLu, SparseMap};
use gax::mesh::Topology;

use crate::spacetime::{
    Bivector, Current, Point, Scalar, Vector, axial_excitation, inertia, rod_direction, time,
    vacuum, x, y, z,
};

/// The triangles' sides, in the order and the sense of their boundaries.
fn sides(topology: &Topology<3>, vertices: &Field<Point>) -> Vec<Field<Point>> {
    let edges = topology.d::<Scalar>(0).weigh(vertices);
    topology.facets(2).read_all(&edges)
}

/// Each triangle's area (numga's `triangle_areas`): two sides joined, swept along the rod and
/// through time, are twice it, an intrinsic number.
pub fn triangle_areas(topology: &Topology<3>, vertices: &Field<Point>) -> Field<Scalar> {
    let sides = sides(topology, vertices);
    sides[0].zip_with(&sides[1], |first, second| {
        let double_area = ((first & second) & rod_direction()) & time();
        Scalar::new(double_area.norm() / 2.0)
    })
}

/// The gradient of each corner's shape function on each triangle (numga's
/// `simplex_gradients`): it rises by one from the facing side to the corner.
pub fn simplex_gradients(topology: &Topology<3>, vertices: &Field<Point>) -> [Field<Vector>; 3] {
    let sides = sides(topology, vertices);
    let sweep = rod_direction() & time();
    [0, 1, 2].map(|k| {
        (0..topology.len(2))
            .map(|f| {
                let double_area =
                    ((sides[0].site(f) & sides[1].site(f)) & rod_direction()) & time();
                (sweep & sides[k].site(f)) * double_area.inverse()
            })
            .collect()
    })
}

/// A third of each triangle's weight to each of its corners: the vertices' dual areas, of the
/// triangles' areas.
pub fn lumped(topology: &Topology<3>, weights: &Field<Scalar>) -> Field<Scalar> {
    let around = topology.means::<Scalar>(2).transpose_with(|c| c);
    around.weigh(weights)
}

/// The sum over the triangles of a pairing of their corners, as a map between vertex fields
/// (`V <- V`): `local(f, a, b)` pairs corners `a` and `b` of triangle `f`.
fn assembled(
    topology: &Topology<3>,
    local: impl Fn(usize, usize, usize) -> Scalar,
) -> SparseMap<Scalar> {
    let corners = topology.incidence(2, 0);
    let pairs = (0..topology.len(2)).flat_map(|f| (0..9).map(move |ab| (f, ab / 3, ab % 3)));
    let cells = pairs.map(|(f, a, b)| (corners.site(f, a), corners.site(f, b), local(f, a, b)));
    SparseMap::from_triples(cells, (topology.len(0), topology.len(0)))
}

/// Two fields of numbers multiplied site by site.
fn times(a: &Field<Scalar>, b: &Field<Scalar>) -> Field<Scalar> {
    a.zip_with(b, |a, b| a * b)
}

/// A recorded state of the cooling: the potential and the supercurrent at each vertex.
pub struct State {
    pub potential: Field<Scalar>,
    pub supercurrent: Field<Scalar>,
}

/// The potential and the supercurrent every `n_substeps` cooling steps of `dt` (numga's
/// `cooling_states`), for each reference potential the superfluid is locked to: each step is
/// one linear system on the interior vertices, the boundary held at the applied field's
/// potential. `rod_mask` is one on the rod's vertices; `heights` the potential of a unit field.
///
/// The system changes only with the superfluid's share, so its factors are kept from one step
/// to the next while the share holds.
#[allow(clippy::too_many_arguments)] // numga's signature: a scene and its constants
pub fn cooling_states<const CONDUCTORS: usize>(
    topology: &Topology<3>,
    areas: &Field<Scalar>,
    gradients: &[Field<Vector>; 3],
    rod_mask: &Field<Scalar>,
    heights: &Field<Scalar>,
    reference_potential: &[Field<Scalar>; CONDUCTORS],
    penetration_depth: f64,
    superfluid_shares: &[f64],
    applied_fields: &[f64],
    dt: f64,
    n_substeps: usize,
) -> Vec<[State; CONDUCTORS]> {
    let dual_areas = lumped(topology, areas);
    let free = SparseMap::<Scalar>::selection(&topology.interior(0), topology.len(0));
    let extension = free.transpose_with(|c| c);
    // The Ampère stiffness pairs each corner's field with the vacuum excitation of another's.
    let corner_field = |k: usize, f: usize| gradients[k].site(f) ^ z();
    let stiffness = assembled(topology, |f, a, b| {
        (corner_field(a, f) & vacuum(corner_field(b, f))) * areas.site(f)
    });
    let rod_areas = times(&dual_areas, rod_mask);
    let conduction = &rod_areas * (1.0 / dt);
    let inverse_square_depth = 1.0 / (penetration_depth * penetration_depth);
    let mut potential: [Field<Scalar>; CONDUCTORS] =
        core::array::from_fn(|_| heights * applied_fields[0]);
    let mut factored: Option<(f64, SparseMap<Scalar>, SparseLu<Scalar, f64>)> = None;
    let mut states = Vec::new();
    let steps = superfluid_shares.iter().zip(applied_fields).enumerate();
    for (step_index, (&share, &field_strength)) in steps {
        let london_weight = &rod_areas * (share * inverse_square_depth);
        let boundary_potential = heights * field_strength;
        if factored
            .as_ref()
            .is_none_or(|(of_share, ..)| *of_share != share)
        {
            let diagonal = SparseMap::from_diagonal(&(&conduction + &london_weight));
            let step_operator = &diagonal + &stiffness;
            let interior = &(&free * &step_operator) * &extension;
            let factors = (&interior * Scalar::slot()).factor();
            let factors = factors.expect("a definite system on the interior vertices");
            factored = Some((share, step_operator, factors));
        }
        let (_, step_operator, interior_system) = factored.as_ref().expect("just factored");
        let held = step_operator * &boundary_potential;
        for (potential, reference) in potential.iter_mut().zip(reference_potential) {
            let rhs = &(&times(&conduction, potential) + &times(&london_weight, reference)) - &held;
            let interior = interior_system.solve(&free.weigh(&rhs));
            *potential = &boundary_potential + &extension.weigh(&interior);
        }
        if step_index % n_substeps == 0 {
            states.push(core::array::from_fn(|conductor| {
                let potential = &potential[conductor];
                let lag = potential - &reference_potential[conductor];
                State {
                    potential: potential.clone(),
                    supercurrent: times(rod_mask, &lag) * (-share * inverse_square_depth),
                }
            }));
        }
    }
    states
}

/// The magnetic field of an axial potential on each triangle (numga's `magnetic_field`).
pub fn magnetic_field(
    topology: &Topology<3>,
    gradients: &[Field<Vector>; 3],
    potential: &Field<Scalar>,
) -> Field<Bivector> {
    let corners = topology.incidence(2, 0);
    (0..topology.len(2))
        .map(|f| {
            let corner =
                |k: usize| gradients[k].site(f) ^ (z() * potential.site(corners.site(f, k)));
            corner(0) + corner(1) + corner(2)
        })
        .collect()
}

/// The depth below the rod's surface and the magnetic field's strength on the triangles along
/// the upper radius, within `radial_width` of it (numga's `radial_profile`).
pub fn radial_profile(
    topology: &Topology<3>,
    vertices: &Field<Point>,
    field: &Field<Bivector>,
    radial_width: f64,
) -> Vec<(f64, f64)> {
    let centroids = topology.means::<Scalar>(2).weigh(vertices);
    let on_ray = centroids.iter().zip(field.iter()).filter(|(centroid, _)| {
        let (across, up) = ((x() & *centroid).s(), (y() & *centroid).s());
        across.abs() < radial_width && up > 0.0 && centroid.antinorm() < 1.0
    });
    on_ray
        .map(|(centroid, field)| (1.0 - centroid.antinorm(), field.norm()))
        .collect()
}

/// A ring's London screening, solved once (the solve of numga's `ring_fields`): the axial
/// field of a unit field in the hole and of a unit field at the rim, each screened through the
/// ring, with the fluxoid each carries.
pub struct Screening {
    pub basis_fields: [Field<Scalar>; 2],
    pub basis_fluxoids: [f64; 2],
}

/// The triangles of the ring: those with a corner outside the hole.
fn ring_indicator(topology: &Topology<3>, in_hole: &[bool]) -> Field<Scalar> {
    let tops = topology.simplices(2);
    tops.map(|corners| Scalar::new(f64::from(!corners.iter().all(|&v| in_hole[v]))))
        .collect()
}

/// A triangle's Ampère current of a unit axial field at its corner `k`.
fn corner_current(gradients: &[Field<Vector>; 3], k: usize, f: usize) -> Current {
    gradients[k].site(f) ^ axial_excitation()
}

impl Screening {
    pub fn new(
        topology: &Topology<3>,
        areas: &Field<Scalar>,
        gradients: &[Field<Vector>; 3],
        in_hole: &[bool],
        penetration_depth: f64,
    ) -> Self {
        let vertices = topology.len(0);
        let ring_areas = times(&ring_indicator(topology, in_hole), areas);
        // The Ampère currents of unit corner fields, paired with the rest frame's inertia.
        let kinetic_form = assembled(topology, |f, a, b| {
            let (first, second) = (
                corner_current(gradients, a, f),
                corner_current(gradients, b, f),
            );
            (inertia(first) & second) * ring_areas.site(f)
        });
        let ring_mass = SparseMap::from_diagonal(&lumped(topology, &ring_areas));
        let screening = &kinetic_form.scaled(penetration_depth * penetration_depth) + &ring_mass;
        let mut on_rim = vec![false; vertices];
        for v in topology.exterior(0) {
            on_rim[v] = true;
        }
        let unit = |mask: &[bool]| Field::from_fn(vertices, |v| Scalar::new(f64::from(mask[v])));
        let free: Vec<usize> = (0..vertices)
            .filter(|&v| !(in_hole[v] || on_rim[v]))
            .collect();
        let free = SparseMap::<Scalar>::selection(&free, vertices);
        let extension = free.transpose_with(|c| c);
        let ring_system = (&(&(&free * &screening) * &extension) * Scalar::slot()).factor();
        let ring_system = ring_system.expect("a definite screening on the ring's vertices");
        let hole_unit = unit(in_hole);
        let basis_fields = [&hole_unit, &unit(&on_rim)].map(|boundary_unit| {
            let load = free.weigh(&(&screening * boundary_unit)) * -1.0;
            boundary_unit + &extension.weigh(&ring_system.solve(&load))
        });
        // A mode's fluxoid: the hole's flux with the screening's reaction at the inner edge.
        let hole_area = areas.sum().s() - ring_areas.sum().s();
        let reaction = |mode: usize| hole_unit.dot(&(&screening * &basis_fields[mode]));
        Screening {
            basis_fluxoids: [reaction(0) + hole_area, reaction(1)],
            basis_fields,
        }
    }

    /// The axial field at each vertex of a ring holding `quanta` of fluxoid in a field of
    /// `applied_field` at the rim (numga's `ring_fields`).
    pub fn field(&self, quanta: f64, applied_field: f64) -> Field<Scalar> {
        let [hole, rim] = &self.basis_fields;
        let hole_strength =
            (quanta - applied_field * self.basis_fluxoids[1]) / self.basis_fluxoids[0];
        &(hole * hole_strength) + &(rim * applied_field)
    }
}

/// The fluxoid each cooling field leaves in the ring (numga's `equilibrium_quanta`): of the
/// candidates, the one whose field departs least from the cooling field, by the magnetic
/// energy of the departure with the supercurrent's kinetic energy.
#[allow(clippy::too_many_arguments)] // numga's signature, with the screening already solved
pub fn equilibrium_quanta(
    topology: &Topology<3>,
    areas: &Field<Scalar>,
    gradients: &[Field<Vector>; 3],
    in_hole: &[bool],
    penetration_depth: f64,
    screening: &Screening,
    candidate_quanta: &[f64],
    cooling_fields: &[f64],
) -> Vec<f64> {
    let corners = topology.incidence(2, 0);
    let dual_areas = lumped(topology, areas);
    let ring_areas = times(&ring_indicator(topology, in_hole), areas);
    let cost = |quanta: f64, cooling_field: f64| {
        let field = screening.field(quanta, cooling_field);
        let kinetic: f64 = (0..topology.len(2))
            .map(|f| {
                let corner = |k: usize| gradients[k].site(f) * field.site(corners.site(f, k));
                let current: Current = (corner(0) + corner(1) + corner(2)) ^ axial_excitation();
                (ring_areas.site(f) * (inertia(current) & current)).s()
            })
            .sum();
        let departures = field.map(|strength| strength - Scalar::new(cooling_field));
        let magnetic = dual_areas.dot(&times(&departures, &departures));
        magnetic + penetration_depth * penetration_depth * kinetic
    };
    let retained = |cooling_field: &f64| {
        let costs = candidate_quanta
            .iter()
            .map(|&quanta| (quanta, cost(quanta, *cooling_field)));
        let least = costs.reduce(|least, next| if next.1 < least.1 { next } else { least });
        least.expect("a candidate").0
    };
    cooling_fields.iter().map(retained).collect()
}
