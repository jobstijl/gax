//! The math: the triangles' areas and corner fields, Gauss's law and Ohm's law as two weights
//! of one pairing of electric fields, and the relaxation of the charge. No drawing.
//!
//! A potential on the vertices is linear on each triangle, so its electric field there is a sum
//! over the corners: each corner's potential times that corner's field, minus the gradient of
//! its shape function swept through time. The electric response sends a field to the
//! excitation it makes (the displacement, or with a conductivity the current), an intrinsic
//! bivector, and `field & response(field)` is the energy density. Summed over the triangles
//! with the permittivity it is the map from potentials to the charge they hold (Gauss), with
//! the conductivity the map to the charge they lose per unit of time (Ohm).

use gax::field::{Field, SparseLu, SparseMap};
use gax::mesh::Topology;

use crate::sheet::{Electric, Excitation, Point, Scalar, Upright, axes, t, time};

/// The response of the sheet to an electric field (numga's `Excitation- <- Field+`).
pub type Response = Excitation<(Electric,)>;

/// The electric response: each direction of space swept through time reads the field's
/// component along it, and answers along itself.
pub fn electric_response() -> Response {
    let sweeps = axes().map(|axis| axis & time());
    let [along, up] = sweeps.map(|sweep| sweep * (Electric::slot() & sweep));
    along + up
}

/// The triangles of a sheet: their areas, the vertices' dual areas (a third of each triangle
/// around), and the electric field of a unit potential at each corner.
pub struct Triangles {
    pub areas: Field<Scalar>,
    pub dual_areas: Field<Scalar>,
    pub corner_fields: [Field<Electric>; 3],
}

/// The triangles' geometry from the vertices' positions. A corner's shape function rises from
/// zero on the facing side to one at the corner: its gradient is the reading that vanishes on
/// that side swept through time (their join) and reads one at the corner.
pub fn triangle_geometry(topology: &Topology<3>, vertices: &Field<Point>) -> Triangles {
    let faces = topology.len(2);
    let corners = topology.incidence(2, 0);
    let corner_vertices = [0, 1, 2].map(|k| corners.pick(k, vertices));
    let areas: Field<Scalar> = (0..faces)
        .map(|f| {
            let [a, b, c] = [0, 1, 2].map(|k| corner_vertices[k].site(f));
            Scalar::new((a & b & c & time()).norm() / 2.0)
        })
        .collect();
    let corner_mean = topology.means::<Scalar>(2);
    let dual_areas = corner_mean.transpose_with(|c| c).weigh(&areas);
    let facing = topology.off(2, 0);
    let corner_fields = [0, 1, 2].map(|k| {
        let (from, to) = (facing[0].pick(k, vertices), facing[1].pick(k, vertices));
        (0..faces)
            .map(|f| {
                let side = (from.site(f) & to.site(f)) & time();
                let height = side & corner_vertices[k].site(f);
                let gradient = (side * height.inverse()).cast::<Upright>();
                -(gradient ^ t())
            })
            .collect()
    });
    Triangles {
        areas,
        dual_areas,
        corner_fields,
    }
}

/// The maps of a sheet between the vertices' potentials and charges.
pub struct Operators {
    /// Gauss's law: the charge at each vertex that the potentials hold (`V <- V`).
    pub charge_map: SparseMap<Scalar>,
    /// Ohm's law: the charge each vertex loses per unit of time (`V <- V`).
    pub outflow_map: SparseMap<Scalar>,
    /// The interior vertices read from all of them (`V_interior <- V`); run back, the
    /// extension of interior values by zero.
    pub reading: SparseMap<Scalar>,
    /// Gauss's law on the interior vertices, factored.
    pub poisson: SparseLu<Scalar, f64>,
}

/// Permittivity and conductivity weight the same pairing of the corners' fields: the charge map
/// and the outflow map, and Gauss's law on the interior vertices. `fractions` is each body's
/// share of metal at the vertices, `conductivities` each body's conductivity.
pub fn surface_operators<const BODIES: usize>(
    topology: &Topology<3>,
    triangles: &Triangles,
    fractions: &[Field<Scalar>; BODIES],
    permittivity: f64,
    conductivities: [f64; BODIES],
) -> Operators {
    let corners = topology.incidence(2, 0);
    let corner_mean = topology.means::<Scalar>(2);
    let response = electric_response();
    // Displacement stores electric energy while conduction dissipates it through the same
    // pairing of the fields.
    let local_energy = |f: usize, a: usize, b: usize| {
        let fields = &triangles.corner_fields;
        triangles.areas.site(f) * (fields[a].site(f) & response.of(fields[b].site(f)))
    };
    let conductivity = (0..BODIES)
        .map(|body| corner_mean.weigh(&fractions[body]) * conductivities[body])
        .fold(Field::zeros(topology.len(2)), |sum, share| sum + share);
    let pairs = || (0..topology.len(2)).flat_map(|f| (0..9).map(move |ab| (f, ab / 3, ab % 3)));
    let vertices = topology.len(0);
    let assemble = |weight: &dyn Fn(usize) -> f64| {
        let cells = pairs().map(|(f, a, b)| {
            let cell = local_energy(f, a, b) * weight(f);
            (corners.site(f, a), corners.site(f, b), cell)
        });
        SparseMap::from_triples(cells, (vertices, vertices))
    };
    let charge_map = assemble(&|_| permittivity);
    let outflow_map = assemble(&|f| conductivity.site(f).s());
    let reading = SparseMap::<Scalar>::selection(&topology.interior(0), vertices);
    let extension = reading.transpose_with(|c| c);
    let interior = &(&reading * &charge_map) * &extension;
    let poisson = (&interior * Scalar::slot())
        .factor()
        .expect("Gauss's law on the interior vertices is definite");
    Operators {
        charge_map,
        outflow_map,
        reading,
        poisson,
    }
}

impl Operators {
    /// The potential that holds `charge` with the boundary held at `boundary_voltage` (zero
    /// off the boundary): every interior vertex's potential solves Gauss's law.
    pub fn potential(
        &self,
        charge: &Field<Scalar>,
        boundary_voltage: &Field<Scalar>,
    ) -> Field<Scalar> {
        let unbalanced = charge - &(&self.charge_map * boundary_voltage);
        let interior = self.poisson.solve(&self.reading.weigh(&unbalanced));
        boundary_voltage + &self.reading.transpose_with(|c| c).weigh(&interior)
    }
}

/// A state of the relaxation: the potential and the integrated charge at the vertices, the
/// charge's density there, and on each triangle the force on a charge at rest.
pub struct State {
    pub potential: Field<Scalar>,
    pub charge: Field<Scalar>,
    pub density: Field<Scalar>,
    pub force: Field<Point>,
}

/// The relaxation of two or more charged bodies in a boundary voltage that changes from frame
/// to frame (`boundary`, one field per frame, zero off the boundary): the first state has each
/// body's charge spread over its metal by area, and each later frame is `n_substeps` explicit
/// Euler steps of Ohm's law over `frame_step`, the boundary voltage moving linearly to the
/// frame's.
#[allow(clippy::too_many_arguments)] // numga's signature: a scene and its constants
pub fn relaxation_states<const BODIES: usize>(
    topology: &Topology<3>,
    vertices: &Field<Point>,
    fractions: &[Field<Scalar>; BODIES],
    boundary: &[Field<Scalar>],
    permittivity: f64,
    conductivities: [f64; BODIES],
    body_charges: [f64; BODIES],
    frame_step: f64,
    n_substeps: usize,
) -> Vec<State> {
    let corners = topology.incidence(2, 0);
    let triangles = triangle_geometry(topology, vertices);
    let operators = surface_operators(
        topology,
        &triangles,
        fractions,
        permittivity,
        conductivities,
    );
    let state = |potential: Field<Scalar>, charge: &Field<Scalar>| {
        let field = |f: usize| {
            let corner =
                |k: usize| triangles.corner_fields[k].site(f) * potential.site(corners.site(f, k));
            corner(0) + corner(1) + corner(2)
        };
        let force = (0..topology.len(2))
            .map(|f| field(f).commutator(time()))
            .collect();
        State {
            density: charge.zip_with(&triangles.dual_areas, |q, a| q * a.inverse()),
            charge: charge.clone(),
            potential,
            force,
        }
    };

    // Only the outer boundary voltage is held; every interior vertex voltage solves Gauss's law.
    let mut charge = (0..BODIES)
        .map(|body| {
            let parcels = triangles
                .dual_areas
                .zip_with(&fractions[body], |a, f| a * f);
            &parcels * (body_charges[body] / parcels.sum().s())
        })
        .fold(Field::zeros(topology.len(0)), |sum, share| sum + share);
    let mut boundary_voltage = boundary[0].clone();
    let mut potential = operators.potential(&charge, &boundary_voltage);
    let mut states = vec![state(potential.clone(), &charge)];

    let substep_dt = frame_step / n_substeps as f64;
    for target_voltage in &boundary[1..] {
        let previous_voltage = boundary_voltage.clone();
        for substep in 0..n_substeps {
            // Equal and opposite conduction transfers conserve each isolated body's charge.
            charge = charge - &(&operators.outflow_map * &potential) * substep_dt;
            let share = (substep + 1) as f64 / n_substeps as f64;
            boundary_voltage = &previous_voltage + &(target_voltage - &previous_voltage) * share;
            potential = operators.potential(&charge, &boundary_voltage);
        }
        states.push(state(potential.clone(), &charge));
    }
    states
}
