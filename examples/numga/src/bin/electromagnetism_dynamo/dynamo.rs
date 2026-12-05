//! The math (numga's `core.py`): the Whitney forms of a tetrahedral ball, the incompressible
//! modes of its fluid shell, the induction operators, and the coupled steps of the potentials
//! and the flow. No drawing.
//!
//! The kinds are the spacetime algebra's (`gax::sta`, `x y z t`). A spatial plane is a vector
//! with no `t`: it reads a coordinate, and is a gradient. A spatial direction is such a plane's
//! dual, a trivector holding `t`, intrinsic: a vertex, an edge, a velocity. Three edges joined
//! with the observer's time are six times the prism a tetrahedron sweeps in a unit of time. A
//! bivector of space is a magnetic plane or a vorticity; a bivector holding `t` is an electric
//! field. numga derives `Plane`, `Point`, `Magnetic` and `Rate` as the parts within `x y z`;
//! here they are the whole kinds, and the values never leave those parts.
//!
//! An energy is a correlation from edge amplitudes to amounts (`Antiscalar- <- Scalar+`): a
//! map to the tetrahedra, a constitutive map there, and the first map's adjugate back.

use core::ops::Add;

use gax::Extensor;
use gax::field::{Field, SparseLu, SparseMap};
use gax::mesh::{Topology, corners};
use gax::sta;

/// A number: an edge's potential, a mode's amplitude, a volume (numga's `Scalar+`).
pub type Scalar<S = ()> = sta::Scalar<S>;
/// A spatial plane: it reads a coordinate, and is a gradient (numga's `Plane`, `Vector+`).
pub type Plane<S = ()> = sta::Vector<S>;
/// A spatial direction: a vertex, an edge, a velocity (numga's `Point`, `Antivector-`).
pub type Point<S = ()> = sta::intrinsic::Trivector<S>;
/// An electromagnetic field; within space a magnetic plane or a vorticity (numga's `Field+`,
/// `Magnetic+` and `Rate+`).
pub type Bivector<S = ()> = sta::Bivector<S>;
/// An amount on an edge or a dual cell: what an energy makes of a potential (numga's
/// `Antiscalar-`).
pub type Antiscalar<S = ()> = sta::intrinsic::Pseudoscalar<S>;
/// An energy's cell, from amplitudes to amounts (numga's `Antiscalar- <- Scalar+`).
pub type EnergyMap = Antiscalar<(Scalar,)>;

/// The readings of space and of time.
pub fn x() -> Plane {
    Plane::new(1.0, 0.0, 0.0, 0.0)
}

pub fn y() -> Plane {
    Plane::new(0.0, 1.0, 0.0, 0.0)
}

pub fn z() -> Plane {
    Plane::new(0.0, 0.0, 1.0, 0.0)
}

pub fn t() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 1.0)
}

/// The observer at rest: the direction in time, which pairs to one with `t` (numga's
/// `-mv.t.dual()`).
pub fn time() -> Point {
    -t().hodge()
}

/// The conduction current a field drives in a unit conductor at rest: the electric part of the
/// field, as a direction of space (numga's `electric_current`). A magnetic plane drives none.
pub fn electric_current() -> Point<(Bivector,)> {
    -(Bivector::slot() & time()).hodge()
}

/// The sum of fields weighted by amplitudes: a flow of its modes.
///
/// # Panics
/// If there is no field.
pub fn superpose<X>(amplitudes: &Field<Scalar>, fields: &[Field<X>]) -> Field<X>
where
    X: Extensor<Coef = f64> + Add<Output = X>,
{
    let zero = Field::zeros(fields[0].len());
    let terms = amplitudes.iter().zip(fields);
    terms.fold(zero, |sum, (amplitude, field)| sum + field * amplitude.s())
}

/// A potential's pairing with an amount, or a plane's with a direction, summed over the sites.
fn paired<A, B>(a: &Field<A>, b: &Field<B>) -> Scalar
where
    A: Extensor + gax::Vee<B, Output = Scalar>,
    B: Extensor,
{
    a.zip_with(b, |a, b| a.vee(b)).sum()
}

/// The Whitney operators of a tetrahedral mesh (numga's `whitney_operators`).
pub struct Whitney {
    /// The tetrahedra's volumes.
    pub volumes: Field<Scalar>,
    /// Edge circulations to their Whitney 1-forms at the centroids, `[T <- E]`.
    pub whitney: SparseMap<Plane<(Scalar,)>>,
    /// Edge circulations to the derivative of their Whitney forms, `[T <- E]`: the magnetic
    /// plane of edge potentials, the vorticity of edge circulations.
    pub curl: SparseMap<Bivector<(Scalar,)>>,
}

/// The volumes, the centroid Whitney 1-forms and the curls of the mesh.
///
/// # Panics
/// If a tetrahedron is flat.
#[must_use]
pub fn whitney_operators(topology: &Topology<4>, vertices: &Field<Point>) -> Whitney {
    let slot = Scalar::slot();
    let edges = topology.d::<Scalar>(0).weigh(vertices);
    let own_edges = topology.oriented(3, 1);
    let simplex_edges = own_edges.read_all(&edges);
    let prisms = Field::from_fn(topology.len(3), |k| {
        let [a, b, c] = [0, 1, 2].map(|e| simplex_edges[e].site(k));
        ((a & b & c) * (1.0 / 6.0)) & time()
    });
    let sides = topology.facets(2).read_all(&edges);
    let patches = sides[0].zip_with(&sides[1], |a, b| (a & b) * 0.5);
    let face_patches = topology.facets(3).read_all(&patches);
    // Each corner's simplex gradient is the spacetime volume its opposite face sweeps over
    // three prism volumes.
    let gradients: Vec<Field<Plane>> = face_patches
        .iter()
        .map(|faces| {
            faces.zip_with(&prisms, |face, prism| {
                (face & time()) * (prism * 3.0).inverse()
            })
        })
        .collect();
    // At each centroid an edge's Whitney form is a quarter of its endpoint gradient
    // difference, and its curl is twice their wedge.
    let ends = corners(3, 1);
    let whitney = own_edges.assemble(|k, e| {
        let (tail, head) = (ends[e][0], ends[e][1]);
        (gradients[head].site(k) - gradients[tail].site(k)) * 0.25 * slot
    });
    let curl = own_edges.assemble(|k, e| {
        let (tail, head) = (ends[e][0], ends[e][1]);
        (gradients[tail].site(k) ^ gradients[head].site(k)) * 2.0 * slot
    });
    Whitney {
        volumes: prisms.map(|prism| Scalar::new(prism.norm())),
        whitney,
        curl,
    }
}

/// Edge potentials to edge flux forms: the vacuum excitation of each tetrahedron's magnetic
/// plane, weighted by its volume, pulled back across the curl (numga's `magnetic_stiffness`).
#[must_use]
pub fn magnetic_stiffness(
    volumes: &Field<Scalar>,
    curl: &SparseMap<Bivector<(Scalar,)>>,
) -> SparseMap<EnergyMap> {
    let excitation = SparseMap::from_diagonal(&volumes.map(|v| Bivector::slot().hodge() * v));
    curl.adjugate().compose(&excitation.compose(curl))
}

/// A form's values on every pair of the flows, a map of numbers over them: numga's
/// `Scalar & basis_map.adjugate()(form(flows))`.
fn reduced(form: &SparseMap<EnergyMap>, flows: &[Field<Scalar>]) -> SparseMap<Scalar<(Scalar,)>> {
    let images: Vec<Field<Antiscalar>> = flows.iter().map(|flow| form.of(flow)).collect();
    let n = flows.len();
    let above = (0..n).flat_map(|i| (i..n).map(move |j| (i, j)));
    let cells = above.flat_map(|(i, j)| {
        let cell = paired(&flows[i], &images[j]) * Scalar::slot();
        [(i, j, cell), (j, i, cell)]
            .into_iter()
            .take(if i == j { 1 } else { 2 })
    });
    SparseMap::from_triples(cells, (n, n))
}

/// The incompressible modes of the fluid shell, on the whole ball's tetrahedra (nothing off the
/// shell).
pub struct Modes {
    /// Each mode's viscous decay rate: its enstrophy over its kinetic energy.
    pub decay_rates: Field<Scalar>,
    /// Each mode's velocity on the tetrahedra, of unit kinetic energy.
    pub velocities: Vec<Field<Point>>,
    /// Each mode's vorticity on the tetrahedra.
    pub vorticities: Vec<Field<Bivector>>,
}

/// The `n_modes` slowest incompressible eigenmodes of the fluid shell (numga's `flow_modes`):
/// `n_scalar_modes` non-constant modes of the shell's pressure stiffness, at the edges'
/// midpoints, laid along `x`, `y` and `z` and projected free of inflow, are the seeds; on them
/// the enstrophy is diagonalized against the kinetic energy. `embedding` carries the shell's
/// tetrahedra to the ball's.
///
/// # Panics
/// If the shell is not connected, or the seeds do not span `n_modes` flows.
#[must_use]
pub fn flow_modes(
    fluid_topology: &Topology<4>,
    fluid_vertices: &Field<Point>,
    embedding: &SparseMap<Scalar>,
    n_scalar_modes: usize,
    n_modes: usize,
) -> Modes {
    let n_vertices = fluid_topology.len(0);
    let Whitney {
        volumes,
        whitney,
        curl,
    } = whitney_operators(fluid_topology, fluid_vertices);
    let velocity_whitney = whitney.map_cells(|form| form.hodge());
    let momentum = SparseMap::from_diagonal(&volumes.map(|v| Point::slot().hodge() * v));
    let kinetic = velocity_whitney
        .adjugate()
        .compose(&momentum.compose(&velocity_whitney));
    // Divergence at each vertex and the pressure stiffness that removes inflow, pinned at
    // vertex zero.
    let d0 = fluid_topology.d::<Scalar>(0);
    let inflow = &d0.reverse() * &kinetic;
    let pressure = &inflow * &d0;
    let reference = Field::from_fn(n_vertices, |v| Scalar::new(f64::from(u8::from(v == 0))));
    let pin = pressure.diagonal().zip_with(&reference, |cell, r| cell * r);
    let pinned_pressure = (&pressure + &SparseMap::from_diagonal(&pin))
        .factor()
        .expect("a connected shell, pinned");
    let gather = fluid_topology.means::<Scalar>(3).reverse();
    let vertex_volumes =
        SparseMap::from_diagonal(&gather.weigh(&volumes).map(|v| Scalar::slot().hodge() * v));
    let (_, scalar_modes) = pressure.eigh(&vertex_volumes, n_scalar_modes + 1);
    // Non-constant scalar modes at edge midpoints laid along x, y and z and projected free of
    // inflow.
    let edge_means = fluid_topology.means::<Scalar>(1);
    let edges = d0.weigh(fluid_vertices);
    let solenoidal_flows: Vec<Field<Scalar>> = [x(), y(), z()]
        .iter()
        .flat_map(|axis| scalar_modes[1..].iter().map(move |mode| (axis, mode)))
        .map(|(axis, mode)| {
            let seed = edge_means
                .weigh(mode)
                .zip_with(&edges, |mean, edge| mean * (*axis & edge));
            &seed - &d0.weigh(&pinned_pressure.solve(&inflow.of(&seed)))
        })
        .collect();
    // Generalized eigenmodes of enstrophy against kinetic energy on the solenoidal subspace.
    let stiffness = magnetic_stiffness(&volumes, &curl);
    let energy_form = reduced(&kinetic, &solenoidal_flows);
    let enstrophy_form = reduced(&stiffness, &solenoidal_flows);
    let (decay_rates, mixtures) = enstrophy_form.eigh_all(&energy_form);
    assert!(
        mixtures.len() >= n_modes,
        "the seeds span {} flows",
        mixtures.len()
    );
    let circulations: Vec<Field<Scalar>> = mixtures[..n_modes]
        .iter()
        .map(|mixture| superpose(mixture, &solenoidal_flows))
        .collect();
    let on_ball = |fields: Vec<Field<_>>| fields.iter().map(|f| embedding.weigh(f)).collect();
    Modes {
        decay_rates: decay_rates[..n_modes]
            .iter()
            .map(|&r| Scalar::new(r))
            .collect(),
        velocities: on_ball(
            circulations
                .iter()
                .map(|c| velocity_whitney.of(c))
                .collect(),
        ),
        vorticities: circulations
            .iter()
            .map(|c| embedding.weigh(&curl.of(c)))
            .collect(),
    }
}

/// Ohm's conduction current of a field in each tetrahedron, weighted by its volume.
fn conduction(
    volumes: &Field<Scalar>,
    conductivity: &Field<Scalar>,
) -> SparseMap<Point<(Bivector,)>> {
    let weights = volumes.zip_with(conductivity, |volume, sigma| volume * sigma);
    SparseMap::from_diagonal(&weights.map(|w| electric_current() * w))
}

/// The edge conductance and the motional drive of a flow, `[E <- E]` (numga's
/// `induction_operators`): Ohm's conduction current of the potentials' electric field, and of
/// the field the moving fluid reads the magnetic plane as, each pulled back onto the edges.
#[must_use]
pub fn induction_operators(
    operators: &Whitney,
    velocities: &Field<Point>,
    conductivity: &Field<Scalar>,
) -> (SparseMap<EnergyMap>, SparseMap<EnergyMap>) {
    let Whitney {
        volumes,
        whitney,
        curl,
    } = operators;
    let conduction = conduction(volumes, conductivity);
    let electric = whitney.map_cells(|form| form ^ t());
    let conductance = whitney.adjugate().compose(&conduction.compose(&electric));
    // Moving fluid reads the magnetic plane as an electric field by meeting with velocity and
    // sweeping through time.
    let reading = SparseMap::from_diagonal(&velocities.map(|v| (v & Bivector::slot()) ^ t()));
    let motional = reading.compose(curl);
    let drive = whitney.adjugate().compose(&conduction.compose(&motional));
    (conductance, drive)
}

/// The departure motional field on the tetrahedra and the self-advection rate of each mode, of
/// the flow with these amplitudes (numga's `flow_advection`).
#[must_use]
pub fn flow_advection(
    operators: &Whitney,
    modes: &Modes,
    target_velocity: &Field<Point>,
    amplitudes: &Field<Scalar>,
    potential: &Field<Scalar>,
) -> (Field<Bivector>, Field<Scalar>) {
    let velocity = superpose(amplitudes, &modes.velocities);
    let vorticity = superpose(amplitudes, &modes.vorticities);
    let magnetic = operators.curl.of(potential);
    let departure_field =
        (&velocity - target_velocity).zip_with(&magnetic, |slip, plane| (slip & plane) ^ t());
    let turning = velocity.zip_with(&vorticity, |v, w| v & w);
    let force = turning.zip_with(&operators.volumes, |turn, volume| -(turn * volume));
    let advection_rates = modes.velocities.iter().map(|mode| paired(&force, mode));
    (departure_field, advection_rates.collect())
}

/// A state of the dynamo: the flow's mode amplitudes and the edge potentials.
#[derive(Clone, Debug)]
pub struct State {
    pub amplitudes: Field<Scalar>,
    pub potential: Field<Scalar>,
}

/// The states at `n_steps + 1` instants `dt` apart (numga's `dynamo_states`): the potentials
/// by a Crank–Nicolson step of the induction under the target flow, the departure of the flow
/// from it and the modes' self-advection by Adams–Bashforth; the amplitudes are braked by the
/// Lorentz force on the conduction current, stirred towards the target at the rate `pull`, and
/// damped by the viscosity.
///
/// # Panics
/// If the implicit operator is singular.
#[allow(clippy::too_many_arguments)] // numga's signature: the operators and the constants
pub fn dynamo_states<'a>(
    operators: &'a Whitney,
    modes: &'a Modes,
    conductivity: &Field<Scalar>,
    viscosity: f64,
    pull: f64,
    target_amplitudes: &Field<Scalar>,
    potential: Field<Scalar>,
    dt: f64,
    n_steps: usize,
) -> impl Iterator<Item = State> + 'a {
    let Whitney {
        volumes,
        whitney,
        curl,
    } = operators;
    let conduction = conduction(volumes, conductivity);
    let electric = whitney.map_cells(|form| form ^ t());
    let source = whitney.adjugate().compose(&conduction);
    let target_velocity = superpose(target_amplitudes, &modes.velocities);
    let (conductance, drive) = induction_operators(operators, &target_velocity, conductivity);
    let growth = &drive - &magnetic_stiffness(volumes, curl);
    let implicit_operator: SparseLu<Scalar, f64, Antiscalar> = (&conductance
        - &(&growth * (dt / 2.0)))
        .factor()
        .expect("a conducting ball");
    let explicit_operator = &conductance + &(&growth * (dt / 2.0));
    let damping = modes
        .decay_rates
        .map(|rate| rate * viscosity + Scalar::new(pull));
    let stirring_rates = target_amplitudes * pull;
    let flow_target = target_velocity.clone();
    let advection = move |state: &State| {
        let State {
            amplitudes,
            potential,
        } = state;
        flow_advection(operators, modes, &flow_target, amplitudes, potential)
    };
    let mut state = State {
        amplitudes: target_amplitudes.clone(),
        potential,
    };
    let first = state.clone();
    let mut current = advection(&state);
    let mut previous = current.clone();
    let mut step = move || {
        let (departure_field, advection_rates) = &current;
        let (previous_departure, previous_rates) = &previous;
        let extrapolated_field = &(departure_field * 1.5) - &(previous_departure * 0.5);
        let rhs = &explicit_operator.of(&state.potential) + &(source.of(&extrapolated_field) * dt);
        let next_potential = implicit_operator.solve(&rhs);
        let potential_rate = (&next_potential - &state.potential) * (1.0 / dt);
        let middle_field = curl.of(&((&next_potential + &state.potential) * 0.5));
        // Midpoint conduction 4-current balances Ampère's law between motional and inductive
        // electric fields.
        let motional = target_velocity.zip_with(&middle_field, |v, plane| (v & plane) ^ t());
        let currents =
            conduction.of(&(&(&motional + &extrapolated_field) - &electric.of(&potential_rate)));
        // Pairing the magnetic plane with the 4-current yields the Lorentz force 1-form on
        // fluid velocities.
        let force = middle_field.zip_with(&currents, |plane, current| plane & current);
        let amplitudes = Field::from_fn(state.amplitudes.len(), |k| {
            let braking = paired(&force, &modes.velocities[k]);
            let (amplitude, damping) = (state.amplitudes.site(k), damping.site(k));
            let rate = advection_rates.site(k) * 1.5 - previous_rates.site(k) * 0.5
                + braking
                + stirring_rates.site(k)
                - damping * amplitude * 0.5;
            (amplitude + rate * dt) * (Scalar::new(1.0) + damping * (dt / 2.0)).inverse()
        });
        state = State {
            amplitudes,
            potential: next_potential,
        };
        previous = core::mem::replace(&mut current, advection(&state));
        state.clone()
    };
    core::iter::once(first).chain((0..n_steps).map(move |_| step()))
}
