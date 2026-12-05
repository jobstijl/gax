//! The math (numga's `core.py`): the operators of a triangulated surface, the bracket, the two
//! elliptic solves and the rate of the vorticity and the flux function. No drawing.
//!
//! The kinds are the spacetime algebra's (`gax::sta`, `x y z t`). A spatial plane is a vector
//! with no `t`: it reads coordinates and is a triangle's gradient. A spatial direction is
//! such a plane's dual, a trivector holding `t`, intrinsic: a vertex of the sphere, a side of
//! a triangle, a tangent velocity (a worldline's join with time). Two sides join to a patch,
//! an intrinsic bivector on `xt yt zt`, whose antinorm is twice the triangle's area. numga
//! derives `Plane` and `Point` as the parts within `x y z`; here they are the whole kinds, and
//! the values never leave those parts.

use core::ops::{Add, Mul};

use gax::field::{Field, SparseLu, SparseMap};
use gax::mesh::Topology;
use gax::sta;

/// A number on a vertex or a triangle (numga's `Scalar+`).
pub type Scalar<S = ()> = sta::Scalar<S>;
/// A spatial plane: it reads a coordinate, and is a gradient (numga's `Plane`, `Vector+`).
pub type Plane<S = ()> = sta::Vector<S>;
/// A spatial direction: a vertex, a side, a tangent velocity (numga's `Point`, `Antivector-`).
pub type Point<S = ()> = sta::intrinsic::Trivector<S>;
/// The join of two sides (numga's `Patch`, `Antibivector-`).
pub type Patch<S = ()> = sta::intrinsic::Bivector<S>;
/// An amount on a dual cell: what a stiffness or a mass makes of a vertex function
/// (numga's `Antiscalar-`).
pub type Antiscalar<S = ()> = sta::intrinsic::Pseudoscalar<S>;

/// The geometric and elliptic operators of a triangulated surface (numga's `Surface`).
pub struct Surface {
    pub topology: Topology<3>,
    /// Half the join of two sides of each triangle.
    pub patches: Field<Patch>,
    /// A vertex function's gradient on each triangle.
    pub gradient: SparseMap<Plane<(Scalar,)>>,
    /// The tangent velocity of a stream function on each triangle.
    #[cfg_attr(not(test), allow(dead_code))] // numga's, the tests use it
    pub velocity: SparseMap<Point<(Scalar,)>>,
    /// A triangle integral shared out to its corners' dual cells, per unit of their area.
    pub vertex_projection: SparseMap<Scalar>,
    /// The Dirichlet form of the vertex functions.
    pub stiffness: SparseMap<Antiscalar<(Scalar,)>>,
    /// The area of each vertex's dual cell: a third of each of its triangles'.
    #[cfg_attr(not(test), allow(dead_code))] // numga's, the tests use it
    pub dual_areas: Field<Scalar>,
    /// The dual cells' areas, as a map from a density to an amount.
    pub mass: SparseMap<Antiscalar<(Scalar,)>>,
    /// The factors of the mass and of the stiffness with vertex zero pinned, kept over every
    /// rate (numga keeps them on the operators at their first `solve`).
    mass_factors: SparseLu<Scalar, f64, Antiscalar>,
    pinned_factors: SparseLu<Scalar, f64, Antiscalar>,
}

/// The operators of the surface with these triangles and vertices (numga's `surface`).
///
/// # Panics
/// If a triangle is flat.
#[must_use]
pub fn surface(topology: Topology<3>, vertices: &Field<Point>) -> Surface {
    let edges = topology.d::<Scalar>(0).weigh(vertices);
    let sides = topology.facets(2).read_all(&edges);
    let patches = sides[0].zip_with(&sides[1], |a, b| (a & b) * 0.5);
    let areas = patches.map(|p| Scalar::new(p.antinorm()));
    // Each corner's simplex gradient: the side facing it over twice the triangle's patch.
    let corners = topology.incidence(2, 0);
    let gradient = corners
        .assemble(|f, k| (sides[k].site(f) | patches.site(f).inverse()) * 0.5 * Scalar::slot());
    let turned = patches.zip_with(&areas, |p, a| Plane::slot() ^ (p * a.inverse()));
    let velocity = SparseMap::from_diagonal(&turned).compose(&gradient);
    // Each vertex's dual cell gets a third of each of its triangles' areas and integrals.
    let gather = topology.means::<Scalar>(2).reverse();
    let dual_areas = &gather * &areas;
    let vertex_projection = &SparseMap::from_diagonal(&dual_areas.map(|a| a.inverse())) * &gather;
    let momentum = SparseMap::from_diagonal(&areas.map(|a| Point::slot().hodge() * a.s()));
    let stiffness = velocity.adjugate().compose(&momentum.compose(&velocity));
    let mass = SparseMap::from_diagonal(&dual_areas.map(|a| Scalar::slot().hodge() * a.s()));
    // Pinning vertex zero (its diagonal doubled) removes the stream function's free constant
    // and leaves the velocities as they are. numga's `stiffness.diagonal() * reference`.
    let corner = stiffness
        .couplings()
        .find(|&(r, c, _)| r == 0 && c == 0)
        .expect("vertex zero is in a triangle")
        .2;
    let n = topology.len(0);
    let pinned = &stiffness + &SparseMap::from_triples([(0, 0, corner)], (n, n));
    Surface {
        mass_factors: mass.factor().expect("no dual cell is empty"),
        pinned_factors: pinned.factor().expect("a connected surface, pinned"),
        topology,
        patches,
        gradient,
        velocity,
        vertex_projection,
        stiffness,
        dual_areas,
        mass,
    }
}

impl Surface {
    /// The area-weighted flow of a stream function on each triangle: its gradient met with
    /// the triangle's patch.
    #[must_use]
    pub fn flows(&self, stream: &Field<Scalar>) -> Field<Point> {
        let gradients = self.gradient.of(stream);
        gradients.zip_with(&self.patches, |g, p| g ^ p)
    }

    /// The advection rate of `function` by the flow of `stream` at each vertex (numga's
    /// `bracket`): the pairing of `function`'s gradient with the flow, integrated over each
    /// triangle and shared out to the dual cells.
    #[must_use]
    pub fn bracket(&self, stream: &Field<Scalar>, function: &Field<Scalar>) -> Field<Scalar> {
        let paired = self
            .gradient
            .of(function)
            .zip_with(&self.flows(stream), |g, flow| g & flow);
        -(&self.vertex_projection * &paired)
    }

    /// Minus the surface Laplacian of a vertex function, positive definite: the stiffness
    /// solved against the lumped mass (numga's `laplacian`).
    #[must_use]
    pub fn laplacian(&self, function: &Field<Scalar>) -> Field<Scalar> {
        self.mass_factors.solve(&self.stiffness.of(function))
    }

    /// The stream function of a vorticity, zero at vertex zero (numga's `stream_function`).
    #[must_use]
    pub fn stream_function(&self, vorticity: &Field<Scalar>) -> Field<Scalar> {
        self.pinned_factors.solve(&self.mass.of(vorticity))
    }

    /// The time derivative of a state (numga's `rate`): the vorticity is advected by the
    /// flow, pulled by the Lorentz bracket of the flux and its current, and damped by
    /// viscosity; the flux is advected by the flow and slips by the resistivity times the
    /// current.
    #[must_use]
    pub fn rate(&self, state: &State, viscosity: f64, resistivity: f64) -> State {
        let State { vorticity, flux } = state;
        let stream = self.stream_function(vorticity);
        let current = self.laplacian(flux);
        let vorticity_rate = &(&self.bracket(&stream, vorticity) - &self.bracket(flux, &current))
            - &(self.laplacian(vorticity) * viscosity);
        let flux_rate = &self.bracket(&stream, flux) - &(current * resistivity);
        State {
            vorticity: vorticity_rate,
            flux: flux_rate,
        }
    }

    /// The states at `n_steps + 1` instants `dt` apart, from `initial`, by the classical
    /// Runge-Kutta step (numga's `evolution`).
    pub fn evolution(
        &self,
        initial: State,
        viscosity: f64,
        resistivity: f64,
        dt: f64,
        n_steps: usize,
    ) -> impl Iterator<Item = State> + '_ {
        let step = move |state: &State| {
            let rate = |s: State| self.rate(&s, viscosity, resistivity);
            Some(gax_numga_examples::shared::mechanics_lie::rk4(
                rate,
                state.clone(),
                dt,
            ))
        };
        core::iter::successors(Some(initial), step).take(n_steps + 1)
    }
}

/// The vorticity and the magnetic flux function on the vertices (numga's `[2] Scalar+[V]`).
#[derive(Clone, Debug)]
pub struct State {
    pub vorticity: Field<Scalar>,
    pub flux: Field<Scalar>,
}

impl Add for State {
    type Output = State;
    fn add(self, other: State) -> State {
        State {
            vorticity: self.vorticity + other.vorticity,
            flux: self.flux + other.flux,
        }
    }
}

impl Mul<f64> for State {
    type Output = State;
    fn mul(self, c: f64) -> State {
        State {
            vorticity: self.vorticity * c,
            flux: self.flux * c,
        }
    }
}
