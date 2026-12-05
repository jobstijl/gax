//! The operators of a liquid layer on a triangulated strip, which numga's `fluids/convection`
//! (`forms`) and `fluids/saltfingers` (`tank_operators`) each write out: the triangles' areas,
//! corner gradients and corner flows, the velocity of a stream function, the outflow of a flux
//! from each dual cell, and the kinetic, viscous and diffusive forms on the vertices. No
//! drawing.
//!
//! One body for two algebras: the two examples compute in algebras of their own, the
//! projective plane joined with three and with four degenerate directions for the quantities a
//! parcel carries, and the formulas are the same in both. This file is not a module of the
//! library: each port includes it by `#[path]` and it is compiled against that port's
//! `crate::quantities`, which names the kinds (`Scalar`, `Upright`, `Potential`, `Drive`,
//! `Point`, `Flux`) and the elements (`readings()`, `directions()`, `unread()`).
//!
//! The liquid's flow is a stream function on the vertices: a unit of it at a corner drives a
//! flow along the facing side. Pressure keeps each dual cell incompressible and drops out.
//! A potential on the vertices (a temperature, a salinity) is linear on each triangle; its
//! drive there is minus its gradient wedged with the reading of its quantity, a conductivity
//! sends the drive to the flux it makes, and the corner gradients wedged with that flux gather
//! the outflow of each dual cell.

use gax::field::{Field, SparseLu, SparseMap};
use gax::mesh::{Incidence, Topology};
use gax_numga_examples::shared::fluids_strip::vertex_form;

use crate::quantities::{
    Drive, Flux, Point, Potential, Scalar, Upright, directions, readings, unread,
};

/// A vertex operator solved with the walls' values held (numga's `holding` and `wall_solver`):
/// for a right-hand side and wall values it solves on the free vertices and leaves the walls'
/// values as they are. The operator on the free vertices is factored once.
pub struct Held {
    form: SparseMap<Scalar>,
    /// The free vertices read from all (`V_free <- V`); run back, the extension by zero.
    reading: SparseMap<Scalar>,
    free: SparseLu<Scalar, f64>,
}

impl Held {
    /// `form` with the vertices off `interior` held.
    ///
    /// # Panics
    /// If the form on the free vertices is singular.
    pub fn new(form: SparseMap<Scalar>, interior: &[usize]) -> Self {
        let reading = SparseMap::<Scalar>::selection(interior, form.shape().0);
        let free = &(&reading * &form) * &reading.transpose_with(|c| c);
        let free = (&free * Scalar::slot()).factor();
        Held {
            free: free.expect("a form that is definite on the free vertices"),
            reading,
            form,
        }
    }

    /// The field that `form` sends to `rhs` on the free vertices, with the values of `walls`
    /// on the walls (`walls` is zero on the free vertices).
    pub fn solve(&self, rhs: &Field<Scalar>, walls: &Field<Scalar>) -> Field<Scalar> {
        let unbalanced = rhs - &(&self.form * walls);
        let free = self.free.solve(&self.reading.weigh(&unbalanced));
        walls + &self.reading.transpose_with(|c| c).weigh(&free)
    }
}

/// The operators of the layer, assembled once.
pub struct Forms {
    /// Each triangle's corners among the closed strip's vertices.
    pub corners: Incidence,
    /// The mean of a vertex field over each triangle's corners (`F <- V`).
    pub corner_mean: SparseMap<Scalar>,
    pub areas: Field<Scalar>,
    /// The gradient of each corner's shape function on its triangle.
    pub gradients: [Field<Upright>; 3],
    /// The flow that a unit of stream function at each corner drives through its triangle:
    /// half the facing side.
    pub flows: [Field<Point>; 3],
    /// The velocity on each triangle of a stream function on the vertices (`F <- V`).
    pub stream_velocity: SparseMap<Point<(Scalar,)>>,
    /// The outflow from each dual cell of a flux on the triangles (`V <- F`).
    pub cell_outflow: SparseMap<Point<(Flux,)>>,
    /// Each vertex's dual cell: a third of every triangle around it.
    pub dual_areas: Field<Scalar>,
    /// The kinetic form of the stream function (`V <- V`): half its square is the energy.
    pub kinetic: SparseMap<Scalar>,
    /// The viscous form: the lumped vorticity squared over the dual cells.
    pub viscous: SparseMap<Scalar>,
}

/// The operators, from the opened strip's triangle geometry onto the closed strip's vertices
/// (`vertices` are the opened strip's). The two strips list the same triangles in the same
/// order, each with the same corners in the same order
/// (`gax_numga_examples::shared::fluids_strip`).
pub fn forms(
    closed: &Topology<3>,
    opened: &Topology<3>,
    vertices: &Field<Point>,
    density: f64,
    viscosity: f64,
) -> Forms {
    let faces = opened.len(2);
    let opened_corners = opened.incidence(2, 0);
    let corner_points = [0, 1, 2].map(|k| opened_corners.pick(k, vertices));
    let facing = opened.off(2, 0);
    let unread = unread();
    // Twice each triangle's signed area: three corners joined with the units of the quantities.
    let areas: Field<Scalar> = (0..faces)
        .map(|f| {
            let [a, b, c] = [0, 1, 2].map(|k| corner_points[k].site(f));
            Scalar::new((a & b & c & unread).norm() / 2.0)
        })
        .collect();
    // A corner's gradient: the reading that vanishes on the facing side and on the quantities
    // (their join), and reads one at the corner.
    let gradients: [Field<Upright>; 3] = [0, 1, 2].map(|k| {
        let (from, to) = (facing[0].pick(k, vertices), facing[1].pick(k, vertices));
        (0..faces)
            .map(|f| {
                let plane = (from.site(f) & to.site(f)) & unread;
                let height = plane & corner_points[k].site(f);
                (plane * height.inverse()).cast::<Upright>()
            })
            .collect()
    });
    let corners = closed.incidence(2, 0);
    let corner_mean = closed.means::<Scalar>(2);
    let dual_areas = corner_mean.transpose_with(|c| c).weigh(&areas);
    // A unit of stream function at a corner drives flow along the facing side.
    let edges = opened.d::<Scalar>(0).weigh(vertices);
    let sides = opened.facets(2);
    let flows = [0, 1, 2].map(|k| &sides.read(k, &edges) * 0.5);
    let velocity = |f: usize, k: usize| flows[k].site(f) * areas.site(f).inverse();
    let stream_velocity = corners.assemble(|f, k| velocity(f, k) * Scalar::slot());
    // The outflow of a flux from each dual cell: the corner gradients wedged with it.
    let triangle_corners = (0..faces).flat_map(|f| (0..3).map(move |k| (f, k)));
    let cell_outflow = SparseMap::from_triples(
        triangle_corners.map(|(f, k)| {
            let gather = (gradients[k].site(f) ^ Flux::slot()) * areas.site(f).s();
            (corners.site(f, k), f, gather)
        }),
        (closed.len(0), faces),
    );
    // The kinetic form: inertia pairs the corners' velocities across each triangle.
    let [along, up] = readings().map(|reading| reading * (reading & Point::slot()));
    let inertia = (along + up) * density;
    let kinetic = vertex_form(&corners, |f, a, b| {
        (inertia.of(velocity(f, a)) & velocity(f, b)) * areas.site(f).s()
    });
    // The vorticity lumped on the dual cells, and the viscous form from its square.
    let lumping = dual_areas.map(|area| Scalar::new(1.0 / (density * density * area.s())));
    let lumped = &kinetic.transpose_with(|c| c) * &SparseMap::from_diagonal(&lumping);
    let viscous = &lumped * &kinetic * viscosity;
    Forms {
        corners,
        corner_mean,
        areas,
        gradients,
        flows,
        stream_velocity,
        cell_outflow,
        dual_areas,
        kinetic,
        viscous,
    }
}

impl Forms {
    /// The diffusive form of the quantity that `potential` reads and `unit` is a unit of, at
    /// unit conductivity (`V <- V`): the conduction of heat for the temperature and entropy,
    /// the diffusion of salt for the salinity and salt. A unit of the potential at a corner
    /// has the drive `-(gradient ^ potential)` on its triangle; the conductivity sends a drive
    /// to a flux of the quantity along each direction of the plane; the gradients wedged with
    /// that flux are the outflow, and `potential` reads the quantity out of it.
    pub fn diffusion(&self, potential: Potential, unit: Point) -> SparseMap<Scalar> {
        let swept = directions().map(|direction| direction & unit);
        let [along, up] = swept.map(|flux| flux * (Drive::slot() & flux));
        let conductivity = along + up;
        vertex_form(&self.corners, |f, a, b| {
            let drive = -(self.gradients[b].site(f) ^ potential);
            let outflow = self.gradients[a].site(f) ^ conductivity.of(drive);
            (potential & outflow) * self.areas.site(f).s()
        })
    }

    /// The load at each vertex of a pairing of every triangle's corner flows: `work(f, flow)`
    /// summed onto the corner whose stream function drives `flow` through triangle `f`.
    pub fn corner_load(&self, mut work: impl FnMut(usize, Point) -> Scalar) -> Field<Scalar> {
        let mut load = Field::zeros(self.corners.inputs());
        for f in 0..self.corners.outputs() {
            for (k, flows) in self.flows.iter().enumerate() {
                let at = self.corners.site(f, k);
                load.sites_mut()[at] = load.site(at) + work(f, flows.site(f));
            }
        }
        load
    }
}
