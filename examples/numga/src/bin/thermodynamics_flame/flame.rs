//! The math: the algebra, a triangulated disc's areas, gradients and vertex cells, the vertex
//! operators of conduction and diffusion, and a step of burning. No drawing.
//!
//! numga's algebra is the projective plane `x+ y+ w0` joined with three degenerate directions
//! `v0 f0 h0` for volume, fuel and heat. A vector is a plane equation, extrinsic; a point is
//! an antivector, intrinsic (ADR-051), and holds a place (the duals of `x`, `y`, `w`) or a
//! parcel of the mixture (the duals of `v`, `f`, `h`: a volume with its fuel and its heat,
//! read by `f & parcel` and `h & parcel`). Burning is one direction among the quantities,
//! `heat - fuel`; the plane `h + f` reads a parcel's enthalpy and reads nothing of that
//! direction. A quantity's drive is minus a gradient wedged with its plane, a bivector; a
//! direction joined with the quantity's unit is a sweep, and the sweeps of a quantity take
//! its drives to its fluxes.
//!
//! No generator squares to a negative number, so numga's `dual()` is gax's, coefficient for
//! coefficient (the fixture of the tests checks it on the areas' signs).

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;

gax::algebra! {
    algebra mixture "The projective plane with degenerate directions for volume, fuel and heat, numga's `x+y+w0` times `v0f0h0`.";
    basis ex = 1, ey = 1, ew = 0, ev = 0, ef = 0, eh = 0;
    subalgebra pga2d as [ew, ex, ey];
    no Multivector;
    kind Scalar = [1] "A number; intrinsic, the join of six points: an area, a cell's amount.";
    kind Plane = [ex, ey, ew, ev, ef, eh] "A plane equation: it reads a point by `plane & point`.";
    kind Bivector = [exy, exw, exv, exf, exh, eyw, eyv, eyf, eyh, ewv, ewf, ewh, evf, evh, efh] "A gradient wedged with a quantity's plane: a drive.";
    kind Trivector = [exyw, exyv, exyf, exyh, exwv, exwf, exwh, exvf, exvh, exfh, eywv, eywf, eywh, eyvf, eyvh, eyfh, ewvf, ewvh, ewfh, evfh] "Intrinsic, the join of three points: a triangle, the three quantities' units together.";
    kind Quadvector = [ewvfh, evyfh, eywfh, ewyvh, eywvf, exvfh, ewxfh, exwvh, ewxvf, exyfh, eyxvh, exyvf, exywh, eyxwf, exywv] intrinsic "The bivectors' complements in their order, the join of two points: a side, a sweep.";
    kind Point = [eywvfh, ewxvfh, exyvfh, eyxwfh, exywvh, eyxwvf] intrinsic "A point, the vectors' complements in their order: the duals of `x y w v f h`.";
    part Upright = [ex, ey] "A spatial plane: a gradient.";
    part Drive = [exf, exh, eyf, eyh] "A spatial gradient wedged with the plane of fuel or of heat.";
    part Flux = [ewyvh, eywvf, exwvh, ewxvf] intrinsic "A unit of fuel or of heat swept along a direction: the drives' complements, the duals of `xf xh yf yh`.";
    part Spatial = [eywvfh, ewxvfh] intrinsic "A direction of the plane: the duals of `x` and `y`.";
}

pub use mixture::{Drive, Flux, Plane, Point, Scalar, Spatial, Upright};

/// A triangle's area or a vertex cell's, and what a cell loses in a unit of time: the join of
/// six points, oriented within itself (numga's `Antiscalar`). Turning the triangles over
/// negates every one of them together, and a rate, one divided by another, stays.
pub type Area = mixture::intrinsic::Scalar;
/// The cell of a vertex operator: a vertex's reading to the amount another's cell loses.
pub type Cell = mixture::intrinsic::Scalar<(Scalar,)>;
/// A quantity's transport, drives to fluxes.
pub type Transport = Flux<(Drive,)>;

/// The planes that read a parcel's volume, fuel and heat.
pub fn v() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
}

pub fn f() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
}

pub fn h() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
}

/// The unit directions across and up the plane (numga's `directions`).
pub fn directions() -> [Spatial; 2] {
    [Upright::new(1.0, 0.0).dual(), Upright::new(0.0, 1.0).dual()]
}

/// The units of the three quantities: the duals of their planes.
pub fn volume() -> Point {
    v().dual()
}

pub fn fuel() -> Point {
    f().dual()
}

pub fn heat() -> Point {
    h().dual()
}

/// The reaction's direction among the quantities: a unit of fuel becomes a unit of heat.
pub fn reaction() -> Point {
    heat() - fuel()
}

/// The enthalpy's plane: it reads a parcel's sensible heat with the chemical heat of its fuel.
pub fn energy() -> Plane {
    h() + f()
}

/// A parcel of unit volume with a share `burnt` of its fuel turned to heat.
pub fn parcel(burnt: f64) -> Point {
    volume() + heat() * burnt + fuel() * (1.0 - burnt)
}

/// numga's `triangles`: each triangle's area, its corners' simplex gradients, and each
/// vertex's dual cell, a third of its triangles. The three corners joined with the three
/// quantities' units are twice the area. The side facing a corner, joined with those units, is
/// the plane through the side whatever a parcel holds; divided by its reading of the corner
/// it reads one there, and its spatial part is the corner's gradient.
pub fn triangles(
    topology: &Topology<3>,
    vertices: &Field<Point>,
) -> (Field<Area>, [Field<Upright>; 3], Field<Area>) {
    let at = topology.incidence(2, 0);
    let facing = topology.off(2, 0);
    let unread = volume() & fuel() & heat();
    let corner = |k: usize, face: usize| vertices.site(at.site(face, k));
    let areas = Field::from_fn(at.outputs(), |face| {
        (corner(0, face) & corner(1, face) & corner(2, face) & unread) * 0.5
    });
    let gradients = [0, 1, 2].map(|k| {
        Field::from_fn(at.outputs(), |face| {
            let side =
                vertices.site(facing[0].site(face, k)) & vertices.site(facing[1].site(face, k));
            let through = side & unread;
            (through * (through & corner(k, face)).inverse()).cast::<Upright>()
        })
    });
    let mut dual_areas = Field::<Area>::zeros(at.inputs());
    for face in 0..at.outputs() {
        for k in 0..3 {
            dual_areas.sites_mut()[at.site(face, k)] += areas.site(face) * (1.0 / 3.0);
        }
    }
    (areas, gradients, dual_areas)
}

/// A quantity's isotropic transport at unit rate: each direction joined with the quantity's
/// unit is a sweep, which reads a drive and carries the quantity along itself.
pub fn spreading(amount: Point) -> Transport {
    directions()
        .into_iter()
        .map(|direction| {
            let sweep = (direction & amount).cast::<Flux>();
            sweep * (sweep & Drive::slot())
        })
        .fold(Transport::zero(), |sum, m| sum + m)
}

/// The vertex operator of a quantity's transport: what each vertex's cell loses of the
/// quantity read by `plane` in a unit of time, from the vertices' readings. On a triangle a
/// corner's reading falls along its gradient, minus the gradient wedged with the plane is the
/// drive, the transport takes it to a flux, and another corner's gradient wedged with the flux
/// is the amount leaving through that corner's share of the triangle.
pub fn outflow(
    topology: &Topology<3>,
    areas: &Field<Area>,
    gradients: &[Field<Upright>; 3],
    plane: Plane,
    transport: Transport,
) -> SparseMap<Cell> {
    let at = topology.incidence(2, 0);
    let triples = (0..at.outputs()).flat_map(|face| {
        let at = &at;
        (0..9).map(move |pair| {
            let (to, from) = (pair / 3, pair % 3);
            let drive = -(gradients[from].site(face) ^ plane).cast::<Drive>();
            let leaving = plane & (gradients[to].site(face) ^ transport.of(drive));
            let cell = Scalar::slot() * (areas.site(face) * leaving);
            (at.site(face, to), at.site(face, from), cell)
        })
    });
    SparseMap::from_triples(triples, (at.inputs(), at.inputs()))
}

/// A mixture burning on an insulated disc (the arguments of numga's `burning`, assembled):
/// the vertex operators of conduction and of fuel diffusion, the vertex cells, Arrhenius's
/// prefactor and activation temperature, the unburnt temperature, and the time step.
pub struct Flame {
    pub conduction: SparseMap<Cell>,
    pub diffusion: SparseMap<Cell>,
    pub dual_areas: Field<Area>,
    pub prefactor: f64,
    pub activation: f64,
    pub unburnt_temperature: f64,
    pub dt: f64,
}

impl Flame {
    /// The flame on a triangulated disc: unit conductivity, the fuel's diffusivity beside it.
    #[allow(clippy::too_many_arguments)] // numga's `burning` takes them one by one
    pub fn new(
        topology: &Topology<3>,
        areas: &Field<Area>,
        gradients: &[Field<Upright>; 3],
        dual_areas: Field<Area>,
        fuel_diffusivity: f64,
        prefactor: f64,
        activation: f64,
        unburnt_temperature: f64,
        dt: f64,
    ) -> Flame {
        let conductivity = spreading(heat());
        let diffusivity = spreading(fuel()) * fuel_diffusivity;
        Flame {
            conduction: outflow(topology, areas, gradients, h(), conductivity),
            diffusion: outflow(topology, areas, gradients, f(), diffusivity),
            dual_areas,
            prefactor,
            activation,
            unburnt_temperature,
            dt,
        }
    }

    /// numga's `fuel_loss`: the fuel each parcel burns in one step, the exact decay at
    /// Arrhenius's rate for the parcel's temperature.
    pub fn fuel_loss(&self, parcels: &Field<Point>) -> Field<Scalar> {
        parcels.map(|parcel| {
            let temperature = self.unburnt_temperature + (h() & parcel).s();
            let rate = self.prefactor * (-self.activation / temperature).exp();
            (f() & parcel) * (1.0 - (-self.dt * rate).exp())
        })
    }

    /// The volumetric reaction rate: the fuel lost in a step, per unit of time.
    pub fn reaction_rate(&self, parcels: &Field<Point>) -> Field<Scalar> {
        self.fuel_loss(parcels).scaled(1.0 / self.dt)
    }

    /// The rate at which each parcel gains the quantity read by `plane`: minus what its cell
    /// loses, per unit of the cell's area.
    fn rate(
        &self,
        operator: &SparseMap<Cell>,
        plane: Plane,
        parcels: &Field<Point>,
    ) -> Field<Scalar> {
        let lost: Field<Area> = operator.of(&parcels.map(|parcel| plane & parcel));
        lost.zip_with(&self.dual_areas, |lost, cell| -(lost * cell.inverse()))
    }

    /// numga's `step`: the parcels after one step, burnt along the reaction's direction and
    /// with heat and fuel spread explicitly.
    pub fn step(&self, parcels: &Field<Point>) -> Field<Point> {
        let loss = self.fuel_loss(parcels);
        let heat_rate = self.rate(&self.conduction, h(), parcels);
        let fuel_rate = self.rate(&self.diffusion, f(), parcels);
        Field::from_fn(parcels.len(), |vertex| {
            let spread = heat() * heat_rate.site(vertex).s() + fuel() * fuel_rate.site(vertex).s();
            parcels.site(vertex) + reaction() * loss.site(vertex).s() + spread * self.dt
        })
    }

    /// The parcels after `n` steps.
    pub fn advance(&self, parcels: &Field<Point>, n: usize) -> Field<Point> {
        (0..n).fold(parcels.clone(), |parcels, _| self.step(&parcels))
    }
}
