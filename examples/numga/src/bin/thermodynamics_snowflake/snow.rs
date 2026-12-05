//! The math: the algebra, a triangulated dish's areas, gradients and vertex cells, the free
//! energy of the ice's edge and its slope, the total entropy, the push on the phase, and a
//! step of growth. No drawing.
//!
//! numga's algebra is the projective plane `x+ y+ w0` joined with three degenerate directions
//! `v0 i0 h0` for volume, ice and heat. A vector is a plane equation, extrinsic; a point is
//! an antivector, intrinsic (ADR-051), and holds a place (the duals of `x`, `y`, `w`) or a
//! parcel of water (the duals of `v`, `i`, `h`: a volume with its ice and its heat, read by
//! `i & parcel` and `h & parcel`). Freezing is one direction among the quantities, `ice +
//! latent_heat * heat`; the plane `h - latent_heat * i` reads a parcel's energy and reads
//! nothing of that direction. A quantity's drive is minus a gradient wedged with its plane, a
//! bivector, and the sweeps of the plane's directions take drives to fluxes.
//!
//! The steepness of the phase times the crystal's axis is an element `a + b xy` of the plane's
//! even subalgebra, a complex number whose angle is the edge's against the axis: the scalar
//! part of its sixth power is `|steepness|^6 cos(6 angle)`, the six-fold term, with no angle
//! taken. It is the one place where the plane's metric enters.
//!
//! No generator squares to a negative number, so numga's `dual()` is gax's, coefficient for
//! coefficient (the fixture of the tests checks it on the areas' signs).

use gax::Real;
use gax::field::{Field, SparseMap};
use gax::mesh::{Incidence, Topology};

gax::algebra! {
    algebra crystal "The projective plane with degenerate directions for volume, ice and heat, numga's `x+y+w0` times `v0i0h0`.";
    basis ex = 1, ey = 1, ew = 0, ev = 0, ei = 0, eh = 0;
    subalgebra pga2d as [ew, ex, ey];
    no Multivector;
    kind Scalar = [1] "A number; intrinsic, the join of six points: an area, a cell's amount.";
    kind Plane = [ex, ey, ew, ev, ei, eh] "A plane equation: it reads a point by `plane & point`.";
    kind Bivector = [exy, exw, exv, exi, exh, eyw, eyv, eyi, eyh, ewv, ewi, ewh, evi, evh, eih] "A gradient wedged with a quantity's plane: a drive.";
    kind Trivector = [exyw, exyv, exyi, exyh, exwv, exwi, exwh, exvi, exvh, exih, eywv, eywi, eywh, eyvi, eyvh, eyih, ewvi, ewvh, ewih, evih] "Intrinsic, the join of three points: a triangle, the three quantities' units together.";
    kind Quadvector = [ewvih, evyih, eywih, ewyvh, eywvi, exvih, ewxih, exwvh, ewxvi, exyih, eyxvh, exyvi, exywh, eyxwi, exywv] intrinsic "The bivectors' complements in their order, the join of two points: a side, a sweep.";
    kind Point = [eywvih, ewxvih, exyvih, eyxwih, exywvh, eyxwvi] intrinsic "A point, the vectors' complements in their order: the duals of `x y w v i h`.";
    versor Turn = [1, exy] "The plane's even elements: the steepness times the crystal's axis, and its powers.";
    part Upright = [ex, ey] "A spatial plane: a gradient, the crystal's axis.";
    part Drive = [exi, exh, eyi, eyh] "A spatial gradient wedged with the plane of ice or of heat.";
    part Flux = [ewyvh, eywvi, exwvh, ewxvi] intrinsic "A unit of ice or of heat swept along a direction: the drives' complements, the duals of `xi xh yi yh`.";
    part Spatial = [eywvih, ewxvih] intrinsic "A direction of the plane: the duals of `x` and `y`.";
}

pub use crystal::{Drive, Flux, Plane, Point, Scalar, Spatial, Turn, Upright};

/// A triangle's area or a vertex cell's, and what is summed over them (an energy, an entropy,
/// a cell's loss in a unit of time): the join of six points, oriented within itself (numga's
/// `Antiscalar`). One divided by another is a rate, a plain number.
pub type Area<S = (), T = f64> = crystal::intrinsic::Scalar<S, T>;
/// The cell of the conduction operator: a vertex's heat to what another's cell loses.
pub type Cell = Area<(Scalar,)>;
/// numga's `Spreading`: an isotropic material, drives to fluxes.
pub type Spreading<T = f64> = Flux<(Drive,), T>;

/// The planes that read a parcel's volume, ice and heat.
pub fn v() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
}

pub fn i() -> Plane {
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

pub fn ice() -> Point {
    i().dual()
}

pub fn heat() -> Point {
    h().dual()
}

/// numga's `ice_content`: a parcel's share of ice at a phase, a smooth quintic step from
/// nothing in water to one in ice, flat at both.
pub fn ice_content<T: Real>(phase: T) -> T {
    let c = T::from_f64;
    phase * phase * phase * (c(10.0) - c(15.0) * phase + c(6.0) * phase * phase)
}

/// The slope of [`ice_content`]: `30 phase² (1 − phase)²`, nothing in water and in ice.
pub fn held_slope(phase: f64) -> f64 {
    30.0 * phase * phase * (1.0 - phase) * (1.0 - phase)
}

/// numga's `spreading`: the isotropic material of heat and of ice at unit rate. Each direction
/// joined with a quantity's unit is a sweep, which reads a drive and carries the quantity
/// along itself.
pub fn spreading() -> Spreading {
    let sweeps = [heat(), ice()]
        .into_iter()
        .flat_map(|amount| directions().map(|direction| (direction & amount).cast::<Flux>()));
    sweeps
        .map(|sweep| sweep * (sweep & Drive::slot()))
        .fold(Spreading::zero(), |sum, m| sum + m)
}

/// A triangulated dish (numga's `triangles` and `operators`): each triangle's corners, its
/// area and its corners' simplex gradients, each vertex's dual cell (a third of its
/// triangles), the gradient of a field of numbers on the vertices, and the vertex operator of
/// heat conduction.
pub struct Dish {
    pub corners: Incidence,
    pub areas: Field<Area>,
    pub gradients: [Field<Upright>; 3],
    pub dual_areas: Field<Area>,
    pub gradient: SparseMap<Upright<(Scalar,)>>,
    pub conduction: SparseMap<Cell>,
}

impl Dish {
    /// The dish of the triangles on the vertices. The three corners joined with the three
    /// quantities' units are twice the area. The side facing a corner, joined with those
    /// units, is the plane through the side whatever a parcel holds; divided by its reading of
    /// the corner it reads one there, and its spatial part is the corner's gradient.
    pub fn new(topology: &Topology<3>, vertices: &Field<Point>) -> Dish {
        let corners = topology.incidence(2, 0);
        let facing = topology.off(2, 0);
        let unread = volume() & ice() & heat();
        let corner = |k: usize, face: usize| vertices.site(corners.site(face, k));
        let areas: Field<Area> = Field::from_fn(corners.outputs(), |face| {
            (corner(0, face) & corner(1, face) & corner(2, face) & unread) * 0.5
        });
        let gradients = [0, 1, 2].map(|k| {
            Field::from_fn(corners.outputs(), |face| {
                let side =
                    vertices.site(facing[0].site(face, k)) & vertices.site(facing[1].site(face, k));
                let through = side & unread;
                (through * (through & corner(k, face)).inverse()).cast::<Upright>()
            })
        });
        let mut dual_areas = Field::<Area>::zeros(corners.inputs());
        for face in 0..corners.outputs() {
            for k in 0..3 {
                dual_areas.sites_mut()[corners.site(face, k)] += areas.site(face) * (1.0 / 3.0);
            }
        }
        let gradient = corners.assemble(|face, k| gradients[k].site(face) * Scalar::slot());
        // What a corner's cell loses of heat from another corner's: minus that corner's
        // gradient wedged with `h` is the drive, the material takes it to a flux, and this
        // corner's gradient wedged with the flux is the heat leaving through its share.
        let conductivity = spreading();
        let triples = (0..corners.outputs()).flat_map(|face| {
            let (corners, gradients, areas) = (&corners, &gradients, &areas);
            (0..9).map(move |pair| {
                let (to, from) = (pair / 3, pair % 3);
                let drive = -(gradients[from].site(face) ^ h()).cast::<Drive>();
                let leaving = h() & (gradients[to].site(face) ^ conductivity.of(drive));
                let cell = Scalar::slot() * (areas.site(face) * leaving);
                (corners.site(face, to), corners.site(face, from), cell)
            })
        });
        let conduction = SparseMap::from_triples(triples, (corners.inputs(), corners.inputs()));
        Dish {
            corners,
            areas,
            gradients,
            dual_areas,
            gradient,
            conduction,
        }
    }

    /// Each triangle's corners.
    pub fn faces(&self) -> Vec<[usize; 3]> {
        (0..self.corners.outputs())
            .map(|face| [0, 1, 2].map(|k| self.corners.site(face, k)))
            .collect()
    }
}

/// The ice's edge: the crystal's axis, the edge's mean width, its six-fold anisotropy, the
/// steepness below which the anisotropy fades, and the height of the double well between
/// water and ice.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub crystal_axis: Upright,
    pub mean_width: f64,
    pub anisotropy: f64,
    pub regularization: f64,
    pub well_height: f64,
}

/// A triangle's edge at a steepness: the phase's flux, the squared steepness (the drive paired
/// with the flux), the steepness times the crystal's axis, the six-fold term, the reach, and
/// the edge's width.
struct Reading<T: Real> {
    flux: Flux<(), T>,
    squared_steepness: T,
    turn: Turn<(), T>,
    six_fold: T,
    reach: T,
    width: T,
}

impl Edge {
    /// The edge on a triangle of the given steepness, in the `material`. The sixth power of
    /// `steepness * crystal_axis` has the scalar part `|steepness|^6 cos(6 angle)`.
    fn read<T: Real>(&self, material: Spreading<T>, steepness: Upright<(), T>) -> Reading<T> {
        let c = T::from_f64;
        let drive = -(steepness ^ i().map_coefs(c)).cast::<Drive>();
        let flux = material.of(drive);
        let squared_steepness = (drive & flux).s();
        let turn = steepness * self.crystal_axis.map_coefs(c);
        let third_power = turn * turn * turn;
        let six_fold = (third_power * third_power).s();
        let reach = squared_steepness + c(self.regularization * self.regularization);
        let width = c(self.mean_width)
            * (T::one() + c(self.anisotropy) * six_fold / (reach * reach * reach));
        Reading {
            flux,
            squared_steepness,
            turn,
            six_fold,
            reach,
            width,
        }
    }

    /// A triangle's share of the edge's gradient energy: half the squared width times the
    /// squared steepness, over its area.
    pub fn gradient_energy<T: Real>(
        &self,
        material: Spreading<T>,
        area: Area,
        steepness: Upright<(), T>,
    ) -> Area<(), T> {
        let at = self.read(material, steepness);
        area.map_coefs(T::from_f64)
            .gp(at.width * at.width * at.squared_steepness * T::from_f64(0.5))
    }

    /// A vertex cell's share of the double well: `well_height phase² (1 − phase)²` over its
    /// area.
    pub fn well_energy<T: Real>(&self, cell: Area, phase: T) -> Area<(), T> {
        let well =
            T::from_f64(self.well_height) * phase * phase * (T::one() - phase) * (T::one() - phase);
        cell.map_coefs(T::from_f64).gp(well)
    }

    /// The flux that pulls on a triangle's corners: the derivative of its gradient energy per
    /// area along the phase's drive. The squared steepness varies by twice the flux; the
    /// six-fold term by `6 crystal_axis turn^5`, a plane, which the material takes to a flux
    /// as it does the steepness.
    pub fn pull(&self, material: Spreading, steepness: Upright) -> Flux {
        let at = self.read(material, steepness);
        let fifth_power = at.turn * at.turn * at.turn * at.turn * at.turn;
        let slope = (self.crystal_axis * fifth_power).cast::<Upright>() * 6.0;
        let slope_flux = material.of(-(slope ^ i()).cast::<Drive>());
        let cube = at.reach * at.reach * at.reach;
        let turning = (slope_flux * (1.0 / cube)
            - at.flux * (6.0 * at.six_fold / (cube * at.reach)))
            * (self.mean_width * self.anisotropy);
        at.flux * (at.width * at.width) + turning * (at.squared_steepness * at.width)
    }
}

/// numga's `edge_free_energy`: the free energy of the ice's edge, the anisotropic gradient
/// energy over the triangles and the double well over the vertex cells.
pub fn edge_free_energy(dish: &Dish, edge: &Edge, phase: &Field<Scalar>) -> Area {
    let steepness: Field<Upright> = dish.gradient.of(phase);
    let material = spreading();
    let gradient = steepness.zip_with(&dish.areas, |s, area| {
        edge.gradient_energy(material, area, s)
    });
    let well = phase.zip_with(&dish.dual_areas, |p, cell| edge.well_energy(cell, p.s()));
    gradient.sum() + well.sum()
}

/// numga's `edge_slope`: the derivative of the edge's free energy along each vertex's phase,
/// written out. Each corner's drive paired with its triangle's pull, over the triangle's
/// area, gathered at the vertices, with the double well's slope over each cell.
pub fn edge_slope(dish: &Dish, edge: &Edge, phase: &Field<Scalar>) -> Field<Area> {
    let steepness: Field<Upright> = dish.gradient.of(phase);
    let mut slopes = phase.zip_with(&dish.dual_areas, |p, cell| {
        let p = p.s();
        cell * (2.0 * edge.well_height * p * (1.0 - p) * (1.0 - 2.0 * p))
    });
    let material = spreading();
    for face in 0..dish.corners.outputs() {
        let pull = edge.pull(material, steepness.site(face));
        for k in 0..3 {
            let corner_drive = -(dish.gradients[k].site(face) ^ i()).cast::<Drive>();
            slopes.sites_mut()[dish.corners.site(face, k)] +=
                dish.areas.site(face) * (corner_drive & pull);
        }
    }
    slopes
}

/// The water: the ice's edge, the phase's relaxation time, the latent heat of a unit of ice,
/// the melting temperature above the cold water's, and absolute zero on that scale.
#[derive(Clone, Copy, Debug)]
pub struct Water {
    pub edge: Edge,
    pub relaxation_time: f64,
    pub latent_heat: f64,
    pub melting_temperature: f64,
    pub absolute_zero: f64,
}

impl Water {
    /// The melting temperature above absolute zero.
    pub fn absolute_melting(&self) -> f64 {
        self.melting_temperature - self.absolute_zero
    }

    /// The direction of freezing among the quantities: a unit of ice, and its latent heat
    /// released.
    pub fn freezing(&self) -> Point {
        ice() + heat() * self.latent_heat
    }

    /// The plane that reads a parcel's energy: its heat less the latent heat its ice gave up.
    #[cfg_attr(not(test), allow(dead_code))] // numga's test, and the port's of what a run keeps
    pub fn energy(&self) -> Plane {
        h() - i() * self.latent_heat
    }

    /// A parcel's entropy per volume: the logarithm of its absolute temperature, less the
    /// latent heat over the melting temperature for its ice.
    pub fn parcel_entropy<T: Real>(&self, parcel: Point<(), T>) -> T {
        let c = T::from_f64;
        let absolute = (h().map_coefs(c) & parcel).s() - c(self.absolute_zero);
        absolute.ln()
            - c(self.latent_heat / self.absolute_melting()) * (i().map_coefs(c) & parcel).s()
    }

    /// numga's `total_entropy`: the parcels' entropy over the cells, less the edge's free
    /// energy over the melting temperature.
    pub fn total_entropy(
        &self,
        dish: &Dish,
        parcels: &Field<Point>,
        phase: &Field<Scalar>,
    ) -> Area {
        let cells = parcels.zip_with(&dish.dual_areas, |p, cell| cell * self.parcel_entropy(p));
        cells.sum() - edge_free_energy(dish, &self.edge, phase) * (1.0 / self.absolute_melting())
    }

    /// numga's `phase_drive`: the entropy's derivative along each vertex's phase at fixed
    /// energy, times the melting temperature: the push to freeze less the edge's slope. Heat
    /// raises the entropy by one over the absolute temperature, ice lowers it by the latent
    /// heat over the melting temperature; that slope's reading of the freezing direction is
    /// the entropy made by a unit of ice, and a parcel gains ice with its phase by
    /// [`held_slope`].
    pub fn phase_drive(
        &self,
        dish: &Dish,
        parcels: &Field<Point>,
        phase: &Field<Scalar>,
    ) -> Field<Area> {
        let slopes = edge_slope(dish, &self.edge, phase);
        Field::from_fn(phase.len(), |vertex| {
            let absolute = (h() & parcels.site(vertex)).s() - self.absolute_zero;
            let entropy_slope =
                h() * (1.0 / absolute) - i() * (self.latent_heat / self.absolute_melting());
            let made = (entropy_slope & self.freezing()).s();
            let push = self.absolute_melting() * made * held_slope(phase.site(vertex).s());
            dish.dual_areas.site(vertex) * push - slopes.site(vertex)
        })
    }

    /// numga's `step`: the phase relaxed along its drive, each parcel moved along the
    /// freezing direction by the ice its new phase holds, and heat conducted.
    pub fn step(
        &self,
        dish: &Dish,
        dt: f64,
        parcels: &Field<Point>,
        phase: &Field<Scalar>,
    ) -> (Field<Point>, Field<Scalar>) {
        let drive = self.phase_drive(dish, parcels, phase);
        let next_phase = Field::from_fn(phase.len(), |vertex| {
            let rate = drive.site(vertex) * dish.dual_areas.site(vertex).inverse();
            phase.site(vertex) + rate * (dt / self.relaxation_time)
        });
        let lost: Field<Area> = dish.conduction.of(&parcels.map(|parcel| h() & parcel));
        let next_parcels = Field::from_fn(parcels.len(), |vertex| {
            let parcel = parcels.site(vertex);
            let ice_gained = ice_content(next_phase.site(vertex).s()) - (i() & parcel).s();
            let conducted = -(lost.site(vertex) * dish.dual_areas.site(vertex).inverse()).s();
            parcel + self.freezing() * ice_gained + heat() * (dt * conducted)
        });
        (next_parcels, next_phase)
    }

    /// numga's `growth`: the parcels and the phase at instants `stride` steps apart, from the
    /// given ones on, for as long as they are asked for.
    pub fn growth(
        self,
        dish: &Dish,
        dt: f64,
        parcels: Field<Point>,
        phase: Field<Scalar>,
        stride: usize,
    ) -> Growth<'_> {
        Growth {
            water: self,
            dish,
            dt,
            stride,
            state: (parcels, phase),
            started: false,
        }
    }
}

/// A crystal growing: the states of [`Water::growth`], each `stride` steps after the last.
pub struct Growth<'a> {
    water: Water,
    dish: &'a Dish,
    dt: f64,
    stride: usize,
    state: (Field<Point>, Field<Scalar>),
    started: bool,
}

impl Iterator for Growth<'_> {
    type Item = (Field<Point>, Field<Scalar>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.started {
            for _ in 0..self.stride {
                let (parcels, phase) = &self.state;
                self.state = self.water.step(self.dish, self.dt, parcels, phase);
            }
        }
        self.started = true;
        Some(self.state.clone())
    }
}
