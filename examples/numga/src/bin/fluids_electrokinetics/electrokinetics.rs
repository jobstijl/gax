//! The math (numga's `core.py` and `numerical.py`): the periodic strip of a channel and its
//! triangles, the double layer at its charged walls, the coupled flow of liquid and charge
//! under a drive, what the flow dissipates, and the transport of a dye. No drawing.
//!
//! A unit of liquid is the parcel `volume + charge · time`; an ion or a dye molecule carries
//! charge and no volume. A drive is minus a potential's gradient wedged with what the potential
//! reads, `-(gradient ^ (pressure · v + potential · t))`; it acts on a parcel by
//! `drive.commutator(parcel)`, a force, and spends the power `drive & flux` on a flux. The
//! stream function on the vertices moves volume across the triangles' sides with no
//! accumulation, vorticity around the dual cells resists it, and the induced potential keeps
//! the current free of divergence.
//!
//! Lengths are in bulk Debye lengths, potentials in thermal volts, surface charges in
//! permittivity times thermal volts per Debye length.

use core::ops::{Add, Mul};

use gax::field::{BlockLu, BlockMap, Field, SparseMap};
use gax::mesh::{Incidence, Topology};
use gax::{Extensor, Real, pga2d};
use gax_numga_examples::shared::fluids_strip::vertex_form;

use crate::quantities::{
    Drive, Flux, Point, Scalar, Upright, axis, directions, t, time, unread, v, volume, x, xy, y,
};

// --- the strip ----------------------------------------------------------------------------

/// A channel's strip (numga's `strip`): a chain of `n_across` vertices from wall to wall swept
/// around a loop of stations. The vertices of the last column join the first across the seam,
/// a period further along.
pub struct Strip {
    pub topology: Topology<3>,
    /// The vertices' places, station after station, each from the lower wall to the upper.
    pub places: Vec<pga2d::Point>,
    /// What each edge's displacement is beside its head less its tail: minus a period along
    /// the channel for the edges across the seam, nothing for the others.
    pub seam_shifts: Field<Point>,
    pub lower_wall: Vec<usize>,
    pub upper_wall: Vec<usize>,
    pub period: f64,
    pub n_across: usize,
}

/// The strip of period `period` whose stations have the half widths `half_widths`.
pub fn strip(n_across: usize, period: f64, half_widths: &[f64]) -> Strip {
    let n_along = half_widths.len();
    let topology = Topology::<2>::loops(&[n_along]).product(&Topology::chains(&[n_across]));
    let rise = 2.0 / (n_across - 1) as f64;
    let places = (0..n_along)
        .flat_map(|column| {
            let station = period * (column as f64 / n_along as f64);
            let half = half_widths[column];
            (0..n_across)
                .map(move |row| pga2d::Point::xy(station, half * (row as f64 * rise - 1.0)))
        })
        .collect();
    // An edge between the last column and the first runs back across the whole strip by its
    // vertices' places: it wraps, and its displacement is a period less or more.
    let seam_shifts = topology
        .simplices(1)
        .map(|edge| {
            let step = (edge[1] / n_across) as isize - (edge[0] / n_across) as isize;
            let wraps = if step.abs() > 1 { -step.signum() } else { 0 };
            axis() * (period * wraps as f64)
        })
        .collect();
    let lower_wall: Vec<usize> = (0..n_along).map(|column| column * n_across).collect();
    Strip {
        topology,
        places,
        seam_shifts,
        upper_wall: lower_wall.iter().map(|v| v + n_across - 1).collect(),
        lower_wall,
        period,
        n_across,
    }
}

/// The charge at each vertex of walls that carry `surface_charges` per unit of length at each
/// station (numga's `wall_charge`): half of each adjacent wall segment's, and nothing off the
/// walls.
pub fn wall_charge(
    n_across: usize,
    period: f64,
    half_widths: &[f64],
    surface_charges: &[f64],
) -> Field<Scalar> {
    let n_along = half_widths.len();
    let pitch = period / n_along as f64;
    // The wall from each station to the next around the loop.
    let wall = |station: usize, along: f64| pga2d::Point::xy(along, half_widths[station % n_along]);
    let lengths: Vec<f64> = (0..n_along)
        .map(|station| wall(station, 0.0).distance(wall(station + 1, pitch)))
        .collect();
    Field::from_fn(n_along * n_across, |vertex| {
        let (station, row) = (vertex / n_across, vertex % n_across);
        let before = lengths[(station + n_along - 1) % n_along];
        let share = surface_charges[station] * (lengths[station] + before) / 2.0;
        let on_wall = row == 0 || row == n_across - 1;
        Scalar::new(if on_wall { share } else { 0.0 })
    })
}

/// The vertices as points of weight one, and the edges' displacements, the seam's shifted by
/// the period (numga's `strip_placement`).
pub fn strip_placement(strip: &Strip) -> (Field<Point>, Field<Point>) {
    let vertices: Field<Point> = strip.places.iter().map(|place| place.include()).collect();
    let edges = &strip.topology.d::<Scalar>(0).weigh(&vertices) + &strip.seam_shifts;
    (vertices, edges)
}

// --- the triangles and their operators ----------------------------------------------------

/// Each triangle's area, its three sides (side `k` faces corner `k`), and the gradients of its
/// corners' shape functions (numga's `triangle_geometry`).
pub struct Triangles {
    pub areas: Field<Scalar>,
    pub sides: [Field<Point>; 3],
    pub gradients: [Field<Upright>; 3],
}

pub fn triangle_geometry(topology: &Topology<3>, edges: &Field<Point>) -> Triangles {
    let faces = topology.len(2);
    let facets = topology.facets(2);
    let sides = [0, 1, 2].map(|k| facets.read(k, edges));
    let unread = unread();
    // Two sides joined past the origin, time and volume: twice the signed area.
    let doubled = |f: usize| sides[0].site(f) & sides[1].site(f) & unread;
    let gradients: [Field<Upright>; 3] = [0, 1, 2].map(|k| {
        (0..faces)
            .map(|f| ((unread & sides[k].site(f)) * doubled(f).inverse()).cast::<Upright>())
            .collect()
    });
    let areas = (0..faces)
        .map(|f| Scalar::new(doubled(f).norm() / 2.0))
        .collect();
    Triangles {
        areas,
        sides,
        gradients,
    }
}

/// A channel's operators (numga's `channel_operators`), with what its solves need of the
/// strip.
pub struct Channel {
    /// Each triangle's corners.
    pub corners: Incidence,
    /// The mean of a vertex field over each triangle's corners (`F <- V`); run back, a third
    /// of every triangle around a vertex.
    pub corner_mean: SparseMap<Scalar>,
    pub areas: Field<Scalar>,
    pub sides: [Field<Point>; 3],
    pub gradients: [Field<Upright>; 3],
    /// The electric field of a unit potential at each corner: minus its gradient through time.
    pub corner_drives: [Field<Drive>; 3],
    /// The current that each corner's field drives at unit conductivity, or the displacement
    /// at unit permittivity.
    pub corner_currents: [Field<Flux>; 3],
    /// The dielectric outflow from each dual cell of the potentials (`V <- V`).
    pub outflow: SparseMap<Scalar>,
    /// The circulation around each dual cell of the stream function's flow (`V <- V`).
    pub circulation: SparseMap<Scalar>,
    /// Each vertex's dual cell: a third of every triangle around it.
    pub dual_areas: Field<Scalar>,
    /// The vertices off the walls, the upper wall's, and the lower wall's first.
    pub interior: Vec<usize>,
    pub upper_wall: Vec<usize>,
    pub pinned: usize,
    pub period: f64,
}

/// The force on a charge at rest in a field, swept through time: the current the field drives
/// at unit conductivity (an electric response as numga writes it,
/// `drive.commutator(time) & time`).
fn current(drive: Drive) -> Flux {
    drive.commutator(time()) & time()
}

pub fn channel_operators(strip: &Strip, edges: &Field<Point>) -> Channel {
    let topology = &strip.topology;
    let Triangles {
        areas,
        sides,
        gradients,
    } = triangle_geometry(topology, edges);
    let corners = topology.incidence(2, 0);
    // A unit potential at a corner has the electric field `-(gradient ^ t)`, whose excitation
    // pairs with the other corners' fields into the outflow of each dual cell.
    let corner_drives = [0, 1, 2].map(|k| gradients[k].map(|gradient| -(gradient ^ t())));
    let corner_currents = [0, 1, 2].map(|k| corner_drives[k].map(current));
    let outflow = vertex_form(&corners, |f, a, b| {
        (corner_drives[a].site(f) & corner_currents[b].site(f)) * areas.site(f).s()
    });
    // A unit of stream function at a corner drives the flow along the facing side; the
    // velocities' Euclidean product pairs them around the dual cells.
    let velocity = |f: usize, k: usize| sides[k].site(f) * (0.5 / areas.site(f).s());
    let [along, up] = [x(), y()].map(|reading| reading * (reading & Point::slot()));
    let plane = along + up;
    let circulation = vertex_form(&corners, |f, a, b| {
        (plane.of(velocity(f, a)) & velocity(f, b)) * areas.site(f).s()
    });
    let corner_mean = topology.means::<Scalar>(2);
    let dual_areas = corner_mean.transpose_with(|c| c).weigh(&areas);
    Channel {
        corners,
        corner_mean,
        areas,
        sides,
        gradients,
        corner_drives,
        corner_currents,
        outflow,
        circulation,
        dual_areas,
        interior: topology.interior(0),
        upper_wall: strip.upper_wall.clone(),
        pinned: strip.lower_wall[0],
        period: strip.period,
    }
}

impl Channel {
    /// A quantity of the triangles shared out to the vertices: a third of each triangle's
    /// `per_area` times its area to each corner, over the vertex's dual cell.
    pub fn on_vertices<V>(&self, per_area: &Field<V>) -> Field<V>
    where
        V: Extensor<Coef = f64> + Add<Output = V> + Mul<f64, Output = V>,
    {
        let amounts = per_area.zip_with(&self.areas, |value, area| value * area.s());
        let gathered = self.corner_mean.transpose_with(|c| c).weigh(&amounts);
        gathered.zip_with(&self.dual_areas, |value, area| value * (1.0 / area.s()))
    }

    /// The sum over every triangle's corners of `term(f, k)`, onto corner `k`'s vertex.
    fn corner_sum(&self, mut term: impl FnMut(usize, usize) -> Scalar) -> Field<Scalar> {
        let mut sums = Field::zeros(self.corners.inputs());
        for f in 0..self.corners.outputs() {
            for k in 0..3 {
                let at = self.corners.site(f, k);
                sums.sites_mut()[at] = sums.site(at) + term(f, k);
            }
        }
        sums
    }

    /// A vertex field's values at corner `k` of triangle `f`.
    fn at_corner(&self, field: &Field<Scalar>, f: usize, k: usize) -> f64 {
        field.site(self.corners.site(f, k)).s()
    }
}

// --- the electrolyte and the double layer -------------------------------------------------

/// An electrolyte of `N` species of ions: their valences, bulk concentrations and mobilities,
/// and the liquid's viscosity.
#[derive(Clone, Copy, Debug)]
pub struct Electrolyte<const N: usize> {
    pub valences: [f64; N],
    pub bulk: [f64; N],
    pub mobilities: [f64; N],
    pub viscosity: f64,
}

impl<const N: usize> Electrolyte<N> {
    /// Boltzmann: each species' concentration where the potential is `potential`.
    pub fn concentrations<T: Real>(&self, potential: T) -> [T; N] {
        core::array::from_fn(|i| {
            let fall = potential * T::from_f64(-self.valences[i]);
            fall.exp() * T::from_f64(self.bulk[i])
        })
    }

    /// The ions' charge per unit of volume at a potential.
    pub fn charge<T: Real>(&self, potential: T) -> T {
        let species = self.concentrations(potential);
        let charges = (0..N).map(|i| species[i] * T::from_f64(self.valences[i]));
        charges.fold(T::from_f64(0.0), |sum, charge| sum + charge)
    }

    /// The charge that leaves a unit of volume per unit rise of its potential, by hand:
    /// `Σ z² c`, minus the derivative of [`charge`](Self::charge) (a test takes that derivative
    /// by gax's jets).
    pub fn susceptibility(&self, potential: f64) -> f64 {
        let species = self.concentrations(potential);
        (0..N)
            .map(|i| self.valences[i] * self.valences[i] * species[i])
            .sum()
    }

    /// The osmotic pressure of the ions over the bulk's.
    pub fn osmotic_pressure(&self, potential: f64) -> f64 {
        let species = self.concentrations(potential);
        (0..N).map(|i| species[i] - self.bulk[i]).sum()
    }

    /// The ionic conductivity where the concentrations are `species`.
    fn conductivity(&self, species: [f64; N]) -> f64 {
        (0..N)
            .map(|i| self.mobilities[i] * self.valences[i] * self.valences[i] * species[i])
            .sum()
    }
}

/// The equilibrium potential at charged walls (numga's `double_layer`): the dielectric outflow
/// of the potential balances the ions' charge in each dual cell and the wall's, the
/// Poisson-Boltzmann equation, by `n_steps` damped Newton steps from rest. The Jacobian is the
/// outflow and the cells' susceptibilities, written by hand as numga writes it.
///
/// # Panics
/// If a step's Jacobian is singular.
pub fn double_layer<const N: usize>(
    channel: &Channel,
    wall_charges: &Field<Scalar>,
    electrolyte: &Electrolyte<N>,
    n_steps: usize,
) -> Field<Scalar> {
    let mut potential = Field::<Scalar>::zeros(wall_charges.len());
    for _ in 0..n_steps {
        let cells = |per_volume: &dyn Fn(f64) -> f64| {
            potential.zip_with(&channel.dual_areas, |p, area| area * per_volume(p.s()))
        };
        let ions = cells(&|p| electrolyte.charge(p));
        let residual = &(&(&channel.outflow * &potential) - &ions) - wall_charges;
        let capacity = SparseMap::from_diagonal(&cells(&|p| electrolyte.susceptibility(p)));
        let jacobian = (&(&channel.outflow + &capacity) * Scalar::slot()).factor();
        let step = jacobian.expect("a definite Jacobian").solve(&residual);
        // The hyperbolic tangent keeps each update under one thermal volt, so the exponentials
        // stay bounded.
        potential = potential.zip_with(&step, |p, step| p - Scalar::new(step.s().tanh()));
    }
    potential
}

// --- transport ----------------------------------------------------------------------------

/// The charged liquid in a channel at its equilibrium potential: what numga's `transport`
/// builds before a drive enters, with the coupled system factored once for every drive.
pub struct Liquid {
    /// Each triangle's parcel: a unit of volume with its ions' charge along time.
    pub parcels: Field<Point>,
    /// Each triangle's ionic conductivity.
    pub conductivity: Field<Scalar>,
    /// The flux of parcels that a unit of stream function at each corner advects.
    advected: [Field<Flux>; 3],
    /// The stream function's unknowns onto the vertices (`V <- free + 1`): each free vertex
    /// its own, the upper wall's vertices one shared flux, the lower wall held at zero.
    stream_basis: SparseMap<Scalar>,
    /// The potential's unknowns onto the vertices (`V <- V − 1`): all but the pinned vertex.
    potential_basis: SparseMap<Scalar>,
    system: BlockLu<Scalar, Scalar, f64>,
}

/// The flow under one drive (numga's `transport`): the stream function and the induced
/// potential on the vertices, the channel's flux averaged over a period, and on the triangles
/// the velocity and the whole drive, applied and induced.
pub struct Transport {
    pub stream: Field<Scalar>,
    pub induced: Field<Scalar>,
    pub flux: Flux,
    pub velocities: Field<Point>,
    pub field: Field<Drive>,
}

/// The liquid of `electrolyte` in `channel` where the equilibrium potential is `potential`.
/// The coupled Stokes and current balances are
/// `viscous(stream) − coupling(potential) = flow load` and
/// `−couplingᵀ(stream) − conduction(potential) = current load` (numga's `coupled_solution`,
/// which hands the four blocks to scipy; here they are one `BlockMap`).
///
/// # Panics
/// If the coupled system is singular.
pub fn liquid<const N: usize>(
    channel: &Channel,
    potential: &Field<Scalar>,
    electrolyte: &Electrolyte<N>,
) -> Liquid {
    let vertices = potential.len();
    // The triangles' concentrations are the means of their corners' Boltzmann values.
    let on_triangles = |per_vertex: &dyn Fn([f64; N]) -> f64| {
        let values = potential.map(|p| Scalar::new(per_vertex(electrolyte.concentrations(p.s()))));
        channel.corner_mean.weigh(&values)
    };
    let charge =
        on_triangles(&|species| (0..N).map(|i| electrolyte.valences[i] * species[i]).sum());
    let conductivity = on_triangles(&|species| electrolyte.conductivity(species));
    let parcels = charge.map(|charge| volume() + time() * charge);
    let advected = [0, 1, 2]
        .map(|k| channel.sides[k].zip_with(&parcels, |side, parcel| (side * 0.5) & parcel));
    // Vorticity around the dual cells resists the flow; the corners' fields pair with the
    // advected parcels (the coupling) and with the currents they drive (the conduction).
    let lumping = SparseMap::from_diagonal(&channel.dual_areas.map(|area| area.inverse()));
    let viscous = &(&channel.circulation * &lumping) * &channel.circulation * electrolyte.viscosity;
    let coupling = vertex_form(&channel.corners, |f, a, b| {
        channel.corner_drives[b].site(f) & advected[a].site(f)
    });
    let conduction = vertex_form(&channel.corners, |f, a, b| {
        let weight = conductivity.site(f).s() * channel.areas.site(f).s();
        (channel.corner_drives[a].site(f) & channel.corner_currents[b].site(f)) * weight
    });

    let one = Scalar::new(1.0);
    let free = channel.interior.len();
    let own = channel
        .interior
        .iter()
        .enumerate()
        .map(|(i, &vertex)| (vertex, i, one));
    let shared = channel.upper_wall.iter().map(|&vertex| (vertex, free, one));
    let stream_basis = SparseMap::from_triples(own.chain(shared), (vertices, free + 1));
    let unpinned: Vec<usize> = (0..vertices)
        .filter(|&vertex| vertex != channel.pinned)
        .collect();
    let potential_basis = SparseMap::<Scalar>::selection(&unpinned, vertices).transpose_with(|c| c);
    let (streams, potentials) = (
        stream_basis.transpose_with(|c| c),
        potential_basis.transpose_with(|c| c),
    );
    let slot = Scalar::slot();
    let mixed = &(&streams * &coupling) * &potential_basis * -1.0;
    let system = BlockMap::new(
        (
            &(&(&streams * &viscous) * &stream_basis) * slot,
            &mixed * slot,
        ),
        (
            &mixed.transpose_with(|c| c) * slot,
            &(&(&potentials * &conduction) * &potential_basis * -1.0) * slot,
        ),
    );
    Liquid {
        parcels,
        conductivity,
        advected,
        stream_basis,
        potential_basis,
        system: system
            .factor()
            .expect("a channel with one wall held and one vertex pinned"),
    }
}

impl Liquid {
    /// The flow under the applied `drive`, uniform over the channel.
    pub fn under(&self, channel: &Channel, drive: Drive) -> Transport {
        let flow_load = channel.corner_sum(|f, k| drive & self.advected[k].site(f));
        let applied = current(drive);
        let current_load = channel.corner_sum(|f, k| {
            let weight = self.conductivity.site(f).s() * channel.areas.site(f).s();
            (channel.corner_drives[k].site(f) & applied) * weight
        });
        let (streams, potentials) = (
            self.stream_basis.transpose_with(|c| c),
            self.potential_basis.transpose_with(|c| c),
        );
        let (stream, induced) = self
            .system
            .solve(&streams.weigh(&flow_load), &potentials.weigh(&current_load));
        let (stream, induced) = (
            self.stream_basis.weigh(&stream),
            self.potential_basis.weigh(&induced),
        );
        // The channel's flux: the parcels the flow advects and the ions' drift under the whole
        // drive, applied and induced.
        let faces = channel.areas.len();
        let over_corners = |f: usize| [0, 1, 2].map(|k| (f, k));
        let velocities: Field<Point> = (0..faces)
            .map(|f| {
                let [a, b, c] = over_corners(f)
                    .map(|(f, k)| channel.sides[k].site(f) * channel.at_corner(&stream, f, k));
                (a + b + c) * (0.5 / channel.areas.site(f).s())
            })
            .collect();
        let field: Field<Drive> = (0..faces)
            .map(|f| {
                let [a, b, c] = over_corners(f).map(|(f, k)| {
                    channel.corner_drives[k].site(f) * channel.at_corner(&induced, f, k)
                });
                drive + a + b + c
            })
            .collect();
        let flux: Field<Flux> = (0..faces)
            .map(|f| {
                let advected = velocities.site(f) & self.parcels.site(f);
                let drift = current(field.site(f)) * self.conductivity.site(f).s();
                (advected + drift) * channel.areas.site(f).s()
            })
            .collect();
        Transport {
            stream,
            induced,
            flux: flux.sum() * (1.0 / channel.period),
            velocities,
            field,
        }
    }
}

/// What the flow dissipates at each vertex (numga's `entropy_production`): the viscous heat of
/// the vorticity around its dual cell, and the Joule heat of the ions' drift, per unit of
/// area.
pub fn entropy_production(
    channel: &Channel,
    viscosity: f64,
    liquid: &Liquid,
    transport: &Transport,
) -> (Field<Scalar>, Field<Scalar>) {
    // The patch of space that turns, and the moment with which viscosity resists a vorticity.
    let [along, across] = directions();
    let patch = along & across;
    let circulation = &channel.circulation * &transport.stream;
    let viscous_heat = circulation.zip_with(&channel.dual_areas, |turning, area| {
        let rotation = xy() * (turning.s() / area.s());
        let moment = patch * (rotation & patch) * viscosity;
        rotation & moment
    });
    let joule_density = transport
        .field
        .zip_with(&liquid.conductivity, |field, conductivity| {
            field & (current(field) * conductivity.s())
        });
    (viscous_heat, channel.on_vertices(&joule_density))
}

/// The body forces on the liquid at rest in its double layer (numga's `equilibrium_forces`):
/// the osmotic pressure's and the electric potential's, each the drive of its gradient acting
/// on the triangles' charged parcels, shared out to the vertices.
pub fn equilibrium_forces<const N: usize>(
    channel: &Channel,
    potential: &Field<Scalar>,
    electrolyte: &Electrolyte<N>,
) -> [Field<Point>; 2] {
    let charge = potential.map(|p| Scalar::new(electrolyte.charge(p.s())));
    let parcels = channel
        .corner_mean
        .weigh(&charge)
        .map(|charge| volume() + time() * charge);
    let osmotic = potential.map(|p| Scalar::new(electrolyte.osmotic_pressure(p.s())));
    [(osmotic, v()), (potential.clone(), t())].map(|(scalar, reading)| {
        let force: Field<Point> = (0..channel.areas.len())
            .map(|f| {
                let [a, b, c] = [0, 1, 2]
                    .map(|k| channel.gradients[k].site(f) * channel.at_corner(&scalar, f, k));
                let drive = -((a + b + c) ^ reading);
                drive.commutator(parcels.site(f))
            })
            .collect();
        channel.on_vertices(&force)
    })
}

/// The states of a dye of charge `charge` (numga's `dye_transport`): the first, and after
/// each of `n_frames` times `stride` Crank-Nicolson steps of `dt` one more, carried by the
/// liquid's `velocities`, drifting in `field` at `mobility` and diffusing at `diffusivity`.
/// A dye molecule carries charge and no volume, so only the electric part of the drive moves
/// it.
///
/// # Panics
/// If the step's operator is singular.
#[allow(clippy::too_many_arguments)] // numga's signature: the flow, the dye, the run
pub fn dye_transport(
    channel: &Channel,
    velocities: &Field<Point>,
    field: &Field<Drive>,
    charge: f64,
    mobility: f64,
    diffusivity: f64,
    dye: Field<Scalar>,
    dt: f64,
    n_frames: usize,
    stride: usize,
) -> Vec<Field<Scalar>> {
    let areas = |f: usize| channel.areas.site(f).s();
    let carrier = time() * charge;
    let drifts = velocities.zip_with(field, |velocity, field| {
        velocity + field.commutator(carrier) * mobility
    });
    // What flows into each corner's dual cell from its triangle, shared among the corners.
    let advection = vertex_form(&channel.corners, |f, a, _| {
        (channel.gradients[a].site(f) & drifts.site(f)) * (areas(f) / 3.0)
    });
    let overlap = vertex_form(&channel.corners, |f, a, b| {
        Scalar::new(areas(f) * if a == b { 2.0 } else { 1.0 } / 12.0)
    });
    // Fick: a gradient sends the dye down itself, along each direction of the plane.
    let [along, across] = directions().map(|direction| direction * (Upright::slot() & direction));
    let fick = along + across;
    let diffusion = vertex_form(&channel.corners, |f, a, b| {
        let gradients = &channel.gradients;
        (gradients[a].site(f) & fick.of(gradients[b].site(f))) * areas(f)
    });
    let rate = &(diffusion * diffusivity) - &advection;
    let stored = overlap * (1.0 / dt);
    let forward = &stored - &(&rate * 0.5);
    let backward = (&(&stored + &(&rate * 0.5)) * Scalar::slot()).factor();
    let backward = backward.expect("a step shorter than the dye's transport");
    let mut dye = dye;
    let mut states = vec![dye.clone()];
    for _ in 0..n_frames {
        for _ in 0..stride {
            dye = backward.solve(&(&forward * &dye));
        }
        states.push(dye.clone());
    }
    states
}
