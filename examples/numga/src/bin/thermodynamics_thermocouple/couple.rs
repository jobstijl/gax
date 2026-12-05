//! The math: a material's response from its carriers, the vertex conductance and entropy
//! storage of a triangulated sheet, and the potentials settling by backward Euler. No drawing.
//!
//! A carrier's parcel is its charge along time and its entropy. A velocity joined with the
//! parcel is the carrier's flux, the map `advection: Flux <- Spatial`; its adjugate takes a
//! drive to the force on the carrier, so that `drive & advection(velocity)` is
//! `force & velocity`. With a mobility from forces to velocities in between, the response
//! `advection ∘ mobility ∘ advection.adjugate()` is its own adjugate, and its dissipation
//! `drive & response(drive)` is not negative.

use gax::field::{Field, SparseMap};
use gax_numga_examples::shared::thermodynamics_transport::{
    Drive, Flux, Parcel, Potential, Scalar, Sheet, Spatial, Upright, entropy, time,
};

/// A material's response, drives to fluxes (numga's `Response`).
pub type Response = Flux<(Drive,)>;
/// The cell of a vertex operator: a vertex's potential to the parcel another gains or stores.
pub type Cell = Parcel<(Potential,)>;

/// A kind of carrier: its charge, its entropy and its mobility.
#[derive(Clone, Copy, Debug)]
pub struct Carrier {
    pub charge: f64,
    pub entropy: f64,
    pub mobility: f64,
}

/// The response of a material, summed over its carriers.
pub fn response(carriers: &[Carrier]) -> Response {
    carriers
        .iter()
        .map(|carrier| {
            let parcel = time() * carrier.charge + entropy() * carrier.entropy;
            // A velocity joined with the parcel is the flux; the adjugate maps a drive to the
            // force on the carrier.
            let advection = Spatial::slot() & parcel;
            let mobility = Upright::slot().dual() * carrier.mobility;
            advection.of(mobility.of(advection.adjugate()))
        })
        .fold(Response::zero(), |sum, r| sum + r)
}

/// The vertex conductance: each triangle's response, weighted by its area, pulled back
/// through the triangle's gradient. A corner's simplex gradient wedged with the vertex's
/// potential is the (negated) drive on the triangle; the adjugate gathers the fluxes into the
/// parcels leaving each vertex.
pub fn conductance(
    sheet: &Sheet,
    areas: &Field<Scalar>,
    gradients: &[Field<Upright>; 3],
    responses: &Field<Response>,
) -> SparseMap<Cell> {
    let corners = sheet.topology.incidence(2, 0);
    let gradient = corners.assemble(|f, k| gradients[k].site(f) ^ Potential::slot());
    let weighted = SparseMap::from_diagonal(&responses.zip_with(areas, |r, a| r * a.s()));
    gradient.adjugate().compose(&weighted.compose(&gradient))
}

/// The entropy storage of the vertices' dual cells, each a third of its triangles: a
/// potential's reading of unit entropy is the temperature's rise, and the cell stores entropy
/// in proportion, and no charge.
pub fn storage(sheet: &Sheet, areas: &Field<Scalar>, capacities: &[f64]) -> SparseMap<Cell> {
    let dual_areas = &sheet.topology.means::<Scalar>(2).reverse() * areas;
    let unit_capacity = entropy() * (Potential::slot() & entropy());
    SparseMap::from_diagonal(&Field::from_fn(capacities.len(), |v| {
        unit_capacity * (dual_areas.site(v).s() * capacities[v])
    }))
}

/// The vertex potentials at `n_frames` instants `time_step` apart, from equilibrium, by
/// backward Euler, with the vertices `held` kept at zero and `sources` fed in: one sparse
/// factorization, a solve per step.
pub fn settling_potentials(
    loss: &SparseMap<Cell>,
    storage: &SparseMap<Cell>,
    held: &[usize],
    sources: &Field<Parcel>,
    time_step: f64,
    n_frames: usize,
) -> Vec<Field<Potential>> {
    let n = sources.len();
    let free = (0..n).filter(|v| !held.contains(v));
    // The free potentials put at their vertices; its adjugate reads the free vertices' parcels.
    let put = SparseMap::from_triples(
        free.enumerate().map(|(k, v)| (v, k, Potential::slot())),
        (n, n - held.len()),
    );
    let read = put.adjugate();
    let stored = storage * (1.0 / time_step);
    let step = read.compose(&(loss + &stored).compose(&put));
    let factors = step.factor().expect("a clamped conductor with storage");
    let mut potentials = Field::zeros(n);
    let mut frames = Vec::with_capacity(n_frames);
    for _ in 0..n_frames {
        frames.push(potentials.clone());
        let load = read.of(&(sources + &stored.of(&potentials)));
        potentials = put.of(&factors.solve(&load));
    }
    frames
}
