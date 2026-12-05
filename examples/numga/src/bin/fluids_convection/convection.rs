//! The math: the layer's operators with its conduction, and implicit midpoint steps of the
//! stream function and the temperature with their energy budget. No drawing.
//!
//! Gravity's drive, minus the geopotential's gradient wedged with mass, pairs with a flux of
//! parcels, `flows & parcels`, to give the work done on the flow, and with the parcels joined
//! to their places, `places & parcels`, to give minus their potential energy. One pairing
//! reads both, so the kinetic work the flow gains is the potential energy that advection
//! releases whenever both are taken at the same midpoint flow and temperature. Viscosity and
//! conduction are pullbacks of positive materials: the budget closes to round-off and the
//! entropy produced never falls.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;

pub use crate::layer::{Forms, Held, forms};
use crate::quantities::{Point, Scalar, entropy, m, mass, s, volume, y};

/// The layer's operators (numga's `Forms`): the strip's, and the conduction of heat, the
/// diffusive form of entropy under the temperature.
pub struct Liquid {
    pub forms: Forms,
    pub conduction: SparseMap<Scalar>,
}

/// The operators of a liquid of `density` and `viscosity` on the strip (numga's `forms`).
pub fn liquid(
    closed: &Topology<3>,
    opened: &Topology<3>,
    vertices: &Field<Point>,
    density: f64,
    viscosity: f64,
) -> Liquid {
    let forms = forms(closed, opened, vertices, density, viscosity);
    let conduction = forms.diffusion(s(), entropy());
    Liquid { forms, conduction }
}

/// The liquid's constants: its reference density, its thermal expansion per degree, the
/// pull of gravity, the absolute reference temperature and the volumetric heat capacity.
#[derive(Clone, Copy, Debug)]
pub struct Constants {
    pub density: f64,
    pub expansion: f64,
    pub gravity: f64,
    pub reference_temperature: f64,
    pub heat_capacity: f64,
}

/// The energy and entropy budget at a state: the kinetic and the potential energy, and since
/// the start the energy dissipated by viscosity, the potential energy moved by conduction and
/// by the walls' heat, and the entropy produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budget {
    pub kinetic: f64,
    pub potential: f64,
    pub dissipated: f64,
    pub conducted: f64,
    pub produced: f64,
}

impl Budget {
    /// What the budget accounts for: it stays what it was at the start.
    pub fn accounted(&self) -> f64 {
        self.kinetic + self.potential + self.dissipated - self.conducted
    }
}

/// A state of the run: the stream function and the temperature on the vertices, and the
/// budget there.
#[derive(Clone, Debug)]
pub struct State {
    pub stream: Field<Scalar>,
    pub temperature: Field<Scalar>,
    pub budget: Budget,
}

/// The stream function and the temperature with the energy budget every `n_stride` steps of
/// `n_steps` (numga's `convecting`): from rest at the vertex `places`, with zero stream
/// function on the walls (the vertices off `interior`) and the walls' temperatures held at
/// those of `temperature`.
#[allow(clippy::too_many_arguments)] // numga's signature: the layer, its constants, the run
pub fn convecting(
    liquid: &Liquid,
    interior: &[usize],
    places: &Field<Point>,
    constants: Constants,
    temperature: Field<Scalar>,
    dt: f64,
    n_steps: usize,
    n_stride: usize,
) -> Vec<State> {
    let Liquid { forms, conduction } = liquid;
    let Constants {
        density, expansion, ..
    } = constants;
    let vertices = temperature.len();
    // Implicit midpoint solvers of the momentum and of the conduction of heat, the walls held.
    let per_half_step = 2.0 / dt;
    let inertia = &forms.kinetic * per_half_step;
    let storage = &forms.dual_areas * per_half_step;
    let flow_step = Held::new(&inertia + &forms.viscous, interior);
    let heat_step = Held::new(&SparseMap::from_diagonal(&storage) + conduction, interior);
    // The walls' vertices, and the temperature held there.
    let mut on_wall = vec![true; vertices];
    for &v in interior {
        on_wall[v] = false;
    }
    let zero = Scalar::new(0.0);
    let off_walls = |field: &Field<Scalar>| {
        Field::from_fn(vertices, |v| if on_wall[v] { zero } else { field.site(v) })
    };
    let wall_temperature = &temperature - &off_walls(&temperature);
    let pull = -(y() ^ m()) * constants.gravity;
    // The change of gravitational potential energy per unit of warmth at each vertex, from the
    // thermal expansion of its mass.
    let lift = places.map(|place| pull & (place & (entropy() - mass() * expansion)));
    let parcel = |warmth: Scalar| {
        volume() + mass() * (density - expansion * warmth.s()) + entropy() * warmth
    };

    let still = Field::<Scalar>::zeros(vertices);
    let mut stream = still.clone();
    let mut temperature = temperature;
    let mut middle_temperature = temperature.clone();
    let (mut dissipated, mut conducted, mut produced) = (0.0, 0.0, 0.0);
    let mut states = Vec::with_capacity(n_steps / n_stride + 1);
    for step in 0..=n_steps {
        if step % n_stride == 0 {
            // The kinetic energy of the flow, and the potential energy of the vertex parcels.
            let kinetic = stream.dot(&(&forms.kinetic * &stream)) / 2.0;
            let heights = places.zip_with(&temperature, |place, t| pull & (place & parcel(t)));
            states.push(State {
                stream: stream.clone(),
                temperature: temperature.clone(),
                budget: Budget {
                    kinetic,
                    potential: -forms.dual_areas.dot(&heights),
                    dissipated,
                    conducted,
                    produced,
                },
            });
        }
        if step == n_steps {
            break;
        }
        // The midpoint temperature, extrapolated from the step before's.
        middle_temperature = &(&temperature * 2.0) - &middle_temperature;
        // The midpoint parcels of the triangles: unit volume, the mass expanded by warmth, and
        // entropy.
        let warmth = forms.corner_mean.weigh(&middle_temperature);
        // Buoyancy's work on each corner's flow drives the stream function to the midpoint.
        let load = forms.corner_load(|f, flow| pull & (flow & parcel(warmth.site(f))));
        let middle_stream = flow_step.solve(&(&(&inertia * &stream) + &load), &still);
        // The midpoint flow advects the triangles' entropy; the outflow of the dual cells and
        // the conduction bring the temperature to the midpoint.
        let velocity = forms.stream_velocity.of(&middle_stream);
        let flux = velocity.zip_with(&warmth, |velocity, warmth| velocity & (entropy() * warmth));
        let advected = forms.cell_outflow.of(&flux).map(|outflow| s() & outflow);
        let stored = temperature.zip_with(&storage, |t, a| t * a);
        middle_temperature = heat_step.solve(&(&stored - &advected), &wall_temperature);
        // The midpoint budget: viscous dissipation, the potential energy that conduction and
        // the walls move, and the entropy produced.
        let dissipation = dt * middle_stream.dot(&(&forms.viscous * &middle_stream));
        let conducting = conduction * &middle_temperature;
        let exchange = &off_walls(&(&conducting + &advected)) - &advected;
        dissipated += dissipation;
        conducted += dt * lift.dot(&exchange);
        produced += dissipation / constants.reference_temperature
            + dt * constants.heat_capacity * middle_temperature.dot(&conducting)
                / (constants.reference_temperature * constants.reference_temperature);
        // The whole step, symmetric past the midpoint.
        stream = &(&middle_stream * 2.0) - &stream;
        temperature = &(&middle_temperature * 2.0) - &temperature;
    }
    states
}
