//! The math: the tank's operators with its conduction of heat and diffusion of salt, and
//! implicit Euler steps of the stream function, the temperature and the salinity. No drawing.
//!
//! A parcel of unit volume carries a little less mass when it is warmer and a little more
//! when it is saltier. Gravity's drive, minus the geopotential's gradient wedged with mass,
//! pulls on mass alone; the thermal and the haline drives send entropy and salt down their
//! gradients, each at its own conductivity. Advection carries whole parcels,
//! `velocity & parcels`, and the readings `s` and `n` of the dual cells' outflow read the
//! advected entropy and salt out of the one flux.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;

pub use crate::layer::{Forms, Held, forms};
use crate::quantities::{Point, Scalar, entropy, m, mass, n, s, salt, volume, y};

/// The tank's operators (numga's `TankOperators`): the strip's, the conduction of heat and
/// the diffusion of salt.
pub struct Tank {
    pub forms: Forms,
    pub conduction: SparseMap<Scalar>,
    pub diffusion: SparseMap<Scalar>,
}

/// The operators of a liquid of `density` and `viscosity` whose salt diffuses at
/// `salt_diffusivity` of its heat (numga's `tank_operators`).
pub fn tank_operators(
    closed: &Topology<3>,
    opened: &Topology<3>,
    vertices: &Field<Point>,
    density: f64,
    viscosity: f64,
    salt_diffusivity: f64,
) -> Tank {
    let forms = forms(closed, opened, vertices, density, viscosity);
    let conduction = forms.diffusion(s(), entropy());
    let diffusion = forms.diffusion(n(), salt()) * salt_diffusivity;
    Tank {
        forms,
        conduction,
        diffusion,
    }
}

/// The liquid's constants: its reference density, its thermal expansion per degree, its
/// contraction per unit of salinity, and the pull of gravity.
#[derive(Clone, Copy, Debug)]
pub struct Constants {
    pub density: f64,
    pub expansion: f64,
    pub contraction: f64,
    pub gravity: f64,
}

impl Constants {
    /// The parcel of unit volume at a temperature and a salinity: thermal expansion lowers
    /// its mass, salt raises it.
    pub fn parcel(&self, warmth: Scalar, saltiness: Scalar) -> Point {
        let heaviness =
            self.density - self.expansion * warmth.s() + self.contraction * saltiness.s();
        volume() + mass() * heaviness + entropy() * warmth + salt() * saltiness
    }
}

/// A state of the run: the stream function, the temperature and the salinity on the vertices.
#[derive(Clone, Debug)]
pub struct State {
    #[allow(dead_code)] // the drawing shows the other two; the tests read all three
    pub stream: Field<Scalar>,
    pub temperature: Field<Scalar>,
    pub salinity: Field<Scalar>,
}

/// The stream function, the temperature and the salinity every `n_stride` steps of `n_steps`
/// (numga's `fingering`): from rest, with zero stream function on the walls (the vertices off
/// `interior`) and the walls' temperatures and salinities held.
#[allow(clippy::too_many_arguments)] // numga's signature: the tank, its constants, the run
pub fn fingering(
    tank: &Tank,
    interior: &[usize],
    constants: Constants,
    temperature: Field<Scalar>,
    salinity: Field<Scalar>,
    dt: f64,
    n_steps: usize,
    n_stride: usize,
) -> Vec<State> {
    let Tank {
        forms,
        conduction,
        diffusion,
    } = tank;
    let vertices = temperature.len();
    let inertia = &forms.kinetic * (1.0 / dt);
    let storage = &forms.dual_areas * (1.0 / dt);
    let stored = SparseMap::from_diagonal(&storage);
    let flow_step = Held::new(&inertia + &forms.viscous, interior);
    let heat_step = Held::new(&stored + conduction, interior);
    let salt_step = Held::new(&stored + diffusion, interior);
    // The walls' vertices, and the temperature and the salinity held there.
    let mut on_wall = vec![true; vertices];
    for &v in interior {
        on_wall[v] = false;
    }
    let zero = Scalar::new(0.0);
    let on_walls = |field: &Field<Scalar>| {
        Field::from_fn(vertices, |v| if on_wall[v] { field.site(v) } else { zero })
    };
    let (wall_temperature, wall_salinity) = (on_walls(&temperature), on_walls(&salinity));
    let pull = -(y() ^ m()) * constants.gravity;

    let still = Field::<Scalar>::zeros(vertices);
    let (mut stream, mut temperature, mut salinity) = (still.clone(), temperature, salinity);
    let mut states = Vec::with_capacity(n_steps / n_stride + 1);
    for step in 0..=n_steps {
        if step % n_stride == 0 {
            states.push(State {
                stream: stream.clone(),
                temperature: temperature.clone(),
                salinity: salinity.clone(),
            });
        }
        if step == n_steps {
            break;
        }
        // The triangles' parcels, from the mean temperature and salinity of their corners.
        let warmth = forms.corner_mean.weigh(&temperature);
        let saltiness = forms.corner_mean.weigh(&salinity);
        let parcels = warmth.zip_with(&saltiness, |warmth, saltiness| {
            constants.parcel(warmth, saltiness)
        });
        // The power of gravity's drive on each corner's flow of parcels.
        let load = forms.corner_load(|f, flow| pull & (flow & parcels.site(f)));
        stream = flow_step.solve(&(&(&inertia * &stream) + &load), &still);
        // Whole parcels advected, read out in entropy and in salt, then the conduction of heat
        // and the diffusion of salt.
        let velocity = forms.stream_velocity.of(&stream);
        let flux = velocity.zip_with(&parcels, |velocity, parcel| velocity & parcel);
        let outflow = forms.cell_outflow.of(&flux);
        let heat = temperature.zip_with(&storage, |t, a| t * a);
        let advected_heat = outflow.map(|outflow| s() & outflow);
        temperature = heat_step.solve(&(&heat - &advected_heat), &wall_temperature);
        let content = salinity.zip_with(&storage, |c, a| c * a);
        let advected_salt = outflow.map(|outflow| n() & outflow);
        salinity = salt_step.solve(&(&content - &advected_salt), &wall_salinity);
    }
    states
}
