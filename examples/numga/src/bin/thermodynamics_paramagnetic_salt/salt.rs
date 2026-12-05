//! The math: the salt's energy and the potentials and the stiffness that jets read off it, the
//! ideal cycle's corner fields, the lattice's conduction, and the implicit step of the heat
//! balance. No drawing.
//!
//! A vertex's dual cell carries one state, a patch of spin in the turning plane and an entropy
//! per spin; its conjugate potential is the magnetic field's plane and the temperature along
//! `s`, and the first law is their pairing, `potential & change`, with no cross-talk between
//! the magnetic work and the heat. The energy of an ideal paramagnet is its lattice's heat
//! alone: with a constant heat capacity the temperature grows exponentially with the entropy
//! the spins do not hold, and the field that keeps the spins aligned is entropic.
//!
//! numga writes the potentials and the stiffness out by hand (`temperature * (s - spin_slope)`
//! and a sum of two dyads); here the energy is written once and jets take its first and second
//! derivatives.

use gax::Real;
use gax::field::{Field, SparseMap};
use gax::jet;
pub use gax_numga_examples::shared::thermodynamics_transport::{
    Magnetic, MagneticPotential as Potential, MagneticState as State, Scalar, Sheet, Whole,
};
use gax_numga_examples::shared::thermodynamics_transport::{
    Spatial, Upright, x_direction, y_direction,
};

/// numga's `Stiffness`: the energy's second derivative, a change of state to the change of the
/// potentials. Its inverse is the compliance.
pub type Stiffness = Potential<(State,)>;
/// The cell of a vertex operator of heat: a vertex's temperature to the heat a cell gains.
pub type Cell = Whole<(Scalar,)>;

/// The unit plane of the magnetic field (numga's `magnet_plane`).
pub fn magnet_plane() -> Magnetic {
    Magnetic::new(1.0)
}

/// The two unit potentials: the field's plane, and the temperature along `s` (numga's
/// `magnet_plane` and `s`, as potentials of the salt).
pub fn field_unit() -> Potential {
    Potential::new(1.0, 0.0)
}

pub fn temperature_unit() -> Potential {
    Potential::new(0.0, 1.0)
}

/// The unit patch of spin and the unit of entropy, the potentials' complements (numga's `spin`
/// and `entropy`): each pairs to one with its own potential and to nothing with the other.
pub fn spin() -> State {
    field_unit().dual()
}

pub fn entropy() -> State {
    temperature_unit().dual()
}

/// A unit of heat, the scalars' complement (numga's `heat`).
pub fn heat() -> Whole {
    Whole::new(1.0)
}

/// numga's `spin_entropy`: the mixing entropy per spin of two levels, `ln 2` with no
/// magnetization, falling to nothing as the aligned share nears saturation.
pub fn spin_entropy<T: Real>(shares: T) -> T {
    let half = T::from_f64(0.5);
    let (aligned, opposed) = ((T::one() + shares) * half, (T::one() - shares) * half);
    -(aligned * aligned.ln() + opposed * opposed.ln())
}

/// numga's `shares_at_entropy`: the positive share of magnetization whose mixing entropy is
/// `spin_entropies`, by `n_halvings` halvings of the interval from none to all.
pub fn shares_at_entropy(spin_entropies: f64, n_halvings: usize) -> f64 {
    let (mut lower, mut upper) = (0.0, 1.0);
    for _ in 0..n_halvings {
        let mid = (lower + upper) / 2.0;
        // More mixing entropy than the target: too little alignment.
        if spin_entropy(mid) > spin_entropies {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    (lower + upper) / 2.0
}

// FINDING: a jet's gradient is the form `Scalar <- State`, and the potential is the element of
// the complementary kind with the same readings (`potential & change == form.of(change)`);
// gax has no conversion between the two (`as_map` turns only a two-slot form into a map), so
// the form is read on the two units and put back on the planes that read them.
fn potential_of(form: Scalar<(State,)>) -> Potential {
    field_unit() * form.of(spin()).s() + temperature_unit() * form.of(entropy()).s()
}

/// The salt: its spins' saturation moment, its lattice's heat capacity per spin, and the
/// temperature at which the lattice holds no entropy.
#[derive(Clone, Copy, Debug)]
pub struct Salt {
    pub moment: f64,
    pub heat_capacity: f64,
    pub reference: f64,
}

impl Salt {
    /// The internal energy per spin at a state, the lattice's heat: its entropy is the state's
    /// less the spins' mixing entropy, and with a constant heat capacity its temperature
    /// `reference * exp(lattice_entropy / heat_capacity)` is the energy's slope along it.
    pub fn energy<T: Real>(&self, state: State<(), T>) -> T {
        let c = T::from_f64;
        let read = |unit: Potential| (unit.map_coefs(c) & state).s();
        let shares = read(field_unit()) / c(self.moment);
        let lattice_entropy = read(temperature_unit()) - spin_entropy(shares);
        c(self.heat_capacity * self.reference) * (lattice_entropy / c(self.heat_capacity)).exp()
    }

    /// numga's `potentials` and `stiffness`: the energy's first derivative at a state, the
    /// equilibrium field and the temperature, and its second, the symmetric map from a change
    /// of state to the change of the potentials (its cross term is the magnetocaloric Maxwell
    /// relation). One evaluation of the energy on jets of jets.
    pub fn response(&self, state: State) -> (Potential, Stiffness) {
        let (_, slope, second) = jet::hessian(|x| self.energy(x), state);
        let stiffness =
            field_unit() * second.of(spin()) + temperature_unit() * second.of(entropy());
        (potential_of(slope), stiffness)
    }

    /// numga's `potentials`: the equilibrium field and the temperature at a state.
    pub fn potentials(&self, state: State) -> Potential {
        let (_, slope) = jet::gradient(|x| self.energy(x), state);
        potential_of(slope)
    }

    /// numga's `equilibrium_state`: the state at a field and a temperature, the spin-half
    /// magnetization `moment * tanh(moment * field / temperature)` with the spins' mixing
    /// entropy and the lattice's logarithmic one.
    pub fn equilibrium_state(&self, field: Magnetic, temperature: Scalar) -> State {
        let shares = (self.moment * (field & spin()).s() / temperature.s()).tanh();
        let entropies =
            spin_entropy(shares) + self.heat_capacity * (temperature.s() / self.reference).ln();
        spin() * (self.moment * shares) + entropy() * entropies
    }

    /// numga's `drawn_spins`: one spin of two levels per vertex, aligned where the vertex's
    /// fixed draw falls under the aligned share of its state, so that it flips as the
    /// magnetization changes.
    pub fn drawn_spins(&self, states: &Field<State>, draws: &[f64]) -> Field<State> {
        Field::from_fn(states.len(), |v| {
            let shares = (field_unit() & states.site(v)).s() / self.moment;
            let sign = if draws[v] < (1.0 + shares) / 2.0 {
                1.0
            } else {
                -1.0
            };
            spin() * (sign * self.moment)
        })
    }

    /// numga's `corner_fields`: the fields at the four corners of the ideal cycle, a rectangle
    /// between the bath's and the load's temperatures. The highest field is held at the bath
    /// and the lowest at the load; along an adiabat the total entropy stays, so the spins take
    /// up what the lattice gives off on the way to the other temperature, and the field there
    /// is the potential's at that state.
    pub fn corner_fields(
        &self,
        temperatures: [f64; 2],
        held_fields: [f64; 2],
        n_halvings: usize,
    ) -> [Magnetic; 4] {
        let [highest, lowest] = held_fields.map(|strength| magnet_plane() * strength);
        let across = |held: Magnetic, from: f64, to: f64| {
            let held_state = self.equilibrium_state(held, Scalar::new(from));
            let held_entropy = (temperature_unit() & held_state).s();
            let spins_entropy = held_entropy - self.heat_capacity * (to / self.reference).ln();
            let shares = shares_at_entropy(spins_entropy, n_halvings);
            let state = spin() * (self.moment * shares) + entropy() * held_entropy;
            magnet_plane() * (self.potentials(state) & spin()).s()
        };
        let [bath, load] = temperatures;
        let cooled = across(highest, bath, load);
        let warmed = across(lowest, load, bath);
        [warmed, highest, cooled, lowest]
    }

    /// numga's `step`: the states after `dt` under the applied field, by one implicit solve
    /// of the heat balance. Each vertex's compliance (the stiffness's inverse) gives its
    /// change of state per unit of field at held temperature and per unit of temperature at
    /// held field. Bringing the vertex's field to the applied one at held temperature expels
    /// spin entropy, the magnetocaloric heat; the cells' warming equals what the reservoirs
    /// and the conduction bring less that heat.
    pub fn step(
        &self,
        lattice: &Lattice,
        states: &Field<State>,
        field: Magnetic,
        links: &Field<Scalar>,
        reservoirs: &Field<Scalar>,
        dt: f64,
    ) -> Field<State> {
        let n = states.len();
        let responses: Vec<(Potential, Stiffness)> =
            states.iter().map(|x| self.response(x)).collect();
        let temperatures = Field::from_fn(n, |v| responses[v].0 & entropy());
        let field_response = Field::from_fn(n, |v| responses[v].1.solve(field_unit()));
        let thermal_response = Field::from_fn(n, |v| responses[v].1.solve(temperature_unit()));
        let shortfall = Field::from_fn(n, |v| (field & spin()) - (responses[v].0 & spin()));
        // What a cell's entropy gains per unit of temperature and of field, as heat.
        let as_heat = |v: usize, response: &Field<State>| {
            lattice.dual_areas.site(v)
                * temperatures.site(v)
                * (temperature_unit() & response.site(v))
        };
        let capacities = SparseMap::from_diagonal(&Field::from_fn(n, |v| {
            Scalar::slot() * (heat() * as_heat(v, &thermal_response).s())
        }));
        let coupling = SparseMap::from_diagonal(&Field::from_fn(n, |v| {
            Scalar::slot() * (heat() * links.site(v).s())
        }));
        let balance = &capacities + &(&(&lattice.conduction + &coupling) * dt);
        let inflow = coupling.of(&(reservoirs - &temperatures));
        let outflow = lattice.conduction.of(&temperatures);
        let net_heat = Field::from_fn(n, |v| {
            let magnetocaloric = as_heat(v, &field_response) * shortfall.site(v);
            (inflow.site(v) - outflow.site(v)) * dt - heat() * magnetocaloric.s()
        });
        let factors = balance.factor().expect("cells with a heat capacity");
        let warming: Field<Scalar> = factors.solve(&net_heat);
        Field::from_fn(n, |v| {
            states.site(v)
                + field_response.site(v) * shortfall.site(v).s()
                + thermal_response.site(v) * warming.site(v).s()
        })
    }
}

/// numga's `magnet_fields`: the applied field a share `progress` of the way between two
/// corners' fields, along the logarithm of the strength.
pub fn magnet_field(from: Magnetic, to: Magnetic, progress: f64) -> Magnetic {
    let log_strength = |field: Magnetic| (field & spin()).s().ln();
    magnet_plane() * (log_strength(from) * (1.0 - progress) + log_strength(to) * progress).exp()
}

/// The slab's vertex cells (a third of each vertex's triangles) and its conduction.
pub struct Lattice {
    pub dual_areas: Field<Scalar>,
    pub conduction: SparseMap<Cell>,
}

impl Lattice {
    /// The cells and the conduction of a sheet with an isotropic conductivity.
    pub fn new(sheet: &Sheet, conductivity: f64) -> Lattice {
        let (areas, gradients) = sheet.triangles();
        Lattice {
            dual_areas: &sheet.topology.means::<Scalar>(2).reverse() * &areas,
            conduction: conduction(sheet, &areas, &gradients, conductivity),
        }
    }
}

/// numga's `conduction`: the vertex operator of the lattice's heat conduction, temperatures to
/// the heat leaving each cell. The corners' gradients take the vertex temperatures to each
/// triangle's gradient plane; the medium, the conductivity along the two crystal axes over the
/// triangle's area, takes it to a direction of flow; and the gradient's adjugate gathers the
/// flows into the cells. Its own adjugate.
pub fn conduction(
    sheet: &Sheet,
    areas: &Field<Scalar>,
    gradients: &[Field<Upright>; 3],
    conductivity: f64,
) -> SparseMap<Cell> {
    let corners = sheet.topology.incidence(2, 0);
    let gradient = corners.assemble(|f, k| gradients[k].site(f) * Scalar::slot());
    let along = |axis: Spatial| axis * (Upright::slot() & axis);
    let isotropic = along(x_direction()) + along(y_direction());
    let medium = SparseMap::from_diagonal(&Field::from_fn(areas.len(), |f| {
        isotropic * (areas.site(f).s() * conductivity)
    }));
    gradient.adjugate().compose(&medium.compose(&gradient))
}

/// What a frame of a run holds: the vertices' states and potentials, the applied field, and
/// which reservoir's switch is closed (0 none, 1 the bath's, 2 the load's).
pub struct Frame {
    pub states: Field<State>,
    pub potentials: Field<Potential>,
    pub field: Magnetic,
    pub linked: usize,
}

/// The schedule of a run, step by step: the applied field, the closed switch and the
/// duration; and the steps of each frame.
pub struct Schedule {
    pub fields: Vec<Magnetic>,
    pub linked: Vec<usize>,
    pub durations: Vec<f64>,
    pub steps_per_frame: Vec<usize>,
}

/// numga's `run`: the frames of a schedule from `states`, the first before any step and one
/// after each frame's steps. `links` are the vertices' conductances to a reservoir with no
/// switch closed, with the bath's, and with the load's.
pub fn run(
    salt: &Salt,
    lattice: &Lattice,
    mut states: Field<State>,
    schedule: &Schedule,
    links: &[Field<Scalar>; 3],
    reservoirs: &Field<Scalar>,
) -> Vec<Frame> {
    let frame = |states: &Field<State>, step: usize| Frame {
        states: states.clone(),
        potentials: states.iter().map(|x| salt.potentials(x)).collect(),
        field: schedule.fields[step],
        linked: schedule.linked[step],
    };
    let mut frames = vec![frame(&states, 0)];
    let mut step = 0;
    for &n_steps in &schedule.steps_per_frame {
        for _ in 0..n_steps {
            let (field, linked) = (schedule.fields[step], schedule.linked[step]);
            let dt = schedule.durations[step];
            states = salt.step(lattice, &states, field, &links[linked], reservoirs, dt);
            step += 1;
        }
        frames.push(frame(&states, step - 1));
    }
    frames
}
