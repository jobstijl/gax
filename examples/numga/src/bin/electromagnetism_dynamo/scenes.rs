//! The scenario (numga's `scenarios.py`): a planet's core as a ball of tetrahedra, the helical
//! stirring flow, the seed field, and the run. No drawing.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;
use gax_numga_examples::shapes;
use gax_numga_examples::testing::larger;

use crate::dynamo::{
    Bivector, EnergyMap, Modes, Plane, Point, Scalar, State, Whitney, dynamo_states, flow_modes,
    magnetic_stiffness, superpose, whitney_operators, z,
};

/// numga's scenario. The shells' resolution, and the radii of the mantle and of the inner core
/// in units of the outer core's; the mantle's share of the core's conductivity.
pub const N_LEVELS: usize = 2;
pub const N_SHELLS: usize = 6;
pub const MANTLE_RADIUS: f64 = 1.5;
pub const INNER_RADIUS: f64 = 0.25;
pub const MANTLE_CONDUCTANCE: f64 = 1e-2;
/// The magnetic Reynolds number, the time step, the steps, and the steps per frame.
pub const REYNOLDS: f64 = 160.0;
pub const DT: f64 = 0.05;
pub const N_STEPS: usize = 2400;
pub const STRIDE: usize = 10;
/// The modes kept, the fluid's viscosity and the rate of the stirring.
pub const N_SCALAR_MODES: usize = 80;
pub const N_MODES: usize = 60;
pub const VISCOSITY: f64 = 0.01;
pub const PULL: f64 = 1.0;

/// The planes `yz`, `zx` and `xy` of space.
fn yz() -> Bivector {
    Bivector::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
}

fn zx() -> Bivector {
    Bivector::new(0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
}

fn xy() -> Bivector {
    Bivector::new(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
}

/// numga's weak seed field, mostly along the axis.
pub fn seed_field() -> Bivector {
    xy() * 1e-2 + yz() * 3e-3
}

/// The ball of `n_shells` shells of an icosahedron split `n_levels` times, out to the mantle's
/// radius (numga's `ball_complex`): its tetrahedra, and its vertices as spatial directions of
/// spacetime, the duals of the planes with their coordinates.
#[must_use]
pub fn ball_complex(n_levels: usize, n_shells: usize) -> (Topology<4>, Field<Point>) {
    let (topology, coordinates) = shapes::ball(n_levels, n_shells);
    let vertices = coordinates.map(|v| Plane::from_subalgebra(v * MANTLE_RADIUS).hodge());
    (topology, vertices)
}

/// The centroids of the tetrahedra.
#[must_use]
pub fn centres(topology: &Topology<4>, vertices: &Field<Point>) -> Field<Point> {
    topology.means::<Scalar>(3).weigh(vertices)
}

/// The fluid outer core as a complex of its own (numga's `outer_core`).
pub struct OuterCore {
    /// The tetrahedra between the inner core and the unit sphere, on their own vertices.
    pub topology: Topology<4>,
    pub vertices: Field<Point>,
    /// Fields on the shell's tetrahedra to fields on the ball's, nothing off the shell.
    pub embedding: SparseMap<Scalar>,
}

/// The tetrahedra whose centroids lie between the inner radius and the unit sphere, with the
/// vertices they use numbered anew in their order.
///
/// # Panics
/// If no tetrahedron lies in the shell.
#[must_use]
pub fn outer_core(topology: &Topology<4>, vertices: &Field<Point>) -> OuterCore {
    let radii = centres(topology, vertices).map(|c| Scalar::new(c.antinorm()));
    let in_fluid = |k: &usize| {
        let radius = radii.site(*k).s();
        radius > INNER_RADIUS && radius < 1.0
    };
    let fluid: Vec<usize> = (0..topology.len(3)).filter(in_fluid).collect();
    let simplices = fluid.iter().map(|&k| topology.simplex(3, k));
    let mut used: Vec<usize> = simplices.clone().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let mut label = vec![usize::MAX; topology.len(0)];
    for (new, &old) in used.iter().enumerate() {
        label[old] = new;
    }
    let relabelled: Vec<[usize; 4]> = simplices
        .map(|s| core::array::from_fn(|corner| label[s[corner]]))
        .collect();
    let reading = SparseMap::<Scalar>::selection(&used, topology.len(0));
    OuterCore {
        topology: Topology::new(used.len(), &relabelled).expect("the shell's tetrahedra"),
        vertices: reading.weigh(vertices),
        embedding: SparseMap::<Scalar>::selection(&fluid, topology.len(3)).reverse(),
    }
}

/// The tangent velocity at a point of the unit ball of the Chandrasekhar–Kendall Beltrami mode
/// of `degree` (one or two) and Bessel `root` about the `z` axis (numga's `spheromak_flow`).
/// The radial profile is a spherical Bessel function of the radius, a formula of numbers; its
/// sine and cosine are read off the rotor of the phase.
#[must_use]
pub fn spheromak_flow(point: Point, degree: usize, root: f64) -> Point {
    let radius = point.antinorm();
    let cosine = (z() & point).s() / radius;
    let radial_phase = root * radius;
    let phase = (xy() * radial_phase).exp();
    let sine = phase.scalar_product(xy().reverse()).s();
    let cosine_phase = phase.scalar_product(Scalar::new(1.0)).s();
    let squared = radial_phase * radial_phase;
    let bessels = [
        sine / radial_phase,
        sine / squared - cosine_phase / radial_phase,
        (3.0 / squared - 1.0) * sine / radial_phase - 3.0 * cosine_phase / squared,
    ];
    let bessel = bessels[degree];
    let radial_slope = radial_phase * bessels[degree - 1] - degree as f64 * bessel;
    let (legendre, meridian_slope) = [
        (cosine, -1.0),
        ((3.0 * cosine * cosine - 1.0) / 2.0, -3.0 * cosine),
    ][degree - 1];
    let (radial_direction, north_axis) = (point * (1.0 / radius), z().hodge());
    let along = (degree * (degree + 1)) as f64 * bessel * legendre / radius;
    let poloidal = radial_direction * along
        + (radial_direction * cosine - north_axis) * (meridian_slope * radial_slope / radius);
    let toroidal = point.commutator(xy()) * (-root * bessel * meridian_slope / radius);
    poloidal + toroidal
}

/// The stirring flow on the tetrahedra (numga's `helical_flow`): a spheromak of degree one
/// about `z` and one of degree two about an axis an eighth of a turn from it, inside the unit
/// core, scaled to unit peak speed.
#[must_use]
pub fn helical_flow(topology: &Topology<4>, vertices: &Field<Point>) -> Field<Point> {
    let (first_root, second_root) = (4.493_409_457_909_064, 5.763_459_196_894_55);
    let axis_rotor = (zx() * core::f64::consts::FRAC_PI_4).exp();
    let masked_flow = centres(topology, vertices).map(|centre| {
        if centre.antinorm() < 1.0 {
            let turned_centre = axis_rotor.reverse() >> centre;
            let tilted_mode = axis_rotor >> spheromak_flow(turned_centre, 2, second_root);
            spheromak_flow(centre, 1, first_root) + tilted_mode
        } else {
            Point::zero()
        }
    });
    let peak = masked_flow.iter().map(|v| v.antinorm()).fold(0.0, larger);
    masked_flow * (1.0 / peak)
}

/// The edge potentials of a uniform magnetic plane: its flux through the triangle of the
/// origin and each edge (numga's `seed_potential`).
#[must_use]
pub fn seed_potential(
    topology: &Topology<4>,
    vertices: &Field<Point>,
    field: Bivector,
) -> Field<Scalar> {
    let ends = topology.incidence(1, 0);
    let (tails, heads) = (ends.pick(0, vertices), ends.pick(1, vertices));
    tails.zip_with(&heads, |tail, head| (field & (tail & head)) * 0.5)
}

/// The scenario on a ball: its operators, the modes of its fluid shell, the stirring and the
/// seed (what numga's `main()` and its test build before the steps).
pub struct Scene {
    #[cfg_attr(not(test), allow(dead_code))] // the tests' check that there are no monopoles
    pub topology: Topology<4>,
    pub centres: Field<Point>,
    pub operators: Whitney,
    pub stiffness: SparseMap<EnergyMap>,
    pub modes: Modes,
    pub conductivity: Field<Scalar>,
    pub target_amplitudes: Field<Scalar>,
    pub initial_potential: Field<Scalar>,
}

impl Scene {
    /// The scenario on `ball_complex(n_levels, n_shells)` with `n_modes` flow modes of
    /// `n_scalar_modes` scalar ones.
    #[must_use]
    pub fn new(n_levels: usize, n_shells: usize, n_scalar_modes: usize, n_modes: usize) -> Scene {
        let (topology, vertices) = ball_complex(n_levels, n_shells);
        let centres = centres(&topology, &vertices);
        let operators = whitney_operators(&topology, &vertices);
        let stiffness = magnetic_stiffness(&operators.volumes, &operators.curl);
        let fluid = outer_core(&topology, &vertices);
        let modes = flow_modes(
            &fluid.topology,
            &fluid.vertices,
            &fluid.embedding,
            n_scalar_modes,
            n_modes,
        );
        let target_momentum = helical_flow(&topology, &vertices)
            .zip_with(&operators.volumes, |flow, volume| flow.hodge() * volume);
        let share = |mode: &Field<Point>| target_momentum.zip_with(mode, |p, v| p & v).sum();
        let target_amplitudes = modes.velocities.iter().map(share).collect();
        let conductivity = centres.map(|centre| {
            let in_core = centre.antinorm() < 1.0;
            Scalar::new(REYNOLDS * if in_core { 1.0 } else { MANTLE_CONDUCTANCE })
        });
        Scene {
            initial_potential: seed_potential(&topology, &vertices, seed_field()),
            topology,
            centres,
            operators,
            stiffness,
            modes,
            conductivity,
            target_amplitudes,
        }
    }

    /// The states of `n_steps` steps of numga's `dt`, from the target flow and the seed.
    pub fn states(&self, n_steps: usize) -> impl Iterator<Item = State> + '_ {
        dynamo_states(
            &self.operators,
            &self.modes,
            &self.conductivity,
            VISCOSITY,
            PULL,
            &self.target_amplitudes,
            self.initial_potential.clone(),
            DT,
            n_steps,
        )
    }

    /// The kinetic energy of a flow, half the sum of its squared amplitudes (the modes have
    /// unit kinetic energy), and the magnetic energy of edge potentials.
    #[must_use]
    pub fn energies(&self, state: &State) -> [Scalar; 2] {
        let squares = state.amplitudes.map(|a| a * a);
        let fluxes = self.stiffness.of(&state.potential);
        let magnetic = state.potential.zip_with(&fluxes, |a, flux| a & flux);
        [squares.sum() * 0.5, magnetic.sum() * 0.5]
    }

    /// The flow of a state on the tetrahedra (numga's `field_frames`, its second half).
    #[must_use]
    pub fn velocity(&self, state: &State) -> Field<Point> {
        superpose(&state.amplitudes, &self.modes.velocities)
    }

    /// The magnetic plane of a state on the tetrahedra (numga's `field_frames`, its first).
    #[must_use]
    pub fn magnetic(&self, state: &State) -> Field<Bivector> {
        self.operators.curl.of(&state.potential)
    }
}
