//! The scenario (numga's `scenarios.py`): the sphere, the initial state, the energies and
//! what a frame shows. No drawing.

use gax::field::Field;
use gax::mesh::Topology;
use gax::vga3d;
use gax_numga_examples::shapes;

use crate::mhd::{Plane, Point, Scalar, State, Surface};

/// numga's scenario: the sphere's splits, the zonal flow's rate of turning, the dipole's
/// strength, the two diffusivities, the time step, the steps and the steps per frame.
pub const N_LEVELS: usize = 5;
pub const ROTATION: f64 = 1.0;
pub const FIELD_STRENGTH: f64 = 0.25;
pub const VISCOSITY: f64 = 1e-3;
pub const RESISTIVITY: f64 = 1e-3;
pub const DT: f64 = 0.02;
pub const N_STEPS: usize = 450;
pub const STRIDE: usize = 4;

/// The unit sphere of an icosahedron split `n_levels` times: its triangles, its vertices as
/// vectors of space (to draw), and as spatial directions of spacetime, the duals of the
/// planes with those coordinates (numga's `sphere`).
#[must_use]
pub fn sphere(n_levels: usize) -> (Topology<3>, Field<vga3d::Vector>, Field<Point>) {
    let (topology, coordinates) = shapes::sphere(n_levels);
    let vertices = coordinates.map(|v| Plane::from_subalgebra(v).hodge());
    (topology, coordinates, vertices)
}

/// A zonal stream function of degree three and an equatorial dipole's flux function, as a
/// vorticity and a flux (numga's `initial_state`).
#[must_use]
pub fn initial_state(surface: &Surface, vertices: &Field<Point>) -> State {
    let (x, z) = (
        Plane::new(1.0, 0.0, 0.0, 0.0),
        Plane::new(0.0, 0.0, 1.0, 0.0),
    );
    let stream = vertices.map(|v| {
        let height = z & v;
        (height * height * height * 5.0 - height * 3.0) * (ROTATION / 2.0)
    });
    State {
        vorticity: surface.laplacian(&stream),
        flux: vertices.map(|v| (x & v) * FIELD_STRENGTH),
    }
}

/// The kinetic and the magnetic energy of a state: the Dirichlet forms of its stream and
/// flux functions (numga's `energies`).
#[must_use]
pub fn energies(surface: &Surface, state: &State) -> [Scalar; 2] {
    let dirichlet = |function: &Field<Scalar>| {
        let amounts = surface.stiffness.of(function);
        function.zip_with(&amounts, |f, a| f & a).sum() * 0.5
    };
    [
        dirichlet(&surface.stream_function(&state.vorticity)),
        dirichlet(&state.flux),
    ]
}

/// What a frame shows of a state (numga's `frame_channels`): the current density and the
/// flux function at the vertices. (numga's third channel, the field's strength on the
/// triangles, gives its shader lines of even width; the port draws the contours as strokes.)
#[derive(Clone, Debug)]
pub struct Channels {
    pub current: Field<Scalar>,
    pub flux: Field<Scalar>,
}

/// The channels of a state.
#[must_use]
pub fn frame_channels(surface: &Surface, state: &State) -> Channels {
    Channels {
        current: surface.laplacian(&state.flux),
        flux: state.flux.clone(),
    }
}

/// The rates of the three invariants of the ideal flow at a state, and the scale of the
/// exchange between the flow and the field they are measured against (the checks of numga's
/// `main()`): the total energy, the cross helicity and the mean-square flux are kept by the
/// bracket's antisymmetry when viscosity and resistivity vanish.
#[must_use]
#[cfg_attr(not(test), allow(dead_code))] // the checks of numga's `main()`, in the tests
pub fn ideal_invariant_rates(surface: &Surface, state: &State) -> ([Scalar; 3], Scalar) {
    let rate = surface.rate(state, 0.0, 0.0);
    let stream = surface.stream_function(&state.vorticity);
    let current = surface.laplacian(&state.flux);
    let pairing = |function: &Field<Scalar>, density: &Field<Scalar>| {
        let amounts = surface.mass.of(density);
        function.zip_with(&amounts, |f, a| f & a).sum()
    };
    let energy = pairing(&stream, &rate.vorticity) + pairing(&current, &rate.flux);
    let cross_helicity =
        pairing(&state.flux, &rate.vorticity) + pairing(&state.vorticity, &rate.flux);
    let flux_square = pairing(&state.flux, &rate.flux);
    let exchange = pairing(&current, &surface.bracket(&stream, &state.flux));
    ([energy, cross_helicity, flux_square], exchange)
}

/// The run of the scenario on the sphere of `n_levels` splits: the surface, the vertices to
/// draw, and every `stride`-th state of `n_steps` steps.
pub struct Run {
    pub surface: Surface,
    pub coordinates: Field<vga3d::Vector>,
    pub states: Vec<State>,
}

/// The scenario's run (numga's `main()`, up to its drawing).
#[must_use]
pub fn run(n_levels: usize, n_steps: usize, stride: usize) -> Run {
    let (topology, coordinates, vertices) = sphere(n_levels);
    let surface = crate::mhd::surface(topology, &vertices);
    let initial = initial_state(&surface, &vertices);
    let states = surface
        .evolution(initial, VISCOSITY, RESISTIVITY, DT, n_steps)
        .step_by(stride)
        .collect();
    Run {
        surface,
        coordinates,
        states,
    }
}
