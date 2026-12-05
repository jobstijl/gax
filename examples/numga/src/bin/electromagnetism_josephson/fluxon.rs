//! The math: the triangles' areas and gradients, the tension between neighbouring phases, the
//! phase of a straight fluxon, and the leapfrog steps of the sine-Gordon equation. No drawing.
//!
//! The phase difference across the barrier is a unit direction of the phase plane at every
//! vertex, and its angular rate a bivector of that plane. Tunnelling pulls each direction
//! toward the zero phase `a`; its neighbours pull it through the triangles' gradients, paired
//! across the supercurrent duality. The direction wedged with the net pull is both torques, so
//! no angle is ever unwrapped. Lengths are in Josephson penetration depths and times in inverse
//! plasma frequencies: the Swihart velocity is one.

use gax::Unit;
use gax::field::{Field, SparseMap};
use gax::mesh::Topology;

use crate::junction::{
    Bivector, Patch, Phase, Point, Rate, Scalar, Turn, Vector, a, ab, boost, supercurrent, x,
};

/// The triangles' areas and the gradients of their corners' shape functions (numga's
/// `simplex_gradients`): the sides are the triangle's boundary, the meet of two of them its
/// oriented patch, and a side across the patch the gradient that rises toward the facing corner.
pub fn simplex_gradients(
    topology: &Topology<3>,
    vertices: &Field<Point>,
) -> (Field<Scalar>, [Field<Vector>; 3]) {
    let edges = topology.d::<Scalar>(0).weigh(vertices);
    let sides = topology.facets(2).read_all(&edges);
    let patches: Field<Patch> = sides[0].zip_with(&sides[1], |a, b| (a & b) * 0.5);
    let areas = patches.map(|patch| Scalar::new(patch.antinorm()));
    let gradients = [0, 1, 2]
        .map(|k| sides[k].zip_with(&patches, |side, patch| (side | patch.inverse()) * 0.5));
    (areas, gradients)
}

/// The field's tension (`V <- V`): the gradients of a triangle's corners paired across the
/// supercurrent duality, summed over the triangles around each vertex and divided by the
/// vertex's dual area (a third of each triangle around).
pub fn tension_operator(
    topology: &Topology<3>,
    areas: &Field<Scalar>,
    gradients: &[Field<Vector>; 3],
) -> SparseMap<Scalar> {
    let corners = topology.incidence(2, 0);
    let vertices = topology.len(0);
    let dual_areas = topology
        .means::<Scalar>(2)
        .transpose_with(|c| c)
        .weigh(areas);
    // Each corner's gradient with the supercurrent that another corner's gradient drives.
    let pairs = (0..topology.len(2)).flat_map(|f| (0..9).map(move |ij| (f, ij / 3, ij % 3)));
    let cells = pairs.map(|(f, i, j)| {
        let local = gradients[i].site(f) & supercurrent(gradients[j].site(f));
        (
            corners.site(f, i),
            corners.site(f, j),
            local * areas.site(f),
        )
    });
    let stiffness = SparseMap::from_triples(cells, (vertices, vertices));
    &SparseMap::from_diagonal(&dual_areas.map(|area| area.inverse())) * &stiffness
}

/// The turn of the phase plane across a kink, at the signed distance `offset` from its line:
/// by the angle `4 atan(e^offset)`, nothing far behind the line and a full turn far ahead.
/// The turn by `2 atan(e^offset)` is the one from `a` to `a + e^offset b`; this is its square.
pub fn kink_turn(offset: f64) -> Unit<Turn> {
    let half = Turn::new(1.0, -offset.exp()).unit();
    half * half
}

/// The phase turn of a straight fluxon (`sense` one) or antifluxon (minus one) moving along
/// `x` with the given rapidity, at an event (numga's `fluxon_turn`): the event boosted into the
/// kink's rest frame, and its place across the kink's line read there.
pub fn fluxon_turn(event: Point, rapidity: f64, sense: f64) -> Unit<Turn> {
    let rest_offset = x() & (boost(rapidity) >> event);
    kink_turn(sense * rest_offset.s())
}

/// The phases at the vertices every `stride` leapfrog steps of `dt`, from the first to the one
/// after `n_steps` (numga's `phase_frames`): the tunnelling pulls each phase toward `a`, the
/// tension toward its neighbours; the rate takes the torque, and the phase turns at the rate.
pub fn phase_frames(
    tension: &SparseMap<Scalar>,
    mut phases: Field<Phase>,
    mut rates: Field<Rate>,
    dt: f64,
    n_steps: usize,
    stride: usize,
) -> Vec<Field<Phase>> {
    let mut frames = Vec::with_capacity(n_steps / stride + 1);
    for step in 0..=n_steps {
        if step % stride == 0 {
            frames.push(phases.clone());
        }
        if step == n_steps {
            break;
        }
        let pull = tension.weigh(&phases).map(|tensed| a() - tensed);
        rates = rates + phases.zip_with(&pull, |phase, pull| phase ^ pull) * dt;
        phases = phases.zip_with(&rates, |phase, rate| (rate * (-dt / 2.0)).exp() >> phase);
    }
    frames
}

/// The phases and their rates that start a run from a phase turn given at every event
/// (numga's scenarios, each in its own words): the phase at each vertex now, and its rate from
/// the phase one step of `dt` later.
pub fn launched(
    turn: impl Fn(Point) -> Unit<Turn>,
    vertices: &Field<Point>,
    later: Point,
    dt: f64,
) -> (Field<Phase>, Field<Rate>) {
    let phases = vertices.map(|event| turn(event) >> a());
    let rates = vertices.zip_with(&phases, |event, phase| {
        (phase ^ (turn(event + later) >> a())) * (1.0 / dt)
    });
    (phases, rates)
}

/// The squared strength of the magnetic field on each triangle (numga's `field_strengths`):
/// the corners' gradients wedged with the phases there.
pub fn field_strengths(
    topology: &Topology<3>,
    gradients: &[Field<Vector>; 3],
    phases: &Field<Phase>,
) -> Field<Scalar> {
    let corners = topology.incidence(2, 0);
    (0..topology.len(2))
        .map(|f| {
            let corner = |k: usize| gradients[k].site(f) ^ phases.site(corners.site(f, k));
            let field: Bivector = corner(0) + corner(1) + corner(2);
            Scalar::new(field.norm_squared())
        })
        .collect()
}

/// The tunnelling current of a phase: its sine, as the bivector `a ^ phase`.
pub fn tunnelling(phase: Phase) -> Rate {
    a() ^ phase
}

/// A tunnelling current or a rate as a number, read against the dual of the phase plane (as
/// numga's renderer and checks read it).
pub fn amplitude(rate: Rate) -> f64 {
    (rate & ab().hodge()).s()
}
