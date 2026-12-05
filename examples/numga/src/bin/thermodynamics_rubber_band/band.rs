//! The math: the algebra, a triangle's gradients, the isotropic elastic work form and the
//! conductivity, the assembled band, its potentials, and a step: a reversible move at fixed
//! entropy, then the exchange of heat. No drawing.
//!
//! numga's algebra is the plane `x+ y+` joined with a degenerate direction `s0` for entropy. A
//! vertex is one point of it, an intrinsic bivector (ADR-051): its place, the duals of `x` and
//! `y`, and its entropy, the dual of `s`. A plane reads a point by `plane & point`: `x` and `y`
//! its place, `s` its entropy. The potentials conjugate to a vertex's point are one plane,
//! `temperature * s - force`.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;

gax::algebra! {
    algebra strip "The plane with a degenerate direction for entropy, numga's `x+y+` times `s0`.";
    basis ex = 1, ey = 1, es = 0;
    subalgebra vga2d as [ex, ey];
    kind Scalar = [1];
    kind Plane = [ex, ey, es] "A plane: a gradient, a force, the potentials of a vertex; intrinsic, a sweep, the join of two points.";
    kind Bivector = [eys, esx, exy] "A thermal drive (`xs ys`); intrinsic, a point: the duals of `x y s`.";
    alias Point = Bivector intrinsic;
}

pub use strip::{Bivector, Plane, Point, Scalar};

/// numga's `Elastic`: the work of two changes of shape, each a gradient with the displacement
/// that varies along it, `Scalar <- (Plane, Plane, Point, Point)`.
pub type Elastic = Scalar<(Plane, Plane, Point, Point)>;
/// A corner's force from another corner's shift, `Plane <- Point`.
pub type Stiffness = Plane<(Point,)>;

/// The planes that read a point's place across and up, and its entropy.
pub fn x() -> Plane {
    Plane::new(1.0, 0.0, 0.0)
}

pub fn y() -> Plane {
    Plane::new(0.0, 1.0, 0.0)
}

pub fn s() -> Plane {
    Plane::new(0.0, 0.0, 1.0)
}

/// The unit directions across and up the plane, and a unit of entropy: their duals.
pub fn across() -> Point {
    x().dual()
}

pub fn up() -> Point {
    y().dual()
}

pub fn entropy() -> Point {
    s().dual()
}

/// numga's `spreading`, a unit isotropic conductivity: each direction joined with entropy is a
/// sweep, which reads a drive (a bivector `xs ys`; of `xy` it reads nothing) and carries
/// entropy along itself.
pub fn spreading() -> strip::intrinsic::Plane<(Bivector,)> {
    [across(), up()]
        .into_iter()
        .map(|direction| {
            let sweep = direction & entropy();
            sweep * (sweep & Bivector::slot())
        })
        .fold(strip::intrinsic::Plane::zero(), |sum, m| sum + m)
}

/// numga's `constitutive`: the isotropic plane-elastic work form on pairs of displacement
/// gradients, for the Lamé moduli: the traction of a dilation and that of a shear without
/// rotation, paired with a second displacement.
pub fn constitutive(lame_lambda: f64, lame_mu: f64) -> Elastic {
    let dilation = Plane::slot() * (Plane::slot() & Point::slot());
    let direct_shear = (Plane::slot() | Plane::slot()) * Point::slot().undual();
    let shear = direct_shear * 2.0 - (Plane::slot() | (Plane::slot() ^ Point::slot().undual()));
    (dilation * lame_lambda + shear * lame_mu) & Point::slot()
}

/// Each triangle's area and its corners' simplex gradients on the unloaded places: a corner's
/// gradient reads one from the facing side to the corner and nothing along entropy. Two sides
/// joined with a unit of entropy are twice the signed area.
pub fn triangles(
    topology: &Topology<3>,
    places: &Field<Point>,
) -> (Field<Scalar>, [Field<Plane>; 3]) {
    let edges = &topology.d::<Scalar>(0) * places;
    let sides = topology.facets(2).read_all(&edges);
    let double = sides[0].zip_with(&sides[1], |a, b| (a & b) & entropy());
    let gradients =
        [0, 1, 2].map(|k| sides[k].zip_with(&double, |side, d| (entropy() & side) * d.inverse()));
    (double.map(|d| Scalar::new(d.norm() / 2.0)), gradients)
}

/// The rubber and its surroundings: the elastic work form at room temperature, the heat
/// capacity per area and degree, the conductivity, Newton's cooling to the room, the room's
/// temperature, gravity, the air's drag per unit mass, and the hand's pull per unit weight.
pub struct Rubber {
    pub material: Elastic,
    pub heat_capacity: f64,
    pub conductivity: f64,
    pub cooling: f64,
    pub room_temperature: f64,
    pub gravity: f64,
    pub drag: f64,
    pub hand_pull: f64,
}

/// numga's `Band`: the unloaded band at rest, assembled.
pub struct Band {
    /// Each triangle's corners.
    pub faces: Vec<[usize; 3]>,
    /// The unloaded places.
    pub rest: Field<Point>,
    /// Which vertices move (the top row is clamped).
    pub free: Vec<bool>,
    /// Each vertex cell's mass and area, a third of its triangles'.
    pub masses: Field<Scalar>,
    pub dual_areas: Field<Scalar>,
    pub areas: Field<Scalar>,
    /// Each triangle's room-temperature stiffness, corner by corner.
    pub elastic: Vec<[[Stiffness; 3]; 3]>,
    /// The vertex conduction, temperatures to the heat leaving each cell.
    pub conduction: SparseMap<Scalar>,
    pub heat_capacity: f64,
    pub cooling: f64,
    pub room_temperature: f64,
    /// Gravity's pull per unit mass, and the hand's pull on each vertex.
    pub pull: Plane,
    pub drag: f64,
    pub hand: Field<Plane>,
}

/// The band on the unloaded triangulation, the vertices `held` clamped, from the rubber and
/// each triangle's stiffening, density and share in the hand's pull.
pub fn band(
    topology: &Topology<3>,
    rest: Field<Point>,
    held: &[usize],
    rubber: &Rubber,
    stiffening: &[f64],
    densities: &[f64],
    weighting: &[f64],
) -> Band {
    let (areas, gradients) = triangles(topology, &rest);
    let faces: Vec<[usize; 3]> = topology.simplices(2).map(|f| [f[0], f[1], f[2]]).collect();
    // A third of each triangle's amount to each of its corners' cells.
    let gather = topology.means::<Scalar>(2).reverse();
    let gathered = |per_area: &dyn Fn(usize) -> f64| {
        &gather * &Field::from_fn(faces.len(), |f| areas.site(f) * per_area(f))
    };
    let dual_areas = gathered(&|_| 1.0);
    let masses = gathered(&|f| densities[f]);
    let pull = y() * -rubber.gravity;
    let hand =
        gathered(&|f| weighting[f] * densities[f]).map(|m| pull * (rubber.hand_pull * m.s()));
    // The work form on each triangle's corner gradients is its room-temperature stiffness:
    // the force that pairs with a test displacement to that work.
    let pairing = Plane::slot() & Point::slot();
    let corner_gradients = |f: usize| [0, 1, 2].map(|k| gradients[k].site(f));
    let elastic = (0..faces.len())
        .map(|f| {
            let g = corner_gradients(f);
            let weight = stiffening[f] * areas.site(f).s();
            [0, 1, 2].map(|a| {
                [0, 1, 2].map(|b| {
                    let stiffness: Stiffness = pairing.solve(rubber.material.of(g[a]).of(g[b]));
                    stiffness * weight
                })
            })
        })
        .collect();
    // The unit conductivity pulled back through the corner gradients: the drive of a unit
    // temperature at corner `b`, spread, and gathered by corner `a`'s gradient.
    let spread = spreading();
    let mut cells = Vec::with_capacity(9 * faces.len());
    for (f, face) in faces.iter().enumerate() {
        let g = corner_gradients(f);
        for a in 0..3 {
            for b in 0..3 {
                let local = s() & (g[a] ^ spread.of(-g[b] ^ s()));
                let cell = local * (rubber.conductivity * areas.site(f).s());
                cells.push((face[a], face[b], cell));
            }
        }
    }
    let n = rest.len();
    Band {
        faces,
        free: (0..n).map(|v| !held.contains(&v)).collect(),
        masses,
        dual_areas,
        areas,
        elastic,
        conduction: SparseMap::from_triples(cells, (n, n)),
        heat_capacity: rubber.heat_capacity,
        cooling: rubber.cooling,
        room_temperature: rubber.room_temperature,
        pull,
        drag: rubber.drag,
        hand,
        rest,
    }
}

/// A vertex's shift in the plane from its rest place, its entropy set aside.
fn shift(band: &Band, points: &Field<Point>, v: usize) -> Point {
    let point = points.site(v);
    point - entropy() * (s() & point).s() - band.rest.site(v)
}

/// The potentials conjugate to the vertices' points: minus the elastic force in the plane and
/// the absolute temperature along `s`. A triangle's entropy is its thermal entropy less its
/// room-temperature elastic energy over the room's temperature, so stretched at fixed entropy
/// it warms, and its restoring forces grow in proportion.
pub fn potentials(band: &Band, points: &Field<Point>) -> Field<Plane> {
    let n = points.len();
    // The entropy per area of each vertex cell.
    let density = |v: usize| (s() & points.site(v)).s() / band.dual_areas.site(v).s();
    let mut forces = vec![Plane::zero(); n];
    let mut warmed = vec![0.0; n];
    for (f, face) in band.faces.iter().enumerate() {
        let shifts = face.map(|v| shift(band, points, v));
        // The room-temperature elastic forces on the corners, and the triangle's elastic energy.
        let springs = band.elastic[f].map(|row| {
            -row.iter()
                .zip(shifts)
                .fold(Plane::zero(), |sum, (k, u)| sum + k.of(u))
        });
        let stretch = -springs
            .iter()
            .zip(shifts)
            .map(|(spring, u)| (*spring & u).s())
            .sum::<f64>()
            / 2.0;
        // The mean entropy density and the stretch give the triangle's temperature over the
        // room's.
        let area = band.areas.site(f).s();
        let entropy_density = face.iter().map(|&v| density(v)).sum::<f64>() / 3.0;
        let warmth = ((entropy_density + stretch / (area * band.room_temperature))
            / band.heat_capacity)
            .exp();
        for (k, &v) in face.iter().enumerate() {
            warmed[v] += area * warmth / 3.0;
            forces[v] += springs[k] * warmth;
        }
    }
    // The triangles' temperatures, averaged by area onto the vertex cells.
    Field::from_fn(n, |v| {
        let temperature = band.room_temperature * warmed[v] / band.dual_areas.site(v).s();
        s() * temperature - forces[v]
    })
}

/// The vertices' temperatures: their potentials' readings of unit entropy.
pub fn temperatures(potentials: &Field<Plane>) -> Field<Scalar> {
    potentials.map(|p| p & entropy())
}

/// The lamp: its place, the heat it gives a cell at its place per area, and the distance at
/// which that has halved.
pub struct Lamp {
    pub place: Point,
    pub heat: f64,
    pub reach: f64,
}

/// The band's state: every vertex's point (place and entropy) and velocity.
#[derive(Clone)]
pub struct State {
    pub points: Field<Point>,
    pub velocities: Field<Point>,
}

/// numga's `move`: the state after a mechanical step at fixed entropy under the elastic
/// forces, gravity, the air's drag (implicit midpoint) and the hand's pull, the clamped
/// vertices held still. The places advance by the mean of the old and new velocities.
pub fn moved(band: &Band, state: &State, forces: &Field<Plane>, pulled: f64, dt: f64) -> State {
    let damping = band.drag * dt / 2.0;
    let velocities = Field::from_fn(state.points.len(), |v| {
        if !band.free[v] {
            return Point::zero();
        }
        let mass = band.masses.site(v).s();
        let load = forces.site(v) + band.pull * mass + band.hand.site(v) * pulled;
        (state.velocities.site(v) * (1.0 - damping) + (load * (dt / mass)).dual())
            * (1.0 / (1.0 + damping))
    });
    let mean = &(&state.velocities + &velocities) * (dt / 2.0);
    State {
        points: &state.points + &mean,
        velocities,
    }
}

/// numga's `exchange`: the entropy each vertex cell gains over a step from the lamp (`lit`
/// its share of the step), Newton's cooling to the room and conduction across the band. The
/// lamp's intensity falls with the squared distance in the plane; heat added to a cell of
/// constant heat capacity raises its entropy by the logarithm of the temperatures' ratio.
pub fn exchange(
    band: &Band,
    points: &Field<Point>,
    temperatures: &Field<Scalar>,
    lamp: &Lamp,
    lit: f64,
    dt: f64,
) -> Field<Scalar> {
    let conducted = &band.conduction * temperatures;
    Field::from_fn(points.len(), |v| {
        let point = points.site(v);
        let offset = point - entropy() * (s() & point).s() - lamp.place;
        let exposure = 1.0 / (1.0 + (offset.undual() & offset).s() / (lamp.reach * lamp.reach));
        let (area, temperature) = (band.dual_areas.site(v).s(), temperatures.site(v).s());
        let exchanged = dt
            * area
            * (lit * lamp.heat * exposure - band.cooling * (temperature - band.room_temperature));
        let capacity = band.heat_capacity * area;
        let heat = exchanged - dt * conducted.site(v).s();
        Scalar::new(capacity * (1.0 + heat / (capacity * temperature)).ln())
    })
}

/// numga's `step`: the potentials at the midpoint give the temperatures and the elastic
/// forces; a reversible move at fixed entropy, then the irreversible gain of entropy from the
/// lamp, the room and conduction.
pub fn step(band: &Band, state: &State, lamp: &Lamp, lit: f64, pulled: f64, dt: f64) -> State {
    let middle = &state.points + &(&state.velocities * (dt / 2.0));
    let middle_potentials = potentials(band, &middle);
    let temperatures = temperatures(&middle_potentials);
    let forces = middle_potentials.zip_with(&temperatures, |p, t| s() * t.s() - p);
    let State { points, velocities } = moved(band, state, &forces, pulled, dt);
    let gained = exchange(band, &middle, &temperatures, lamp, lit, dt);
    State {
        points: points.zip_with(&gained, |p, g| p + entropy() * g.s()),
        velocities,
    }
}

/// A frame of a run: the vertices' points, their temperatures, and the lamp's state.
#[derive(Clone)]
pub struct Frame {
    pub points: Field<Point>,
    pub temperatures: Field<Scalar>,
    pub lit: f64,
}

/// numga's `run`: from rest at `points`, the frame at the start and after every `n_stride`
/// steps of the schedules of the lamp's exposure and the hand's pull.
pub fn run(
    band: &Band,
    points: &Field<Point>,
    lamp: &Lamp,
    exposure: &[f64],
    pulling: &[f64],
    dt: f64,
    n_stride: usize,
) -> Vec<Frame> {
    let frame = |state: &State, lit: f64| Frame {
        points: state.points.clone(),
        temperatures: temperatures(&potentials(band, &state.points)),
        lit,
    };
    let mut state = State {
        points: points.clone(),
        velocities: Field::zeros(points.len()),
    };
    let mut frames = vec![frame(&state, exposure[0])];
    for (exposures, pulls) in exposure
        .chunks_exact(n_stride)
        .zip(pulling.chunks_exact(n_stride))
    {
        for (&lit, &pulled) in exposures.iter().zip(pulls) {
            state = step(band, &state, lamp, lit, pulled, dt);
        }
        frames.push(frame(&state, exposures[n_stride - 1]));
    }
    frames
}
