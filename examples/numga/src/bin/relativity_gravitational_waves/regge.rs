//! The math of the lattice: a triangulated three-sphere in spherical Regge calculus, the
//! stiffness and inertia of its squared edge lengths, the projection that removes the vertex
//! motions, and the leapfrog of its linear waves. No drawing.
//!
//! Each tetrahedron is read as a piece of the round sphere: the cone from the sphere's centre
//! over it has a metric, the inverse of that metric pairs the simplex gradients off an edge to
//! the cosine of the dihedral angle there, and the angles around an edge fall short of a full
//! turn by the edge's deficit. The round sphere's own chords leave no deficit on any
//! triangulation. Changes of the squared lengths are restored by the deficits against
//! relativity's kinetic supermetric.

// numga's math whole; the picture draws from part of it, and the tests run all of it.
#![cfg_attr(not(test), allow(dead_code))]

use crate::sphere::{Amount, Metric, Patch, Plane, Point, Scalar, amount};
use gax::field::{Field, SparseLu, SparseMap};
use gax::mesh::{Topology, complements, corners};
use gax::{ApproxEq, Real};
use gax_numga_examples::testing::larger;

/// The share of the projection's largest coupling that settles the rigid motions of the whole
/// sphere, on which the projection's operator is singular.
pub const SETTLING: f64 = 1e-10;

/// A map from the squared lengths' changes to the amounts that restore them or carry them.
pub type Response = SparseMap<Amount<(Scalar,)>>;

/// `√x`, the Scalar kind's own root.
pub fn root(x: f64) -> f64 {
    Scalar::new(x).sqrt().s()
}

/// The simplex gradients of a tetrahedron: each pairs to one with its corner and vanishes on
/// the facet facing it.
pub fn simplex_gradients(corner: [Point; 4]) -> [Plane; 4] {
    let off = complements(3, 0);
    core::array::from_fn(|j| {
        let facet = corner[off[j][0]] & corner[off[j][1]] & corner[off[j][2]];
        facet * (facet & corner[j]).inverse()
    })
}

/// The Regge basis of a tetrahedron from four gradients: for each edge, the symmetric product
/// of the gradients of its two ends, negated and halved. Along its own edge the two pair to
/// `-1` and `+1` and the other gradients' differences vanish, so each reads its edge's squared
/// length and nothing on the other five.
fn regge_basis(gradients: &[Plane; 4]) -> [Metric; 6] {
    let ends = corners(3, 1);
    core::array::from_fn(|k| {
        let (first, second) = (gradients[ends[k][0]], gradients[ends[k][1]]);
        -(first * (second & Point::slot()) + second * (first & Point::slot())) * 0.5
    })
}

/// The six dihedral angles of one tetrahedron, in the order of the edges they sit on, under
/// squared lengths of its six edges: through the inverse cone metric, the simplex gradients off
/// each edge pair to the cosine of the angle between the two faces meeting there. Generic over
/// the coefficient, so that jets give its derivative.
pub fn dihedral_angles<T: Real>(
    gradients: &[Plane; 4],
    radial: Plane,
    cone_basis: &[Metric; 6],
    squared: [T; 6],
) -> [T; 6] {
    let c = T::from_f64;
    let radial = radial.map_coefs(c);
    let cone = cone_basis
        .iter()
        .zip(squared)
        .fold(radial * (radial & Point::<(), T>::slot()), |sum, (b, l)| {
            sum + b.map_coefs(c) * l
        });
    let inverse = cone.inverse();
    let g = gradients.map(|g| g.map_coefs(c));
    let pair = |a: usize, b: usize| (g[a] & inverse.of(g[b])).s();
    let off = complements(3, 1);
    core::array::from_fn(|k| {
        let (a, b) = (off[k][0], off[k][1]);
        let (aa, bb, ab) = (pair(a, a), pair(b, b), pair(a, b));
        (aa * bb - ab * ab).sqrt().atan2(-ab)
    })
}

/// The derivative of [`dihedral_angles`] by hand, row `k` the angle at edge `k`, column `l` the
/// squared length of edge `l`: the variation of the inverse cone metric moves the pairing
/// across the two faces and each face's pairing with itself.
pub fn angle_changes(gradients: &[Plane; 4], cone: Metric) -> [[f64; 6]; 6] {
    let inverse = cone.inverse();
    let p: [[f64; 4]; 4] = core::array::from_fn(|i| {
        core::array::from_fn(|j| (gradients[i] & inverse.of(gradients[j])).s())
    });
    let (ends, off) = (corners(3, 1), complements(3, 1));
    core::array::from_fn(|k| {
        let (a, b) = (off[k][0], off[k][1]);
        let sine = root(p[a][a] * p[b][b] - p[a][b] * p[a][b]);
        core::array::from_fn(|l| {
            let (tail, head) = (ends[l][0], ends[l][1]);
            let cross = (p[a][tail] * p[b][head] + p[a][head] * p[b][tail]) / 2.0;
            let own = p[a][tail] * p[a][head] / p[a][a] + p[b][tail] * p[b][head] / p[b][b];
            (cross - p[a][b] * own / 2.0) / sine
        })
    })
}

/// The tetrahedral geometry of a triangulated three-sphere: from squared edge lengths, the
/// spherical cone metrics (for the dihedral angles) and the flat simplex metrics (for the
/// kinetic masses).
pub struct Space {
    pub topology: Topology<4>,
    /// The simplex gradients of each tetrahedron.
    pub gradients: Vec<[Plane; 4]>,
    /// Their sum: the chart hyperplane, which reads one on all four corners.
    pub radial: Vec<Plane>,
    /// The gradients less a quarter of the chart hyperplane: centred on the centroid, with the
    /// same differences along every edge.
    pub centred: Vec<[Plane; 4]>,
    /// The flat metric's basis on each tetrahedron's edges, from the centred gradients.
    pub metric_basis: Vec<[Metric; 6]>,
    /// The cone metric's basis, from the gradients themselves.
    pub cone_basis: Vec<[Metric; 6]>,
    /// Each tetrahedron's corners after the first, less the first.
    pub spans: Vec<[Point; 3]>,
    /// The join of each tetrahedron's corners.
    pub joins: Vec<Patch>,
}

/// What the squared lengths give: the deficit angle of each edge, the slope of the Regge action
/// there, and the kinetic masses.
pub struct Dynamics {
    pub deficits: Field<Scalar>,
    pub slopes: Field<Amount>,
    pub masses: Response,
}

impl Space {
    pub fn new(topology: &Topology<4>, vertices: &Field<Point>) -> Space {
        let n = topology.len(3);
        let corner = topology.incidence(3, 0);
        let mut space = Space {
            topology: topology.clone(),
            gradients: Vec::with_capacity(n),
            radial: Vec::with_capacity(n),
            centred: Vec::with_capacity(n),
            metric_basis: Vec::with_capacity(n),
            cone_basis: Vec::with_capacity(n),
            spans: Vec::with_capacity(n),
            joins: Vec::with_capacity(n),
        };
        for t in 0..n {
            let c: [Point; 4] = core::array::from_fn(|j| vertices.site(corner.site(t, j)));
            let gradients = simplex_gradients(c);
            let radial = gradients[0] + gradients[1] + gradients[2] + gradients[3];
            let centred = gradients.map(|g| g - radial * 0.25);
            space.metric_basis.push(regge_basis(&centred));
            space.cone_basis.push(regge_basis(&gradients));
            space.gradients.push(gradients);
            space.radial.push(radial);
            space.centred.push(centred);
            space.spans.push([c[1] - c[0], c[2] - c[0], c[3] - c[0]]);
            space.joins.push(c[0] & c[1] & c[2] & c[3]);
        }
        space
    }

    /// The squared lengths of a tetrahedron's six edges.
    fn of_edges(&self, t: usize, squared: &Field<Scalar>) -> [f64; 6] {
        let edges = self.topology.incidence(3, 1);
        core::array::from_fn(|k| squared.site(edges.site(t, k)).s())
    }

    /// A metric from a basis and the squared lengths of the six edges, with the chart
    /// hyperplane's own square for the direction across the tetrahedron.
    fn assembled(&self, t: usize, basis: &[Metric; 6], squared: [f64; 6]) -> Metric {
        let radial = self.radial[t];
        basis
            .iter()
            .zip(squared)
            .fold(radial * (radial & Point::slot()), |sum, (b, l)| {
                sum + *b * l
            })
    }

    /// The cone metric of tetrahedron `t` from the sphere's centre.
    pub fn cone(&self, t: usize, squared: &Field<Scalar>) -> Metric {
        self.assembled(t, &self.cone_basis[t], self.of_edges(t, squared))
    }

    /// The flat metric of tetrahedron `t`: the chart hyperplane on the centroid with the
    /// edge-length metric on the tangent space.
    pub fn metric(&self, t: usize, squared: &Field<Scalar>) -> Metric {
        self.assembled(t, &self.metric_basis[t], self.of_edges(t, squared))
    }

    /// Each flat tetrahedron's volume: a sixth of the root of its metric's determinant on its
    /// edge spans.
    pub fn volumes(&self, squared: &Field<Scalar>) -> Field<Scalar> {
        Field::from_fn(self.topology.len(3), |t| {
            let metric = self.metric(t, squared);
            let [first, second, third] = self.spans[t].map(|s| metric.of(s));
            let scaled = (first ^ second ^ third ^ self.radial[t]) & self.joins[t];
            Scalar::new(root(scaled.s().abs()) / 6.0)
        })
    }

    /// The deficits, the action's slopes and the kinetic masses under `squared` lengths.
    pub fn dynamics(&self, squared: &Field<Scalar>) -> Dynamics {
        let topology = &self.topology;
        let edges = topology.incidence(3, 1);
        let ends = corners(3, 1);
        let volumes = self.volumes(squared);
        let mut around = vec![0.0; topology.len(1)];
        let mut couplings = Vec::with_capacity(36 * topology.len(3));
        for t in 0..topology.len(3) {
            let lengths = self.of_edges(t, squared);
            let angles = dihedral_angles(
                &self.gradients[t],
                self.radial[t],
                &self.cone_basis[t],
                lengths,
            );
            for (k, angle) in angles.into_iter().enumerate() {
                around[edges.site(t, k)] += angle;
            }
            // Relativity's kinetic supermetric couples the rates of the edges' squared lengths
            // across the tetrahedron's inverse metric.
            let inverse = self.metric(t, squared).inverse();
            let centred = &self.centred[t];
            let p: [[f64; 4]; 4] = core::array::from_fn(|i| {
                core::array::from_fn(|j| (centred[i] & inverse.of(centred[j])).s())
            });
            let quarter = volumes.site(t).s() / 4.0;
            for k in 0..6 {
                for l in 0..6 {
                    let (tk, hk, tl, hl) = (ends[k][0], ends[k][1], ends[l][0], ends[l][1]);
                    let mass = quarter * (p[tk][tl] * p[hk][hl] + p[tk][hl] * p[hk][tl]);
                    couplings.push((
                        edges.site(t, k),
                        edges.site(t, l),
                        amount(mass) * Scalar::slot(),
                    ));
                }
            }
        }
        let deficits = Field::from_fn(topology.len(1), |e| {
            Scalar::new(core::f64::consts::TAU - around[e])
        });
        // Schläfli's identity cancels the angles' derivatives against the cosmological volume
        // term: each deficit is weighted by the derivative of the arc with the squared chord.
        let slopes = deficits.zip_with(squared, |d, l| {
            amount(-d.s() / root(l.s() * (1.0 - l.s() / 4.0)))
        });
        let shape = (topology.len(1), topology.len(1));
        Dynamics {
            deficits,
            slopes,
            masses: SparseMap::from_triples(couplings, shape),
        }
    }

    /// The linearized Regge stiffness at the zero-deficit `rest` chords: the variation of the
    /// action's slopes with the squared lengths, where only the angles vary.
    pub fn stiffness(&self, rest: &Field<Scalar>) -> Response {
        let topology = &self.topology;
        let edges = topology.incidence(3, 1);
        let mut couplings = Vec::with_capacity(36 * topology.len(3));
        for t in 0..topology.len(3) {
            let changes = angle_changes(&self.gradients[t], self.cone(t, rest));
            let lengths = self.of_edges(t, rest);
            for (k, row) in changes.iter().enumerate() {
                let arc_slope = root(lengths[k] * (1.0 - lengths[k] / 4.0));
                for (l, change) in row.iter().enumerate() {
                    let cell = amount(change / arc_slope) * Scalar::slot();
                    couplings.push((edges.site(t, k), edges.site(t, l), cell));
                }
            }
        }
        SparseMap::from_triples(couplings, (topology.len(1), topology.len(1)))
    }
}

/// The squared chords of the edges of a triangulation with its vertices on the unit sphere.
pub fn squared_chords(topology: &Topology<4>, vertices: &Field<Point>) -> Field<Scalar> {
    let chords = &topology.d::<Scalar>(0) * vertices;
    chords.map(|c| Scalar::new(c.antinorm_squared()))
}

/// The mass-orthogonal projection onto the waves: it takes from a change of the squared lengths
/// the nearest change that vertex motions in the four-space generate.
pub struct WaveProjection {
    masses: Response,
    /// The change of each edge's squared length with its ends' motion.
    moves: SparseMap<Scalar<(Point,)>>,
    /// Its adjugate: the edges' amounts gathered at the vertices.
    gathers: SparseMap<Plane<(Amount,)>>,
    /// The largest coupling of the vertices' own operator, the scale of the settling share.
    pub scale: f64,
    factors: SparseLu<<Point as gax::Extensor>::Kind, f64, <Plane as gax::Extensor>::Kind>,
}

impl WaveProjection {
    pub fn new(masses: &Response, moves: SparseMap<Scalar<(Point,)>>) -> WaveProjection {
        let gathers = moves.adjugate();
        let reach: SparseMap<Metric> = gathers.compose(&masses.compose(&moves));
        let cells = reach.couplings();
        let scale = cells
            .map(|(_, _, cell)| cell.max_abs_diff(&gax::kind::zero()))
            .fold(0.0, larger);
        // The dual of a point is a plane: a share of it on every vertex settles the rigid
        // motions of the whole sphere.
        let settle = Point::slot().hodge() * (SETTLING * scale);
        let settled =
            &reach + &SparseMap::from_diagonal(&Field::from_fn(reach.shape().0, |_| settle));
        WaveProjection {
            masses: masses.clone(),
            factors: settled.factor().expect("the settled vertex operator"),
            moves,
            gathers,
            scale,
        }
    }

    /// `changes` less the changes that vertex motions generate.
    pub fn of(&self, changes: &Field<Scalar>) -> Field<Scalar> {
        let shares = self
            .factors
            .solve(&self.gathers.of(&self.masses.of(changes)));
        changes - &self.moves.of(&shares)
    }
}

/// The linear waves of a triangulated three-sphere on its rest chords: the stiffness and the
/// kinetic masses of the squared lengths, and the projection onto the waves.
pub struct Lattice {
    pub space: Space,
    pub rest: Field<Scalar>,
    pub stiffness: Response,
    pub masses: Response,
    pub onto_waves: WaveProjection,
    inertia: SparseLu<<Scalar as gax::Extensor>::Kind, f64, <Amount as gax::Extensor>::Kind>,
}

/// numga's `gravitational_waves`.
pub fn gravitational_waves(topology: &Topology<4>, vertices: &Field<Point>) -> Lattice {
    let space = Space::new(topology, vertices);
    let d = topology.d::<Scalar>(0);
    let chords = &d * vertices;
    let rest = chords.map(|c| Scalar::new(c.antinorm_squared()));
    let masses = space.dynamics(&rest).masses;
    let stiffness = space.stiffness(&rest);
    // A squared chord changes by twice the chord's inner product with its ends' motions.
    let moves = SparseMap::from_triples(
        d.couplings().map(|(e, v, sign)| {
            (
                e,
                v,
                chords.site(e).metric(Point::slot()) * (2.0 * sign.s()),
            )
        }),
        d.shape(),
    );
    Lattice {
        onto_waves: WaveProjection::new(&masses, moves),
        inertia: masses.factor().expect("the kinetic masses"),
        space,
        rest,
        stiffness,
        masses,
    }
}

impl Lattice {
    /// The projected restoring rate of the squared lengths' changes.
    pub fn restoring(&self, changes: &Field<Scalar>) -> Field<Scalar> {
        self.onto_waves
            .of(&self.inertia.solve(&self.stiffness.of(changes)))
    }

    /// `n_levels` projected leapfrog steps from `changes` and their `rates`: at each level the
    /// changes of the squared lengths and the rates at the same instant.
    pub fn waves_stepped(
        &self,
        changes: &Field<Scalar>,
        rates: &Field<Scalar>,
        step: f64,
        n_levels: usize,
    ) -> Vec<(Field<Scalar>, Field<Scalar>)> {
        let mut changes = changes.clone();
        let mut restoring = self.restoring(&changes);
        let mut prior = rates + &restoring.scaled(step / 2.0);
        let mut levels = Vec::with_capacity(n_levels);
        for _ in 0..n_levels {
            let next = &prior - &restoring.scaled(step);
            levels.push((changes.clone(), (&prior + &next).scaled(0.5)));
            changes = &changes + &next.scaled(step);
            prior = next;
            restoring = self.restoring(&changes);
        }
        levels
    }

    /// The sum over the edges of a change's pairing with a response to another.
    pub fn pairing(&self, changes: &Field<Scalar>, response: &Field<Amount>) -> f64 {
        let pairs = changes.iter().zip(response.iter());
        pairs.map(|(c, r)| (c & r).s()).sum()
    }
}
