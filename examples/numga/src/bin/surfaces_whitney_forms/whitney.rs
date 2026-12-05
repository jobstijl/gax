//! The math: barycentric hats and Whitney forms on a triangle of the plane (VGA2D) and on a
//! tetrahedron of projective space (PGA3D), the Whitney maps of a triangle mesh, exact midpoint
//! quadrature of a material's conductance, and steady conduction. No drawing.
//!
//! Points are antivectors, intrinsic (numga's `Point-`): in the plane the Hodge duals of
//! vectors, in space PGA3D's points of weight one. A triangle's patch is the join of two of its
//! sides, and a corner's hat gradient is the side facing it over twice the patch: a vector,
//! extrinsic (numga's `Plane+`), which pairs with a step by the join. In space a simplex's form
//! is the join of the corners off it, over that join's join with the simplex: a plane, a line
//! or a point, which a point reads by the join.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;
use gax::{pga3d, vga2d};

use crate::simplicial::parity;
use gax::mesh::corners as local_corners;

/// A scalar (numga's `Scalar+`).
pub type Scalar = vga2d::Scalar;
/// A vector, a hat gradient or an edge form (numga's `Plane+`).
pub type Plane = vga2d::Vector;
/// A bivector, a face form (numga's `Bivector+`).
pub type Bivector = vga2d::Bivector;
/// A point or a step of the plane, the dual of its vector (numga's `Point-`).
pub type Point = vga2d::intrinsic::Vector;
/// A triangle's patch, the join of two sides (numga's `Patch-`).
pub type Patch = vga2d::intrinsic::Scalar;
/// What a conductance gives a potential: an amount, a quantity per area (numga's `Amount-`).
/// A material: a gradient to the current it drives (numga's `Point- <- Plane+`).
pub type Conductivity = vga2d::intrinsic::Vector<(Plane,)>;
/// A map from a scalar to a plane, the cell of a gradient or a Whitney map.
pub type PlaneMap = vga2d::Vector<(Scalar,)>;
/// The cell of a curl or a Whitney 2-map.
pub type BivectorMap = vga2d::Bivector<(Scalar,)>;
/// The cell of a conductance, from potentials to amounts (numga's `Amount- <- Scalar+`).
pub type AmountMap = vga2d::intrinsic::Pseudoscalar<(Scalar,)>;

/// The point at `(x, y)`: the Hodge dual of its vector (numga's `x * mv.x.dual() + ...`).
pub fn point(x: f64, y: f64) -> Point {
    Plane::new(x, y).hodge()
}

/// A point's coordinates, read by joining it with the slices across `x` and `y`.
pub fn coordinates(p: Point) -> [f64; 2] {
    [
        (Plane::new(1.0, 0.0) & p).s(),
        (Plane::new(0.0, 1.0) & p).s(),
    ]
}

/// `complements(n, m)`: the corners each `m`-simplex of an `n`-simplex leaves out, in the order
/// of `corners(n, m)`, run so that the `m`-simplex followed by them runs the `n`-simplex's own
/// sense: facing each corner, its facet, outward; across each edge of a tetrahedron, the
/// opposite edge.
pub fn complements(n: usize, m: usize) -> Vec<Vec<usize>> {
    local_corners(n, m)
        .into_iter()
        .map(|simplex| {
            let left: Vec<usize> = (0..=n).filter(|c| !simplex.contains(c)).collect();
            let sense = parity(&[simplex, left.clone()].concat());
            if sense > 0 {
                left
            } else {
                left.into_iter().rev().collect()
            }
        })
        .collect()
}

/// The sides of a triangle facing each corner, counter-clockwise: from the corner after it to
/// the one after that (numga's `triangle.boundary[2, 1] * (triangle.d[0] * corners)`).
pub fn sides(corners: [Point; 3]) -> [Point; 3] {
    [0, 1, 2].map(|k| corners[(k + 2) % 3] - corners[(k + 1) % 3])
}

/// A triangle's patch: half the join of two of its sides, positive counter-clockwise.
pub fn patch(sides: [Point; 3]) -> Patch {
    (sides[0] & sides[1]) * 0.5
}

/// The barycentric hats at each point and the constant corner gradients: each opposite side
/// over twice the patch is the gradient that falls by one from its corner to that side.
pub fn barycentric_hats(corners: [Point; 3], points: &[Point]) -> (Vec<[Scalar; 3]>, [Plane; 3]) {
    let sides = sides(corners);
    let twice = (patch(sides) * 2.0).inverse();
    let gradients = sides.map(|s| s * twice);
    let hats = points
        .iter()
        .map(|&p| [0, 1, 2].map(|k| Scalar::new(1.0) + (gradients[k] & (p - corners[k]))))
        .collect();
    (hats, gradients)
}

/// The three edge Whitney 1-forms at each point, each circulating around the corner its edge
/// faces: the step from that corner over twice the patch. Along the two sides at the corner the
/// step runs along the side; along the opposite side its join with the side is twice the patch.
pub fn edge_whitney_forms(corners: [Point; 3], points: &[Point]) -> Vec<[Plane; 3]> {
    let twice = (patch(sides(corners)) * 2.0).inverse();
    points
        .iter()
        .map(|&p| corners.map(|c| (p - c) * twice))
        .collect()
}

/// A point of space, of weight one (numga's `SpacePoint`, PGA3D's `Point-`).
pub type SpacePoint = pga3d::Point;
/// A plane of space: a vertex's 0-form, and an edge's 1-form at a point.
#[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
pub type SpacePlane = pga3d::Plane;
/// A line of space: an edge's 1-form, and a face's 2-form at a point.
pub type SpaceLine = pga3d::Line;
/// A face's 2-form: the corner across it, scaled; a point, extrinsic.
#[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
pub type SpaceCorner = pga3d::extrinsic::Point;
/// The join of an edge's two corners.
pub type EdgeSpan = pga3d::intrinsic::Line;
/// The join of a face's three corners.
#[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
pub type FaceSpan = pga3d::intrinsic::Plane;

/// The point of space at `(x, y, z)`.
pub fn space_point(x: f64, y: f64, z: f64) -> SpacePoint {
    SpacePoint::xyz(x, y, z)
}

/// A tetrahedron of a solid mesh: its corners, in its own order. Its Whitney forms are numga's
/// `tetrahedral_forms`: for a vertex, an edge or a face, the join of the corners off it over
/// that join's join with the simplex's own corners. So a vertex's 0-form is the plane of the
/// face across it, an edge's 1-form the line of the edge across it and a face's 2-form the
/// corner across it, each scaled to read one on its own simplex, and a point reads a form by
/// the join: its barycentric weight, the plane through it and the edge across, the line
/// through it and the corner across. (The order the corners off a simplex are joined in turns
/// numerator and denominator alike.)
pub struct Tetrahedron {
    pub corners: [SpacePoint; 4],
}

/// The tetrahedron `top` of a solid mesh.
pub fn tetrahedron(mesh: &Topology<4>, vertices: &Field<SpacePoint>, top: usize) -> Tetrahedron {
    let at_corners = mesh.incidence(3, 0);
    Tetrahedron {
        corners: core::array::from_fn(|k| at_corners.pick(k, vertices).site(top)),
    }
}

impl Tetrahedron {
    /// The join of each edge's two corners, in the order of `corners(3, 1)`.
    pub fn edge_spans(&self) -> [EdgeSpan; 6] {
        let ends = local_corners(3, 1);
        core::array::from_fn(|e| self.corners[ends[e][0]] & self.corners[ends[e][1]])
    }

    /// The join of each face's three corners, in the order of `corners(3, 2)`: the face facing
    /// each corner.
    #[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
    pub fn face_spans(&self) -> [FaceSpan; 4] {
        let around = local_corners(3, 2);
        core::array::from_fn(|f| {
            let [a, b, c] = [0, 1, 2].map(|i| self.corners[around[f][i]]);
            a & b & c
        })
    }

    /// The four vertex 0-forms: each the plane of the face across its corner, which reads one
    /// at the corner; at a point, the corner's barycentric weight.
    #[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
    pub fn vertex_forms(&self) -> [SpacePlane; 4] {
        let across = complements(3, 0);
        core::array::from_fn(|k| {
            let [a, b, c] = [0, 1, 2].map(|i| self.corners[across[k][i]]);
            let off = a & b & c;
            off * (off & self.corners[k]).inverse()
        })
    }

    /// The six edge 1-forms, in the order of `corners(3, 1)`: each the line of the edge across
    /// its edge, which reads one on the edge's span; at a point, the plane through the point
    /// and the edge across.
    pub fn edge_forms(&self) -> [SpaceLine; 6] {
        let (across, spans) = (complements(3, 1), self.edge_spans());
        core::array::from_fn(|e| {
            let off = self.corners[across[e][0]] & self.corners[across[e][1]];
            off * (off & spans[e]).inverse()
        })
    }

    /// The four face 2-forms, of the face facing each corner (the order of `corners(3, 2)`):
    /// each that corner, which reads one on the face's span; at a point, the line through the
    /// point and the corner.
    #[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
    pub fn face_forms(&self) -> [SpaceCorner; 4] {
        let spans = self.face_spans();
        core::array::from_fn(|k| self.corners[k] * (self.corners[k] & spans[k]).inverse())
    }

    /// The volume pairing of each edge's Whitney 1-form with each edge's curl, made symmetric:
    /// it links only opposite edges, the same for every tetrahedron of the same sense. An
    /// edge's form is linear across the tetrahedron and its curl, twice the form, constant, so
    /// the form at the centroid integrates their wedge over the tetrahedron exactly.
    #[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
    pub fn helicity(&self) -> [[pga3d::Scalar; 6]; 6] {
        let forms = self.edge_forms();
        let centroid = SpacePoint::centroid(self.corners);
        let at_centroid = forms.map(|form| form & centroid);
        let curls = forms.map(|form| form * 2.0);
        let [a, b, c] = [1, 2, 3].map(|k| self.corners[k] - self.corners[0]);
        let volume = (a & b & c) * (1.0 / 6.0);
        core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                (((at_centroid[i] ^ curls[j]) + (at_centroid[j] ^ curls[i])) * 0.5) & volume
            })
        })
    }

    /// numga's `tetrahedral_edge_pages`: for each edge, the triangles spanned by the edge
    /// across it and each of `pages` evenly spaced points of the edge (the edge across's tail,
    /// the point, its head). The edge's form at a point is the plane through the point and the
    /// edge across, so every page is a level surface of the form.
    pub fn edge_pages(&self, pages: usize) -> [Vec<[SpacePoint; 3]>; 6] {
        let (ends, across) = (local_corners(3, 1), complements(3, 1));
        core::array::from_fn(|e| {
            let [tail, head] = [0, 1].map(|i| self.corners[ends[e][i]]);
            let [opposite_tail, opposite_head] = [0, 1].map(|i| self.corners[across[e][i]]);
            (1..=pages)
                .map(|k| {
                    let at = tail.lerp(head, k as f64 / (pages + 1) as f64);
                    [opposite_tail, at, opposite_head]
                })
                .collect()
        })
    }

    /// numga's `tetrahedral_face_lines`: from each corner, the segments to the points of the
    /// face across it at the given barycentric weights. A face's form at a point is the line
    /// through the point and the corner across, so the segments are its field lines, and
    /// through the middles of equal parts of the face they carry equal shares of its flux.
    pub fn face_lines(&self, weights: &[[f64; 3]]) -> [Vec<[SpacePoint; 2]>; 4] {
        let across = complements(3, 0);
        core::array::from_fn(|k| {
            let [a, b, c] = [0, 1, 2].map(|i| self.corners[across[k][i]]);
            weights
                .iter()
                .map(|w| [self.corners[k], a * w[0] + b * w[1] + c * w[2]])
                .collect()
        })
    }
}

/// The topological derivatives and the Whitney maps of a triangle mesh of the plane.
#[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
pub struct Operators {
    pub mesh: Topology<3>,
    pub vertices: Field<Point>,
    pub d0: SparseMap<Scalar>,
    pub d1: SparseMap<Scalar>,
    /// Each face's corners.
    pub corners: [Field<Point>; 3],
    pub patches: Field<Patch>,
    pub areas: Field<Scalar>,
    /// The constant corner gradients on each face.
    pub corner_gradients: [Field<Plane>; 3],
    /// Vertex potentials to piecewise-constant face gradients, assembled by corner, no metric.
    pub gradient: SparseMap<PlaneMap>,
    /// Edge cochains to their Whitney 1-forms at the face centroids.
    pub whitney1: SparseMap<PlaneMap>,
    /// Edge cochains to the derivatives of their Whitney 1-forms.
    pub curl: SparseMap<BivectorMap>,
    /// Face cochains to their constant Whitney 2-forms.
    pub whitney2: SparseMap<BivectorMap>,
    /// Edge cochains to their Whitney 1-forms at the midpoint of each side, the side facing each
    /// corner.
    pub midpoint_whitney1: [SparseMap<PlaneMap>; 3],
}

impl Operators {
    pub fn new(mesh: &Topology<3>, vertices: &Field<Point>) -> Self {
        let (d0, d1) = (mesh.d::<Scalar>(0), mesh.d::<Scalar>(1));
        let edges = &d0 * vertices;
        let at_corners = mesh.incidence(2, 0);
        let corners: [Field<Point>; 3] = core::array::from_fn(|k| at_corners.pick(k, vertices));
        let facing = mesh.facets(2);
        let sides: [Field<Point>; 3] = core::array::from_fn(|k| facing.read(k, &edges));
        let patches = sides[0].zip_with(&sides[1], |a, b| (a & b) * 0.5);
        let areas = patches.map(|p| Scalar::new(p.s().abs()));

        // Each corner hat's gradient is constant across its face; assembling by corner maps
        // vertex potentials to piecewise-constant face gradients without any metric.
        let twice = patches.map(|p| (p * 2.0).inverse());
        let corner_gradients: [Field<Plane>; 3] =
            core::array::from_fn(|k| sides[k].zip_with(&twice, |s, t| s * t));
        let slot = Scalar::slot();
        let gradient = at_corners.assemble(|f, k| corner_gradients[k].site(f) * slot);

        // At each centroid the three hats are a third, so an edge's 1-form is a third of the
        // difference of its ends' gradients.
        let ends = local_corners(2, 1);
        let own = mesh.oriented(2, 1);
        let centroid_form = |f: usize, k: usize| {
            let (tail, head) = (ends[k][0], ends[k][1]);
            (corner_gradients[head].site(f) - corner_gradients[tail].site(f)) * (1.0 / 3.0)
        };
        let whitney1 = own.assemble(|f, k| centroid_form(f, k) * slot);

        // The derivative of each edge's 1-form is twice the wedge of its ends' gradients: the
        // constant 2-form of unit integral over the face, times the edge's share of it.
        let curl = own.assemble(|f, k| {
            let (tail, head) = (ends[k][0], ends[k][1]);
            (corner_gradients[tail].site(f) ^ corner_gradients[head].site(f)) * 2.0 * slot
        });
        let unit = Bivector::new(1.0);
        let whitney2 =
            SparseMap::from_diagonal(&patches.map(|p| unit * (unit & p).inverse() * slot));

        // The linear 1-forms at the three side midpoints integrate quadratic products over each
        // triangle exactly.
        let midpoint_whitney1 = core::array::from_fn(|q| {
            let middle = |f: usize| {
                let (a, b) = (corners[(q + 1) % 3].site(f), corners[(q + 2) % 3].site(f));
                (a + b) * 0.5
            };
            facing.assemble(|f, k| ((middle(f) - corners[k].site(f)) * twice.site(f)) * slot)
        });
        Operators {
            mesh: mesh.clone(),
            vertices: vertices.clone(),
            d0,
            d1,
            corners,
            patches,
            areas,
            corner_gradients,
            gradient,
            whitney1,
            curl,
            whitney2,
            midpoint_whitney1,
        }
    }

    /// The edges' Whitney 1-forms at a point of every face (`at`, one per face): the forms of
    /// the side facing each corner, each the step from that corner over twice the patch, signed
    /// as the face runs along the stored edge.
    pub fn whitney1_at(&self, at: &Field<Point>) -> SparseMap<PlaneMap> {
        let twice = self.patches.map(|p| (p * 2.0).inverse());
        self.mesh.facets(2).assemble(|f, k| {
            ((at.site(f) - self.corners[k].site(f)) * twice.site(f)) * Scalar::slot()
        })
    }

    /// `M <- M` maps on faces from a material map on each face.
    fn on_faces<
        C: gax::Extensor<Slots = (Plane,), Coef = f64> + core::ops::Mul<f64, Output = C>,
    >(
        &self,
        material: C,
        weights: &Field<Scalar>,
    ) -> SparseMap<C> {
        SparseMap::from_diagonal(&weights.map(|w| material * w.s()))
    }

    /// The 1-form conductance on edges, integrated exactly over each triangle from its three
    /// side midpoints: each carries a third of the area, and the material pulled back through
    /// the midpoint Whitney maps, summed over the three, is exact for quadratics.
    #[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
    pub fn edge_conductance(&self, conductivity: Conductivity) -> SparseMap<AmountMap> {
        let thirds = self.areas.map(|a| a * (1.0 / 3.0));
        let weights = self.on_faces(conductivity, &thirds);
        let shares = self
            .midpoint_whitney1
            .iter()
            .map(|w| w.adjugate().compose(&weights.compose(w)));
        shares.reduce(|a, b| &a + &b).expect("three midpoints")
    }

    /// The vertex conductance: the area-weighted material pulled back through the face
    /// gradient by its adjugate.
    pub fn conductance(&self, conductivity: Conductivity) -> SparseMap<AmountMap> {
        let weights = self.on_faces(conductivity, &self.areas);
        self.gradient
            .adjugate()
            .compose(&weights.compose(&self.gradient))
    }

    /// Steady conduction with the `electrodes` held at the `prescribed` potential (zero
    /// elsewhere), numga's `steady_conduction`: the potential and the current on each face.
    pub fn conduction(
        &self,
        conductivity: Conductivity,
        electrodes: &[usize],
        prescribed: &Field<Scalar>,
    ) -> (Field<Scalar>, Field<Point>) {
        let n = self.vertices.len();
        let conductance = self.conductance(conductivity);
        let free_vertices: Vec<usize> = (0..n).filter(|v| !electrodes.contains(v)).collect();
        let free =
            (&SparseMap::<Scalar>::selection(&free_vertices, n) * Scalar::slot()).transpose();
        let rhs = -&free.adjugate().of(&conductance.of(prescribed));
        let system = free.adjugate().compose(&conductance.compose(&free));
        let potential = prescribed + &free.of(&system.solve(&rhs));
        let current = self.gradient.of(&potential).map(|g| -conductivity.of(g));
        (potential, current)
    }
}

/// The unit isotropic conductivity: a gradient to the current along it (numga's
/// `Plane.dual()`).
#[cfg_attr(not(test), allow(dead_code))] // numga's core, checked by the tests
pub fn isotropic() -> Conductivity {
    Plane::slot().hodge()
}

/// A conductivity with the principal values along a unit direction and across it: the sum of
/// the dyads of the two directions, each times its value.
pub fn anisotropic(fibre: Point, along: f64, across: f64) -> Conductivity {
    let quarter_turn = (Bivector::new(-core::f64::consts::FRAC_PI_4)).exp();
    let directions = [fibre, quarter_turn >> fibre];
    let dyad = |d: Point, k: f64| d * (Plane::slot() & d) * k;
    dyad(directions[0], along) + dyad(directions[1], across)
}
