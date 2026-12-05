//! numga's stock shapes at its head (`examples/util/shapes.py`): a topology from gax's
//! constructors (`gax::mesh::Topology::{grid, torus, rings, cone, product}`, which number
//! vertices and simplices as numga's `Simplicial` does) and its vertices, placed as numga places
//! them. A port on one of these has the oracle's mesh vertex for vertex and simplex for simplex,
//! so its numbers per vertex, edge or face compare with a fixture entry by entry
//! (`fixtures/numga_shapes.txt`, written by `docs/research/experiments/numga_shapes.py`).
//!
//! The vertices are vectors of the shape's own space, the plane (`vga2d`) or space (`vga3d`):
//! the port places them in its algebra (`vertices.map(Point::from)`), as numga's examples place
//! `coordinates`.
//!
//! Shapes whose simplices come out of scipy (`delaunay`, `convex_boundary`, the Delaunay
//! disks, the polytopes) cannot be had by construction and stay where they are
//! (`crate::mesh`, `shared/simplicial.rs`, `shared/surfaces_hull.rs`), with the port's own
//! order of faces. The sphere's icosahedron is one of them: its vertices and faces are listed
//! here as the oracle printed them.

use crate::measure::GOLDEN;
use gax::field::Field;
use gax::mesh::Topology;
use gax::{vga2d, vga3d};

/// A vector of the plane.
type Vector2 = vga2d::Vector;
/// A vector of space.
type Vector3 = vga3d::Vector;

/// The top simplices of a topology, as arrays.
fn tops<const N: usize>(t: &Topology<N>) -> Vec<[usize; N]> {
    let tops = t.simplices(N - 1);
    tops.map(|s| core::array::from_fn(|i| s[i])).collect()
}

/// The simplices with each one of measure `volume ≤ 0` turned over, its first two vertices
/// swapped (numga's `shapes.outward`): every simplex positive, where none is flat.
fn positive<const N: usize>(
    vertices: usize,
    mut tops: Vec<[usize; N]>,
    volume: impl Fn(&[usize; N]) -> f64,
) -> Topology<N> {
    for top in &mut tops {
        if volume(top) <= 0.0 {
            top.swap(0, 1);
        }
    }
    Topology::new(vertices, &tops).expect("the same simplices")
}

/// Triangles of the plane wound counter-clockwise.
fn positive2(tops: Vec<[usize; 3]>, v: &Field<Vector2>) -> Topology<3> {
    let at = |i: usize| v.site(i);
    positive(v.len(), tops, |&[a, b, c]| {
        ((at(b) - at(a)) ^ (at(c) - at(a))).e12()
    })
}

/// Tetrahedra of space of positive volume.
fn positive3(tops: Vec<[usize; 4]>, v: &Field<Vector3>) -> Topology<4> {
    let at = |i: usize| v.site(i);
    positive(v.len(), tops, |&[a, b, c, d]| {
        ((at(b) - at(a)) ^ (at(c) - at(a)) ^ (at(d) - at(a))).e123()
    })
}

/// A rectangle of triangles on the product of two axes (numga's `shapes.box` of two axes): the
/// vertex at `(axes[0][i], axes[1][j])` is `i · axes[1].len() + j`, the triangles are
/// [`Topology::grid`]'s, each wound counter-clockwise (an axis that decreases turns the grid's
/// over, and they are turned back).
///
/// # Panics
/// If an axis has fewer than two values.
#[must_use]
pub fn box2(axes: [&[f64]; 2]) -> (Topology<3>, Field<Vector2>) {
    let [xs, ys] = axes;
    let vertices: Field<Vector2> = xs
        .iter()
        .flat_map(|&x| ys.iter().map(move |&y| Vector2::new(x, y)))
        .collect();
    let grid = Topology::<3>::grid([xs.len(), ys.len()]);
    (positive2(tops(&grid), &vertices), vertices)
}

/// A box of tetrahedra on the product of three axes (numga's `shapes.box` of three axes): the
/// vertex at `(axes[0][i], axes[1][j], axes[2][k])` is `(i · axes[1].len() + j) · axes[2].len()
/// + k`, the tetrahedra are [`Topology::grid`]'s, six to a cell, each of positive volume.
///
/// # Panics
/// If an axis has fewer than two values.
#[must_use]
pub fn box3(axes: [&[f64]; 3]) -> (Topology<4>, Field<Vector3>) {
    let [xs, ys, zs] = axes;
    let vertices: Field<Vector3> = xs
        .iter()
        .flat_map(|&x| {
            ys.iter()
                .flat_map(move |&y| zs.iter().map(move |&z| Vector3::new(x, y, z)))
        })
        .collect();
    let grid = Topology::<4>::grid([xs.len(), ys.len(), zs.len()]);
    (positive3(tops(&grid), &vertices), vertices)
}

/// A flat disk of the radius (numga's `shapes.disk`): a centre vertex and `rings` evenly spaced
/// rings of `sectors` vertices around it, counter-clockwise from the `x` axis, with the
/// triangles of [`Topology::rings`]. (`crate::mesh::Mesh::disk` is the same disk as a mesh of
/// space.)
///
/// # Panics
/// If there is no ring, or fewer than three sectors.
#[must_use]
pub fn disk(radius: f64, rings: usize, sectors: usize) -> (Topology<3>, Field<Vector2>) {
    let spokes: Vec<Vector2> = (0..sectors)
        .map(|s| Vector2::from_angle(core::f64::consts::TAU * s as f64 / sectors as f64))
        .collect();
    let ring_radius = |r: usize| radius * (r + 1) as f64 / rings as f64;
    let around = (0..rings).flat_map(|r| spokes.iter().map(move |&d| d * ring_radius(r)));
    let vertices = core::iter::once(Vector2::new(0.0, 0.0))
        .chain(around)
        .collect();
    (Topology::rings(rings, sectors), vertices)
}

/// The vertices of a torus about the `z` axis: a circle of radius `minor` in the `xz` plane,
/// `major` from the axis, turned about it; vertex `u · minor_count + v` at the `u`-th turn about
/// the axis and the `v`-th about the tube.
#[must_use]
pub fn torus_vertices(
    major: f64,
    minor: f64,
    major_count: usize,
    minor_count: usize,
) -> Field<Vector3> {
    use vga3d::Bivector;
    let turn = |plane: Bivector, share: f64| (plane * (-core::f64::consts::PI * share)).exp();
    let (xz, xy) = (Bivector::new(0.0, -1.0, 0.0), Bivector::new(0.0, 0.0, 1.0));
    let x = Vector3::new(1.0, 0.0, 0.0);
    let tube: Vec<Vector3> = (0..minor_count)
        .map(|v| x * major + (turn(xz, v as f64 / minor_count as f64) >> (x * minor)))
        .collect();
    (0..major_count)
        .flat_map(|u| {
            let around = turn(xy, u as f64 / major_count as f64);
            tube.iter().map(move |&p| around >> p)
        })
        .collect()
}

/// A closed torus about the `z` axis (numga's `shapes.torus`): the vertices of
/// [`torus_vertices`] with the triangles of [`Topology::torus`]`([major_count, minor_count])`,
/// the staircase product of the two loops, wound outward. (`shared/simplicial.rs::torus` has the
/// same vertices with the faces in the order of numga's pin, for the port of
/// `surfaces/connections`, whose numbers were taken on that order.)
///
/// # Panics
/// If either count is below three.
#[must_use]
pub fn torus(
    major: f64,
    minor: f64,
    major_count: usize,
    minor_count: usize,
) -> (Topology<3>, Field<Vector3>) {
    let vertices = torus_vertices(major, minor, major_count, minor_count);
    (Topology::<3>::torus([major_count, minor_count]), vertices)
}

/// A flat torus on a triangular lattice of side one (numga's `shapes.flat_torus`).
#[derive(Clone, Debug)]
pub struct FlatTorus {
    /// [`Topology::torus`]`([rings, sites])`.
    pub topology: Topology<3>,
    /// The vertices on a rhombus of the plane: vertex `r · sites + s` at `r` steps along `x`
    /// and `s` steps along the direction a third of a turn from it.
    pub vertices: Field<Vector2>,
    /// The step along each edge, from its lower vertex to its higher, unwrapped: the least of
    /// those that differ by whole periods, where the vertices' difference across a seam is a
    /// period off. All have length one but `sites` of them: [`Topology::product`] cuts a cell
    /// along the diagonal from its lower-numbered ring to its higher, and in the cells from the
    /// last ring back to the first that is the long diagonal, of length `√3` (so it is at
    /// numga's head, whose docstring says unit edges).
    pub steps: Field<Vector2>,
    /// The two periods of the lattice: `rings` steps along the first direction, `sites` along
    /// the second.
    pub periods: [Vector2; 2],
}

/// A flat torus of `rings` by `sites` vertices, a triangular lattice of unit edges wrapped both
/// ways (numga's `shapes.flat_torus`).
///
/// # Panics
/// If either count is below three.
#[must_use]
pub fn flat_torus(rings: usize, sites: usize) -> FlatTorus {
    let along = Vector2::new(1.0, 0.0);
    let around = Vector2::from_angle(core::f64::consts::TAU / 3.0);
    let topology = Topology::<3>::torus([rings, sites]);
    let place = |v: usize| (v / sites, v % sites);
    let vertices = Field::from_fn(rings * sites, |v| {
        let (r, s) = place(v);
        along * r as f64 + around * s as f64
    });
    // The step of least size among those that differ by whole periods: −1, 0 or 1 each way.
    let least = |from: usize, to: usize, n: usize| {
        (to as i64 - from as i64 + 1).rem_euclid(n as i64) as f64 - 1.0
    };
    let steps = topology
        .simplices(1)
        .map(|e| {
            let ((r0, s0), (r1, s1)) = (place(e[0]), place(e[1]));
            along * least(r0, r1, rings) + around * least(s0, s1, sites)
        })
        .collect();
    FlatTorus {
        topology,
        vertices,
        steps,
        periods: [along * rings as f64, around * sites as f64],
    }
}

/// The icosahedron numga's head starts its sphere from, `shapes.icosahedron()`: the orbit of a
/// point under the mirrors of the Coxeter group `(3, 5)`, and the faces scipy's `ConvexHull`
/// (Qhull) gives it, wound outward. Neither order can be had by construction, so both are
/// listed as the oracle printed them (`sphere_0` of `fixtures/numga_shapes.txt`, written by
/// `docs/research/experiments/numga_shapes.py`); each corner is scaled onto the unit sphere.
const ICOSAHEDRON: ([[f64; 3]; 12], [[usize; 3]; 20]) = (
    [
        [1.0, 0.0, GOLDEN],
        [-1.0, 0.0, GOLDEN],
        [0.0, GOLDEN, 1.0],
        [0.0, -GOLDEN, 1.0],
        [GOLDEN, 1.0, 0.0],
        [-GOLDEN, 1.0, 0.0],
        [GOLDEN, -1.0, 0.0],
        [-GOLDEN, -1.0, 0.0],
        [0.0, GOLDEN, -1.0],
        [0.0, -GOLDEN, -1.0],
        [1.0, 0.0, -GOLDEN],
        [-1.0, 0.0, -GOLDEN],
    ],
    [
        [2, 0, 4],
        [0, 6, 4],
        [10, 6, 9],
        [6, 10, 4],
        [10, 8, 4],
        [8, 2, 4],
        [2, 8, 5],
        [1, 2, 5],
        [7, 1, 5],
        [2, 1, 0],
        [11, 10, 9],
        [11, 7, 5],
        [7, 11, 9],
        [11, 8, 10],
        [8, 11, 5],
        [6, 3, 9],
        [3, 7, 9],
        [3, 6, 0],
        [3, 1, 7],
        [1, 3, 0],
    ],
);

/// The unit sphere as numga's head builds it (`shapes.sphere`): its icosahedron, each face
/// split in four at the midpoints of its edges `levels` times
/// ([`split_faces`](crate::shared::simplicial::split_faces): the new vertices after the old,
/// edge by edge), every vertex pushed out onto the sphere after each split, wound outward.
/// (`shared/simplicial.rs::icosphere` and `shared/surfaces_sphere.rs::icosphere` are the
/// spheres of numga's pin, on another icosahedron, for the ports whose numbers were taken on
/// them.)
#[must_use]
pub fn sphere(levels: usize) -> (Topology<3>, Field<Vector3>) {
    use crate::shared::simplicial::split_faces;
    let (corners, faces) = ICOSAHEDRON;
    let mut vertices: Field<Vector3> = corners
        .iter()
        .map(|&[x, y, z]| Vector3::new(x, y, z).normalized())
        .collect();
    let mut t = Topology::new(vertices.len(), &faces).expect("the icosahedron");
    for _ in 0..levels {
        let midpoints = t
            .simplices(1)
            .map(|e| (vertices.site(e[0]) + vertices.site(e[1])) * 0.5);
        vertices = vertices
            .iter()
            .chain(midpoints)
            .map(|v| v.normalized())
            .collect();
        t = Topology::new(vertices.len(), &split_faces(&t)).expect("the split faces");
    }
    (t, vertices)
}

/// The unit ball of tetrahedra (numga's `shapes.ball`): `layers` concentric copies of
/// [`sphere`]`(levels)` at evenly spaced radii up to one, the innermost coned to the centre
/// and each next one joined to the one inside it by prisms
/// ([`Topology::cone`], [`Topology::product`]). Vertex 0 is the centre, and vertex
/// `1 + v · layers + l` is the sphere's vertex `v` on shell `l`, counted outward. The
/// tetrahedra: the cone's, face by face of the sphere, then the shells', face by face and
/// within a face shell by shell, three to a prism; each of positive volume.
///
/// # Panics
/// If there is no layer.
#[must_use]
pub fn ball(levels: usize, layers: usize) -> (Topology<4>, Field<Vector3>) {
    assert!(layers >= 1, "a ball has a shell");
    let (shell, points) = sphere(levels);
    let on_shell = |l: usize| (l + 1) as f64 / layers as f64;
    let shells = points
        .iter()
        .flat_map(|p| (0..layers).map(move |l| p * on_shell(l)));
    let vertices: Field<Vector3> = core::iter::once(Vector3::new(0.0, 0.0, 0.0))
        .chain(shells)
        .collect();
    // The cone's apex, numbered after the sphere's vertices, is the centre; its other vertices
    // are on the innermost shell.
    let apex = shell.len(0);
    let innermost = |v: usize| if v == apex { 0 } else { 1 + v * layers };
    let cone = tops(&shell.cone()).into_iter().map(|t| t.map(innermost));
    let prisms = tops(&shell.product(&Topology::chains(&[layers])));
    let all = cone.chain(prisms.into_iter().map(|t| t.map(|v| v + 1)));
    (positive3(all.collect(), &vertices), vertices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::larger;
    use gax::ApproxEq;
    use std::collections::BTreeMap;

    /// numga's shapes (`fixtures/numga_shapes.txt`): per case and key, a list of numbers.
    struct Numga(BTreeMap<(String, String), Vec<f64>>);

    impl Numga {
        fn read() -> Self {
            let text = include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/numga_shapes.txt"
            ));
            let entries = text.lines().filter(|l| !l.starts_with('#')).map(|l| {
                let mut words = l.split(' ');
                let key = (words.next().unwrap().into(), words.next().unwrap().into());
                (key, words.map(|w| w.parse().unwrap()).collect())
            });
            Numga(entries.collect())
        }

        fn get(&self, case: &str, key: &str) -> &[f64] {
            let list = self.0.get(&(case.into(), key.into()));
            list.unwrap_or_else(|| panic!("{case} has no {key}"))
        }

        /// The case's top simplices are these, entry by entry.
        fn simplices<const N: usize>(&self, case: &str, t: &Topology<N>) {
            let ours: Vec<f64> = t.simplices(N - 1).flatten().map(|&v| v as f64).collect();
            assert_eq!(ours, self.get(case, "simplices"), "{case}: the simplices");
        }

        /// The case's vectors of the plane under `key` are these, within `1e-12` of the
        /// largest coordinate.
        fn plane(&self, case: &str, key: &str, ours: &[Vector2]) {
            let theirs = self.get(case, key);
            let scale = theirs.iter().fold(0.0f64, |m, x| larger(m, x.abs()));
            assert_eq!(theirs.len(), 2 * ours.len(), "{case}: the count of {key}");
            for (i, (v, &[x, y])) in ours.iter().zip(theirs.as_chunks::<2>().0).enumerate() {
                let theirs = Vector2::new(x, y);
                assert!(v.abs_diff_eq(&theirs, 1e-12 * scale), "{case}: {key} {i}");
            }
        }

        /// The case's vertices in space are these, within `1e-12` of the largest coordinate.
        fn space(&self, case: &str, ours: &Field<Vector3>) {
            let theirs = self.get(case, "coordinates");
            let scale = theirs.iter().fold(0.0f64, |m, x| larger(m, x.abs()));
            assert_eq!(
                theirs.len(),
                3 * ours.len(),
                "{case}: the count of vertices"
            );
            for (i, (v, &[x, y, z])) in ours.iter().zip(theirs.as_chunks::<3>().0).enumerate() {
                let theirs = Vector3::new(x, y, z);
                assert!(v.abs_diff_eq(&theirs, 1e-12 * scale), "{case}: vertex {i}");
            }
        }
    }

    #[test]
    fn boxes_are_numgas() {
        let numga = Numga::read();
        let third = |i: usize| -1.0 + 2.0 * i as f64 / 3.0;
        let (t, v) = box2([&[0.0, 0.75, 1.5], &[third(0), third(1), third(2), third(3)]]);
        numga.simplices("box_3_4", &t);
        numga.plane("box_3_4", "coordinates", v.sites());
        assert_eq!(t, Topology::<3>::grid([3, 4]));
        // A decreasing axis: the grid's triangles are clockwise there, and turned back.
        let (t, v) = box2([&[0.0, 1.0, 2.5], &[1.0, 0.5, -0.25, -2.0]]);
        numga.simplices("box_3_4_turned", &t);
        numga.plane("box_3_4_turned", "coordinates", v.sites());
        assert!(t.is_oriented() && t != Topology::<3>::grid([3, 4]));

        let (t, v) = box3([&[0.0, 1.0], &[0.0, 0.5, 1.0], &[0.0, 0.5, 2.0]]);
        numga.simplices("box_2_3_3", &t);
        numga.space("box_2_3_3", &v);
        assert_eq!(t, Topology::<4>::grid([2, 3, 3]));
        let (t, v) = box3([&[1.0, -1.0], &[0.0, 0.5, 1.0], &[0.0, 0.5, 2.0]]);
        numga.simplices("box_2_3_3_turned", &t);
        numga.space("box_2_3_3_turned", &v);
        assert!(t.is_oriented());
    }

    #[test]
    fn disks_and_tori_are_numgas() {
        let numga = Numga::read();
        let (t, v) = disk(1.5, 3, 5);
        numga.simplices("disk_3_5", &t);
        numga.plane("disk_3_5", "coordinates", v.sites());
        let (t, v) = disk(1.0, 1, 7);
        numga.simplices("disk_1_7", &t);
        numga.plane("disk_1_7", "coordinates", v.sites());
        // The mesh of space on the same rings has the same faces and the same vertices.
        let mesh = crate::mesh::Mesh::disk(1.5, 3, 5);
        assert_eq!(mesh.faces, tops(&disk(1.5, 3, 5).0));
        let lifted = disk(1.5, 3, 5).1.map(Vector3::from);
        let pairs = mesh.vertices.iter().zip(lifted.iter());
        assert!(pairs.into_iter().all(|(a, b)| a.abs_diff_eq(&b, 1e-15)));

        let (t, v) = torus(2.0, 0.75, 5, 4);
        numga.simplices("torus_5_4", &t);
        numga.space("torus_5_4", &v);
        // The pin's torus: the same vertices, the same surface, its faces in another order.
        let (pin, pin_vertices) = crate::shared::simplicial::torus(2.0, 0.75, 5, 4);
        assert_eq!(pin_vertices, v);
        assert_eq!((pin.len(1), pin.len(2)), (t.len(1), t.len(2)));
        assert!(pin != t && pin.is_oriented() && t.is_oriented());

        for (rings, sites) in [(3, 4), (4, 3)] {
            let case = format!("flat_torus_{rings}_{sites}");
            let flat = flat_torus(rings, sites);
            numga.simplices(&case, &flat.topology);
            numga.plane(&case, "coordinates", flat.vertices.sites());
            numga.plane(&case, "steps", flat.steps.sites());
            numga.plane(&case, "periods", &flat.periods);
            // The steps around each triangle close. Every edge has length one but the
            // diagonals of the cells from the last ring back to the first, one for each site,
            // which are the long ones (their squares are 3).
            let around = &flat.topology.d::<vga2d::Scalar>(1) * &flat.steps;
            assert!(around.iter().all(|s| s.norm() < 1e-12));
            let squares = flat.steps.iter().map(|s| (s | s).s());
            let long: Vec<f64> = squares.filter(|q| (q - 1.0).abs() > 1e-12).collect();
            assert_eq!(long.len(), sites, "{case}");
            assert!(long.iter().all(|q| (q - 3.0).abs() < 1e-12), "{case}");
        }
    }

    #[test]
    fn spheres_and_balls_are_numgas() {
        let numga = Numga::read();
        for levels in 0..3 {
            let case = format!("sphere_{levels}");
            let (t, v) = sphere(levels);
            numga.simplices(&case, &t);
            numga.space(&case, &v);
            assert!(t.is_oriented() && t.boundary().is_empty());
            assert_eq!(t.euler_characteristic(), 2);
            assert!(v.iter().all(|p| (p.norm() - 1.0).abs() < 1e-15));
        }
        for (levels, layers) in [(0, 2), (1, 3)] {
            let case = format!("ball_{levels}_{layers}");
            let (t, v) = ball(levels, layers);
            numga.simplices(&case, &t);
            numga.space(&case, &v);
            assert!(t.is_oriented() && t.is_pseudomanifold());
            assert_eq!(t.betti_numbers(), [1, 0, 0, 0]);
            // Its border is the outermost shell: the sphere's faces, on the unit sphere.
            let skin = t.border();
            assert_eq!(skin.len(2), sphere(levels).0.len(2));
            let on_skin = t.exterior(0);
            assert!(
                on_skin
                    .iter()
                    .all(|&i| (v.site(i).norm() - 1.0).abs() < 1e-15)
            );
        }
    }
}
