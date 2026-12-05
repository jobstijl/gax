//! Simplicial complexes and meshes (ADR-049): construction errors, the faces and boundary maps of
//! complexes from triangles to 4-simplices, and the Betti numbers of known spaces.

#![cfg(feature = "pga3d")]

mod support {
    pub mod complex_checks;
}

use gax::mesh::{MeshError, Topology};
use std::collections::BTreeMap;
use support::complex_checks::check;

/// How a grid's sides are glued.
#[derive(Clone, Copy)]
enum Glue {
    /// Not at all: a disk.
    Disk,
    /// `j` wraps: a cylinder.
    Cylinder,
    /// Both wrap: a torus.
    Torus,
    /// `j` wraps with `i` reversed: a Möbius strip.
    Mobius,
    /// `i` wraps, and `j` wraps with `i` reversed: a Klein bottle.
    Klein,
}

/// An `n × m` grid of squares, each cut into two triangles, glued.
fn grid(n: usize, m: usize, glue: Glue) -> (usize, Vec<[usize; 3]>) {
    let mut ids = BTreeMap::new();
    let mut id = |i: usize, j: usize| -> usize {
        let wrap_i = matches!(glue, Glue::Torus | Glue::Klein);
        let (mut i, mut j) = (i, j);
        if j == m && !matches!(glue, Glue::Disk) {
            j = 0;
            if matches!(glue, Glue::Mobius | Glue::Klein) {
                i = if wrap_i { (n - i) % n } else { n - i };
            }
        }
        if wrap_i {
            i %= n;
        }
        let next = ids.len();
        *ids.entry((i, j)).or_insert(next)
    };
    let mut faces = Vec::new();
    for i in 0..n {
        for j in 0..m {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    (ids.len(), faces)
}

#[test]
fn errors_name_the_simplex() {
    assert_eq!(
        Topology::new(3, &[[0, 1, 3]]),
        Err(MeshError::VertexOutOfRange {
            simplex: 0,
            vertex: 3,
            vertices: 3
        })
    );
    assert_eq!(
        Topology::new(4, &[[0, 1, 2], [2, 3, 2]]),
        Err(MeshError::RepeatedVertex {
            simplex: 1,
            vertex: 2
        })
    );
    // The same triangle twice, in another order.
    assert_eq!(
        Topology::new(4, &[[0, 1, 2], [1, 2, 3], [2, 0, 1]]),
        Err(MeshError::DuplicateSimplex {
            first: 0,
            second: 2
        })
    );
    let message = Topology::new(3, &[[0, 1, 3]]).unwrap_err().to_string();
    assert_eq!(message, "simplex 0 names vertex 3, outside the 3 vertices");
}

#[test]
fn faces_are_sorted_and_oriented() {
    // One triangle given clockwise in vertex numbers.
    let c = Topology::new(3, &[[0, 2, 1]]).unwrap();
    assert_eq!(c.simplices(1).collect::<Vec<_>>(), [[0, 1], [0, 2], [1, 2]]);
    // The faces opposite vertices 0, 2 and 1 in turn: the edges (2, 1), (0, 1) with the sign
    // (−1)¹, and (0, 2). As stored, sorted: −[1, 2], −[0, 1], +[0, 2], the cycle 0 → 2 → 1 → 0.
    assert_eq!(c.faces(2, 0), [(2, -1), (0, -1), (1, 1)]);
    assert_eq!(c.faces(1, 2), [(2, 1), (1, -1)]);
    // d(0) lists an edge's ends in its order.
    let d0 = c.d::<gax::pga3d::Scalar<(), f64>>(0);
    let rows: Vec<_> = d0.couplings().map(|(r, col, x)| (r, col, x.s())).collect();
    assert_eq!(
        rows,
        [
            (0, 0, -1.0),
            (0, 1, 1.0),
            (1, 0, -1.0),
            (1, 2, 1.0),
            (2, 1, -1.0),
            (2, 2, 1.0)
        ]
    );
}

#[test]
fn betti_numbers_of_surfaces() {
    let cases = [
        (Glue::Disk, [1, 0, 0], true, 1),
        (Glue::Cylinder, [1, 1, 0], true, 0),
        (Glue::Torus, [1, 2, 1], true, 0),
        (Glue::Mobius, [1, 1, 0], false, 0),
        (Glue::Klein, [1, 1, 0], false, 0),
    ];
    for (glue, betti, oriented, euler) in cases {
        let (n, faces) = grid(4, 5, glue);
        let c = Topology::new(n, &faces).unwrap();
        assert_eq!(c.betti_numbers(), betti);
        assert_eq!(c.is_oriented(), oriented);
        assert_eq!(c.euler_characteristic(), euler);
        assert!(c.is_pseudomanifold());
        check(n, &faces);
    }
    // The torus is closed; the disk's boundary is its rim.
    let (n, faces) = grid(4, 5, Glue::Torus);
    assert_eq!(
        Topology::new(n, &faces).unwrap().boundary(),
        Vec::<usize>::new()
    );
    let (n, faces) = grid(4, 5, Glue::Disk);
    assert_eq!(
        Topology::new(n, &faces).unwrap().boundary().len(),
        2 * (4 + 5)
    );
}

#[test]
fn the_octahedron_is_a_sphere() {
    // ±x, ±y, ±z as 0..6; the eight faces counter-clockwise from outside.
    let faces = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    let c = Topology::new(6, &faces).unwrap();
    assert_eq!(c.betti_numbers(), [1, 0, 1]);
    assert_eq!(c.euler_characteristic(), 2);
    assert!(c.is_oriented());
    // One face turned over breaks the orientation, not the topology.
    let mut flipped = faces;
    flipped[3] = [0, 3, 4];
    let c = Topology::new(6, &flipped).unwrap();
    assert!(!c.is_oriented() && c.betti_numbers() == [1, 0, 1]);
    check(6, &faces);
}

#[test]
fn solids_and_spheres_in_higher_dimensions() {
    // A cube of six tetrahedra, along the paths from corner 0 to corner 7 (bits x, y, z).
    let tets: Vec<[usize; 4]> = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ]
    .iter()
    .map(|axes| {
        let mut v = 0;
        let mut path = [0; 4];
        for (k, &a) in axes.iter().enumerate() {
            v |= 1 << a;
            path[k + 1] = v;
        }
        path
    })
    .collect();
    let c = Topology::new(8, &tets).unwrap();
    assert_eq!(c.betti_numbers(), [1, 0, 0, 0]);
    assert_eq!(c.boundary().len(), 12); // two triangles on each face of the cube
    assert_eq!(c.len(1), 19); // 12 edges, 6 face diagonals, the long diagonal
    check(8, &tets);
    // The boundary of a 4-simplex, five tetrahedra: a 3-sphere.
    let sphere: Vec<[usize; 4]> = (0..5)
        .map(|skip| {
            let v: Vec<usize> = (0..5).filter(|&v| v != skip).collect();
            [v[0], v[1], v[2], v[3]]
        })
        .collect();
    let c = Topology::new(5, &sphere).unwrap();
    assert_eq!(c.betti_numbers(), [1, 0, 0, 1]);
    assert_eq!(c.boundary(), Vec::<usize>::new());
    check(5, &sphere);
    // And two disjoint triangles: two pieces.
    assert_eq!(
        Topology::new(6, &[[0, 1, 2], [3, 4, 5]])
            .unwrap()
            .betti_numbers(),
        [2, 0, 0]
    );
}

#[test]
fn three_triangles_on_an_edge_are_not_a_pseudomanifold() {
    let c = Topology::new(5, &[[0, 1, 2], [0, 1, 3], [0, 1, 4]]).unwrap();
    assert!(!c.is_pseudomanifold() && !c.is_oriented());
    assert_eq!(c.coface_counts(1)[0], 3);
}

/// Random lists of simplices in every dimension: errors, or complexes with their invariants
/// (the fuzz target `mesh_complex` runs the same checks on arbitrary input).
#[test]
fn random_complexes_keep_their_invariants() {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut next = |m: usize| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % m as u64) as usize
    };
    for _ in 0..200 {
        let vertices = 3 + next(10);
        let count = 1 + next(12);
        let t2: Vec<[usize; 2]> = (0..count)
            .map(|_| [next(vertices + 1), next(vertices)])
            .collect();
        let t3: Vec<[usize; 3]> = (0..count)
            .map(|_| core::array::from_fn(|_| next(vertices)))
            .collect();
        let t4: Vec<[usize; 4]> = (0..count)
            .map(|_| core::array::from_fn(|_| next(vertices)))
            .collect();
        let t5: Vec<[usize; 5]> = (0..count)
            .map(|_| core::array::from_fn(|_| next(vertices)))
            .collect();
        check(vertices, &t2);
        check(vertices, &t3);
        check(vertices, &t4);
        check(vertices, &t5);
    }
}

/// numga's batches: a tetrahedron given in an odd order reads its edges by its corners, signed
/// where they run against the stored edges; a triangle's corners and the edges facing them.
#[test]
fn incidence_batches_follow_numgas_order_and_signs() {
    use gax::mesh::corners;
    use gax::pga3d::Scalar;
    assert_eq!(corners(3, 1)[3], [1, 2]);
    assert_eq!(corners(2, 1), [vec![1, 2], vec![0, 2], vec![0, 1]]);
    assert_eq!(corners(1, 0), [vec![0], vec![1]]);
    let t = Topology::new(4, &[[1, 0, 2, 3]]).unwrap();
    // Its first local edge runs from vertex 1 to vertex 0: against the stored edge (0 1).
    let o = t.oriented(3, 1);
    assert_eq!(o.site(0, 0), t.index_of(1, &[0, 1]).unwrap());
    assert_eq!(o.sign(0, 0), -1);
    assert_eq!((o.width(), o.outputs(), o.inputs()), (6, 1, 6));
    // Its faces in the oriented batch: the face facing corner 0 is (0 2 3) as stored, run by
    // the tetrahedron's local order (0 2 3) of its global (1 0 2 3) minus corner 0, i.e. 0 2 3.
    let faces = t.oriented(3, 2);
    assert_eq!(t.simplex(2, faces.site(0, 0)), &[0, 2, 3]);
    assert_eq!(faces.sign(0, 0), 1);
    assert_eq!(t.incidence(3, 0).sites_of(0), &[1, 0, 2, 3]);
    let tri = Topology::new(3, &[[2, 0, 1]]).unwrap();
    let facing = tri.facets(2);
    // The edge facing corner 0 (vertex 2) is (0 1), which the winding 2 → 0 → 1 runs along.
    assert_eq!(tri.simplex(1, facing.site(0, 0)), &[0, 1]);
    assert_eq!(facing.sign(0, 0), 1);
    let s = |x: f64| Scalar::<(), f64>::new(x);
    let field = gax::field::Field::from_fn(3, |e| s(e as f64 + 1.0));
    let read = facing.read_all(&field);
    assert_eq!(read.len(), 3);
    assert_eq!(read[0].site(0).s(), field.site(facing.site(0, 0)).s());
    // An edge's facets: its tail −1, its head +1.
    let edges = tri.facets(1);
    assert_eq!((edges.sign(0, 0), edges.sign(0, 1)), (-1, 1));
    assert_eq!(
        (&edges.map::<Scalar<(), f64>>(1) * &gax::field::Field::from_fn(3, |v| s(v as f64)))
            .site(2)
            .s(),
        2.0
    );
}

/// The boundary of a fan and of a cube of tetrahedra, read in every dimension.
#[test]
fn exterior_and_interior_split_the_simplices() {
    let fan = Topology::new(5, &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]).unwrap();
    assert_eq!(fan.exterior(1), fan.boundary());
    assert_eq!(fan.interior(0), [0]);
    // A 3 × 3 × 3 cube of Kuhn's tetrahedra: of its 4³ vertices, 2³ are inside.
    let id = |x: usize, y: usize, z: usize| x + 4 * y + 16 * z;
    let mut tets = Vec::new();
    for x in 0..3 {
        for y in 0..3 {
            for z in 0..3 {
                for axes in [
                    [0, 1, 2],
                    [0, 2, 1],
                    [1, 0, 2],
                    [1, 2, 0],
                    [2, 0, 1],
                    [2, 1, 0],
                ] {
                    let mut p = [x, y, z];
                    let mut path = [id(x, y, z); 4];
                    for (k, &a) in axes.iter().enumerate() {
                        p[a] += 1;
                        path[k + 1] = id(p[0], p[1], p[2]);
                    }
                    tets.push(path);
                }
            }
        }
    }
    let cube = Topology::new(64, &tets).unwrap();
    assert_eq!(cube.interior(0).len(), 8);
    assert_eq!(cube.exterior(0).len(), 56);
    assert_eq!(cube.exterior(2).len(), 6 * 9 * 2);
}

/// Coherent winding undoes turned simplices, and a Möbius strip has none.
#[test]
fn coherent_winding_and_the_cycles_of_known_surfaces() {
    let (n, faces) = grid(6, 5, Glue::Torus);
    let mixed: Vec<[usize; 3]> = faces
        .iter()
        .enumerate()
        .map(|(f, &[a, b, c])| if f % 3 == 1 { [b, a, c] } else { [a, b, c] })
        .collect();
    let t = Topology::new(n, &mixed).unwrap();
    assert!(!t.is_oriented());
    let wound = t.coherent().unwrap();
    assert!(wound.is_oriented());
    assert_eq!(wound.simplex(2, 0), t.simplex(2, 0));
    assert_eq!(wound.turned().turned(), wound);
    assert!(wound.turned().is_oriented());
    let (n, faces) = grid(6, 5, Glue::Mobius);
    assert!(Topology::new(n, &faces).unwrap().coherent().is_none());
    // b₁ loops: two on a torus, one on a cylinder, a Möbius strip and a Klein bottle (over the
    // rationals), none on a disk. `check` holds them closed and independent.
    for (glue, b1) in [
        (Glue::Torus, 2),
        (Glue::Cylinder, 1),
        (Glue::Mobius, 1),
        (Glue::Klein, 1),
        (Glue::Disk, 0),
    ] {
        let (n, faces) = grid(7, 6, glue);
        let t = Topology::new(n, &faces).unwrap();
        assert_eq!(t.cycles().len(), b1);
        check(n, &faces);
    }
    // A solid torus of Kuhn's tetrahedra (a ring of four cubes): one loop, around the ring.
    let id = |x: usize, y: usize, z: usize| (x % 4) + 4 * y + 8 * z;
    let mut tets = Vec::new();
    for x in 0..4 {
        for axes in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut p = [x, 0, 0];
            let mut path = [id(x, 0, 0); 4];
            for (k, &a) in axes.iter().enumerate() {
                p[a] += 1;
                path[k + 1] = id(p[0], p[1], p[2]);
            }
            tets.push(path);
        }
    }
    let ring = Topology::new(16, &tets).unwrap();
    assert_eq!(ring.betti_numbers(), [1, 1, 0, 0]);
    let loops = ring.cycles();
    assert_eq!(loops.len(), 1);
    check(16, &tets);
    // A theta graph: two independent loops.
    let theta = [[0, 1], [1, 2], [2, 0], [0, 3], [3, 2]];
    assert_eq!(Topology::new(4, &theta).unwrap().cycles().len(), 2);
    check(4, &theta);
}

/// numga's topologies (`fixtures/numga_topology.txt`, written by
/// `docs/research/experiments/numga_topology.py`): per case and key, a list of integers.
struct Numga(BTreeMap<(String, String), Vec<i64>>);

impl Numga {
    fn read() -> Self {
        let lines = include_str!("fixtures/numga_topology.txt").lines();
        let entries = lines.filter(|l| !l.starts_with('#')).map(|l| {
            let mut words = l.split(' ');
            let key = (words.next().unwrap().into(), words.next().unwrap().into());
            (key, words.map(|w| w.parse().unwrap()).collect())
        });
        Numga(entries.collect())
    }

    fn get(&self, case: &str, key: &str) -> Option<&Vec<i64>> {
        self.0.get(&(case.into(), key.into()))
    }

    /// The case's list as indices.
    fn indices(&self, case: &str, key: &str) -> Vec<usize> {
        let list = self.get(case, key);
        let list = list.unwrap_or_else(|| panic!("{case} has no {key}"));
        list.iter().map(|&x| x as usize).collect()
    }

    /// Whether a topology is numga's of the case: its vertices, its simplices of every
    /// dimension in numga's order, the facets of each with their signs, the vertices off each
    /// sub-simplex where the case lists them, the number of pieces, the Euler characteristic
    /// (numga's leaves out the vertices in no simplex) and, for a pseudomanifold, whether it is
    /// oriented.
    fn agrees<const N: usize>(&self, case: &str, t: &Topology<N>) {
        assert_eq!([t.len(0)], self.indices(case, "vertices")[..], "{case}");
        for k in 1..N {
            let simplices: Vec<usize> = t.simplices(k).flatten().copied().collect();
            assert_eq!(
                simplices,
                self.indices(case, &format!("elements{k}")),
                "{case}: the {k}-simplices"
            );
            let facets = t.facets(k);
            let sites: Vec<usize> = (0..t.len(k))
                .flat_map(|r| facets.sites_of(r))
                .copied()
                .collect();
            assert_eq!(
                sites,
                self.indices(case, &format!("facets{k}")),
                "{case}: facets of {k}"
            );
            let signs = (0..t.len(k)).flat_map(|r| (0..=k).map(move |j| (r, j)));
            let signs: Vec<i64> = signs.map(|(r, j)| facets.sign(r, j).into()).collect();
            assert_eq!(
                &signs,
                self.get(case, &format!("signs{k}")).unwrap(),
                "{case}: signs of {k}"
            );
            for m in 0..k {
                let Some(listed) = self.get(case, &format!("off{k}_{m}")) else {
                    continue;
                };
                let off = t.off(k, m);
                let width = off[0].width();
                let read = (0..t.len(k)).flat_map(|r| (0..width).map(move |j| (r, j)));
                let read: Vec<i64> = read
                    .flat_map(|(r, j)| off.iter().map(move |o| o.site(r, j) as i64))
                    .collect();
                assert_eq!(&read, listed, "{case}: off({k}, {m})");
            }
        }
        let pieces = t.components().iter().max().map_or(0, |&p| p + 1);
        assert_eq!(
            [pieces],
            self.indices(case, "components")[..],
            "{case}: pieces"
        );
        if self.get(case, "interior").is_some() {
            let sides = t.sides();
            let facets: Vec<usize> = sides.iter().map(|s| s.facet).collect();
            assert_eq!(facets, self.indices(case, "interior"), "{case}: sides");
            let across: Vec<usize> = sides.iter().flat_map(|s| s.across).collect();
            assert_eq!(across, self.indices(case, "opposites"), "{case}: across");
        }
        let mut used = vec![false; t.len(0)];
        for &v in t.simplices(N - 1).flatten() {
            used[v] = true;
        }
        let idle = used.iter().filter(|&&u| !u).count() as i64;
        assert_eq!(
            [t.euler_characteristic() - idle],
            self.get(case, "euler").unwrap()[..],
            "{case}: Euler characteristic"
        );
        if t.is_pseudomanifold() {
            let oriented = self.indices(case, "oriented")[0] == 1;
            assert_eq!(t.is_oriented(), oriented, "{case}: oriented");
        }
    }
}

/// The constructors and operators of numga's `Simplicial` number vertices and simplices of
/// every dimension as numga does, entry by entry, with the same facets and signs: the lower
/// simplices `Topology::new` derives are numga's too.
#[test]
fn constructors_and_operators_number_as_numga() {
    let numga = Numga::read();
    let (chains, loops) = (Topology::chains, Topology::loops);
    numga.agrees("chains_4", &chains(&[4]));
    numga.agrees("chains_3_1_2", &chains(&[3, 1, 2]));
    numga.agrees("chains_2_0_3", &chains(&[2, 0, 3]));
    numga.agrees("loops_3", &loops(&[3]));
    numga.agrees("loops_4_3", &loops(&[4, 3]));

    let strip = loops(&[4]).product(&chains(&[3]));
    numga.agrees("strip_loops4_chains3", &strip);
    numga.agrees("strip_chains3_loops4", &chains(&[3]).product(&loops(&[4])));
    let grid = Topology::<3>::grid([3, 4]);
    let solid = Topology::<4>::grid([2, 3, 3]);
    let hyper = Topology::<5>::grid([2, 2, 2, 2]);
    assert_eq!(grid, chains(&[3]).product(&chains(&[4])));
    numga.agrees("grid_3_4", &grid);
    numga.agrees("grid_2_3_3", &solid);
    numga.agrees("grid_2_2_2_2", &hyper);
    numga.agrees("torus_3_4", &Topology::<3>::torus([3, 4]));
    numga.agrees("torus_3_3_4", &Topology::<4>::torus([3, 3, 4]));
    // Simplices that are not sorted and not wound alike, and a path of two pieces.
    let mixed = Topology::new(5, &[[2, 0, 1], [1, 3, 2], [4, 3, 2]]).unwrap();
    numga.agrees("mixed", &mixed);
    numga.agrees("mixed_x_chains3", &mixed.product(&chains(&[3])));
    numga.agrees("mixed_x_loops3", &mixed.product(&loops(&[3])));
    numga.agrees("chains3_x_pieces", &chains(&[3]).product(&chains(&[2, 3])));
    let turned = Topology::new(4, &[[1, 0], [1, 2], [3, 2]]).unwrap();
    numga.agrees("turned_x_chains2", &turned.product(&chains(&[2])));

    numga.agrees("rings_1_5", &Topology::rings(1, 5));
    numga.agrees("rings_3_4", &Topology::rings(3, 4));
    numga.agrees(
        "rings_1_3_x_loops3",
        &Topology::rings(1, 3).product(&loops(&[3])),
    );

    let octahedron = Topology::new(6, &OCTAHEDRON).unwrap();
    numga.agrees("cone_loops6", &loops(&[6]).cone());
    numga.agrees("cone_mixed", &mixed.cone());
    numga.agrees("cone_octahedron", &octahedron.cone());
    numga.agrees("cone_cone_octahedron", &octahedron.cone().cone());

    let mobius = Topology::new(8, &MOBIUS).unwrap();
    let pinched = Topology::new(5, &[[0, 1, 2], [0, 3, 4]]).unwrap();
    numga.agrees("mobius", &mobius);
    numga.agrees("pinched", &pinched);
    numga.agrees("border_grid_3_4", &grid.border());
    numga.agrees("border_rings_3_4", &Topology::rings(3, 4).border());
    numga.agrees("border_strip_loops4_chains3", &strip.border());
    numga.agrees("border_grid_2_3_3", &solid.border());
    numga.agrees("border_grid_2_2_2_2", &hyper.border());
    numga.agrees("border_cone_octahedron", &octahedron.cone().border());
    numga.agrees("border_mobius", &mobius.border());
    numga.agrees("border_mixed", &mixed.border());
    numga.agrees("border_octahedron", &octahedron.border());
    numga.agrees("border_border_grid_2_3_3", &solid.border().border());

    let chosen = |case: &str| numga.indices(case, "selection");
    let case = "subset_grid_3_4_faces";
    numga.agrees(case, &grid.subset::<3>(&chosen(case)));
    let case = "subset_grid_3_4_edges";
    numga.agrees(case, &grid.subset::<2>(&chosen(case)));
    let case = "subset_grid_2_3_3_faces";
    numga.agrees(case, &solid.subset::<3>(&chosen(case)));
    let case = "subset_grid_2_3_3_tets";
    numga.agrees(case, &solid.subset::<4>(&chosen(case)));

    for n in 1..5 {
        for m in 0..n {
            let table: Vec<usize> = gax::mesh::complements(n, m).concat();
            assert_eq!(
                table,
                numga.indices(&format!("complements_{n}_{m}"), "table")
            );
        }
    }
}

/// The octahedron of `the_octahedron_is_a_sphere`: `±x`, `±y`, `±z` as `0..6`, outward.
const OCTAHEDRON: [[usize; 3]; 8] = [
    [0, 2, 4],
    [2, 1, 4],
    [1, 3, 4],
    [3, 0, 4],
    [2, 0, 5],
    [1, 2, 5],
    [3, 1, 5],
    [0, 3, 5],
];

/// A Möbius strip of eight triangles (numga's `tests/test_topology.py`).
const MOBIUS: [[usize; 3]; 8] = [
    [0, 2, 3],
    [0, 3, 1],
    [2, 4, 5],
    [2, 5, 3],
    [4, 6, 7],
    [4, 7, 5],
    [6, 1, 0],
    [6, 0, 7],
];

/// Cones and products keep orientation and manifoldness (numga's
/// `test_cone_and_product_preserve_orientation_and_manifoldness`,
/// `test_simplicial_and_cubical_grid_and_torus_across_1d_to_4d` and
/// `test_border_closedness_orientation_and_manifoldness`): a grid is a ball and a torus is
/// closed in every dimension, a disk of rings is a disk, a border is closed, and every one of
/// them holds the invariants of a complex with its own cone, products and border (`check`).
#[test]
fn stock_topologies_are_the_spaces_they_name() {
    fn tops<const N: usize>(t: &Topology<N>) -> Vec<[usize; N]> {
        let tops = t.simplices(N - 1);
        tops.map(|s| core::array::from_fn(|i| s[i])).collect()
    }
    /// Oriented, a pseudomanifold, with or without a boundary, of this Euler characteristic.
    fn is<const N: usize>(t: &Topology<N>, closed: bool, euler: i64) {
        assert!(t.is_oriented() && t.is_pseudomanifold());
        assert_eq!(t.boundary().is_empty(), closed);
        assert_eq!(t.euler_characteristic(), euler);
    }
    let (chains, loops) = (Topology::chains, Topology::loops);
    // A fan and a cylinder.
    let fan = loops(&[6]).cone();
    is(&fan, false, 1);
    check(fan.len(0), &tops(&fan));
    let cylinder = loops(&[6]).product(&chains(&[3]));
    is(&cylinder, false, 0);
    assert_eq!(cylinder.betti_numbers(), [1, 1, 0]);
    check(cylinder.len(0), &tops(&cylinder));

    // Grids and tori of two, three and four axes; each simplex of a grid is wound positively,
    // which the fixture's shapes hold in coordinates (`examples/numga`, `shapes::box2`).
    let grid = Topology::<3>::grid([3, 4]);
    is(&grid, false, 1);
    assert_eq!(grid.betti_numbers(), [1, 0, 0]);
    check(12, &tops(&grid));
    let grid = Topology::<4>::grid([3, 3, 4]);
    is(&grid, false, 1);
    assert_eq!(grid.betti_numbers(), [1, 0, 0, 0]);
    check(36, &tops(&grid));
    let grid = Topology::<5>::grid([3, 3, 3, 3]);
    is(&grid, false, 1);
    let torus = Topology::<3>::torus([3, 4]);
    is(&torus, true, 0);
    assert_eq!(torus.betti_numbers(), [1, 2, 1]);
    check(12, &tops(&torus));
    let torus = Topology::<4>::torus([3, 3, 4]);
    is(&torus, true, 0);
    assert_eq!(torus.betti_numbers(), [1, 3, 3, 1]);
    is(&Topology::<5>::torus([3, 3, 3, 3]), true, 0);

    // A disk of rings; its border is the outer ring, a loop.
    let disk = Topology::rings(3, 7);
    is(&disk, false, 1);
    assert_eq!(disk.betti_numbers(), [1, 0, 0]);
    check(disk.len(0), &tops(&disk));
    let rim = disk.border();
    assert!(rim.is_oriented() && rim.boundary().is_empty());
    assert_eq!(rim.components().iter().max(), Some(&0));
    assert_eq!(rim.len(1), 7);

    // The border of a border is empty: of a solid grid, of a ball (the cone over a sphere,
    // whose border is the sphere, wound as it was), of a Möbius strip (one loop, though the
    // strip is not oriented).
    let solid = Topology::<4>::grid([2, 3, 3]);
    let skin = solid.border();
    is(&skin, true, 2); // a sphere: every vertex of this grid is on it
    assert_eq!(skin.border().len(1), 0);
    let octahedron = Topology::new(6, &OCTAHEDRON).unwrap();
    let ball = octahedron.cone();
    is(&ball, false, 1);
    for (side, face) in tops(&ball.border()).iter().zip(&OCTAHEDRON) {
        let at = side.iter().position(|v| *v == face[0]).unwrap();
        assert_eq!([side[at], side[(at + 1) % 3], side[(at + 2) % 3]], *face);
    }
    assert_eq!(octahedron.border().len(1), 0);
    let mobius = Topology::new(8, &MOBIUS).unwrap();
    let edge = mobius.border();
    assert_eq!(edge.boundary(), Vec::<usize>::new());
    assert_eq!(edge.components().iter().max(), Some(&0));

    // Subsets: everything is the complex; a part keeps the vertices' numbers; pieces that meet
    // at a vertex only are two.
    let all: Vec<usize> = (0..solid.len(3)).collect();
    assert_eq!(solid.subset::<4>(&all), solid);
    let part = solid.subset::<4>(&[5, 0]);
    assert_eq!((part.len(0), part.len(3)), (18, 2));
    assert_eq!(part.simplex(3, 0), solid.simplex(3, 5));
    let faces: Topology<3> = solid.subset(&solid.boundary());
    assert_eq!(faces.len(2), skin.len(2));
    let pinched = Topology::new(5, &[[0, 1, 2], [0, 3, 4]]).unwrap();
    assert_eq!(pinched.components(), [0, 1]);
}

/// The constructors refuse what is not a complex, with a reason.
#[test]
#[should_panic(expected = "a loop of 2 vertices is not a simplicial complex")]
fn a_loop_takes_three_vertices() {
    let _ = Topology::loops(&[4, 2]);
}

#[test]
#[should_panic(expected = "the selection: simplices 0 and 2 have the same vertices")]
fn a_subset_names_a_simplex_once() {
    let _ = Topology::<3>::grid([2, 3]).subset::<3>(&[1, 0, 1]);
}

/// A closed surface wound outward whatever sense its faces come in, piece by piece.
#[cfg(feature = "vga3d")]
#[test]
fn closed_surfaces_wind_outward() {
    use gax::field::Field;
    use gax::mesh::Mesh;
    use gax::vga3d::Vector;
    // Two octahedra, the second inside out and far away, some faces turned.
    let p = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let faces = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    let vertices: Field<_> = (0..12)
        .map(|i| {
            let q = p[i % 6];
            let shift = if i < 6 { 0.0 } else { 5.0 };
            Vector::<(), f64>::new(q[0] + shift, q[1], q[2])
        })
        .collect();
    let mut tops: Vec<[usize; 3]> = faces.to_vec();
    tops.extend(faces.iter().map(|&[a, b, c]| [b + 6, a + 6, c + 6]));
    tops[3].swap(0, 1);
    tops[13].swap(1, 2);
    let mesh = Mesh::new(vertices, &tops).unwrap();
    let out = mesh.outward().unwrap();
    assert!(out.topology().is_oriented());
    let expected = Topology::new(12, &{
        let mut t: Vec<[usize; 3]> = faces.to_vec();
        t.extend(faces.iter().map(|&[a, b, c]| [a + 6, b + 6, c + 6]));
        t
    })
    .unwrap();
    for f in 0..16 {
        let (a, b) = (out.topology().simplex(2, f), expected.simplex(2, f));
        // The same cyclic order.
        let at = a.iter().position(|&v| v == b[0]).unwrap();
        assert_eq!(
            [a[at], a[(at + 1) % 3], a[(at + 2) % 3]],
            [b[0], b[1], b[2]],
            "face {f}"
        );
    }
    // A disk has a boundary: no outside.
    let disk = Mesh::new(mesh.vertices.clone(), &[[0, 2, 4]]).unwrap();
    assert!(disk.outward().is_none());
}
