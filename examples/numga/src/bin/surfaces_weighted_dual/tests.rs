//! numga's tests of `surfaces/weighted_dual`, and the checks of its scenes.

use super::dual::*;
use super::program::{collect, row_lengths, unit_rows, widest};
use super::scenes::*;
use super::surfaces_hull::{POINTS, beside, directions, hull};
use gax::field::Field;
use gax_numga_examples::mesh::{Mesh, Scalar3, Vector3};
use gax_numga_examples::rng::{Draw, rng};

/// numga's frames of one breath, and of the way to the rescue.
const FRAMES: usize = 96;

/// Each point's direction from the centre.
fn images(points: &Field<Vector3>) -> Field<Vector3> {
    points.map(|p| p.normalized())
}

#[test]
fn poles_have_inner_product_one_with_their_faces_vertices_on_a_fixed_mesh() {
    let breath = Breath::new();
    for frame in 0..3 {
        let points = breath.points(core::f64::consts::TAU * frame as f64 / FRAMES as f64);
        let poles = poles(&points, &breath.mesh.faces);
        for (f, corners) in breath.mesh.faces.iter().enumerate() {
            let pairings = corners.map(|v| (poles.site(f) | points.site(v)).s());
            assert!(
                pairings.iter().all(|p| (p - 1.0).abs() < 1e-10),
                "{pairings:?}"
            );
        }
    }
}

#[test]
fn points_on_the_sphere_give_its_delaunay_mesh_with_poles_as_circumcentres() {
    let points = directions(POINTS);
    let faces = hull(&points);
    let duals = poles(&points, &faces);
    let centres = images(&duals);
    // Each pole's image is equally far from the three corners of its face: their circumcentre.
    for (f, corners) in faces.iter().enumerate() {
        let distances = corners.map(|v| (points.site(v) - centres.site(f)).norm());
        assert!(distances.iter().all(|d| (d - distances[0]).abs() < 1e-10));
    }
    // numga's two facts since `6e6dbaa4`: on the sphere some face has its pole inside its
    // three walls, and no dual edge is crossed.
    let walls = sides(&points, &faces, &duals);
    let inside = |f: &usize| walls.iter().all(|side| side.site(*f).s() > 0.0);
    assert!((0..faces.len()).filter(inside).count() > 0);
    let mesh = Mesh::new(points.clone(), faces);
    assert!(dual_lengths(&points, &mesh).iter().all(|l| l.s() > 0.0));
}

#[test]
fn the_figure_and_two_frames_draw() {
    let shown = super::shown();
    for t in [0.0, 0.08] {
        gax_numga_examples::app::assert_draws_with(super::draw, &shown, t);
    }
}

#[test]
fn the_nearest_rescue_unfolds_the_mesh_steadily() {
    let rescue = Rescue::new();
    let mesh = &rescue.mesh;
    let frames: Vec<Field<Vector3>> = (0..FRAMES)
        .map(|k| rescue.points(k as f64 / (FRAMES - 1) as f64))
        .collect();
    // The crossed dual edges are exactly the folded ones.
    let crossings = |points: &Field<Vector3>| -> Vec<bool> {
        dual_lengths(points, mesh)
            .iter()
            .map(|l| l.s() < 0.0)
            .collect()
    };
    let ones = Field::from_fn(POINTS, |_| Scalar3::new(1.0));
    let folded: Vec<bool> = (&fold_map(&mesh.vertices, mesh) * &ones)
        .iter()
        .map(|f| f.s() < 0.0)
        .collect();
    assert_eq!(crossings(&frames[0]), folded);
    let crossed: Vec<usize> = frames
        .iter()
        .map(|p| crossings(p).iter().filter(|&&c| c).count())
        .collect();
    assert!(crossed[0] > 0 && crossed[FRAMES - 1] == 0, "{crossed:?}");
    assert!(
        crossed.windows(2).all(|pair| pair[1] <= pair[0]),
        "{crossed:?}"
    );
    // Every image on the sphere is held.
    let held = images(&frames[0]).zip_with(&images(&frames[FRAMES - 1]), |a, b| a - b);
    assert!(held.iter().all(|d| d.norm() < 1e-12));
    // numga's further check: at the rescue every pole lies inside its face.
    let last = &frames[FRAMES - 1];
    let sides = sides(last, &mesh.faces, &poles(last, &mesh.faces));
    assert!(sides.iter().all(|side| side.iter().all(|s| s.s() > 0.0)));
}

/// The mesh with one edge turned to join the other two corners of the faces beside it.
fn flip(mesh: &Mesh, edge: usize) -> Mesh {
    let [first, second] = beside(mesh)[edge];
    let [mut a, mut b] = mesh.edges[edge];
    let (c, d) = (
        opposite(mesh.faces[first], [a, b]),
        opposite(mesh.faces[second], [a, b]),
    );
    // The first face runs from `a` to `b`, counter-clockwise.
    let face = mesh.faces[first];
    let at = face
        .iter()
        .position(|&v| v == a)
        .expect("an end of the edge");
    if face[(at + 1) % 3] != b {
        (a, b) = (b, a);
    }
    let mut faces = mesh.faces.clone();
    faces[first] = [a, d, c];
    faces[second] = [d, b, c];
    Mesh::new(mesh.vertices.clone(), faces)
}

/// numga asserted a negative margin for its own draw of eight flips, which lands one flipped edge
/// on an edge already there (a mesh with four faces at one edge, which `Mesh` cannot hold), and
/// has since dropped the test as round-off dependent (numga 59483a85). The flips drawn here leave
/// a closed mesh of 90 distinct edges that no weights within their bounds make convex: -0.0032,
/// which scipy's `linprog` finds for this mesh too (to 2e-11), and every one of its conditions
/// is far from zero, so the margin does not hang on round-off. On numga's rescue mesh the barrier and `linprog` agree on the widest margin to
/// 1e-10, and the rescue and SLSQP's to 1e-9.
#[test]
fn a_mesh_that_is_no_hull_at_any_distances_has_no_rescue() {
    // The sphere's mesh with so many random edges flipped, from this seed.
    let (flips, seed) = (8, 6);
    let mut draws = rng(seed);
    let points = directions(POINTS);
    let mut mesh = Mesh::new(points.clone(), hull(&points));
    for _ in 0..flips {
        let edge = (draws.uniform() * mesh.edges.len() as f64) as usize;
        mesh = flip(&mesh, edge);
    }
    let (_, margin) = widest(&unit_rows(&fold_map(&points, &mesh)));
    assert!(margin < 0.0, "{margin}");
    // numga dropped its version of this test: its draw left two edges no weight folds, zero
    // conditions that the unit rows scaled into directions of round-off, which decided its
    // margin. Here every condition is a real one, far above round-off (the smallest row's
    // length is 0.06), so the unit rows scale no round-off up and the margin is the mesh's.
    let map = fold_map(&points, &mesh);
    let (rows, columns) = map.shape();
    let mut dense = vec![vec![0.0; columns]; rows];
    for (r, c, cell) in map.couplings() {
        dense[r][c] += cell.s();
    }
    let smallest = (dense.iter())
        .map(|row| row.iter().map(|x| x * x).sum::<f64>())
        .fold(f64::INFINITY, f64::min);
    assert!(smallest > 1e-3, "{smallest}");
    assert!(margin < -1e-3, "{margin}");
}

/// A row's length is read from its couplings, a column's repeated couplings summed into one
/// entry first: the fold map's rows have the lengths of its dense matrix's rows to the last
/// bit, and a map that splits an entry over two couplings has the lengths of the map that holds
/// it whole.
#[test]
fn row_lengths_are_those_of_the_dense_rows() {
    let points = directions(POINTS);
    let map = fold_map(&points, &Mesh::new(points.clone(), hull(&points)));
    let (rows, columns) = map.shape();
    let mut dense = vec![vec![0.0; columns]; rows];
    for (r, c, cell) in map.couplings() {
        dense[r][c] += cell.s();
    }
    #[allow(clippy::disallowed_methods)] // the reference: a dense row's length
    let expected = (dense.iter()).map(|row| row.iter().map(|x| x * x).sum::<f64>().sqrt());
    let lengths = row_lengths(&map);
    assert_eq!(lengths.len(), rows);
    assert!(lengths.iter().zip(expected).all(|(l, e)| l.s() == e));
    // A row of 3 and 4, the 4 as 1 + 3 in two couplings: its length is 5, where the squares
    // of the couplings would add up to 19.
    let s = Scalar3::new;
    let split = collect(
        vec![
            (0, 0, s(3.0)),
            (0, 1, s(1.0)),
            (1, 1, s(2.0)),
            (0, 1, s(3.0)),
        ],
        (2, 2),
    );
    let lengths = row_lengths(&split);
    assert_eq!([lengths.site(0).s(), lengths.site(1).s()], [5.0, 2.0]);
    let unit = row_lengths(&unit_rows(&split));
    assert!(unit.iter().all(|l| (l.s() - 1.0).abs() < 1e-15));
}
