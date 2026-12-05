//! The periodic strip of numga's `fluids/convection` and `fluids/saltfingers`: a layer of
//! triangles closed along its length, with the same layer opened at its seam; and the pullback
//! of a triangle's corner form to the vertices, which `fluids/electrokinetics` assembles its
//! operators by too.
//!
//! A field on the closed strip has one value per vertex around the loop. The triangles'
//! geometry cannot be read from places around a loop (the last column's triangles would reach
//! back across the whole layer), so numga opens the strip: the same triangles on one more
//! column of vertices, a period further along, placed in the plane. Geometry comes from the
//! opened strip, and is gathered onto the closed strip's vertices.
//!
//! **Where this differs from numga.** numga builds the two strips as two products,
//! `loops([n]) × chains([m])` and `chains([n + 1]) × chains([m])`, and pairs their triangles by
//! index. `Simplicial.product` sorts each edge of its base before it sweeps it, so the loop's
//! last edge `[n − 1, 0]` is swept as `[0, n − 1]`: the quads of the seam are cut along the
//! other diagonal than the opened strip's last column, and the `2 (m − 1)` triangles of the
//! seam have other corners in the two strips. numga's operators then put an opened triangle's
//! areas, gradients and flows on the vertices of another triangle there. Its forms stay
//! symmetric and their rows still sum to nothing, so its budget closes and none of its tests
//! notices, but the still layer is no steady state: the conduction of the linear temperature
//! profile is not zero at the seam (0.47 on 5 by 4 vertices, where the largest coupling of the
//! form is 5.6; `fixtures/numga_convection.txt`, `numga_seam`), and the stream function
//! `y (1 − y)` of a shear along the layer has a velocity across it there. Here the closed
//! strip is the opened one's triangles, each corner read around the loop: triangle `k` of both
//! has the same corners in the same order. [`Strip::numga_closed`] is numga's, for the tests
//! that show the difference.

use core::ops::Add;

use gax::field::{Field, SparseMap};
use gax::mesh::{Incidence, Topology};
use gax::{Extensor, pga2d};

/// A strip of triangles `along` columns of vertices around and `across` vertices from wall to
/// wall, closed along its length and opened at its seam. Vertex `row` of column `column` is
/// `column · across + row` in both, as numga's products number them.
pub struct Strip {
    /// The strip closed around the loop: `along · across` vertices.
    pub closed: Topology<3>,
    /// The same triangles in the same order on `(along + 1) · across` vertices: the first
    /// column again after the last, a period further along.
    pub opened: Topology<3>,
    pub along: usize,
    pub across: usize,
}

impl Strip {
    /// The strip of `along` columns of `across` vertices: the opened one is numga's
    /// `chains([along + 1]) × chains([across])`, the closed one its triangles with each corner
    /// read around the loop.
    ///
    /// # Panics
    /// If the strip has fewer than three columns or two vertices across: no simplicial complex.
    #[must_use]
    pub fn new(along: usize, across: usize) -> Self {
        let opened = Topology::<2>::chains(&[along + 1]).product(&Topology::chains(&[across]));
        let vertices = along * across;
        let around: Vec<[usize; 3]> = opened
            .simplices(2)
            .map(|corners| core::array::from_fn(|k| corners[k] % vertices))
            .collect();
        let closed = Topology::new(vertices, &around).unwrap_or_else(|e| panic!("the strip: {e}"));
        Strip {
            closed,
            opened,
            along,
            across,
        }
    }

    /// numga's closed strip, `loops([along]) × chains([across])`: the same vertices, and the
    /// same triangles but for the `2 (across − 1)` of the seam (the module's header).
    #[must_use]
    pub fn numga_closed(&self) -> Topology<3> {
        Topology::<2>::loops(&[self.along]).product(&Topology::chains(&[self.across]))
    }

    /// A field on the opened strip's vertices read on the closed strip's: its first columns
    /// (numga's `closing`).
    #[must_use]
    pub fn closing<V: Extensor>(&self, opened: &Field<V>) -> Field<V> {
        Field::from_fn(self.closed.len(0), |v| opened.site(v))
    }

    /// A field on the closed strip's vertices read on the opened strip's: the first column
    /// again after the last (numga's `opening`).
    #[must_use]
    pub fn opening<V: Extensor>(&self, closed: &Field<V>) -> Field<V> {
        let around = self.closed.len(0);
        Field::from_fn(self.opened.len(0), |v| closed.site(v % around))
    }

    /// The opened strip's vertices in the plane: the columns evenly along one `period`, the
    /// last a whole period from the first, the rows evenly over the unit depth.
    #[must_use]
    pub fn places(&self, period: f64) -> Vec<pga2d::Point> {
        let columns = (0..=self.along).map(|column| period * column as f64 / self.along as f64);
        let rows = |x: f64| {
            let height = |row: usize| row as f64 / (self.across - 1) as f64;
            (0..self.across).map(move |row| pga2d::Point::xy(x, height(row)))
        };
        columns.flat_map(rows).collect()
    }
}

/// The pullback of a form on each triangle's corners to the vertices (numga's `vertex_form`,
/// `cornersᵀ · diag(local) · corners` summed over both corners): `local(f, a, b)` of triangle
/// `f` couples its corner `b` to its corner `a`.
pub fn vertex_form<C: Copy + Add<Output = C>>(
    corners: &Incidence,
    mut local: impl FnMut(usize, usize, usize) -> C,
) -> SparseMap<C> {
    let pairs = (0..corners.outputs()).flat_map(|f| (0..9).map(move |ab| (f, ab / 3, ab % 3)));
    let cells = pairs.map(|(f, a, b)| (corners.site(f, a), corners.site(f, b), local(f, a, b)));
    SparseMap::from_triples(cells, (corners.inputs(), corners.inputs()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gax::pga2d::Scalar;

    #[test]
    fn the_two_strips_have_the_same_corners_triangle_by_triangle() {
        let strip = Strip::new(5, 4);
        assert_eq!((strip.closed.len(0), strip.opened.len(0)), (20, 24));
        assert_eq!(strip.closed.len(2), strip.opened.len(2));
        let pairs = strip.closed.simplices(2).zip(strip.opened.simplices(2));
        for (closed, opened) in pairs {
            assert!(closed.iter().zip(opened).all(|(c, o)| *c == o % 20));
        }
        // A cylinder, oriented, with the walls as its boundary.
        assert!(strip.closed.is_oriented() && strip.closed.is_pseudomanifold());
        assert_eq!(strip.closed.betti_numbers(), [1, 1, 0]);
        let walls: Vec<usize> = (0..5)
            .flat_map(|column| [4 * column, 4 * column + 3])
            .collect();
        assert_eq!(strip.closed.exterior(0), walls);
    }

    #[test]
    fn numgas_closed_strip_cuts_the_seam_along_the_other_diagonal() {
        // numga's product of a loop with a chain against the paired strip: all triangles are
        // the same but the 2 (m − 1) of the seam, and those are no reordering of the paired
        // ones: each seam quad is cut along its other diagonal.
        for (along, across) in [(4, 3), (5, 4), (96, 25)] {
            let strip = Strip::new(along, across);
            let numga = strip.numga_closed();
            let differing: Vec<usize> = (0..numga.len(2))
                .filter(|&f| numga.simplex(2, f) != strip.closed.simplex(2, f))
                .collect();
            assert_eq!(differing.len(), 2 * (across - 1));
            let seam = 2 * (along - 1) * (across - 1);
            assert!(differing.iter().copied().eq(seam..numga.len(2)));
            for f in differing {
                let sorted = |t: &Topology<3>| {
                    let mut corners = t.simplex(2, f).to_vec();
                    corners.sort_unstable();
                    corners
                };
                assert_ne!(sorted(&numga), sorted(&strip.closed), "triangle {f}");
            }
        }
        // numga's face 12 of 4 by 3, as the oracle lists it, and the paired strip's.
        let strip = Strip::new(4, 3);
        assert_eq!(strip.numga_closed().simplex(2, 12), &[0, 1, 10]);
        assert_eq!(strip.opened.simplex(2, 12), &[10, 9, 13]);
        assert_eq!(strip.closed.simplex(2, 12), &[10, 9, 1]);
    }

    #[test]
    fn fields_read_between_the_strips_and_the_places_tile_a_period() {
        let strip = Strip::new(4, 3);
        let places = strip.places(2.0);
        assert_eq!(places.len(), 15);
        assert_eq!(places[4], pga2d::Point::xy(0.5, 0.5));
        // The last column is the first, a period further along.
        let shift = pga2d::Point::direction(2.0, 0.0);
        assert!((0..3).all(|row| places[12 + row] == places[row] + shift));
        let numbered = Field::from_fn(12, |v| Scalar::<(), f64>::new(v as f64));
        let opened = strip.opening(&numbered);
        assert_eq!(opened.site(13).s(), 1.0);
        assert_eq!(strip.closing(&opened), numbered);
    }

    #[test]
    fn a_corner_form_pulls_back_to_the_vertices() {
        // One for every pair of corners: each vertex couples to each vertex as often as they
        // share a triangle, so a row sums to three times the triangles around its vertex.
        let strip = Strip::new(4, 3);
        let corners = strip.closed.incidence(2, 0);
        let form = vertex_form(&corners, |_, _, _| Scalar::<(), f64>::new(1.0));
        let ones = Field::from_fn(12, |_| Scalar::<(), f64>::new(1.0));
        let sums = &form * &ones;
        assert!((0..12).all(|v| sums.site(v).s() == 3.0 * count(&strip.closed, v) as f64));
    }

    /// The triangles around a vertex.
    fn count(topology: &Topology<3>, vertex: usize) -> usize {
        let triangles = topology.simplices(2);
        triangles
            .filter(|corners| corners.contains(&vertex))
            .count()
    }
}
