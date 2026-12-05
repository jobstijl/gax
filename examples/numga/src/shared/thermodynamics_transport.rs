//! What numga's transport examples on a flat conductor share (`thermocouple`,
//! `magnetotransport` and `paramagnetic_salt`): the algebra, its kinds and units, a
//! triangulated sheet, and a triangle's area and corner gradients, and the vertex operator of
//! a response.
//!
//! The algebra is numga's `Algebra("x+y+t-w0") * Algebra("s0")`: the projective spacetime of
//! the plane (`x`, `y` square to one, `t` to minus one, the weight `w` to zero) joined with a
//! degenerate direction `s` for entropy. A vector is a plane equation, extrinsic; a point is
//! an antivector, intrinsic (ADR-051), and holds a place (the duals of `x`, `y`, `w`) or an
//! amount (the duals of `t` and `s`: a charge and an entropy, a carrier's `Parcel`). The
//! electrochemical potential along `t` and the temperature along `s` are one `Potential`; its
//! fall along a spatial gradient is a `Drive`, a bivector; a parcel moving with a velocity is
//! a `Flux`, the join of the two, and the drives and the fluxes are complements, so a response
//! `Flux <- Drive` has an adjugate of its own type. The paramagnetic salt has a potential of
//! its own, the plane of the magnetic field with the temperature along `s`
//! (`MagneticPotential`, of two grades), and its complement for a state, a patch of turning
//! spin with an entropy (`MagneticState`); and its heat is the scalars' complement (`Whole`).
//!
//! numga derives its kinds from the two factor algebras (`within`, `touching`, `dual`); here
//! each is a `part` of the declaration, with the blades of each complement in its kind's
//! order. numga's `dual()` carries a sign on the blades that hold `t`; gax's is the
//! metric-free complement, so numga's `time = -t.dual()` is `t().dual()` here.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;
use gax::{pga2d, vga3d};

use crate::mesh::Mesh;

gax::algebra! {
    algebra transport "Planar projective spacetime with a degenerate direction for entropy, numga's `x+y+t-w0` times `s0`.";
    basis ex = 1, ey = 1, et = -1, ew = 0, es = 0;
    subalgebra pga2d as [ew, ex, ey];
    no Multivector;
    kind Scalar = [1];
    kind Plane = [ex, ey, et, ew, es] "A plane equation: it reads a point by `plane & point`.";
    kind Bivector = [exy, ext, exw, exs, eyt, eyw, eys, etw, ets, ews] "A field of spacetime with the drives; intrinsic, a join of three points with an amount.";
    kind Trivector = [etws, ewys, eyts, etyw, exws, etxs, extw, exys, eyxw, exyt] "The bivectors' complements; intrinsic, the join of two points: a side, a flux.";
    kind Point = [eytws, etxws, exyws, eyxts, exytw] intrinsic "A point, the vectors' complements in their order: the duals of `x y t w s`.";
    versor Turn = [1, exy] "A turn of the plane, and a carrier's scaled Hall rotor.";
    versor Boost = [1, ext] "A boost along `x`: an observer moving along the bar.";
    part Upright = [ex, ey] "A spatial plane: a gradient, a force.";
    part Potential = [et, es] "The electrochemical potential along `t` and the temperature along `s`.";
    part Drive = [ext, exs, eyt, eys] "A spatial gradient wedged with a potential.";
    part Magnetic = [exy] "The plane of a magnetic field.";
    part Flux = [ewys, etyw, exws, extw] intrinsic "A parcel swept along a direction: the drives' complements, the duals of `xt xs yt ys`.";
    part Spatial = [eytws, etxws] intrinsic "A direction of the plane, a velocity: the duals of `x` and `y`.";
    part Parcel = [exyws, exytw] intrinsic "An amount of charge and entropy: the duals of `t` and `s`.";
    part MagneticPotential = [exy, es] "A magnet's potential: the plane of the magnetic field and the temperature along `s`.";
    part MagneticState = [etws, exytw] intrinsic "A magnet's state, the complement of its potential: a patch of spin and an entropy, the duals of `xy` and `s`.";
    part Whole = [exytws] intrinsic "The scalars' complement, the dual of one: a cell's heat. With it declared a map from scalars has an adjugate.";
}

pub use transport::{
    Bivector, Boost, Drive, Flux, Magnetic, MagneticPotential, MagneticState, Parcel, Plane, Point,
    Potential, Scalar, Spatial, Trivector, Turn, Upright, Whole,
};

/// The planes `x = 0` and `y = 0`: they read a point's place.
pub fn x() -> Upright {
    Upright::new(1.0, 0.0)
}

pub fn y() -> Upright {
    Upright::new(0.0, 1.0)
}

/// The potentials along time and along entropy: they read a parcel's charge and its entropy.
pub fn t() -> Potential {
    Potential::new(1.0, 0.0)
}

pub fn s() -> Potential {
    Potential::new(0.0, 1.0)
}

/// The weight: it reads a point's.
pub fn w() -> Plane {
    Plane::new(0.0, 0.0, 0.0, 1.0, 0.0)
}

/// The unit directions across and up the plane (numga's `x.dual()`, `y.dual()`).
pub fn x_direction() -> Spatial {
    x().dual()
}

pub fn y_direction() -> Spatial {
    y().dual()
}

/// A unit of charge along time (numga's `-t.dual()`: its dual negates the blades holding `t`).
pub fn time() -> Parcel {
    t().dual()
}

/// A unit of entropy (numga's `s.dual()`).
pub fn entropy() -> Parcel {
    s().dual()
}

/// The origin, a point of weight one (numga's `w.dual()`).
pub fn origin() -> Point {
    w().dual()
}

/// A flat conductor: its triangles, and its vertices as places of the plane (to triangulate
/// and to draw) and as points of weight one of the algebra, the same places included
/// (PGA2D is the algebra's `w x y`).
#[derive(Clone, Debug)]
pub struct Sheet {
    pub topology: Topology<3>,
    pub places: Vec<pga2d::Point>,
    pub vertices: Field<Point>,
}

impl Sheet {
    /// The sheet of the places and triangles.
    ///
    /// # Panics
    /// If the triangles are not a simplicial complex on the places.
    #[must_use]
    pub fn new(places: Vec<pga2d::Point>, faces: &[[usize; 3]]) -> Self {
        let topology = Topology::new(places.len(), faces).unwrap_or_else(|e| panic!("{e}"));
        let vertices = places.iter().map(|p| p.include::<Point>()).collect();
        Sheet {
            topology,
            places,
            vertices,
        }
    }

    /// The Delaunay triangles of the places that `keep` accepts, counter-clockwise (numga's
    /// `shapes.delaunay` and `Simplicial.subset`; the crate's triangulation, which orders the
    /// triangles and cuts a square cell otherwise than scipy's).
    #[must_use]
    pub fn delaunay(places: &[pga2d::Point], keep: impl FnMut(&[usize; 3]) -> bool) -> Self {
        let flat = places
            .iter()
            .map(|p| vga3d::Vector::from(p.to_vector()))
            .collect();
        let mut faces = Mesh::triangulate(flat).faces;
        faces.retain(keep);
        Sheet::new(places.to_vec(), &faces)
    }

    /// Each triangle's corners.
    pub fn faces(&self) -> impl ExactSizeIterator<Item = [usize; 3]> + '_ {
        self.topology.simplices(2).map(|f| [f[0], f[1], f[2]])
    }

    /// Each triangle's centre in the plane.
    #[must_use]
    pub fn centres(&self) -> Vec<pga2d::Point> {
        self.faces()
            .map(|f| pga2d::Point::centroid(f.map(|v| self.places[v])))
            .collect()
    }

    /// Each triangle's area and its corners' simplex gradients (numga's `simplex_gradients`,
    /// `triangles`). The side facing a corner, joined with time and entropy, is the hyperplane
    /// of the potentials that vanish on that side whatever the charge and the entropy; divided
    /// by its reading of the corner it reads one there, and its spatial part is the gradient.
    /// The corners joined with time and entropy are twice the area.
    #[must_use]
    pub fn triangles(&self) -> (Field<Scalar>, [Field<Upright>; 3]) {
        let at = self.topology.incidence(2, 0);
        let corners = [0, 1, 2].map(|k| at.pick(k, &self.vertices));
        let unread = time() & entropy();
        let gradients = [0, 1, 2].map(|k| {
            Field::from_fn(at.outputs(), |f| {
                let side = corners[(k + 1) % 3].site(f) & corners[(k + 2) % 3].site(f);
                let hyperplane = side & unread;
                (hyperplane * (hyperplane & corners[k].site(f)).inverse()).cast::<Upright>()
            })
        });
        let areas = Field::from_fn(at.outputs(), |f| {
            let double = corners[0].site(f) & corners[1].site(f) & corners[2].site(f) & unread;
            Scalar::new(double.norm() / 2.0)
        });
        (areas, gradients)
    }
}

/// A material's response, drives to fluxes (numga's `Response`).
pub type Response = Flux<(Drive,)>;
/// The cell of a vertex operator: a vertex's potential to the parcel another gains or stores.
pub type Cell = Parcel<(Potential,)>;

/// The vertex operator of the triangles' responses (numga's `outflow`, the thermocouple's
/// `conductance`): each triangle's response, weighted by its area, pulled back through the
/// triangle's gradient. A corner's simplex gradient wedged with the vertex's potential is
/// the (negated) drive on the triangle; the adjugate gathers the fluxes into the parcels
/// leaving each vertex's dual cell. Its own adjugate where the responses are.
#[must_use]
pub fn outflow(
    sheet: &Sheet,
    areas: &Field<Scalar>,
    gradients: &[Field<Upright>; 3],
    responses: &Field<Response>,
) -> SparseMap<Cell> {
    let corners = sheet.topology.incidence(2, 0);
    let gradient = corners.assemble(|f, k| gradients[k].site(f) ^ Potential::slot());
    let weighted = SparseMap::from_diagonal(&responses.zip_with(areas, |r, a| r * a.s()));
    gradient.adjugate().compose(&weighted.compose(&gradient))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gax::ApproxEq;

    /// numga's units pair to one with the vectors they are the duals of (the oracle's
    /// `x & x.dual()`, `t & time`, …), and a place included from the plane reads its
    /// coordinates and weight one.
    #[test]
    fn the_units_read_one() {
        assert_eq!((x() & x_direction()).s(), 1.0);
        assert_eq!((y() & y_direction()).s(), 1.0);
        assert_eq!((t() & time()).s(), 1.0);
        assert_eq!((s() & entropy()).s(), 1.0);
        assert_eq!((w() & origin()).s(), 1.0);
        let p: Point = pga2d::Point::xy(0.3, -1.7).include();
        let built = origin() + Point::from(x_direction()) * 0.3 + Point::from(y_direction()) * -1.7;
        assert!(p.approx_eq(&built, 1e-15), "{p:?}");
        assert_eq!((t() & p).s(), 0.0);
        assert_eq!((s() & p).s(), 0.0);
    }

    /// A corner's gradient reads one from the facing side to the corner: paired with the
    /// offset from either other corner it is one, with the facing side's offset zero; the
    /// three sum to nothing; and the areas are the triangles'.
    #[test]
    fn a_gradient_reads_one_at_its_corner() {
        let places = [
            pga2d::Point::xy(0.0, 0.0),
            pga2d::Point::xy(2.0, 0.5),
            pga2d::Point::xy(0.5, 1.5),
            pga2d::Point::xy(2.5, 2.0),
        ];
        let sheet = Sheet::new(places.to_vec(), &[[0, 1, 2], [2, 1, 3]]);
        let (areas, gradients) = sheet.triangles();
        // By the shoelace rule: 2 * 1.5 - 0.5 * 0.5, and the same parallelogram's other half.
        assert!((areas.site(0).s() - 1.375).abs() < 1e-15);
        assert!((areas.site(1).s() - 1.375).abs() < 1e-15);
        for (f, face) in sheet.faces().enumerate() {
            let sum = (0..3).fold(Upright::zero(), |sum, k| sum + gradients[k].site(f));
            assert!(sum.approx_eq(&Upright::zero(), 1e-15));
            for k in 0..3 {
                let g = Plane::from(gradients[k].site(f));
                let corner = sheet.vertices.site(face[k]);
                let (a, b) = (
                    sheet.vertices.site(face[(k + 1) % 3]),
                    sheet.vertices.site(face[(k + 2) % 3]),
                );
                assert!(((g & (corner - a)).s() - 1.0).abs() < 1e-14);
                assert!((g & (b - a)).s().abs() < 1e-14);
            }
        }
    }
}
