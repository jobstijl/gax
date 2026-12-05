//! The math (numga's `core.py`): the algebra, the thermodynamic stiffness and the sound
//! speeds of the two fluids, a cavity's triangles, and the explicit steps of the two
//! components. No drawing.
//!
//! The algebra is numga's `Algebra("x+y+w0") * Algebra("m0s0")`: the projective plane (`x`,
//! `y` square to one, the weight `w` to zero) joined with two degenerate directions, `m` for
//! mass and `s` for entropy. A vector is a plane equation, extrinsic; a point is an
//! antivector, intrinsic (ADR-051), and holds a place (the duals of `x`, `y`, `w`) or an
//! amount (the duals of `m` and `s`: a `State`, a component's parcel). The chemical
//! potential along `m` and the temperature along `s` are one `Potential`; its fall along a
//! spatial gradient is a `Drive`, a bivector, whose commutator with a parcel is the push on
//! it; a parcel moving with a velocity is a `Flux`, the join of the two.
//!
//! The basis is in numga's order, so the complements agree; with no negative generator
//! numga's `dual()` is gax's metric-free `dual()`, blade for blade, with no sign to set
//! (checked against the oracle's numbers in the tests).

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;
use gax::pga2d;

gax::algebra! {
    algebra helium "The projective plane with degenerate directions for mass and entropy, numga's `x+y+w0` times `m0s0`.";
    basis ex = 1, ey = 1, ew = 0, em = 0, es = 0;
    subalgebra pga2d as [ew, ex, ey];
    no Multivector;
    kind Scalar = [1];
    kind Plane = [ex, ey, ew, em, es] "A plane equation: it reads a point by `plane & point`.";
    kind Bivector = [exy, exw, exm, exs, eyw, eym, eys, ewm, ews, ems] "The grade of the drives.";
    kind Trivector = [ewms, emys, eyws, ewym, exms, ewxs, exwm, exys, eyxm, exyw] "The bivectors' complements in their order: the join of two points, a side, a flux.";
    kind Point = [eywms, ewxms, exyms, eyxws, exywm] intrinsic "A point, the vectors' complements in their order: the duals of `x y w m s`.";
    part Upright = [ex, ey] "A spatial plane: a gradient.";
    part Potential = [em, es] "The chemical potential along `m` and the temperature along `s`.";
    part Drive = [exm, exs, eym, eys] "A spatial gradient wedged with a potential.";
    part Flux = [eyws, ewym, ewxs, exwm] intrinsic "A parcel swept along a direction: the drives' complements, the duals of `xm xs ym ys`.";
    part Spatial = [eywms, ewxms] intrinsic "A direction of the plane, a velocity: the duals of `x` and `y`.";
    part State = [eyxws, exywm] intrinsic "An amount of mass and entropy: the duals of `m` and `s`.";
}

#[cfg(test)]
pub use helium::Plane;
pub use helium::{Drive, Flux, Point, Potential, Scalar, Spatial, State, Upright};

/// The planes `x = 0` and `y = 0`: they read a point's place.
pub fn x() -> Upright {
    Upright::new(1.0, 0.0)
}

#[cfg_attr(not(test), allow(dead_code))] // the tests' drives
pub fn y() -> Upright {
    Upright::new(0.0, 1.0)
}

/// The potentials along mass and along entropy: they read a state's mass and its entropy.
pub fn m() -> Potential {
    Potential::new(1.0, 0.0)
}

pub fn s() -> Potential {
    Potential::new(0.0, 1.0)
}

/// A unit of mass and a unit of entropy (numga's `m.dual()`, `s.dual()`).
pub fn mass() -> State {
    m().dual()
}

pub fn entropy() -> State {
    s().dual()
}

/// A liquid's stiffness: a state's mass and entropy per volume to the chemical potential and
/// the temperature (numga's `Potential+ <- State-`).
pub type Stiffness = Potential<(State,)>;

/// The stiffness of a liquid (numga's `thermodynamic_stiffness`): compression at fixed
/// entropy per mass and heating at fixed density, two dyads, so it is its own adjugate
/// (Maxwell's symmetry) by its form.
#[must_use]
pub fn thermodynamic_stiffness(
    density: f64,
    first_sound: f64,
    temperature: f64,
    entropy_per_mass: f64,
    heat_capacity: f64,
) -> Stiffness {
    // A unit rise of the entropy per mass: the entropy added beyond what incoming mass
    // carries at fixed specific entropy.
    let heating = s() - m() * entropy_per_mass;
    m() * (m() & State::slot()) * (first_sound * first_sound / density)
        + heating * (heating & State::slot()) * (temperature / (heat_capacity * density))
}

/// The squared sound speeds of a liquid whose `parcels` of these `masses` are free to move
/// (numga's `sound_speeds`), ascending: the eigenvalues of the parcels' mobility form against
/// the compliance, two forms on the potentials.
#[must_use]
pub fn sound_speeds(stiffness: Stiffness, parcels: &[State], masses: &[f64]) -> [Scalar; 2] {
    let mobility = parcels
        .iter()
        .zip(masses)
        .map(|(&parcel, mass)| parcel * (Potential::slot() & parcel) * (1.0 / mass))
        .fold(State::<(Potential,)>::zero(), |sum, dyad| sum + dyad);
    let compliance = stiffness.inverse();
    let (speeds_squared, _) = (Potential::slot() & mobility).eigh(Potential::slot() & compliance);
    speeds_squared.map(Scalar::new)
}

/// A cavity: its triangles, and its vertices as places of the plane (to draw) and as points
/// of weight one of the algebra, the same places included (PGA2D is the algebra's `w x y`).
pub struct Cavity {
    pub topology: Topology<3>,
    pub places: Vec<pga2d::Point>,
    pub vertices: Field<Point>,
}

/// A rectangle of `width` by `height` on a grid of `n_rows` by `n_columns` vertices (numga's
/// `cavity`): the vertex of a row and a column is numbered `row * n_columns + column`.
#[must_use]
pub fn cavity(n_columns: usize, n_rows: usize, width: f64, height: f64) -> Cavity {
    let topology = Topology::<3>::grid([n_rows, n_columns]);
    let places: Vec<pga2d::Point> = (0..n_rows * n_columns)
        .map(|v| {
            let (row, column) = (v / n_columns, v % n_columns);
            pga2d::Point::xy(
                width * column as f64 / (n_columns - 1) as f64,
                height * row as f64 / (n_rows - 1) as f64,
            )
        })
        .collect();
    let vertices = places.iter().map(|p| p.include::<Point>()).collect();
    Cavity {
        topology,
        places,
        vertices,
    }
}

/// What the steps read of a cavity's triangles (numga's `triangle_geometry`): each triangle's
/// area, its corners' spatial simplex gradients, and each vertex's dual area, a third of
/// each of its triangles'.
pub struct Geometry {
    pub areas: Field<Scalar>,
    pub gradients: [Field<Upright>; 3],
    pub dual_areas: Field<Scalar>,
}

impl Cavity {
    /// The triangles' geometry by joins. The side facing a corner, joined with mass and
    /// entropy, is the hyperplane of the potentials that vanish on that side whatever the
    /// mass and the entropy; divided by its reading of the corner it reads one there, and its
    /// spatial part is the gradient. The corners joined with mass and entropy are twice the
    /// area.
    #[must_use]
    pub fn geometry(&self) -> Geometry {
        let topology = &self.topology;
        let at = topology.incidence(2, 0);
        let facing = topology.off(2, 0);
        let corners = [0, 1, 2].map(|k| at.pick(k, &self.vertices));
        let unread = mass() & entropy();
        let gradients = [0, 1, 2].map(|k| {
            let (from, to) = (
                facing[0].pick(k, &self.vertices),
                facing[1].pick(k, &self.vertices),
            );
            Field::from_fn(at.outputs(), |f| {
                let hyperplane = (from.site(f) & to.site(f)) & unread;
                (hyperplane * (hyperplane & corners[k].site(f)).inverse()).cast::<Upright>()
            })
        });
        let areas = Field::from_fn(at.outputs(), |f| {
            let double = corners[0].site(f) & corners[1].site(f) & corners[2].site(f) & unread;
            Scalar::new(double.norm() / 2.0)
        });
        let dual_areas = &topology.means::<Scalar>(2).reverse() * &areas;
        Geometry {
            areas,
            gradients,
            dual_areas,
        }
    }
}

/// The push of a drive on a parcel: their commutator, a spatial direction weighted by what
/// the parcel holds of the potential that falls (mass for the chemical potential, entropy
/// for the temperature).
#[must_use]
pub fn push(drive: Drive, parcel: State) -> Spatial {
    drive.commutator(parcel)
}

/// Two fluids in a cavity: the liquid's stiffness, the two components' parcels per volume
/// and their mass densities, and where the second component (the normal fluid) is clamped.
pub struct TwoFluids<'a> {
    pub cavity: &'a Cavity,
    pub stiffness: Stiffness,
    pub parcels: [State; 2],
    pub masses: [f64; 2],
    /// Per triangle: whether a porous wall holds the normal fluid still there.
    pub clamped: &'a [bool],
}

impl TwoFluids<'_> {
    /// The states every `stride` steps of `dt` from `state`, with a `supply` per volume and
    /// time, the first included (numga's `cavity_states`). Each step: the stiffness reads
    /// the potentials at the vertices; minus their gradient on a triangle, wedged with the
    /// potentials, is the drive; its push accelerates each component by what its parcel
    /// holds; the velocities joined with the parcels are the flux, and each corner's
    /// gradient wedged with it, weighted by the triangle's area, is what leaves that
    /// vertex's dual cell.
    #[must_use]
    pub fn states(
        &self,
        state: Field<State>,
        supply: &Field<State>,
        dt: f64,
        n_steps: usize,
        stride: usize,
    ) -> Vec<Field<State>> {
        let topology = &self.cavity.topology;
        let geometry = self.cavity.geometry();
        let corners = topology.incidence(2, 0);
        let n_faces = corners.outputs();
        // A vertex's potential to minus its share of the triangle's drive.
        let fall = corners.assemble(|f, k| -(geometry.gradients[k].site(f) ^ Potential::slot()));
        // A triangle's flux to what leaves each corner's dual cell, per unit of its area.
        let leaving = (0..n_faces).flat_map(|f| {
            let (geometry, corners) = (&geometry, &corners);
            (0..3).map(move |k| {
                let through: State<(Flux,)> = geometry.gradients[k].site(f) ^ Flux::slot();
                let share =
                    geometry.areas.site(f) * geometry.dual_areas.site(corners.site(f, k)).inverse();
                (corners.site(f, k), f, through * share.s())
            })
        });
        let outflow = SparseMap::from_triples(leaving, (topology.len(0), n_faces));
        // The superfluid moves freely everywhere; the normal fluid not where it is clamped.
        let mobility = |component: usize, f: usize| {
            let free = component == 0 || !self.clamped[f];
            f64::from(u8::from(free)) / self.masses[component]
        };
        let mut velocities = [0, 1].map(|_| Field::<Spatial>::zeros(n_faces));
        let mut state = state;
        let mut frames = Vec::with_capacity(n_steps / stride + 1);
        for step in 0..=n_steps {
            if step % stride == 0 {
                frames.push(state.clone());
            }
            let potentials = state.map(|held| self.stiffness.of(held));
            let drive: Field<Drive> = fall.of(&potentials);
            for (component, velocities) in velocities.iter_mut().enumerate() {
                let parcel = self.parcels[component];
                for (f, velocity) in velocities.sites_mut().iter_mut().enumerate() {
                    *velocity += push(drive.site(f), parcel) * (dt * mobility(component, f));
                }
            }
            let flux = velocities[0].zip_with(&velocities[1], |superfluid, normal| {
                (superfluid & self.parcels[0]) + (normal & self.parcels[1])
            });
            state = &state + &((supply - &outflow.of(&flux)) * dt);
        }
        frames
    }
}
