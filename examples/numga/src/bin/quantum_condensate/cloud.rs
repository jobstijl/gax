//! The math (numga's `core.py`): the algebra, a trap's triangles, the damped rotating
//! Gross-Pitaevskii steps and the triangles' phase windings. No drawing.
//!
//! The algebra is numga's `Algebra("x+y+") * Algebra("a+b+")`: the trap's plane joined with
//! the condensate's internal plane, all four generators squaring to one. A vector is a
//! plane, extrinsic: a gradient on `x y`, the wave on `a b`, whose norm is the root of the
//! density and whose direction is the phase. A point is an antivector, intrinsic (ADR-051):
//! a place of the trap is a combination of the duals of `x` and `y`. The imaginary unit is
//! the bivector `ab`: `wave * ab` is the wave a quarter turn on; and the trap's plane `xy`
//! turns a place by a quarter turn into the velocity of the rotating frame there,
//! `place.commutator(xy)`. With no degenerate generator numga's `dual()` is gax's `hodge()`.

use gax::field::{Field, SparseLu, SparseMap};
use gax::mesh::Topology;

gax::algebra! {
    algebra trap "The trap's plane joined with the condensate's internal phase plane, numga's `x+y+` times `a+b+`.";
    basis ex = 1, ey = 1, ea = 1, eb = 1;
    subalgebra vga2d as [ex, ey];
    no Multivector;
    kind Scalar = [1];
    kind Plane = [ex, ey, ea, eb] "A plane: a gradient, a wave.";
    kind Bivector = [exy, exa, exb, eya, eyb, eab] "A turning plane; intrinsic, the join of two points.";
    kind Point = [eyab, eaxb, exyb, eyxa] intrinsic "A point, the vectors' complements in their order: the duals of `x y a b`.";
    versor Phase = [1, eab] "A turn of the wave's plane with a scale: a phase rotor, the phase response.";
    part Upright = [ex, ey] "A plane of the trap: a gradient.";
    part Wave = [ea, eb] "The condensate's wave at a place.";
    part Turn = [eab] "The wave's plane: the imaginary unit, a phase's logarithm.";
    part Spin = [exy] "The trap's plane, in which the frame rotates.";
}

pub use trap::{Phase, Point, Scalar, Spin, Turn, Upright, Wave};

/// The planes `x = 0` and `y = 0`: they read a place.
pub fn x() -> Upright {
    Upright::new(1.0, 0.0)
}

pub fn y() -> Upright {
    Upright::new(0.0, 1.0)
}

/// The two directions of the wave's plane.
pub fn a() -> Wave {
    Wave::new(1.0, 0.0)
}

pub fn b() -> Wave {
    Wave::new(0.0, 1.0)
}

/// The wave's plane, the imaginary unit (numga's `mv.ab`).
pub fn ab() -> Turn {
    Turn::new(1.0)
}

/// The trap's plane (numga's `mv.xy`).
pub fn xy() -> Spin {
    Spin::new(1.0)
}

/// The place of a vector of the plane from the trap's centre (numga's
/// `horizontal * x + vertical * y`, the duals of `x` and `y`).
#[must_use]
pub fn place(v: gax::vga2d::Vector) -> Point {
    Upright::from_subalgebra(v).hodge()
}

/// A wave of an amplitude at a phase angle (numga's `amplitude * (exp(-ab angle / 2) >> a)`).
#[must_use]
pub fn wave_at(amplitude: Scalar, angle: Scalar) -> Wave {
    ((ab() * (-0.5 * angle.s())).exp() >> a()) * amplitude.s()
}

/// A map of the wave at a vertex to a wave: a cell of the operators.
pub type Cell = Wave<(Wave,)>;

/// The even element that is the phase response (numga's `phase_response`),
/// `(damping − ab) / (1 + damping²)`: the real-time precession of the phase, `−ab`, and the
/// thermal dissipation in one.
#[must_use]
#[cfg_attr(not(test), allow(dead_code))] // numga's element; the tests check the map against it
pub fn phase_element(damping: f64) -> Phase {
    Phase::new(damping, -1.0) * (1.0 / (1.0 + damping * damping))
}

/// The phase response as a map of the wave: its product with the even element, on the right
/// (numga's `Wave * phase_response`).
// FINDING: `Wave * Phase` is typed `Plane`: `Phase` is a kind, not a part, so the product
// is not chosen among the parts though it closes in `Wave`. A value casts back; a map has no
// cast (`Plane<(Wave,)>` to `Wave<(Wave,)>`), so the map is written by the element's two
// terms, through `Wave * Turn`, which lands in `Wave`. The tests check it is the product.
#[must_use]
pub fn phase_response(damping: f64) -> Cell {
    let share = 1.0 / (1.0 + damping * damping);
    Wave::slot() * (damping * share) - (Wave::slot() * ab()) * share
}

/// A trap's triangles and what the steps read of them (numga's `triangle_geometry`): each
/// triangle's area, its corners' simplex gradients, and each vertex's dual area, a third of
/// each of its triangles'.
pub struct Trap {
    pub topology: Topology<3>,
    pub vertices: Field<Point>,
    pub areas: Field<Scalar>,
    pub gradients: [Field<Upright>; 3],
    pub dual_areas: Field<Scalar>,
}

impl Trap {
    /// The trap of the triangles on the places. Two sides joined with the wave's plane are
    /// twice the triangle's area; the wave's plane joined with the side facing a corner, over
    /// that, is the corner's gradient.
    ///
    /// # Panics
    /// If a triangle is flat.
    #[must_use]
    pub fn new(topology: Topology<3>, vertices: Field<Point>) -> Trap {
        let edges = topology.d::<Scalar>(0).weigh(&vertices);
        let sides = topology.facets(2).read_all(&edges);
        let wave_plane = a().hodge() & b().hodge();
        let doubles = sides[0].zip_with(&sides[1], |first, second| (first & second) & wave_plane);
        let areas = doubles.map(|double| Scalar::new(double.antinorm() / 2.0));
        let gradients = [0, 1, 2].map(|k| {
            sides[k].zip_with(&doubles, |side, double| {
                ((wave_plane & side) * double.inverse()).cast::<Upright>()
            })
        });
        let dual_areas = &topology.means::<Scalar>(2).reverse() * &areas;
        Trap {
            topology,
            vertices,
            areas,
            gradients,
            dual_areas,
        }
    }

    /// Each triangle's `[3][3]` corner couplings gathered into an operator on the vertices
    /// (numga's `corner_assembly`).
    fn corner_assembly(&self, local: impl Fn(usize, usize, usize) -> Cell) -> SparseMap<Cell> {
        let corners = self.topology.incidence(2, 0);
        let n = self.topology.len(0);
        let triples = (0..corners.outputs()).flat_map(|f| {
            let (corners, local) = (&corners, &local);
            (0..9).map(move |ij| {
                let (i, j) = (ij / 3, ij % 3);
                (corners.site(f, i), corners.site(f, j), local(f, i, j))
            })
        });
        SparseMap::from_triples(triples, (n, n))
    }

    /// The whole of a density over the dual cells: the atoms of a wave.
    #[must_use]
    pub fn atom_count(&self, wave: &Field<Wave>) -> Scalar {
        let cells = self.dual_areas.iter().zip(wave.iter());
        cells.map(|(area, wave)| area * wave.norm_squared()).sum()
    }
}

/// What a condensate's steps keep (numga builds them at the head of `condensate_states`):
/// the linear part of the energy's derivative, the two sides of the Crank-Nicolson step, the
/// implicit one factored once, and the phase response.
pub struct Condensate<'a> {
    trap: &'a Trap,
    repulsion: f64,
    linear_energy: SparseMap<Cell>,
    explicit: SparseMap<Cell>,
    implicit: SparseLu<Wave, f64, Wave>,
    phase_response: Cell,
}

impl<'a> Condensate<'a> {
    /// The condensate in a trap of this potential at the vertices, with a contact
    /// `repulsion`, in a frame at the `rotation` rate, with thermal `damping`, stepped by
    /// `time_step`.
    ///
    /// The kinetic energy couples the corners' gradients through the unit mobility (a
    /// gradient's dual is the flow it drives); the frame's drag advects the wave along the
    /// quarter-turn velocity of each triangle's centre, times the wave's quarter turn `ab`.
    /// The energy's rate is the energy's derivative through the phase response.
    ///
    /// # Panics
    /// If the implicit operator is singular.
    #[must_use]
    pub fn new(
        trap: &'a Trap,
        trap_potential: &Field<Scalar>,
        repulsion: f64,
        rotation: f64,
        damping: f64,
        time_step: f64,
    ) -> Condensate<'a> {
        let centres = trap.topology.means::<Scalar>(2).weigh(&trap.vertices);
        let drag_velocities = centres.map(|centre| centre.commutator(xy()));
        let local_energy = |f: usize, i: usize, j: usize| -> Cell {
            let (to, from) = (trap.gradients[i].site(f), trap.gradients[j].site(f));
            let kinetic = (to & from.hodge()) * trap.areas.site(f) * 0.5;
            let advection = (from & drag_velocities.site(f)) * trap.areas.site(f) * (1.0 / 3.0);
            Wave::slot() * kinetic.s() - (Wave::slot() * ab()) * (rotation * advection.s())
        };
        let phase_response = phase_response(damping);
        let held = trap
            .dual_areas
            .zip_with(trap_potential, |area, potential| area * potential);
        let linear_energy = &SparseMap::from_diagonal(&held.map(|held| Wave::slot() * held.s()))
            + &trap.corner_assembly(local_energy);
        let responded = held.map(|held| phase_response * held.s());
        let energy_rate = &SparseMap::from_diagonal(&responded)
            + &trap.corner_assembly(|f, i, j| phase_response.of(local_energy(f, i, j)));
        let mass = SparseMap::from_diagonal(
            &trap
                .dual_areas
                .map(|area| Wave::slot() * (area.s() / time_step)),
        );
        let half_rate = &energy_rate * 0.5;
        Condensate {
            trap,
            repulsion,
            linear_energy,
            explicit: &mass - &half_rate,
            implicit: (&mass + &half_rate).factor().expect("a step short enough"),
            phase_response,
        }
    }

    /// One step (the body of numga's `condensate_states`): the kinetic, trap and drag terms
    /// by Crank-Nicolson, the contact repulsion less the chemical potential explicitly, and
    /// the wave scaled back to one atom. Subtracting the chemical potential of the moment
    /// keeps the atoms and stops the phase's common precession.
    #[must_use]
    pub fn step(&self, wave: &Field<Wave>) -> Field<Wave> {
        let dual_areas = &self.trap.dual_areas;
        let repelled = wave.zip_with(dual_areas, |wave, area| {
            wave * (area.s() * self.repulsion * wave.norm_squared())
        });
        let energy_wave = &self.linear_energy.of(wave) + &repelled;
        let chemical_potential: Scalar = wave
            .iter()
            .zip(energy_wave.iter())
            .map(|(wave, slope)| wave | slope)
            .sum();
        let nonlinear = wave.zip_with(dual_areas, |wave, area| {
            let excess = self.repulsion * wave.norm_squared() - chemical_potential.s();
            self.phase_response.of(wave) * (area.s() * excess)
        });
        let unnormalized = self.implicit.solve(&(&self.explicit.of(wave) - &nonlinear));
        let scale = self.trap.atom_count(&unnormalized).sqrt().inverse();
        unnormalized.map(|wave| wave * scale.s())
    }

    /// The wave every `stride` steps over `n_steps`, the first included.
    #[must_use]
    pub fn states(&self, wave: Field<Wave>, n_steps: usize, stride: usize) -> Vec<Field<Wave>> {
        let mut frames = vec![wave.clone()];
        let mut wave = wave;
        for index in 1..=n_steps {
            wave = self.step(&wave);
            if index % stride == 0 {
                frames.push(wave.clone());
            }
        }
        frames
    }
}

/// The phase's winding around each triangle, in whole turns (numga's `triangle_windings` with
/// its reading by `~ab`): the logarithms of the unit rotors from each edge's tail to its
/// head, summed around the triangle's boundary. No angle is unwrapped.
#[must_use]
pub fn triangle_windings(topology: &Topology<3>, wave: &Field<Wave>) -> Field<Scalar> {
    let ends = topology.incidence(1, 0);
    let (tails, heads) = (ends.pick(0, wave), ends.pick(1, wave));
    let edge_turns: Field<Turn> = tails.zip_with(&heads, |tail, head| {
        (tail * head).unit().log().cast::<Turn>()
    });
    let around = topology.facets(2).read_all(&edge_turns);
    Field::from_fn(around[0].len(), |f| {
        let turns = around[0].site(f) + around[1].site(f) + around[2].site(f);
        (turns | ab().reverse()) * (1.0 / core::f64::consts::TAU)
    })
}

/// The number of vortices within each radius of the trap's centre (numga's `vortex_counts`):
/// the triangles whose winding passes the threshold either way, by their centres' distance.
#[must_use]
pub fn vortex_counts(trap: &Trap, wave: &Field<Wave>, radii: &[f64], threshold: f64) -> Vec<usize> {
    let centres = trap.topology.means::<Scalar>(2).weigh(&trap.vertices);
    let turns = triangle_windings(&trap.topology, wave);
    let distances: Vec<f64> = (0..turns.len())
        .filter(|&f| turns.site(f).s().abs() > threshold)
        .map(|f| centres.site(f).norm())
        .collect();
    radii
        .iter()
        .map(|radius| {
            distances
                .iter()
                .filter(|&distance| distance <= radius)
                .count()
        })
        .collect()
}
