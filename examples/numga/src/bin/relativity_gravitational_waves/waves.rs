//! The math of the waves as a field: the lattice's history turned into a smooth strain read in
//! the frames, the connection it gives, and what moves through it: light, spring-bound masses
//! and the stretch of the Hopf circles. No drawing.
//!
//! A strain maps each step at the origin to the plane that reads its stretch. It blends across
//! a tetrahedron by the corner weights that the simplex gradients read, and between the stored
//! levels linearly in time. Light and masses roll their frames along great circles while the
//! wave's connection turns and squeezes their headings and velocities.

// numga's math whole; the picture draws from part of it, and the tests run all of it.
#![cfg_attr(not(test), allow(dead_code))]

use crate::regge::Space;
use crate::sphere::{
    Motor, Plane, Point, Rate, Rolling, Scalar, Step, Strain, Stretching, Through, base_point,
    frame, moving, origin, polar, rolled, round_circle, round_step, s3, translating, turning,
};
use gax::field::Field;
use gax::mesh::{Incidence, Topology};
use gax_numga_examples::signal::phasor;

/// The wave at one place and time, in the frame there.
#[derive(Clone, Copy, Debug)]
pub struct Local {
    pub strain: Strain,
    /// The strain's rate of change in time.
    pub strain_rate: Strain,
    /// The trace of the strain.
    pub trace: f64,
    /// Half the spatial curl of the strain: a turn of the frame along each step.
    pub turn: Rolling,
}

impl Local {
    /// No wave: the round sphere.
    pub fn still() -> Local {
        Local {
            strain: Strain::zero(),
            strain_rate: Strain::zero(),
            trace: 0.0,
            turn: Rolling::zero(),
        }
    }

    /// The stretch of the steps at the origin.
    pub fn stretch(&self) -> Stretching {
        translating().of(self.strain)
    }

    /// The squeeze of a velocity as the slices of constant time stretch: half the strain's rate.
    pub fn squeeze(&self) -> Stretching {
        translating().of(self.strain_rate) * 0.5
    }

    /// The perturbed connection: the strain stretches the translating step, bends the frame's
    /// own turn, and adds its curl.
    pub fn connection(&self) -> Rolling {
        let (step, stretch) = (Step::slot(), self.stretch());
        moving().of(step + stretch * 0.5)
            + turning().of(step - stretch * 2.0 + step * (self.trace * 0.5))
            + self.turn
    }

    /// The step on the round sphere that a unit of the wave's own length along `heading` is.
    pub fn round_step(&self, heading: Step) -> Step {
        heading - self.stretch().of(heading) * 0.5
    }

    /// The change of a heading or a velocity per unit of arc as the connection carries it.
    pub fn carried(&self, heading: Step) -> Step {
        let rolling = self.connection().of(self.round_step(heading));
        -heading.commutator(rolling).cast::<Step>()
    }

    /// The change of a ray's heading per unit of arc, run forward in time.
    pub fn heading_change(&self, heading: Step) -> Step {
        self.carried(heading) - self.squeeze().of(heading)
    }

    /// The same for a sight line, run backward in time from the eye: the squeeze changes sign.
    pub fn sight_change(&self, heading: Step) -> Step {
        self.carried(heading) + self.squeeze().of(heading)
    }
}

/// A wave to move through: the wave at a place inside tetrahedron `tet`, at a time.
pub trait Wavefield: Sync {
    fn local(&self, tet: usize, place: Point, time: f64) -> Local;
}

/// No wave.
pub struct Still;

impl Wavefield for Still {
    fn local(&self, _: usize, _: Point, _: f64) -> Local {
        Local::still()
    }
}

/// The squared frequency of the round three-sphere's lowest gravitational wave.
pub const QUADRUPOLE_FREQUENCY_SQUARED: f64 = 8.0;

/// The round three-sphere's lowest gravitational wave, exact: a strain that stretches `x` and
/// squeezes `y` in every frame, swinging at `√8` (numga's `quadrupole_source`, which exists
/// there as shader code only).
pub struct Quadrupole {
    pub swing: f64,
}

/// The strain that stretches along `x` and squeezes along `y`.
pub fn quadrupole_pattern() -> Strain {
    let (x, y) = (Through::new(1.0, 0.0, 0.0), Through::new(0.0, 1.0, 0.0));
    x * (x & Step::slot()) - y * (y & Step::slot())
}

impl Wavefield for Quadrupole {
    fn local(&self, _: usize, _: Point, time: f64) -> Local {
        let frequency = crate::regge::root(QUADRUPOLE_FREQUENCY_SQUARED);
        let phase = phasor(frequency * time);
        Local {
            strain: quadrupole_pattern() * (2.0 * self.swing * phase.e20()),
            strain_rate: quadrupole_pattern() * (-2.0 * self.swing * frequency * phase.e01()),
            ..Local::still()
        }
    }
}

/// The tetrahedron holding each place: the one whose chart hyperplane reads the place largest
/// (the planes are the facets of the convex hull, and a ray from the centre leaves the hull
/// through the facet that reads it largest; numga asks a k-d tree the same question).
pub struct Locator {
    radial: Vec<Plane>,
}

impl Locator {
    pub fn new(space: &Space) -> Locator {
        Locator {
            radial: space.radial.clone(),
        }
    }

    pub fn tet(&self, place: Point) -> usize {
        let readings = self.radial.iter().map(|r| (*r & place).s());
        let best = readings
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |best, (t, reading)| {
                if reading > best.1 { (t, reading) } else { best }
            });
        best.0
    }
}

/// A stored history of the lattice's waves, as vertex strains, their rates and traces and the
/// tetrahedra's curl turns at evenly spaced levels of time, all in the left-isoclinic frames.
pub struct Waves {
    pub first_time: f64,
    pub level_step: f64,
    /// The simplex gradients of each tetrahedron and its corners' vertices.
    gradients: Vec<[Plane; 4]>,
    corners: Incidence,
    /// `[level][vertex]`.
    pub strains: Vec<Field<Strain>>,
    pub strain_rates: Vec<Field<Strain>>,
    pub traces: Vec<Field<Scalar>>,
    /// `[level][tetrahedron]`.
    pub turns: Vec<Field<Rolling>>,
}

/// The lattice's change of squared lengths as a strain field: each tetrahedron's change of
/// cone metric pulled into its midpoint frame, averaged to the vertices, and half the curl of
/// the vertex strains on each tetrahedron.
pub struct StrainField {
    edges: Incidence,
    corners: Incidence,
    /// Each tetrahedron's cone basis pulled into its midpoint frame, edge by edge. The
    /// projection onto strains drops the radial part, across the tangent steps at the origin.
    pulled: Vec<[Strain; 6]>,
    /// Each tetrahedron's simplex gradients pulled into its midpoint frame.
    corner_planes: Vec<[Through; 4]>,
    /// The number of tetrahedra at each vertex.
    counts: Vec<f64>,
}

impl StrainField {
    pub fn new(space: &Space, vertices: &Field<Point>) -> StrainField {
        let topology = &space.topology;
        let corners = topology.incidence(3, 0);
        let middles = &topology.means::<Scalar>(3) * vertices;
        let frames: Vec<Motor> = middles.iter().map(frame).collect();
        let pulled = (0..topology.len(3))
            .map(|t| {
                let steps = frames[t] >> Step::slot().cast::<Point>();
                space.cone_basis[t]
                    .map(|basis| (frames[t].inverse() >> basis.of(steps)).cast::<Through>())
            })
            .collect();
        let corner_planes = (0..topology.len(3))
            .map(|t| space.gradients[t].map(|g| (frames[t].inverse() >> g).cast::<Through>()))
            .collect();
        let mut counts = vec![0.0; topology.len(0)];
        for t in 0..topology.len(3) {
            for &v in corners.sites_of(t) {
                counts[v] += 1.0;
            }
        }
        StrainField {
            edges: topology.incidence(3, 1),
            corners,
            pulled,
            corner_planes,
            counts,
        }
    }

    /// The vertex strains of `changes` of the squared lengths, and the tetrahedra's curl turns.
    pub fn of(&self, changes: &Field<Scalar>) -> (Field<Strain>, Field<Rolling>) {
        let mut at_vertices = vec![Strain::zero(); self.counts.len()];
        for (t, pulled) in self.pulled.iter().enumerate() {
            let strain = (0..6).fold(Strain::zero(), |sum, k| {
                sum + pulled[k] * changes.site(self.edges.site(t, k)).s()
            });
            for &v in self.corners.sites_of(t) {
                at_vertices[v] += strain * self.counts[v].recip();
            }
        }
        // The pulled-back gradients wedged with the corners' strains: half the strain's curl.
        let turns = Field::from_fn(self.pulled.len(), |t| {
            (0..4).fold(Rolling::zero(), |sum, j| {
                let strain = at_vertices[self.corners.site(t, j)];
                sum + (self.corner_planes[t][j] ^ strain).cast::<s3::Bivector>() * 0.5
            })
        });
        (at_vertices.into_iter().collect(), turns)
    }
}

impl Waves {
    /// The history of `levels`, each the squared lengths' changes and their rates, the first at
    /// `first_time` and `level_step` apart.
    pub fn new(
        space: &Space,
        vertices: &Field<Point>,
        levels: &[(Field<Scalar>, Field<Scalar>)],
        first_time: f64,
        level_step: f64,
    ) -> Waves {
        let field = StrainField::new(space, vertices);
        let (strains, turns): (Vec<_>, Vec<_>) = levels.iter().map(|l| field.of(&l.0)).unzip();
        let strain_rates = levels.iter().map(|l| field.of(&l.1).0).collect();
        let traces = strains
            .iter()
            .map(|s: &Field<Strain>| s.map(|s| Scalar::new(translating().of(s).trace())))
            .collect();
        Waves {
            first_time,
            level_step,
            gradients: space.gradients.clone(),
            corners: field.corners,
            strains,
            strain_rates,
            traces,
            turns,
        }
    }
}

impl Wavefield for Waves {
    /// The corner weights that the simplex gradients read, and linear weights in time.
    fn local(&self, tet: usize, place: Point, time: f64) -> Local {
        let level = (time - self.first_time) / self.level_step;
        let early = (level.max(0.0) as usize).min(self.strains.len() - 2);
        let share = level - early as f64;
        let gradients = &self.gradients[tet];
        let unit = gradients[0] + gradients[1] + gradients[2] + gradients[3];
        let whole = (unit & place).s();
        let mut local = Local::still();
        for (j, gradient) in gradients.iter().enumerate() {
            let vertex = self.corners.site(tet, j);
            let weight = (*gradient & place).s() / whole;
            let (before, after) = (weight * (1.0 - share), weight * share);
            local.strain += self.strains[early].site(vertex) * before
                + self.strains[early + 1].site(vertex) * after;
            local.strain_rate += self.strain_rates[early].site(vertex) * before
                + self.strain_rates[early + 1].site(vertex) * after;
            local.trace += self.traces[early].site(vertex).s() * before
                + self.traces[early + 1].site(vertex).s() * after;
        }
        local.turn =
            self.turns[early].site(tet) * (1.0 - share) + self.turns[early + 1].site(tet) * share;
        local
    }
}

/// The places of a ray after each of `n_steps` midpoint steps of arc length `step` through the
/// waves, from `start` along `heading` at `time` (numga's `light`, step for step: the heading is
/// renormalized after a change that has a part along it, which leaves the scheme of the first
/// order in the step, with a small share; see the test of the sight lines).
pub fn light<W: Wavefield>(
    locator: &Locator,
    waves: &W,
    start: Point,
    heading: Step,
    time: f64,
    step: f64,
    n_steps: usize,
) -> Vec<Point> {
    // The heading's change and the round rolling step at a place.
    let turning_and_rolling = |place: Point, heading: Step, time: f64| {
        let local = waves.local(locator.tet(place), place, time);
        (local.heading_change(heading), local.round_step(heading))
    };
    let (mut place, mut heading, mut time) = (start, heading, time);
    let mut path = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        let (start_change, start_rolling) = turning_and_rolling(place, heading, time);
        let half_heading = (heading + start_change * (step / 2.0)).normalized();
        let half_place = rolled(place, start_rolling, step / 2.0);
        let (change, rolling) = turning_and_rolling(half_place, half_heading, time + step / 2.0);
        heading = (heading + change * step).normalized();
        place = rolled(place, rolling, step);
        time += step;
        path.push(place);
    }
    path
}

/// Spring-bound unit masses in the waves: their bonds with the springs' rest lengths,
/// stiffnesses and dampings, and their state.
pub struct Crystal<'a, const N: usize> {
    pub bonds: &'a Topology<N>,
    pub rest: Field<Scalar>,
    pub stiffness: Field<Scalar>,
    pub damping: Field<Scalar>,
    /// Where set, the masses move only across the Hopf circles of this turn, and the springs
    /// read the distances between the masses' circles.
    pub circling: Option<Rate>,
    pub positions: Field<Point>,
    pub velocities: Field<Step>,
    /// The bonds' proper lengths at the last step.
    pub lengths: Field<Scalar>,
    pub time: f64,
}

/// A step less its part along `fibre`.
fn across(step: Step, fibre: Step) -> Step {
    step - fibre * (polar().of(fibre) & step)
}

/// A bond's step in its tail's frame from the tail to the nearest point of the head's Hopf
/// circle under `circling`, and the direction of the tail's own circle in that frame.
pub fn circle_gap(tail: Point, head: Point, circling: Rate) -> (Step, Step) {
    let tail_fibre = base_point(tail, circling);
    let rise = (polar().of(tail_fibre) & round_step(tail, head)).s();
    // A turn by `circling` carries every point along its circle at twice the speed of the
    // origin's step under it.
    let speed = 2.0 * origin().commutator(circling).norm();
    let nearest = (circling * (rise / speed)).exp() >> head;
    (round_step(tail, nearest), tail_fibre)
}

impl<const N: usize> Crystal<'_, N> {
    /// One step of symplectic Euler.
    pub fn step<W: Wavefield>(&mut self, locator: &Locator, waves: &W, step: f64) {
        let locals: Vec<Local> = self
            .positions
            .iter()
            .map(|p| waves.local(locator.tet(p), p, self.time))
            .collect();
        let mut forces = vec![Step::zero(); self.positions.len()];
        let mut lengths = Vec::with_capacity(self.bonds.len(1));
        for (e, bond) in self.bonds.simplices(1).enumerate() {
            let (tail, head) = (bond[0], bond[1]);
            let (from, to) = (self.positions.site(tail), self.positions.site(head));
            // The tail's connection applied to the bond's round step is its proper separation.
            let proper = |gap: Step| {
                origin()
                    .commutator(locals[tail].connection().of(gap))
                    .cast::<Step>()
            };
            let separation = match self.circling {
                None => proper(round_step(from, to)),
                Some(circling) => {
                    let (gap, tail_fibre) = circle_gap(from, to, circling);
                    across(proper(gap), tail_fibre)
                }
            };
            let length = separation.norm();
            let (rest, previous) = (self.rest.site(e).s(), self.lengths.site(e).s());
            // The spring and its dashpot act along the separation.
            let pull = (self.stiffness.site(e).s() * (length - rest)
                + self.damping.site(e).s() * (length - previous) / step)
                / length;
            forces[tail] += separation * pull;
            forces[head] -= separation * pull;
            lengths.push(Scalar::new(length));
        }
        let fibre = |place: Point| self.circling.map(|circling| base_point(place, circling));
        let moved = (0..self.positions.len()).map(|v| {
            let (place, velocity, local) =
                (self.positions.site(v), self.velocities.site(v), &locals[v]);
            let carried = velocity + local.carried(velocity) * step;
            let pushed = carried - local.squeeze().of(carried) * step + forces[v] * step;
            match fibre(place) {
                None => (rolled(place, local.round_step(pushed), step), pushed),
                Some(fibre) => {
                    // The step along the mass's own circle is taken out of its velocity and
                    // of its rolling.
                    let pushed = across(pushed, fibre);
                    let rolling = across(local.round_step(pushed), fibre);
                    (rolled(place, rolling, step), pushed)
                }
            }
        });
        let (positions, velocities): (Vec<Point>, Vec<Step>) = moved.unzip();
        self.positions = positions.into_iter().collect();
        self.velocities = velocities.into_iter().collect();
        self.lengths = lengths.into_iter().collect();
        self.time += step;
    }

    /// The positions and the bonds' proper strains at each of `times`, stepping by `step`.
    pub fn states<W: Wavefield>(
        &mut self,
        locator: &Locator,
        waves: &W,
        step: f64,
        times: &[f64],
    ) -> Vec<(Field<Point>, Field<Scalar>)> {
        let mut states = Vec::with_capacity(times.len());
        for &target in times {
            while self.time < target - step / 2.0 {
                self.step(locator, waves, step);
            }
            let strains = self.lengths.zip_with(&self.rest, |length, rest| {
                Scalar::new(length.s() / rest.s() - 1.0)
            });
            states.push((self.positions.clone(), strains));
        }
        states
    }
}

/// The relative stretch of the metric along `direction`, averaged over `n_samples` points of
/// the Hopf circle over `base`.
#[allow(clippy::too_many_arguments)] // numga's signature
pub fn stretch<W: Wavefield>(
    waves: &W,
    locator: &Locator,
    base: Step,
    direction: Step,
    turn: Motor,
    n_turns: usize,
    n_samples: usize,
    time: f64,
) -> f64 {
    // The strain against the round duality reads the fractional stretch of a length.
    let round = 2.0 * (polar().of(direction) & direction).s();
    let places = round_circle(base, turn, n_turns, n_samples);
    let readings = places.iter().map(|&place| {
        let strain = waves.local(locator.tet(place), place, time).strain;
        (strain.of(direction) & direction).s() / round
    });
    readings.sum::<f64>() / n_samples as f64
}
