//! The math (numga's `core.py`): the energy of a chiral magnet's spins, the effective field,
//! the damped rotor steps and the triangles' topological charge. No drawing.
//!
//! The kinds are space's (`gax::vga3d`), with numga's reading: a vector is a plane, extrinsic;
//! a bivector is a turning plane, a magnetic field; a spin is an intrinsic vector, the patch
//! a moment turns in; and a step along the film is an intrinsic bivector, the dual of the
//! plane across it. A field pairs with a spin directly, `field & spin`.

use gax::field::Field;
use gax::mesh::Topology;
use gax::{Unit, vga3d};
use gax_numga_examples::rng::{Draw, Rng};

/// A number (numga's `Scalar+`).
pub type Scalar = vga3d::Scalar;
/// A plane of space: a gradient (numga's `Plane`, `Vector+`).
pub type Plane = vga3d::Vector;
/// A step along the film: a bond, a drift (numga's `Point`, `Antivector-`).
pub type Point = vga3d::intrinsic::Bivector;
/// A spin (numga's `Spin`, `Antibivector-`).
pub type Spin<S = ()> = vga3d::intrinsic::Vector<S>;
/// A magnetic field, a turning rate (numga's `Field`, `Bivector+`).
pub type Magnetic<S = ()> = vga3d::Bivector<S>;
/// A turn of space (numga's `Rotor+`).
pub type Rotor = Unit<vga3d::Rotor>;

/// The film's plane: a field across the film turns spins in it (numga's `film`).
#[must_use]
pub fn film() -> Magnetic {
    Magnetic::new(0.0, 0.0, 1.0)
}

/// Isotropic exchange: the field a neighbour's spin exerts (numga's `exchange`, the spins'
/// dual).
#[must_use]
pub fn exchange() -> Magnetic<(Spin,)> {
    <Spin>::slot().hodge()
}

/// What a frame of the dynamics runs under: the applied field, the current's drift and the
/// time step of its substeps.
#[derive(Clone, Copy, Debug)]
pub struct Drive {
    pub applied: Magnetic,
    pub drift: Point,
    pub time_step: f64,
}

/// A magnet's lattice: its triangles, the carrier rotor of each bond, and what the drift
/// term reads of the triangles (numga passes `topology`, `bonds` and `carriers` to every
/// function and derives the rest at the start of `dynamics`).
pub struct Magnet {
    pub topology: Topology<3>,
    /// The step along each bond, from its tail to its head.
    #[cfg_attr(not(test), allow(dead_code))] // numga's, the tests use it
    pub bonds: Field<Point>,
    /// The rotor that carries a spin from each bond's tail to its head.
    pub carriers: Vec<Rotor>,
    /// Each bond's tail and head, and each triangle's corners.
    ends: Vec<[usize; 2]>,
    corners: Vec<[usize; 3]>,
    /// Each triangle's corner gradients and its area, and each vertex's dual area.
    gradients: Vec<[Plane; 3]>,
    areas: Vec<f64>,
    dual_areas: Vec<f64>,
}

impl Magnet {
    /// The magnet on the triangles with these bond steps and carriers.
    ///
    /// # Panics
    /// If a triangle is flat.
    #[must_use]
    pub fn new(topology: Topology<3>, bonds: Field<Point>, carriers: Vec<Rotor>) -> Magnet {
        let sides = topology.facets(2).read_all(&bonds);
        let patches = sides[0].zip_with(&sides[1], |a, b| (a & b) * 0.5);
        // Each corner's simplex gradient: the side facing it over twice the triangle's patch.
        let gradients: Vec<[Plane; 3]> = (0..topology.len(2))
            .map(|f| [0, 1, 2].map(|k| (sides[k].site(f) | patches.site(f).inverse()) * 0.5))
            .collect();
        let areas: Vec<f64> = patches.iter().map(|p| p.norm()).collect();
        let corners: Vec<[usize; 3]> = topology.simplices(2).map(|f| [f[0], f[1], f[2]]).collect();
        let mut dual_areas = vec![0.0; topology.len(0)];
        for (face, area) in corners.iter().zip(&areas) {
            for &v in face {
                dual_areas[v] += area / 3.0;
            }
        }
        Magnet {
            ends: topology.simplices(1).map(|e| [e[0], e[1]]).collect(),
            corners,
            gradients,
            areas,
            dual_areas,
            topology,
            bonds,
            carriers,
        }
    }

    /// The total energy of the spins (numga's `energy`): each bond's exchange, the tail's
    /// spin carried across the bond and paired, as a field, with the head's; and the Zeeman
    /// pairing with the applied field.
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))] // numga's, the tests use it
    pub fn energy(&self, applied: Magnetic, spins: &Field<Spin>) -> Scalar {
        let bonds = self.ends.iter().zip(&self.carriers);
        let exchanged: Scalar = bonds
            .map(|(&[tail, head], &carrier)| {
                exchange().of(carrier >> spins.site(tail)) & spins.site(head)
            })
            .sum();
        let zeeman: Scalar = spins.iter().map(|spin| applied & spin).sum();
        -exchanged - zeeman
    }

    /// The effective field at each site (numga's `effective_field`), minus the energy's
    /// derivative with respect to the spin there: its neighbours' spins carried to it across
    /// their bonds (back across, for a head's spin at the tail), and the applied field.
    #[must_use]
    pub fn effective_field(&self, applied: Magnetic, spins: &Field<Spin>) -> Field<Magnetic> {
        let mut fields = Field::from_fn(spins.len(), |_| applied);
        let sites = fields.sites_mut();
        for (&[tail, head], &carrier) in self.ends.iter().zip(&self.carriers) {
            sites[tail] += exchange().of(carrier << spins.site(head));
            sites[head] += exchange().of(carrier >> spins.site(tail));
        }
        fields
    }

    /// The spins' derivative along a drift at each site: on each triangle from its corners'
    /// gradients, averaged onto the dual cells by area.
    #[must_use]
    pub fn drift_derivatives(&self, drift: Point, spins: &Field<Spin>) -> Field<Spin> {
        let mut derivatives = Field::<Spin>::zeros(spins.len());
        let sites = derivatives.sites_mut();
        let faces = self.corners.iter().zip(&self.gradients).zip(&self.areas);
        for ((corners, gradients), area) in faces {
            let on_face: Spin = (0..3)
                .map(|k| spins.site(corners[k]) * (gradients[k] & drift).s())
                .sum();
            for &v in corners {
                sites[v] += on_face * (area / 3.0);
            }
        }
        for (derivative, dual_area) in sites.iter_mut().zip(&self.dual_areas) {
            *derivative = *derivative * (1.0 / dual_area);
        }
        derivatives
    }

    /// One damped rotor step (numga's `substep`): each spin turned by the rotor of its
    /// effective field, a thermal kick and the drift's advection, with the Gilbert damping's
    /// quarter turn about the spin, which turns it toward its field. The spins keep their
    /// norms: a rotor turns them.
    #[must_use]
    pub fn substep(
        &self,
        spins: &Field<Spin>,
        thermal: Option<&Field<Magnetic>>,
        drive: Drive,
        damping: f64,
    ) -> Field<Spin> {
        let fields = self.effective_field(drive.applied, spins);
        // A current at rest advects nothing: its derivative, times a zero drift, is skipped.
        let drifting = drive.drift != Point::zero();
        let derivatives = drifting.then(|| self.drift_derivatives(drive.drift, spins));
        Field::from_fn(spins.len(), |v| {
            let spin = spins.site(v);
            let mut undamped = fields.site(v);
            if let Some(thermal) = thermal {
                undamped += thermal.site(v);
            }
            if let Some(derivatives) = &derivatives {
                undamped -= spin ^ derivatives.site(v);
            }
            let damped = undamped + undamped.commutator(spin.hodge()) * damping;
            let turning_rate = damped * (1.0 / (1.0 + damping * damping));
            (turning_rate * (-drive.time_step / 2.0)).exp() >> spin
        })
    }

    /// The spins at the start of each frame (numga's `dynamics`): each frame advances
    /// `n_substeps` rotor steps under its drive, with thermal kicks drawn from `rng` at the
    /// spread that holds damped spins at `temperature` (none when it is zero, where numga
    /// scales its draws by zero).
    #[must_use]
    pub fn dynamics(
        &self,
        spins: Field<Spin>,
        drives: &[Drive],
        damping: f64,
        temperature: f64,
        n_substeps: usize,
        rng: &mut Rng,
    ) -> Vec<Field<Spin>> {
        let mut frames = Vec::with_capacity(drives.len());
        let mut spins = spins;
        for &drive in drives {
            frames.push(spins.clone());
            for _ in 0..n_substeps {
                let thermal = (temperature > 0.0).then(|| {
                    let scale = thermal_scale(damping, temperature, drive.time_step);
                    Field::from_fn(spins.len(), |_| {
                        Magnetic::new(rng.normal(), rng.normal(), rng.normal()) * scale
                    })
                });
                spins = self.substep(&spins, thermal.as_ref(), drive, damping);
            }
        }
        frames
    }

    /// The topological charge of each triangle (numga's `charges`): the solid angle its
    /// three spins enclose on the unit sphere, over the whole sphere's. Half the turn of a
    /// product of two spins carries one along the shortest arc to the other; the three
    /// around the triangle compose to its holonomy, whose logarithm lies in the first spin's
    /// plane at half the solid angle.
    #[must_use]
    pub fn charges(&self, spins: &Field<Spin>) -> Field<Scalar> {
        let one = Rotor::identity().into_inner();
        self.corners
            .iter()
            .map(|corners| {
                let [first, second, third] = corners.map(|v| spins.site(v));
                let around =
                    (one + first * third) * (one + third * second) * (one + second * first);
                (around.unit().log() & first) * (-2.0 / (4.0 * core::f64::consts::PI))
            })
            .collect()
    }
}

/// The spread of the thermal field that holds damped spins at the bath's temperature
/// (fluctuation and dissipation): `√(2 α T / Δt)`.
#[allow(clippy::disallowed_methods)] // a scalar law of statistics, not a length
fn thermal_scale(damping: f64, temperature: f64, time_step: f64) -> f64 {
    (2.0 * damping * temperature / time_step).sqrt()
}
