//! The math, written once for two algebras: carriers, drives and fluxes on a simplicial
//! complex, the balance of every vertex's cell and its tangent, the damped Newton steps, the
//! terminals' readings and the entropy production. No drawing.
//!
//! numga instantiates one module body on two algebras, the projective spacetime of a line or
//! of a plane (`x`, `y` square to one, `t` to minus one, the weight `w` to zero) joined with
//! null directions for electrons `n`, holes `p`, heat `h` (numga's `q`) and light `l`. Here
//! the two algebras are declared side by side with the kinds the port uses and no others,
//! and the body is the macro `device_core!`, expanded in a module of each: `diode` on the
//! line's seven generators (the simplices are edges) and `planar` on the plane's eight
//! (triangles). What differs between them is in those modules: the planes that read a place,
//! and a simplex's gradients and measure, whose joins have one corner more in the plane.
//!
//! A vertex holds one potential, the electric potential along `t` and the electrons' and
//! holes' chemical potentials along `n` and `p`; a parcel is its complement, an amount of
//! charge and of the two carriers. Minus a corner's gradient wedged with the potential is
//! the drive of drift and diffusion at once; a carrier drifts along `drive.commutator(carrier)`
//! and sweeps the flux of that direction joined with itself, and a unit charge swept the same
//! way is the electric displacement. The adjugate of the drive's map gathers a simplex's flux
//! into the parcels leaving its corners' cells, with Gauss's law along time, where the two
//! carriers' balances repeat each other.
//!
//! numga writes the balance's tangent out by hand, and so does the port (`flux_response`,
//! `cell_response`); the simplex's flux and the cell's terms are written over any
//! coefficient, and a test differentiates them by jets against the hand-written tangent.

use gax::Real;
use gax::field::{Field, SparseMap};
use gax::mesh::{Incidence, Topology};
use gax_numga_examples::testing::larger;

gax::algebra! {
    algebra line "The spacetime of a bar with null directions for electrons, holes, heat and light, numga's `x+t-w0` times `n0p0q0l0`.";
    basis ex = 1, et = -1, ew = 0, en = 0, ep = 0, eh = 0, el = 0;
    no Multivector;
    kind Scalar = [1];
    kind Plane = [ex, et, ew, en, ep, eh, el] "A plane equation: it reads a point by `plane & point`.";
    kind Point = [etwnphl, ewxnphl, extnphl, etxwphl, extwnhl, etxwnpl, extwnph] intrinsic "A point, the vectors' complements in their order: a place (`x`, `w`) or an amount.";
    part Space = [ex] "A spatial plane: a gradient.";
    part Potentials = [et, en, ep] "The electric potential and the two carriers' chemical potentials.";
    part Drive = [ext, exn, exp] "A spatial gradient wedged with a potential.";
    part Flux = [ewnphl, etwphl, ewtnhl] intrinsic "A parcel swept along the bar: the drives' complements.";
    part Parcel = [ewxnphl, etxwphl, extwnhl] intrinsic "An amount of charge, electrons and holes: the duals of `t n p`.";
    part Along = [etwnphl] intrinsic "The direction along the bar: the dual of `x`.";
    part Unread = [exw] intrinsic "The join of the five amounts, along which a spatial field is constant.";
}

gax::algebra! {
    algebra sheet "The spacetime of a plane with null directions for electrons, holes, heat and light, numga's `x+y+t-w0` times `n0p0q0l0`.";
    basis ex = 1, ey = 1, et = -1, ew = 0, en = 0, ep = 0, eh = 0, el = 0;
    no Multivector;
    kind Scalar = [1];
    kind Plane = [ex, ey, et, ew, en, ep, eh, el] "A plane equation: it reads a point by `plane & point`.";
    kind Point = [eytwnphl, etxwnphl, exywnphl, eyxtnphl, exytwphl, eyxtwnhl, exytwnpl, eyxtwnph] intrinsic "A point, the vectors' complements in their order: a place (`x`, `y`, `w`) or an amount.";
    part Space = [ex, ey] "A spatial plane: a gradient.";
    part Potentials = [et, en, ep] "The electric potential and the two carriers' chemical potentials.";
    part Drive = [ext, exn, exp, eyt, eyn, eyp] "A spatial gradient wedged with a potential.";
    part Flux = [ewynphl, etywphl, eytwnhl, exwnphl, extwphl, etxwnhl] intrinsic "A parcel swept along a direction: the drives' complements.";
    part Parcel = [exywnphl, exytwphl, eyxtwnhl] intrinsic "An amount of charge, electrons and holes: the duals of `t n p`.";
    part Along = [eytwnphl, etxwnphl] intrinsic "A direction of the plane: the duals of `x` and `y`.";
    part Unread = [exyw] intrinsic "The join of the five amounts, along which a spatial field is constant.";
    kind Side = [exy, exw, eyw] intrinsic "The amounts joined with a place (a kind, for the join of a part with a point to land in).";
}

/// The body numga instantiates on each algebra. It expects in scope the algebra's kinds
/// (`Scalar`, `Plane`, `Point`, `Space`, `Potentials`, `Drive`, `Flux`, `Parcel`, `Along`), the
/// simplex's size `N`, the planes `h()` and `l()` that read heat and light, and
/// `simplex(corners) -> ([Space; N], f64)`, a simplex's corner gradients and its measure.
macro_rules! device_core {
    () => {
        /// A cell of the balance's tangent: a vertex's potential to the parcel a cell gains.
        pub type Cell = Parcel<(Potentials,)>;
        /// A material's response, drives to fluxes.
        pub type Response = Flux<(Drive,)>;

        /// The potentials along time and along the two carriers' counts.
        pub fn t() -> Potentials {
            Potentials::new(1.0, 0.0, 0.0)
        }

        pub fn n() -> Potentials {
            Potentials::new(0.0, 1.0, 0.0)
        }

        pub fn p() -> Potentials {
            Potentials::new(0.0, 0.0, 1.0)
        }

        /// A unit of charge along time (numga's `-t.dual()`: its dual negates the blades
        /// holding `t`).
        pub fn time() -> Parcel {
            t().dual()
        }

        /// A unit of electrons and one of holes, uncharged (numga's `counts`).
        pub fn counts() -> [Parcel; 2] {
            [n().dual(), p().dual()]
        }

        /// The carriers' charges per unit count: an electron's is negative.
        pub fn charges() -> [Parcel; 2] {
            [-time(), time()]
        }

        /// An electron and a hole: a unit of count with its charge.
        pub fn carriers() -> [Parcel; 2] {
            let (counts, charges) = (counts(), charges());
            [counts[0] + charges[0], counts[1] + charges[1]]
        }

        /// An electron with a hole: what recombination removes and light makes.
        pub fn pairs() -> Parcel {
            let [electron, hole] = carriers();
            electron + hole
        }

        /// A unit of heat and one of photon energy.
        pub fn heat() -> Point {
            h().dual()
        }

        pub fn light() -> Point {
            l().dual()
        }

        /// numga's `carrier_densities`: Boltzmann's law, the densities of electrons and of
        /// holes at a potential.
        pub fn densities<T: Real>(potentials: Potentials<(), T>, intrinsic: f64) -> [T; 2] {
            let c = T::from_f64;
            counts().map(|count| c(intrinsic) * (potentials & count.map_coefs(c)).s().exp())
        }

        /// numga's `energy_plane`: the energy a parcel carries at a vertex, the electrostatic
        /// potential of its charge, half the gap for each carrier, and its heat and light.
        pub fn energy_plane(potentials: Potentials, gap: f64) -> Plane {
            Plane::from(t() * (potentials & time()).s() + (n() + p()) * (gap / 2.0)) + h() + l()
        }

        /// numga's `band_energies`: the conduction band's edge, the valence band's, and the
        /// electrons' and the holes' quasi-Fermi levels.
        pub fn band_energies(potentials: Potentials, gap: f64) -> [Scalar; 4] {
            let energies = energy_plane(potentials, gap);
            let [electron, hole] = carriers();
            [
                energies & Point::from(electron),
                -(energies & Point::from(hole)),
                potentials & electron,
                -(potentials & hole),
            ]
        }

        /// A device: its simplices with their measures and corner gradients, what fills
        /// them (the permittivity, and whether carriers move there), the dopants' fixed
        /// charge at the vertices, and the carriers' numbers; and the operators made of them.
        pub struct Device {
            pub topology: Topology<N>,
            pub volumes: Field<Scalar>,
            pub gradients: [Field<Space>; N],
            pub permittivities: Field<Scalar>,
            pub semiconductor: Field<Scalar>,
            pub dopants: Field<Parcel>,
            pub intrinsic: f64,
            pub mobilities: [f64; 2],
            pub rate_constant: f64,
            /// Each simplex's corners.
            pub corners: Incidence,
            /// Each vertex's cell, an equal share of the semiconductor simplices around it.
            pub dual_volumes: Field<Scalar>,
            /// A simplex's flux to the parcels leaving its corners' cells (numga's
            /// `outflow`, the adjugate of `-(gradient ^ Potentials)`).
            pub outflow: SparseMap<Parcel<(Flux,)>>,
            /// A carrier's sweep, a drive to the flux of the carrier drifting along it, for
            /// electrons and for holes; and a unit charge's, the displacement.
            pub sweeps: [Response; 2],
            pub displacement: Response,
        }

        impl Device {
            /// The device on the simplices with the vertices' points (numga's
            /// `simplex_maps` and the operators of `potential_frames`).
            #[allow(clippy::too_many_arguments)] // numga's arguments, the device's description
            pub fn new(
                topology: Topology<N>,
                vertices: &Field<Point>,
                permittivities: Field<Scalar>,
                semiconductor: Field<Scalar>,
                dopants: Field<Parcel>,
                intrinsic: f64,
                mobilities: [f64; 2],
                rate_constant: f64,
            ) -> Device {
                let corners = topology.incidence(N - 1, 0);
                let simplices: Vec<([Space; N], f64)> = (0..corners.outputs())
                    .map(|f| simplex(core::array::from_fn(|k| vertices.site(corners.site(f, k)))))
                    .collect();
                let volumes: Field<Scalar> = simplices
                    .iter()
                    .map(|&(_, volume)| Scalar::new(volume))
                    .collect();
                let gradients =
                    core::array::from_fn(|k| simplices.iter().map(|(g, _)| g[k]).collect());
                let filled = volumes.zip_with(&semiconductor, |volume, filled| volume * filled);
                let dual_volumes = &topology.means::<Scalar>(N - 1).reverse() * &filled;
                let gradients: [Field<Space>; N] = gradients;
                let drive_map =
                    corners.assemble(|f, k| -(gradients[k].site(f) ^ Potentials::slot()));
                let sweep = |parcel: Parcel| Drive::slot().commutator(parcel) & parcel;
                Device {
                    outflow: drive_map.adjugate(),
                    sweeps: carriers().map(sweep),
                    displacement: sweep(time()),
                    topology,
                    volumes,
                    gradients,
                    permittivities,
                    semiconductor,
                    dopants,
                    intrinsic,
                    mobilities,
                    rate_constant,
                    corners,
                    dual_volumes,
                }
            }

            /// The potentials at the corners of simplex `f`.
            pub fn at_corners(&self, f: usize, potentials: &Field<Potentials>) -> [Potentials; N] {
                core::array::from_fn(|k| potentials.site(self.corners.site(f, k)))
            }

            /// The drive on simplex `f`: minus each corner's gradient wedged with its
            /// potential.
            pub fn drive<T: Real>(
                &self,
                f: usize,
                corners: [Potentials<(), T>; N],
            ) -> Drive<(), T> {
                let gradient = |k: usize| self.gradients[k].site(f).map_coefs(T::from_f64);
                (0..N).fold(Drive::zero(), |sum, k| sum - (gradient(k) ^ corners[k]))
            }

            /// The carriers' flux through simplex `f` over its measure (numga's
            /// `conductances` applied to the drive): each carrier's sweep of the drive, by
            /// its mobility and the mean of its density at the corners.
            pub fn carrier_flux<T: Real>(
                &self,
                f: usize,
                corners: [Potentials<(), T>; N],
            ) -> Flux<(), T> {
                let c = T::from_f64;
                let drive = self.drive(f, corners);
                let at_corners = corners.map(|potentials| densities(potentials, self.intrinsic));
                let scale = self.volumes.site(f).s() * self.semiconductor.site(f).s() / N as f64;
                (0..2).fold(Flux::zero(), |sum, carrier| {
                    let total = (0..N).fold(T::zero(), |sum, k| sum + at_corners[k][carrier]);
                    let sweep = self.sweeps[carrier].map_coefs(c).of(drive);
                    sum + sweep * (total * c(scale * self.mobilities[carrier]))
                })
            }

            /// The electric displacement through simplex `f` over its measure.
            pub fn displacement_flux<T: Real>(
                &self,
                f: usize,
                corners: [Potentials<(), T>; N],
            ) -> Flux<(), T> {
                let scale = self.volumes.site(f).s() * self.permittivities.site(f).s();
                let swept = self
                    .displacement
                    .map_coefs(T::from_f64)
                    .of(self.drive(f, corners));
                swept * T::from_f64(scale)
            }

            /// What a vertex's cell adds to its balance beside the fluxes: the parcels stored
            /// since the step began over `dt`, the pairs recombining less those the light
            /// makes, and, for Gauss's law, minus the cell's charge, the carriers' and the
            /// dopants'.
            pub fn cell_terms<T: Real>(
                &self,
                v: usize,
                potentials: Potentials<(), T>,
                previous: Parcel,
                generation: Scalar,
                dt: f64,
            ) -> Parcel<(), T> {
                let c = T::from_f64;
                let lift = |parcel: Parcel| parcel.map_coefs(c);
                let amounts = densities(potentials, self.intrinsic);
                let over =
                    |units: [Parcel; 2]| lift(units[0]) * amounts[0] + lift(units[1]) * amounts[1];
                let rates = c(self.rate_constant)
                    * (amounts[0] * amounts[1] - c(self.intrinsic * self.intrinsic))
                    - c(generation.s());
                let stored = (over(carriers()) - lift(previous)) * c(1.0 / dt);
                let charge = over(charges()) + lift(self.dopants.site(v));
                (stored + lift(pairs()) * rates - charge) * c(self.dual_volumes.site(v).s())
            }

            /// The parcels the carriers hold at each vertex per unit volume.
            pub fn parcels(&self, potentials: &Field<Potentials>) -> Field<Parcel> {
                let [electron, hole] = carriers();
                potentials.map(|potentials| {
                    let [electrons, holes] = densities(potentials, self.intrinsic);
                    electron * electrons + hole * holes
                })
            }

            /// The balance of every cell, nothing where the potentials solve the step: the
            /// fluxes of the carriers and of the displacement gathered from the simplices,
            /// and the cells' own terms.
            pub fn residual(
                &self,
                potentials: &Field<Potentials>,
                previous: &Field<Parcel>,
                generation: &Field<Scalar>,
                dt: f64,
            ) -> Field<Parcel> {
                let fluxes = Field::from_fn(self.corners.outputs(), |f| {
                    let corners = self.at_corners(f, potentials);
                    self.carrier_flux(f, corners) + self.displacement_flux(f, corners)
                });
                let cells = Field::from_fn(potentials.len(), |v| {
                    let (previous, generation) = (previous.site(v), generation.site(v));
                    self.cell_terms(v, potentials.site(v), previous, generation, dt)
                });
                &self.outflow.of(&fluxes) + &cells
            }

            /// The tangent of the simplices' fluxes, written by hand as in numga
            /// (`drive_response + density_response`): through the drive, the conductance
            /// and the displacement after the drive's map; and through each corner's
            /// densities, which weigh the carriers' sweeps of the drive.
            pub fn flux_response(
                &self,
                potentials: &Field<Potentials>,
            ) -> SparseMap<Flux<(Potentials,)>> {
                let counts = counts();
                let per_simplex: Vec<(Response, [Flux; 2])> = (0..self.corners.outputs())
                    .map(|f| {
                        let corners = self.at_corners(f, potentials);
                        let drive = self.drive(f, corners);
                        let at_corners = corners.map(|x| densities(x, self.intrinsic));
                        let volume = self.volumes.site(f).s();
                        let filled = volume * self.semiconductor.site(f).s();
                        let moving: [f64; 2] = core::array::from_fn(|carrier| {
                            let total: f64 = at_corners.iter().map(|d| d[carrier]).sum();
                            total / N as f64 * filled * self.mobilities[carrier]
                        });
                        let response = self.displacement
                            * (volume * self.permittivities.site(f).s())
                            + self.sweeps[0] * moving[0]
                            + self.sweeps[1] * moving[1];
                        let swept = core::array::from_fn(|carrier| {
                            let scale = filled * self.mobilities[carrier] / N as f64;
                            self.sweeps[carrier].of(drive) * scale
                        });
                        (response, swept)
                    })
                    .collect();
                self.corners.assemble(|f, k| {
                    let (response, swept) = &per_simplex[f];
                    let drive_map = -(self.gradients[k].site(f) ^ Potentials::slot());
                    let at_corner =
                        densities(potentials.site(self.corners.site(f, k)), self.intrinsic);
                    let through_densities = swept[0]
                        * ((Potentials::slot() & counts[0]) * at_corner[0])
                        + swept[1] * ((Potentials::slot() & counts[1]) * at_corner[1]);
                    response.of(drive_map) + through_densities
                })
            }

            /// The tangent of the cells' own terms, by hand as in numga (`capacitance +
            /// pair_response`): the carriers' storage and charge, each density changing by
            /// itself per unit of its chemical potential, and the mass-action rate along
            /// the pairs.
            pub fn cell_response(&self, potentials: &Field<Potentials>, dt: f64) -> Field<Cell> {
                let (counts, carriers, charges, pairs) = (counts(), carriers(), charges(), pairs());
                Field::from_fn(potentials.len(), |v| {
                    let amounts = densities(potentials.site(v), self.intrinsic);
                    let stored = |carrier: usize| {
                        let held = carriers[carrier] * (1.0 / dt) - charges[carrier];
                        held * ((Potentials::slot() & counts[carrier]) * amounts[carrier])
                    };
                    let recombining = self.rate_constant * amounts[0] * amounts[1];
                    let paired = pairs * ((Potentials::slot() & pairs) * recombining);
                    (stored(0) + stored(1) + paired) * self.dual_volumes.site(v).s()
                })
            }

            /// The balance's tangent on the potentials.
            pub fn jacobian(&self, potentials: &Field<Potentials>, dt: f64) -> SparseMap<Cell> {
                let cells = SparseMap::from_diagonal(&self.cell_response(potentials, dt));
                &cells + &self.outflow.compose(&self.flux_response(potentials))
            }

            /// One state of numga's `potential_frames`: from `potentials`, with the held
            /// vertices set to `contact`, the solution of the implicit step of `dt` (the
            /// steady state where `dt` is infinite) under the `generation` of pairs, by
            /// damped Newton steps. Each carrier's balance is divided by its density, so
            /// that a scarce minority carrier weighs as much as the majority beside it; a
            /// vertex's step is damped by its chemical part against `limit` (the densities
            /// are exponential in the chemical potentials), and the steps end when the
            /// largest chemical part is under `tolerance`.
            ///
            /// # Panics
            /// If two hundred steps do not get there.
            pub fn solved(
                &self,
                held: &Held,
                potentials: &Field<Potentials>,
                contact: &Field<Potentials>,
                generation: &Field<Scalar>,
                dt: f64,
                (limit, tolerance): (f64, f64),
            ) -> Field<Potentials> {
                let previous = self.parcels(potentials);
                let mut potentials = held.set(potentials, contact);
                let (counts, count_planes) = (counts(), [n(), p()]);
                for _ in 0..200 {
                    let weights = SparseMap::from_diagonal(&potentials.map(|x| {
                        let amounts = densities(x, self.intrinsic);
                        let carrier = |k: usize| {
                            counts[k] * ((count_planes[k] & Parcel::slot()) * (1.0 / amounts[k]))
                        };
                        time() * (t() & Parcel::slot()) + carrier(0) + carrier(1)
                    }));
                    let residual =
                        weights.of(&self.residual(&potentials, &previous, generation, dt));
                    let jacobian = weights.compose(&self.jacobian(&potentials, dt));
                    let free = held.read.compose(&jacobian.compose(&held.put));
                    let factors = free.factor().expect("a device with contacts");
                    let step = held.put.of(&factors.solve(&held.read.of(&residual)));
                    let shifts: Vec<f64> = (step.iter())
                        .map(|step| counts.iter().map(|&count| (step & count).s().abs()).sum())
                        .collect();
                    potentials = Field::from_fn(potentials.len(), |v| {
                        potentials.site(v) - step.site(v) * (1.0 / (1.0 + shifts[v] / limit))
                    });
                    if shifts.into_iter().fold(0.0, larger) < tolerance {
                        return potentials;
                    }
                }
                panic!("the Newton steps did not settle");
            }

            /// numga's `terminal_readings`: the voltage from the `high` contact to the `low`
            /// one, by their mean electron quasi-Fermi levels, and the current entering the
            /// low contact, the charge the carriers' fluxes take out of its cells.
            pub fn terminal(
                &self,
                high: &[usize],
                low: &[usize],
                potentials: &Field<Potentials>,
            ) -> (Scalar, Scalar) {
                let fluxes = Field::from_fn(self.corners.outputs(), |f| {
                    self.carrier_flux(f, self.at_corners(f, potentials))
                });
                let leaving: Field<Parcel> = self.outflow.of(&fluxes);
                let [electron, _] = carriers();
                let level = |sites: &[usize]| {
                    let levels = sites.iter().map(|&v| potentials.site(v) & electron);
                    levels.fold(Scalar::zero(), |sum, level| sum + level)
                        * (1.0 / sites.len() as f64)
                };
                let entering = low.iter().map(|&v| t() & leaving.site(v));
                let current = -entering.fold(Scalar::zero(), |sum, charge| sum + charge);
                (level(low) - level(high), current)
            }

            /// numga's `carrier_flows`: the electrons' and the holes' flows on each simplex,
            /// the drive commuted with the carrier, by its mobility and mean density.
            pub fn carrier_flows(&self, potentials: &Field<Potentials>) -> [Field<Along>; 2] {
                let carriers = carriers();
                core::array::from_fn(|carrier| {
                    Field::from_fn(self.corners.outputs(), |f| {
                        let corners = self.at_corners(f, potentials);
                        let total: f64 = (corners.iter())
                            .map(|&x| densities(x, self.intrinsic)[carrier])
                            .sum();
                        let scale = self.semiconductor.site(f).s() * self.mobilities[carrier];
                        self.drive(f, corners).commutator(carriers[carrier])
                            * (total / N as f64 * scale)
                    })
                })
            }

            /// numga's `entropy_production`: the rates at which transport makes entropy on
            /// each simplex (the drive paired with the flux it drives), and recombination
            /// and the absorption of sunlight at each vertex (the entropy's slope paired
            /// with the transition's direction), the sun at `sun` times the device's
            /// temperature.
            pub fn entropy_production(
                &self,
                potentials: &Field<Potentials>,
                generation: &Field<Scalar>,
                gap: f64,
                sun: f64,
            ) -> (Field<Scalar>, Field<Scalar>, Field<Scalar>) {
                let transport = Field::from_fn(self.corners.outputs(), |f| {
                    let corners = self.at_corners(f, potentials);
                    self.drive(f, corners) & self.carrier_flux(f, corners)
                });
                let pairs = Point::from(pairs());
                let recombination = heat() * gap - pairs;
                let absorption = pairs - light() * gap;
                let slope =
                    |x: Potentials| energy_plane(x, gap) - Plane::from(x) - l() * (1.0 - 1.0 / sun);
                let recombined = Field::from_fn(potentials.len(), |v| {
                    let x = potentials.site(v);
                    let [electrons, holes] = densities(x, self.intrinsic);
                    let rate =
                        self.rate_constant * (electrons * holes - self.intrinsic * self.intrinsic);
                    (slope(x) & recombination) * (self.dual_volumes.site(v).s() * rate)
                });
                let absorbed = Field::from_fn(potentials.len(), |v| {
                    let made = self.dual_volumes.site(v) * generation.site(v);
                    (slope(potentials.site(v)) & absorption) * made.s()
                });
                (transport, recombined, absorbed)
            }
        }

        /// The vertices whose potentials are held, the contacts' in their order, and the
        /// maps between all the vertices and the free ones (numga's `contact_partition` and
        /// `topology.reading`).
        pub struct Held {
            pub sites: Vec<usize>,
            /// The free vertices' potentials put at their vertices, and its adjugate, which
            /// reads the free vertices' parcels.
            pub put: SparseMap<Potentials<(Potentials,)>>,
            pub read: SparseMap<Parcel<(Parcel,)>>,
        }

        impl Held {
            /// The partition of `n_vertices` by the contacts' vertices.
            pub fn new(contacts: &[&[usize]], n_vertices: usize) -> Held {
                let sites: Vec<usize> = contacts.iter().flat_map(|c| c.iter().copied()).collect();
                let free = (0..n_vertices).filter(|v| !sites.contains(v));
                let put = SparseMap::from_triples(
                    free.enumerate().map(|(k, v)| (v, k, Potentials::slot())),
                    (n_vertices, n_vertices - sites.len()),
                );
                Held {
                    read: put.adjugate(),
                    put,
                    sites,
                }
            }

            /// The potentials with the held vertices' replaced by `contact`'s, in the held
            /// vertices' order.
            pub fn set(
                &self,
                potentials: &Field<Potentials>,
                contact: &Field<Potentials>,
            ) -> Field<Potentials> {
                let mut potentials = potentials.clone();
                for (k, &v) in self.sites.iter().enumerate() {
                    potentials.sites_mut()[v] = contact.site(k);
                }
                potentials
            }
        }
    };
}

/// The diode's bar: the body on the line's algebra, its simplices edges.
pub mod diode {
    #![allow(dead_code)] // one body on two algebras: each device uses part of it, the tests the rest
    use super::line::Unread;
    pub use super::line::{Along, Drive, Flux, Parcel, Plane, Point, Potentials, Scalar, Space};
    use super::*;

    pub const N: usize = 2;

    /// The plane that reads a place along the bar, and those that read heat and light.
    pub fn x() -> Space {
        Space::new(1.0)
    }

    pub fn h() -> Plane {
        Plane::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    }

    pub fn l() -> Plane {
        Plane::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    }

    /// The point of weight one at a place along the bar (numga's `(x * place + w).dual()`).
    pub fn vertex(place: f64) -> Point {
        Plane::new(place, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0).dual()
    }

    /// An edge's corner gradients and its length (numga's `simplex_maps`): the other corner
    /// joined with the amounts is the hyperplane of that place; over its reading of the
    /// corner it reads one there, and its spatial part is the gradient. The two corners
    /// joined with the amounts are the length.
    pub fn simplex(corners: [Point; N]) -> ([Space; N], f64) {
        let unread = Unread::new(1.0);
        let gradients = [0, 1].map(|k| {
            let level = unread & corners[1 - k];
            (level * (level & corners[k]).inverse()).cast::<Space>()
        });
        (gradients, (unread & corners[0] & corners[1]).norm())
    }

    device_core!();
}

/// The MOSFET's and the solar cell's sections: the body on the plane's algebra, its
/// simplices triangles.
pub mod planar {
    #![allow(dead_code)] // one body on two algebras: each device uses part of it, the tests the rest
    use super::sheet::Unread;
    pub use super::sheet::{Along, Drive, Flux, Parcel, Plane, Point, Potentials, Scalar, Space};
    use super::*;

    pub const N: usize = 3;

    /// The planes that read a place across and up the section, and heat and light.
    pub fn x() -> Space {
        Space::new(1.0, 0.0)
    }

    pub fn y() -> Space {
        Space::new(0.0, 1.0)
    }

    pub fn h() -> Plane {
        Plane::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    }

    pub fn l() -> Plane {
        Plane::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    }

    /// The point of weight one at a place of the section (numga's
    /// `(x * across + y * up + w).dual()`).
    pub fn vertex(across: f64, up: f64) -> Point {
        Plane::new(across, up, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0).dual()
    }

    /// A triangle's corner gradients and its area (numga's `simplex_maps`): the side facing a
    /// corner joined with the amounts is the hyperplane through that side; over its reading
    /// of the corner it reads one there, and its spatial part is the gradient. The three
    /// corners joined with the amounts are twice the area.
    pub fn simplex(corners: [Point; N]) -> ([Space; N], f64) {
        let unread = Unread::new(1.0);
        let gradients = [0, 1, 2].map(|k| {
            let level = unread & corners[(k + 1) % 3] & corners[(k + 2) % 3];
            (level * (level & corners[k]).inverse()).cast::<Space>()
        });
        let double = unread & corners[0] & corners[1] & corners[2];
        (gradients, double.norm() / 2.0)
    }

    device_core!();
}
