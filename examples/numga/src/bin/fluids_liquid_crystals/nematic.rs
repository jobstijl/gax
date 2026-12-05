//! The math (numga's `core.py`): a nematic film's alignment, its Landau-de Gennes free
//! energy, the molecular field and the slope along a turn, the relaxation by turns, the
//! active flow, and the defects. No drawing.
//!
//! The kinds are the plane's (`gax::vga2d`), with numga's reading: a vector is a plane (a
//! line of the film), extrinsic: a gradient, a wavevector; a point is an intrinsic vector, the
//! dual of the plane across it: a vertex from the film's centre, a molecular axis, a
//! velocity; a bivector is a turn. The alignment at a vertex is a map of points, symmetric and
//! traceless: the mean projector on the molecular axes less half the identity. With no
//! degenerate generator numga's `dual()` is gax's `hodge()`.

use gax::field::{Field, SparseMap};
use gax::mesh::Topology;
use gax::vga2d;

/// A number (numga's `Scalar+`).
pub type Scalar<S = ()> = vga2d::Scalar<S>;
/// A line of the film: a gradient, a wavevector (numga's `Plane`, `Vector+`).
pub type Plane = vga2d::Vector;
/// A place from the film's centre, a molecular axis, a velocity (numga's `Point`,
/// `Antivector-`).
pub type Point<S = ()> = vga2d::intrinsic::Vector<S>;
/// A turn of the film: an angular velocity, a winding (numga's `Turn`, `Bivector+`).
pub type Turn<S = ()> = vga2d::Bivector<S>;
/// The alignment at a vertex, a map of points (numga's `Order`).
pub type Order = Point<(Point,)>;
/// The energy's slope along a turn, a form on turns (numga's `Slope`).
pub type Slope = Scalar<(Turn,)>;

/// The point across the plane `x = 0`, the reference axis (numga's `mv.x.dual()`).
#[must_use]
pub fn x_axis() -> Point {
    Plane::new(1.0, 0.0).hodge()
}

/// The film's unit turn (numga's `mv.xy`).
#[must_use]
pub fn xy() -> Turn {
    Turn::new(1.0)
}

/// The cosine of an angle: the direction at that angle, read along `x`.
fn cosine(angle: f64) -> f64 {
    Plane::from_angle(angle).e1()
}

/// The alignment of molecules along a unit axis at a strength (numga's `alignment`): the
/// projector on the axis less half the identity, symmetric and traceless.
#[must_use]
pub fn alignment(director: Point, strength: f64) -> Order {
    (director * (director.hodge_inverse() & <Point>::slot()) - <Point>::slot() * 0.5) * strength
}

/// What a traceless alignment's square traces to: the order's strength squared, halved.
#[must_use]
pub fn squared_order(order: Order) -> f64 {
    order.of(order).trace()
}

/// Two opposite half-charge defects at the centres (numga's `defect_pair`). The rotor from
/// the direction to one core to the direction to the other winds once at one and backwards
/// at the other; its quarter power turns a molecular axis through half that angle, and
/// crossing the logarithm's cut only reverses the axis. The order vanishes smoothly within
/// the core radius of each.
#[must_use]
pub fn defect_pair(
    vertices: &Field<Point>,
    centres: [Point; 2],
    core_radius: f64,
    bearing: Turn,
) -> Field<Order> {
    vertices.map(|vertex| {
        let (positive, negative) = (vertex - centres[0], vertex - centres[1]);
        let relative =
            positive.normalized().hodge_inverse() * negative.normalized().hodge_inverse();
        let rotor = (relative.unit().log() * 0.25 - bearing * 0.5).exp();
        let softened = |offset: Point| offset.norm_squared() + core_radius * core_radius;
        let strength = Scalar::new(positive.norm() * negative.norm())
            * Scalar::new(softened(positive) * softened(negative))
                .sqrt()
                .inverse();
        alignment(rotor >> x_axis(), strength.s())
    })
}

/// A plane wave of alignment: its wavevector, its phase, and the alignment it carries.
#[derive(Clone, Copy, Debug)]
pub struct Wave {
    pub wavevector: Plane,
    pub phase: f64,
    pub amplitude: Order,
}

/// Superposed plane waves, saturated into a smooth disordered alignment (numga's
/// `disordered_alignment`): strongly aligned domains, with a half-charge defect, a
/// disordered core, where the waves' sum vanishes.
#[must_use]
pub fn disordered_alignment(
    vertices: &Field<Point>,
    waves: &[Wave],
    softness: f64,
) -> Field<Order> {
    vertices.map(|vertex| {
        let order = waves.iter().fold(Order::zero(), |sum, wave| {
            sum + wave.amplitude * cosine((wave.wavevector & vertex).s() + wave.phase)
        });
        let strength_squared = Scalar::new(2.0 * squared_order(order) + softness * softness);
        order * strength_squared.sqrt().inverse().s()
    })
}

/// The alignment turned with the molecules along a turn, to first order (the tangent of
/// numga's `turn_slope`, and its corotation): both the point the map carries and the point it
/// reads turn.
fn turned(order: Order, turn: Turn) -> Order {
    order.commutator(turn) - order.of(<Point>::slot().commutator(turn))
}

/// The energy's slope along a local turn, per area (numga's `turn_slope`): the molecular
/// field is minus the energy's slope along the alignment, and the trace pairs it with the
/// alignment's change under the turn.
#[must_use]
pub fn turn_slope(order: Order, molecular: Order) -> Slope {
    let tangent =
        order.commutator(<Turn>::slot()) - order.of(<Point>::slot().commutator(<Turn>::slot()));
    -molecular.of(tangent).trace_at::<0>()
}

/// An alignment turned by a rotor, both the point it carries and the point it reads.
#[must_use]
pub fn turned_by(rotor: gax::Unit<vga2d::Rotor>, order: Order) -> Order {
    (rotor >> order).of(rotor << <Point>::slot())
}

/// A film: its triangles and vertices, each triangle's area and corner gradients, each
/// vertex's dual area, and the Dirichlet stiffness of vertex functions (numga's `triangles`
/// and `elasticity`), with the elastic and bulk moduli of its free energy.
pub struct Film {
    pub topology: Topology<3>,
    pub vertices: Field<Point>,
    pub areas: Field<Scalar>,
    pub gradients: [Field<Plane>; 3],
    pub dual_areas: Field<Scalar>,
    pub stiffness: SparseMap<Scalar>,
    pub elastic: f64,
    pub bulk: f64,
    /// Each triangle's corners, the perimeter's vertices, and the map that shares a
    /// triangle's integral out to its corners by thirds.
    corners: Vec<[usize; 3]>,
    perimeter: Vec<usize>,
    gather: SparseMap<Scalar>,
}

impl Film {
    /// The film of the triangles on the vertices. Two sides join to twice the triangle's
    /// area, a number of intrinsic orientation; a side over it is the gradient of the corner
    /// it faces.
    ///
    /// # Panics
    /// If a triangle is flat.
    #[must_use]
    pub fn new(topology: Topology<3>, vertices: Field<Point>, elastic: f64, bulk: f64) -> Film {
        let sides = topology
            .facets(2)
            .read_all(&topology.d::<Scalar>(0).weigh(&vertices));
        let doubles = sides[0].zip_with(&sides[1], |first, second| first & second);
        let gradients: [Field<Plane>; 3] =
            [0, 1, 2].map(|k| sides[k].zip_with(&doubles, |side, double| side * double.inverse()));
        let areas = doubles.map(|double| Scalar::new(double.norm() / 2.0));
        let gather = topology.means::<Scalar>(2).reverse();
        let dual_areas = &gather * &areas;
        let corners: Vec<[usize; 3]> = topology.simplices(2).map(|f| [f[0], f[1], f[2]]).collect();
        let n = topology.len(0);
        let couplings = corners.iter().enumerate().flat_map(|(f, face)| {
            let (gradients, areas) = (&gradients, &areas);
            (0..9).map(move |ij| {
                let (to, from) = (gradients[ij / 3].site(f), gradients[ij % 3].site(f));
                (
                    face[ij / 3],
                    face[ij % 3],
                    (to & from.hodge()) * areas.site(f),
                )
            })
        });
        Film {
            stiffness: SparseMap::from_triples(couplings, (n, n)),
            perimeter: topology.exterior(0),
            topology,
            vertices,
            areas,
            gradients,
            dual_areas,
            elastic,
            bulk,
            corners,
            gather,
        }
    }

    /// The Landau-de Gennes free energy (numga's `free_energy`): a bulk well that favours
    /// unit order on the dual areas, and the elastic energy of the alignment's variation.
    #[must_use]
    pub fn free_energy(&self, order: &Field<Order>) -> Scalar {
        let stiffened = self.stiffness.weigh(order);
        (0..order.len())
            .map(|v| {
                let departure = squared_order(order.site(v)) - 0.5;
                let well = self.bulk * departure * departure / 2.0;
                let distortion = order.site(v).of(stiffened.site(v)).trace();
                self.dual_areas.site(v) * well + Scalar::new(self.elastic * distortion / 2.0)
            })
            .sum()
    }

    /// The molecular field (numga's `molecular_field`): minus the free energy's slope along
    /// the alignment at each vertex, per area, written out. Symmetric and traceless where
    /// the alignment is.
    #[must_use]
    pub fn molecular_field(&self, order: &Field<Order>) -> Field<Order> {
        let stiffened = self.stiffness.weigh(order);
        Field::from_fn(order.len(), |v| {
            let departure = squared_order(order.site(v)) - 0.5;
            order.site(v) * (-2.0 * self.bulk * departure)
                - stiffened.site(v) * (self.elastic / self.dual_areas.site(v).s())
        })
    }

    /// A vertex field with the perimeter's vertices set to nothing: they are held.
    fn held<X: gax::Extensor>(&self, mut field: Field<X>) -> Field<X> {
        // FINDING: a generic `Extensor` has no zero of its own; a field of one site gives it.
        let nothing = Field::<X>::zeros(1).site(0);
        let sites = field.sites_mut();
        for &v in &self.perimeter {
            sites[v] = nothing;
        }
        field
    }

    /// The winding of the alignment around each triangle, in whole turns of the molecular
    /// axis (numga's `windings`). A traceless alignment acting on a fixed point turns through
    /// twice the molecular angle, so the logarithms of its edge rotors count half-charge
    /// defects without choosing an end of any axis.
    #[must_use]
    pub fn windings(&self, order: &Field<Order>, reference: Point) -> Field<Turn> {
        let images = order.map(|order| order.of(reference));
        let ends = self.topology.incidence(1, 0);
        let (tails, heads) = (ends.pick(0, &images), ends.pick(1, &images));
        let turns: Field<Turn> = tails.zip_with(&heads, |tail, head| {
            (head.hodge_inverse() * tail.hodge_inverse()).unit().log()
        });
        self.topology.d::<Scalar>(1).weigh(&turns) * (1.0 / (4.0 * core::f64::consts::PI))
    }

    /// Each triangle's charge: its winding read by the film's unit couple, `xy.dual()`.
    #[must_use]
    pub fn charges(&self, order: &Field<Order>, reference: Point) -> Field<Scalar> {
        self.windings(order, reference)
            .map(|winding| winding & xy().hodge())
    }

    /// The defects (numga's `defects`): where the alignment vanishes inside each triangle
    /// that winds, and its charge. The triangle of the alignment's images holds the origin at
    /// the weights its facing sides span with it; the same weights on the triangle's corners
    /// place the zero.
    #[must_use]
    pub fn defects(&self, order: &Field<Order>, reference: Point) -> Vec<(Point, Scalar)> {
        let charges = self.charges(order, reference);
        let images = order.map(|order| order.of(reference));
        let ends = self.topology.incidence(1, 0);
        let spans = ends
            .pick(0, &images)
            .zip_with(&ends.pick(1, &images), |tail, head| tail & head);
        let facing = self.topology.facets(2).read_all(&spans);
        let winding = (0..charges.len()).filter(|&f| charges.site(f).s().abs() > 0.25);
        winding
            .map(|f| {
                let spans = [0, 1, 2].map(|k| facing[k].site(f));
                let whole = spans[0] + spans[1] + spans[2];
                let place = (0..3).fold(Point::zero(), |sum, k| {
                    sum + self.vertices.site(self.corners[f][k]) * (spans[k] * whole.inverse()).s()
                });
                (place, charges.site(f))
            })
            .collect()
    }

    /// The alignment at each of `n_frames`, relaxing by turns alone under a unit rotational
    /// friction, `n_substeps` of `time_step` to a frame (numga's `turn_relaxation`). The
    /// friction is a positive form on turns; solved against minus the slope it gives the
    /// angular velocity, whose rotor turns the alignment: the orientation relaxes and the
    /// order's strength stays. The perimeter's vertices are held.
    #[must_use]
    pub fn turn_relaxation(
        &self,
        initial: Field<Order>,
        time_step: f64,
        n_frames: usize,
        n_substeps: usize,
    ) -> Vec<Field<Order>> {
        let friction = -(<Turn>::slot() | <Turn>::slot());
        let step = |order: &Field<Order>| -> Field<Order> {
            let molecular = self.molecular_field(order);
            let angular_velocity: Field<Turn> = self.held(Field::from_fn(order.len(), |v| {
                friction.solve(-turn_slope(order.site(v), molecular.site(v)))
            }));
            order.zip_with(&angular_velocity, |order, rate| {
                turned_by((rate * (-time_step / 2.0)).exp(), order)
            })
        };
        frames(initial, n_frames, n_substeps, step)
    }

    /// The film's velocity under an active stress (numga's `active_velocity`): the stress is
    /// the activity times the alignment, and its divergence, balanced against a unit drag on
    /// the substrate, is the velocity. The perimeter is at rest.
    #[must_use]
    pub fn active_velocity(&self, activity: f64, order: &Field<Order>) -> Field<Point> {
        let divergence = Field::from_fn(self.corners.len(), |f| {
            let corners = (0..3).map(|k| {
                order
                    .site(self.corners[f][k])
                    .of(self.gradients[k].site(f).hodge())
            });
            corners.fold(Point::zero(), |sum, part| sum + part) * self.areas.site(f).s()
        });
        let driven = self
            .gather
            .weigh(&divergence)
            .zip_with(&self.dual_areas, |force, area| {
                force * (-activity / area.s())
            });
        self.held(driven)
    }

    /// The alignment's rate (numga's `rate`): the molecular field's relaxation, and on each
    /// triangle the advection by the active velocity and the corotation with half its curl
    /// (no strain coupling), shared out to the dual cells. The perimeter is held.
    #[must_use]
    pub fn rate(&self, activity: f64, order: &Field<Order>) -> Field<Order> {
        let molecular = self.molecular_field(order);
        let velocity = self.active_velocity(activity, order);
        let on_faces = Field::from_fn(self.corners.len(), |f| {
            let local_order = self.corners[f].map(|v| order.site(v));
            let local_velocity = self.corners[f].map(|v| velocity.site(v));
            let gradients = [0, 1, 2].map(|k| self.gradients[k].site(f));
            let third = 1.0 / 3.0;
            let face_velocity = (local_velocity[0] + local_velocity[1] + local_velocity[2]) * third;
            let advection = (0..3).fold(Order::zero(), |sum, k| {
                sum + local_order[k] * (gradients[k] & face_velocity).s()
            });
            let velocity_gradient = (0..3).fold(Order::zero(), |sum, k| {
                sum + local_velocity[k] * (gradients[k] & <Point>::slot())
            });
            // Half the curl is the plane and the rate of the fluid's rotation.
            let rotation_rate: Turn = <Point>::slot()
                .reverse()
                .commutator(velocity_gradient.of(<Point>::slot()))
                .contract()
                * 0.5;
            let face_order = (local_order[0] + local_order[1] + local_order[2]) * third;
            (turned(face_order, rotation_rate) - advection) * self.areas.site(f).s()
        });
        let transport = self.gather.weigh(&on_faces);
        self.held(Field::from_fn(order.len(), |v| {
            molecular.site(v) + transport.site(v) * (1.0 / self.dual_areas.site(v).s())
        }))
    }

    /// The alignment at each of `n_frames`, by explicit midpoint steps (numga's `evolution`).
    #[must_use]
    pub fn evolution(
        &self,
        activity: f64,
        initial: Field<Order>,
        time_step: f64,
        n_frames: usize,
        n_substeps: usize,
    ) -> Vec<Field<Order>> {
        let step = |order: &Field<Order>| -> Field<Order> {
            let midpoint = order + &(self.rate(activity, order) * (time_step / 2.0));
            order + &(self.rate(activity, &midpoint) * time_step)
        };
        frames(initial, n_frames, n_substeps, step)
    }
}

/// A state and those `n_substeps` steps apart after it, `n_frames` in all.
fn frames<X: Clone>(
    initial: X,
    n_frames: usize,
    n_substeps: usize,
    step: impl Fn(&X) -> X,
) -> Vec<X> {
    let mut states = vec![initial];
    for _ in 1..n_frames {
        let mut state = states.last().expect("the initial state").clone();
        for _ in 0..n_substeps {
            state = step(&state);
        }
        states.push(state);
    }
    states
}
