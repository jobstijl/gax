//! Hand-written conveniences for the standard algebras: constructors with geometric meaning,
//! and the geometry built on them.
//!
//! These are inherent functions on the generated types. Constructors such as
//! `Point::xyz(x, y, z)` and `Motor::translation(d)` fix the sign conventions in one place;
//! coordinates enter only through the plain ones (`xyz`, `direction`, `new`, CGA's `up`), and
//! the rest take gax values. On top of them come motors between flats ([`Between`]),
//! `look_at`, `interpolate`, `angle`, reflections, principal frames of inertia, and conformal
//! points and spheres.

#[cfg(feature = "pga3d")]
pub use pga3d_extras::{PrincipalInertia, PrincipalMobility};

#[cfg(any(
    feature = "pga2d",
    feature = "pga3d",
    feature = "vga2d",
    feature = "vga3d"
))]
/// The elements a motor (or a rotor) carries onto one another, for `Motor::between` and
/// `Rotor::between`: planes, lines and points in PGA3D, lines and points in PGA2D, vectors and
/// bivectors in VGA3D, vectors in VGA2D.
///
/// ```
/// use gax::ApproxEq;
/// use gax::pga3d::{Motor, Plane, Point};
/// let a = Plane::<(), f64>::with_normal(Point::direction(1.0, 0.0, 0.0), 0.0);
/// let b = Plane::with_normal(Point::direction(0.0, 1.0, 0.0), 2.0);
/// let m = Motor::between(a, b);
/// let moved = (m >> a).normalized();
/// assert!(moved.approx_eq(&b.normalized(), 1e-12));
/// ```
pub trait Between<M>: Sized {
    /// The motor that carries `a` onto `b`.
    fn between(a: Self, b: Self) -> crate::Unit<M>;
}

#[cfg(any(
    feature = "pga2d",
    feature = "pga3d",
    feature = "vga2d",
    feature = "vga3d"
))]
/// `exp(log(b / a) / 2)`, the square root of the ratio: the motion that carries `a` onto `b`.
/// The ratio is normalized first, so `a` and `b` need not be. A kind listed with a method
/// passes both through it first: points are unitized, as no motor carries a point onto its
/// negative (motors keep the sign of the weight).
macro_rules! between {
    ($alg:ident: $($k:ident $(.$prep:ident())?),* => $versor:ident, $biv:ident) => {$(
        // Of either orientation (ADR-051): the ratio of two elements of the same one is
        // extrinsic, a motion.
        impl<T: crate::Real, O: crate::Orientation> Between<crate::$alg::$versor<(), T>> for crate::$alg::oriented::$k<(), T, O> {
            #[inline]
            fn between(a: Self, b: Self) -> crate::Unit<crate::$alg::$versor<(), T>> {
                // `O · O` is extrinsic for either orientation (ADR-052): the ratio is a motion.
                let ratio = b$(.$prep())? / a$(.$prep())?;
                let half: crate::$alg::$biv<(), T> = ratio.unit().log();
                half.gp(T::from_f64(0.5)).exp()
            }
        }
    )*};
}
#[cfg(feature = "pga3d")]
between!(pga3d: Plane, Line, Point.unitized() => Motor, Line);
#[cfg(feature = "pga2d")]
between!(pga2d: Line, Point.unitized() => Motor, Twist);
#[cfg(feature = "vga3d")]
between!(vga3d: Vector, Bivector => Rotor, Bivector);
#[cfg(feature = "vga2d")]
between!(vga2d: Vector => Rotor, Bivector);

/// Written once for PGA2D, PGA3D and VGA3D through the value traits: their kinds differ (a
/// rotation is about a point in 2D, about a line in 3D, in a plane in VGA), the expressions do
/// not.
#[cfg(any(
    feature = "pga2d",
    feature = "pga3d",
    feature = "vga2d",
    feature = "vga3d"
))]
mod shared {
    use crate::{Exp, Extensor, Gp, GradePart, Log, Real, Reverse, Unit};

    /// `−(rate/2) x̂`: the twist of a rotation at `rate` about the flat `x` (a line in PGA3D, a
    /// point in PGA2D, a plane through the origin in VGA3D), normalized first.
    #[cfg(any(feature = "pga2d", feature = "pga3d", feature = "vga3d"))]
    #[inline]
    pub fn rotation_twist<X: crate::Normalize + Gp<T, Output = X>, T: Real>(x: X, rate: T) -> X {
        x.normalized().gp(rate * T::from_f64(-0.5))
    }

    /// The rigid motion from `a` to `b` at `t`, `a exp(t log(~a b))`, the shorter way: the
    /// relative motor taken with its scalar part non-negative (`m` and `−m` are one motion).
    #[inline]
    pub fn interpolate<M, B, T>(a: Unit<M>, b: Unit<M>, t: T) -> Unit<M>
    where
        T: Real,
        M: Extensor<Slots = (), Coef = T> + Reverse<Output = M> + Gp<M, Output = M>,
        M: Gp<T, Output = M>,
        M::Kind: GradePart<0>,
        M: Log<Output = B>,
        B: Gp<T, Output = B> + Exp<Output = Unit<M>>,
    {
        let rel = (a.reverse() * b).into_inner();
        let s = crate::cast::grade::<M, 0>(&rel).coeffs().as_ref()[0];
        let sign = T::select_lt(s, T::zero(), -T::one(), T::one());
        let rel: Unit<M> = Unit::new_unchecked(rel.gp(sign));
        a * rel.log().gp(t).exp()
    }
}

/// [`IdealNorm`](crate::IdealNorm) for the points (the inherent `ideal_norm_squared`) and the
/// `Direction`s of a PGA, of either orientation: the antinorm of the coefficients read as an
/// intrinsic value, whose complement the metric measures.
#[cfg(any(feature = "pga2d", feature = "pga3d"))]
macro_rules! ideal_norm {
    ($alg:ident: $($c:ident),+; $dot_doc:literal) => {
        impl<T: crate::Real, O: crate::Orientation> crate::IdealNorm for crate::$alg::oriented::Point<(), T, O> {
            #[inline]
            fn ideal_norm_squared(self) -> T {
                crate::$alg::oriented::Point::ideal_norm_squared(self)
            }
        }

        impl<T: crate::Real, O: crate::Orientation> crate::IdealNorm
            for crate::$alg::oriented::Direction<(), T, O>
        {
            #[inline]
            fn ideal_norm_squared(self) -> T {
                crate::$alg::oriented::Direction::ideal_norm_squared(self)
            }
        }

        // The same names as on the points, so that concrete code needs no import.
        impl<T: crate::Coef, O: crate::Orientation> crate::$alg::oriented::Direction<(), T, O> {
            /// The ideal inner product: the dot product of two directions, which the metric's
            /// inner product (`a | b`, zero for directions) cannot give; a point's
            /// `ideal_dot`, on the part that holds directions only.
            ///
            #[doc = $dot_doc]
            #[inline]
            pub fn ideal_dot(self, other: Self) -> T {
                T::zero() $(+ self.$c() * other.$c())+
            }

            /// The squared ideal norm: a squared length, without the square root.
            #[inline]
            pub fn ideal_norm_squared(self) -> T {
                self.ideal_dot(self)
            }
        }

        impl<T: crate::Real, O: crate::Orientation> crate::$alg::oriented::Direction<(), T, O> {
            /// The ideal norm: the length of the direction (`norm()` is its weight, 0).
            #[inline]
            pub fn ideal_norm(self) -> T {
                self.ideal_norm_squared().sqrt()
            }
        }
    };
}
#[cfg(feature = "pga3d")]
ideal_norm!(
    pga3d: e032, e013, e021;
    "```\nuse gax::pga3d::{Direction, Point};\nlet (a, b) = (Direction::<(), f64>::new(1.0, 2.0, 2.0), Direction::new(2.0, 0.0, 3.0));\nassert_eq!(a.ideal_dot(b), 8.0);\nassert_eq!((a.ideal_norm_squared(), a.ideal_norm()), (9.0, 3.0));\nassert_eq!(a.ideal_dot(b), Point::from(a).ideal_dot(Point::from(b)));\n```"
);
#[cfg(feature = "pga2d")]
ideal_norm!(
    pga2d: e20, e01;
    "```\nuse gax::pga2d::{Direction, Point};\nlet (a, b) = (Direction::<(), f64>::new(3.0, 4.0), Direction::new(2.0, 1.0));\nassert_eq!(a.ideal_dot(b), 10.0);\nassert_eq!((a.ideal_norm_squared(), a.ideal_norm()), (25.0, 5.0));\nassert_eq!(a.ideal_dot(b), Point::from(a).ideal_dot(Point::from(b)));\n```"
);

#[cfg(feature = "pga3d")]
mod pga3d_extras {
    use crate::map::{Dense, LinearMap, SquareLinearMap};
    use crate::pga3d::{Forque, Line, Motor, Plane, Point, Translator, oriented};
    use crate::{Of, Real, Slots, Unit};

    impl<T: Real> Point<(), T> {
        /// The origin, `e123`: the point `(0, 0, 0)` with weight 1.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// assert_eq!(Point::<(), f64>::origin(), Point::xyz(0.0, 0.0, 0.0));
        /// ```
        #[inline]
        pub fn origin() -> Self {
            Point::new(T::zero(), T::zero(), T::zero(), T::one())
        }

        /// The Euclidean point `(x, y, z)`, with weight 1: `x e032 + y e013 + z e021 + e123`.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let p = Point::xyz(1.0, 2.0, 3.0);
        /// assert_eq!(p.e123(), 1.0);
        /// ```
        #[inline]
        pub fn xyz(x: T, y: T, z: T) -> Self {
            Point::new(x, y, z, T::one())
        }

        /// The direction `(x, y, z)`: a point at infinity, with weight 0.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let up = Point::<(), f64>::direction(0.0, 0.0, 1.0);
        /// assert_eq!(up.e123(), 0.0);
        /// // The difference of two points is a direction.
        /// assert_eq!(Point::xyz(1.0, 2.0, 3.0) - Point::xyz(1.0, 2.0, 2.0), up);
        /// ```
        #[inline]
        pub fn direction(x: T, y: T, z: T) -> Self {
            Point::new(x, y, z, T::zero())
        }
    }

    impl<T: crate::ConstCoef> Point<(), T> {
        /// The origin as a constant, for the coefficient types with constant zero and one
        /// ([`ConstCoef`](crate::ConstCoef)); [`origin`](Point::origin) is the same for every
        /// coefficient type.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// const EYE: Point<(), f32> = Point::ORIGIN;
        /// assert_eq!(EYE, Point::xyz(0.0, 0.0, 0.0));
        /// ```
        pub const ORIGIN: Self = Point::new(T::ZERO, T::ZERO, T::ZERO, T::ONE);
    }

    // Methods of points of either orientation (ADR-051): positions are intrinsic, meets of
    // three planes extrinsic.
    impl<T: Real, O: crate::Orientation> oriented::Point<(), T, O> {
        /// The angle between this direction and `other` (points at infinity), in `[0, π]`: with
        /// `A` and `B` the planes through the origin orthogonal to them, `atan2` of the norm of
        /// their meet (a line through the origin, its norm the sine) and their inner product (the
        /// cosine), scaled alike, so the directions need no normalizing and the angle is well
        /// conditioned at every angle. (Directions have no signed angle in space: no orientation
        /// of a plane is singled out.)
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let (a, b) = (Point::<(), f64>::direction(1.0, 0.0, 0.0), Point::direction(0.0, 0.0, -2.0));
        /// assert!((a.angle_between(b) - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        /// ```
        pub fn angle_between(self, other: Self) -> T {
            let zero = T::zero();
            let a = Plane::new(self.e032(), self.e013(), self.e021(), zero);
            let b = Plane::new(other.e032(), other.e013(), other.e021(), zero);
            (a ^ b).norm().atan2((a | b).s())
        }

        /// Euclidean coordinates `(x/w, y/w, z/w)`. Not finite for directions.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// assert_eq!(Point::<(), f64>::new(2.0, 4.0, 6.0, 2.0).to_euclidean(), [1.0, 2.0, 3.0]);
        /// ```
        #[inline]
        pub fn to_euclidean(self) -> [T; 3] {
            let r = self.e123().recip();
            [self.e032() * r, self.e013() * r, self.e021() * r]
        }

        /// The same point with weight exactly `+1` (unitized): divided by its signed weight.
        /// A meet or a reflection can return a point with any weight, even a negative one, and
        /// `normalized()` keeps the sign; differences of unitized points are directions. Not
        /// for directions (weight 0).
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let p = Point::<(), f64>::new(2.0, 4.0, 6.0, -2.0);
        /// assert_eq!(p.unitized().c, [-1.0, -2.0, -3.0, 1.0]);
        /// ```
        #[inline]
        pub fn unitized(self) -> Self {
            self.gp(self.e123().recip())
        }

        /// The position of this point: the intrinsic point of weight `+1` at the same place
        /// (ADR-051). A meet of planes, or of a joined line with a plane, is a point of either
        /// orientation, its sign a handedness; as a place to be it is this.
        ///
        /// ```
        /// use gax::pga3d::{Plane, Point};
        /// let (x, y, z) = (Plane::new(1.0, 0.0, 0.0, -1.0), Plane::new(0.0, 1.0, 0.0, -2.0), Plane::new(0.0, 0.0, 1.0, -3.0));
        /// let corner = x ^ y ^ z; // extrinsic
        /// assert_eq!(corner.position(), Point::<(), f64>::xyz(1.0, 2.0, 3.0));
        /// ```
        #[inline]
        pub fn position(self) -> Point<(), T> {
            self.unitized().with_orientation()
        }

        /// The ideal norm `sqrt(x² + y² + z²)`: the length of a direction (a velocity, a
        /// displacement). `norm()` is the weight, which is 0 for directions.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// assert_eq!(Point::direction(2.0, 3.0, 6.0).ideal_norm(), 7.0);
        /// ```
        #[inline]
        pub fn ideal_norm(self) -> T {
            self.ideal_norm_squared().sqrt()
        }

        /// The distance between this point and `q`, both finite (of any non-zero weight, either
        /// orientation): the ideal norm of the difference of their positions.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let (p, q) = (Point::<(), f64>::xyz(1.0, 2.0, 3.0), Point::new(6.0, 6.0, 10.0, 2.0));
        /// assert_eq!(p.distance(q), 3.0); // q is (3, 3, 5)
        /// ```
        #[inline]
        pub fn distance<Q: crate::Orientation>(self, q: oriented::Point<(), T, Q>) -> T {
            (q.position() - self.position()).ideal_norm()
        }
    }

    impl<T: Real, O: crate::Orientation> oriented::Point<(), T, O> {
        /// The box around points: its least and its greatest corner, the points of weight one
        /// with the least and the greatest of each coordinate, or `None` for no points. The
        /// points may have any weight but zero (a direction is nowhere); a coordinate that is
        /// NaN is skipped, as `f64::min` skips it.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let points = [Point::xyz(1.0, 5.0, 0.0), Point::xyz(-2.0, 3.0, 4.0), Point::new(6.0, 8.0, 2.0, 2.0)];
        /// let [low, high] = Point::bounding_box(points).unwrap();
        /// assert_eq!((low, high), (Point::xyz(-2.0, 3.0, 0.0), Point::xyz(3.0, 5.0, 4.0)));
        /// assert_eq!(low.lerp(high, 0.5), Point::xyz(0.5, 4.0, 2.0)); // the box's centre
        /// assert_eq!(Point::<(), f64>::bounding_box([]), None);
        /// ```
        pub fn bounding_box(points: impl IntoIterator<Item = Self>) -> Option<[Self; 2]> {
            let mut points = points.into_iter().map(Self::unitized);
            let first = points.next()?;
            Some(points.fold([first, first], |[low, high], p| {
                [
                    Self::from_coeffs(core::array::from_fn(|i| low.c[i].min(p.c[i]))),
                    Self::from_coeffs(core::array::from_fn(|i| high.c[i].max(p.c[i]))),
                ]
            }))
        }

        /// The centroid of points: their sum, unitized. For points of weight one it is their
        /// mean; for other weights the centre of mass, each point counted by its weight (a
        /// direction among them shifts the result by its share). With no points, or weights
        /// summing to zero, there is none, and the coefficients are not finite (NaN for no
        /// points), as [`unitized`](Self::unitized) of a direction.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let corners = [Point::xyz(0.0, 0.0, 0.0), Point::xyz(3.0, 0.0, 0.0), Point::xyz(0.0, 6.0, 3.0)];
        /// assert_eq!(Point::centroid(corners), Point::xyz(1.0, 2.0, 1.0));
        /// // Weights are masses: three at the origin and one at x = 4 balance at x = 1.
        /// let (heavy, light) = (Point::<(), f64>::origin().gp(3.0), Point::xyz(4.0, 0.0, 0.0));
        /// assert_eq!(Point::centroid([heavy, light]), Point::xyz(1.0, 0.0, 0.0));
        /// assert!(Point::<(), f64>::centroid([]).e123().is_nan());
        /// ```
        #[inline]
        pub fn centroid(points: impl IntoIterator<Item = Self>) -> Self {
            points
                .into_iter()
                .fold(Self::zero(), |sum, p| sum + p)
                .unitized()
        }
    }

    impl<T: crate::Coef, O: crate::Orientation> oriented::Point<(), T, O> {
        /// The squared ideal norm `x² + y² + z²`: a squared length, without the square root.
        /// It is the squared antinorm of an intrinsic point (a point by its coordinates), which
        /// measures the point's complement; a point of either orientation has this one.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let d = Point::<(), f64>::direction(2.0, 3.0, 6.0);
        /// assert_eq!(d.ideal_norm_squared(), 49.0);
        /// assert_eq!(d.ideal_norm_squared(), d.antinorm_squared());
        /// ```
        #[inline]
        pub fn ideal_norm_squared(self) -> T {
            self.with_orientation::<crate::Intrinsic>()
                .antinorm_squared()
        }

        /// The ideal inner product `x x' + y y' + z z'`: the dot product of two directions,
        /// which the metric's inner product (`a | b`, zero for directions) cannot give.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let (a, b) = (Point::<(), f64>::direction(1.0, 2.0, 2.0), Point::direction(2.0, 0.0, -1.0));
        /// assert_eq!(a.ideal_dot(b), 0.0);
        /// assert_eq!((a | b).s(), 0.0); // as for any two directions
        /// ```
        #[inline]
        pub fn ideal_dot(self, other: Self) -> T {
            self.e032() * other.e032() + self.e013() * other.e013() + self.e021() * other.e021()
        }

        /// The affine combination `(1 − t) p + t q`: for two points of weight one the point of
        /// weight one a fraction `t` of the way from this one to `q` (the midpoint at
        /// `t = 0.5`, beyond `q` for `t > 1`), for two directions the direction between them.
        /// Weights interpolate too, so points of other weights are better
        /// [`unitized`](Self::unitized) first.
        ///
        /// ```
        /// use gax::pga3d::Point;
        /// let (p, q) = (Point::<(), f64>::xyz(1.0, 2.0, 3.0), Point::xyz(5.0, 2.0, -1.0));
        /// assert_eq!(p.lerp(q, 0.25), Point::xyz(2.0, 2.0, 2.0));
        /// assert_eq!((p.lerp(q, 0.0), p.lerp(q, 1.0)), (p, q));
        /// assert_eq!(p.lerp(q, 0.5), Point::centroid([p, q]));
        /// ```
        #[inline]
        #[must_use]
        pub fn lerp(self, q: Self, t: T) -> Self {
            self.gp(T::one() - t) + q.gp(t)
        }
    }

    impl<T: Real> Plane<(), T> {
        /// The plane at infinity, `e0`: it contains every direction, and its join with a point is
        /// the point's weight.
        ///
        /// ```
        /// use gax::pga3d::{Plane, Point};
        /// let p = Point::<(), f64>::new(2.0, 4.0, 6.0, 2.0);
        /// assert_eq!((Plane::infinity() & p).s(), 2.0);
        /// assert_eq!((Plane::infinity() & Point::direction(1.0, 0.0, 0.0)).s(), 0.0);
        /// ```
        #[inline]
        pub fn infinity() -> Self {
            Plane::new(T::zero(), T::zero(), T::zero(), T::one())
        }

        /// The plane `n · x = d` with normal `n`, a direction of either orientation (not
        /// necessarily of unit length; its weight is ignored). The inverse of
        /// [`normal`](oriented::Plane::normal).
        ///
        /// ```
        /// use gax::pga3d::{Plane, Point};
        /// let floor = Plane::<(), f64>::with_normal(Point::direction(0.0, 0.0, 1.0), 2.0); // z = 2
        /// // The join with a point is its signed distance, positive along the normal.
        /// assert_eq!((floor & Point::xyz(1.0, 1.0, 5.0)).s(), 3.0);
        /// assert_eq!(floor.normal(), Point::direction(0.0, 0.0, 1.0));
        /// ```
        #[inline]
        pub fn with_normal<O: crate::Orientation>(n: oriented::Point<(), T, O>, d: T) -> Self {
            Plane::new(n.e032(), n.e013(), n.e021(), -d)
        }

        /// The plane through the origin perpendicular to the direction `d` (of either
        /// orientation), with normal `d`.
        ///
        /// ```
        /// use gax::pga3d::{Plane, Point};
        /// let p = Plane::<(), f64>::orthogonal_to(Point::direction(0.0, 0.0, 2.0));
        /// // Through the origin, normal (0, 0, 2): the distance of a point, scaled by 2.
        /// assert_eq!((p & Point::xyz(3.0, 4.0, 1.0)).s(), 2.0);
        /// ```
        #[inline]
        pub fn orthogonal_to<O: crate::Orientation>(d: oriented::Point<(), T, O>) -> Self {
            Self::with_normal(d, T::zero())
        }
    }

    impl<T: crate::ConstCoef> Plane<(), T> {
        /// The plane at infinity as a constant ([`infinity`](Plane::infinity), for the
        /// coefficient types of [`ConstCoef`](crate::ConstCoef)).
        ///
        /// ```
        /// use gax::pga3d::Plane;
        /// const HORIZON: Plane<(), f32> = Plane::INFINITY;
        /// assert_eq!(HORIZON, Plane::infinity());
        /// ```
        pub const INFINITY: Self = Plane::new(T::ZERO, T::ZERO, T::ZERO, T::ONE);
    }

    impl<T: Real, M: crate::Orientation> oriented::Plane<(), T, M> {
        /// The normal `(a, b, c)` of the plane `a x + b y + c z + d = 0`, as a direction: it
        /// points to the side where `plane & x` is positive, and its length is the plane's
        /// norm. For a join of three points `p & q & r` it is the normal of their winding,
        /// `(q − p) × (r − p)` for points of weight one, so that the points turn
        /// counterclockwise seen from where it points.
        ///
        /// ```
        /// use gax::pga3d::{Plane, Point};
        /// let tilted = Plane::<(), f64>::new(1.0, 2.0, 2.0, -3.0);
        /// assert_eq!(tilted.normal(), Point::direction(1.0, 2.0, 2.0));
        /// let (p, q, r) = (Point::xyz(1.0, 0.0, 0.0), Point::xyz(2.0, 0.0, 0.0), Point::xyz(1.0, 1.0, 0.0));
        /// assert_eq!((p & q & r).normal(), Point::direction(0.0, 0.0, 1.0));
        /// ```
        #[inline]
        pub fn normal(self) -> Point<(), T> {
            Point::direction(self.e1(), self.e2(), self.e3())
        }

        /// Reflect a point (or a direction) in this plane: `>>` with the normalized plane, whose
        /// sign the point's orientation picks (ADR-051). The plane's own orientation, a meet's
        /// or a join's, does not matter: it enters twice.
        ///
        /// ```
        /// use gax::pga3d::{Plane, Point};
        /// let wall = Plane::with_normal(Point::direction(1.0, 0.0, 0.0), 0.0);
        /// let v = wall.reflect(Point::direction(1.0, 0.5, 0.0));
        /// assert_eq!([v.e032(), v.e013(), v.e021()], [-1.0, 0.5, 0.0]);
        /// // The same wall as the join of three of its points.
        /// let joined = Point::xyz(0.0, 0.0, 0.0) & Point::xyz(0.0, 1.0, 0.0) & Point::xyz(0.0, 0.0, 1.0);
        /// assert_eq!(joined.reflect(Point::direction(1.0, 0.5, 0.0)), v);
        /// ```
        #[inline]
        pub fn reflect<O: crate::Orientation>(
            self,
            x: oriented::Point<(), T, O>,
        ) -> oriented::Point<(), T, O> {
            self.normalized() >> x
        }
    }

    /// The inertia of a rigid body in its principal frame (centre of mass at the origin, principal
    /// axes along x, y, z): a map from twists to forques (momenta) stored as four numbers
    /// instead of the 36 of a dense `Line<(Line,)>`.
    ///
    /// It is the compact representation of `Σ m X ∨ (X × B)` over the body's mass points: the
    /// translation part of a twist maps to linear momentum through the mass, and the rotation
    /// part to angular momentum through the principal moments. Anything a dense map offers is
    /// available through [`PrincipalInertia::to_dense`], for example moving the body with
    /// `m >> inertia.to_dense().of(m << Line::slot())`.
    ///
    /// ```
    /// use gax::pga3d::{Line, PrincipalInertia};
    /// let inertia = PrincipalInertia::new(2.0, [0.5, 0.75, 1.0]);
    /// let twist = Line::new(0.1, 0.2, 0.3, 1.0, 0.0, 0.0);
    /// let momentum = inertia.of(twist);
    /// assert_eq!(inertia.inverse_of(momentum), twist);
    /// ```
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct PrincipalInertia<T> {
        /// The total mass.
        pub mass: T,
        /// The principal moments about x, y and z.
        pub moments: [T; 3],
    }

    impl<T: Real> PrincipalInertia<T> {
        /// A body of the given mass and principal moments.
        ///
        /// ```
        /// use gax::pga3d::PrincipalInertia;
        /// let body = PrincipalInertia::new(2.0, [0.5, 0.75, 1.0]);
        /// assert_eq!((body.mass, body.moments[2]), (2.0, 1.0));
        /// ```
        #[inline]
        pub fn new(mass: T, moments: [T; 3]) -> Self {
            PrincipalInertia { mass, moments }
        }

        /// The momentum of a twist: six products.
        ///
        /// ```
        /// use gax::pga3d::{Line, PrincipalInertia};
        /// let body = PrincipalInertia::new(2.0, [0.5, 0.75, 1.0]);
        /// let b = Line::new(0.1, 0.2, 0.3, 1.0, 0.0, 0.0);
        /// let f = body.of(b);
        /// // The velocity (the ideal part) goes through the mass to the Euclidean part of the
        /// // momentum, the angular velocity through the moments to its ideal part: a dual line.
        /// assert_eq!((f.e23(), f.e01()), (2.0 * b.e01(), 0.5 * b.e23()));
        /// ```
        ///
        /// A map with open slots is composed: `body.of(m)` is `body ∘ m`, scaled column by
        /// column, without building the dense map (ADR-044). A twist is extrinsic (a turn about
        /// a line), a momentum intrinsic (a line oriented along itself, ADR-051).
        #[inline]
        pub fn of<S: Slots>(self, b: Line<S, T>) -> Forque<S, T> {
            let (m, i) = (self.mass, self.moments);
            Forque::from_coeffs(swap_scaled::<S, T>(&b.c, [m, m, m, i[0], i[1], i[2]]))
        }

        /// The twist of a momentum, the inverse map: four reciprocals and six products.
        ///
        /// ```
        /// use gax::pga3d::{Line, PrincipalInertia};
        /// let body = PrincipalInertia::new(4.0, [0.5, 0.25, 2.0]);
        /// let b = Line::new(1.0, -0.5, 0.25, 2.0, 0.5, -1.0);
        /// assert_eq!(body.inverse_of(body.of(b)), b);
        /// ```
        #[inline]
        pub fn inverse_of<S: Slots>(self, f: Forque<S, T>) -> Line<S, T> {
            self.inverse().of(f)
        }

        /// The inverse map, from momenta to twists, in the same four numbers: the mass and
        /// moments inverted (ADR-044).
        ///
        /// ```
        /// use gax::pga3d::{Line, PrincipalInertia};
        /// let body = PrincipalInertia::new(4.0, [0.5, 0.25, 2.0]);
        /// let b = Line::new(1.0, -0.5, 0.25, 2.0, 0.5, -1.0);
        /// assert_eq!(body.inverse().of(body.of(b)), b);
        /// ```
        #[inline]
        pub fn inverse(self) -> PrincipalMobility<T> {
            PrincipalMobility {
                inverse_mass: self.mass.recip(),
                inverse_moments: self.moments.map(Real::recip),
            }
        }

        /// The dense map `Forque <- Line`, from twists to momenta.
        ///
        /// ```
        /// use gax::pga3d::{Line, PrincipalInertia};
        /// let body = PrincipalInertia::new(2.0, [0.5, 0.75, 1.0]);
        /// let b = Line::new(0.1, 0.2, 0.3, 1.0, -1.0, 0.5);
        /// assert_eq!(body.to_dense().of(b), body.of(b));
        /// ```
        #[inline]
        pub fn to_dense(self) -> Forque<(Line,), T> {
            self.of(Line::slot())
        }

        /// The kinetic energy form `B & I[B]` on twists (twice the kinetic energy): a twist joined
        /// with a momentum, an extrinsic scalar, unchanged by mirrors.
        ///
        /// ```
        /// use gax::pga3d::{Line, PrincipalInertia};
        /// let body = PrincipalInertia::new(2.0, [0.5, 0.75, 1.0]);
        /// let b = Line::new(0.1, 0.2, 0.3, 1.0, -1.0, 0.5);
        /// let twice_energy: f64 = body.energy_form().of(b).of(b).s();
        /// assert!((twice_energy - (b & body.of(b)).s()).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn energy_form(self) -> crate::pga3d::Scalar<(Line, Line), T> {
            Line::slot() & self.to_dense()
        }
    }

    /// The coefficients of a line with its two halves swapped (the Euclidean part to the ideal
    /// one and back) and row `r` scaled by `k[r]`: the action of the principal maps.
    #[inline(always)]
    fn swap_scaled<S: Slots, T: Real>(c: &[S::Arr<T>; 6], k: [T; 6]) -> [S::Arr<T>; 6] {
        core::array::from_fn(|r| S::map(&c[(r + 3) % 6], &mut |x: &T| k[r] * *x))
    }

    /// The inverse of a [`PrincipalInertia`]: a map from momenta (forques) to twists, stored as
    /// the inverse mass and the inverse principal moments (ADR-044).
    ///
    /// ```
    /// use gax::pga3d::{Line, PrincipalInertia};
    /// let mobility = PrincipalInertia::new(2.0, [0.5, 0.75, 0.25]).inverse();
    /// let f = Line::new(2.0, 0.0, 0.0, 0.0, 0.0, 1.0).with_orientation::<gax::Intrinsic>();
    /// let b = mobility.of(f);
    /// // The angular part of the momentum through the mass, the linear part through the moments.
    /// assert_eq!((b.e01(), b.e12()), (1.0, 4.0));
    /// ```
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct PrincipalMobility<T> {
        /// The reciprocal of the mass.
        pub inverse_mass: T,
        /// The reciprocals of the principal moments about x, y and z.
        pub inverse_moments: [T; 3],
    }

    impl<T: Real> PrincipalMobility<T> {
        /// The twist of a momentum: six products. A map is composed, as for
        /// [`PrincipalInertia::of`].
        #[inline]
        pub fn of<S: Slots>(self, f: Forque<S, T>) -> Line<S, T> {
            let (r, i) = (self.inverse_mass, self.inverse_moments);
            Line::from_coeffs(swap_scaled::<S, T>(&f.c, [i[0], i[1], i[2], r, r, r]))
        }

        /// The inertia this is the inverse of.
        #[inline]
        pub fn inverse(self) -> PrincipalInertia<T> {
            PrincipalInertia {
                mass: self.inverse_mass.recip(),
                moments: self.inverse_moments.map(Real::recip),
            }
        }

        /// The dense map `Line <- Forque`, from momenta to twists.
        #[inline]
        pub fn to_dense(self) -> Line<(Forque,), T> {
            self.of(Forque::slot())
        }
    }

    // The structured maps as maps (ADR-044): their dense forms for everything else, their own
    // paths for applying, solving and inverting, and for composing as the outer map.

    impl<T: Real> LinearMap for PrincipalInertia<T> {
        type Kind = Forque;
        type Slots = (Line,);
        type Coef = T;
        #[inline]
        fn to_dense(self) -> Dense<Self> {
            Self::to_dense(self)
        }
    }

    impl<T: Real> LinearMap for PrincipalMobility<T> {
        type Kind = Line;
        type Slots = (Forque,);
        type Coef = T;
        #[inline]
        fn to_dense(self) -> Dense<Self> {
            Self::to_dense(self)
        }
    }

    impl<T: Real> SquareLinearMap for PrincipalInertia<T> {
        type Input = Line;
        type Inverse = PrincipalMobility<T>;
        #[inline]
        fn of(self, x: Line<(), T>) -> Forque<(), T> {
            self.of(x)
        }
        #[inline]
        fn solve(self, b: Forque<(), T>) -> Line<(), T> {
            self.inverse_of(b)
        }
        #[inline]
        fn inverse(self) -> PrincipalMobility<T> {
            PrincipalInertia::inverse(self)
        }
    }

    impl<T: Real> SquareLinearMap for PrincipalMobility<T> {
        type Input = Forque;
        type Inverse = PrincipalInertia<T>;
        #[inline]
        fn of(self, x: Forque<(), T>) -> Line<(), T> {
            self.of(x)
        }
        #[inline]
        fn solve(self, b: Line<(), T>) -> Forque<(), T> {
            self.inverse().of(b)
        }
        #[inline]
        fn inverse(self) -> PrincipalInertia<T> {
            PrincipalMobility::inverse(self)
        }
    }

    impl<S: Slots, T: Real> Of<Line<S, T>> for PrincipalInertia<T> {
        type Output = Forque<S, T>;
        #[inline]
        fn of(self, b: Line<S, T>) -> Forque<S, T> {
            PrincipalInertia::of(self, b)
        }
    }

    impl<S: Slots, T: Real> Of<Forque<S, T>> for PrincipalMobility<T> {
        type Output = Line<S, T>;
        #[inline]
        fn of(self, f: Forque<S, T>) -> Line<S, T> {
            PrincipalMobility::of(self, f)
        }
    }

    impl<T: Real> Motor<(), T> {
        /// The motor that carries `a` onto `b`: planes, lines or points. It is the square root
        /// of their ratio, `sqrt(b / a)`: `b / a` is the motion from `a` to `b` twice (the
        /// product of two reflections, for planes), and its square root goes halfway. The
        /// result is exact for oriented planes and lines, `m >> a == b` (`a` and `b` need not
        /// be normalized); points are taken with positive weight.
        ///
        /// Two planes meet in the axis of a rotation (parallel planes, a translation); two
        /// lines give a screw. Computed as `exp(log(b / a) / 2)`, which stays precise near a
        /// half turn, where `normalize(1 + b / a)` (the cheaper `(b / a).sqrt()` for unit `a`
        /// and `b`) loses the angle to cancellation. Not defined for `b = -a`: a half turn about
        /// any of infinitely many axes.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Plane, Point};
        /// use gax::ApproxEq;
        /// let (p, q) = (Point::<(), f64>::xyz(1.0, 2.0, 3.0), Point::xyz(0.0, 5.0, 3.0));
        /// let (r, s) = (Point::xyz(1.0, 2.0, 4.0), Point::xyz(0.0, 6.0, 3.0));
        /// // The motor that lays the line p r onto the line q s.
        /// let m = Motor::between(p & r, q & s);
        /// let l = (m >> (p & r)).normalized();
        /// assert!(l.approx_eq(&(q & s).normalized(), 1e-12));
        /// assert!((m >> p).to_euclidean()[0].abs() < 1e-12); // p lands on q s
        /// ```
        #[inline]
        pub fn between<X: crate::extras::Between<Self>>(a: X, b: X) -> Unit<Self> {
            X::between(a, b)
        }

        /// The translation by the direction `d` (a point at infinity, of either orientation:
        /// `Point::direction(x, y, z)`, or the difference `q - p` of two points of weight one,
        /// the translation from `p` to `q`). Only its ideal part is read.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point};
        /// let t = Motor::translation(Point::direction(1.0, 2.0, 3.0));
        /// let p = t >> Point::xyz(0.0, 0.0, 0.0);
        /// assert_eq!(p.to_euclidean(), [1.0, 2.0, 3.0]);
        /// let (a, b) = (Point::xyz(1.0, 1.0, 1.0), Point::xyz(2.0, 3.0, 4.0));
        /// assert_eq!(Motor::translation(b - a) >> a, b);
        /// ```
        #[inline]
        pub fn translation<O: crate::Orientation>(d: oriented::Point<(), T, O>) -> Unit<Self> {
            let h = T::from_f64(-0.5);
            // A translator `1 − (d/2) e0`, as a motor.
            let t = Translator::new(T::one(), d.e032() * h, d.e013() * h, d.e021() * h);
            Unit::new_unchecked(t.cast::<Motor>())
        }

        /// The rotation by `angle` (right-handed) about the `axis` line, which may be any line,
        /// not only one through the origin. For the axis through points `p` and `q`, pass
        /// `p & q`; the rotation is then counterclockwise when seen from `q` towards `p`.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point};
        /// let z_axis = Point::xyz(0.0, 0.0, 0.0) & Point::xyz(0.0, 0.0, 1.0);
        /// let r = Motor::rotation(z_axis, std::f64::consts::FRAC_PI_2);
        /// let p = (r >> Point::xyz(1.0, 0.0, 0.0)).to_euclidean();
        /// assert!(p[0].abs() < 1e-12 && (p[1] - 1.0).abs() < 1e-12);
        /// ```
        ///
        /// The axis may have either orientation (ADR-051): a turn about it (a meet of planes,
        /// extrinsic) or an arrow along it (a join of points, intrinsic), which turns by the
        /// right-hand rule; the coefficients are the same.
        #[inline]
        pub fn rotation<O: crate::Orientation>(
            axis: oriented::Line<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            crate::extras::shared::rotation_twist(
                axis.with_orientation::<crate::Extrinsic>(),
                angle,
            )
            .exp()
        }

        /// The rotation by `angle` about the axis through the origin along the direction `d` (a
        /// point at infinity of either orientation, of any length; its weight is ignored),
        /// right-handed about `d`: [`Motor::rotation`] about the join of the origin and `d`.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point};
        /// let up = Point::<(), f64>::direction(0.0, 0.0, 1.0);
        /// let r = Motor::rotation_about(up, std::f64::consts::FRAC_PI_2);
        /// let [x, y, z] = (r >> Point::xyz(1.0, 0.0, 0.0)).to_euclidean();
        /// assert!(x.abs() < 1e-12 && (y - 1.0).abs() < 1e-12 && z.abs() < 1e-12);
        /// ```
        #[inline]
        pub fn rotation_about<O: crate::Orientation>(
            d: oriented::Point<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            let o = T::zero();
            let axis = Point::xyz(o, o, o) & Point::direction(d.e032(), d.e013(), d.e021());
            Self::rotation(axis, angle)
        }

        /// The shortest rotation (about an axis through the origin) that turns the direction
        /// `from` into the direction `to`. With `A` and `B` the planes through the origin
        /// orthogonal to them, the axis is their meet `A ^ B` and the angle is
        /// `atan2(|A ^ B|, A | B)`: the meet's weight and the inner product are the sine and
        /// cosine, scaled alike, so no normalization is needed and the angle is well conditioned
        /// everywhere, a half turn included (a formula like `normalize(1 + B A)` loses the small
        /// scalar part to cancellation there). Opposite directions get a half turn about an
        /// axis perpendicular to both. The directions may have either orientation.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point};
        /// let z = Point::<(), f64>::direction(0.0, 0.0, 1.0);
        /// let r = Motor::rotation_between(z, Point::direction(0.0, 3.0, 0.0));
        /// let d = r >> Point::direction(0.0, 0.0, 1.0);
        /// assert!((d.e013() - 1.0).abs() < 1e-12 && d.e021().abs() < 1e-12);
        /// ```
        pub fn rotation_between<A: crate::Orientation, B: crate::Orientation>(
            from: oriented::Point<(), T, A>,
            to: oriented::Point<(), T, B>,
        ) -> Unit<Self> {
            let (o, zero) = (T::one(), T::zero());
            let a = Plane::orthogonal_to(from);
            let b = Plane::orthogonal_to(to);
            let meet = a ^ b;
            let angle = meet.norm().atan2((a | b).s());
            // Nearly parallel or opposite, the meet vanishes: turn about an axis orthogonal to
            // `A` instead (the meet of `A` with a plane orthogonal to it, `e` less its part
            // along `A`). The angle is right either way; branch-free, so that it traces.
            let an = a.normalized();
            let far = T::select_lt(an.e1().abs(), T::from_f64(0.9), o, zero);
            let e = Plane::new(far, o - far, zero, zero);
            let other = an ^ (e - an.gp((e | an).s()));
            let small = meet.norm() * (a.norm() * b.norm()).recip();
            let axis = crate::select_lt(small, T::from_f64(1e-6), other, meet);
            Self::rotation(axis, angle)
        }

        /// The screw motion from `a` to `b`, at `t` (`0` is `a`, `1` is `b`): `a exp(t log(~a b))`,
        /// the shorter way. `m` and `-m` are the same motion, and constructions such as
        /// [`Motor::look_at`] may return either as their input moves; `log` of the one with a
        /// negative scalar part is the long way round, nearly a full turn. So the relative motor
        /// is taken with its scalar part non-negative. Branch-free, so that it traces.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point};
        /// let z = Point::<(), f64>::direction(0.0, 0.0, 1.0);
        /// let (a, b) = (Motor::rotation_about(z, 0.1), Motor::rotation_about(z, 0.3));
        /// // The same motion as `b`, the other sign: still halfway is 0.2 rad, not a long turn.
        /// let b = gax::Unit::new_unchecked(b.into_inner() * -1.0);
        /// let d = Motor::interpolate(a, b, 0.5) >> Point::direction(1.0, 0.0, 0.0);
        /// assert!((d.e013() - 0.2f64.sin()).abs() < 1e-12);
        /// ```
        pub fn interpolate(a: Unit<Self>, b: Unit<Self>, t: T) -> Unit<Self> {
            crate::extras::shared::interpolate::<Self, Line<(), T>, T>(a, b, t)
        }

        /// The motor of a camera (or any frame) at `eye` whose forward axis `+z` points at
        /// `target` and whose `+y` axis is as close to `up` as it can be (no roll): the
        /// rotation between the axes, then a roll about the forward axis, then the translation.
        /// `up` is a direction of either orientation.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point};
        /// let m = Motor::look_at(
        ///     Point::<(), f64>::xyz(1.0, 2.0, 3.0),
        ///     Point::xyz(1.0, 2.0, 13.0),
        ///     Point::direction(0.0, 1.0, 0.0),
        /// );
        /// let f = m >> Point::direction(0.0, 0.0, 1.0);
        /// let u = m >> Point::direction(0.0, 1.0, 0.0);
        /// assert!((f.e021() - 1.0).abs() < 1e-12 && (u.e013() - 1.0).abs() < 1e-12);
        /// assert_eq!((m >> Point::xyz(0.0, 0.0, 0.0)).to_euclidean(), [1.0, 2.0, 3.0]);
        /// ```
        pub fn look_at<U: crate::Orientation>(
            eye: Point<(), T>,
            target: Point<(), T>,
            up: oriented::Point<(), T, U>,
        ) -> Unit<Self> {
            let (o, zero) = (T::one(), T::zero());
            let [ex, ey, ez] = eye.to_euclidean();
            let [tx, ty, tz] = target.to_euclidean();
            // The frame: z forward, x = up × z (normalized), y = z × x, then its rotor
            // (Shepperd's method, well conditioned for every rotation). Built from the frame
            // rather than as a turn and a roll: a shortest rotation between nearly opposite
            // directions takes its axis from rounding, and looking nearly along `up` (from above,
            // `+z` up) once turned an `f32` camera round.
            let norm2 = |v: [T; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            let unit = |v: [T; 3]| {
                let n = norm2(v).sqrt();
                v.map(|c| c / n)
            };
            let cross = crate::moments::cross3;
            let z = unit([tx - ex, ty - ey, tz - ez]);
            let u = [up.e032(), up.e013(), up.e021()];
            let x = cross(u, z);
            // `up` along `forward`: no roll is defined; any x orthogonal to z (from the axis z is
            // least along).
            let other = T::select_lt(z[0].abs(), T::from_f64(0.5), o, zero);
            let fallback = cross([other, o - other, zero], z);
            let tiny = T::epsilon() * T::epsilon() * norm2(u);
            let x = unit(core::array::from_fn(|i| {
                T::select_lt(norm2(x), tiny, fallback[i], x[i])
            }));
            let y = cross(z, x);
            Self::translation(Point::direction(ex, ey, ez))
                * crate::moments::rotor_from_frame([x, y, z])
        }
    }

    // Twists: lines, extrinsic (a turn about a line; ADR-051), named `Twist`.
    impl<T: Real> Line<(), T> {
        /// The twist (a bivector: a line) of a translation at the velocity `v`, a direction of
        /// either orientation: `(B * t).exp()` is `Motor::translation(v * t)`. Twists add.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point, Twist};
        /// let twist = Twist::<(), f64>::translation(Point::direction(1.0, 2.0, 0.0));
        /// // Two seconds at that velocity.
        /// let p = (twist.gp(2.0).exp() >> Point::xyz(0.0, 0.0, 0.0)).to_euclidean();
        /// assert!((p[0] - 2.0).abs() < 1e-12 && (p[1] - 4.0).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn translation<O: crate::Orientation>(v: oriented::Point<(), T, O>) -> Self {
            let h = T::from_f64(-0.5);
            let z = T::zero();
            Line::new(z, z, z, v.e032() * h, v.e013() * h, v.e021() * h)
        }

        /// The twist of a rotation at `omega` radians per unit time about the line `axis`
        /// (right-handed, as [`Motor::rotation`]): `(B * t).exp()` is
        /// `Motor::rotation(axis, t omega)`.
        ///
        /// ```
        /// use gax::pga3d::{Motor, Point, Twist};
        /// let z_axis = Point::<(), f64>::xyz(0.0, 0.0, 0.0) & Point::xyz(0.0, 0.0, 1.0);
        /// let spin = Twist::rotation(z_axis, 0.5); // half a radian per second
        /// let after = spin.gp(3.0).exp(); // after three seconds
        /// let direct = Motor::rotation(z_axis, 1.5);
        /// assert!(after.c.iter().zip(direct.c).all(|(a, b)| (a - b).abs() < 1e-12));
        /// ```
        ///
        /// The axis may be a turn about the line or an arrow along it (ADR-051), as for
        /// [`Motor::rotation`].
        #[inline]
        pub fn rotation<O: crate::Orientation>(axis: oriented::Line<(), T, O>, omega: T) -> Self {
            crate::extras::shared::rotation_twist(
                axis.with_orientation::<crate::Extrinsic>(),
                omega,
            )
        }
    }

    // Methods of lines of either orientation: joins (intrinsic) and meets (extrinsic) agree on
    // the lines they share (ADR-009).
    impl<T: Real, O: crate::Orientation> oriented::Line<(), T, O> {
        /// The direction along this line, a point at infinity: its Euclidean part
        /// `(e23, e31, e12)`, whose length is the line's norm. For the join `p & q` of two
        /// points of weight one it is `q - p`; for the meet `a ^ b` of two planes, the cross
        /// product of their normals, the way a right-handed turn about the line advances.
        ///
        /// ```
        /// use gax::pga3d::{Plane, Point};
        /// let (p, q) = (Point::<(), f64>::xyz(1.0, 2.0, 3.0), Point::xyz(2.0, 4.0, 3.0));
        /// assert_eq!((p & q).direction(), q - p);
        /// let (y0, z0) = (Plane::new(0.0, 1.0, 0.0, 0.0), Plane::new(0.0, 0.0, 1.0, 0.0));
        /// assert_eq!((y0 ^ z0).direction(), Point::direction(1.0, 0.0, 0.0));
        /// ```
        #[inline]
        pub fn direction(self) -> Point<(), T> {
            Point::direction(self.e23(), self.e31(), self.e12())
        }
    }
}

#[cfg(feature = "pga2d")]
mod pga2d_extras {
    use crate::pga2d::{Line, Motor, Point, Translator, extrinsic, oriented};
    use crate::{Real, Unit};

    impl<T: Real> Point<(), T> {
        /// The origin, `e12`: the point `(0, 0)` with weight 1.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// assert_eq!(Point::<(), f64>::origin(), Point::xy(0.0, 0.0));
        /// ```
        #[inline]
        pub fn origin() -> Self {
            Point::new(T::zero(), T::zero(), T::one())
        }

        /// The Euclidean point `(x, y)`, with weight 1: `x e20 + y e01 + e12`.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let p = Point::<(), f64>::xy(3.0, 4.0);
        /// assert_eq!([p.e20(), p.e01(), p.e12()], [3.0, 4.0, 1.0]);
        /// ```
        #[inline]
        pub fn xy(x: T, y: T) -> Self {
            Point::new(x, y, T::one())
        }

        /// The direction `(x, y)`: a point at infinity.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// // The difference of two points is a direction, a point at infinity.
        /// assert_eq!(Point::<(), f64>::xy(3.0, 4.0) - Point::xy(1.0, 1.0), Point::direction(2.0, 3.0));
        /// ```
        #[inline]
        pub fn direction(x: T, y: T) -> Self {
            Point::new(x, y, T::zero())
        }

        /// The unit direction at `angle` counterclockwise from the x axis: its x coordinate is
        /// the angle's cosine, its y the sine (a phasor, for oscillations). The inverse of
        /// [`angle_to`](Self::angle_to) from the x axis.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let d = Point::<(), f64>::direction_from_angle(std::f64::consts::FRAC_PI_2);
        /// assert!(d.e20().abs() < 1e-15 && (d.e01() - 1.0).abs() < 1e-15 && d.e12() == 0.0);
        /// ```
        #[inline]
        pub fn direction_from_angle(angle: T) -> Self {
            let (sine, cosine) = angle.sin_cos();
            Point::direction(cosine, sine)
        }
    }

    impl<T: crate::ConstCoef> Point<(), T> {
        /// The origin as a constant, for the coefficient types with constant zero and one
        /// ([`ConstCoef`](crate::ConstCoef)); [`origin`](Point::origin) is the same for every
        /// coefficient type.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// const CENTRE: Point<(), f32> = Point::ORIGIN;
        /// assert_eq!(CENTRE, Point::xy(0.0, 0.0));
        /// ```
        pub const ORIGIN: Self = Point::new(T::ZERO, T::ZERO, T::ONE);
    }

    // Methods of points of either orientation (ADR-051).
    impl<T: Real, O: crate::Orientation> oriented::Point<(), T, O> {
        /// The signed angle from this direction to `other`, counterclockwise, in `[-π, π]`. With
        /// `A` and `B` the lines through the origin orthogonal to them, it is `atan2` of the
        /// weight of their meet (the origin) and their inner product: the sine and cosine, scaled
        /// alike, so the directions need no normalizing and the angle is well conditioned
        /// everywhere, a half turn included.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let (a, b) = (Point::<(), f64>::direction(1.0, 0.0), Point::direction(0.0, -3.0));
        /// assert!((a.angle_to(b) + std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        /// ```
        pub fn angle_to(self, other: Self) -> T {
            let (a, b) = (self.orthogonal_line(), other.orthogonal_line());
            (a ^ b).e12().atan2((a | b).s())
        }

        /// The angle between this direction and `other`, in `[0, π]`: the size of
        /// [`angle_to`](Self::angle_to), as in every dimension.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let (a, b) = (Point::<(), f64>::direction(1.0, 0.0), Point::direction(0.0, -3.0));
        /// assert!((a.angle_between(b) - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        /// ```
        pub fn angle_between(self, other: Self) -> T {
            let (a, b) = (self.orthogonal_line(), other.orthogonal_line());
            (a ^ b).e12().abs().atan2((a | b).s())
        }

        /// The line through the origin orthogonal to this direction, with its weight.
        fn orthogonal_line(self) -> Line<(), T> {
            Line::new(self.e20(), self.e01(), T::zero())
        }

        /// Euclidean coordinates `(x/w, y/w)`.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// assert_eq!(Point::<(), f64>::new(6.0, -2.0, 2.0).to_euclidean(), [3.0, -1.0]);
        /// ```
        #[inline]
        pub fn to_euclidean(self) -> [T; 2] {
            let r = self.e12().recip();
            [self.e20() * r, self.e01() * r]
        }

        /// The same point with weight exactly `+1` (unitized): divided by its signed weight.
        /// A meet can return a point with any weight, even a negative one, and `normalized()`
        /// keeps the sign; differences of unitized points are directions. Not for directions
        /// (weight 0).
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let p = Point::<(), f64>::new(2.0, 4.0, -2.0);
        /// assert_eq!(p.unitized().c, [-1.0, -2.0, 1.0]);
        /// ```
        #[inline]
        pub fn unitized(self) -> Self {
            self.gp(self.e12().recip())
        }

        /// The position of this point: the intrinsic point of weight `+1` at the same place
        /// (ADR-051). The meet of two joined lines is an extrinsic point, its sign the lines'
        /// handedness; as a place to be it is this.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let across = Point::<(), f64>::xy(-1.0, 1.0) & Point::xy(1.0, 1.0);
        /// let up = Point::xy(0.5, -1.0) & Point::xy(0.5, 3.0);
        /// assert_eq!((across ^ up).position(), Point::xy(0.5, 1.0));
        /// ```
        #[inline]
        pub fn position(self) -> Point<(), T> {
            self.unitized().with_orientation()
        }

        /// The ideal norm `sqrt(x² + y²)`: the length of a direction (a velocity, a
        /// displacement). `norm()` is the weight, which is 0 for directions.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// assert_eq!(Point::direction(3.0, 4.0).ideal_norm(), 5.0);
        /// ```
        #[inline]
        pub fn ideal_norm(self) -> T {
            self.ideal_norm_squared().sqrt()
        }

        /// The distance between this point and `q`, both finite (of any non-zero weight, either
        /// orientation): the ideal norm of the difference of their positions.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let (p, q) = (Point::<(), f64>::xy(1.0, 2.0), Point::new(8.0, 12.0, 2.0));
        /// assert_eq!(p.distance(q), 5.0); // q is (4, 6)
        /// ```
        #[inline]
        pub fn distance<Q: crate::Orientation>(self, q: oriented::Point<(), T, Q>) -> T {
            (q.position() - self.position()).ideal_norm()
        }
    }

    // Twists: in PGA2D bivectors, the blades of points, extrinsic (ADR-051): a turn about a
    // pivot, where a position is intrinsic. Named `Twist`.
    impl<T: Real, O: crate::Orientation> oriented::Point<(), T, O> {
        /// The box around points: its least and its greatest corner, the points of weight one
        /// with the least and the greatest of each coordinate, or `None` for no points. The
        /// points may have any weight but zero (a direction is nowhere); a coordinate that is
        /// NaN is skipped, as `f64::min` skips it.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let points = [Point::xy(1.0, 5.0), Point::xy(-2.0, 3.0), Point::new(6.0, 8.0, 2.0)];
        /// let [low, high] = Point::bounding_box(points).unwrap();
        /// assert_eq!((low, high), (Point::xy(-2.0, 3.0), Point::xy(3.0, 5.0)));
        /// assert_eq!(low.lerp(high, 0.5), Point::xy(0.5, 4.0)); // the box's centre
        /// assert_eq!(Point::<(), f64>::bounding_box([]), None);
        /// ```
        pub fn bounding_box(points: impl IntoIterator<Item = Self>) -> Option<[Self; 2]> {
            let mut points = points.into_iter().map(Self::unitized);
            let first = points.next()?;
            Some(points.fold([first, first], |[low, high], p| {
                [
                    Self::from_coeffs(core::array::from_fn(|i| low.c[i].min(p.c[i]))),
                    Self::from_coeffs(core::array::from_fn(|i| high.c[i].max(p.c[i]))),
                ]
            }))
        }

        /// The centroid of points: their sum, unitized. For points of weight one it is their
        /// mean; for other weights the centre of mass, each point counted by its weight (a
        /// direction among them shifts the result by its share). With no points, or weights
        /// summing to zero, there is none, and the coefficients are not finite (NaN for no
        /// points), as [`unitized`](Self::unitized) of a direction.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let corners = [Point::xy(0.0, 0.0), Point::xy(3.0, 0.0), Point::xy(0.0, 6.0)];
        /// assert_eq!(Point::centroid(corners), Point::xy(1.0, 2.0));
        /// // Weights are masses: three at the origin and one at x = 4 balance at x = 1.
        /// let (heavy, light) = (Point::<(), f64>::origin().gp(3.0), Point::xy(4.0, 0.0));
        /// assert_eq!(Point::centroid([heavy, light]), Point::xy(1.0, 0.0));
        /// assert!(Point::<(), f64>::centroid([]).e12().is_nan());
        /// ```
        #[inline]
        pub fn centroid(points: impl IntoIterator<Item = Self>) -> Self {
            points
                .into_iter()
                .fold(Self::zero(), |sum, p| sum + p)
                .unitized()
        }
    }

    impl<T: crate::Coef, O: crate::Orientation> oriented::Point<(), T, O> {
        /// The squared ideal norm `x² + y²`: a squared length, without the square root.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let d = Point::<(), f64>::direction(3.0, 4.0);
        /// assert_eq!(d.ideal_norm_squared(), 25.0);
        /// assert_eq!(d.ideal_norm_squared(), d.antinorm_squared());
        /// ```
        #[inline]
        pub fn ideal_norm_squared(self) -> T {
            self.with_orientation::<crate::Intrinsic>()
                .antinorm_squared()
        }

        /// The ideal inner product `x x' + y y'`: the dot product of two directions, which the
        /// metric's inner product (`a | b`, zero for directions) cannot give.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let (a, b) = (Point::<(), f64>::direction(3.0, 4.0), Point::direction(1.0, 2.0));
        /// assert_eq!(a.ideal_dot(b), 11.0);
        /// ```
        #[inline]
        pub fn ideal_dot(self, other: Self) -> T {
            self.e20() * other.e20() + self.e01() * other.e01()
        }

        /// The affine combination `(1 − t) p + t q`: for two points of weight one the point of
        /// weight one a fraction `t` of the way from this one to `q` (the midpoint at
        /// `t = 0.5`, beyond `q` for `t > 1`), for two directions the direction between them.
        /// Weights interpolate too, so points of other weights are better
        /// [`unitized`](Self::unitized) first.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let (p, q) = (Point::<(), f64>::xy(1.0, 2.0), Point::xy(5.0, -2.0));
        /// assert_eq!(p.lerp(q, 0.25), Point::xy(2.0, 1.0));
        /// assert_eq!((p.lerp(q, 0.0), p.lerp(q, 1.0)), (p, q));
        /// assert_eq!(p.lerp(q, 0.5), Point::centroid([p, q]));
        /// ```
        #[inline]
        #[must_use]
        pub fn lerp(self, q: Self, t: T) -> Self {
            self.gp(T::one() - t) + q.gp(t)
        }
    }

    impl<T: Real> extrinsic::Point<(), T> {
        /// The twist (a bivector: in PGA2D, a point) of a translation at the velocity `v`, a
        /// direction of either orientation: `(B * t).exp()` is `Motor::translation(v * t)`.
        /// Twists add, so a moving, turning body's twist is the sum of a translation and a
        /// rotation twist.
        ///
        /// ```
        /// use gax::pga2d::{Point, Twist};
        /// let b = Twist::<(), f64>::translation(Point::direction(3.0, -1.0));
        /// let p = (b.gp(2.0).exp() >> Point::xy(0.0, 0.0)).to_euclidean();
        /// assert!((p[0] - 6.0).abs() < 1e-12 && (p[1] + 2.0).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn translation<O: crate::Orientation>(v: oriented::Point<(), T, O>) -> Self {
            let h = T::from_f64(0.5);
            Point::new(v.e01() * h, -v.e20() * h, T::zero()).with_orientation()
        }

        /// The twist of a rotation at `omega` radians per unit time, counterclockwise, about
        /// `center`: `(B * t).exp()` is `Motor::rotation(center, t omega)`.
        ///
        /// ```
        /// use gax::pga2d::{Motor, Point, Twist};
        /// let c = Point::<(), f64>::xy(1.0, 1.0);
        /// let after = Twist::rotation(c, 0.25).gp(2.0).exp(); // two seconds at 1/4 rad/s
        /// let direct = Motor::rotation(c, 0.5);
        /// assert!(after.c.iter().zip(direct.c).all(|(a, b)| (a - b).abs() < 1e-12));
        /// ```
        ///
        /// The twist is the extrinsic point, a turn about `center` (ADR-051): a pivot, where the
        /// point itself is intrinsic, a position.
        #[inline]
        pub fn rotation<O: crate::Orientation>(
            center: oriented::Point<(), T, O>,
            omega: T,
        ) -> Self {
            crate::extras::shared::rotation_twist(
                center.with_orientation::<crate::Extrinsic>(),
                omega,
            )
        }
    }

    impl<T: Real> Line<(), T> {
        /// The line at infinity, `e0`: it contains every direction, and its join with a point is
        /// the point's weight.
        ///
        /// ```
        /// use gax::pga2d::{Line, Point};
        /// let p = Point::<(), f64>::new(2.0, 4.0, 2.0);
        /// assert_eq!((Line::infinity() & p).s(), 2.0);
        /// assert_eq!((Line::infinity() & Point::direction(1.0, 0.0)).s(), 0.0);
        /// ```
        #[inline]
        pub fn infinity() -> Self {
            Line::new(T::zero(), T::zero(), T::one())
        }

        /// The line `n · x = d` with normal `n`, a direction of either orientation (not
        /// necessarily of unit length; its weight is ignored). The inverse of
        /// [`normal`](oriented::Line::normal).
        ///
        /// ```
        /// use gax::pga2d::{Line, Point};
        /// let floor = Line::<(), f64>::with_normal(Point::direction(0.0, 1.0), 2.0); // y = 2
        /// // The join with a point is its signed distance, positive along the normal.
        /// assert_eq!((floor & Point::xy(1.0, 5.0)).s(), 3.0);
        /// assert_eq!(floor.normal(), Point::direction(0.0, 1.0));
        /// ```
        #[inline]
        pub fn with_normal<O: crate::Orientation>(n: oriented::Point<(), T, O>, d: T) -> Self {
            Line::new(n.e20(), n.e01(), -d)
        }

        /// The line through the point `p` (finite, of any weight) along the direction `d`,
        /// both of either orientation: the join of `p` and `d` (of `p` and `p + d`), as an
        /// extrinsic line, so that its [`direction`](oriented::Line::direction) is `d` and its
        /// normal `d` turned a quarter counterclockwise.
        ///
        /// ```
        /// use gax::pga2d::{Line, Point};
        /// let l = Line::<(), f64>::through(Point::xy(1.0, 2.0), Point::direction(1.0, 0.0));
        /// assert_eq!(l, Line::with_normal(Point::direction(0.0, 1.0), 2.0)); // y = 2
        /// assert_eq!(l.direction(), Point::direction(1.0, 0.0));
        /// ```
        #[inline]
        pub fn through<P: crate::Orientation, D: crate::Orientation>(
            p: oriented::Point<(), T, P>,
            d: oriented::Point<(), T, D>,
        ) -> Self {
            (p.position() & Point::direction(d.e20(), d.e01())).with_orientation()
        }
    }

    impl<T: crate::ConstCoef> Line<(), T> {
        /// The line at infinity as a constant ([`infinity`](Line::infinity), for the
        /// coefficient types of [`ConstCoef`](crate::ConstCoef)).
        ///
        /// ```
        /// use gax::pga2d::Line;
        /// const HORIZON: Line<(), f32> = Line::INFINITY;
        /// assert_eq!(HORIZON, Line::infinity());
        /// ```
        pub const INFINITY: Self = Line::new(T::ZERO, T::ZERO, T::ONE);
    }

    // Methods of lines of either orientation: a join's coefficients and an extrinsic line's
    // agree on the line they describe.
    impl<T: Real, O: crate::Orientation> oriented::Line<(), T, O> {
        /// The normal `(a, b)` of the line `a x + b y + c = 0`, as a direction: it points to the
        /// side where `line & x` is positive, and its length is the line's norm. For a join
        /// `p & q` it points to the left of `q - p`.
        ///
        /// ```
        /// use gax::pga2d::{Line, Point};
        /// assert_eq!(Line::<(), f64>::new(3.0, 4.0, -1.0).normal(), Point::direction(3.0, 4.0));
        /// let along_x = Point::xy(0.0, 0.0) & Point::xy(2.0, 0.0);
        /// assert_eq!(along_x.normal(), Point::direction(0.0, 2.0));
        /// ```
        #[inline]
        pub fn normal(self) -> Point<(), T> {
            Point::direction(self.e1(), self.e2())
        }

        /// The direction along this line, a point at infinity: its normal turned a quarter
        /// clockwise, `(b, −a)`, whose length is the line's norm. For the join `p & q` of two
        /// points of weight one it is `q - p`.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let (p, q) = (Point::<(), f64>::xy(1.0, 2.0), Point::xy(4.0, 6.0));
        /// assert_eq!((p & q).direction(), q - p);
        /// ```
        #[inline]
        pub fn direction(self) -> Point<(), T> {
            Point::direction(self.e2(), -self.e1())
        }
    }

    impl<T: Real, M: crate::Orientation> oriented::Line<(), T, M> {
        /// Reflect a point (or a direction) in this line: `>>` with the normalized line, whose sign
        /// the point's orientation picks (ADR-051), so a position keeps its weight and a direction
        /// is mirrored. The line's own orientation, a join's or a meet's, does not matter: it
        /// enters twice.
        ///
        /// ```
        /// use gax::pga2d::Point;
        /// let wall = Point::xy(0.0, 0.0) & Point::xy(0.0, 1.0);
        /// let v = wall.reflect(Point::direction(1.0, 0.5));
        /// assert_eq!([v.e20(), v.e01(), v.e12()], [-1.0, 0.5, 0.0]);
        /// ```
        #[inline]
        pub fn reflect<O: crate::Orientation>(
            self,
            x: oriented::Point<(), T, O>,
        ) -> oriented::Point<(), T, O> {
            self.normalized() >> x
        }
    }

    impl<T: Real> Motor<(), T> {
        /// The motor that carries `a` onto `b`, lines or points: the square root of their
        /// ratio, `sqrt(b / a)`, as in PGA3D (see `gax::pga3d::Motor::between`). Two lines
        /// give the rotation about their meet (parallel lines, a translation); two points, the
        /// translation between them.
        ///
        /// ```
        /// use gax::pga2d::{Motor, Point};
        /// let a = Point::<(), f64>::xy(0.0, 0.0) & Point::xy(1.0, 0.0);
        /// let b = Point::xy(2.0, 0.0) & Point::xy(2.0, 1.0);
        /// let m = Motor::between(a, b); // a quarter turn about (2, 0)
        /// assert!((m.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn between<X: crate::extras::Between<Self>>(a: X, b: X) -> Unit<Self> {
            X::between(a, b)
        }

        /// The translation by the direction `d` (a point at infinity, of either orientation:
        /// `Point::direction(x, y)`, or the difference `q - p` of two points of weight one, the
        /// translation from `p` to `q`). Only its ideal part is read.
        ///
        /// ```
        /// use gax::pga2d::{Motor, Point};
        /// let t = Motor::<(), f64>::translation(Point::direction(3.0, -1.0));
        /// assert_eq!((t >> Point::xy(1.0, 1.0)).to_euclidean(), [4.0, 0.0]);
        /// let (a, b) = (Point::xy(1.0, 1.0), Point::xy(2.0, 3.0));
        /// assert_eq!(Motor::translation(b - a) >> a, b);
        /// ```
        #[inline]
        pub fn translation<O: crate::Orientation>(d: oriented::Point<(), T, O>) -> Unit<Self> {
            let h = T::from_f64(0.5);
            // A translator, as a motor.
            let t = Translator::new(T::one(), d.e01() * h, -d.e20() * h);
            Unit::new_unchecked(t.cast::<Motor>())
        }

        /// The rotation by `angle` (counterclockwise) about the point `center`.
        ///
        /// ```
        /// use gax::pga2d::{Motor, Point};
        /// // A quarter turn counterclockwise about (1, 0) takes (2, 0) to (1, 1).
        /// let r = Motor::<(), f64>::rotation(Point::xy(1.0, 0.0), std::f64::consts::FRAC_PI_2);
        /// let [x, y] = (r >> Point::xy(2.0, 0.0)).to_euclidean();
        /// assert!((x - 1.0).abs() < 1e-12 && (y - 1.0).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn rotation<O: crate::Orientation>(
            center: oriented::Point<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            crate::extras::shared::rotation_twist(
                center.with_orientation::<crate::Extrinsic>(),
                angle,
            )
            .exp()
        }

        /// The shortest rotation about the origin that turns the direction `from` into the
        /// direction `to`: by their signed angle, [`Point::angle_to`] (no normalization needed,
        /// well conditioned everywhere, a half turn included), which is also its
        /// [`Motor::angle`]. The directions may have either orientation.
        ///
        /// ```
        /// use gax::pga2d::{Motor, Point};
        /// let r = Motor::rotation_between(Point::<(), f64>::direction(1.0, 0.0), Point::direction(0.0, 2.0));
        /// assert!((r.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        /// ```
        pub fn rotation_between<A: crate::Orientation, B: crate::Orientation>(
            from: oriented::Point<(), T, A>,
            to: oriented::Point<(), T, B>,
        ) -> Unit<Self> {
            let zero = T::zero();
            Self::rotation(Point::xy(zero, zero), from.angle_to(to.with_orientation()))
        }

        /// The rigid motion from `a` to `b`, at `t`: `a exp(t log(~a b))`, the shorter way (the
        /// relative motor taken with its scalar part non-negative; see the 3D
        /// `Motor::interpolate`).
        ///
        /// ```
        /// use gax::pga2d::{Motor, Point};
        /// let (a, b) = (gax::Unit::<Motor<(), f64>>::identity(), Motor::translation(Point::direction(4.0, 2.0)));
        /// let halfway = Motor::interpolate(a, b, 0.5);
        /// let [x, y] = (halfway >> Point::xy(0.0, 0.0)).to_euclidean();
        /// assert!((x - 2.0).abs() < 1e-12 && (y - 1.0).abs() < 1e-12);
        /// ```
        pub fn interpolate(a: Unit<Self>, b: Unit<Self>, t: T) -> Unit<Self> {
            crate::extras::shared::interpolate::<Self, crate::pga2d::Twist<(), T>, T>(a, b, t)
        }
        /// The angle of a rotation (a unit motor), counterclockwise, in `[-π, π]`: from its
        /// logarithm, whose point part is `-angle/2` times the (unit) centre.
        ///
        /// ```
        /// use gax::pga2d::{Motor, Point};
        /// let r = Motor::rotation(Point::<(), f64>::xy(3.0, 1.0), -0.4);
        /// assert!((r.angle() + 0.4).abs() < 1e-12);
        /// ```
        pub fn angle(self) -> T {
            let log: crate::pga2d::Twist<(), T> = Unit::new_unchecked(self).log();
            log.e12() * T::from_f64(-2.0)
        }
    }
}

/// Angles of Euclidean vectors, from their outer and inner products: `angle_between`, unsigned,
/// in every dimension; `angle_to`, signed, in the plane, where an orientation is given; and the
/// unit vector `from_angle`, the inverse of `angle_to` from `e1`. Rotors: a rotation by an
/// angle, its angle, and the interpolation between two.
#[cfg(feature = "vga2d")]
mod vga2d_extras {
    use crate::vga2d::{Bivector, Rotor, Vector};
    use crate::{Real, Unit};

    impl<T: Real> Rotor<(), T> {
        /// The rotation by `angle`, counterclockwise (from `e1` towards `e2`):
        /// `exp(−e12 angle / 2)`, `cos(angle/2) − sin(angle/2) e12`.
        ///
        /// ```
        /// use gax::vga2d::{Rotor, Vector};
        /// let r = Rotor::<(), f64>::rotation(std::f64::consts::FRAC_PI_2);
        /// let v = r >> Vector::new(1.0, 0.0);
        /// assert!(v.e1().abs() < 1e-15 && (v.e2() - 1.0).abs() < 1e-15);
        /// ```
        #[inline]
        pub fn rotation(angle: T) -> Unit<Self> {
            Bivector::new(angle * T::from_f64(-0.5)).exp()
        }

        /// The angle of this rotation, counterclockwise, in `[-π, π]`: `atan2` of the sine and
        /// cosine of the full angle, `−2ab` and `a² − b²` for the rotor `a + b e12`, so `r` and
        /// `−r` (the same rotation) agree and any scale cancels.
        ///
        /// ```
        /// use gax::vga2d::Rotor;
        /// let r = Rotor::<(), f64>::rotation(-2.5);
        /// assert!((r.angle() + 2.5).abs() < 1e-15);
        /// assert_eq!(Rotor::<(), f64>::new(-2.0, 0.0).angle(), 0.0); // −2: no turn
        /// ```
        #[inline]
        pub fn angle(self) -> T {
            let (a, b) = (self.s(), self.e12());
            let sine = -(a * b + a * b);
            sine.atan2(a * a - b * b)
        }

        /// The rotation from `a` to `b` at `t` (`0` is `a`, `1` is `b`), the shorter way:
        /// `a exp(t log(~a b))` with the relative rotor's scalar part non-negative, as for
        /// motors (`gax::pga3d::Motor::interpolate`).
        ///
        /// ```
        /// use gax::vga2d::Rotor;
        /// let (a, b) = (Rotor::<(), f64>::rotation(0.25), Rotor::rotation(-0.75));
        /// assert!((Rotor::interpolate(a, b, 0.5).angle() + 0.25).abs() < 1e-15);
        /// ```
        pub fn interpolate(a: Unit<Self>, b: Unit<Self>, t: T) -> Unit<Self> {
            crate::extras::shared::interpolate::<Self, Bivector<(), T>, T>(a, b, t)
        }

        /// The rotor that carries the vector `a` onto the direction of `b`, `sqrt(b / a)`: the
        /// rotation by their signed angle ([`Between`](crate::vga2d::Between)).
        ///
        /// ```
        /// use gax::vga2d::{Rotor, Vector};
        /// let r = Rotor::between(Vector::<(), f64>::new(2.0, 0.0), Vector::new(-1.0, 1.0));
        /// assert!((r.angle() - 3.0 * std::f64::consts::FRAC_PI_4).abs() < 1e-15);
        /// ```
        #[inline]
        pub fn between<X: crate::extras::Between<Self>>(a: X, b: X) -> Unit<Self> {
            X::between(a, b)
        }
    }

    impl<T: Real> Vector<(), T> {
        /// The unit vector at `angle` counterclockwise from `e1`: its `e1` coordinate is the
        /// angle's cosine, its `e2` the sine. The inverse of [`angle_to`](Self::angle_to) from
        /// `e1`.
        ///
        /// ```
        /// use gax::vga2d::Vector;
        /// let v = Vector::<(), f64>::from_angle(std::f64::consts::PI);
        /// assert!((v.e1() + 1.0).abs() < 1e-15 && v.e2().abs() < 1e-15);
        /// ```
        #[inline]
        pub fn from_angle(angle: T) -> Self {
            let (sine, cosine) = angle.sin_cos();
            Vector::new(cosine, sine)
        }

        /// The signed angle from this vector to `other`, counterclockwise, in `[-π, π]`: `atan2`
        /// of their outer product (the sine, as a multiple of `e12`) and their inner product
        /// (the cosine), scaled alike, so no normalizing is needed and a half turn is exact.
        ///
        /// ```
        /// use gax::vga2d::Vector;
        /// let (a, b) = (Vector::<(), f64>::new(2.0, 0.0), Vector::new(-1.0, 1.0));
        /// assert!((a.angle_to(b) - 3.0 * std::f64::consts::FRAC_PI_4).abs() < 1e-15);
        /// ```
        pub fn angle_to(self, other: Self) -> T {
            (self ^ other).e12().atan2((self | other).s())
        }

        // `angle_between`, the size of `angle_to`, is generated for the vectors of every
        // algebra of a positive semidefinite metric.
    }
}

/// Angles of Euclidean vectors, from their outer and inner products (see the 2D module), and
/// rotors: about an axis, between two vectors or planes, and interpolated.
#[cfg(feature = "vga3d")]
mod vga3d_extras {
    use crate::vga3d::{Bivector, Rotor, oriented};
    use crate::{Real, Unit};

    impl<T: Real> Rotor<(), T> {
        /// The rotation by `angle` about the axis `axis` (a vector of either orientation, of
        /// any length), right-handed: `exp(−B angle / 2)` with `B` the unit bivector of the plane
        /// orthogonal to the axis (`e12` for `e3`), as `gax::pga3d::Motor::rotation_about`.
        ///
        /// ```
        /// use gax::vga3d::{Rotor, Vector};
        /// let r = Rotor::<(), f64>::rotation(Vector::new(0.0, 0.0, 2.0), std::f64::consts::FRAC_PI_2);
        /// let v = r >> Vector::new(1.0, 0.0, 0.0);
        /// assert!(v.e1().abs() < 1e-15 && (v.e2() - 1.0).abs() < 1e-15 && v.e3().abs() < 1e-15);
        /// ```
        #[inline]
        pub fn rotation<O: crate::Orientation>(
            axis: oriented::Vector<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            Self::rotation_in(Bivector::new(axis.e1(), axis.e2(), axis.e3()), angle)
        }

        /// The rotation by `angle` in the plane `plane` (a bivector of either orientation, of
        /// any size), in the sense of its orientation: `exp(−B angle / 2)` with `B` the unit
        /// bivector, so that `a ^ b` turns `a` towards `b`. The same rotation as
        /// [`rotation`](Self::rotation) about the axis `plane.dual()` (or about `a × b`).
        ///
        /// ```
        /// use gax::ApproxEq;
        /// use gax::vga3d::{Rotor, Vector};
        /// let (a, b) = (Vector::<(), f64>::new(0.0, 1.0, 0.0), Vector::new(0.0, 0.0, 3.0));
        /// let r = Rotor::rotation_in(a ^ b, std::f64::consts::FRAC_PI_2);
        /// assert!((r >> a).approx_eq(&Vector::new(0.0, 0.0, 1.0), 1e-15)); // a towards b
        /// // As the rotation about the axis the plane is dual to, x for the plane yz.
        /// assert!(r.approx_eq(&Rotor::rotation((a ^ b).dual(), std::f64::consts::FRAC_PI_2), 1e-15));
        /// assert!(r.approx_eq(&Rotor::rotation(Vector::new(1.0, 0.0, 0.0), std::f64::consts::FRAC_PI_2), 1e-15));
        /// let axis = Vector::new(1.0, -2.0, 0.5);
        /// assert!(Rotor::rotation_in(axis.dual(), 0.4).approx_eq(&Rotor::rotation(axis, 0.4), 1e-15));
        /// ```
        #[inline]
        pub fn rotation_in<O: crate::Orientation>(
            plane: oriented::Bivector<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            let plane = Bivector::new(plane.e23(), plane.e31(), plane.e12());
            crate::extras::shared::rotation_twist(plane, angle).exp()
        }

        /// The rotation from `a` to `b` at `t` (`0` is `a`, `1` is `b`), the shorter way:
        /// `a exp(t log(~a b))` with the relative rotor's scalar part non-negative, as for
        /// motors (`gax::pga3d::Motor::interpolate`).
        ///
        /// ```
        /// use gax::vga3d::{Rotor, Vector};
        /// let z = Vector::<(), f64>::new(0.0, 0.0, 1.0);
        /// let (a, b) = (Rotor::rotation(z, 0.1), Rotor::rotation(z, 0.3));
        /// let v = Rotor::interpolate(a, b, 0.5) >> Vector::new(1.0, 0.0, 0.0);
        /// assert!((v.e2() - 0.2f64.sin()).abs() < 1e-15);
        /// ```
        pub fn interpolate(a: Unit<Self>, b: Unit<Self>, t: T) -> Unit<Self> {
            crate::extras::shared::interpolate::<Self, Bivector<(), T>, T>(a, b, t)
        }

        /// The rotor that carries `a` onto `b`, vectors (onto its direction) or bivectors
        /// (planes through the origin): `sqrt(b / a)`, the shortest rotation, about the axis
        /// orthogonal to both vectors or along the line where the planes meet
        /// ([`Between`](crate::vga3d::Between)). Not defined for `b` opposite to `a`.
        ///
        /// ```
        /// use gax::vga3d::{Rotor, Vector};
        /// let (a, b) = (Vector::<(), f64>::new(1.0, 0.0, 0.0), Vector::new(0.0, 3.0, 4.0));
        /// let v = Rotor::between(a, b) >> a;
        /// assert!(v.e1().abs() < 1e-15 && (v.e2() - 0.6).abs() < 1e-15 && (v.e3() - 0.8).abs() < 1e-15);
        /// ```
        #[inline]
        pub fn between<X: crate::extras::Between<Self>>(a: X, b: X) -> Unit<Self> {
            X::between(a, b)
        }
    }

    // `angle_between` on vectors is generated (for every algebra of a positive semidefinite
    // metric).
}

// A VGA vector as a PGA point, and back (Phase 16): the inclusion of ADR-057 followed by the
// dual, as numga places coordinates (`(vector(coordinates) + w).dual()`). The orientation
// flips as a dual's does (ADR-051): the default vector gives the default point.
#[cfg(all(feature = "pga3d", feature = "vga3d"))]
mod pga3d_vga3d_extras {
    use crate::orientation::Flip;
    use crate::pga3d::oriented::Point;
    use crate::vga3d::oriented::Vector;
    use crate::{Orientation, Real};

    impl<T: Real, O: Orientation> Point<(), T, O> {
        /// The point of weight one at the tip of the vector `v` from the origin: the dual of
        /// `e0` plus `v`'s plane through the origin (its inclusion,
        /// `OriginPlane::from_subalgebra(v)`), so the orientation flips, and a vector (extrinsic)
        /// gives a position (intrinsic).
        ///
        /// ```
        /// use gax::{pga3d::Point, vga3d::Vector};
        /// let v = Vector::<(), f64>::new(1.0, 2.0, 3.0);
        /// assert_eq!(Point::from_vector(v), Point::xyz(1.0, 2.0, 3.0));
        /// assert_eq!(Point::from_vector(v).to_vector(), v);
        /// ```
        #[inline]
        pub fn from_vector(v: Vector<(), T, Flip<O>>) -> Self {
            Self::from_coeffs([v.e1(), v.e2(), v.e3(), T::one()])
        }

        /// The direction along the vector `v`, a point at infinity (weight zero) of `v`'s
        /// length: the dual of `v`'s plane through the origin, so the orientation flips as for
        /// [`from_vector`](Self::from_vector). `Point::from_vector(v) + Point::along(w)` is `Point::from_vector(v + w)`.
        ///
        /// ```
        /// use gax::{pga3d::{Motor, Point}, vga3d::Vector};
        /// let v = Vector::<(), f64>::new(1.0, 2.0, 2.0);
        /// assert_eq!(Point::along(v), Point::direction(1.0, 2.0, 2.0));
        /// assert_eq!(Point::along(v).ideal_norm(), v.norm());
        /// assert_eq!(Motor::translation(Point::along(v)) >> Point::origin(), Point::from_vector(v));
        /// ```
        #[inline]
        pub fn along(v: Vector<(), T, Flip<O>>) -> Self {
            Self::from_coeffs([v.e1(), v.e2(), v.e3(), T::zero()])
        }

        /// The vector from the origin to this point, the weight divided out: the inverse of
        /// [`from_vector`](Self::from_vector), for a point of any weight but zero (not finite for a direction,
        /// as [`to_euclidean`](Self::to_euclidean); see [`ideal_vector`](Self::ideal_vector)).
        ///
        /// ```
        /// use gax::{pga3d::Point, vga3d::Vector};
        /// let p = Point::<(), f64>::new(2.0, 4.0, 6.0, 2.0);
        /// assert_eq!(p.to_vector(), Vector::new(1.0, 2.0, 3.0));
        /// ```
        #[inline]
        pub fn to_vector(self) -> Vector<(), T, Flip<O>> {
            let r = self.e123().recip();
            Vector::from_coeffs([self.e032() * r, self.e013() * r, self.e021() * r])
        }

        /// The ideal part of this point as a vector, the weight ignored: for a direction the
        /// inverse of [`along`](Self::along), and the vector whose norm is
        /// [`ideal_norm`](Self::ideal_norm).
        ///
        /// ```
        /// use gax::{pga3d::Point, vga3d::Vector};
        /// let (p, q) = (Point::<(), f64>::xyz(1.0, 2.0, 3.0), Point::xyz(2.0, 2.0, 5.0));
        /// assert_eq!((q - p).ideal_vector(), Vector::new(1.0, 0.0, 2.0));
        /// ```
        #[inline]
        pub fn ideal_vector(self) -> Vector<(), T, Flip<O>> {
            Vector::from_coeffs([self.e032(), self.e013(), self.e021()])
        }
    }
}

// The same in the plane: `pga2d` points and `vga2d` vectors.
#[cfg(all(feature = "pga2d", feature = "vga2d"))]
mod pga2d_vga2d_extras {
    use crate::orientation::Flip;
    use crate::pga2d::oriented::Point;
    use crate::vga2d::oriented::Vector;
    use crate::{Orientation, Real};

    impl<T: Real, O: Orientation> Point<(), T, O> {
        /// The point of weight one at the tip of the vector `v` from the origin: the dual of
        /// `e0` plus `v`'s line through the origin (its inclusion,
        /// `OriginLine::from_subalgebra(v)`), so the orientation flips, and a vector (extrinsic)
        /// gives a position (intrinsic).
        ///
        /// ```
        /// use gax::{pga2d::Point, vga2d::Vector};
        /// let v = Vector::<(), f64>::new(1.0, 2.0);
        /// assert_eq!(Point::from_vector(v), Point::xy(1.0, 2.0));
        /// assert_eq!(Point::from_vector(v).to_vector(), v);
        /// ```
        #[inline]
        pub fn from_vector(v: Vector<(), T, Flip<O>>) -> Self {
            Self::from_coeffs([v.e1(), v.e2(), T::one()])
        }

        /// The direction along the vector `v`, a point at infinity (weight zero) of `v`'s
        /// length: the dual of `v`'s line through the origin, so the orientation flips as for
        /// [`from_vector`](Self::from_vector). `Point::from_vector(v) + Point::along(w)` is `Point::from_vector(v + w)`.
        ///
        /// ```
        /// use gax::{pga2d::{Motor, Point}, vga2d::Vector};
        /// let v = Vector::<(), f64>::new(3.0, 4.0);
        /// assert_eq!(Point::along(v), Point::direction(3.0, 4.0));
        /// assert_eq!(Point::along(v).ideal_norm(), v.norm());
        /// assert_eq!(Motor::translation(Point::along(v)) >> Point::origin(), Point::from_vector(v));
        /// ```
        #[inline]
        pub fn along(v: Vector<(), T, Flip<O>>) -> Self {
            Self::from_coeffs([v.e1(), v.e2(), T::zero()])
        }

        /// The vector from the origin to this point, the weight divided out: the inverse of
        /// [`from_vector`](Self::from_vector), for a point of any weight but zero (not finite for a direction,
        /// as [`to_euclidean`](Self::to_euclidean); see [`ideal_vector`](Self::ideal_vector)).
        ///
        /// ```
        /// use gax::{pga2d::Point, vga2d::Vector};
        /// let p = Point::<(), f64>::new(2.0, 4.0, 2.0);
        /// assert_eq!(p.to_vector(), Vector::new(1.0, 2.0));
        /// ```
        #[inline]
        pub fn to_vector(self) -> Vector<(), T, Flip<O>> {
            let r = self.e12().recip();
            Vector::from_coeffs([self.e20() * r, self.e01() * r])
        }

        /// The ideal part of this point as a vector, the weight ignored: for a direction the
        /// inverse of [`along`](Self::along), and the vector whose norm is
        /// [`ideal_norm`](Self::ideal_norm).
        ///
        /// ```
        /// use gax::{pga2d::Point, vga2d::Vector};
        /// let (p, q) = (Point::<(), f64>::xy(1.0, 2.0), Point::xy(2.0, 5.0));
        /// assert_eq!((q - p).ideal_vector(), Vector::new(1.0, 3.0));
        /// ```
        #[inline]
        pub fn ideal_vector(self) -> Vector<(), T, Flip<O>> {
            Vector::from_coeffs([self.e20(), self.e01()])
        }
    }
}

#[cfg(any(feature = "cga2d", feature = "cga3d"))]
/// Conformal points: the up map from Euclidean space (quadratic, so a function rather than a
/// homomorphism) and back, spheres, and the PGA point of a round point.
macro_rules! cga_points {
    ($alg:ident, $pga:ident, $pga_feature:literal, [$($x:ident),+], $n:literal, $up_doc:literal) => {
        impl<T: crate::Real> crate::$alg::Vector<(), T> {
            #[doc = $up_doc]
            #[inline]
            pub fn up($($x: T),+) -> Self {
                let half = T::from_f64(0.5);
                let sq = T::zero() $(+ $x * $x)+;
                Self::new($($x,)+ T::one(), half * sq)
            }

            /// The Euclidean coordinates of a round point (of any weight): its vector part
            /// divided by its `eo` coefficient. Not finite for a point at infinity or a plane.
            #[inline]
            pub fn down(self) -> [T; $n] {
                let r = self.c[$n].recip();
                core::array::from_fn(|i| self.c[i] * r)
            }

            /// The sphere (or circle) about the round point `centre` (of any weight) with the
            /// given radius: `C - ½r² ei` for the centre `C` of weight one, in the dual
            /// representation (a point `X` lies on it when `X · s = 0`).
            #[inline]
            pub fn sphere(centre: Self, radius: T) -> Self {
                let mut s = centre.gp(centre.c[$n].recip());
                s.c[$n + 1] = s.c[$n + 1] - T::from_f64(0.5) * radius * radius;
                s
            }
        }

        #[cfg(feature = $pga_feature)]
        impl<T: crate::Real> crate::$alg::Vector<(), T> {
            /// The round point of a PGA point (of weight `w`, either orientation): `w up(p / w)`.
            #[inline]
            pub fn from_point<O: crate::Orientation>(p: crate::$pga::oriented::Point<(), T, O>) -> Self {
                let [$($x),+] = p.to_euclidean();
                Self::up($($x),+).gp(p.c[$n])
            }

            /// The PGA point of a round point: its vector part with its `eo` coefficient as the
            /// weight. Linear (it drops `ei`), so it also maps round points' maps.
            #[inline]
            pub fn to_point(self) -> crate::$pga::Point<(), T> {
                crate::$pga::Point::from_coeffs(core::array::from_fn(|i| self.c[i]))
            }
        }
    };
}
#[cfg(feature = "cga3d")]
cga_points!(
    cga3d,
    pga3d,
    "pga3d",
    [x, y, z],
    3,
    "The round point `eo + x + ½|x|² ei` of the Euclidean point `(x, y, z)`: a null vector, and `X · Y = -½|x - y|²` for two of them."
);
#[cfg(feature = "cga2d")]
cga_points!(
    cga2d,
    pga2d,
    "pga2d",
    [x, y],
    2,
    "The round point `eo + x + ½|x|² ei` of the Euclidean point `(x, y)`: a null vector, and `X · Y = -½|x - y|²` for two of them."
);

// Conformal motions (ADR-052): CGA's rigid motors from gax values, as in PGA (where `widen()`
// also carries PGA's motors over), and the dilation, which PGA has not. Round points enter as
// `Vector::up`; a Euclidean vector is a CGA vector without `eo` and `ei` parts.
#[cfg(feature = "cga3d")]
mod cga3d_extras {
    use crate::cga3d::{Even, Motor, Vector, oriented};
    use crate::{Real, Unit};

    impl<T: Real> Motor<(), T> {
        /// The translation by the Euclidean part of `d` (of either orientation): a Euclidean
        /// vector `Vector::new(x, y, z, 0, 0)`, or the difference `q - p` of two round points of
        /// weight one, the translation from `p` to `q` (their `eo` parts cancel; the `ei` part is
        /// not read). The translator `1 − ½ d ei`.
        ///
        /// ```
        /// use gax::cga3d::{Motor, Vector};
        /// let (p, q) = (Vector::<(), f64>::up(1.0, 2.0, 3.0), Vector::up(0.0, -1.0, 5.0));
        /// let moved = Motor::translation(q - p) >> p;
        /// assert_eq!(moved.down(), [0.0, -1.0, 5.0]);
        /// ```
        #[inline]
        pub fn translation<O: crate::Orientation>(d: oriented::Vector<(), T, O>) -> Unit<Self> {
            let (h, o) = (T::from_f64(-0.5), T::zero());
            let t = Motor::new(T::one(), o, o, o, d.e1() * h, d.e2() * h, d.e3() * h, o);
            Unit::new_unchecked(t)
        }

        /// The rotation by `angle` about the axis through the origin along the Euclidean part
        /// of `d` (of either orientation, any length), right-handed about it.
        ///
        /// ```
        /// use gax::cga3d::{Motor, Vector};
        /// let up = Vector::<(), f64>::new(0.0, 0.0, 1.0, 0.0, 0.0);
        /// let r = Motor::rotation_about(up, std::f64::consts::FRAC_PI_2);
        /// let [x, y, z] = (r >> Vector::up(1.0, 0.0, 0.0)).down();
        /// assert!(x.abs() < 1e-12 && (y - 1.0).abs() < 1e-12 && z.abs() < 1e-12);
        /// ```
        #[inline]
        pub fn rotation_about<O: crate::Orientation>(
            d: oriented::Vector<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            let (x, y, z, o) = (d.e1(), d.e2(), d.e3(), T::zero());
            let (s, c) = (angle * T::from_f64(0.5)).sin_cos();
            let k = -s / (x * x + y * y + z * z).sqrt();
            Unit::new_unchecked(Motor::new(c, x * k, y * k, z * k, o, o, o, o))
        }

        /// The rotation by `angle` about the line `axis`, which may be any line: the direct line
        /// `p ^ q ^ ei` through the round points `p` and `q` (of either orientation, any
        /// weight), right-handed about the direction from `p` to `q`, as PGA3D's
        /// `Motor::rotation(p & q, angle)`. The rotation about the parallel axis through the
        /// origin, moved to the line's point nearest the origin. Not for a circle (whose rotation
        /// is conformal, not rigid: the exponential of its dual).
        ///
        /// ```
        /// use gax::cga3d::{Motor, Vector};
        /// let ei = Vector::<(), f64>::new(0.0, 0.0, 0.0, 0.0, 1.0);
        /// let axis = Vector::up(1.0, 0.0, 0.0) ^ Vector::up(1.0, 0.0, 1.0) ^ ei;
        /// let r = Motor::rotation(axis, std::f64::consts::FRAC_PI_2);
        /// let [x, y, z] = (r >> Vector::up(0.0, 0.0, 0.0)).down();
        /// assert!((x - 1.0).abs() < 1e-12 && (y + 1.0).abs() < 1e-12 && z.abs() < 1e-12);
        /// ```
        #[inline]
        pub fn rotation<O: crate::Orientation>(
            axis: oriented::Trivector<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            // `p ^ q ^ ei = eo ^ d ^ ei + (p ^ d) ^ ei` for `d = q - p`: the direction is read
            // from the `e_k eo ei` parts (negated), the moment `p × d` from the `e_jk ei` parts,
            // and the point nearest the origin is `d × m / |d|²`.
            let d = [-axis.e1oi(), -axis.e2oi(), -axis.e3oi()];
            let m = [axis.e23i(), axis.e31i(), axis.e12i()];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).recip();
            let o = T::zero();
            let foot = Vector::new(
                (d[1] * m[2] - d[2] * m[1]) * r,
                (d[2] * m[0] - d[0] * m[2]) * r,
                (d[0] * m[1] - d[1] * m[0]) * r,
                o,
                o,
            );
            let t = Self::translation(foot);
            t * Self::rotation_about(Vector::new(d[0], d[1], d[2], o, o), angle) * t.inverse()
        }
    }

    impl<T: Real> Even<(), T> {
        /// The dilation by `factor` (positive) about the round point `centre` (of either
        /// orientation, any weight): `exp(½ ln(factor) eo ∧ ei)`, moved to the centre. It moves
        /// a round point to the round point `factor` times as far from the centre, of weight
        /// `1 / factor`; spheres stay spheres, their radii scaled.
        ///
        /// ```
        /// use gax::cga3d::{Even, Vector};
        /// let d = Even::dilation(Vector::<(), f64>::up(1.0, 1.0, 1.0), 3.0);
        /// let [x, y, z] = (d >> Vector::up(2.0, 1.0, 0.0)).down();
        /// assert!((x - 4.0).abs() < 1e-12 && (y - 1.0).abs() < 1e-12 && (z + 2.0).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn dilation<O: crate::Orientation>(
            centre: oriented::Vector<(), T, O>,
            factor: T,
        ) -> Unit<Self> {
            // cosh and sinh of `½ ln factor`, from its square root.
            let (r, h, o) = (factor.sqrt(), T::from_f64(0.5), T::zero());
            let (c, s) = ((r + r.recip()) * h, (r - r.recip()) * h);
            let at_origin =
                Unit::new_unchecked(Even::new(c, o, o, o, o, o, o, o, o, o, s, o, o, o, o, o));
            let w = centre.eo().recip();
            let to = Vector::new(centre.e1() * w, centre.e2() * w, centre.e3() * w, o, o);
            let t = Motor::translation(to).widen::<Even<(), T>>();
            t * at_origin * t.inverse()
        }
    }
}

#[cfg(feature = "cga2d")]
mod cga2d_extras {
    use crate::cga2d::{Even, Motor, Vector, oriented};
    use crate::{Real, Unit};

    impl<T: Real> Motor<(), T> {
        /// The translation by the Euclidean part of `d` (of either orientation): a Euclidean
        /// vector `Vector::new(x, y, 0, 0)`, or the difference `q - p` of two round points of
        /// weight one, the translation from `p` to `q`. The translator `1 − ½ d ei`.
        ///
        /// ```
        /// use gax::cga2d::{Motor, Vector};
        /// let (p, q) = (Vector::<(), f64>::up(1.0, 2.0), Vector::up(-3.0, 0.5));
        /// assert_eq!((Motor::translation(q - p) >> p).down(), [-3.0, 0.5]);
        /// ```
        #[inline]
        pub fn translation<O: crate::Orientation>(d: oriented::Vector<(), T, O>) -> Unit<Self> {
            let h = T::from_f64(-0.5);
            Unit::new_unchecked(Motor::new(T::one(), T::zero(), d.e1() * h, d.e2() * h))
        }

        /// The rotation by `angle` (counterclockwise) about the round point `centre` (of either
        /// orientation, any weight), as PGA2D's `Motor::rotation(point, angle)`.
        ///
        /// ```
        /// use gax::cga2d::{Motor, Vector};
        /// let r = Motor::rotation(Vector::<(), f64>::up(1.0, 0.0), std::f64::consts::FRAC_PI_2);
        /// let [x, y] = (r >> Vector::up(2.0, 0.0)).down();
        /// assert!((x - 1.0).abs() < 1e-12 && (y - 1.0).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn rotation<O: crate::Orientation>(
            centre: oriented::Vector<(), T, O>,
            angle: T,
        ) -> Unit<Self> {
            let (s, c) = (angle * T::from_f64(0.5)).sin_cos();
            let o = T::zero();
            let w = centre.eo().recip();
            let t = Self::translation(Vector::new(centre.e1() * w, centre.e2() * w, o, o));
            t * Unit::new_unchecked(Motor::new(c, -s, o, o)) * t.inverse()
        }
    }

    impl<T: Real> Even<(), T> {
        /// The dilation by `factor` (positive) about the round point `centre` (of either
        /// orientation, any weight): `exp(½ ln(factor) eo ∧ ei)`, moved to the centre. It moves
        /// a round point to the round point `factor` times as far from the centre, of weight
        /// `1 / factor`; circles stay circles, their radii scaled.
        ///
        /// ```
        /// use gax::cga2d::{Even, Vector};
        /// let d = Even::dilation(Vector::<(), f64>::up(1.0, 1.0), 0.5);
        /// let [x, y] = (d >> Vector::up(3.0, 1.0)).down();
        /// assert!((x - 2.0).abs() < 1e-12 && (y - 1.0).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn dilation<O: crate::Orientation>(
            centre: oriented::Vector<(), T, O>,
            factor: T,
        ) -> Unit<Self> {
            let (r, h, o) = (factor.sqrt(), T::from_f64(0.5), T::zero());
            let (c, s) = ((r + r.recip()) * h, (r - r.recip()) * h);
            let at_origin = Unit::new_unchecked(Even::new(c, o, o, o, o, o, s, o));
            let w = centre.eo().recip();
            let to = Vector::new(centre.e1() * w, centre.e2() * w, o, o);
            let t = Motor::translation(to).widen::<Even<(), T>>();
            t * at_origin * t.inverse()
        }
    }
}

// Boosts (ADR-052): Lorentz rotors from gax values, in the observer `e4`'s split.
#[cfg(feature = "sta")]
mod sta_extras {
    use crate::sta::{Even, Vector, oriented};
    use crate::{Real, Unit};

    impl<T: Real> Even<(), T> {
        /// The boost by `rapidity` along the spatial direction `d` (its `e1, e2, e3` part, of
        /// either orientation, any length; the observer is `e4`): `exp(½ rapidity e4 d̂)`, or
        /// `exp(−½ rapidity σ)` in the relative vector `σ = d̂ e4` (ADR-055). It takes the
        /// observer at rest to the four-velocity `cosh ζ e4 + sinh ζ d̂`, moving at speed
        /// `tanh ζ` along `d̂` (for a speed `β`, the rapidity is `β.atanh()`). Rapidities along
        /// one direction add.
        ///
        /// ```
        /// use gax::sta::{Even, Vector};
        /// let x = Vector::<(), f64>::new(1.0, 0.0, 0.0, 0.0);
        /// let u = Even::boost(x, 0.8) >> Vector::new(0.0, 0.0, 0.0, 1.0);
        /// assert!((u.e4() - 0.8f64.cosh()).abs() < 1e-12 && (u.e1() - 0.8f64.sinh()).abs() < 1e-12);
        /// let twice = Even::boost(x, 0.3) * Even::boost(x, 0.5);
        /// assert!(twice.c.iter().zip(Even::boost(x, 0.8).c).all(|(a, b)| (a - b).abs() < 1e-12));
        /// ```
        #[inline]
        pub fn boost<O: crate::Orientation>(
            d: oriented::Vector<(), T, O>,
            rapidity: T,
        ) -> Unit<Self> {
            let (x, y, z, o) = (d.e1(), d.e2(), d.e3(), T::zero());
            let h = rapidity * T::from_f64(0.5);
            let s = -h.sinh() / (x * x + y * y + z * z).sqrt();
            Unit::new_unchecked(Even::new(h.cosh(), o, o, o, x * s, y * s, z * s, o))
        }

        /// The pure boost (no rotation) that takes the timelike direction `from` to `to` (both
        /// future-pointing, or both past-pointing, of either orientation, any length):
        /// `(1 − to from)` for unit four-velocities (of square `−1`), normalized. A
        /// four-velocity's boost from the observer at rest is `boost_between(e4, u)`.
        ///
        /// ```
        /// use gax::sta::{Even, Vector};
        /// let rest = Vector::<(), f64>::new(0.0, 0.0, 0.0, 1.0);
        /// let u = Vector::new(0.0, 0.75, 0.0, 1.25); // speed 0.6 along y, (1.25² − 0.75² = 1)
        /// let b = Even::boost_between(rest, u);
        /// assert!((b >> rest).c.iter().zip(u.c).all(|(a, b)| (a - b).abs() < 1e-12));
        /// let y = Vector::new(0.0, 1.0, 0.0, 0.0);
        /// let direct = Even::boost(y, 0.6f64.atanh());
        /// assert!(b.c.iter().zip(direct.c).all(|(a, b)| (a - b).abs() < 1e-12));
        /// ```
        #[inline]
        pub fn boost_between<O: crate::Orientation, P: crate::Orientation>(
            from: oriented::Vector<(), T, O>,
            to: oriented::Vector<(), T, P>,
        ) -> Unit<Self> {
            // Timelike vectors square to minus one: the unit is `v / √(−v·v)`.
            let unit = |v: Vector<(), T>| v.gp((-v.dot(v).s()).sqrt().recip());
            let u = unit(from.with_orientation());
            let w = unit(to.with_orientation());
            let r = Unit::<Self>::identity().into_inner() - (w * u).cast::<Even>();
            let n = (T::from_f64(2.0) * (T::one() - (w | u).s())).sqrt();
            Unit::new_unchecked(r.gp(n.recip()))
        }
    }
}

// The same boosts in the plane's spacetime (ADR-055, amended): STA2D is STA's subalgebra of
// `e1, e2, e4`, and these are STA's boosts within it.
#[cfg(feature = "sta2d")]
mod sta2d_extras {
    use crate::sta2d::{Even, Vector, oriented};
    use crate::{Real, Unit};

    impl<T: Real> Even<(), T> {
        /// The boost by `rapidity` along the spatial direction `d` (its `e1, e2` part, of either
        /// orientation, any length; the observer is `e4`): `exp(½ rapidity e4 d̂)`, as STA's
        /// `Even::boost`. It takes the observer at rest to `cosh ζ e4 + sinh ζ d̂`.
        ///
        /// ```
        /// use gax::sta2d::{Even, Vector};
        /// let x = Vector::<(), f64>::new(1.0, 0.0, 0.0);
        /// let u = Even::boost(x, 0.8) >> Vector::new(0.0, 0.0, 1.0);
        /// assert!((u.e4() - 0.8f64.cosh()).abs() < 1e-12 && (u.e1() - 0.8f64.sinh()).abs() < 1e-12);
        /// ```
        #[inline]
        pub fn boost<O: crate::Orientation>(
            d: oriented::Vector<(), T, O>,
            rapidity: T,
        ) -> Unit<Self> {
            let (x, y) = (d.e1(), d.e2());
            let h = rapidity * T::from_f64(0.5);
            let s = -h.sinh() / (x * x + y * y).sqrt();
            Unit::new_unchecked(Even::new(h.cosh(), T::zero(), x * s, y * s))
        }

        /// The pure boost (no rotation) that takes the timelike direction `from` to `to` (both
        /// future-pointing, or both past-pointing, of either orientation, any length):
        /// `(1 − to from)` for unit velocities (of square `−1`), normalized, as STA's.
        ///
        /// ```
        /// use gax::sta2d::{Even, Vector};
        /// let rest = Vector::<(), f64>::new(0.0, 0.0, 1.0);
        /// let u = Vector::new(0.0, 0.75, 1.25); // speed 0.6 along y
        /// let b = Even::boost_between(rest, u);
        /// assert!((b >> rest).c.iter().zip(u.c).all(|(a, b)| (a - b).abs() < 1e-12));
        /// ```
        #[inline]
        pub fn boost_between<O: crate::Orientation, P: crate::Orientation>(
            from: oriented::Vector<(), T, O>,
            to: oriented::Vector<(), T, P>,
        ) -> Unit<Self> {
            let unit = |v: Vector<(), T>| v.gp((-v.dot(v).s()).sqrt().recip());
            let u = unit(from.with_orientation());
            let w = unit(to.with_orientation());
            let r = Unit::<Self>::identity().into_inner() - (w * u).cast::<Even>();
            let n = (T::from_f64(2.0) * (T::one() - (w | u).s())).sqrt();
            Unit::new_unchecked(r.gp(n.recip()))
        }
    }
}

// The spatial part of a spacetime vector as a vector of space (Phase 16): the blades `e1, e2,
// e3` kept by name, the left inverse of the inclusion of ADR-057 on vectors.
#[cfg(any(
    all(feature = "sta", feature = "vga3d"),
    all(feature = "sta2d", feature = "vga2d")
))]
macro_rules! spatial_vector {
    ($sta:ident, $vga:ident, [$($e:ident),+], $doc:literal) => {
        impl<T: crate::Coef, O: crate::Orientation> crate::$sta::oriented::Vector<(), T, O> {
            /// The spatial part of this spacetime vector as a vector of space: its blades but
            /// `e4`, what the observer `e4` reads as a place (of an event) or a momentum (of an
            /// energy-momentum). The left inverse of the inclusion of space's vectors
            /// (`from_subalgebra`, ADR-057), which keeps a vector's blades, and so its
            /// orientation is kept; not the relative vector of the spacetime split, a bivector
            /// `v ^ e4`.
            ///
            #[doc = $doc]
            #[inline]
            pub fn spatial_vector(self) -> crate::$vga::oriented::Vector<(), T, O> {
                crate::Extensor::from_coeffs([$(self.$e()),+])
            }
        }
    };
}
#[cfg(all(feature = "sta", feature = "vga3d"))]
spatial_vector!(
    sta,
    vga3d,
    [e1, e2, e3],
    "```\nuse gax::{sta, vga3d};\nlet event = sta::Vector::<(), f64>::new(1.0, 2.0, 3.0, 7.0);\nassert_eq!(event.spatial_vector(), vga3d::Vector::new(1.0, 2.0, 3.0));\nlet v = vga3d::Vector::<(), f64>::new(0.5, -1.0, 2.0);\nassert_eq!(sta::Vector::from_subalgebra(v).spatial_vector(), v);\n```"
);
#[cfg(all(feature = "sta2d", feature = "vga2d"))]
spatial_vector!(
    sta2d,
    vga2d,
    [e1, e2],
    "```\nuse gax::{sta2d, vga2d};\nlet event = sta2d::Vector::<(), f64>::new(1.0, 2.0, 7.0);\nassert_eq!(event.spatial_vector(), vga2d::Vector::new(1.0, 2.0));\nlet v = vga2d::Vector::<(), f64>::new(0.5, -1.0);\n// The inclusion lands in the part `Spatial`, which converts to its kind.\nlet included = sta2d::Vector::from(sta2d::Spatial::from_subalgebra(v));\nassert_eq!(included.spatial_vector(), v);\n```"
);

#[cfg(test)]
mod tests {
    /// What is a polynomial asks `Coef` only, and is exact over the prime field:
    /// `norm_squared` is the scalar part of `x ~x`, the ideal norm squared the ideal dot of a
    /// point with itself, a `Direction`'s the point's.
    #[cfg(all(feature = "pga3d", feature = "pga2d"))]
    #[test]
    fn the_squared_norms_are_exact_over_the_prime_field() {
        use crate::fp::Fp;
        use crate::{Coef, pga2d, pga3d};
        let mut seed = 0x0123_4567_89ab_cdefu64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            Fp::new(seed >> 3)
        };
        for _ in 0..20 {
            let m = pga3d::Motor::<(), Fp>::from_coeffs(core::array::from_fn(|_| next()));
            assert_eq!(m.norm_squared(), (m * m.reverse()).c[0]);
            let l = pga3d::Line::<(), Fp>::from_coeffs(core::array::from_fn(|_| next()));
            assert_eq!(l.norm_squared(), (l * l.reverse()).c[0]);
            let p = pga3d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next()));
            let q = pga3d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next()));
            let (dp, dq) = (p.cast::<pga3d::Direction>(), q.cast::<pga3d::Direction>());
            assert_eq!(p.ideal_norm_squared(), p.ideal_dot(p));
            assert_eq!(dp.ideal_dot(dq), p.ideal_dot(q));
            assert_eq!(dp.ideal_norm_squared(), p.ideal_norm_squared());
            // The ideal dot is the inner product of the planes through the origin the
            // directions are normal to (their duals up to orientation).
            let plane = |d: pga3d::Point<(), Fp>| {
                pga3d::Plane::new(d.e032(), d.e013(), d.e021(), Fp::zero())
            };
            assert_eq!(p.ideal_dot(q), (plane(p) | plane(q)).s());
            let p = pga2d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next()));
            let q = pga2d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next()));
            let (dp, dq) = (p.cast::<pga2d::Direction>(), q.cast::<pga2d::Direction>());
            assert_eq!(dp.ideal_dot(dq), p.ideal_dot(q));
            assert_eq!(dp.ideal_norm_squared(), p.ideal_norm_squared());
            let line = |d: pga2d::Point<(), Fp>| pga2d::Line::new(d.e20(), d.e01(), Fp::zero());
            assert_eq!(p.ideal_dot(q), (line(p) | line(q)).s());
        }
    }

    /// The bounding box holds every point, each side through one of them, whatever the
    /// points' weights; for either orientation.
    #[cfg(all(feature = "pga3d", feature = "pga2d"))]
    #[test]
    #[allow(clippy::float_cmp)] // minima and maxima of the same numbers
    fn the_bounding_box_holds_its_points() {
        use crate::{pga2d, pga3d};
        let mut seed = 0x0bad_5eed_0000_0001u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0
        };
        let points: [pga3d::Point; 40] = core::array::from_fn(|k| {
            pga3d::Point::xyz(next(), next(), next()).gp(if k % 3 == 0 { -2.5 } else { 1.0 })
        });
        let [low, high] = pga3d::Point::bounding_box(points.iter().copied()).unwrap();
        assert_eq!((low.e123(), high.e123()), (1.0, 1.0));
        let (low, high) = (low.to_euclidean(), high.to_euclidean());
        for k in 0..3 {
            let coordinates = points.iter().map(|p| p.to_euclidean()[k]);
            assert!(coordinates.clone().all(|x| low[k] <= x && x <= high[k]));
            assert!(
                coordinates.clone().any(|x| x == low[k])
                    && coordinates.clone().any(|x| x == high[k])
            );
        }
        let meets = points
            .iter()
            .map(|p| p.with_orientation::<crate::Extrinsic>());
        let [a, b] = pga3d::extrinsic::Point::bounding_box(meets).unwrap();
        assert_eq!((a.to_euclidean(), b.to_euclidean()), (low, high));
        assert_eq!(
            pga3d::Point::bounding_box([points[0]]),
            Some([points[0].unitized(); 2])
        );

        let flat: [pga2d::Point; 40] = core::array::from_fn(|_| pga2d::Point::xy(next(), next()));
        let [low, high] = pga2d::Point::bounding_box(flat.iter().copied()).unwrap();
        let (low, high) = (low.to_euclidean(), high.to_euclidean());
        for k in 0..2 {
            let coordinates = flat.iter().map(|p| p.to_euclidean()[k]);
            assert!(coordinates.clone().all(|x| low[k] <= x && x <= high[k]));
            assert!(
                coordinates.clone().any(|x| x == low[k])
                    && coordinates.clone().any(|x| x == high[k])
            );
        }
        assert_eq!(pga2d::Point::<(), f64>::bounding_box([]), None);
    }

    /// `lerp` exactly, over the prime field: the affine combination, on the line through the
    /// two points, its weight the combination of theirs.
    #[cfg(all(feature = "pga3d", feature = "pga2d"))]
    #[test]
    fn lerp_is_the_affine_combination_exactly() {
        use crate::fp::Fp;
        use crate::{Coef, pga2d, pga3d};
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            Fp::new(seed >> 3)
        };
        for _ in 0..20 {
            let (p, q) = (
                pga3d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next())),
                pga3d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next())),
            );
            let t = next();
            let r = p.lerp(q, t);
            assert_eq!(r, p + (q - p).gp(t));
            assert_eq!(r.e123(), (Fp::one() - t) * p.e123() + t * q.e123());
            assert_eq!((p & q) & r, pga3d::intrinsic::Plane::zero());
            let (p, q) = (
                pga2d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next())),
                pga2d::Point::<(), Fp>::from_coeffs(core::array::from_fn(|_| next())),
            );
            let r = p.lerp(q, t);
            assert_eq!(r, p + (q - p).gp(t));
            assert_eq!(r.e12(), (Fp::one() - t) * p.e12() + t * q.e12());
            assert_eq!(((p & q) & r).c, [Fp::zero()]);
        }
    }

    /// The centroid: the mean at equal weights, the centre of mass at others, moved by a
    /// motion as its points are, and not finite where there is none.
    #[cfg(all(feature = "pga3d", feature = "pga2d"))]
    #[test]
    fn the_centroid_is_the_centre_of_mass() {
        use crate::{ApproxEq, pga2d, pga3d};
        let points = [
            pga3d::Point::<(), f64>::xyz(1.0, -2.0, 0.5),
            pga3d::Point::xyz(0.25, 3.0, -1.0),
            pga3d::Point::xyz(-2.0, 0.5, 4.0),
            pga3d::Point::xyz(1.5, 1.5, 1.5),
        ];
        let mean = pga3d::Point::centroid(points);
        assert!(mean.approx_eq(&pga3d::Point::xyz(0.1875, 0.75, 1.25), 1e-15));
        // Weights are masses, of either sign in all: Σ mᵢ xᵢ / Σ mᵢ.
        let masses = [2.0, 0.5, -1.0, 3.0];
        let weighted = pga3d::Point::centroid(points.iter().zip(masses).map(|(p, m)| p.gp(m)));
        let total: f64 = masses.iter().sum();
        let by_hand: [f64; 3] = core::array::from_fn(|k| {
            (points.iter().zip(masses))
                .map(|(p, m)| m * p.to_euclidean()[k])
                .sum::<f64>()
                / total
        });
        assert!(weighted.approx_eq(
            &pga3d::Point::xyz(by_hand[0], by_hand[1], by_hand[2]),
            1e-15
        ));
        assert!((weighted.e123() - 1.0).abs() < 1e-15);
        // A rigid motion moves the centroid with the points; an extrinsic point's is extrinsic.
        let m = pga3d::Motor::translation(pga3d::Point::direction(0.5, -1.0, 2.0))
            * pga3d::Motor::rotation_about(pga3d::Point::direction(1.0, 2.0, -1.0), 0.7);
        assert!(pga3d::Point::centroid(points.map(|p| m >> p)).approx_eq(&(m >> mean), 1e-14));
        let meets = points.map(pga3d::Point::with_orientation::<crate::Extrinsic>);
        assert_eq!(pga3d::extrinsic::Point::centroid(meets).c, mean.c);
        // No points: NaN. Weights summing to zero: not finite.
        assert!(
            pga3d::Point::<(), f64>::centroid([])
                .c
                .iter()
                .all(|c| c.is_nan())
        );
        let none = pga3d::Point::centroid([points[0], -points[1]]);
        assert!(none.c.iter().all(|c| !c.is_finite()));

        let flat = [
            pga2d::Point::<(), f64>::xy(1.0, -2.0),
            pga2d::Point::xy(0.25, 3.0),
            pga2d::Point::xy(-2.0, 0.5),
            pga2d::Point::xy(1.5, 1.5),
        ];
        let mean = pga2d::Point::centroid(flat);
        assert!(mean.approx_eq(&pga2d::Point::xy(0.1875, 0.75), 1e-15));
        let weighted = pga2d::Point::centroid(flat.iter().zip(masses).map(|(p, m)| p.gp(m)));
        let by_hand: [f64; 2] = core::array::from_fn(|k| {
            (flat.iter().zip(masses))
                .map(|(p, m)| m * p.to_euclidean()[k])
                .sum::<f64>()
                / total
        });
        assert!(weighted.approx_eq(&pga2d::Point::xy(by_hand[0], by_hand[1]), 1e-15));
        let m = pga2d::Motor::rotation(pga2d::Point::xy(0.5, -1.0), 0.7);
        assert!(pga2d::Point::centroid(flat.map(|p| m >> p)).approx_eq(&(m >> mean), 1e-14));
        assert!(
            pga2d::Point::<(), f64>::centroid([])
                .c
                .iter()
                .all(|c| c.is_nan())
        );
        let none = pga2d::Point::centroid([flat[0], -flat[1]]);
        assert!(none.c.iter().all(|c| !c.is_finite()));
    }

    /// A VGA vector as a PGA point is its inclusion (ADR-057) plus `e0`, dualized, with no
    /// sign; the direction along it is the inclusion's dual, and the homomorphism's plane's
    /// normal. Back: `to_vector` and `ideal_vector`. The orientation flips, as a dual's does.
    #[cfg(all(feature = "pga3d", feature = "vga3d"))]
    #[test]
    #[allow(clippy::float_cmp)] // coefficients are copied: exact equality
    fn a_vga3d_vector_is_a_pga3d_point_by_the_dual_of_its_inclusion() {
        use crate::pga3d::{Direction, OriginPlane, Plane, Point, extrinsic};
        use crate::vga3d;
        let v = vga3d::Vector::<(), f64>::new(2.0, -3.0, 5.0);
        let plane = OriginPlane::from_subalgebra(v);
        let e0 = Plane::new(0.0, 0.0, 0.0, 1.0);
        assert_eq!(Point::from_vector(v), (Plane::from(plane) + e0).dual());
        let ideal: Direction = plane.dual();
        assert_eq!(Point::along(v), Point::from(ideal));
        // The detour through the homomorphism (a vector as the plane through the origin).
        assert_eq!(Point::along(v), Plane::from(v).normal());
        assert_eq!(Point::from_vector(v).to_vector(), v);
        assert_eq!(Point::along(v).ideal_vector(), v);
        assert_eq!(Point::from_vector(v).gp(-4.0).to_vector(), v);
        assert_eq!(Point::from_vector(v).ideal_vector(), v);
        // An intrinsic vector gives an extrinsic point with the same coefficients, and back.
        let w: vga3d::intrinsic::Vector = v.with_orientation();
        let p = extrinsic::Point::from_vector(w);
        assert_eq!(p.c, Point::from_vector(v).c);
        assert_eq!(extrinsic::Point::along(w).c, Point::along(v).c);
        let back: vga3d::intrinsic::Vector = p.to_vector();
        assert_eq!((back, p.ideal_vector()), (w, w));
    }

    #[cfg(all(feature = "pga2d", feature = "vga2d"))]
    #[test]
    #[allow(clippy::float_cmp)] // coefficients are copied: exact equality
    fn a_vga2d_vector_is_a_pga2d_point_by_the_dual_of_its_inclusion() {
        use crate::pga2d::{Direction, Line, OriginLine, Point, extrinsic};
        use crate::vga2d;
        let v = vga2d::Vector::<(), f64>::new(2.0, -3.0);
        let line = OriginLine::from_subalgebra(v);
        let e0 = Line::new(0.0, 0.0, 1.0);
        assert_eq!(Point::from_vector(v), (Line::from(line) + e0).dual());
        let ideal: Direction = line.dual();
        assert_eq!(Point::along(v), Point::from(ideal));
        assert_eq!(Point::along(v), Line::from(v).normal());
        assert_eq!(Point::from_vector(v).to_vector(), v);
        assert_eq!(Point::along(v).ideal_vector(), v);
        assert_eq!(Point::from_vector(v).gp(-4.0).to_vector(), v);
        assert_eq!(Point::from_vector(v).ideal_vector(), v);
        let w: vga2d::intrinsic::Vector = v.with_orientation();
        let p = extrinsic::Point::from_vector(w);
        assert_eq!(p.c, Point::from_vector(v).c);
        assert_eq!(extrinsic::Point::along(w).c, Point::along(v).c);
        let back: vga2d::intrinsic::Vector = p.to_vector();
        assert_eq!((back, p.ideal_vector()), (w, w));
    }

    #[cfg(feature = "pga3d")]
    #[test]
    #[allow(clippy::float_cmp)] // the same operations in the same order: exact equality
    fn principal_inertia_is_the_compact_point_mass_inertia() {
        use crate::pga3d::{Line, Point, PrincipalInertia};
        // Six unit masses on the axes: mass 6, moments (2·2² + 2·3², 2·1² + 2·3², 2·1² + 2·2²).
        let pts = [
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (0.0, -2.0, 0.0),
            (0.0, 0.0, 3.0),
            (0.0, 0.0, -3.0),
        ];
        // Twists to momenta: extrinsic in, intrinsic out (ADR-051).
        let mut dense: crate::pga3d::Forque<(Line,), f64> = crate::pga3d::Forque::zero();
        for (x, y, z) in pts {
            let p = Point::xyz(x, y, z);
            dense += p & p.commutator(Line::slot()); // Σ m X ∨ (X × B), in extensor form
        }
        let compact = PrincipalInertia::new(6.0, [26.0, 20.0, 10.0]);
        assert_eq!(compact.to_dense(), dense);
        let b = Line::new(0.3, -0.2, 0.1, 1.0, 2.0, -0.5);
        assert_eq!(compact.of(b), dense.of(b));
        let back = compact.inverse_of(compact.of(b));
        assert!(back.c.iter().zip(b.c).all(|(x, y)| (x - y).abs() < 1e-15));
        assert_eq!(
            dense
                .inverse()
                .of(compact.of(b))
                .c
                .map(|x: f64| (x * 1e12).round()),
            b.c.map(|x| (x * 1e12).round())
        );
    }

    /// Near a half turn the rotation between directions stays precise in `f32`: right to a
    /// few ulps however close to opposite the directions are (`normalize(1 + B A)` was off by
    /// up to `1e-4` there, the error of the normalization over the distance from a half turn).
    #[cfg(all(feature = "pga2d", feature = "pga3d"))]
    #[test]
    fn rotations_between_nearly_opposite_directions_are_precise() {
        for k in 1..=12 {
            let delta = 10f64.powi(-k / 2) * 0.3;
            let theta = core::f64::consts::PI - delta;
            // 2D: the angle, from the logarithm.
            let a = crate::pga2d::Point::<(), f32>::direction(1.0, 0.0);
            let b = crate::pga2d::Point::direction(theta.cos() as f32, theta.sin() as f32);
            let r = crate::pga2d::Motor::rotation_between(a, b);
            // Against the exact angle of the rounded input.
            let exact = f64::from(b.e01()).atan2(f64::from(b.e20()));
            let err = (f64::from(r.angle()) - exact).abs();
            assert!(err < 4e-7, "2D, {delta:e} from a half turn: off by {err:e}");
            // 3D: the image of `from` is `to`.
            let a = crate::pga3d::Point::<(), f32>::direction(1.0, 0.0, 0.0);
            let (c, s) = (theta.cos() as f32, theta.sin() as f32);
            let b = crate::pga3d::Point::direction(c, s * 0.6, s * 0.8);
            let d = crate::pga3d::Motor::rotation_between(a, b) >> a;
            let err =
                (d.e032() - c).abs() + (d.e013() - s * 0.6).abs() + (d.e021() - s * 0.8).abs();
            // A few ulps per coordinate: the rounding of the sandwich itself.
            assert!(
                err < 1.5e-6,
                "3D, {delta:e} from a half turn: off by {err:e}"
            );
        }
    }

    #[cfg(feature = "pga2d")]
    #[test]
    fn plane_rotations_between_directions() {
        use crate::pga2d::{Motor, Point};
        type Case = ((f64, f64), (f64, f64), f64);
        let cases: [Case; 4] = [
            ((1.0, 0.0), (0.0, 3.0), core::f64::consts::FRAC_PI_2),
            ((0.0, 1.0), (1.0, 0.0), -core::f64::consts::FRAC_PI_2),
            ((1.0, 1.0), (-1.0, 1.0), core::f64::consts::FRAC_PI_2),
            ((2.0, -1.0), (2.0, -1.0), 0.0),
        ];
        for (a, b, want) in cases {
            let r = Motor::rotation_between(Point::direction(a.0, a.1), Point::direction(b.0, b.1));
            assert!(
                (r.angle() - want).abs() < 1e-9,
                "{a:?} {b:?}: {}",
                r.angle()
            );
            let d = r >> Point::direction(a.0, a.1);
            let n = (a.0 * a.0 + a.1 * a.1).sqrt() / (b.0 * b.0 + b.1 * b.1).sqrt();
            assert!((d.e20() - b.0 * n).abs() < 1e-9 && (d.e01() - b.1 * n).abs() < 1e-9);
        }
        // Opposite: a half turn.
        let r = Motor::rotation_between(Point::direction(1.0f64, 0.0), Point::direction(-1.0, 0.0));
        assert!((r.angle().abs() - core::f64::consts::PI).abs() < 1e-9);
    }
    /// Sweeping a camera round through looking backwards: `look_at` flips the sign of its
    /// motor on the way (the same motion), and a spring following it with `interpolate` still
    /// moves by the small true step every frame, never the long way round.
    #[cfg(feature = "pga3d")]
    #[test]
    fn interpolation_takes_the_shorter_way_through_a_sign_flip() {
        use crate::pga3d::{Motor, Point};
        let up = Point::direction(0.0, 1.0, 0.0);
        let eye = Point::xyz(0.0, 0.0, 0.0);
        let at = |k: f64| {
            let a = k * 0.01;
            Motor::look_at(eye, Point::xyz(a.sin(), 0.05, a.cos()), up)
        };
        let mut flips = 0;
        let mut cam = at(0.0);
        for k in 1..700 {
            let (prev, target) = (at(f64::from(k - 1)), at(f64::from(k)));
            flips += usize::from((prev.reverse() * target).s() < 0.0);
            let next = Motor::interpolate(cam, target, 0.5);
            // The camera's forward axis moves by at most the target's step (0.01 rad).
            let (f0, f1) = (
                cam >> Point::direction(0.0, 0.0, 1.0),
                next >> Point::direction(0.0, 0.0, 1.0),
            );
            let dot = f0.e032() * f1.e032() + f0.e013() * f1.e013() + f0.e021() * f1.e021();
            assert!(dot > 0.9999, "step {k}: the camera swung ({dot})");
            cam = next;
        }
        assert!(flips > 0, "the sweep never crossed a sign flip");
    }

    #[cfg(feature = "pga3d")]
    #[test]
    fn rotations_between_directions_and_look_at() {
        use crate::pga3d::{Motor, Point};
        let dirs: [[f64; 3]; 7] = [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.3, -0.8, 0.5],
            [-0.3, 0.8, -0.5],
            [0.0, 1.0, 0.0],
        ];
        let unit = |d: [f64; 3]| {
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            [d[0] / n, d[1] / n, d[2] / n]
        };
        for a in dirs {
            for b in dirs {
                let r = Motor::rotation_between(
                    Point::direction(a[0], a[1], a[2]),
                    Point::direction(b[0], b[1], b[2]),
                );
                let got = r >> Point::direction(a[0], a[1], a[2]);
                let n: f64 = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                let (a, b) = (unit(a), unit(b));
                let g = [got.e032() / n, got.e013() / n, got.e021() / n];
                assert!(
                    g.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9),
                    "{a:?} -> {b:?}: {g:?}"
                );
                // A rotation: lengths kept, no translation.
                let o = (r >> Point::xyz(0.0, 0.0, 0.0)).to_euclidean();
                assert!(o.iter().all(|x| x.abs() < 1e-12));
            }
        }
        // Look-at: forward to the target, right axis level, up upwards; and with `up` along
        // the view, still a proper frame.
        let up = Point::direction(0.0, 1.0, 0.0);
        for t in [
            [3.0, 1.0, 5.0],
            [-2.0, -4.0, 1.0],
            [0.0, 0.0, -7.0],
            [0.0, 5.0, 0.0],
        ] {
            let m = Motor::look_at(Point::xyz(0.0, 0.0, 0.0), Point::xyz(t[0], t[1], t[2]), up);
            let f = m >> Point::direction(0.0, 0.0, 1.0);
            let x = m >> Point::direction(1.0, 0.0, 0.0);
            let y = m >> Point::direction(0.0, 1.0, 0.0);
            let t = unit(t);
            assert!(
                ((f.e032() - t[0]).abs() + (f.e013() - t[1]).abs() + (f.e021() - t[2]).abs())
                    < 1e-9
            );
            if t[1].abs() < 0.99 {
                assert!(x.e013().abs() < 1e-9, "rolled: {t:?}");
                assert!(y.e013() > 0.0);
            }
            assert!((f.ideal_norm() - 1.0).abs() < 1e-9 && (x.ideal_norm() - 1.0).abs() < 1e-9);
        }
    }

    #[cfg(feature = "pga3d")]
    #[test]
    fn pga3d_conventions() {
        use crate::pga3d::{Motor, Plane, Point};
        let close = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
        let t = Motor::translation(Point::direction(1.0, -2.0, 0.5));
        assert!(close(
            (t >> Point::xyz(1.0, 1.0, 1.0)).to_euclidean(),
            [2.0, -1.0, 1.5]
        ));
        let r = Motor::rotation_about(
            Point::direction(0.0, 0.0, 1.0),
            core::f64::consts::FRAC_PI_2,
        );
        assert!(close(
            (r >> Point::xyz(1.0, 0.0, 0.0)).to_euclidean(),
            [0.0, 1.0, 0.0]
        ));
        // A rotation about an axis not through the origin: around the vertical line through
        // (1, 0, 0), the origin turns a quarter to (1, -1, 0).
        let axis = Point::xyz(1.0, 0.0, 0.0) & Point::xyz(1.0, 0.0, 1.0);
        let r2 = Motor::rotation(axis, core::f64::consts::FRAC_PI_2);
        assert!(close(
            (r2 >> Point::xyz(0.0, 0.0, 0.0)).to_euclidean(),
            [1.0, -1.0, 0.0]
        ));
        // Signed distance of a point above a plane.
        let floor = Plane::<(), f64>::with_normal(Point::direction(0.0, 0.0, 1.0), 1.0);
        assert!(((floor & Point::xyz(3.0, 4.0, 3.0)).s() - 2.0).abs() < 1e-12);
    }

    #[cfg(feature = "pga2d")]
    #[test]
    fn pga2d_conventions() {
        use crate::pga2d::{Motor, Point};
        let close = |a: [f64; 2], b: [f64; 2]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
        let t = Motor::translation(Point::direction(1.0, -2.0));
        assert!(close(
            (t >> Point::xy(1.0, 1.0)).to_euclidean(),
            [2.0, -1.0]
        ));
        let r = Motor::rotation(Point::xy(0.0, 0.0), core::f64::consts::FRAC_PI_2);
        assert!(close((r >> Point::xy(1.0, 0.0)).to_euclidean(), [0.0, 1.0]));
        let r2 = Motor::rotation(Point::xy(1.0, 0.0), core::f64::consts::PI);
        assert!(close(
            (r2 >> Point::xy(0.0, 0.0)).to_euclidean(),
            [2.0, 0.0]
        ));
        // Twists: exp(t B) is the motor of the motion for time t.
        let c = Point::xy(0.5, -1.5);
        for t in [0.3, 1.0, 2.5] {
            let tr = crate::pga2d::Twist::translation(crate::pga2d::Point::direction(3.0, -1.0))
                .gp(t)
                .exp()
                .into_inner();
            let want = Motor::translation(Point::direction(3.0 * t, -t)).into_inner();
            assert!(
                tr.c.iter()
                    .zip(want.c)
                    .all(|(a, b): (&f64, f64)| (a - b).abs() < 1e-12)
            );
            let ro = crate::pga2d::Twist::rotation(c, 0.7)
                .gp(t)
                .exp()
                .into_inner();
            let want = Motor::rotation(c, 0.7 * t).into_inner();
            assert!(
                ro.c.iter()
                    .zip(want.c)
                    .all(|(a, b): (&f64, f64)| (a - b).abs() < 1e-12)
            );
        }
    }

    /// Round points are null, come back down, and measure distance; the homomorphism from PGA
    /// keeps incidence: a point on a PGA plane lies on its CGA image, with `X · π` the plane's
    /// signed distance.
    #[cfg(all(feature = "cga3d", feature = "pga3d"))]
    #[test]
    #[allow(clippy::float_cmp)] // small integers, exact in f64
    fn cga_round_points_and_pga_planes() {
        use crate::{cga3d, pga3d};
        let x = cga3d::Vector::<(), f64>::up(1.0, 2.0, 3.0);
        assert!((x | x).s().abs() < 1e-12);
        assert_eq!(x.down(), [1.0, 2.0, 3.0]);
        let y = cga3d::Vector::up(4.0, 6.0, 3.0);
        assert!(((x | y).s() + 12.5).abs() < 1e-12); // -½ |(3, 4, 0)|²
        let s = cga3d::Vector::sphere(cga3d::Vector::up(1.0, 2.0, 3.0), 5.0);
        assert!((y | s).s().abs() < 1e-12); // (4, 6, 3) is 5 from the centre
        let p = pga3d::Point::xyz(1.0, 2.0, 3.0);
        assert_eq!(cga3d::Vector::from_point(p).down(), [1.0, 2.0, 3.0]);
        assert_eq!(cga3d::Vector::from_point(p).to_point(), p);
        let plane = pga3d::Plane::with_normal(pga3d::Point::direction(0.0, 0.0, 1.0), 1.0); // z = 1
        let dual: cga3d::Vector<(), f64> = plane.into();
        assert!(((x | dual).s() - (plane & p).s()).abs() < 1e-12);
        assert!(((x | dual).s() - 2.0).abs() < 1e-12);
    }

    /// CGA's rigid motors are PGA's, through the homomorphism (`e0` to `-ei`): a rotation about
    /// a skew line and a translation, each widened from PGA3D, equal the CGA constructors' on
    /// the same line and direction.
    #[cfg(all(feature = "cga3d", feature = "pga3d"))]
    #[test]
    fn cga_motors_are_pga_motors() {
        use crate::{cga3d, pga3d};
        let close = |a: cga3d::Motor<(), f64>, b: cga3d::Motor<(), f64>| {
            a.c.iter().zip(b.c).all(|(x, y)| (x - y).abs() < 1e-12)
        };
        let (p, q) = ([0.5, -1.0, 2.0], [1.5, 0.25, -0.5]);
        let pga = |[x, y, z]: [f64; 3]| pga3d::Point::xyz(x, y, z);
        let cga = |[x, y, z]: [f64; 3]| cga3d::Vector::up(x, y, z);
        let ei = cga3d::Vector::new(0.0, 0.0, 0.0, 0.0, 1.0);
        let wide: cga3d::Motor<(), f64> = pga3d::Motor::rotation(pga(p) & pga(q), 0.7)
            .widen::<cga3d::Motor<(), f64>>()
            .into_inner();
        let own = cga3d::Motor::rotation(cga(p) ^ cga(q) ^ ei.gp(3.0), 0.7);
        assert!(close(wide, own.into_inner()));
        let wide: cga3d::Motor<(), f64> = pga3d::Motor::translation(pga(q) - pga(p))
            .widen::<cga3d::Motor<(), f64>>()
            .into_inner();
        assert!(close(
            wide,
            cga3d::Motor::translation(cga(q) - cga(p)).into_inner()
        ));
    }

    #[cfg(feature = "pga3d")]
    #[test]
    fn pga3d_twists() {
        use crate::pga3d::{Motor, Point, Twist};
        let axis = Point::xyz(1.0, 0.0, 0.0) & Point::xyz(1.0, 0.5, 2.0);
        for t in [0.3, 1.0, 2.5] {
            let tr = Twist::translation(Point::direction(3.0, -1.0, 0.5))
                .gp(t)
                .exp()
                .into_inner();
            let want = Motor::translation(Point::direction(3.0 * t, -t, 0.5 * t)).into_inner();
            assert!(
                tr.c.iter()
                    .zip(want.c)
                    .all(|(a, b): (&f64, f64)| (a - b).abs() < 1e-12)
            );
            let ro = Twist::rotation(axis, 0.7).gp(t).exp().into_inner();
            let want = Motor::rotation(axis, 0.7 * t).into_inner();
            assert!(
                ro.c.iter()
                    .zip(want.c)
                    .all(|(a, b): (&f64, f64)| (a - b).abs() < 1e-12)
            );
        }
    }
}
