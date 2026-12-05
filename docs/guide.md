# A guide to gax

This guide explains the ideas behind `gax` and how to use them. It assumes you know Rust and some
linear algebra; the geometric algebra it needs is introduced on the way. The code uses plane-based
projective geometric algebra (PGA), where planes, lines and points are the vectors, bivectors and
trivectors, and rigid motions are *motors*. The same API works in every algebra.

## 1. The idea: expressions with holes

In geometry you often write the same expression in two ways:

* about a particular point, as in "the shadow of *this* point";
* about all points at once, as in "the map that sends every point to its shadow".

The second is a function. In matrix code you would build its matrix by hand, while the first you
evaluate directly.

In `gax` both are one expression. Every type can carry *open slots*, holes in the expression that
are filled in later:

```rust
use gax::pga3d::{Line, Point, intrinsic};

let p: Point = Point::xyz(1.0, 2.0, 3.0); // a point
let open: Point<(Point,)> = Point::slot(); // a hole where a point goes: the identity map
let q: Point = Point::xyz(0.0, 0.0, 5.0);

let line_through_q_and_p = q & p; // a value: a line
let lines_through_q = q & open; // a map: point -> the line through q and it
assert_eq!(lines_through_q.of(p), line_through_q_and_p);
let _: intrinsic::Line<(Point,)> = lines_through_q; // a join is intrinsic (§5)
```

Read `Line<(Point,)>` as "a `Line` that is still waiting for a `Point`". Types with open slots are
called *extensors*, the name Hestenes and Sobczyk use for multilinear functions of multivectors:

| type | meaning |
|---|---|
| `Point` (= `Point<()>`) | a point: a value |
| `Point<(Point,)>` | a linear map from points to points |
| `Line<(Point, Point)>` | a bilinear map: two points in, a line out |
| `Scalar<(Line, Line)>` | a bilinear form on lines (twists), such as an energy |

The last parameter is the coefficient type (default `f64`): `Point<(), f32>` for the GPU, or
`Point<(), f32x8>` for eight points at once (section 7).

## 2. Write a function once

Because the operators work on any slots, a plain generic function serves both purposes. It needs
only the bound `S: Slots`:

```rust
use gax::pga3d::{Plane, Point};
use gax::Slots;

fn shadow<S: Slots>(light: Point, ground: Plane, p: Point<S>) -> Point<S> {
    (light & p) ^ ground
}

let (light, ground) = (Point::xyz(0.0, 0.0, 10.0), Plane::with_normal(Point::direction(0.0, 0.0, 1.0), 0.0));
let s: Point = shadow(light, ground, Point::xyz(1.0, 2.0, 3.0)); // evaluate
let map: Point<(Point,)> = shadow(light, ground, Point::slot()); // or build the map
```

The output slots of an operation are the input slots, concatenated in order. So `light & p` has
the slots of `p`, and `(…) ^ ground` keeps them. The compiler checks all of this; with generic
`S`, `gax` proves that combining an `S`-slotted value with a plain value gives `S` again.

With several generic operands, one thing is not automatic: how the slot lists are bracketed.
`(a * b) * c` has the slots `Cat<Cat<A, B>, C>`, and the compiler cannot see that this is the
same list as `Cat<A, Cat<B, C>>`. If the signature brackets the other way, convert with
`gax::slots::reassoc`, which costs nothing at run time:

```rust
use gax::pga3d::Point;
use gax::{Cat, Slots};

fn triple<A: Slots, B: Slots, C: Slots>(a: Point<A>, b: Point<B>, c: Point<C>)
    -> Point<Cat<A, Cat<B, C>>>
{
    gax::slots::reassoc::<A, B, C, _>((a * b) * c)
}
```

Without `reassoc` the error is a type mismatch between the two bracketings, and rustc suggests
the bound `A: Slots<Cat<B> = A>`. Don't add it: it only holds when `B` is `()`.

## 3. Filling slots

| call | effect |
|---|---|
| `m.of(x)` | fill the first slot with `x`; if `x` is itself a map, compose it in: its slots take the place of the filled one. `x` may be of a smaller kind whose blades all lie in the slot's (a rotor in a motor slot): it is embedded |
| `m.at::<I>()` | move slot `I` to the front, so `m.at::<1>().of(x)` fills the second slot |
| `form.swap()` | exchange the two slots of a two-slot extensor |
| `m.fill(x)` | fill *every* slot of `x`'s kind with `x` |
| `m.trace_at::<I>()` | contract the output with slot `I` (of the output's kind): a scalar with the other slots |
| `m.trace_inputs()` | pair the first two slots, a kind and its complement (a point and a plane), through `&` with the extrinsic one first, and sum (numga's `trace(1, 2)`): no metric, and the same in either order of the two slots |
| `m.contract()` | pair the first two slots, of one kind, through the metric `⟨a ~b⟩₀` and sum (numga's `contract`): `f.metric(f).contract()` is a deformation's stretch |
| `t.outermorphism::<B>()` | extend a map on vectors (by `^`) or on antivectors such as PGA points (by `&`) to the kind `B`; a correlation between the two extends each side by its own product |
| `x.cast::<K>()` | the blades `x` shares with `K`, as a `K` (other blades zero): a projection, an embedding, or both; on a map, of its output |
| `x.grade::<G>()` | the grade-`G` part, as the declared kind that holds it |

Composition is filling a slot with a map:

```rust
use gax::ApproxEq;
use gax::pga3d::{Motor, Point};

let t = Motor::translation(Point::direction(1.0, 0.0, 0.0));
let axis = Point::xyz(1.0, 0.0, 0.0) & Point::xyz(1.0, 0.0, 1.0); // a vertical line through (1, 0, 0)
let r = Motor::rotation(axis, 0.3);
let move_then_turn: Point<(Point,)> = (r >> Point::slot()).of(t >> Point::slot());
let p = Point::xyz(0.0, 1.0, 0.0);
assert!(move_then_turn.of(p).approx_eq(&(r >> (t >> p)), 1e-6)); // the same point
```

Binding a smaller kind embeds it, and composing a smaller kind's slot into a larger slot narrows
the slot:

```rust
use gax::Intrinsic;
use gax::pga3d::{Flector, Line, Motor, Point, Rotor, Scalar, intrinsic};

// A point is intrinsic (§5), and so is its product with a motor.
let act: intrinsic::Flector<(Motor,), f64> = Motor::slot() * Point::xyz(1.0, 2.0, 3.0);
let r = Rotor::<(), f64>::from_coeffs([0.9, 0.1, 0.2, 0.3]);
assert_eq!(act.of(r), act.of(r.cast::<Motor>())); // a rotor fills a motor slot
let on_rotors: intrinsic::Flector<(Rotor,), f64> = act.of(Rotor::slot()); // the slot, narrowed
assert_eq!(on_rotors.of(r), act.of(r));
let m = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), 0.5).into_inner();
let (s, b): (Scalar<(), f64>, Line<(), f64>) = (m.grade::<0>(), m.grade::<2>());
assert_eq!(s.cast::<Motor>() + b.cast::<Motor>() + m.grade::<4>().cast::<Motor>(), m);
```

Kinds are a closed family per algebra, so these are tables the generator emits (`Cast`,
`SubKind`, `GradePart`), not a search at run time; a cast between kinds with no blade in common,
or a grade a kind lacks, is a compile error. (numga's types are any set of blades, computed at run
time. gax rounds a result up to the smallest declared kind that holds it, so declare a kind for a
set of blades you want as a type of its own.)

`fill` matches numga's *equality groups*: slots that receive the same value. A sandwich built with
the motor left open has two motor slots, and filling them gives the transformed point:

```rust
use gax::pga3d::{Flector, Motor, Point, intrinsic};

let p: Point<(), f64> = Point::xyz(1.0, 0.0, 0.0);
let open: intrinsic::Flector<(Motor, Motor), f64> = (Motor::slot() * p) * Motor::slot().reverse();
let m = Motor::<(), f64>::translation(Point::direction(0.0, 2.0, 0.0)).into_inner();
let moved = open.fill(m); // the same as m >> p, as a flector whose plane part is zero
```

## 4. Products

| operator | method | meaning in PGA |
|---|---|---|
| `a * b` | `gp` | geometric product: composes motors, reflections |
| `a * t`, `t * a`, `a / t` | `gp` with a coefficient | scaling: the geometric product with a scalar (`v * dt`) |
| `a / b` | `div_by` | division `a b⁻¹`: `b / a` is the motion from `a` to `b`, twice (section 5) |
| `a ^ b` | `wedge` | outer product: *meet* (intersection) of planes and lines |
| `a & b` | `vee` | regressive product: *join* of points and lines, and the plane–point pairing |
| `a \| b` | `dot` | inner product (metric) |
| `v >> x` | `transform` | versor transport `v x ~v`: move `x` by the motor `v` |
| `v << x` | `transform_inv` | the inverse transport `~v x v` |
| | `lc`, `rc`, `scalar_product`, `commutator`, `anticommutator` | contractions, and the (anti)commutator |
| | `metric` | the metric on every grade, `⟨a ~b⟩₀` (numga's `dot`) |
| | `reverse`, `involute`, `conjugate`, `dual`, `undual` | involutions and complements |
| | `hodge`, `hodge_inverse` | the Hodge dual `~x I` with the metric, and its inverse (non-degenerate algebras) |

Every product exists between every pair of kinds whose product is nonzero, and the result's kind
follows from the algebra. A product that is identically zero, such as `point ^ point` in 3D, does
not exist, and using it is a compile error with an explanation.

## 5. Versors, `Unit`, and matrices

Rigid motions are *motors*, and `m >> x` moves any object `x` by `m`: points, planes, lines, other
motors, and maps. `Unit<Motor>` certifies that `m ~m = 1`, and certified versors take cheaper paths:

* `unit.inverse()` is the reverse, with no arithmetic;
* sandwiches use formulas simplified with the unit condition (a unit motor on a point takes
  33 mul and 21 add, against 38 and 32);
* the product of units is a unit.

Get a unit with `unit()` (`normalized()` scales the same way and returns a plain value), `exp()`,
or constructors such as `Motor::translation`.

`exp()` of a bivector kind is a unit versor. Other kinds have an `exp()` where it has the same
closed form, a central part times a rest whose square is a Study number: vectors
(`cosh |v| + sinh |v| v̂`, or `cos` and `sin` where `v²` is negative, as for an octonion unit
or a timelike vector), paravectors, even kinds (`e^(a + b I) exp(B)`), and VGA2D's and VGA3D's
multivectors (a boost along a VGA3D vector `v` and a turn in the plane `v I` commute, and the
exponential of `ζ v + θ v I` as a `Multivector` is their product). These return a plain value, in the smallest
kind holding it (`Vector::exp` is a `Paravector` in VGA3D): `exp(v) ~exp(v) = exp(2v)` is not 1.

**A plain versor.** On a plain value, `v >> x` is the sandwich `v x ~v` of any element of `v`'s
kind, versor or not, and is typed for all of them. A general element can leave the passenger's
grades: a CGA3D `Even` that is not a versor moves a quadvector to a quadvector plus a scalar
(`⟨v x ~v⟩₀ = ⟨x ~v v⟩₀`, zero only when `~v v` is a number), so `Even >> Quadvector` is an
`Even`. A `Unit` versor keeps the passenger's grades: build versors from units
(`a.unit() * b.exp()`), or call `unit()` before the sandwich.

**Drift.** A product of units is certified without renormalizing, so a long chain drifts slightly
from `m ~m = 1`. The simplified formulas are built so that drift only scales the result
uniformly. In PGA that cancels: shapes stay rigid. Still, renormalize now and then:

* `m.renormalize_fast()` is one Newton step, with no square root;
* `a.mul_renormalized(b)` multiplies and renormalizes in one call;
* the `check-units` feature asserts, in debug runs, that certified kernels only see units.

See [numerics.md](numerics.md).

**Orientation.** Every value and map carries one of two orientations as its last type
parameter, `Extrinsic` or `Intrinsic` (ADR-051). An extrinsic element is oriented by the space
around it: a plane by its positive side, a line by a turn about it. An intrinsic one is oriented
within itself: a point by its weight, a line by a direction along it. Vectors and their products
are extrinsic; PGA's points and directions are intrinsic, and so is a join of them. A product
multiplies the orientations as signs (extrinsic `+`, intrinsic `−`), `&` flips the result once
more, and `dual()` flips. So `p & q` is an intrinsic line, the meet of two planes an extrinsic one,
and `Forque` names PGA's intrinsic line, the kind of a momentum, as `Twist` names the extrinsic
one in PGA2D.

A mirror reverses what surrounds an element and keeps what lies in it, and `>>` follows: an odd
versor gives extrinsic and intrinsic elements opposite signs. With that, every versor commutes
with every product, the join included, so a reflected momentum keeps its energy and a point keeps
its side of a reflected plane, with no sign to write:

```rust
use gax::pga3d::{Plane, Point};

let mirror = Plane::<(), f64>::new(1.0, 0.0, 0.0, -0.5);
let water = Plane::new(0.0, 0.0, 1.0, 0.0);
let (duck, peer) = (Point::xyz(2.0, 1.0, 1.0), Point::xyz(2.0, 3.0, 2.0));
assert_eq!(mirror >> duck, Point::xyz(-1.0, 1.0, 1.0));
assert_eq!((mirror >> water) & (mirror >> duck), water & duck); // still above the water
assert_eq!((mirror >> duck) & (mirror >> peer), mirror >> (duck & peer));
```

The two orientations are different types: a twist and a momentum cannot be added, and a map on
twists does not take a join. Each kind is named in its default orientation at the algebra's root
(`Line`, `Point`), and in either in the modules `intrinsic` and `extrinsic`: `intrinsic::Line` is a
join, `extrinsic::Point` a meet of planes, `Forque` is `intrinsic::Line` (ADR-052). Each name has its
constructors, `intrinsic::Line::new(..)`, `Forque::slot()`, and a slot list names kinds the same way,
`Line<(intrinsic::Line,)>`. Code generic over the orientation names the kind
`oriented::Line<S, T, O>`, takes its slot from `gax::Slot`, and names a kind in another orientation
`gax::Oriented<K, O>`. Where coefficients mean the other orientation, say so with
`x.with_orientation::<Intrinsic>()`. A meet of joins (two joined lines in PGA2D) is an extrinsic
point, its sign a handedness; where it is used as a place, `p.position()` is the intrinsic point of
weight one there. A mirror's own orientation does not matter (it enters twice), so `wall.reflect(p)`
takes a joined wall too. Exponentials, logarithms and square roots are of extrinsic elements only.

**The motor between two elements.** Two planes make a rotation about the line where they meet
(or a translation, if they are parallel), by twice the angle between them: the ratio `b / a` is
the reflection in `a` followed by the reflection in `b`. Its square root is the motion that
carries `a` onto `b`, and the same holds for lines and points:

```rust
use gax::ApproxEq;
use gax::pga3d::{Motor, Point};

let (p, q, r) = (Point::xyz(0.0, 0.0, 0.0), Point::xyz(1.0, 0.0, 0.0), Point::xyz(0.0, 1.0, 0.0));
let m = Motor::between(p & q, p & r); // the x axis onto the y axis: a quarter turn about z
let t = Motor::between(p, q);         // the translation from p to q
assert!((m >> q).approx_eq(&r, 1e-12)); // q, on the x axis, lands on r
assert_eq!(t >> p, q);
```

For unit elements, `(b / a).sqrt()` is the same motor, as the formula reads. `Motor::between`
takes any scale and stays precise near a half turn, where the plain square root loses the
angle to cancellation. A `Unit<Translator>` or `Unit<Rotor>` becomes a motor with `widen()`,
and any kind becomes a larger one that contains it with `From` (`Motor::from(rotor)`).

**Angles.** The angle between two directions is `atan2` of their outer product's size (the
sine) and their inner product (the cosine), scaled alike, so nothing needs normalizing and the
angle keeps its digits near 0 and a half turn. `angle_between` is unsigned, in `[0, π]`, in
every dimension; `angle_to` is signed, counterclockwise, in the plane, where an orientation is
given; and `from_angle` (VGA2D) or `direction_from_angle` (PGA2D) is the unit direction at an
angle, the inverse of `angle_to` from the x axis:

```rust
use gax::pga2d::Point;
use gax::pga3d;

let east = Point::<(), f64>::direction(1.0, 0.0);
let d = Point::direction_from_angle(-2.0);
assert!((east.angle_to(d) + 2.0).abs() < 1e-15);
assert!((east.angle_between(d) - 2.0).abs() < 1e-15);
let (x, y) = (pga3d::Point::<(), f64>::direction(1.0, 0.0, 0.0), pga3d::Point::direction(0.0, 5.0, 0.0));
assert!((x.angle_between(y) - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
```

**Constructors take gax values.** Coordinates enter through the plain constructors
(`Point::xyz`, `Point::direction`, `new`, CGA's `up`); everything with a geometric meaning takes
points, directions and lines, of either orientation. A translation is by a direction (the
difference of two points is one), a rotation about a line or, through the origin, along a
direction, a plane has a normal, and a twist (the rate of a motion) is named `Twist` in every
algebra, as `Forque`, `Even` and `Odd` are:

```rust
use gax::pga3d::{Motor, Plane, Point, Twist};
use gax::Unit;

let (p, q) = (Point::<(), f64>::xyz(1.0, 2.0, 3.0), Point::xyz(1.0, 2.0, 5.0));
let up = Point::direction(0.0, 0.0, 1.0);
let lift = Motor::translation(q - p);            // from p to q
let turn = Motor::rotation_about(up, 0.5);       // about the z axis
let floor = Plane::with_normal(up, 0.0);         // z = 0, its normal `up`
assert_eq!(lift >> p, q);
assert_eq!(floor.normal(), up);
assert_eq!((p & q).direction(), q - p);          // a join points from p to q
assert_eq!(p.distance(q), 2.0);
let rate = Twist::translation(up) + Twist::rotation(p & q, 0.5); // a screw, per second
let _ = (turn, rate.exp(), Unit::<Motor>::identity());
```

The plane has the same helpers (`Line::with_normal`, `Line::normal`, `Line::direction`,
`Line::through(p, d)` for the line through a point along a direction), and the vector algebras
their rotors: `vga3d::Rotor::rotation(axis, angle)` and `rotation_in(plane, angle)` (the same
rotation, named by the plane it turns in: `a ^ b` turns `a` towards `b`, and
`rotation_in(axis.dual(), θ)` is `rotation(axis, θ)`), `vga2d::Rotor::rotation(angle)` and
`angle()`, `Rotor::interpolate`, and `Rotor::between` for vectors (and VGA3D's planes), as
`Motor::between` for flats. `Unit::identity()` (also `Default`) is the identity of any versor
kind with a scalar part.

CGA has the rigid motions too, from round points and Euclidean vectors (`Motor::translation(q - p)`,
`Motor::rotation_about(d, angle)`, and `Motor::rotation(axis, angle)` about a line `p ^ q ^ ei`
in 3D or a round point in 2D, PGA's signs: `widen()` carries PGA's motors over as the same
motors), and the dilation PGA has not, `Even::dilation(centre, factor)`. STA's Lorentz rotors
are `Even::boost(direction, rapidity)` and `Even::boost_between(from, to)`, the pure boost
between two four-velocities:

```rust
# #[cfg(all(feature = "cga3d", feature = "sta"))] {
use gax::{cga3d, sta};

let (p, q) = (cga3d::Vector::<(), f64>::up(1.0, 0.0, 0.0), cga3d::Vector::up(1.0, 0.0, 2.0));
let grow = cga3d::Even::dilation(p, 3.0);       // three times as far from p
assert!((grow >> q).down().iter().zip([1.0, 0.0, 6.0]).all(|(a, b)| (a - b).abs() < 1e-12));
let rest = sta::Vector::<(), f64>::new(0.0, 0.0, 0.0, 1.0); // e4, the observer at rest
let u = sta::Even::boost(sta::Vector::new(1.0, 0.0, 0.0, 0.0), 0.5) >> rest;
assert!((u.e1() / u.e4() - 0.5f64.tanh()).abs() < 1e-12); // the speed is tanh of the rapidity
# }
```

**Named values as constants.** The named values are functions, generic over the coefficient
type: `Point::origin()`, `Plane::infinity()` (PGA3D), `Line::infinity()` (PGA2D),
`Unit::identity()`. The symbolic coefficients of the tracer and the jets build their zero at
run time, so these cannot be `const`. For the coefficient types whose zero and one are
constants (`gax::ConstCoef`: `f32`, `f64` and the `wide` lanes), the points and flats are also
associated consts, `Point::ORIGIN`, `Plane::INFINITY` and `Line::INFINITY`, and every plain
constructor (`new`) is `const`:

```rust
use gax::pga3d::{Plane, Point};

const EYE: Point<(), f32> = Point::ORIGIN;
const FLOOR: Plane<(), f32> = Plane::new(0.0, 0.0, 1.0, 0.0);
assert_eq!(FLOOR & EYE, gax::pga3d::Scalar::new(0.0));
```

A versor's identity has no const: it would need one per versor kind, and
`Unit::new_unchecked(Motor::new(1.0, 0.0, ..))` is `const` where a `static` needs one.

**Orbits.** `m.orbit(start, n)`, on a unit versor, yields the first `n` steps of repeating it
from `start`, as the pairs `(x, m >> x)`: the edges of a regular polygon, the arms of a
reticle, the gates along a screw. Each step is one sandwich of the last.

```rust
use gax::pga2d::{Motor, Point};

let sixth = Motor::<(), f64>::rotation(Point::origin(), std::f64::consts::TAU / 6.0);
let hexagon: Vec<_> = sixth.orbit(Point::xy(1.0, 0.0), 6).collect(); // six edges
assert_eq!(hexagon[1].0, hexagon[0].1);
```

The matrix of a motor is not a separate concept. It is the motor applied to an open slot:

```rust
use gax::pga3d::{Motor, Point};

let m = Motor::rotation_about(Point::direction(1.0, 0.0, 0.0), 0.7);
let matrix: Point<(Point,)> = m >> Point::slot(); // built once
let p = Point::xyz(1.0, 2.0, 3.0);
let _ = matrix.of(p); // applied as often as needed
```

To transform one point, use `m >> p`, which runs a fused formula. To transform many, build the
map once and apply it: for 1024 points that is about 25% faster, see
[performance.md](performance.md).

## 6. Solving, eigenproblems, and pairings

Maps between kinds of the same size have `inverse`, `det`, `solve` and, for maps from a kind to
itself, `trace`. A map between kinds of different sizes has no `inverse`, and the compiler says
so. Right-hand sides keep their slots: solving against a map returns a map. The right-hand side
has the map's output kind, orientation included (§5): an inertia, from twists to momenta, solves
against a momentum, and a pairing `forques & twists` (an extrinsic scalar) against an extrinsic
reading.

Maps of any shape have their singular values: `svdvals` (descending) and `svd`, a `gax::Svd`
that adds the right singular vectors as `inputs` (values of the input kind; those of zero
singular values span the null space) and the left ones as `outputs`, with
`m.of(inputs[i]) == values[i] * outputs[i]`. A form `Scalar<(A, B)>` is the map `A <- (B,)` with
the same coefficients through `as_map`, for `svd`, `pinv` or `det`. `of_both(p, q)` fills both
slots of a two-slot map with maps at once (`M <- (A, B)` with `p: A <- (X,)`, `q: B <- (Y,)` gives
`M <- (X, Y)`): a cost form pulled back through a step's dynamics and actuation.

A form's `eigh` needs a positive definite metric. Against one that is only semidefinite, such as
PGA's point weight (which does not see ideal points), `eigh_semidefinite` lists the finite
eigenvalues first and the directions the metric cannot measure as `+∞`: fitting a point to
samples is the smallest finite mode of the misfit against the weight.

Maps from a kind to itself also have eigenvalues. `eigh` takes the coefficient matrix as
symmetric (numga's `eigh` on a map: right for maps self-adjoint under the coefficient inner
product, such as stretches of Euclidean vectors); `eigvals` and `eig` take it as it is, so the
eigenvalues come out complex, as `gax::Complex<T>`, and `eig`'s eigenvectors are values with
complex coefficients. `Complex<f64>` is a coefficient type like any other, so complex
multivectors and maps use the same products; `map_coefs` converts a value or map from one
coefficient type to another:

```rust
use gax::Complex;
use gax::pga3d::{Motor, Plane, Point};

let r = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), 0.7); // a rotation by 0.7 about z
let m = r >> Plane::slot();
let (values, vectors) = m.eig(); // e^{-0.7i}, 1, 1, e^{0.7i}
let complex = m.map_coefs(Complex::real);
for (l, v) in values.iter().zip(vectors) {
    let image = complex.of(v); // m v = λ v, with complex coefficients
    assert!(image.c.iter().zip(v.c).all(|(a, b)| (*a - *l * b).abs() < 1e-12));
}
```

Maps of any shape, singular ones included, have `pinv` (the Moore–Penrose pseudo-inverse) and
`lstsq` (the least-norm least-squares solution), by one-sided Jacobi. On a map with several slots,
`lstsq` solves for the first slot against a right-hand side on the others (`at::<I>()` picks
another): the least-squares form of a pairing's `solve`. As in numga and NumPy, the norms are
those of the coefficients, and singular values below `rcond` times the largest count as zero
(`lstsq_with`, `pinv_with`; the default is machine epsilon times the larger dimension):

```rust
use gax::ApproxEq;
use gax::pga3d::{Line, Plane};

// Planes meeting the floor in a given line: 6 equations, 4 unknowns, the floor in the kernel.
let floor = Plane::<(), f64>::new(0.0, 0.0, 1.0, 0.0);
let meet: Line<(Plane,), f64> = Plane::slot() ^ floor;
let l = Plane::new(1.0, 0.0, 0.0, -2.0) ^ floor;
let x: Plane<(), f64> = meet.lstsq(l); // the least-norm one: the plane x = 2, upright
assert!((x ^ floor).approx_eq(&l, 1e-12));
let back: Plane<(Line,), f64> = meet.pinv();
```

When the unknown itself has two slots (a dyad, a covariance, a second moment), `lstsq_dyad`
solves for both of the map's first two slots at once, as numga's `lstsq` does when it unbinds
two slots, and `of_dyad` binds such a value back in: for `m: K <- (A, B, R…)` the result is the
least-norm `x: A<(B,)>` with `m.of_dyad(x) ≈ rhs`. The examples `estimation_pose_diffusion`
(a Lyapunov equation) and `mechanics_inertia` (a second moment from its inertia) use it:

```rust
use gax::ApproxEq;
use gax::pga3d::{Line, Point, intrinsic};

// A dyad on points whose joins sum to a given line: the least-norm one is antisymmetric.
let (p, q) = (Point::<(), f64>::xyz(1.0, 0.0, 0.0), Point::xyz(0.0, 2.0, 1.0));
let join: intrinsic::Line<(Point, Point), f64> = Point::slot() & Point::slot();
let x: Point<(Point,), f64> = join.lstsq_dyad(p & q);
assert!(join.of_dyad(x).approx_eq(&(p & q), 1e-12));
```

Forms (`Scalar<(A, A)>`) have `eigh(metric)` for the generalized eigenproblem between two
forms. A form's eigenproblem always names its metric, because its eigenvalues against the
identity depend on the basis; where the coefficient basis is orthonormal (Euclidean vectors,
rotors), `form.eigh(Scalar::identity())` is the plain symmetric eigenproblem of its coefficients.
`form.lstsq_in(rhs, metric, rcond)` (a method of every form, as `eigh`) is numga's least squares
of a form in a metric: of the `x` with `form(x, ·) == rhs`, the one smallest in `metric(x, x)`,
solved mode by mode against the metric with the modes of curvature below `rcond` times the
largest dropped, so a Gauss–Newton step leaves an unobservable direction alone (example
`estimation_epipolar`, its baseline's scale).
The eigenvectors come back as values of the slot kind. For vibration modes of a rigid body
they are twists, each one a rotation about a point
(example `rigid_body_modes`):

```rust,ignore
let kinetic: Scalar<(Point, Point), f64> = Point::slot() & inertia;     // forms from maps: pair with an open twist
let potential: Scalar<(Point, Point), f64> = Point::slot() & stiffness;
let (values, modes) = potential.eigh(kinetic);                           // modes: [Point; 3], twists
```

The stiffness and the inertia are *correlations*, maps from a kind to its complement (twists to
forques), and a correlation's eigenproblem is the same pencil without building the forms:
`stiffness.eigh_in(inertia)` solves `stiffness(x) = λ inertia(x)` through the regressive product
(the modes normalized to `inertia(x) & x = ±1`). A correlation also has outermorphisms, each side
multiplying by its own product: a polarity `c: Plane <- Point` carries the line through two
points to the meet of their planes, `c.outermorphism::<Line>().of(p & q) == c.of(p) ^ c.of(q)`,
and a map from vectors to antivectors carries a volume `a ^ b ^ c` to the join of the images
(numga's fresnel). `B` in `outermorphism::<B>()` names the kind of the inputs' products; the
images' kind follows. They are generated in algebras of up to five dimensions.

**Transposes name their pairing.** A plain transpose identifies a space with its dual by
coefficient index, which is right only for a Euclidean orthonormal basis. As in numga, a map
has two transposes, one per pairing:

* `m.adjugate()` goes through the regressive product `&`, without the metric: for
  `m: B <- A` it is the map between the complement kinds, `C(A) <- C(B)`, with
  `⟨m.adjugate().of(c), a⟩ == ⟨c, m.of(a)⟩`. Each pairing `⟨x, y⟩` of a kind with its
  complement is the scalar part of `&` with the extrinsic one of the two first, `(plane &
  point)₀` whichever of them is `x`: the order matters in an even dimension (PGA3D, VGA2D,
  STA), where exchanging a blade of odd grade with its complement changes the sign. Points and
  planes are complements, so a map on points has an adjugate on planes, and a map from points
  to planes (a correlation) has one of its own type, itself when its form `⟨m(x), y⟩` is
  symmetric. It exists in PGA and for singular maps: it is a transpose, not an inverse.
  Applied to an outermorphism it is the classical adjugate (the determinant times the inverse
  on the complementary grade); applied twice it is `m`, in every dimension; and a positive form
  pulls back to a positive one, a conductivity `σ` through a gradient `g` to the conductance
  `g.adjugate().of(σ.of(g))`.
* `m.adjoint()` goes through the scalar product: `B -> A`, with
  `m.adjoint().of(b).scalar_product(a) == b.scalar_product(m.of(a))`. It needs the metric to be
  non-degenerate on both kinds, so a PGA kind holding `e0` has none (no method): use the
  adjugate there. A unit versor's sandwich has its inverse sandwich as its adjoint.

Both exist where the kinds have the tables: the adjugate where the complement of each kind is
declared (the standard algebras declare the common ones as parts, §9), the adjoint where the
kind has a reciprocal frame. Field maps transpose cell by cell, `SparseMap::adjugate` and
`adjoint` (numga's connection Laplacian is `covariant.adjoint()` composed with the weighted
`covariant`). A central projection has no inverse, but an adjugate:

```rust
use gax::ApproxEq;
use gax::pga3d::{Plane, Point, Scalar};

let eye = Point::<(), f64>::xyz(0.0, 0.0, 5.0);
let screen = Plane::<(), f64>::with_normal(Point::direction(0.0, 0.0, 1.0), 0.0);
let projection: Point<(Point,), f64> = (eye & Point::slot()) ^ screen;
let on_planes: Plane<(Plane,), f64> = projection.adjugate();
let (l, p) = (Plane::new(1.0, 2.0, 0.5, -1.0), Point::xyz(0.3, -0.7, 2.0));
assert!((on_planes.of(l) & p).approx_eq(&(l & projection.of(p)), 1e-12));
// The same map as a pairing solve, for a pairing that is not one of the two:
let pairing: Scalar<(Plane, Point), f64> = Plane::slot() & Point::slot();
let solved: Plane<(Plane,), f64> = pairing.solve(Plane::slot() & projection);
assert!(solved.approx_eq(&on_planes, 1e-12));
```

**When a solve fails.** The plain methods do not check. A singular dense map's `inverse` and
`solve`, and a singular pairing's `solve`, return non-finite coefficients (NaN or infinities),
and a form's `eigh` returns NaN against a metric that is not positive definite. That keeps
them branch free, so they run unchanged on SIMD lanes and in
traced kernels. The field maps' `solve` and `solve_direct` panic instead, with the reason,
because a field is too large to inspect for NaN afterwards.

Each solve has a checked twin that returns an `Option`:

* `try_inverse()` and `try_solve(rhs)` on square maps;
* `try_solve(rhs)` on pairings;
* `try_solve(b)` (conjugate gradients) and `try_solve_direct(b)` (sparse LU) on field maps;
* `try_inverse()` on values (below).

The twin runs the same factorization and returns `None` if the map is singular or the result is
not finite. Singular means one test everywhere: a pivot of the LU factorization at most
`n ε max|aᵢⱼ|` in magnitude, with `n` the number of unknowns and `aᵢⱼ` the coefficients. That
is NumPy's `matrix_rank` tolerance, applied to the pivots instead of the singular values.
The sparse `factor` reports `Err(Singular)` only for a column with no nonzero pivot left, with
no relative tolerance, since shift-and-invert eigensolvers factor nearly singular maps on
purpose; `try_solve_direct` adds the finiteness test. Conjugate gradients fails when its residual
stays above `√ε`. On SIMD lanes, `None` means that some lane failed.

```rust
use gax::pga3d::{Plane, Point};

let eye = Point::<(), f64>::xyz(0.0, 0.0, 5.0);
let floor = Plane::<(), f64>::new(0.0, 0.0, 1.0, 0.0);
let projection: Point<(Point,), f64> = (eye & Point::slot()) ^ floor;
assert_eq!(projection.try_inverse(), None); // it sends the eye to zero
let p = Point::xyz(1.0, 2.0, 3.0);
assert_eq!(projection.try_solve(projection.of(p)), None); // the ray from the eye shares the shadow
```

Values have closed-form methods where their type allows them:

* `inverse`;
* `normalized`;
* `norm`, and `antinorm`, which measures an intrinsic value through its dual (§17);
* `exp` for bivectors, returning `Unit` versors;
* `log` on `Unit` versors;
* `sqrt`: on versors the principal root `normalize(1 + R)`, returning a `Unit`; on a scalar
  kind the number's square root (NaN below zero).

A method is generated only for the kinds with the structure it needs. `inverse` has a general
form for the other kinds (CSTA's `Even`, every `Multivector`). In CGA3D and CSTA it is LU in
the algebra's matrix representation (CSTA is the 8 × 8 real matrices, CGA3D the 4 × 4 complex
ones), accurate to the condition of the value (ADR-061). In the other standard algebras it is
Shirokov's method, the inverse as a polynomial in `x` from the scalar parts of its powers,
refined by a Newton step (ADR-037). A kind none of whose values is invertible, such as a
degenerate pseudoscalar, has no `inverse()`. An algebra of your own takes the matrices with
the statement `matrix inverse;` in its declaration: the kinds without a closed form then
invert by LU, ten to sixty times faster in CGA3D and CSTA than by Shirokov's method. It needs
a metric with no null direction other than null pairs (`eo · ei = ±1`) and basis vectors of
square `±1`; elsewhere the statement changes nothing.

A value's `inverse()` does not check either, and its twin `try_inverse()` (also a method of
`gax::Inverse`) returns `None` where there is none to working precision. The closed form
`~x (x ~x)⁻¹` divides by the Study number `N = x ~x`, so the test is on `N`, scaled like the
LU test: `None` where `N` is at most `n ε ‖x‖²` in size (its own rounding, `n` the number of
coefficients and `‖x‖²` the sum of their squares), or where its norm `N conj(N)` cancels to at
most `n ε |N|²` (a zero divisor such as `1 + E` with `E² = 1`). The general inverse has no
Study number; its twin tests the residual `x x⁻¹ − 1` against `√ε`. Like a map's test, this one
is relative: a plane whose coefficients are all `10⁻¹⁷` is a plane, while one whose normal
rounding left at `10⁻¹⁷` next to an offset of 1 is the plane at infinity.

```rust
use gax::pga3d::Plane;

let wall = Plane::<(), f64>::new(1.0, 0.0, 0.0, -2.0);
assert_eq!(wall.try_inverse(), Some(wall.inverse()));
let horizon = Plane::<(), f64>::new(1e-17, 0.0, 0.0, 1.0);
assert!(horizon.inverse().e1() > 1e16); // finite, and meaningless
assert_eq!(horizon.try_inverse(), None);
```

The maps above couple the coefficients of one value. A map that couples the values at many
sites, such as the beads of a string or the vertices of a mesh, is a *field map*: `gax::field`
stores it sparsely, as typed cells from site to site, and solves the whole coupled system at once.
When the number of sites is fixed, `gax::sites` makes the field a kind, `Sites<K, N>`, and a field
map an ordinary map whose slot takes exactly `N` sites. See [fields.md](fields.md).

## 7. Performance: three tiers, and batching

1. **Every product is straight-line code**, generated per pair of kinds. There are no loops over
   tables and no multiplications by structural zeros: IEEE rules forbid removing `0 * x`, so zeros must
   never reach the arithmetic. The same code serves values (scalar arithmetic) and maps (loops over
   the slots).
2. **Sandwiches and the value methods are simplified symbolically** when the algebra is generated.
   The generator uses common subexpressions, the unit condition and shared reciprocals, and verifies
   every simplification exactly.
3. **Your own functions can be fused at build time** (next section).

For throughput, use SIMD lanes as coefficients. With the `wide` feature, `Point<(), f32x8>` is
eight points in struct-of-arrays form, and every kernel runs on all eight at once. Transforming
1024 points this way is 2.2 times faster than a glam `Affine3A` loop. Single transforms in
array-of-structs form are slower than glam's hand-tuned SIMD; [performance.md](performance.md) says
where and why.

The `batch` feature does the same without choosing an instruction set at compile time.
`m.transform_slice(&points, &mut out)` and `m.transform_soa(&soa, &mut out)` run on the best
SIMD level the CPU has, detected at run time, and so do your own generic functions (`batch::map`)
and traced kernels (`name_batch`). See [batch.md](batch.md).

## 8. Build-time tracing

`gax` can run your generic function on *symbolic* coefficients at build time, simplify the result,
and emit a fused function. This pays off when the function has constants, such as a fixed plane or a
point with weight 1, and for chains of operations. The fused kernel is never slower than the
original: the tracer compares against the original's operation count and keeps the cheaper.

1. Put the kernels in their own file, generic over the coefficient type:

   ```rust,ignore
   // src/kernels.rs
   use gax::pga3d::{Motor, Plane, Point};
   use gax::{Real, Slots, Unit};

   pub fn shadow_on_floor<S: Slots, T: Real>(m: Unit<Motor<(), T>>, light: Point<(), T>, p: Point<S, T>) -> Point<S, T> {
       let floor = Plane::new(T::zero(), T::zero(), T::one(), T::zero());
       (light & (m >> p)) ^ floor
   }
   ```

2. Trace them in `build.rs` (add `gax` with feature `trace` under `[build-dependencies]`):

   ```rust,ignore
   #[path = "src/kernels.rs"]
   mod kernels;
   use gax::pga3d::{Motor, Point};
   use gax::trace::{Sym, Tracer};
   use gax::Unit;

   fn main() {
       let mut t = Tracer::new();
       t.kernel("shadow_on_floor_fused", |m: Unit<Motor<(), Sym>>, l: Point<(), Sym>, p: Point<(), Sym>| {
           kernels::shadow_on_floor(m, l, p)
       });
       t.write_out_dir("fused.rs");
       println!("cargo:rerun-if-changed=src/kernels.rs");
   }
   ```

3. Include the result:

   ```rust,ignore
   // src/lib.rs
   pub mod kernels;
   include!(concat!(env!("OUT_DIR"), "/fused.rs"));
   ```

The fused function is `shadow_on_floor_fused<T: Real>(m, light, p)`, with the same argument types.
In this example it takes 31 mul and 21 add, where the generic code takes 46 and 32.

* **Unit conditions.** `Unit` arguments bring their unit condition into the simplification.
* **Constants fold.** Whatever does not depend on the inputs is computed at trace time, calls
  included: a motor built from a constant angle inside a kernel (`Motor::rotation(c, π/2)`)
  costs no `sqrt`, `sin` or `cos` at run time, only the products of applying it. Small exact
  values stay exact; others become named constants.
* **Branches.** `T::select_lt` is data flow, not a branch: it becomes a `select` in the kernel
  (and folds when both compared values are constants). Traced code must not otherwise branch
  on coefficient values. Iterative solvers (`all_lt`) run at trace time on constants, so the
  `inverse()` of a fixed matrix folds to its constants, but they cannot be traced on inputs.

`examples/traced` in the repository is a complete crate.

## 9. Your own algebra

```rust,ignore
gax::algebra! {
    algebra stap "Spacetime algebra with a projective dimension, R(3,1,1).";
    basis ep = 0, e0 = 1, e1 = -1, e2 = -1, e3 = -1;
    kind Scalar = [1];
    versor Vector = [ep, e0, e1, e2, e3];
    kind Bivector = [ep0, ep1, ep2, ep3, e01, e02, e03, e12, e31, e23];
}
```

* **The basis.** Basis vectors are `e` plus one character, given with their squares. `metric eo ei = -1;`
  sets an off-diagonal entry, for null bases. `basis;` with no vectors declares Cl(0,0), the
  real numbers.
* **Kinds.** A `kind` lists its blades in the order and orientation you want (`e31` is `−e13`).
  `versor` also generates fused sandwiches with that kind as the versor, onto every kind in
  which the sandwich lands: what it computes decides, so a blade that the product tables
  allow and that cancels needs no kind to hold it. A `part` is a kind
  that the operations of the other kinds never take as their result type, so declaring one
  changes no existing type (PGA2D's translators log to a `Point`, though their support also
  fits the `Direction` part). The operations of parts do land in a part where they close: a
  motor moves a `Direction` to a `Direction`, two `OriginPlane`s meet in a `Spin`, a part's
  reverse and dual are parts (operations whose operands are all parts or scalars choose among
  the parts too). A part and a kind holding it add into the kind, `point + direction` is a
  `Point`. A `slot` is a part that takes part in no product or sandwich (it costs no product
  tables): casts, constructors, slots, maps and forms on it, binding, its unary operations and
  its sums with the kinds holding it; its products go through such a kind
  (`Spin::from(tilt) ^ plane`). The scalar kind adds into every kind holding the scalar too,
  `Scalar::new(1.0) - even` with no cast. `Scalar` and a full `Multivector` are added if you
  leave them out; `no Multivector;` leaves the full kind out (an algebra of 8 or 9 dimensions
  whose products close in its declared kinds compiles faster without it), and then an
  operation whose result no declared kind holds is not generated. Above 9 dimensions no full
  kind is added, and the declaration must say `no Multivector;` (see "Size" below).
* **Angles.** In an algebra whose metric is positive semidefinite (Euclidean, or degenerate as
  PGA), every vector kind has `a.angle_between(b)`, `atan2(‖a ∧ b‖, a · b)` in `[0, π]` (in PGA
  the angle between the normals of two planes or lines).
* **Parts in the standard algebras.** STA has the slots `ScreenSlice` (`e1, e2`, the slices
  `x` and `y`) and its complement `Screen` (`e234, e314`, the directions `X` and `Y`), numga's
  camera screen across `z`: a camera's frame is a `Trivector <- Screen`
  (`intrinsic::Trivector::<(Screen,)>::from_images([right, up])`). PGA2D and PGA3D have `Direction`, the ideal points
  (`point.cast::<Direction>()` drops the weight, `Direction::slot()` is a map that takes only
  directions), and their complements, PGA3D's `OriginPlane` (`e1, e2, e3`) and PGA2D's
  `OriginLine` (`e1, e2`), so that a stretch of directions has its adjugate on planes through
  the origin. PGA3D splits its lines into `Spin` (`e23, e31, e12`: rotations about the origin)
  and `Moment` (`e01, e02, e03`: couples and angular momenta, intrinsic), complements of each
  other; a map on directions extends to moments by `∨`
  (`stretch.outermorphism::<Moment>()`), one on origin planes to spins by `∧`. STAP has the
  same split of its events and hyperplanes, `Direction` and `OriginHyperplane` (a clock's
  readout); VGA3D has `Horizontal` (`e1, e2`, for z up) and its complement `Tilt`
  (`e23, e31`), and `Paravector` (`1 + r`, the Pauli algebra's states). PGA3D's slots `Tilt`
  (`e23, e31`, the axes of heel and trim for z up) and `TiltMoment` (`e01, e02`, the couples
  that tilt) are complements of each other: a form on spins narrows to tilts by
  `k.of(Tilt::slot()).at::<1>().of(Tilt::slot())`, a 2 × 2 form with its own `eigh`. STA's `Phasor`
  (`a + b e1234`, a complex number commuting with the even subalgebra) is a full kind instead:
  phasors multiply, invert and sandwich to phasors, the pseudoscalar's `exp` lands in one, and
  so does the anticommutator of two bivectors (a field's invariants, `F∘F = E² − B² + 2 E·B I`).
* **Build time.** The macro runs the generator at compile time. Add `[profile.dev.build-override]`
  and `[profile.release.build-override]` with `opt-level = 3` to your `Cargo.toml` (both
  profiles build proc macros unoptimized by default), or large algebras expand slowly.
* **Size.** Up to 32 dimensions, limited by what you declare (ADR-060): a product of two kinds
  may have up to 262 144 terms, the full product of a 9D algebra, and a declaration that asks
  for more is a compile error naming the kinds. From 7D on the dense kinds are large (a 9D even
  versor has 256 coefficients): sandwiches are plain `(v x) ~v` rather than simplified, the
  largest products are loops over tables, and compiling takes 30 to 60 s and 2.5 to 4.5 GB
  (ADR-034). The full even kind of a 6D to 9D algebra has its `log`, and its bivector its
  `exp`, in closed form ([log6d.md](log6d.md)).
* **Dense products in matrices.** With the statement `matrix products;` the geometric
  products of dense kinds go through the algebra's matrix representation where that is
  faster, from about 256 terms: a 9D even product takes 1.2 µs instead of 41, a 6D one 44 ns
  instead of 306 (ADR-062). The price is in the rounding: every coefficient of the result is
  then a sum over the whole matrix, so one that the table of terms leaves exactly zero comes
  out as rounding noise ([numerics.md](numerics.md)). It needs the metric that
  `matrix inverse;` needs (section 6), and no standard algebra declares it.
* **Fewer multiplications for dear coefficients** (an experiment). With the statement
  `schemes;` the product of a kind that is the quaternions or the dual quaternions (a rotor
  of 3D, a motor of PGA3D, under any names and order of blades) takes 8 multiplications
  instead of 16, or 24 instead of 48, for the coefficient types whose multiplication costs
  several additions: `Complex<f64>`, jets of jets, `Fp`. For those it is 1.1 to 1.8 times
  faster. `f32`, `f64`, their lanes and `Dual<f64, N>` keep the table of terms, bit for bit:
  for them the scheme is slower. The price is in the rounding: the results of a scheme are
  differences of larger numbers, with error bounds 12 to 14 times the table's
  ([numerics.md](numerics.md)). No standard algebra declares it (ADR-065).
* **Above 9 dimensions** declare the grades you compute with, and `no Multivector;`:

  ```rust,ignore
  gax::algebra! {
      algebra r100 "Euclidean 10D: so(10) and its vectors.";
      basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1, e9 = 1, ea = 1;
      no Multivector;
      kind Scalar = [1];
      versor Vector = [e1, e2, e3, e4, e5, e6, e7, e8, e9, ea];
      kind Bivector = [e12, e13, e23, /* … the 45 planes */];
  }
  ```

  The bivectors are so(10) under `a.commutator(b)` and act on vectors by the same product;
  wedges, contractions, complements (declare the kinds of `n − 1` and `n − 2` factors for
  them) and the unit vectors' reflections `u >> x` work as in small algebras. Such an algebra
  generates in a second and compiles in seconds, up to 16D in the tests (R(10,0), Cl(9,1) on
  a null basis, Cl(10,1), Cl(11,3), R(16,0): so(16)'s bracket takes 1 µs). What is not
  there is anything dense: a rotor of ten dimensions is an even multivector of 512
  coefficients, with no `exp` of a bivector or sandwich by a rotor generated for it. For
  those, the even subalgebra of an algebra is the whole algebra of one dimension less,
  Cl⁰(p,q) ≅ Cl(p,q−1) (or Cl(q,p−1)): with `eₐ` one of the basis vectors, the products
  `f_x = e_x eₐ` generate it, each squaring to `−e_x² eₐ²`. For R(10,0) that is Cl(0,9), nine
  dimensions, which has its dense kinds with their products, `exp` and `log`: a plane
  `e_x e_y` is `−f_x f_y`, a plane `e_x eₐ` is `f_x`, so so(10) is the vectors and bivectors
  of Cl(0,9) under the commutator and a rotor of R(10,0) is a multivector there (the port of
  numga's particle charges works this way, `quantum_particle_charges`; the test `r100.rs`
  checks the two against each other).
* **Outermorphisms, up to a size.** A kind holding every vector (or every antivector) gets
  `t.outermorphism::<B>()` to each kind `B` holding every blade of one grade, whose matrix is
  derived as minors: for blades of `k` factors in `n` dimensions, `C(n, k)²` minors of `k!`
  terms. It is generated up to 16 384 terms: every extension up to 6 dimensions; in 7, those to
  2, 3 and 7 factors (bivectors, trivectors and the determinant, for a map on vectors); in 8
  and 9, to 2. Larger ones are left out (the 4-vectors of an 8D algebra, 117 600 terms, take
  gigabytes to compile; ADR-034). Build such a map from its images instead: the image of a
  basis blade `e_a ∧ e_b ∧ …` of `B` is `t.of(e_a) ^ t.of(e_b) ^ …`, cast to `B`, and
  `B::<(B,), f64>::from_images` takes them in `B`'s layout order.
* **Shaders.** With gax's `wgsl` feature, the algebra also has WGSL modules, `WGSL_MODULE` and
  `WGSL_MODULE_F16`, and kernels traced over its kinds link against them (section 11).

## 10. Laws you can rely on

Every rule below is proved exactly for every standard algebra, on symbolic coefficients
([laws.md](laws.md) has the full list and how).

* **Filling and composing don't depend on the order you do them in.** `f.of(g.of(h))` is
  `f.of(g).of(h)`. Binding slot 0 and then slot 1 gives the same as binding slot 1 first
  (`at::<1>`). `K::slot()` is the identity.
* **Casts are projections by blade.** `x.cast::<K>()` keeps exactly the blades `x` shares with
  `K`, with their orientations converted. From a kind into one that holds all its blades and back
  is the identity, and binding such a value is binding its embedding. `x.grade::<G>()` is `x` with
  its other grades zeroed.
* **Maps are linear.** `f.of(x + y) == f.of(x) + f.of(y)`, and scalars pull through.
* **Operations work the same on maps and values.** Combining two maps and then filling them is
  the same as filling them and then combining: `(f ^ g).of(x).of(y) == f.of(x) ^ g.of(y)`.
* **Versor chains fold.** `a >> (b >> x) == (a * b) >> x`, and the matrix of `a * b` is the
  composition of the two matrices.
* **Versors respect products, up to a known scale.** `(m >> a) * (m >> b)` equals
  `m >> (a * b)` times `‖m‖²` (the scalar part of `m ~m`). For a `Unit` versor that factor is 1.
  [law-factors.md](law-factors.md) has the factor for every versor and product.
* **Versors respect every product, the join included.** The factor is `‖m‖²` for every versor
  and product, because `>>` takes its sign from the orientation (§5): the join of reflected
  points is the reflected join, a reflected momentum `p & v` keeps its energy, and the side test
  `plane & point` survives a mirror. This is Dorst's rule (*Projective duality encodes
  complementary orientations in geometric algebras*, 2024, §6.3 and §8), checked in
  `tests/reflections.rs`.
* **Moving a map** (its input and its output) by a versor is `(m >> f).of(m << K::slot())`,
  which is how you would move an inertia tensor with a body. For a `Unit` versor it satisfies
  `moved.of(m >> x) == m >> f.of(x)`.
* **`fill` is the diagonal.** `form.fill(x)` binds `x` into every slot of its kind, so it is a
  quadratic (or higher) form in `x`.

## 11. On the GPU

gax ships a WGSL module per algebra (feature `wgsl`) and matching Rust types (feature
`bytemuck`). A motor on the GPU is the same 8 numbers as on the CPU, in `ceil(N/4)` `vec4`s. The
shader functions are printed from the same verified programs as the Rust kernels:

```rust,ignore
use gax::pga3d::{Line, MotorGpu, Point};

let m = Line::<(), f32>::new(0.1, 0.2, 0.3, 1.0, 0.0, 0.0).exp();
let gpu: MotorGpu = m.into(); // 32 bytes, bytemuck::Pod
let matrix: gax::GpuMat<4> = (m >> Point::slot()).into(); // a WGSL mat4x4, applied as M * x
```

```wgsl
import gax::pga3d::{Motor, Point, unit_motor_sandwich_point};

fn place(m: Motor, p: Point) -> Point {
    return unit_motor_sandwich_point(m, p);
}
```

Register `gax::wgsl::PGA3D.source` under its path, `gax::pga3d`, with your WESL resolver, or
prepend it to a plain WGSL shader. Traced kernels get a WGSL form too, with
`Tracer::wgsl(true)`: the same kernel then runs on the CPU and the GPU.

See [shaders.md](shaders.md) for the list of functions, the layout, how everything is tested,
and GPU numerics. `examples/wgpu` puts it together: instanced motors and a traced particle
kernel, with plain wgpu.

## 12. Between algebras

The algebras are related, and gax converts between them with `From` wherever one algebra is a
part of another. Each conversion is an algebra homomorphism: it sends every basis vector to a
vector of the same square, so it keeps every product, `φ(a b) = φ(a) φ(b)`, and with it
sandwiches, and where vectors go to vectors (all but `vga3d` to `sta`) inner products and meets.
The generator proves this exactly for every pair of kinds. Joins and duals are not kept: they use the complement, which depends on the dimension (two 2D
points join to a line, their vertical lines in space to a number). A 2D problem stated with 3D
joins is solved in 3D, on the lifted values.

| from | to | what it is |
|---|---|---|
| `vga2d` | `vga3d`, `pga2d`, `cga2d` | the plane in space; vectors as lines through the origin; the Euclidean part of CGA |
| `vga3d` | `pga3d`, `cga3d` | vectors as planes through the origin, rotors as rotations about it |
| `pga2d` | `pga3d` | the `xy` plane in space: lines as vertical planes, points as vertical lines |
| `pga2d`, `pga3d` | `cga2d`, `cga3d` | plane-based PGA in CGA (`e0` to `-ei`): planes to dual planes, motors to motors |
| `pga3d` | `stap` | space in spacetime |
| `cga2d`, `cga3d` | `cga3d`, `csta` | the plane in space; space in spacetime |
| `vga3d` | `sta` | the spacetime split for the observer `e4`: vectors as relative vectors `eₖ e4` |
| `sta` | `stap`, `csta` | spacetime as the hyperplanes through the origin event: Lorentz rotors as the motors that keep it |
| `sta2d` | `sta` | the plane's spacetime as STA's `e1, e2, e4`: fields, rotors and events keep their blades |

A conversion keeps the meaning that the homomorphism gives: a 2D point is the vertical line
through it, because that is what the product structure says. A unit versor converts with
`widen()`, where the conversion keeps `x ~x = 1`:

```rust
use gax::{ApproxEq, Unit, pga2d, pga3d};

let m2 = pga2d::Motor::<(), f64>::rotation(pga2d::Point::xy(1.0, 0.0), 0.5);
let m3: Unit<pga3d::Motor<(), f64>> = m2.widen(); // a turn about the vertical line through (1, 0)
let p = pga2d::Point::xy(0.0, 2.0);
// Move, then convert; or convert, then move: the same vertical line, a join (intrinsic) as the
// point is.
let a: pga3d::intrinsic::Line<(), f64> = (m2 >> p).into();
let b = m3 >> pga3d::intrinsic::Line::from(p);
assert!(a.approx_eq(&b, 1e-12));
```

The impls are generic over slots, so a map converts too, and `pga3d::intrinsic::Line::from(pga2d::Point::slot())`
is the conversion itself as a map. Maps may also go between algebras of your choice:
`from_images` builds one from the images of its input's basis blades. A projection that drops
`z`, from PGA3D points to PGA2D points, composed with a motion of space, is one matrix:

```rust
use gax::{ApproxEq, pga2d, pga3d};

let drop_z = pga2d::Point::<(pga3d::Point,), f64>::from_images([
    pga2d::Point::new(1.0, 0.0, 0.0), // e032 (x) to x
    pga2d::Point::new(0.0, 1.0, 0.0), // e013 (y) to y
    pga2d::Point::new(0.0, 0.0, 0.0), // e021 (z) to nothing
    pga2d::Point::new(0.0, 0.0, 1.0), // e123 (the weight) to the weight
]);
let m = pga3d::Motor::<(), f64>::translation(pga3d::Point::direction(1.0, 2.0, 3.0));
let view: pga2d::Point<(pga3d::Point,), f64> = drop_z.of(m >> pga3d::Point::slot());
let seen = view.of(pga3d::Point::xyz(0.5, 0.5, 9.0));
assert!(seen.approx_eq(&pga2d::Point::xy(1.5, 2.5), 1e-12));
```

What is not a homomorphism is spelled out as a function: a Euclidean point as a CGA round
point (`cga3d::Vector::up`, which is quadratic) and back (`down`).

### Inclusions: joins and pairings carry over

The second way between algebras is numga's `from_subalgebra`, the inclusion by generator names
(ADR-057). Where one algebra holds another's generators by name, with the same metric (`pga2d`'s
`e0, e1, e2` in `pga3d`, `vga2d`'s `e1, e2` in STA), a value's place follows from its orientation:
an extrinsic value keeps its blades, an intrinsic one keeps its complement. So a point of the
plane, intrinsic, is the point of space at `z = 0`, and its joins and pairings carry over, which
the homomorphism's vertical lines do not:

```rust
use gax::{ApproxEq, pga2d, pga3d};

let (p, q) = (pga2d::Point::xy(1.0, 2.0), pga2d::Point::xy(-0.5, 0.25));
let p3: pga3d::Point = p.include(); // the point (1, 2, 0)
assert!(p3.approx_eq(&pga3d::Point::xyz(1.0, 2.0, 0.0), 1e-15));
// The line through two points of the plane is the line of space through them.
let line = pga3d::intrinsic::Line::from_subalgebra(p & q);
assert!(line.approx_eq(&(p3 & q.include::<pga3d::Point>()), 1e-15));
// A line of the plane (extrinsic) is the vertical plane with its equation.
let l = pga2d::Line::new(0.6, -0.8, 0.5);
let plane: pga3d::Plane = l.include();
assert!(((l & p).s() - (plane & p3).s()).abs() < 1e-15);
// A map: the inclusion itself, and a motion of the plane landing in space.
let lift = pga3d::Point::from_subalgebra(pga2d::Point::slot());
let m = pga2d::Motor::rotation(pga2d::Point::xy(1.0, 0.0), 0.5);
let moved = pga3d::Point::from_subalgebra(m >> pga2d::Point::slot());
let m3 = pga3d::Motor::from_subalgebra(m.into_inner());
assert!(moved.of(q).approx_eq(&(m3 >> lift.of(q)), 1e-15));
```

The result's type names the target kind: the smallest kind holding the image, parts included
(a VGA3D vector is a PGA3D `OriginPlane`, an intrinsic VGA3D bivector, numga's point of space,
a `Direction`). What carries over, proved by the generator for every pair of kinds (laws.md K):
every product of extrinsic values but the join, so the meet; an extrinsic value's `*`, `^`, `&`
and `⌋` with an intrinsic value on its right, so `plane & point` (with the point on the left
the sign may change, as `point & plane` does from the plane to space, which is one reason to
write the plane first); the join of intrinsic values; every versor's `>>`; `dual` of extrinsic
and `undual` of intrinsic values. A map's output is carried and its slots kept. On extrinsic
values an inclusion agrees with the homomorphism where one is declared on the same names (a
motor of the plane is the motor of space either way); on intrinsic values they differ, and the
inclusion is the one for incidence. The 25 inclusions: `vga2d` in every other algebra, `vga3d`
in `pga3d`, `sta`, `stap`, `cga3d`, `csta`; `pga2d` in `pga3d`, `stap`; `pga3d` in `stap`;
`sta2d` in `sta`, `stap`, `csta`; `sta` in `stap`, `csta`; `cga2d` in `cga3d`, `csta`; `cga3d` in
`csta`.

An algebra of your own (section 9) holds a standard one by a statement of its declaration:
`subalgebra vga3d;` where its generators have the standard algebra's names (`e1, e2, e3`), and
`subalgebra vga3d as [ex, ey, ez];` where they have others, listed in the standard algebra's
order. The macro then writes the same inclusions into the declared kinds, by the same rule and
after the same proofs, and refuses a statement whose generators are not this algebra's, have
other inner products here, or are not orthogonal to its other generators. `gax` needs the
standard algebra's feature.

```rust
# #[cfg(all(feature = "macros", feature = "vga3d"))] {
use gax::{ApproxEq, vga3d};

gax::algebra! {
    algebra sphere "The algebra of the unit sphere, R(3,1).";
    basis ex = 1, ey = 1, ez = 1, ew = -1;
    subalgebra vga3d as [ex, ey, ez];
    versor Vector = [ex, ey, ez, ew];
    kind Bivector = [eyz, ezx, exy, exw, eyw, ezw];
}

let (v, w) = (vga3d::Vector::new(1.0, -2.0, 0.5), vga3d::Vector::new(0.0, 1.0, 3.0));
let image: sphere::Vector = v.include(); // no `w`
assert_eq!(image, sphere::Vector::new(1.0, -2.0, 0.5, 0.0));
// The plane of two vectors of space is the plane of their images.
let plane: sphere::Bivector = (v ^ w).include();
assert!(plane.approx_eq(&(image ^ w.include::<sphere::Vector>()), 1e-15));
# }
```

A Euclidean vector as a position is the inclusion followed by the dual, and has names of its
own: `pga3d::Point::from_vector(v)` is the point of weight one at the tip of the `vga3d` vector `v` (the
dual of `e0` plus `v`'s `OriginPlane`), `Point::along(v)` the direction along it, and back
`p.to_vector()` divides the weight out and `p.ideal_vector()` reads the ideal part; the same
between `pga2d` and `vga2d`. The orientation flips, as a dual's does: a vector gives a position.

## 13. Generic over the kind

The functions of section 2 are generic over the slots. They can be generic over the kind as
well: every product is a trait (`Vee` for `&`, `Wedge` for `^`, `Dot`, `Gp`, `Transform`, …)
whose output kind is a table entry, so a function can take any operand the expression accepts
and let the tables give the result. A shadow is a join with the light and a
meet with the ground, for points and lines alike:

```rust
use gax::pga3d::{Line, Plane, Point, intrinsic};
use gax::{Intrinsic, Vee, Wedge};

fn shadow<X>(light: Point<(), f64>, ground: Plane<(), f64>, x: X)
    -> <<Point<(), f64> as Vee<X>>::Output as Wedge<Plane<(), f64>>>::Output
where
    Point<(), f64>: Vee<X>,
    <Point<(), f64> as Vee<X>>::Output: Wedge<Plane<(), f64>>,
{
    light.vee(x).wedge(ground)
}

let (light, ground) = (Point::xyz(0.0, 0.0, 10.0), Plane::with_normal(Point::direction(0.0, 0.0, 1.0), 0.0));
let pole = Point::xyz(1.0, 0.0, 0.0) & Point::xyz(1.0, 0.0, 5.0);
let p: Point<(), f64> = shadow(light, ground, Point::xyz(1.0, 2.0, 5.0)); // a point's: a point
// The pole is a join, so intrinsic, and so is its shadow; the map takes intrinsic lines.
let l: intrinsic::Line<(), f64> = shadow(light, ground, pole);           // a line's: a line
let on_lines = shadow(light, ground, intrinsic::Line::<(), f64>::slot()); // and maps, still
assert_eq!(on_lines.of(pole), l);
assert_eq!(p.to_euclidean(), [2.0, 4.0, 0.0]);
```

`X` covers the kind and the slots at once. The `where` clause retraces the expression, since a
generic signature states what its body needs; this pays where one formula serves several kinds,
and where the kinds are fixed, concrete types read better.

This is also how a narrower operand gives a narrower result: evaluate the expression on it.
Binding it into a map already built keeps the map's output kind, since a map's type does not
record which of its coefficients are structurally zero.

Generic over the *algebra* is the next step: one function for the plane and for space, or for
rotations in any dimension. `gax::motions::Motions` names the kinds that play each role in
rigid motion, a marker type per algebra: rigid motions in `Pga2d`, `Pga3d`, `Cga2d` and
`Cga3d`, rotations in `Vga2d` and `Vga3d`, the Lorentz group in `Sta` and the Poincaré group in
`Stap` and `Csta` (a spacetime's motions, with an indefinite metric). The roles are the `Motor`
(a unit even versor), its Lie algebra the `Twist`, their dual the `Forque`, the `Point`, and
the maps `Inertia`, `Mobility` and `TwistMap`. Each algebra module names the roles as types
too, `Twist`, `Forque`, `Even` and `Odd` (`vga3d::Twist` is the `Bivector`, `vga3d::Forque` the
intrinsic `Vector`, `pga3d::Even` the `Motor`). The operations come with them, as operators on
the associated types (composition, `>>` and `<<`, `+`, `-`, scaling, `.of`) which a generic
function uses without writing a bound, and as the trait's functions (`exp`, `log`,
`commutator`, `pair`, `point_inertia`, `mobility`, `point`, …). `Linear` gives `zero()`:

```rust
use gax::motions::{Linear, Motions, Pga2d, Pga3d};
use gax::Of;

/// Kinetic energy of unit point masses moving with `rate`, in any algebra.
fn energy<G: Motions<f64>>(points: &[G::Coords], rate: G::Twist) -> f64 {
    let mut inertia = G::Inertia::zero();
    for c in points {
        inertia += G::point_inertia(G::point(*c));
    }
    G::pair(inertia.of(rate), rate) * 0.5
}

let spin2 = gax::pga2d::Twist::<(), f64>::from_coeffs([0.0, 0.0, 1.0]); // a turn about the origin
let spin3 = gax::pga3d::Line::<(), f64>::new(0.0, 0.0, 1.0, 0.0, 0.0, 0.0); // about z
let e2 = energy::<Pga2d>(&[[1.0, 0.0], [0.0, 2.0]], spin2);
let e3 = energy::<Pga3d>(&[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], spin3);
assert!((e2 - e3).abs() < 1e-12);
```

In the conformal algebras a translation carries a forque into parts that pair with no twist
(a CGA3D forque is a trivector up to those), so their mobility inverts the inertia on the
forques proper. One law holds for every implementation, and `tests/motions.rs` checks it: an
inertia pairs a twist `b` to the same multiple of `⟨v, v⟩` (the metric's, `v` the points'
velocities under `exp(t b)`), twice the kinetic energy. An algebra declared with
`gax::algebra!` joins in with `gax::motions!`, which implements the trait from the module's
kinds (`commutative struct` where rotations commute, and an optional `mobility`). The numga
examples' Lie-group steppers are written once this way (`shared/mechanics_lie.rs`), and the
tennis racket runs them on VGA2D and VGA3D and on its own VGA4D and VGA5D.

Smaller roles have a trait of their own. `gax::IdealNorm` is the length of a direction (a
point at infinity: a velocity, an offset) in both PGAs, so code on directions is written once
for the plane and for space: `ideal_norm()` and `ideal_norm_squared()`, `with_ideal_norm(len)`
and `clamp_ideal_norm(max)`, branch free (a zero direction stays zero):

```rust
use gax::{IdealNorm, pga2d, pga3d};

/// An inverse-square pull along the offset `d` to its source, with a softened core.
fn pull<D: IdealNorm<Coef = f64>>(d: D, strength: f64, soft: f64) -> D {
    let r2 = d.ideal_norm_squared() + soft;
    d.gp(strength / (r2 * r2.sqrt()))
}
let flat = pull(pga2d::Point::direction(3.0, 4.0), 125.0, 0.0);
let deep = pull(pga3d::Point::direction(0.0, 3.0, 4.0), 125.0, 0.0);
assert_eq!(flat, pga2d::Point::direction(3.0, 4.0));
assert_eq!(deep.ideal_norm(), 5.0);
```

## 14. Mass properties

`pga3d::Moments` and `pga2d::Moments` compute the size, the centre of mass and the inertia of a
solid from its boundary mesh (of a region from its boundary polygon), after De Keninck, Roelfs,
Dorst and Eelbode, *Clean up your Mesh!* (2025). A triangle is a join of three points, and the
body's moments are one form on planes, `M(P, Q) = ∫ (P & x)(Q & x) dV`, summed exactly over
the cones from an apex to the boundary triangles:

```rust
use gax::mesh::Mesh;
use gax::pga3d::{Moments, Point};

// A unit cube as twelve outward-facing triangles.
let v = (0..8).map(|i| Point::<(), f64>::xyz(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2 & 1)));
let faces = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
             [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]];
let cube = Mesh::new(v.collect(), &faces).unwrap();
let m = Moments::of_mesh(&cube); // or Moments::of_faces(&vertices, &faces) from slices
assert!((m.volume() - 1.0).abs() < 1e-12);
let (inertia, frame) = m.inertia(1.0); // a PrincipalInertia, and the motor to its axes
# let _ = (inertia, frame);
```

Because the moments are one extensor, those of parts add (`+`), and `motor >> m` moves them
with the body by composing the form's slots, with no new sum over the mesh. A mesh cut by a plane
needs no cap: put the apex on the plane (`Moments::of_triangles(triangles_below, apex)`), as for
the remaining fuel in a tank. In 2D, `Moments::of_polygon` gives the area, the centroid and the
polar moment; the asteroids example uses it to break rocks into the pieces of their outlines,
with momentum conserved.

The inertia comes back as a `PrincipalInertia`: the map `Line <- Line` from twists to momenta in
the body's principal frame, stored as four numbers (the mass and three moments) rather than 36.
It is a map like the dense ones. It applies, solves and inverts by its four numbers, binds into
dense maps and forms, and composes either way round; every other operation goes through its
dense form, `to_dense()`. Code written against `gax::SquareLinearMap` takes either
representation and uses the fast path where there is one (ADR-044):

```rust
use gax::pga3d::{Forque, Line, PrincipalInertia};
use gax::{ApproxEq, SquareLinearMap};

/// The twist a momentum gives the body, for any representation of its inertia: from momenta
/// (intrinsic lines, `Forque`) to twists (extrinsic, `Line`).
fn twist<I: SquareLinearMap<Kind = Forque, Input = Line, Coef = f64>>(i: I, f: Forque<(), f64>) -> Line<(), f64> {
    i.solve(f)
}

let body = PrincipalInertia::new(2.0, [0.5, 0.75, 1.0]);
let f = Forque::from_coeffs([1.0, 0.0, -1.0, 0.5, 0.25, 2.0]);
let fast = twist(body, f); // four reciprocals and six products
let dense = twist(body.to_dense(), f); // LU on the 6 × 6
assert!(fast.abs_diff_eq(&dense, 1e-15));

// It binds into dense maps and forms as they are, with no `to_dense()`:
let energy = Line::slot() & body.of(Line::slot()); // the kinetic energy form, Scalar <- (Line, Line)
assert!((energy.of(fast).of(fast).s() - (fast & body.of(fast)).s()).abs() < 1e-15);
```

Products take its dense form: `Line::slot() & body` does not compile, and
`Line::slot() & body.to_dense()` does. A general inertia, about axes that are not principal, is
a dense `Line<(Line,)>`, and that is the type `motions::Motions::Inertia` keeps.

## 15. Derivatives

The coefficients of a gax value can carry derivatives along with their values
(forward-mode automatic differentiation). Every product, sandwich, map, solver, `exp` and `log`
runs on such coefficients unchanged, so the derivative of a whole geometric computation comes
out exact to rounding, in one pass.

The derivative with respect to a gax value is itself an extensor, as in numga:

* `gax::jet::jacobian(f, x)` of `f: A -> B` returns `f(x)` and the map `B <- (A,)`. Binding a
  small step gives the first-order change: `f(x + dx) ≈ f(x) + df.of(dx)`. A function that
  returns a map `B <- (S,)` gets `A`'s slot after its own: `B <- (S, A)`.
* `gradient(f, x)` of a scalar function returns the linear form `Scalar <- (A,)`, not an element
  of `A`: it sends a step to the change of `f`.
* `hessian(f, x)` returns the value, the gradient and the second derivative, the symmetric form
  `Scalar <- (A, A)`.

They are ordinary maps and forms, so `of`, `solve`, `lstsq` and `eigh` apply to them. A
Newton step is `x - hessian.solve(gradient)`. Here it recovers a rigid motion from where it
took three points, iterating on the motion's twist `b` (the motion is `exp(b)`):

```rust
use gax::jet::hessian;
use gax::pga3d::{Line, Point};
use gax::{ApproxEq, Real};

/// The squared distances from the moved points to their targets, summed: two points of weight
/// one differ by a direction, and its ideal norm is their distance. It is generic over the
/// coefficient type, so the same function gives the value, the gradient and the Hessian.
fn misfit<T: Real>(b: Line<(), T>, pairs: &[(Point<(), f64>, Point<(), f64>)]) -> T {
    let (m, c) = (b.exp(), T::from_f64);
    pairs.iter().fold(T::zero(), |sum, (p, q)| {
        sum + ((m >> p.map_coefs(c)) - q.map_coefs(c)).ideal_norm_squared()
    })
}

let truth = Line::<(), f64>::new(0.1, -0.2, 0.3, 0.5, 0.0, -0.4);
let pairs = [Point::xyz(0.0, 0.0, 0.0), Point::xyz(1.0, 0.0, 0.0), Point::xyz(0.0, 2.0, 0.0)]
    .map(|p| (p, truth.exp() >> p));

let mut b = Line::<(), f64>::zero();
for _ in 0..8 {
    // gradient: Scalar <- Line; curvature: Scalar <- (Line, Line)
    let (_, gradient, curvature) = hessian(|b| misfit(b, &pairs), b);
    b = b - curvature.solve(gradient); // the Newton step, a twist
}
assert!(b.approx_eq(&truth, 1e-12));
```

On a quadratic energy one Newton step lands on the minimizer. The value `f` sees has jets as its
coefficients (`gax::jet::Jet<T, A>`: a value and one derivative per coefficient of `A`). For the
Hessian they are jets of jets. A function written over `T: Real` accepts both; constants enter
with `map_coefs(T::from_f64)`.

For derivatives along loose parameters rather than a gax value, `Dual<T, N>` carries `N` of them,
and `derivative`, `gradient_array` and `jacobian_array` set them up:

```rust
use gax::jet::{Dual, gradient_array};
use gax::pga3d::{Motor, Point};

type D = Dual<f64, 2>;
let c = D::constant;
// The squared distance from a moved point to a target, and its gradient in the motion's
// parameters: an angle about z, and a shift along x.
let (d2, grad) = gradient_array(
    |[a, tx]: [D; 2]| {
        let m = Motor::translation(Point::direction(tx, c(0.0), c(0.0)))
            * Motor::rotation_about(Point::direction(c(0.0), c(0.0), c(1.0)), a);
        let moved = m >> Point::xyz(c(1.0), c(0.0), c(0.0));
        (moved - Point::xyz(c(1.0), c(1.0), c(0.0))).ideal_norm_squared()
    },
    [0.0, 0.0],
);
assert!((d2 - 1.0).abs() < 1e-12 && (grad[0] + 2.0).abs() < 1e-12 && grad[1].abs() < 1e-12);
```

Branch-free code differentiates the branch it selects (one-sided at a switch). A derivative that
is exactly zero stays zero through a function that is singular at the value (`√x` at `0` inside
`cos √x`, as a rotation's closed form computes its angle), so `exp` of a zero bivector has the
right derivative where plain forward mode gives `NaN`. Jets over SIMD lanes differentiate a batch
at once; over `gax::fp::Fp` the derivatives of polynomial kernels are exact. The cost is about
`1 + N` times the arithmetic for `N` directions, and `(1 + N)²` for the Hessian (49 numbers per
coefficient for a twist).

**Derivatives as elements.** The gradient is a form because turning it into an element of `A`
takes the metric. Where the metric allows it, `gax::calculus` does that: `nabla` is the
derivative with respect to a multivector, `∂_X F = Σ e^J ∂_J F` (for a vector the `∇` of geometric
calculus), with `divergence`, `curl` and `laplacian` beside it. A kind holding PGA's null `e0`
has no such derivative. See [calculus.md](calculus.md).

### Many inputs

Forward mode carries one more number per coefficient for every input, so the gradient of a
function of `n` inputs costs about `n` times the function, and its Hessian `n²` times. Two
tools take the `n` out (ADR-067 and ADR-068; timings in performance.md, "Derivatives of many
inputs").

**A sum of local terms.** An energy of springs, triangles or hinges reads a few sites per term.
`gax::field::gradient_of_sum` evaluates each term on jets along its own sites and adds the
results into one field of forms, so the cost no longer depends on the size of the field.
`hessian_of_sum` returns the second derivative as a sparse map with a block for every pair of
sites that share a term, and `jacobian_of_terms` the sparse Jacobian of a field of residuals.
The terms are lists of site numbers; the function gets the term's number and its sites' values:

```rust
use gax::Real;
use gax::field::{Field, gradient_of_sum, hessian_of_sum};
use gax::pga3d::Point;

/// A spring of rest length 1 between two beads, and the weight of the first.
fn link<T: Real>([a, b]: [Point<(), T>; 2]) -> T {
    let stretch = (a & b).norm() - T::one();
    stretch * stretch * T::from_f64(50.0) + a.to_euclidean()[2]
}

let beads: Field<Point> = Field::from_fn(100, |i| Point::xyz(1.1 * i as f64, 0.0, 0.0));
let links: Vec<[usize; 2]> = (0..99).map(|i| [i, i + 1]).collect();

// force: a field of forms `Scalar <- Point`; stiffness: a sparse map of `Scalar <- (Point, Point)`
let (energy, force) = gradient_of_sum(&links, |_, ends| link(ends), &beads);
let (same, _, stiffness) = hessian_of_sum(&links, |_, ends| link(ends), &beads);
assert!(energy == same && force.len() == 100);
assert_eq!(stiffness.couplings_len(), 100 + 2 * 99); // each bead with itself and its neighbours
```

For a chain of springs the assembled gradient takes 10 to 15 times the energy at every length,
where the forward `field::gradient_forward` takes 178 times the assembled one at 512 beads. A term of more than
`HESSIAN_TERM_MAX` (12) directions takes its Hessian with `hessian_of_sum_by_columns`. The
terms may be given in bands and the bands summed, on threads of the caller's choosing.

**Anything else of many inputs: a tape.** `gax::tape` is reverse mode. Its coefficient type
`Var<T>` records every operation as it runs, and one sweep back over the record gives the
derivative with respect to all inputs at once, for a small multiple of the function's cost
whatever their number. The functions mirror the jets':

```rust
use gax::pga3d::{Line, Point};
use gax::{ApproxEq, Real, jet, tape};

fn misfit<T: Real>(b: Line<(), T>, pairs: &[(Point<(), f64>, Point<(), f64>)]) -> T {
    let (m, c) = (b.exp(), T::from_f64);
    pairs.iter().fold(T::zero(), |sum, (p, q)| {
        sum + ((m >> p.map_coefs(c)) - q.map_coefs(c)).ideal_norm_squared()
    })
}

let truth = Line::<(), f64>::new(0.1, -0.2, 0.3, 0.5, 0.0, -0.4);
let pairs = [Point::xyz(0.0, 0.0, 0.0), Point::xyz(1.0, 0.0, 0.0), Point::xyz(0.0, 2.0, 0.0)]
    .map(|p| (p, truth.exp() >> p));
let b = Line::<(), f64>::new(0.0, 0.1, 0.0, 0.2, 0.0, 0.0);

let (value, gradient) = tape::gradient(|b| misfit(b, &pairs), b); // Scalar <- Line
let (same, forward) = jet::gradient(|b| misfit(b, &pairs), b);
assert!((value - same).abs() < 1e-12);
assert!(gradient.approx_eq(&forward, 1e-12));
```

`tape::jacobian` and `tape::pullback` are for functions with more than one output, and
`tape::hvp` gives a Hessian applied to a step (forward over reverse: `Var<Dual<T, 1>>`), which
is what a Newton–Krylov or a trust-region method needs.

**A function of a whole field** is the case of many inputs, so there the plain names are the
tape's (ADR-072): `gax::field::gradient(f, &x)` records `f` once and sweeps back,
`field::hvp(f, &x, &v)` applies the Hessian to a field of steps, and `field::hessian(f, &x)`
builds it, one such sweep per coefficient of the field, as a sparse map that is symmetric to
the last bit. `f` is the same generic function as for jets:

```rust
use gax::field::{self, Field};
use gax::pga3d::Point;
use gax::{ApproxEq, Real};

/// Every pair of beads repels: a coupled function, not a sum over neighbours.
fn repulsion<T: Real>(x: &Field<Point<(), T>>) -> T {
    let mut sum = T::zero();
    for (i, a) in x.iter().enumerate() {
        for b in x.sites()[..i].iter() {
            sum = sum + (a - *b).ideal_norm_squared().recip();
        }
    }
    sum
}

let x: Field<Point> = Field::from_fn(20, |i| Point::xyz(i as f64, (i * i % 7) as f64, 0.0));
let (energy, force) = field::gradient(repulsion, &x); // one recording, one sweep
let (same, forward) = field::gradient_forward(repulsion, &x); // twenty evaluations on jets
assert!((energy - same).abs() < 1e-12);
assert!(force.iter().zip(forward.iter()).all(|(a, b)| a.approx_eq(&b, 1e-12)));
let (_, _, curvature) = field::hessian(repulsion, &x);
assert_eq!(curvature.couplings_len(), 20 * 20);
```

`field::gradient_forward` and `field::hessian_forward` are the same derivatives on jets, one
evaluation per site and per pair of sites: for a field of a few sites (fewer than about eight
for the gradient, a dozen for the Hessian), for coefficient types without a tape (SIMD lanes,
complex numbers), and inside another derivative on the tape. On the energy of a lattice of 19
dipoles through its dense solve (38 inputs), the gradient takes 0.22 ms on the tape and 2.7 ms
forward, the Hessian 11 ms and 79 ms.

A direct solve inside the function (a map's `solve`, `SparseMap::solve_direct`, the `solve` of
a factorization kept from `factor`) is one call on the tape and not its elimination: the
factorization runs on the numbers alone, and the sweep takes the solve's derivative by its
implicit rule, one more substitution through the transposed factors and a pass over the map's
cells (ADR-079). The function is written as before; the lattice's gradient took 0.36 ms with
the elimination recorded. Where the solve settles inner unknowns `p` of an energy `F(x, p)`
(the dipoles, at `∂F/∂p = 0`), the Hessian of the energy at that equilibrium is
`∂²F/∂x² − Jᵀ R⁻¹ J`, and `field::hessian_at_equilibrium(&held, &lu, residual, &x)` builds it
from the factorization `lu` that solved for `p`, the Hessian `held` with `p` fixed and the
residual `x ↦ ∂F/∂p`: 0.63 ms on the lattice, where the tape's columns factor 38 times.

Which to take:

* a handful of inputs (a twist, a motor, a point): jets. At the six inputs above forward mode
  is some ten times faster than the tape (11.6 for a camera's misfit), because a jet's arithmetic vectorizes and the tape's
  goes through memory.
* a sum of local terms, of any size: `gradient_of_sum` and `hessian_of_sum`.
* a coupled function of more than about thirty inputs (a solve, a long chain or a loop inside):
  the tape, which for a field is `field::gradient` and `field::hessian`.

The tape is per thread and per coefficient type (`f32`, `f64`, `Strict` of them, `Fp`, and
`Dual` of those), allocated on first use and kept. It is limited in bytes
(`tape::set_capacity`, 256 MiB by default, 32 bytes per operation in `f64` and 8 more during
the sweep): a function that overruns it panics with the size it reached, or returns
`Err(TapeFull)` from the `try_` functions. A `Var` is only valid inside the call that recorded
it; kept beyond it, its next use panics. Over `Fp` the tape's derivatives of polynomial kernels
are exact and equal the jets' (law T). A recorded number is never equal to a constant, even
where its value is: code that skips exact zeros (a sparse factorization) keeps it, as it keeps
a jet with a zero value and a derivative.

### Minimizing

`gax::minimize::Lbfgs` is a limited-memory BFGS (ADR-069). It takes the function with its
gradient, as any of the functions above returns them, and keeps the two kinds of thing apart:
the state and a step are values, the gradient is a form on steps. Turning a form into a step
takes a metric, and that is the third argument, the first guess of the inverse curvature: a
mass's or a stiffness's inverse where the problem has one, and `by_coefficients` (the unit
metric on the coefficients, which is what scipy's L-BFGS uses) where it has none.

```rust
use gax::minimize::{Lbfgs, Stop, by_coefficients};
use gax::pga3d::{Line, Point};
use gax::{ApproxEq, Real, tape};

fn misfit<T: Real>(b: Line<(), T>, pairs: &[(Point<(), f64>, Point<(), f64>)]) -> T {
    let (m, c) = (b.exp(), T::from_f64);
    pairs.iter().fold(T::zero(), |sum, (p, q)| {
        sum + ((m >> p.map_coefs(c)) - q.map_coefs(c)).ideal_norm_squared()
    })
}

let truth = Line::<(), f64>::new(0.1, -0.2, 0.3, 0.5, 0.0, -0.4);
let pairs = [Point::xyz(0.0, 0.0, 0.0), Point::xyz(1.0, 0.0, 0.0), Point::xyz(0.0, 2.0, 0.0)]
    .map(|p| (p, truth.exp() >> p));

let found = Lbfgs::within(200, 1e-14).minimize(
    |b: &Line| tape::gradient(|b| misfit(b, &pairs), *b), // the value and the form
    Line::zero(),
    by_coefficients,
);
assert!(found.state.approx_eq(&truth, 1e-6), "{:?}", found.stop);
assert!(found.stop != Stop::Iterations);
```

The state is a value of any kind or a `Field` of them; a state of several kinds implements
`minimize::Variable`. `Minimum::stop` says why it ended: the gradient below `gtol`, a decrease
below `ftol` (both scipy's rules), the iterations spent, a line search that found no decrease
(the gradient does not belong to the function), or a guess that is not positive. A step
whose curvature is not positive is taken and not remembered (`Minimum::skipped`).

## 16. Other math libraries

Engines and physics libraries speak quaternions and matrices. gax converts to and from plain
arrays, so it depends on none of them: quaternions are `[x, y, z, w]` (glam's `to_array`,
nalgebra's `coords`), translations `[x, y, z]`, and matrices column-major `[[T; 4]; 4]` (glam's
`from_cols_array_2d`, nalgebra's storage, WGSL's `mat4x4`):

```rust
use gax::ApproxEq;
use gax::pga3d::{Motor, Point, Rotor};

let h = std::f64::consts::FRAC_PI_4;
let q = [0.0, 0.0, h.sin(), h.cos()]; // a quarter turn about z
let m = Motor::from_rotation_translation(q, [1.0, 2.0, 3.0]); // rotate, then translate
assert!((m >> Point::xyz(1.0, 0.0, 0.0)).approx_eq(&Point::xyz(1.0, 3.0, 3.0), 1e-12));

let (q2, t) = m.to_rotation_translation(); // back (q up to its sign)
let cols = m.to_matrix(); // cols[3] is the translation
assert_eq!(cols[3][..3], t[..]);
let again = Motor::from_matrix(cols); // a rigid matrix back to a motor
let r = Rotor::from_quaternion(q2); // only the rotation
# let _ = (again, r);
```

With glam, `Motor::from_rotation_translation(quat.to_array(), t.to_array())` and
`Mat4::from_cols_array_2d(&m.to_matrix())`; with nalgebra, `UnitQuaternion` coordinates and
`Isometry3::to_homogeneous`. PGA2D has `Motor::to_matrix` and `Motor::from_matrix` for the
3×3 homogeneous matrices of the plane. The conventions are checked against glam and nalgebra
themselves (`crates/gax-bench/tests/interop.rs`).

## 17. Conventions and pitfalls

* **PGA layouts** follow the bivector.net cheat sheets:
  * a PGA3D point is `x e032 + y e013 + z e021 + w e123` (`Point::xyz`);
  * a plane is `a e1 + b e2 + c e3 + d e0`, meaning `ax + by + cz + d = 0`.
* **Signed distance:** `plane & point` is the signed distance of a unit point from a unit plane.
* **Directions and normals.** A plane's `normal()` points to the side where `plane & x` is
  positive; for a join `p & q & r` that is the side from which the points turn
  counterclockwise. A line's `direction()` is `q - p` for the join `p & q` of points of weight
  one, and `a × b` (of the normals) for the meet `a ^ b`; in PGA2D a line's normal points to the
  left of its direction. Rotations are right-handed about their axis (counterclockwise seen
  from where it points), counterclockwise in the plane.
* **The regressive product** is `J⁻¹(J a ∧ J b)`, with `J` the right complement. The join and
  the meet agree on the lines they share: the join of the origin and a point on `+x` is `+e23`,
  the meet of the planes `y = 0` and `z = 0`, and a positive rotation about it is right handed
  about `+x`. Its sign for some pairs differs from ganja.js, and in PGA3D it differs from numga
  by the orientation of the pseudoscalar (`e0123` here); see ADR-009 in the
  [design record](design.md).
* **Two duals.** `dual()` is the metric-free complement (it works in PGA, where the metric is
  degenerate); `hodge()` is `~x I` with the metric, numga's `dual`. In STA and other algebras
  with negative squares they differ in sign on some blades: physics written with the Hodge dual
  (Maxwell, constitutive relations) needs `hodge()`. In CGA's null basis they differ on more than
  signs: `dual()` pairs `eo` with `eo`, so a round point's quadvector (numga's dual of a point)
  is `Vector::up(x, y, z).hodge()`, and `dual()` gives a different round. numga's
  `dual_inverse` is `hodge_inverse()`, `~(x I⁻¹)` (in STA `-x.hodge()` on the even grades and
  `x.hodge()` on the odd ones); in a degenerate algebra it does not exist, as the Hodge dual
  drops the null blades.
  In a degenerate algebra numga's `dual` is not the product with the pseudoscalar: a blade
  that holds a null direction pairs with its dual to the square of its other directions
  (`w & w.dual() == 1`, `(y ^ w) & (y ^ w).dual() == y.dot(y)`). In PGA2D and PGA3D that is
  gax's `dual()`, coefficient for coefficient (`tests/numga_fixtures.rs`), and numga's
  `dual_inverse` there is `undual()`. In an algebra with null and negative generators (STAP,
  the spacetimes of the thermodynamics examples) it is `dual()` with a sign on the blades that
  hold the negative generator; the ports state those signs once, in their algebra's module.
* **numga's `dot` is `metric`, and its `antinorm` is `antinorm`.** numga's `a.dot(b)` of
  extrinsic operands is `⟨a ~b⟩₀`, the metric on every grade (positive on every blade of a
  Euclidean signature, zero between grades, `x.metric(x) == x.norm_squared()`): gax's
  `a.metric(b)`. gax's `a.dot(b)` is `a | b`, numga's `inner`, the grade `|r − s|` part of the
  product, negative on Euclidean bivectors (`e12 | e12 = −1`). On blades of one grade the metric
  is also `a & b.hodge()`, and on complementary grades `a ^ b == (a & b) I` (laws.md, law S).

  Of intrinsic operands numga's `dot` is the metric of their duals. In a non-degenerate algebra
  that is `(I ~I)` times `a.metric(b)`: the same number in a Euclidean algebra, the negative in
  STA. In PGA, where the Hodge dual drops the null blades, the dual is the complement, and
  the `dot` of two points is their `ideal_dot`. gax keeps the one `metric`, of the coefficients
  as they stand in either orientation, and has the other reading where numga's examples use it,
  for a size: `x.antinorm_squared()` is numga's `x.dot(x)`, the squared norm of `x` itself when
  it is extrinsic and of its dual when it is intrinsic, and `x.antinorm()` is numga's
  `antinorm`, with the root of the absolute value where numga's is NaN (a negative square). On
  PGA's points and directions it is `ideal_norm()` (§13), and it is defined on every kind
  (laws.md, law V):

  ```rust
  use gax::pga3d::{Plane, Point};

  // A point of weight 2 at (2, 3, 6): the norm is its weight, the antinorm its bulk.
  let p = Point::<(), f64>::new(4.0, 6.0, 12.0, 2.0);
  assert_eq!((p.norm(), p.antinorm(), p.ideal_norm()), (2.0, 14.0, 14.0));
  // A direction has no weight; its antinorm is its length.
  let d = Point::<(), f64>::direction(2.0, 3.0, 6.0);
  assert_eq!((d.norm(), d.antinorm()), (0.0, 7.0));
  // A plane is extrinsic, measured as it stands: its antinorm is its norm.
  let plane = Plane::<(), f64>::new(3.0, 0.0, 4.0, 9.0);
  assert_eq!((plane.norm(), plane.antinorm()), (5.0, 5.0));
  // The line through (0, 2, 0) along 3 x, a join: the norm is the length of its direction,
  // the antinorm the size of its moment about the origin.
  let line = Point::<(), f64>::xyz(0.0, 2.0, 0.0) & Point::xyz(3.0, 2.0, 0.0);
  assert_eq!((line.norm(), line.antinorm()), (3.0, 6.0));
  // The same line as a meet of planes is extrinsic, and its antinorm is its norm.
  let meet = Plane::<(), f64>::new(0.0, 1.0, 0.0, -2.0) ^ Plane::new(0.0, 0.0, 3.0, 0.0);
  assert_eq!((meet.norm(), meet.antinorm()), (3.0, 3.0));
  ```
* **Coming from numga.** Since numga 93c2ae3 (October 2026), its PGA3D has gax's basis: `w`
  first, the blades `wx wy wz wzy wxz wyx xyz wxyz` (gax's `e01 e02 e03 e032 e013 e021 e123
  e0123`). Joins, meets and `dual` agree in sign: the origin joined with a point on `+x` is
  `+yz`, and the dual of the origin is `−w` in both. Before that commit, numga ordered the basis
  `x y z w`, so `x∧y∧z∧w = −e0123`, and its PGA3D points, `&` and `dual` were the negatives of
  gax's. The ports written before the change note those signs where they arose; the fixtures
  of `tests/numga_fixtures.rs` are numga's at `6e6dbaa4` and agree without a sign. PGA2D always
  agreed.
  numga's STA is `x+y+z+t-` since f9ced1bf (October 2026), and so is gax's (ADR-055): `x y z t`
  are `e1 e2 e3 e4`, and the kinds keep numga's blades in numga's order (`yz zx xy xt yt zt` are
  `e23 e31 e12 e14 e24 e34`, `xyz yzt zxt xyt` are `e123 e234 e314 e124`, `xyzt` is `e1234`), so
  coefficients read the same in both. Before, both were `t+x-y-z-`; the ports written then were
  migrated, and their comments say where a sign or a reading changed (a timelike vector now
  squares to `−1`; with `σₖ = eₖ e4` and `I = e1234`, Maxwell's `∇F = J` holds for
  `F = E − I B`).
* **numga's axes and its CGA.** numga numbers the axes of a map: 0 is the output, 1 and 2 the
  first inputs, so its `trace(1, 2)` is gax's `trace_inputs()` and its `T.adjugate()` exchanges
  axis 0 with axis 1; gax calls them slots and names them by kind. numga's `CGA3D` is
  `x+y+z+w+e-`, a diagonal basis; gax's `cga3d` is the null basis `eo`, `ei`. A port that
  has to read numga's coefficients declares the diagonal algebra
  (`examples/numga/src/shared/quadrics_diagonal_cga.rs`); otherwise the kinds correspond and
  the coefficients do not.
* **numga's sub-kinds.** numga types any set of blades (`derive.nondegenerate`,
  `containing("w")`, `from_blades`). gax names the ones its ports use as parts (§9): numga's
  nondegenerate PGA3D vectors are `OriginPlane`, its bivectors `Spin`, its antibivectors
  containing `w` (couples, angular momenta) `Moment`; other subsets are a `cast` to the
  smallest kind holding them, or an `algebra!` of your own. numga's `adjugate` and `adjoint` are
  gax's, with the same pairings, the adjugate's and `trace(1, 2)`'s read with the extrinsic
  factor first as numga's are since its `4e5f35cc` (§6). Two names cross over in
  VGA3D, where numga reads vectors as planes and antivectors as directions and gax reads vectors
  as directions: numga's `Horizontal` (the horizontal directions `yz zx`, antivectors) is gax's
  `intrinsic::Tilt`, and numga's `Wavevector` (`x y`) is gax's `Horizontal`; the names follow
  each library's reading, and `Horizontal::hodge()` is the `Tilt` that numga's dual gives.
* **Clippy and the operators.** `clippy::eq_op` reads `a | a` and `b ^ b` as bitwise operations
  on equal operands; write `a.dot(a)`, `a.norm_squared()` or `b.wedge(b)`. And `>>` binds looser
  than `*` but clippy's `precedence` lint asks for parentheses in `a * b >> c`: write `(a * b) >> c`.
* **Orientation in messages.** A mismatch reads ``expected `Line<…, Extrinsic>`, found
  `Line<…, Intrinsic>` ``: a join where a turn was expected (§5); in a sum of a kind that has
  parts it reads ``cannot add `Line<…, Intrinsic>` to `Line<…>` ``, listing the parts it adds. `K::from(x)` converts into `K`'s
  default orientation; `x.cast::<K>()` and `x.into()` keep `x`'s. `K` names only the kind, so
  `let f: Forque = x.cast()` cannot infer it: name the kind (`x.cast::<Line>()`, intrinsic when
  `x` is), or relabel with `with_orientation()`.
* **An alias's defaults apply in types, not in paths.** `let id = State::slot();` through an
  alias `State<S = (), T = f64>` leaves `T` to inference (Rust applies a type alias's defaults in
  type position only, and a `let` with nothing to read `T` from fails); `<State>::slot()` and
  `<State>::zero()` name the type, defaults included, and so does an annotation
  (`let id: State<(State,)> = State::slot();`). Constructors with arguments (`State::new(1.0,
  …)`) infer `f64` from the literals.
* **`f32`.** The default coefficient type is `f64`, which float literals infer too; GPU and
  game code that wants `f32` names it (`Point<(), f32>`), and slot lists name kinds bare
  (`Point<(Point,), f32>` is an `f32` map on points).
* **Floating point.** See [numerics.md](numerics.md) for the details:
  * In `f32`, positions far from the origin lose accuracy (about 2 ulp of the distance, so
    `10⁻³` at `10⁴`). Use `f64` or a floating origin.
  * `log` of a motor with a negative scalar part is the long way round; negate it for the
    shortest motion.
  * Results can differ in the last bits between builds and between scalar and batch code. For
    the same bits everywhere (lockstep simulations, replays), use `gax::strict::Strict<f32>`
    coefficients for the parts that need them, `Strict::wrap(x)` and `Strict::unwrap(x)` at the
    boundary; the rest keeps plain `f32` with fused multiply-adds. The `deterministic` feature
    does the same for every `f32` and `f64` in the build.
* **Comparing values.** `approx_eq(&b, tol)` is relative to the larger of 1 and the largest
  coefficient, which suits results of any size; `abs_diff_eq(&b, tol)` is absolute, for a
  tolerance in the units of the coefficients (a pixel, a field strength), and
  `max_abs_diff(&b)` is the number both read. A NaN is never close.
* **Degenerate metrics.** In PGA the metric pairing `|` of lines ignores the moment part, so energy
  forms built with it are singular. Build them with the regressive pairing `&`, as the modes example
  does.
