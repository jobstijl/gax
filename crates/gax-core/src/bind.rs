//! Binding and composition: filling slots with values or with other maps.

use crate::cast::{Cast, SubKind};
use crate::coef::{AdjointKernel, Coef};
use crate::kind::{Extensor, Kind, Retype};
use crate::map::LinearMap;
use crate::slots::{Cat, SlotArr, Slots, SplitFirst};

/// Fill the first slot of an extensor.
///
/// With `m` a map `C <- (B, Rest...)` and `x` of kind `B` with slots `Sx`, `m.of(x)` has
/// slots `Sx` followed by `Rest`: a value `x` fills the slot, and a map `x` is composed into
/// it, its own slots taking the slot's place.
///
/// `x` may also be of a smaller kind whose blades all lie in `B` (a [`SubKind`]): it is
/// embedded, as `x.cast::<B>()` would. Composing a map of the smaller kind narrows the slot.
///
/// ```
/// use gax::Intrinsic;
/// use gax::pga3d::{Flector, Motor, Point, Rotor, intrinsic};
/// // A point is intrinsic, and so is its product with a motor (ADR-051).
/// let act: intrinsic::Flector<(Motor,), f64> = Motor::slot() * Point::xyz(1.0, 2.0, 3.0);
/// let r = Rotor::<(), f64>::from_coeffs([0.9, 0.1, 0.2, 0.3]);
/// assert_eq!(act.of(r), act.of(r.cast::<Motor>())); // a rotor fills a motor slot
/// let on_rotors: intrinsic::Flector<(Rotor,), f64> = act.of(Rotor::slot()); // the slot narrowed
/// assert_eq!(on_rotors.of(r), act.of(r));
/// ```
///
/// ```
/// use gax::Intrinsic;
/// use gax::pga3d::{Line, Point, intrinsic};
/// let q: Point<(), f64> = Point::xyz(0.0, 0.0, 1.0);
/// // Joins of points are intrinsic lines (ADR-051).
/// let lines_through_q: intrinsic::Line<(Point,), f64> = q & Point::slot();   // a map
/// let p = Point::xyz(1.0, 2.0, 3.0);
/// assert_eq!(lines_through_q.of(p), q & p);                       // fill the slot
/// let moved: intrinsic::Line<(Point,), f64> = lines_through_q.of(Point::slot().gp(2.0)); // compose
/// assert_eq!(moved.of(p), q & p.gp(2.0));
/// ```
#[diagnostic::on_unimplemented(
    message = "cannot fill the first slot of `{Self}` with `{X}`",
    note = "the argument's kind must be the slot's kind or a kind whose blades all lie in it (move another slot to the front with `.at::<I>()`)"
)]
/// ```
/// use gax::Of;
/// use gax::ApproxEq;
/// use gax::pga3d::{Motor, Point};
/// let m = Motor::<(), f64>::rotation_about(Point::direction(0.0, 0.0, 1.0), 0.4);
/// // The motor's action as a map with an open `Point` slot, filled later.
/// let map = m >> Point::slot();
/// let p = Point::xyz(1.0, 2.0, 3.0);
/// assert!(map.of(p).approx_eq(&(m >> p), 1e-12));
/// ```
pub trait Of<X> {
    /// The result type.
    type Output;
    /// Fill the first slot with `x`.
    fn of(self, x: X) -> Self::Output;
}

/// Result slots of binding `X` into the first slot of `M`.
pub type OfSlots<M, X> = Cat<<X as LinearMap>::Slots, <<M as Extensor>::Slots as SplitFirst>::Tail>;

impl<M, X> Of<X> for M
where
    M: Extensor,
    M::Slots: SplitFirst,
    X: LinearMap<Coef = M::Coef>,
    X::Kind: SubKind<<M::Slots as SplitFirst>::Head>,
{
    type Output = Retype<M, OfSlots<M, X>, M::Coef>;

    #[inline(always)]
    fn of(self, x: X) -> Self::Output {
        // A structured `x` (ADR-044) binds through its dense form; for a dense `x` this is a copy.
        let x = x.to_dense();
        // `Σᵢ xs[i] ⊗ col[i]` per output coefficient, `xs` in the slot's layout.
        macro_rules! contract {
            ($xc:expr) => {{
                let xc = $xc;
                // `adjoint kernels;`: on a coefficient type that records calls (a tape's),
                // one call per pair of slot entries, with a generated adjoint (ADR-070).
                let recorded = if const {
                    <M::Coef as Coef>::RECORDS_CALLS && <M::Kind as Kind>::APPLIES_AS_CALLS
                } {
                    recorded_of::<M, X::Slots>(&self, xc.as_ref())
                } else {
                    None
                };
                recorded.unwrap_or_else(|| {
                    M::Kind::arr_map(self.coeffs(), |col| {
                        let col = <M::Slots as SplitFirst>::split(col);
                        let (c, xs) = (col.as_ref(), xc.as_ref());
                        let term = |i: usize| {
                            SlotArr::<X::Slots, M::Coef>(xs[i])
                                * SlotArr::<<M::Slots as SplitFirst>::Tail, M::Coef>(c[i])
                        };
                        (1..c.len()).fold(term(0), |acc, i| acc + term(i)).0
                    })
                })
            }};
        }
        let own = const {
            is_identity(
                <X::Kind as Cast<<M::Slots as SplitFirst>::Head>>::SHARED,
                <<M::Slots as SplitFirst>::Head as Kind>::N,
            )
        };
        let out = if own {
            contract!(x.coeffs())
        } else {
            // A sub-kind: placed in the slot's layout first (zeros on the slot's other blades).
            let embedded =
                crate::cast::cast::<crate::map::Dense<X>, <M::Slots as SplitFirst>::Head>(&x);
            contract!(embedded.coeffs())
        };
        <Self::Output as Extensor>::from_coeffs(out)
    }
}

/// The first slot of `m` filled with `xs` (in the slot's layout, with the slots `Sx`), each
/// pair of a slot entry of `xs` and one of `m`'s other slots as one recorded call of the
/// kernel the output kind has for a matrix on a vector ([`Kind::recorded_of`]): the result's
/// coefficients, or `None` where the kind has no kernel of that size.
#[inline(always)]
fn recorded_of<M, Sx>(
    m: &M,
    xs: &[Sx::Arr<M::Coef>],
) -> Option<<M::Kind as Kind>::Arr<<Cat<Sx, <M::Slots as SplitFirst>::Tail> as Slots>::Arr<M::Coef>>>
where
    M: Extensor,
    M::Slots: SplitFirst,
    Sx: Slots,
{
    type Head<M> = <<M as Extensor>::Slots as SplitFirst>::Head;
    type Tail<M> = <<M as Extensor>::Slots as SplitFirst>::Tail;
    let rest = <Tail<M> as Slots>::SIZE;
    let mut found = true;
    let calls = <Cat<Sx, Tail<M>> as Slots>::from_flat(
        &mut |k| {
            // The matrix of the entry `k % rest` of the other slots, and the vector of the
            // entry `k / rest` of `xs`.
            let rows = M::Kind::arr_map(m.coeffs(), |col| {
                let col = <M::Slots as SplitFirst>::split(col);
                <Head<M> as Kind>::arr_map(&col, |c| <Tail<M> as Slots>::get_flat(c, k % rest))
            });
            let x = <Head<M> as Kind>::arr_from_fn(|i| Sx::get_flat(&xs[i], k / rest));
            <M::Kind as Kind>::recorded_of::<Head<M>, M::Coef>(&rows, &x).unwrap_or_else(|| {
                found = false;
                M::Kind::arr_from_fn(|_| <M::Coef as Coef>::zero())
            })
        },
        0,
    );
    // Back to output-first coefficients.
    found.then(|| {
        M::Kind::arr_from_fn(|o| {
            <Cat<Sx, Tail<M>> as Slots>::map(&calls, &mut |r: &<M::Kind as Kind>::Arr<M::Coef>| {
                r.as_ref()[o]
            })
        })
    })
}

/// The rows `m` of a matrix and a vector `x` of the kind `H` as the inputs of the kernel `K`
/// (the rows in order, then `x`: `I = (O + 1) H::N`), and `K` on them as one recorded call:
/// what a generated [`Kind::recorded_of`] returns.
#[doc(hidden)]
#[inline(always)]
pub fn applied<K, H, T, const I: usize, const O: usize>(m: &[H::Arr<T>; O], x: &H::Arr<T>) -> [T; O]
where
    K: AdjointKernel<I, O>,
    H: Kind,
    T: Coef,
{
    let n = H::N;
    debug_assert_eq!(I, (O + 1) * n);
    let inputs: [T; I] = core::array::from_fn(|k| {
        if k < O * n {
            m[k / n].as_ref()[k % n]
        } else {
            x.as_ref()[k - O * n]
        }
    });
    T::recorded_call::<K, I, O>(&inputs)
}

/// Whether a [`Cast::SHARED`] table maps every blade of a kind with `n` blades to itself,
/// unflipped: a kind's own table (a sub-kind's can start the same way, with fewer blades).
const fn is_identity(shared: &[(usize, usize, bool)], n: usize) -> bool {
    if shared.len() != n {
        return false;
    }
    let mut k = 0;
    while k < shared.len() {
        let (i, j, flip) = shared[k];
        if i != k || j != k || flip {
            return false;
        }
        k += 1;
    }
    true
}
