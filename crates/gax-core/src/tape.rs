//! Reverse-mode automatic differentiation: a tape as a coefficient type (ADR-068).
//!
//! [`Var<V>`] is a number `V` that remembers how it was computed. It implements [`Coef`] and
//! [`Real`], so every generated product, sandwich, map, solver, `exp` and `log` runs on it
//! unchanged, and each operation is written on the tape of its thread. Read backwards, the
//! tape gives the derivative of one output with respect to every input at once: a gradient
//! costs a few evaluations of the function whatever the number of inputs, where the forward
//! jets of [`jet`](crate::jet) carry one derivative per input through every operation.
//!
//! The functions mirror the forward ones, with their call shapes and their result types:
//!
//! * [`gradient`]: of a scalar function of a value of kind `A`, the form `Scalar <- (A,)`
//!   ([`jet::gradient`](crate::jet::gradient));
//! * of a scalar function of a field, a field of forms: this is
//!   [`field::gradient`](crate::field::gradient), the gradient of a field being reverse
//!   mode by its plain name (ADR-072; [`field::hessian`](crate::field::hessian) and
//!   [`field::hvp`](crate::field::hvp) are on the tape as well);
//! * [`jacobian`]: of a function to values of kind `B`, the map `B <- (A,)`, one sweep of the
//!   tape per coefficient of `B`, and [`pullback`], one linear form on `B` carried back to a
//!   form on `A` in a single sweep;
//! * [`hvp`]: a Hessian applied to a step, forward over reverse (the tape records dual
//!   numbers);
//! * [`gradient_array`]: of a scalar function of `N` loose parameters.
//!
//! Which mode to take: forward jets win for a function of one small kind (up to about a
//! dozen inputs: a twist, a motor), an assembled sum
//! ([`field::gradient_of_sum`](crate::field::gradient_of_sum)) for local terms over a field,
//! and the tape for one output of many coupled inputs (docs/performance.md, "Derivatives of
//! many inputs").
//!
//! **One function, both modes.** A closure has one coefficient type, so each mode has its own
//! entry point, and the function is written once, generic over [`Real`], as for the jets:
//!
//! ```
//! use gax::pga3d::{Line, Point};
//! use gax::{jet, tape, Real};
//!
//! fn misfit<T: Real>(twist: Line<(), T>) -> T {
//!     let p = Point::xyz(1.0, 0.0, 0.0).map_coefs(T::from_f64);
//!     let target = Point::xyz(1.0, 1.0, 0.0).map_coefs(T::from_f64);
//!     (twist.exp() >> p).distance(target)
//! }
//! let at = Line::<(), f64>::new(0.1, 0.2, 0.3, 0.0, 0.1, 0.0);
//! let (value, slope) = tape::gradient(misfit, at); // one sweep back
//! let (same, forward) = jet::gradient(misfit, at); // six derivatives forward
//! assert_eq!(value, same);
//! assert!(slope.c[0].iter().zip(forward.c[0]).all(|(a, b)| (a - b).abs() < 1e-14));
//! ```
//!
//! **Values.** A tape of `f32`, `f64`, [`Strict`] of either, and the exact [`Fp`] (for
//! proofs by sampling, docs/laws.md, law T); and of [`Dual`] numbers of these in one
//! direction, which is how [`hvp`] gets second derivatives. Each has its own tape per thread
//! ([`Recorded`]). The value a [`Var`] computes is, bit for bit, the value a
//! [`Jet`](crate::jet::Jet) computes.
//!
//! **Special points.** The derivative of each function is the jets': `select_lt` passes the
//! chosen operand on (no entry is written), and where a function's derivative is infinite, an
//! adjoint that is exactly zero stays zero (`√x` at zero under `cos`), as a zero tangent does
//! in a jet. The two differ only where one meets `0 · ∞` and the other does not
//! (docs/numerics.md, "Reverse mode").
//!
//! **Nesting and threads.** A [`Var`] is tied to the call that made it and to its thread: it
//! is neither `Send` nor `Sync`, so a function that spreads its work over threads does not
//! compile on tape values, and a value kept past its call panics when it is next used. A
//! tape derivative inside another on the same value type panics as well (the inner one would
//! lose the outer derivatives silently); second derivatives are [`hvp`], or jets inside the
//! tape (`Dual<Var<f64>, 1>`), or the tape inside jets.
//!
//! ```compile_fail
//! fn spread<T: Send>(_: T) {}
//! spread(gax::tape::Var::<f64>::from(1.0)); // tape values stay on their thread
//! ```
//!
//! **Memory.** Every recorded operation takes one entry (32 bytes in `f64`, 20 in `f32`) and,
//! while a sweep runs, one number. A tape has a capacity in bytes ([`set_capacity`],
//! [`DEFAULT_CAPACITY`] at first); a function that records more makes [`try_gradient`]
//! return [`TapeFull`] and [`gradient`] panic with the capacity named, and uses no more
//! memory than that. The allocation is kept between calls ([`release`] frees it).
//!
//! **Direct solves.** A direct solve is one call on the tape, not its elimination (ADR-079):
//! a map's `solve` and `try_solve`, [`SparseMap::solve_direct`](crate::field::SparseMap::solve_direct),
//! and the `solve` of a factorization kept from
//! [`SparseMap::factor`](crate::field::SparseMap::factor) or from a block map's. The
//! factorization runs on the numbers alone, and each solution is recorded as a function of
//! its right-hand side and of the map's entries: for the solution's adjoint `w`, one
//! substitution through the transposed factors, `λ = A⁻ᵀ w`, which is the right-hand side's
//! adjoint, and `−λᵢ xⱼ` on the entry at row `i` and column `j`, one pass over the map's
//! cells. The value has the bits it has without the rule, and the derivative is the
//! elimination's own within the solver's rounding (docs/numerics.md, "Reverse mode"). The
//! factors are kept beside the entries and count in the capacity. The Hessian of an energy
//! whose inner unknowns such a solve has settled is
//! [`field::hessian_at_equilibrium`](crate::field::hessian_at_equilibrium).

extern crate std;

use crate::coef::{AdjointKernel, Coef, Kept, Real, Rule, Shared};
use crate::field::Field;
use crate::fp::Fp;
use crate::jet::{Dual, IntoScalar};
use crate::kind::{Extensor, Kind, Retype};
use crate::strict::Strict;
use core::cell::{Cell, RefCell};
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};
use std::vec::Vec;

/// The capacity of a thread's tape until [`set_capacity`] changes it: 256 MiB, 6.7 million
/// operations in `f64`.
pub const DEFAULT_CAPACITY: usize = 1 << 28;

/// In place of a third operand: the entry is a function of its first operand whose
/// derivative `da` may be infinite, applied by `Slot::chain`.
const GUARDED: u32 = u32::MAX;

/// In place of a third operand: the entry stands for a whole call of a generated kernel
/// (ADR-070). Its first operand is the call's number and its second the first of the
/// call's outputs, which are the entries just before it.
const CALL: u32 = u32::MAX - 1;

/// In place of a third operand: the entry stands for a call of a rule (ADR-079: a direct
/// solve). Its first operand is the rule call's number and its second the first of its
/// outputs, which are the entries just before it. The smallest of the three markers.
const RULE: u32 = u32::MAX - 2;

/// In place of a block's number: the rule's call shares none.
const NO_BLOCK: u32 = u32::MAX;

std::thread_local! {
    /// Whether the direct solves record their rules on this thread ([`set_rules`]).
    static RULES: Cell<bool> = const { Cell::new(true) };
}

/// A rule's pullback as an entry keeps it: `pull(shared, own, the outputs' adjoints, the
/// inputs' adjoints to fill)` ([`Rule::pull`] at the tape's numbers).
type Pull<V> = fn(Kept<'_, V>, Kept<'_, V>, &[V], &mut [V]);

/// The storage behind [`Recorded`]. The module is private, so no other crate can name the
/// trait that reaches a thread's tape: its entries are written through a raw pointer.
mod slot {
    use super::{Coef, DEFAULT_CAPACITY, Kept, RULE, Vec};

    /// One recorded operation: up to three operands, the result's derivative along the first
    /// two, and one along the third (the summand of a multiply-add). An operand that is a
    /// constant is written as the entry's own number: what a sweep adds there is never read
    /// (an entry is read before its operands are written), and no two entries wait on one
    /// shared place.
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct Node<V> {
        pub da: V,
        pub db: V,
        pub a: u32,
        pub b: u32,
        /// The third operand, or `GUARDED`, or `CALL`.
        pub c: u32,
    }

    /// What recording an operation reads of its thread's tape: where the entries go and how
    /// many fit. Open only inside a call, and kept in step with the [`Tape`] by its owner.
    #[derive(Clone, Copy)]
    pub struct Frame<V> {
        /// The tape's buffer, initialized up to [`Slot::len`] and allocated for `room`
        /// entries at least; not read while `room` is 0.
        pub base: *mut Node<V>,
        pub room: u32,
        /// Which call the entries belong to: a value of another is stale.
        pub generation: u32,
    }

    impl<V> Frame<V> {
        /// No call in progress: every recording takes the slow path, which refuses it.
        pub const fn closed(generation: u32) -> Self {
            Frame {
                base: core::ptr::null_mut(),
                room: 0,
                generation,
            }
        }
    }

    /// A call of a generated kernel recorded as one entry: how to pull the outputs' adjoints
    /// back, and where its inputs' values and numbers are in the tape's side lists.
    #[derive(Clone, Copy)]
    pub struct Call<V> {
        /// `pull(values, operands, first output, adjoints)`.
        pub pull: fn(&[V], &[u32], usize, &mut [V]),
        pub at: usize,
        pub inputs: usize,
    }

    /// What a rule keeps in the tape's side lists (ADR-079): `kept` numbers from `values` on,
    /// and from `operands` on the entry numbers of `inputs` inputs and then `integers`
    /// integers.
    #[derive(Clone, Copy)]
    pub struct Block {
        pub values: usize,
        pub kept: usize,
        pub operands: usize,
        pub inputs: usize,
        pub integers: usize,
        /// Whether one of its inputs is a recorded number.
        pub recorded: bool,
    }

    impl Block {
        /// The entry numbers of its inputs (0 for a constant).
        pub fn inputs(self, operands: &[u32]) -> &[u32] {
            &operands[self.operands..self.operands + self.inputs]
        }

        /// What it keeps for a pullback.
        pub fn kept<'a, V>(self, values: &'a [V], operands: &'a [u32]) -> Kept<'a, V> {
            let integers = self.operands + self.inputs;
            Kept {
                values: &values[self.values..self.values + self.kept],
                integers: &operands[integers..integers + self.integers],
            }
        }
    }

    /// A call of a rule recorded as one entry: its pullback, its own block, the block it
    /// shares with other calls (or `NO_BLOCK`), and how many outputs it has.
    #[derive(Clone, Copy)]
    pub struct RuleCall<V> {
        /// `pull(shared, own, the outputs' adjoints, the inputs' adjoints to fill)`.
        pub pull: super::Pull<V>,
        pub own: u32,
        pub shared: u32,
        pub outputs: u32,
    }

    /// The tape of one value type on one thread: the operations of the call in progress.
    pub struct Tape<V> {
        /// Entry 0 is never read; then the inputs, then the operations. While a call records,
        /// the entries are written through its [`Frame`] and counted by [`Slot::len`]; the
        /// vector's own length follows only in [`Tape::sync`].
        pub nodes: Vec<Node<V>>,
        pub adjoints: Vec<V>,
        /// The recorded calls of kernels, with the values and the numbers of their inputs.
        pub calls: Vec<Call<V>>,
        pub values: Vec<V>,
        pub operands: Vec<u32>,
        /// The recorded calls of rules and the blocks they keep, in the same side lists.
        pub rules: Vec<RuleCall<V>>,
        pub blocks: Vec<Block>,
        /// Where a rule's pullback writes its inputs' adjoints, kept between sweeps.
        pub scratch: Vec<V>,
        /// The bytes of the side lists in the last call.
        pub last_side: usize,
        pub generation: u32,
        pub active: bool,
        pub full: bool,
        pub capacity: usize,
        pub last: usize,
    }

    impl<V: Slot> Tape<V> {
        pub const fn new() -> Self {
            Tape {
                nodes: Vec::new(),
                adjoints: Vec::new(),
                calls: Vec::new(),
                values: Vec::new(),
                operands: Vec::new(),
                rules: Vec::new(),
                blocks: Vec::new(),
                scratch: Vec::new(),
                last_side: 0,
                generation: 1,
                active: false,
                full: false,
                capacity: DEFAULT_CAPACITY,
                last: 0,
            }
        }

        /// The bytes one operation takes: its entry, and its number during a sweep.
        pub const PER_OPERATION: usize = size_of::<Node<V>>() + size_of::<V>();

        /// The bytes of the recorded calls' side lists.
        pub fn side(&self) -> usize {
            self.calls.len() * size_of::<Call<V>>()
                + self.values.len() * size_of::<V>()
                + self.operands.len() * size_of::<u32>()
                + self.rules.len() * size_of::<RuleCall<V>>()
                + self.blocks.len() * size_of::<Block>()
        }

        /// Empty the side lists: no call of a kernel or of a rule is recorded.
        pub fn clear_side(&mut self) {
            self.calls.clear();
            self.values.clear();
            self.operands.clear();
            self.rules.clear();
            self.blocks.clear();
        }

        /// The most entries the capacity allows, beside the calls recorded so far.
        pub fn most(&self) -> usize {
            (self.capacity.saturating_sub(self.side()) / Self::PER_OPERATION).min(RULE as usize - 1)
        }

        /// Take the entries recorded through the frame into the vector's length.
        pub fn sync(&mut self) {
            let len = V::len() as usize;
            debug_assert!(self.active && len <= self.nodes.capacity());
            // SAFETY: inside a call (`active`), the entries below `V::len()` are initialized,
            // by `Session::open` (entry 0 and the inputs) and by `push`, which writes entry
            // `len` only where `len < frame.room <= capacity` and then counts it.
            unsafe { self.nodes.set_len(len) };
        }

        /// The frame of the call in progress.
        pub fn frame(&mut self) -> Frame<V> {
            Frame {
                base: self.nodes.as_mut_ptr(),
                room: self.nodes.capacity().min(self.most()) as u32,
                generation: self.generation,
            }
        }
    }

    /// A value type's thread-local tape.
    pub trait Slot: Coef {
        fn frame() -> Frame<Self>;
        fn set_frame(frame: Frame<Self>);
        /// The entries of the call in progress.
        fn len() -> u32;
        fn set_len(len: u32);
        /// Run `f` on this thread's tape of this type. `f` must not use the tape itself.
        fn with_tape<R>(f: impl FnOnce(&mut Tape<Self>) -> R) -> R;
        /// `w · df`, the adjoint `w` carried through a function with derivative `df`; where
        /// `df` is not finite, a `w` that is exactly zero gives zero (the jets' rule for a
        /// zero tangent, mirrored).
        fn chain(w: Self, df: Self) -> Self;
        /// The absolute value, where the type has one (for the rounding bound of a sweep).
        fn magnitude(self) -> Self;
    }
}
use slot::{Block, Call, Frame, Node, RuleCall, Slot, Tape};

#[cold]
#[inline(never)]
fn stale() -> ! {
    panic!(
        "gax::tape: a tape value was used outside the call that recorded it (kept from an earlier derivative, or from another one in progress)"
    );
}

/// Room for one more entry: the new frame, or `None` at the capacity, where recording stops
/// (the values stay right, and the call reports the full tape).
#[cold]
#[inline(never)]
fn grow<V: Recorded>() -> Option<Frame<V>> {
    V::with_tape(|t| {
        if !t.active {
            stale();
        }
        t.sync();
        let (len, most) = (t.nodes.len(), t.most());
        if t.full || len >= most {
            t.full = true;
            return None;
        }
        let want = (2 * len).clamp(most.min(1024), most);
        t.nodes.reserve_exact(want - len);
        let frame = t.frame();
        V::set_frame(frame);
        Some(frame)
    })
}

/// Record an entry: `value` with the derivatives `da`, `db` along `a` and `b` and one along
/// `c`, or, with `guarded`, a function of `a` alone.
#[inline(always)]
fn push<V: Recorded>(value: V, da: V, db: V, operands: [Var<V>; 3], guarded: bool) -> Var<V> {
    let mut frame = V::frame();
    let [a, b, c] = operands;
    let fresh = |x: Var<V>| x.index == 0 || x.generation == frame.generation;
    if !(fresh(a) && fresh(b) && fresh(c)) {
        stale();
    }
    let own = V::len();
    if own >= frame.room {
        match grow::<V>() {
            Some(grown) => frame = grown,
            None => return Var::constant(value),
        }
    }
    let at = |x: Var<V>| if x.index == 0 { own } else { x.index };
    let node = Node {
        da,
        db,
        a: at(a),
        b: at(b),
        c: if guarded { GUARDED } else { at(c) },
    };
    // SAFETY: `own < frame.room`, and inside a call the frame's buffer is allocated for
    // `room` entries (`Tape::frame`, set by `Session::open` and `grow`; a frame is closed,
    // with no room, outside a call, and the buffer is moved or freed only by `grow`, which
    // sets the new frame, and outside a call). A `Var` is `!Send`: the buffer is this
    // thread's.
    unsafe { frame.base.add(own as usize).write(node) };
    V::set_len(own + 1);
    Var {
        value,
        index: own,
        generation: frame.generation,
        here: PhantomData,
    }
}

/// A number type with a tape: `f32`, `f64`, [`Strict`] of either, [`Fp`], and the [`Dual`]
/// numbers of these in one direction. Rust has no generic statics, so each of these types
/// has its own thread-local tape, and the list is closed.
pub trait Recorded: Slot {}

#[inline(always)]
fn chain_real<T: Real>(w: T, df: T) -> T {
    let product = w * df;
    let guarded = T::select_lt(T::zero(), w.abs(), product, T::zero());
    T::select_lt(df.abs(), T::from_f64(f64::MAX), product, guarded)
}

#[inline(always)]
fn chain_ring<T: Coef>(w: T, df: T) -> T {
    w * df
}

macro_rules! recorded {
    ($chain:ident, $magnitude:expr; $($t:ty),* $(,)?) => {$(
        const _: () = {
            std::thread_local! {
                static TAPE: RefCell<Tape<$t>> = const { RefCell::new(Tape::<$t>::new()) };
                static FRAME: Cell<Frame<$t>> = const { Cell::new(Frame::closed(1)) };
                static LEN: Cell<u32> = const { Cell::new(0) };
            }
            impl Slot for $t {
                #[inline(always)]
                fn frame() -> Frame<Self> {
                    FRAME.get()
                }
                #[inline(always)]
                fn set_frame(frame: Frame<Self>) {
                    FRAME.set(frame);
                }
                #[inline(always)]
                fn len() -> u32 {
                    LEN.get()
                }
                #[inline(always)]
                fn set_len(len: u32) {
                    LEN.set(len);
                }
                fn with_tape<R>(f: impl FnOnce(&mut Tape<Self>) -> R) -> R {
                    TAPE.with(|tape| f(&mut tape.borrow_mut()))
                }
                #[inline(always)]
                fn chain(w: Self, df: Self) -> Self {
                    $chain(w, df)
                }
                #[inline(always)]
                fn magnitude(self) -> Self {
                    $magnitude(self)
                }
            }
            impl Recorded for $t {}
        };
    )*};
}
recorded!(chain_real, Real::abs; f32, f64, Strict<f32>, Strict<f64>, Dual<f32, 1>, Dual<f64, 1>);
recorded!(chain_ring, core::convert::identity; Fp, Dual<Fp, 1>);

/// A number that remembers how it was computed: a coefficient on the tape (see the
/// [module](self)). `Copy`, 16 bytes in `f64`.
///
/// Two of them are equal when their values are and they are the same number to the tape:
/// one entry, or two constants. A recorded number is never equal to a constant, whatever its
/// value: code that skips exact zeros (a sparse factorization does) must keep a number that
/// is zero here and not nearby, as it keeps a jet with a zero value and a derivative.
#[derive(Clone, Copy, Debug)]
pub struct Var<V> {
    value: V,
    /// Its entry on the tape; 0 for a constant.
    index: u32,
    generation: u32,
    /// Tied to its thread's tape: not `Send`, not `Sync`.
    here: PhantomData<*const ()>,
}

impl<V: PartialEq> PartialEq for Var<V> {
    #[inline(always)]
    fn eq(&self, o: &Self) -> bool {
        self.value == o.value && self.index == o.index
    }
}

impl<V> Var<V> {
    /// A constant: nothing is recorded of it.
    #[inline(always)]
    pub const fn constant(value: V) -> Self {
        Var {
            value,
            index: 0,
            generation: 0,
            here: PhantomData,
        }
    }
}

impl<V: Copy> Var<V> {
    /// The number, without its history: what is computed from it is a constant to the tape.
    #[inline(always)]
    pub fn value(self) -> V {
        self.value
    }
}

impl<V> From<V> for Var<V> {
    /// A constant.
    #[inline(always)]
    fn from(value: V) -> Self {
        Self::constant(value)
    }
}

impl<V: Recorded> Var<V> {
    /// `value`, a function of `self` and `b` with the derivatives `da` and `db`.
    #[inline(always)]
    fn binary(self, b: Self, value: V, da: V, db: V) -> Self {
        if self.index | b.index == 0 {
            return Self::constant(value);
        }
        push(value, da, db, [self, b, Self::constant(value)], false)
    }

    /// `value`, a function of `self` with the derivative `df`, which may be infinite.
    #[inline(always)]
    fn unary(self, value: V, df: V) -> Self {
        if self.index == 0 {
            return Self::constant(value);
        }
        push(value, df, V::zero(), [self, self, self], true)
    }
}

impl<V: Recorded> Add for Var<V> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self.binary(o, self.value + o.value, V::one(), V::one())
    }
}

impl<V: Recorded> Sub for Var<V> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self.binary(o, self.value - o.value, V::one(), -V::one())
    }
}

impl<V: Recorded> Mul for Var<V> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self.binary(o, self.value * o.value, o.value, self.value)
    }
}

impl<V: Recorded> Neg for Var<V> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.binary(Self::constant(V::zero()), -self.value, -V::one(), V::zero())
    }
}

// The quotient rule needs `*` inside `Div`.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<V: Recorded + Div<Output = V>> Div for Var<V> {
    type Output = Self;
    /// `a · (1 / b)`, as the jets divide.
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let inv = V::one() / o.value;
        let q = self.value * inv;
        self.binary(o, q, inv, -(q * inv))
    }
}

impl<V: Recorded> Coef for Var<V> {
    /// A recorded product costs what a recorded sum does.
    const MUL_COST: u32 = 1;
    #[inline(always)]
    fn zero() -> Self {
        Self::constant(V::zero())
    }
    #[inline(always)]
    fn one() -> Self {
        Self::constant(V::one())
    }
    #[inline(always)]
    fn from_i64(i: i64) -> Self {
        Self::constant(V::from_i64(i))
    }
    #[inline(always)]
    fn from_f64(f: f64) -> Self {
        Self::constant(V::from_f64(f))
    }
    #[inline(always)]
    fn from_ratio(num: i64, den: i64) -> Self {
        Self::constant(V::from_ratio(num, den))
    }
    /// The values' check, as one slice, so that a failure names its part.
    #[inline(always)]
    fn check_unit(deviations: &[Self]) {
        let values: Vec<V> = deviations.iter().map(|d| d.value).collect();
        V::check_unit(&values);
    }
    #[inline(always)]
    fn note_renormalize() {
        V::note_renormalize();
    }
    /// One entry for the product and the sum.
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        let value = self.value.mul_add(a.value, b.value);
        if self.index | a.index | b.index == 0 {
            return Self::constant(value);
        }
        push(value, a.value, self.value, [self, a, b], false)
    }
    #[inline(always)]
    fn vectorize<R>(f: impl FnOnce() -> R) -> R {
        V::vectorize(f)
    }
    const RECORDS_CALLS: bool = true;
    /// The kernel on the plain values, and one entry for the call (ADR-070).
    #[inline]
    fn recorded_call<K: AdjointKernel<I, O>, const I: usize, const O: usize>(
        x: &[Self; I],
    ) -> [Self; O] {
        let values: [V; I] = core::array::from_fn(|i| x[i].value);
        let outputs = K::forward::<V>(&values);
        if x.iter().all(|v| v.index == 0) {
            return outputs.map(Self::constant);
        }
        record_call::<V, K, I, O>(x, &values, outputs)
    }
    const RECORDS_RULES: bool = true;
    #[inline(always)]
    fn rules() -> bool {
        RULES.get()
    }
    #[inline(always)]
    fn unrecorded(self) -> Self {
        Self::constant(self.value)
    }
    fn keep(
        inputs: impl Iterator<Item = Self>,
        values: impl Iterator<Item = Self>,
        integers: impl Iterator<Item = u32>,
    ) -> Option<Shared> {
        V::with_tape(|t| {
            let block = keep_block(t, inputs, values.map(|v| v.value), integers);
            V::set_frame(if t.active && !t.full {
                t.frame()
            } else {
                Frame::closed(t.generation)
            });
            Some(Shared {
                block: block?,
                generation: t.generation,
            })
        })
    }
    fn recorded_rule<R: Rule>(
        shared: Option<Shared>,
        inputs: impl Iterator<Item = Self>,
        values: impl Iterator<Item = Self>,
        integers: impl Iterator<Item = u32>,
        outputs: &mut [Self],
    ) {
        V::with_tape(|t| {
            let shared = shared.map_or(NO_BLOCK, |shared| {
                if !t.active || shared.generation != t.generation {
                    stale();
                }
                shared.block
            });
            let kept = values.chain(outputs.iter().copied()).map(|v| v.value);
            if let Some(own) = keep_block(t, inputs, kept, integers) {
                record_rule(t, R::pull::<V>, own, shared, outputs);
            }
            V::set_frame(if t.active && !t.full {
                t.frame()
            } else {
                Frame::closed(t.generation)
            });
        });
    }
}

/// Write a block into the side lists of the call in progress: the entry numbers of `inputs`,
/// the `values` and the `integers`. Its number, or `None` where nothing records: outside a
/// call (every input is then a constant) and on a full tape (which the block may fill).
fn keep_block<V: Recorded>(
    t: &mut Tape<V>,
    inputs: impl Iterator<Item = Var<V>>,
    values: impl Iterator<Item = V>,
    integers: impl Iterator<Item = u32>,
) -> Option<u32> {
    let (values_at, operands_at) = (t.values.len(), t.operands.len());
    let (active, generation) = (t.active, t.generation);
    let mut recorded = false;
    t.operands.extend(inputs.map(|v| {
        if v.index != 0 {
            if !active || v.generation != generation {
                stale();
            }
            recorded = true;
        }
        v.index
    }));
    let inputs = t.operands.len() - operands_at;
    let fits = active && !t.full && {
        // What is known of the sizes before the lists grow by them.
        let ahead = values.size_hint().0 * size_of::<V>() + integers.size_hint().0 * 4;
        t.side() + size_of::<Block>() + ahead <= t.capacity
    };
    if fits {
        t.values.extend(values);
        t.operands.extend(integers);
        t.blocks.push(Block {
            values: values_at,
            kept: t.values.len() - values_at,
            operands: operands_at,
            inputs,
            integers: t.operands.len() - operands_at - inputs,
            recorded,
        });
    }
    if !fits || t.side() + V::len() as usize * Tape::<V>::PER_OPERATION > t.capacity {
        if fits {
            t.blocks.pop();
        }
        t.values.truncate(values_at);
        t.operands.truncate(operands_at);
        // At the capacity: recording stops, the values stay right.
        t.full |= active;
        return None;
    }
    Some(t.blocks.len() as u32 - 1)
}

/// Record the call of a rule whose block `own` was just kept: a leaf for each output, then the
/// call's entry. With no recorded input, of its own or of the block it shares, the outputs
/// stay the constants they are and the block is dropped.
fn record_rule<V: Recorded>(
    t: &mut Tape<V>,
    pull: Pull<V>,
    own: u32,
    shared: u32,
    outputs: &mut [Var<V>],
) {
    let block = t.blocks[own as usize];
    let depends = block.recorded || (shared != NO_BLOCK && t.blocks[shared as usize].recorded);
    t.sync();
    let first = t.nodes.len();
    let side = t.side() + size_of::<RuleCall<V>>();
    let room = t.capacity.saturating_sub(side) / Tape::<V>::PER_OPERATION;
    let fits = first + outputs.len() < room.min(RULE as usize - 1);
    if !depends || !fits {
        t.blocks.pop();
        t.values.truncate(block.values);
        t.operands.truncate(block.operands);
        // At the capacity: recording stops, the values stay right.
        t.full |= depends;
        return;
    }
    let number = t.rules.len() as u32;
    t.rules.push(RuleCall {
        pull,
        own,
        shared,
        outputs: outputs.len() as u32,
    });
    let zero = V::zero();
    for (o, output) in outputs.iter_mut().enumerate() {
        let own = (first + o) as u32;
        t.nodes.push(Node {
            da: zero,
            db: zero,
            a: own,
            b: own,
            c: own,
        });
        *output = Var {
            value: output.value,
            index: own,
            generation: t.generation,
            here: PhantomData,
        };
    }
    t.nodes.push(Node {
        da: zero,
        db: zero,
        a: number,
        b: first as u32,
        c: RULE,
    });
    V::set_len(t.nodes.len() as u32);
}

/// A recorded rule's call swept back: the adjoints of its outputs, from `first` on, through
/// the rule's pullback, added to the adjoints of its own inputs and of its shared block's.
#[inline(never)]
fn pull_rule<V: Recorded>(
    rule: RuleCall<V>,
    blocks: &[Block],
    values: &[V],
    operands: &[u32],
    first: usize,
    adjoints: &mut [V],
    scratch: &mut Vec<V>,
) {
    let own = blocks[rule.own as usize];
    let shared = (rule.shared != NO_BLOCK).then(|| blocks[rule.shared as usize]);
    let shared_inputs = shared.map_or(&[][..], |b| b.inputs(operands));
    scratch.clear();
    scratch.resize(own.inputs + shared_inputs.len(), V::zero());
    (rule.pull)(
        shared.map_or(Kept::EMPTY, |b| b.kept(values, operands)),
        own.kept(values, operands),
        &adjoints[first..first + rule.outputs as usize],
        scratch,
    );
    let all = own.inputs(operands).iter().chain(shared_inputs);
    for (&operand, &back) in all.zip(scratch.iter()) {
        if operand != 0 {
            let at = &mut adjoints[operand as usize];
            *at = *at + back;
        }
    }
}

/// Record a call of the kernel `K` at the inputs `x` (their `values`), with the `outputs`
/// it gave: a leaf for each output, then the call's entry, and the inputs' values and
/// numbers in the side lists.
#[inline(never)]
fn record_call<V: Recorded, K: AdjointKernel<I, O>, const I: usize, const O: usize>(
    x: &[Var<V>; I],
    values: &[V; I],
    outputs: [V; O],
) -> [Var<V>; O] {
    V::with_tape(|t| {
        if !t.active
            || x.iter()
                .any(|v| v.index != 0 && v.generation != t.generation)
        {
            stale();
        }
        t.sync();
        let first = t.nodes.len();
        let side = size_of::<Call<V>>() + I * (size_of::<V>() + size_of::<u32>());
        let room = t.capacity.saturating_sub(t.side() + side) / Tape::<V>::PER_OPERATION;
        if t.full || first + O + 1 > room.min(RULE as usize - 1) {
            // At the capacity: recording stops, the values stay right.
            t.full = true;
            return outputs.map(Var::constant);
        }
        let number = t.calls.len() as u32;
        t.calls.push(Call {
            pull: pull_call::<V, K, I, O>,
            at: t.values.len(),
            inputs: I,
        });
        t.values.extend_from_slice(values);
        t.operands.extend(x.iter().map(|v| v.index));
        let zero = V::zero();
        for o in 0..O {
            let own = (first + o) as u32;
            t.nodes.push(Node {
                da: zero,
                db: zero,
                a: own,
                b: own,
                c: own,
            });
        }
        t.nodes.push(Node {
            da: zero,
            db: zero,
            a: number,
            b: first as u32,
            c: CALL,
        });
        V::set_len(t.nodes.len() as u32);
        V::set_frame(t.frame());
        let generation = t.generation;
        core::array::from_fn(|o| Var {
            value: outputs[o],
            index: (first + o) as u32,
            generation,
            here: PhantomData,
        })
    })
}

/// A recorded call swept back: the adjoints of the outputs `first..first + O` through `K`'s
/// adjoint, added to the adjoints of the inputs (`operands`; 0 is a constant).
fn pull_call<V: Recorded, K: AdjointKernel<I, O>, const I: usize, const O: usize>(
    values: &[V],
    operands: &[u32],
    first: usize,
    adjoints: &mut [V],
) {
    let x: [V; I] = core::array::from_fn(|i| values[i]);
    let w: [V; O] = core::array::from_fn(|o| adjoints[first + o]);
    let back = K::adjoint::<V>(&x, &w);
    for (i, &operand) in operands[..I].iter().enumerate() {
        if operand != 0 {
            let at = &mut adjoints[operand as usize];
            *at = *at + back[i];
        }
    }
}

impl<V: Recorded + Real> Real for Var<V> {
    const SCALAR: bool = V::SCALAR;

    #[inline(always)]
    fn sqrt(self) -> Self {
        let r = self.value.sqrt();
        self.unary(r, (r + r).recip())
    }
    #[inline(always)]
    fn recip(self) -> Self {
        let r = self.value.recip();
        self.unary(r, -(r * r))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        let sign = V::select_lt(self.value, V::zero(), -V::one(), V::one());
        self.unary(self.value.abs(), sign)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.unary(s, c)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.unary(c, -s)
    }
    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();
        (self.unary(s, c), self.unary(c, -s))
    }
    #[inline(always)]
    fn sinh(self) -> Self {
        self.unary(self.value.sinh(), self.value.cosh())
    }
    #[inline(always)]
    fn cosh(self) -> Self {
        self.unary(self.value.cosh(), self.value.sinh())
    }
    /// `atan2(y, x)`, with the derivatives `x / (x² + y²)` and `−y / (x² + y²)`.
    #[inline(always)]
    fn atan2(self, x: Self) -> Self {
        let inv = (x.value * x.value + self.value * self.value).recip();
        self.binary(
            x,
            self.value.atan2(x.value),
            x.value * inv,
            -(self.value * inv),
        )
    }
    #[inline(always)]
    fn ln(self) -> Self {
        self.unary(self.value.ln(), self.value.recip())
    }
    #[inline(always)]
    fn exp(self) -> Self {
        let e = self.value.exp();
        self.unary(e, e)
    }
    /// Chooses on the values and passes the chosen operand on: nothing is recorded.
    #[inline(always)]
    fn select_lt(a: Self, b: Self, x: Self, y: Self) -> Self {
        if V::all_lt(a.value, b.value) { x } else { y }
    }
    #[inline(always)]
    fn all_lt(a: Self, b: Self) -> bool {
        V::all_lt(a.value, b.value)
    }
    #[inline(always)]
    fn epsilon() -> Self {
        Self::constant(V::epsilon())
    }
}

impl<V: Recorded> IntoScalar<Var<V>> for Var<V> {
    #[inline(always)]
    fn into_scalar(self) -> Self {
        self
    }
}

/// What a thread's tape of one value type recorded in its last call, and may record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    /// The entries of the last call: its inputs and its recorded operations.
    pub operations: usize,
    /// The bytes they took at most: each its entry, and its number while a sweep ran.
    pub bytes: usize,
    /// The capacity, in bytes.
    pub capacity: usize,
}

/// The function recorded more than the tape's capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapeFull {
    /// The capacity, in bytes ([`set_capacity`]).
    pub capacity: usize,
    /// The operations that fit in it.
    pub operations: usize,
}

impl fmt::Display for TapeFull {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "gax::tape: the tape is full: the function records more than the capacity of {} bytes ({} operations); raise it with gax::tape::set_capacity, split the function, or differentiate it forward",
            self.capacity, self.operations
        )
    }
}

impl std::error::Error for TapeFull {}

/// Set the capacity of this thread's tape of `V`, in bytes: the most a call may record
/// (entries and the sweep's numbers together). It applies from the next call.
pub fn set_capacity<V: Recorded>(bytes: usize) {
    V::with_tape(|t| t.capacity = bytes);
}

/// What this thread's tape of `V` recorded in its last call, and its capacity.
#[must_use]
pub fn usage<V: Recorded>() -> Usage {
    V::with_tape(|t| Usage {
        operations: t.last,
        bytes: t.last * Tape::<V>::PER_OPERATION + t.last_side,
        capacity: t.capacity,
    })
}

/// Free the memory this thread's tape of `V` keeps between calls.
///
/// # Panics
/// Inside a tape derivative of `V`.
pub fn release<V: Recorded>() {
    V::with_tape(|t| {
        assert!(!t.active, "gax::tape::release inside a tape derivative");
        t.nodes = Vec::new();
        t.adjoints = Vec::new();
        t.calls = Vec::new();
        t.values = Vec::new();
        t.operands = Vec::new();
        t.rules = Vec::new();
        t.blocks = Vec::new();
        t.scratch = Vec::new();
    });
}

/// Turn the rules of the direct solves on or off on this thread, and return what they were
/// (on, at first). With the rules, a direct solve on tape values is one call with its
/// implicit rule (docs/design.md, ADR-079); without them it is recorded operation by
/// operation, as every other function is. Both give the same derivative: the switch is for
/// the checks of the one against the other, and for timing them. A factorization keeps the
/// way it was made with.
#[doc(hidden)]
pub fn set_rules(on: bool) -> bool {
    RULES.replace(on)
}

/// One call's use of the tape: its inputs are entries `1..=inputs`. Dropped, it clears the
/// tape and makes every [`Var`] of the call stale.
pub(crate) struct Session<V: Recorded> {
    inputs: usize,
    generation: u32,
    here: PhantomData<(*const (), V)>,
}

impl<V: Recorded> Session<V> {
    #[track_caller]
    pub(crate) fn open(inputs: usize) -> Self {
        let generation = V::with_tape(|t| {
            assert!(
                !t.active,
                "gax::tape: a tape derivative inside another on the same value type; the inner one would drop the outer derivatives. For second derivatives use tape::hvp, or jets inside the tape (Dual<Var<T>, 1>)"
            );
            t.active = true;
            t.full = false;
            t.nodes.clear();
            t.clear_side();
            let leaf = Node {
                da: V::zero(),
                db: V::zero(),
                a: 0,
                b: 0,
                c: 0,
            };
            if inputs + 1 > t.most() {
                t.full = true;
            } else {
                t.nodes.reserve(inputs + 1);
                t.nodes.resize(inputs + 1, leaf);
            }
            V::set_len(t.nodes.len() as u32);
            let frame = if t.full {
                Frame::closed(t.generation)
            } else {
                t.frame()
            };
            V::set_frame(frame);
            t.generation
        });
        Session {
            inputs,
            generation,
            here: PhantomData,
        }
    }

    /// The `k`-th input, at `value`.
    #[inline(always)]
    pub(crate) fn input(&self, k: usize, value: V) -> Var<V> {
        debug_assert!(k < self.inputs);
        Var {
            value,
            index: 1 + k as u32,
            generation: self.generation,
            here: PhantomData,
        }
    }

    /// One sweep back: the derivatives of `Σ weight · output` along the inputs, handed to
    /// `read` in the inputs' order.
    pub(crate) fn pull<R>(
        &self,
        seeds: impl IntoIterator<Item = (Var<V>, V)>,
        read: impl FnOnce(&[V]) -> R,
    ) -> Result<R, TapeFull> {
        self.sweep(seeds, read, false)
    }

    /// [`pull`](Self::pull); with `magnitudes`, every derivative on the tape by its absolute
    /// value, which sums what the sweep's rounding is relative to.
    #[inline(always)]
    fn sweep<R>(
        &self,
        seeds: impl IntoIterator<Item = (Var<V>, V)>,
        read: impl FnOnce(&[V]) -> R,
        magnitudes: bool,
    ) -> Result<R, TapeFull> {
        V::with_tape(|t| {
            if t.full {
                return Err(TapeFull {
                    capacity: t.capacity,
                    operations: t.most(),
                });
            }
            t.sync();
            let n = t.nodes.len();
            t.adjoints.clear();
            t.adjoints.resize(n, V::zero());
            for (output, weight) in seeds {
                if output.index != 0 {
                    if output.generation != t.generation {
                        stale();
                    }
                    let at = &mut t.adjoints[output.index as usize];
                    *at = *at + weight;
                }
            }
            let (nodes, adjoints, scratch) = (&t.nodes, &mut t.adjoints, &mut t.scratch);
            for i in (1 + self.inputs..n).rev() {
                let (mut node, w) = (nodes[i], adjoints[i]);
                if magnitudes {
                    (node.da, node.db) = (node.da.magnitude(), node.db.magnitude());
                }
                let (a, b) = (node.a as usize, node.b as usize);
                if node.c >= RULE {
                    if node.c == GUARDED {
                        adjoints[a] = adjoints[a] + V::chain(w, node.da);
                    } else if node.c == CALL {
                        // A kernel's call (ADR-070): its adjoint, on the plain numbers.
                        let call = t.calls[a];
                        (call.pull)(&t.values[call.at..], &t.operands[call.at..], b, adjoints);
                    } else {
                        // A rule's call (ADR-079): its pullback, on the plain numbers.
                        let (values, operands) = (&t.values, &t.operands);
                        pull_rule(
                            t.rules[a], &t.blocks, values, operands, b, adjoints, scratch,
                        );
                    }
                } else {
                    adjoints[a] = node.da.mul_add(w, adjoints[a]);
                    adjoints[b] = node.db.mul_add(w, adjoints[b]);
                    let c = node.c as usize;
                    adjoints[c] = adjoints[c] + w;
                }
            }
            Ok(read(&adjoints[1..=self.inputs]))
        })
    }
}

impl<V: Recorded> Session<V> {
    /// The operations on the longest chain from an input to `output`.
    fn depth(&self, output: Var<V>) -> usize {
        V::with_tape(|t| {
            t.sync();
            let mut depth = std::vec![0usize; t.nodes.len()];
            for i in 1 + self.inputs..t.nodes.len() {
                let node = t.nodes[i];
                if node.c == CALL {
                    // A kernel's call counts as one operation on each of its outputs.
                    let call = t.calls[node.a as usize];
                    let operands = &t.operands[call.at..call.at + call.inputs];
                    let deepest = operands.iter().map(|&k| depth[k as usize]).max();
                    for d in &mut depth[node.b as usize..i] {
                        *d = 1 + deepest.unwrap_or(0);
                    }
                    continue;
                }
                if node.c == RULE {
                    // A rule's call counts as one operation on each of its outputs.
                    let rule = t.rules[node.a as usize];
                    let inputs = |block: u32| t.blocks[block as usize].inputs(&t.operands);
                    let shared = if rule.shared == NO_BLOCK {
                        &[][..]
                    } else {
                        inputs(rule.shared)
                    };
                    let all = inputs(rule.own).iter().chain(shared);
                    let deepest = all.map(|&k| depth[k as usize]).max();
                    for d in &mut depth[node.b as usize..i] {
                        *d = 1 + deepest.unwrap_or(0);
                    }
                    continue;
                }
                let third = if node.c == GUARDED {
                    0
                } else {
                    node.c as usize
                };
                depth[i] = 1 + depth[node.a as usize]
                    .max(depth[node.b as usize])
                    .max(depth[third]);
            }
            depth.get(output.index as usize).copied().unwrap_or(0)
        })
    }
}

impl<V: Recorded> Drop for Session<V> {
    fn drop(&mut self) {
        V::with_tape(|t| {
            t.last = (V::len() as usize).saturating_sub(1);
            t.last_side = t.side();
            t.nodes.clear();
            t.clear_side();
            t.generation = t.generation.wrapping_add(1);
            t.active = false;
            V::set_len(0);
            V::set_frame(Frame::closed(t.generation));
        });
    }
}

/// The argument of a function of a gax value `X`, with coefficients `C`.
type At<X, C> = Retype<X, (), C>;
/// The scalar kind of `X`'s algebra with slots `S` and `X`'s coefficients.
type ScalarOf<X, S> =
    <<<X as Extensor>::Kind as Kind>::Scalar as Kind>::Mv<S, <X as Extensor>::Coef>;
/// The coefficients of a value of `X`'s kind.
type Row<X> = <<X as Extensor>::Kind as Kind>::Arr<<X as Extensor>::Coef>;

/// A row of first derivatives as the form `Scalar <- (A,)`.
#[inline]
pub(crate) fn form<X: Extensor>(row: Row<X>) -> ScalarOf<X, (X::Kind,)> {
    Extensor::from_coeffs(<<X::Kind as Kind>::Scalar as Kind>::arr_from_fn(|_| row))
}

#[track_caller]
pub(crate) fn unwrap<R>(result: Result<R, TapeFull>) -> R {
    match result {
        Ok(r) => r,
        Err(full) => panic!("{full}"),
    }
}

/// `(f(x), ∇f(x))` for a scalar function of a value of kind `A`, in reverse:
/// [`jet::gradient`](crate::jet::gradient)'s call and result (the gradient is the linear form
/// `Scalar <- (A,)`), from one evaluation of `f` on tape values and one sweep back.
///
/// ```
/// use gax::tape::gradient;
/// use gax::pga3d::Plane;
/// let x = Plane::<(), f64>::new(1.0, 2.0, 3.0, 4.0);
/// let (e, g) = gradient(|x: Plane<(), _>| x.norm_squared(), x);
/// assert_eq!(e, 14.0);
/// assert_eq!(g.of(Plane::new(0.0, 1.0, 0.0, 0.0)).s(), 4.0); // 2 x · step
/// ```
///
/// # Panics
/// If `f` records more than the tape's capacity ([`try_gradient`] returns it), inside
/// another tape derivative on the same value type, or if `f` uses a tape value of an earlier
/// call.
#[inline]
#[track_caller]
pub fn gradient<X, Y>(
    f: impl FnOnce(At<X, Var<X::Coef>>) -> Y,
    x: X,
) -> (X::Coef, ScalarOf<X, (X::Kind,)>)
where
    X: Extensor<Slots = (), Coef: Recorded>,
    Y: IntoScalar<Var<X::Coef>>,
{
    unwrap(try_gradient(f, x))
}

/// [`gradient`], with a function that outgrows the tape reported, not a panic.
///
/// ```
/// use gax::tape::{set_capacity, try_gradient, DEFAULT_CAPACITY};
/// use gax::pga3d::Plane;
/// set_capacity::<f64>(160); // four entries: the input's
/// let full = try_gradient(|x: Plane<(), _>| x.norm_squared(), Plane::<(), f64>::new(1.0, 2.0, 3.0, 4.0));
/// assert_eq!(full.unwrap_err().capacity, 160);
/// set_capacity::<f64>(DEFAULT_CAPACITY);
/// ```
///
/// # Errors
/// [`TapeFull`] if `f` records more than the tape's capacity.
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn try_gradient<X, Y>(
    f: impl FnOnce(At<X, Var<X::Coef>>) -> Y,
    x: X,
) -> Result<(X::Coef, ScalarOf<X, (X::Kind,)>), TapeFull>
where
    X: Extensor<Slots = (), Coef: Recorded>,
    Y: IntoScalar<Var<X::Coef>>,
{
    let session = Session::open(<X::Kind as Kind>::N);
    let c = x.coeffs().as_ref();
    let y = f(Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|i| {
        session.input(i, c[i])
    })))
    .into_scalar();
    let row = session.pull([(y, X::Coef::one())], |adjoints| {
        <X::Kind as Kind>::arr_from_fn(|i| adjoints[i])
    })?;
    Ok((y.value, form::<X>(row)))
}

/// [`gradient`] with what bounds its rounding (docs/numerics.md, "Reverse mode"): the value,
/// the gradient, the gradient with every derivative on the tape replaced by its absolute
/// value (the sum over all chains of operations of the products of their derivatives'
/// sizes), and the number of operations on the longest chain. The tests' check of the bound.
/// A direct solve's call (ADR-079) enters the sizes by its pullback as it is, with its signs,
/// and the chains as one operation: the bound is then that of the operations around it.
#[doc(hidden)]
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn gradient_with_bound<X, Y>(
    f: impl FnOnce(At<X, Var<X::Coef>>) -> Y,
    x: X,
) -> (
    X::Coef,
    ScalarOf<X, (X::Kind,)>,
    ScalarOf<X, (X::Kind,)>,
    usize,
)
where
    X: Extensor<Slots = (), Coef: Recorded>,
    Y: IntoScalar<Var<X::Coef>>,
{
    let session = Session::open(<X::Kind as Kind>::N);
    let c = x.coeffs().as_ref();
    let y = f(Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|i| {
        session.input(i, c[i])
    })))
    .into_scalar();
    let read = |adjoints: &[X::Coef]| <X::Kind as Kind>::arr_from_fn(|i| adjoints[i]);
    let row = unwrap(session.pull([(y, X::Coef::one())], read));
    let sizes = unwrap(session.sweep([(y, X::Coef::one())], read, true));
    (y.value, form::<X>(row), form::<X>(sizes), session.depth(y))
}

/// `(f(x), ∇f(x))` for a scalar function of `N` loose variables, in reverse
/// ([`jet::gradient_array`](crate::jet::gradient_array)'s call and result).
///
/// # Panics
/// As [`gradient`].
#[inline]
#[track_caller]
pub fn gradient_array<T: Recorded, const N: usize>(
    f: impl FnOnce([Var<T>; N]) -> Var<T>,
    x: [T; N],
) -> (T, [T; N]) {
    let session = Session::open(N);
    let y = f(core::array::from_fn(|i| session.input(i, x[i])));
    let row = unwrap(session.pull([(y, T::one())], |adjoints| {
        core::array::from_fn(|i| adjoints[i])
    }));
    (y.value, row)
}

/// The field `x` as tape values, its coefficients the inputs from `first` on.
pub(crate) fn field_inputs<X, V>(
    session: &Session<V>,
    x: &Field<X>,
    lift: impl Fn(usize, X::Coef) -> V,
) -> Field<At<X, Var<V>>>
where
    X: Extensor<Slots = ()>,
    V: Recorded,
{
    let size = <X::Kind as Kind>::N;
    Field::from_fn(x.len(), |s| {
        let site = x.site(s);
        let c = site.coeffs().as_ref();
        Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|q| {
            session.input(s * size + q, lift(s * size + q, c[q]))
        }))
    })
}

/// `(f(x), Df(x))` for a function from values of kind `A` to values of kind `B`, by rows:
/// [`jet::jacobian`](crate::jet::jacobian)'s call and result for a value (the map
/// `B <- (A,)`), from one evaluation of `f` on tape values and one sweep back per
/// coefficient of `B`. For fewer outputs than inputs; one row alone is [`pullback`].
///
/// ```
/// use gax::tape::jacobian;
/// use gax::pga3d::{Line, Point};
/// // Where a twist's motor puts a point, and how that moves with the twist.
/// let p = Point::xyz(1.0, 0.0, 0.0);
/// let b = Line::<(), f64>::new(0.3, -0.2, 0.5, 0.1, 0.4, -0.3);
/// let (y, dy) = jacobian(|b| b.exp() >> p.map_coefs(Into::into), b);
/// let _: Point<(Line,), f64> = dy;
/// let db = Line::new(1e-7, 0.0, 0.0, 0.0, 2e-7, 0.0);
/// let moved = (b + db).exp() >> p;
/// assert!(moved.c.iter().zip((y + dy.of(db)).c).all(|(a, b)| (a - b).abs() < 1e-13));
/// ```
///
/// # Panics
/// As [`gradient`].
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn jacobian<X, Y>(
    f: impl FnOnce(At<X, Var<X::Coef>>) -> Y,
    x: X,
) -> (Retype<Y, (), X::Coef>, Retype<Y, (X::Kind,), X::Coef>)
where
    X: Extensor<Slots = (), Coef: Recorded>,
    Y: Extensor<Slots = (), Coef = Var<X::Coef>>,
{
    let session = Session::open(<X::Kind as Kind>::N);
    let c = x.coeffs().as_ref();
    let y = f(Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|i| {
        session.input(i, c[i])
    })));
    let value = <Y::Kind as Kind>::arr_map(y.coeffs(), |v: &Var<X::Coef>| v.value);
    let mut full = None;
    let slope = <Y::Kind as Kind>::arr_map(y.coeffs(), |&output: &Var<X::Coef>| {
        let row = session.pull([(output, X::Coef::one())], |adjoints| {
            <X::Kind as Kind>::arr_from_fn(|i| adjoints[i])
        });
        row.unwrap_or_else(|e| {
            full = Some(e);
            <X::Kind as Kind>::arr_from_fn(|_| X::Coef::zero())
        })
    });
    if let Some(full) = full {
        unwrap::<()>(Err(full));
    }
    (Extensor::from_coeffs(value), Extensor::from_coeffs(slope))
}

/// `(f(x), w ∘ Df(x))` for a function from values of kind `A` to values of kind `B` and a
/// linear form `w` on `B`: the form on `A` that sends a step to `w` of the first-order
/// change of `f`, in one sweep (a row of the Jacobian is `w` a coordinate; numga's reverse
/// mode, a vector–Jacobian product).
///
/// ```
/// use gax::tape::{jacobian, pullback};
/// use gax::pga3d::{Line, Point, Scalar};
/// let p = Point::xyz(1.0, 0.0, 0.0);
/// let b = Line::<(), f64>::new(0.3, -0.2, 0.5, 0.1, 0.4, -0.3);
/// let f = |b: Line<(), _>| b.exp() >> p.map_coefs(Into::into);
/// // The form that reads a point's e032 coefficient.
/// let w: Scalar<(Point,), f64> = Scalar::from_coeffs([[1.0, 0.0, 0.0, 0.0]]);
/// let (_, row) = pullback(f, b, w);
/// let (_, all) = jacobian(f, b);
/// assert_eq!(row.c[0], all.c[0]);
/// ```
///
/// # Panics
/// As [`gradient`].
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn pullback<X, Y>(
    f: impl FnOnce(At<X, Var<X::Coef>>) -> Y,
    x: X,
    w: <<Y::Kind as Kind>::Scalar as Kind>::Mv<(Y::Kind,), X::Coef>,
) -> (Retype<Y, (), X::Coef>, ScalarOf<X, (X::Kind,)>)
where
    X: Extensor<Slots = (), Coef: Recorded>,
    Y: Extensor<Slots = (), Coef = Var<X::Coef>>,
{
    let session = Session::open(<X::Kind as Kind>::N);
    let c = x.coeffs().as_ref();
    let y = f(Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|i| {
        session.input(i, c[i])
    })));
    let value = <Y::Kind as Kind>::arr_map(y.coeffs(), |v: &Var<X::Coef>| v.value);
    let weights = w.coeffs().as_ref()[0];
    let seeds = y
        .coeffs()
        .as_ref()
        .iter()
        .copied()
        .zip(weights.as_ref().iter().copied());
    let row = unwrap(session.pull(seeds, |adjoints| {
        <X::Kind as Kind>::arr_from_fn(|i| adjoints[i])
    }));
    (Extensor::from_coeffs(value), form::<X>(row))
}

/// `(f(x), ∇f(x), ∇²f(x) v)` for a scalar function of a value of kind `A` and a step `v`:
/// the gradient, and the Hessian applied to the step, both forms `Scalar <- (A,)`
/// ([`jet::hessian`](crate::jet::hessian)'s `h.of(v)`). Forward over reverse: `f` runs once
/// on tape values whose numbers are dual along `v`, and one sweep back in dual numbers gives
/// both, at about twice the cost of [`gradient`], whatever the number of inputs. The whole
/// Hessian is `A::N` such products; a Newton step by conjugate gradients needs only these.
///
/// ```
/// use gax::tape::hvp;
/// use gax::pga3d::Plane;
/// use gax::Real;
///
/// fn energy<T: Real>(x: Plane<(), T>) -> T {
///     x.c.iter().zip(1..).fold(T::zero(), |e, (&c, t)| e + c.exp() - T::from_i64(t) * c)
/// }
/// let x = Plane::<(), f64>::new(0.0, 0.5, 1.0, 1.5);
/// let (_, g, hv) = hvp(energy, x, Plane::new(0.0, 0.0, 1.0, 0.0));
/// assert!((g.c[0][2] - (1f64.exp() - 3.0)).abs() < 1e-15);
/// assert!((hv.c[0][2] - 1f64.exp()).abs() < 1e-15); // the Hessian is diag(exp x)
/// ```
///
/// # Panics
/// As [`gradient`].
#[allow(clippy::type_complexity)]
#[track_caller]
pub fn hvp<X, Y>(
    f: impl FnOnce(At<X, Var<Dual<X::Coef, 1>>>) -> Y,
    x: X,
    v: X,
) -> (X::Coef, ScalarOf<X, (X::Kind,)>, ScalarOf<X, (X::Kind,)>)
where
    X: Extensor<Slots = ()>,
    Dual<X::Coef, 1>: Recorded,
    Y: IntoScalar<Var<Dual<X::Coef, 1>>>,
{
    let session = Session::<Dual<X::Coef, 1>>::open(<X::Kind as Kind>::N);
    let (c, along) = (x.coeffs().as_ref(), v.coeffs().as_ref());
    let y = f(Extensor::from_coeffs(<X::Kind as Kind>::arr_from_fn(|i| {
        session.input(i, Dual::new(c[i], [along[i]]))
    })))
    .into_scalar();
    let (first, second) = unwrap(session.pull([(y, Dual::one())], |adjoints| {
        (
            <X::Kind as Kind>::arr_from_fn(|i| adjoints[i].re),
            <X::Kind as Kind>::arr_from_fn(|i| adjoints[i].du[0]),
        )
    }));
    (y.value.re, form::<X>(first), form::<X>(second))
}

/// `ℤ/p` with what a pivoting solver asks of its numbers, for the exact checks of the solvers'
/// rules (ADR-079): the order of the representatives in place of the reals' (zero is below
/// every other number, so any pivot taken is one that can be divided by), and no elementary
/// function. A tape of its own, and one of its dual numbers.
#[cfg(test)]
pub(crate) mod exact {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Exact(pub(crate) Fp);

    impl Add for Exact {
        type Output = Self;
        fn add(self, o: Self) -> Self {
            Exact(self.0 + o.0)
        }
    }

    impl Sub for Exact {
        type Output = Self;
        fn sub(self, o: Self) -> Self {
            Exact(self.0 - o.0)
        }
    }

    impl Mul for Exact {
        type Output = Self;
        fn mul(self, o: Self) -> Self {
            Exact(self.0 * o.0)
        }
    }

    impl Neg for Exact {
        type Output = Self;
        fn neg(self) -> Self {
            Exact(-self.0)
        }
    }

    impl Div for Exact {
        type Output = Self;
        fn div(self, o: Self) -> Self {
            Exact(self.0 / o.0)
        }
    }

    impl Coef for Exact {
        fn zero() -> Self {
            Exact(Fp::zero())
        }
        fn one() -> Self {
            Exact(Fp::one())
        }
        fn from_i64(i: i64) -> Self {
            Exact(Fp::from_i64(i))
        }
        fn from_f64(f: f64) -> Self {
            Exact(Fp::from_f64(f))
        }
    }

    impl Real for Exact {
        const SCALAR: bool = true;
        fn sqrt(self) -> Self {
            unimplemented!("ℤ/p has no elementary functions")
        }
        fn abs(self) -> Self {
            self
        }
        fn sin(self) -> Self {
            self.sqrt()
        }
        fn cos(self) -> Self {
            self.sqrt()
        }
        fn sinh(self) -> Self {
            self.sqrt()
        }
        fn cosh(self) -> Self {
            self.sqrt()
        }
        fn atan2(self, _: Self) -> Self {
            self.sqrt()
        }
        fn ln(self) -> Self {
            self.sqrt()
        }
        fn select_lt(a: Self, b: Self, x: Self, y: Self) -> Self {
            if Self::all_lt(a, b) { x } else { y }
        }
        fn all_lt(a: Self, b: Self) -> bool {
            a.0.get() < b.0.get()
        }
        fn epsilon() -> Self {
            Self::zero()
        }
    }

    recorded!(chain_ring, core::convert::identity; Exact, Dual<Exact, 1>);

    /// Uniform numbers of `ℤ/p` (splitmix64).
    pub(crate) struct Uniform(pub(crate) u64);

    impl Uniform {
        pub(crate) fn next(&mut self) -> Exact {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            Exact(Fp::new(z ^ (z >> 31)))
        }
    }

    /// The gradient of `f` at `x`, and its derivative along `v` (the Hessian applied to `v`),
    /// exactly: forward over reverse on the tape of dual numbers.
    pub(crate) fn second<F>(f: F, x: &[Exact], v: &[Exact]) -> (Exact, Vec<Exact>, Vec<Exact>)
    where
        F: FnOnce(&[Var<Dual<Exact, 1>>]) -> Var<Dual<Exact, 1>>,
    {
        let session = Session::<Dual<Exact, 1>>::open(x.len());
        let lifted: Vec<_> = (0..x.len())
            .map(|k| session.input(k, Dual::new(x[k], [v[k]])))
            .collect();
        let y = f(&lifted);
        let (first, along) = unwrap(session.pull([(y, Dual::one())], |adjoints| {
            let part = |pick: fn(&Dual<Exact, 1>) -> Exact| adjoints.iter().map(pick).collect();
            (part(|d| d.re), part(|d| d.du[0]))
        }));
        (y.value().re, first, along)
    }

    /// The value and the gradient of `f` at `x`, exactly.
    pub(crate) fn first<F>(f: F, x: &[Exact]) -> (Exact, Vec<Exact>)
    where
        F: FnOnce(&[Var<Exact>]) -> Var<Exact>,
    {
        let session = Session::<Exact>::open(x.len());
        let lifted: Vec<_> = (0..x.len()).map(|k| session.input(k, x[k])).collect();
        let y = f(&lifted);
        let slope = unwrap(session.pull([(y, Exact::one())], <[Exact]>::to_vec));
        (y.value(), slope)
    }

    /// `f` with the solvers' rules off: every solve recorded operation by operation.
    pub(crate) fn by_operations<R>(f: impl FnOnce() -> R) -> R {
        let were = set_rules(false);
        let result = f();
        set_rules(were);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `y = c x` for a factor `c` kept in a shared block and a vector `x`: a rule with its own
    /// inputs and a shared one, as a solve by kept factors is.
    struct Scale;

    impl Rule for Scale {
        fn pull<V: Coef>(shared: Kept<'_, V>, own: Kept<'_, V>, w: &[V], back: &mut [V]) {
            let (c, n) = (shared.values[0], w.len());
            // The call keeps `x`, and then the outputs.
            let x = &own.values[..n];
            assert_eq!(
                (own.values.len(), own.integers, shared.integers),
                (2 * n, &[7][..], &[3][..])
            );
            for i in 0..n {
                back[i] = c * w[i];
                back[n] = w[i].mul_add(x[i], back[n]);
            }
        }
    }

    /// `c x` as one call of [`Scale`] by the block `shared`, or operation by operation.
    fn scaled<T: Coef>(c: T, shared: Option<Shared>, x: &[T]) -> Vec<T> {
        let Some(shared) = shared else {
            return x.iter().map(|&x| c * x).collect();
        };
        let plain = c.unrecorded();
        let mut y: Vec<T> = x.iter().map(|&x| plain * x.unrecorded()).collect();
        let (inputs, values) = (x.iter().copied(), x.iter().copied());
        T::recorded_rule::<Scale>(Some(shared), inputs, values, core::iter::once(7), &mut y);
        y
    }

    /// `Σ (c x)ᵢ (c² x)ᵢ + c`, the scalings as calls of one shared block or not.
    fn scalings<T: Coef>(c: T, x: &[T], rule: bool) -> T {
        let shared = if rule {
            T::keep(
                core::iter::once(c),
                core::iter::once(c),
                core::iter::once(3),
            )
        } else {
            None
        };
        let once = scaled(c, shared, x);
        let twice = scaled(c, shared, &once);
        once.iter().zip(&twice).fold(c, |sum, (&a, &b)| sum + a * b)
    }

    #[test]
    fn a_rule_is_one_entry_and_the_same_gradient() {
        let x = [1.5f64, -0.5, 2.0, 0.25];
        let f = |rule: bool| move |[c, x @ ..]: [Var<f64>; 4]| scalings(c, &x, rule);
        let (plain, by_operations) = gradient_array(f(false), x);
        // Four inputs; six products, three more and three sums.
        assert_eq!(usage::<f64>().operations, 4 + 6 + 6);
        let (value, by_rule) = gradient_array(f(true), x);
        assert_eq!((value, by_rule), (plain, by_operations));
        // Four inputs; two calls of three outputs and an entry each; three products and sums.
        let used = usage::<f64>();
        assert_eq!(used.operations, 4 + 8 + 6);
        // Beside the entries: three blocks and two calls; the shared block's input, value and
        // integer; per call three inputs, an integer, and three values and three outputs.
        let side = 3 * size_of::<Block>() + 2 * size_of::<RuleCall<f64>>();
        assert_eq!(
            used.bytes,
            18 * 40 + side + (4 + 8 + 4) + 2 * (3 * 4 + 4 + 6 * 8)
        );
        // The depth counts a call as one operation: two calls, a product and three sums.
        let session = Session::<f64>::open(4);
        let lifted: [Var<f64>; 4] = core::array::from_fn(|k| session.input(k, x[k]));
        let y = scalings(lifted[0], &lifted[1..], true);
        assert_eq!(session.depth(y), 6);
        drop(session);
        // On numbers without a tape nothing is kept, and the function is itself.
        assert_eq!(scalings(x[0], &x[1..], true), plain);
    }

    #[test]
    fn rules_under_second_derivatives_and_exactly() {
        use exact::{Exact, Uniform, first, second};
        let mut uniform = Uniform(0x5ca1e);
        let x: Vec<Exact> = (0..5).map(|_| uniform.next()).collect();
        let v: Vec<Exact> = (0..5).map(|_| uniform.next()).collect();
        let by_operations = first(|x| scalings(x[0], &x[1..], false), &x);
        assert_eq!(first(|x| scalings(x[0], &x[1..], true), &x), by_operations);
        let by_operations = second(|x| scalings(x[0], &x[1..], false), &x, &v);
        assert_eq!(
            second(|x| scalings(x[0], &x[1..], true), &x, &v),
            by_operations
        );
    }

    #[test]
    fn a_rule_of_constants_records_nothing() {
        let (y, g) = gradient_array(
            |[a]| {
                // A constant factor and constant vectors: constants out, and no block is left.
                let c = Var::from(3.0);
                let shared = Var::keep(
                    core::iter::once(c),
                    core::iter::once(c),
                    core::iter::once(3),
                );
                let y = scaled(c, shared, &[Var::from(2.0), Var::from(5.0)]);
                assert_eq!(y, [Var::from(6.0), Var::from(15.0)]);
                // The same block with a recorded vector: a call.
                let z = scaled(c, shared, &[a]);
                z[0] + y[1]
            },
            [1.0f64],
        );
        assert_eq!((y, g), (18.0, [3.0]));
        // The input; the call's output and its entry; the sum.
        assert_eq!(usage::<f64>().operations, 4);
        // Outside a derivative nothing is kept: the solvers then run operation by operation.
        let c = Var::<f64>::from(3.0);
        assert_eq!(
            Var::keep(
                core::iter::once(c),
                core::iter::once(c),
                core::iter::empty()
            ),
            None
        );
    }

    #[test]
    fn a_rule_that_does_not_fit_fills_the_tape() {
        let x = [1.5f64, -0.5, 2.0, 0.25];
        let f = |[c, x @ ..]: [Var<f64>; 4]| scalings(c, &x, true);
        // Room for the inputs, the shared block and the first call, not for the second.
        let block = size_of::<Block>();
        let call = block + size_of::<RuleCall<f64>>() + 3 * 4 + 4 + 6 * 8;
        set_capacity::<f64>(9 * 40 + block + 16 + call + 40);
        let session = Session::<f64>::open(4);
        let lifted: [Var<f64>; 4] = core::array::from_fn(|k| session.input(k, x[k]));
        let y = f(lifted);
        assert_eq!(y.value(), scalings(x[0], &x[1..], false));
        assert!(session.pull([(y, 1.0)], |_| ()).is_err());
        drop(session);
        // Not even for the shared block.
        set_capacity::<f64>(5 * 40 + 8);
        let session = Session::<f64>::open(4);
        let lifted: [Var<f64>; 4] = core::array::from_fn(|k| session.input(k, x[k]));
        assert_eq!(f(lifted).value(), scalings(x[0], &x[1..], false));
        assert!(session.pull([(lifted[0], 1.0)], |_| ()).is_err());
        drop(session);
        set_capacity::<f64>(DEFAULT_CAPACITY);
        assert_eq!(
            gradient_array(f, x),
            gradient_array(|[c, x @ ..]| scalings(c, &x, false), x)
        );
    }

    #[test]
    #[should_panic(expected = "outside the call")]
    fn a_stale_block_panics() {
        let mut kept = None;
        let _ = gradient_array(
            |[a]| {
                kept = Var::keep(
                    core::iter::once(a),
                    core::iter::once(a),
                    core::iter::once(3),
                );
                a
            },
            [1.0f64],
        );
        let _ = gradient_array(|[b]| scaled(b, kept, &[b])[0], [2.0f64]);
    }

    #[test]
    fn entries_are_32_bytes_in_f64() {
        assert_eq!(size_of::<Node<f64>>(), 32);
        assert_eq!(size_of::<Node<f32>>(), 20);
        assert_eq!(size_of::<Node<Fp>>(), 32);
        assert_eq!(size_of::<Node<Dual<f64, 1>>>(), 48);
        assert_eq!(size_of::<Var<f64>>(), 16);
    }

    #[test]
    fn a_product_rule() {
        // Exact in every part (Miri gives the transcendental functions other last bits).
        let (y, g) = gradient_array(|[a, b]| a * b + a.sqrt(), [4.0f64, 3.0]);
        assert_eq!(y, 14.0);
        assert_eq!(g, [3.25, 4.0]);
        // Two inputs, a product, a root and a sum.
        assert_eq!(usage::<f64>().operations, 5);
        assert_eq!(usage::<f64>().bytes, 5 * 40);
    }

    /// The product of two complex numbers as a kernel with its adjoint (ADR-070): what a
    /// generated kernel hands to the tape under `adjoint kernels;`.
    struct ComplexProduct;

    impl AdjointKernel<4, 2> for ComplexProduct {
        fn forward<T: Coef>(&[a, b, c, d]: &[T; 4]) -> [T; 2] {
            [a * c - b * d, a * d + b * c]
        }
        fn adjoint<T: Coef>(&[a, b, c, d]: &[T; 4], &[p, q]: &[T; 2]) -> [T; 4] {
            [p * c + q * d, q * c - p * d, p * a + q * b, q * a - p * b]
        }
    }

    /// `|z w z|²` of two complex numbers, the products as calls or operation by operation.
    fn squares<T: Coef>(x: [T; 4], calls: bool) -> T {
        let product = |x: &[T; 4]| {
            if calls {
                T::recorded_call::<ComplexProduct, 4, 2>(x)
            } else {
                ComplexProduct::forward(x)
            }
        };
        let [z0, z1, w0, w1] = x;
        let [u0, u1] = product(&[z0, z1, w0, w1]);
        // The second call reads an input twice, an output of the first and a constant.
        let [v0, v1] = product(&[u0, u1, z0, T::from_i64(2)]);
        v0 * v0 + v1 * v1 + z1
    }

    #[test]
    fn a_call_is_one_entry_and_the_same_gradient() {
        let x = [1.5f64, -0.5, 2.0, 0.25];
        let (plain, by_operations) = gradient_array(|x| squares(x, false), x);
        // Four inputs; two products of 4 multiplications and 2 sums; 2 squares and 2 sums.
        assert_eq!(usage::<f64>().operations, 4 + 12 + 4);
        let (value, by_calls) = gradient_array(|x| squares(x, true), x);
        assert_eq!(value, plain);
        assert_eq!(by_calls, by_operations);
        // Four inputs; two calls of 2 outputs and an entry each; 2 squares and 2 sums.
        let used = usage::<f64>();
        assert_eq!(used.operations, 4 + 6 + 4);
        // Beside the entries: per call a pointer, two numbers, and 4 values and 4 indices.
        assert_eq!(used.bytes, 14 * 40 + 2 * (size_of::<Call<f64>>() + 4 * 12));
        // The depth counts a call as one operation: two calls, a square and two sums.
        let session = Session::<f64>::open(4);
        let y = squares(core::array::from_fn(|k| session.input(k, x[k])), true);
        assert_eq!(session.depth(y), 5);
        drop(session);
        // Constants in, constants out, and nothing recorded.
        let (_, zero) = gradient_array(
            |[a]| {
                let [p, _] = Var::recorded_call::<ComplexProduct, 4, 2>(&[Var::from(3.0); 4]);
                assert_eq!(p.value(), 0.0);
                a + p
            },
            [1.0f64],
        );
        assert_eq!(zero, [1.0]);
        assert_eq!(usage::<f64>().operations, 2);
    }

    #[test]
    fn calls_under_second_derivatives_and_exactly() {
        // Forward over reverse: the kernel and its adjoint on dual numbers.
        type D = Dual<f64, 1>;
        let x = [1.5f64, -0.5, 2.0, 0.25];
        let second = |calls: bool| {
            let session = Session::<D>::open(4);
            let lifted = core::array::from_fn(|k| session.input(k, D::new(x[k], [1.0 + k as f64])));
            let y = squares(lifted, calls);
            session.pull([(y, D::one())], <[D]>::to_vec).expect("room")
        };
        assert_eq!(second(true), second(false));
        // Exactly, over a prime field.
        let x = [3, 5, 7, 11].map(Fp::from_i64);
        let (_, by_operations) = gradient_array(|x| squares(x, false), x);
        let (_, by_calls) = gradient_array(|x| squares(x, true), x);
        assert_eq!(by_calls, by_operations);
    }

    #[test]
    fn a_call_that_does_not_fit_fills_the_tape() {
        let x = [1.5f64, -0.5, 2.0, 0.25];
        // Room for the inputs and the first call, not for the second.
        set_capacity::<f64>(8 * 40 + size_of::<Call<f64>>() + 4 * 12);
        let session = Session::<f64>::open(4);
        let y = squares(core::array::from_fn(|k| session.input(k, x[k])), true);
        assert_eq!(y.value(), squares(x, false));
        assert!(session.pull([(y, 1.0)], |_| ()).is_err());
        drop(session);
        set_capacity::<f64>(DEFAULT_CAPACITY);
        let (_, g) = gradient_array(|x| squares(x, true), x);
        assert_eq!(g, gradient_array(|x| squares(x, false), x).1);
    }

    #[test]
    fn a_recorded_zero_is_not_the_constant_zero() {
        let (y, g) = gradient_array(
            |[a, b]| {
                let product = a * b;
                assert_eq!(product.value(), 0.0);
                // What a sparse solver asks before it skips an entry.
                assert_ne!(product, Var::zero());
                assert_ne!(a, b);
                assert_eq!(Var::from(0.0), Var::<f64>::zero());
                product
            },
            [0.0f64, 3.0],
        );
        assert_eq!((y, g), (0.0, [3.0, 0.0]));
    }

    #[test]
    fn the_allocation_is_kept_and_released() {
        let _ = gradient_array(|[a]| (0..100).fold(a, |s, _| s * a), [1.5f64]);
        let kept = f64::with_tape(|t| t.nodes.capacity());
        assert!(kept >= 101);
        let _ = gradient_array(|[a]| a * a, [1.5f64]);
        assert_eq!(f64::with_tape(|t| t.nodes.capacity()), kept);
        release::<f64>();
        assert_eq!(f64::with_tape(|t| t.nodes.capacity()), 0);
    }

    #[test]
    #[should_panic(expected = "inside another")]
    fn nesting_on_one_tape_panics() {
        let _ = gradient_array(
            |[a]| {
                let (inner, _) = gradient_array(|[b]| b * b, [a.value()]);
                a * Var::from(inner)
            },
            [1.0f64],
        );
    }

    #[test]
    #[should_panic(expected = "outside the call")]
    fn a_stale_value_panics() {
        let mut kept = None;
        let _ = gradient_array(
            |[a]| {
                kept = Some(a);
                a
            },
            [1.0f64],
        );
        let _ = gradient_array(|[b]| b * kept.unwrap(), [2.0f64]);
    }
}
