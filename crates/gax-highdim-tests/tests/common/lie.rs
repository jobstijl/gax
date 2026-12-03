//! Checks shared by the 10D to 16D algebras, which declare `no Multivector;` and only vectors,
//! bivectors and their complements (ADR-060): each test file declares its own algebra with the
//! kinds `Scalar`, `Vector` (a versor), `Bivector`, `Antibivector`, `Antivector` and
//! `Pseudoscalar`.
//!
//! The laws are checked exactly, over the prime field `ℤ/p` (`gax::fp::Fp`, `p = 2⁶¹ − 1`): the
//! generated code is generic over the coefficient ring, so each law is a polynomial identity
//! in the samples, of degree at most 8 here, and a uniform sample misses a failure with
//! probability below `2⁻⁵⁷` (Schwartz–Zippel; docs/laws.md, law L).

/// The nanoseconds one call of `f` takes: the best of seven batches, each long enough to time.
pub fn nanoseconds<R>(mut f: impl FnMut() -> R) -> f64 {
    use std::hint::black_box;
    use std::time::Instant;
    let mut calls = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..calls {
            black_box(f());
        }
        if t.elapsed().as_millis() >= 20 || calls >= 1 << 30 {
            break;
        }
        calls *= 4;
    }
    (0..7)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..calls {
                black_box(f());
            }
            t.elapsed().as_secs_f64() * 1e9 / calls as f64
        })
        .fold(f64::INFINITY, f64::min)
}

/// The laws of a grade-limited algebra `$alg`, as the module `$checks`.
#[macro_export]
macro_rules! lie_checks {
    ($alg:ident, $checks:ident) => {
        mod $checks {
            use super::$alg::{Bivector, Vector};
            use gax::fp::Fp as F;
            use gax::kind::Kind;
            use gax::{Coef, Unit};
            use $crate::common::{FieldRng, Rng};

            fn vector(rng: &mut FieldRng) -> Vector<(), F> {
                Vector::from_coeffs(core::array::from_fn(|_| rng.next()))
            }

            fn bivector(rng: &mut FieldRng) -> Bivector<(), F> {
                Bivector::from_coeffs(core::array::from_fn(|_| rng.next()))
            }

            /// A unit vector: a basis vector `u₀` of square 1 reflected in a uniform vector `w`,
            /// `u₀ − 2 (u₀·w)/(w·w) w`, unit exactly in any metric (docs/laws.md, law L).
            fn unit(rng: &mut FieldRng) -> Unit<Vector<(), F>> {
                let basis = |i: usize| {
                    Vector::<(), F>::from_coeffs(core::array::from_fn(|k| {
                        if k == i { F::one() } else { F::zero() }
                    }))
                };
                let u0 = (0..<Vector as Kind>::N)
                    .map(basis)
                    .find(|e| (*e | *e).s() == F::one())
                    .expect("a basis vector of square 1");
                loop {
                    let w = vector(rng);
                    let (d, q) = ((u0 | w).s(), (w | w).s());
                    if d != F::zero() && q != F::zero() {
                        let u = u0 - w.gp(d * q.inv() * F::from_i64(2));
                        assert_eq!((u | u).s(), F::one());
                        break Unit::new_unchecked(u);
                    }
                }
            }

            /// The kinds have the sizes of their grades.
            #[test]
            fn sizes() {
                let n = <Vector as Kind>::N;
                assert!(n >= 10, "a test of the algebras above 9D");
                assert_eq!(<Bivector as Kind>::N, n * (n - 1) / 2);
                assert_eq!(<super::$alg::Antibivector as Kind>::N, n * (n - 1) / 2);
                assert_eq!(<super::$alg::Antivector as Kind>::N, n);
                assert_eq!(<super::$alg::Pseudoscalar as Kind>::N, 1);
            }

            /// so(n)'s bracket, the commutator of bivectors, is a bivector, antisymmetric, and
            /// satisfies the Jacobi identity.
            #[test]
            fn the_bracket_is_a_lie_bracket() {
                let mut rng = FieldRng(0x11e_b4ac);
                for _ in 0..8 {
                    let (a, b, c) = (bivector(&mut rng), bivector(&mut rng), bivector(&mut rng));
                    let ab: Bivector<(), F> = a.commutator(b);
                    assert_eq!(ab, -(b.commutator(a)));
                    assert_ne!(ab, Bivector::zero());
                    let jacobi = a.commutator(b.commutator(c))
                        + b.commutator(c.commutator(a))
                        + c.commutator(a.commutator(b));
                    assert_eq!(jacobi, Bivector::zero());
                }
            }

            /// Bivectors act on vectors by the commutator, `B × v = B ⌊ v = −v ⌋ B`: a
            /// representation of the bracket, by infinitesimal isometries.
            #[test]
            fn bivectors_act_on_vectors() {
                let mut rng = FieldRng(0x11e_ac75);
                for _ in 0..8 {
                    let (a, b) = (bivector(&mut rng), bivector(&mut rng));
                    let (v, w) = (vector(&mut rng), vector(&mut rng));
                    let av: Vector<(), F> = a.commutator(v);
                    assert_eq!(av, a.rc(v));
                    assert_eq!(av, -(v.lc(a)));
                    assert_eq!(
                        a.commutator(b).commutator(v),
                        a.commutator(b.commutator(v)) - b.commutator(a.commutator(v))
                    );
                    assert_eq!((av | w).s() + (v | a.commutator(w)).s(), F::zero());
                }
            }

            /// The outer product of vectors is their commutator, antisymmetric; the inner
            /// product is symmetric; `w ⌋ (u ∧ v) = (w·u) v − (w·v) u`; and Lagrange's
            /// identity, `(u ∧ v)·(u ∧ v) = (u·v)² − u² v²`.
            #[test]
            fn outer_and_inner_products() {
                let mut rng = FieldRng(0x11e_0e11);
                for _ in 0..8 {
                    let (u, v, w) = (vector(&mut rng), vector(&mut rng), vector(&mut rng));
                    let plane: Bivector<(), F> = u ^ v;
                    assert_eq!(plane, -(v ^ u));
                    assert_eq!(u ^ u, Bivector::zero());
                    assert_eq!(u.commutator(v), plane);
                    assert_eq!(u | v, v | u);
                    let (uv, wu, wv) = ((u | v).s(), (w | u).s(), (w | v).s());
                    assert_eq!(w.lc(plane), v.gp(wu) - u.gp(wv));
                    assert_eq!((plane | plane).s(), uv * uv - (u | u).s() * (v | v).s());
                    assert_eq!(plane.scalar_product(plane).s(), (plane | plane).s());
                }
            }

            /// The complement and back; `u ∧ J(v)` is the coefficients' pairing times the unit
            /// volume, whatever the metric; the Hodge dual carries the metric,
            /// `u ∧ ⋆v = (u·v) I` and `a ∧ ⋆b = ⟨a ~b⟩₀ I`; and law S, `a & ⋆b = ⟨a ~b⟩₀`.
            #[test]
            fn duals() {
                let mut rng = FieldRng(0x11e_d0a1);
                for _ in 0..8 {
                    let (u, v) = (vector(&mut rng), vector(&mut rng));
                    let (a, b) = (bivector(&mut rng), bivector(&mut rng));
                    let dual: super::$alg::intrinsic::Antivector<(), F> = v.dual();
                    assert_eq!(dual.undual(), v);
                    let dual: super::$alg::intrinsic::Antibivector<(), F> = a.dual();
                    assert_eq!(dual.undual(), a);
                    let pairing = u.c.iter().zip(v.c).fold(F::zero(), |s, (x, y)| s + *x * y);
                    assert_eq!((u ^ v.dual()).c[0], pairing);
                    assert_eq!((u ^ v.hodge()).c[0], (u | v).s());
                    assert_eq!((a ^ b.hodge()).c[0], a.metric(b).s());
                    assert_eq!((a & b.hodge()).s(), a.metric(b).s());
                    assert_eq!(v.hodge().hodge_inverse(), v);
                    assert_eq!(a.hodge().hodge_inverse(), a);
                }
            }

            /// A unit vector's sandwich (law L): the reflection `x − 2 (u·x) u`, an involution
            /// and an isometry; the outer product and the bracket are equivariant under it; and
            /// the prepared map is the kernel.
            #[test]
            fn reflections() {
                let mut rng = FieldRng(0x11e_4ef1);
                for _ in 0..8 {
                    let u = unit(&mut rng);
                    let (x, y) = (vector(&mut rng), vector(&mut rng));
                    let (a, b) = (bivector(&mut rng), bivector(&mut rng));
                    let ui = u.into_inner();
                    let reflected = u >> x;
                    assert_eq!(reflected, x - ui.gp((ui | x).s() * F::from_i64(2)));
                    assert_eq!(u >> reflected, x);
                    assert_eq!(u << reflected, x);
                    assert_eq!(reflected | (u >> y), x | y);
                    assert_eq!(u >> (x ^ y), reflected ^ (u >> y));
                    assert_eq!(u >> a.commutator(b), (u >> a).commutator(u >> b));
                    assert_eq!(u >> a.commutator(x), (u >> a).commutator(reflected));
                    assert_eq!(gax::Prepare::<Vector>::prepare(u) >> x, reflected);
                    assert_eq!(gax::Prepare::<Bivector>::prepare(u) >> a, u >> a);
                }
            }

            /// In floating point: the same kernels within rounding, and the norm.
            #[test]
            fn in_f64() {
                let mut rng = Rng(0x11e_f64f);
                let mut bivector =
                    || Bivector::<(), f64>::from_coeffs(core::array::from_fn(|_| rng.next()));
                for _ in 0..8 {
                    let (a, b, c) = (bivector(), bivector(), bivector());
                    let jacobi = a.commutator(b.commutator(c))
                        + b.commutator(c.commutator(a))
                        + c.commutator(a.commutator(b));
                    let n = <Bivector as Kind>::N as f64;
                    assert!(
                        jacobi.c.iter().all(|x| x.abs() < 1e-13 * n * n),
                        "{jacobi:?}"
                    );
                    assert!((a.norm_squared() - a.metric(a).s()).abs() < 1e-12 * n);
                }
            }

            /// The stack policy of ADR-060: values and maps are plain arrays on the stack in
            /// every dimension, and the checks above run in a debug build on half a test
            /// thread's stack (1 MiB of the default 2 MiB). A kernel over 1024 terms is a
            /// function of its own, so a caller's frame does not hold its temporaries.
            #[test]
            fn on_half_a_test_threads_stack() {
                std::thread::Builder::new()
                    .stack_size(1 << 20)
                    .spawn(|| {
                        the_bracket_is_a_lie_bracket();
                        bivectors_act_on_vectors();
                        outer_and_inner_products();
                        duals();
                        reflections();
                        in_f64();
                    })
                    .expect("a thread")
                    .join()
                    .expect("the checks pass on 1 MiB of stack");
            }

            /// Kernel timings for docs/performance.md (not a check):
            /// `cargo test --release -- --ignored timings --nocapture`.
            #[test]
            #[ignore = "timings, for docs/performance.md"]
            fn timings() {
                use std::hint::black_box;
                use $crate::common::lie::nanoseconds;
                let mut rng = Rng(0x11e_71e5);
                let mut next = || rng.next();
                let a = Bivector::<(), f64>::from_coeffs(core::array::from_fn(|_| next()));
                let b = Bivector::<(), f64>::from_coeffs(core::array::from_fn(|_| next()));
                let v = Vector::<(), f64>::from_coeffs(core::array::from_fn(|_| next()));
                let w = Vector::<(), f64>::from_coeffs(core::array::from_fn(|_| next()));
                let u = Unit::new_unchecked(v.gp(1.0 / v.norm()));
                let name = stringify!($alg);
                let report = |kernel: &str, ns: f64| println!("timing {name} {kernel}: {ns:.1} ns");
                report(
                    "Bivector x Bivector",
                    nanoseconds(|| black_box(a).commutator(black_box(b))),
                );
                report(
                    "Bivector x Vector",
                    nanoseconds(|| black_box(a).commutator(black_box(v))),
                );
                report(
                    "Vector ^ Vector",
                    nanoseconds(|| black_box(v) ^ black_box(w)),
                );
                report(
                    "Vector | Vector",
                    nanoseconds(|| black_box(v) | black_box(w)),
                );
                report("Bivector.dual()", nanoseconds(|| black_box(a).dual()));
                report(
                    "Unit<Vector> >> Vector",
                    nanoseconds(|| black_box(u) >> black_box(w)),
                );
                report(
                    "Unit<Vector> >> Bivector",
                    nanoseconds(|| black_box(u) >> black_box(a)),
                );
            }
        }
    };
}
