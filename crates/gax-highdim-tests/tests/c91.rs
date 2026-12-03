//! Cl(9,1) on a null basis: eight Euclidean directions and the null pair `eo`, `ei` with
//! `eo · ei = −1` (the conformal model of eight dimensions; the spacetime of the superstring by
//! signature). Its blade products are not a closed form: the generator's remembered recursion
//! (ADR-059).
//!
//! Declared with `no Multivector;` and only vectors, bivectors and their complements (ADR-060):
//! so(n)'s bracket and its action on vectors, the outer and inner products, the duals, and
//! the reflections of the unit vectors, exactly over `ℤ/p` (`common::lie`).

mod common;

gax::algebra! {
    algebra c91 "Cl(9,1) on a null basis: eight Euclidean directions and the null pair eo, ei.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1, eo = 0, ei = 0;
    metric eo ei = -1;
    no Multivector;
    kind Scalar = [1];
    versor Vector = [e1, e2, e3, e4, e5, e6, e7, e8, eo, ei];
    kind Bivector = [e12, e13, e23, e14, e24, e34, e15, e25, e35, e45, e16, e26, e36, e46, e56, e17, e27, e37, e47, e57, e67, e18, e28, e38, e48, e58, e68, e78, e1o, e2o, e3o, e4o, e5o, e6o, e7o, e8o, e1i, e2i, e3i, e4i, e5i, e6i, e7i, e8i, eoi];
    kind Antibivector = [e12345678, e1234567o, e1234568o, e1234578o, e1234678o, e1235678o, e1245678o, e1345678o, e2345678o, e1234567i, e1234568i, e1234578i, e1234678i, e1235678i, e1245678i, e1345678i, e2345678i, e123456oi, e123457oi, e123467oi, e123567oi, e124567oi, e134567oi, e234567oi, e123458oi, e123468oi, e123568oi, e124568oi, e134568oi, e234568oi, e123478oi, e123578oi, e124578oi, e134578oi, e234578oi, e123678oi, e124678oi, e134678oi, e234678oi, e125678oi, e135678oi, e235678oi, e145678oi, e245678oi, e345678oi];
    kind Antivector = [e12345678o, e12345678i, e1234567oi, e1234568oi, e1234578oi, e1234678oi, e1235678oi, e1245678oi, e1345678oi, e2345678oi];
    kind Pseudoscalar = [e12345678oi];
}

lie_checks!(c91, checks);
