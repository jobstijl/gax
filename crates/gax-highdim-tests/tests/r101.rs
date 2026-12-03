//! Cl(10,1): the eleven dimensions of M-theory, ten of space and one of time.
//!
//! Declared with `no Multivector;` and only vectors, bivectors and their complements (ADR-060):
//! so(n)'s bracket and its action on vectors, the outer and inner products, the duals, and
//! the reflections of the unit vectors, exactly over `ℤ/p` (`common::lie`).

mod common;

gax::algebra! {
    algebra r101 "Cl(10,1), 11D: vectors, bivectors and their complements.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1, e9 = 1, ea = 1, eb = -1;
    no Multivector;
    kind Scalar = [1];
    versor Vector = [e1, e2, e3, e4, e5, e6, e7, e8, e9, ea, eb];
    kind Bivector = [e12, e13, e23, e14, e24, e34, e15, e25, e35, e45, e16, e26, e36, e46, e56, e17, e27, e37, e47, e57, e67, e18, e28, e38, e48, e58, e68, e78, e19, e29, e39, e49, e59, e69, e79, e89, e1a, e2a, e3a, e4a, e5a, e6a, e7a, e8a, e9a, e1b, e2b, e3b, e4b, e5b, e6b, e7b, e8b, e9b, eab];
    kind Antibivector = [e123456789, e12345678a, e12345679a, e12345689a, e12345789a, e12346789a, e12356789a, e12456789a, e13456789a, e23456789a, e12345678b, e12345679b, e12345689b, e12345789b, e12346789b, e12356789b, e12456789b, e13456789b, e23456789b, e1234567ab, e1234568ab, e1234578ab, e1234678ab, e1235678ab, e1245678ab, e1345678ab, e2345678ab, e1234569ab, e1234579ab, e1234679ab, e1235679ab, e1245679ab, e1345679ab, e2345679ab, e1234589ab, e1234689ab, e1235689ab, e1245689ab, e1345689ab, e2345689ab, e1234789ab, e1235789ab, e1245789ab, e1345789ab, e2345789ab, e1236789ab, e1246789ab, e1346789ab, e2346789ab, e1256789ab, e1356789ab, e2356789ab, e1456789ab, e2456789ab, e3456789ab];
    kind Antivector = [e123456789a, e123456789b, e12345678ab, e12345679ab, e12345689ab, e12345789ab, e12346789ab, e12356789ab, e12456789ab, e13456789ab, e23456789ab];
    kind Pseudoscalar = [e123456789ab];
}

lie_checks!(r101, checks);
