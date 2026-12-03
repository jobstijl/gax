//! Cl(11,3), 14D: ten internal directions with a spacetime of signature (1,3), the
//! setting of so(10) unification with gravity.
//!
//! Declared with `no Multivector;` and only vectors, bivectors and their complements (ADR-060):
//! so(n)'s bracket and its action on vectors, the outer and inner products, the duals, and
//! the reflections of the unit vectors, exactly over `ℤ/p` (`common::lie`).

mod common;

gax::algebra! {
    algebra r113 "Cl(11,3), 14D: vectors, bivectors and their complements.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1, e9 = 1, ea = 1, eb = 1, ec = -1, ed = -1, ee = -1;
    no Multivector;
    kind Scalar = [1];
    versor Vector = [e1, e2, e3, e4, e5, e6, e7, e8, e9, ea, eb, ec, ed, ee];
    kind Bivector = [e12, e13, e23, e14, e24, e34, e15, e25, e35, e45, e16, e26, e36, e46, e56, e17, e27, e37, e47, e57, e67, e18, e28, e38, e48, e58, e68, e78, e19, e29, e39, e49, e59, e69, e79, e89, e1a, e2a, e3a, e4a, e5a, e6a, e7a, e8a, e9a, e1b, e2b, e3b, e4b, e5b, e6b, e7b, e8b, e9b, eab, e1c, e2c, e3c, e4c, e5c, e6c, e7c, e8c, e9c, eac, ebc, e1d, e2d, e3d, e4d, e5d, e6d, e7d, e8d, e9d, ead, ebd, ecd, e1e, e2e, e3e, e4e, e5e, e6e, e7e, e8e, e9e, eae, ebe, ece, ede];
    kind Antibivector = [e123456789abc, e123456789abd, e123456789acd, e123456789bcd, e12345678abcd, e12345679abcd, e12345689abcd, e12345789abcd, e12346789abcd, e12356789abcd, e12456789abcd, e13456789abcd, e23456789abcd, e123456789abe, e123456789ace, e123456789bce, e12345678abce, e12345679abce, e12345689abce, e12345789abce, e12346789abce, e12356789abce, e12456789abce, e13456789abce, e23456789abce, e123456789ade, e123456789bde, e12345678abde, e12345679abde, e12345689abde, e12345789abde, e12346789abde, e12356789abde, e12456789abde, e13456789abde, e23456789abde, e123456789cde, e12345678acde, e12345679acde, e12345689acde, e12345789acde, e12346789acde, e12356789acde, e12456789acde, e13456789acde, e23456789acde, e12345678bcde, e12345679bcde, e12345689bcde, e12345789bcde, e12346789bcde, e12356789bcde, e12456789bcde, e13456789bcde, e23456789bcde, e1234567abcde, e1234568abcde, e1234578abcde, e1234678abcde, e1235678abcde, e1245678abcde, e1345678abcde, e2345678abcde, e1234569abcde, e1234579abcde, e1234679abcde, e1235679abcde, e1245679abcde, e1345679abcde, e2345679abcde, e1234589abcde, e1234689abcde, e1235689abcde, e1245689abcde, e1345689abcde, e2345689abcde, e1234789abcde, e1235789abcde, e1245789abcde, e1345789abcde, e2345789abcde, e1236789abcde, e1246789abcde, e1346789abcde, e2346789abcde, e1256789abcde, e1356789abcde, e2356789abcde, e1456789abcde, e2456789abcde, e3456789abcde];
    kind Antivector = [e123456789abcd, e123456789abce, e123456789abde, e123456789acde, e123456789bcde, e12345678abcde, e12345679abcde, e12345689abcde, e12345789abcde, e12346789abcde, e12356789abcde, e12456789abcde, e13456789abcde, e23456789abcde];
    kind Pseudoscalar = [e123456789abcde];
}

lie_checks!(r113, checks);
