//! Sixteen Euclidean dimensions, R(16,0): so(16), 120 planes.
//!
//! Declared with `no Multivector;` and only vectors, bivectors and their complements (ADR-060):
//! so(n)'s bracket and its action on vectors, the outer and inner products, the duals, and
//! the reflections of the unit vectors, exactly over `ℤ/p` (`common::lie`).

mod common;

gax::algebra! {
    algebra r160 "Euclidean 16D, R(16,0): vectors, bivectors and their complements.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1, e9 = 1, ea = 1, eb = 1, ec = 1, ed = 1, ee = 1, ef = 1, eg = 1;
    no Multivector;
    kind Scalar = [1];
    versor Vector = [e1, e2, e3, e4, e5, e6, e7, e8, e9, ea, eb, ec, ed, ee, ef, eg];
    kind Bivector = [e12, e13, e23, e14, e24, e34, e15, e25, e35, e45, e16, e26, e36, e46, e56, e17, e27, e37, e47, e57, e67, e18, e28, e38, e48, e58, e68, e78, e19, e29, e39, e49, e59, e69, e79, e89, e1a, e2a, e3a, e4a, e5a, e6a, e7a, e8a, e9a, e1b, e2b, e3b, e4b, e5b, e6b, e7b, e8b, e9b, eab, e1c, e2c, e3c, e4c, e5c, e6c, e7c, e8c, e9c, eac, ebc, e1d, e2d, e3d, e4d, e5d, e6d, e7d, e8d, e9d, ead, ebd, ecd, e1e, e2e, e3e, e4e, e5e, e6e, e7e, e8e, e9e, eae, ebe, ece, ede, e1f, e2f, e3f, e4f, e5f, e6f, e7f, e8f, e9f, eaf, ebf, ecf, edf, eef, e1g, e2g, e3g, e4g, e5g, e6g, e7g, e8g, e9g, eag, ebg, ecg, edg, eeg, efg];
    kind Antibivector = [e123456789abcde, e123456789abcdf, e123456789abcef, e123456789abdef, e123456789acdef, e123456789bcdef, e12345678abcdef, e12345679abcdef, e12345689abcdef, e12345789abcdef, e12346789abcdef, e12356789abcdef, e12456789abcdef, e13456789abcdef, e23456789abcdef, e123456789abcdg, e123456789abceg, e123456789abdeg, e123456789acdeg, e123456789bcdeg, e12345678abcdeg, e12345679abcdeg, e12345689abcdeg, e12345789abcdeg, e12346789abcdeg, e12356789abcdeg, e12456789abcdeg, e13456789abcdeg, e23456789abcdeg, e123456789abcfg, e123456789abdfg, e123456789acdfg, e123456789bcdfg, e12345678abcdfg, e12345679abcdfg, e12345689abcdfg, e12345789abcdfg, e12346789abcdfg, e12356789abcdfg, e12456789abcdfg, e13456789abcdfg, e23456789abcdfg, e123456789abefg, e123456789acefg, e123456789bcefg, e12345678abcefg, e12345679abcefg, e12345689abcefg, e12345789abcefg, e12346789abcefg, e12356789abcefg, e12456789abcefg, e13456789abcefg, e23456789abcefg, e123456789adefg, e123456789bdefg, e12345678abdefg, e12345679abdefg, e12345689abdefg, e12345789abdefg, e12346789abdefg, e12356789abdefg, e12456789abdefg, e13456789abdefg, e23456789abdefg, e123456789cdefg, e12345678acdefg, e12345679acdefg, e12345689acdefg, e12345789acdefg, e12346789acdefg, e12356789acdefg, e12456789acdefg, e13456789acdefg, e23456789acdefg, e12345678bcdefg, e12345679bcdefg, e12345689bcdefg, e12345789bcdefg, e12346789bcdefg, e12356789bcdefg, e12456789bcdefg, e13456789bcdefg, e23456789bcdefg, e1234567abcdefg, e1234568abcdefg, e1234578abcdefg, e1234678abcdefg, e1235678abcdefg, e1245678abcdefg, e1345678abcdefg, e2345678abcdefg, e1234569abcdefg, e1234579abcdefg, e1234679abcdefg, e1235679abcdefg, e1245679abcdefg, e1345679abcdefg, e2345679abcdefg, e1234589abcdefg, e1234689abcdefg, e1235689abcdefg, e1245689abcdefg, e1345689abcdefg, e2345689abcdefg, e1234789abcdefg, e1235789abcdefg, e1245789abcdefg, e1345789abcdefg, e2345789abcdefg, e1236789abcdefg, e1246789abcdefg, e1346789abcdefg, e2346789abcdefg, e1256789abcdefg, e1356789abcdefg, e2356789abcdefg, e1456789abcdefg, e2456789abcdefg, e3456789abcdefg];
    kind Antivector = [e123456789abcdef, e123456789abcdeg, e123456789abcdfg, e123456789abcefg, e123456789abdefg, e123456789acdefg, e123456789bcdefg, e12345678abcdefg, e12345679abcdefg, e12345689abcdefg, e12345789abcdefg, e12346789abcdefg, e12356789abcdefg, e12456789abcdefg, e13456789abcdefg, e23456789abcdefg];
    kind Pseudoscalar = [e123456789abcdefg];
}

lie_checks!(r160, checks);
