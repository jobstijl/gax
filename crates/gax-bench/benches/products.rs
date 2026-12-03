//! The geometric product as a product of matrices (`matrix products;`, ADR-062) against the
//! table of terms, for the dense kinds of `R(n,0)`, `n` from 4 to 9: the even part and the
//! whole algebra. Hypothesis H4 (docs/design.md), and the timings the rule of
//! `matrix products;` comes from (docs/performance.md, "Products in matrices").
//!
//! Each algebra is declared twice, with its products as tables and with
//! `matrix products always;`, so both run in one binary, in turn. The dense kinds of CGA3D and
//! CSTA run against the standard algebras' own products.
//!
//! `RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench products`.
#![allow(missing_docs)] // `criterion_group!` generates an undocumented function

use criterion::{Criterion, criterion_group};
use std::hint::black_box;

/// An algebra twice: `$table` with every product a table of terms, `$matrices` with every
/// geometric product a product of matrices.
macro_rules! both {
    ($table:ident, $matrices:ident; $($body:tt)*) => {
        gax::algebra! {
            algebra $table "A benchmark algebra; its products are tables of terms.";
            $($body)*
        }
        gax::algebra! {
            algebra $matrices "The same algebra; its geometric products are products of matrices.";
            $($body)*
            matrix products always;
        }
    };
}

// R(4,0), the even part: 8 coefficients, two copies of the quaternions.
both! {
    r4e_table, r4e_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e23, e24, e34, e1234];
}

// R(4,0), the whole algebra: 16 coefficients, 2 × 2 quaternion matrices.
both! {
    r4w_table, r4w_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Whole = [1, e1, e2, e3, e4, e12, e13, e14, e23, e24, e34, e123, e124, e134, e234,
        e1234];
}

// R(5,0), the even part: 16 coefficients, 2 × 2 quaternion matrices.
both! {
    r5e_table, r5e_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e23, e24, e25, e34, e35, e45, e1234, e1235, e1245,
        e1345, e2345];
}

// R(5,0), the whole algebra: 32 coefficients, two blocks of 2 × 2 quaternion matrices.
both! {
    r5w_table, r5w_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Whole = [1, e1, e2, e3, e4, e5, e12, e13, e14, e15, e23, e24, e25, e34, e35, e45, e123,
        e124, e125, e134, e135, e145, e234, e235, e245, e345, e1234, e1235, e1245, e1345, e2345,
        e12345];
}

// R(6,0), the even part: 32 coefficients, 4 × 4 complex matrices.
both! {
    r6e_table, r6e_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e23, e24, e25, e26, e34, e35, e36, e45, e46, e56,
        e1234, e1235, e1236, e1245, e1246, e1256, e1345, e1346, e1356, e1456, e2345, e2346,
        e2356, e2456, e3456, e123456];
}

// R(6,0), the whole algebra: 64 coefficients, 4 × 4 quaternion matrices.
both! {
    r6w_table, r6w_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Whole = [1, e1, e2, e3, e4, e5, e6, e12, e13, e14, e15, e16, e23, e24, e25, e26, e34,
        e35, e36, e45, e46, e56, e123, e124, e125, e126, e134, e135, e136, e145, e146, e156,
        e234, e235, e236, e245, e246, e256, e345, e346, e356, e456, e1234, e1235, e1236, e1245,
        e1246, e1256, e1345, e1346, e1356, e1456, e2345, e2346, e2356, e2456, e3456, e12345,
        e12346, e12356, e12456, e13456, e23456, e123456];
}

// R(7,0), the even part: 64 coefficients, 8 × 8 real matrices.
both! {
    r7e_table, r7e_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e17, e23, e24, e25, e26, e27, e34, e35, e36, e37,
        e45, e46, e47, e56, e57, e67, e1234, e1235, e1236, e1237, e1245, e1246, e1247, e1256,
        e1257, e1267, e1345, e1346, e1347, e1356, e1357, e1367, e1456, e1457, e1467, e1567,
        e2345, e2346, e2347, e2356, e2357, e2367, e2456, e2457, e2467, e2567, e3456, e3457,
        e3467, e3567, e4567, e123456, e123457, e123467, e123567, e124567, e134567, e234567];
}

// R(7,0), the whole algebra: 128 coefficients, 8 × 8 complex matrices.
both! {
    r7w_table, r7w_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Whole = [1, e1, e2, e3, e4, e5, e6, e7, e12, e13, e14, e15, e16, e17, e23, e24, e25,
        e26, e27, e34, e35, e36, e37, e45, e46, e47, e56, e57, e67, e123, e124, e125, e126,
        e127, e134, e135, e136, e137, e145, e146, e147, e156, e157, e167, e234, e235, e236,
        e237, e245, e246, e247, e256, e257, e267, e345, e346, e347, e356, e357, e367, e456,
        e457, e467, e567, e1234, e1235, e1236, e1237, e1245, e1246, e1247, e1256, e1257, e1267,
        e1345, e1346, e1347, e1356, e1357, e1367, e1456, e1457, e1467, e1567, e2345, e2346,
        e2347, e2356, e2357, e2367, e2456, e2457, e2467, e2567, e3456, e3457, e3467, e3567,
        e4567, e12345, e12346, e12347, e12356, e12357, e12367, e12456, e12457, e12467, e12567,
        e13456, e13457, e13467, e13567, e14567, e23456, e23457, e23467, e23567, e24567, e34567,
        e123456, e123457, e123467, e123567, e124567, e134567, e234567, e1234567];
}

// R(8,0), the even part: 128 coefficients, two blocks of 8 × 8 real matrices.
both! {
    r8e_table, r8e_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e17, e18, e23, e24, e25, e26, e27, e28, e34, e35,
        e36, e37, e38, e45, e46, e47, e48, e56, e57, e58, e67, e68, e78, e1234, e1235, e1236,
        e1237, e1238, e1245, e1246, e1247, e1248, e1256, e1257, e1258, e1267, e1268, e1278,
        e1345, e1346, e1347, e1348, e1356, e1357, e1358, e1367, e1368, e1378, e1456, e1457,
        e1458, e1467, e1468, e1478, e1567, e1568, e1578, e1678, e2345, e2346, e2347, e2348,
        e2356, e2357, e2358, e2367, e2368, e2378, e2456, e2457, e2458, e2467, e2468, e2478,
        e2567, e2568, e2578, e2678, e3456, e3457, e3458, e3467, e3468, e3478, e3567, e3568,
        e3578, e3678, e4567, e4568, e4578, e4678, e5678, e123456, e123457, e123458, e123467,
        e123468, e123478, e123567, e123568, e123578, e123678, e124567, e124568, e124578,
        e124678, e125678, e134567, e134568, e134578, e134678, e135678, e145678, e234567,
        e234568, e234578, e234678, e235678, e245678, e345678, e12345678];
}

// R(8,0), the whole algebra: 256 coefficients, 16 × 16 real matrices.
both! {
    r8w_table, r8w_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Whole = [1, e1, e2, e3, e4, e5, e6, e7, e8, e12, e13, e14, e15, e16, e17, e18, e23,
        e24, e25, e26, e27, e28, e34, e35, e36, e37, e38, e45, e46, e47, e48, e56, e57, e58,
        e67, e68, e78, e123, e124, e125, e126, e127, e128, e134, e135, e136, e137, e138, e145,
        e146, e147, e148, e156, e157, e158, e167, e168, e178, e234, e235, e236, e237, e238,
        e245, e246, e247, e248, e256, e257, e258, e267, e268, e278, e345, e346, e347, e348,
        e356, e357, e358, e367, e368, e378, e456, e457, e458, e467, e468, e478, e567, e568,
        e578, e678, e1234, e1235, e1236, e1237, e1238, e1245, e1246, e1247, e1248, e1256, e1257,
        e1258, e1267, e1268, e1278, e1345, e1346, e1347, e1348, e1356, e1357, e1358, e1367,
        e1368, e1378, e1456, e1457, e1458, e1467, e1468, e1478, e1567, e1568, e1578, e1678,
        e2345, e2346, e2347, e2348, e2356, e2357, e2358, e2367, e2368, e2378, e2456, e2457,
        e2458, e2467, e2468, e2478, e2567, e2568, e2578, e2678, e3456, e3457, e3458, e3467,
        e3468, e3478, e3567, e3568, e3578, e3678, e4567, e4568, e4578, e4678, e5678, e12345,
        e12346, e12347, e12348, e12356, e12357, e12358, e12367, e12368, e12378, e12456, e12457,
        e12458, e12467, e12468, e12478, e12567, e12568, e12578, e12678, e13456, e13457, e13458,
        e13467, e13468, e13478, e13567, e13568, e13578, e13678, e14567, e14568, e14578, e14678,
        e15678, e23456, e23457, e23458, e23467, e23468, e23478, e23567, e23568, e23578, e23678,
        e24567, e24568, e24578, e24678, e25678, e34567, e34568, e34578, e34678, e35678, e45678,
        e123456, e123457, e123458, e123467, e123468, e123478, e123567, e123568, e123578,
        e123678, e124567, e124568, e124578, e124678, e125678, e134567, e134568, e134578,
        e134678, e135678, e145678, e234567, e234568, e234578, e234678, e235678, e245678,
        e345678, e1234567, e1234568, e1234578, e1234678, e1235678, e1245678, e1345678, e2345678,
        e12345678];
}

// R(9,0), the even part: 256 coefficients, 16 × 16 real matrices.
both! {
    r9e_table, r9e_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1, e9 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Even = [1, e12, e13, e14, e15, e16, e17, e18, e19, e23, e24, e25, e26, e27, e28, e29,
        e34, e35, e36, e37, e38, e39, e45, e46, e47, e48, e49, e56, e57, e58, e59, e67, e68,
        e69, e78, e79, e89, e1234, e1235, e1236, e1237, e1238, e1239, e1245, e1246, e1247,
        e1248, e1249, e1256, e1257, e1258, e1259, e1267, e1268, e1269, e1278, e1279, e1289,
        e1345, e1346, e1347, e1348, e1349, e1356, e1357, e1358, e1359, e1367, e1368, e1369,
        e1378, e1379, e1389, e1456, e1457, e1458, e1459, e1467, e1468, e1469, e1478, e1479,
        e1489, e1567, e1568, e1569, e1578, e1579, e1589, e1678, e1679, e1689, e1789, e2345,
        e2346, e2347, e2348, e2349, e2356, e2357, e2358, e2359, e2367, e2368, e2369, e2378,
        e2379, e2389, e2456, e2457, e2458, e2459, e2467, e2468, e2469, e2478, e2479, e2489,
        e2567, e2568, e2569, e2578, e2579, e2589, e2678, e2679, e2689, e2789, e3456, e3457,
        e3458, e3459, e3467, e3468, e3469, e3478, e3479, e3489, e3567, e3568, e3569, e3578,
        e3579, e3589, e3678, e3679, e3689, e3789, e4567, e4568, e4569, e4578, e4579, e4589,
        e4678, e4679, e4689, e4789, e5678, e5679, e5689, e5789, e6789, e123456, e123457,
        e123458, e123459, e123467, e123468, e123469, e123478, e123479, e123489, e123567,
        e123568, e123569, e123578, e123579, e123589, e123678, e123679, e123689, e123789,
        e124567, e124568, e124569, e124578, e124579, e124589, e124678, e124679, e124689,
        e124789, e125678, e125679, e125689, e125789, e126789, e134567, e134568, e134569,
        e134578, e134579, e134589, e134678, e134679, e134689, e134789, e135678, e135679,
        e135689, e135789, e136789, e145678, e145679, e145689, e145789, e146789, e156789,
        e234567, e234568, e234569, e234578, e234579, e234589, e234678, e234679, e234689,
        e234789, e235678, e235679, e235689, e235789, e236789, e245678, e245679, e245689,
        e245789, e246789, e256789, e345678, e345679, e345689, e345789, e346789, e356789,
        e456789, e12345678, e12345679, e12345689, e12345789, e12346789, e12356789, e12456789,
        e13456789, e23456789];
}

// R(9,0), the whole algebra: 512 coefficients, two blocks of 16 × 16 real matrices.
both! {
    r9w_table, r9w_matrices;
    basis e1 = 1, e2 = 1, e3 = 1, e4 = 1, e5 = 1, e6 = 1, e7 = 1, e8 = 1, e9 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Whole = [1, e1, e2, e3, e4, e5, e6, e7, e8, e9, e12, e13, e14, e15, e16, e17, e18, e19,
        e23, e24, e25, e26, e27, e28, e29, e34, e35, e36, e37, e38, e39, e45, e46, e47, e48,
        e49, e56, e57, e58, e59, e67, e68, e69, e78, e79, e89, e123, e124, e125, e126, e127,
        e128, e129, e134, e135, e136, e137, e138, e139, e145, e146, e147, e148, e149, e156,
        e157, e158, e159, e167, e168, e169, e178, e179, e189, e234, e235, e236, e237, e238,
        e239, e245, e246, e247, e248, e249, e256, e257, e258, e259, e267, e268, e269, e278,
        e279, e289, e345, e346, e347, e348, e349, e356, e357, e358, e359, e367, e368, e369,
        e378, e379, e389, e456, e457, e458, e459, e467, e468, e469, e478, e479, e489, e567,
        e568, e569, e578, e579, e589, e678, e679, e689, e789, e1234, e1235, e1236, e1237, e1238,
        e1239, e1245, e1246, e1247, e1248, e1249, e1256, e1257, e1258, e1259, e1267, e1268,
        e1269, e1278, e1279, e1289, e1345, e1346, e1347, e1348, e1349, e1356, e1357, e1358,
        e1359, e1367, e1368, e1369, e1378, e1379, e1389, e1456, e1457, e1458, e1459, e1467,
        e1468, e1469, e1478, e1479, e1489, e1567, e1568, e1569, e1578, e1579, e1589, e1678,
        e1679, e1689, e1789, e2345, e2346, e2347, e2348, e2349, e2356, e2357, e2358, e2359,
        e2367, e2368, e2369, e2378, e2379, e2389, e2456, e2457, e2458, e2459, e2467, e2468,
        e2469, e2478, e2479, e2489, e2567, e2568, e2569, e2578, e2579, e2589, e2678, e2679,
        e2689, e2789, e3456, e3457, e3458, e3459, e3467, e3468, e3469, e3478, e3479, e3489,
        e3567, e3568, e3569, e3578, e3579, e3589, e3678, e3679, e3689, e3789, e4567, e4568,
        e4569, e4578, e4579, e4589, e4678, e4679, e4689, e4789, e5678, e5679, e5689, e5789,
        e6789, e12345, e12346, e12347, e12348, e12349, e12356, e12357, e12358, e12359, e12367,
        e12368, e12369, e12378, e12379, e12389, e12456, e12457, e12458, e12459, e12467, e12468,
        e12469, e12478, e12479, e12489, e12567, e12568, e12569, e12578, e12579, e12589, e12678,
        e12679, e12689, e12789, e13456, e13457, e13458, e13459, e13467, e13468, e13469, e13478,
        e13479, e13489, e13567, e13568, e13569, e13578, e13579, e13589, e13678, e13679, e13689,
        e13789, e14567, e14568, e14569, e14578, e14579, e14589, e14678, e14679, e14689, e14789,
        e15678, e15679, e15689, e15789, e16789, e23456, e23457, e23458, e23459, e23467, e23468,
        e23469, e23478, e23479, e23489, e23567, e23568, e23569, e23578, e23579, e23589, e23678,
        e23679, e23689, e23789, e24567, e24568, e24569, e24578, e24579, e24589, e24678, e24679,
        e24689, e24789, e25678, e25679, e25689, e25789, e26789, e34567, e34568, e34569, e34578,
        e34579, e34589, e34678, e34679, e34689, e34789, e35678, e35679, e35689, e35789, e36789,
        e45678, e45679, e45689, e45789, e46789, e56789, e123456, e123457, e123458, e123459,
        e123467, e123468, e123469, e123478, e123479, e123489, e123567, e123568, e123569,
        e123578, e123579, e123589, e123678, e123679, e123689, e123789, e124567, e124568,
        e124569, e124578, e124579, e124589, e124678, e124679, e124689, e124789, e125678,
        e125679, e125689, e125789, e126789, e134567, e134568, e134569, e134578, e134579,
        e134589, e134678, e134679, e134689, e134789, e135678, e135679, e135689, e135789,
        e136789, e145678, e145679, e145689, e145789, e146789, e156789, e234567, e234568,
        e234569, e234578, e234579, e234589, e234678, e234679, e234689, e234789, e235678,
        e235679, e235689, e235789, e236789, e245678, e245679, e245689, e245789, e246789,
        e256789, e345678, e345679, e345689, e345789, e346789, e356789, e456789, e1234567,
        e1234568, e1234569, e1234578, e1234579, e1234589, e1234678, e1234679, e1234689,
        e1234789, e1235678, e1235679, e1235689, e1235789, e1236789, e1245678, e1245679,
        e1245689, e1245789, e1246789, e1256789, e1345678, e1345679, e1345689, e1345789,
        e1346789, e1356789, e1456789, e2345678, e2345679, e2345689, e2345789, e2346789,
        e2356789, e2456789, e3456789, e12345678, e12345679, e12345689, e12345789, e12346789,
        e12356789, e12456789, e13456789, e23456789, e123456789];
}

// CGA3D's scalars, even part and multivectors as `gax::cga3d` declares them (the same blades in
// the same order): 2 × 2 quaternion and 4 × 4 complex matrices.
gax::algebra! {
    algebra cga3d_matrices "CGA3D's dense kinds; their geometric products are products of matrices.";
    basis e1 = 1, e2 = 1, e3 = 1, eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1];
    kind Even = [1, e23, e31, e12, e1o, e2o, e3o, e1i, e2i, e3i, eoi, e23oi, e31oi, e12oi, e123o,
        e123i];
    kind Multivector = [1, e1, e2, e3, eo, ei, e23, e31, e12, e1o, e2o, e3o, e1i, e2i, e3i, eoi,
        e23o, e31o, e12o, e23i, e31i, e12i, e1oi, e2oi, e3oi, e123, e23oi, e31oi, e12oi, e123o,
        e123i, e123oi];
    matrix products always;
}

// CSTA's scalars, even part and multivectors as `gax::csta` declares them: 4 × 4 complex and
// 8 × 8 real matrices.
gax::algebra! {
    algebra csta_matrices "CSTA's dense kinds; their geometric products are products of matrices.";
    basis e1 = 1, e2 = 1, e3 = 1, e4 = -1, eo = 0, ei = 0;
    metric eo ei = -1;
    kind Scalar = [1];
    kind Even = [1, e23, e31, e12, e41, e42, e43, e1o, e2o, e3o, e4o, e1i, e2i, e3i, e4i, eoi,
        e1234, e234o, e314o, e124o, e123o, e234i, e314i, e124i, e123i, e23oi, e31oi, e12oi,
        e41oi, e42oi, e43oi, e1234oi];
    kind Multivector = [1, e1, e2, e3, e4, eo, ei, e23, e31, e12, e41, e42, e43, e1o, e2o, e3o,
        e4o, e1i, e2i, e3i, e4i, eoi, e234, e314, e124, e123, e23o, e31o, e12o, e41o, e42o,
        e43o, e23i, e31i, e12i, e41i, e42i, e43i, e1oi, e2oi, e3oi, e4oi, e1234, e234o, e314o,
        e124o, e123o, e234i, e314i, e124i, e123i, e23oi, e31oi, e12oi, e41oi, e42oi, e43oi,
        e234oi, e314oi, e124oi, e123oi, e1234o, e1234i, e1234oi];
    matrix products always;
}

/// Coefficients of no particular structure.
fn coeffs<const N: usize>(seed: f64) -> [f64; N] {
    core::array::from_fn(|i| ((i as f64 + seed) * 0.37).sin())
}

/// `a * b` of one kind in one precision, by the table and by the matrices in turn.
macro_rules! pair {
    ($g:ident, $name:literal, $t:ty, $table:ty, $matrices:ty) => {{
        let (a, b) = (coeffs(1.0).map(|x| x as $t), coeffs(2.5).map(|x| x as $t));
        let (ta, tb) = (<$table>::from_coeffs(a), <$table>::from_coeffs(b));
        let (ma, mb) = (<$matrices>::from_coeffs(a), <$matrices>::from_coeffs(b));
        $g.bench_function(concat!($name, ", table"), |bench| {
            bench.iter(|| black_box(ta) * black_box(tb));
        });
        $g.bench_function(concat!($name, ", matrices"), |bench| {
            bench.iter(|| black_box(ma) * black_box(mb));
        });
    }};
}

/// Every pair of the file in one precision.
macro_rules! pairs {
    ($g:ident, $t:ty) => {
        pair!(
            $g,
            "R(4,0) Even * Even",
            $t,
            r4e_table::Even<(), $t>,
            r4e_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "R(4,0) Whole * Whole",
            $t,
            r4w_table::Whole<(), $t>,
            r4w_matrices::Whole<(), $t>
        );
        pair!(
            $g,
            "R(5,0) Even * Even",
            $t,
            r5e_table::Even<(), $t>,
            r5e_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "R(5,0) Whole * Whole",
            $t,
            r5w_table::Whole<(), $t>,
            r5w_matrices::Whole<(), $t>
        );
        pair!(
            $g,
            "R(6,0) Even * Even",
            $t,
            r6e_table::Even<(), $t>,
            r6e_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "R(6,0) Whole * Whole",
            $t,
            r6w_table::Whole<(), $t>,
            r6w_matrices::Whole<(), $t>
        );
        pair!(
            $g,
            "R(7,0) Even * Even",
            $t,
            r7e_table::Even<(), $t>,
            r7e_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "R(7,0) Whole * Whole",
            $t,
            r7w_table::Whole<(), $t>,
            r7w_matrices::Whole<(), $t>
        );
        pair!(
            $g,
            "R(8,0) Even * Even",
            $t,
            r8e_table::Even<(), $t>,
            r8e_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "R(8,0) Whole * Whole",
            $t,
            r8w_table::Whole<(), $t>,
            r8w_matrices::Whole<(), $t>
        );
        pair!(
            $g,
            "R(9,0) Even * Even",
            $t,
            r9e_table::Even<(), $t>,
            r9e_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "R(9,0) Whole * Whole",
            $t,
            r9w_table::Whole<(), $t>,
            r9w_matrices::Whole<(), $t>
        );
    };
}

/// The dense kinds of the two conformal algebras in one precision: the standard algebra's
/// product against the copy's.
macro_rules! conformal {
    ($g:ident, $t:ty) => {
        pair!(
            $g,
            "CGA3D Even * Even",
            $t,
            gax::cga3d::Even<(), $t>,
            cga3d_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "CGA3D Multivector * Multivector",
            $t,
            gax::cga3d::Multivector<(), $t>,
            cga3d_matrices::Multivector<(), $t>
        );
        pair!(
            $g,
            "CSTA Even * Even",
            $t,
            gax::csta::Even<(), $t>,
            csta_matrices::Even<(), $t>
        );
        pair!(
            $g,
            "CSTA Multivector * Multivector",
            $t,
            gax::csta::Multivector<(), $t>,
            csta_matrices::Multivector<(), $t>
        );
    };
}

fn products(c: &mut Criterion) {
    let mut g = c.benchmark_group("matrix: products (f64)");
    pairs!(g, f64);
    g.finish();
    let mut g = c.benchmark_group("matrix: products (f32)");
    pairs!(g, f32);
    g.finish();
    let mut g = c.benchmark_group("matrix: products of the conformal algebras (f64)");
    conformal!(g, f64);
    g.finish();
    let mut g = c.benchmark_group("matrix: products of the conformal algebras (f32)");
    conformal!(g, f32);
    g.finish();
}

criterion_group!(benches, products);

fn main() {
    benches();
    Criterion::default().configure_from_args().final_summary();
}
