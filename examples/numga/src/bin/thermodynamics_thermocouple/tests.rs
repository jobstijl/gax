//! numga's tests of the thermocouple, the checks of its `main()`, and the port's own against
//! the oracle's numbers.

use gax::pga2d::Point;
use gax_numga_examples::shared::thermodynamics_transport::{Drive, Scalar};
use gax_numga_examples::testing::{close, near};

use crate::couple::response;
use crate::scenes::{
    HEIGHT, Hairpin, N_FRAMES, SPACING, hairpin, hairpin_of, lattice, metals, operators, readings,
    states,
};

/// numga's coarse grid.
const COARSE_SPACING: f64 = 0.1;

/// The basis drives `xt xs yt ys`.
fn drives() -> [Drive; 4] {
    [
        Drive::new(1.0, 0.0, 0.0, 0.0),
        Drive::new(0.0, 1.0, 0.0, 0.0),
        Drive::new(0.0, 0.0, 1.0, 0.0),
        Drive::new(0.0, 0.0, 0.0, 1.0),
    ]
}

/// The two readings of a hairpin over `n_frames`.
fn run(hairpin: &Hairpin, n_frames: usize) -> (Vec<Scalar>, Vec<Scalar>) {
    let (loss, storage) = operators(hairpin, &hairpin.feet[1]);
    readings(hairpin, &states(hairpin, &loss, &storage, n_frames))
}

/// numga's `test_response_symmetry_and_dissipation`: each metal's response is its own
/// adjugate, and its dissipation on the four basis drives is positive.
#[test]
fn response_symmetry_and_dissipation() {
    for carriers in metals() {
        let r = response(&carriers);
        assert!(near(r.adjugate(), r, 1e-12), "{r:?}");
        for drive in drives() {
            assert!((drive & r.of(drive)).s() > 0.0);
        }
    }
}

/// The responses' pairings with the basis drives are the oracle's (`db & response(da)` in
/// numga, exact small numbers): the charge conductance one, the electrons' entropy per charge
/// off the diagonal, and the entropy conductance with the lattice's share. The port's check.
#[test]
fn the_responses_are_numgas() {
    let expected = [[1.0, -2.0, 5.0], [1.0, -0.5, 1.25]];
    for (carriers, [charge, cross, heat]) in metals().into_iter().zip(expected) {
        let r = response(&carriers);
        let table = [
            [charge, cross, 0.0, 0.0],
            [cross, heat, 0.0, 0.0],
            [0.0, 0.0, charge, cross],
            [0.0, 0.0, cross, heat],
        ];
        for (a, row) in drives().into_iter().zip(table) {
            for (b, value) in drives().into_iter().zip(row) {
                assert!(close((b & r.of(a)).s(), value, 1e-15));
            }
        }
    }
}

/// numga's `test_seebeck_voltage_matches_peltier_cooling`, on the coarse hairpin over two
/// frames: the foot's voltage per unit heating is the junction's cooling per unit current,
/// and positive. An identity of the discrete operators, so it holds on the crate's
/// triangulation as on scipy's.
#[test]
fn seebeck_voltage_matches_peltier_cooling() {
    let hairpin = hairpin(COARSE_SPACING);
    assert_eq!(hairpin.sheet.places.len(), 180);
    let (voltage, cooling) = run(&hairpin, 2);
    for (v, c) in voltage.iter().zip(&cooling) {
        assert!(near(*v, *c, 1e-9), "{v:?} {c:?}");
    }
    assert!(voltage[1].s() > 0.0);
}

/// The oracle's coarse hairpin: its places, scipy's triangles of them, and the two readings
/// over six frames.
fn fixture() -> (Vec<Point>, Vec<[usize; 3]>, Vec<[f64; 2]>) {
    let mut lines = include_str!("fixture.txt")
        .lines()
        .filter(|l| !l.starts_with('#'));
    let mut block = |name: &str| -> Vec<Vec<f64>> {
        let head = lines.next().expect("a block");
        let count: usize = head
            .strip_prefix(name)
            .unwrap_or_else(|| panic!("expected {name}, found {head}"))
            .trim()
            .parse()
            .expect("a count");
        let numbers = |l: &str| l.split(' ').map(|x| x.parse().expect("a number")).collect();
        lines.by_ref().take(count).map(numbers).collect()
    };
    let places = block("places");
    let faces = block("faces");
    let frames = block("readings");
    (
        places.iter().map(|p| Point::xy(p[0], p[1])).collect(),
        faces
            .iter()
            .map(|f| [f[0] as usize, f[1] as usize, f[2] as usize])
            .collect(),
        frames.iter().map(|r| [r[0], r[1]]).collect(),
    )
}

/// On scipy's triangles of the coarse grid (the oracle's fixture: the cut of each square cell
/// sets the dual cells' areas, and with them the transient) the lattice's places are the
/// oracle's and both readings are numga's over six frames, to `1e-10` of values up to 1.6.
/// The port's check against the oracle.
#[test]
fn the_readings_on_scipys_triangles_are_numgas() {
    let (places, faces, frames) = fixture();
    assert_eq!(lattice(COARSE_SPACING), places);
    let hairpin = hairpin_of(&places, &faces, COARSE_SPACING);
    assert_eq!(hairpin.sheet.topology.len(2), faces.len());
    let (voltage, cooling) = run(&hairpin, frames.len());
    for ((v, c), [voltage, cooling]) in voltage.iter().zip(&cooling).zip(frames) {
        assert!(close(v.s(), voltage, 1e-10), "{} {voltage}", v.s());
        assert!(close(c.s(), cooling, 1e-10), "{} {cooling}", c.s());
    }
}

/// The crate's triangulation of the slotted grids covers the hairpin: two triangles a cell,
/// of the hairpin's area, the slot left out; the feet are the bottom rows of the legs and the
/// junction three vertices. The port's check of the mesh, which scipy does not build here.
#[test]
fn the_hairpin_is_the_slotted_grid() {
    for (spacing, vertices) in [(COARSE_SPACING, 180), (SPACING, 623)] {
        let hairpin = hairpin(spacing);
        let sheet = &hairpin.sheet;
        assert_eq!(sheet.places.len(), vertices);
        let (areas, _) = sheet.triangles();
        // The hairpin: the unit-wide strip less the slot, 0.4 wide and 1.7 high.
        let area = HEIGHT - 0.4 * 1.7;
        assert!(close(areas.sum().s(), area, 1e-12), "{:?}", areas.sum());
        let cells = (area / (spacing * spacing)).round() as usize;
        assert_eq!(sheet.topology.len(2), 2 * cells);
        for a in areas.iter() {
            assert!(close(a.s(), spacing * spacing / 2.0, 1e-12));
        }
        let leg = (0.3 / spacing).round() as usize;
        assert_eq!(hairpin.feet.each_ref().map(Vec::len), [leg + 1, leg + 1]);
        assert_eq!(hairpin.junction.len(), 3);
        let right = hairpin.metals.iter().sum::<usize>();
        assert_eq!(2 * right, hairpin.metals.len());
    }
}

/// The checks of numga's `main()`, at its size (623 vertices, 75 frames): at the end the
/// voltage is the cooling to 2 %, and has settled to 2 % over the last four frames.
#[test]
fn the_full_hairpin_settles() {
    let hairpin = hairpin(SPACING);
    let (voltage, cooling) = run(&hairpin, N_FRAMES);
    let (last, earlier) = (voltage[N_FRAMES - 1].s(), voltage[N_FRAMES - 5].s());
    assert!((last - cooling[N_FRAMES - 1].s()).abs() < 2e-2 * last.abs());
    assert!(
        (last - earlier).abs() < 2e-2 * last.abs(),
        "{last} {earlier}"
    );
    // The identity of the coarse test holds here at every frame too.
    for (v, c) in voltage.iter().zip(&cooling) {
        assert!(near(*v, *c, 1e-9));
    }
}

#[test]
fn a_frame_draws() {
    // The coarse hairpin over a few frames: the drawing reads no more.
    let scene = crate::Scene::new(COARSE_SPACING, 4);
    gax_numga_examples::app::assert_draws_with(crate::draw, &scene, 0.1);
}
