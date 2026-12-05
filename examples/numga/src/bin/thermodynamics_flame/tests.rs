//! numga's tests of the flame, and the port's own against the oracle's numbers
//! (`fixtures/numga_flame.txt`, written by `docs/research/experiments/numga_flame.py`).

use gax::ApproxEq;
use gax::field::Field;
use gax::mesh::Topology;
use gax::pga2d;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::mesh::Mesh;
use gax_numga_examples::testing::{close, larger};

use crate::flame::{Area, Flame, Point, directions, energy, f, h, parcel, reaction, triangles, v};
use crate::scenes::{
    DT, N_RINGS, N_UNSHOWN, activation, burning, disc, flame_on, flame_states, hot_spot, prefactor,
};

/// numga's `test_reaction_conserves_enthalpy`: the enthalpy's plane reads nothing of the
/// reaction's direction.
#[test]
fn reaction_conserves_enthalpy() {
    assert!(close((energy() & reaction()).s(), 0.0, 1e-15));
}

/// numga's `test_burning_runs_and_draws`: its coarse disc of four rings (56 vertices), one
/// step between the frames, the first frame shown drawn. numga asserts nothing of the run;
/// here every parcel keeps its volume and holds finite amounts.
#[test]
fn burning_runs_and_draws() {
    let (topology, places, frames) = flame_states(4, N_UNSHOWN + 1, 1);
    assert_eq!((topology.len(0), places.len(), frames.len()), (56, 56, 1));
    let (parcels, rates) = &frames[0];
    for (parcel, rate) in parcels.iter().zip(rates.iter()) {
        assert_eq!((v() & parcel).s(), 1.0);
        assert!((f() & parcel).s().is_finite() && (h() & parcel).s().is_finite());
        assert!(rate.s() >= 0.0);
    }
    let scene = crate::Scene::new(4, N_UNSHOWN + 1, 1);
    gax_numga_examples::app::assert_draws_with(crate::draw, &scene, 0.0);
}

/// The oracle's small disc: its places, scipy's triangles of them, and the fixture.
fn fixture() -> (Fixture, Topology<3>, Field<pga2d::Point>) {
    let fixture = Fixture::parse(include_str!("../../../fixtures/numga_flame.txt"));
    let places: Field<pga2d::Point> = fixture
        .rows("places")
        .map(|[x, y]| pga2d::Point::xy(x, y))
        .collect();
    let faces: Vec<[usize; 3]> = fixture
        .rows("simplices")
        .map(|face: [f64; 3]| face.map(|v| v as usize))
        .collect();
    let topology = Topology::new(places.len(), &faces).expect("the oracle's triangles");
    (fixture, topology, places)
}

/// The scenario's numbers are numga's, and the crate's disc of staggered rings has numga's
/// places in numga's order (the triangles are the crate's own Delaunay's).
#[test]
fn the_disc_and_the_mixture_are_numgas() {
    let (fixture, topology, places) = fixture();
    assert_eq!(fixture.numbers("energy_reaction"), [0.0]);
    assert!(close(activation(), fixture.numbers("activation")[0], 1e-13));
    let oracle = fixture.numbers("prefactor")[0];
    assert!(close(prefactor(), oracle, 1e-15 * oracle));
    let mesh = Mesh::concentric_disk(&[2.0], 6);
    assert_eq!(mesh.vertices.len(), places.len());
    let off = mesh
        .vertices
        .iter()
        .zip(places.iter())
        .map(|(mine, numgas)| (pga2d::Point::xy(mine.e1(), mine.e2()) - numgas).ideal_norm())
        .fold(0.0, larger);
    assert!(off < 1e-14, "{off}");
    assert_eq!(mesh.faces.len(), topology.len(2));
}

/// On scipy's triangles the areas, the vertex cells and the corners' gradients are numga's,
/// the areas with numga's sign (the six-way join's, positive for counter-clockwise corners).
#[test]
fn the_triangles_are_numgas() {
    let (fixture, topology, places) = fixture();
    let vertices = places.map(|place| place.include::<Point>());
    let (areas, gradients, dual_areas) = triangles(&topology, &vertices);
    let numbers = |field: &Field<Area>| -> Vec<f64> { field.iter().map(|a| a.s()).collect() };
    let off = |mine: Vec<f64>, numgas: &[f64]| {
        assert_eq!(mine.len(), numgas.len());
        let errors = mine.iter().zip(numgas).map(|(a, b)| (a - b).abs());
        errors.fold(0.0, larger)
    };
    assert!(off(numbers(&areas), fixture.numbers("areas")) < 1e-15);
    assert!(off(numbers(&dual_areas), fixture.numbers("dual_areas")) < 1e-15);
    // The fixture lists corner by corner, face by face, the readings along x and y.
    let [across, up] = directions();
    let read: Vec<f64> = gradients
        .iter()
        .flat_map(|corner| corner.iter())
        .flat_map(|gradient| [(gradient & across).s(), (gradient & up).s()])
        .collect();
    assert!(off(read, fixture.numbers("gradients")) < 1e-13);
    // The disc's area, and the same shared out among the vertex cells.
    let sum = |field: &Field<Area>| field.sum().s();
    assert!(close(sum(&areas), sum(&dual_areas), 1e-14));
}

/// The oracle's run: one smooth spark on the small disc, the scenario's mixture and step.
fn oracle_run() -> (Fixture, Flame, Field<Point>) {
    let (fixture, topology, places) = fixture();
    let flame = flame_on(&topology, &places, DT);
    let parcels = fixture
        .numbers("burnt_fraction")
        .iter()
        .map(|&burnt| parcel(burnt))
        .collect();
    (fixture, flame, parcels)
}

/// A field of parcels by its readings of volume, fuel and heat, vertex by vertex.
fn by_quantities(parcels: &Field<Point>) -> Vec<f64> {
    parcels
        .iter()
        .flat_map(|p| [v(), f(), h()].map(|plane| (plane & p).s()))
        .collect()
}

/// On scipy's triangles the burning is numga's: every parcel's volume, fuel and heat and
/// every reaction rate at three frames 40 steps apart, as the spark ignites the disc (the
/// heat rises to 1.5 and the rates to 27). The port's check against the oracle.
#[test]
fn the_burning_is_numgas() {
    let (fixture, flame, parcels) = oracle_run();
    let frames = burning(&flame, parcels, 3, 40);
    for (frame, (parcels, rates)) in frames.iter().enumerate() {
        let off = |mine: Vec<f64>, key: &str| {
            let numgas = fixture.numbers(&format!("{key}_{frame}"));
            assert_eq!(mine.len(), numgas.len());
            let errors = mine.iter().zip(numgas).map(|(a, b)| (a - b).abs());
            errors.fold(0.0, larger)
        };
        let amounts = off(by_quantities(parcels), "parcels");
        let rate = off(rates.iter().map(|r| r.s()).collect(), "reaction_rate");
        assert!(amounts < 1e-12 && rate < 1e-10, "{frame}: {amounts} {rate}");
    }
}

/// The disc's enthalpy, the vertex cells' areas times their parcels' readings by `h + f`.
fn enthalpy(flame: &Flame, parcels: &Field<Point>) -> f64 {
    let shares = parcels.zip_with(&flame.dual_areas, |p, cell| (energy() & p) * cell.s());
    shares.sum().s()
}

/// The insulated disc keeps its enthalpy: burning moves a parcel along a direction the
/// enthalpy's plane does not read, and what one cell loses by conduction or diffusion its
/// neighbours gain. Over 80 steps of the oracle's run, to rounding, while an eighth of the
/// fuel burns (0.873 of it is left). The port's check.
#[test]
fn the_disc_keeps_its_enthalpy() {
    let (_, flame, parcels) = oracle_run();
    let fuel = |parcels: &Field<Point>| -> f64 {
        let shares = parcels.zip_with(&flame.dual_areas, |p, cell| (f() & p) * cell.s());
        shares.sum().s()
    };
    let (start, start_fuel) = (enthalpy(&flame, &parcels), fuel(&parcels));
    let burnt = flame.advance(&parcels, 80);
    assert!(close(enthalpy(&flame, &burnt), start, 1e-13 * start));
    let left = fuel(&burnt) / start_fuel;
    assert!(left > 0.0 && left < 0.9, "{left}");
    // The operators' rows sum to nothing: a uniform mixture only burns, each parcel alike.
    let uniform: Field<Point> = (0..parcels.len()).map(|_| parcel(0.0)).collect();
    let loss = flame.fuel_loss(&uniform).site(0).s();
    let burning: Field<Point> = uniform.map(|p| p + reaction() * loss);
    let stepped = flame.step(&uniform);
    let moved = stepped
        .iter()
        .zip(burning.iter())
        .map(|(a, b)| a.max_abs_diff(&b));
    assert!(moved.fold(0.0, larger) < 1e-12);
}

/// numga's full disc: 187 rings, 95 651 vertices (the oracle's count), each vertex cell of
/// positive area, the cells together the disc's polygon, and the enthalpy kept over one
/// stride of 83 steps from the three rough sparks. The times are printed (`--nocapture`): on
/// a Ryzen 7 5800X 0.85 s for the crate's Delaunay triangulation, 0.2 s for the operators,
/// 3.2 ms a step, so numga's 8300 steps take 26 s.
#[test]
fn the_full_disc_burns() {
    let start = std::time::Instant::now();
    let (topology, places) = disc(N_RINGS);
    let meshed = start.elapsed();
    assert_eq!(topology.len(0), 95_651);
    let flame = flame_on(&topology, &places, DT);
    let area = flame.dual_areas.sum().s();
    assert!(flame.dual_areas.iter().all(|cell| cell.s() > 0.0));
    let disc_area = 28.0 * 28.0 * core::f64::consts::PI;
    assert!(area < disc_area && area > 0.9999 * disc_area);
    let parcels: Field<Point> = hot_spot(&places).into_iter().map(parcel).collect();
    let before = enthalpy(&flame, &parcels);
    let assembled = start.elapsed();
    let burnt = flame.advance(&parcels, 83);
    let stepped = start.elapsed() - assembled;
    assert!(close(enthalpy(&flame, &burnt), before, 1e-11 * before));
    println!(
        "full disc: triangulation {meshed:?}, assembly {:?}, {:?} a step",
        assembled - meshed,
        stepped / 83
    );
}
