//! numga's tests of the snowflake, the hand-written derivatives against jets, and the port's
//! own checks against the oracle's numbers (`fixtures/numga_snowflake.txt`, written by
//! `docs/research/experiments/numga_snowflake.py`).

use gax::Real;
use gax::field::{Field, gradient_of_sum};
use gax::mesh::Topology;
use gax::pga2d;
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::mesh::Mesh;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::testing::{close, larger};

use crate::scenes::{
    ANISOTROPY, DISH_RADIUS, DT, N_DIVISIONS, N_SNOWFLAKE_FRAMES, STRIDE, disc, dish_on, entropies,
    frozen, seeded, water,
};
use crate::snow::{
    Area, Dish, Edge, Point, Scalar, Upright, Water, edge_free_energy, edge_slope, h, held_slope,
    i, ice_content, spreading, v,
};

/// numga's `test_freezing_keeps_the_energy`: the energy's plane `h - latent_heat * i` reads
/// nothing of the freezing direction `ice + latent_heat * heat`. And freezing keeps the
/// volume.
#[test]
fn freezing_keeps_the_energy() {
    let water = water(ANISOTROPY);
    assert!(close((water.energy() & water.freezing()).s(), 0.0, 1e-15));
    assert_eq!((v() & water.freezing()).s(), 0.0);
}

/// numga's `test_growth_runs_and_draws`: its coarse dish of four rings (56 vertices), two
/// frames a step apart, a frame drawn. numga asserts nothing of the run; here every parcel
/// keeps its volume and holds finite amounts.
#[test]
fn growth_runs_and_draws() {
    let (topology, places) = disc(DISH_RADIUS, 4);
    assert_eq!(topology.len(0), 56);
    let (parcels, phase) = seeded(&places);
    let dish = dish_on(&topology, &places);
    let states: Vec<_> = frozen(&dish, parcels, phase, ANISOTROPY, 2, 1).collect();
    assert_eq!(states.len(), 2);
    for (parcel, phase) in states[1].0.iter().zip(states[1].1.iter()) {
        assert_eq!((v() & parcel).s(), 1.0);
        assert!((i() & parcel).s().is_finite() && (h() & parcel).s().is_finite());
        assert!(phase.s().is_finite());
    }
    let scene = crate::Scene::new(4, 2, 2, 1);
    gax_numga_examples::app::assert_draws_with(crate::draw, &scene, 0.0);
}

/// The oracle's small dish: its places, scipy's triangles of them, and the fixture.
fn fixture() -> (Fixture, Topology<3>, Field<pga2d::Point>) {
    let fixture = Fixture::parse(include_str!("../../../fixtures/numga_snowflake.txt"));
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

/// The largest difference between the port's numbers and the oracle's of a key.
fn off(mine: impl IntoIterator<Item = f64>, numgas: &[f64]) -> f64 {
    let mine: Vec<f64> = mine.into_iter().collect();
    assert_eq!(mine.len(), numgas.len());
    let errors = mine.iter().zip(numgas).map(|(a, b)| (a - b).abs());
    errors.fold(0.0, larger)
}

/// A field of areas (of energies, of slopes) by its numbers.
fn numbers(field: &Field<Area>) -> impl Iterator<Item = f64> + '_ {
    field.iter().map(|a| a.s())
}

/// A field of parcels by its readings of volume, ice and heat, vertex by vertex.
fn by_quantities(parcels: &Field<Point>) -> impl Iterator<Item = f64> + '_ {
    parcels
        .iter()
        .flat_map(|p| [v(), i(), h()].map(|plane| (plane & p).s()))
}

/// The crate's disc of staggered rings has numga's places in numga's order, and on scipy's
/// triangles the areas and the vertex cells are numga's, with numga's sign.
#[test]
fn the_dish_is_numgas() {
    let (fixture, topology, places) = fixture();
    assert_eq!(fixture.numbers("energy_freezing"), [0.0]);
    let mesh = Mesh::concentric_disk(&[0.3], 10);
    assert_eq!(mesh.vertices.len(), places.len());
    let moved = mesh
        .vertices
        .iter()
        .zip(places.iter())
        .map(|(mine, numgas)| (pga2d::Point::xy(mine.e1(), mine.e2()) - numgas).ideal_norm())
        .fold(0.0, larger);
    assert!(moved < 1e-15, "{moved}");
    let dish = dish_on(&topology, &places);
    assert!(off(numbers(&dish.areas), fixture.numbers("areas")) < 1e-17);
    assert!(off(numbers(&dish.dual_areas), fixture.numbers("dual_areas")) < 1e-17);
}

/// On scipy's triangles the growth is numga's: at three frames 20 steps apart every parcel's
/// volume, ice and heat and every phase, and of each state the edge's free energy, its slope
/// at every vertex, the push on every phase and the total entropy. The port's check against
/// the oracle. (The slopes and the pushes are sums over a vertex's triangles of terms up to
/// a hundred times their size: their rounding differs from numga's order of sums.)
#[test]
fn the_growth_is_numgas() {
    let (fixture, topology, places) = fixture();
    let dish = dish_on(&topology, &places);
    let water = water(ANISOTROPY);
    let (parcels, phase) = seeded(&places);
    let states: Vec<_> = frozen(&dish, parcels, phase, ANISOTROPY, 3, STRIDE).collect();
    let total = entropies(&dish, &states);
    for (frame, (parcels, phase)) in states.iter().enumerate() {
        let key = |name: &str| fixture.numbers(&format!("{name}_{frame}")).to_vec();
        let amounts = off(by_quantities(parcels), &key("parcels"));
        let phases = off(phase.iter().map(|p| p.s()), &key("phase"));
        assert!(
            amounts < 1e-12 && phases < 1e-12,
            "{frame}: {amounts} {phases}"
        );
        let energy = edge_free_energy(&dish, &water.edge, phase).s();
        let numgas = key("edge_free_energy")[0];
        assert!(
            close(energy, numgas, 1e-13 * numgas.abs()),
            "{energy} {numgas}"
        );
        let slope = off(
            numbers(&edge_slope(&dish, &water.edge, phase)),
            &key("edge_slope"),
        );
        let drive = off(
            numbers(&water.phase_drive(&dish, parcels, phase)),
            &key("phase_drive"),
        );
        assert!(slope < 1e-15 && drive < 1e-15, "{frame}: {slope} {drive}");
        let numgas = key("total_entropy")[0];
        assert!(close(total[frame].s(), numgas, 1e-13 * numgas.abs()));
    }
}

/// A grown and ruffled state on the oracle's dish: the scenario's seed after 40 steps, with
/// a ripple of 0.02 on every phase, drawn with seed 1 (any draw serves: it only takes the
/// steepness off the seed's round symmetry).
fn ruffled() -> (Dish, Water, Field<Point>, Field<Scalar>) {
    let (_, topology, places) = fixture();
    let dish = dish_on(&topology, &places);
    let (parcels, phase) = seeded(&places);
    let grown = frozen(&dish, parcels, phase, ANISOTROPY, 3, STRIDE).last();
    let (parcels, phase) = grown.expect("three frames");
    let mut rng = rng(1);
    let phase = phase.map(|p| p + Scalar::new(0.02 * rng.range(-1.0, 1.0)));
    (dish, water(ANISOTROPY), parcels, phase)
}

/// A triangle's gradient energy from its corners' phases: the steepness is the corners'
/// gradients weighted by the phases.
fn triangle_energy<T: Real>(
    dish: &Dish,
    edge: &Edge,
    face: usize,
    phases: [Scalar<(), T>; 3],
) -> T {
    let steepness = (0..3).fold(Upright::<(), T>::zero(), |sum, k| {
        sum + dish.gradients[k]
            .site(face)
            .map_coefs(T::from_f64)
            .gp(phases[k].s())
    });
    let material = spreading().map_coefs(T::from_f64);
    edge.gradient_energy(material, dish.areas.site(face), steepness)
        .s()
}

/// The edge's free energy as a sum of local terms, and its slope along every phase by jets
/// (`field::gradient_of_sum`): the triangles' gradient energies, each of three phases, and
/// the cells' wells, each of one.
fn edge_slope_by_jets(dish: &Dish, edge: &Edge, phase: &Field<Scalar>) -> (f64, Vec<f64>) {
    let faces = dish.faces();
    let cells: Vec<[usize; 1]> = (0..phase.len()).map(|vertex| [vertex]).collect();
    let (gradient_energy, over_faces) = gradient_of_sum(
        &faces,
        |face, phases| triangle_energy(dish, edge, face, phases),
        phase,
    );
    let (well_energy, over_cells) = gradient_of_sum(
        &cells,
        |vertex, [p]| edge.well_energy(dish.dual_areas.site(vertex), p.s()).s(),
        phase,
    );
    let unit = Scalar::new(1.0);
    let slopes = (0..phase.len())
        .map(|vertex| (over_faces.site(vertex).of(unit) + over_cells.site(vertex).of(unit)).s())
        .collect();
    (gradient_energy + well_energy, slopes)
}

/// numga's `edge_slope`, written out by hand there and here, is the derivative of
/// `edge_free_energy` along every vertex's phase: against jets over each triangle's corners
/// (`field::gradient_of_sum`), on the grown and ruffled state, where the slopes reach 1e-3.
/// numga has no test of it.
#[test]
fn the_edge_slope_is_the_free_energys_derivative() {
    let (dish, water, _, phase) = ruffled();
    let by_hand = edge_slope(&dish, &water.edge, &phase);
    let (energy, by_jets) = edge_slope_by_jets(&dish, &water.edge, &phase);
    let written = edge_free_energy(&dish, &water.edge, &phase).s();
    assert!(close(energy, written, 1e-14 * written.abs()));
    let largest = by_jets.iter().map(|s| s.abs()).fold(0.0, larger);
    let miss = off(numbers(&by_hand), &by_jets);
    assert!(
        largest > 1e-5 && miss < 1e-13 * largest,
        "{miss} of {largest}"
    );
    // The anisotropy is in it: without it the slopes differ by far more than the miss.
    let isotropic = Edge {
        anisotropy: 0.0,
        ..water.edge
    };
    let without = off(numbers(&edge_slope(&dish, &isotropic, &phase)), &by_jets);
    assert!(without > 1e-3 * largest, "{without}");
}

/// The push on the phase is the total entropy's derivative along the phase at fixed energy,
/// times the melting temperature: a parcel gains ice with its phase along the freezing
/// direction, and the jets of that parcel's entropy over its cell, less the edge's slope
/// over the melting temperature, are numga's `phase_drive`.
#[test]
fn the_phase_drive_is_the_entropys_derivative() {
    let (dish, water, parcels, phase) = ruffled();
    let cells: Vec<[usize; 1]> = (0..phase.len()).map(|vertex| [vertex]).collect();
    fn cell_entropy<T: Real>(water: &Water, cell: Area, parcel: Point, from: f64, phase: T) -> T {
        let c = T::from_f64;
        let gained = ice_content(phase) - c(ice_content(from));
        let moved = parcel.map_coefs(c) + water.freezing().map_coefs(c).gp(gained);
        c(cell.s()) * water.parcel_entropy(moved)
    }
    let (_, over_cells) = gradient_of_sum(
        &cells,
        |vertex, [p]| {
            let (cell, parcel) = (dish.dual_areas.site(vertex), parcels.site(vertex));
            cell_entropy(&water, cell, parcel, phase.site(vertex).s(), p.s())
        },
        &phase,
    );
    let (_, edge) = edge_slope_by_jets(&dish, &water.edge, &phase);
    let unit = Scalar::new(1.0);
    let by_jets: Vec<f64> = (0..phase.len())
        .map(|vertex| {
            water.absolute_melting() * over_cells.site(vertex).of(unit).s() - edge[vertex]
        })
        .collect();
    let by_hand = water.phase_drive(&dish, &parcels, &phase);
    let largest = by_jets.iter().map(|s| s.abs()).fold(0.0, larger);
    let miss = off(numbers(&by_hand), &by_jets);
    assert!(
        largest > 1e-5 && miss < 1e-13 * largest,
        "{miss} of {largest}"
    );
}

/// `held_slope` is the derivative of `ice_content` along the phase (a jet of one direction),
/// and the ice content steps from nothing to one.
#[test]
fn the_held_slope_is_the_ice_contents_derivative() {
    assert_eq!((ice_content(0.0), ice_content(1.0)), (0.0, 1.0));
    for phase in [-0.1, 0.0, 0.2, 0.5, 0.77, 1.0, 1.05] {
        let (_, slope) = gax::jet::derivative(ice_content, phase);
        assert!(close(held_slope(phase), slope, 1e-14), "{phase}");
    }
}

/// The dish's energy: the vertex cells' areas times their parcels' readings by the energy's
/// plane.
fn energy(dish: &Dish, water: &Water, parcels: &Field<Point>) -> f64 {
    let shares = parcels.zip_with(&dish.dual_areas, |p, cell| cell * (water.energy() & p).s());
    shares.sum().s()
}

/// What the scenario claims of the growth, on a dish of radius 1.2 at the full dish's spacing
/// (40 rings) over ten frames, while the ice has cold water around it: the energy is kept
/// (freezing moves a parcel along a direction the energy's plane does not read, and
/// conduction moves heat between cells), the total entropy rises from frame to frame, and
/// the ice grows. The port's check. (On the oracle's dish of radius 0.3 the water is warmed
/// to the melting temperature within five frames, the growth stops, and the explicit steps
/// then let the entropy waver by a part in 1e5.)
#[test]
fn growth_keeps_the_energy_and_raises_the_entropy() {
    let (topology, places) = disc(1.2, 40);
    let dish = dish_on(&topology, &places);
    let water = water(ANISOTROPY);
    let (parcels, phase) = seeded(&places);
    let states: Vec<_> = frozen(&dish, parcels, phase, ANISOTROPY, 10, STRIDE).collect();
    let start = energy(&dish, &water, &states[0].0);
    let ice = |parcels: &Field<Point>| {
        let shares = parcels.zip_with(&dish.dual_areas, |p, cell| cell * (i() & p).s());
        shares.sum().s()
    };
    for (parcels, _) in &states {
        assert!(close(
            energy(&dish, &water, parcels),
            start,
            1e-13 * start.abs()
        ));
    }
    let total: Vec<f64> = entropies(&dish, &states).iter().map(|s| s.s()).collect();
    for pair in total.windows(2) {
        assert!(pair[1] > pair[0], "{total:?}");
    }
    assert!(ice(&states[9].0) > 2.0 * ice(&states[0].0));
}

/// numga's full dish: 150 rings, 61 625 vertices (the oracle's count), and one stride of 20
/// steps from the seed, with the energy kept. The times are printed (`--nocapture`).
#[test]
fn the_full_dish_grows() {
    let start = std::time::Instant::now();
    let (topology, places) = disc(DISH_RADIUS, N_DIVISIONS);
    let meshed = start.elapsed();
    assert_eq!(topology.len(0), 61_625);
    let dish = dish_on(&topology, &places);
    let water = water(ANISOTROPY);
    let (parcels, phase) = seeded(&places);
    let before = energy(&dish, &water, &parcels);
    let assembled = start.elapsed();
    let states: Vec<_> = water
        .growth(&dish, DT, parcels, phase, STRIDE)
        .take(2)
        .collect();
    let stepped = start.elapsed() - assembled;
    assert!(close(
        energy(&dish, &water, &states[1].0),
        before,
        1e-12 * before.abs()
    ));
    println!(
        "full dish: triangulation {meshed:?}, assembly {:?}, {:?} a step",
        assembled - meshed,
        stepped / STRIDE as u32
    );
}

/// How far from the centre the ice (a parcel more than half ice) reaches within five degrees
/// of the direction at `angle`.
fn reach(places: &Field<pga2d::Point>, parcels: &Field<Point>, angle: f64) -> f64 {
    /// The cosine of five degrees.
    const NEAR: f64 = 0.996_194_698;
    let arm = pga2d::Point::direction_from_angle(angle);
    let centre = pga2d::Point::xy(0.0, 0.0);
    let iced = places
        .iter()
        .zip(parcels.iter())
        .filter(|(_, parcel)| (i() & *parcel).s() > 0.5);
    iced.map(|(place, _)| place - centre)
        .filter(|offset| offset.ideal_dot(arm) > NEAR * offset.ideal_norm())
        .map(|offset| offset.ideal_norm())
        .fold(0.0, larger)
}

/// numga's full run of the snowflake, as its `main()` makes it (which checks nothing): 75
/// frames of 20 steps on the full dish. The total entropy rises from every frame to the next;
/// the ice reaches nine tenths of the dish, as numga chose the frames for; and it has six
/// arms, up the plane (the normal of the crystal's axis `y`) and every sixth of a turn from
/// it: they reach 0.77 to 0.90 of the radius (the two nearest the `+x` axis, where the
/// staggered rings start, the farthest), the side branches between them 0.33 to 0.53.
/// Ignored by default for its time alone: 1480 steps of 4.3 ms on 61 625 vertices, 7 s.
#[test]
#[ignore = "numga's full run of the snowflake, 1480 steps on 61 625 vertices: 7 s"]
fn the_full_snowflake_has_six_arms() {
    let (topology, places) = disc(DISH_RADIUS, N_DIVISIONS);
    let dish = dish_on(&topology, &places);
    let water = water(ANISOTROPY);
    let (parcels, phase) = seeded(&places);
    let mut total = Vec::new();
    let mut grown = parcels.clone();
    for (parcels, phase) in frozen(
        &dish,
        parcels,
        phase,
        ANISOTROPY,
        N_SNOWFLAKE_FRAMES,
        STRIDE,
    ) {
        total.push(water.total_entropy(&dish, &parcels, &phase).s());
        grown = parcels;
    }
    for pair in total.windows(2) {
        assert!(pair[1] > pair[0], "{total:?}");
    }
    let sixth = core::f64::consts::TAU / 6.0;
    let arms: Vec<f64> = (0..6)
        .map(|k| reach(&places, &grown, (k as f64 + 0.5) * sixth) / DISH_RADIUS)
        .collect();
    let between: Vec<f64> = (0..6)
        .map(|k| reach(&places, &grown, k as f64 * sixth) / DISH_RADIUS)
        .collect();
    println!("arms {arms:?}, between {between:?}");
    assert!(arms.iter().copied().fold(0.0, larger) > 0.89);
    for (arm, gap) in arms.iter().zip(&between) {
        assert!(*arm > 0.7 && *arm < 0.95, "{arms:?}");
        assert!(*gap < 0.6, "{between:?}");
    }
}
