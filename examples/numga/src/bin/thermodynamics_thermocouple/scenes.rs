//! numga's scenario: a hairpin of two metals on a cold block, its operators, and the two runs,
//! heat fed into the junction and current drawn from the second foot. No drawing.
//!
//! Both metals carry conduction electrons (charge and entropy) and lattice vibrations (entropy
//! alone); the second metal's electrons carry a quarter of the first's entropy. The units make
//! the hairpin's width, the elementary charge and the mobilities one.

use gax::field::{Field, SparseMap};
use gax::pga2d::{Line, Point};
use gax_numga_examples::shared::thermodynamics_transport::{
    Parcel, Potential, Scalar, Sheet, entropy, time,
};

use crate::couple::{Carrier, Cell, conductance, response, settling_potentials, storage};

/// The cells' heat capacity, and the block's hold on the feet it clamps.
pub const CAPACITY: f64 = 1.0;
pub const CLAMPING: f64 = 4000.0;
/// The heat fed into the junction and the current drawn from the second foot.
pub const HEATING: f64 = 1.0;
pub const CURRENT: f64 = 1.0;
/// The frames of a run and the time between them.
pub const N_FRAMES: usize = 75;
pub const TIME_STEP: f64 = 0.1;
/// The hairpin: its height, the width of a leg, the height of the bridge, and the grid's step.
pub const HEIGHT: f64 = 2.0;
pub const LEG: f64 = 0.3;
pub const BRIDGE: f64 = 0.3;
pub const SPACING: f64 = 0.05;

/// The carriers of the two metals: electrons, then lattice vibrations.
pub fn metals() -> [[Carrier; 2]; 2] {
    [2.0, 0.5].map(|electron_entropy| {
        [(-1.0, electron_entropy), (0.0, 1.0)].map(|(charge, entropy)| Carrier {
            charge,
            entropy,
            mobility: 1.0,
        })
    })
}

/// A place's coordinates, read by the lines `x = 0` and `y = 0`.
pub fn across(p: Point) -> f64 {
    (Line::new(1.0, 0.0, 0.0) & p).s()
}

pub fn up(p: Point) -> f64 {
    (Line::new(0.0, 1.0, 0.0) & p).s()
}

/// Whether a place lies in the slot between the legs, under the bridge, `margin` inside it.
fn in_slot(p: Point, margin: f64) -> bool {
    across(p).abs() < 0.5 - LEG - margin && up(p) < HEIGHT - BRIDGE - margin
}

/// The hairpin: its sheet, each triangle's metal, the vertices of the two feet and those of
/// the junction at the top.
pub struct Hairpin {
    pub sheet: Sheet,
    pub metals: Vec<usize>,
    pub feet: [Vec<usize>; 2],
    pub junction: Vec<usize>,
}

/// The places of the slotted grid at `spacing`, column by column from the left, each from the
/// bottom up, without the grid points inside the slot (numga's grid, rounded as numga's).
pub fn lattice(spacing: f64) -> Vec<Point> {
    let rounded = |v: f64| (v * 1e9).round() / 1e9;
    let steps = |length: f64| (length / spacing).round() as usize;
    (0..=steps(1.0))
        .flat_map(|i| (0..=steps(HEIGHT)).map(move |j| (i, j)))
        .map(|(i, j)| {
            Point::xy(
                rounded(-0.5 + i as f64 * spacing),
                rounded(j as f64 * spacing),
            )
        })
        .filter(|p| !in_slot(*p, spacing / 2.0))
        .collect()
}

/// The hairpin on a triangulation of the lattice's places, the slot's triangles left out by
/// their centres: the metals by the side of `x = 0` a triangle's centre lies on, the feet on
/// the bottom row to either side, the junction on the top row within a step of the middle.
pub fn hairpin_of(places: &[Point], faces: &[[usize; 3]], spacing: f64) -> Hairpin {
    let centre = |f: &[usize; 3]| Point::centroid(f.map(|v| places[v]));
    let kept: Vec<[usize; 3]> = faces
        .iter()
        .copied()
        .filter(|f| !in_slot(centre(f), 0.0))
        .collect();
    let sheet = Sheet::new(places.to_vec(), &kept);
    let metals = sheet
        .centres()
        .into_iter()
        .map(|c| usize::from(across(c) > 0.0))
        .collect();
    let sites = |keep: &dyn Fn(Point) -> bool| -> Vec<usize> {
        (0..places.len()).filter(|&v| keep(places[v])).collect()
    };
    Hairpin {
        metals,
        feet: [-1.0, 1.0].map(|side| sites(&|p| up(p) == 0.0 && side * across(p) > 0.0)),
        junction: sites(&|p| up(p) == HEIGHT && across(p).abs() <= spacing),
        sheet,
    }
}

/// numga's `hairpin`: the Delaunay triangulation of the slotted grid at `spacing`.
pub fn hairpin(spacing: f64) -> Hairpin {
    let places = lattice(spacing);
    let all: Vec<[usize; 3]> = Sheet::delaunay(&places, |_| true).faces().collect();
    hairpin_of(&places, &all, spacing)
}

/// The vertex loss and entropy-storage operators: the triangles' responses pulled back to the
/// vertices, with the block's thermal clamping on the `clamped` vertices, and the dual cells'
/// capacities.
pub fn operators(hairpin: &Hairpin, clamped: &[usize]) -> (SparseMap<Cell>, SparseMap<Cell>) {
    let sheet = &hairpin.sheet;
    let (areas, gradients) = sheet.triangles();
    let by_metal = metals().map(|carriers| response(&carriers));
    let responses = hairpin.metals.iter().map(|&m| by_metal[m]).collect();
    let n = sheet.places.len();
    let clamping: Vec<f64> = (0..n)
        .map(|v| if clamped.contains(&v) { CLAMPING } else { 0.0 })
        .collect();
    let block_loss = storage(sheet, &areas, &clamping);
    let storage_map = storage(sheet, &areas, &vec![CAPACITY; n]);
    (
        &conductance(sheet, &areas, &gradients, &responses) + &block_loss,
        storage_map,
    )
}

/// The two runs' vertex potentials over `n_frames`, the first foot held at equilibrium: heat
/// fed into the junction, and current drawn from the second foot.
pub fn states(
    hairpin: &Hairpin,
    loss: &SparseMap<Cell>,
    storage: &SparseMap<Cell>,
    n_frames: usize,
) -> [Vec<Field<Potential>>; 2] {
    let n = hairpin.sheet.places.len();
    // A source shared evenly among the sites.
    let shared = |sites: &[usize], source: Parcel| {
        Field::from_fn(n, |v| {
            if sites.contains(&v) {
                source * (1.0 / sites.len() as f64)
            } else {
                Parcel::zero()
            }
        })
    };
    [
        shared(&hairpin.junction, entropy() * HEATING),
        shared(&hairpin.feet[1], time() * -CURRENT),
    ]
    .map(|sources| {
        settling_potentials(
            loss,
            storage,
            &hairpin.feet[0],
            &sources,
            TIME_STEP,
            n_frames,
        )
    })
}

/// The mean of the potentials' readings of `amount` over the sites.
fn mean_reading(potentials: &Field<Potential>, amount: Parcel, sites: &[usize]) -> Scalar {
    sites
        .iter()
        .map(|&v| potentials.site(v) & amount)
        .sum::<Scalar>()
        * (1.0 / sites.len() as f64)
}

/// Each frame's voltage at the second foot per unit heating (the heated run), and its cooling
/// of the junction per unit current (the driven run).
pub fn readings(
    hairpin: &Hairpin,
    [heated, driven]: &[Vec<Field<Potential>>; 2],
) -> (Vec<Scalar>, Vec<Scalar>) {
    let voltages = heated
        .iter()
        .map(|p| mean_reading(p, time(), &hairpin.feet[1]) * (1.0 / HEATING));
    let cooling = driven
        .iter()
        .map(|p| mean_reading(p, entropy(), &hairpin.junction) * (-1.0 / CURRENT));
    (voltages.collect(), cooling.collect())
}
