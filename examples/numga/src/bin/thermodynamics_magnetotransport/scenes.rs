//! numga's scenario: a Hall bar and a Corbino ring carry electrons and holes in a magnetic
//! field through the plane, as the balance of the carriers sweeps from electrons alone
//! through compensation to holes alone; and a magnetized conductor without a field, as its
//! magnetization sweeps from spin-up to spin-down electrons. No drawing.
//!
//! The units make the bar's width, the ring's outer radius, the carriers' total density and
//! their conductivity without a field one: the field's strength is the tangent of the
//! carriers' Hall angle.

use gax::pga2d::Point;
use gax::vga2d;
use gax_numga_examples::shared::thermodynamics_transport::{
    Magnetic, Potential, Sheet, entropy, time, x_direction, y_direction,
};

use crate::magneto::{Carrier, Conductor, Steady, interior, response, spin_plane};

/// The lattice's conduction of heat, the field's strength, and the drives: the current and
/// the fall of temperature per unit length between the contacts.
pub const CONDUCTIVITY: f64 = 1.5;
pub const STRENGTH: f64 = 2.0;
pub const CURRENT: f64 = 1.0;
pub const TEMPERATURE_FALL: f64 = 1.0;
/// The frames of a sweep.
pub const N_FRAMES: usize = 75;
/// The bar's length (its width is one) and its lattice; the ring's inner radius (its outer
/// one is one) and its lattice.
pub const LENGTH: f64 = 3.0;
pub const N_ROWS: usize = 12;
pub const N_COLUMNS: usize = 30;
pub const INNER_RADIUS: f64 = 0.4;
pub const N_RINGS: usize = 6;
pub const N_SECTORS: usize = 48;

/// Electrons and holes: opposite charges, the same positive entropy per carrier, unit
/// mobility, no skew.
pub fn carriers() -> [Carrier; 2] {
    [-1.0, 1.0].map(|valence| Carrier {
        valence,
        entropy_per_charge: valence,
        mobility: 1.0,
        skew: 0.0,
    })
}

/// Spin-up and spin-down electrons, skew-scattered by opposite angles.
#[cfg_attr(not(test), allow(dead_code))] // numga's magnetization sweep, checked by the tests
pub fn spin_carriers() -> [Carrier; 2] {
    [1.0, -1.0].map(|skew| Carrier {
        valence: -1.0,
        entropy_per_charge: -1.0,
        mobility: 1.0,
        skew,
    })
}

/// A sweep's cosine: one at the first frame, minus one at the last.
#[allow(clippy::disallowed_methods)] // a smooth sweep of a parameter, numga's cosine
fn swing(frame: usize) -> f64 {
    (core::f64::consts::PI * frame as f64 / (N_FRAMES - 1) as f64).cos()
}

/// The carriers' balance at a frame: electrons alone (-1), compensation (0), holes alone (1).
pub fn balance(frame: usize) -> f64 {
    -swing(frame)
}

/// The densities of the electrons and the holes at a frame.
pub fn densities(frame: usize) -> [f64; 2] {
    [(1.0 - balance(frame)) / 2.0, (1.0 + balance(frame)) / 2.0]
}

/// The field of the balance sweep.
pub fn magnetic() -> Magnetic {
    spin_plane() * STRENGTH
}

/// The field of the reversal sweep at compensation: from the strength through zero to its
/// opposite.
#[cfg_attr(not(test), allow(dead_code))] // numga's reversal sweep, checked by the tests
pub fn reversal(frame: usize) -> Magnetic {
    spin_plane() * (STRENGTH * swing(frame))
}

/// The magnetization at a frame, and the densities of the spin-up and spin-down electrons.
#[cfg_attr(not(test), allow(dead_code))] // numga's magnetization sweep, checked by the tests
pub fn magnetization(frame: usize) -> f64 {
    swing(frame)
}

#[cfg_attr(not(test), allow(dead_code))] // numga's magnetization sweep, checked by the tests
pub fn spin_densities(frame: usize) -> [f64; 2] {
    [
        (1.0 + magnetization(frame)) / 2.0,
        (1.0 - magnetization(frame)) / 2.0,
    ]
}

/// numpy's `linspace(start, stop, n + 1)`.
fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = (stop - start) / n as f64;
    (0..=n)
        .map(|i| {
            if i == n {
                stop
            } else {
                start + i as f64 * step
            }
        })
        .collect()
}

/// numga's `bar_lattice`: rows of `n_columns` spacings across `n_rows` strips, every other
/// row staggered by half a spacing (its ends kept), mirror-symmetric.
pub fn bar_lattice(length: f64, n_rows: usize, n_columns: usize) -> Vec<Point> {
    let even = linspace(0.0, length, n_columns);
    let odd: Vec<f64> = core::iter::once(0.0)
        .chain(even.windows(2).map(|w| (w[0] + w[1]) / 2.0))
        .chain([length])
        .collect();
    (0..=n_rows)
        .flat_map(|row| {
            let up = -0.5 + row as f64 / n_rows as f64;
            let columns = if row % 2 == 1 { &odd } else { &even };
            columns.iter().map(move |&across| Point::xy(across, up))
        })
        .collect()
}

/// numga's `nearest_vertices`: the place nearest the target, by Manhattan distance.
fn nearest_vertex(places: &[Point], target: Point) -> usize {
    let distance = |p: &Point| {
        let offset = p.to_vector() - target.to_vector();
        offset.e1().abs() + offset.e2().abs()
    };
    (0..places.len())
        .min_by(|&a, &b| distance(&places[a]).total_cmp(&distance(&places[b])))
        .expect("a vertex")
}

/// The Hall bar: its conductor between the end contacts, and the two pairs of probes, along
/// the lower edge and across the middle.
pub struct Bar {
    pub conductor: Conductor,
    pub plus_probes: [usize; 2],
    pub minus_probes: [usize; 2],
}

/// numga's `bar`: the Delaunay triangles of the staggered lattice (unique, so scipy's).
pub fn bar(n_rows: usize, n_columns: usize) -> Bar {
    let places = bar_lattice(LENGTH, n_rows, n_columns);
    let across = |p: &Point| p.to_vector().e1();
    let at = |end: f64| -> Vec<usize> {
        (0..places.len())
            .filter(|&v| across(&places[v]) == end)
            .collect()
    };
    let middle = LENGTH / 2.0;
    let near = |across: f64, up: f64| nearest_vertex(&places, Point::xy(across, up));
    Bar {
        plus_probes: [near(middle - 0.5, -0.5), near(middle, -0.5)],
        minus_probes: [near(middle + 0.5, -0.5), near(middle, 0.5)],
        conductor: Conductor::new(Sheet::delaunay(&places, |_| true), at(0.0), at(LENGTH)),
    }
}

/// numga's `ring`: staggered circles around the origin, the triangles of the hole left out;
/// the inner rim is the high contact and the outer rim the low one.
pub fn ring(n_rings: usize, n_sectors: usize) -> Conductor {
    let radii = linspace(INNER_RADIUS, 1.0, n_rings);
    let places: Vec<Point> = radii
        .iter()
        .enumerate()
        .flat_map(|(k, &radius)| {
            let stagger = (k % 2) as f64 / 2.0;
            (0..n_sectors).map(move |j| {
                let angle = core::f64::consts::TAU * (j as f64 + stagger) / n_sectors as f64;
                Point::from_vector(vga2d::Vector::from_angle(angle) * radius)
            })
        })
        .collect();
    let inner: Vec<usize> = (0..n_sectors).collect();
    let outer: Vec<usize> = (0..n_sectors).map(|j| j + n_rings * n_sectors).collect();
    let sheet = Sheet::delaunay(&places, |face| !face.iter().all(|&v| v < n_sectors));
    Conductor::new(sheet, inner, outer)
}

/// numga's `conductor_states`, a frame of it: the steady state of a conductor whose contacts
/// are `span` apart.
pub fn conductor_state(
    conductor: &Conductor,
    span: f64,
    magnetic: Magnetic,
    carriers: &[Carrier; 2],
    densities: [f64; 2],
) -> Steady {
    conductor.steady(
        magnetic,
        carriers,
        densities,
        CONDUCTIVITY,
        CURRENT,
        TEMPERATURE_FALL * span,
    )
}

/// The five readings of a bar: the longitudinal and the Hall resistance, the Seebeck
/// thermopower, the Nernst signal, and the Righi-Leduc ratio of the temperature falls.
#[cfg_attr(not(test), allow(dead_code))] // the drawing shows three; numga's checks read all five
#[derive(Clone, Copy, Debug)]
pub struct Readings {
    pub resistance: f64,
    pub hall: f64,
    pub seebeck: f64,
    pub nernst: f64,
    pub righi_leduc: f64,
}

impl Readings {
    #[cfg_attr(not(test), allow(dead_code))] // the tests compare all five
    pub fn all(&self) -> [f64; 5] {
        [
            self.resistance,
            self.hall,
            self.seebeck,
            self.nernst,
            self.righi_leduc,
        ]
    }
}

/// numga's `bar_readings`, a frame of them: the two pairs of probes as voltmeters and
/// thermometers.
pub fn bar_readings(bar: &Bar, state: &Steady) -> Readings {
    let meter = |pair: usize, potentials: &gax::field::Field<Potential>| {
        potentials.site(bar.plus_probes[pair]) - potentials.site(bar.minus_probes[pair])
    };
    let voltage = |pair: usize| (meter(pair, &state.thermal) & time()).s();
    let temperature = |pair: usize| (meter(pair, &state.thermal) & entropy()).s();
    let along = temperature(0);
    Readings {
        resistance: (meter(0, &state.electric) & time()).s() / CURRENT,
        hall: (meter(1, &state.electric) & time()).s() / CURRENT,
        seebeck: -voltage(0) / along,
        nernst: -voltage(1) / along,
        righi_leduc: temperature(1) / along,
    }
}

/// numga's `interior_readings`, a frame of them: the same five readings from the response
/// alone, by the drives inside an endless insulated bar.
pub fn interior_readings(frame: usize) -> Readings {
    let conducting = response(magnetic(), &carriers(), densities(frame), CONDUCTIVITY);
    let [current_driven, heat_driven] = interior(conducting);
    Readings {
        resistance: (current_driven & (x_direction() & time())).s(),
        hall: (current_driven & (y_direction() & time())).s(),
        seebeck: -(heat_driven & (x_direction() & time())).s(),
        nernst: -(heat_driven & (y_direction() & time())).s(),
        righi_leduc: (heat_driven & (y_direction() & entropy())).s(),
    }
}

/// numga's `ring_resistances`, a frame of them: the voltage between the rims over the
/// current.
#[cfg_attr(not(test), allow(dead_code))] // numga's check of the ring against Corbino's resistance
pub fn ring_resistance(ring: &Conductor, state: &Steady) -> f64 {
    let fall =
        state.electric.site(ring.high_contacts[0]) - state.electric.site(ring.low_contacts[0]);
    (fall & time()).s() / CURRENT
}
