//! numga's scenarios (`scenarios.py`): three wavy channels whose wall charge is a wave shifted
//! against the wave of their width, a grid of straight slits run as generators, and a necked
//! capillary with four runs of a dye band.
//!
//! The electrolyte is aqueous potassium chloride at unit bulk Debye length. The wavy channels
//! extend the lubrication problem of Ghosal (J. Fluid Mech. 459, 103, 2002) to resolved double
//! layers; the slits' conversion of power follows van der Heyden, Bonthuis, Stein, Meyer and
//! Dekker (Nano Letters 6, 2232, 2006).

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use gax::field::Field;
use gax_numga_examples::par_map;
use gax_numga_examples::signal::{phasor, wave};

use crate::electrokinetics::{
    Channel, Electrolyte, Strip, Transport, channel_operators, double_layer, dye_transport,
    entropy_production, equilibrium_forces, liquid, strip, strip_placement, wall_charge,
};
use crate::quantities::{Drive, Flux, Point, Scalar, battery, pump, time, x};

/// Potassium and chloride: their valences, the bulk concentrations of unit Debye length, and
/// their mobilities in water; the viscosity is the unit.
pub const ELECTROLYTE: Electrolyte<2> = Electrolyte {
    valences: [1.0, -1.0],
    bulk: [0.5, 0.5],
    mobilities: [4.27, 4.43],
    viscosity: 1.0,
};
pub const N_ACROSS: usize = 41;
pub const N_NEWTON_STEPS: usize = 20;

/// Three wavy channels of one geometry, their surface charge a wave behind the wave of width
/// by each of the phases.
pub const N_STATIONS: usize = 64;
pub const WAVELENGTH: f64 = 16.0;
pub const MEAN_HALF_WIDTH: f64 = 2.0;
pub const HALF_WIDTH_SWING: f64 = 0.6;
pub const CHARGE_SWING: f64 = 2.0;
pub const PHASES: [f64; 3] = [0.0, FRAC_PI_2, PI];

/// The grid of straight slits: half widths and (negative) surface charges, each evenly on a
/// logarithmic scale; a slit is as long as it is wide, on three stations.
pub const N_WIDTHS: usize = 28;
pub const N_CHARGES: usize = 32;
pub const HALF_WIDTHS: [f64; 2] = [0.02, 10.0];
pub const SURFACE_CHARGES: [f64; 2] = [0.3, 1000.0];
pub const N_GENERATOR_COLUMNS: usize = 3;

/// The wide necked capillary and its four dye bands: a neutral one under a fall of pressure,
/// and a neutral, a positive and a negative one under an electric field.
pub const CAPILLARY_LENGTH: f64 = 60.0;
pub const CAPILLARY_HALF_WIDTH: f64 = 10.0;
pub const NECK_SWING: f64 = 3.0;
pub const CAPILLARY_CHARGE: f64 = -2.0;
pub const N_CAPILLARY_STATIONS: usize = 192;
pub const N_CAPILLARY_ACROSS: usize = 121;
pub const BAND_MIDDLE: f64 = 6.0;
pub const BAND_WIDTH: f64 = 0.8;
pub const DYE_MOBILITY: f64 = 0.4;
pub const DYE_DIFFUSIVITY: f64 = 0.02;
pub const RUN_DRIVES: [usize; 4] = [0, 1, 1, 1];
pub const DYE_CHARGES: [f64; 4] = [0.0, 0.0, 1.0, -1.0];
pub const DYE_DT: f64 = 0.1;
pub const N_DYE_FRAMES: usize = 100;
pub const DYE_STRIDE: usize = 3;

/// The neutral stripes that the battery pumps through the wavy channels.
pub const STRIPE_SPACING: f64 = 8.0;
pub const STRIPE_SHARPNESS: i32 = 8;
pub const PUMPED_DIFFUSIVITY: f64 = 0.005;
pub const PUMPED_DT: f64 = 0.02;
pub const N_PUMPED_FRAMES: usize = 100;
pub const PUMPED_STRIDE: usize = 4;

/// `count` values from `from` to `to`, evenly on a logarithmic scale (numpy's `geomspace`).
pub fn geomspace([from, to]: [f64; 2], count: usize) -> Vec<f64> {
    (0..count)
        .map(|k| from * (to / from).powf(k as f64 / (count - 1) as f64))
        .collect()
}

/// A strip in the plane with its operators.
pub struct Site {
    pub strip: Strip,
    pub vertices: Field<Point>,
    pub channel: Channel,
}

pub fn site(strip: Strip) -> Site {
    let (vertices, edges) = strip_placement(&strip);
    let channel = channel_operators(&strip, &edges);
    Site {
        strip,
        vertices,
        channel,
    }
}

/// The ions' charge per unit of volume at each vertex.
fn charge_density(potential: &Field<Scalar>) -> Field<Scalar> {
    potential.map(|p| Scalar::new(ELECTROLYTE.charge(p.s())))
}

/// A field of the triangles over a number.
fn over<V: gax::Extensor + core::ops::Mul<f64, Output = V>>(field: &Field<V>, by: f64) -> Field<V> {
    field.map(|value| value * (1.0 / by))
}

// --- the wavy channels --------------------------------------------------------------------

/// The wavy strip of `n_stations` by `n_across` vertices, and for each of the three channels
/// the wall's surface charge at each station and the charge that gives each vertex (numga's
/// `channels`).
pub fn channels(n_stations: usize, n_across: usize) -> (Strip, [Vec<f64>; 3], [Field<Scalar>; 3]) {
    let angles: Vec<f64> = (0..n_stations)
        .map(|station| TAU * station as f64 / n_stations as f64)
        .collect();
    let widths: Vec<f64> = angles
        .iter()
        .map(|&angle| MEAN_HALF_WIDTH + HALF_WIDTH_SWING * wave(angle))
        .collect();
    let surface = PHASES.map(|phase| -> Vec<f64> {
        let charges = angles
            .iter()
            .map(|&angle| CHARGE_SWING * wave(angle + phase));
        charges.collect()
    });
    let charges = [0, 1, 2].map(|k| wall_charge(n_across, WAVELENGTH, &widths, &surface[k]));
    (strip(n_across, WAVELENGTH, &widths), surface, charges)
}

/// One wavy channel under the battery.
#[allow(dead_code)] // the drawing shows the charge, the speeds, the driving potential and the
// stripes; the tests read the rest
pub struct Pumped {
    /// The equilibrium potential and the ions' charge density at the vertices.
    pub potential: Field<Scalar>,
    pub density: Field<Scalar>,
    pub transport: Transport,
    pub conductivity: Field<Scalar>,
    /// The liquid's velocity at the vertices.
    pub speeds: Field<Point>,
    /// The potential that drives: the induced one with the applied field's fall along the
    /// channel, which is `fall` over a period.
    pub drive_potential: Field<Scalar>,
    pub fall: f64,
    /// The viscous and the Joule heat at the vertices, together.
    pub heat: Field<Scalar>,
    /// The neutral stripes, frame after frame.
    pub stripes: Vec<Field<Scalar>>,
}

/// The three wavy channels under the battery (numga's `channel_flows`), their stripes over
/// `n_frames` frames, and the forces on the first channel's liquid at rest, osmotic and
/// electric.
pub struct ChannelFlows {
    pub site: Site,
    pub surface_charges: [Vec<f64>; 3],
    pub channels: Vec<Pumped>,
    #[allow(dead_code)] // numga's check of the forces is a test here; nothing draws them
    pub forces: [Field<Point>; 2],
}

pub fn channel_flows(n_stations: usize, n_across: usize, n_frames: usize) -> ChannelFlows {
    let (strip, surface_charges, charges) = channels(n_stations, n_across);
    let site = site(strip);
    let channel = &site.channel;
    let along = site.vertices.map(|vertex| x() & vertex);
    let axial_field = (x() & battery().commutator(time())).s();
    let stripes = along.map(|along| {
        let lit = (1.0 + phasor(TAU * along.s() / STRIPE_SPACING).e20()) / 2.0;
        Scalar::new(lit.powi(STRIPE_SHARPNESS))
    });
    // The flows first: the stripes of all three move at the first channel's mean speed.
    let flows: Vec<_> = par_map(&charges, |charges| {
        let potential = double_layer(channel, charges, &ELECTROLYTE, N_NEWTON_STEPS);
        let liquid = liquid(channel, &potential, &ELECTROLYTE);
        let transport = liquid.under(channel, battery());
        let (viscous, joule) =
            entropy_production(channel, ELECTROLYTE.viscosity, &liquid, &transport);
        (potential, liquid.conductivity, transport, &viscous + &joule)
    });
    let first_speed = (pump() & flows[0].2.flux).s() / (2.0 * MEAN_HALF_WIDTH);
    let stripes: Vec<_> = par_map(&flows, |(_, _, transport, _)| {
        dye_transport(
            channel,
            &over(&transport.velocities, first_speed),
            &over(&transport.field, first_speed),
            0.0,
            DYE_MOBILITY,
            PUMPED_DIFFUSIVITY,
            stripes.clone(),
            PUMPED_DT,
            n_frames,
            PUMPED_STRIDE,
        )
    });
    let forces = equilibrium_forces(channel, &flows[0].0, &ELECTROLYTE);
    let channels = flows
        .into_iter()
        .zip(stripes)
        .map(
            |((potential, conductivity, transport, heat), stripes)| Pumped {
                density: charge_density(&potential),
                speeds: channel.on_vertices(&transport.velocities),
                drive_potential: transport
                    .induced
                    .zip_with(&along, |induced, along| induced - along * axial_field),
                fall: axial_field * WAVELENGTH,
                potential,
                transport,
                conductivity,
                heat,
                stripes,
            },
        )
        .collect();
    ChannelFlows {
        site,
        surface_charges,
        channels,
        forces,
    }
}

// --- the slit generators ------------------------------------------------------------------

/// The largest share of a pump's power that a slit turns into electric power, from its
/// response to the two experiments: `readings[i][j]` is the flux of experiment `j` read by
/// experiment `i` (Onsager's coefficients).
#[allow(clippy::disallowed_methods)] // a physical law: the efficiency at the matched load
fn peak_efficiency(readings: [[f64; 2]; 2]) -> f64 {
    let coupling = readings[0][1] * readings[0][1] / (readings[0][0] * readings[1][1]);
    let root = 1.0 + (1.0 - coupling).sqrt();
    coupling / (root * root)
}

/// The peak efficiency of the straight slit of half width `half_width` whose walls carry
/// `surface_charge`, on `n_across` vertices from wall to wall.
pub fn slit_efficiency(half_width: f64, surface_charge: f64, n_across: usize) -> f64 {
    let length = 2.0 * half_width;
    let widths = [half_width; N_GENERATOR_COLUMNS];
    let charges = [surface_charge; N_GENERATOR_COLUMNS];
    let site = site(strip(n_across, length, &widths));
    let wall_charges = wall_charge(n_across, length, &widths, &charges);
    let potential = double_layer(&site.channel, &wall_charges, &ELECTROLYTE, N_NEWTON_STEPS);
    let liquid = liquid(&site.channel, &potential, &ELECTROLYTE);
    let experiments = [pump(), battery()];
    let fluxes: [Flux; 2] = experiments.map(|drive| liquid.under(&site.channel, drive).flux);
    peak_efficiency(experiments.map(|reading| fluxes.map(|flux| (reading & flux).s())))
}

/// Each slit's peak efficiency over the grid (numga's `generator_efficiency`), on `n_across`
/// vertices from wall to wall: half width after half width, each over the surface charges.
pub fn generator_efficiency(n_across: usize) -> Vec<f64> {
    let half_widths = geomspace(HALF_WIDTHS, N_WIDTHS);
    let surface_charges = geomspace(SURFACE_CHARGES, N_CHARGES);
    let slits: Vec<(f64, f64)> = half_widths
        .iter()
        .flat_map(|&width| surface_charges.iter().map(move |&charge| (width, -charge)))
        .collect();
    par_map(&slits, |&(width, charge)| {
        slit_efficiency(width, charge, n_across)
    })
}

// --- the capillary ------------------------------------------------------------------------

/// The capillary, widest at its ends and narrowest at its neck, uniformly charged (numga's
/// `capillary`): its strip and the charge at each vertex.
pub fn capillary(swing: f64, n_stations: usize, n_across: usize) -> (Strip, Field<Scalar>) {
    let widths: Vec<f64> = (0..n_stations)
        .map(|station| TAU * station as f64 / n_stations as f64)
        .map(|angle| CAPILLARY_HALF_WIDTH + swing * phasor(angle).e20())
        .collect();
    let surface = vec![CAPILLARY_CHARGE; n_stations];
    (
        strip(n_across, CAPILLARY_LENGTH, &widths),
        wall_charge(n_across, CAPILLARY_LENGTH, &widths, &surface),
    )
}

/// The capillary under a fall of pressure and under an electric field, each scaled to unit
/// mean speed, and the four dye bands (numga's `capillary_transport`).
pub struct Capillary {
    pub site: Site,
    pub density: Field<Scalar>,
    /// Per experiment (the pump, the battery), at unit mean speed: the drive, the liquid's
    /// velocity on the triangles and at the vertices, the driving potential and its fall over
    /// the capillary's length.
    #[allow(dead_code)] // numga returns the scaled drives and draws nothing of them
    pub drives: [Drive; 2],
    pub velocities: [Field<Point>; 2],
    pub flows: [Field<Point>; 2],
    pub drive_potentials: [Field<Scalar>; 2],
    pub falls: [f64; 2],
    /// The four runs' dye, frame after frame.
    pub dyes: Vec<Vec<Field<Scalar>>>,
}

pub fn capillary_transport(
    swing: f64,
    n_stations: usize,
    n_across: usize,
    n_frames: usize,
) -> Capillary {
    let (strip, wall_charges) = capillary(swing, n_stations, n_across);
    let site = site(strip);
    let channel = &site.channel;
    let potential = double_layer(channel, &wall_charges, &ELECTROLYTE, N_NEWTON_STEPS);
    let liquid = liquid(channel, &potential, &ELECTROLYTE);
    let along = site.vertices.map(|vertex| x() & vertex);
    let band = along.map(|along| {
        let off = (along.s() - BAND_MIDDLE) / BAND_WIDTH;
        Scalar::new((-off * off / 2.0).exp())
    });
    let experiments = [pump(), battery()];
    let transports = experiments.map(|drive| liquid.under(channel, drive));
    let mean_speeds =
        [0, 1].map(|i| (pump() & transports[i].flux).s() / (2.0 * CAPILLARY_HALF_WIDTH));
    let velocities = [0, 1].map(|i| over(&transports[i].velocities, mean_speeds[i]));
    let fields = [0, 1].map(|i| over(&transports[i].field, mean_speeds[i]));
    let axial_fields = experiments.map(|drive| (x() & drive.commutator(time())).s());
    let runs: Vec<usize> = (0..RUN_DRIVES.len()).collect();
    let dyes = par_map(&runs, |&run| {
        let drive = RUN_DRIVES[run];
        dye_transport(
            channel,
            &velocities[drive],
            &fields[drive],
            DYE_CHARGES[run],
            DYE_MOBILITY,
            DYE_DIFFUSIVITY,
            band.clone(),
            DYE_DT,
            n_frames,
            DYE_STRIDE,
        )
    });
    Capillary {
        density: charge_density(&potential),
        drives: [0, 1].map(|i| experiments[i] * (1.0 / mean_speeds[i])),
        flows: [0, 1].map(|i| channel.on_vertices(&velocities[i])),
        drive_potentials: [0, 1].map(|i| {
            let driving = |induced: Scalar, along: Scalar| induced - along * axial_fields[i];
            over(
                &transports[i].induced.zip_with(&along, driving),
                mean_speeds[i],
            )
        }),
        falls: [0, 1].map(|i| axial_fields[i] * CAPILLARY_LENGTH / mean_speeds[i]),
        velocities,
        dyes,
        site,
    }
}
