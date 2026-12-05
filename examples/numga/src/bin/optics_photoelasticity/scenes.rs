//! numga's scenes (`scenarios.py`): a disk squeezed across its diameter, a disk pressed at three
//! points, a plate with a hole pulled along its length, and a box of beads pressed by a lid, in
//! one wavelength and in white light, as the load rises and as the polariscope turns.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_8, PI, TAU};

use gax::sta::Even;
use gax_colour::ops::{Map, colour_map};
use gax_colour::{Light, LinearRgb};
use gax_numga_examples::par_map;
use gax_numga_examples::rng::{Draw, rng};
use gax_numga_examples::shared::optics_spectrum::White;

use super::photoelasticity::{
    C, Cut, Field, OpticalMap, Planar, Stress, axis_field, disk_stress, dyad, kirsch_stress,
    no_optics, planar, principal_paths, principal_stresses, quarter_turn, quarter_wave_plates,
    transmitted, turn, x, y,
};
use super::pile::{
    Beads, LitBead, Pile, advance, contact_deviator, covering, lit_beads, rim_deviator,
};

/// The disks' radius and the plates' thickness in mm, and the stress-optic coefficient of
/// polycarbonate per MPa.
pub const DISK_RADIUS: f64 = 20.0;
pub const THICKNESS: f64 = 6.0;
pub const STRESS_OPTIC: f64 = 7e-5;
/// The hole's radius and half the width of the plate's square window in mm, and the remote
/// tension in MPa.
pub const HOLE_RADIUS: f64 = 10.0;
pub const HOLE_EXTENT: f64 = 30.0;
pub const FAR_TENSION: f64 = 1.5;
/// Pixels per side of a picture, and samples per pixel side averaged into each pixel.
pub const PIXELS: usize = 300;
pub const SUPERSAMPLE: usize = 2;
/// Half the width of the window around a disk, in disk radii.
pub const DISK_MARGIN: f64 = 1.06;
/// The one wavelength of the monochromatic views, nm.
pub const MONOCHROME: f64 = 550.0;
/// Peak loads, force per mm of thickness in N/mm, and the angles of the rim points they press
/// on.
pub const SQUEEZE_LOAD: f64 = 80.0;
pub const SQUEEZE_ANGLES: [f64; 2] = [FRAC_PI_2, -FRAC_PI_2];
pub const TRIPLE_LOAD: f64 = 60.0;
pub const TRIPLE_ANGLES: [f64; 3] = [
    FRAC_PI_2,
    FRAC_PI_2 + TAU / 3.0,
    FRAC_PI_2 + 2.0 * TAU / 3.0,
];
/// The angles of the crossed linear polariscopes, from the plate's `x` direction: along it, and
/// an eighth of a quarter turn from it.
pub const POLARIZER_ANGLES: [f64; 2] = [0.0, FRAC_PI_8];
/// The load rises as a steady ramp over this many frames; the turning polariscope sweeps a
/// quarter turn in this many.
pub const N_LOAD_FRAMES: usize = 125;
pub const N_TURN_FRAMES: usize = 100;

/// The visible wavelengths of the white light, in nm: 400 to 700, ten apart.
pub fn wavelengths() -> impl Iterator<Item = f64> {
    (0..=30).map(|k| 400.0 + 10.0 * f64::from(k))
}

/// The angle of the period by which a principal stress of one MPa delays light of `wavelength`
/// (in nm) across the plate's thickness.
pub fn delay_per_stress(wavelength: f64) -> f64 {
    TAU * STRESS_OPTIC * THICKNESS / (wavelength * 1e-6)
}

/// The sample centres of the square window of half-width `extent`, `side` to a side, row by row
/// from the bottom.
pub fn sample_grid(extent: f64, side: usize) -> Vec<Planar> {
    let centre = |i: usize| (i as f64 + 0.5) * (2.0 * extent / side as f64) - extent;
    (0..side * side)
        .map(|k| planar(centre(k % side), centre(k / side)))
        .collect()
}

/// A plate over its window: the half-width of the window, the radius of its round boundary, the
/// samples to a side, and at each sample the principal stresses and their directions.
pub struct Plate {
    pub extent: f64,
    pub outline: f64,
    pub side: usize,
    pub principal: Vec<[f64; 2]>,
    pub directions: Vec<[Planar; 2]>,
}

impl Plate {
    fn sampled(
        extent: f64,
        outline: f64,
        side: usize,
        stress: impl Fn(Planar) -> Stress + Sync,
    ) -> Plate {
        let solved = par_map(&sample_grid(extent, side), |p| {
            principal_stresses(stress(*p))
        });
        Plate {
            extent,
            outline,
            side,
            principal: solved.iter().map(|s| s.0).collect(),
            directions: solved.iter().map(|s| s.1).collect(),
        }
    }
}

/// The rim points at `angles` of the disk, and the forces pressing there toward its centre
/// with `load`.
pub fn rim_loads(angles: &[f64], load: f64) -> (Vec<Planar>, Vec<Cut>) {
    let contacts = angles
        .iter()
        .map(|a| (turn(*a) >> x().hodge()) * DISK_RADIUS);
    let forces = angles.iter().map(|a| (turn(*a) >> x()) * -load);
    (contacts.collect(), forces.collect())
}

/// A disk pressed toward its centre with `load` at the rim points at `angles`: its stress over
/// its window, nothing outside the disk.
pub fn pressed_disk(angles: &[f64], load: f64, side: usize) -> Plate {
    let (contacts, forces) = rim_loads(angles, load);
    Plate::sampled(DISK_MARGIN * DISK_RADIUS, DISK_RADIUS, side, |p| {
        if p.antinorm() < DISK_RADIUS {
            disk_stress(p, DISK_RADIUS, &contacts, &forces)
        } else {
            Stress::zero()
        }
    })
}

/// A tension along `x`: the traction along `x*` on each cut, by how far `x*` crosses it.
pub fn uniaxial(tension: f64) -> Stress {
    let pull = x().hodge();
    dyad(pull, pull) * tension
}

/// A plate with a hole pulled along `x` by [`FAR_TENSION`]: Kirsch's stress over its window,
/// nothing inside the hole.
pub fn pulled_plate(side: usize) -> Plate {
    let remote = uniaxial(FAR_TENSION);
    Plate::sampled(HOLE_EXTENT, HOLE_RADIUS, side, |p| {
        if p.antinorm() >= HOLE_RADIUS {
            kirsch_stress(p, HOLE_RADIUS, remote)
        } else {
            Stress::zero()
        }
    })
}

/// A polariscope: the field entering the plate, the optics after it, and the analyser's axis.
#[derive(Clone, Copy, Debug)]
pub struct Polariscope {
    pub incident: Field,
    pub exit_optics: OpticalMap,
    pub analyser: Planar,
}

impl Polariscope {
    /// Crossed linear polarizers, the first along `axis`.
    pub fn linear(axis: Planar) -> Polariscope {
        Polariscope {
            incident: axis_field(axis).map_coefs(C::real),
            exit_optics: no_optics(),
            analyser: quarter_turn() >> axis,
        }
    }

    /// Crossed circular polarizers: a linear polarizer along `axis` and a quarter-wave plate an
    /// eighth of a turn from it, the plate, and the same pair crossed. The two quarter-wave
    /// plates undo each other, so the view is dark without stress.
    pub fn circular(axis: Planar) -> Polariscope {
        let (entrance, exit) = quarter_wave_plates(axis);
        Polariscope {
            incident: entrance.of(axis_field(axis).map_coefs(C::real)),
            exit_optics: exit,
            analyser: quarter_turn() >> axis,
        }
    }

    /// The amplitudes of the plate's two paths through the polariscope.
    pub fn paths(&self, directions: [Planar; 2]) -> [C; 2] {
        principal_paths(directions, self.incident, self.exit_optics, self.analyser)
    }
}

/// The axis at an angle from the plate's `x` direction.
pub fn axis(angle: f64) -> Planar {
    turn(angle) >> x().hodge()
}

/// Crossed linear polariscopes along `axes` and a circular polariscope along the first: without
/// stress, every view is dark.
pub fn polariscopes(axes: [Planar; 2]) -> [Polariscope; 3] {
    [
        Polariscope::linear(axes[0]),
        Polariscope::linear(axes[1]),
        Polariscope::circular(axes[0]),
    ]
}

/// The amplitudes of each principal path in the three polariscopes of [`polariscopes`].
#[cfg(test)]
pub fn polariscope_paths(directions: [Planar; 2], axes: [Planar; 2]) -> [[C; 2]; 3] {
    polariscopes(axes).map(|view| view.paths(directions))
}

/// The share of light of `wavelength` passed as the stress scales with `load`.
pub fn loading(principal: [f64; 2], paths: [C; 2], load: f64, wavelength: f64) -> f64 {
    transmitted(
        principal.map(|p| p * load),
        paths,
        delay_per_stress(wavelength),
    )
}

/// The share of light of `wavelength` a crossed linear polariscope passes when turned by
/// `angle`.
pub fn turning(principal: [f64; 2], directions: [Planar; 2], angle: f64, wavelength: f64) -> f64 {
    let paths = Polariscope::linear(axis(angle)).paths(directions);
    transmitted(principal, paths, delay_per_stress(wavelength))
}

/// The light of one wavelength at intensity `share`, as grey.
pub fn grey(share: f64) -> Light {
    LinearRgb::rgb(1.0, 1.0, 1.0).faded(share as f32)
}

/// A picture of a plate: `side` pixels a side, row by row from the bottom, each the average of
/// the `supersample` by `supersample` samples of `light` in it.
pub struct Picture {
    pub side: usize,
    pub lights: Vec<Light>,
}

pub fn picture(
    plate: &Plate,
    supersample: usize,
    light: impl Fn(usize) -> Light + Sync,
) -> Picture {
    let side = plate.side / supersample;
    let pixels: Vec<usize> = (0..side * side).collect();
    let share = ((supersample * supersample) as f32).recip();
    let lights = par_map(&pixels, |k| {
        let (row, column) = (k / side * supersample, k % side * supersample);
        let block = (0..supersample * supersample)
            .map(|s| light((row + s / supersample) * plate.side + column + s % supersample));
        block.fold(gax_colour::light::DARK, |sum, l| sum + l) * share
    });
    Picture { side, lights }
}

// --- the box of beads ---------------------------------------------------------------------

/// A box of rubbery beads: the smallest and largest radius in mm, their count and how many the
/// pour lays side by side, the box's half-width in mm, the beads' density in g/mm³, and the
/// seed of their sizes and places.
pub const BEAD_RADII: [f64; 2] = [6.5, 11.0];
pub const N_BEADS: usize = 180;
pub const N_POURED_COLUMNS: usize = 10;
pub const BOX_HALF_WIDTH: f64 = 120.0;
pub const BEAD_DENSITY: f64 = 1.1e-3;
pub const POUR_SEED: u64 = 3;
/// Contact stiffness across and along a contact in N/mm and their damping in g/ms, the friction
/// coefficient of rubber on rubber, the lid's mass in g and the damping of its guide in g/ms,
/// about critical for the lid resting on the pile, gravity in mm/ms², and the time step in ms.
/// Stronger damping along a contact turns a light bead's spin faster than the time step can
/// follow.
pub const CONTACT_STIFFNESS: f64 = 150.0;
pub const CONTACT_DAMPING: f64 = 12.0;
pub const SHEAR_STIFFNESS: f64 = 75.0;
pub const SHEAR_DAMPING: f64 = 6.0;
pub const FRICTION: f64 = 0.9;
pub const LID_MASS: f64 = 200.0;
pub const LID_DAMPING: f64 = 1200.0;
pub const GRAVITY: f64 = 9.81e-3;
pub const DT: f64 = 0.02;
/// The lid's peak load in N, and the share of the cycle over which the load turns at the peak.
pub const PEAK_LID_LOAD: f64 = 400.0;
pub const PEAK_TURN: f64 = 0.1;
/// Each bead reads this many of its strongest contacts.
pub const N_STRONGEST: usize = 6;
/// The stress frozen into a bead's rim in MPa, a third of an order through the plate, growing as
/// this power of the distance from the centre; and the share of the light the beads' material
/// passes, slightly warm.
pub const EDGE_STRESS: f64 = 0.4;
pub const EDGE_POWER: f64 = 8.0;
pub const BEAD_TINT: [f64; 3] = [0.94, 0.92, 0.87];
/// A circular polariscope's light depends on the stress difference alone, so it is charted
/// once, at this many stress differences up to the largest in MPa, at wavelengths 1 nm apart.
pub const N_CHART: usize = 8192;
pub const CHART_REACH: f64 = 100.0;
/// The margin of the pile's window about the box, mm.
pub const PILE_MARGIN: f64 = 6.0;

/// Beads of sizes drawn at random between the two radii, laid in staggered rows of `n_columns`
/// above the floor of the box, at rest, with the lid above them. (numga draws from numpy's
/// generator, which cannot be reproduced: the port's pile is another pour of the same kind.)
pub fn poured(n_beads: usize, n_columns: usize) -> (Pile, Beads) {
    let mut draws = rng(POUR_SEED);
    let radii: Vec<f64> = (0..n_beads)
        .map(|_| draws.range(BEAD_RADII[0], BEAD_RADII[1]))
        .collect();
    let masses: Vec<f64> = radii
        .iter()
        .map(|r| PI * r * r * THICKNESS * BEAD_DENSITY)
        .collect();
    let n_rows = n_beads / n_columns;
    let spacing = 2.0 * BEAD_RADII[1] + 2.0;
    let positions = (0..n_rows * n_columns).map(|k| {
        let (row, column) = (k / n_columns, k % n_columns);
        let across = (column as f64 - (n_columns - 1) as f64 / 2.0) * spacing
            + draws.range(-1.0, 1.0) * (spacing / 2.0 - BEAD_RADII[1]);
        planar(across, spacing * (row as f64 + 0.5))
    });
    let pile = Pile {
        positions: positions.collect(),
        velocities: vec![Planar::zero(); n_beads],
        spins: vec![0.0; n_beads],
        stretches: vec![Vec::new(); n_beads],
        lid: spacing * (n_rows as f64 + 0.5),
        lid_rate: 0.0,
    };
    let inertias = masses.iter().zip(&radii).map(|(m, r)| m * r * r / 2.0);
    let beads = Beads {
        inertias: inertias.collect(),
        radii,
        masses,
        half_width: BOX_HALF_WIDTH,
        stiffness: CONTACT_STIFFNESS,
        damping: CONTACT_DAMPING,
        shear_stiffness: SHEAR_STIFFNESS,
        shear_damping: SHEAR_DAMPING,
        friction: FRICTION,
        lid_mass: LID_MASS,
        lid_damping: LID_DAMPING,
    };
    (pile, beads)
}

/// The press's schedule: steps per frame; the pile settles unrecorded for `settle_frames`'
/// time, then the lid's load runs through one cycle of `press_frames` up to its peak and back at
/// a steady rate, and rests at nothing for `rest_frames`. The first presses shift beads for
/// good, so the lid presses the settled pile through `shakedown_cycles` cycles unrecorded before
/// the cycle shown, which then ends where it starts.
#[derive(Clone, Copy, Debug)]
pub struct Press {
    pub frame_steps: usize,
    pub settle_frames: usize,
    pub press_frames: usize,
    pub rest_frames: usize,
    pub shakedown_cycles: usize,
}

impl Press {
    /// numga's schedule.
    pub const NUMGA: Press = Press {
        frame_steps: 200,
        settle_frames: 250,
        press_frames: 200,
        rest_frames: 20,
        shakedown_cycles: 2,
    };

    /// The lid's load at the start of each frame of a cycle, and at its end: rising at a steady
    /// rate from nothing to [`PEAK_LID_LOAD`], turning smoothly, falling back as steadily and
    /// resting at nothing.
    pub fn loads(&self) -> Vec<f64> {
        let frames = 0..=self.press_frames + self.rest_frames;
        let loads = frames.map(|frame| {
            let elapsed = frame.min(self.press_frames) as f64;
            // The share of the half cycle still to go to the peak, rounded off into a parabola
            // within `PEAK_TURN` of it.
            let from_peak = (2.0 * elapsed / self.press_frames as f64 - 1.0).abs();
            let rounded = if from_peak < PEAK_TURN {
                (from_peak.powi(2) + PEAK_TURN.powi(2)) / (2.0 * PEAK_TURN)
            } else {
                from_peak
            };
            PEAK_LID_LOAD * (1.0 - rounded) / (1.0 - PEAK_TURN / 2.0)
        });
        loads.collect()
    }
}

/// The pile at every frame of the lid's cycle; before it, unrecorded, the poured beads settle
/// under gravity and the lid presses them through the same cycle `shakedown_cycles` times.
pub fn pressing(mut pile: Pile, beads: &Beads, press: &Press) -> Vec<Pile> {
    // The lid falls onto the pile freely; the press's guide damps it once the press begins.
    let falling = Beads {
        lid_damping: 0.0,
        ..beads.clone()
    };
    for _ in 0..press.settle_frames {
        advance(
            &mut pile,
            &falling,
            [0.0; 2],
            GRAVITY,
            DT,
            press.frame_steps,
        );
    }
    let loads = press.loads();
    let mut frames = Vec::new();
    for cycle in 0..=press.shakedown_cycles {
        for ends in loads.windows(2) {
            if cycle == press.shakedown_cycles {
                frames.push(pile.clone());
            }
            advance(
                &mut pile,
                beads,
                [ends[0], ends[1]],
                GRAVITY,
                DT,
                press.frame_steps,
            );
        }
    }
    frames
}

/// The light a circular polariscope passes of white light through each stress difference,
/// whatever the principal directions: the differences `step` apart from nothing.
pub struct Chart {
    pub step: f64,
    pub lights: Vec<Light>,
}

impl Chart {
    /// The light of a stress difference, read between the chart's entries and at its end past
    /// it.
    pub fn light(&self, difference: f64) -> Light {
        let last = self.lights.len() - 1;
        let entry = (difference / self.step).min(last as f64);
        let below = entry as usize;
        let above = (below + 1).min(last);
        self.lights[below].mix_light(self.lights[above], (entry - below as f64) as f32)
    }
}

/// The chart of `n_chart` stress differences from nothing to [`CHART_REACH`].
pub fn difference_chart(n_chart: usize) -> Chart {
    let step = CHART_REACH / (n_chart - 1) as f64;
    let directions = [x().hodge(), y().hodge()];
    let paths = Polariscope::circular(directions[0]).paths(directions);
    let white = White::new((0..=300).map(|k| 400.0 + f64::from(k)));
    let entries: Vec<usize> = (0..n_chart).collect();
    let lights = par_map(&entries, |k| {
        let principal = [0.0, *k as f64 * step];
        white.through(|w| transmitted(principal, paths, delay_per_stress(w)))
    });
    Chart { step, lights }
}

/// The window about the box, from just below its floor: its middle and its half-width.
pub fn pile_extent(half_width: f64) -> (Planar, f64) {
    let half = half_width + PILE_MARGIN;
    (planar(0.0, half - PILE_MARGIN), half)
}

/// One frame of the pile, lit: each bead with its strongest contacts, and the lid's height.
pub struct LitPile {
    pub beads: Vec<LitBead>,
    pub lid: f64,
}

pub fn lit_pile(pile: &Pile, beads: &Beads) -> LitPile {
    LitPile {
        beads: lit_beads(pile, beads, DT, N_STRONGEST, THICKNESS),
        lid: pile.lid,
    }
}

/// The deviator of a bead's stress at `offset` from its centre: its contacts' spreads and the
/// stress frozen into its rim.
pub fn bead_deviator(bead: &LitBead, offset: Planar) -> Even {
    contact_deviator(bead, offset) + rim_deviator(bead, offset, EDGE_STRESS, EDGE_POWER)
}

/// The share of the light the beads' material passes, as a map of lights.
fn tint() -> Map {
    let [r, g, b] = BEAD_TINT;
    colour_map([[r, 0.0, 0.0], [0.0, g, 0.0], [0.0, 0.0, b]])
}

/// The light of the pile at a place of the box of `half_width`, between crossed and between
/// parallel circular polarizers: nothing and all of it outside the beads; in a bead, the chart's
/// light of the stress difference there through the bead's material, and what crossed
/// polarizers stop, which parallel ones pass.
pub fn pile_light(lit: &LitPile, half_width: f64, chart: &Chart, place: Planar) -> [Light; 2] {
    let white = LinearRgb::rgb(1.0, 1.0, 1.0);
    let (across, up) = ((x() & place).s(), (y() & place).s());
    let inside_box = across.abs() < half_width && up > 0.0 && up < lit.lid;
    let Some(bead) = covering(&lit.beads, place).filter(|_| inside_box) else {
        return [gax_colour::light::DARK, white];
    };
    let crossed = chart.light(bead_deviator(bead, place - bead.centre).norm());
    let tint = tint();
    [crossed, white - crossed].map(|l| LinearRgb::from_point(tint.of(l.point())))
}
