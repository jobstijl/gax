//! numga's `fluids/electrokinetics`: a liquid and its ions driven through charged channels.
//!
//! A charged wall draws counter-ions into a screening cloud, the double layer. A fall of
//! pressure along the channel pushes the liquid and carries the cloud's charge with it, a
//! streaming current; an electric field pulls the cloud and drags the liquid along,
//! electro-osmosis, beside the ions' own conduction. Where the width or the wall's charge
//! varies along the channel, an induced potential keeps the current the same through every
//! station while the liquid turns in cells.
//!
//! In numga's `x+y+t-w0` times `v0` (`quantities.rs`, declared with `gax::algebra!`): the
//! plane's spacetime with a projective direction, joined with a degenerate direction for
//! volume. A parcel of liquid is `volume + charge · time`; a drive is minus a potential's
//! gradient wedged with what it reads, `-(gradient ^ (pressure · v + potential · t))`, a force
//! on a parcel by the commutator and a power on a flux by `&`. The double layer is a damped
//! Newton iteration on the Poisson-Boltzmann balance; the flow is one block system of the
//! stream function and the induced potential, factored once per channel for every drive.
//!
//! Left: three wavy channels under the same battery, whose wall charge is a wave in phase with
//! the wave of their width, a quarter wave behind and opposed: the ions' charge (magenta
//! positive, green negative, as the walls'), streaks along the flow, the driving potential's
//! level lines, and stripes of a neutral dye, pumped forward, hardly, and backward. Right,
//! top: the largest share of a pump's power that a straight slit returns as electric power,
//! over its half width and its wall charge; and the velocity across a capillary under a fall
//! of pressure (a parabola) and under a field (a plug). Bottom: a band of dye in a necked
//! capillary at the same mean speed, smeared by the pressure's parabola, carried whole by the
//! field, with a positive and a negative dye drifting apart from the neutral one.

mod electrokinetics;
mod quantities;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::signal::frame;
use gax_numga_examples::{
    Anim, Axes, Canvas, Light, Point2, Rect, backdrop, caption, colormap, contour, label_under,
    palette, plot, run_with,
};
use quantities::{Point, Scalar, x, y};
use scenes::*;

/// numga shows a state of the dyes every 40 ms.
const FRAME_SECONDS: f32 = 0.04;
/// The level lines of a driving potential over its largest fall (numga's `n_equipotentials`).
const EQUIPOTENTIALS: f64 = 16.0;
/// A streak every so many columns and rows of a strip, and the room around a strip as a share
/// of its largest half width.
const STREAK_STRIDE: usize = 4;
const CHANNEL_MARGIN: f32 = 0.15;
const CAPILLARY_MARGIN: f32 = 0.06;
/// The dye concentration shown at full strength in the capillary (numga's `dye_full`).
const DYE_FULL: f64 = 0.4;
/// The efficiency's level lines.
const EFFICIENCY_LEVELS: [f32; 4] = [0.01, 0.02, 0.04, 0.06];

/// The sizes of a run: the wavy channels' stations and vertices across, the capillary's, the
/// slits' vertices across, and the frames of the dyes.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub channels: [usize; 2],
    pub capillary: [usize; 2],
    pub slits: usize,
    pub frames: usize,
}

// One loop shows both animations frame for frame.
const _: () = assert!(N_PUMPED_FRAMES == N_DYE_FRAMES);

impl Sizes {
    /// numga's, but for the capillary, which has half numga's vertices each way: at numga's
    /// 192 by 121 its start takes 37 s here (the double layer's twenty Newton steps factor
    /// 23 232 unknowns at 0.9 s each, the coupled flow 46 000 once in 17 s), at 96 by 61
    /// 4 s. The tests hold numga's size.
    pub fn shown() -> Sizes {
        Sizes {
            channels: [N_STATIONS, N_ACROSS],
            capillary: [N_CAPILLARY_STATIONS / 2, N_CAPILLARY_ACROSS / 2 + 1],
            slits: N_ACROSS,
            frames: N_DYE_FRAMES,
        }
    }

    /// The smallest strips that are strips, for a test that everything draws.
    #[cfg(test)]
    pub fn smallest() -> Sizes {
        Sizes {
            channels: [4, 3],
            capillary: [4, 3],
            slits: 3,
            frames: 1,
        }
    }
}

/// A strip opened at its seam, as the drawing reads it: its vertices are a grid of stations
/// by rows, the first station again after the last, a period further along.
struct Opened {
    stations: usize,
    rows: usize,
    period: f64,
    /// The half width at each station, the first again after the last.
    half_widths: Vec<f64>,
}

impl Opened {
    fn of(site: &Site) -> Opened {
        let (rows, stations) = (site.strip.n_across, site.strip.upper_wall.len());
        let half = |station: usize| (y() & site.vertices.site(site.strip.upper_wall[station])).s();
        Opened {
            stations,
            rows,
            period: site.strip.period,
            half_widths: (0..=stations).map(|k| half(k % stations)).collect(),
        }
    }

    /// The half width `along` stations from the first.
    fn half_width(&self, along: f64) -> f64 {
        let before = (along as usize).min(self.stations - 1);
        let share = along - before as f64;
        self.half_widths[before] * (1.0 - share) + self.half_widths[before + 1] * share
    }

    fn widest(&self) -> f64 {
        self.half_widths.iter().copied().fold(0.0, f64::max)
    }

    /// A vertex field on the grid, row by row; the first station's values again after the
    /// last, less `fall` (a potential falls by that over a period).
    fn grid(&self, field: &Field<Scalar>, fall: f64) -> Vec<f64> {
        let cells = (0..self.rows).flat_map(|row| (0..=self.stations).map(move |k| (row, k)));
        cells
            .map(|(row, station)| {
                let wrapped = if station == self.stations { fall } else { 0.0 };
                field.site((station % self.stations) * self.rows + row).s() - wrapped
            })
            .collect()
    }

    /// The fractional station and row of a place in the channel, and nothing outside it.
    fn cell(&self, p: Point2) -> Option<[f64; 2]> {
        let [along, up] = p.to_euclidean().map(f64::from);
        let station = (along / self.period * self.stations as f64).clamp(0.0, self.stations as f64);
        let half = self.half_width(station);
        let inside = up.abs() <= half;
        inside.then(|| [station, (up / half + 1.0) / 2.0 * (self.rows - 1) as f64])
    }

    /// The place of a fractional station and row.
    fn place(&self, station: f64, row: f64) -> Point2 {
        let along = station * self.period / self.stations as f64;
        let up = self.half_width(station) * (2.0 * row / (self.rows - 1) as f64 - 1.0);
        Point2::xy(along as f32, up as f32)
    }
}

/// A strip as it is drawn: the ions' charge density on its grid, the streaks of its flow, the
/// level lines of its driving potential, its walls by the sign of their charge, and its dyes,
/// each a light and its grid frame after frame.
struct StripShown {
    opened: Opened,
    density: Vec<f64>,
    streaks: Vec<[Point2; 2]>,
    lines: Vec<[Point2; 2]>,
    walls: [Vec<[Point2; 2]>; 2],
    dyes: Vec<(Light, Vec<Vec<f64>>)>,
}

impl StripShown {
    /// The strip of `site` with the charge `density`, the liquid's velocity `flow` at the
    /// vertices (streaks at full length at `fastest`), the driving `potential` that falls by
    /// `fall` over a period (level lines `spacing` apart), and the walls' `surface` charge.
    #[allow(clippy::too_many_arguments)] // what one strip shows
    fn new(
        site: &Site,
        density: &Field<Scalar>,
        flow: &Field<Point>,
        fastest: f64,
        potential: &Field<Scalar>,
        fall: f64,
        spacing: f64,
        surface: &[f64],
    ) -> StripShown {
        let opened = Opened::of(site);
        let (stations, rows) = (opened.stations, opened.rows);
        // One streak per block of vertices, as long as the flow is fast against the fastest.
        let cells = (0..stations * rows).map(|vertex| [vertex / rows, vertex % rows]);
        let block = opened.period / stations as f64 * STREAK_STRIDE as f64;
        let streaks = plot::one_per_block(cells, STREAK_STRIDE.min(rows))
            .into_iter()
            .map(|vertex| {
                let centre = opened.place((vertex / rows) as f64, (vertex % rows) as f64);
                let [along, up] =
                    [x(), y()].map(|reading| (reading & flow.site(vertex)).s() as f32);
                let velocity = Point2::direction(along, up);
                plot::streak(centre, velocity, 0.9 * block as f32, fastest as f32)
            })
            .collect();
        // The level lines, half a spacing off the zero, on the grid and then in the plane.
        let levels: Vec<f32> = opened
            .grid(potential, fall)
            .iter()
            .map(|&level| (level / spacing - 0.5) as f32)
            .collect();
        let (lowest, highest) = levels
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let lines = (lowest.ceil() as i32..=highest.floor() as i32)
            .flat_map(|level| contour::segments(&levels, stations + 1, rows, level as f32))
            .map(|ends| {
                ends.map(|end| {
                    let [station, row] = end.to_euclidean().map(f64::from);
                    opened.place(station, row)
                })
            })
            .collect();
        // Each wall segment by the sign of its two stations' mean charge.
        let segment = |station: usize, row: usize| {
            [station, station + 1].map(|k| opened.place(k as f64, row as f64))
        };
        let walls = [true, false].map(|positive| {
            let charged = (0..stations)
                .filter(|&k| (surface[k] + surface[(k + 1) % stations] > 0.0) == positive);
            charged
                .flat_map(|k| [segment(k, 0), segment(k, rows - 1)])
                .collect()
        });
        StripShown {
            density: opened.grid(density, 0.0),
            opened,
            streaks,
            lines,
            walls,
            dyes: Vec::new(),
        }
    }

    /// With a dye of `light`, shown at full strength at the concentration `full`.
    fn with_dye(mut self, light: Light, full: f64, frames: &[Field<Scalar>]) -> StripShown {
        let shares = |dye: &Field<Scalar>| -> Vec<f64> {
            let grid = self.opened.grid(dye, 0.0);
            grid.iter().map(|&c| (c / full).clamp(0.0, 1.0)).collect()
        };
        self.dyes.push((light, frames.iter().map(shares).collect()));
        self
    }

    /// The strip at frame `k` in `rect`, a `margin` of its widest half width around it; the
    /// charge density is at full colour at `largest`.
    fn draw(&self, c: &mut Canvas, rect: Rect, k: usize, largest: f64, margin: f32) {
        let opened = &self.opened;
        let period = opened.period as f32;
        let half = (opened.widest() as f32 * (1.0 + margin))
            .max(period / 2.0 * rect.height() / rect.width());
        let ax = Axes::new(rect, [0.0, period], [-half, half]);
        let columns = opened.stations + 1;
        ax.image(c, 1, |p| {
            let [station, row] = opened.cell(p)?;
            let density = plot::bilinear(&self.density, columns, station, row);
            let cloud = if density > 0.0 {
                palette::PURPLE
            } else {
                palette::GREEN
            };
            let strength = (density.abs() / largest) as f32;
            let liquid = palette::GRID.faded(0.6) + cloud.faded(0.9 * strength);
            let dyes = self.dyes.iter().map(|(light, frames)| {
                let share = plot::bilinear(&frames[k.min(frames.len() - 1)], columns, station, row);
                light.faded(0.8 * share as f32)
            });
            Some(dyes.fold(liquid, |sum, dye| sum + dye))
        });
        ax.stroke(c, &self.lines, 0.8, palette::INK.faded(0.3));
        ax.stroke(c, &self.streaks, 1.0, palette::INK.faded(0.55));
        ax.stroke(c, &self.walls[0], 2.0, palette::PURPLE);
        ax.stroke(c, &self.walls[1], 2.0, palette::GREEN);
    }
}

/// What the frames are drawn from.
pub struct Shown {
    /// The three wavy channels, and the largest charge density among them.
    channels: Vec<StripShown>,
    channel_density: f64,
    /// The slits' efficiencies, surface charge after surface charge, each over the half
    /// widths.
    efficiencies: Vec<f32>,
    /// The capillary under the pump and under the battery, the largest charge density, and
    /// the axial velocity across its widest station under each.
    capillary: [StripShown; 2],
    capillary_density: f64,
    profiles: [Vec<Point2>; 2],
    frames: usize,
}

/// The largest size of a field of numbers.
fn largest(field: &Field<Scalar>) -> f64 {
    field
        .iter()
        .map(|value| value.s().abs())
        .fold(0.0, f64::max)
}

/// The fastest flow along the channel among vertex velocities.
fn fastest(flows: &[&Field<Point>]) -> f64 {
    let speeds = flows.iter().flat_map(|flow| flow.iter());
    speeds
        .map(|velocity| (x() & velocity).s().abs())
        .fold(0.0, f64::max)
}

/// The axial velocity across the capillary's first station, the widest, over its mean there
/// (numga's `profiles_figure`): the triangles between the first two columns by their centres,
/// with no slip at the walls.
fn profile(capillary: &Capillary, experiment: usize) -> Vec<Point2> {
    let site = &capillary.site;
    let (rows, corners) = (site.strip.n_across, &site.channel.corners);
    let half = (y() & site.vertices.site(site.strip.upper_wall[0])).s();
    let mut samples: Vec<[f64; 2]> = (0..corners.outputs())
        .filter(|&f| (0..3).all(|k| corners.site(f, k) / rows <= 1))
        .map(|f| {
            let [a, b, c] = [0, 1, 2].map(|k| (y() & site.vertices.site(corners.site(f, k))).s());
            let speed = (x() & capillary.velocities[experiment].site(f)).s();
            [(a + b + c) / 3.0, speed]
        })
        .collect();
    samples.push([-half, 0.0]);
    samples.push([half, 0.0]);
    samples.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let trapezia = samples.windows(2);
    let mean = trapezia
        .map(|pair| (pair[1][0] - pair[0][0]) * (pair[0][1] + pair[1][1]) / 2.0)
        .sum::<f64>()
        / (2.0 * half);
    let across = samples.iter();
    across
        .map(|&[place, speed]| Point2::xy(place as f32, (speed / mean) as f32))
        .collect()
}

pub fn shown(sizes: Sizes) -> Shown {
    let [stations, across] = sizes.channels;
    let flows = channel_flows(stations, across, sizes.frames);
    let speeds: Vec<&Field<Point>> = flows.channels.iter().map(|pumped| &pumped.speeds).collect();
    let quickest = fastest(&speeds);
    let channels = flows.channels.iter().zip(&flows.surface_charges);
    let channels = channels
        .map(|(pumped, surface)| {
            let spacing = pumped.fall.abs() / EQUIPOTENTIALS;
            StripShown::new(
                &flows.site,
                &pumped.density,
                &pumped.speeds,
                quickest,
                &pumped.drive_potential,
                pumped.fall,
                spacing,
                surface,
            )
            .with_dye(palette::SKY, 1.0, &pumped.stripes)
        })
        .collect();
    let channel_density = flows
        .channels
        .iter()
        .map(|pumped| largest(&pumped.density))
        .fold(0.0, f64::max);

    // The grid of slits, turned so that a row is one surface charge.
    let by_width = generator_efficiency(sizes.slits);
    let efficiencies = (0..N_CHARGES * N_WIDTHS)
        .map(|i| by_width[(i % N_WIDTHS) * N_CHARGES + i / N_WIDTHS] as f32)
        .collect();

    let [stations, across] = sizes.capillary;
    let run = capillary_transport(NECK_SWING, stations, across, sizes.frames);
    let quickest = fastest(&[&run.flows[0], &run.flows[1]]);
    let spacing = run.falls.iter().map(|fall| fall.abs()).fold(0.0, f64::max) / EQUIPOTENTIALS;
    let surface = vec![CAPILLARY_CHARGE; stations];
    let strip = |experiment: usize| {
        StripShown::new(
            &run.site,
            &run.density,
            &run.flows[experiment],
            quickest,
            &run.drive_potentials[experiment],
            run.falls[experiment],
            spacing,
            &surface,
        )
    };
    let lights = [palette::SKY, palette::SKY, palette::PURPLE, palette::GREEN];
    let dyed = |strip: StripShown, runs: &[usize]| {
        let dyes = runs.iter().map(|&run| (lights[run], run));
        dyes.fold(strip, |strip, (light, r)| {
            strip.with_dye(light, DYE_FULL, &run.dyes[r])
        })
    };
    Shown {
        channels,
        channel_density,
        efficiencies,
        capillary: [dyed(strip(0), &[0]), dyed(strip(1), &[1, 2, 3])],
        capillary_density: largest(&run.density),
        profiles: [profile(&run, 0), profile(&run, 1)],
        frames: sizes.frames + 1,
    }
}

/// The slits' peak efficiency over their half width and wall charge, both logarithmic, with
/// its level lines.
fn draw_efficiency(c: &mut Canvas, rect: Rect, s: &Shown) {
    let (widths, charges) = (
        HALF_WIDTHS.map(|v| v as f32),
        SURFACE_CHARGES.map(|v| v as f32),
    );
    let ax = Axes::new(rect, widths, charges).log_x().log_y();
    let best = s.efficiencies.iter().copied().fold(0.0f32, f32::max);
    let values: Vec<f64> = s.efficiencies.iter().map(|&v| f64::from(v)).collect();
    // A place on the two logarithmic scales as a column and a row of the grid, and back.
    let along = |value: f32, [from, to]: [f32; 2], count: usize| {
        (value / from).ln() / (to / from).ln() * (count - 1) as f32
    };
    let back = |cell: f32, [from, to]: [f32; 2], count: usize| {
        from * (to / from).powf(cell / (count - 1) as f32)
    };
    ax.image(c, 1, |p| {
        let [width, charge] = p.to_euclidean();
        let (column, row) = (
            along(width, widths, N_WIDTHS),
            along(charge, charges, N_CHARGES),
        );
        let value = plot::bilinear(&values, N_WIDTHS, f64::from(column), f64::from(row));
        Some(colormap::viridis(value as f32 / best).faded(0.8))
    });
    for level in EFFICIENCY_LEVELS {
        let segments: Vec<[Point2; 2]> =
            contour::segments(&s.efficiencies, N_WIDTHS, N_CHARGES, level)
                .into_iter()
                .map(|ends| {
                    ends.map(|end| {
                        let [column, row] = end.to_euclidean();
                        Point2::xy(
                            back(column, widths, N_WIDTHS),
                            back(row, charges, N_CHARGES),
                        )
                    })
                })
                .collect();
        ax.stroke(c, &segments, 1.0, palette::INK.faded(0.8));
    }
    ax.frame(c, "A SLIT GENERATOR'S PEAK EFFICIENCY", "HALF WIDTH", "");
}

/// The velocity across the capillary over its mean, under a fall of pressure and under a
/// field.
fn draw_profiles(c: &mut Canvas, rect: Rect, s: &Shown) {
    let points = s.profiles.iter().flatten();
    let (half, top) = points.fold((0.0f32, 0.0f32), |(half, top), p| {
        let [place, speed] = p.to_euclidean();
        (half.max(place.abs()), top.max(speed))
    });
    if half <= 0.0 || top <= 0.0 {
        return;
    }
    let ax = Axes::new(rect, [-half, half], [0.0, 1.25 * top]);
    ax.frame(c, "VELOCITY ACROSS THE CAPILLARY / MEAN", "ACROSS", "");
    let lights = [palette::ORANGE, palette::SKY];
    for (profile, light) in s.profiles.iter().zip(lights) {
        ax.polyline(c, profile, 1.6, light);
    }
    ax.legend(c, &[("PRESSURE DROP", lights[0]), ("FIELD", lights[1])]);
}

pub fn draw(c: &mut Canvas, s: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let (w, h) = (screen.width(), screen.height());
    let k = frame(t / (s.frames as f32 * FRAME_SECONDS), s.frames);
    // Left: the three channels, one over the other.
    let column = Rect::new(w * 0.03, h * 0.17, w * 0.42, h * 0.91);
    for (i, strip) in s.channels.iter().enumerate() {
        let panel = column.part(0.0, i as f32 / 3.0, 1.0, (i as f32 + 0.94) / 3.0);
        strip.draw(c, panel, k, s.channel_density, CHANNEL_MARGIN);
    }
    label_under(
        c,
        column,
        "THE WALL CHARGE'S WAVE IN PHASE WITH THE WIDTH'S, A QUARTER WAVE BEHIND, OPPOSED",
        40.0,
        1.0,
    );
    // Right: the two charts over the two capillaries.
    draw_efficiency(c, Rect::new(w * 0.52, h * 0.22, w * 0.70, h * 0.5), s);
    draw_profiles(c, Rect::new(w * 0.78, h * 0.22, w * 0.97, h * 0.5), s);
    let labels = [
        "A NEUTRAL DYE UNDER A PRESSURE DROP",
        "NEUTRAL, + AND - DYES UNDER A FIELD",
    ];
    for (i, (strip, label)) in s.capillary.iter().zip(labels).enumerate() {
        let left = w * (0.47 + 0.26 * i as f32);
        let panel = Rect::new(left, h * 0.64, left + w * 0.24, h * 0.91);
        strip.draw(c, panel, k, s.capillary_density, CAPILLARY_MARGIN);
        label_under(c, panel, label, 20.0, 1.0);
    }
    caption(
        c,
        "ELECTROKINETICS: A BATTERY PUMPS LIQUID THROUGH CHARGED CHANNELS",
        "CHARGE CLOUDS, FLOW STREAKS, EQUIPOTENTIALS AND DYE; A PARCEL IS VOLUME AND CHARGE, A DRIVE ACTS ON IT BY THE COMMUTATOR (X+Y+T-W0 TIMES V0)",
    );
}

fn main() {
    let sizes = Sizes::shown();
    run_with(
        Anim::new("electrokinetics", (sizes.frames + 1) as f32 * FRAME_SECONDS).size(960, 540),
        move || shown(sizes),
        draw,
    );
}
