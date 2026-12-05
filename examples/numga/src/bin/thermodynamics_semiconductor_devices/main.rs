//! numga's `thermodynamics/semiconductor_devices`: drift, diffusion and recombination of
//! electrons and holes in silicon, as a p-n junction along a bar, a planar MOSFET under an
//! insulated gate, and one period of a solar cell between the fingers of its front contact.
//!
//! One body of math serves two algebras (`devices.rs`): the projective spacetime of a line
//! (seven generators) or of a plane (eight) with null directions for electrons, holes, heat
//! and light. A vertex holds one potential, the electric potential along time with the two
//! carriers' chemical potentials, so that its pairing with an electron is the electron's
//! quasi-Fermi level; minus a simplex's gradient wedged with it is the drive of drift and
//! diffusion at once. A carrier drifts along the drive's commutator with it and sweeps the
//! flux of that direction joined with itself; the adjugate of the drive's map gathers the
//! fluxes into the vertices' cells, where Gauss's law closes the balance along time. Each
//! state, an implicit step or a steady state, is found by damped Newton steps on the
//! hand-written tangent, a sparse factorization each.
//!
//! The animation runs the three devices side by side. The bar's two neutral halves relax
//! into the junction (the bands bend by the built-in voltage), then its bias sweeps forward
//! and into reverse, in the dark and in the light: the bands with the two quasi-Fermi levels
//! above the current against the voltage. The MOSFET's gate rises and its drain sweeps at
//! three gate voltages: the electrons' density over the section (the channel under the
//! oxide) above the output curves. The solar cell is lit, biased up to open circuit, and then
//! its fingers move apart at the bias of the most power: the size of the holes' flow over the
//! period (numga draws its streaks) above the power delivered, against the bias and then the
//! spacing.

mod devices;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, colormap, palette,
    par_map, run_with, signal::frame,
};

use devices::{diode, planar};
use scenes::{
    FORWARD_BIAS, GAP, GENERATION_RATE, INTRINSIC, LARGEST_DRAIN, N_FORMING_FRAMES, N_SWEEP_FRAMES,
    REVERSE_BIAS, Section, VOLT, bar_terminal, bias_sweep, biased_states, finger_spacings,
    finger_sweep, gate_drain_schedule, junction, junction_formation, lighting_biases,
    lit_bias_sweep, power_peak, solar_period, solar_power, solar_steady, transistor,
    transistor_states, transistor_terminal,
};

/// numga's 40 milliseconds a frame, over the diode's frames; the other devices' frames are
/// spread over the same time.
const FRAME_SECONDS: f32 = 0.04;
/// numga's windows: the bands' energies, the diode's current, the MOSFET's.
const ENERGY_WINDOW: [f32; 2] = [-26.0, 60.0];
const CURRENT_WINDOW: [f32; 2] = [-1.35e-4, 1.35e-4];
const DRAIN_CURRENT_WINDOW: [f32; 2] = [-0.8, 17.0];

/// How much of numga's schedules a scene runs: the frames of the forming, of each sweep of
/// the diode's bias, of the MOSFET, of the cell's lighting, and the spacings of the fingers.
pub struct Lengths {
    pub forming: usize,
    pub sweep: usize,
    pub mosfet: usize,
    pub lighting: usize,
    pub spacings: usize,
}

/// A frame of the diode: the four band curves along the bar, the voltage and the current,
/// and which run it belongs to (0 forming, 1 the dark sweep, 2 the lit one).
struct DiodeFrame {
    bands: [Vec<Point2>; 4],
    terminal: Point2,
    run: usize,
}

/// A frame of the MOSFET: the electrons' density at each vertex (its decimal logarithm), the
/// drain's voltage with the current, and the output curve it lies on.
struct MosfetFrame {
    electrons: Vec<f32>,
    terminal: Point2,
    curve: Option<usize>,
}

/// A frame of the solar cell: which grid it is on and how wide its period is, the size of the
/// holes' flow in each triangle (its decimal logarithm), and its place on the chart, the bias
/// or the spacing with the power.
struct SolarFrame {
    grid: usize,
    width: f32,
    flow: Vec<f32>,
    along: f32,
    power: f32,
}

/// What the frames draw.
pub struct Scene {
    diode: Vec<DiodeFrame>,
    section: Section,
    mosfet: Vec<MosfetFrame>,
    period: Section,
    grids: Vec<Vec<Point2>>,
    solar: Vec<SolarFrame>,
    n_lighting: usize,
    /// The largest of the holes' flow over the whole run (its decimal logarithm).
    largest_flow: f32,
}

/// The decimal logarithm of a flow's size in each triangle: its readings across and up are a
/// vector's, whose norm is the size.
fn flow_sizes(flows: &Field<planar::Along>) -> Vec<f32> {
    let (x, y) = (planar::x(), planar::y());
    let size = |flow: planar::Along| (x * (x & flow).s() + y * (y & flow).s()).norm();
    flows.iter().map(|flow| size(flow).log10() as f32).collect()
}

/// A section's vertices as places of the picture.
fn places(vertices: &Field<planar::Point>) -> Vec<Point2> {
    let read = |plane: planar::Space, v: planar::Point| (plane & v).s() as f32;
    let place = |v: planar::Point| Point2::xy(read(planar::x(), v), read(planar::y(), v));
    vertices.iter().map(place).collect()
}

fn diode_frames(lengths: &Lengths) -> Vec<DiodeFrame> {
    let bar = junction();
    let forming = junction_formation(&bar, lengths.forming);
    let biases = &bias_sweep()[..lengths.sweep];
    let dark = biased_states(
        &bar,
        &forming[lengths.forming],
        biases,
        &vec![0.0; lengths.sweep],
    );
    let (lit_biases, shares) = lit_bias_sweep();
    let n_lit = (lit_biases.len() - N_SWEEP_FRAMES + lengths.sweep).min(lit_biases.len());
    let generations: Vec<f64> = shares.iter().map(|share| GENERATION_RATE * share).collect();
    let lit = biased_states(
        &bar,
        &dark[lengths.sweep],
        &lit_biases[..n_lit],
        &generations[..n_lit],
    );
    let frame = |run: usize, state: &Field<diode::Potentials>| {
        let (voltage, current) = bar_terminal(&bar, state);
        let band = |k: usize| -> Vec<Point2> {
            let energies = state
                .iter()
                .map(|x| diode::band_energies(x, GAP)[k].s() as f32);
            let along = bar.places.iter().map(|&x| x as f32);
            along.zip(energies).map(|(x, e)| Point2::xy(x, e)).collect()
        };
        DiodeFrame {
            bands: core::array::from_fn(band),
            terminal: Point2::xy((voltage.s() / VOLT) as f32, current.s() as f32),
            run,
        }
    };
    let runs = [&forming[..], &dark[1..], &lit[1..]];
    let frames = runs.iter().enumerate();
    frames
        .flat_map(|(run, states)| states.iter().map(move |s| (run, s)))
        .map(|(run, state)| frame(run, state))
        .collect()
}

fn mosfet_frames(lengths: &Lengths) -> (Section, Vec<MosfetFrame>) {
    let section = transistor();
    let (gates, drains, curves) = gate_drain_schedule();
    let n = lengths.mosfet.min(gates.len());
    let states = transistor_states(&section, &gates[..n], &drains[..n]);
    let frames = (states.iter().zip(&curves)).map(|(state, &curve)| {
        let (voltage, current) = transistor_terminal(&section, state);
        let electrons = state
            .iter()
            .map(|x| planar::densities(x, INTRINSIC)[0].log10() as f32);
        MosfetFrame {
            electrons: electrons.collect(),
            terminal: Point2::xy((voltage.s() / VOLT) as f32, current.s() as f32),
            curve,
        }
    });
    let frames = frames.collect();
    (section, frames)
}

fn solar_frames(lengths: &Lengths) -> (Section, Vec<Vec<Point2>>, Vec<SolarFrame>) {
    let spacings = finger_spacings();
    let period = solar_period(spacings[0]);
    let (biases, shares) = lighting_biases();
    let n = lengths.lighting.min(biases.len());
    let states = solar_steady(
        &period,
        &period.device,
        &period.neutral,
        &biases[..n],
        &shares[..n],
    );
    let power = |state| solar_power(&period, &period.device, spacings[0], state);
    let powers: Vec<planar::Scalar> = states.iter().map(power).collect();
    let flow = |state: &Field<planar::Potentials>| -> Vec<f32> {
        let [_, holes] = period.device.carrier_flows(state);
        flow_sizes(&holes)
    };
    let mut grids = vec![places(&period.vertices)];
    let mut frames: Vec<SolarFrame> = (states.iter().zip(&powers).zip(&biases))
        .map(|((state, power), &bias)| SolarFrame {
            grid: 0,
            width: spacings[0] as f32,
            flow: flow(state),
            along: (bias / VOLT) as f32,
            power: power.s() as f32,
        })
        .collect();
    // The sweep of the spacing needs the power's peak, three frames at the least.
    if n >= 3 && lengths.spacings > 0 {
        let (best, best_bias) = power_peak(&biases[..n], &powers);
        let n_spacings = lengths.spacings.min(spacings.len());
        for spaced in finger_sweep(&period, &states[best], best_bias, &spacings[..n_spacings]) {
            grids.push(places(&spaced.vertices));
            frames.push(SolarFrame {
                grid: grids.len() - 1,
                width: spaced.finger_spacing as f32,
                flow: flow_sizes(&spaced.hole_flow),
                along: spaced.finger_spacing as f32,
                power: spaced.power.s() as f32,
            });
        }
    }
    (period, grids, frames)
}

/// One of the three devices' runs.
enum Run {
    Diode(Vec<DiodeFrame>),
    Mosfet(Section, Vec<MosfetFrame>),
    Solar(Section, Vec<Vec<Point2>>, Vec<SolarFrame>),
}

impl Scene {
    /// The three devices over `lengths` of numga's schedules, each on a core of its own.
    ///
    /// # Panics
    /// If a run does not come back as its device's.
    pub fn new(lengths: &Lengths) -> Scene {
        let mut runs = par_map(&[0, 1, 2], |&device| match device {
            0 => Run::Diode(diode_frames(lengths)),
            1 => {
                let (section, frames) = mosfet_frames(lengths);
                Run::Mosfet(section, frames)
            }
            _ => {
                let (period, grids, frames) = solar_frames(lengths);
                Run::Solar(period, grids, frames)
            }
        })
        .into_iter();
        let (
            Some(Run::Diode(diode)),
            Some(Run::Mosfet(section, mosfet)),
            Some(Run::Solar(period, grids, solar)),
        ) = (runs.next(), runs.next(), runs.next())
        else {
            panic!("the three devices, in their order");
        };
        let flows = solar.iter().flat_map(|frame| frame.flow.iter().copied());
        let largest_flow = flows.fold(f32::NEG_INFINITY, f32::max);
        Scene {
            largest_flow,
            diode,
            section,
            mosfet,
            period,
            grids,
            solar,
            n_lighting: lengths.lighting.min(lighting_biases().0.len()),
        }
    }
}

/// A chart's traced curve up to a frame, with the frame's own point marked.
fn traced(c: &mut Canvas, ax: &Axes, points: &[Point2], light: Light) {
    ax.polyline(c, points, 1.6, light);
    if let Some(&now) = points.last() {
        ax.scatter(c, &[now], Marker::Dot, 5.0, light);
    }
}

fn diode_panels(c: &mut Canvas, top: Rect, bottom: Rect, sc: &Scene, index: usize) {
    let frame = &sc.diode[index];
    let reach = scenes::SIDE_LENGTH as f32;
    let ax = Axes::new(top, [-reach, reach], ENERGY_WINDOW);
    ax.frame(c, "BANDS ALONG THE BAR (kT)", "P SIDE     N SIDE", "");
    ax.clip(c);
    let lights = [palette::INK, palette::INK, palette::SKY, palette::ORANGE];
    for (band, light) in frame.bands.iter().zip(lights) {
        ax.polyline(c, band, 1.6, light);
    }
    c.unclip();
    ax.legend(
        c,
        &[
            ("ELECTRONS' LEVEL", palette::SKY),
            ("HOLES' LEVEL", palette::ORANGE),
        ],
    );
    let volts = [(REVERSE_BIAS / VOLT) as f32, (FORWARD_BIAS / VOLT) as f32];
    let ax = Axes::new(bottom, volts, CURRENT_WINDOW);
    ax.frame(c, "CURRENT", "VOLTAGE (V)", "");
    ax.clip(c);
    for (run, light) in [(1, palette::INK), (2, palette::YELLOW)] {
        let shown = sc.diode[..=index].iter().filter(|f| f.run == run);
        let curve: Vec<Point2> = shown.map(|f| f.terminal).collect();
        traced(c, &ax, &curve, light);
    }
    c.unclip();
    ax.legend(c, &[("DARK", palette::INK), ("LIT", palette::YELLOW)]);
}

/// A section's triangles on the axes, each tinted by `tint` of the triangle and its corners.
fn section_panel(
    c: &mut Canvas,
    ax: &Axes,
    section: &Section,
    places: &[Point2],
    tint: impl Fn(usize, &[usize]) -> Light,
) {
    ax.clip(c);
    for (f, face) in section.device.topology.simplices(2).enumerate() {
        let corners = [places[face[0]], places[face[1]], places[face[2]]];
        ax.fill(c, &corners, tint(f, face), 1.0);
    }
    c.unclip();
}

fn mosfet_panels(c: &mut Canvas, top: Rect, bottom: Rect, sc: &Scene, index: usize) {
    let frame = &sc.mosfet[index];
    let (half, depth) = (scenes::HALF_WIDTH as f32, scenes::DEPTH as f32);
    let ax = Axes::new(top, [-half, half], [-depth, 2.0]);
    ax.frame(c, "ELECTRONS UNDER THE GATE", "SOURCE     DRAIN", "");
    let grid = places(&sc.section.vertices);
    let lowest = (INTRINSIC * INTRINSIC).log10() as f32;
    let highest = scenes::WELL_DOPING.log10() as f32;
    let silicon = &sc.section.device.semiconductor;
    section_panel(c, &ax, &sc.section, &grid, |f, face| {
        if silicon.site(f).s() > 0.0 {
            let mean = face.iter().map(|&v| frame.electrons[v]).sum::<f32>() / 3.0;
            colormap::inferno((mean - lowest) / (highest - lowest))
        } else {
            palette::GRID
        }
    });
    let at = |sites: &[usize]| -> Vec<Point2> { sites.iter().map(|&v| grid[v]).collect() };
    let lights = [palette::SKY, palette::ORANGE, palette::INK, palette::GREEN];
    for (contact, light) in sc.section.contacts.iter().zip(lights) {
        ax.scatter(c, &at(contact), Marker::Square, 2.5, light);
    }
    let ax = Axes::new(
        bottom,
        [0.0, (LARGEST_DRAIN / VOLT) as f32],
        DRAIN_CURRENT_WINDOW,
    );
    ax.frame(c, "DRAIN CURRENT", "DRAIN VOLTAGE (V)", "");
    ax.clip(c);
    for (curve, light) in [palette::SKY, palette::GREEN, palette::YELLOW]
        .into_iter()
        .enumerate()
    {
        let shown = sc.mosfet[..=index]
            .iter()
            .filter(|f| f.curve == Some(curve));
        let points: Vec<Point2> = shown.map(|f| f.terminal).collect();
        traced(c, &ax, &points, light);
    }
    c.unclip();
}

fn solar_panels(c: &mut Canvas, top: Rect, bottom: Rect, sc: &Scene, index: usize) {
    let frame = &sc.solar[index];
    let spacings = finger_spacings();
    let widest = spacings[spacings.len() - 1] as f32;
    // The period fills the panel at every spacing: the ticks tell how far apart the fingers are.
    let ax = Axes::new(top, [0.0, frame.width], [-scenes::CELL_DEPTH as f32, 8.0]);
    ax.frame(c, "THE HOLES' FLOW OVER A PERIOD", "FINGER TO FINGER", "");
    let grid = &sc.grids[frame.grid];
    let open = (scenes::HIGHEST_BIAS) as f32;
    // Three decades of the flow's size under the largest of the whole run.
    section_panel(c, &ax, &sc.period, grid, |f, _| {
        colormap::viridis(1.0 + (frame.flow[f] - sc.largest_flow) / 3.0)
    });
    let fingers: Vec<Point2> = sc.period.contacts[0].iter().map(|&v| grid[v]).collect();
    ax.scatter(c, &fingers, Marker::Square, 2.5, palette::INK);
    let lighting = index < sc.n_lighting;
    let (range, label, shown) = if lighting {
        ([0.0, open / VOLT as f32], "BIAS (V)", &sc.solar[..=index])
    } else {
        (
            [0.0, widest],
            "FINGERS' SPACING",
            &sc.solar[sc.n_lighting..=index],
        )
    };
    let top_power = sc.solar.iter().map(|f| f.power.abs()).fold(1e-9, f32::max);
    let ax = Axes::new(bottom, range, [-0.1 * top_power, 1.15 * top_power]);
    ax.frame(c, "POWER DELIVERED", label, "");
    ax.clip(c);
    let points: Vec<Point2> = shown.iter().map(|f| Point2::xy(f.along, f.power)).collect();
    traced(c, &ax, &points, palette::YELLOW);
    c.unclip();
}

pub fn draw(c: &mut Canvas, sc: &Scene, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let progress = t / (sc.diode.len() as f32 * FRAME_SECONDS);
    let column = |k: usize| {
        let (x0, x1) = (0.05 + 0.32 * k as f32, 0.31 + 0.32 * k as f32);
        (
            screen.part(x0, 0.2, x1, 0.52),
            screen.part(x0, 0.66, x1, 0.9),
        )
    };
    let (top, bottom) = column(0);
    diode_panels(c, top, bottom, sc, frame(progress, sc.diode.len()));
    let (top, bottom) = column(1);
    mosfet_panels(c, top, bottom, sc, frame(progress, sc.mosfet.len()));
    let (top, bottom) = column(2);
    solar_panels(c, top, bottom, sc, frame(progress, sc.solar.len()));
    let names = ["A P-N JUNCTION", "A MOSFET", "A SOLAR CELL"];
    for (k, name) in names.into_iter().enumerate() {
        let at = column(k).0.top_middle() + Point2::direction(0.0, -22.0);
        c.text(name, at, 11.0, palette::INK, Align::Center);
    }
    caption(
        c,
        "SEMICONDUCTOR DEVICES",
        "ELECTRONS AND HOLES DRIFT, DIFFUSE AND RECOMBINE: ONE BODY OF MATH ON TWO ALGEBRAS",
    );
}

fn main() {
    let lengths = Lengths {
        forming: N_FORMING_FRAMES,
        sweep: N_SWEEP_FRAMES,
        mosfet: usize::MAX,
        lighting: usize::MAX,
        spacings: usize::MAX,
    };
    let n_frames = 1 + N_FORMING_FRAMES + N_SWEEP_FRAMES + lit_bias_sweep().0.len();
    run_with(
        Anim::new("semiconductor devices", n_frames as f32 * FRAME_SECONDS).size(960, 540),
        || Scene::new(&lengths),
        draw,
    );
}
