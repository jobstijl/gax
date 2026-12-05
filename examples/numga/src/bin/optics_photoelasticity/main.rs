//! numga's `optics/photoelasticity`: loaded transparent plates between polarizers, whose light
//! shows their stress as fringes of colour.
//!
//! Everything is done in spacetime, STA's `x+y+z+t-`. The in-plane stress of a thin isotropic
//! plate maps a cut through the plate to the traction across it, `Stress = Traction <- Cut`: a
//! cut is a plane, a vector, extrinsic, which reads how far a direction crosses it, and
//! positions and tractions are directions in the plate, antivectors (`x* y*`), intrinsic like
//! all geometry. A point load pressing on the plate spreads into it as one dyad per direction,
//! Flamant's `(force ∨ radial) / distance · radial (Cut ∨ radial)`: each direction away from the
//! load carries a traction along itself, in proportion to the work the force does along it. A
//! disk pressed at its rim by loads in balance is the sum of their spreads and an isotropic
//! tension that frees its rim; a plate with a hole is Kirsch's sum of radial, tangential and
//! shear dyads. The metric enters where the cut across a direction is meant, and in the
//! principal stresses, the eigenvectors of the stress form `Cut ∨ stress(Cut)` against it.
//!
//! Light's electric field is a bivector through the observer's time; each coefficient holds the
//! field's oscillation as a pair of amplitudes, the field now and a quarter period later, a
//! complex number, so that a delay turns every pair alike. Each axis of a polarizer, or principal
//! direction of the stress, sweeps a plane through the observer's time, and the field's component
//! along the axis is its pairing with that plane, `F ∨ (axis ∨ time)`. The plate splits the light
//! over its two principal directions and delays each by a share of the period proportional to
//! its principal stress and to one over the wavelength; the analyser adds the two paths again.
//! The amplitude of each path depends only on where the principal directions lie, so it is read
//! once and reused over loads and wavelengths, and only the difference of the delays, set by the
//! difference of the principal stresses, reaches the light. White light is 31 wavelengths of
//! equal power, each seen through CIE 1931's colour matching functions. Light travels normal to
//! the plate; absorption, reflection and ray bending are neglected.
//!
//! The beads (`pile.rs`): 180 discs poured into a box and pressed by a lid, moved by the
//! discrete element method with friction springs. A bead at rest has its contact forces in
//! balance up to its weight, so its stress follows from them alone, each contact one Flamant
//! spread. Between circular polarizers only the stress's deviator reaches the light, and the
//! deviator of a spread along a unit direction is that direction turned twice against a
//! reference, an even element: summed over the contacts, its norm is the difference of the
//! principal stresses, with no eigenproblem to solve, and the light of a difference is read off
//! a chart computed once from the polariscope.
//!
//! Differences from numga `6e6dbaa4`:
//! * numga sums the beads' deviators in a shader and has no reference of it; here the sum is
//!   gax on the CPU (`pile::contact_deviator`), and a test holds it against the principal
//!   stresses of `disk_stress` for the same contacts, which numga does not compare.
//! * A defect of numga's not followed: its `pile.contacts` leaves a stretch in the friction
//!   spring of every pair that does not touch (`-shear_damping * slip / shear_stiffness`, where
//!   its description says "nothing"), so a contact that forms starts from that stretch and its
//!   first step has no damping along it. Here only a touching contact has a stretch. On the
//!   oracle's small pile the two agree to round-off until a contact forms and are 0.09 mm apart
//!   950 steps later (`fixtures/numga_photoelasticity.txt`, the test `the_pile_steps_as_numga_s`).
//! * The pairs of beads are tested from a list of those near enough to touch (`pile::Near`), not
//!   all of them at every step: the same contacts.
//! * numga's pour draws from numpy's generator: the port's pile is another pour of the same
//!   kind, and its force chains are its own.
//! * numga's frozen birefringence of the beads' sheet is at strength zero there and is left out.
//! * The tests the pin (`35797de`) had and the head dropped are kept as the port's own: the
//!   stress turning with its load, its far field, its zero divergence, the loading cycle, and
//!   the mean stress as one delay of the plate's optical map.
//!
//! The animation: the squeezed disk in a circular polariscope as its load rises (numga's 125
//! frames, then held), and in a crossed linear polariscope that turns, whose dark bands
//! (isoclinics) mark where a principal direction lies along the polarizer; the pile between
//! crossed and between parallel circular polarizers through one cycle of the lid's load, the
//! force chains lighting up; and below, stills: the disk pressed at three points in the circular
//! and in a linear polariscope, the plate with a hole in the circular one, all in white light,
//! and at 550 nm the hole in linear polariscopes at 0 and 22.5 degrees and the squeezed disk in
//! the circular one. Before the first frame the pile settles and is pressed through two cycles,
//! 182 000 steps in all with the cycle shown, about two seconds (11 µs a step of 180 beads).

mod photoelasticity;
mod pile;
mod scenes;
#[cfg(test)]
mod tests;

use core::f64::consts::FRAC_PI_2;

use gax_numga_examples::points::circle;
use gax_numga_examples::shared::optics_spectrum::White;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, ORIGIN2, Point2, Rect, backdrop, caption, palette, par_map,
    run_with,
};
use photoelasticity::{C, planar, transmitted};
use scenes::{
    BOX_HALF_WIDTH, Chart, LitPile, MONOCHROME, N_BEADS, N_CHART, N_LOAD_FRAMES, N_POURED_COLUMNS,
    N_TURN_FRAMES, PIXELS, POLARIZER_ANGLES, Picture, Plate, Polariscope, Press, SQUEEZE_ANGLES,
    SQUEEZE_LOAD, SUPERSAMPLE, TRIPLE_ANGLES, TRIPLE_LOAD, axis, delay_per_stress,
    difference_chart, grey, lit_pile, loading, picture, pile_extent, pile_light, polariscopes,
    poured, pressed_disk, pressing, pulled_plate, turning, wavelengths,
};

/// numga's frames, of 40 ms.
const FRAME_SECONDS: f32 = 0.04;
/// One loop: the lid's cycle and its rest, numga's 220 frames.
const SECONDS: f32 = 8.8;

/// The sizes of the scenes: samples to a side of a plate's window and to a pixel's side, the
/// pile's beads and how many the pour lays side by side, the press's schedule, and the entries
/// of the chart.
struct Sizes {
    side: usize,
    supersample: usize,
    n_beads: usize,
    n_columns: usize,
    press: Press,
    n_chart: usize,
}

/// numga's sizes.
const NUMGA: Sizes = Sizes {
    side: PIXELS * SUPERSAMPLE,
    supersample: SUPERSAMPLE,
    n_beads: N_BEADS,
    n_columns: N_POURED_COLUMNS,
    press: Press::NUMGA,
    n_chart: N_CHART,
};

/// A still view of a plate: its title, the half-width of its window, the radius of its round
/// boundary, and its picture.
struct Still {
    title: &'static str,
    extent: f64,
    outline: f64,
    picture: Picture,
}

/// What the frames share: the white light; the squeezed disk with the amplitudes of its paths
/// through the circular polariscope; the stills; the chart of the pile's light and the pile at
/// every frame.
struct Scenes {
    white: White,
    squeezed: Plate,
    circular: Vec<[C; 2]>,
    stills: Vec<Still>,
    chart: Chart,
    pile: Vec<LitPile>,
}

fn scenes_of(sizes: &Sizes) -> Scenes {
    let white = White::new(wavelengths());
    let views = polariscopes(POLARIZER_ANGLES.map(axis));
    let squeezed = pressed_disk(&SQUEEZE_ANGLES, SQUEEZE_LOAD, sizes.side);
    let triple = pressed_disk(&TRIPLE_ANGLES, TRIPLE_LOAD, sizes.side);
    let hole = pulled_plate(sizes.side);
    // A plate's view through one of the polariscopes, in white light and in one wavelength.
    let share = |plate: &Plate, view: &Polariscope, k: usize, wavelength: f64| {
        let paths = view.paths(plate.directions[k]);
        transmitted(plate.principal[k], paths, delay_per_stress(wavelength))
    };
    let still = |title, plate: &Plate, view: usize, monochrome: bool| Still {
        title,
        extent: plate.extent,
        outline: plate.outline,
        picture: picture(plate, sizes.supersample, |k| {
            if monochrome {
                grey(share(plate, &views[view], k, MONOCHROME))
            } else {
                white.through(|w| share(plate, &views[view], k, w))
            }
        }),
    };
    let stills = vec![
        still("3 LOADS: CIRCULAR", &triple, 2, false),
        still("3 LOADS: LINEAR", &triple, 0, false),
        still("HOLE: CIRCULAR", &hole, 2, false),
        still("HOLE: 0 DEG, 550 NM", &hole, 0, true),
        still("HOLE: 22.5 DEG", &hole, 1, true),
        still("DISK: 550 NM", &squeezed, 2, true),
    ];
    let (pile, beads) = poured(sizes.n_beads, sizes.n_columns);
    let frames = pressing(pile, &beads, &sizes.press);
    Scenes {
        circular: par_map(&squeezed.directions, |d| views[2].paths(*d)),
        squeezed,
        stills,
        chart: difference_chart(sizes.n_chart),
        pile: par_map(&frames, |frame| lit_pile(frame, &beads)),
        white,
    }
}

fn scenes() -> Scenes {
    scenes_of(&NUMGA)
}

/// The light as a display shows it: its radiance, brought into the display's gamut.
fn shown(light: Light) -> Light {
    light.on_black().to_gamut()
}

/// The sample of a window of half-width `extent`, `side` samples to a side, that holds a point
/// of the plate (mm).
fn sample_at(extent: f64, side: usize, p: Point2) -> usize {
    let index = |v: f32| {
        let cell = (f64::from(v) + extent) / (2.0 * extent) * side as f64;
        (cell.max(0.0) as usize).min(side - 1)
    };
    let [x, y] = p.to_euclidean();
    index(y) * side + index(x)
}

/// A square panel's frame and the title above it.
fn framed(c: &mut Canvas, rect: Rect, title: &str) {
    let corners = [rect.lo, rect.top_right(), rect.hi, rect.bottom_left()];
    c.polyline(&corners, 1.0, palette::GRID, true);
    let size = (rect.height() / 20.0).clamp(5.0, 10.0);
    let above = rect.lo + Point2::direction(0.0, -size * 0.6);
    c.text(title, above, size, palette::INK, Align::Left);
}

/// A plate's window in `rect`: `light` of each point of the plate, with the plate's round
/// boundary drawn over it.
fn plate_panel(
    c: &mut Canvas,
    rect: Rect,
    title: &str,
    (extent, outline): (f64, f64),
    light: impl Fn(Point2) -> Light + Sync,
) {
    let ax = Axes::equal(rect, ORIGIN2, extent as f32);
    ax.image(c, SUPERSAMPLE, |p| Some(shown(light(p))));
    let boundary = circle(ORIGIN2, outline as f32, 128);
    ax.polyline(c, &boundary, 1.0, palette::INK.faded(0.3));
    framed(c, rect, title);
}

/// The pile in `rect` between crossed (`view` 0) or parallel (1) circular polarizers, with the
/// box and its lid.
fn pile_panel(c: &mut Canvas, rect: Rect, title: &str, s: &Scenes, lit: &LitPile, view: usize) {
    let (middle, half) = pile_extent(BOX_HALF_WIDTH);
    let [across, up] =
        [photoelasticity::x(), photoelasticity::y()].map(|f| (f & middle).s() as f32);
    let ax = Axes::equal(rect, Point2::xy(across, up), half as f32);
    ax.image(c, SUPERSAMPLE, |p| {
        let [x, y] = p.to_euclidean().map(f64::from);
        Some(shown(
            pile_light(lit, BOX_HALF_WIDTH, &s.chart, planar(x, y))[view],
        ))
    });
    let (wall, lid) = (BOX_HALF_WIDTH as f32, lit.lid as f32);
    let corner = |x: f32, y: f32| Point2::xy(x, y);
    let walls = [
        corner(-wall, lid),
        corner(-wall, 0.0),
        corner(wall, 0.0),
        corner(wall, lid),
    ];
    ax.polyline(c, &walls, 1.5, palette::INK.faded(0.4));
    ax.line(
        c,
        corner(-wall, lid),
        corner(wall, lid),
        3.0,
        palette::INK.faded(0.6),
    );
    framed(c, rect, title);
}

/// `n` square panels of `side` in a row from `top`, evenly across the screen: the `i`th.
fn in_row(screen: Rect, top: f32, side: f32, n: usize, i: usize) -> Rect {
    let gap = (screen.width() - n as f32 * side) / (n + 1) as f32;
    let left = gap + i as f32 * (side + gap);
    Rect::new(left, top, left + side, top + side)
}

fn draw(c: &mut Canvas, s: &Scenes, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let h = screen.height();
    let frame = (t / FRAME_SECONDS) as usize;
    // numga's ramp of the load, from nothing to the whole in its frames, then held; and the
    // polariscope's quarter turn.
    let load = (frame as f64 / (N_LOAD_FRAMES - 1) as f64).min(1.0);
    let angle = FRAC_PI_2 * (frame % N_TURN_FRAMES) as f64 / N_TURN_FRAMES as f64;
    let lit = &s.pile[frame % s.pile.len()];

    let top = |i: usize| in_row(screen, h * 0.17, h * 0.4, 4, i);
    let disk = &s.squeezed;
    let window = (disk.extent, disk.outline);
    let at = |p: Point2| sample_at(disk.extent, disk.side, p);
    plate_panel(c, top(0), "DISK, LOAD RISING", window, |p| {
        let k = at(p);
        s.white
            .through(|w| loading(disk.principal[k], s.circular[k], load, w))
    });
    plate_panel(c, top(1), "POLARIZERS TURNING", window, |p| {
        let k = at(p);
        s.white
            .through(|w| turning(disk.principal[k], disk.directions[k], angle, w))
    });
    pile_panel(c, top(2), "BEADS: CROSSED", s, lit, 0);
    pile_panel(c, top(3), "BEADS: PARALLEL", s, lit, 1);

    for (i, still) in s.stills.iter().enumerate() {
        let rect = in_row(screen, h * 0.67, h * 0.25, s.stills.len(), i);
        let side = still.picture.side;
        plate_panel(c, rect, still.title, (still.extent, still.outline), |p| {
            still.picture.lights[sample_at(still.extent, side, p)]
        });
    }
    let readout = format!(
        "LOAD {:3.0}% OF {SQUEEZE_LOAD:.0} N/MM    POLARIZER AT {:2.0} DEG",
        100.0 * load,
        angle.to_degrees()
    );
    let below = top(0).bottom_left() + Point2::direction(0.0, h * 0.035);
    c.text(
        &readout,
        below,
        (h / 48.0).clamp(5.0, 11.0),
        palette::YELLOW,
        Align::Left,
    );
    caption(
        c,
        "PHOTOELASTICITY: STRESS AS COLOUR IN POLARIZED WHITE LIGHT",
        "FLAMANT'S SPREADS FROM CUTS TO TRACTIONS; TWO DELAYED PATHS PER WAVELENGTH (STA)",
    );
}

fn main() {
    run_with(
        Anim::new("photoelasticity", SECONDS).size(960, 540),
        scenes,
        draw,
    );
}
