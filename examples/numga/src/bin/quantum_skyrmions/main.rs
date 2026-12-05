//! numga's `quantum/skyrmions`: magnetic skyrmions in a thin chiral magnet, on a triangular
//! lattice wrapped into a torus, in the algebra of space (`gax::vga3d`).
//!
//! A chiral crystal has no mirror symmetry, so neighbouring moments favour a slight twist of
//! one handedness beside the ferromagnetic exchange. A spin is an intrinsic vector and a
//! magnetic field an extrinsic bivector, a turning plane, so the Zeeman energy pairs them as
//! they stand, `−(field & spin)`. Each bond carries a rotor that turns a spin about the bond
//! by the twist angle; the bond's energy is the tail's spin carried across, read as the field
//! it exerts, paired with the head's. That one rotor holds the Heisenberg exchange, the
//! Dzyaloshinskii-Moriya twist and a bond anisotropy of second order.
//!
//! The dynamics is Landau-Lifshitz-Gilbert in rotor steps: the effective field at a site
//! (its neighbours' spins carried to it, and the applied field), a thermal kick, and a
//! current's advection are a turning rate; the damping adds its commutator with the spin's
//! plane, a quarter turn that leans the spin toward its field; the rate's exponential turns
//! the spin, so its norm is kept exactly. A triangle's topological charge is the solid angle
//! its three spins enclose, from the logarithm of the product of three half-turn rotors.
//!
//! The animation shows numga's four runs. Above, smoothed noise relaxing with no field (a
//! spiral), in a moderate field (a crystal of skyrmions) and in a strong one (a ferromagnet).
//! Below, from the crystal: the field swept down, up past the skyrmions' collapse and to
//! zero, where thermal kicks grow stripes; and a current that sets the crystal drifting. A
//! spin's direction in the film is the hue; along the field it darkens, against it it pales.

mod magnet;
mod scenes;
#[cfg(test)]
mod tests;

use gax::field::Field;
use gax::vga2d;
use gax_numga_examples::shapes::FlatTorus;
use gax_numga_examples::{
    Align, Anim, Axes, Canvas, Light, Marker, Point2, Rect, backdrop, caption, colormap,
    label_above, palette, par_map, run_with, vector2,
};

use magnet::{Magnet, Scalar, Spin};
use scenes::{
    N_CRYSTAL_FRAMES, N_SITES, REGIME_FIELDS, current_drive, field_sweep, relaxation,
    sweep_schedule, torus_lattice, total_charge,
};

/// numga's animations: frames of 40 milliseconds.
const FRAME_SECONDS: f32 = 0.04;

/// A run from the crystal: its frames.
type Run = fn(&Magnet, &Field<Spin>) -> Vec<Field<Spin>>;

/// What the frames draw: the lattice, the three regimes' frames, and the sweep's and the
/// drive's, with the sweep's total charge at each frame.
pub struct Shown {
    n_sites: usize,
    flat: FlatTorus,
    regimes: Vec<Vec<Field<Spin>>>,
    sweep: Vec<Field<Spin>>,
    sweep_charges: Vec<Scalar>,
    drive: Vec<Field<Spin>>,
}

impl Shown {
    /// The runs on a torus of `n_sites` a side, the relaxations over `n_frames`.
    fn new(n_sites: usize, n_frames: usize) -> Shown {
        let (magnet, flat) = torus_lattice(n_sites);
        let regimes = par_map(&REGIME_FIELDS, |&field| {
            relaxation(&magnet, field, n_frames)
        });
        let crystal = regimes[1].last().expect("a frame");
        let later: [Run; 2] = [field_sweep, current_drive];
        let mut later = par_map(&later, |run| run(&magnet, crystal));
        let drive = later.pop().expect("the drive");
        let sweep = later.pop().expect("the sweep");
        Shown {
            n_sites,
            flat,
            sweep_charges: par_map(&sweep, |spins| total_charge(&magnet, spins)),
            regimes,
            sweep,
            drive,
        }
    }

    /// The frames of the relaxations, then those of the sweep and the drive.
    fn frames(&self) -> [usize; 2] {
        [self.regimes[0].len(), self.sweep.len()]
    }
}

/// The light of a spin: its direction in the film is the hue, and its reading along the
/// film's field darkens it (along the field) or pales it (against it).
fn spin_light(spin: Spin) -> Light {
    let in_film = vga2d::Vector::new(spin.e1(), spin.e2());
    let turn = vga2d::Vector::new(1.0, 0.0).angle_to(in_film) / core::f64::consts::TAU;
    let hue = colormap::hsv(turn.rem_euclid(1.0) as f32);
    let along = (magnet::film() & spin.normalized()).s() as f32;
    let shade = 0.9 * along.abs().powf(1.3);
    if along > 0.0 {
        // In linear light: the square of what is kept, so that the eye sees it darken evenly.
        hue.faded((1.0 - shade) * (1.0 - shade))
    } else {
        hue.whitened(shade)
    }
}

/// The spins on the film in `rect`: a rectangle of the plane one period wide, each point
/// tinted by the spins of the lattice cell it lies in, weighted by its place in the cell.
fn draw_spins(c: &mut Canvas, rect: Rect, shown: &Shown, spins: &Field<Spin>) {
    let (n, [across, around]) = (shown.n_sites, shown.flat.periods);
    let (width, height) = (across.e1() as f32, around.e2() as f32);
    let ax = Axes::equal(rect, Point2::xy(0.5 * width, 0.5 * height), 0.5 * height);
    // A place's lattice coordinates: its shares of the two periods, by the wedge.
    let cell = (across ^ around).e12();
    ax.image(c, 1, |q| {
        let place = vector2(q);
        let (r, s) = (
            (place ^ around).e12() / cell * n as f64,
            (across ^ place).e12() / cell * n as f64,
        );
        let (r0, s0) = (r.floor(), s.floor());
        let (fr, fs) = (r - r0, s - s0);
        let site = |dr: usize, ds: usize| {
            let wrap = |x: f64, d: usize| (x as i64 + d as i64).rem_euclid(n as i64) as usize;
            spins.site(wrap(r0, dr) * n + wrap(s0, ds))
        };
        let mean = site(0, 0) * ((1.0 - fr) * (1.0 - fs))
            + site(1, 0) * (fr * (1.0 - fs))
            + site(0, 1) * ((1.0 - fr) * fs)
            + site(1, 1) * (fr * fs);
        Some(spin_light(mean))
    });
}

/// The sweep's field and its total charge over the frames, with the frame shown.
fn draw_sweep_chart(c: &mut Canvas, rect: Rect, shown: &Shown, now: usize) {
    let schedule = sweep_schedule();
    let n = schedule.len();
    let most = shown
        .sweep_charges
        .iter()
        .fold(1.0f64, |m, q| m.max(q.s().abs()));
    let ax = Axes::new(rect, [0.0, (n - 1) as f32], [-0.05, 1.1]);
    ax.frame(c, "THE SWEEP", "FRAME", "");
    let field: Vec<Point2> = (0..n)
        .map(|k| Point2::xy(k as f32, schedule[k] as f32))
        .collect();
    let charge: Vec<Point2> = (0..n)
        .map(|k| Point2::xy(k as f32, (shown.sweep_charges[k].s().abs() / most) as f32))
        .collect();
    ax.polyline(c, &field, 1.8, palette::SKY);
    ax.polyline(c, &charge, 1.8, palette::ORANGE);
    ax.scatter(c, &[field[now]], Marker::Dot, 6.0, palette::SKY);
    ax.scatter(c, &[charge[now]], Marker::Dot, 6.0, palette::ORANGE);
    let skyrmions = format!("SKYRMIONS, OF {most:.0}");
    ax.legend(
        c,
        &[
            ("FIELD", palette::SKY),
            (skyrmions.as_str(), palette::ORANGE),
        ],
    );
}

fn draw(c: &mut Canvas, shown: &Shown, t: f32) {
    backdrop(c);
    let screen = c.rect();
    let [first, second] = shown.frames();
    let frame = ((t / FRAME_SECONDS) as usize) % (first + second);
    let (relaxing, later) = (frame.min(first - 1), frame.saturating_sub(first));
    let names = [
        "NO FIELD: A SPIRAL",
        "A FIELD: SKYRMIONS",
        "A STRONG FIELD: ALIGNED",
    ];
    for (k, (states, name)) in shown.regimes.iter().zip(names).enumerate() {
        let x0 = 0.03 + 0.24 * k as f32;
        let rect = screen.part(x0, 0.2, x0 + 0.22, 0.56);
        draw_spins(c, rect, shown, &states[relaxing]);
        label_above(c, rect, name, 9.0, 5.0);
    }
    let sweep = screen.part(0.03, 0.63, 0.25, 0.99);
    draw_spins(c, sweep, shown, &shown.sweep[later]);
    let charge = shown.sweep_charges[later].s();
    let name = format!("THE FIELD SWEPT: CHARGE {charge:.0}");
    label_above(c, sweep, &name, 9.0, 5.0);
    let drive = screen.part(0.27, 0.63, 0.49, 0.99);
    draw_spins(c, drive, shown, &shown.drive[later]);
    label_above(c, drive, "A CURRENT ALONG X", 9.0, 5.0);
    draw_sweep_chart(c, screen.part(0.58, 0.68, 0.95, 0.92), shown, later);
    let note = screen.part(0.76, 0.2, 0.98, 0.56).top_middle() + Point2::direction(0.0, 30.0);
    let lines = [
        "HUE: THE SPIN'S DIRECTION",
        "IN THE FILM",
        "DARK: ALONG THE FIELD",
        "PALE: AGAINST IT",
    ];
    for (row, line) in lines.iter().enumerate() {
        let at = note + Point2::direction(0.0, 16.0 * row as f32);
        c.text(line, at, 9.0, palette::INK.faded(0.7), Align::Center);
    }
    caption(
        c,
        "MAGNETIC SKYRMIONS",
        "SPINS TURNED BY ROTORS OF THEIR FIELDS; A BOND'S ROTOR CARRIES THE CHIRAL EXCHANGE (VGA3D)",
    );
}

fn main() {
    let frames = N_CRYSTAL_FRAMES + sweep_schedule().len();
    run_with(
        Anim::new("skyrmions", frames as f32 * FRAME_SECONDS).size(960, 540),
        || Shown::new(N_SITES, N_CRYSTAL_FRAMES),
        draw,
    );
}
