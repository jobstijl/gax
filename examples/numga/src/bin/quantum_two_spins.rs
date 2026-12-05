//! numga's `quantum/two_spins`: two spins entangled by their exchange interaction, in the
//! algebra of two copies of spacetime, R(6,2) (numga `6e6dbaa4`; at `35797de` it was two copies
//! of space, R(6,0)). One spin lives in a spacetime with time `t` and the directions `x y z`
//! (`e0`, `e1 e2 e3`), the other in one with `T` and `X Y Z` (`e4`, `e5 e6 e7`), so that every
//! element of one commutes with every element of the other. The state of one spin is an even
//! multivector of its own copy's space, the observer's, as in the Pauli algebra; the state of the
//! pair is a product of the two, taken in the ideal of the correlator `C = (1 - xy XY) / 2`. In
//! that ideal, multiplying on the right by either spin's `xy` plane is the same: `C xy` is the
//! pair's imaginary unit. Every state, plane and map here lies in the two spatial sub-algebras,
//! where the products are those of R(6,0); the two times enter in one fact, that they commute
//! with the states (`the_times_commute_with_the_states`).
//!
//! The exchange couples each plane of one spin to the same plane of the other,
//! `K = yz YZ + zx ZX + xy XY`, with `K² = 3 + 2 K`: `(1 + K) / 4` and `(3 - K) / 4` are
//! idempotents that split every state into its singlet part (on which `K` is 3) and its triplet
//! part (on which it is -1), and each part turns by its own rotor, multiplied on the right.
//!
//! Each spin is read here as its Bloch vector, the plane numga keeps divided by its own space's
//! volume `xyz` (`XYZ`), which is a value of this algebra as numga's dual, taken over both
//! copies at once, is not. The joint map is then a map between the two spins' directions; its
//! singular values are those of numga's map between their planes.
//!
//! Measuring the first spin along a direction and finding it there steers the second: its Bloch
//! vector becomes the second spin's plus the adjoint of the joint map on the direction, over
//! twice the outcome's probability. A magnetic field across both `xy` planes moves the two
//! aligned triplets linearly, and the lower one meets the singlet at twice the exchange rate. A
//! field difference between the spins mixes the singlet with the triplet without net spin: on
//! those two the generator of time squares to minus the squared generalized rate, and the pair
//! goes round a sphere, the singlet-triplet qubit.
//!
//! The animation runs the exchange from spin up and spin down to the swapped pair and back: each
//! spin's Bloch vector shrinks to nothing as the pair becomes fully entangled and grows again
//! turned over, while the correlation ellipsoid (the image of the second spin's unit directions
//! under the joint map) swells from a needle to a sphere. The dots are numga's steering scene:
//! on the first ball the directions it is measured along, on the second where each outcome
//! leaves the second spin, larger the likelier (one place while the spins are their own, the
//! whole sphere when they are entangled). Below, the largest Bell (CHSH) combination rises from
//! 2 to `2 sqrt 2` and falls back; the four levels in a field, with their crossing; and the
//! probability of finding the driven singlet again, at three exchange rates. numga draws the
//! last on its sphere as well and adds a figure of the joint map's singular values
//! (`draw_entanglement`), drawings only: here the ellipsoid shows those values as its axes.

use gax_numga_examples::scene3::panel3;
use gax_numga_examples::signal::{haversine, linspace, wave};
use gax_numga_examples::{
    Align, Anim, Axes, Camera, Canvas, Lens, Light, Marker, ORIGIN3, Point2, Rect, Scene3,
    backdrop, caption, on_sphere, palette, reach3, run_with,
};

gax::algebra! {
    algebra pair "Two copies of spacetime, R(6,2): one spin's time e0 and directions e1 e2 e3, the other's e4 and e5 e6 e7.";
    basis e0 = -1, e1 = 1, e2 = 1, e3 = 1, e4 = -1, e5 = 1, e6 = 1, e7 = 1;
    kind Scalar = [1];
    kind FirstTime = [e0];
    kind SecondTime = [e4];
    kind First = [e1, e2, e3];
    kind Second = [e5, e6, e7];
    kind FirstPlanes = [e23, e31, e12];
    kind SecondPlanes = [e67, e75, e56];
    kind FirstVolume = [e123];
    kind SecondVolume = [e567];
    versor FirstSpinor = [1, e23, e31, e12];
    versor SecondSpinor = [1, e67, e75, e56];
    kind Planes = [e23, e31, e12, e67, e75, e56];
    kind Spinor = [1, e23, e31, e12, e67, e75, e56,
        e2367, e2375, e2356, e3167, e3175, e3156, e1267, e1275, e1256];
}

mod spins {
    use super::pair::*;
    use gax_numga_examples::signal::{linspace, phasor};

    pub type G = Second;
    pub type Sp = Spinor;
    /// The correlations as a map from the second spin's directions to the first's.
    pub type JointMap = First<(Second,)>;

    /// The first spin's directions and planes.
    pub fn x() -> First {
        First::new(1.0, 0.0, 0.0)
    }
    pub fn y() -> First {
        First::new(0.0, 1.0, 0.0)
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn z() -> First {
        First::new(0.0, 0.0, 1.0)
    }
    pub fn yz() -> FirstPlanes {
        FirstPlanes::new(1.0, 0.0, 0.0)
    }
    pub fn zx() -> FirstPlanes {
        FirstPlanes::new(0.0, 1.0, 0.0)
    }
    pub fn xy() -> FirstPlanes {
        FirstPlanes::new(0.0, 0.0, 1.0)
    }
    /// The second spin's directions and planes.
    pub fn big_x() -> G {
        Second::new(1.0, 0.0, 0.0)
    }
    pub fn big_y() -> G {
        Second::new(0.0, 1.0, 0.0)
    }
    pub fn big_z() -> G {
        Second::new(0.0, 0.0, 1.0)
    }
    pub fn big_yz() -> SecondPlanes {
        SecondPlanes::new(1.0, 0.0, 0.0)
    }
    pub fn big_zx() -> SecondPlanes {
        SecondPlanes::new(0.0, 1.0, 0.0)
    }
    pub fn big_xy() -> SecondPlanes {
        SecondPlanes::new(0.0, 0.0, 1.0)
    }
    /// Each copy's time direction.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn t() -> FirstTime {
        FirstTime::new(1.0)
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn big_t() -> SecondTime {
        SecondTime::new(1.0)
    }
    /// The volume of each spin's space.
    pub fn i_first() -> FirstVolume {
        FirstVolume::new(1.0)
    }
    pub fn i_second() -> SecondVolume {
        SecondVolume::new(1.0)
    }

    /// One, as a state of the pair.
    pub fn one() -> Sp {
        Scalar::new(1.0).cast::<Spinor>()
    }
    /// The correlator `(1 - xy XY) / 2`.
    pub fn correlator() -> Sp {
        (one() - xy() * big_xy()) * 0.5
    }
    /// The pair's imaginary unit, `C xy`.
    pub fn imaginary() -> Sp {
        correlator() * xy()
    }
    /// The exchange coupling `yz YZ + zx ZX + xy XY`.
    pub fn coupling() -> Sp {
        yz() * big_yz() + zx() * big_zx() + xy() * big_xy()
    }
    /// The idempotents of the singlet and the triplet.
    pub fn singlet_part() -> Sp {
        (one() + coupling()) * 0.25
    }
    pub fn triplet_part() -> Sp {
        (one() * 3.0 - coupling()) * 0.25
    }

    /// The state after the exchange has acted for `angle` (coupling strength times time): its
    /// singlet part turned by three times the angle, its triplet part back by the angle.
    pub fn exchange_state(state: Sp, angle: f64) -> Sp {
        singlet_part() * state * (xy() * (3.0 * angle)).exp().into_inner()
            + triplet_part() * state * (xy() * -angle).exp().into_inner()
    }

    /// Each spin's Bloch vector: the part of `2 state C xy ~state` in its own planes, read as a
    /// vector of its space.
    pub fn bloch(state: Sp) -> (First, G) {
        let spin = state * imaginary() * state.reverse() * 2.0;
        let first = i_first().inverse() * spin.cast::<FirstPlanes>();
        let second = i_second().inverse() * spin.cast::<SecondPlanes>();
        (first, second)
    }

    /// The correlations as a map from the second spin's directions to the first's:
    /// `a | joint_map(b)` is the expected product of the two spins' values along `a` and `b`.
    /// The density `2 state ~state` times the second spin's plane of `b`, its part in the first
    /// spin's planes, read as a vector.
    pub fn joint_map(state: Sp) -> JointMap {
        let density = state * state.reverse() * 2.0;
        let planes = i_second() * Second::slot();
        i_first().inverse() * (density * planes).cast::<FirstPlanes>()
    }

    /// The largest Bell combination over all directions, `2 sqrt(s1² + s2²)` from the two
    /// largest singular values of the correlation map: twice the length of the vector they make.
    pub fn bell_maximum(correlations: JointMap) -> f64 {
        let s = correlations.svdvals();
        2.0 * gax::vga2d::Vector::new(s[0], s[1]).norm()
    }

    /// The Bell combination along two directions of each spin as a multivector acting on states
    /// from the left: `(I a)(I' b)` is minus the product of the two spins' values along a and b.
    pub fn bell_element(a: First, a2: First, b: G, b2: G) -> Sp {
        -((i_first() * a) * (i_second() * (b + b2)) + (i_first() * a2) * (i_second() * (b - b2)))
    }

    /// The expectation of a multivector acting from the left: `2 <~state element state>`.
    pub fn expectation(element: Sp, state: Sp) -> f64 {
        2.0 * (state.reverse() * element * state).s()
    }

    /// The first spin up along z, the second down: a half turn in its ZX plane turns Z over.
    pub fn up_down() -> Sp {
        -big_zx() * correlator()
    }

    /// The exchange from spin up and spin down over the angle that swaps them: the angles, both
    /// Bloch vectors and the largest Bell combinations.
    pub struct Swap {
        pub angles: Vec<f64>,
        pub first: Vec<First>,
        pub second: Vec<G>,
        pub bells: Vec<f64>,
    }

    pub fn exchange_swap(frames: usize) -> Swap {
        let angles = linspace(0.0, core::f64::consts::FRAC_PI_4, frames);
        let states: Vec<Sp> = angles
            .iter()
            .map(|a| exchange_state(up_down(), *a))
            .collect();
        let (first, second) = states.iter().map(|s| bloch(*s)).unzip();
        let bells = states.iter().map(|s| bell_maximum(joint_map(*s))).collect();
        Swap {
            angles,
            first,
            second,
            bells,
        }
    }

    /// The four states of definite spin along `z`: the singlet, the triplet without net spin,
    /// both spins up, and both down (a half turn of each in its `zx` plane).
    pub fn basis_states() -> [Sp; 4] {
        let root2 = core::f64::consts::SQRT_2;
        [
            singlet_part() * up_down() * root2,
            triplet_part() * up_down() * root2,
            correlator(),
            zx() * big_zx() * correlator(),
        ]
    }

    /// Measuring the first spin along the unit direction `along` and finding it there: the
    /// probability of that outcome, and the second spin's Bloch vector after it. The outcome's
    /// values ±1 are those of the direction's plane on the left with the imaginary unit on the
    /// right, less; the state's part with +1 is the projection.
    pub fn steered_spin(state: Sp, along: First) -> (f64, G) {
        let plane = i_first() * along;
        let projected = (state - plane * state * imaginary()) * 0.5;
        let probability = expectation(one(), projected);
        // The Bloch vector is quadratic in the state: the projection's, over its norm.
        let (_, second) = bloch(projected);
        (probability, second * probability.recip())
    }

    /// Unit directions over the first spin's sphere, `n_polar` rings of `n_azimuth`: `z` tipped
    /// in the plane `zx` and turned in `xy` (numga's `plane_sphere`, whose planes these
    /// directions are square to).
    pub fn direction_sphere(n_azimuth: usize, n_polar: usize) -> Vec<First> {
        let (pi, tau) = (core::f64::consts::PI, core::f64::consts::TAU);
        (0..n_polar)
            .flat_map(|i| {
                let polar = (i as f64 + 0.5) / n_polar as f64 * pi;
                let tipped = (zx() * (-polar / 2.0)).exp() >> z();
                (0..n_azimuth).map(move |j| {
                    let azimuth = j as f64 / n_azimuth as f64 * tau;
                    (xy() * (-azimuth / 2.0)).exp() >> tipped
                })
            })
            .collect()
    }

    /// The first spin measured along every direction of a grid: per direction, the outcome's
    /// probability and the steered second spin (numga's `steering_grid`, for one state).
    pub fn steering_grid(state: Sp, directions: &[First]) -> Vec<(f64, G)> {
        directions
            .iter()
            .map(|along| steered_spin(state, *along))
            .collect()
    }

    /// The expected energy of a state under the exchange, shifted so that the singlet lies at
    /// minus `exchange_rate` and the triplets at plus it, in a magnetic field across the `xy`
    /// planes of both spins: half the field times the two spins' reach along `z`, less.
    pub fn energy(state: Sp, exchange_rate: f64, field: f64) -> f64 {
        let (first, second) = bloch(state);
        let along = (z() | first).s() + (big_z() | second).s();
        exchange_rate * expectation((one() - coupling()) * 0.5, state) - 0.5 * field * along
    }

    /// The energies of the four states of definite spin at each field (numga's `field_sweep`).
    pub fn field_sweep(fields: &[f64], exchange_rate: f64) -> Vec<[f64; 4]> {
        fields
            .iter()
            .map(|field| basis_states().map(|state| energy(state, exchange_rate, *field)))
            .collect()
    }

    /// Half the difference of the two spins' `xy` planes: a field that turns them opposite ways.
    pub fn difference_plane() -> Planes {
        (xy().cast::<Planes>() - big_xy().cast::<Planes>()) * 0.5
    }

    /// The rate of a state in time: the shifted exchange about the imaginary unit, and a field
    /// in the spins' planes acting from the left.
    pub fn time_generator(state: Sp, exchange_rate: f64, field: Planes) -> Sp {
        -((one() - coupling()) * 0.5 * state) * imaginary() * exchange_rate - field * state
    }

    /// A state without net spin after `time` under the exchange and a field `difference`
    /// between the two spins. On such states the generator squares to minus the squared
    /// generalized rate, the length of (exchange rate, difference), so the state goes round
    /// with the phasor at that rate.
    pub fn qubit_state(state: Sp, exchange_rate: f64, difference: f64, time: f64) -> Sp {
        let rate = gax::vga2d::Vector::new(exchange_rate, difference).norm();
        let generator = time_generator(state, exchange_rate, difference_plane() * difference);
        let turn = phasor(rate * time);
        state * turn.e20() + generator * (turn.e01() / rate)
    }

    /// Where a state without net spin sits on the singlet-triplet sphere: the spins' imbalance
    /// along `z`, the relative phase, and the balance of triplet against singlet.
    #[cfg(test)]
    pub fn qubit_coordinates(state: Sp) -> [f64; 3] {
        let (first, second) = bloch(state);
        let imbalance = 0.5 * ((z() | first).s() - (big_z() | second).s());
        let phase = (one() - coupling()) * difference_plane() * -0.5;
        let balance = (coupling() - one()) * 0.5;
        [
            imbalance,
            expectation(phase, state),
            expectation(balance, state),
        ]
    }

    /// The singlet driven by a field difference, at each exchange rate and time: its states and
    /// the probability of finding the singlet again (numga's `singlet_oscillation`).
    pub fn singlet_oscillation(
        times: &[f64],
        rates: &[f64],
        difference: f64,
    ) -> Vec<Vec<(Sp, f64)>> {
        let singlet = basis_states()[0];
        rates
            .iter()
            .map(|rate| {
                times
                    .iter()
                    .map(|time| {
                        let state = qubit_state(singlet, *rate, difference, *time);
                        (state, expectation(singlet_part(), state))
                    })
                    .collect()
            })
            .collect()
    }

    /// The singlet (the singlet part of spin up and spin down, normalized), the Bell element along
    /// the directions at which it reaches `2 sqrt 2`, and its value there.
    pub fn singlet_bound() -> (Sp, Sp, f64) {
        let state = basis_states()[0];
        // The first spin's directions a quarter turn apart; the second spin's halfway between
        // them, reversed, since the singlet's spins disagree along every direction.
        let h = core::f64::consts::FRAC_1_SQRT_2;
        let element = bell_element(x(), y(), (big_x() + big_y()) * -h, (big_x() - big_y()) * -h);
        (state, element, expectation(element, state))
    }
}

use spins::*;

/// numga's scene values: the exchange's samples, the directions the first spin is measured
/// along, the exchange rate and the largest field of the levels, the field difference and the
/// exchange rates of the driven singlet.
const FRAMES: usize = 181;
const AROUND: usize = 24;
const DOWN: usize = 12;
const EXCHANGE_RATE: f64 = 1.0;
const FIELDS: usize = 201;
const MAX_FIELD: f64 = 4.0;
const DIFFERENCE: f64 = 1.0;
const EXCHANGE_RATES: [f64; 3] = [0.0, 1.0, 3.0];
const TIMES: usize = 241;

/// What the frames share: the exchange over its whole range, the directions of the steering,
/// the four levels at each field, and the driven singlet's return at each rate and time.
struct Scenes {
    swap: Swap,
    directions: Vec<pair::First>,
    fields: Vec<f64>,
    levels: Vec<[f64; 4]>,
    times: Vec<f64>,
    returns: Vec<Vec<f64>>,
}

fn scenes() -> Scenes {
    let fields = linspace(0.0, MAX_FIELD, FIELDS);
    let times = linspace(0.0, core::f64::consts::PI, TIMES);
    let returns = singlet_oscillation(&times, &EXCHANGE_RATES, DIFFERENCE)
        .into_iter()
        .map(|path| path.into_iter().map(|(_, returned)| returned).collect())
        .collect();
    Scenes {
        swap: exchange_swap(FRAMES),
        directions: direction_sphere(AROUND, DOWN),
        levels: field_sweep(&fields, EXCHANGE_RATE),
        fields,
        times,
        returns,
    }
}

/// The drawing's space.
type Space = gax::vga3d::Vector;

/// The unit directions of space.
fn axes() -> [Space; 3] {
    [
        Space::new(1.0, 0.0, 0.0),
        Space::new(0.0, 1.0, 0.0),
        Space::new(0.0, 0.0, 1.0),
    ]
}

/// Each spin's directions drawn as the directions of space: maps from the pair's algebra.
fn first_in_space() -> gax::vga3d::Vector<(pair::First,)> {
    gax::vga3d::Vector::from_images(axes())
}
fn second_in_space() -> gax::vga3d::Vector<(pair::Second,)> {
    gax::vga3d::Vector::from_images(axes())
}

/// The second spin's direction for each direction of space: the other way round.
fn space_in_second() -> pair::Second<(gax::vga3d::Vector,)> {
    pair::Second::from_images([big_x(), big_y(), big_z()])
}

/// The unit reach3, faintly, with its three axes.
fn draw_ball(s: &mut Scene3) {
    s.sphere_wire(ORIGIN3, 1.0, 18, palette::GRID.faded(0.55));
    for a in axes() {
        s.seg(reach3(-a), reach3(a), 1.0, palette::GRID);
    }
}

/// Axis names just beyond the ends of the axes.
fn axis_names(c: &mut Canvas, cam: &Camera) {
    for (name, a) in ["X", "Y", "Z"].iter().zip(axes()) {
        if let Some(p) = cam.px(reach3(a * 1.18)) {
            let at = p + Point2::direction(0.0, 4.0);
            c.text(name, at, 11.0, palette::GRID, Align::Center);
        }
    }
}

/// The image of the second spin's unit sphere under the correlation map, as a map of space.
fn ellipsoid(s: &mut Scene3, corr: JointMap, colour: Light) {
    let shown = first_in_space().of(corr.of(space_in_second()));
    s.surface(
        |u, v| {
            let lon = core::f64::consts::TAU * f64::from(u);
            let lat = core::f64::consts::PI * (f64::from(v) - 0.5);
            reach3(shown.of(on_sphere(lon, lat)))
        },
        28,
        14,
        |_, _| colour,
        0.35,
        Some((colour.faded(0.6), 0.8)),
    );
}

/// The colours of the first spin, of the correlations and of the second spin.
fn colours() -> [Light; 3] {
    [palette::RED, palette::PURPLE, palette::SKY]
}

/// The three balls, the camera swaying with the animation's phase: each spin's Bloch vector
/// with its tip's path over the whole exchange and its length under it, and between them the
/// correlations, the image of the second spin's sphere. The dots are the steering: the
/// directions the first spin is measured along, and where each leaves the second spin.
fn draw_spins(c: &mut Canvas, band: Rect, scenes: &Scenes, state: Sp, phase: f64) {
    let data = &scenes.swap;
    let steered = steering_grid(state, &scenes.directions);
    let (up, down) = (Point2::direction(0.0, -1.0), Point2::direction(0.0, 1.0));
    let tau = core::f64::consts::TAU;
    let (first, second) = bloch(state);
    let corr = joint_map(state);
    let azimuth = (-55.0f32).to_radians() + 0.35 * wave(tau * phase) as f32;
    let elevation = 18.0f32.to_radians();
    let colours = colours();
    let titles = ["FIRST SPIN", "CORRELATIONS", "SECOND SPIN"];
    // Each Bloch vector in space, with its tip's path over the whole exchange.
    let blochs: [(Space, Vec<Space>); 2] = [
        (
            first_in_space().of(first),
            data.first.iter().map(|v| first_in_space().of(*v)).collect(),
        ),
        (
            second_in_space().of(second),
            data.second
                .iter()
                .map(|v| second_in_space().of(*v))
                .collect(),
        ),
    ];
    for k in 0..3 {
        let rect = band.column(k, 3);
        let cam = Camera::orbit(
            rect,
            ORIGIN3,
            4.4,
            azimuth,
            elevation,
            Lens::Perspective(0.62),
        );
        let drawn = panel3(c, rect, cam, |s| {
            draw_ball(s);
            match k {
                1 => ellipsoid(s, corr, colours[1]),
                _ => {
                    let dot = colours[k].faded(0.45);
                    if k == 0 {
                        for along in &scenes.directions {
                            let at = reach3(first_in_space().of(*along));
                            s.dot(at, Marker::Dot, 1.5, dot);
                        }
                    } else {
                        for (probability, landed) in &steered {
                            let at = reach3(second_in_space().of(*landed));
                            s.dot(at, Marker::Dot, 1.0 + 4.0 * *probability as f32, dot);
                        }
                    }
                    let (now, path) = &blochs[k / 2];
                    let tips: Vec<_> = path.iter().map(|r| reach3(*r)).collect();
                    s.polyline(&tips, 2.0, colours[k].faded(0.35));
                    s.arrow(ORIGIN3, *now, 3.0, 11.0, colours[k]);
                }
            }
        });
        axis_names(c, &drawn);
        let title = rect.top_middle() + up.gp(4.0);
        c.text(titles[k], title, 13.0, colours[k], Align::Center);
    }
    // The lengths of the Bloch vectors under their balls.
    for (k, (now, _)) in [0, 2].into_iter().zip(&blochs) {
        let note = (band.column(k, 3)).bottom_middle() + down.gp(2.0);
        let text = format!("LENGTH {:.2}", now.norm());
        c.text(&text, note, 11.0, palette::INK, Align::Center);
    }
}

/// The largest Bell combination along the exchange, against the bound of answers each spin
/// holds on its own (2) and the bound of quantum mechanics (2 sqrt 2), with the state now.
fn draw_bell(c: &mut Canvas, plot: Rect, data: &Swap, angle: f64, value: f64) {
    let quarter = core::f32::consts::FRAC_PI_4;
    let ax = Axes::new(plot, [0.0, quarter], [1.9, 2.95]);
    ax.frame(c, "LARGEST BELL VALUE", "EXCHANGE ANGLE (RAD)", "");
    let root8 = 2.0 * core::f32::consts::SQRT_2;
    for (level, dash) in [(2.0, 6.0), (root8, 2.0)] {
        let across = [Point2::xy(0.0, level), Point2::xy(quarter, level)];
        ax.dashed(c, &across, 1.0, dash, palette::GRID);
    }
    let small = 9.0;
    let note = Point2::xy(quarter / 2.0, 2.04);
    let text = "EACH ITS OWN ANSWERS";
    ax.text(c, note, text, small, palette::GRID, Align::Center);
    // The bound's name under its line at the right end, where the curve is low, clear of the
    // axis label above the frame.
    let note = ax.px(Point2::xy(quarter, root8)) + Point2::direction(-4.0, small * 1.5);
    c.text("2 SQRT 2", note, small, palette::GRID, Align::Right);
    let curve: Vec<Point2> = data
        .angles
        .iter()
        .zip(&data.bells)
        .map(|(a, b)| Point2::xy(*a as f32, *b as f32))
        .collect();
    let colour = colours()[1];
    ax.polyline(c, &curve, 1.6, colour);
    let now = Point2::xy(angle as f32, value as f32);
    ax.scatter(c, &[now], Marker::Dot, 8.0, colour);
}

/// The four states of definite spin in a magnetic field: the singlet and the triplet without
/// net spin stay, the aligned triplets move off linearly, and the lower one meets the singlet
/// at twice the exchange rate.
fn draw_levels(c: &mut Canvas, plot: Rect, scenes: &Scenes) {
    let ax = Axes::new(plot, [0.0, MAX_FIELD as f32], [-3.6, 5.6]);
    ax.frame(c, "ENERGY IN A FIELD", "FIELD", "");
    let [first, pair, second] = colours();
    let shades = [pair, palette::INK.faded(0.7), first, second];
    for (k, shade) in shades.into_iter().enumerate() {
        let level: Vec<Point2> = scenes
            .fields
            .iter()
            .zip(&scenes.levels)
            .map(|(field, levels)| Point2::xy(*field as f32, levels[k] as f32))
            .collect();
        ax.polyline(c, &level, 1.6, shade);
    }
    let crossing = Point2::xy(2.0 * EXCHANGE_RATE as f32, -EXCHANGE_RATE as f32);
    ax.scatter(c, &[crossing], Marker::Dot, 8.0, palette::YELLOW);
    let names = [("SINGLET", pair), ("BOTH UP", first), ("BOTH DOWN", second)];
    ax.legend(c, &names);
}

/// The probability of finding the singlet again under a field difference, at each exchange
/// rate: without exchange it turns wholly into the triplet and back; a faster exchange holds it.
fn draw_returns(c: &mut Canvas, plot: Rect, scenes: &Scenes) {
    let ax = Axes::new(plot, [0.0, core::f32::consts::PI], [0.0, 1.08]);
    ax.frame(c, "SINGLET FOUND AGAIN", "TIME", "");
    let shades = [palette::YELLOW, palette::GREEN, palette::SKY];
    let mut names = Vec::new();
    for ((rate, path), shade) in EXCHANGE_RATES.iter().zip(&scenes.returns).zip(shades) {
        let curve: Vec<Point2> = scenes
            .times
            .iter()
            .zip(path)
            .map(|(time, returned)| Point2::xy(*time as f32, *returned as f32))
            .collect();
        ax.polyline(c, &curve, 1.6, shade);
        names.push((format!("EXCHANGE {rate:.0}"), shade));
    }
    ax.legend(c, &names);
}

fn draw(c: &mut Canvas, scenes: &Scenes, t: f32) {
    let data = &scenes.swap;
    backdrop(c);
    let screen = c.rect();
    let w = screen.width();
    let tau = core::f64::consts::TAU;
    let phase = f64::from(t) / 8.0;
    // From up-down to swapped and back, easing in and out.
    let angle = core::f64::consts::FRAC_PI_4 * haversine(tau * phase);
    let state = exchange_state(up_down(), angle);
    let value = bell_maximum(joint_map(state));
    // The band of the three balls, in thirds, and the Bell values below it.
    let band = Rect::new(0.0, 88.0, w, 364.0);
    draw_spins(c, band, scenes, state, phase);
    // Below: the Bell values along the exchange, the levels in a field, the driven singlet.
    let below = Rect {
        lo: band.bottom_left(),
        hi: screen.hi,
    };
    let plot = |k: usize| below.column(k, 3).inset(w * 0.04, 34.0, w * 0.02, 42.0);
    draw_bell(c, plot(0), data, angle, value);
    draw_levels(c, plot(1), scenes);
    draw_returns(c, plot(2), scenes);
    // The singlet's Bell combination along the directions that reach the bound, and the
    // state's norm, which the exchange keeps.
    let (_, _, reached) = singlet_bound();
    let norm = expectation(one(), state);
    caption(
        c,
        "TWO SPINS: EXCHANGE AND ENTANGLEMENT",
        &format!("R(6,2)  ANGLE {angle:.3}  BELL {value:.3}  NORM {norm:.3}  SINGLET {reached:.3}"),
    );
}

fn main() {
    run_with(Anim::new("two spins", 8.0).size(960, 540), scenes, draw);
}

#[cfg(test)]
mod tests {
    use super::pair::{First, FirstPlanes, SecondPlanes};
    use super::spins::*;
    use gax::ApproxEq;
    use gax_numga_examples::rng::{Draw, rng};
    use gax_numga_examples::signal::{linspace, wave};
    use gax_numga_examples::testing::larger;

    fn small(s: Sp, tol: f64) -> bool {
        s.c.iter().all(|v| v.abs() <= tol)
    }

    /// The singlet and triplet parts are idempotent and add up to one; the coupling squares to
    /// `3 + 2 K`.
    #[test]
    fn the_coupling_splits_states_into_singlet_and_triplet() {
        let k = coupling();
        assert!(small(k * k - one() * 3.0 - k * 2.0, 1e-12));
        let s = singlet_part();
        assert!(small(s * s - s, 1e-12));
        assert!(small(s + triplet_part() - one(), 1e-12));
    }

    /// numga's `exchange_swap` checks: the exchange keeps the state normalized and both Bloch
    /// vectors equally long; halfway the spins are fully entangled, with no Bloch vector and the
    /// Bell combination at `2 sqrt 2`; at the end they have swapped. The normalization, the equal
    /// lengths and the Bell values at 1e-9 as numga's head has them (1e-7 at `35797de`); the
    /// vanishing and the swapped vectors by their coefficients at 1e-9, where the head bounds
    /// their squares by 1e-12.
    #[test]
    fn the_exchange_swaps_up_and_down_through_a_fully_entangled_state() {
        for frames in [181, 21, 3] {
            let s = exchange_swap(frames);
            for (angle, (a, b)) in s.angles.iter().zip(s.first.iter().zip(&s.second)) {
                let state = exchange_state(up_down(), *angle);
                assert!((expectation(one(), state) - 1.0).abs() < 1e-9);
                assert!(((*a | *a).s() - (*b | *b).s()).abs() < 1e-9);
            }
            let middle = frames / 2;
            assert!(s.first[middle].c.iter().all(|v| v.abs() < 1e-9));
            let last = frames - 1;
            #[allow(clippy::disallowed_methods)] // the reference it is checked against
            let bound = 2.0 * 2f64.sqrt();
            for (i, want) in [(0, 2.0), (middle, bound), (last, 2.0)] {
                assert!((s.bells[i] - want).abs() < 1e-9, "{i}: {}", s.bells[i]);
            }
            assert!((s.first[last] + z()).c.iter().all(|v| v.abs() < 1e-9));
            assert!((s.second[last] - big_z()).c.iter().all(|v| v.abs() < 1e-9));
        }
    }

    /// numga's head: each copy's time commutes with the states of the exchange, which are even
    /// multivectors of the two spaces. By coefficients at 1e-12, where numga bounds the square of
    /// the difference (not definite in R(6,2)) by 1e-12; and a time does not commute with its
    /// own spin's directions, so the fact is one of the states' kind.
    #[test]
    fn the_times_commute_with_the_states() {
        for angle in exchange_swap(181).angles {
            let state = exchange_state(up_down(), angle);
            assert!((t() * state).max_abs_diff(&(state * t())) < 1e-12);
            assert!((big_t() * state).max_abs_diff(&(state * big_t())) < 1e-12);
        }
        assert!((t() * x()).max_abs_diff(&(x() * t())) == 2.0);
        assert!((big_t() * big_x()).max_abs_diff(&(big_x() * big_t())) == 2.0);
        assert!((t() * big_x()).max_abs_diff(&(big_x() * t())) == 2.0);
    }

    /// numga's `singlet_bound` checks: normalized, the coupling acts on it as three, no Bloch vector,
    /// every direction anticorrelated with the same direction of the other spin; the Bell element
    /// squares to `4 - 4 (a ^ a')(b ^ b')` for any unit directions, and the singlet reaches the
    /// bound `2 sqrt 2` this sets.
    #[test]
    fn the_singlet_reaches_the_bell_bound() {
        let (state, _, value) = singlet_bound();
        assert!((expectation(one(), state) - 1.0).abs() < 1e-12);
        assert!(small(coupling() * state - state * 3.0, 1e-12));
        let (first, _) = bloch(state);
        assert!(first.c.iter().all(|v| v.abs() < 1e-12));
        let corr = joint_map(state);
        for (across, along) in [(big_x(), x()), (big_y(), y()), (big_z(), z())] {
            assert!((corr.of(across) + along).c.iter().all(|v| v.abs() < 1e-12));
        }
        // Any unit directions, drawn at random.
        let mut rng = rng(0x5eed);
        for _ in 0..20 {
            let mut f = || rng.direction::<First>();
            let (a, a2) = (f(), f());
            let mut g = || rng.direction::<G>();
            let (b, b2) = (g(), g());
            let e = bell_element(a, a2, b, b2);
            let want = one() * 4.0 - (a ^ a2) * (b ^ b2) * 4.0;
            assert!(small(e * e - want, 1e-12));
        }
        #[allow(clippy::disallowed_methods)] // the reference it is checked against
        let bound = 2.0 * 2f64.sqrt();
        assert!((value - bound).abs() < 1e-12);
    }

    /// numga's steering checks (its `main` at 181 states, 24 x 12 directions, and its test at the
    /// first state, 2 x 2): the probability of finding the first spin along a direction is
    /// `(1 + a . first) / 2`, at 1e-11; and the steered second spin is the second spin plus the
    /// adjoint of the joint map on the direction, over `1 + a . first`. By coefficients at 1e-9,
    /// the tolerance of `35797de`, where the head bounds the square of the difference by 1e-12.
    #[test]
    fn measuring_the_first_spin_steers_the_second_by_the_adjoint_of_the_joint_map() {
        let (mut probability_error, mut steering_error) = (0.0, 0.0);
        let angles = exchange_swap(181).angles;
        for (k, angle) in angles.into_iter().enumerate() {
            let state = exchange_state(up_down(), angle);
            let (first, second) = bloch(state);
            let back = joint_map(state).adjoint();
            let mut check = |directions: &[First]| {
                let steered = steering_grid(state, directions);
                for (along, (probability, landed)) in directions.iter().zip(steered) {
                    let overlap = (*along | first).s();
                    probability_error = larger(
                        probability_error,
                        (probability - 0.5 * (1.0 + overlap)).abs(),
                    );
                    let expected = (second + back.of(*along)) * (1.0 + overlap).recip();
                    steering_error = larger(steering_error, landed.max_abs_diff(&expected));
                }
            };
            check(&direction_sphere(24, 12));
            if k == 0 {
                check(&direction_sphere(2, 2));
            }
        }
        assert!(probability_error < 1e-11, "{probability_error:e}");
        assert!(steering_error < 1e-9, "{steering_error:e}");
    }

    /// numga's checks of the joint map along the exchange: a turn of each spin in its own space
    /// acts on the two sides of the map (by coefficients at 1e-12, the check of `35797de`; the
    /// head reads the difference's singular values at 1e-9) and keeps its singular values; they
    /// are 1 and a pair of equal ones, the concurrence, whose square and the squared length of
    /// either spin make one (1e-9). The turns are drawn; the facts hold for any.
    #[test]
    fn local_turns_act_on_both_sides_of_the_joint_map_and_keep_its_singular_values() {
        let mut rng = rng(0);
        let mut plane = || [rng.normal(), rng.normal(), rng.normal()];
        let (p, q) = (plane(), plane());
        let first_turn = FirstPlanes::new(p[0], p[1], p[2]).exp();
        let second_turn = SecondPlanes::new(q[0], q[1], q[2]).exp();
        let (mut covariance, mut values, mut shape) = (0.0, 0.0, 0.0);
        for angle in exchange_swap(181).angles {
            let state = exchange_state(up_down(), angle);
            let joint = joint_map(state);
            let turned = joint_map(first_turn.into_inner() * second_turn.into_inner() * state);
            for b in [big_x(), big_y(), big_z()] {
                let expected = first_turn >> joint.of(second_turn << b);
                covariance = larger(covariance, turned.of(b).max_abs_diff(&expected));
            }
            let (s, turned_s) = (joint.svdvals(), turned.svdvals());
            for k in 0..3 {
                values = larger(values, (s[k] - turned_s[k]).abs());
            }
            let (first, _) = bloch(state);
            for defect in [
                s[0] - 1.0,
                s[1] - s[2],
                (first | first).s() + s[1] * s[1] - 1.0,
            ] {
                shape = larger(shape, defect.abs());
            }
        }
        assert!(covariance < 1e-12, "{covariance:e}");
        assert!(values < 1e-9 && shape < 1e-9, "{values:e} {shape:e}");
    }

    /// numga's field levels: over 201 fields up to 4, the singlet and the triplet without net
    /// spin stay at minus and plus the exchange rate, and the two aligned triplets move off
    /// linearly, one down and one up (1e-12). The lower one meets the singlet at twice the
    /// exchange rate, the level crossing (the port's own check of what numga's comment states).
    #[test]
    fn a_uniform_field_shifts_the_aligned_triplets_to_a_level_crossing() {
        let (exchange_rate, fields) = (1.0, linspace(0.0, 4.0, 201));
        let energies = field_sweep(&fields, exchange_rate);
        let mut error = 0.0;
        for (field, levels) in fields.iter().zip(&energies) {
            let expected = [
                -exchange_rate,
                exchange_rate,
                exchange_rate - field,
                exchange_rate + field,
            ];
            for k in 0..4 {
                error = larger(error, (levels[k] - expected[k]).abs());
            }
        }
        assert!(error < 1e-12, "{error:e}");
        let crossing = energies[100];
        assert!(fields[100] == 2.0 * exchange_rate);
        assert!((crossing[2] - crossing[0]).abs() < 1e-12);
        assert!(energies[99][0] < energies[99][2] && energies[101][2] < energies[101][0]);
    }

    /// numga's singlet-triplet qubit: under a field difference of 1 and exchange rates 0, 1 and
    /// 3, over 241 times up to pi, the singlet stays normalized, returns with probability
    /// `1 - (d / W)^2 sin^2(W t)` at the generalized rate `W`, and stays on the unit sphere of
    /// its three coordinates (1e-12 each). Without exchange the first spin keeps no Bloch
    /// vector: by coefficients at 1e-12, where the head bounds its square by 1e-12.
    #[test]
    fn a_field_difference_turns_the_singlet_on_the_singlet_triplet_sphere() {
        let (difference, rates) = (1.0, [0.0, 1.0, 3.0]);
        let times = linspace(0.0, core::f64::consts::PI, 241);
        let paths = singlet_oscillation(&times, &rates, difference);
        let (mut norm, mut law, mut sphere, mut still) = (0.0, 0.0, 0.0, 0.0);
        for (rate, path) in rates.iter().zip(&paths) {
            let generalized = gax::vga2d::Vector::new(*rate, difference).norm();
            for (time, (state, returned)) in times.iter().zip(path) {
                norm = larger(norm, (expectation(one(), *state) - 1.0).abs());
                let swing = difference / generalized * wave(generalized * time);
                law = larger(law, (returned - (1.0 - swing * swing)).abs());
                let c = qubit_coordinates(*state);
                sphere = larger(
                    sphere,
                    (c[0] * c[0] + c[1] * c[1] + c[2] * c[2] - 1.0).abs(),
                );
                if *rate == 0.0 {
                    still = larger(still, bloch(*state).0.max_abs_diff(&First::zero()));
                }
            }
        }
        assert!(norm < 1e-12 && law < 1e-12, "{norm:e} {law:e}");
        assert!(sphere < 1e-12 && still < 1e-12, "{sphere:e} {still:e}");
    }

    #[test]
    fn a_frame_draws() {
        let d = super::scenes();
        let mut draw = |c: &mut gax_numga_examples::Canvas, t| super::draw(c, &d, t);
        let anim = gax_numga_examples::Anim::new("t", 8.0).size(480, 270);
        let a = gax_numga_examples::app::frame(&anim, 0.5, &mut draw);
        let b = gax_numga_examples::app::frame(&anim, 3.0, &mut draw);
        assert!(a.mean().luma() > 0.0);
        assert!(a.mean() != b.mean());
    }
}
