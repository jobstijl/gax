//! A box of rubbery, transparent beads pressed by a lid, moved by the discrete element method
//! in the plate's algebra, and the beads' light: numga's `pile.py` and the sum of its shader
//! (`gpu.py`).
//!
//! The beads are discs poured into a box under gravity and pressed by a lid, whose guide damps
//! its motion as a press's does. Two beads that overlap push apart along the line between their
//! centres, with a force proportional to their overlap and a damping that resists their
//! approach; the floor, the two walls and the lid push on the beads the same way. Each contact
//! also holds by static friction: a spring across the contact stretches as long as the two
//! surfaces slip against each other, and pulls them back, until its pull reaches the friction
//! coefficient times the push and the surfaces slide. The friction turns the beads, which spin
//! in the plate's plane.
//!
//! A position is a direction from the box's floor, intrinsic, and a force a form, extrinsic:
//! the push along a line of centres is the unit direction between them read through the metric
//! (`across`), it does the work `push ∨ displacement`, and it accelerates a bead through the
//! metric back, `force.hodge() / mass`. Lengths are in mm, masses in g and times in ms, so that
//! forces are in N.

use core::f64::consts::PI;

use gax::sta::{Even, Vector};

use super::photoelasticity::{Cut, Planar, across, planar, quarter_turn, x, y};

/// The floor, the left and right walls and the lid, each as the form reading how far a place
/// lies inside it.
pub fn walls() -> [Cut; 4] {
    [y(), x(), -x(), -y()]
}

/// The lid's place among the walls: only it moves, along `y`.
pub const LID: usize = 3;

/// The beads' centres and their rates, their rates of turning in the plate's plane, the stretch
/// of the friction spring across each contact that touches (per bead, by what it touches: see
/// [`Contact::with`]), and the lid's height and its rate.
#[derive(Clone, Debug)]
pub struct Pile {
    pub positions: Vec<Planar>,
    pub velocities: Vec<Planar>,
    pub spins: Vec<f64>,
    pub stretches: Vec<Vec<(usize, f64)>>,
    pub lid: f64,
    pub lid_rate: f64,
}

/// The beads' radii, masses and moments of inertia, the box's half-width, the contacts'
/// stiffness and damping across and along them, the friction coefficient, and the lid's mass
/// and the damping of its guide.
#[derive(Clone, Debug)]
pub struct Beads {
    pub radii: Vec<f64>,
    pub masses: Vec<f64>,
    pub inertias: Vec<f64>,
    pub half_width: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub shear_stiffness: f64,
    pub shear_damping: f64,
    pub friction: f64,
    pub lid_mass: f64,
    pub lid_damping: f64,
}

/// One bead's contact with another bead or with a wall, over a step: the unit form of the push
/// on the bead across it, the push, the friction along it, and the friction spring's stretch
/// after the step.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    /// What the bead touches: another bead by its index, or the floor, the left wall, the right
    /// wall or the lid, as the number of beads plus 0 to 3 (numga's columns).
    pub with: usize,
    pub push: Cut,
    pub pressing: f64,
    pub friction: f64,
    pub stretch: f64,
}

/// A quarter turn of a push across a contact, the direction along it, as a map of forms.
fn along() -> Vector<(Vector,)> {
    quarter_turn() >> Cut::slot()
}

/// The contact of two surfaces that overlap by `overlap` across the unit `push`, moving at
/// `relative` to each other with their spins carrying the surfaces along the contact at
/// `rolling`, the friction spring stretched by `stretch` before the step; `None` if they do not
/// touch.
#[allow(clippy::too_many_arguments)]
fn touch(
    beads: &Beads,
    dt: f64,
    with: usize,
    push: Cut,
    push_along: Cut,
    overlap: f64,
    relative: Planar,
    rolling: f64,
    stretch: f64,
) -> Option<Contact> {
    // The surfaces slip past each other by the relative motion along the contact, less what
    // the two spins carry.
    let slip = (push_along & relative).s() - rolling;
    let approach = -(push & relative).s();
    let pressing = beads.stiffness * overlap + beads.damping * approach;
    // A contact only pushes, and only while the two overlap.
    if !(overlap > 0.0 && pressing > 0.0) {
        return None;
    }
    let stretch = stretch + dt * slip;
    let holding = -beads.shear_stiffness * stretch - beads.shear_damping * slip;
    // Static friction holds up to its limit; beyond it the surfaces slide and the spring gives
    // to the limit.
    let limit = beads.friction * pressing;
    let (friction, stretch) = if holding.abs() > limit {
        let friction = limit.copysign(holding);
        let given = -(friction + beads.shear_damping * slip) / beads.shear_stiffness;
        (friction, given)
    } else {
        (holding, stretch)
    };
    Some(Contact {
        with,
        push,
        pressing,
        friction,
        stretch,
    })
}

/// Each bead's contacts with the other beads and with the floor, the walls and the lid, over a
/// step of `dt`, the pairs of beads taken from `near`: only those that touch.
pub fn contacts(pile: &Pile, beads: &Beads, dt: f64, near: &Near) -> Vec<Vec<Contact>> {
    let mut lists = vec![Vec::new(); pile.positions.len()];
    contacts_into(pile, beads, dt, near, &mut lists);
    lists
}

fn contacts_into(pile: &Pile, beads: &Beads, dt: f64, near: &Near, lists: &mut [Vec<Contact>]) {
    let n = pile.positions.len();
    let along = along();
    let walls = walls();
    let walls_along = walls.map(|w| along.of(w));
    // The floor and walls stand still at their heights; the lid moves, and a place's depth
    // below it is its height less the place's own.
    let wall_heights = [0.0, -beads.half_width, -beads.half_width, -pile.lid];
    let lid_velocity = planar(0.0, pile.lid_rate);
    lists.iter_mut().for_each(Vec::clear);
    let stretched = |i: usize, with: usize| {
        let held = pile.stretches[i].iter().find(|(w, _)| *w == with);
        held.map_or(0.0, |(_, s)| *s)
    };
    for i in 0..n {
        let (position, radius) = (pile.positions[i], beads.radii[i]);
        for &j in &near.pairs[i] {
            let offset = position - pile.positions[j];
            let distance = offset.antinorm();
            let overlap = radius + beads.radii[j] - distance;
            if overlap <= 0.0 {
                continue;
            }
            let push = across(offset * distance.recip());
            let relative = pile.velocities[i] - pile.velocities[j];
            let rolling = radius * pile.spins[i] + beads.radii[j] * pile.spins[j];
            let stretch = stretched(i, j);
            let pair = touch(
                beads,
                dt,
                j,
                push,
                along.of(push),
                overlap,
                relative,
                rolling,
                stretch,
            );
            if let Some(contact) = pair {
                lists[i].push(contact);
                // The other bead is pushed back as hard, and the surfaces slip the same way
                // seen from either.
                lists[j].push(Contact {
                    with: i,
                    push: -contact.push,
                    ..contact
                });
            }
        }
        for (k, wall) in walls.into_iter().enumerate() {
            let overlap = radius - ((wall & position).s() - wall_heights[k]);
            let relative = if k == LID {
                pile.velocities[i] - lid_velocity
            } else {
                pile.velocities[i]
            };
            let rolling = radius * pile.spins[i];
            let stretch = stretched(i, n + k);
            let wall_along = walls_along[k];
            lists[i].extend(touch(
                beads,
                dt,
                n + k,
                wall,
                wall_along,
                overlap,
                relative,
                rolling,
                stretch,
            ));
        }
    }
}

/// The force on a bead across one contact: the push, and the friction along it.
pub fn contact_force(contact: &Contact, along: Vector<(Vector,)>) -> Cut {
    contact.push * contact.pressing + along.of(contact.push) * contact.friction
}

/// The pile after `n_steps` steps of `dt`, by semi-implicit Euler, with the lid pressed by a
/// load changing linearly from `loads[0]` to `loads[1]` across them.
pub fn advance(
    pile: &mut Pile,
    beads: &Beads,
    loads: [f64; 2],
    gravity: f64,
    dt: f64,
    n_steps: usize,
) {
    let n = pile.positions.len();
    let fall = planar(0.0, -gravity);
    let along = along();
    let mut near = Near::of(pile, beads);
    let mut lists = vec![Vec::new(); n];
    for index in 0..n_steps {
        if near.stale(pile) {
            near = Near::of(pile, beads);
        }
        contacts_into(pile, beads, dt, &near, &mut lists);
        let mut lid_push = 0.0;
        for (i, list) in lists.iter().enumerate() {
            let force: Cut = list.iter().map(|c| contact_force(c, along)).sum();
            let acceleration = force.hodge() * beads.masses[i].recip() + fall;
            // Friction at a bead's rim turns it against the direction it pulls the rim.
            let pull: f64 = list.iter().map(|c| c.friction).sum();
            let turning = -(beads.radii[i] * pull) / beads.inertias[i];
            pile.velocities[i] += acceleration * dt;
            pile.spins[i] += dt * turning;
            lid_push += list
                .iter()
                .filter(|c| c.with == n + LID)
                .map(|c| c.pressing)
                .sum::<f64>();
            let stretches = &mut pile.stretches[i];
            stretches.clear();
            stretches.extend(list.iter().map(|c| (c.with, c.stretch)));
        }
        let load = loads[0] + (loads[1] - loads[0]) * index as f64 / n_steps as f64;
        // The beads push the lid up as hard as it pushes them down; its guide damps its motion,
        // implicitly.
        let lid_acceleration = (lid_push - load) / beads.lid_mass - gravity;
        pile.lid_rate = (pile.lid_rate + dt * lid_acceleration)
            / (1.0 + dt * beads.lid_damping / beads.lid_mass);
        for (position, velocity) in pile.positions.iter_mut().zip(&pile.velocities) {
            *position += *velocity * dt;
        }
        pile.lid += dt * pile.lid_rate;
    }
}

// --- plumbing: which pairs can touch ----------------------------------------------------

/// The pairs of beads that can touch before any bead has moved half of [`Near::SKIN`] from
/// where it was when they were listed: each bead's partners of higher index, within the skin of
/// touching it. numga tests every pair at every step; these are the pairs whose test can
/// succeed, so the contacts are the same.
#[derive(Clone, Debug)]
pub struct Near {
    pairs: Vec<Vec<usize>>,
    listed_at: Vec<Planar>,
}

impl Near {
    /// The margin, in mm.
    const SKIN: f64 = 2.0;

    pub fn of(pile: &Pile, beads: &Beads) -> Near {
        let n = pile.positions.len();
        let pairs = (0..n).map(|i| {
            let reach = |j: usize| beads.radii[i] + beads.radii[j] + Self::SKIN;
            let near = |j: &usize| {
                let offset = pile.positions[i] - pile.positions[*j];
                offset.antinorm_squared() < reach(*j).powi(2)
            };
            (i + 1..n).filter(near).collect()
        });
        Near {
            pairs: pairs.collect(),
            listed_at: pile.positions.clone(),
        }
    }

    /// Whether a bead has moved half the skin since the pairs were listed.
    fn stale(&self, pile: &Pile) -> bool {
        let moved = |(now, then): (&Planar, &Planar)| {
            (*now - *then).antinorm_squared() > (Self::SKIN / 2.0).powi(2)
        };
        pile.positions.iter().zip(&self.listed_at).any(moved)
    }
}

// --- the beads' light -------------------------------------------------------------------

/// A direction of the plate turned twice against the reference direction `x*`: for a unit
/// direction at an angle to `x*`, the rotation by twice that angle as an even element, a scalar
/// and a part in the plate's plane. A dyad `r (cut ∨ r)` of a unit direction is half the
/// isotropic stress and a deviator, and the deviator is this element: deviators add as their
/// turned directions do, and the norm of the sum is the difference of the principal stresses,
/// with no eigenproblem to solve.
pub fn turned_twice(direction: Planar) -> Even {
    let turn = direction * x().hodge();
    turn * turn
}

/// What lights a bead: its centre and radius, and the rim points (from the centre) and forces
/// per unit of thickness of its strongest contacts.
#[derive(Clone, Debug)]
pub struct LitBead {
    pub centre: Planar,
    pub radius: f64,
    pub loads: Vec<(Planar, Cut)>,
}

/// Each bead with its `n_strongest` strongest contacts, of a plate `thickness` thick: each
/// contact presses on the bead's rim toward its centre, and its friction pulls along the rim.
pub fn lit_beads(
    pile: &Pile,
    beads: &Beads,
    dt: f64,
    n_strongest: usize,
    thickness: f64,
) -> Vec<LitBead> {
    let along = along();
    let lists = contacts(pile, beads, dt, &Near::of(pile, beads));
    let lit = lists.into_iter().enumerate().map(|(i, mut list)| {
        list.sort_by(|a, b| b.pressing.total_cmp(&a.pressing));
        let strongest = list.iter().take(n_strongest);
        LitBead {
            centre: pile.positions[i],
            radius: beads.radii[i],
            loads: strongest
                .map(|c| {
                    let rim = c.push.hodge() * -beads.radii[i];
                    (rim, contact_force(c, along) * thickness.recip())
                })
                .collect(),
        }
    });
    lit.collect()
}

/// The deviator of a bead's stress at `offset` from its centre, as an even element whose norm
/// is the difference of the principal stresses: the sum over its contacts of Flamant's spreads,
/// each along its radial direction turned twice. The isotropic tension of the disk's stress and
/// the isotropic half of every spread delay both polarizations alike and are left out.
pub fn contact_deviator(bead: &LitBead, offset: Planar) -> Even {
    let spreads = bead.loads.iter().map(|(contact, force)| {
        let toward = offset - *contact;
        let distance = toward.antinorm();
        let radial = toward * distance.recip();
        turned_twice(radial) * (-(2.0 / PI) * (*force & radial).s() / distance)
    });
    spreads.sum()
}

/// The stress frozen into a bead's rim when it was made, as a deviator: the radial stress less
/// the hoop stress grows toward the rim as the power `edge_power` of the distance from the
/// centre, up to `edge_stress`, along the outward direction turned twice. It is free of traction
/// on the rim and in balance, as a temperature profile frozen in leaves it.
pub fn rim_deviator(bead: &LitBead, offset: Planar, edge_stress: f64, edge_power: f64) -> Even {
    let from_centre = offset.antinorm();
    let outward = offset * from_centre.max(1e-6).recip();
    turned_twice(outward) * (edge_stress * (from_centre / bead.radius).powf(edge_power))
}

/// The bead that covers a place: two beads pressed together share the chord through their
/// overlap, as pressed rubber flattens, so a place belongs to the bead of least power, its
/// squared distance from the centre less the squared radius, among those it lies in.
pub fn covering(lit: &[LitBead], place: Planar) -> Option<&LitBead> {
    let power = |bead: &LitBead| (place - bead.centre).antinorm_squared() - bead.radius.powi(2);
    let inside = lit.iter().map(|b| (power(b), b)).filter(|(p, _)| *p < 0.0);
    inside.min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, b)| b)
}
