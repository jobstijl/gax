"""Export numga's `optics/photoelasticity` as a fixture for the port `optics_photoelasticity`:
the three plates at a few samples of their windows, the white light's colours, and a small pile
of beads stepped by `pile.advance`.

`pile.contacts` leaves a stretch in the friction spring of every pair that does not touch: such a
pair has no limit of friction, so it counts as sliding, and the last line of the function sets
its stretch to `-shear_damping * slip / shear_stiffness`, where the function's own description
says "nothing where nothing touches". A contact that forms, or that presses again after a step
in which it only overlapped, then starts from that stretch: in its first step the spring's pull
cancels the damping along the contact. The port keeps a stretch only where two surfaces touch.
The small pile below is stepped both ways, as numga steps it (`pile_*`) and with that one line
repaired (`repaired_*`), through a contact that forms between the 50th step and the 1000th: the
two agree to the last place up to the 50th step and differ by 0.09 mm in a bead's place at the
1000th. The port is compared with numga's own up to the 50th and with the repaired one at the
1000th, and its test shows the difference.

numga lights the pile in a shader (`gpu.pile_light`) and has no reference of it on the CPU. The
shader's sum is written out here with numga's own values, a deviator per contact as the radial
direction turned twice against the reference direction, and exported beside the difference of
the principal stresses that `core.disk_stress` and `core.principal_stresses` give for the same
contacts: the two agree, which numga does not check.

Each line is `<key> <numbers…>`. Positions, velocities and contact points are the readings
`x & p`, `y & p` of a direction; forces and pushes the readings `f & x*`, `f & y*` of a form, so
that no blade order enters. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_photoelasticity.py > examples/numga/fixtures/numga_photoelasticity.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
import jax  # noqa: E402
from numga import where  # noqa: E402
from examples.optics.photoelasticity import core, gpu, pile, render, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/optics/photoelasticity")
print("# written by docs/research/experiments/numga_photoelasticity.py; the format is in its header")

mv = core.mv
# The samples of each window, `[row, column]` of its 600 x 600 sample centres.
SAMPLES = [(300, 300), (310, 402), (95, 250), (511, 170), (40, 40)]


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).real.reshape(-1)])


def readings(directions):
    """The readings `x & p`, `y & p` of directions, `[..., 2]`."""
    return np.stack([np.asarray((reading & directions).to_array()).real for reading in (mv.x, mv.y)], axis=-1)


def form_readings(forms):
    """The readings `f & x*`, `f & y*` of forms, `[..., 2]`."""
    return np.stack([np.asarray((forms & axis).to_array()).real for axis in (mv.x.dual(), mv.y.dual())], axis=-1)


def plate(name, positions, stress):
    rows, columns = np.array(SAMPLES).T
    positions, stress = positions[rows, columns], stress[rows, columns]
    principal, directions = core.principal_stresses(stress)
    axes = (mv.xy * (-scenarios.polarizer_angles / 2)).exp() >> mv.x.dual()
    paths = scenarios.polariscope_paths(directions, axes)                     # [3, n, 2]
    line(f"{name}_positions", readings(positions))
    line(f"{name}_principal", principal.to_array())
    # The crossed linear polariscopes at 0 and 22.5 degrees and the circular one, at 550 nm.
    line(f"{name}_monochrome", core.transmitted(principal, paths, scenarios.delay_per_stress(scenarios.monochrome))[..., 0].to_array().T)
    spectra = core.transmitted(principal, paths[2], scenarios.delay_per_stress(scenarios.wavelengths))
    line(f"{name}_circular_spectra", spectra.to_array())
    # The linear light of the white light the circular polariscope passes, before the transfer curve.
    line(f"{name}_circular_light", render.chart_light(spectra, scenarios.wavelengths))


plate("squeezed_disk", *scenarios.pressed_disk(scenarios.squeeze_angles, scenarios.squeeze_load))
plate("triple_disk", *scenarios.pressed_disk(scenarios.triple_angles, scenarios.triple_load))
plate("hole", *scenarios.pulled_plate())

# The chart of the pile's light at sixteen stress differences.
scenarios.n_chart = 16
differences, spectra = scenarios.difference_chart()
line("chart_differences", differences)
line("chart_light", render.chart_light(spectra, scenarios.chart_wavelengths))

# A small pile in a narrow box: four beads overlapping each other, the floor, both walls and the lid, moving and
# spinning, so that every kind of contact and both states of the friction (holding and sliding) occur, and a fifth
# that spins free of the others and falls onto them between the 50th step and the 1000th: a contact that forms.
radii = np.array([7.0, 9.0, 8.0, 10.0, 6.5])
across = np.array([-15.5, 0.0, 14.5, -5.0, 12.5])
up = np.array([6.5, 8.5, 7.8, 25.5, 23.0])
rates = np.array([[0.02, -0.03], [-0.01, 0.0], [0.03, 0.01], [0.0, -0.05], [-0.02, -0.02]])
spins = np.array([0.004, -0.002, 0.0, 0.003, -0.05])
half_width = 22.0
masses = np.pi * radii**2 * scenarios.thickness * scenarios.bead_density
beads = pile.Beads(radii, masses, masses * radii**2 / 2, half_width, scenarios.contact_stiffness,
                   scenarios.contact_damping, scenarios.shear_stiffness, scenarios.shear_damping, scenarios.friction,
                   scenarios.lid_mass, scenarios.lid_damping)
positions = pile.mv.x.dual() * across + pile.mv.y.dual() * up
velocities = pile.mv.x.dual() * rates[:, 0] + pile.mv.y.dual() * rates[:, 1]
resting = 0 * (pile.mv.x & positions)
state = pile.Pile(positions, velocities, resting + spins, resting[:, None] * np.zeros(len(radii) + 4),
                  pile.mv.scalar([35.0]), pile.mv.scalar([-0.01]))
loads = np.array([20.0, 60.0])
line("pile_radii", radii)
line("pile_half_width", [half_width])
line("pile_loads", loads)


def export(key, state):
    line(f"{key}_positions", readings(state.positions))
    line(f"{key}_velocities", readings(state.velocities))
    line(f"{key}_spins", state.spins.to_array())
    line(f"{key}_lid", [state.lid.to_array(), state.lid_rate.to_array()])
    pushes, pressing, friction, stretches = pile.contacts(state, beads, scenarios.dt)
    # Every bead's contacts with the other beads, the floor, the left and right walls and the lid, row by row.
    line(f"{key}_pressing", pressing.to_array())
    line(f"{key}_friction", friction.to_array())
    line(f"{key}_stretches", stretches.to_array())


def run(start, advance, key=None):
    state, steps = start, 0
    for count in (1, 50, 1000):
        state = advance(state, beads, loads, scenarios.gravity, scenarios.dt, count - steps)
        steps = count
        if key:
            export(f"{key}_{count}", state)
    return state


export("pile_0", state)
stepped = run(state, pile.advance, "pile")

numga_contacts = pile.contacts


def repaired_contacts(state, beads, dt):
    """`pile.contacts` with no stretch where nothing touches."""
    pushes, pressing, friction, stretches = numga_contacts(state, beads, dt)
    return pushes, pressing, friction, where(pressing > 0, stretches, 0)


# `advance` reads `contacts` from its module when it is traced: traced again, it steps with the repaired one.
pile.contacts = repaired_contacts


def repaired_advance(pile_state, beads, loads, gravity, dt, n_steps):
    """A function of its own, so that jax traces it anew and does not take `pile.advance`'s trace."""
    return pile.advance.__wrapped__(pile_state, beads, loads, gravity, dt, n_steps)


repaired = run(state, jax.jit(repaired_advance, static_argnames=("n_steps",)), "repaired")
pile.contacts = numga_contacts
# The beads' light below is read from the repaired pile, which the port reproduces.
state = repaired

# The beads' light, on the CPU: each bead's strongest contacts as `scenarios.bead_light` takes them, and at a few
# places of each bead the deviator the shader sums (its rim term left out) beside the principal difference of
# `core.disk_stress`.
n_strongest = 4
pushes, pressing, friction, _ = pile.contacts(state, beads, scenarios.dt)
strongest = np.asarray((-pressing).argsort(axis=-1))[:, :n_strongest]
rows = np.arange(len(radii))[:, None]
pushes, pressing, friction = pushes[rows, strongest], pressing[rows, strongest], friction[rows, strongest]
contacts = scenarios.lowered(-radii[:, None] * pushes.dual())
forces = scenarios.lowered((pressing * pushes + friction * (pile.quarter_turn >> pushes)) / scenarios.thickness)
line("light_contacts", readings(contacts))
line("light_forces", form_readings(forces))
real = gpu.real
reference = real.x.dual()
places = np.array([[0.05, -0.02], [0.3, 0.1], [-0.2, 0.5], [0.1, -0.6]])       # in radii, from each centre
offsets = (real.x.dual() * places[:, 0] + real.y.dual() * places[:, 1]) * radii[:, None]     # [n_beads, n_places]
toward = offsets[:, :, None] - contacts[:, None, :]                          # [n_beads, n_places, n_strongest]
distance = toward.antinorm()
radial = toward / distance
turn = radial * reference
deviator = ((-2 / np.pi) * (forces[:, None, :] & radial) / distance * turn * turn).sum(axis=-1)
line("light_deviator_norm", deviator.norm().to_array())
stress = core.disk_stress(offsets, radii[:, None], contacts[:, None, :], forces[:, None, :])
principal, _ = core.principal_stresses(stress)
line("light_principal_difference", (principal[..., 1] - principal[..., 0]).to_array())
# The rim's frozen stress at those places, as the shader writes it.
from_centre = offsets.antinorm()
outward_turn = (offsets / np.maximum(from_centre.to_array(), 1e-6)) * reference
rim = scenarios.edge_stress * (from_centre.to_array() / radii[:, None]) ** scenarios.edge_power * outward_turn * outward_turn
line("light_rimmed_norm", (deviator + rim).norm().to_array())
