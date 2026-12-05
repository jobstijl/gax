"""Export numga's `thermodynamics/paramagnetic_salt` as a fixture for the port
`thermodynamics_paramagnetic_salt`.

numga's test of this example asserts that two frames draw, and its `main` asserts ten facts of
the full run, so this is the port's check of its numbers against numga's: the equation of
state with numga's hand-written potentials and stiffness (the port differentiates the energy),
the ideal cycle's corners, a slab of 5 by 4 vertices with its dual areas, its conduction of a
probe and the states of the whole cycle at the ends of its six phases, and the full slab's
entropy, temperature range and applied field at every frame. A grid's numbering and triangles
are numga's in the port, so everything compares entry by entry.

Each line is `<key> <numbers…>`. Everything is a number read by a pairing, so that no blade
order or sign convention enters: a state by `magnet_plane & state` and `s & state`, a
potential by `potential & spin` and `potential & entropy`, the stiffness by its four pairings
`unit & stiffness(unit)` over spin and entropy; the conduction's heat is the coefficient of
the five-way join, with numga's sign. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_paramagnetic_salt.py > examples/numga/fixtures/numga_paramagnetic_salt.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.thermodynamics.paramagnetic_salt import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/thermodynamics/paramagnetic_salt, the equation of state, the ideal cycle, a 5 by 4 slab and the full slab's run")
print("# written by docs/research/experiments/numga_paramagnetic_salt.py; the format is in its header")

mv = core.mv
s = scenarios
salt = (s.moment, s.heat_capacity, s.reference)
n_along, n_across = 5, 4


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def state_numbers(states):
    return np.stack([number(core.magnet_plane & states), number(mv.s & states)], axis=-1)


def potential_numbers(potentials):
    return np.stack([number(potentials & core.spin), number(potentials & core.entropy)], axis=-1)


# The equation of state: states, potentials, and the stiffness's four pairings.
eos_states, eos_potentials = s.equation_of_state()
line("eos_states", state_numbers(eos_states))
line("eos_potentials", potential_numbers(eos_potentials))
eos_stiffness = core.stiffness(eos_states, *salt)
units = (core.spin, core.entropy)
line("eos_stiffness", np.stack([number(eos_stiffness(a) & b) for a in units for b in units], axis=-1))

# The ideal cycle.
cycle_entropies, cycle_temperatures = s.corners()
line("corner_entropies", number(cycle_entropies))
line("corner_fields", number(s.corner_fields() & core.spin))

# A small slab: its places and triangles, dual areas, and conduction of a probe.
topology, vertices, dual_areas, lattice_conduction, coordinates = s.crystal(n_along, n_across)
print("simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("places", coordinates)
line("dual_areas", number(dual_areas))
probe = 1 + 0.3 * coordinates[:, 0] - 0.2 * coordinates[:, 1] ** 2 + 0.1 * coordinates[:, 0] * coordinates[:, 1]
line("probe", probe)
line("conduction_of_probe", number(lattice_conduction(mv.scalar(probe[:, None]).field())))

# The schedule (it does not depend on the slab but for the links).
from_corners, to_corners, phase_progress, conductances, durations, steps_per_frame = s.timeline(coordinates)
line("phase_progress", phase_progress)
line("durations", durations)
line("links_bath", conductances[0])
line("links_load", conductances[-150])

# The small slab's cycle, at the ends of the phases.
phase_ends = [0, *np.cumsum(s.n_phase_frames)]
_, _, _, frames = s.refrigerator(n_along, n_across)
for index, (states, potentials, field, links, *_) in enumerate(frames):
    if index in phase_ends:
        k = phase_ends.index(index)
        line(f"states_{k}", state_numbers(states))
        line(f"potentials_{k}", potential_numbers(potentials))

# The full slab's run: at each frame its entropy, its coldest and warmest vertex, the field.
topology, vertices, dual_areas, _, _ = s.crystal()
line("full_dual_area", number(dual_areas.sites.sum()))
_, _, _, frames = s.refrigerator()
rows = []
for states, potentials, field, links, *_ in frames:
    temperatures = number(potentials & core.entropy)
    rows.append([float(number((dual_areas * (mv.s & states)).sites.sum())), temperatures.min(), temperatures.max(),
                 float(number(field & core.spin))])
line("full_frames", np.array(rows))
