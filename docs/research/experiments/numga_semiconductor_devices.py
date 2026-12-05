"""Export numga's `thermodynamics/semiconductor_devices` as a fixture for the port
`thermodynamics_semiconductor_devices`.

numga's tests of this example assert the signs of the diode's entropy production and that a
frame of each device draws, and its `main` asserts six facts of the full runs, so this is the
port's check of its numbers against numga's: the diode's bar, its forming, its dark and lit
sweeps with their terminal readings and entropy production; the MOSFET's section, schedule,
terminal readings and a few states; the solar cell's period, its lighting sweep and the power
of each finger spacing. The bar is a chain and the sections are grids, numbered in the port as
in numga, so everything compares entry by entry. To keep the file small a grid is given by its
columns and rows (and its first 40 places), the planar devices by one or two states, and the
hole flow by its first 200 triangles.

Each line is `<key> <numbers…>`. A potential is read by its pairings with `time` and the two
carrier counts (`n.dual()`, `p.dual()`): the electric potential and the two chemical
potentials. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_semiconductor_devices.py > examples/numga/fixtures/numga_semiconductor_devices.txt
"""
import os
import sys
import time as clock

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.thermodynamics.semiconductor_devices import scenarios as s  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/thermodynamics/semiconductor_devices, the diode, the MOSFET and the solar cell of the scenario")
print("# written by docs/research/experiments/numga_semiconductor_devices.py; the format is in its header")

diode, planar = s.diode, s.planar
started = clock.time()


def lap(name):
    global started
    print(f"{name}: {clock.time() - started:.2f} s", file=sys.stderr)
    started = clock.time()


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def whole(key, values):
    print(key, *[int(v) for v in np.asarray(values).reshape(-1)])


def readings(core, potentials):
    return np.stack([number(potentials & core.time), number(potentials & core.counts[0]),
                     number(potentials & core.counts[1])], axis=-1)


def terminals(terminal_of, states):
    return np.array([[float(number(reading)) for reading in terminal_of(potentials=state)] for state in states])


# --- the diode ---
mv = diode.mv
line("diode_units", [float(number(mv.t & diode.time)), float(number(mv.n & diode.counts[0])),
                     float(number(mv.p & diode.counts[1])), float(number(mv.q & diode.heat)),
                     float(number(mv.l & diode.light))])
topology, vertices, dopants, ends, slab, wired_contacts = s.junction()
V, E = topology.n_elements
line("diode_places", number(mv.x & vertices))
line("diode_dopants", number(mv.t & dopants))
volumes, gradient = diode.simplex_maps(topology, vertices, s.Spatial)
_, semiconductor = s.silicon(topology)
line("diode_volumes", number(volumes))
line("diode_slab", readings(diode, slab))
line("diode_wired", readings(diode, wired_contacts))
terminal_of = lambda potentials: diode.terminal_readings(  # noqa: E731
    topology, volumes, gradient, semiconductor, ends[:1], ends[1:], potentials, s.intrinsic, s.mobilities)
forming = list(s.junction_formation(topology, vertices, dopants, ends, slab, wired_contacts))
for frame in (1, 2, 50, 100):
    line(f"diode_forming_{frame}", readings(diode, forming[frame]))
line("diode_bands_100", np.stack([number(band) for band in diode.band_energies(forming[100], s.gap)], axis=-1))
biases = s.bias_sweep()
line("diode_biases", biases)
dark = list(s.biased_states(topology, vertices, dopants, ends, wired_contacts, forming[-1], biases,
                            np.zeros(s.n_sweep_frames)))
line("diode_dark_terminals", terminals(terminal_of, dark))
for frame in (1, 50, 100):
    line(f"diode_dark_{frame}", readings(diode, dark[frame]))
lit_biases, shares = s.lit_bias_sweep()
line("diode_lit_biases", lit_biases)
line("diode_lit_shares", shares)
lit = list(s.biased_states(topology, vertices, dopants, ends, wired_contacts, dark[-1], lit_biases,
                           s.generation_rate * shares))
line("diode_lit_terminals", terminals(terminal_of, lit))
line(f"diode_lit_{len(lit) - 1}", readings(diode, lit[-1]))
zero_field = mv.scalar(np.zeros((V, 1))).field()
transport_s, recomb_s, _ = diode.entropy_production(
    topology, volumes, gradient, semiconductor, dark[len(dark) // 2], zero_field, s.intrinsic, s.mobilities,
    s.rate_constant, s.gap, s.sun)
line("diode_transport_entropy", number(transport_s))
line("diode_recombination_entropy", number(recomb_s))
lit_field = s.generation_rate * mv.scalar(np.ones((V, 1))).field()
_, _, absorb_s = diode.entropy_production(
    topology, volumes, gradient, semiconductor, lit[-1], lit_field, s.intrinsic, s.mobilities, s.rate_constant,
    s.gap, s.sun)
line("diode_absorption_entropy", number(absorb_s))
lap("diode")

# --- the MOSFET ---
mv = planar.mv
topology, coordinates, oxide, doping, contacts = s.section()
whole("mosfet_shape", [len(np.unique(coordinates[:, 1])), len(np.unique(coordinates[:, 0]))])
whole("mosfet_simplices", topology.elements[2])
line("mosfet_columns", np.unique(coordinates[:, 0]))
line("mosfet_rows", np.unique(coordinates[:, 1]))
line("mosfet_first_places", coordinates[:40])
whole("mosfet_oxide", oxide)
line("mosfet_doping", doping)
whole("mosfet_contact_sizes", [len(contact) for contact in contacts])
whole("mosfet_contacts", np.concatenate(contacts))
topology, vertices, permittivities, semiconductor, dopants, neutral, contacts = s.transistor()
line("mosfet_neutral", readings(planar, neutral))
gates, drains, curves = s.gate_drain_schedule()
line("mosfet_gates", gates)
line("mosfet_drains", drains)
whole("mosfet_curves", curves)
areas, gradient = planar.simplex_maps(topology, vertices, s.Upright)
line("mosfet_areas", number(areas))
source, drain, _, _ = contacts
terminal_of = lambda potentials: planar.terminal_readings(  # noqa: E731
    topology, areas, gradient, semiconductor, drain, source, potentials, s.intrinsic, s.mobilities)
states = list(s.transistor_states(topology, vertices, permittivities, semiconductor, dopants, neutral, contacts,
                                  gates, drains))
line("mosfet_terminals", terminals(terminal_of, states))
for frame in (29, len(states) - 1):
    line(f"mosfet_state_{frame}", readings(planar, states[frame]))
lap("mosfet")

# --- the solar cell ---
spacing = s.finger_spacings[0]
line("solar_spacings", s.finger_spacings)
topology, coordinates, doping, shadow_mask, contacts = s.period_grid(spacing)
whole("solar_shape", [len(np.unique(coordinates[:, 1])), len(np.unique(coordinates[:, 0]))])
line("solar_columns", np.unique(coordinates[:, 0]))
line("solar_rows", np.unique(coordinates[:, 1]))
line("solar_first_places", coordinates[:40])
line("solar_doping_rows", doping.reshape(len(np.unique(coordinates[:, 1])), -1)[:, 0])
whole("solar_contact_sizes", [len(contact) for contact in contacts])
whole("solar_contacts", np.concatenate(contacts))
topology, vertices, dopants, neutral, contacts, generation = s.solar_period(spacing)
V, E, F = topology.n_elements
line("solar_generation", number(generation))
biases, shares = s.lighting_biases()
line("solar_biases", biases)
line("solar_shares", shares)
bias_extensor = mv.scalar(biases[:, None])
areas, gradient = planar.simplex_maps(topology, vertices, s.Upright)
lit_states = list(s.solar_steady(topology, dopants, neutral, contacts, areas, gradient, neutral, bias_extensor,
                                 shares * generation))
line("solar_terminals", np.array([[float(number(r)) for r in s.cell_terminal(topology, contacts, areas, gradient, state)]
                                  for state in lit_states]))
line("solar_state_12", readings(planar, lit_states[12]))
all_silicon = mv.scalar(np.ones((F, 1))).field()
holes = planar.carrier_flows(topology, gradient, all_silicon, lit_states[12], s.intrinsic, s.mobilities)[1]
line("solar_hole_flow_12", np.stack([number(mv.x & holes), number(mv.y & holes)], axis=-1)[:200])
powers = np.array([float(number(s.solar_power(topology, contacts, areas, gradient, spacing, state)))
                   for state in lit_states])
line("solar_powers", powers)
from numga import stack  # noqa: E402
best, best_bias = s.power_peak(bias_extensor, stack([s.solar_power(topology, contacts, areas, gradient, spacing, state)
                                                    for state in lit_states]))
whole("solar_best", [best])
line("solar_best_bias", number(best_bias))
lap("solar lighting")
spacing_states = list(s.finger_sweep(topology, dopants, neutral, contacts, generation, lit_states[best], best_bias,
                                     s.finger_spacings))
spacing_powers = []
for finger_spacing, (current_vertices, potentials) in zip(s.finger_spacings, spacing_states):
    current_areas, current_gradient = planar.simplex_maps(topology, current_vertices, s.Upright)
    spacing_powers.append(float(number(s.solar_power(topology, contacts, current_areas, current_gradient,
                                                     finger_spacing, potentials))))
line("solar_spacing_powers", spacing_powers)
lap("solar spacing")
