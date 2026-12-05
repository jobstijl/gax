"""Export numga's `electromagnetism/josephson` on its test's coarse scenes as a fixture for the
port `electromagnetism_josephson`.

The meshes are `Simplicial.grid((n_rows, n_columns))`, which gax's `Topology::grid` numbers the
same way, so every line compares entry by entry. Each line is `<key> <numbers…>`. Everything is
a number read by a pairing or an inner product, so that no blade order or sign convention
enters: a point by the readings `x y t a b` (`reading & point`), a phase direction by
`a | phase` and `b | phase`, a rate or a tunnelling current by `rate & ab.dual()` (as numga's
renderer reads it), a gradient by the steps along `x` and `y` (`gradient & step`).
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_josephson.py > examples/numga/fixtures/numga_josephson.txt
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.electromagnetism.josephson import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/electromagnetism/josephson, its test's coarse scenes")
print("# written by docs/research/experiments/numga_josephson.py; the format is in its header")

mv = core.mv
readings = (mv.x, mv.y, mv.t, mv.a, mv.b)
current_dual = mv.ab.dual()


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def by_readings(point):
    return np.stack([number(reading & point) for reading in readings], axis=-1)


def phase(direction):
    return np.stack([number(mv.a | direction), number(mv.b | direction)], axis=-1)


def rate(turning):
    return number(turning & current_dual)


def slope(gradient):
    return np.stack([number(gradient & core.x_step), number(gradient & core.y_step)], axis=-1)


# The named elements, the duality map on each reading, and the rotors on the steps.
line("x_step", by_readings(core.x_step))
line("y_step", by_readings(core.y_step))
line("time_step", by_readings(core.time_step))
line("supercurrent", np.stack([by_readings(core.supercurrent(reading)) for reading in readings]))
line("unit_rate", rate(mv.ab))
boost = (mv.xt * (-0.3)).exp()
line("boosted", np.stack([by_readings(boost >> core.x_step), by_readings(boost >> core.time_step)]))
tilt = (mv.xy * 0.175).exp()
line("tilted", np.stack([by_readings(tilt >> core.x_step), by_readings(tilt >> core.y_step)]))
turn = (mv.ab * (-0.35)).exp()
turned = turn >> mv.a
line("turned", phase(turned))
line("turning", rate(mv.a ^ turned))
line("strength", number((mv.x * 2 ^ turned).scalar_norm_squared()))
line("distance", number((core.x_step * 3 + core.y_step * 4).antinorm()))
# A straight fluxon's phase at three events, for two rapidities and both senses.
events = core.x_step * np.array([-1.5, 0.25, 2.0]) + core.y_step * 0.3 + core.time_step * np.array([0.0, 0.7, -0.4])
for name, rapidity, sense in (("fluxon_rest", 0.0, 1.0), ("fluxon_fast", 0.6, 1.0), ("antifluxon", -0.6, -1.0)):
    line(name, phase(core.fluxon_turn(events, rapidity, sense) >> mv.a))

# The narrow strip of 41 by 3 vertices: its triangles, their areas and gradients, the tension.
n_columns = 41
topology, coordinates = scenarios.junction_grid(n_columns, scenarios.n_strip_rows, scenarios.strip_length, scenarios.strip_height)
vertices = (core.x_step * coordinates[:, 0] + core.y_step * coordinates[:, 1]).field()
areas, gradients = core.simplex_gradients(topology, vertices)
tension = core.tension_operator(topology, areas, gradients)
print("strip_simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("strip_vertices", by_readings(vertices))
line("strip_areas", number(areas))
line("strip_gradients", slope(gradients))
V = topology.n_elements[0]
probe = mv.scalar(((np.arange(V) * 37 % 11) / 11 - 0.5)[:, None]).field()
line("strip_tension_of_probe", number(tension * probe))

# The pendulum collision: the pivots, and the pendula at the first four frames (45 steps).
pivots, stream = scenarios.pendulum_collision(n_columns)
line("pendulum_pivots", by_readings(pivots))
line("pendula", np.stack([phase(frame) for frame in itertools.islice(stream, 4)]))

# The contraction: the speeds, and the squared field strengths at the start and after 1 and 20 steps.
speeds, initial, final = scenarios.lorentz_contraction(n_columns, 1)
line("contraction_speeds", speeds)
line("contraction_initial", number(initial))
line("contraction_after_1", number(final))
line("contraction_after_20", number(scenarios.lorentz_contraction(n_columns, 20)[2]))

# The collapsing ring on 9 by 9 vertices: the areas and the tunnelling current of four frames.
topology, vertices, stream = scenarios.collapsing_ring(9)
line("ring_areas", number(core.simplex_gradients(topology, vertices)[0]))
line("ring_currents", np.stack([rate(frame) for frame in itertools.islice(stream, 4)]))

# The reflection on 9 by 5 vertices: the mesh and the tunnelling current of four frames.
topology, vertices, stream = scenarios.edge_reflection(9, 5)
print("wide_simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("wide_vertices", by_readings(vertices))
line("wide_currents", np.stack([rate(frame) for frame in itertools.islice(stream, 4)]))
