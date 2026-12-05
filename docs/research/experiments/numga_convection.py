"""Export numga's `fluids/convection` on a layer of 5 by 4 vertices as a fixture for the port
`fluids_convection`, and the seam defect of its strip pair in numbers.

numga pairs the closed strip (`loops × chains`) with the opened one (`chains × chains`) by the
index of the triangle. `Simplicial.product` sorts each edge of the base, so the loop's last edge
`[n − 1, 0]` is swept as `[0, n − 1]` and its quads are cut along the other diagonal than the
opened strip's last column: the `2 (m − 1)` triangles of the seam have other corners in the two
strips, and numga's `forms` puts the opened triangle's geometry on the closed triangle's
vertices. The port pairs the corners by position (the closed strip is the opened one's
triangles, each corner read around the loop), so this fixture runs numga's own `core.forms`
and `core.convecting` on that pair, `paired` below, and compares entry by entry. What numga's
own pair gives is under the keys `numga_…`: the conduction of the linear profile on the free
vertices, which is zero for the paired strips, and numga's closed triangles.

Each line is `<key> <numbers…>`. Everything is a number read by a pairing, so that no blade
order or sign convention enters: a point by the readings `x y w v m s` (`reading & point`), a
gradient by its pairings with the directions along `x` and `y`. A batch of three corners comes
corner after corner. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_convection.py > examples/numga/fixtures/numga_convection.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga.topology import Simplicial  # noqa: E402
from examples.fluids.convection import core, scenarios  # noqa: E402

N_ALONG, N_ACROSS, N_STEPS, N_STRIDE = 5, 4, 4, 2

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/fluids/convection, layer({N_ALONG}, {N_ACROSS}), the closed strip paired with the opened one by position")
print("# written by docs/research/experiments/numga_convection.py; the format is in its header")

mv = core.mv
readings = (mv.x, mv.y, mv.w, mv.v, mv.m, mv.s)


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def by_readings(points):
    return np.stack([number(reading & points) for reading in readings], axis=-1)


def dense(operator):
    """A scalar vertex operator as a matrix, row after row."""
    matrix = np.zeros(operator.shape)
    np.add.at(matrix, (operator.rows, operator.columns), number(operator.cells))
    return matrix


closed, opened, closing, opening, places = scenarios.layer(N_ALONG, N_ACROSS, scenarios.period)
V = closed.n_elements[0]
paired = Simplicial(V, np.asarray(opened.elements[2]) % V)
print("opened", *[int(v) for v in np.asarray(opened.elements[2]).reshape(-1)])
print("numga_closed", *[int(v) for v in np.asarray(closed.elements[2]).reshape(-1)])
print("interior", *[int(v) for v in np.asarray(paired.interior[0])])
vertices = (mv(core.Upright, places) + mv.w).dual().field()
line("vertices", by_readings(vertices))
for name, unit in (("volume", core.volume), ("mass", core.mass), ("entropy", core.entropy)):
    line(name, by_readings(unit))
line("unread_joined", number(core.origin & core.length & core.height & (core.volume & core.mass & core.entropy)))

liquid = core.forms(paired, opened, vertices, scenarios.density, scenarios.prandtl)
line("dual_areas", number(liquid.dual_areas))
line("flows", by_readings(liquid.flows))
line("kinetic", dense(liquid.kinetic))
line("viscous", dense(liquid.viscous))
line("conduction", dense(liquid.conduction))
# A stream function and a temperature that are no special case, to read the two maps.
index = np.arange(V)
stream = mv.scalar(np.sin(1.0 + index)[:, None]).field()
warmth = liquid.corner_mean * mv.scalar(np.cos(0.5 * index)[:, None]).field()
velocity = liquid.stream_velocity(stream)
line("stream_velocity", by_readings(velocity))
line("cell_outflow", by_readings(liquid.cell_outflow(velocity & (warmth * core.entropy))))

heights = closing * (mv.y & vertices)
interior = paired.reading(paired.interior[0], 0)
temperature = 0.5 - heights + scenarios.disturbance * heights * (1 - heights) * mv.scalar(np.cos(3.0 * index)[:, None]).field()
gravity = np.array(scenarios.rayleigh * scenarios.prandtl / scenarios.expansion)
states = core.convecting(
    liquid, interior, closing * vertices, scenarios.density, scenarios.expansion, gravity,
    scenarios.reference_temperature, scenarios.heat_capacity, temperature, scenarios.dt, N_STEPS, N_STRIDE)
for frame, (stream, temperature, budget) in zip(range(N_STEPS // N_STRIDE + 1), states):
    line(f"stream_{frame}", number(stream))
    line(f"temperature_{frame}", number(temperature))
    line(f"budget_{frame}", [number(part) for part in budget])

# numga's own pair: the linear profile's conduction on the free vertices, zero for the paired strips.
profile = 0.5 - heights
line("paired_seam", number(interior * (liquid.conduction * profile)))
upstream = core.forms(closed, opened, vertices, scenarios.density, scenarios.prandtl)
line("numga_seam", number(interior * (upstream.conduction * profile)))
