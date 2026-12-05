"""Export numga's `fluids/saltfingers` on a tank of 5 by 4 vertices as a fixture for the port
`fluids_saltfingers`.

numga pairs its closed strip with the opened one by the index of the triangle, which gives the
triangles of the seam another triangle's geometry (`numga_convection.py` has the account and
the numbers; `plumbing.tank` is convection's `layer`). The port pairs the corners by position,
so this fixture runs numga's own `core.tank_operators` and `core.fingering` on that pair,
`paired` below, and compares entry by entry. What numga's own pair gives is under `numga_seam`:
the diffusion of the height on the free vertices, which is zero for the paired strips.

Each line is `<key> <numbers…>`. Everything is a number read by a pairing, so that no blade
order or sign convention enters: a point by the readings `x y w v m s n` (`reading & point`).
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_saltfingers.py > examples/numga/fixtures/numga_saltfingers.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga.topology import Simplicial  # noqa: E402
from examples.fluids.saltfingers import core, plumbing, scenarios  # noqa: E402

N_ALONG, N_ACROSS, N_STEPS, N_STRIDE = 5, 4, 4, 2

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/fluids/saltfingers, tank({N_ALONG}, {N_ACROSS}), the closed strip paired with the opened one by position")
print("# written by docs/research/experiments/numga_saltfingers.py; the format is in its header")

mv = core.mv
readings = (mv.x, mv.y, mv.w, mv.v, mv.m, mv.s, mv.n)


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


closed, opened, closing, opening, places = plumbing.tank(N_ALONG, N_ACROSS, scenarios.period)
V = closed.n_elements[0]
paired = Simplicial(V, np.asarray(opened.elements[2]) % V)
vertices = (mv(core.Upright, places) + mv.w).dual().field()
line("vertices", by_readings(vertices))
for name, unit in (("volume", core.volume), ("mass", core.mass), ("entropy", core.entropy), ("salt", core.salt)):
    line(name, by_readings(unit))
line("unread_joined", number(core.origin & core.length & core.height & core.unread))

operators = core.tank_operators(paired, opened, vertices, scenarios.density, scenarios.prandtl, scenarios.salt_diffusivity)
line("dual_areas", number(operators.dual_areas))
line("kinetic", dense(operators.kinetic))
line("viscous", dense(operators.viscous))
line("conduction", dense(operators.conduction))
line("diffusion", dense(operators.diffusion))
# A stream function, a temperature and a salinity that are no special case, to read the outflow
# of whole parcels in its seven readings.
index = np.arange(V)
stream = mv.scalar(np.sin(1.0 + index)[:, None]).field()
warmth = operators.corner_mean * mv.scalar(np.cos(0.5 * index)[:, None]).field()
saltiness = operators.corner_mean * mv.scalar(np.sin(0.7 * index)[:, None]).field()
parcels = (core.volume + (scenarios.density - scenarios.expansion * warmth + scenarios.expansion / scenarios.ratio * saltiness) * core.mass
           + warmth * core.entropy + saltiness * core.salt)
line("parcels", by_readings(parcels))
line("cell_outflow", by_readings(operators.cell_outflow(operators.stream_velocity(stream) & parcels)))

heights = closing * (mv.y & vertices)
interior = paired.reading(paired.interior[0], 0)
profile = ((heights - 0.5) / scenarios.thickness).tanh()
temperature = profile / 2
salinity = profile / 2 + scenarios.disturbance * (1 - profile.squared()) * mv.scalar(np.cos(3.0 * index)[:, None]).field()
states = core.fingering(
    operators, interior, scenarios.density, scenarios.expansion, scenarios.expansion / scenarios.ratio,
    scenarios.rayleigh * scenarios.prandtl / scenarios.expansion, temperature, salinity, scenarios.dt, N_STEPS, N_STRIDE)
for frame, (stream, temperature, salinity) in enumerate(states):
    line(f"stream_{frame}", number(stream))
    line(f"temperature_{frame}", number(temperature))
    line(f"salinity_{frame}", number(salinity))

# numga's own pair: the diffusion of the height on the free vertices, zero for the paired strips.
line("paired_seam", number(interior * (operators.diffusion * heights)))
upstream = core.tank_operators(closed, opened, vertices, scenarios.density, scenarios.prandtl, scenarios.salt_diffusivity)
line("numga_seam", number(interior * (upstream.diffusion * heights)))
