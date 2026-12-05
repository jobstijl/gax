"""Export numga's `thermodynamics/snowflake` on a small dish as a fixture for the port
`thermodynamics_snowflake`.

numga's test of this example asserts one identity of the algebra and that a run draws, so
this is the port's check of its numbers against numga's. The dish is
`shapes.concentric_disk([0.3], 10)`, at the full dish's spacing of 0.03, whose triangles come
out of scipy's Delaunay: they are listed, and the port builds its operators on them. The
scenario's seed grows with the scenario's water over two strides of 20 steps; at each of the
three frames the edge's free energy, its slope, the push on the phase and the total entropy
are written beside the state.

Each line is `<key> <numbers…>`. Everything is a number read by a pairing, so that no blade
order or sign convention enters: a place by `x & vertex` and `y & vertex`, a parcel by
`v & parcel`, `i & parcel` and `h & parcel`; the areas, the dual areas, the energy, the slopes,
the drives and the entropies are the coefficients of the six-way join, with numga's sign.
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_snowflake.py > examples/numga/fixtures/numga_snowflake.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.thermodynamics.snowflake import core, scenarios  # noqa: E402
from examples.util import shapes  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/thermodynamics/snowflake, concentric_disk([0.3], 10), the scenario's seed and water, 2 strides of 20 steps")
print("# written by docs/research/experiments/numga_snowflake.py; the format is in its header")

mv = core.mv
radius, n_divisions, n_frames, stride = 0.3, 10, 3, 20
s = scenarios


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def by_quantities(parcels):
    return np.stack([number(plane & parcels) for plane in (mv.v, mv.i, mv.h)], axis=-1)


freezing = core.ice + s.latent_heat * core.heat
line("energy_freezing", number((mv.h - s.latent_heat * mv.i) & freezing))

topology, coordinates = shapes.concentric_disk(np.array([radius]), n_divisions)
vertices = (mv(core.Upright, coordinates) + mv.w).dual().field()
print("simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("places", np.stack([number(mv.x & vertices), number(mv.y & vertices)], axis=-1))
areas, gradients, dual_areas = core.triangles(topology, vertices)
line("areas", number(areas))
line("dual_areas", number(dual_areas))
gradient, spreading, conduction = core.operators(topology, areas, gradients)
edge = (s.crystal_axis, s.mean_width, s.anisotropy, s.regularization, s.well_height)
thermal = (s.latent_heat, s.melting_temperature, s.absolute_zero)

parcels, phase = s.seeded(vertices)
states = list(s.frozen(topology, vertices, parcels, phase, s.anisotropy, n_frames, stride))
for frame, (parcels, phase) in enumerate(states):
    line(f"parcels_{frame}", by_quantities(parcels))
    line(f"phase_{frame}", number(phase))
    line(f"edge_free_energy_{frame}", number(core.edge_free_energy(areas, dual_areas, gradient, spreading, *edge, phase)))
    line(f"edge_slope_{frame}", number(core.edge_slope(topology, areas, gradients, dual_areas, gradient, spreading, *edge, phase)))
    line(f"phase_drive_{frame}", number(core.phase_drive(topology, areas, gradients, dual_areas, gradient, spreading, *edge, *thermal, freezing, parcels, phase)))
    line(f"total_entropy_{frame}", number(core.total_entropy(areas, dual_areas, gradient, spreading, *edge, *thermal, parcels, phase)))
