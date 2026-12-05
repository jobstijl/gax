"""Export numga's `thermodynamics/flame` on a small disc as a fixture for the port
`thermodynamics_flame`.

numga's test of this example asserts one identity of the algebra and that a run draws, so
this is the port's check of its numbers against numga's. The disc is
`shapes.concentric_disk([2.0], 6)`, whose triangles come out of scipy's Delaunay: they are
listed, and the port builds its operators on them. One smooth spark off the centre (no random
numbers) burns with the scenario's mixture over two strides of 40 steps.

Each line is `<key> <numbers…>`. Everything is a number read by a pairing, so that no blade
order or sign convention enters: a place by `x & vertex` and `y & vertex`, a gradient by its
pairings with the directions along x and y, a parcel by `v & parcel`, `f & parcel` and
`h & parcel`; the areas and the dual areas are the coefficients of the six-way join, with
numga's sign. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_flame.py > examples/numga/fixtures/numga_flame.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.thermodynamics.flame import core, scenarios  # noqa: E402
from examples.util import shapes  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/thermodynamics/flame, concentric_disk([2.0], 6), one smooth spark, 2 strides of 40 steps")
print("# written by docs/research/experiments/numga_flame.py; the format is in its header")

mv = core.mv
radius, n_rings, n_frames, n_stride = 2.0, 6, 3, 40
spark_place, spark_radius = np.array([0.3, 0.2]), 0.8


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def by_quantities(parcels):
    return np.stack([number(plane & parcels) for plane in (mv.v, mv.f, mv.h)], axis=-1)


line("energy_reaction", number(core.energy & core.reaction))
line("activation", [scenarios.activation])
line("prefactor", [scenarios.prefactor])

topology, coordinates = shapes.concentric_disk(np.array([radius]), n_rings)
vertices = (mv(core.Upright, coordinates) + mv.w).dual().field()
print("simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("places", np.stack([number(mv.x & vertices), number(mv.y & vertices)], axis=-1))
areas, gradients, dual_areas = core.triangles(topology, vertices)
line("areas", number(areas))
line("dual_areas", number(dual_areas))
# The gradients of the three corners, each face by the directions along x and y.
line("gradients", np.stack([number(gradients & mv.x.dual()), number(gradients & mv.y.dual())], axis=-1))

reaches = np.linalg.norm(coordinates - spark_place, axis=-1)
burnt_fraction = 0.5 * (1 - np.tanh((reaches - spark_radius) / scenarios.kernel_edge))
line("burnt_fraction", burnt_fraction)
burnt = mv.scalar(burnt_fraction[:, None]).field()
parcels = core.volume + core.heat * burnt + core.fuel * (1 - burnt)
frames = core.burning(topology, areas, gradients, dual_areas, 1 / scenarios.lewis, scenarios.prefactor,
                      scenarios.activation, scenarios.unburnt_temperature, parcels, scenarios.dt, n_frames, n_stride)
for frame, (parcels, reaction_rate) in enumerate(frames):
    line(f"parcels_{frame}", by_quantities(parcels))
    line(f"reaction_rate_{frame}", number(reaction_rate))
