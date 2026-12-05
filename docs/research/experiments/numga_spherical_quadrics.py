"""Export numga's `quadrics/spherical_quadrics` scene as a fixture for the port
`quadrics_spherical_quadrics`: the oval's points at a few of its 200 azimuths, the foci, the
semi-major arc, and the product of the sines of the foci's distances to the tangent circles.

Each line is `<key> <numbers…>`. Points are read by the planes `x`, `y` and `z` (`mv.x & p` …),
the coordinates of the vectors whose duals they are. `oval` holds a row per index of `indices`.
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_spherical_quadrics.py > examples/numga/fixtures/numga_spherical_quadrics.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.quadrics.spherical_quadrics import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/quadrics/spherical_quadrics, the conic's scene")
print("# written by docs/research/experiments/numga_spherical_quadrics.py; the format is in its header")

mv = core.mv
planes = stack((mv.x, mv.y, mv.z))
INDICES = [0, 25, 50, 77, 120, 199]


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def read(points):
    """The readings `[..., 3]` of points by the planes `x`, `y` and `z`."""
    return (planes & points[..., None]).to_array()


oval_points, foci, sample_point, semi_major, tangents, conic, dual = scenarios.spherical_conic_scene()
line("indices", INDICES)
line("oval", read(oval_points[INDICES]))
line("foci", read(foci))
line("sample", read(sample_point))
line("semi_major", semi_major.to_array())
dual_product = (tangents[:, None] & foci).abs().cumprod(axis=-1)[:, -1]
line("dual_product", dual_product.mean().to_array())
