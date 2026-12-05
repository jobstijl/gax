"""Export numga's `optics/lens_camera` blur outline as a fixture for the port `optics_lens_camera`:
the section of the wide still's image cone of the first scene point by the sensor, traced from
the chief ray's hit along eight directions of the sensor.

`core.cone_section` walks from `start` along each direction `d` to the cone, by a root of the
quadratic `a s^2 + 2 b s + c` of the cone's form along `start + d s`. Up to `35797de` the
coefficients were paired point first (`d & cone(d)`), and the root `(root - b) / a` was the
negative step: every sample lay on the far side of `start`, against its direction (the same
conic, sample `k` where the sample of the opposite direction belongs). Since the sweep they are
paired plane first (`cone(d) & d`), which in PGA3D negates all three, and the same expression is
the positive step: each sample lies along its direction. Exported are the directions, the step
numga takes and the other root, and the points of both, so that the port's test can show which
is which.

Each line is `<key> <numbers…>`; points are their coordinates `x y z`, directions the
displacement of a unit point by them. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_lens_camera.py > examples/numga/fixtures/numga_lens_camera.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.optics.lens_camera import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/optics/lens_camera, the wide still's blur outline of scene[0, 0, 0]")
print("# written by docs/research/experiments/numga_lens_camera.py; the format is in its header")

mv = core.mv
planes = stack((mv.x, mv.y, mv.z))
N_SAMPLES = 8


def coordinates(points):
    """The coordinates `[..., 3]` of points of any weight."""
    return ((planes & points[..., None]) / (mv.w & points[..., None])).to_array()


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


wide, _, _ = scenarios.still_exposures()
collineation, _, frame, cones, _, _ = wide
centre = (mv.xw * (scenarios.front_at / 2)).exp() >> core.origin
cone = cones[0, 0, 0]
start = (collineation(scenarios.scene[0, 0, 0]) & collineation(centre)) ^ (frame >> core.home)
line("start", coordinates(start))
line("section", coordinates(core.cone_section(cone, start, frame, N_SAMPLES)))

# The same walk written out, with both roots.
angles = np.linspace(0.0, 2 * np.pi, N_SAMPLES, endpoint=False)
directions = frame >> ((mv.yz * (-angles / 2)).exp() >> mv.y.dual())
a = cone(directions) & directions
b = cone(start) & directions
c = cone(start) & start
root = (b * b - a * c).clip(0.0, np.inf).square_root()
unit_start = start / (mv.w & start)
# Where a unit point moves by each direction: the direction as a displacement.
line("directions", coordinates(unit_start + directions) - coordinates(unit_start))
weight = (mv.w & start).to_array()
# The steps as lengths along the directions from the unit point at `start`.
line("numga_steps", ((root - b) / a).to_array() / weight)
line("other_steps", ((-root - b) / a).to_array() / weight)
line("other_section", coordinates(start + directions * ((-root - b) / a)))
