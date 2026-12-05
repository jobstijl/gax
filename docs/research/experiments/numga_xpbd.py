"""Export numga's `mechanics/xpbd` swing (ten links released from a horizontal arc) as a
fixture for the port `mechanics_xpbd`: where the swing carries the bodies' centres, and how
far its joints open.

Each line is `<key> <numbers…>`. A point is read by the planes (`plane & point` for `x y z w`),
so that no blade order or sign convention enters. `centres_<step>` has the centres of the
eleven bodies (the pin first) after that many steps; `largest_separations` has the largest
joint separation at every step, the start included. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_xpbd.py > examples/numga/fixtures/numga_xpbd.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import NumpyContext, stack  # noqa: E402
from examples.mechanics.xpbd import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/mechanics/xpbd, the swinging chain of scenarios.main")
print("# written by docs/research/experiments/numga_xpbd.py; the format is in its header")

context = NumpyContext(core.ga)
mv = context.multivector
origin = mv.w.dual()


def number(value):
    """The one coefficient of a scalar-valued result."""
    return np.asarray(value.kernel)[..., 0]


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def points(point):
    return np.stack([number(plane & point) for plane in (mv.x, mv.y, mv.z, mv.w)], axis=-1)


motors, rates, first_moments, inertias, inverse_inertias, gravity, partitions = scenarios.curved_chain(
    context, scenarios.n_links, scenarios.spacing, scenarios.semi_axes, scenarios.curl,
    scenarios.gravity_acceleration)
history = stack(list(core.swing_motors(
    motors, rates, first_moments, inertias, inverse_inertias, gravity, scenarios.compliance,
    scenarios.damping, partitions, scenarios.n_steps, scenarios.n_substeps, scenarios.dt)))

line("n_steps", [scenarios.n_steps])
for step in (1, 75, 150):
    line(f"centres_{step}", points(history[step] >> origin))
separations = number(core.joint_separations(history, partitions))
line("largest_separations", separations.max(axis=-1))
