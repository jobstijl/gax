"""Export numga's `fluids/sphere_vortices` on its leapfrogging pairs as a fixture for the port
`fluids_sphere_vortices`: the two time steps, and the midpoint step in the two readings of
"the flow at the middle of the step".

A vortex is one bivector weighted by its circulation. numga's `core.midpoint_step` takes the
flow of the plain averages `(vortices + successors) / 2`, whose sizes are the circulations
times `cos(theta / 2)` (theta: the angle a vortex turns in the step), so the vortices induce a
little less than their circulation during the step. The port takes the flow of vortices of
full circulation at the middles: `renormalized_step` below, which is numga's step with the
averages scaled back to the vortices' own sizes (what numga itself did up to `35797de`, where
the circulations were kept beside unit bivectors). Both are exported, with the pairs' rotors.

Each line is `<key> <numbers…>`: the four vortices after that many steps, each by the three
readings `x y z` of its dual, the point of the sphere it stands for scaled by its circulation
(`reading | vortex.dual()`), so that no blade order enters. `NUMGA_CLONE` names a clone of
numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_sphere_vortices.py > examples/numga/fixtures/numga_sphere_vortices.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.fluids.sphere_vortices import core, scenarios  # noqa: E402

COUNTS = (1, 10, 100)

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/fluids/sphere_vortices, the leapfrogging pairs (core {scenarios.pair_core}, dt {scenarios.dt}, {scenarios.n_sweeps} sweeps)")
print("# written by docs/research/experiments/numga_sphere_vortices.py; the format is in its header")

mv = core.mv
readings = (mv.x, mv.y, mv.z)


def line(key, vortices):
    points = vortices.dual()
    rows = np.stack([np.asarray((reading | points).kernel)[..., 0] for reading in readings], axis=-1)
    print(key, *[repr(float(v)) for v in rows.reshape(-1)])


def renormalized_step(vortices, core_radius, dt, n_sweeps):
    """`core.midpoint_step` with every middle scaled back to its vortex's circulation."""
    successors = vortices
    for _ in range(n_sweeps):
        middles = ((vortices + successors) / 2).normalized() * vortices.norm()
        rotors = (core.flow(middles, core_radius) * (-dt / 2)).exp()
        successors = rotors >> vortices
    return successors


def export(key, step):
    vortices = scenarios.leapfrogs()
    for count in range(1, max(COUNTS) + 1):
        vortices = step(vortices)
        if count in COUNTS:
            line(f"{key}_{count}", vortices)


line("start", scenarios.leapfrogs())
partners = scenarios.schedule(len(scenarios.leapfrog_angles))
export("pairs", lambda v: core.pair_step(v, partners, scenarios.pair_core, scenarios.dt))
export("midpoint", lambda v: core.midpoint_step(v, scenarios.pair_core, scenarios.dt, scenarios.n_sweeps))
export("renormalized", lambda v: renormalized_step(v, scenarios.pair_core, scenarios.dt, scenarios.n_sweeps))
