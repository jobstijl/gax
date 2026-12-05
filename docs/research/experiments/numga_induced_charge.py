"""Export numga's `electromagnetism/induced_charge` on its test's scene (`conductor_scene(9, 2)`, one
substep) as a fixture for the port `electromagnetism_induced_charge`.

The grid is `Simplicial.grid((9, 9))`, which gax's `Topology::grid([9, 9])` numbers the same
way, so every line compares entry by entry. Each line is `<key> <numbers…>`; a value's
coefficients are on the full blades of its grade in the order of their masks over `x y t w`
(bivectors `xy xt yt xw yw tw`, trivectors `xyt xyw xtw ytw`), a batch row after row.
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_induced_charge.py > examples/numga/fixtures/numga_induced_charge.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.electromagnetism.induced_charge import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/electromagnetism/induced_charge, conductor_scene(9, 2), one substep")
print("# written by docs/research/experiments/numga_induced_charge.py; the format is in its header")


def full(value, grade):
    """The kernel on every blade of the grade (generators in the signature's order), zeros where
    the value's type has none."""
    masks = [int(m) for m in core.ga.subspace.k_vector(grade).canonical.masks]
    own = value.gatype.output_subspace
    kernel = np.asarray(value.kernel)
    out = np.zeros(kernel.shape[:-1] + (len(masks),))
    for i, (mask, sign) in enumerate(zip(own.masks, own.signs)):
        out[..., masks.index(int(mask))] = sign * kernel[..., i]
    return out


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


topology, vertices, fractions, memberships, boundary = scenarios.conductor_scene(9, 2)
print("simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("vertices", full(vertices, 3))
line("fractions", full(fractions, 0))
line("memberships", full(memberships, 0))
line("boundary", full(boundary, 0))
areas, dual_areas, corner_fields = core.triangle_geometry(topology, vertices)
line("areas", full(areas, 0))
line("dual_areas", full(dual_areas, 0))
line("corner_fields", full(corner_fields, 2))
# The response's images of the unit bivectors, in their order.
x, y, t, w = core.mv.x, core.mv.y, core.mv.t, core.mv.w
units = (x ^ y, x ^ t, y ^ t, x ^ w, y ^ w, t ^ w)
line("electric_response", np.stack([full(core.electric_response(unit), 2) for unit in units]))
states = list(core.relaxation_states(
    topology, vertices, fractions, boundary, scenarios.permittivity, scenarios.conductivities,
    scenarios.body_charges, scenarios.frame_step, 1))
for frame, (potential, charge, density, force) in enumerate(states):
    line(f"potential_{frame}", full(potential, 0))
    line(f"charge_{frame}", full(charge, 0))
    line(f"force_{frame}", full(force, 3))
