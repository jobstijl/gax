"""Export numga's stock shapes (`examples/util/shapes.py`) as fixtures for the ports' shapes
(`examples/numga/src/shapes.rs`): `box`, `disk`, `torus`, `flat_torus`, `sphere`, `ball`.

Each line is `<case> <key> <numbers…>`: `simplices` (the top simplices, row after row),
`coordinates` (the vertices, `x y` or `x y z` each), and for the flat torus `steps` (the
unwrapped step along each edge) and `periods` (the two lattice periods). `sphere_0` is the
icosahedron numga's `polytope((3, 5))` gets from Qhull, which the port lists as a constant.
`shapes` is read from a clone of numga, named by `NUMGA_CLONE`:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_shapes.py > examples/numga/fixtures/numga_shapes.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.util import shapes  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/util/shapes.py")
print("# written by docs/research/experiments/numga_shapes.py; the format is in its header")


def line(case, key, values, integers=False):
    values = np.asarray(values).reshape(-1)
    print(case, key, *[int(v) if integers else repr(float(v)) for v in values])


def export(case, topology, coordinates):
    line(case, "simplices", topology.elements[-1], integers=True)
    line(case, "coordinates", coordinates)


# Boxes of triangles and of tetrahedra; a decreasing axis turns the grid's simplices over,
# and `box` winds them positively again.
export("box_3_4", *shapes.box([np.linspace(0, 1.5, 3), np.linspace(-1, 1, 4)]))
export("box_3_4_turned", *shapes.box([np.array([0, 1, 2.5]), np.array([1.0, 0.5, -0.25, -2])]))
export("box_2_3_3", *shapes.box([np.arange(2.0), np.linspace(0, 1, 3), np.array([0, 0.5, 2])]))
export("box_2_3_3_turned", *shapes.box([np.array([1.0, -1]), np.linspace(0, 1, 3), np.array([0, 0.5, 2])]))

export("disk_3_5", *shapes.disk(1.5, 3, 5))
export("disk_1_7", *shapes.disk(1.0, 1, 7))
export("torus_5_4", *shapes.torus(2.0, 0.75, 5, 4))

for n_rings, n_sites in ((3, 4), (4, 3)):
    topology, coordinates, steps, periods = shapes.flat_torus(n_rings, n_sites)
    case = f"flat_torus_{n_rings}_{n_sites}"
    export(case, topology, coordinates)
    line(case, "steps", steps)
    line(case, "periods", periods)

for levels in range(3):
    export(f"sphere_{levels}", *shapes.sphere(levels))
export("ball_0_2", *shapes.ball(0, 2))
export("ball_1_3", *shapes.ball(1, 3))
