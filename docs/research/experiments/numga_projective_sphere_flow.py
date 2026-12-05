"""Export numga's `fluids/projective_sphere_flow` on its sphere as a fixture for the port
`fluids_projective_sphere_flow`: the vertex potentials of the diffusion under the lifts that
numga's test and its animation take.

numga's sphere at its head (`shapes.sphere(1)`, 42 vertices) is the port's `shapes::sphere`,
vertex for vertex, so the potentials compare entry by entry. The test scales "vertex 0", and
the animation moves the vertex farthest along `x`: which vertices those are depends on the
sphere's order, and with them the numbers behind the test's bounds.

Each line is `<key> <numbers…>`: `reference` (every vertex on the sphere), `radius_0.4` and
`radius_2.5` (vertex 0 scaled, as in numga's test), `moving_vertex` (the index of the vertex
the animation moves) and `swung` (that vertex at `exp(log_radius_amplitude)`, the animation's
farthest); each potential is one number a vertex. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_projective_sphere_flow.py > examples/numga/fixtures/numga_projective_sphere_flow.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.fluids.projective_sphere_flow import scenarios  # noqa: E402
from examples.util import shapes  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/fluids/projective_sphere_flow, shapes.sphere({scenarios.n_levels}), {scenarios.n_quadrature_divisions} quadrature divisions")
print("# written by docs/research/experiments/numga_projective_sphere_flow.py; the format is in its header")

core, mv = scenarios.core, scenarios.mv

# The physical quadrature, as numga's test builds it.
topology, coordinates = shapes.sphere(scenarios.n_levels)
V, E, F = topology.n_elements
vertices = mv.vector(coordinates).dual().field()
grid, barycentric = scenarios.triangle_grid(scenarios.n_quadrature_divisions)
quadrature = (grid.incidence[2, 0].mean(axis=0) * mv.scalar(barycentric[..., None]).field()).batch()
corners = topology.incidence[2, 0] * vertices
chords = (corners[:, None] * quadrature).sum(axis=0)
samples = chords.normalized()
measures = (corners[0] & corners[1] & corners[2]).norm() / (2 * quadrature.shape[-1] * chords.norm() ** 3)
source = 2 * (mv.z & samples)


def potential(scales):
    representatives = vertices * mv.scalar(scales[..., None]).field()
    values, _, _ = core.diffusion(topology, representatives, samples, measures, source, core.Plane.dual())
    return np.asarray(values.to_array()).reshape(-1)


def line(key, values, integers=False):
    print(key, *[int(v) if integers else repr(float(v)) for v in np.asarray(values).reshape(-1)])


def lifted(vertex, radius):
    scales = np.ones(V)
    scales[vertex] = radius
    return scales


line("reference", potential(np.ones(V)))
for radius in (0.4, 2.5):
    line(f"radius_{radius}", potential(lifted(0, radius)))
moving_vertex = int((mv.x & vertices.batch()).argmax())
line("moving_vertex", [moving_vertex], integers=True)
line("swung", potential(lifted(moving_vertex, np.exp(scenarios.log_radius_amplitude))))
