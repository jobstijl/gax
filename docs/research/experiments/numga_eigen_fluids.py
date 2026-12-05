"""Export numga's `fluids/eigen_fluids` on a coarse sphere as a fixture for the port
`fluids_eigen_fluids`: the sphere of numga's own test (`shapes.sphere(1)`, 42 vertices), with
the fifteen modes of the bands of degree one to three.

numga's test takes four modes and asserts nothing. Four modes cut the band of degree two
(five equal eigenvalues) at an eigenvector the solver chooses, so nothing past the eigenvalues
compares between two solvers; the fifteen modes of three complete bands span a space that does
not depend on the solver, and so do the energy and the enstrophy of the shear layers in it,
at the start and after a step.

Each line is `<key> <numbers…>`: `eigenvalues` (the fifteen after the constant mode), `start`
and `stepped` (the kinetic energy and the enstrophy of the rippled shear layers projected on
the modes, and after one Runge-Kutta step of the scenario's size and viscosity), `rate` (the
sum of the squares of the modal rates of the inviscid flow at the start).
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_eigen_fluids.py > examples/numga/fixtures/numga_eigen_fluids.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples.fluids.eigen_fluids import core, scenarios  # noqa: E402
from examples.util import shapes  # noqa: E402

N_LEVELS, N_MODES = 1, 15

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/fluids/eigen_fluids, shapes.sphere({N_LEVELS}), {N_MODES} modes")
print("# written by docs/research/experiments/numga_eigen_fluids.py; the format is in its header")


def line(key, *values):
    numbers = np.concatenate([np.asarray(getattr(v, "kernel", v), dtype=float).reshape(-1) for v in values])
    print(key, *[repr(float(v)) for v in numbers])


# The operators as numga's test builds them.
topology, coordinates = shapes.sphere(N_LEVELS)
vertices = core.mv.vector(coordinates).dual().field()
edges = topology.d[0] * vertices
sides = topology.boundary[2, 1] * edges
patches = (sides[0] & sides[1]) / 2
areas = patches.norm()
corner_gradients = (sides | patches.inverse()) / 2
gradient = (core.spdiag(corner_gradients * core.Scalar) * topology.incidence[2, 0]).sum(axis=0)
dual_areas = topology.incidence[2, 0].mean(axis=0).adjugate() * areas
stiffness = gradient.adjugate()((areas * core.Plane.dual())(gradient))
mass = core.spdiag(dual_areas * core.Scalar.dual())
eigenvalues, eigenfields = stiffness.eigh(mass, N_MODES + 1)
eigenvalues, modes = eigenvalues[1:].field(), eigenfields[1:]
line("eigenvalues", eigenvalues)

structure = core.structure_constants(topology, patches, gradient, modes)
layers = core.shear_layers(vertices, dual_areas, scenarios.sphere_latitude, scenarios.sphere_width,
                           scenarios.sphere_strength, scenarios.sphere_wave_amplitude)
start = (modes & mass(layers)).sites.sum().field()
states = list(core.advect(start, structure, eigenvalues, scenarios.sphere_viscosity, scenarios.sphere_dt, 1))
for key, state in (("start", states[0]), ("stepped", states[-1])):
    line(key, (state.squared() / eigenvalues).sites.sum() / 2, state.squared().sites.sum() / 2)
# The size of the inviscid rate at the start: the bracket's part, which the invariants do not see.
rate = core.vorticity_rate(start, structure, eigenvalues, 0.0)
line("rate", rate.squared().sites.sum())
