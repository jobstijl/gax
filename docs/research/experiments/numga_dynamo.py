"""Export numga's `electromagnetism/dynamo` on its test's coarse ball (`ball(1, 3)`: 127
vertices, 560 tetrahedra; 4 scalar modes, 2 flow modes) as a fixture for the port
`electromagnetism_dynamo`.

The ball is the port's `shapes::ball(1, 3)` vertex for vertex and tetrahedron for tetrahedron,
so the lines per vertex, edge and tetrahedron compare entry by entry. Each line is
`<key> <numbers…>`. Everything is a number read by a pairing, so that no blade order or sign
convention enters: a point or a velocity by the readings `x y z` (`reading & point`), a
magnetic plane by the patches of two unit points (`plane & (a.dual() & b.dual())` for the pairs
`yz zx xy`).

An eigenmode has no sign of its own, and the fixture holds only what does not depend on one:
the eigenvalues, the flows summed over the modes with their amplitudes, the potentials and the
energies. The spectra's near multiplets (the mesh is not quite as symmetric as its icosahedron)
are split by parts in a thousand, so the modes kept are determined.
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_dynamo.py > examples/numga/fixtures/numga_dynamo.txt
"""
import os
import sys
from itertools import islice

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.electromagnetism.dynamo import core, scenarios  # noqa: E402

N_LEVELS, N_SHELLS, N_SCALAR_MODES, N_MODES, N_STEPS = 1, 3, 4, 2, 4

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/electromagnetism/dynamo on ball({N_LEVELS}, {N_SHELLS}), "
      f"{N_SCALAR_MODES} scalar modes, {N_MODES} flow modes, {N_STEPS} steps")
print("# written by docs/research/experiments/numga_dynamo.py; the format is in its header")

mv = core.mv
Scalar, Plane, Point = core.Scalar, core.Plane, core.Point
readings = (mv.x, mv.y, mv.z)
patches = [a.dual() & b.dual() for a, b in ((mv.y, mv.z), (mv.z, mv.x), (mv.x, mv.y))]


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def by_readings(point):
    return np.stack([number(reading & point) for reading in readings], axis=-1)


def by_patches(plane):
    return np.stack([number(plane & patch) for patch in patches], axis=-1)


# The ball, its operators, and the seed field's potential.
topology, vertices = scenarios.ball_complex(N_LEVELS, N_SHELLS)
line("counts", topology.n_elements)
centres = topology.incidence[3, 0].mean(axis=0) * vertices
volumes, whitney, curl = core.whitney_operators(topology, vertices)
stiffness = core.magnetic_stiffness(volumes, curl)
line("volumes", number(volumes))
line("centres", by_readings(centres))
initial_potential = scenarios.seed_potential(topology, vertices, scenarios.seed_field)
line("seed_potential", number(initial_potential))
line("seed_field", by_patches(curl(initial_potential)))
line("seed_whitney", by_readings(Plane.dual()(whitney)(initial_potential)))

# The fluid shell and its spectra.
fluid_topology, fluid_vertices, embedding = scenarios.outer_core(topology, vertices)
line("fluid_counts", fluid_topology.n_elements)
radii = centres.antinorm()
fluid_mask = np.asarray(((radii > scenarios.inner_radius) & (radii < 1))).reshape(-1)
line("fluid_tetrahedra", np.flatnonzero(fluid_mask))
fluid_volumes, fluid_whitney, _ = core.whitney_operators(fluid_topology, fluid_vertices)
velocity_whitney = Plane.dual()(fluid_whitney)
kinetic = velocity_whitney.adjugate()((fluid_volumes * Point.dual())(velocity_whitney))
pressure = (fluid_topology.d[0].adjugate() * kinetic) * fluid_topology.d[0]
vertex_volumes = core.spdiag(
    (fluid_topology.incidence[3, 0].mean(axis=0).adjugate() * fluid_volumes) * Scalar.dual())
pressure_values, _ = pressure.eigh(vertex_volumes, N_SCALAR_MODES + 1)
line("pressure_eigenvalues", number(pressure_values))
decay_rates, mode_velocities, mode_vorticities = core.flow_modes(
    fluid_topology, fluid_vertices, embedding, N_SCALAR_MODES, N_MODES)
line("decay_rates", number(decay_rates))

# The stirring flow and its share in the modes.
helical = scenarios.helical_flow(topology, vertices)
line("helical_flow", by_readings(helical))
target_amplitudes = ((volumes * helical.dual()) & mode_velocities).sites.sum()
target_velocity = (target_amplitudes * mode_velocities).sum(axis=0)
target_vorticity = (target_amplitudes * mode_vorticities).sum(axis=0)
line("target_energy", number((target_amplitudes * target_amplitudes).sum() / 2))
line("target_velocity", by_readings(target_velocity))
line("target_vorticity", by_patches(target_vorticity))

# The induction operators on the seed potential, and the steps.
conductivity = mv.scalar(
    np.where(radii < 1, scenarios.reynolds, scenarios.reynolds * scenarios.mantle_conductance)[:, None]).field()
conductance, drive = core.induction_operators(volumes, whitney, curl, target_velocity, conductivity)
line("conductance_seed", number(conductance(initial_potential)))
line("drive_seed", number(drive(initial_potential)))
states = list(islice(core.dynamo_states(
    volumes, whitney, curl, decay_rates, mode_velocities, mode_vorticities,
    conductivity, scenarios.viscosity, scenarios.pull, target_amplitudes, initial_potential,
    scenarios.dt, N_STEPS), N_STEPS + 1))
amplitudes, potentials = map(stack, zip(*states))
line("kinetic_energy", number((amplitudes * amplitudes).sum(axis=-1) / 2))
line("magnetic_energy", number((potentials & stiffness(potentials)).sites.sum() / 2))
for step in (1, N_STEPS):
    line(f"potential_{step}", number(potentials[step]))
    line(f"velocity_{step}", by_readings((amplitudes[step] * mode_velocities).sum(axis=0)))
