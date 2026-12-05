"""Export numga's `electromagnetism/superconductor` on its test's coarse scenes (the rod and the
ring of eight divisions) as a fixture for the port `electromagnetism_superconductor`.

The disks are Delaunay triangulations (scipy's there, the example crate's own in the port), so
the fixture carries numga's triangles and the port's tests build their topology from them: every
line then compares entry by entry. Each line is `<key> <numbers…>`. Everything is a number read
by a pairing, so that no blade order or sign convention enters: a point or a current by the
readings `x y z t` (`reading & point`), an excitation by the planes of two readings (pairs
`xy xz xt yz yt zt`, `plane & excitation`), a gradient or a slope by the duals of the readings
(`slope & reading.dual()`), a magnetic field against the vacuum excitations of `xz` and `yz`.
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_superconductor.py > examples/numga/fixtures/numga_superconductor.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.electromagnetism.superconductor import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/electromagnetism/superconductor, the rod and the ring of 8 divisions")
print("# written by docs/research/experiments/numga_superconductor.py; the format is in its header")

mv = core.mv
readings = (mv.x, mv.y, mv.z, mv.t)
planes = [a ^ b for i, a in enumerate(readings) for b in readings[i + 1:]]


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def by_readings(point):
    return np.stack([number(reading & point) for reading in readings], axis=-1)


def by_planes(excitation):
    return np.stack([number(plane & excitation) for plane in planes], axis=-1)


def by_duals(slope):
    return np.stack([number(slope & reading.dual()) for reading in readings], axis=-1)


# The named elements and the two maps.
line("rod_direction", by_readings(core.rod_direction))
line("time", by_readings(core.time))
line("vacuum", np.stack([by_planes(core.vacuum(plane)) for plane in planes]))
line("axial_excitation", by_planes(core.axial_excitation))
line("inertia", np.stack([by_duals(core.inertia(reading.dual())) for reading in readings]))

# The rod of eight divisions, cooled: the mesh, its triangles' areas and gradients, the schedule,
# and the potentials and supercurrents of five recorded states (both conductors).
topology, vertices, in_rod, states = scenarios.cooling_run(8)
print("rod_simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("rod_vertices", by_readings(vertices))
line("rod_mask", in_rod)
areas = core.triangle_areas(topology, vertices)
gradients = core.simplex_gradients(topology, vertices)
line("rod_areas", number(areas))
line("rod_gradients", np.stack([number(gradients & mv.x.dual()), number(gradients & mv.y.dual())], axis=-1))
shares, applied = scenarios.cooling_schedule()
line("superfluid_shares", shares)
line("applied_fields", applied)
recorded = list(states)
print("recorded", len(recorded))
chosen = [0, 5, 20, 45, len(recorded) - 1]
line("potentials", np.stack([number(recorded[i][0]) for i in chosen]))
line("supercurrents", np.stack([number(recorded[i][1]) for i in chosen]))
# The magnetic field of the first state's superconductor, and its profile along the upper radius.
field = core.magnetic_field(topology, gradients, recorded[0][0][0])
line("first_field", np.stack([number(field & core.vacuum(mv.xz)), number(field & core.vacuum(mv.yz))], axis=-1))
depths, strengths = core.radial_profile(topology, vertices, field, 0.25)
line("profile_depths", number(depths))
line("profile_strengths", number(strengths))
held = recorded[(scenarios.n_normal + scenarios.n_cooling + scenarios.n_held - 1) // scenarios.n_substeps][0][0]
depths, strengths = core.radial_profile(topology, vertices, core.magnetic_field(topology, gradients, held), 0.25)
line("held_depths", number(depths))
line("held_strengths", number(strengths))

# The ring of eight divisions: the trapped fields of one, two and three quanta, fields with an
# applied field at the rim, and the quanta retained after cooling in five fields.
topology, coordinates, in_hole = scenarios.ring_scene(8)
vertices = mv(core.Plane, coordinates).dual().field()
areas = core.triangle_areas(topology, vertices)
gradients = core.simplex_gradients(topology, vertices)
print("ring_simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("ring_vertices", by_readings(vertices))
line("ring_hole", in_hole)
line("ring_areas", number(areas))
depth = scenarios.penetration_depth
trapped = core.ring_fields(topology, areas, gradients, in_hole, depth, scenarios.trapped_quanta, 0 * scenarios.trapped_quanta)
line("trapped_fields", number(trapped))
applied = core.ring_fields(topology, areas, gradients, in_hole, depth, np.array([0, 1, 2]), np.array([0.5, 0.5, 1.0]))
line("applied_ring_fields", number(applied))
coarse_cooling = np.linspace(0.0, 1.5, 5)
retained = core.equilibrium_quanta(topology, areas, gradients, in_hole, depth, scenarios.candidate_quanta, coarse_cooling)
line("retained_quanta", retained)
dual_areas = (topology.incidence[2, 0].adjugate() * (areas / 3)).sum(axis=0)
retained_fields = core.ring_fields(topology, areas, gradients, in_hole, depth, retained, np.zeros_like(retained, dtype=float))
line("retained_flux", number((retained_fields * dual_areas).sites.sum()))
line("trapped_flux", number((trapped * dual_areas).sites.sum()))
