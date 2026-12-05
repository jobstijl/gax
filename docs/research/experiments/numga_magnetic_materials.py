"""Export numga's `electromagnetism/magnetic_materials` on its test's scene (`material_scene(9, 7, 2)`,
the drive `[0, peak]`) as a fixture for the port `electromagnetism_magnetic_materials`.

The mesh is `shapes.box` of two axes, which the port's `shapes::box2` numbers the same way, so
every line compares entry by entry. Each line is `<key> <numbers…>`. Everything is a number
read by a pairing, so that no blade order or sign convention enters: a point by the readings
`x y z t w` (`reading & point`), an excitation or a current by its pairings with the wedges of
the readings, in the order `x y z t w` (pairs `xy xz xt xw yz yt yw zt zw tw`).
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_magnetic_materials.py > examples/numga/fixtures/numga_magnetic_materials.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.electromagnetism.magnetic_materials import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/electromagnetism/magnetic_materials, material_scene(9, 7, 2), drive [0, peak]")
print("# written by docs/research/experiments/numga_magnetic_materials.py; the format is in its header")

mv = core.mv
readings = (mv.x, mv.y, mv.z, mv.t, mv.w)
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


# The named elements, and the two maps on each plane.
line("origin", by_readings(core.origin))
line("axis", by_readings(core.axis))
line("time", by_readings(core.time))
line("sweep", by_planes(core.sweep))
line("magnetic_planes", by_planes(core.magnetic_planes))
line("remanence_direction", by_planes(mv.zx.dual()))
line("magnetic_response", np.stack([by_planes(core.magnetic_response(plane)) for plane in planes]))
line("conduction", np.stack([by_readings(core.conduction(plane)) for plane in planes]))

n_across, n_up, n_frames = 9, 7, 2
topology, vertices, fractions, permeability, conductivity, remanence, coils, pulse = scenarios.material_scene(n_across, n_up, n_frames)
print("simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
line("vertices", by_readings(vertices))
line("fractions", number(fractions))
line("permeability", number(permeability))
line("conductivity", number(conductivity))
line("remanence", by_planes(remanence))
line("coils", number(coils))
line("pulse", scenarios.material_scene(n_across, n_up, 100)[-1])

areas = core.triangle_areas(topology, vertices)
dual_areas = topology.incidence[2, 0].mean(axis=0).adjugate() * areas
gradients = core.simplex_gradients(topology, vertices)
stiffness = core.magnetic_stiffness(topology, areas, gradients, permeability)
source = core.remanent_source(topology, areas, gradients, remanence)
extension = topology.reading(topology.interior[0], 0).adjugate()
coil_load = dual_areas * (coils / (dual_areas * coils).sites.sum() * scenarios.coil_signs).sum(axis=0)
line("areas", number(areas))
line("dual_areas", number(dual_areas))
# The gradients by the directions along x and y.
line("gradients", np.stack([number(gradients & mv.x.dual()), number(gradients & mv.y.dual())], axis=-1))
# The stiffness applied to a probe potential.
V = topology.n_elements[0]
probe = mv.scalar(((np.arange(V) * 37 % 11) / 11 - 0.5)[:, None]).field()
line("stiffness_of_probe", number(stiffness * probe))
line("source", number(source))
line("coil_load", number(coil_load))

drive = np.array([0.0, scenarios.peak_coil_current])
states = list(core.evolution(stiffness, source, dual_areas, conductivity, extension, coil_load, drive, scenarios.frame_step))
potentials = stack([potential for potential, _ in states])
currents = stack([current for _, current in states])
line("potentials", number(potentials))
line("axial_currents", number(mv.z & currents))
line("heating", number(core.joule_heating(potentials, dual_areas, conductivity, scenarios.frame_step)))
corners = topology.incidence[2, 0]
reluctance = core.magnetic_response / (corners.mean(axis=0) * permeability)
final_field = ((gradients ^ mv.z) * (corners * potentials[-1])).sum(axis=0)
line("final_energy", number(final_field & reluctance(final_field)))

# A finer scene, where the copper ring is more than one vertex and so heats: 17 by 13 vertices,
# three frames, the drive rising to its peak and halving.
topology, vertices, fractions, permeability, conductivity, remanence, coils, _ = scenarios.material_scene(17, 13, 3)
areas = core.triangle_areas(topology, vertices)
dual_areas = topology.incidence[2, 0].mean(axis=0).adjugate() * areas
gradients = core.simplex_gradients(topology, vertices)
stiffness = core.magnetic_stiffness(topology, areas, gradients, permeability)
source = core.remanent_source(topology, areas, gradients, remanence)
extension = topology.reading(topology.interior[0], 0).adjugate()
coil_load = dual_areas * (coils / (dual_areas * coils).sites.sum() * scenarios.coil_signs).sum(axis=0)
drive = np.array([0.0, scenarios.peak_coil_current, scenarios.peak_coil_current / 2])
states = list(core.evolution(stiffness, source, dual_areas, conductivity, extension, coil_load, drive, scenarios.frame_step))
potentials = stack([potential for potential, _ in states])
currents = stack([current for _, current in states])
line("fine_potentials", number(potentials))
line("fine_axial_currents", number(mv.z & currents))
line("fine_heating", number(core.joule_heating(potentials, dual_areas, conductivity, scenarios.frame_step)))
