"""Export numga's `optics/rainbow` paths through the drop as a fixture for the port `optics_rainbow`:
sunlight at two offsets through a drop of the drawn index, the light leaving after no, one and two
reflections, and the sky's cosines and fluxes of the two bows for the first and the last colour.

Each line is `<key> <numbers…>`. Directions (`entries`, `vertices`, `exits`) are read by the planes
`x` and `y` (`mv.x & d`, `mv.y & d`); wavevectors are their readings along `x`, `y` and the
observer's time (`k & mv.x.dual()`, `k & mv.y.dual()`, `k & core.time`). Per offset:
`vertices` and `exits` hold a row per number of reflections, `passed` a number. `NUMGA_CLONE` names
a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_rainbow.py > examples/numga/fixtures/numga_rainbow.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.optics.rainbow import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/optics/rainbow, two rays through the drop")
print("# written by docs/research/experiments/numga_rainbow.py; the format is in its header")

mv = core.mv
planes = stack((mv.x, mv.y))
OFFSETS = np.array([0.3, 0.86])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def read(directions):
    """The readings `[..., 2]` of directions by the planes `x` and `y`."""
    return (planes & directions[..., None]).to_array()


def scalars(values):
    return np.asarray(values.to_array()).reshape(values.shape)


offsets = scenarios.up * OFFSETS
index = scenarios.drawn_index
line("offsets", OFFSETS)
line("frequency", scalars(core.sunlight_wave & core.time))

entries = core.entry_point(core.forward, offsets)
line("entries", read(entries))
inward_face = (-entries).dual_inverse()
inside_wave = core.refracted_wavevector(core.sunlight_wave, inward_face, index)
# A wavevector's readings along `x` and `y` (wavenumbers) and along the observer's time.
axes = stack((mv.x.dual(), mv.y.dual(), core.time))
line("inside_waves", (inside_wave[..., None] & axes).to_array())
across, along = core.fresnel_reflectances(core.sunlight_wave, inside_wave, inward_face, index)
line("reflectances", np.stack([scalars(across), scalars(along)], axis=-1))

paths = list(core.drop_paths(offsets, index, scenarios.n_reflections))
# Per offset, per number of reflections.
line("vertices", np.stack([read(vertex) for vertex, _, _ in paths], axis=1))
line("exits", np.stack([read(leaving) for _, leaving, _ in paths], axis=1))
line("passed", np.stack([scalars(passed) for _, _, passed in paths], axis=1))

# The sky: per bow, for the first and the last colour, per offset.
indices = scenarios.indices[[0, -1]]
line("sky_indices", indices)
sight_cosines, flux = core.sky_bows(offsets, indices, scenarios.n_reflections)
line("sky_cosines", scalars(sight_cosines))
line("sky_flux", scalars(flux))
