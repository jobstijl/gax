"""Export numga's `relativity/gravitational_waves` as a fixture for the port
`relativity_gravitational_waves`: the two meshes that pass through scipy, and numga's numbers on
them.

The 600-cell's tetrahedra come out of scipy's 4-D convex hull (`shapes.cell_600`), and the
irregular three-sphere out of 60 relaxation steps, each with a hull of its own, from seeds of
numpy's random stream (`scenarios.irregular_three_sphere`): the port reads both meshes here, and
with numga's numbering of vertices, edges and tetrahedra it compares entry by entry.

Each line is `<key> <numbers…>`. Everything is a number read by a pairing or by the metric, so
that no blade order or sign convention enters:

- a point by the four coordinate planes, `x y z w` (`plane & point`);
- a plane by its pairings with the four points dual to the coordinate planes;
- a rate by its metric with `y^z, z^x, x^y, x^w, y^w, z^w` (`rate.dot(blade)`);
- an amount in units of the dual of the scalar one;
- a map on the steps at the origin by its images of the steps dual to `x, y, z`, one after the
  other: a strain's by their pairings with the same three steps (row `i`, column `j` is
  `strain(step_j) & step_i`), a stretch's as points without `w`, a connection's as rates.

numga's shaders (the ray walk, the camera, the aberrated sight lines, the retarded crystals) are
not run here: the port writes that physics on the CPU and tests it by what it must conserve.
`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_gravitational_waves.py > examples/numga/fixtures/numga_gravitational_waves.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.relativity.gravitational_waves import core, numerical, scenarios  # noqa: E402
from examples.util import shapes  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/relativity/gravitational_waves, the 600-cell and the irregular three-sphere as scipy's hull lists them")
print("# written by docs/research/experiments/numga_gravitational_waves.py; the format is in its header")

mv = core.mv
planes = stack((mv.x, mv.y, mv.z, mv.w))
steps = stack((mv.x, mv.y, mv.z)).dual()
blades = (mv.y ^ mv.z, mv.z ^ mv.x, mv.x ^ mv.y, mv.x ^ mv.w, mv.y ^ mv.w, mv.z ^ mv.w)
one_amount = float(np.asarray(mv.scalar(np.ones(1)).dual().kernel).reshape(-1)[0])


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def whole(key, values):
    print(key, *[int(v) for v in np.asarray(values).reshape(-1)])


def by_planes(points):
    """[..., 4]: a batch of points by the coordinate planes."""
    return np.stack([number(plane & points) for plane in (mv.x, mv.y, mv.z, mv.w)], axis=-1)


def by_points(plane_values):
    """[..., 4]: a batch of planes by the points dual to the coordinate planes."""
    return np.stack([number(plane_values & point) for point in (mv.x.dual(), mv.y.dual(), mv.z.dual(), mv.w.dual())],
                    axis=-1)


def by_blades(rates):
    """[..., 6]: a batch of rates by the metric with the six planes."""
    return np.stack([number(rates.dot(blade)) for blade in blades], axis=-1)


def amounts(values):
    return number(values) / one_amount


def images(a_map):
    """The images of the three steps dual to `x, y, z` under a batch of maps on steps."""
    return [a_map(step) for step in (mv.x.dual(), mv.y.dual(), mv.z.dual())]


def strain_numbers(strain):
    """[..., 3, 3]: row `i`, column `j` is `strain(step_j) & step_i`."""
    return np.stack([np.stack([number(image & step) for image in images(strain)], axis=-1)
                     for step in (mv.x.dual(), mv.y.dual(), mv.z.dual())], axis=-2)


def stretch_numbers(stretch):
    """[..., 3, 4]: the image of each step, as a point."""
    return np.stack([by_planes(image) for image in images(stretch)], axis=-2)


def rolling_numbers(rolling):
    """[..., 3, 6]: the image of each step, as a rate."""
    return np.stack([by_blades(image) for image in images(rolling)], axis=-2)


# --- conventions --------------------------------------------------------------------------------
line("origin", by_planes(core.origin))
# The dual of a point is a plane: read on the point itself, and the amount of one read back.
line("point_duals", [number(point.dual() & point) for point in (mv.x.dual(), mv.y.dual(), mv.z.dual(), mv.w.dual())])
line("moving", by_blades(stack(images(core.moving))))
line("turning", by_blades(stack(images(core.turning))))
line("translating", by_planes(stack([core.translating(plane) for plane in (mv.x, mv.y, mv.z)])))
sample = (mv.x * 0.3 - mv.y * 0.5 + mv.z * 0.2 + mv.w * 0.79).dual().normalized()
line("frame_sample", by_planes(sample))
line("frame_images", by_planes(core.frame(sample) >> stack((mv.x, mv.y, mv.z, mv.w)).dual()))

# --- the 600-cell -------------------------------------------------------------------------------
topology, coordinates = shapes.cell_600()
line("cell_coordinates", coordinates)
whole("cell_tetrahedra", topology.elements[3])
whole("cell_edges", topology.elements[1])
topology, vertices = scenarios.six_hundred_cell()
V, E, F, T = topology.n_elements
line("cell_vertices", by_planes(vertices.batch()))
neighbours, entries = topology.neighbours
whole("cell_neighbours", neighbours)
whole("cell_entries", entries)

space = core.Space(topology, vertices)
chords = topology.d[0] * vertices
rest = chords.scalar_norm_squared()
line("rest", number(rest))
line("gradients_0", by_points(space.gradients.batch()[:, 0]))
deficits, slopes, masses = space.dynamics(rest)
line("cell_deficit", [np.abs(number(deficits)).max()])
line("volumes", number(space.volumes(rest)))
stiffness, masses, onto_waves = core.gravitational_waves(topology, vertices)
squashing = scenarios.squash(topology, vertices, stack((mv.x,)), stack((mv.y,)))
pattern = squashing.batch()[0].field()
line("squash", number(pattern))
line("stiffness_squash", amounts(stiffness(pattern)))
line("masses_squash", amounts(masses(pattern)))
line("projected_squash", number(onto_waves(pattern)))
line("reach_largest", [numerical.largest(onto_waves.reach)])
# Lengths stretched off the round sphere: the deficits and the action's slopes there.
stretched = rest + 0.05 * pattern
stretched_deficits, stretched_slopes, _ = space.dynamics(stretched)
line("stretched_deficits", number(stretched_deficits))
line("stretched_slopes", amounts(stretched_slopes))

# --- the histories ------------------------------------------------------------------------------
reach = scenarios.n_light_steps * scenarios.light_step
quadrupole, quadrupole_frequency = scenarios.quadrupole_history(topology, vertices, reach)
waves, frequency = scenarios.stepped_history(topology, vertices, squashing, scenarios.squash_lags,
                                             scenarios.wave_swing, 0.0)
line("frequency_squared", [frequency ** 2, quadrupole_frequency ** 2])
line("history", [waves.first_time, waves.level_step, waves.strains.shape[0],
                 quadrupole.first_time, quadrupole.level_step, quadrupole.strains.shape[0]])
# The leapfrog itself, a few levels on: the squared lengths' changes and their rates.
patterns = onto_waves(squashing)
first = waves.first_time
leapfrog = core.waves_stepped(stiffness, masses, onto_waves,
                              scenarios.wave_swing * (np.cos(frequency * first) * patterns).sum(axis=0),
                              -scenarios.wave_swing * frequency * (np.sin(frequency * first) * patterns).sum(axis=0),
                              waves.level_step)
levels = [state for _, state in zip(range(41), leapfrog)]
line("level_40_changes", number(levels[40][0]))
line("level_40_rates", number(levels[40][1]))
LEVEL = 40
line("strains_40", strain_numbers(waves.strains[LEVEL]))
line("strain_rates_40", strain_numbers(waves.strain_rates[LEVEL]))
line("traces_40", number(waves.traces[LEVEL]))
N_TURNS = 40
line("turns_40", rolling_numbers(waves.turns[LEVEL][:N_TURNS]))

# --- the fields at places -----------------------------------------------------------------------
pick = numerical.picking(topology, vertices)
index = np.arange(6)
places = mv.vector(np.stack([np.sin(1.0 + 2.0 * index), np.cos(0.7 * index), np.sin(3.0 * index + 0.5),
                             np.cos(1.3 * index + 0.2)], axis=-1)).dual().normalized()
tetrahedra = pick(places)
line("places", by_planes(places))
whole("places_tetrahedra", tetrahedra)
TIME = -1.2345
connection, stretch, squeeze = quadrupole.at(tetrahedra, places.field(), TIME)
line("at_time", [TIME])
line("at_connection", rolling_numbers(connection.batch()))
line("at_stretch", stretch_numbers(stretch.batch()))
line("at_squeeze", stretch_numbers(squeeze.batch()))

# --- Hopf circles and the base sphere -----------------------------------------------------------
turn = scenarios.circle_turn(vertices, scenarios.n_guardrail_sides)
unplaced = (scenarios.cell_placement.inverse() >> vertices).batch()
target = int(((core.equator & unplaced) - np.cos(2 * np.pi / scenarios.n_guardrail_sides)).abs().argmin())
whole("circle_target", [target])
circling = turn.log()
line("circling", by_blades(circling))
whole("guardrails", scenarios.guardrails(vertices, scenarios.n_guardrail_sides))
bases = scenarios.decagon_bases(vertices, circling)
line("bases", by_planes(bases))
line("lifts", by_planes(core.lifts(bases, circling)))
line("circles_3", by_planes(core.round_circles(bases, turn, scenarios.n_guardrail_sides, 7)[3]))
for n_samples in (1, scenarios.n_circle_samples):
    line(f"stretches_{n_samples}", number(core.stretches(quadrupole, pick, bases.field(), bases.field(), turn,
                                                         scenarios.n_guardrail_sides, n_samples, 0.0)))

# --- light ---------------------------------------------------------------------------------------
starts, headings = scenarios.light_fan(circling)
line("light_starts", by_planes(starts))
line("light_headings", by_planes(headings))
path = list(core.light(pick, quadrupole, starts, headings, 0.0, scenarios.light_step, scenarios.n_light_steps))
line("light_10", by_planes(path[9]))
line("light_end", by_planes(path[-1]))

# --- the crystals --------------------------------------------------------------------------------
bonds, atoms = scenarios.crystals(scenarios.crystal_places())
whole("crystal_bonds", bonds.elements[1])
line("crystal_atoms", by_planes(atoms.batch()))
SETTLE = 0.5
crystal_times = np.array([0.0, 0.25])
V_atoms, E_bonds, _, _ = bonds.n_elements
stiffnesses = frequency ** 2 / 2 * scenarios.tunings
dampings = scenarios.critical_share * np.sqrt(2 * stiffnesses)
round_steps = core.round_steps(bonds, atoms)
bond_rest = round_steps.norm()
line("crystal_rest", number(bond_rest))
states = core.massive(
    pick, waves, bonds, bond_rest,
    mv.scalar(np.repeat(stiffnesses, E_bonds // 3)[:, None]).field(),
    mv.scalar(np.repeat(dampings, E_bonds // 3)[:, None]).field(),
    atoms, mv(core.Through, np.zeros((V_atoms, 3))).dual().field(), crystal_times[0] - SETTLE, scenarios.crystal_step,
    crystal_times)
line("crystal_run", [SETTLE, *crystal_times])
for k, (positions, strains) in enumerate(states):
    line(f"crystal_positions_{k}", by_planes(positions.batch()))
    line(f"crystal_strains_{k}", number(strains))

# --- the gauges across the circles --------------------------------------------------------------
hull = numerical.base_hull(bases)
whole("gauge_corners", np.asarray(hull.elements[2])[scenarios.gauge_faces])
gauge_bonds, gauge_atoms = scenarios.triangle_gauges(bases, circling)
whole("gauge_bonds", gauge_bonds.elements[1])
line("gauge_atoms", by_planes(gauge_atoms.batch()))
gaps, tail_fibres = core.circle_gaps(gauge_bonds, gauge_atoms, circling)
line("gauge_gaps", by_planes(gaps.batch()))
gauge_times = np.array([0.0, 0.25])
gauges = scenarios.gauge_states(pick, quadrupole, quadrupole_frequency, circling, gauge_bonds, gauge_atoms,
                                gauge_times[0] - SETTLE, gauge_times)
for k, (positions, strains) in enumerate(gauges):
    line(f"gauge_positions_{k}", by_planes(positions.batch()))
    line(f"gauge_strains_{k}", number(strains))

# --- the irregular three-sphere -----------------------------------------------------------------
irregular_topology, irregular_vertices = scenarios.irregular_three_sphere()
line("irregular_vertices", by_planes(irregular_vertices.batch()))
whole("irregular_tetrahedra", irregular_topology.elements[3])
irregular_chords = irregular_topology.d[0] * irregular_vertices
irregular_deficits, _, _ = core.Space(irregular_topology, irregular_vertices).dynamics(
    irregular_chords.scalar_norm_squared())
line("irregular_deficit", [np.abs(number(irregular_deficits)).max()])
