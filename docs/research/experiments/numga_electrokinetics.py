"""Export numga's `fluids/electrokinetics` as a fixture for the port `fluids_electrokinetics`: its
three wavy channels on a strip of 6 by 5 vertices (`channel_flows(6, 5)`), its whole grid of
slit generators, and its capillary on 8 by 5 vertices with two frames of the four dye runs.

The strip is `Simplicial.loops([n]).product(Simplicial.chains([m]))`, which gax's
`Topology::loops(&[n]).product(&Topology::chains(&[m]))` numbers the same way, edges included, so
every line compares entry by entry. Each line is `<key> <numbers…>`. Everything is a number read
by a pairing, so that no blade order or sign convention enters: a point by the readings
`x y t w v` (`reading & point`), a gradient by its pairings with the directions along `x` and
`y`, a drive or a flux by its pairings with the four fluxes or drives of the plane swept
through charge and volume, in the order `xt yt xv yv`. A batch (three channels, two drives, four
runs) comes member after member, three corners corner after corner. `NUMGA_CLONE` names a clone
of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_electrokinetics.py > examples/numga/fixtures/numga_electrokinetics.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.fluids.electrokinetics import core, scenarios  # noqa: E402

N_STATIONS, N_ACROSS = 6, 5

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/fluids/electrokinetics, channel_flows({N_STATIONS}, {N_ACROSS}), generator_efficiency(), capillary_transport on 8 by 5")
print("# written by docs/research/experiments/numga_electrokinetics.py; the format is in its header")

mv = core.mv
readings = (mv.x, mv.y, mv.t, mv.w, mv.v)
drives = (mv.xt, mv.yt, mv.xv, mv.yv)
fluxes = (core.axis & core.time, core.across & core.time, core.axis & core.volume, core.across & core.volume)


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def by_readings(points):
    return np.stack([number(reading & points) for reading in readings], axis=-1)


def flux_by_drives(flux):
    return np.stack([number(drive & flux) for drive in drives], axis=-1)


def drive_by_fluxes(drive):
    return np.stack([number(drive & flux) for flux in fluxes], axis=-1)


def gradient(uprights):
    return np.stack([number(uprights & core.axis), number(uprights & core.across)], axis=-1)


def dense(operator):
    """A scalar vertex operator as a matrix, row after row."""
    matrix = np.zeros(operator.shape)
    np.add.at(matrix, (operator.rows, operator.columns), number(operator.cells))
    return matrix


for name, unit in (("origin", core.origin), ("axis", core.axis), ("across", core.across), ("time", core.time), ("volume", core.volume)):
    line(name, by_readings(unit))
line("unread_joined", number(core.axis & core.across & core.unread))
line("fluxes_by_drives", np.stack([flux_by_drives(flux) for flux in fluxes]))
line("force_on_charge", by_readings(stack(drives).commutator(core.time)))
line("force_on_volume", by_readings(stack(drives).commutator(core.volume)))

# --- the three wavy channels ------------------------------------------------------------
topology, coordinates, edge_shifts, lower_wall, upper_wall, charges, wall_charges = scenarios.channels(N_STATIONS, N_ACROSS)
print("simplices", *[int(v) for v in np.asarray(topology.elements[2]).reshape(-1)])
print("edges", *[int(v) for v in np.asarray(topology.elements[1]).reshape(-1)])
print("interior", *[int(v) for v in np.asarray(topology.interior[0])])
line("edge_shifts", edge_shifts)
line("wall_charge", charges)
vertices, edges = core.strip_placement(topology, coordinates, edge_shifts)
line("vertices", by_readings(vertices))
line("edge_vectors", by_readings(edges))
areas, sides, gradients, outflow, circulation, dual_areas = core.channel_operators(topology, edges)
line("areas", number(areas))
line("dual_areas", number(dual_areas))
line("gradients", gradient(gradients))
line("outflow", dense(outflow))
line("circulation", dense(circulation))
wall_charge_field = mv.scalar(charges[..., None]).field()
potentials = core.double_layer(outflow, dual_areas, wall_charge_field, scenarios.valences, scenarios.bulk, scenarios.n_newton_steps)
line("potentials", number(potentials))
# One Newton step from rest, to compare the iteration and not only its end.
line("first_step", number(core.double_layer(outflow, dual_areas, wall_charge_field, scenarios.valences, scenarios.bulk, 1)))
drives_applied = scenarios.battery * np.ones(scenarios.n_channels)
stream, induced, channel_fluxes, velocities, field, conductivity = core.transport(
    topology, areas, sides, gradients, circulation, dual_areas, potentials, scenarios.valences, scenarios.bulk,
    scenarios.viscosity, scenarios.mobilities, np.array(scenarios.wavelength), lower_wall, upper_wall, drives_applied)
line("stream", number(stream))
line("induced", number(induced))
line("channel_fluxes", flux_by_drives(channel_fluxes))
line("velocities", by_readings(velocities))
line("field", drive_by_fluxes(field))
line("conductivity", number(conductivity))
viscous_heat, joule_heat = core.entropy_production(topology, areas, circulation, dual_areas, scenarios.viscosity, stream, field, conductivity)
line("viscous_heat", number(viscous_heat))
line("joule_heat", number(joule_heat))
osmotic_force, electric_force = core.equilibrium_forces(topology, areas, gradients, dual_areas, potentials[0], scenarios.valences, scenarios.bulk)
line("osmotic_force", by_readings(osmotic_force))
line("electric_force", by_readings(electric_force))

(_, _, _, _, density, speeds, drive_potentials, falls, heat, fluxes_again, _, _, stripe_frames) = scenarios.channel_flows(N_STATIONS, N_ACROSS)
line("density", number(density))
line("speeds", by_readings(speeds))
line("drive_potentials", number(drive_potentials))
line("heat", number(heat))
line("heat_power", number((heat * dual_areas).sites.sum()))
line("electric_power", number((scenarios.battery & fluxes_again) * scenarios.wavelength))
for frame, dye in zip(range(3), stripe_frames):
    line(f"stripes_{frame}", number(dye))

# --- the slit generators ----------------------------------------------------------------
line("efficiencies", number(scenarios.generator_efficiency()))

# --- the capillary, small ---------------------------------------------------------------
scenarios.n_capillary_stations, scenarios.n_capillary_across = 8, 5
(topology, vertices, dual_areas, wall_charges, density, flows, drive_potentials, falls, normalized, velocities, dye,
 frames) = scenarios.capillary_transport(scenarios.neck_swing)
line("capillary_density", number(density))
line("capillary_flows", by_readings(flows))
line("capillary_potentials", number(drive_potentials))
line("capillary_falls", number(falls))
line("capillary_drives", drive_by_fluxes(normalized))
line("capillary_velocities", by_readings(velocities))
for frame, dye in zip(range(3), frames):
    line(f"dye_{frame}", number(dye))
    line(f"dye_total_{frame}", number((dual_areas * dye).sites.sum()))
