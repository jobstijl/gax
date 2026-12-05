"""Fixtures from numga's meshed fluids and quantum examples of its 2.0, for the ports in
examples/numga.

Each fixture is printed to stdout, a line `<key> <numbers…>` per list; run from anywhere, with
the venv of the numga revision named and the path of its clone (the examples are not installed
with the package):

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I numga_fluids_quantum_fixtures.py mhd_sphere \
        > examples/numga/src/bin/fluids_mhd_sphere/fixture.txt

mhd_sphere: the sphere of one split (42 vertices, the port's `shapes::sphere(1)` vertex for
vertex) with the scenario's viscosity, resistivity and time step: the dual areas, the initial
vorticity and flux, the stream function and the current of the initial state, its rate, the
state after one Runge-Kutta step, and the kinetic and magnetic energies of the two states.
numga's test of this example asserts only that a frame was drawn, so this is the port's check
against numga.

skyrmions: the torus of 4 by 4 sites (the port's `shapes::flat_torus(4, 4)`): the raw normal
draws and the smoothed unit spins made of them (numpy's stream is not the port's, so the port
starts from these), the carriers, the energy, the effective field and the triangles' charges of
those spins in the crystal's field, and the spins after one cold rotor step under the
scenario's drift. Coefficients in numga's blade order, which is gax's: a spin on `x y z`, a
field on `yz zx xy`, a rotor on `1 yz zx xy`.

superfluid: the squared sound speeds of the open liquid and of the powder at the eight
tabulated temperatures (ascending, two each); the cavity of 5 by 3 vertices of numga's test:
its dual areas, the thermometer and the barometer (their readings of unit mass and unit
entropy), and the states of the heat pulse and of the steady heater after 14 and 28 steps, each
vertex's mass and entropy read by `m &` and `s &`.

condensate: the trap's disk of 6 rings: its triangles (scipy's Delaunay; the port builds its
topology of these) and coordinates, the amplitudes and phase angles of the cloud at rest with
numpy's draws in them, the dual areas, and the wave at the start and after 2 and 4 steps of the
scenario (a wave on `a b`); and of a wave that turns once about a place off the vertices, the
triangles' windings and the counts of vortices within three radii.

liquid_crystals: the film of 7 by 7 vertices (the port's `shapes::box2`): the defect pair's
alignment and the test's one-wave disordered alignment, the dual areas, and of the pair: the
free energy, the molecular field, the slope along a unit turn (`slope(xy)`), the triangles'
windings (read by `xy.dual()`), the alignment after one step of turn relaxation, the active
velocity and the rate at activity 0.4, and the alignment after one midpoint step there. A
point is written by its readings `x &` and `y &`, an alignment by those of its images of
`x.dual()` and of `y.dual()`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])


def line(key, values) -> None:
    values = np.asarray(getattr(values, "kernel", values), dtype=float).reshape(-1)
    print(key, *[f"{float(v):.17g}" for v in values])


def mhd_sphere() -> None:
    from numga import stack
    from examples.fluids.mhd_sphere import core, scenarios

    topology, vertices = scenarios.sphere(1)
    surface = core.surface(topology, vertices)
    initial = scenarios.initial_state(surface, vertices)
    states = stack(tuple(core.evolution(
        surface, initial, scenarios.viscosity, scenarios.resistivity, scenarios.dt, 1)))
    kinetic, magnetic = scenarios.energies(surface, states)
    rate = core.rate(surface, initial, scenarios.viscosity, scenarios.resistivity)
    line("dual_areas", topology.incidence[2, 0].mean(axis=0).adjugate() * surface.patches.antinorm())
    line("initial_vorticity", initial[0])
    line("initial_flux", initial[1])
    line("stream", core.stream_function(surface, initial[0]))
    line("current", core.laplacian(surface, initial[1]))
    line("rate_vorticity", rate[0])
    line("rate_flux", rate[1])
    line("stepped_vorticity", states[1][0])
    line("stepped_flux", states[1][1])
    line("kinetic", kinetic)
    line("magnetic", magnetic)


def skyrmions() -> None:
    from examples.quantum.skyrmions import core, scenarios

    mv = core.mv
    topology, vertices, bonds, periods, carriers = scenarios.torus_lattice(n_axis_sites=4)
    V, E, F = topology.n_elements
    # `scenarios.smoothed_noise`, with its draws kept.
    noise = np.random.default_rng(scenarios.seed).normal(size=(V, 3))
    spins = scenarios.smoothed_noise(topology, scenarios.n_smoothing, scenarios.seed)
    applied = scenarios.crystal_field * core.film
    states = list(core.dynamics(
        topology, bonds, carriers, spins,
        core.film * np.full(2, scenarios.crystal_field),
        scenarios.current_direction * np.full(2, scenarios.drift_speed),
        np.full(2, scenarios.time_step), scenarios.damping, 0.0, 1, scenarios.seed))
    line("noise", noise)
    line("spins", spins)
    line("carriers", carriers)
    line("energy", core.energy(topology, carriers, applied, spins))
    line("effective_field", core.effective_field(topology, carriers, applied, spins))
    line("charges", core.charges(topology, spins))
    line("stepped", states[1])


def superfluid() -> None:
    from itertools import islice

    from examples.fluids.superfluid import core, scenarios

    mv = core.mv
    bulk, powder = scenarios.sound_curves()
    line("bulk_sounds", bulk)
    line("powder_sounds", powder)
    topology, coordinates, powder_triangles, pulse_profile = scenarios.cavity_scene(5, 3)
    vertices = (core.origin + mv(core.Upright, coordinates).dual()).field()
    areas, gradients, dual_areas = core.triangle_geometry(topology, vertices)
    line("dual_areas", dual_areas)
    stiffness = scenarios.liquid_stiffnesses()[scenarios.cavity_index]
    parcels, masses = scenarios.fluid_components()
    thermometer = stiffness(core.entropy)
    barometer = stiffness(parcels[scenarios.cavity_index].sum(axis=-1))
    line("thermometer", [(thermometer & core.mass).to_array(), (thermometer & core.entropy).to_array()])
    line("barometer", [(barometer & core.mass).to_array(), (barometer & core.entropy).to_array()])
    for name, run in (("pulse", scenarios.heat_pulse), ("heater", scenarios.steady_heater)):
        states = islice(run(topology, vertices, powder_triangles, pulse_profile), 3)
        for frame, state in enumerate(states):
            line(f"{name}{frame}_mass", (mv.m & state).to_array())
            line(f"{name}{frame}_entropy", (mv.s & state).to_array())


def condensate() -> None:
    from examples.quantum.condensate import core, scenarios

    mv = core.mv
    n_rings, n_steps, stride = 6, 4, 2
    topology, coordinates = scenarios.trap_disk(n_rings)
    amplitudes, angles = scenarios.initial_cloud(coordinates)
    line("faces", topology.elements[2])
    line("coordinates", coordinates)
    line("amplitudes", amplitudes)
    line("angles", angles)
    topology, vertices, dual_areas, states = scenarios.trap_evolution(n_rings, n_steps, stride)
    line("dual_areas", dual_areas)
    for frame, wave in enumerate(states):
        line(f"wave{frame}", wave)
    turning = np.arctan2(coordinates[:, 1] - 0.3, coordinates[:, 0] - 0.2)
    vortex = ((mv.ab * (-turning / 2)).exp() >> mv.a).field()
    line("vortex_turns", core.triangle_windings(topology, vortex).scalar_product(~mv.ab))
    radii = np.array([0.1, 1.0, 8.0])
    line("vortex_counts", core.vortex_counts(topology, vertices, vortex, radii, scenarios.vortex_threshold))


def liquid_crystals() -> None:
    from numga import stack
    from examples.fluids.liquid_crystals import core, scenarios

    mv = core.mv

    def point_line(key, points) -> None:
        line(key, np.stack([np.asarray((plane & points).to_array()) for plane in (mv.x, mv.y)], axis=-1))

    def order_line(key, order) -> None:
        columns = [np.asarray((plane & order(axis)).to_array())
                   for axis in (mv.x.dual(), mv.y.dual()) for plane in (mv.x, mv.y)]
        line(key, np.stack(columns, axis=-1))

    topology, vertices = scenarios.film(7, scenarios.half_width)
    centres = mv.vector([[-scenarios.separation / 2 + 0.03, 0.07],
                         [scenarios.separation / 2 + 0.03, 0.07]]).dual()
    pair = core.defect_pair(vertices, centres, scenarios.core_radius, mv.xy * 0)
    wavevectors = mv.vector([[scenarios.wave_number, 0]])
    amplitudes = core.alignment(mv.x.dual()[None], 1.0)
    disordered = core.disordered_alignment(vertices, wavevectors, np.zeros(1), amplitudes, scenarios.softness)
    areas, gradients, dual_areas = core.triangles(topology, vertices)
    stiffness = core.elasticity(topology, areas, gradients)
    elastic, bulk = scenarios.elastic, scenarios.bulk
    molecular = core.molecular_field(stiffness, dual_areas, elastic, bulk, pair)
    activity = np.array([0.4])
    point_line("vertices", vertices)
    order_line("pair", pair)
    order_line("disordered", disordered)
    line("dual_areas", dual_areas.to_array())
    line("energy", core.free_energy(stiffness, dual_areas, elastic, bulk, pair).to_array())
    order_line("molecular", molecular)
    line("turn_slope", core.turn_slope(pair, molecular)(mv.xy).to_array())
    line("windings", (core.windings(topology, pair, mv.x.dual()) & mv.xy.dual()).to_array())
    turned = list(core.turn_relaxation(topology, stiffness, dual_areas, elastic, bulk, pair[None],
                                       scenarios.rotation_step, 2, 1))
    order_line("turned", turned[1][0])
    point_line("velocity", core.active_velocity(topology, areas, gradients, dual_areas, activity, pair[None])[0])
    order_line("rate", core.rate(topology, areas, gradients, dual_areas, stiffness, elastic, bulk, activity,
                                 pair[None])[0])
    driven = list(core.evolution(topology, areas, gradients, dual_areas, stiffness, elastic, bulk, activity,
                                 pair[None], scenarios.time_step, 2, 1))
    order_line("driven", driven[1][0])


if __name__ == "__main__":
    fixture = sys.argv[1]
    print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: {fixture}, by "
          "docs/research/experiments/numga_fluids_quantum_fixtures.py")
    {"mhd_sphere": mhd_sphere, "skyrmions": skyrmions, "superfluid": superfluid, "condensate": condensate,
     "liquid_crystals": liquid_crystals}[fixture]()
