"""Fixtures from numga's meshed thermodynamics examples, for the ports in examples/numga.

Each fixture is printed to stdout; run from anywhere, with the venv of the numga revision
named and the path of its clone (the examples are not installed with the package):

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I numga_thermodynamics_fixtures.py thermocouple \
        > examples/numga/src/bin/thermodynamics_thermocouple/fixture.txt
    … rubber_band > examples/numga/src/bin/thermodynamics_rubber_band/fixture.txt
    … magnetotransport > examples/numga/src/bin/thermodynamics_magnetotransport/fixture.txt

thermocouple: the coarse hairpin (spacing 0.1) as numga's test builds it, with scipy's
triangles, which cut the grid's square cells otherwise than the port's own triangulation
(the dual cells' areas, and with them the transient, depend on the cut), and the two
readings over six frames.

rubber_band: the band after settling for a few steps, and the lamp's and the hand's runs
over two strides from there: every vertex's place, entropy and temperature. numga's test
of this example asserts nothing, so this is the port's check against numga.

magnetotransport: the bar's and the ring's readings at three balances of the sweep, on
numga's meshes (their Delaunay triangulations have no ties, so the port's own triangles
are the same set).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])


def number(value) -> float:
    return float(np.asarray(getattr(value, "kernel", value)).ravel()[0])


def row(*values) -> str:
    return " ".join(f"{float(v):.17g}" for v in values)


def thermocouple() -> None:
    from numga import stack
    from examples.thermodynamics.thermocouple import scenarios
    from examples.util import shapes

    n_frames = 6
    topology, vertices, metals, first_foot, second_foot, junction = scenarios.hairpin(0.1)
    places = shapes.read(vertices.batch(), stack((scenarios.mv.x, scenarios.mv.y)))
    faces = topology.elements[2]
    loss_map, storage_map = scenarios.operators(topology, vertices, metals, second_foot)
    states = [state for state, _ in zip(
        scenarios.states(topology, loss_map, storage_map, first_foot, second_foot, junction), range(n_frames))]
    voltage, cooling = scenarios.readings(topology, second_foot, junction, states)
    print(f"places {len(places)}")
    for place in places:
        print(row(*place))
    print(f"faces {len(faces)}")
    for face in faces:
        print(" ".join(str(int(v)) for v in face))
    print(f"readings {n_frames}")
    for v, c in zip(np.asarray(voltage.kernel).ravel(), np.asarray(cooling.kernel).ravel()):
        print(row(v, c))


def rubber_band() -> None:
    from examples.thermodynamics.rubber_band import core, scenarios

    mv = core.mv
    n_settling, n_strides = 5, 2
    topology, in_weight, states = scenarios.engine_and_pull(n_settling)
    print(f"faces {len(topology.elements[2])}")
    for face, weight in zip(topology.elements[2], in_weight):
        print(" ".join(str(int(v)) for v in face), int(weight))
    readers = (mv.x, mv.y, mv.s)
    for frame, runs in zip(range(n_strides + 1), states):
        for name, (points, temperatures, _) in zip(("lamp", "hand"), runs):
            columns = [np.asarray((reader & points).kernel).ravel() for reader in readers]
            columns.append(np.asarray(temperatures.kernel).ravel())
            print(f"{name}{frame} {len(columns[0])}")
            for values in zip(*columns):
                print(row(*values))


def magnetotransport() -> None:
    from examples.thermodynamics.magnetotransport import scenarios

    frames = [0, scenarios.n_frames // 4, scenarios.n_frames // 2]
    bar_topology, bar_vertices, left, right, plus_probes, minus_probes = scenarios.bar(4, 12)
    ring_topology, ring_vertices, inner, outer = scenarios.ring(3, 16)
    magnetic, densities = scenarios.magnetic[frames], scenarios.densities[frames]
    bar_states = list(scenarios.conductor_states(
        bar_topology, bar_vertices, left, right, scenarios.length, magnetic, scenarios.carriers, densities))
    ring_states = list(scenarios.conductor_states(
        ring_topology, ring_vertices, inner, outer, 1 - scenarios.inner_radius, magnetic, scenarios.carriers,
        densities))
    readings = scenarios.bar_readings(bar_topology, plus_probes, minus_probes, bar_states)
    resistances = scenarios.ring_resistances(ring_topology, inner, outer, ring_states)
    print("faces 1")
    print(len(bar_topology.elements[2]), len(ring_topology.elements[2]))
    print(f"bar {len(frames)}")
    for values in zip(*(np.asarray(reading.kernel).ravel() for reading in readings)):
        print(row(*values))
    print(f"ring {len(frames)}")
    for value in np.asarray(resistances.kernel).ravel():
        print(row(value))


if __name__ == "__main__":
    fixture = sys.argv[1]
    print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: {fixture}, by "
          "docs/research/experiments/numga_thermodynamics_fixtures.py")
    {"thermocouple": thermocouple, "rubber_band": rubber_band, "magnetotransport": magnetotransport}[fixture]()
