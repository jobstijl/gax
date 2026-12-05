"""Export numga's simplicial topologies as fixtures for gax's constructors and operators
(`gax::mesh::Topology`: `chains`, `loops`, `product`, `grid`, `torus`, `rings`, `cone`, `border`,
`subset`, `off`, `complements`, `components`).

Each line is `<case> <key> <integers…>`. Per case: `vertices` (the count), `elements<k>` (the
`k`-simplices, `k + 1` vertices each, row after row), `facets<k>` and `signs<k>` (numga's
`boundary_indices[k - 1]` and `orientation[k - 1]`: the facets of each `k`-simplex and their
signs), `components` (numga's `n_components`), `euler` (its Euler characteristic, which leaves
out the vertices in no simplex), `oriented` (0 or 1) and, for an oriented pseudomanifold,
`interior` (the facets of two top simplices) with `opposites` (numga's `facet_opposites`: per
such facet the corner off it in the simplex that induces `+1` on it, then in the other). The
local tables are the cases
`complements_<n>_<m>` (key `table`: the corners off each `m`-simplex of an `n`-simplex, sub-simplex
after sub-simplex), and `off<n>_<m>` on a case reads `elements[n][:, complements]` simplex after
simplex, sub-simplex after sub-simplex.

    NUMGA_REV=<commit> python -I docs/research/experiments/numga_topology.py > crates/gax/tests/fixtures/numga_topology.txt
"""
import os

import numpy as np
from numga.topology import Simplicial, local_complements

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: numga/topology.py, Simplicial")
print("# written by docs/research/experiments/numga_topology.py; the format is in its header")


def line(case, key, values):
    print(case, key, *[int(v) for v in np.asarray(values).reshape(-1)])


def export(case, topology, offs=()):
    line(case, "vertices", [topology.n_vertices])
    for k in range(1, topology.n_dim + 1):
        line(case, f"elements{k}", topology.elements[k])
        line(case, f"facets{k}", topology.boundary_indices[k - 1])
        line(case, f"signs{k}", topology.orientation[k - 1])
    line(case, "components", [topology.n_components if topology.n_elements[-1] else 0])
    line(case, "euler", [topology.euler_characteristic if topology.n_elements[-1] else 0])
    line(case, "oriented", [topology.is_oriented])
    # The facets between two top simplices that run them opposite ways, and the corner of each
    # off the facet (numga leaves the others unset). In a path a vertex in no edge is "interior".
    counts = np.bincount(topology.boundary_indices[-1].ravel(), minlength=topology.n_elements[-2])
    idle = topology.n_dim == 1 and counts.min(initial=1) == 0
    if topology.is_oriented and counts.max(initial=0) <= 2 and not idle:
        line(case, "interior", topology.interior[-2])
        line(case, "opposites", topology.facet_opposites)
    for n, m in offs:
        # [N[n], width, n - m]: simplex, sub-simplex, corner off it.
        line(case, f"off{n}_{m}", topology.elements[n][:, local_complements(n, m).T])


chains, loops = Simplicial.chains, Simplicial.loops

# The paths.
export("chains_4", chains([4]))
export("chains_3_1_2", chains([3, 1, 2]))
export("chains_2_0_3", chains([2, 0, 3]))
export("loops_3", loops([3]))
export("loops_4_3", loops([4, 3]))

# The products: a periodic strip both ways, grids and tori of two to four axes, bases whose
# simplices are not sorted and not coherently wound, a path of several pieces.
export("strip_loops4_chains3", loops([4]).product(chains([3])))
export("strip_chains3_loops4", chains([3]).product(loops([4])))
export("grid_3_4", Simplicial.grid((3, 4)), offs=((2, 0), (2, 1), (1, 0)))
export("grid_2_3_3", Simplicial.grid((2, 3, 3)), offs=((3, 0), (3, 1), (3, 2), (2, 0), (2, 1)))
export("grid_2_2_2_2", Simplicial.grid((2, 2, 2, 2)), offs=((4, 0), (4, 1), (4, 2), (4, 3)))
export("torus_3_4", Simplicial.torus((3, 4)))
export("torus_3_3_4", Simplicial.torus((3, 3, 4)))
mixed = Simplicial(5, np.array([[2, 0, 1], [1, 3, 2], [4, 3, 2]]))
export("mixed", mixed)
export("mixed_x_chains3", mixed.product(chains([3])))
export("mixed_x_loops3", mixed.product(loops([3])))
export("chains3_x_pieces", chains([3]).product(chains([2, 3])))
turned = Simplicial(4, np.array([[1, 0], [1, 2], [3, 2]]))
export("turned_x_chains2", turned.product(chains([2])))

# The disk of rings, and its product with a loop (a solid torus).
export("rings_1_5", Simplicial.rings(1, 5))
export("rings_3_4", Simplicial.rings(3, 4))
export("rings_1_3_x_loops3", Simplicial.rings(1, 3).product(loops([3])))

# The cones.
export("cone_loops6", loops([6]).cone())
export("cone_mixed", mixed.cone())
octahedron = Simplicial(6, np.array(
    [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]))
export("cone_octahedron", octahedron.cone())
export("cone_cone_octahedron", octahedron.cone().cone())

# The borders: of a disk, a strip, a solid, a 4-dimensional grid, a Möbius strip (not oriented),
# a closed surface (none), simplices that are not wound alike.
mobius = Simplicial(8, np.array([
    [0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3], [4, 6, 7], [4, 7, 5], [6, 1, 0], [6, 0, 7]]))
pinched = Simplicial(5, np.array([[0, 1, 2], [0, 3, 4]]))
export("mobius", mobius)
export("pinched", pinched)
for name, topology in (
    ("grid_3_4", Simplicial.grid((3, 4))),
    ("rings_3_4", Simplicial.rings(3, 4)),
    ("strip_loops4_chains3", loops([4]).product(chains([3]))),
    ("grid_2_3_3", Simplicial.grid((2, 3, 3))),
    ("grid_2_2_2_2", Simplicial.grid((2, 2, 2, 2))),
    ("cone_octahedron", octahedron.cone()),
    ("mobius", mobius),
    ("mixed", mixed),
    ("octahedron", octahedron),
):
    export("border_" + name, topology.border)
export("border_border_grid_2_3_3", Simplicial.grid((2, 3, 3)).border.border)

# The subsets, by indices: top simplices, and simplices below the top.
grid = Simplicial.grid((3, 4))
solid = Simplicial.grid((2, 3, 3))
line("subset_grid_3_4_faces", "selection", [7, 2, 3, 11])
export("subset_grid_3_4_faces", grid.subset(np.array([7, 2, 3, 11]), 2))
line("subset_grid_3_4_edges", "selection", [0, 5, 4, 20, 9])
export("subset_grid_3_4_edges", grid.subset(np.array([0, 5, 4, 20, 9]), 1))
line("subset_grid_2_3_3_faces", "selection", [30, 1, 17, 2])
export("subset_grid_2_3_3_faces", solid.subset(np.array([30, 1, 17, 2]), 2))
line("subset_grid_2_3_3_tets", "selection", [23, 0, 5])
export("subset_grid_2_3_3_tets", solid.subset(np.array([23, 0, 5]), 3))

# The local corners off each sub-simplex.
for n in range(1, 5):
    for m in range(n):
        line(f"complements_{n}_{m}", "table", local_complements(n, m).T)
