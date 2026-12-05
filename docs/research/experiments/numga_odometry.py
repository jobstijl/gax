"""Export numga's `estimation/odometry` on two of its laps as a fixture for the port
`estimation_odometry`: the pose graphs numga drew (its readings come from numpy's random stream,
which the port cannot reproduce) and what numga's Gauss-Newton makes of them.

The laps are the scenario's planar one (36 steps, seed 9) and the test's spatial one (6 steps,
seed 0), keys `plane_…` and `space_…`. Each line is `<key> <numbers…>`:

- `readings`: one row per reading (the steps in order, then the closing one from the first
  pose to the last), the logarithm `B` of its motor `± exp(B)`, in numga's bivector order,
  which is gax's: `yw wx xy` in PGA2D, `yz zx xy wx wy wz` in PGA3D; `reading_signs` holds the
  signs. A motor is written as the logarithm of whichever of it and its negative has the
  positive scalar part: the planar lap turns once around, so its closing reading and its last
  poses are near -1, where the logarithm of the motor itself loses half its digits (the slide's
  coefficients are divided by the sine of the half angle, 5e-7 for the closing reading).
- `reading_probes`: one row per reading, the coordinates of the probe point (1, 2) or (1, 2, 3)
  moved by the reading, read by pairings with the coordinate planes: no blade order enters, so
  the port checks its reading of the logarithms against them.
- `iterates`: the poses after each of numga's three full Gauss-Newton steps from dead
  reckoning, one row per pose and step, as logarithms with their `iterate_signs`;
  `optimum_probes` the probe point moved by each pose of the last.
- `gradient_scales`: the covariance-weighted squares of the gradient at dead reckoning and at
  the last iterate (numga's check is that the second is below 1e-12 of the first).
- `variances`: each pose's marginal covariance at the last iterate against the unit
  information, `uncertainty(unit_info).trace(0, 1)`.

`NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_odometry.py > examples/numga/fixtures/numga_odometry.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from examples import instantiate  # noqa: E402
from examples.estimation.odometry import scenarios  # noqa: E402
from numga import stack  # noqa: E402
from numga.algebras import PGA2D, PGA3D  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/estimation/odometry, the scenario's planar lap (seed 9) and the test's spatial lap (seed 0)")
print("# written by docs/research/experiments/numga_odometry.py; the format is in its header")


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def export(name, algebra, steps, seed, expected_order):
    core = instantiate(scenarios.core_module, algebra)
    mv = core.mv
    order = str(core.Twist.output_subspace)
    assert expected_order in order, order
    truth, dead_reckoning, readings, noises, topology, anchors, priors = scenarios.lap_survey(core, steps, seed)
    assert np.abs(truth[0].log().kernel).max() == 0.0
    weights, anchor_weights = noises.inverse(), priors.inverse()
    dimension = algebra.n_dimensions - 1
    planes = stack([getattr(mv, axis) for axis in "xyz"[:dimension]])
    probe = mv.point([1.0, 2.0, 3.0][:dimension])

    def coordinates(points):
        return (planes & (points / (mv.w & points))[..., None]).to_array()

    def signed_logs(key, motors):
        # The scalar part leads a motor's kernel.
        signs = np.where(motors.kernel[..., 0] < 0, -1.0, 1.0)
        logs = (motors * signs).normalized().log()
        miss = np.abs((logs.exp() * signs).kernel - motors.kernel).max()
        print(f"{name} {key}s: exp of the logarithm misses the motor by {miss:.1e}", file=sys.stderr)
        assert miss < 1e-13
        line(f"{name}_{key}s", logs.kernel)
        line(f"{name}_{key}_signs", signs)

    signed_logs("reading", readings)
    line(f"{name}_reading_probes", coordinates(readings >> probe))
    iterates = list(core.gauss_newton_iterates(
        dead_reckoning, readings, weights, topology, anchors, anchor_weights, 1.0, scenarios.n_full_steps,
    ))
    signed_logs("iterate", stack(iterates))
    poses = iterates[-1]
    line(f"{name}_optimum_probes", coordinates(poses >> probe))
    uncertainty = core.marginal_covariances(poses, noises, topology, priors, weights, anchor_weights)
    dead_gradient = core.objective_gradient(dead_reckoning, readings, weights, topology, anchors, anchor_weights)
    optimum_gradient = core.objective_gradient(poses, readings, weights, topology, anchors, anchor_weights)
    scales = [(uncertainty(g) & g).max().to_array() for g in (dead_gradient, optimum_gradient)]
    line(f"{name}_gradient_scales", scales)
    unit_info = core.body_covariance(1.0, 1.0).inverse()
    line(f"{name}_variances", uncertainty(unit_info).trace(0, 1).to_array())


export("plane", PGA2D, scenarios.planar_lap_steps(scenarios.n_plane_steps), scenarios.seed, "yw wx xy")
export("space", PGA3D, scenarios.spatial_lap_steps(scenarios.n_space_steps), 0, "yz zx xy wx wy wz")
