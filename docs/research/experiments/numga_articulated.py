"""Export numga's `mechanics/articulated` (Brax's humanoid in reduced coordinates) as a
fixture for the port `mechanics_articulated`: the model, the dynamics at a moving state, the
ground contact, and the dropped humanoid's trajectory.

Each line is `<key> <numbers…>`. Everything is a number read by a pairing, so that no blade
order or sign convention enters. With the planes `w x y z` and the points dual to them:
a point by the planes (`plane & point`, four numbers); a rate (an extrinsic line) by the joins
of two of the points (`rate & (a.dual() & b.dual())`, the pairs `wx wy wz xy xz yz`); a forque
(an intrinsic line) by the meets of two of the planes (`(a ^ b) & forque`, the same pairs); a
joint's force by `1 & force`; an inertia or a contact's map by the meets on both sides
(`(a ^ b) & map(c ^ d)`, six by six, the output's pair first); a quadric by the points on both
sides (`map(b.dual()) & a.dual()`, four by four); a motor by where it carries the origin and
the three points a unit from it along `x`, `y` and `z`.

The states have numga's leading axis of robots, here one. `NUMGA_CLONE` names a clone of numga:

    NUMGA_REV=<commit> NUMGA_CLONE=<clone> python -I docs/research/experiments/numga_articulated.py > examples/numga/fixtures/numga_articulated.txt
"""
import os
import sys
from functools import partial

import numpy as np

sys.path.insert(0, os.environ["NUMGA_CLONE"])
from numga import stack  # noqa: E402
from examples.mechanics.articulated import core, scenarios  # noqa: E402

print(f"# numga {os.environ.get('NUMGA_REV', 'unknown')}: examples/mechanics/articulated, the humanoid dropped on the ground")
print("# written by docs/research/experiments/numga_articulated.py; the format is in its header")

mv = core.mv
planes = (mv.w, mv.x, mv.y, mv.z)
pairs = [(a, b) for i, a in enumerate(planes) for b in planes[i + 1:]]
meets = [a ^ b for a, b in pairs]
joins = [a.dual() & b.dual() for a, b in pairs]
corners = mv.point(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]))
one = mv.scalar([1.0])


def number(value):
    """The one coefficient of a scalar-valued result (nothing where it is structurally zero)."""
    kernel = np.asarray(value.kernel)
    return kernel[..., 0] if kernel.shape[-1] else np.zeros(kernel.shape[:-1])


def line(key, values):
    print(key, *[repr(float(v)) for v in np.asarray(values).reshape(-1)])


def points(point):
    return np.stack([number(plane & point) for plane in (mv.x, mv.y, mv.z, mv.w)], axis=-1)


def rates(rate):
    return np.stack([number(rate & join) for join in joins], axis=-1)


def forques(forque):
    return np.stack([number(meet & forque) for meet in meets], axis=-1)


def forces(force):
    return number(one & force)


def maps(inertia):
    return np.stack([np.stack([number(a & inertia(b)) for b in meets], axis=-1) for a in meets], axis=-2)


def quadrics(surface):
    duals = [plane.dual() for plane in planes]
    return np.stack([np.stack([number(surface(b) & a) for b in duals], axis=-1) for a in duals], axis=-2)


def motors(motor):
    return np.stack([points(motor >> corner) for corner in corners], axis=-2)


def state_lines(key, state):
    motor, rate, angles, speeds = state
    line(f"{key}_motor", motors(motor))
    line(f"{key}_rate", rates(rate))
    line(f"{key}_angles", number(angles))
    line(f"{key}_speeds", number(speeds))


# The readings themselves, of numga's named elements: the points a unit along each axis, a
# downward direction, and the turn about `z`.
line("corners", points(corners))
line("down", points(-mv.z.dual()))
line("spin", rates(mv.xy))

# The model.
topology, carriers, origins, n_generations = scenarios.humanoid()
line("edges", np.asarray(topology.elements[1]))
line("carriers", carriers)
line("n_generations", [n_generations])
tree, home_axes, inertias, mass_points = scenarios.humanoid_model()
_, _, _, centres, radii = scenarios.home_pose()
line("home_axes", rates(home_axes))
line("inertias", maps(inertias))
line("mass_points", points(mass_points))
line("centres", points(centres))
line("radii", radii)
gravity = -mv.z.dual() * scenarios.gravity_strength
stiffness, damping = scenarios.hinge_parameters()
hinge_stiffness = stiffness * core.Scalar.dual()
hinge_damping = damping * core.Scalar.dual()
low_stops, high_stops, stop_raw = scenarios.stop_parameters()
stop_stiffness = stop_raw * core.Scalar.dual()
ground, surfaces, contact_stiffness, ground_damping, ground_friction = scenarios.ground_parameters()
line("surfaces", quadrics(surfaces))
line("hinge", forces(hinge_stiffness(one)))

energy = partial(
    core.mechanical_energy, tree, home_axes, inertias, mass_points, gravity, hinge_stiffness,
    low_stops, high_stops, stop_stiffness, ground, surfaces, contact_stiffness)
step_fn = partial(
    core.drop_step, tree, home_axes, inertias, mass_points, gravity, hinge_stiffness, hinge_damping,
    low_stops, high_stops, stop_stiffness, ground, surfaces, contact_stiffness, ground_damping,
    ground_friction)

# The drop: numga's frames, four steps apart, and their energies.
states = list(core.trajectory(step_fn, scenarios.initial_drop_state(), scenarios.dt, scenarios.n_steps, scenarios.n_frames))
line("energies", np.stack([number(energy(state)) for state in states]))
for frame in (0, 1, 5, 10, 20, 40, 59):
    state_lines(f"frame_{frame}", states[frame])

# The dynamics at a moving state in contact (frame 20): the links' motors, the round trip of
# numga's test, the mass matrix, the forward dynamics of given loads, and the ground's contact.
moving = states[20]
motor, rate, angles, speeds = moving
link_motors = core.forward_kinematics(tree, home_axes, motor, angles)
line("link_motors", motors(link_motors.batch()))
weights = gravity & (link_motors >> mass_points)
line("weights", forques(weights))
forque, joint_forces = core.inverse_dynamics(
    tree, home_axes, inertias, link_motors, rate, speeds, rate, speeds, weights)
line("inverse_forque", forques(forque))
line("inverse_forces", forces(joint_forces))
root_block, coupling, joint_block = core.mass_matrix(tree, home_axes, inertias, link_motors)
line("root_block", maps(root_block))
line("coupling", np.stack([forces(coupling(meet)) for meet in meets], axis=-1))
n_joints = len(scenarios.joint_bodies)
units = mv.scalar(np.eye(n_joints)[:, None, :, None]).field()
line("joint_block", forces(joint_block(units)))
acceleration, accelerations = core.forward_dynamics(
    tree, home_axes, inertias, link_motors, rate, speeds, joint_forces * 0.25, weights)
line("forward_acceleration", rates(acceleration))
line("forward_accelerations", number(accelerations))
axes = (tree[1] * link_motors) >> home_axes
link_rates = (tree[3] * core.spdiag(axes * core.Scalar))(speeds) + rate
line("link_rates", rates(link_rates))
pushes, contact_damping_maps, contact_stiffness_maps = core.ground_contact(
    tree[4], ground, surfaces, contact_stiffness, ground_damping, ground_friction, link_motors, link_rates)
line("contact_pushes", forques(pushes))
line("contact_damping", maps(contact_damping_maps))
line("contact_stiffness", maps(contact_stiffness_maps))

# Free flight (numga's throughput scene): the joint speeds numpy drew, and the state after
# eight steps.
flight = scenarios.flight_state(1)
line("flight_speeds", scenarios.flight_speeds())
free_fn = partial(
    core.free_step, tree, home_axes, inertias, mass_points, gravity, hinge_stiffness, hinge_damping)
state_lines("flight_8", core.advance(free_fn, flight, scenarios.dt, 8))
