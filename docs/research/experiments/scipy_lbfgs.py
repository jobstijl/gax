"""Export scipy's L-BFGS-B minima as fixtures for gax's minimizer (ADR-069, `gax::minimize`).

scipy's `minimize(..., method="L-BFGS-B")` is what numga's freeform example calls and the
outside reference for `gax::minimize::Lbfgs`. The two are not the same iteration (scipy's line
search is Moré and Thuente's, gax's halves the step; scipy measures the gradient by its largest
coefficient, gax by the metric it is given), so the tests compare where they end, not how they
get there: the state and the value at the minimum, for the tolerances written here.

Three problems, each defined again in `crates/gax/tests/minimize.rs`:

* `quadratic`: 12 variables, `sum(d x^2) / 2 + c sum((x[i+1] - x[i])^2) / 2 - b . x`; the
  minimum is a linear solve, written out as `solve`.
* `valley`: Rosenbrock's chained valley in 6 variables, from the classic start.
* `chain`: six beads in space on stiff springs under their weight, the ends held by springs
  to two anchors (18 variables).

    python -m venv target/scipy-venv
    target/scipy-venv/bin/pip install numpy scipy
    target/scipy-venv/bin/python -I docs/research/experiments/scipy_lbfgs.py > crates/gax/tests/fixtures/scipy_lbfgs.txt
"""
import numpy as np
import scipy
from scipy.optimize import minimize

FTOL = 1e-14
GTOL = 1e-9


def quadratic():
    n = 12
    d = 1.0 + np.arange(n)
    c = 3.0
    b = np.sin(1.0 + np.arange(n))

    def f(x):
        steps = np.diff(x)
        value = 0.5 * np.sum(d * x * x) + 0.5 * c * np.sum(steps * steps) - b @ x
        gradient = d * x - b
        gradient[1:] += c * steps
        gradient[:-1] -= c * steps
        return value, gradient

    matrix = np.diag(d)
    for i in range(n - 1):
        matrix[i, i] += c
        matrix[i + 1, i + 1] += c
        matrix[i, i + 1] -= c
        matrix[i + 1, i] -= c
    return f, np.cos(1.0 + np.arange(n)), np.linalg.solve(matrix, b)


def valley():
    def f(x):
        a = 1.0 - x[:-1]
        w = x[1:] - x[:-1] ** 2
        value = np.sum(a * a + 100.0 * w * w)
        gradient = np.zeros_like(x)
        gradient[:-1] += -2.0 * a - 400.0 * w * x[:-1]
        gradient[1:] += 200.0 * w
        return value, gradient

    return f, np.array([-1.2, 1.0, -1.2, 1.0, -1.2, 1.0]), None


def chain():
    beads, stiffness, rest, weight, hold = 6, 1e3, 0.08, 0.981, 1e3
    left, right = np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.1, 0.0])

    def f(flat):
        x = flat.reshape(beads, 3)
        gradient = np.zeros_like(x)
        value = 0.0
        for i in range(beads - 1):
            link = x[i + 1] - x[i]
            length = np.linalg.norm(link)
            stretch = length - rest
            value += stiffness / (2.0 * rest) * stretch * stretch
            pull = stiffness / rest * stretch * link / length
            gradient[i + 1] += pull
            gradient[i] -= pull
        for i, anchor in ((0, left), (beads - 1, right)):
            off = x[i] - anchor
            value += 0.5 * hold * off @ off
            gradient[i] += hold * off
        value += weight * np.sum(x[:, 2])
        gradient[:, 2] += weight
        return value, gradient.reshape(-1)

    start = np.array([[0.1 * i, 0.02 * i, -0.05 * np.sin(0.7 * (i + 1))] for i in range(beads)])
    return f, start.reshape(-1), None


def numbers(values):
    return " ".join(repr(float(v)) for v in values)


print(f"# scipy {scipy.__version__}, numpy {np.__version__}: minimize(method='L-BFGS-B', ftol={FTOL}, gtol={GTOL})")
print("# per problem: the start, scipy's state and value at its minimum, its iterations and evaluations")
for name, problem in (("quadratic", quadratic), ("valley", valley), ("chain", chain)):
    f, start, solved = problem()
    found = minimize(f, start, jac=True, method="L-BFGS-B", options={"ftol": FTOL, "gtol": GTOL, "maxiter": 10000})
    assert found.success, found.message
    print(f"problem {name}")
    print(f"start {numbers(start)}")
    print(f"state {numbers(found.x)}")
    print(f"value {float(found.fun)!r}")
    print(f"gradient {float(np.max(np.abs(found.jac)))!r}")
    print(f"iterations {found.nit}")
    print(f"evaluations {found.nfev}")
    if solved is not None:
        print(f"solve {numbers(solved)}")
