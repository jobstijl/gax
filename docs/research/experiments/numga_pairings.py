"""H3: what numga's pairing change (4e5f35cc, e51d487f) does to adjugates, traces and dots.
Run with the venv of each revision; prints one line per case with the coefficients, to be diffed.
    NUMGA_REV=<rev> python -I h3_pairings.py
"""
import os
import numpy as np
from numga import Algebra, NumpyContext, Orientation

ALGEBRAS = {"VGA2D": "x+y+", "PGA2D": "x+y+w0", "VGA3D": "x+y+z+", "PGA3D": "x+y+z+w0", "STA": "x+y+z+t-",
            "CGA2D-like": "x+y+n+m-", "R5": "x+y+z+u+v+"}
ORIENT = {"ext": Orientation.extrinsic, "int": Orientation.intrinsic}
print("# numga", os.environ.get("NUMGA_REV", "unknown"))

def homogeneous(ga, grade, orientation):
    return ga.gatype.oriented((ga.subspace.k_vector(grade),), (orientation,))

def fmt(kernel):
    return " ".join(f"{v:+.12f}" for v in np.asarray(kernel).ravel())

for name, signature in ALGEBRAS.items():
    ga = Algebra(signature)
    context = NumpyContext(ga)
    n = ga.n_dimensions
    rng = np.random.default_rng(7)
    scalar = homogeneous(ga, 0, Orientation.extrinsic)
    antiscalar = homogeneous(ga, n, Orientation.intrinsic)
    unit_antiscalar = context.extensor(antiscalar, np.ones(1))
    for oname, orientation in ORIENT.items():
        for grade in range(n + 1):
            space = homogeneous(ga, grade, orientation)
            size = len(space.output_subspace)
            # a gradient: the form Scalar+ <- space, turned into an element by its adjugate on the unit antiscalar
            slope = context.extensor(ga.gatype((scalar, space)), rng.normal(size=(1, size)))
            try:
                element = slope.adjugate()(unit_antiscalar)
                print(f"gradient {name} {oname} k={grade} -> {element.gatype}: {fmt(element.kernel)}")
            except Exception as error:
                print(f"gradient {name} {oname} k={grade}: {type(error).__name__}")
            # a map of the kind into itself and its adjugate
            operator = context.extensor(ga.gatype((space, space)), rng.normal(size=(size, size)))
            try:
                print(f"adjugate {name} {oname} k={grade}: {fmt(operator.adjugate().kernel)}")
                print(f"twice {name} {oname} k={grade}: {fmt((operator.adjugate().adjugate() - operator).kernel)}")
            except Exception as error:
                print(f"adjugate {name} {oname} k={grade}: {type(error).__name__}")
            # dot of two values of the kind
            a = context.extensor(space, rng.normal(size=size))
            b = context.extensor(space, rng.normal(size=size))
            try:
                print(f"dot {name} {oname} k={grade}: {fmt(a.dot(b).kernel)}")
            except Exception as error:
                print(f"dot {name} {oname} k={grade}: {type(error).__name__}")
            # the trace of a form over the kind and its complement
            for cname, corient in ORIENT.items():
                complement = homogeneous(ga, n - grade, corient)
                form = context.extensor(ga.gatype((scalar, space, complement)),
                                        rng.normal(size=(1, size, len(complement.output_subspace))))
                try:
                    print(f"trace {name} {oname} k={grade} with {cname}: {fmt(form.trace(1, 2).kernel)}")
                except Exception as error:
                    print(f"trace {name} {oname} k={grade} with {cname}: {type(error).__name__}")
