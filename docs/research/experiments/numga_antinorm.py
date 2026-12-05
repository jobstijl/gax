"""numga's `dot` of each unit basis blade with itself, by orientation (the signed square of its antinorm),
and its `antinorm` (NaN where that square is negative): the table of `crates/gax/tests/antinorm.rs`.
Blades are named by their generators, in the order of the signature.
    NUMGA_REV=<rev> python -I numga_antinorm.py
"""
import os
import numpy as np
from numga import Algebra, NumpyContext, Orientation

ALGEBRAS = {"VGA2D": "x+y+", "PGA2D": "x+y+w0", "VGA3D": "x+y+z+", "PGA3D": "x+y+z+w0", "STA": "x+y+z+t-"}
ORIENT = {"ext": Orientation.extrinsic, "int": Orientation.intrinsic}
print("# numga", os.environ.get("NUMGA_REV", "unknown"))


def name_of(signature, mask):
    letters = signature[0::2]
    return "".join(letter for bit, letter in enumerate(letters) if mask >> bit & 1) or "1"


def first(value):
    # A structurally zero result has an empty kernel.
    return float((list(np.asarray(value.kernel).ravel()) + [0.0])[0])


for name, signature in ALGEBRAS.items():
    ga = Algebra(signature)
    context = NumpyContext(ga)
    for oname, orientation in ORIENT.items():
        for grade in range(ga.n_dimensions + 1):
            space = ga.gatype.oriented((ga.subspace.k_vector(grade),), (orientation,))
            masks = [int(m) for m in space.output_subspace.masks]
            row = []
            for i, mask in enumerate(masks):
                unit = np.zeros(len(masks))
                unit[i] = 1.0
                x = context.extensor(space, unit)
                with np.errstate(invalid="ignore"):
                    row.append(f"{name_of(signature, mask)}:{first(x.dot(x)):+.0f}:{first(x.antinorm()):.0f}")
            print(name, oname, "k=%d" % grade, " ".join(row))
