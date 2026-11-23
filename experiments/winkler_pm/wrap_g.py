"""Variant models in Winkler et al.'s stated form G(psi_1 & ... & psi_n).

    python experiments/winkler_pm/wrap_g.py <models.json> <models_G.json>

Winkler et al. (appendix, PM set): "all of the form G(/\\_{i=1}^n psi_i) where
psi_i is an LTLf version of a Declare constraint". The DFA tools (ltlf2dfa, Lydia,
Spot) receive that formula literally. The root network and the progression
reference receive the constraints G(psi_i), using the LTLf validity
G(a & b) <-> G(a) & G(b); the roots are the top-level conjuncts of that
equivalent form. This changes the semantics relative to the plain Declare
conjunction (for example G(Init a) = G a), so it is a reading of the paper's
benchmark, not a Declare model; the Declare4Py translation check does not apply.
"""

from __future__ import annotations

import json
import sys


def main():
    src, dst = sys.argv[1:3]
    models = json.load(open(src))
    out = []
    for m in models:
        g = dict(m)
        g["id"] = m["id"] + "__G"
        g["formula"] = f"G({m['formula']})"
        g["constraints"] = [[name, f"G({f})"] for name, f in m["constraints"]]
        g["variant"] = "G-wrapped (Winkler et al. appendix form)"
        out.append(g)
    with open(dst, "x") as fh:
        json.dump(out, fh)
    print(f"{len(out)} models -> {dst}")


if __name__ == "__main__":
    main()
