"""Evaluate formulas with the released ∂LTLf product evaluator (cross-check only).

Runs in its own process: the upstream package is also called ``src``.
Usage: python -I upstream_worker.py <DiffLTLf root> <in.pt> <out.pt>
"""

import sys

import torch

root, inp, outp = sys.argv[1:4]
sys.path.insert(0, root)
from src.logic.parser import LTLfParser  # noqa: E402
from src.logic.vectorized_eval_product import VectorizedEvaluator  # noqa: E402

job = torch.load(inp)
parser = LTLfParser()
out = {}
for fid, (formula, symbols, x) in job.items():
    try:
        ast = parser(formula)
        ev = VectorizedEvaluator(symbols, "cpu")
        ev.optimize(ast)
        mask = torch.ones(x.shape[:2], dtype=torch.bool)
        res = ev.evaluate(ast, x, mask)
        out[fid] = res[:, 0] if res is not None else "no-result"
    except Exception as e:  # report, do not hide
        out[fid] = f"{type(e).__name__}: {e}"
torch.save(out, outp)
