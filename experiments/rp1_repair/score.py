"""Common scorer: every method's output is scored here, in the same way.

space = "ltlf": output is an LTLf formula (S0, S1, MaxSAT, controls); it is
evaluated with `FiniteEval`; edit cost = TED(phi0, out); target cost =
TED(phi0, phi*).
space = "lasso": output is LTL over the lasso encoding (ATLAS, LTL-Sketcher); it
is evaluated with `LassoEval`; edit cost = TED(t(phi0), out); target cost =
TED(t(phi0), t(phi*)).

Fields:
- feasible: training positives accepted >= needP and negatives rejected >= needN
  (the arm's training sample);
- W: reference traces accepted by the output and rejected by phi0, / |R|;
- J = edit cost + lambda * W; J_target likewise for phi*;
- objective_success = feasible and J <= J_target (+1e-9);
- test_acc / test_tpr / test_tnr on the held-out test set labelled by phi*;
- equiv_target: Spot equivalence of the output with phi* ('equal',
  'different', 'unknown: ...'); for lasso outputs, restricted to encodings of
  nonempty single-event words.
"""

from __future__ import annotations

import numpy as np

from experiments.rp1_repair.core import (FiniteEval, LassoEval, from_str, size, ted,
                                         to_lasso_ltl, to_str)
from experiments.rp1_repair.data import equivalent_lasso, equivalent_ltlf


def score(task, arm_pos, arm_neg, out, space: str, check_equiv: bool = True):
    acts = task["acts"]
    phi0, phis = from_str(task["phi0"]), from_str(task["phi_star"])
    lam = task["lambda"]
    tau = task["tau"]
    needP = int(np.ceil((1 - tau) * len(arm_pos) - 1e-9))
    needN = int(np.ceil((1 - tau) * len(arm_neg) - 1e-9))
    Ev = FiniteEval if space == "ltlf" else LassoEval
    ref_rej0 = ~FiniteEval(task["ref"], acts).verdict(phi0)
    if space == "ltlf":
        base0, tgt = phi0, phis
    else:
        base0, tgt = to_lasso_ltl(phi0), to_lasso_ltl(phis)
    W_t = float((FiniteEval(task["ref"], acts).verdict(phis) & ref_rej0).sum()) / len(task["ref"])
    J_target = ted(base0, tgt) + lam * W_t
    res = {"J_target": J_target, "ted_target": ted(base0, tgt)}
    if out is None:
        res.update(has_output=False, feasible=False, objective_success=False)
        return res
    vp = Ev(arm_pos, acts).verdict(out)
    vn = Ev(arm_neg, acts).verdict(out) if arm_neg else np.zeros(0, bool)
    feasible = int(vp.sum()) >= needP and int((~vn).sum()) >= needN
    W = float((Ev(task["ref"], acts).verdict(out) & ref_rej0).sum()) / len(task["ref"])
    d = ted(base0, out)
    J = d + lam * W
    tp = Ev(task["test_pos"], acts).verdict(out)
    tn = ~Ev(task["test_neg"], acts).verdict(out)
    res.update(has_output=True, formula=to_str(out), size=size(out), feasible=bool(feasible),
               pos_accepted=int(vp.sum()), neg_rejected=int((~vn).sum()),
               ted=d, W=W, J=J, objective_success=bool(feasible and J <= J_target + 1e-9),
               test_tpr=float(tp.mean()), test_tnr=float(tn.mean()),
               test_acc=float((tp.sum() + tn.sum()) / (len(tp) + len(tn))))
    if check_equiv:
        if space == "ltlf":
            res["equiv_target"] = equivalent_ltlf(to_str(out), task["phi_star"], acts)
        else:
            res["equiv_target"] = equivalent_lasso(to_str(out), to_str(tgt), acts)
    return res
