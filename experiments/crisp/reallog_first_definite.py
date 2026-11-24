"""Real log: where the whole-model Spot DFA first issues a definite verdict.

python experiments/crisp/reallog_first_definite.py

For every case of BPIC 2017 (bpic2017_loan__i0.75__s0.8, one-hot over the 9
model propositions, other activities -> all false) run the Spot DFA of the
whole conjunction and record the first prefix at which its three-valued label
is definite (permanently violated or permanently satisfied), if any.
Not a timing run. Writes results/crisp/p1/derived/reallog_first_definite.{json,csv}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, setup_worker_env  # noqa: E402

setup_worker_env()
import numpy as np  # noqa: E402

from monitors import DFAMonitor  # noqa: E402
from worker import onehot  # noqa: E402

MODELS = REPO / "results/winkler_pm/models_i0.75__s0.8.json"
MODEL_ID = "bpic2017_loan__i0.75__s0.8"
OUT = REPO / "results/crisp/p1/derived"


def main():
    model = next(m for m in json.load(open(MODELS)) if m["id"] == MODEL_ID)
    atoms = tuple(f"a{i}" for i in range(9))
    z = np.load(REPO / "data/crisp/bpic2017_codes.npz")
    bits, lens = onehot(z["codes"], z["lengths"], len(atoms))
    dfa = DFAMonitor(model["formula"], atoms, "onehot")
    lab = dfa.labels(bits, lens)
    n = len(lens)
    valid = np.arange(bits.shape[1])[None, :] < lens[:, None]
    definite = (lab.three != 0) & valid
    has = definite.any(axis=1)
    first = np.where(has, definite.argmax(axis=1), -1)  # 0-based index of the deciding event
    kind = np.where(has, lab.three[np.arange(n), np.maximum(first, 0)], 0)
    # status codes in the table: 1 = permanently satisfied, 2 = permanently violated
    codes_seen = sorted(int(c) for c in np.unique(lab.three[valid]))
    pos = first + 1  # 1-based prefix length
    frac = np.where(has, pos / lens, np.nan)
    viol = has & (kind == 2)
    sat = has & (kind == 1)

    def q(v):
        return {p: float(np.percentile(v, p)) for p in (10, 25, 50, 75, 90)} if len(v) else {}

    res = {
        "model": MODEL_ID, "cases": int(n), "dfa_states": int(dfa.table.n_states),
        "three_codes_seen": codes_seen,
        "accepted_at_end": int(lab.final.sum()),
        "definite_before_or_at_end": int(has.sum()),
        "permanently_violated": int(viol.sum()),
        "permanently_satisfied": int(sat.sum()),
        "undecided_at_end": int((~has).sum()),
        "undecided_at_end_accepted": int(((~has) & lab.final).sum()),
        "violated_cases_rejected_at_end": int((viol & ~lab.final).sum()),
        "rejected_at_end": int((~lab.final).sum()),
        "first_definite_prefix_len_violated": q(pos[viol]),
        "first_definite_fraction_of_case_violated": q(frac[viol]),
        "first_definite_at_last_event_violated": int((viol & (pos == lens)).sum()),
        "events_saved_if_stop_at_first_definite": int((lens - pos)[has].sum()),
        "events_total": int(lens.sum()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reallog_first_definite.json").write_text(json.dumps(res, indent=1))
    hist = np.bincount(pos[viol], minlength=int(lens.max()) + 1)
    lines = ["prefix_len,cases_first_definite_violated"] + [f"{i},{c}" for i, c in enumerate(hist) if c]
    (OUT / "reallog_first_definite.csv").write_text("\n".join(lines) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
