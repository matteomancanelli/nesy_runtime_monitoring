# Results

Frozen raw evidence. Never overwrite it: new runs go to new folders, and only
derived tables may be regenerated. See [docs/EVIDENCE.md](../docs/EVIDENCE.md)
for what each folder supports. Archived grids (rq2–rq4, paper_cpu, the contract
study, and others) are at commit `831de90`.

| Folder | Content | Claim |
|---|---|---|
| `rq1/` | Exact semantic characterization of 4 monitor variants on 17 formulas. Check with `python experiments/rq1_semantic_characterization.py --check` | C1 |
| `q1_followup/` | 64-formula corpus, compactness grid, arrival-delay scenarios; source ZIPs | C1, C2 |
| `q3_capabilities/` | Probabilistic confidence, gradients and streaming; source ZIP | C4 |
| `q3_nesya/` | Official NeSyA audits, confidence, learning and 135 cost workers; source and compiler ZIPs | C4 |
| `declare_pilot/` | Root-factored network against ltlf2dfa/Lydia on 41 mined Declare models (`run1/`; `run1_big/` reruns the two largest models after the recursion fix) | C3 [pilot] |
