# Possible Appendix Sections

Running list of candidate appendix material for the paper.

- **CILP encoding.** The Garcez & Zaverucha translation used throughout: one hidden unit per rule, weight/bias scheme realizing each Horn clause, the fixpoint of the evaluation phase recovered by iterating the forward pass. Fills the equivalence claims relied on in `4_rulerunner.tex` §Architecture (flat/structured encodings) and the crisp-network discussion. Sign→tanh adaptation remains future work;
  the active probabilistic extension instead uses justified arithmetic rules
  and is documented under [Q3](../q3/Q3_PROBABILISTIC_PLAN.md).
- **Counterexample represented as a recurrent network.** The nested-temporal counterexample (`4_rulerunner.tex` §The Nested-Temporal Limitation) ($F(a \land Xb)$) rendered in the CILP recurrent-network form, making concrete that the shared truth value is a shared neuron and the conflation is present in the network too (cf. the output-layer impossibility argument).

Both entries stay with **Paper A**. The second is now more important than it looks: it is
the network-level witness that the conflation is present in the CILP network itself, not only
in the rule system.

## Implemented in the draft (2026-10-03)

Both entries are now in `latex/cilp_encoding.tex`. The numeric witness is
`results/paper_cpu/cilp_witness.json`, replayed with
`python scripts/generate_cilp_witness.py --check`. It establishes equality of
the carried activation vectors after two cells and of complete label snapshots
after three, stronger than equality of the conflicting Next register alone.
