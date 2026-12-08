# Draft email to Winkler et al. (D7)

Dashboard draft, 2026-11-25. **Not sent.** The author edits and sends it.
Address it to the corresponding author of arXiv 2609.32912 (check the paper or
the arXiv page for the address), with the co-authors in copy if appropriate.

---

**Subject:** Process-mining instances from "Progression- vs Automata-based
Anticipatory Monitoring of LTL over Finite Traces"

Dear Dr. Winkler,

I am [name], [position] at [institution], working with [co-authors] on
finite-trace runtime monitoring. We read your paper (arXiv 2609.32912) with
great interest, in particular the process-mining evaluation, and we would like
to compare against it on exactly the same instances.

We tried to rebuild the PM set from the paper's description, using the IEEE
Task Force logs and Declare4Py, but the mining parameters and the
formula–trace pairs are not specified precisely enough for us to be confident
that our instances match yours. On our reconstruction both Lydia and Spot
build almost all automata, so we suspect the instances differ, and we would
rather use the originals than draw conclusions from our own version.

Would you be willing to share any of the following?

1. The LTLf formulas of the PM set (the roughly 36 Declare conjunctions), and,
   if possible, the trace identifiers and the formula–trace pairing.
2. The Declare4Py mining parameters you used (minimum support, itemset
   support, cardinality, vacuity).
3. The ProgMon implementation, or a binary, as mentioned in the supplementary
   material, together with the tool versions (BLACK, Lydia, Spot) and the
   timeout protocol.
4. A small clarification: the appendix describes the PM instances as
   G(ψ1 ∧ … ∧ ψn). Were the instances monitored in this form, or as the plain
   conjunction ψ1 ∧ … ∧ ψn?

We would of course cite the artifacts as you prefer and share our results with
you before publication.

Thank you very much for your time.

Best regards,
[name]
[affiliation]

---

Notes for the author (not part of the email):
- It deliberately does not mention our root network or any result in which we
  do better, and it reports the G-form question neutrally. Montali co-authors
  this paper and is a likely reviewer.
- "Both Lydia and Spot build almost all automata" is the only result it
  discloses (WS-A: Spot MTDFA 80/80, Lydia 79/80).
