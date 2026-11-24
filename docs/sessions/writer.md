# Writer session log

Owner: WRITER session. It owns `overleaf/` and this file only.
Started 2026-11-23. Repo HEAD `5842ca8`. `git diff -- overleaf/` was empty
at the start, so `overleaf/` matches HEAD and there are no uncommitted
coauthor edits. Existing author notes are kept as they are:
- `5_crisp.tex:163`: red TODO on the cost protocol;
- `app_proofs.tex:3`: "Need another pass";
- `2_background.tex`: TODOs on RVLTL and on NeSy related work.

Sources read: CLAUDE.md, ROADMAP.md (§2, §4–§7), docs/EVIDENCE.md,
docs/RELATED_WORK.md, docs/theory/* (root_factorization and
fuzzy_exactness in full, the rest by structure), docs/reports/* (SUMMARY,
DIRECTION-codex, WS-A, WS-B, REVIEW in full, the rest in part), and the
whole draft. `docs/sessions/BOARD.md` does not exist.

Evidence tags used below:
- **[E]**: the number is in EVIDENCE.md, a proof is in docs/theory/, or I
  recomputed it from a frozen CSV.
- **[prov: X]**: the number is only in report X and not yet merged. It will
  go into the paper marked as provisional.

---

## 0. Flags for the author (before any writing)

1. **IJCAI's generative-AI policy.** DIRECTION-codex §5 reports that IJCAI
   2027 requires authors to write their own submission text and limits LLM
   use to polishing author-written text. I have **not** checked that page
   myself (ijcai.org/generative_ai_policy). If the report is right, my
   drafting the paper as "first author" may conflict with the policy for the
   IJCAI track. Please check it before D1. Possible ways of working:
   - I produce outlines, claim-to-evidence maps, figures, tables and
     checking passes, and you write the prose;
   - or I draft and you rewrite.

   Either way, the policy may require a disclosure. ICML's policy should be
   checked too.
2. **Deadlines (from DIRECTION-codex, not checked by me).**
   - IJCAI: abstract 4 Jan, paper 11 Jan.
   - ICML: abstract 14 Jan, paper 22 Jan.

   Both are 23:59 AoE. IJCAI allows 7 body pages.
3. **Nothing in the reports is merged yet.** Every WS-A, WS-B, REVIEW and
   H7b number is therefore provisional under your rule, including the
   real-log rebuild and all of T3's measured gaps. T3's *proof* sits in
   docs/theory/, but its status is "proof sketch" and Codex lists two
   corrections to the checker. I treat it as provisional until a full proof
   lands (request R5).
4. **Double-blind review.** DeepDFA (Matteo) and the RuleRunner papers have to
   be cited in the third person. Neutral framing of DeepDFA matters doubly
   because it is our own line.

---

## 1. Audit of the current draft

Overall verdict:
- About 55% of the technical text is still correct and reusable: the
  background on LTLf and verdicts, the defect, the bounded-event and
  progression repairs, and the proofs.
- The framing ("a comparison of three paradigms"), the contribution list
  and the experiments section are stale.
- Five references are undefined.
- None of T1, T2, T3, the real-log rebuild, the pilot or the C4 material is
  in the draft.
- The body runs to 20 pages in the single-column `article` layout
  (references start on p. 21 of `main.pdf`). That is well over a 7-page
  two-column budget; my rough estimate is 1.5–2×, not measured.

### main.tex
- **Stale.**
  - The title is the old comparison framing.
  - The abstract is a TODO.
  - The file uses the `article` class with `plain` bibliography, not a venue
    template.
- **Missing.**
  - `tables.tex` is not `\input`. `tab:rq1-summary` and `tab:rq1-witnesses`
    are orphaned, although `5_crisp.tex:117` says the witnesses are "reported
    in the appendix".
  - There is no `\todo` or "provisional" macro yet. I propose
    `\provisional{<report>}{text}`, which renders red and logs to a list, in
    `preamble.tex`.
- **Undefined references in compiled text:**
  - `sec:q3-capabilities` (1_introduction, 5_crisp:53);
  - `sec:experiments` (4_rulerunner:26);
  - `sec:conclusion` (5_crisp:55; 7_conclusion has no label);
  - `sec:deepdfa-alphabet` (5_crisp:13; its label is inside a `comment`
    block);
  - `fig:rulerunner-cpu-costs` (5_crisp:352; the figure is commented out);
  - `sec:exp-representation` (only inside a comment block).

### 1_introduction.tex
- **Still correct.**
  - Paragraph 3 (lines 9–10): "which semantic guarantees survive the
    compilation" is the right question for the new paper.
  - The closing scope sentence on GPU, perception and adaptation.
- **Stale or contradicted.**
  - Line 8 says symbolic techniques have "difficulty in dealing with the
    increasing growth of big data". This is unsupported, and the evidence now
    cuts the other way:
    - symbolic DFA is fastest on crisp CPU [E];
    - Spot MTDFA builds 80/80 rebuilt real-log models [prov: WS-A].

    Remove it.
  - Lines 12–15: "a systematic comparison of three paradigms" is the old
    scope.
  - The four contribution bullets (17–22):
    - bullet 3 refers to the arrival-clock and factored-control material,
      which the draft no longer contains;
    - bullet 4 points to a section that does not exist.
  - "including its proposed use of parallel neural computation" (line 12)
    invites a GPU reading. Drop it or qualify it (no GPU claims).
  - Typos: "evniroments", "suffer for some", "most popular tool".
- **Missing.**
  - C1 corpus scale.
  - Root factorization (C3).
  - The exactness map (C4).
  - The honest null on real-log separation.
  - Positioning against NeSyA, ∂LTLf, T-ILR and Winkler et al.
  - An explicit statement of verdict contracts.

### 2_background.tex
- **Still correct.**
  - LTLf syntax and semantics (§2.1).
  - Empty-trace conventions (lines 51–52: `F⊤` holds exactly on nonempty
    traces, `G⊥` on the empty trace). These match T2's continuation alphabet
    Σ\* including ε.
  - The DFA, trap and accepting-sink verdict paragraph (§2.3) and the
    definition of prefix soundness. This is the backbone of the verdict
    contracts.
- **Stale or too long.**
  - §2.2 (an overview of finite-trace logics: LTL∓, LTL₃, LDLf, PPLTLf,
    LTLf^MT, plus a TODO for RVLTL) takes about half a page and is peripheral.
  - Keep two sentences: the FLTL/LTLf equivalence for RuleRunner, and LTL₃
    for anticipatory verdicts. Move the rest to the journal version.
  - Notation: the draft writes Weak Next as `W`, the theory notes as `WX`.
    Pick one.
- **Missing.**
  - A named distinction between the **stop-now** verdict ("would accept if
    the trace ended now") and **permanent** verdicts. Claim discipline
    depends on it, and the draft only implies it.
  - Declare templates, needed for the pilot, the real logs and C4.
  - Input laws (Bernoulli versus categorical/one-hot). Every soft-input claim
    has to name its law (WS-B).
  - The deployment alphabet Σ ⊆ 2^A (one-hot versus unrestricted). T2 and the
    review (E3) show that verdict exactness depends on it.
  - §2.4 "NeSy Monitoring" is an empty TODO.

### 3_deepdfa.tex
- **Still correct.**
  - The crisp DeepDFA recurrence.
  - The soft-observation update under independent Bernoulli atoms across time.
  - The sentence that the score is the probability of the *completed* trace
    and "does not by itself define a three-valued online verdict". This is
    good discipline; keep it.
  - The NeSyA WMC remark.
- **Stale.**
  - A full section on DeepDFA "as a paradigm" belongs to the old comparison
    scope.
  - In the new paper, automata appear in three roles:
    - the crisp baseline (C2 costs);
    - the **joint-belief level** of the exactness map, shared with NeSyA;
    - related work for learnability.
  - Compress it to about 0.3 page inside the background ("Automaton monitors:
    DFA, DeepDFA, NeSyA").
- **Missing.**
  - The categorical law. The valuation weight `w_p(σ)` is only valid under
    Bernoulli atoms. Under one-hot classes the joint belief must sum over
    classes, not over subsets.

### 4_rulerunner.tex
- **§4.1 Architecture: correct.** Keep a compressed version. The flat and
  structured encodings are one sentence each.
- **Shared-register conflation (lines 30–129): correct, and this is C1.**
  - The F(a∧b) and F(a∧Xb) example, the two run tables and the state-collision
    argument (σ_A and σ_B reach the same active-rule set) all agree with
    `docs/theory/nested_temporal_limitation.md`.
  - **Wording.** "The conflation cannot be repaired at the output layer" (125)
    is true as a statement about readouts of *this* state. Rephrase it per
    CLAUDE.md:
    - an *instance-alignment obstruction* of the published state space;
    - no readout of that state separates σ_A from σ_B;
    - not an impossibility result for fixed recurrent monitors (progression
      is itself one).

    The theory note's "cannot be repaired without abandoning the
    architecture" must not be carried into the paper.
  - **Space.** The two run tables take about 0.6 page. Replace them with one
    figure: the collision trace plus the two residual sequences from §4.3,
    which are the same example.
  - **Missing.**
    - Corpus scale [E]: refuted on 44/64 formulas, 43/64 with single events,
      and the published excerpt fails on `[pay, pre]`. The paragraph sits
      commented out at `5_crisp.tex:357`.
    - The failed invariant in the original correctness proof (theory note §4).
      DIRECTION-codex recommends giving the shortest witnesses together with
      the failed invariant.
- **Correct fragment F_RR, Theorem 1 and the certifier C_RR: correct.**
  - The proof is in app_proofs, and the 17-formula table reproduces from
    `results/rq1/rq1_characterization.csv`. I recounted it:
    - original 9/9/9/9;
    - bounded default 15/15/15/12;
    - bounded exact-online 15/15/15/15;
    - progression 17/17/17/17.
- **§4.2 Bounded horizon: correct.**
  - Lemma, Theorem 2 and its corollary are proved.
  - **Defect.** Theorem 3 (exact-online extrapolation, line 290) is stated
    about a composite-state head whose definition is inside `\begin{comment}`
    (lines 249–288). The theorem is currently about an undefined object.
    Restore a three-sentence definition.
  - **Missing.** Bounded admission covers 36/64 of the corpus [E].
- **§4.3 Progression: correct.**
  - The progression rules match `root_factorization.md`, including
    `prog(Xφ) = φ ∧ F⊤`, and Theorem 4 is proved.
  - The factored-form paragraph (356–365) is where **T1** belongs. Its F a₁ ∧ …
    ∧ F aₙ example (2ⁿ residuals against n roots) matches T1.
  - **Stale or overclaimed.** Early verdict (384) and "exact early verdicts …
    classify them by reachability" (406):
    - the aggregate head is exact only for unrestricted valuations Σ = 2^A;
    - on one-hot inputs it is sound but can be late or never fire (REVIEW
      E3b; `G(!(a&b))` stays UNDECIDED after `a`).

    Needs a qualifier.
  - **Missing.**
    - T1 as a proposition: the residual invariant, the additive local-circuit
      size, and linearity under bounded templates *and* bounded guard width
      (a hidden 2^{k_r} factor, REVIEW E4). The root-union identity is to be
      called a lemma (it holds by definition, REVIEW E1).
    - T2: permanent satisfaction exact, permanent violation sound but
      incomplete, with the minimal counterexample `X true ∧ WX false` plus a
      Declare instance: response(a,b) ∧ not_succession(c,b) after ⟨c,a⟩.
    - The dependence of labels on the alphabet: labels are not local to a
      root.
    - Credit to Maggi et al. 2011 (local automata) and Bauer & Falcone 2016.
      Present the incompleteness as the known conflict limit of local
      automata.
- **"The cost of the repair" and "the counterexample revisited": correct.**
  Merge the counterexample part into the collision figure.

### 5_crisp.tex
- **§5.1 Structural weaknesses (12–17): mostly correct.**
  - The doubly exponential worst case and the 2^{|P|} dense tensor.
  - It references the missing `sec:deepdfa-alphabet`.
- **Construction ladder (Fig.):** valid as an admission-routing figure.
  Probably cut for space, or turn it into one row of the verdict-contract
  table.
- **Capability matrix (Table): stale in four places.**
  - The "Soft inputs" and "Differentiable" columns are ✗ for every RuleRunner
    row. The arithmetic extension does admit soft inputs on a certified
    fragment and has gradients [E]. Sign-activated CILP has exact crisp
    semantics and no useful gradients; the table must keep those two apart.
  - "Exact online ✓" for eager progression needs the Σ = 2^A qualifier.
  - It has no columns for stop-now, permanent-satisfaction or
    permanent-violation guarantees.
  - It has no rows for root-factored progression, NeSyA, ∂LTLf or
    Winkler/ProgMon.

  Recommendation: rebuild it as **Table 1 (verdict contracts and the map)**,
  seeded from RELATED_WORK §1.
- **Semantic validation (117): correct [E].**
- **Decision-delay table: correct [E].** It matches the archived
  `results/rq2/rq2_decision_summary.csv` at `831de90`:
  - 0%, 50%, 100% and 39.2% delayed decisions;
  - maximum ℓ of 0, 1, 5 and 1.
- **Costs (§5.3): numbers traceable but problematic.**
  - Tables `tab:cost-repairs`, `tab:streaming` and `tab:cpu-automata` come
    from archived rq2, rq2_streaming, rq4 and paper_cpu at `831de90` (status
    [E], archived).
  - The coauthor TODO (163) is right: the protocols differ (L, b, Python
    version, threads).
  - DFA construction is ltlf2dfa/MONA only. That breaks "report Lydia
    alongside", and the "progression built in about half the time of
    symbolic DFA" claims (352) must be attributed to ltlf2dfa, not to DFA
    construction as such.
  - Three cost tables do not fit in 7 pages. Keep one compact table or
    figure and move the rest to the appendix.
- **Compactness (371–379): numbers correct [E].** I recomputed them from
  `results/q1_followup/compact_summary.csv` at k=12:
  - storage 4,819,014 B against 117,695 B, so 40.9×;
  - compile time 8.966 s against 0.0834 s, so 107.5×;
  - latency 39.3 µs against 12.95 ms per trace, so 329.5×.

  **Claim-discipline violation.** The sentence saying that the advantage
  comes from factorization, not from neural computation (372), is commented
  out. The same CSV has the controls the text needs:
  - `symbolic_circuit`: 938 B and 21 µs per trace, faster than the DFA;
  - `symbolic_pipeline`: 23,922 B;
  - `progression_lazy`: 8,270 B.

  The ring-buffer control has to be in the main text. The "DFA" baseline here
  is also ltlf2dfa only, so Lydia and Spot are needed (R3).
- **Missing from the experiments.**
  - Declare pilot (41 models; MONA 17/41, Lydia 41/41; 0 mismatches).
  - Synthetic DFA-wall families.
  - Real-log rebuild (WS-A).
  - Every soft-input result: NeSyA parity and cost [E], plus H2, H3, H5 and
    H6.

### 7_conclusion.tex
- A heading only, with no label.

### app_proofs.tex
- **Correct.**
  - Theorem 1, the lemma, Theorem 2 and Theorem 4 are sound as I read them.
- **Fixes needed.**
  - The Theorem 1 proof uses modes A and M, which the main text never
    defines.
  - Theorem 3's proof refers to the commented-out head definition.
- **Missing.**
  - T1 and T2 proofs, condensed from `root_factorization.md`.
  - The T3 proof (after R5).
  - A proof that the certifier is decidable. It is short and currently only
    asserted at 4_rulerunner:158.

### app_cilp.tex
- **Correct.** The bipolar construction agrees with `root_factorization.md`
  (the constants are scaled differently but equivalently).
- **Add** one sentence of claim discipline: sign activations are exact on
  crisp inputs and give no useful gradients.

### citations.bib
- 230 entries, many from unrelated projects (Golog, safe RL, LLMs). They are
  harmless, because only the entries actually cited are printed.
- **Present and usable:**
  - NeSyA (IJCAI 2025);
  - DeepDFA (ECAI 2024);
  - Lydia (`DeGiacomoF21`);
  - MONA (`HenriksenJJKPRS95`);
  - Spot's LTLf work (`DuretLutzZPGV25`). I still need to check that this is
    the MTDFA paper;
  - Bacchus & Kabanza; Perotti 2014/15 and the tech report; CILP;
    Finkbeiner–Kuhtz.
  - `fuggitti-ltlf2dfa` is a thin Zenodo `@article`; it needs a proper
    `@misc` with version 1.0.2.
- **Missing; to add after checking against papers/ or the official page:**
  - ∂LTLf (arXiv 2608.16443; the PDF is in papers/);
  - T-ILR (PMLR v284);
  - Winkler et al. (arXiv 2609.32912; PDF in papers/);
  - Maggi et al. 2011 (local automata);
  - Bauer & Falcone 2016;
  - Declare4Py;
  - LTLZinc;
  - Gatterbauer & Suciu (dissociation; needed to locate T3 relative to
    read-once and probabilistic-database results);
  - the IEEE Task Force / BPIC logs (4TU DOIs).

  The T3 novelty check matters most. Read-once formulas being exactly the
  ones with factorized probability is classical (probabilistic databases,
  Boolean dissociation). The paper's novelty is applying it to ∂LTLf's
  unrolling, together with the length dependence. The text must say so.

---

## 2. Proposed outlines

### 2a. IJCAI variant (C1–C4), 7 pages plus references

Working title (a placeholder; D6 is yours): *Repairing RuleRunner: Correct
Neural Compilation of LTLf Monitors and When Their Soft Scores Are
Probabilities.*

**Contribution bullets.**
1. **Diagnosis (C1).**
   - The published RuleRunner state merges instances of a subformula that is
     reinstalled at different offsets. This is an instance-alignment
     obstruction of that state space.
   - An exact product certifier decides correctness per formula.
   - It refutes 44/64 corpus formulas (43/64 with single events), including a
     published model excerpt [E].
2. **Two proved repairs with distinct verdict contracts and measured costs
   (C2).**
   - **Bounded-event:** exact final verdicts and prefix soundness on
     certified skeletons; exact online verdicts with a composite head.
     Compact on F(a∧X^k b) (k=12: 117,695 B against 4.82 MB for the
     ltlf2dfa DFA, but 329× slower per trace). A symbolic ring buffer needs
     938 B, so the gain comes from factorization [E].
   - **Progression:** all of LTLf.
   - Symbolic DFA remains fastest on crisp CPU throughput [E].
3. **Root factorization and its verdict guarantees (C3, as a proposition).**
   - Exact stop-now verdicts, with a local circuit additive in per-constraint
     size and linear for bounded templates and guard width (T1 [E]).
   - Permanent satisfaction exact, permanent violation sound but incomplete:
     the local-automata conflict limit (T2 [E]).
   - Correct at real-log scale: 0 mismatches on 80 rebuilt Declare models.
     Released DFA tools build every model the root network builds
     [prov: WS-A].
4. **An exactness map for soft inputs (C4).**
   - ∂LTLf's product value is the probability iff the folded unrolling is
     read-once, and otherwise differs almost everywhere (T3 [prov: WS-B,
     proof sketch]).
   - Our certified fragment and the read-once class are incomparable, and
     both lie inside joint belief.
   - Official NeSyA parity to 5.56e-16 on our fragment [E], at 2.5 ms against
     51.2 s for forward plus backward at delay 8, attributed to NeSyA's dense
     implementation [E].
   - On Declare only the joint level is exact [prov: WS-B].

**Sections and page budget.**

| § | Title | Main result | Figures and tables | Pages | Depends on |
|---|---|---|---|---|---|
| 1 | Introduction | Problem: what a compiled neural monitor preserves at each prefix. Four contributions. One sentence on each neighbour (NeSyA, ∂LTLf/T-ILR, ProgMon, DeepDFA), complementary | — | 0.75 | D1 |
| 2 | Preliminaries | LTLf with ε; deployment alphabet Σ; **verdict contracts**: stop-now, permanent satisfaction, permanent violation, anticipatory; input laws; CILP in two sentences | **Table 1:** verdict contracts × constructions and neighbours (replaces the capability matrix) | 0.75 | — |
| 3 | The RuleRunner defect | State-collision theorem (σ_A, σ_B); failed proof invariant; F_RR theorem; decidable certifier; corpus 44/64, 43/64, excerpt `[pay, pre]` | **Fig. 1:** the collision trace, original registers against progression residuals | 0.9 | — |
| 4.1 | Bounded-event repair | Theorem 2 and the exact-online head (Theorem 3); 36/64 admitted; delay can grow with L (G(Xa)) | inline delay numbers (from the delay table) | 0.6 | — |
| 4.2 | Progression repair | Theorem 4 (all LTLf); lazy against eager realization | — | 0.45 | — |
| 4.3 | Root factorization | **Prop. 1 (T1)** residual invariant and size; **Prop. 2 (T2)** permanent verdicts, minimal counterexample plus a Declare conflict; alphabet dependence; prior art (Maggi, Bauer–Falcone) | — | 0.6 | D4 (proposition) |
| 5 | Costs and scale | (a) 17-formula characterization; (b) crisp CPU against DFA: DFA fastest; (c) compactness with symbolic controls; (d) synthetic families: separation only for independent obligations, none for F(a∧X^k b); (e) real-log rebuild and pilot: correctness at scale, null separation, unsatisfiable models disclosed | **Fig. 2:** synthetic scaling (roots and circuit size against Lydia, Spot MTDFA and MONA states and time, with caps). **Table 2:** real-log and pilot builds per tool (MONA, Lydia, Spot MTDFA, roots), mismatches, satisfiable subset | 1.3 | D4, R2–R4, R7 |
| 6 | Soft inputs: an exactness map | Law-dependent statements; certified fragment; **Theorem 5 (T3)**; incomparability witnesses `a U b`, `F(a∧X a)`; NeSyA parity and cost; Declare: Π of exact roots errs about as much as fuzzy, so only joint inference helps; H5: 0/10 admitted | **Fig. 3:** inclusion diagram with witnesses, plus a small panel of gap against L for Response | 1.0 (0.4 if D3 says paragraph) | **D3**, D5, R5, R6 |
| 7 | Related work | NeSyA, DeepDFA, T-ILR, ∂LTLf, ProgMon, local automata, LTL₃ monitors, read-once and dissociation | — | 0.4 | — |
| 8 | Limitations and conclusion | CPU only; conjunctive structure; T2 incompleteness; narrow soft fragment; rebuild ≠ replication; learnability as future work (one sentence, or a sentence on the negative pilot) | — | 0.2 | **D2** |
| App. | Supplement | All proofs; CILP; full cost tables (the three current ones, under one protocol); witnesses table; T3 categorical sufficiency; real-log per-model tables | — | — | — |

Body total: about 7.0 pages, which is tight. Cut first, in this order: Fig. 3's
side panel, then §4.1's delay detail, then §2's input-law paragraph (move it
to §6).

**What carries over from the draft:**
- background §2.1 and §2.3;
- RuleRunner §4.1 compressed;
- the conflation analysis;
- F_RR and the certifier;
- bounded and progression definitions and theorems;
- all proofs;
- CILP appendix;
- compactness numbers;
- the 17-formula tables.

**What goes:**
- background §2.2;
- the DeepDFA section, folded into §2/§6;
- the ladder figure;
- the capability matrix in its current form;
- two of the three cost tables, moved to the appendix.

### 2b. ICML variant, 8 pages, as far as the evidence supports it

**Assessment first.** There is no positive learning result:
- H7 is partially supported at 4 rules only [prov: REVIEW].
- H7b is negative: a matched symbolic selector reaches 45/330 exact
  recoveries against 35/330 for the gates [prov: H7b].
- H8 is untested.
- H9 is weak, because a pruned miner solves it (REVIEW).
- The only perception result is negative grounding: balanced accuracy 0.515
  on the persistence task [E].

An ICML paper on the current evidence would therefore be a
"theory + analysis" paper whose ML hook is T3 (and C6 if it gets proved). It
would also carry a clearly reported negative learnability result. That is
viable only if R5 lands and preferably C6 (R12) too. If the team wants
learnability as the headline, the whole of §5.4 below depends on H8 beating
both of Codex's matched controls.

Working title (placeholder): *When Is a Neural Temporal Monitor Exact?
Compilation, Factorization, and the Probabilistic Meaning of Fuzzy LTLf.*

**Contribution bullets.**
1. A correct, root-factored compilation of LTLf monitors into fixed networks,
   with T1/T2 guarantees (C1–C3 compressed).
2. **Main theorem:** a characterization of when product-fuzzy LTLf scores
   equal probabilities (T3). It comes with a law-dependent exactness map
   that places compiled monitors, NeSyA and ∂LTLf in one picture (C4).
   Optional: a streaming lower bound for exact product-fuzzy prefix scores
   (C6/T4, **not proved yet**).
3. Evidence:
   - the gap matters at thresholds on ∂LTLf's own templates and on mined
     Declare;
   - exact parity with NeSyA on the certified fragment at lower cost;
   - correctness at real-log scale;
   - *(conditional)* specification learning with partial knowledge (H8), or
     an honest information-matched negative (H7b).

| § | Content | Results | Pages | Depends on |
|---|---|---|---|---|
| 1 | Introduction: NeSy temporal systems use scores as training signals and as monitors, so what does a score mean? | — | 0.8 | D1 |
| 2 | Background: LTLf, verdict contracts, input laws, the NeSy map (Table 1) | — | 0.8 | — |
| 3 | Compiling monitors correctly: defect (short), progression, root factorization T1/T2 | C1–C3 [E] | 1.6 | D4 |
| 4 | When scores are probabilities: T3; certified fragment; hierarchy; categorical sufficiency; (C6 if proved) | T3 [prov], T5 (R6), C6 (R12) | 1.8 | **D3**, R5, R6, R12 |
| 5.1 | Gap and threshold flips: ∂LTLf templates and benchmark, mined Declare, gap against L | H2, H3 [prov: WS-B] | 0.7 | — |
| 5.2 | NeSyA parity and cost; H5 admission (0/10) and what that implies | C4 [E], H5 [prov] | 0.5 | **D5** (no learning benchmark) |
| 5.3 | Correctness at scale: rebuilt real logs; synthetic families | WS-A [prov], R2–R4 | 0.6 | D4 |
| 5.4 | Learning the specification: **if H8 is positive**, the H8 protocol against both matched controls; **otherwise** a 0.3-page information-matched negative (H7b) | H7b [prov], H8 (R13) | 0.6 | **D1, D2** |
| 6 | Related work | — | 0.4 | — |
| 7 | Limitations | — | 0.2 | — |

**Missing for ICML:**
- a full T3 proof and novelty check against dissociation;
- R6, the hierarchy note;
- ideally C6;
- for a learning section, H8.

Without those, my recommendation as writer is IJCAI (2a). T3 should then
appear in only one archival venue. If W1 (the workshop) happens later, it has
to be non-archival or contain distinct material.

### Which parts depend on which decision

| Decision | Parts of 2a | Parts of 2b |
|---|---|---|
| D1 (venue) | the choice between outlines; page budget; title | the whole variant |
| D2 (learnability in this paper) | §8: no sentence, or one sentence on the negative pilot | §5.4 exists or not; framing of §1 |
| D3 (soft inputs: paragraph or section) | §6 at 1.0 page or 0.4 page; Fig. 3 | §4 is the core, so D3 must be "section" for ICML |
| D4 (C3: headline or proposition) | §4.3 as Prop. 1–2; §5(d,e) framed as scope and correctness-at-scale, not a win | §3 and §5.3 same |
| D5 (∂LTLf learning benchmark) | none (assumed "no") | §5.2 framing; a "yes" would need a joint categorical comparator, not our extension |

---

## 3. Requests to the dashboard

Each request names the exact claim it would support. ✱ means it is needed
for either variant.

- **R1 ✱ Merge the reports into EVIDENCE.md** so the provisional markers can
  go. Specifically:
  - WS-A plain-conjunction table (roots 1700/2000/2000/2000 pairs, and the
    Spot MTDFA 80/80 and Lydia 79/80 model counts);
  - 0 mismatches over 40,931–55,414 prefixes;
  - the bpic2015_m5 row;
  - 18/20 and 14/20 unsatisfiable at s0.2;
  - WS-B H2 (2,320/2,320 cells), H3 flip rates, H5 0/10, H6;
  - the "Π exact roots 0.18 vs fuzzy 0.21" row;
  - REVIEW E3, E4 and E6 qualifications.

  *Claims:* Table 2; §5(e); §6 Declare paragraph.
- **R2 ✱ Independent replay.** Replay frozen root-network verdict bits
  against Spot-MTDFA or Lydia DFAs:
  - on the satisfiable real-log models (i0.75/s0.8 at least, including
    bpic2015_m5);
  - on the 10- and 16-activity pilot models with more than 4 constraints
    (REVIEW E2).

  Codex replayed 20,285 bits on 3 models; that is not frozen as a protocol.
  *Claim:* "0 mismatches against an independent DFA tool on N prefixes"
  (§5(e)). The current reference is our own progression engine.
- **R3 ✱ E3 script for the synthetic families.** Cover n disjoint responses,
  `G(a→X^k b)` and `F(a∧X^k b)`. Per point, report:
  - roots;
  - local-circuit size (used connections);
  - MONA, Lydia and **Spot MTDFA** states and build time under stated caps;
  - the symbolic local-automata or ring-buffer control.

  The current numbers are inline pilots without Spot. *Claims:* Fig. 2; "the
  separation holds for independent obligations and fails for delayed
  conjunction".
- **R4 ✱ Local-circuit size accounting.** Count the connections the local
  circuit actually uses (REVIEW §1.3's count: about 15.9k parameters at 484
  constraints) on the 41 pilot and 80 real-log models, frozen as a script.
  Put it next to Lydia and MTDFA states × letters. *Claims:* the size half of
  Prop. 1 measured; the sentence comparing it with Lydia's 248-state DFA. If
  D9 (vectorization) is skipped, the paper reports this count and no
  root-network timings.
- **R5 ✱ (and core for ICML) Full T3 proof.**
  - The Bernoulli iff, with an independent check.
  - The checker fixes for clashes in discarded subtrees, with a regression
    test (DIRECTION-codex §2).
  - The categorical sufficient condition stated precisely.
  - A novelty note relative to read-once formulas and dissociation
    (Gatterbauer & Suciu).

  *Claim:* Theorem 5 and its positioning sentence.
- **R6 ✱ T5 hierarchy note, in its restated form:** joint ⊇ {certified
  fragment, read-once}, incomparable (`a U b`, `F(a∧X a)`), law by law, with
  the state size and cost of each level. *Claim:* Fig. 3 and the §6 opening
  statement.
- **R7 ✱ The cost-protocol decision for the crisp tables.** The coauthor TODO
  at `5_crisp.tex:163` applies. Either:
  - rerun the 7-formula and IJCNN-4 grids under one protocol, adding **Lydia
    and Spot construction times** next to ltlf2dfa; or
  - confirm that the archived numbers (831de90) may be cited per table, with
    their protocols stated.

  *Claims:* "symbolic DFA fastest on crisp CPU"; the construction-cost
  comparisons, which are currently ltlf2dfa-only (claim discipline).
- **R8 ✱ Lydia and Spot on F(a∧X^k b), k ≤ 12.** Report construction time and
  states. *Claim:* the compactness sentence currently compares against
  ltlf2dfa's 8.97 s build. It must also give what Lydia and Spot take.
- **R9 A Declare T2 conflict example as a repository test:**
  response(a,b) ∧ not_succession(c,b) after ⟨c,a⟩. Aggregate head: VIOLATE;
  root labels: UNDECIDED. *Claim:* the example under Prop. 2. The REVIEW
  verified it outside the repository.
- **R10 Derived table: satisfiable versus unsatisfiable real-log models.**
  Give per-setting counts and restrict Table 2's primary rows to satisfiable
  models. This only needs a derived table, not a rerun. *Claim:* Table 2
  without degenerate rows.
- **R11 Derived H3 summary split into acceptance and violation thresholds**
  (`score ≥ 0.9` against `1 − score ≥ 0.9`), as in DIRECTION-codex.
  *Claim:* one sentence in §6 on threshold sensitivity.
- **R12 (ICML; optional for IJCAI and the journal) C6/T4.** Turn the
  invariance-of-domain sketch for product-fuzzy `G(a→F b)` into a proof, with
  a novelty check. *Claim:* the streaming separation in 2b §4.
- **R13 (ICML only, and only if D1 stays open) H8** under Codex's protocol:
  - one anchored image task;
  - joint gates against a frozen CNN plus soft selection;
  - against alternating discrete search with DFA-belief perceptor updates;
  - language equivalence predeclared as the primary endpoint.

  *Claim:* 2b §5.4.
- **R14 Venue templates.** Get the official IJCAI-27 and ICML-27 style files
  (into `overleaf/`, once D1 is decided). I can add them if you approve.

**Author items (not for the dashboard):**
- D1, D2 and D6;
- D7: whether to ask Winkler et al. for their instances, which decides
  whether we can say anything about their 28% Lydia failure rate;
- the policy check in §0.

---

## 4. Next steps once you decide (not started)

1. Add the `\provisional{}` macro and fix the six undefined references. These
   are mechanical and touch no coauthor prose.
2. After the outline is approved: restructure into the 2a files, keep the
   reusable passages verbatim where possible, and move the cut material to
   the appendix or comments rather than deleting it.
3. Add the bib entries in §1 after checking each against papers/ or the
   official page.

---

## 5. Work block 2026-11-23 · Related Work (Section 3)

Author instructions:
- keep the ICML option open;
- write as if this were the final version;
- read the original papers, not summaries;
- delete the empty background subsection;
- turn Section 3 (DeepDFA) into Related Work.

`git diff -- overleaf/` was clean before I started.

### Changes in `overleaf/`

- **New `3_related_work.tex`**, about 1,190 words. Rendered, that is two
  single-column pages, roughly one IJCAI page. Its four subsections:
  1. runtime verification of LTLf;
  2. neural and NeSy temporal reasoning;
  3. fuzzy scores and probabilities;
  4. learning temporal specifications.
- **`main.tex`** now inputs `3_related_work` instead of `3_deepdfa`.
  `3_deepdfa.tex` is **kept untouched** on disk, because its soft-observation
  derivation (Bernoulli law, M(p_t)) is the material for the future
  soft-input section.
- **`2_background.tex`**: removed the empty "NeSy Monitoring" subsection.
  It compiled as 2.4, not 2.3. I took "the empty one" to be what you
  meant, and "Symbolic Monitoring" (2.3) is unchanged.
- **`4_rulerunner.tex:406`**: one reference retargeted, `sec:deepdfa` →
  `sec:rw-nesy`. The text is unchanged.
- **`7_conclusion.tex`**: added `\label{sec:conclusion}`. This also fixes the
  old broken reference in 5_crisp.
- **`preamble.tex`**: `\provisional{source}{text}` (red text, source in the
  margin).
- **`citations.bib`**: 13 new entries, each checked against the paper or the
  publisher page (list below).
- **Build check** (scratch copy, latexmk): it compiles, and every citation
  resolves. The undefined references left are the old ones:
  - `sec:q3-capabilities` (×2);
  - `sec:experiments`;
  - `sec:deepdfa-alphabet`;
  - `fig:rulerunner-cpu-costs`.

### Provisional text in the section

- Section 3.3, the T3 statement and the sentence after it (marked, with
  sources "WS-B report; T3 proof sketch" and "T3"). Remove the markers
  once R5 lands and the author merges WS-B.
- Every other claim about *our* work in the section rests on [E]:
  - T1 and T2 (`docs/theory/root_factorization.md`);
  - NeSyA parity and its narrower scope (EVIDENCE C4);
  - the defect (C1).

### Sources read (originals)

**From `papers/`:**
- NeSyA;
- T-ILR;
- ∂LTLf (the full method, RQ2/RQ3, Appendix A on baselines, threats);
- Winkler et al. (method, evaluation, discussion);
- DeepDFA (ECAI 2024) and DeepDFA (arXiv 2602.03486);
- Mezini et al.;
- De Santis et al.;
- LTLZinc and Lorello et al. (IJCAI-25);
- Marconato et al.;
- Bolt;
- NS-TPP;
- the RuleRunner PDFs (IJCNN 2014, IJCNN 2015, forward chaining);
- Finkbeiner–Kuhtz.

**Downloaded open-access originals** (now in the session scratchpad; file
into `papers/` if you want them kept):
- Maggi et al. RV 2011 (vdaalst.com p677);
- Maggi et al. colored automata (p646);
- Bauer & Falcone (arXiv 1111.5133);
- Bauer, Leucker & Schallhart TOSEM;
- Lydia (ICAPS OJS);
- Spot MTDFA (arXiv 2507.02491);
- Umili et al. KR 2023 (KR proceedings);
- van Krieken et al. (arXiv 2002.06100);
- Gatterbauer & Suciu (arXiv 1409.6052);
- Donadello et al. fuzzy logs (arXiv 2406.12078).

**Cited but not re-read:** MONA and ltlf2dfa (tool citations only, with no
content claims) and Bacchus & Kabanza (named as the origin of progression,
as Winkler et al. and Bauer & Falcone name it).

### Findings while reading that matter beyond this section

1. **Prior art for T3 (⇐).** van Krieken et al. (AIJ 2022, Prop. 19 and
   App. E):
   - product fuzzy logic equals the semantic-loss probability when every
     ground atom occurs once;
   - otherwise it is one iteration of loopy belief propagation.

   That is our sufficiency direction in the propositional case. T3's
   novelty is limited to three things:
   - the length-dependent temporal unrolling of ∂LTLf;
   - the constant folding;
   - the converse (the two differ almost everywhere).

   Gatterbauer & Suciu's dissociation is the bound-theoretic counterpart.
   **R5 must cite both and state novelty this way.** The related-work
   text already does.
2. **∂LTLf presents the product semantics as "akin to probabilistic
   information",** with ⊗ and ⊕ "behaving as the probability of
   intersection and union of independent events" (§4.1). T3 answers that
   sentence directly. Cite it neutrally.
3. **The FuzzyA in ∂LTLf** is the LTLZinc variant. It differs from the
   original in state normalisation and loss, and the authors report that
   this variant is better (App. A.1). Their NeSyA is a re-implementation
   that compiles the guards to d-DNNF (App. A.2). The related-work text says
   "its own re-implementation of NeSyA". Our earlier code-reading note
   (WS-B) concerns a *different* in-repo baseline. Do not conflate them.
4. **Winkler et al. state that progression can report per-conjunct states**
   (citing Bauer & Falcone), and they see cross-trace caching as "a lazy
   construction of a DFA". Both support positioning our root network as
   complementary rather than new in kind.
5. **Bibliography discrepancy (not fixed; coauthor entry).**
   `papers/RuleRunner.pdf` is the HCVS 2014 workshop version
   (EPTCS 169, pp. 68–81). `perotti2015runtime` cites the RV 2015 LNCS
   version, which per the web search is a later version of the same paper.
   Keep the RV 2015 entry if that is the version you intend.

### Length plan

At about one IJCAI page the section is over the ~0.5-page budget of the 2a
outline. If we go to IJCAI, cut in this order:
1. the LTLZinc and LTN-PPM sentences;
2. the Finkbeiner–Kuhtz sentence (it moves to §4.1, where it is already a
   footnote);
3. the learning subsection, reduced to one sentence (D2);
4. merge "Neural monitors" into the opening of 3.2.

The ICML version can keep it all and grow 3.4 if D2 goes that way.

---

## 6. Work block 2026-11-23 · Sections 2 and 4 (check and terminology)

`git diff -- overleaf/` before the block showed only this session's own
earlier changes.

### Related Work follow-ups

- Dropped the "(NeSy)" abbreviation; "neuro-symbolic" is now spelled out
  (NeSyA stays, as a system name).
- Dropped the ProgMon counts in favour of a qualitative sentence.

### Terminology aligned with the originals

The terms were checked in Bauer–Leucker–Schallhart (TOSEM), Maggi et al.
(RV 2011), Winkler et al., Lydia and Spot.

- **Verdict values.** The paper now uses the RV-LTL vocabulary of Maggi et
  al. and Winkler et al.: *permanently satisfied/violated* and *currently
  satisfied/violated*. "Stop-now" in our internal notes = the *current
  value* in the paper.
- **The tokens SATISFY / VIOLATE / UNDECIDED are kept** (used throughout
  §4–§5 and the appendix). They are tied to LTL₃'s three values and to
  RV-LTL.
- **States.** "Trap" and "accepting sink" are replaced by *permanently
  accepting* and *permanently rejecting*, both defined by reachability:
  - In LTL₃ (TOSEM §), a "trap" is any absorbing monitor state: a good, bad
    or "ugly" trap.
  - Lydia writes "sink state" and "sink accepting state".
  - So neither old term matched our reachability definitions.
  - In a minimal DFA each class collapses to one accepting or rejecting sink.
    The text says so.
- **Timing.** *Anticipatory* (Winkler et al.) is defined in §2.3. "Exact
  online" is kept as the paper's name for "same three-valued output as the
  DFA monitor after every prefix", which is the same as anticipatory.
  Tables and §5 use "exact online" unchanged.
- **Weak next.** `W` → `X_w` everywhere (§2, §4, app_proofs), as in
  Winkler et al. and ∂LTLf. In LTL, `W` usually denotes weak until.

### Section 2 edits

- §2.1:
  - "As detailed in Section …" (grammar);
  - X_w.
- §2.2:
  - one sentence on RV-LTL (cited to Maggi et al. and Winkler et al.);
  - the TODO is reduced to "RLTL, TRLTL".
- §2.3:
  - verdict paragraph rewritten (RV-LTL values, permanently
    accepting/rejecting states, prefix soundness, anticipatory, exact online);
  - "neural constructions" replaces "neuro-symbolic paradigms".

### Section 4 edits

- §4.1:
  - broken `sec:experiments` → `sec:crisp`;
  - "terminal state" → "accepting state";
  - the conflation paragraph now names the defect as instance alignment
    (claim discipline), and the state-collision argument is unchanged.
- Certifier: the new state terms.
- §4.2:
  - opening tightened (same content);
  - **the exact-online head is defined again** in live text, condensed from
    the commented block, which stays in the file. Theorem 3 had referred to
    an undefined object.
- §4.3:
  - grammar of the residual-verdict sentence fixed;
  - the evaluation phase is tied to the current value;
  - the early-verdict step gets the alphabet qualifier: exact when root sets
    are explored over the trace alphabet; sound but possibly late when
    explored over 2^P and run on single-event traces. This follows from
    `docs/theory/root_factorization.md` ("The alphabet must agree").
- app_proofs: the new state terms in the Theorem 3 proof.

### Build

- It compiles.
- Undefined references remaining (all pre-existing, in §1 and §5):
  - `sec:q3-capabilities` (×2);
  - `sec:deepdfa-alphabet`;
  - `fig:rulerunner-cpu-costs`.

---

## 7. Work block 2026-11-23 · §4.4, "anticipatory", §2.2 TODO

**§4.4 Root Factorization** (end of `4_rulerunner.tex`, label
`sec:rulerunner-factorization`):
- setting (deployment alphabet Σ, root-local emissions);
- **Proposition 1** (T1: residual invariant, current value, size bound);
- the size discussion:
  - guard factor;
  - padded storage Θ(n²) on F a₁∧…∧F aₙ;
  - n responses: 2ⁿ DFA states against 2n roots;
  - F(a∧X^k b): 2^k roots;
  - not specific to neural networks;
- **Proposition 2** (T2: permanent satisfaction exact, violation sound but
  incomplete), with the X⊤∧X_w⊥ witness and a Declare conflict:
  - response(a,b) ∧ not-succession(c,b) after ⟨c,a⟩, derived by hand
    (Fb and G¬b both active);
  - alphabet dependence of the labels.

The proofs of both propositions are appended to `app_proofs.tex`, condensed
from `docs/theory/root_factorization.md`. Everything here is [E]: the
counting claims are mathematical, and no measured numbers are used. The
Related Work reference now points to §4.4.

**"Exact online" → "anticipatory".** Live text in
§1, §2.3, §4.2 (paragraph title "Anticipatory Extrapolation"), §4.3, §5
(capability-table column "Anticipatory", footnote, delay text, cost caption,
streaming paragraph "Anticipation in streaming execution") and `tables.tex`.
Commented-out blocks are untouched.

**§2.2.**
- One sentence on RLTL (Leucker & Sánchez, ICTAC 2007; read from the TUM
  copy; new bib entry `leucker2007rltl`).
- The TODO is reduced to TRLTL, which still needs to be identified (see the
  open question below).

**Build.** It compiles. Undefined references are only the pre-existing ones
in §1 and §5.

**Open question: TRLTL.** The only exact match in the literature is TrLTL
(Adsul & Sohoni, ICALP 2002), a logic for Mazurkiewicz traces of distributed
systems, unrelated to finite-trace monitoring. Plausible intended targets:
- TLTL, Bauer et al.'s timed LTL (in the TOSEM paper already cited);
- "truncated LTL" (Li et al.), used for RL rewards;
- the truncated-path semantics of Eisner et al., already cited as LTL∓.
