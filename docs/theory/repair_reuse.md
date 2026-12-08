# Reuse after a local edit: RuleRunner constructions against matched symbolic controls

Status: desk-check argument for WS-D repair (2026-11-25). Claim 2 of the
repair direction says that RuleRunner makes local edits cheaper to evaluate,
because the syntax tree identifies the affected subformula. This note states
what each construction can reuse after one local edit and what it must
recompute, and compares it with two matched symbolic controls. The measurement
in §5 checks the two points the argument depends on.
[Report](../reports/WS-D-repair.md) · [Measurement code](../../experiments/repair/run.py) · [Records](../../results/repair/desk_v1/)

## 1. Setting

- `φ` is an LTLf formula. `n = |sub(φ)|` is the number of distinct
  subformulas of its syntax DAG.
- An **edit** at node `v` replaces the subformula `φ|v` with `ψ`. Write
  `φ' = φ[v := ψ]`. Let `k` be the number of subformulas of `ψ` that do not
  occur in `φ`, and `anc(v)` the set of strict ancestors of `v`. All the edits
  in the grammar of [WS-D-repair §Q3](../reports/WS-D-repair.md) have `k ≤ 3`,
  except "add a conjunct", where `k` is the size of the template.
- `S` is a labelled sample of `m` nonempty finite traces with total length
  `N = Σ|w|`. A *candidate evaluation* computes the verdict of `φ'` on every
  trace of `S`. Repair search performs many candidate evaluations, each
  differing from an already evaluated formula by one edit.
- Costs count Boolean operations on columns of length `N` (offline) or on
  per-step monitor states (online). Constant factors and implementation
  language are discussed in §5.

## 2. Matched symbolic controls

**C-table: offline subformula × position table.** For each subformula `g`
store the bit column `T[g] ∈ {0,1}^N`, where `T[g][w,i] = 1` iff
`w, i ⊨ g`. Columns are computed bottom-up, with one backward sweep per
temporal operator (`F`, `G`, `U`, `R`, `X`, `WX`), so a column costs `O(N)`.
Memoise columns by structural key.

- Build: `O(n·N)` time and `n·N` bits.
- After an edit at `v`, the only subformulas whose keys are new are the `k`
  new nodes of `ψ` and the ancestors of `v`. Every other column is reused
  exactly. Cost: `O((k + |anc(v)|)·N)`. In a tree `|anc(v)|` is the depth of
  `v`.
- Two refinements are available for free. (i) If `T[ψ] = T[φ|v]`, the
  candidate's verdicts equal the original's, and no ancestor needs
  recomputing. (ii) The ancestors need recomputing only on traces where
  `T[ψ]` differs from `T[φ|v]`, so the ancestor cost is
  `O(|anc(v)|·N_Δ)`, where `N_Δ` is the total length of those traces.
- The table also gives exact *localisation* signals at the cost of one more
  sweep. For a node `u` and a misclassified trace, it can tell whether
  complementing `u` at some position changes the root verdict: this is a
  backward (sensitivity) pass over the DAG in `O(n·N)`. No relaxation is
  needed.

**C-spot: per-conjunct DFA recompilation.** For `φ = φ₁ ∧ … ∧ φ_c`, keep one
minimal DFA per conjunct (Spot `ltlf2dfa`, as in the crisp session) and the
`m`-bit verdict vector of each conjunct on `S`. After an edit inside `φ_j`,
rebuild only `φ_j'`'s DFA, rerun it on `S` in `O(N)` table lookups, and AND
the `c` cached verdict vectors in `O(c·m)`. The worst case is the DFA
construction of `φ_j'`, which is doubly exponential in `|φ_j'|`. In practice
it takes milliseconds for Declare templates (crisp session, 80/80 real-log
models built).

## 3. RuleRunner constructions

The verdict of every construction below on a full trace equals the LTLf
semantics, except the original RuleRunner, which is correct only where the
certifier admits the formula (C1).

### 3.1 Original RuleRunner (IJCNN 2014)

The rule system has one evaluation-rule group and one reactivation-rule
group per *input* subformula, instantiated from operator templates that name
the children's truth literals by structural key
([rules.py](../../src/monitors/rulerunner/rules.py)).

- **Compile reuse.** Rules of nodes that are neither new nor ancestors of `v`
  are unchanged. Rebuild `O(k + |anc(v)|)` rule groups. This is the same set
  as C-table.
- **Run reuse.** None across candidates. The run carries every register at
  every step, and the ancestors' registers change at every step from the
  first step at which `v` is active. Storing the non-ancestor registers at
  every position for reuse amounts to storing C-table.
- **Validity.** An edit can move an admitted formula out of the admitted set
  (for example `G(a → F b)` to `G(a → F(b ∧ X c))`). Each candidate then
  needs the exact certifier (`certify_rule_runner`), which builds a product
  with the DFA of `φ'`. That costs more than C-spot's whole evaluation. As a
  verifier inside repair search, the original construction is dominated.

### 3.2 Bounded-event construction

Maximal finite-horizon *islands* are compiled to window modules that emit a
derived event per position. The skeleton is an ordinary RuleRunner over those
events ([bounded.py](../../src/monitors/rulerunner/bounded.py)).

- An island's derived event stream is exactly the C-table column of the
  island's root. Edits outside an island reuse its stream, and C-table
  reuses the same column.
- An edit inside island `β` recompiles `β`'s window module (size grows with
  its horizon) and recomputes its stream. An edit can also change the island
  structure: `F → X` makes a subtree bounded and merges islands, `X → F`
  splits them. The skeleton then changes and must be re-admitted by the
  certificate.
- Reuse is therefore a subset of C-table's at island granularity, plus a
  re-certification step that C-table does not need.

### 3.3 Progression, lazy (residual-carrying engine)

The state after reading a prefix is the residual `ρ_t = N(prog(ρ_{t−1}, σ_t))`
([engine.py](../../src/monitors/progression/engine.py)).

- **Proposition 1 (no run reuse once `v` is active).** Fix a trace `w`. Let
  `t_v(w)` be the first step at which `ρ_t(φ)` contains an occurrence of a
  formula obtained by progressing `φ|v`. For `t < t_v(w)`, the residuals of
  `φ` and `φ'` agree up to the substitution at `v`. From `t_v(w)` on, the
  residuals of `φ'` contain progressions of `ψ` instead of `φ|v`. These are
  new formulas, so the cached residual cannot be reused. If `v` lies under
  `F`, `G`, `U` or `R` at the root (every Declare template, and every target
  in §5), `v`'s formula occurs in `ρ_0` itself and `t_v(w) = 0` for every `w`.
  Every candidate is then evaluated from scratch: `O(N·c_step)`, where
  `c_step` is the cost of one progression plus normalisation step (a sympy
  call in this implementation).
- Compared with C-table: the table recomputes `k + |anc(v)|` columns. The
  lazy monitor recomputes everything on every trace. The lazy monitor has no
  compiled structure to reuse.

### 3.4 Eager progression DFA and the flat CILP network

The eager construction enumerates the reachable residual states and their
transitions on local guard symbols
([eager.py](../../src/monitors/progression/eager.py)). The flat network has
one hidden unit per (state, symbol) transition. Each unit pins **every** root
register ([flat.py](../../src/monitors/progression/flat.py)).

- **Compile reuse.** A residual state of `φ'` can be reused only if it occurs
  verbatim among `φ`'s states. That holds only for states that do not contain
  progressions of `ψ`. With the root at `G`, every state other than the
  constants contains such progressions. §5 measures the shared fraction.
- **Flat network.** The hidden units pin the whole root vector. Any new root
  adds an input column to every unit, and every transition into a changed
  state changes an output row. The weight matrices are rebuilt in
  `O(|Q'|·2^g·R')` (states × guard symbols × roots).
- **Run reuse.** None. Per-trace runs are `O(N)` lookups or `O(N·H)` for the
  dense network, after the rebuild.

### 3.5 Structured progression and root factorization

Each root `r` has its own transition row `r ↦ {split_conj(N(prog(r, s)))}`.
The row depends only on `r`
([structured.py](../../src/monitors/progression/structured.py),
[T1](root_factorization.md#t1-root-union-and-size)).

- **Compile reuse.** The rows of roots in `R(φ') ∩ R(φ)` are reused, and each
  new root costs `2^{|atoms(r)|}` progression steps. For a conjunction with
  the edit inside `φ_j`, T1 gives `R(φ') = ⋃_{i≠j} R(φ_i) ∪ R(φ_j')`. Every
  untouched conjunct's roots are reused. Inside the edited conjunct,
  Proposition 1 applies to roots, so roots that contain progressions of `ψ`
  are new. The exact sink and trap labels enumerate aggregate root sets
  globally. They are needed only for early stop-now verdicts, not for
  end-of-trace repair verdicts, so a repair verifier can skip them.
- **Run reuse.** The trajectory of roots that descend from an untouched
  conjunct is independent of the other conjuncts. Its per-trace verdicts can
  be cached and ANDed. That is reuse at **conjunct granularity**: exactly
  what C-spot does with per-conjunct DFAs, and coarser than C-table, which
  reuses non-ancestor columns *inside* the edited conjunct as well.

## 4. Summary and verdict

Costs of one candidate evaluation on `S` after one edit at `v`.

| Construction | Compile work reused | Compile work redone | Per-trace run work reused | Candidate evaluation cost |
|---|---|---|---|---|
| C-table (offline) | `n − k − |anc(v)|` columns | `k + |anc(v)|` columns | all non-ancestor columns | `O((k+|anc(v)|)·N)`, or `O(k·N + |anc(v)|·N_Δ)` |
| C-spot (per conjunct) | DFAs of untouched conjuncts | DFA of `φ_j'` | verdicts of untouched conjuncts | DFA(`φ_j'`) + `O(N + c·m)` |
| Original RuleRunner | rules of non-ancestors | `k + |anc(v)|` rule groups + exact certificate | none | certificate (product with DFA of `φ'`) + `O(N·n)` |
| Bounded-event | untouched island modules | edited island, possibly the island structure, skeleton re-certification | untouched island streams (= table columns) | ≥ C-table on islands + skeleton run |
| Lazy progression | none | everything | none when `t_v = 0` | `O(N·c_step)` |
| Eager progression / flat CILP | residual states without progressions of `ψ` | all other states; full weight rebuild (flat) | none | rebuild + `O(N)` |
| Structured / root-factored | roots of untouched conjuncts and unaffected roots | new roots (`2^{|atoms(r)|}` each) | trajectories of untouched conjuncts | new roots + `O(N_j·c_root)` + `O(c·m)` |

**Verdict.** No RuleRunner construction has a reuse advantage over the
matched control.
- The best one, root factorization, reuses work at conjunct granularity,
  which is what per-conjunct Spot DFAs and per-conjunct verdict caching
  already do. On conjunctions its *fraction* of reused roots is comparable
  to, and slightly higher than, the table's fraction of reused columns (§5).
  That is because the table's recomputed ancestors there are the cheap `∧`
  spine.
- Inside a single formula it mostly reuses less than the table, because an
  edit under a temporal operator changes every later residual
  (Proposition 1), whereas the table recomputes only the edited node's
  ancestors.
- No construction reuses per-trace run state once `v` is active.

The dashboard's prior assessment holds, with that refinement. Claim 2 fails
against a fair control.

The localisation half of claim 2 ("the syntax tree identifies the affected
subformula") is not specific to RuleRunner either. Any syntax DAG gives it,
and the table gives exact per-node sensitivity without a relaxation. The
CILP network with sign activations has no useful gradients (CLAUDE.md), and
a `tanh` relaxation yields fuzzy sensitivities that are not probabilities.

## 5. Measurement

The measurement covers all 2,196 single edits of 7 targets (5 to 37 nodes),
on 200 random single-event traces. The table evaluator agrees with the lazy
progression oracle on all 14,700 checked trace verdicts (`check.jsonl`).
Mean reuse fractions:

| Target | Table columns reused (median) | Roots reused | Eager states reused |
|---|---:|---:|---:|
| `G(a → F b)` | 0.57 | 0.36 | 0.16 |
| `G(a → X b)` | 0.57 | 0.67 | 0.42 |
| `F(a ∧ XX b)` | 0.50 | 0.25 | 0.29 |
| precedence | 0.63 | 0.48 | 0.58 |
| `G((a ∧ X b) → F(c U d))` | 0.67 | 0.49 | 0.13 |
| 3-conjunct Declare | 0.73 | 0.83 | 0.37 |
| 6-conjunct Declare | 0.83 | 0.90 | — |

Per-candidate wall time on 200 traces (median, ms):
- incremental table: 0.08–0.12;
- root closure rebuild: 13–67;
- eager DFA build: 15–186, then a run of 0.4–1.0;
- Spot `ltlf2dfa` build: 11–18;
- lazy progression: 105–714, and 65,483 on the 6-conjunct target.

These are implementation-specific Python timings: they support the orders of
magnitude, not constant factors. Details:
[WS-D-repair §Q2](../reports/WS-D-repair.md#q2-claim-2-reuse-after-an-edit),
`results/repair/desk_v1/reuse.jsonl`, `timing.jsonl`, `summary.txt`.
