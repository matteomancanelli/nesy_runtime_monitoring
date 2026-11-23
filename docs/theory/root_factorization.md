# Root factorization for finite-trace progression

This note proves T1 and T2 for crisp observations and a specification supplied
as a nonempty list of conjuncts `[φ₁, …, φₙ]`. The recurrent state is a set of active
formulas, called roots, interpreted as their conjunction. This is the
representation used by the Declare pilot.
[Roadmap](../../ROADMAP.md) · [Progression analysis](rulerunner_progression_analysis.md)

## Alphabet and residual semantics

Let `A` be the set of input atoms and fix a common alphabet
`Σ ⊆ 2^A` of permitted valuations. Write `ε` for the empty word and
`LΣ(f) = {w ∈ Σ* : w ⊨ f}`. The monitor's total semantics includes
`ε`, with truth given by `holds_empty`. After a prefix `u`, the permitted
continuations are all of `Σ*`, including `ε` (ending at `u`) and every
one-letter word. For general Boolean inputs `Σ = 2^A`. For the pilot,
`Σ = {{a} : a is a model activity}`, so every cell has exactly one
true activity and one-cell traces are permitted.
[Progression semantics](../../src/monitors/progression/progression.py) · [Pilot input encoding](../../experiments/declare_pilot/measure.py)

For every formula `f`, letter `s` and suffix `w`, including `ε`,

```text
w ⊨ prog(f, s)  iff  s·w ⊨ f.
```

To see this, induct on `f`. Constants retain their values and an atom reads
its value in `s`. The Boolean connective cases follow by applying the
induction hypothesis to the operands.
Strong Next needs a nonempty suffix satisfying its operand, which gives
`prog(X f, s) = f ∧ F true`. Weak Next is true on the last cell, which
gives `prog(WX f, s) = f ∨ G false`. For `F f` and `G f`, respectively
take the disjunction and conjunction of the operand's current truth with
the same temporal obligation on the suffix. For `f U g`, either `g`
holds now or `f` holds now and the suffix satisfies `f U g`. For `f R g`,
`g` must hold now and either `f` holds now or the suffix satisfies
`f R g`. The suffix obligations for `F` and `U` are false on `ε`, and
those for `G` and `R` are true, yielding the required last-cell cases.

Write `N(f) = simplify(f)`. The smart constructors apply Boolean equations
and finite-trace identities valid also on `ε`. Boolean simplification
treats maximal temporal subformulas as opaque variables. At any word their
truth values supply an assignment to those variables, so a Boolean
equivalence preserves truth on every word. Write `S(f)` for the set
returned by `split_conj(f)`, deduplicated by structural key.
`split_conj` recursively flattens top-level ANDs, drops `true`, and keeps
`false` and disjunctions as individual roots. Thus
`LΣ(f) = ⋂{LΣ(r) : r ∈ S(f)}`, with empty intersection `Σ*`.
[Normalization and splitting](../../src/monitors/progression/formula.py)

## T1. Root union and size

For a root `r` and a letter `s`, define its emission
`Eₛ(r) = S(N(prog(r,s)))`. A root set `Q` advances by
`Dₛ(Q) = ⋃{Eₛ(r) : r ∈ Q}`. Let `Dᵤ` be the iteration of these
transitions along word `u`, with `Dε` the identity. Define

```text
Qᵢ(ε) = S(N(φᵢ))
Q(ε)  = ⋃ᵢ Qᵢ(ε)
Qᵢ(u) = Dᵤ(Qᵢ(ε))
Q(u)  = Dᵤ(Q(ε)).
```

**Root-union theorem.** For every prefix `u`,
`Q(u) = ⋃ᵢ Qᵢ(u)`, including when the conjuncts share atoms. The initial
equality is by construction. At the induction step, each root contributes
the same emission regardless of which conjuncts contain it. Thus

```text
Dₛ(⋃ᵢ Qᵢ(u)) = ⋃{Eₛ(r) : r ∈ ⋃ᵢ Qᵢ(u)}
               = ⋃ᵢ ⋃{Eₛ(r) : r ∈ Qᵢ(u)}
               = ⋃ᵢ Dₛ(Qᵢ(u)).
```

Consequently the vocabulary of all roots reachable over the common alphabet
is `R = ⋃{Q(u) : u ∈ Σ*} = ⋃ᵢ Rᵢ`, where `Rᵢ = ⋃{Qᵢ(u) : u ∈ Σ*}`.
Equivalently, this vocabulary is the least closure of the initial roots
under the individual emissions on permitted letters. Every active root
arises by such emissions. Conversely, a path of emissions from an initial
root is realized by the word labeling that path, since other roots cannot
block any emission.

**Scope of the equality.** The theorem concerns the factorized
representation. Global normalization can change the root keys. For
`[X a, X !a]` after one cell, the factored set is
`{a, !a, F true}`. Progressing and simplifying the whole conjunction
gives the single root `false`. The two representations have the same
language. The pilot initializes from the separately normalized conjuncts.
The standard structured builder normalizes its whole input formula once
before splitting and then uses root-local transitions. The eager and flat
realizations use whole-residual normalization at every step.
[Pilot builder](../../experiments/declare_pilot/measure.py) · [Structured builder](../../src/monitors/progression/structured.py) · [Eager builder](../../src/monitors/progression/eager.py) · [Flat network](../../src/monitors/progression/flat.py)

**Local size bound.** Let `C` be the subformula closure of the compiled
roots, `kᵣ` the number of atoms in `r`, and `Sᵣ` the set of local
symbols enumerated for `r`. Progression reads only those `kᵣ` atoms, so
local guards can use the projections of permitted global letters. The
pilot enumerates all `2^kᵣ` valuations per root, even for single-event
inputs. Its compiled vocabulary is therefore the full-valuation closure,
which can include roots unreachable on the single-event alphabet. The
same union theorem applies to that compiled vocabulary by taking
`Σ = 2^A` for the construction.

The structured evaluation uses a constant number of rule bodies and wires
per closure node, since every node has arity at most two. There is one
reactivation rule per triple `(r,s,r′)` with `s ∈ Sᵣ` and
`r′ ∈ Eₛ(r)`. Its body has `kᵣ + 1` literals (the complete local guard
and its source root) and one output. Use one OR per destination root
and one incoming connection per emission to implement the union. The
stop-now readout uses one implication per root and a conjunction. A
local circuit with these connections has size bounded by

```text
O(|A_used| + |R| + |C| + ∑_{r ∈ R} ∑_{s ∈ Sᵣ} (kᵣ + 2)|Eₛ(r)|).
```

Here `A_used` counts the input atoms used by the local network. If the
compiled closures of the individual conjuncts are finite, sharing equal
roots and subformulas can only reduce this bound from the sum of the
individual bounds. In particular it is `O(n)` for a fixed library of
templates instantiated by atom renaming, with uniformly bounded
per-constraint closures, guard widths and emission counts. In the pilot's
activity naming scheme, an order-preserving renaming preserves the
structural-key order used for normalization. Its fixed unary and binary
templates thus have one or two atom-order cases each, all with finite
local closures. Repeated constraints may share all their modules. For
arbitrary constraints the bound is additive in the local compiled sizes,
each of which can be large.
[Structured rule construction](../../src/monitors/progression/structured.py) · [Pilot templates](../../experiments/declare_pilot/gen_models.py) · [Template checks](../reports/WS-C-theory.md)

**Storage in the pilot.** The implementation pads each evaluation or
reactivation module to the shared truth or reactivation width. A module
with `H` rules and width `d` stores `2Hd + H + d` tensor entries.
The vectors of output biases include a nonzero negative bias for each
unused output, so even the pilot's `nonzero_weights` can grow quadratically.
For `φᵢ = F aᵢ` on distinct atoms, there are `n` reactivation modules
of width `2n`. Each has one rule emitting its own root and
`2n − 1` nonzero output biases. There are also `2n` evaluation modules
of width `2n`, each with at most one rule. Hence both pilot counts are
`Θ(n²)` on this family. The linear bound concerns the local circuit
with only the connections and gates it uses. It excludes the aggregate
label head, whose size depends on the number of reachable root sets.
[CILP matrix allocation](../../src/monitors/rulerunner/cilp.py) · [Pilot counters](../../experiments/declare_pilot/measure.py)

## T1. Exact stop-now verdict

For a set `Q`, write `LΣ(Q) = ⋂{LΣ(r) : r ∈ Q}`. By the progression
identity and the properties of normalization and splitting,

```text
w ∈ LΣ(Dₛ(Q))  iff  ∀r ∈ Q, w ∈ LΣ(Eₛ(r))
               iff  ∀r ∈ Q, s·w ⊨ r
               iff  s·w ∈ LΣ(Q).
```

Induction on the consumed prefix gives
`w ∈ LΣ(Q(u)) iff u·w ⊨ ⋀ᵢ φᵢ`. This proves the residual invariant
for all continuations, including `w = ε`.

The sign-activated CILP rule layer realizes the emissions on bipolar
inputs. With weight magnitude `W > 0`, a matching body reaches
preactivation `W/2` and a body with a mismatch reaches at most
`−3W/2`. An output with `m > 0` rules has preactivation
`W(2j − 1)` when `j` of them fire. Thus the output expresses OR,
and a head with no rules has a fixed negative bias. The network applies
this recipe to the guards and takes an elementwise maximum over the
modules' outputs, realizing `Dₛ`.
[CILP activation and weights](../../src/monitors/rulerunner/cilp.py) · [Network recurrence](../../src/monitors/progression/structured.py)

On a step reading `s` after `u`, the network reads `Q(u)` and
computes `last(r,s)` for each root by a bottom-up pass over the closure.
The last-cell rules are precisely the one-cell truth conditions. Atoms
are clamped, Boolean nodes apply their connectives, `F/G` copy the
operand, `U/R` copy the right operand, strong Next is false and weak
Next is true. Induction over the subformula order gives
`last(r,s) = [s ⊨ r]`. The readout conjoins these bits for active
roots, yielding

```text
stop_now(u·s) = ⋀{last(r,s) : r ∈ Q(u)}
              = [ε ∈ LΣ(Q(u·s))]
              = [u·s ⊨ ⋀ᵢ φᵢ].
```

The empty prefix uses `holds_empty` on the initial conjunction, or
equivalently on every initial root. The structured monitor exposes this
case in `final_verdict`. The pilot records `last` after each consumed
cell and checks it against the conjunction of the lazy engines'
`final_verdict` values.
[Structured readout](../../src/monitors/progression/structured.py) · [Lazy engine](../../src/monitors/progression/engine.py) · [Pilot reference check](../../experiments/declare_pilot/measure.py)

## T2. Permanent verdicts from individual roots

For a prefix `u`, permanence quantifies over every continuation in
`Σ*`. The prefix is permanently satisfied iff `LΣ(Q(u)) = Σ*`,
and permanently violated iff `LΣ(Q(u)) = ∅`. Exact labels for an
individual root can be defined by the same conditions on `LΣ(r)`.
For a finite local closure they can be computed from the reachable sets
starting at `{r}` under the permitted letters. A set is accepting iff
every root in it accepts `ε`. Reachability of an accepting set witnesses
satisfiability. Reachability of a rejecting set witnesses failure of
validity. Both checks include the starting set.

**Permanent satisfaction is exact.** Take `Q = Q(u)`. If
`LΣ(r) = Σ*` for every `r ∈ Q`, then their intersection is `Σ*`.
Conversely, if the intersection is `Σ*`, it is contained in each
`LΣ(r)`, which in turn is contained in `Σ*`. Thus each root is
valid. For `Q = ∅`, the universal condition is vacuously true.

**Permanent violation is sound.** If some `r ∈ Q` has
`LΣ(r) = ∅`, the intersection is empty. The reverse implication fails
when separately satisfiable roots have no common satisfying continuation.

**Minimal counterexample.** Use the separate constraints `X true` and
`WX false`, and read one arbitrary permitted event. The successor root
set is `{F true, G false}`. On any nonempty alphabet,
`LΣ(F true) = Σ⁺` and `LΣ(G false) = {ε}`. A single event witnesses
satisfiability of the first root, and stopping immediately witnesses
satisfiability of the second. Their intersection is empty, so both
individual verdicts are undecided and the conjunction is permanently
violated. Two active roots are necessary because the intersection of
zero roots is `Σ*` and the intersection of one is its own language.
The example needs only one permitted event type, no atomic tests, and
one cell for a post-step verdict.

**The alphabet must agree.** For one-hot events over `{a,b}`,
`G !(a & b)` is valid, including on `ε` and on single-event traces.
Over unrestricted valuations the one-cell trace `({a,b})` refutes
validity. A local test may use the projection of the common alphabet
onto the root's atoms. Each projected word lifts letter by letter to a
word over the common alphabet, and truth depends only on that
projection. A projection can contain the all-false letter, for example
when a global event occurs outside the root's atom set.

The theorem assumes exact individual-root labels on the chosen alphabet.
The lazy engine's literal `TRUE`/`FALSE` check recognizes a subset of
such labels. The standard structured monitor classifies reachable
aggregate root sets over unrestricted valuations via reverse
reachability, so its head also detects joint violations. In the pilot the
same network class receives a dummy aggregate graph with empty sink and
trap sets. The measured readout is the stop-now bit. The pilot's
`run_agg` counts reachable sets on the single-event alphabet.
[Lazy constant checks](../../src/monitors/progression/engine.py) · [Sink and trap classification](../../src/monitors/progression/eager.py) · [Structured head](../../src/monitors/progression/structured.py) · [Pilot workers](../../experiments/declare_pilot/measure.py)
