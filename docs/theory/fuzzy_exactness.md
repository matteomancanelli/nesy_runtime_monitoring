# When ∂LTLf's product semantics is a probability (T3)

Status: proof sketch, 2026-11-21 (WS-B). Numbers: [WS-B report](../reports/WS-B-fuzzy-vs-exact.md).
Code: [semantics.py](../../experiments/fuzzy_exact/semantics.py) (`unrolling_read_once`).

## Setting

Fix an LTLf formula φ, a trace length n ≥ 1, and variables
X = {X[a,t] : a an atom of φ, 0 ≤ t < n}. Under the **Bernoulli law** the X[a,t]
are independent with P(X[a,t]=1) = p[a,t]. The exact value is

    P_n(φ)(p) = P(the random trace of length n satisfies φ).

∂LTLf's product semantics (arXiv 2608.16443, §4.1–4.2) uses x⊗y = xy,
x⊕y = x+y−xy, ⊖x = 1−x and x⇒y = (⊖x)⊕y. X is 0 and WX is 1 at the last
instant, and F, G, U and R use their expansion laws. Write v_n(φ)(p) for its value
at position 0, with atom values p[a,t].

**Unrolling.** U_n(φ) is the Boolean formula tree obtained by expanding the
same recursion over positions 0..n−1:
- Fφ at i is φ_i ∨ Fφ_{i+1}, and Gφ at i is φ_i ∧ Gφ_{i+1};
- φUψ at i is ψ_i ∨ (φ_i ∧ (φUψ)_{i+1}), and φRψ at i is ψ_i ∧ (φ_i ∨ (φRψ)_{i+1});
- X and WX past the end become the constants 0 and 1.

Constants are then folded away using x∧0=0, x∧1=x, x∨1=1, x∨0=x and ¬c. The folded
tree either is a constant or contains no constant leaves.

Two facts follow by construction:
1. v_n(φ) is the product-semantics evaluation of U_n(φ). The ∂LTLf backward
   pass evaluates this tree on a DAG with shared subterms, which gives the same
   value. Constant folding commutes with the t-norm operations above.
2. On crisp traces U_n(φ) is equivalent to φ, by the LTLf expansion laws with
   strong and weak next at the end. Hence P_n(φ) = P(U_n(φ)(X) = 1).

**Read-once.** U_n(φ) is read-once if every variable occurs at most once in
the folded tree. Equivalently, at every binary node the two children have
disjoint variable sets.

## Theorem

For every φ and n:

    v_n(φ) = P_n(φ) on all of [0,1]^X   ⟺   the folded unrolling U_n(φ) is read-once.

If U_n(φ) is not read-once, then v_n(φ)(p) ≠ P_n(φ)(p) for all p in a dense open
subset of (0,1)^X, whose complement has Lebesgue measure zero. Inputs with a
continuous density therefore show a nonzero gap almost surely.

### Proof sketch

(⇐) This is the standard independence argument, by induction on the tree. For
a node with children A and B on disjoint variable sets, the events {A=1} and {B=1}
are independent. So P(A∧B) = P(A)P(B), P(A∨B) = P(A)+P(B)−P(A)P(B) and
P(¬A) = 1−P(A), which are exactly ⊗, ⊕ and ⊖. At the leaves, P(X[a,t]=1) = p[a,t].

(⇒) View every node value as a polynomial in the p's.

*Lemma A (no absorption).* For p in the open cube (0,1)^X, every node of a
folded, non-constant tree has a value strictly inside (0,1). This holds for
leaves. The interval (0,1) is closed under 1−x, under xy and under
1−(1−x)(1−y). In particular no node polynomial is identically 0 or 1.

*Lemma B (degree is additive).* For a variable x, write deg_x for the degree in
p_x over the ring of polynomials in the other variables, which is an integral
domain.
- deg_x(fg) = deg_x f + deg_x g for nonzero f and g.
- deg_x(1−(1−f)(1−g)) = deg_x(1−f) + deg_x(1−g) for f, g ≢ 1.
- deg_x(1−f) = deg_x f.

By Lemma A these conditions always hold. Hence deg_x of a node equals the
number of occurrences of x in its subtree. In particular, syntactic occurrence
equals polynomial dependence.

Now suppose x occurs k ≥ 2 times. Then deg_x v_n(φ) = k ≥ 2. The exact P_n(φ) is
multilinear: it is a sum over assignments of products of p or 1−p, one factor
per variable. So deg_x P_n(φ) ≤ 1, and the two polynomials differ. Two
polynomials that agree on a nonempty open set are equal. So the difference
vanishes only on a proper algebraic subset, which is closed, nowhere dense and
null. ∎

Remarks.
- The criterion is **syntactic and length-dependent**. It concerns ∂LTLf's
  own expansion of the given syntax, not the language of φ. Equivalent
  formulas can fall on different sides.
- Crisp inputs (the cube's corners) always agree, since both sides are Boolean.
- In the generic case the gap is not zero. Its size is an empirical matter;
  see the WS-B report.

## Instances

The checks below agree with the theorem on every (formula, length) in the H2 grid.

| Formula | Read-once unrolling? | Note |
|---|---|---|
| `F(a & X b)`, `G(a -> X b)` | yes, all n | each instance reads (a,t), (b,t+1) |
| `F a -> F b`, `!(F a & F b)` | yes | disjoint atoms under ∨/∧ |
| `a U b` | yes, all n | b₀ ∨ (a₀ ∧ (b₁ ∨ (a₁ ∧ …))) |
| `G(a -> F b)` (Response) | no for n ≥ 2 | F b at t and at t+1 share b_{t+1} |
| `(!b U a) \| G(!b)` (Precedence) | no for n ≥ 2 | b read on both sides of ∨ |
| `F(a & X a)` | no for n ≥ 3 | instances t and t+1 share a_{t+1} |
| `F(a & !(X a))` | no for n ≥ 2 | negated tail: the last instance folds to `a`, so it stays non-constant |
| `F(a & X^k a)` | no for n ≥ 2k+1 | the later instance must still be non-constant |

## Relation to our certified fragment

Our [probabilistic compiler](../../src/monitors/rulerunner/probabilistic_dependencies.py)
admits three constructions ([probabilistic_semantics.md](probabilistic_semantics.md)):

1. **Read-once events** `F β`/`G β`. Each atom of β has a fixed offset, so instance t
   reads (a, t+d_a). Distinct instances read distinct variables, and different
   atoms are distinct. The unrolling is read-once for every n, so ∂LTLf's
   value is exact here.
2. **Two occurrences of one atom at offsets 0 and k.** Instances t and t+k share
   (a, t+k). The unrolling stops being read-once once the later instance is
   non-constant (n ≥ 2k+1, or n ≥ k+1 when a negation keeps the tail
   non-constant). From then on ∂LTLf's value is **not** exact, while our
   residue-chain messages are.
3. **Boolean composition with disjoint atom scopes.** This preserves
   read-once-ness, so it is exact under ∂LTLf iff its parts are.

So neither exactness region contains the other:
- `a U b` and `F a -> F b`-style compositions of Until are read-once (∂LTLf-exact),
  but our compiler rejects `a U b`;
- `F(a & X a)` is admitted and exact for us, but not read-once.

This refines the "none / root-level / gate-level" hierarchy of ROADMAP T5. The
fuzzy level (read-once unrollings) is a *different* fragment, not a sub-fragment of
the certified one. It is nested only inside the joint (DFA belief) level, which is
exact for everything.

## Categorical inputs (∂LTLf's benchmark law)

In ∂LTLf's generator each stream s holds exactly one class per step. The
categorical variable is Y[s,t], and the atom "s=c" reads it. The (⇐)
direction carries over verbatim with variables Y[s,t]: if every binary node's
children read disjoint *stream-time* variables, the product value is exact,
because reading one class of Y[s,t] once has probability p[s,c,t]. Reading two
classes of the same Y[s,t], or one class twice, breaks independence.

We do not claim the converse for the categorical law, because the simplex
constraint Σ_c p[s,c,t] = 1 can cancel degrees. Empirically the stream-time
read-once flag predicted exactness on every formula tested
(h5_categorical_demo.csv).

Consequence for Declare: a single-stream log puts every activity in one categorical
variable per step. So `G(a -> X b)` reads Y[t+1] twice (as b and as the next a)
and is not exact under that law. This holds for our monitor too, which assumes
the Bernoulli law.
