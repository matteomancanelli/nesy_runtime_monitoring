import json
import os
import sys

out = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
by = {}
for r in rows:
    by.setdefault(r["id"], {})[r["kind"]] = r


def fmt_dfa(r):
    if r is None:
        return "-"
    if r.get("ok"):
        return f"{r['states']} ({r['compile_s']:.2f}s)"
    return {"timeout": "TIMEOUT", "skipped_after_two_smaller_failures": "skip(>)"}.get(
        r.get("status"), "FAIL")


print(f"{'model':16s} {'cons':>4s} {'chars':>6s} | {'MONA (ltlf2dfa)':>16s} {'Lydia':>16s} | "
      f"{'roots':>5s} {'closure':>7s} {'nnz W':>8s} {'build':>7s} {'step ms':>7s} {'mism':>4s} | {'agg sets':>10s}")
mona_cross = [0, 0]
for mid, k in by.items():
    root, mona, lyd, agg = k.get("root"), k.get("mona"), k.get("lydia"), k.get("agg")
    if root and root.get("ok"):
        rs = (f"{root['roots']:5d} {root['closure']:7d} {root['nonzero_weights']:8d} "
              f"{root['graph_s'] + root['net_s']:6.1f}s {1000 * root['run_s'] / root['steps']:7.2f} "
              f"{root['ref_prefix_mismatches']:4d}")
        assert root["log_traces_accepted"], mid
    else:
        rs = f"{'FAIL ' + str(root.get('status') if root else '-'):>40s}"
    if agg and agg.get("ok"):
        ag = f"{agg['aggregate_states']}{'' if agg['complete'] else '+'}"
    else:
        ag = "FAIL"
    # cross-check network bits against MONA DFA bits
    pb = os.path.join(out, f"{mid}.root.bits.json")
    mb = os.path.join(out, f"{mid}.mona.bits.json")
    if os.path.exists(pb) and os.path.exists(mb):
        a, b = json.load(open(pb)), json.load(open(mb))
        mism = sum(x != y for ra, rb in zip(a, b) for x, y in zip(ra, rb))
        mona_cross[0] += mism
        mona_cross[1] += sum(map(len, a))
    r0 = root or {}
    print(f"{mid:16s} {r0.get('n_constraints', 0):4d} {r0.get('formula_chars', 0):6d} | "
          f"{fmt_dfa(mona):>16s} {fmt_dfa(lyd):>16s} | {rs} | {ag:>10s}")
print("network vs MONA-DFA prefix mismatches:", mona_cross[0], "of", mona_cross[1])
tot = [r for r in rows if r["kind"] == "root" and r.get("ok")]
print("network vs per-constraint progression mismatches:",
      sum(r["ref_prefix_mismatches"] for r in tot), "of", sum(r["prefixes"] for r in tot))
