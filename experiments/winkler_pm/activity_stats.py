"""Per-log activity trace frequencies (fraction of traces containing each activity).

    python3 -I experiments/winkler_pm/activity_stats.py data/winkler_pm/slim <out.json>

Used to calibrate Declare4Py's itemsets_support: a model's propositions are the
activities whose trace frequency reaches it (frequent 1-itemsets).
"""

import gzip
import json
import sys
from pathlib import Path
from xml.etree.ElementTree import iterparse


def frequencies(path):
    counts, n, current = {}, 0, set()
    with gzip.open(path, "rb") as fh:
        for ev, el in iterparse(fh, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "event":
                for child in el:
                    if child.get("key") == "concept:name":
                        current.add(child.get("value"))
                el.clear()
            elif tag == "trace":
                n += 1
                for a in current:
                    counts[a] = counts.get(a, 0) + 1
                current = set()
                el.clear()
    return {
        "n_traces": n,
        "freq": {a: c / n for a, c in sorted(counts.items(), key=lambda kv: -kv[1])},
    }


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = {
        p.name.removesuffix(".xes.gz"): frequencies(p)
        for p in sorted(src.glob("*.xes.gz"))
    }
    out.write_text(json.dumps(res, indent=1))
    for s in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        k = [sum(f >= s for f in r["freq"].values()) for r in res.values()]
        print(
            f"itemsets_support={s}: propositions mean {sum(k) / len(k):.1f} max {max(k)}  per log {k}"
        )


if __name__ == "__main__":
    main()
