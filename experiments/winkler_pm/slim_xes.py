"""Stream an XES log into a slim XES: trace concept:name, event concept:name and time:timestamp.

    python3 -I experiments/winkler_pm/slim_xes.py <in.xes[.gz]> <out.xes.gz>

DeclareMiner reads only the case id (trace concept:name) and the event
concept:name; pm4py's import also requires (and orders by) time:timestamp. The
slim log therefore mines the same model. This lets BPIC 2017-2019
fit in memory. Event order is preserved; no event is dropped.
"""

from __future__ import annotations

import gzip
import sys
from xml.etree.ElementTree import iterparse
from xml.sax.saxutils import quoteattr


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def main():
    src, dst = sys.argv[1:3]
    opener = gzip.open if src.endswith(".gz") else open
    n_traces = n_events = 0
    with opener(src, "rb") as fin, gzip.open(dst, "wt", encoding="utf-8") as out:
        out.write('<?xml version="1.0" encoding="UTF-8" ?>\n<log xes.version="1.0">\n')
        depth, trace_name, events, stamp, name = 0, None, [], None, None
        for ev, el in iterparse(fin, events=("start", "end")):
            tag = local(el.tag)
            if ev == "start":
                if tag in ("trace", "event"):
                    depth += 1
                continue
            if tag == "string" and el.get("key") == "concept:name":
                if depth == 2:
                    name = el.get("value")
                elif depth == 1:
                    trace_name = el.get("value")
            elif tag == "date" and el.get("key") == "time:timestamp" and depth == 2:
                stamp = el.get("value")
            elif tag == "event":
                depth -= 1
                events.append((name, stamp))
                name, stamp = None, None
                el.clear()
            elif tag == "trace":
                depth -= 1
                out.write(
                    f'<trace><string key="concept:name" value={quoteattr(str(trace_name))}/>\n'
                )
                for name, when in events:
                    stamp_xml = (
                        f'<date key="time:timestamp" value={quoteattr(when)}/>'
                        if when
                        else ""
                    )
                    out.write(
                        f'<event><string key="concept:name" value={quoteattr(str(name))}/>{stamp_xml}</event>\n'
                    )
                out.write("</trace>\n")
                n_traces += 1
                n_events += len(events)
                trace_name, events = None, []
                el.clear()
        out.write("</log>\n")
    print(f"{src}: {n_traces} traces, {n_events} events -> {dst}")


if __name__ == "__main__":
    main()
