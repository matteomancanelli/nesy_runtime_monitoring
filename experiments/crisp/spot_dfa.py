"""Spot 2.16.3 `ltlf2dfa` (MTDFA) -> explicit state-based DFA table.

This is the single symbolic DFA source for the crisp protocol: the symbolic
monitor walks the table and DeepDFA is initialised from the same table.

Steps (all timed as construction):
1. `spot`: run the released `ltlf2dfa -H` on the formula (our strong `X` is
   Spot's `X[!]`), under an address-space cap.
2. `hoa_parse`: parse the HOA (transition-based acceptance, explicit labels)
   and evaluate every edge label on the deployed letters.
3. `split_minimize`: split states by the acceptance bit of the incoming
   transition (Spot's DFAs accept nonempty words only; the initial state is
   non-accepting), then Moore-minimise over the deployed alphabet and
   renumber in BFS order with the initial state 0.
4. `flags`: trap states (no accepting state reachable) and accepting sinks
   (only accepting states reachable), over the deployed alphabet.

The letter alphabet is a list of dicts {atom: bool}. Atoms absent from a
letter are false.
"""

from __future__ import annotations

import re
import resource
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np

from common import MEM_CAP, SPOT_BIN, SPOT_TIMEOUT_S

_X = re.compile(r"(?<![A-Za-z_0-9])X(?![A-Za-z_0-9\[])")
_WX = re.compile(r"(?<![A-Za-z_0-9])WX(?![A-Za-z_0-9\[])")


def to_spot(formula: str) -> str:
    """Our LTLf syntax -> Spot LTLf syntax (strong next is X[!], weak is X)."""
    s = _X.sub("X[!]", formula)
    return _WX.sub("X", s)


def boolean_alphabet(atoms: tuple[str, ...]) -> list[dict[str, bool]]:
    """2^|atoms| letters; letter index bit i is atoms[i]."""
    n = len(atoms)
    return [{a: bool((i >> j) & 1) for j, a in enumerate(atoms)} for i in range(1 << n)]


def onehot_alphabet(atoms: tuple[str, ...]) -> list[dict[str, bool]]:
    """|atoms| one-hot letters, then one 'other' letter (all false)."""
    letters = [{b: (b == a) for b in atoms} for a in atoms]
    letters.append({b: False for b in atoms})
    return letters


@dataclass
class DFATable:
    n_states: int
    n_letters: int
    delta: np.ndarray  # (n_states, n_letters) int32
    accepting: np.ndarray  # (n_states,) bool
    trap: np.ndarray  # (n_states,) bool
    sink: np.ndarray  # (n_states,) bool
    spot_states: int
    stages: dict = field(default_factory=dict)
    spot_peak_rss: int = 0

    @property
    def status(self) -> np.ndarray:
        """0 undecided, 1 permanently satisfied (sink), 2 permanently violated (trap)."""
        s = np.zeros(self.n_states, dtype=np.int8)
        s[self.sink] = 1
        s[self.trap] = 2
        return s

    def table_bytes(self) -> int:
        """Persistent storage of the plain monitor: int32 table + 3 flag bytes/state."""
        return int(self.n_states * self.n_letters * 4 + 3 * self.n_states)


class SpotFailure(RuntimeError):
    pass


def run_spot(formula: str, timeout: float = SPOT_TIMEOUT_S, cap: int = MEM_CAP) -> str:
    def limit():
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    with tempfile.NamedTemporaryFile("w", suffix=".ltlf") as fh:
        fh.write(to_spot(formula) + "\n")
        fh.flush()
        p = subprocess.run(
            [str(SPOT_BIN), "-F", fh.name, "-H"],
            capture_output=True, text=True, preexec_fn=limit, timeout=timeout,
        )
    if p.returncode != 0 or "--BODY--" not in p.stdout:
        raise SpotFailure(f"rc={p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    return p.stdout


_TOKEN = re.compile(r"\s*(\d+|t|f|!|&|\||\(|\))")


def _label_fn(label: str):
    out = []
    pos = 0
    while pos < len(label):
        m = _TOKEN.match(label, pos)
        if not m:
            raise ValueError(f"bad HOA label {label!r}")
        tok = m.group(1)
        pos = m.end()
        out.append({"t": "True", "f": "False", "!": " not ", "&": " and ", "|": " or "}.get(
            tok, f"v[{tok}]" if tok.isdigit() else tok))
    code = compile("".join(out).strip(), "<hoa-label>", "eval")
    return lambda v: bool(eval(code, {"__builtins__": {}}, {"v": v}))


def parse_hoa(hoa: str, letters: list[dict[str, bool]]):
    """-> (n, start, delta (n,|Σ|) int64 with -1 = missing, acc (n,|Σ|) bool)."""
    head, body = hoa.split("--BODY--", 1)
    n = int(re.search(r"^States:\s*(\d+)", head, re.M).group(1))
    start = int(re.search(r"^Start:\s*(\d+)", head, re.M).group(1))
    apm = re.search(r"^AP:\s*(\d+)(.*)$", head, re.M)
    aps = re.findall(r'"([^"]*)"', apm.group(2)) if apm else []
    if "explicit-labels" not in head and "trans-labels" not in head and aps:
        raise ValueError("expected explicit transition labels")
    vals = [tuple(letter.get(a, False) for a in aps) for letter in letters]
    nl = len(letters)
    delta = np.full((n, nl), -1, dtype=np.int64)
    acc = np.zeros((n, nl), dtype=bool)
    label_cache: dict[str, np.ndarray] = {}
    q = -1
    edge = re.compile(r"\[([^\]]*)\]\s*(\d+)\s*(\{[^}]*\})?")
    for line in body.splitlines():
        line = line.strip()
        if not line or line == "--END--":
            continue
        if line.startswith("State:"):
            q = int(line.split()[1])
            continue
        m = edge.match(line)
        if not m:
            raise ValueError(f"unparsed HOA line {line!r}")
        lab, dst, mark = m.group(1), int(m.group(2)), m.group(3)
        sel = label_cache.get(lab)
        if sel is None:
            fn = _label_fn(lab)
            sel = np.array([fn(v) for v in vals], dtype=bool)
            label_cache[lab] = sel
        delta[q, sel] = dst
        if mark and re.search(r"\b0\b", mark):
            acc[q, sel] = True
    return n, start, delta, acc


def split_minimize(n: int, start: int, delta: np.ndarray, acc: np.ndarray):
    """Transition-acceptance DFA -> minimal state-acceptance DFA (initial = 0)."""
    nl = delta.shape[1]
    # Complete with a rejecting sink (index n) if any letter is missing.
    missing = delta < 0
    if missing.any():
        delta = np.vstack([np.where(missing, n, delta), np.full((1, nl), n)])
        acc = np.vstack([np.where(missing, False, acc), np.zeros((1, nl), bool)])
        n += 1
    # Split: product state id = 2*q + bit.
    succ = 2 * delta + acc.astype(np.int64)  # (n, nl), split id of successor
    init = 2 * start
    seen = np.zeros(2 * n, dtype=bool)
    seen[init] = True
    frontier = np.array([init])
    while frontier.size:
        nxt = succ[frontier // 2].ravel()
        nxt = np.unique(nxt[~seen[nxt]])
        seen[nxt] = True
        frontier = nxt
    ids = np.flatnonzero(seen)
    remap = np.full(2 * n, -1, dtype=np.int64)
    remap[ids] = np.arange(ids.size)
    sdelta = remap[succ[ids // 2]]  # (m, nl)
    sacc = (ids % 2).astype(bool)
    m = ids.size
    # Moore refinement.
    block = sacc.astype(np.int64)
    nblocks = len(np.unique(block))
    while True:
        sig = np.column_stack([block, block[sdelta]])
        _, newblock = np.unique(sig, axis=0, return_inverse=True)
        newblock = newblock.ravel()
        k = int(newblock.max()) + 1
        block = newblock
        if k == nblocks:
            break
        nblocks = k
    # Quotient, BFS-renumbered from the initial block.
    q0 = block[remap[init]]
    qdelta = np.zeros((nblocks, nl), dtype=np.int64)
    qdelta[block] = block[sdelta]
    qacc = np.zeros(nblocks, dtype=bool)
    qacc[block] = sacc
    order = [q0]
    pos = {int(q0): 0}
    i = 0
    while i < len(order):
        for d in qdelta[order[i]]:
            d = int(d)
            if d not in pos:
                pos[d] = len(order)
                order.append(d)
        i += 1
    perm = np.array(order)
    inv = np.empty(nblocks, dtype=np.int64)
    inv[perm] = np.arange(nblocks)
    return inv[qdelta[perm]].astype(np.int32), qacc[perm]


def flags(delta: np.ndarray, accepting: np.ndarray):
    """trap: cannot reach an accepting state; sink: cannot reach a rejecting state."""
    n, nl = delta.shape
    src = np.repeat(np.arange(n), nl)
    dst = delta.ravel().astype(np.int64)

    def coreach(targets: np.ndarray) -> np.ndarray:
        mark = targets.copy()
        frontier = mark.copy()
        while frontier.any():
            preds = np.zeros(n, dtype=bool)
            preds[src[frontier[dst]]] = True
            frontier = preds & ~mark
            mark |= frontier
        return mark

    can_accept = coreach(accepting)
    can_reject = coreach(~accepting)
    return ~can_accept, ~can_reject


def _stage(name: str) -> None:
    """Stage marker on stderr (kept by the driver if the watchdog kills the
    worker, so a memory-cap kill can be attributed to a stage)."""
    import sys

    from common import current_rss

    print(f"[stage] {name} rss={current_rss()}", file=sys.stderr, flush=True)


def build_table(formula: str, letters: list[dict[str, bool]]) -> DFATable:
    stages = {}
    _stage("spot")
    t = time.perf_counter()
    hoa = run_spot(formula)
    stages["spot"] = time.perf_counter() - t
    import resource as _r
    spot_peak = _r.getrusage(_r.RUSAGE_CHILDREN).ru_maxrss * 1024
    _stage(f"hoa_parse ({len(hoa)} bytes of HOA)")
    t = time.perf_counter()
    n, start, delta, acc = parse_hoa(hoa, letters)
    del hoa
    stages["hoa_parse"] = time.perf_counter() - t
    _stage("split_minimize")
    t = time.perf_counter()
    qdelta, qacc = split_minimize(n, start, delta, acc)
    stages["split_minimize"] = time.perf_counter() - t
    _stage("flags")
    t = time.perf_counter()
    trap, sink = flags(qdelta, qacc)
    stages["flags"] = time.perf_counter() - t
    return DFATable(
        n_states=qdelta.shape[0], n_letters=qdelta.shape[1], delta=qdelta,
        accepting=qacc, trap=trap, sink=sink, spot_states=n, stages=stages,
        spot_peak_rss=spot_peak,
    )
