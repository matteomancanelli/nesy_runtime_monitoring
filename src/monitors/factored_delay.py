"""Family-specific symbolic circuit for F(a & X^k b), k >= 1.

This is a deliberately strong, hand-specialized baseline, not a general LTLf
compiler or a new monitoring algorithm. A circular byte buffer stores the last
k a-observations; a sticky acceptance bit records a witnessed pair. It avoids
enumerating the 2^k possible histories and gives exact permanent prefix labels
for this family. Missing future cells cannot fulfill Strong Next at END.
"""

from __future__ import annotations

from src.formula.compiler import Observation
from src.monitors.base import Monitor, Verdict
from src.monitors.rulerunner.parse_tree import Op, parse


class FactoredDelayMonitor(Monitor):
    def __init__(self, delay: int, trigger: str = "a", target: str = "b") -> None:
        if delay < 1 or trigger == target:
            raise ValueError("requires k >= 1 and distinct trigger/target atoms")
        self.delay, self.trigger, self.target = delay, trigger, target
        self.reset()

    @classmethod
    def compile(cls, formula: str) -> FactoredDelayMonitor:
        root = parse(formula)
        if root.op is not Op.EVENTUALLY or root.children[0].op is not Op.AND:
            raise ValueError("only F(a & X^k b) is supported")
        trigger, target = root.children[0].children
        delay = 0
        while target.op is Op.NEXT:
            delay += 1
            target = target.children[0]
        if trigger.op is not Op.ATOM or target.op is not Op.ATOM:
            raise ValueError("requires atomic trigger and target")
        return cls(delay, trigger.atom, target.atom)

    def reset(self) -> None:
        self.history = bytearray(self.delay)
        self.cursor = 0
        self.accepted = False

    def step(self, obs: Observation) -> Verdict:
        if not self.accepted:
            self.accepted = bool(
                self.history[self.cursor] and obs.get(self.target, False)
            )
            self.history[self.cursor] = bool(obs.get(self.trigger, False))
            self.cursor = (self.cursor + 1) % self.delay
        return Verdict.SATISFY if self.accepted else Verdict.UNDECIDED

    def final_verdict(self) -> Verdict:
        return Verdict.SATISFY if self.accepted else Verdict.VIOLATE


class SymbolicEventPipelineMonitor(Monitor):
    """Generic existing bounded-event evaluator + symbolic RuleRunner skeleton.

    This baseline uses the same event extraction and cached admission as the
    neural pipeline, with no tensor lowering or state enumeration. It isolates
    the value of symbolic factorization from that of neural execution.
    """

    def __init__(self, formula: str) -> None:
        from src.monitors.rulerunner.bounded import (
            BoundedEventPipeline,
            eventize_bounded_islands,
        )
        from src.monitors.rulerunner.certificates import ensure_certificate
        from src.monitors.rulerunner.engine import RuleEngine

        self.eventized = eventize_bounded_islands(formula)
        self.certificate, self.certificate_source = ensure_certificate(
            self.eventized.skeleton, "cached"
        )
        if (
            not self.certificate.language_equivalent
            or not self.certificate.prefix_sound
        ):
            raise ValueError("unsafe RuleRunner skeleton")
        self.pipeline = BoundedEventPipeline(self.eventized)
        self.engine = RuleEngine.from_formula(self.eventized.skeleton)
        self.reset()

    @classmethod
    def compile(cls, formula: str) -> SymbolicEventPipelineMonitor:
        return cls(formula)

    def reset(self) -> None:
        self.pipeline.reset()
        self.engine.reset()
        self.seen = False
        self.decided = Verdict.UNDECIDED

    def step(self, obs: Observation) -> Verdict:
        self.seen = True
        if self.decided is Verdict.UNDECIDED:
            cell = self.pipeline.push(obs)
            if cell is not None:
                self.decided = self.engine.step(cell)
        return self.decided

    def final_verdict(self) -> Verdict:
        if not self.seen:
            return Verdict.SATISFY if self.eventized.empty_value else Verdict.VIOLATE
        if self.decided is Verdict.UNDECIDED:
            for cell in self.pipeline.finish():
                self.decided = self.engine.step(cell)
            if self.decided is Verdict.UNDECIDED:
                self.decided = self.engine.final_verdict()
        return self.decided
