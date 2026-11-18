"""Focused sensor-contract extension, with a fixed input law per contract family.

These are illustrative synthetic sensor requirements, not industrial data.
Hidden atom/time bits are independent conditional on the sensor features.
Only whole-trace labels enter training; atomic truth is diagnostic only.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import torch
from torch import nn

from src.benchmarks.q3_capabilities import metrics, wilson
from src.monitors.rulerunner.probabilistic_dependencies import (
    compile_probabilistic_monitor,
    state_storage_bytes,
)
from src.monitors.sparse_probability import SparseProbabilityDFA
from src.monitors.trace_bdd import TraceBDDCircuit

FAMILIES = ("delayed", "recurrence", "persistence", "composed")
SEEDS = (6501, 6502, 6503, 6504, 6505)


@dataclass(frozen=True)
class Contract:
    family: str
    delay: int
    length: int

    def __post_init__(self):
        if self.family not in FAMILIES or self.delay < 1 or self.length < 0:
            raise ValueError("unknown family, nonpositive delay or negative length")

    @property
    def name(self):
        return f"{self.family}_k{self.delay}_l{self.length}"

    @property
    def formula(self):
        strong = " ".join(["X"] * self.delay)
        weak = " ".join(["WX"] * self.delay)
        return {
            "delayed": f"F(a & {strong} b)",
            "recurrence": f"F(a & {strong} a)",
            "persistence": f"G(a -> {weak} a)",
            "composed": f"F(a & {strong} b) & G(c -> {weak} c)",
        }[self.family]

    @property
    def atoms(self):
        return {
            "delayed": ("a", "b"),
            "recurrence": ("a",),
            "persistence": ("a",),
            "composed": ("a", "b", "c"),
        }[self.family]

    def record(self):
        return {
            **asdict(self),
            "name": self.name,
            "formula": self.formula,
            "atoms": list(self.atoms),
        }


def contract_grid():
    return [
        Contract(f, k, length)
        for f in FAMILIES
        for k, length in ((1, 8), (2, 8), (4, 8), (2, 16))
    ]


def labels_from_bits(contract, bits):
    """Direct finite-trace labels; no probabilistic engine generates targets."""
    k = contract.delay
    pairs = max(bits.shape[1] - k, 0)
    first, later = bits[:, :pairs], bits[:, k : k + pairs]
    if contract.family == "delayed":
        return (first[..., 0] & later[..., 1]).any(1).double()
    if contract.family == "recurrence":
        return (first[..., 0] & later[..., 0]).any(1).double()
    if contract.family == "persistence":
        return (~first[..., 0] | later[..., 0]).all(1).double()
    return (
        (first[..., 0] & later[..., 1]).any(1) & (~first[..., 2] | later[..., 2]).all(1)
    ).double()


def independent_witness_approximation(contract, p):
    """Intentionally invalid for overlapping witnesses, even with iid inputs."""
    k = contract.delay
    pairs = max(p.shape[1] - k, 0)
    first, later = p[:, :pairs], p[:, k : k + pairs]
    if contract.family == "delayed":
        return 1 - (1 - first[..., 0] * later[..., 1]).prod(1)
    if contract.family == "recurrence":
        return 1 - (1 - first[..., 0] * later[..., 0]).prod(1)
    if contract.family == "persistence":
        return (1 - first[..., 0] * (1 - later[..., 0])).prod(1)
    return (1 - (1 - first[..., 0] * later[..., 1]).prod(1)) * (
        1 - first[..., 2] * (1 - later[..., 2])
    ).prod(1)


def calibrated_teacher(n=65536, seed=6599):
    """Set family priors using an independent feature sample, never task labels.

    Reference delay 2 / length 8 targets roughly balanced trace labels. Biases
    are then FROZEN across the delay/length grid: saturation is not filtered.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n, 3), generator=g, dtype=torch.float64)
    signal = 2.4 * x[:, 0] * x[:, 1] + 1.5 * x[:, 2]

    def marginal(family, target):
        monitor = compile_probabilistic_monitor(Contract(family, 2, 8).formula)
        lo, hi = 0.000001, 0.5
        increasing = family != "persistence"
        for _ in range(48):
            mid = (lo + hi) / 2
            score = monitor.acceptance_probability_tensor(
                torch.full((8, len(monitor.atoms)), mid, dtype=torch.float64)
            ).item()
            if (score < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def bias(target):
        lo, hi = -16.0, 16.0
        for _ in range(48):
            mid = (lo + hi) / 2
            if torch.sigmoid(signal + mid).mean().item() < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    targets = {
        "delayed": [marginal("delayed", 0.5)] * 2,
        "recurrence": [marginal("recurrence", 0.5)],
        "persistence": [marginal("persistence", 0.5)],
        "composed": [marginal("delayed", 0.7)] * 2 + [marginal("persistence", 0.72)],
    }
    return {
        "calibration_seed": seed,
        "calibration_feature_vectors": n,
        "reference_delay": 2,
        "reference_length": 8,
        "families": {
            f: {"atom_mean_targets": rates, "biases": [bias(rate) for rate in rates]}
            for f, rates in targets.items()
        },
        "policy": "calibrate once from independent features; fixed within family",
    }


def sensor_dataset(contract, n, generator, teacher):
    x = torch.randn(
        (n, contract.length, len(contract.atoms), 3),
        generator=generator,
        dtype=torch.float64,
    )
    bias = torch.tensor(
        teacher["families"][contract.family]["biases"], dtype=torch.float64
    )
    p = torch.sigmoid(2.4 * x[..., 0] * x[..., 1] + 1.5 * x[..., 2] + bias)
    bits = torch.rand(p.shape, generator=generator) < p
    return x, p, bits, labels_from_bits(contract, bits)


class SensorPerceptor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = nn.ModuleList(
            nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 1))
            for _ in range(channels)
        )
        self.double()

    def forward(self, x):
        return torch.stack(
            [
                torch.sigmoid(head(x[..., i, :]).squeeze(-1))
                for i, head in enumerate(self.channels)
            ],
            dim=-1,
        )


def audit_contract(contract, teacher):
    monitor = compile_probabilistic_monitor(contract.formula)
    sparse = SparseProbabilityDFA.compile(contract.formula)
    bdd = TraceBDDCircuit.compile(contract.formula, contract.length, order="time")
    assert monitor.atoms == sparse.atoms == bdd.atoms == contract.atoms
    g = torch.Generator().manual_seed(6601)
    _, p, bits, y = sensor_dataset(contract, 8, g, teacher)
    p.requires_grad_()
    methods = {"stream": monitor, "sparse_dfa": sparse, "time_order_bdd": bdd}
    values, gradients = [], []
    for method in methods.values():
        score = method.acceptance_probability_tensor(p)
        values.append(score)
        gradients.append(torch.autograd.grad(score.sum(), p, retain_graph=True)[0])
        torch.testing.assert_close(
            method.acceptance_probability_tensor(bits.double()),
            y,
            atol=1e-12,
            rtol=1e-12,
        )
    for score, grad in zip(values[1:], gradients[1:], strict=True):
        torch.testing.assert_close(score, values[0], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(grad, gradients[0], atol=1e-12, rtol=1e-12)
    naive = independent_witness_approximation(contract, p)
    naive_grad = torch.autograd.grad(naive.sum(), p)[0]
    # Views of a single large input allocation detect history aliasing.
    storage = []
    with torch.no_grad():
        whole = torch.rand(
            (16, 2048, len(contract.atoms)), generator=g, dtype=torch.float64
        )
        monitor.reset()
        for cell in range(2048):
            monitor.step(whole[:, cell])
            if cell + 1 in (8, 16, 128, 2048):
                storage.append(
                    {
                        "length": cell + 1,
                        "live_state_bytes": state_storage_bytes(monitor),
                    }
                )
    assert len({r["live_state_bytes"] for r in storage}) == 1
    return {
        **contract.record(),
        "max_probability_error": max(
            (v - values[0]).abs().max().item() for v in values[1:]
        ),
        "max_input_gradient_error": max(
            (v - gradients[0]).abs().max().item() for v in gradients[1:]
        ),
        "naive_max_probability_error": (naive - values[0]).abs().max().item(),
        "naive_max_gradient_error": (naive_grad - gradients[0]).abs().max().item(),
        "sparse_artifact": sparse.artifact_stats,
        "bdd_artifact": bdd.artifact_stats,
        "no_grad_storage": storage,
    }


def learning_contract(
    contract,
    teacher,
    seeds=SEEDS,
    steps=240,
    train_n=2048,
    test_n=4096,
    paired_sparse=False,
    extra_methods=None,
):
    stream = compile_probabilistic_monitor(contract.formula)
    methods = {"stream": stream.acceptance_probability_tensor}
    if paired_sparse:
        methods["sparse_dfa"] = SparseProbabilityDFA.compile(
            contract.formula
        ).acceptance_probability_tensor
    if extra_methods:
        if set(extra_methods) & set(methods):
            raise ValueError("extra method names must be distinct")
        methods.update(extra_methods)
    rows = []
    for seed in seeds:
        print(f"  {contract.name}: seed {seed}", flush=True)
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        train_x, _, _, train_y = sensor_dataset(contract, train_n, g, teacher)
        test_x, truth_p, test_bits, test_y = sensor_dataset(
            contract, test_n, g, teacher
        )
        initial = SensorPerceptor(len(contract.atoms))
        batches = [torch.randint(train_n, (512,), generator=g) for _ in range(steps)]
        with torch.no_grad():
            oracle = stream.acceptance_probability_tensor(truth_p)
            naive = independent_witness_approximation(contract, truth_p)
            controls = {
                "untrained": metrics(
                    stream.acceptance_probability_tensor(initial(test_x)), test_y
                ),
                "train_prevalence_constant": metrics(
                    torch.full_like(test_y, train_y.mean().item()), test_y
                ),
                "known_posterior": metrics(oracle, test_y),
                "known_posterior_rounded": metrics(
                    labels_from_bits(contract, truth_p >= 0.5), test_y
                ),
                "naive_witness": metrics(naive, test_y),
                "naive_expected_excess_brier": ((naive - oracle) ** 2).mean().item(),
            }
            certainty = torch.maximum(oracle, 1 - oracle)
            selected = certainty >= 0.9
            count = int(selected.sum())
            errors = int(((oracle[selected] >= 0.5) != test_y[selected].bool()).sum())
            confidence = {
                "threshold": 0.9,
                "selected": count,
                "coverage": count / test_n,
                "observed_error": errors / count if count else None,
                "expected_error": (1 - certainty[selected]).mean().item()
                if count
                else None,
                "wilson_95": wilson(errors, count),
            }
        reference = None
        for name, reason in methods.items():
            model = copy.deepcopy(initial)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
            history = []
            for step, indices in enumerate(batches):
                optimizer.zero_grad()
                score = reason(model(train_x[indices])).clamp(1e-9, 1 - 1e-9)
                loss = nn.functional.binary_cross_entropy(score, train_y[indices])
                loss.backward()
                optimizer.step()
                if step == 0 or (step + 1) % 20 == 0 or step + 1 == steps:
                    with torch.no_grad():
                        history.append(
                            {
                                "step": step + 1,
                                "train_bce": metrics(reason(model(train_x)), train_y)[
                                    "bce"
                                ],
                            }
                        )
            parameters = torch.cat([p.detach().flatten() for p in model.parameters()])
            if reference is None:
                reference = parameters.clone()
            error = (parameters - reference).abs().max().item()
            torch.testing.assert_close(parameters, reference, atol=1e-8, rtol=1e-8)
            with torch.no_grad():
                event_p = model(test_x)
                diagnostic = []
                for channel in range(len(contract.atoms)):
                    truth, pred = test_bits[..., channel], event_p[..., channel] >= 0.5
                    tpr = pred[truth].double().mean().item() if truth.any() else None
                    tnr = (
                        (~pred[~truth]).double().mean().item()
                        if (~truth).any()
                        else None
                    )
                    diagnostic.append(
                        {
                            "atom": contract.atoms[channel],
                            "true_positive_fraction": truth.double().mean().item(),
                            "predicted_positive_fraction": pred.double().mean().item(),
                            "balanced_accuracy": (tpr + tnr) / 2
                            if tpr is not None and tnr is not None
                            else None,
                            "posterior_mse": (
                                (event_p[..., channel] - truth_p[..., channel]) ** 2
                            )
                            .mean()
                            .item(),
                        }
                    )
                rows.append(
                    {
                        **contract.record(),
                        "seed": seed,
                        "method": name,
                        "train_traces": train_n,
                        "test_traces": test_n,
                        "steps": steps,
                        "parameter_count": parameters.numel(),
                        "train_prevalence": train_y.mean().item(),
                        "test_prevalence": test_y.mean().item(),
                        "max_parameter_error_to_stream": error,
                        "learning_curve": history,
                        "test": metrics(reason(event_p), test_y),
                        "thresholded_test": metrics(
                            labels_from_bits(contract, event_p >= 0.5), test_y
                        ),
                        "controls": controls,
                        "oracle_confidence": confidence,
                        "atomic_diagnostics_evaluation_only": diagnostic,
                    }
                )
    return rows


def admission_catalogue():
    entries = (
        ("F(a & X b)", True, "disjoint event supports"),
        ("F(a & X a)", True, "two occurrences, residue-chain dependence"),
        ("F(a & X b) & G(c -> WX c)", True, "disjoint clause scopes"),
        ("F(a & X a & X X a)", False, "three occurrences unsupported"),
        ("F(a & X b) & G a", False, "shared atoms across clauses"),
        ("G(a -> F b)", False, "unbounded response event"),
        ("G(X a & X X a)", False, "shifted repeated occurrences unsupported"),
        ("F(a & a)", False, "syntactic duplicate at the same offset"),
    )
    rows = []
    from src.monitors.rulerunner.probabilistic import UnsupportedProbabilisticFormula

    for formula, expected, reason in entries:
        try:
            monitor = compile_probabilistic_monitor(formula)
            row = {"admitted": True, "backend": type(monitor).__name__}
        except UnsupportedProbabilisticFormula as error:
            row = {"admitted": False, "error": str(error)}
        assert row["admitted"] == expected
        rows.append({"formula": formula, "expected": expected, "reason": reason, **row})
    return rows
