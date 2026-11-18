"""Small synthetic CPU capability pilots; not final performance experiments."""

from __future__ import annotations

import time
from collections.abc import Callable
from statistics import median

import torch
from torch import nn

from src.formula.compiler import compile_ltlf
from src.monitors.deep_dfa import DeepDFAMonitorFactored
from src.monitors.rulerunner.probabilistic import (
    ProbabilisticBoundedEventMonitor,
    offline_event_circuit,
)


def delay_formula(k: int) -> str:
    return f"F(a & {'X ' * k}b)"


def probability_audit() -> list[dict]:
    rows = []
    generator = torch.Generator().manual_seed(1401)
    for formula in (
        "F(a & X b)",
        "F(a & X X b)",
        "G(a -> X b)",
        "G(a -> WX b)",
        "F(a & X(b | !c))",
        "F(!(X a) & b)",
    ):
        monitor = ProbabilisticBoundedEventMonitor.compile(formula)
        automaton = DeepDFAMonitorFactored.compile(formula)
        assert monitor.atoms == automaton._dt.atoms
        p = (
            0.1
            + 0.8
            * torch.rand(
                (3, 5, len(monitor.atoms)), generator=generator, dtype=torch.float64
            )
        ).requires_grad_()
        outputs = [
            monitor.acceptance_probability_tensor(p),
            offline_event_circuit(monitor.spec, p),
            automaton.acceptance_probability_tensor(p),
        ]
        gradients = [
            torch.autograd.grad(s.sum(), p, retain_graph=True)[0] for s in outputs
        ]
        for score, gradient in zip(outputs[1:], gradients[1:], strict=True):
            torch.testing.assert_close(score, outputs[0], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(gradient, gradients[0], atol=1e-12, rtol=1e-12)
        rows.append(
            {
                "formula": formula,
                "horizon": monitor.spec.horizon,
                "atoms": list(monitor.atoms),
                "dfa_states": automaton._dt.n_states,
                "max_probability_error": max(
                    (s - outputs[0]).abs().max().item() for s in outputs[1:]
                ),
                "max_gradient_error": max(
                    (g - gradients[0]).abs().max().item() for g in gradients[1:]
                ),
            }
        )
    return rows


def confidence_pilot(n: int = 4096) -> dict:
    """Correctly specified independent posterior model with sampled hidden traces."""
    generator = torch.Generator().manual_seed(2401)
    p = 0.05 + 0.55 * torch.rand((n, 8, 2), generator=generator, dtype=torch.float64)
    bits = torch.rand(p.shape, generator=generator) < p
    y = (bits[:, :-2, 0] & bits[:, 2:, 1]).any(dim=1)
    monitor = ProbabilisticBoundedEventMonitor.compile(delay_formula(2))
    with torch.no_grad():
        score = monitor.acceptance_probability_tensor(p)
        thresholded = ((p[:, :-2, 0] >= 0.5) & (p[:, 2:, 1] >= 0.5)).any(dim=1).double()
    proper_scores = []
    for name, prediction in (
        ("exact_marginal", score),
        ("threshold_then_monitor", thresholded),
    ):
        proper_scores.append(
            {
                "method": name,
                "sample_brier": ((prediction - y.double()) ** 2).mean().item(),
                "expected_brier": ((prediction - score) ** 2 + score * (1 - score))
                .mean()
                .item(),
                "sample_accuracy": ((prediction >= 0.5) == y).double().mean().item(),
            }
        )
    calibration = []
    for bin_id in range(10):
        mask = (score >= bin_id / 10) & (
            (score < (bin_id + 1) / 10) if bin_id < 9 else score <= 1
        )
        if mask.any():
            calibration.append(
                {
                    "bin": bin_id,
                    "count": mask.sum().item(),
                    "mean_probability": score[mask].mean().item(),
                    "observed_frequency": y[mask].double().mean().item(),
                }
            )
    abstention = []
    certainty = torch.maximum(score, 1 - score)
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        selected = certainty >= threshold
        abstention.append(
            {
                "confidence_threshold": threshold,
                "selected": selected.sum().item(),
                "coverage": selected.double().mean().item(),
                "sample_error": ((score[selected] >= 0.5) != y[selected])
                .double()
                .mean()
                .item()
                if selected.any()
                else None,
                "expected_error": (1 - certainty[selected]).mean().item()
                if selected.any()
                else None,
            }
        )
    safety = ProbabilisticBoundedEventMonitor.compile("G(a -> X X b)")
    bounds = []
    with torch.no_grad():
        for t in range(p.shape[1]):
            bounds.append(safety.step(p[:, t]).permanent_violation_lower_bound)
    bounds = torch.stack(bounds, dim=1)
    # Only matured failures are permanent; violations introduced only by END
    # do not count as the target of an online permanent-violation alarm.
    permanent_by_cell = torch.zeros((n, p.shape[1]), dtype=torch.bool)
    permanent_by_cell[:, 2:] = (bits[:, :-2, 0] & ~bits[:, 2:, 1]).long().cumsum(
        dim=1
    ) > 0
    alarms = []
    for threshold in (0.5, 0.7, 0.9, 0.95):
        crossed = bounds >= threshold
        selected = crossed.any(dim=1)
        first = crossed.long().argmax(dim=1)[selected]
        alarm_truth = permanent_by_cell[selected].gather(1, first[:, None]).squeeze(1)
        alarm_probability = bounds[selected].gather(1, first[:, None]).squeeze(1)
        alarms.append(
            {
                "violation_threshold": threshold,
                "alarms": selected.sum().item(),
                "sample_false_declaration_rate": (~alarm_truth).double().mean().item()
                if selected.any()
                else None,
                "expected_false_declaration_rate": (1 - alarm_probability).mean().item()
                if selected.any()
                else None,
                "mean_first_cell_index": first.double().mean().item()
                if selected.any()
                else None,
            }
        )
    return {
        "formula": monitor.spec.formula,
        "seed": 2401,
        "traces": n,
        "length": 8,
        "input_model": "independent atom-time Bernoulli; posterior p uniform(.05,.60)",
        "proper_scores": proper_scores,
        "calibration": calibration,
        "abstention": abstention,
        "online_alarm_formula": safety.spec.formula,
        "online_alarms": alarms,
    }


def scaling_pilot(delays: tuple[int, ...] = (1, 2, 4, 6, 8)) -> list[dict]:
    """Within-process diagnostics with raw repeats; compilation cache cleared.

    No peak-RSS, GPU or independent-process timing claim. Saved autograd storage
    is an alias-aware proxy, not total training memory or a peak measurement.
    Forward state bytes exclude inputs, formulas, Python objects and temporaries.
    """
    generator = torch.Generator().manual_seed(3401)
    rows = []
    for k in delays:
        formula = delay_formula(k)
        start = time.perf_counter()
        monitor = ProbabilisticBoundedEventMonitor.compile(formula)
        stream_compile = time.perf_counter() - start
        compile_ltlf.cache_clear()
        start = time.perf_counter()
        automaton = DeepDFAMonitorFactored.compile(formula)
        dfa_compile = time.perf_counter() - start
        assert automaton._dt.n_states == 2**k + 1
        p = 0.05 + 0.55 * torch.rand(
            (16, 24, 2), generator=generator, dtype=torch.float64
        )
        methods = {
            "bounded_event_stream": monitor.acceptance_probability_tensor,
            "offline_arithmetic_circuit": lambda x: offline_event_circuit(
                monitor.spec, x
            ),
            "exact_factored_deepdfa": automaton.acceptance_probability_tensor,
        }
        saved_bytes = {}
        for name, function in methods.items():
            storages = {}

            def pack(tensor):
                storage = tensor.untyped_storage()
                storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
                return tensor

            differentiable_input = p.clone().requires_grad_()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                score = function(differentiable_input)
            # The graph stays alive until every saved storage has been counted.
            saved_bytes[name] = sum(storages.values())
            del score, differentiable_input
        with torch.no_grad():
            expected = monitor.acceptance_probability_tensor(p)
            for name, function in methods.items():
                torch.testing.assert_close(
                    function(p), expected, atol=1e-12, rtol=1e-12
                )
                samples = []
                for _ in range(3):
                    start = time.perf_counter()
                    function(p)
                    samples.append(time.perf_counter() - start)
                rows.append(
                    {
                        "delay": k,
                        "method": name,
                        "batch": 16,
                        "length": 24,
                        "dtype": "float64",
                        "effective_device": "cpu",
                        "construction_s": stream_compile
                        if name == "bounded_event_stream"
                        else dfa_compile
                        if name == "exact_factored_deepdfa"
                        else None,
                        "forward_samples_s": samples,
                        "forward_median_s": median(samples),
                        "dfa_states": 2**k + 1,
                        "stream_state_tensor_bytes": 16 * (2 * k + 1) * p.element_size()
                        if name == "bounded_event_stream"
                        else None,
                        "dfa_distribution_tensor_bytes": 16
                        * (2**k + 1)
                        * p.element_size()
                        if name == "exact_factored_deepdfa"
                        else None,
                        "input_tensor_bytes": p.numel() * p.element_size(),
                        "autograd_saved_storage_bytes": saved_bytes[name],
                        "static_cube_tensor_bytes": (
                            automaton.artifact_stats.cube_tensor_bytes
                        )
                        if name == "exact_factored_deepdfa"
                        else 0,
                    }
                )
    return rows


class ChannelPerceptor(nn.Module):
    """Two independent scalar logistic channels; specification stays fixed."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros(2, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x * self.weight + self.bias)


def learning_pilot(
    seeds=(4401, 4402, 4403),
    steps: int = 120,
    extra_methods: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
) -> list[dict]:
    """Matched weak supervision; no event labels or spec parameters in training."""
    formula = delay_formula(2)
    monitor = ProbabilisticBoundedEventMonitor.compile(formula)
    automaton = DeepDFAMonitorFactored.compile(formula)
    methods = {
        "bounded_event_stream": monitor.acceptance_probability_tensor,
        "offline_arithmetic_circuit": lambda x: offline_event_circuit(monitor.spec, x),
        "exact_factored_deepdfa": automaton.acceptance_probability_tensor,
    }
    if extra_methods:
        if methods.keys() & extra_methods.keys():
            raise ValueError("extra_methods must have distinct backend names")
        methods.update(extra_methods)
    rows = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)

        def dataset(n):
            x = torch.randn((n, 8, 2), generator=generator, dtype=torch.float64)
            posterior = torch.sigmoid(
                x * torch.tensor([2.0, -1.8]) - torch.tensor([1.0, 0.8])
            )
            bits = torch.rand(posterior.shape, generator=generator) < posterior
            labels = (bits[:, :-2, 0] & bits[:, 2:, 1]).any(dim=1).double()
            return x, bits, labels

        train_x, _, train_y = dataset(512)
        test_x, test_bits, test_y = dataset(2048)
        reference_weights = None
        for name, reason in methods.items():
            perceptor = ChannelPerceptor()
            optimizer = torch.optim.Adam(perceptor.parameters(), lr=0.08)
            initial = nn.functional.binary_cross_entropy(
                reason(perceptor(train_x)), train_y
            ).item()
            start = time.perf_counter()
            for _ in range(steps):
                optimizer.zero_grad()
                probability = reason(perceptor(train_x)).clamp(1e-9, 1 - 1e-9)
                loss = nn.functional.binary_cross_entropy(probability, train_y)
                loss.backward()
                optimizer.step()
            duration = time.perf_counter() - start
            with torch.no_grad():
                event_probability = perceptor(test_x)
                score = reason(event_probability)
                final_train = nn.functional.binary_cross_entropy(
                    reason(perceptor(train_x)), train_y
                ).item()
            parameters = torch.cat((perceptor.weight.detach(), perceptor.bias.detach()))
            if reference_weights is None:
                reference_weights = parameters.clone()
            torch.testing.assert_close(
                parameters, reference_weights, atol=1e-9, rtol=1e-9
            )
            rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "formula": formula,
                    "train_traces": 512,
                    "test_traces": 2048,
                    "length": 8,
                    "steps": steps,
                    "initial_train_bce": initial,
                    "final_train_bce": final_train,
                    "test_bce": nn.functional.binary_cross_entropy(
                        score, test_y
                    ).item(),
                    "test_sequence_accuracy": ((score >= 0.5) == test_y.bool())
                    .double()
                    .mean()
                    .item(),
                    "test_event_accuracy": ((event_probability >= 0.5) == test_bits)
                    .double()
                    .mean()
                    .item(),
                    "training_duration_s": duration,
                    "effective_device": "cpu",
                    "learned_weights": perceptor.weight.detach().tolist(),
                    "learned_bias": perceptor.bias.detach().tolist(),
                    "max_parameter_difference_from_stream": (
                        parameters - reference_weights
                    )
                    .abs()
                    .max()
                    .item(),
                }
            )
    return rows
