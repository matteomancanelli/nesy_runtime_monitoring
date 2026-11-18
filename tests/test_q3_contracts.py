"""Targets checked independently of probabilistic monitors, plus paired training."""

from itertools import product

import pytest
import torch

from src.benchmarks.q3_contracts import (
    FAMILIES,
    Contract,
    admission_catalogue,
    audit_contract,
    calibrated_teacher,
    independent_witness_approximation,
    labels_from_bits,
    learning_contract,
    sensor_dataset,
)
from src.monitors.base import Verdict
from src.monitors.rulerunner.probabilistic_dependencies import (
    compile_probabilistic_monitor,
)
from tests.test_semantic_oracle import _direct_verdict


@pytest.fixture(scope="module")
def teacher():
    return calibrated_teacher(n=1024)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("length", (0, 1, 3))
def test_hidden_labels_match_direct_finite_semantics(family, length):
    contract = Contract(family, 2, length)
    bits = torch.tensor(
        list(product((False, True), repeat=length * len(contract.atoms))),
        dtype=torch.bool,
    ).reshape(2 ** (length * len(contract.atoms)), length, len(contract.atoms))
    labels = labels_from_bits(contract, bits)
    for row, label in zip(bits, labels, strict=True):
        trace = [
            {a: True for a, bit in zip(contract.atoms, cell, strict=True) if bit}
            for cell in row
        ]
        assert bool(label) == (
            _direct_verdict(contract.formula, trace) is Verdict.SATISFY
        )


def test_naive_witness_multiplication_loses_shared_event_dependency():
    contract = Contract("recurrence", 1, 3)
    p = torch.full((1, 3, 1), 0.5, dtype=torch.float64)
    exact = compile_probabilistic_monitor(
        contract.formula
    ).acceptance_probability_tensor(p)
    assert exact.item() == 0.375
    assert independent_witness_approximation(contract, p).item() == 0.4375


@pytest.mark.parametrize("family", FAMILIES)
def test_family_law_is_fixed_and_sequence_labels_are_not_filtered(family, teacher):
    c = Contract(family, 2, 8)
    first = sensor_dataset(c, 16, torch.Generator().manual_seed(42), teacher)
    second = sensor_dataset(c, 16, torch.Generator().manual_seed(42), teacher)
    for x, y in zip(first, second, strict=True):
        torch.testing.assert_close(x, y)
    torch.testing.assert_close(first[3], labels_from_bits(c, first[2]))
    assert first[0].shape == (16, 8, len(c.atoms), 3)
    assert len(teacher["families"][family]["biases"]) == len(c.atoms)


@pytest.mark.parametrize("family", FAMILIES)
def test_contract_audit_matches_controls_and_has_bounded_storage(family, teacher):
    audit = audit_contract(Contract(family, 2, 8), teacher)
    assert audit["max_probability_error"] < 1e-12
    assert audit["max_input_gradient_error"] < 1e-12
    assert len({r["live_state_bytes"] for r in audit["no_grad_storage"]}) == 1


@pytest.mark.parametrize("family", ("recurrence", "composed"))
def test_training_uses_identical_sequence_supervision_for_paired_engines(
    family, teacher
):
    rows = learning_contract(
        Contract(family, 2, 8),
        teacher,
        seeds=(2,),
        steps=2,
        train_n=32,
        test_n=64,
        paired_sparse=True,
    )
    assert len(rows) == 2
    assert rows[0]["train_prevalence"] == rows[1]["train_prevalence"]
    assert rows[1]["max_parameter_error_to_stream"] < 1e-8
    assert all(r["parameter_count"] == 61 * len(r["atoms"]) for r in rows)
    for row in rows:
        assert row["controls"]["naive_expected_excess_brier"] >= 0
        assert row["oracle_confidence"]["selected"] <= 64


def test_unsupported_contracts_are_reported_not_silently_approximated():
    rows = admission_catalogue()
    assert sum(r["admitted"] for r in rows) == 3
    assert all(r["admitted"] == r["expected"] for r in rows)
