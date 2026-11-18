"""Check that evidence generation preserves targets, controls and storage boundaries."""

import torch

from src.benchmarks.q3_capabilities import (
    confidence_experiment,
    dependency_audit,
    learning_experiment,
    retention_experiment,
    sensor_dataset,
)


def test_decision_experiment_checks_bayes_risk_and_model_mismatch():
    evidence = confidence_experiment(seeds=(2,), n=128)
    costs = evidence["terminal_decision_costs"]
    for reference, control in zip(costs[::2], costs[1::2], strict=True):
        assert (
            reference["expected_cost_per_trace"] <= control["expected_cost_per_trace"]
        )
    for row in evidence["first_crossing_alarms"]:
        if row["alarms"]:
            assert (
                row["expected_false_declaration_rate"] <= 1 - row["threshold"] + 1e-12
            )
    stress = evidence["temporal_correlation_stress"]
    assert stress[0]["absolute_bias"] < 1e-12
    assert stress[-1]["absolute_bias"] > 0.1


def test_sensor_labels_are_actual_hidden_trace_truth():
    x, p, bits, y = sensor_dataset(128, torch.Generator().manual_seed(5))
    assert x.shape == (128, 8, 2, 3)
    assert p.shape == bits.shape == (128, 8, 2)
    torch.testing.assert_close(y.bool(), (bits[:, :-2, 0] & bits[:, 2:, 1]).any(dim=1))


def test_sensor_learning_backends_receive_same_training_problem():
    rows = learning_experiment(seeds=(4,), steps=2, train_n=32, test_n=64)
    assert len(rows) == 3
    for row in rows:
        assert row["max_parameter_error_to_stream"] < 1e-8
        assert row["parameter_count"] == 122
        assert row["test"]["bce"] > 0


def test_dependency_audit_and_stream_retention_evidence():
    for row in dependency_audit():
        assert row["max_probability_error"] < 1e-12
        assert row["max_gradient_error"] < 1e-12
    rows = retention_experiment(checkpoints=(16, 32), batch=2)
    inference = rows["no_grad_inference"]
    for short, long in zip(inference[::2], inference[1::2], strict=True):
        assert short["live_state_storage_bytes"] == long["live_state_storage_bytes"]
        assert short["live_state_storage_bytes"] < short["whole_input_storage_bytes"]
    training = rows["full_autograd"]
    for start in range(0, len(training), 3):
        assert (
            training[start]["saved_autograd_storage_bytes"]
            < training[start + 2]["saved_autograd_storage_bytes"]
        )
