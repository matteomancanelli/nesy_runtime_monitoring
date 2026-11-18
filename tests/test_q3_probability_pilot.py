"""Research metric checks for confidence and matched weak-supervision pilots."""

from src.benchmarks.q3_probabilistic import confidence_pilot, learning_pilot


def test_confidence_scores_and_conditional_risk_targets():
    result = confidence_pilot(n=256)
    marginal, rounded = result["proper_scores"]
    assert marginal["expected_brier"] <= rounded["expected_brier"]
    assert sum(row["count"] for row in result["calibration"]) == 256
    for row in result["abstention"]:
        if row["selected"]:
            assert row["expected_error"] <= 1 - row["confidence_threshold"] + 1e-12
        else:
            assert row["sample_error"] is row["expected_error"] is None
    for row in result["online_alarms"]:
        if row["alarms"]:
            # The declared family has exact matured-violation mass. The target
            # is violation by the alarm cell, not by the eventual END.
            assert (
                row["expected_false_declaration_rate"]
                <= 1 - row["violation_threshold"] + 1e-12
            )
        else:
            assert row["sample_false_declaration_rate"] is None


def test_sequence_only_supervision_learns_and_preserves_backend_equivalence():
    rows = learning_pilot(seeds=(4401,), steps=40)
    assert len(rows) == 3
    for row in rows:
        assert row["final_train_bce"] < row["initial_train_bce"]
        assert row["max_parameter_difference_from_stream"] < 1e-9
    assert (
        max(row["test_event_accuracy"] for row in rows)
        - min(row["test_event_accuracy"] for row in rows)
        < 1e-12
    )
