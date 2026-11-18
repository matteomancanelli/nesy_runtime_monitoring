"""Validate frozen Q3 artifacts; generate tables and standalone capability figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/q3_capabilities"


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def tables():
    confidence, learning, retention = (
        load("confidence"),
        load("learning"),
        load("retention"),
    )
    rows = []
    for method, label in (
        ("exact_marginal", "Exact event marginal"),
        ("round_then_monitor", "Round then monitor"),
        ("miscalibrated_inputs", "Miscalibrated inputs"),
    ):
        data = [r for r in confidence["seed_metrics"] if r["method"] == method]
        numbers = [f"{mean(r[key] for r in data):.4f}" for key in ("brier", "ece_10")]
        numbers.append(f"{100 * mean(r['accuracy'] for r in data):.2f}")
        rows.append(label + " & " + " & ".join(numbers) + r" \\")
    result = {"q3_confidence_rows.tex": "\n".join(rows) + "\n"}
    data = [r for r in learning if r["method"] == "bounded_event_stream"]
    rows = []
    for key, label in (
        ("untrained_test", "Initial perceptor"),
        ("test", "Sequence-trained perceptor"),
        ("thresholded_test", "Trained, rounded atoms"),
        ("oracle_test", "Known posterior control"),
    ):
        numbers = [
            f"{mean(r[key][metric] for r in data):.4f}" for metric in ("brier", "bce")
        ]
        numbers.append(f"{100 * mean(r[key]['accuracy'] for r in data):.2f}")
        rows.append(label + " & " + " & ".join(numbers) + r" \\")
    result["q3_learning_rows.tex"] = "\n".join(rows) + "\n"
    labels = (
        r"$F(a\land X^4 b)$",
        r"$F(a\land X^4 a)$",
        r"$F(a\land X^4b)\land G(c\to WX^2d)$",
    )
    rows = []
    for label, formula in zip(
        labels,
        dict.fromkeys(r["formula"] for r in retention["no_grad_inference"]),
        strict=True,
    ):
        forward = [r for r in retention["no_grad_inference"] if r["formula"] == formula]
        assert len({r["live_state_storage_bytes"] for r in forward}) == 1
        backward = [r for r in retention["full_autograd"] if r["formula"] == formula]
        rows.append(
            f"{label} & {forward[0]['live_state_storage_bytes'] / 1024:.3f} & "
            f"{backward[0]['saved_autograd_storage_bytes'] / 1024:.3f} & "
            f"{backward[-1]['saved_autograd_storage_bytes'] / 1024:.3f}"
            + r" \\"
        )
    result["q3_retention_rows.tex"] = "\n".join(rows) + "\n"
    return result


def validate():
    manifest = load("manifest")
    for name, expected in manifest["artifact_sha256"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected, name
    provenance = load("source_manifest")
    assert (
        hashlib.sha256((DATA / provenance["source_archive"]).read_bytes()).hexdigest()
        == provenance["source_archive_sha256"]
    )
    for row in load("dependency_audit"):
        assert row["max_probability_error"] < 1e-12
        assert row["max_gradient_error"] < 1e-12
    learning = load("learning")
    assert len(learning) == 15 and len({r["seed"] for r in learning}) == 5
    assert max(r["max_parameter_error_to_stream"] for r in learning) < 1e-8
    assert all(r["test"]["bce"] < r["untrained_test"]["bce"] for r in learning)


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    output = DATA / "figures"
    output.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        for suffix in ("pdf", "png"):
            fig.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    confidence = load("confidence")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for method, label, color in (
        ("exact_marginal", "Correct observation model", "#236ba8"),
        ("miscalibrated_inputs", "Miscalibrated atom probabilities", "#c15a36"),
    ):
        data = [r for r in confidence["seed_metrics"] if r["method"] == method]
        for i in range(10):
            bins = [b for r in data for b in r["calibration"] if b["bin"] == i]
            total = sum(b["count"] for b in bins)
            axes[0].scatter(
                sum(b["probability"] * b["count"] for b in bins) / total,
                sum(b["frequency"] * b["count"] for b in bins) / total,
                color=color,
                label=label if i == 0 else None,
            )
        groups = [
            [
                r
                for r in confidence["selective_predictions"]
                if r["method"] == method and r["threshold"] == t
            ]
            for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
        ]
        axes[1].errorbar(
            [mean(r["coverage"] for r in rows) for rows in groups],
            [mean(r["observed_error"] for r in rows) for rows in groups],
            yerr=[stdev(r["observed_error"] for r in rows) for rows in groups],
            marker="o",
            color=color,
            capsize=3,
            label=label,
        )
    axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axes[0].set(
        xlabel="Predicted satisfaction probability",
        ylabel="Observed satisfaction frequency",
        title="Calibration, 5 × 8,192 traces",
    )
    axes[1].set(
        xlabel="Prediction coverage",
        ylabel="Error among selected traces",
        title="Selection by predicted confidence",
    )
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    save(fig, "confidence")

    learning = [r for r in load("learning") if r["method"] == "bounded_event_stream"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    steps = [r["step"] for r in learning[0]["learning_curve"]]
    means = [
        mean(r["learning_curve"][i]["train_bce"] for r in learning)
        for i in range(len(steps))
    ]
    deviations = [
        stdev(r["learning_curve"][i]["train_bce"] for r in learning)
        for i in range(len(steps))
    ]
    axes[0].plot(steps, means, color="#236ba8")
    axes[0].fill_between(
        steps,
        [m - s for m, s in zip(means, deviations, strict=True)],
        [m + s for m, s in zip(means, deviations, strict=True)],
        color="#236ba8",
        alpha=0.2,
    )
    axes[0].set(
        xlabel="Optimizer steps",
        ylabel="Full training BCE",
        title="Sequence labels only, 5 paired seeds",
    )
    keys = ("untrained_test", "test", "thresholded_test", "oracle_test")
    axes[1].bar(
        range(4),
        [mean(r[k]["brier"] for r in learning) for k in keys],
        yerr=[stdev(r[k]["brier"] for r in learning) for k in keys],
        color=["#aab8c2", "#236ba8", "#c15a36", "#53774b"],
        capsize=4,
    )
    axes[1].set_xticks(
        range(4), ("Initial", "Trained", "Trained,\nrounded", "Known\nposterior")
    )
    axes[1].set(ylabel="Test Brier score", title="4,096 held-out traces per seed")
    save(fig, "learning")

    retention = load("retention")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    labels = (r"$F(a\wedge X^4b)$", r"$F(a\wedge X^4a)$", "Two disjoint contracts")
    for label, formula in zip(
        labels,
        dict.fromkeys(r["formula"] for r in retention["no_grad_inference"]),
        strict=True,
    ):
        for ax, key, field in (
            (axes[0], "no_grad_inference", "live_state_storage_bytes"),
            (axes[1], "full_autograd", "saved_autograd_storage_bytes"),
        ):
            data = [r for r in retention[key] if r["formula"] == formula]
            ax.plot(
                [r["length"] for r in data],
                [r[field] / 1024 for r in data],
                marker="o",
                label=label,
            )
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Trace length")
    axes[0].set(
        ylabel="Live forward tensor storage (KiB)",
        title="Streaming inference, batch 16, no_grad",
        ylim=(0, 2.1),
    )
    axes[1].set(
        ylabel="Saved autograd backing storage (KiB)",
        title="Full-trace training graph, batch 4",
    )
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    save(fig, "retention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    validate()
    output = ROOT / "latex/generated"
    for name, text in tables().items():
        path = output / name
        if args.check:
            assert path.read_text() == text, name
        else:
            path.write_text(text)
    if not args.check:
        figures()
    print("Q3 artifacts and generated tables validated")


if __name__ == "__main__":
    main()
