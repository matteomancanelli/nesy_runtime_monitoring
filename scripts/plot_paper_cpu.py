"""Generate the appendix's execution-only automata CPU state-scaling figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paper_cpu_tables import read, selected, summary_ci

ROOT = Path(__file__).resolve().parents[1]


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    rows = read("results/rq3/rq3_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
    for axis, panel, title in zip(
        axes,
        ["linear_state", "exponential_state"],
        ["Bounded response (L=32, B=32)", "Delayed event (L=16, B=8)"],
    ):
        for mode, label, color in [
            ("symbolic_guarded", "Symbolic DFA", "#0072B2"),
            ("deepdfa_dense", "DeepDFA dense", "#D55E00"),
            ("deepdfa_factored", "DeepDFA cubes", "#009E73"),
        ]:
            values = sorted(
                selected(rows, panel=panel, monitor_id=mode),
                key=lambda r: int(r["dfa_states"]),
            )
            q = [int(r["dfa_states"]) for r in values]
            ci = [summary_ci(r, "latency_s_per_trace") for r in values]
            centres = [v[0] * 1e6 for v in ci]
            errors = [
                [(v[0] - v[1]) * 1e6 for v in ci],
                [(v[2] - v[0]) * 1e6 for v in ci],
            ]
            axis.errorbar(
                q,
                centres,
                yerr=errors,
                label=label,
                color=color,
                marker="o",
                capsize=2,
                linewidth=1.2,
                markersize=3,
            )
        axis.set(
            title=title,
            xlabel="Minimal DFA states |Q|",
            ylabel="Execution only (µs/trace)",
            yscale="log",
        )
        if panel == "exponential_state":
            axis.set_xscale("log", base=2)
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=7, loc="upper left")
    output = ROOT / "latex/generated/rq3_cpu_scaling.pdf"
    figure.savefig(output)
    print(output)


if __name__ == "__main__":
    main()
