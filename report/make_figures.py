"""Generate the report figures from saved analysis outputs (no model calls).

Usage: python report/make_figures.py --repo <checkout of feature/final-submission>
Reads results/heldout_analysis_final/*.csv and results/failure_analysis_final/*.csv,
writes report/report_figures/*.pdf and *.png.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
METHODS = ["cot", "self_consistency", "best_of_n", "debate", "orchestrator", "critic_refiner"]
LABEL = dict(zip(METHODS, ["CoT", "Self-Consistency", "Best-of-N", "Debate", "Orchestrator", "Critic–Refiner"]))
SHORT = dict(zip(METHODS, ["CoT", "SC", "BoN", "Debate", "Orch.", "C–R"]))
SINGLE_C, MULTI_C = "#2b6cb0", "#c05621"
MARK = dict(zip(METHODS, ["o", "s", "D", "o", "s", "D"]))
OFFSETS = {("math", "critic_refiner"): (-48, -12), ("math", "best_of_n"): (5, 5),
           ("hotpotqa", "best_of_n"): (-42, -12), ("hotpotqa", "orchestrator"): (2, 6)}
TASKS = [("math", "MATH-500 (levels 3–5)"), ("hotpotqa", "HotpotQA (distractor)")]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_architectures(out):
    """Schematic of the six methods; call structure as implemented in baselines/ and agents/."""
    fig, ax = plt.subplots(figsize=(7.0, 2.55))
    ax.set_xlim(0, 100); ax.set_ylim(0, 37); ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=color + "22", ec=color, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#444",
                                                            shrinkA=0, shrinkB=0, mutation_scale=6))

    S, M = SINGLE_C, MULTI_C
    cols = [2, 35, 68]
    # Row titles
    ax.text(0, 36, "Single-agent baselines", fontsize=8.5, fontweight="bold", color=S)
    ax.text(0, 17.2, "Multi-agent architectures (LangGraph)", fontsize=8.5, fontweight="bold", color=M)
    # CoT
    x = cols[0]
    ax.text(x, 32.3, "(a) Chain-of-Thought: 1 call, budget $B$", fontsize=7.5)
    box(x, 24, 9, 5, "Solver", S); arrow(x + 9.4, 26.5, x + 13, 26.5); box(x + 13.3, 24, 9, 5, "Answer", "#555555")
    # SC
    x = cols[1]
    ax.text(x, 32.3, "(b) Self-Consistency: 3 calls of $B/3$", fontsize=7.5)
    for i, y in enumerate((28.3, 24.6, 20.9)):
        box(x, y, 9, 2.8, f"Sample {i+1}", S); arrow(x + 9.4, y + 1.4, x + 13, 26.0)
    box(x + 13.3, 23.5, 13, 5, "Majority vote\n(normalized)", "#555555")
    # BoN
    x = cols[2]
    ax.text(x, 32.3, "(c) Best-of-N: samples 60%, verifiers 40%", fontsize=7.5)
    for i, y in enumerate((28.3, 24.6, 20.9)):
        box(x, y, 8, 2.8, f"Sample {i+1}", S); arrow(x + 8.4, y + 1.4, x + 10.6, y + 1.4)
        box(x + 11, y, 9, 2.8, f"Verifier {i+1}", S); arrow(x + 20.4, y + 1.4, x + 22.6, 26.0)
    box(x + 23, 23.5, 7.5, 5, "Select\nmax score", "#555555")
    # Debate
    x = cols[0]
    ax.text(x, 13.3, "(d) Debate: 5 calls of $B/5$", fontsize=7.5)
    box(x, 8.2, 6.5, 3, "Solver 1", M); box(x, 2.4, 6.5, 3, "Solver 2", M)
    box(x + 9.5, 8.2, 8, 3, "Revise 1", M); box(x + 9.5, 2.4, 8, 3, "Revise 2", M)
    for y in (9.7, 3.9):
        arrow(x + 6.9, y, x + 9.1, y)
    arrow(x + 6.9, 9.0, x + 9.1, 4.6); arrow(x + 6.9, 4.6, x + 9.1, 9.0)
    box(x + 20.5, 5.3, 6.5, 3, "Judge", M)
    arrow(x + 17.9, 9.7, x + 20.1, 7.4); arrow(x + 17.9, 3.9, x + 20.1, 6.2)
    # Orchestrator
    x = cols[1]
    ax.text(x, 13.3, "(e) Orchestrator: 4 calls of $B/4$", fontsize=7.5)
    box(x, 5.3, 7.5, 3, "Planner", M)
    box(x + 10.5, 8.2, 8, 3, "Worker 1", M); box(x + 10.5, 2.4, 8, 3, "Worker 2", M)
    arrow(x + 7.9, 7.4, x + 10.1, 9.7); arrow(x + 7.9, 6.2, x + 10.1, 3.9)
    box(x + 21.5, 5.3, 9.5, 3, "Synthesizer", M)
    arrow(x + 18.9, 9.7, x + 21.1, 7.4); arrow(x + 18.9, 3.9, x + 21.1, 6.2)
    # Critic-Refiner
    x = cols[2]
    ax.text(x, 13.3, "(f) Critic–Refiner: 40/20/40% of $B$", fontsize=7.5)
    box(x, 5.3, 7.5, 3, "Solver", M); arrow(x + 7.9, 6.8, x + 10.6, 6.8)
    box(x + 11, 5.3, 7.5, 3, "Critic", M); arrow(x + 18.9, 6.8, x + 21.6, 6.8)
    box(x + 22, 5.3, 8, 3, "Refiner", M)
    save(fig, out, "fig1_architectures")


def fig_accuracy_tokens(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25))
    for ax, (task, title) in zip(axes, TASKS):
        for r in (r for r in rows if r["task"] == task):
            m = r["method"]; c = SINGLE_C if r["family"] == "single" else MULTI_C
            x, y = float(r["mean_total_tokens"]), 100 * float(r["accuracy"])
            ax.errorbar(x, y, yerr=[[y - 100 * float(r["accuracy_low"])], [100 * float(r["accuracy_high"]) - y]],
                        xerr=[[x - float(r["tokens_low"])], [float(r["tokens_high"]) - x]],
                        fmt=MARK[m], color=c, ms=5, capsize=2, lw=0.8, mfc=c)
            off = OFFSETS.get((task, m), (4, 4))
            ax.annotate(f"{SHORT[m]} ({int(r['budget'])//1000}k)", (x, y), xytext=off,
                        textcoords="offset points", fontsize=7)
        ax.set_title(title); ax.set_xlabel("Mean realized tokens per execution (prompt + completion)")
        ax.set_ylim(0, 100); ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Accuracy / EM (%)")
    axes[1].set_xlim(0, 13500)
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color=SINGLE_C, label="Single-agent"),
                            Line2D([], [], marker="o", ls="", color=MULTI_C, label="Multi-agent")],
                   loc="lower left", frameon=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig2_accuracy_vs_tokens")


def fig_paired(pairs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharex=True)
    for ax, (task, title) in zip(axes, TASKS):
        ps = [p for p in pairs if p["task"] == task]
        for i, p in enumerate(ps):
            y = len(ps) - 1 - i
            d, lo, hi = (float(p[k]) for k in ("accuracy_difference_pp", "accuracy_low_pp", "accuracy_high_pp"))
            matched = p["actual_matched"] == "True"
            calib = p["confirmed_calibration_match"] == "True"
            c = "#1a202c" if matched else "#a0aec0"
            ax.plot([lo, hi], [y, y], color=c, lw=1.2 if matched else 0.9)
            ax.plot(d, y, marker="s" if calib else ("^" if matched else "o"), color=c, ms=4.5 if matched else 3.5)
            gap = 100 * float(p["actual_gap"])
            ax.text(31, y, f"{gap:.0f}%", va="center", fontsize=6.5, color=c)
        ax.set_yticks(range(len(ps)))
        ax.set_yticklabels([f"{SHORT[p['multi']]} − {SHORT[p['single']]}" for p in reversed(ps)], fontsize=7)
        ax.axvline(0, color="#555", lw=0.6, ls="--"); ax.set_title(title)
        ax.set_xlim(-85, 40); ax.set_xlabel("Accuracy difference, multi − single (pp)")
        ax.text(31, len(ps) - 0.35, "gap", fontsize=6.5, color="#555")
        ax.grid(axis="x", alpha=0.25, lw=0.5)
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="s", color="#1a202c", ms=4, label="Calibration-selected match (≤10%)"),
                            Line2D([], [], marker="^", color="#1a202c", ms=4, label="Exploratory match (≤10%)"),
                            Line2D([], [], marker="o", color="#a0aec0", ms=4, label="Not token-matched")],
                   loc="upper center", bbox_to_anchor=(-0.1, -0.2), ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig3_paired_differences")


def fig_truncation(trunc, summary, out):
    budget = {(r["task"], r["method"]): r["budget"] for r in summary}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, (task, title) in zip(axes, TASKS):
        rs = {r["method"]: r for r in trunc if r["task"] == task}
        xs = range(len(METHODS))
        rate = [100 * float(rs[m]["truncated_run_rate"]) for m in METHODS]
        miss = [100 * float(rs[m]["no_answer_rate"]) for m in METHODS]
        cols = [SINGLE_C if i < 3 else MULTI_C for i in xs]
        ax.bar([x - 0.2 for x in xs], rate, width=0.4, color=[c + "99" for c in cols], edgecolor=cols, lw=0.6,
               label="Executions with ≥1 truncated call")
        ax.bar([x + 0.2 for x in xs], miss, width=0.4, color="white", edgecolor=cols, hatch="////", lw=0.6,
               label="Executions with no extractable answer")
        ax.set_xticks(list(xs)); ax.set_xticklabels([f"{SHORT[m]}\n{int(budget[task, m])//1000}k" for m in METHODS], fontsize=7)
        ax.set_title(title); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Share of 150 executions (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig4_truncation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    a = ap.parse_args()
    out = Path(__file__).resolve().parent / "report_figures"
    out.mkdir(exist_ok=True)
    h = a.repo / "results/heldout_analysis_final"
    fig_architectures(out)
    fig_accuracy_tokens(read(h / "method_summary.csv"), out)
    fig_paired(read(h / "paired_comparisons.csv"), out)
    fig_truncation(read(h / "truncation_analysis.csv"), read(h / "method_summary.csv"), out)
    print("Figures written to", out)


if __name__ == "__main__":
    main()
