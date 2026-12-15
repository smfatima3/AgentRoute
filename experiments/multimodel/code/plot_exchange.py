"""Draw the peer deliveries in a recorded trial for the repository overview."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = [(0.23, 0.70), (0.77, 0.70), (0.23, 0.20), (0.77, 0.20)]
INK = "#142E43"
TEAL = "#006C66"
BACKGROUND = "#F5F8F9"


def draw_panel(ax, trial, label, color):
    ax.set(xlim=(0, 1), ylim=(0, 1.05), aspect="equal")
    ax.axis("off")
    ax.text(0.5, 0.97, label, color=INK, ha="center", fontsize=17, weight="bold")
    edges = {tuple(edge) for edge in trial["edges"]}
    for start, end in sorted(edges):
        bend = 0.14 if (end, start) in edges else 0
        ax.add_patch(FancyArrowPatch(
            POSITIONS[start], POSITIONS[end], connectionstyle=f"arc3,rad={bend}",
            arrowstyle="-|>", color=color, linewidth=1.9, mutation_scale=16,
            shrinkA=23, shrinkB=24, alpha=0.88,
        ))
    for worker, (x, y) in enumerate(POSITIONS):
        ax.add_patch(Circle((x, y), radius=0.069, facecolor=color))
        ax.text(x, y, str(worker + 1), ha="center", va="center",
                fontsize=15, weight="bold", color="white")
    ax.text(0.5, 0.015, f"{len(edges)} peer deliveries", ha="center",
            color=color, fontsize=15, weight="bold")


def main():
    trials = json.loads((ROOT / "evidence/mechanism.json").read_bytes())["examples"]
    assert all(trial["correct"] and trial["seed"] == 17 and trial["question"] == 0
               for trial in trials.values())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.45), facecolor=BACKGROUND)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.97, bottom=0.05, wspace=0.02)
    draw_panel(axes[0], trials["dense"], "Dense exchange", "#475F7A")
    draw_panel(axes[1], trials["cascade"], "AgentRoute", TEAL)
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.09, 0.91], color="#CCD8E1", linewidth=1))
    fig.savefig(ROOT / "audit/peer-exchange.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
