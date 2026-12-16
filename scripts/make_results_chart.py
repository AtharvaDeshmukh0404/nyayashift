"""Results chart for the README / social post: results/figures/results.png (1200x900)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
tests = ["BNS ↔ IPC\n(484 questions)", "BNSS ↔ CrPC\n(555)", "BSA ↔ Evidence Act\n(191)",
         "Casual questions,\nall 3 laws (135)"]
base = [0.0, 0.9, 0.5, 0.0]
ours = [97.7, 98.6, 97.4, 92.6]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
y = range(len(tests))
h = 0.34
for i in y:
    ax.barh(i - h / 2 - 0.02, ours[i], h, color=BLUE)
    ax.barh(i + h / 2 + 0.02, max(base[i], 0.4), h, color=ORANGE)
    ax.text(ours[i] - 2, i - h / 2 - 0.02, f"{ours[i]:.1f}%", va="center", ha="right", color="white",
            fontsize=7.5, fontweight="bold")
    ax.text(max(base[i], 0.4) + 1.5, i + h / 2 + 0.02, f"{base[i]:.1f}%", va="center", ha="left",
            color=INK, fontsize=7.5)
ax.set_yticks(list(y), tests, fontsize=6.8, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"], fontsize=6.5, color=INK2)
ax.set_xlabel("% correct", fontsize=6.5, color=INK2, labelpad=2)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
fig.text(0.02, 0.945, "Exact-section accuracy on held-out questions", fontsize=9, fontweight="bold", color=INK)
fig.text(0.02, 0.895, "Qwen3.5-2B, before and after fine-tuning", fontsize=7, color=INK2)
handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
fig.legend(handles, ["NyayaShift (fine-tuned)", "Base model"], loc="upper left", bbox_to_anchor=(0.02, 0.875),
           ncol=2, frameon=False, fontsize=6.8, handlelength=1, handleheight=0.8, columnspacing=1.2)
fig.text(0.02, 0.02, "Questions worded differently from training. No web search. Wrong law = wrong.",
         fontsize=5.5, color=INK2)
fig.subplots_adjust(left=0.3, right=0.95, top=0.78, bottom=0.15)
out = ROOT / "results" / "figures" / "results.png"
fig.savefig(out, facecolor="white")
print(out)
