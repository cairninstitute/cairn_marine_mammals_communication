import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

D = Path(__file__).parent
# color = architecture, linestyle = optimizer (composite encoding for 4 series)
BLUE, ORANGE = "#257de0", "#f47230"
ARMS = [
    # key, label, color, dashes(None=solid), loss-label-offset(pts)
    ("gpt_moe_adam",    "gpt_moe · adam",    BLUE,   None,   (6, 0)),
    ("gpt_moe_muon",    "gpt_moe · muon",    BLUE,   (5, 3), (6, 0)),
    ("nemotron_h_adam", "nemotron_h · adam", ORANGE, None,   (-4, 13)),
    ("nemotron_h_muon", "nemotron_h · muon", ORANGE, (5, 3), (6, -6)),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"

def load(arm, kind):
    rows = [l.split("\t") for l in (D/f"{arm}_{kind}.tsv").read_text().splitlines() if l.strip()]
    return [[float(x) for x in r] for r in rows]

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.edgecolor": TEXT2, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})

fig, (axL, axR) = plt.subplots(2, 1, figsize=(10.5, 9.5), sharex=True)
fig.suptitle("8K probe runs — training loss and learning rate",
             fontsize=15, fontweight="bold", x=0.5, y=0.975)

for arm, label, c, dash, (ox, oy) in ARMS:
    tr = load(arm, "train"); val = load(arm, "val")
    it   = [r[0] for r in tr]; lr = [r[1] for r in tr]; loss = [r[2] for r in tr]
    lk = dict(color=c, lw=2, alpha=0.95)
    if dash: lk["dashes"] = dash
    # LOSS
    axL.plot(it, loss, **lk)
    if val:
        axL.plot([r[0] for r in val], [r[1] for r in val], color=c, lw=0,
                 marker="o", ms=7, mec="white", mew=1.1, zorder=5)
    ha = "left" if ox >= 0 else "right"
    axL.annotate(label, xy=(it[-1], loss[-1]), xytext=(ox, oy), textcoords="offset points",
                 va="center", ha=ha, color=c, fontsize=9.5, fontweight="bold")
    # LR — adam/muon within an arch share the same schedule (lines overlap); label once (on adam)
    axR.plot(it, lr, **lk)
    if "adam" in arm:
        peak = "3e-4" if "gpt" in arm else "1.6e-3 (recipe)"
        axR.annotate(f"{'gpt_moe' if 'gpt' in arm else 'nemotron_h'}  ({peak})",
                     xy=(it[-1], lr[-1]), xytext=(6, 0), textcoords="offset points",
                     va="center", ha="left", color=c, fontsize=9.5, fontweight="bold")

# style legend (solid=adam, dashed=muon) — identity is also via direct labels
from matplotlib.lines import Line2D
axL.legend(handles=[Line2D([0],[0], color=TEXT2, lw=2, label="adam (solid)"),
                    Line2D([0],[0], color=TEXT2, lw=2, dashes=(5,3), label="muon (dashed)")],
           loc="upper right", frameon=False, fontsize=9.5)

for ax in (axL, axR):
    ax.grid(True, color=GRID, lw=0.8, alpha=0.7); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xlim(0, 3350)

axL.set_ylabel("loss  (lines = train · dots = val eval)")
axL.set_title("Lower is better · val dots at 500-iter evals", fontsize=10, color=TEXT2, loc="left", pad=6)
axR.set_ylabel("learning rate")
axR.set_title("nemotron_h ran ~5× hotter (recipe preset LR) — a confound for cross-arch comparison",
              fontsize=10, color=TEXT2, loc="left", pad=6)
axR.set_xlabel("iteration")

fig.text(0.5, 0.004, "nemotron_h arms: adam stopped ~iter 1300; muon COMPLETE at 3000 (val 5.315, ppl ~203 — crosses old best 204)",
         ha="center", color=TEXT2, fontsize=9)
fig.tight_layout(rect=[0, 0.02, 1, 0.955])
out = D/"probe_curves.png"
fig.savefig(out, dpi=140, facecolor="white")
print("wrote", out)
