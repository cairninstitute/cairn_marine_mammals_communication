"""Graph 1 — the optimizer & architecture decision.

The four 8K convergence probes (seq 8192, gbs 32), all at the SAME context, so
validation perplexity is directly comparable. This is the chart behind the two
decisions: Muon vs Adam, and gpt_moe vs nemotron_h.
Iteration axis (all arms share tokens/iter at 8K)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import math

D = Path(__file__).parent
BLUE, ORANGE = "#257de0", "#f47230"   # color = architecture
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"

# key, label, color, dashes(adam=dashed / muon=None=solid), end-offset(pts)
ARMS = [
    ("gpt_moe_adam",    "gpt_moe · adam",     BLUE,   (5, 3), (8, 6)),
    ("gpt_moe_muon",    "gpt_moe · muon",     BLUE,   None,   (8, -4)),
    ("nemotron_h_adam", "nemotron_h · adam",  ORANGE, (5, 3), (8, 6)),
    ("nemotron_h_muon", "nemotron_h · muon",  ORANGE, None,   (8, -4)),
]

def load_val(arm):
    p = D / f"{arm}_val.tsv"
    if not p.exists(): return []
    rows = [l.split("\t") for l in p.read_text().splitlines() if l.strip()]
    return [(float(r[0]), float(r[1])) for r in rows]

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.edgecolor": TEXT2, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})

fig, ax = plt.subplots(figsize=(10.5, 6.6))
fig.suptitle("8K convergence probes — optimizer & architecture decision",
             fontsize=15, fontweight="bold", x=0.5, y=0.97)

min_y, max_x = 99.0, 0.0
for arm, label, c, dash, (ox, oy) in ARMS:
    val = load_val(arm)
    if not val: continue
    x = [it for it, _ in val]; y = [v for _, v in val]
    min_y = min(min_y, min(y)); max_x = max(max_x, max(x))
    lk = dict(color=c, lw=2.3, alpha=0.95, marker="o", ms=7, mec="white", mew=1.1)
    if dash: lk["dashes"] = dash
    ax.plot(x, y, zorder=4, **lk)
    ax.annotate(label, xy=(x[-1], y[-1]), xytext=(ox, oy), textcoords="offset points",
                va="center", ha="left", color=c, fontsize=10, fontweight="bold", zorder=6)

ax.grid(True, color=GRID, lw=0.8, alpha=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlim(0, max_x * 1.18)
ylo, yhi = min_y - 0.08, 6.65
ax.set_ylim(ylo, yhi)
ppl_ticks = [200, 225, 250, 275, 300, 350, 400, 450, 550, 650, 750]
pos = [math.log(p) for p in ppl_ticks if ylo <= math.log(p) <= yhi]
lab = [f"{p}" for p in ppl_ticks if ylo <= math.log(p) <= yhi]
ax.set_yticks(pos); ax.set_yticklabels(lab)
ax.set_xlabel("iteration  (all arms: seq 8192, global batch 32)")
ax.set_ylabel("validation perplexity  (lower is better)")
ax.set_title("same context for all four arms, so perplexity is directly comparable  —  "
             "color = architecture, dashed = adam / solid = muon",
             fontsize=10, color=TEXT2, loc="left", pad=6)
fig.text(0.5, 0.012,
         "Muon beats Adam within each architecture at matched LR. nemotron_h · adam was stopped "
         "early (~iter 1300). These probes set the defaults: Muon, both architectures carried forward.",
         ha="center", color=TEXT2, fontsize=8.5)
fig.tight_layout(rect=[0, 0.03, 1, 0.945])
out = D / "probe_curves_decision.png"
fig.savefig(out, dpi=140, facecolor="white")
print("wrote", out)
