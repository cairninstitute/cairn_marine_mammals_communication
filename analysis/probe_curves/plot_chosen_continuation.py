"""Graph 2 — the chosen muon configs, run to a full epoch.

The two deliverables that followed the probe decisions, each shown probe →
full-epoch continuation on a TOKENS axis (contexts differ: 8K hybrid vs 32K
gpt_moe, so iterations would mislead; perplexity itself is still not strictly
comparable across context, hence the reference line + caveat):

  * nemotron_h · muon 8K probe  →  8K hybrid one-epoch (warmstart continuation)
  * gpt_moe · muon 32K (6e-4 probe)  →  32K gpt_moe muon one-epoch week run
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import math

D = Path(__file__).parent
TEAL = "#0a7f6b"   # gpt_moe 32K muon track
RED = "#c9302c"    # hybrid 8K muon track
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
TOK_8K, TOK_32K = 262144, 1048576  # tokens/iter at gbs=32
BEST = 5.317  # old best-ever model (ppl ~204)

def load_val(arm):
    p = D / f"{arm}_val.tsv"
    if not p.exists(): return []
    rows = [l.split("\t") for l in p.read_text().splitlines() if l.strip()]
    return [(float(r[0]), float(r[1])) for r in rows]

# (key, tokens/iter, color, dashes, lw, label, end-offset, zorder)
# probe segments are dotted; the full-epoch continuations are solid.
SERIES = [
    ("gpt_moe_muon_32k_6e4",   TOK_32K, TEAL, (1, 1), 2.0, "gpt_moe · muon 32K (LR probe)", (6, 12), 4),
    ("oneepoch_moe32k_muon",   TOK_32K, TEAL, None,   3.0, "32K gpt_moe one-epoch (muon)",  (6, 0),  5),
    ("nemotron_h_muon",        TOK_8K,  RED,  (1, 1), 2.0, "nemotron_h · muon 8K (probe)",  (6, 10), 4),
    ("oneepoch_hybrid_muon_8k",TOK_8K,  RED,  None,   3.0, "8K hybrid one-epoch (muon)",    (6, 0),  5),
]

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.edgecolor": TEXT2, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})

fig, ax = plt.subplots(figsize=(10.5, 6.6))
fig.suptitle("The two winning muon configs — probe → full epoch",
             fontsize=15, fontweight="bold", x=0.5, y=0.97)

ax.axhline(BEST, color=TEXT2, lw=1.3, dashes=(2, 2), zorder=1)
ax.annotate(f"old best-ever model — ppl ~204 (val {BEST:.3f})",
            xy=(0.985, BEST), xycoords=("axes fraction", "data"),
            xytext=(0, 5), textcoords="offset points", va="bottom", ha="right",
            color=TEXT2, fontsize=9, fontstyle="italic")

max_x, min_y = 0.0, BEST
for key, tpi, c, dash, lw, label, (ox, oy), z in SERIES:
    val = load_val(key)
    if not val: continue
    x = [it * tpi / 1e9 for it, _ in val]; y = [v for _, v in val]
    max_x = max(max_x, max(x)); min_y = min(min_y, min(y))
    lk = dict(color=c, lw=lw, alpha=0.95, marker="o", ms=6, mec="white", mew=1.0, zorder=z)
    if dash: lk["dashes"] = dash
    ax.plot(x, y, **lk)
    ax.annotate(label, xy=(x[-1], y[-1]), xytext=(ox, oy), textcoords="offset points",
                va="center", ha="left", color=c, fontsize=9.5, fontweight="bold", zorder=6)

ax.grid(True, color=GRID, lw=0.8, alpha=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlim(0, max_x * 1.05 + 1.8)
ylo, yhi = min(5.1, min_y - 0.06), 6.6
ax.set_ylim(ylo, yhi)
ppl_ticks = [170, 185, 200, 225, 250, 275, 300, 350, 400, 500, 600, 700]
pos = [math.log(p) for p in ppl_ticks if ylo <= math.log(p) <= yhi]
lab = [f"{p}" for p in ppl_ticks if ylo <= math.log(p) <= yhi]
ax.set_yticks(pos); ax.set_yticklabels(lab)
ax.set_xlabel("tokens consumed  (billions)")
ax.set_ylabel("validation perplexity  (lower is better)")
ax.set_title("dotted = exploratory probe, solid = full-epoch run  —  both configs finish under the old best",
             fontsize=10, color=TEXT2, loc="left", pad=6)
fig.text(0.5, 0.012,
         "Caveat: perplexity is not strictly comparable across context (8K hybrid vs 32K gpt_moe). "
         "The 32K gpt_moe one-epoch finishes at ppl 185; the 8K hybrid one-epoch at ppl 169.5.",
         ha="center", color=TEXT2, fontsize=8.5)
fig.tight_layout(rect=[0, 0.03, 1, 0.945])
out = D / "probe_curves_chosen.png"
fig.savefig(out, dpi=140, facecolor="white")
print("wrote", out)
