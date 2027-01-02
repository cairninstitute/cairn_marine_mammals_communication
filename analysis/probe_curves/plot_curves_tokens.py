import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import math

D = Path(__file__).parent
# color = architecture, linestyle = optimizer; aqua = the 32K from-scratch run
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEAL2 = "#0a7f6b"  # darker teal = the 6e-4 muon family (probe + week deliverable)
WARMRED = "#c9302c"  # warm red = hybrid warmstart continuation (distinct from probe orange)
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
TOK_8K, TOK_32K = 262144, 1048576  # tokens/iter at gbs=32
BEST = 5.317  # old best-ever model (ppl ~204)

# key, label, color, dashes(None=solid), tokens/iter, end-label-offset(pts), lw
ARMS = [
    ("gpt_moe_adam",       "gpt_moe · adam · 8K",        BLUE,   None,   TOK_8K,  (6, -2), 2),
    ("gpt_moe_muon",       "gpt_moe · muon · 8K",        BLUE,   (5, 3), TOK_8K,  (6, 4),  2),
    ("nemotron_h_adam",    "nemotron_h · adam · 8K",     ORANGE, None,   TOK_8K,  (6, 8),  2),
    ("nemotron_h_muon",    "nemotron_h · muon · 8K",     ORANGE, (5, 3), TOK_8K,  (6, -4), 2),
    ("gpt_moe_adam_32k",   "gpt_moe · adam · 32K",       AQUA,   None,   TOK_32K, (6, 0),  2),
    ("gpt_moe_muon_32k",   "gpt_moe · muon · 32K (3e-4 probe)", AQUA,  (5, 3), TOK_32K, (6, 11), 2),
    ("gpt_moe_muon_32k_6e4","gpt_moe · muon · 32K (6e-4 probe)", TEAL2, (1, 1), TOK_32K, (6, -11), 2),
    ("oneepoch_moe32k_muon","32K muon week run (6e-4)",  TEAL2,  None,   TOK_32K, (6, 0),  3),
    # 8K hybrid one-epoch warmstart (continues the nemotron_h·muon probe past iter 3000;
    # tsv iters carry a +3000 offset so it plots as a continuation on the token axis).
    ("oneepoch_hybrid_muon_8k","8K hybrid one-epoch (muon)", WARMRED, None, TOK_8K, (6, 0), 3),
]

def load_val(arm):
    p = D/f"{arm}_val.tsv"
    if not p.exists(): return []
    rows = [l.split("\t") for l in p.read_text().splitlines() if l.strip()]
    return [(float(r[0]), float(r[1])) for r in rows]

def load_train(arm):
    p = D/f"{arm}_train.tsv"
    if not p.exists(): return []
    rows = [l.split("\t") for l in p.read_text().splitlines() if l.strip()]
    return [(float(r[0]), float(r[2])) for r in rows]   # iter, lm loss

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.edgecolor": TEXT2, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})

fig, ax = plt.subplots(figsize=(10.5, 6.6))
fig.suptitle("Validation perplexity vs. tokens consumed — 8K probes + 32K from-scratch run",
             fontsize=15, fontweight="bold", x=0.5, y=0.97)

# old-best reference
ax.axhline(BEST, color=TEXT2, lw=1.3, dashes=(2, 2), zorder=1)
ax.annotate(f"old best-ever model — ppl ~204 (val {BEST:.3f})",
            xy=(0.985, BEST), xycoords=("axes fraction", "data"),
            xytext=(0, 5), textcoords="offset points", va="bottom", ha="right",
            color=TEXT2, fontsize=9, fontstyle="italic")

max_x, min_y = 0.0, BEST
for arm, label, c, dash, tpi, (ox, oy), lw in ARMS:
    val = load_val(arm)
    if not val: continue
    x = [it * tpi / 1e9 for it, _ in val]; y = [v for _, v in val]
    max_x = max(max_x, max(x)); min_y = min(min_y, min(y))
    lk = dict(color=c, lw=lw, alpha=0.95, marker="o", ms=7, mec="white", mew=1.1)
    if dash: lk["dashes"] = dash
    ax.plot(x, y, zorder=4, **lk)
    ha = "left" if ox >= 0 else "right"
    ax.annotate(label, xy=(x[-1], y[-1]), xytext=(ox, oy), textcoords="offset points",
                va="center", ha=ha, color=c, fontsize=9.5, fontweight="bold", zorder=6)

ax.grid(True, color=GRID, lw=0.8, alpha=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
# auto-extend right as the week run consumes more tokens (full epoch ≈ 10.24B);
# label needs ~1.6B of headroom on the far-right week-run endpoint
ax.set_xlim(0, max(1.85, max_x * 1.05 + 1.6))
ylo, yhi = min(5.2, min_y - 0.08), 6.7   # y stays in loss-space (= log-ppl); drops as week run sets new lows
ax.set_ylim(ylo, yhi)
# relabel ticks as perplexity (ppl = e^loss); keeps the near-linear curve shape, shows ppl on the axis
ppl_ticks = [200, 225, 250, 275, 300, 350, 400, 500, 600, 700, 800]
pos = [math.log(p) for p in ppl_ticks if ylo <= math.log(p) <= yhi]
lab = [f"{p}" for p in ppl_ticks if ylo <= math.log(p) <= yhi]
ax.set_yticks(pos); ax.set_yticklabels(lab)
ax.set_xlabel("tokens consumed  (billions)")
ax.set_ylabel("validation perplexity  (lower is better)")
ax.set_title("x-axis is TOKENS, not iterations — 32K sees 4× tokens/iter, so its evals reach further right",
             fontsize=10, color=TEXT2, loc="left", pad=6)

fig.text(0.5, 0.012,
         "Caveat: cross-context loss not strictly comparable. 6e-4 beat 3e-4 at all 4 probe evals; "
         "week run (6e-4, one epoch) now live — its curve extends as evals land (every 500 iters).",
         ha="center", color=TEXT2, fontsize=8.5)
fig.tight_layout(rect=[0, 0.03, 1, 0.945])
out = D/"probe_curves_tokens.png"
fig.savefig(out, dpi=140, facecolor="white")
print("wrote", out)
