import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

D = Path(__file__).parent
# color = architecture, linestyle = optimizer; aqua = the 32K from-scratch run
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
TOK_8K, TOK_32K = 262144, 1048576  # tokens/iter at gbs=32
BEST = 5.317  # old best-ever model (ppl ~204)

# key, label, color, dashes(None=solid), tokens/iter, end-label-offset(pts)
ARMS = [
    ("gpt_moe_adam",     "gpt_moe · adam · 8K",    BLUE,   None,   TOK_8K,  (6, -2)),
    ("gpt_moe_muon",     "gpt_moe · muon · 8K",    BLUE,   (5, 3), TOK_8K,  (6, 4)),
    ("nemotron_h_adam",  "nemotron_h · adam · 8K", ORANGE, None,   TOK_8K,  (6, 8)),
    ("nemotron_h_muon",  "nemotron_h · muon · 8K", ORANGE, (5, 3), TOK_8K,  (6, -4)),
    ("gpt_moe_adam_32k", "gpt_moe · adam · 32K",   AQUA,   None,   TOK_32K, (6, 0)),
]

def load_val(arm):
    rows = [l.split("\t") for l in (D/f"{arm}_val.tsv").read_text().splitlines() if l.strip()]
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
fig.suptitle("Validation loss vs. tokens consumed — 8K probes + 32K from-scratch run",
             fontsize=15, fontweight="bold", x=0.5, y=0.97)

# old-best reference
ax.axhline(BEST, color=TEXT2, lw=1.3, dashes=(2, 2), zorder=1)
ax.annotate(f"old best-ever model — val {BEST:.3f} (ppl ~204)",
            xy=(0.015, BEST), xycoords=("axes fraction", "data"),
            xytext=(0, 5), textcoords="offset points", va="bottom", ha="left",
            color=TEXT2, fontsize=9, fontstyle="italic")

for arm, label, c, dash, tpi, (ox, oy) in ARMS:
    val = load_val(arm)
    if not val: continue
    x = [it * tpi / 1e9 for it, _ in val]; y = [v for _, v in val]
    lk = dict(color=c, lw=2, alpha=0.95, marker="o", ms=7, mec="white", mew=1.1)
    if dash: lk["dashes"] = dash
    ax.plot(x, y, zorder=4, **lk)
    ha = "left" if ox >= 0 else "right"
    ax.annotate(label, xy=(x[-1], y[-1]), xytext=(ox, oy), textcoords="offset points",
                va="center", ha=ha, color=c, fontsize=9.5, fontweight="bold", zorder=6)

# Arm A — live 32K muon probe (gpt_moe, 3e-4). aqua DASHED (muon) to pair with
# v3's aqua solid (adam) = the muon-vs-adam comparison at 32K. Sparse val so far,
# so draw its train-loss trace (thin) for the visible curve + val dots on top.
tr = load_train("gpt_moe_muon_32k")
if tr:
    xt = [it * TOK_32K / 1e9 for it, _ in tr]; yt = [v for _, v in tr]
    ax.plot(xt, yt, color=AQUA, lw=1.3, dashes=(5, 3), alpha=0.8, zorder=3)
    va = load_val("gpt_moe_muon_32k")
    if va:
        xv = [it * TOK_32K / 1e9 for it, _ in va]; yv = [v for _, v in va]
        ax.plot(xv, yv, color=AQUA, lw=0, marker="o", ms=7, mec="white", mew=1.1, zorder=5)
    ax.annotate("gpt_moe · muon · 32K\n(Arm A, live — train trace)",
                xy=(xt[-1], yt[-1]), xytext=(6, -2), textcoords="offset points",
                va="center", ha="left", color=AQUA, fontsize=9, fontweight="bold", zorder=6)

ax.grid(True, color=GRID, lw=0.8, alpha=0.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlim(0, 1.85)
ax.set_ylim(5.2, 6.7)   # focus on the useful band; Arm A's random-init warmup (~9) clips off-top
ax.set_xlabel("tokens consumed  (billions)")
ax.set_ylabel("validation loss  (lower is better)")
ax.set_title("x-axis is TOKENS, not iterations — 32K sees 4× tokens/iter, so its 3 evals reach further right",
             fontsize=10, color=TEXT2, loc="left", pad=6)

fig.text(0.5, 0.012,
         "Caveat: cross-context loss not strictly comparable. v3 (adam) paused @1500; "
         "Arm A (muon) live — train trace shown, val dots fill in as evals land.",
         ha="center", color=TEXT2, fontsize=8.5)
fig.tight_layout(rect=[0, 0.03, 1, 0.945])
out = D/"probe_curves_tokens.png"
fig.savefig(out, dpi=140, facecolor="white")
print("wrote", out)
