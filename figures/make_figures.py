"""Draw the three figures in the article. Numbers come from detector_scans.csv and results/."""
import csv, glob, json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "text.color": INK, "font.size": 13})
W, H = 10, 5.6


def base(title, sub, note):
    fig = plt.figure(figsize=(W, H), facecolor="white")
    fig.text(0.04, 0.925, title, fontsize=19, fontweight="bold")
    fig.text(0.04, 0.865, sub, fontsize=13, color=MUTED)
    fig.text(0.04, 0.035, note, fontsize=10.5, color=MUTED)
    return fig


def bar(ax, y, w, h, color):
    if w <= 0:
        return
    ax.barh(y, w, height=h, color=color, linewidth=0)


def rows(pattern):
    return [r for f in glob.glob(str(ROOT / "results" / pattern)) for r in json.load(open(f))["rows"]]


hint, nohint = rows("detector_judges_2*.json"), rows("detector_judges_nohint*.json")
NAMES = {"claude-opus-5-5": "Claude", "gpt-6.2-sol": "GPT", "gemini-4-carbon": "Gemini"}

# Figure 1: AI imitating the author
IMIT = {"text_05", "text_06", "text_10", "text_11", "text_12", "text_13", "text_17", "text_18"}
scans = [r for r in csv.DictReader(open(ROOT / "detector_scans.csv")) if r["category"] == "AI imitating the author"]
res = []
for d in ("ZeroGPT", "Pangram"):
    s = [r[d] for r in scans if r[d] != "not scanned"]
    res.append((d, sum(x in ("AI 0%", "Human 100%") for x in s), len(s)))
for m, n in NAMES.items():
    votes = Counter(r["text"] for r in hint if r["model"] == m and r["text"] in IMIT and r["answer"] == "B")
    res.append((n, sum(votes[t] < 2 for t in IMIT), len(IMIT)))
print(res)
fig = base("AI texts that imitate me usually pass as human",
           "Share of AI translations imitating my English that each tool took as human-written",
           "Models were asked 3 times per text; a text passes when fewer than 2 answers say AI. ZeroGPT scanned one more text than the others.")
ax = fig.add_axes([0.16, 0.14, 0.78, 0.67])
order = ["Pangram", "ZeroGPT", "GPT", "Gemini", "Claude"]
ypos = [5.4, 4.4, 2.6, 1.6, 0.6]
d = {n: (p, t) for n, p, t in res}
for n, y in zip(order, ypos):
    p, t = d[n]
    bar(ax, y, 100 * p / t, 0.56, BLUE)
    ax.text(-1.5, y, n, ha="right", va="center", fontsize=14)
    ax.text(100 * p / t + 1.2, y, f"{100*p/t:.1f}%", va="center", fontweight="bold", fontsize=14)
    ax.text(100 * p / t + 10.5, y, f"{p} of {t}", va="center", color=MUTED, fontsize=12.5)
ax.text(1, 6.02, "AI detectors", color=MUTED, fontsize=12)
ax.text(1, 3.22, "Frontier models", color=MUTED, fontsize=12)
ax.axvline(0, color="#bbbbbb", lw=1)
ax.set_xlim(0, 108); ax.set_ylim(0.1, 6.4); ax.axis("off")
fig.savefig(HERE / "1_imitation_pass_rate.png", dpi=200)

# Figure 2: Google Translate, with and without the hint
def passed(rs, m):
    a = [r["answer"] for r in rs if r["model"] == m and "google" in r["file"]]
    return a.count("A"), len(a)
fig = base("Take away the hint, and more Google translations pass",
           "Share of answers that took a Google translation as human-written, 15 answers per bar",
           "Without the hint no option fit, so many answers chose “human” but still mentioned machine translation in the comment.")
ax = fig.add_axes([0.13, 0.12, 0.82, 0.62])
for i, m in enumerate(["claude-opus-5-5", "gpt-6.2-sol", "gemini-4-carbon"]):
    y = 2 - i
    for rs, c, dy in ((hint, BLUE, 0.19), (nohint, ORANGE, -0.19)):
        p, t = passed(rs, m); print(NAMES[m], p, t)
        bar(ax, y + dy, 100 * p / t, 0.34, c)
        ax.text(100 * p / t + 1, y + dy, f"{100*p/t:.1f}%" if p else "0%", va="center", fontweight="bold", fontsize=13.5)
    ax.text(-1.2, y, NAMES[m], ha="right", va="center", fontsize=14)
ax.axvline(0, color="#bbbbbb", lw=1)
ax.set_xlim(0, 80); ax.set_ylim(-0.5, 2.5); ax.axis("off")
for x, c, t in ((0.04, BLUE, "Option says “an AI or a machine translator wrote it”"), (0.53, ORANGE, "Option says only “an AI wrote it”")):
    fig.patches.append(plt.Rectangle((x, 0.785), 0.014, 0.025, transform=fig.transFigure, color=c, lw=0))
    fig.text(x + 0.021, 0.787, t, fontsize=12.5)
fig.savefig(HERE / "2_google_translate_hint.png", dpi=200)

# Figure 3: two Gemini sentences in Chinese
fig = base("Hidden in a long article, the AI text slips past detectors",
           "Did each tool find the Chinese text written by Gemini?",
           "“Alone” is the original Gemini paragraph. Pangram scanned only Section 1 of the article, where the two sentences are.")
ax = fig.add_axes([0.04, 0.10, 0.92, 0.72])
data = [("Pangram", 1, 0, ""), ("GPTZero", 1, 0, ""), ("ZeroGPT", 0, 0, "flagged my own text instead"),
        ("GPT", 1, 0, "picked my own sentences"), ("Claude", 1, 1, "also picked one of mine"), ("Gemini", 1, 1, "and nothing else")]
ax.text(0.36, 6.25, "Alone", ha="center", fontsize=13.5, fontweight="bold")
ax.text(0.76, 6.25, "Scattered in my full article", ha="center", fontsize=13.5, fontweight="bold")
for i, (n, a, b, extra) in enumerate(data):
    y = 5.45 - i * 0.98
    ax.text(0.155, y, n, ha="right", va="center", fontsize=14)
    for x0, w, v, e in ((0.18, 0.36, a, ""), (0.55, 0.43, b, extra)):
        ax.add_patch(plt.Rectangle((x0, y - 0.42), w, 0.84, color=BLUE if v else "#ececec", lw=0))
        t = ("Found" if v else "Missed") + (f", {e}" if e else "")
        ax.text(x0 + w / 2, y, t, ha="center", va="center", fontsize=13, color="white" if v else INK, fontweight="bold" if v else "normal")
ax.set_xlim(0, 1); ax.set_ylim(0, 6.6); ax.axis("off")
fig.savefig(HERE / "3_chinese_hidden_sentences.png", dpi=200)
