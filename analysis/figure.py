import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from shared.paths import RESULTS

FIGURES = RESULTS / "figures"
STYLES = {"V2_best": ("V2", "#2874a6", "o"), "V3_agent_vec": ("V3", "#2874a6", "s"),
          "D1_grep": ("D1", "#bb5511", "^"), "D4_agent_bm25": ("D4", "#4d8060", "D")}
OFFSETS = {("qwen35-4b", "V2"): ((0, 7), "center", "bottom"), ("qwen35-4b", "V3"): ((7, 0), "left", "center"),
           ("qwen35-4b", "D4"): ((0, -9), "center", "top"), ("qwen35-4b", "D1"): ((6, 3), "left", "bottom"),
           ("qwen27", "V2"): ((6, 3), "left", "bottom"), ("qwen27", "V3"): ((-7, 2), "right", "bottom"),
           ("qwen27", "D4"): ((7, -6), "left", "top"), ("qwen27", "D1"): ((-6, -8), "right", "top")}


def main():
    acc = pd.read_csv(RESULTS / "tables" / "accuracy.csv")
    acc = acc[acc.scope == "main"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35), sharex=True, sharey=True)
    for ax, reader, title in zip(axes, ["qwen35-4b", "qwen27"], ["Qwen3.5-4B", "Qwen3.8-27B"]):
        for r in acc[acc.run == f"agents_{reader}"].itertuples():
            if r.arm not in STYLES:
                continue
            label, color, marker = STYLES[r.arm]
            x, y = r.prompt_tok / 1000, r.acc * 100
            ax.scatter(x, y, color=color, marker=marker, s=32, zorder=3)
            offset, ha, va = OFFSETS[(reader, label)]
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=8)
        if reader == "qwen35-4b":
            t = acc[(acc.run == "agents_qwen35-4b-raftt") & (acc.arm == "D1_grep")].iloc[0]
            ax.scatter(t.prompt_tok / 1000, t.acc * 100, marker="*", color="#bb5511", s=85, zorder=3)
            ax.annotate("D1 + RAFT-T", (t.prompt_tok / 1000, t.acc * 100), xytext=(-4, 9), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 15.5)
        ax.set_ylim(70, 102)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([70, 80, 90, 100])
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Cumulative prompt tokens (thousands)", fontsize=8)
    axes[0].set_ylabel("Judge accuracy (%)")
    fig.tight_layout(pad=0.5, w_pad=1.5)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "accuracy_context.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "accuracy_context.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()

