"""Part C: is targeting worth it, and when? Reads Part B's results, writes the policy analysis.

Usage (from the repo root):
    python scripts/run_policy.py --name hillstrom_mens       # reads outputs/uplift/<name>/results.json

Writes outputs/policy/<name>/policy.json, report.md and policy_value.png.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.uplift import policy as P  # noqa: E402

NAMES = {"s_learner": "S-learner", "t_learner": "T-learner", "x_learner": "X-learner", "dr_learner": "DR-learner"}
COLOURS = {"s_learner": "#257de0", "t_learner": "#f47230", "x_learner": "#00b894", "dr_learner": "#f2a600"}


def significant_window(rows):
    """Lowest and highest cost at which the policy beats both blankets (95 % interval above zero)."""
    wins = [r["cost"] for r in rows if r["gain_vs_best_blanket"] - 1.96 * r["gain_best_se"] > 0]
    return [min(wins), max(wins)] if wins else None


def markdown(res, results, name):
    eff = results["test_effect"]["effect"]
    marks = [0.0, 0.5 * eff, eff, 1.5 * eff, 2 * eff, 3 * eff]
    L = [f"# Targeting policy: {results['dataset']}, {results['arm']} vs control", "",
         f"Cost c = cost of one contact / value of one extra {results['outcome']}. Contacting everyone pays "
         f"while c < {eff:.4f} (the average effect). Values are net extra {results['outcome']}s per 1,000 "
         "customers; brackets are 95 % intervals. Yardstick: the better of contacting everyone and contacting nobody.", ""]
    for m, v in res["models"].items():
        L += [f"## {NAMES[m]} (judged on {v['tenths_used']} of 10 tenths)", "",
              "| c | Share contacted | Net value | vs best of everyone / nobody |", "|---|---|---|---|"]
        for target in marks:
            r = min(v["rows"], key=lambda row: abs(row["cost"] - target))
            L.append(f"| {r['cost']:.4f} | {r['share_contacted']:.0%} | {r['value']:+.1f} ± {1.96 * r['se']:.1f} | "
                     f"{r['gain_vs_best_blanket']:+.1f} ± {1.96 * r['gain_best_se']:.1f} ({r['best_blanket']}) |")
        w = significant_window(v["rows"])
        L += ["", f"Beats both blankets significantly for c from {w[0]:.4f} to {w[1]:.4f}." if w
              else "Never beats both blankets significantly.", ""]
    return "\n".join(L) + "\n"


def chart(res, results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    costs = np.array(res["costs"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(costs, res["everyone"], color="#666666", ls="--", lw=1.5, label="contact everyone")
    for m, v in res["models"].items():
        ax.plot(costs, [r["value"] for r in v["rows"]], color=COLOURS[m], lw=2, label=f"target by {NAMES[m]}")
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.text(costs[-1], 0, " contact nobody", va="bottom", ha="right", color="#666666", fontsize=8)
    ax.set_xlabel("c = cost of one contact / value of one extra visit")
    ax.set_ylabel("net extra visits per 1,000 customers")
    ax.set_title(f"{results['dataset']}: {results['arm']} vs control", loc="left", fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="a folder under outputs/uplift, e.g. hillstrom_mens")
    args = parser.parse_args()
    results = json.loads((ROOT / "outputs/uplift" / args.name / "results.json").read_text())
    eff = results["test_effect"]["effect"]
    # Range: past the highest predicted uplift of any tenth, so a window never ends at the grid's edge.
    top = max(t["mean_score"] for m in P.UPLIFT_LEARNERS for t in results["models"][m]["deciles"])
    res = P.evaluate(results, costs=list(np.linspace(0, max(3 * eff, 1.5 * top), 81)))
    res["significant_window"] = {m: significant_window(v["rows"]) for m, v in res["models"].items()}
    out = ROOT / "outputs/policy" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "policy.json").write_text(json.dumps(res, indent=2))
    (out / "report.md").write_text(markdown(res, results, args.name))
    chart(res, results, out / "policy_value.png")
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()