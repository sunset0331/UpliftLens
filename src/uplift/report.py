"""Markdown report and charts for one uplift evaluation (src/uplift/evaluate.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

NAMES = {"response": "Response model (baseline)", "s_learner": "S-learner", "t_learner": "T-learner",
         "x_learner": "X-learner", "dr_learner": "DR-learner"}


def _pp(x: float) -> str:
    return f"{100 * x:+.2f}"


def _ci(ci: List[float], scale: float = 100, fmt: str = "{:+.2f}") -> str:
    return f"[{fmt.format(scale * ci[0])}, {fmt.format(scale * ci[1])}]"


def markdown(res: Dict) -> str:
    eff = res["test_effect"]
    L = [f"# Uplift: {res['dataset']}, {res['arm']} vs control, outcome {res['outcome']}", "",
         f"Trained on {res['n_train']:,} users, judged on {res['n_test']:,} held-out users "
         f"({100 * res['treated_share_test']:.0f} % treated), {res['n_features']} features. "
         f"Brackets are {res['bootstrap_draws']}-draw Poisson-bootstrap 95 % intervals.", "",
         f"Treating everyone in the test set: {eff['treated_rate']:.2%} vs {eff['control_rate']:.2%}, "
         f"an uplift of **{_pp(eff['effect'])} pp** {_ci(eff['ci'])}.", "",
         "## How well each model ranks users by uplift", "",
         "AUUC and Qini: 0 is random targeting, 1 a perfect ranking. Uplift@k: treated minus control response "
         "rate among the top k % of users by the model's score, in percentage points.", "",
         "| Model | AUUC | Qini | uplift@10 % | uplift@20 % | uplift@30 % | Qini − response model |",
         "|---|---|---|---|---|---|---|"]
    for name, m in res["models"].items():
        ci = m["ci"]
        diff = ci.get("qini_minus_response")
        L.append(f"| {NAMES.get(name, name)} | {m['auuc']:.3f} {_ci(ci['auuc'], 1, '{:.3f}')} | "
                 f"{m['qini']:.3f} {_ci(ci['qini'], 1, '{:.3f}')} | "
                 + " | ".join(f"{_pp(m[f'uplift_at_{k}'])} {_ci(ci[f'uplift_at_{k}'])}" for k in (10, 20, 30))
                 + f" | {_ci(diff, 1, '{:+.3f}') if diff else '–'} |")
    if "truth" in res:
        L += ["", f"Simulated data, so the truth is known: ranking by the true uplift scores Qini "
                  f"{res['truth']['qini']:.3f}. Rank correlation of each model's scores with the true uplift: "
              + ", ".join(f"{NAMES.get(n, n)} {r:+.2f}" for n, r in res["truth"]["spearman"].items()) + "."]
    best = res.get("best_uplift_model")
    if best:
        share = res["treated_share_test"]
        L += ["", f"## Observed uplift by tenth of the ranking ({NAMES[best]}, the best uplift model by Qini)", "",
              f"Treated share is a check on each tenth: in a randomised slice it stays near the test set's "
              f"{share:.0%}. A tenth far from it compares users who differ before treatment, so its uplift is "
              f"not an effect of the campaign. Marked ⚠: more than 5 points and more than 4 standard errors away.", "",
              "| Tenth | Users | Treated share | Mean predicted uplift | Treated rate | Control rate | Observed uplift (pp) |",
              "|---|---|---|---|---|---|---|"]
        for d in res["models"][best]["deciles"]:
            ts = d["treated"] / d["n"]
            se = (share * (1 - share) / d["n"]) ** 0.5
            flag = " ⚠" if abs(ts - share) > max(0.05, 4 * se) else ""
            L.append(f"| {d['decile']} | {d['n']:,} | {ts:.1%}{flag} | {_pp(d['mean_score'])} | {d['treated_rate']:.2%} | "
                     f"{d['control_rate']:.2%} | {_pp(d['uplift'])} ± {100 * 1.96 * d['se']:.2f} |")
        L += ["", f"## For whom: top vs bottom tenth of the {NAMES[best]} ranking", "",
              "| Feature | Top 10 % mean | Bottom 10 % mean | All users | Standardised difference |",
              "|---|---|---|---|---|"]
        for r in res["profile"]["rows"]:
            L.append(f"| {r['feature']} | {r['top_10pct_mean']:.3g} | {r['bottom_10pct_mean']:.3g} | "
                     f"{r['all_mean']:.3g} | {r['std_diff']:+.2f} |")
    if "ipw" in res:
        L += ["", "## Sensitivity: test users weighted by inverse propensity", "",
              f"A propensity model fitted on the training users separates treated from control test users with "
              f"AUC {res['ipw']['propensity_auc']:.3f} (0.5 = indistinguishable). Weighted metrics:", "",
              "| Model | Qini | uplift@10 % | uplift@30 % |", "|---|---|---|---|"]
        for name, m in res["ipw"]["models"].items():
            ci = m["ci"]
            L.append(f"| {NAMES.get(name, name)} | {m['qini']:.3f} {_ci(ci['qini'], 1, '{:.3f}')} | "
                     f"{_pp(m['uplift_at_10'])} {_ci(ci['uplift_at_10'])} | {_pp(m['uplift_at_30'])} {_ci(ci['uplift_at_30'])} |")
    L += ["", f"Fit time (s): {res['fit_seconds']}."]
    return "\n".join(L) + "\n"


def charts(res: Dict, out_dir: Path) -> List[Path]:
    """Qini curves of every model, and observed uplift by tenth for the best model and the response model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    colours = {"response": "#9b2c2c", "s_learner": "#718096", "t_learner": "#d69e2e", "x_learner": "#2b6cb0",
               "dr_learner": "#2f855a"}

    curves = res["curves"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, c in curves.items():
        x = np.asarray(c["x"]) / c["x"][-1]
        ax.plot(x, c["y"], label=f"{NAMES.get(name, name)} ({res['models'][name]['qini']:.3f})",
                color=colours.get(name), lw=1.6 if name != "response" else 1.3,
                ls="--" if name == "response" else "-")
    last = next(iter(curves.values()))
    ax.plot([0, 1], [0, last["y"][-1]], color="#333", lw=0.8, ls=":", label="random targeting")
    ax.set_xlabel("share of test users targeted, highest score first")
    ax.set_ylabel("extra responses (Qini curve)")
    ax.set_title(f"{res['dataset']}: {res['arm']} vs control, held-out users", fontsize=10)
    ax.legend(fontsize=8, title="model (Qini)", title_fontsize=8)
    fig.tight_layout()
    paths.append(out_dir / "qini_curves.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    best = res.get("best_uplift_model")
    shown = [n for n in (best, "response") if n and n in res["models"]]
    fig, axes = plt.subplots(1, len(shown), figsize=(5.2 * len(shown), 3.8), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], shown):
        rows = res["models"][name]["deciles"]
        up = [100 * r["uplift"] for r in rows]
        err = [100 * 1.96 * r["se"] for r in rows]
        ax.bar([r["decile"] for r in rows], up, yerr=err, color=colours.get(name), alpha=0.85, capsize=2)
        ax.axhline(100 * res["test_effect"]["effect"], color="#333", lw=0.8, ls=":", label="everyone")
        ax.axhline(0, color="#333", lw=0.5)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("tenth of users, highest score first")
        ax.set_title(NAMES.get(name, name), fontsize=10)
    axes[0][0].set_ylabel("observed uplift (pp)")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    paths.append(out_dir / "uplift_by_decile.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths
