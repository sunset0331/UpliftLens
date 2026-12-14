"""
Render the experiment-analysis results as Markdown tables and charts.

Numbers only; the interpretation lives in the README, written from these results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

ESTIMATORS = [
    ("unadjusted", "Difference in means"),
    ("ancova", "Regression adjustment (ANCOVA)"),
    ("cupac", "CUPAC"),
    ("aipw", "Doubly robust (AIPW)"),
]


def _pp(x: float) -> str:
    return f"{x * 100:+.3f} pp"


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _effect_of(est: Dict) -> float:
    return est["abs_effect"] if "abs_effect" in est else est["effect"]


def markdown(res: Dict) -> str:
    dq, srm, bal = res["data_quality"], res["srm"], res["balance"]
    L: List[str] = ["# Criteo Uplift v2.1: experiment analysis", ""]
    L.append(f"{res['n']:,} users: {res['n_treated']:,} treated, {res['n_control']:,} control. "
             f"Missing values: {dq['missing_values']}. Duplicate rows: {dq['duplicate_rows']:,} "
             f"({dq['duplicate_share']:.1%}; {dq['duplicate_share_among_visitors']:.2%} of visitors, "
             f"{dq['duplicate_share_among_non_visitors']:.1%} of non-visitors).")
    L += ["", "## Design checks", "", "| Check | Result |", "|---|---|"]
    for name, s in srm.items():
        L.append(f"| Sample ratio {name.replace('_', ' ')} | observed {s['observed_treated_share']:.5f} vs "
                 f"expected {s['expected_treated_share']}: chi2 {s['chi2']:.1f}, p = {s['p_value']:.2g}, "
                 f"{'**mismatch**' if s['srm_detected'] else 'no mismatch'} |")
    b = bal["summary"]
    L.append(f"| Covariate balance | max abs SMD {b['max_abs_smd']:.4f} ({b['worst_feature']}); "
             f"{b['n_systematic']} of {b['n_features']} features beyond {b['z_threshold']} SE; "
             f"{b['n_over_practical_threshold']} beyond SMD {b['practical_threshold']} |")
    for v, label in (("0", "non-visitors"), ("1", "visitors")):
        if "by_visit" in bal:
            sb = bal["by_visit"][v]["summary"]
            L.append(f"| Balance within {label} (n {bal['by_visit'][v]['n']:,}) | max abs SMD {sb['max_abs_smd']:.4f} "
                     f"({sb['worst_feature']}); {sb['n_systematic']} of {sb['n_features']} beyond {sb['z_threshold']} SE |")
    if "propensity_auc" in bal:
        L.append(f"| Propensity model ROC AUC | {bal['propensity_auc']:.4f} (0.5 under randomisation) |")
    L += ["", "| Feature | mean treated | mean control | SMD | z |", "|---|---|---|---|---|"]
    for r in bal["features"]:
        L.append(f"| {r['feature']} | {r['mean_treated']:.4f} | {r['mean_control']:.4f} | {r['smd']:+.4f} | {r['z']:+.1f} |")

    for outcome, entry in res["effects"].items():
        u = entry["unadjusted"]
        L += ["", f"## Effect on {outcome}", "",
              f"Control rate {u['rate_control']:.5f}, treated rate {u['rate_treated']:.5f}.", "",
              "| Estimator | Absolute effect | 95 % CI | Relative lift | 95 % CI | SE vs unadjusted |",
              "|---|---|---|---|---|---|"]
        for key, label in ESTIMATORS:
            if key not in entry:
                continue
            est = entry[key]
            eff = _effect_of(est)
            ratio = "1.00" if key == "unadjusted" else f"{np.sqrt(est['variance_ratio_vs_unadjusted']):.2f}"
            L.append(f"| {label} | {_pp(eff)} | [{_pp(est['ci'][0])}, {_pp(est['ci'][1])}] | "
                     f"{_pct(est['rel_lift'])} | [{_pct(est['rel_lift_ci'][0])}, {_pct(est['rel_lift_ci'][1])}] | {ratio} |")

    L += ["", "## Non-compliance: assignment vs exposure", ""]
    for outcome, nc in res["noncompliance"].items():
        w = nc["wald"]
        L += [f"### {outcome}", "", "| Quantity | Estimate | 95 % CI |", "|---|---|---|",
              f"| Exposure rate among treated (compliance) | {w['compliance_rate']:.4f} | |",
              f"| Effect of assignment (ITT) | {_pp(w['itt'])} | [{_pp(w['itt_ci'][0])}, {_pp(w['itt_ci'][1])}] |",
              f"| Effect of exposure (LATE, Wald) | {_pp(w['late'])} | [{_pp(w['late_ci'][0])}, {_pp(w['late_ci'][1])}] |"]
        if "aipw" in nc and nc["aipw"]["late"] is not None:
            a = nc["aipw"]
            L.append(f"| Effect of exposure (LATE, AIPW-adjusted) | {_pp(a['late'])} | [{_pp(a['late_ci'][0])}, {_pp(a['late_ci'][1])}] |")
        L += [f"| Naive: exposed vs control (biased) | {_pp(w['naive_exposed_vs_control'])} | |",
              f"| Naive: exposed vs unexposed treated (biased) | {_pp(w['naive_exposed_vs_unexposed'])} | |", ""]

    L += ["## Power", "", "| Outcome | Control rate | MDE at this n (abs / rel) | n for +1 % | n for +2 % | n for +5 % | n for +10 % |",
          "|---|---|---|---|---|---|---|"]
    for outcome, p in res["power"].items():
        m = p["mde_at_current_n"]
        ss = p["sample_size_for_rel_lift"]
        L.append(f"| {outcome} | {p['baseline_rate']:.5f} | {_pp(m['abs_mde'])} / {_pct(m['rel_mde'])} | "
                 + " | ".join(f"{ss[k]['n_total']:,}" for k in ("0.01", "0.02", "0.05", "0.1")) + " |")
    L += ["", f"Run: ML steps {'on' if res['ml'] else 'off'}, {res['n_folds']}-fold cross-fitting, seed {res['seed']}; "
              f"timings (s): {res['timings_seconds']}."]
    return "\n".join(L) + "\n"


def charts(res: Dict, out_dir: Path) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    # 1. Effect estimates with 95 % intervals.
    outcomes = list(res["effects"])
    fig, axes = plt.subplots(1, len(outcomes), figsize=(6 * len(outcomes), 3.2))
    axes = np.atleast_1d(axes)
    for ax, outcome in zip(axes, outcomes):
        entry = res["effects"][outcome]
        labels, effs, los, his = [], [], [], []
        for key, label in ESTIMATORS:
            if key in entry:
                est = entry[key]
                labels.append(label)
                effs.append(_effect_of(est) * 100)
                los.append(est["ci"][0] * 100)
                his.append(est["ci"][1] * 100)
        ypos = np.arange(len(labels))[::-1]
        ax.errorbar(effs, ypos, xerr=[np.array(effs) - los, np.array(his) - effs], fmt="o", capsize=4, color="#2b6cb0")
        ax.axvline(effs[0], color="#999", lw=0.8, ls="--")
        ax.set_yticks(ypos, labels)
        ax.set_xlabel("treatment effect (percentage points)")
        ax.set_title(f"{outcome}: effect of assignment")
    fig.tight_layout()
    paths.append(out_dir / "effects_forest.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 2. Covariate balance.
    rows = res["balance"]["features"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    smd = [r["smd"] for r in rows]
    ax.bar([r["feature"] for r in rows], smd, color=["#c53030" if abs(r["z"]) > 4 else "#2b6cb0" for r in rows])
    se = 1 / np.sqrt(1 / (1 / res["n_treated"] + 1 / res["n_control"]))
    ax.axhspan(-4 / se, 4 / se, color="#ddd", alpha=0.6, label="±4 SE under randomisation")
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_ylabel("standardised mean difference")
    ax.set_title("Covariate balance, treated vs control (red: beyond 4 SE)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    paths.append(out_dir / "covariate_balance.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 3. Assignment vs exposure.
    fig, axes = plt.subplots(1, len(outcomes), figsize=(6 * len(outcomes), 3.2))
    axes = np.atleast_1d(axes)
    for ax, outcome in zip(axes, outcomes):
        nc = res["noncompliance"][outcome]
        w = nc["wald"]
        items = [("ITT (assignment)", w["itt"], w["itt_ci"]), ("LATE (Wald)", w["late"], w["late_ci"])]
        if "aipw" in nc and nc["aipw"]["late"] is not None:
            items.append(("LATE (AIPW)", nc["aipw"]["late"], nc["aipw"]["late_ci"]))
        items += [("Naive exposed vs control", w["naive_exposed_vs_control"], None),
                  ("Naive exposed vs unexposed", w["naive_exposed_vs_unexposed"], None)]
        names = [i[0] for i in items]
        vals = np.array([i[1] for i in items]) * 100
        err = np.array([[(i[1] - i[2][0]) * 100, (i[2][1] - i[1]) * 100] if i[2] else [0, 0] for i in items]).T
        colors = ["#2b6cb0", "#2f855a", "#2f855a", "#c05621", "#c05621"][: len(items)]
        ax.barh(names[::-1], vals[::-1], xerr=err[:, ::-1], color=colors[::-1], capsize=3)
        ax.set_xlabel("effect (percentage points)")
        ax.set_title(f"{outcome}: assignment vs exposure (orange = selection-biased)")
    fig.tight_layout()
    paths.append(out_dir / "assignment_vs_exposure.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 4. Power: relative MDE against total sample size.
    from src.experiment.power import mde

    share = res["n_treated"] / res["n"]
    ns = np.logspace(5, 8.3, 60)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for outcome, p in res["power"].items():
        ax.plot(ns, [mde(p["baseline_rate"], int(n), share)["rel_mde"] * 100 for n in ns], label=f"{outcome} (base {p['baseline_rate']:.3%})")
    ax.axvline(res["n"], color="#999", ls="--", lw=0.8, label=f"this test: {res['n']:,}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total users (85/15 split)")
    ax.set_ylabel("minimum detectable lift (%)")
    ax.set_title("Power: smallest relative lift detectable at 80 % power, alpha 0.05")
    ax.legend(fontsize=8)
    fig.tight_layout()
    paths.append(out_dir / "power_curve.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths
