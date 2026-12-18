"""
Render experiment-analysis results as Markdown tables and charts.

Numbers only; the interpretation lives in the README, written from these results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

ESTIMATORS = [
    ("unadjusted", "Unadjusted difference"),
    ("ancova", "Regression adjustment (ANCOVA)"),
    ("cupac", "CUPAC"),
    ("aipw", "Doubly robust (AIPW)"),
    ("sensitivity_ancova_all_covariates", "Sensitivity: ANCOVA incl. suspect covariates"),
]
TOP_FEATURES = 12


def _abs(x: float, kind: str) -> str:
    return f"{x * 100:+.3f} pp" if kind == "binary" else f"{x:+.4f}"


def _pct(x) -> str:
    return "–" if x is None else f"{x * 100:+.1f}%"


def _p(x) -> str:
    return "–" if x is None else (f"{x:.2g}" if x >= 1e-4 else "<1e-4")


def _eff(est: Dict) -> float:
    return est["abs_effect"] if "abs_effect" in est else est["effect"]


def markdown(res: Dict) -> str:
    dq = res["data_quality"]
    L: List[str] = [f"# {res['title']}: experiment analysis", "", f"Source: {res['source']}", ""]
    L += [f"- {n}" for n in res["notes"]]
    L += ["", f"{res['n']:,} units; arms: " + ", ".join(f"{a} {c:,}" for a, c in res["arm_counts"].items())
          + f". {res['n_features']} covariates after encoding. Missing cells {dq['missing_cells']:,} in "
          f"{dq['columns_with_missing']} columns. Duplicate rows {dq['duplicate_rows']:,} ({dq['duplicate_share']:.1%})."]
    if res.get("suspect_features"):
        L += ["", f"Adjustment uses {res['n_adjustment_features']} covariates; excluded as possibly affected by earlier "
              f"assignment: {', '.join(res['suspect_features'])} (sensitivity row includes them)."]

    L += ["", "## Design checks", "", "| Check | Result |", "|---|---|"]
    for label, s in res["srm"].items():
        shares = ", ".join(f"{a} {s['observed_shares'][a]:.5f} vs {s['expected_shares'][a]:.4f}" for a in s["observed"])
        L.append(f"| Sample ratio vs {label} split | {shares}; chi2 {s['chi2']:.1f} (df {s['dof']}), p = {_p(s['p_value'])}: "
                 f"{'**mismatch**' if s['srm_detected'] else 'no mismatch'} |")
    for a, comp in res["comparisons"].items():
        b = comp["balance"]
        sb = b["summary"]
        L.append(f"| Balance, {a} vs {comp['control']} | max abs SMD {sb['max_abs_smd']:.4f} ({sb['worst_feature']}); "
                 f"{sb['n_systematic']} of {sb['n_features']} covariates beyond {sb['z_threshold']} SE; "
                 f"{sb['n_over_practical_threshold']} beyond SMD {sb['practical_threshold']} |")
        for v, strat in b.get("by_primary_outcome", {}).items():
            ss = strat["summary"]
            L.append(f"| Balance within primary outcome = {v} (n {strat['n']:,}) | max abs SMD {ss['max_abs_smd']:.4f} "
                     f"({ss['worst_feature']}); {ss['n_systematic']} beyond {ss['z_threshold']} SE |")
        if "propensity_auc" in b:
            L.append(f"| Propensity ROC AUC, {a} vs {comp['control']} | {b['propensity_auc']:.4f} (0.5 under randomisation) |")
        if "propensity_auc_all_covariates" in b:
            L.append(f"| Propensity ROC AUC incl. suspect covariates | {b['propensity_auc_all_covariates']:.4f} |")

    for a, comp in res["comparisons"].items():
        rows = sorted(comp["balance"]["features"], key=lambda r: -abs(r["z"]))[:TOP_FEATURES]
        L += ["", f"Largest imbalances, {a} vs {comp['control']}:", "",
              "| Covariate | mean treated | mean control | SMD | z |", "|---|---|---|---|---|"]
        L += [f"| {r['feature']} | {r['mean_treated']:.4f} | {r['mean_control']:.4f} | {r['smd']:+.4f} | {r['z']:+.1f} |"
              for r in rows]

    L += ["", f"## Effects", "", f"Holm-adjusted p-values cover {res['holm_family_size']} (arm, outcome) comparisons per estimator."]
    for a, comp in res["comparisons"].items():
        for outcome, entry in comp["effects"].items():
            kind = entry["kind"]
            u = entry["unadjusted"]
            base = u.get("rate_control", u.get("mean_control"))
            treated = u.get("rate_treated", u.get("mean_treated"))
            L += ["", f"### {a} vs {comp['control']}: {outcome} ({kind})", "",
                  f"Control {base:.5f}, treated {treated:.5f}.", "",
                  "| Estimator | Effect | 95 % CI | Relative lift | 95 % CI | p | Holm p | SE vs unadjusted |",
                  "|---|---|---|---|---|---|---|---|"]
            for key, label in ESTIMATORS:
                if key not in entry:
                    continue
                est = entry[key]
                ratio = "1.00" if key == "unadjusted" else f"{np.sqrt(est['variance_ratio_vs_unadjusted']):.2f}"
                rel_ci = est.get("rel_lift_ci") or [None, None]
                L.append(f"| {label} | {_abs(_eff(est), kind)} | [{_abs(est['ci'][0], kind)}, {_abs(est['ci'][1], kind)}] | "
                         f"{_pct(est.get('rel_lift'))} | [{_pct(rel_ci[0])}, {_pct(rel_ci[1])}] | {_p(est['p_value'])} | "
                         f"{_p(est.get('p_holm'))} | {ratio} |")

    if any(comp["noncompliance"] for comp in res["comparisons"].values()):
        L += ["", "## Non-compliance: assignment vs exposure", ""]
        for a, comp in res["comparisons"].items():
            for outcome, nc in comp["noncompliance"].items():
                if "wald" not in nc:
                    continue
                w = nc["wald"]
                L += [f"### {outcome}", "", "| Quantity | Estimate | 95 % CI |", "|---|---|---|",
                      f"| Exposure rate among treated (compliance) | {w['compliance_rate']:.4f} | |",
                      f"| Effect of assignment (ITT) | {_abs(w['itt'], 'binary')} | [{_abs(w['itt_ci'][0], 'binary')}, {_abs(w['itt_ci'][1], 'binary')}] |",
                      f"| Effect of exposure (LATE, Wald) | {_abs(w['late'], 'binary')} | [{_abs(w['late_ci'][0], 'binary')}, {_abs(w['late_ci'][1], 'binary')}] |"]
                if "aipw" in nc and nc["aipw"]["late"] is not None:
                    x = nc["aipw"]
                    L.append(f"| Effect of exposure (LATE, AIPW-adjusted) | {_abs(x['late'], 'binary')} | "
                             f"[{_abs(x['late_ci'][0], 'binary')}, {_abs(x['late_ci'][1], 'binary')}] |")
                L += [f"| Naive: exposed vs control (selection-biased) | {_abs(w['naive_exposed_vs_control'], 'binary')} | |",
                      f"| Naive: exposed vs unexposed treated (selection-biased) | {_abs(w['naive_exposed_vs_unexposed'], 'binary')} | |", ""]

    L += ["", "## Power (80 %, two-sided alpha 0.05)", "",
          "| Comparison | Outcome | Control mean | MDE at this n (abs / rel) | n for +1 % | n for +2 % | n for +5 % | n for +10 % |",
          "|---|---|---|---|---|---|---|---|"]
    for a, comp in res["comparisons"].items():
        for outcome, p in comp["power"].items():
            kind = comp["effects"][outcome]["kind"]
            m = p["mde_at_current_n"]
            ss = p.get("sample_size_for_rel_lift")
            sizes = " | ".join(f"{ss[k]['n_total']:,}" for k in ("0.01", "0.02", "0.05", "0.1")) if ss else "– | – | – | –"
            L.append(f"| {a} vs {comp['control']} | {outcome} | {p['baseline']:.5f} | {_abs(m['abs_mde'], kind)} / "
                     f"{_pct(m['rel_mde'])} | {sizes} |")
    L += ["", f"Run: ML steps {'on' if res['ml'] else 'off'}, {res['n_folds']}-fold cross-fitting, seed {res['seed']}; "
              f"timings (s): {res['timings_seconds']}."]
    return "\n".join(L) + "\n"


def charts(res: Dict, out_dir: Path) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    comps = res["comparisons"]
    outcomes = list(next(iter(comps.values()))["effects"])

    # 1. Relative lift by estimator, every comparison and outcome.
    rows_per_panel = sum(len([k for k, _ in ESTIMATORS if k in c["effects"][outcomes[0]]]) for c in comps.values())
    fig, axes = plt.subplots(1, len(outcomes), figsize=(max(7.5, 5.2 * len(outcomes)), 1.2 + 0.32 * rows_per_panel),
                             squeeze=False, sharey=True)
    for ax, outcome in zip(axes[0], outcomes):
        labels, vals, los, his = [], [], [], []
        for a, comp in comps.items():
            entry = comp["effects"][outcome]
            for key, label in ESTIMATORS:
                if key in entry and entry[key].get("rel_lift") is not None:
                    est = entry[key]
                    labels.append(f"{a}: {label}" if len(comps) > 1 else label)
                    vals.append(est["rel_lift"] * 100)
                    los.append(est["rel_lift_ci"][0] * 100)
                    his.append(est["rel_lift_ci"][1] * 100)
        y = np.arange(len(labels))[::-1]
        ax.errorbar(vals, y, xerr=[np.array(vals) - los, np.array(his) - vals], fmt="o", capsize=3, color="#2b6cb0")
        ax.axvline(0, color="#333", lw=0.6)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_xlabel("relative lift (%)")
        ax.set_title(f"{res['dataset']}: {outcome}", fontsize=10)
    fig.tight_layout()
    paths.append(out_dir / "effects_forest.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 2. Covariate balance: largest |SMD| per comparison (horizontal, so long names stay readable).
    top = {a: sorted(c["balance"]["features"], key=lambda r: -abs(r["smd"]))[:15][::-1] for a, c in comps.items()}
    height = sum(0.28 * len(rows) + 1.0 for rows in top.values())
    fig, axes = plt.subplots(len(comps), 1, figsize=(8, height), squeeze=False)
    for ax, (a, comp) in zip(axes[:, 0], comps.items()):
        rows = top[a]
        band = 4 * np.sqrt(1 / comp["n_treated"] + 1 / comp["n_control"])
        ax.axvspan(-band, band, color="#ddd", alpha=0.6, label="±4 SE under randomisation")
        ax.barh([r["feature"] for r in rows], [r["smd"] for r in rows],
                color=["#c53030" if abs(r["z"]) > 4 else "#2b6cb0" for r in rows])
        ax.axvline(0, color="#333", lw=0.6)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlabel("standardised mean difference, treated − control")
        ax.set_title(f"{res['dataset']}, {a} vs {comp['control']}: largest imbalances (red: beyond 4 SE)", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    paths.append(out_dir / "covariate_balance.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 3. Assignment vs exposure (datasets that record exposure).
    nc_items = [(a, o, nc) for a, c in comps.items() for o, nc in c["noncompliance"].items() if "wald" in nc]
    if nc_items:
        fig, axes = plt.subplots(1, len(nc_items), figsize=(6 * len(nc_items), 3.2), squeeze=False)
        for ax, (a, outcome, nc) in zip(axes[0], nc_items):
            w = nc["wald"]
            items = [("ITT (assignment)", w["itt"], w["itt_ci"]), ("LATE (Wald)", w["late"], w["late_ci"])]
            if "aipw" in nc and nc["aipw"]["late"] is not None:
                items.append(("LATE (AIPW)", nc["aipw"]["late"], nc["aipw"]["late_ci"]))
            items += [("Naive exposed vs control", w["naive_exposed_vs_control"], None),
                      ("Naive exposed vs unexposed", w["naive_exposed_vs_unexposed"], None)]
            vals = np.array([i[1] for i in items]) * 100
            err = np.array([[(i[1] - i[2][0]) * 100, (i[2][1] - i[1]) * 100] if i[2] else [0, 0] for i in items]).T
            colors = ["#2b6cb0", "#2f855a", "#2f855a", "#c05621", "#c05621"][: len(items)]
            ax.barh([i[0] for i in items][::-1], vals[::-1], xerr=err[:, ::-1], color=colors[::-1], capsize=3)
            ax.set_xlabel("effect (percentage points)")
            ax.set_title(f"{outcome}: assignment vs exposure (orange = selection-biased)", fontsize=9)
        fig.tight_layout()
        paths.append(out_dir / "assignment_vs_exposure.png")
        fig.savefig(paths[-1], dpi=150)
        plt.close(fig)

    # 4. Power for binary outcomes: relative MDE against total sample size.
    from src.experiment.power import mde

    first = next(iter(comps.values()))
    share = first["n_treated"] / (first["n_treated"] + first["n_control"])
    n_now = first["n_treated"] + first["n_control"]
    binary = [(o, p) for o, p in first["power"].items() if first["effects"][o]["kind"] == "binary"]
    if binary:
        ns = np.logspace(4, 8.5, 60)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for outcome, p in binary:
            ax.plot(ns, [mde(p["baseline"], int(n), share)["rel_mde"] * 100 for n in ns],
                    label=f"{outcome} (control {p['baseline']:.3%})")
        ax.axvline(n_now, color="#999", ls="--", lw=0.8, label=f"this comparison: {n_now:,}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"total units ({share:.0%} treated)")
        ax.set_ylabel("minimum detectable lift (%)")
        ax.set_title("Power: smallest relative lift detectable at 80 % power, alpha 0.05", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        paths.append(out_dir / "power_curve.png")
        fig.savefig(paths[-1], dpi=150)
        plt.close(fig)
    return paths
