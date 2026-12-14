"""
Kaggle CPU kernel: profile the Criteo Uplift v2.1 data before any analysis.

Reads the full CSV once and records what the experiment analysis depends on:
row count, column types and missing values, the treatment split, outcome and
exposure rates by group (controls must never be exposed), how visit and
conversion relate, and per-feature balance between groups. It also writes a
seeded 1 % sample, stratified by treatment, for local development.

Outputs (/kaggle/working/):
  profile.json            every number below
  profile.md              the same, readable
  criteo_sample_1pct.parquet
"""

import glob
import json
import time

import numpy as np
import pandas as pd

OUT = "/kaggle/working"
SEED = 42
FEATURES = [f"f{i}" for i in range(12)]


def main() -> None:
    start = time.time()
    path = glob.glob("/kaggle/input/**/criteo-uplift-v2.1.csv", recursive=True)[0]
    df = pd.read_csv(path, engine="pyarrow")
    prof = {"source_file": path, "rows": int(len(df)), "columns": list(df.columns)}
    prof["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    prof["missing"] = {c: int(v) for c, v in df.isna().sum().items()}
    prof["unique_values"] = {
        c: sorted(int(x) for x in df[c].unique()) for c in ["treatment", "conversion", "visit", "exposure"]
    }

    n_t = int((df.treatment == 1).sum())
    n_c = int((df.treatment == 0).sum())
    prof["groups"] = {"treated": n_t, "control": n_c, "treated_share": n_t / len(df)}

    by_group = {}
    for g, sub in df.groupby("treatment"):
        by_group[int(g)] = {
            "n": int(len(sub)),
            "visit_rate": float(sub.visit.mean()),
            "conversion_rate": float(sub.conversion.mean()),
            "exposure_rate": float(sub.exposure.mean()),
            "visits": int(sub.visit.sum()),
            "conversions": int(sub.conversion.sum()),
            "exposed": int(sub.exposure.sum()),
        }
    prof["by_treatment"] = by_group

    treated = df[df.treatment == 1]
    prof["treated_by_exposure"] = {
        int(e): {
            "n": int(len(s)),
            "visit_rate": float(s.visit.mean()),
            "conversion_rate": float(s.conversion.mean()),
        }
        for e, s in treated.groupby("exposure")
    }
    prof["visit_x_conversion"] = {
        f"visit={v},conversion={c}": int(n) for (v, c), n in df.groupby(["visit", "conversion"]).size().items()
    }

    balance = {}
    for f in FEATURES:
        a, b = df.loc[df.treatment == 1, f], df.loc[df.treatment == 0, f]
        pooled_sd = float(np.sqrt((a.var() + b.var()) / 2))
        balance[f] = {
            "mean_treated": float(a.mean()),
            "mean_control": float(b.mean()),
            "smd": float((a.mean() - b.mean()) / pooled_sd) if pooled_sd > 0 else 0.0,
            "std": float(df[f].std()),
            "min": float(df[f].min()),
            "max": float(df[f].max()),
            "n_unique": int(df[f].nunique()),
        }
    prof["feature_balance"] = balance
    prof["duplicate_rows"] = int(df.duplicated().sum())

    sample = df.groupby("treatment", group_keys=False).sample(frac=0.01, random_state=SEED)
    sample.to_parquet(f"{OUT}/criteo_sample_1pct.parquet", index=False)
    prof["sample_rows"] = int(len(sample))
    prof["seconds"] = round(time.time() - start, 1)

    with open(f"{OUT}/profile.json", "w") as f:
        json.dump(prof, f, indent=2)

    lines = [
        "# Criteo Uplift v2.1 profile",
        "",
        f"Rows {prof['rows']:,}; treated {n_t:,} ({n_t / len(df):.4%}), control {n_c:,}.",
        f"Duplicate rows: {prof['duplicate_rows']:,}. Missing values: {sum(prof['missing'].values())}.",
        "",
        "| group | n | visit rate | conversion rate | exposure rate |",
        "|---|---|---|---|---|",
    ]
    for g, s in by_group.items():
        lines.append(
            f"| {'treated' if g == 1 else 'control'} | {s['n']:,} | {s['visit_rate']:.5f} | "
            f"{s['conversion_rate']:.5f} | {s['exposure_rate']:.5f} |"
        )
    lines += ["", "Feature balance (standardised mean difference, treated vs control):", ""]
    lines += [f"- {f}: SMD {v['smd']:+.5f}, {v['n_unique']:,} distinct values" for f, v in balance.items()]
    with open(f"{OUT}/profile.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {prof['seconds']} s")


if __name__ == "__main__":
    main()
