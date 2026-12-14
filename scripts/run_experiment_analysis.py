"""Run the experiment analysis on a Criteo Uplift file and write results, report and charts.

Usage (from the repo root):
    python scripts/run_experiment_analysis.py --data criteo-uplift-v2.1.csv --out outputs/experiment
    python scripts/run_experiment_analysis.py --data sample.parquet --out /tmp/exp --no-ml
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import analysis, report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Criteo Uplift experiment analysis")
    parser.add_argument("--data", required=True, help="CSV or Parquet with f0..f11, treatment, visit, conversion, exposure")
    parser.add_argument("--out", type=Path, default=Path("outputs/experiment"))
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ml", action="store_true", help="Skip propensity, CUPAC and AIPW")
    args = parser.parse_args()

    df = analysis.load(args.data)
    res = analysis.run(df, ml=not args.no_ml, n_folds=args.folds, seed=args.seed)
    res["source"] = Path(args.data).name

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=2))
    (args.out / "report.md").write_text(report.markdown(res))
    paths = report.charts(res, args.out / "charts")
    print(report.markdown(res))
    print("charts:", ", ".join(p.name for p in paths))


if __name__ == "__main__":
    main()
