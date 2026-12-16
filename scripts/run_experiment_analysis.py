"""Run the experiment analysis for one dataset and write results, report and charts.

Usage (from the repo root):
    python scripts/download_data.py hillstrom
    python scripts/run_experiment_analysis.py --dataset hillstrom --data data/raw/hillstrom.csv.gz
    python scripts/run_experiment_analysis.py --dataset criteo --data criteo-uplift-v2.1.csv
    python scripts/run_experiment_analysis.py --dataset lenta --data data/raw/lenta.csv.gz --no-ml
    python scripts/run_experiment_analysis.py --dataset lenta --render-only   # redraw from results.json

Outputs go to outputs/experiment/<dataset>/ unless --out is given.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import analysis, report  # noqa: E402
from src.experiment.datasets import SPECS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomised-experiment analysis")
    parser.add_argument("--dataset", required=True, choices=sorted(SPECS))
    parser.add_argument("--data", help="CSV (optionally .gz) or Parquet file for the dataset")
    parser.add_argument("--render-only", action="store_true", help="Rewrite report.md and charts from an existing results.json")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ml", action="store_true", help="Skip propensity, CUPAC and AIPW")
    args = parser.parse_args()

    spec = SPECS[args.dataset]
    out = args.out or Path("outputs/experiment") / spec.name
    if args.render_only:
        res = json.loads((out / "results.json").read_text())
        (out / "report.md").write_text(report.markdown(res))
        print("redrawn:", ", ".join(p.name for p in report.charts(res, out / "charts")))
        return
    if not args.data:
        parser.error("--data is required unless --render-only is given")
    df = analysis.load(spec, args.data)
    res = analysis.run(df, spec, ml=not args.no_ml, n_folds=args.folds, seed=args.seed)
    res["input_file"] = Path(args.data).name

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "report.md").write_text(report.markdown(res))
    paths = report.charts(res, out / "charts")
    print(report.markdown(res))
    print("charts:", ", ".join(p.name for p in paths))


if __name__ == "__main__":
    main()
