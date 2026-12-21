"""Train uplift models on part of an experiment and judge them on the held-out rest.

Usage (from the repo root):
    python scripts/run_uplift.py --dataset simulated
    python scripts/run_uplift.py --dataset hillstrom --data data/raw/hillstrom.csv.gz --arm "Mens E-Mail"
    python scripts/run_uplift.py --dataset lenta --data data/raw/lenta.csv.gz --ipw
    python scripts/run_uplift.py --dataset criteo --data criteo-uplift-v2.1.csv --ipw --bootstrap 300
    python scripts/run_uplift.py --dataset hillstrom --render-only --out outputs/uplift/hillstrom_mens

Outputs go to outputs/uplift/<dataset>[_<arm>]/: results.json, report.md, charts/
and run.json (commit, library versions, time).
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment.datasets import SPECS  # noqa: E402
from src.uplift import data as D  # noqa: E402
from src.uplift import evaluate, report  # noqa: E402
from src.uplift.learners import LEARNERS  # noqa: E402
from src.uplift.simulate import simulate  # noqa: E402


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return (ROOT / "COMMIT").read_text().strip() if (ROOT / "COMMIT").exists() else "unknown"


def _slug(arm: str) -> str:
    return arm.lower().replace(" e-mail", "").replace(" ", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out uplift modelling")
    parser.add_argument("--dataset", required=True, choices=sorted(SPECS) + ["simulated"])
    parser.add_argument("--data", help="CSV (optionally .gz) or Parquet file for a real dataset")
    parser.add_argument("--arm", help="treated arm (default: the dataset's first)")
    parser.add_argument("--outcome", help="binary outcome (default: the dataset's primary)")
    parser.add_argument("--learners", nargs="+", choices=sorted(LEARNERS), default=list(LEARNERS))
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--ipw", action="store_true", help="add inverse-propensity-weighted metrics")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--render-only", action="store_true", help="rewrite report and charts from results.json")
    args = parser.parse_args()

    if args.render_only:
        res = json.loads((args.out / "results.json").read_text())
        (args.out / "report.md").write_text(report.markdown(res))
        report.charts(res, args.out / "charts")
        return

    start = time.time()
    if args.dataset == "simulated":
        data = D.from_simulation(simulate(n=40_000, seed=0))
    else:
        if not args.data:
            parser.error("--data is required for a real dataset")
        from src.experiment.analysis import load

        spec = SPECS[args.dataset]
        data = D.from_spec(load(spec, args.data), spec, arm=args.arm, outcome=args.outcome)
    name = data.name + (f"_{_slug(data.arm)}" if args.dataset == "hillstrom" else "")
    out = args.out or ROOT / "outputs" / "uplift" / name
    loaded = time.time()

    train, test = D.split(data, args.test_size, args.seed)
    res = evaluate.run(data, train, test, learners=args.learners, seed=args.seed, n_boot=args.bootstrap, ipw=args.ipw)
    res["seed"], res["test_size"] = args.seed, args.test_size
    if args.data:
        res["input_file"] = Path(args.data).name

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "report.md").write_text(report.markdown(res))
    report.charts(res, out / "charts")
    import numpy, pandas, sklearn  # noqa: E401

    (out / "run.json").write_text(json.dumps({
        "commit": _commit(), "python": platform.python_version(), "numpy": numpy.__version__,
        "pandas": pandas.__version__, "scikit_learn": sklearn.__version__,
        "seconds": {"load": round(loaded - start, 1), "total": round(time.time() - start, 1)},
        "command": " ".join(sys.argv),
    }, indent=2))
    print(report.markdown(res))


if __name__ == "__main__":
    main()
