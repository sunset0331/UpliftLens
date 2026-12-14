"""
Kaggle CPU kernel: the full experiment analysis on all 13,979,592 Criteo rows.

Code comes from the private dataset `<owner>/upliftlens-src` (made by
kaggle/package_code.sh from a specific commit, recorded in COMMIT); data from
`arashnic/uplift-modeling`. Writes to /kaggle/working/experiment:

  results.json   every check and estimate
  report.md      the same as tables
  charts/        effects, balance, assignment vs exposure, power
  run.json       commit, library versions, wall time
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

CODE = "/tmp/upliftlens"
OUT = "/kaggle/working/experiment"


def fetch_code() -> str:
    if os.path.exists(CODE):
        shutil.rmtree(CODE)
    tars = glob.glob("/kaggle/input/**/upliftlens-src.tar.gz", recursive=True)
    if tars:
        os.makedirs(CODE)
        with tarfile.open(tars[0]) as t:
            try:
                t.extractall(CODE, filter="data")
            except TypeError:
                t.extractall(CODE)
    else:
        hits = glob.glob("/kaggle/input/**/src/experiment/analysis.py", recursive=True)
        if not hits:
            raise SystemExit("Code dataset not found: attach <owner>/upliftlens-src.")
        shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))), CODE)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    return open(commits[0]).read().strip() if commits else "unknown"


def versions() -> dict:
    import importlib.metadata as md

    out = {}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "matplotlib"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "not installed"
    out["cpus"] = os.cpu_count()
    return out


def main() -> None:
    start = time.time()
    commit = fetch_code()
    data = glob.glob("/kaggle/input/**/criteo-uplift-v2.1.csv", recursive=True)[0]
    print(f"commit={commit} data={data}", flush=True)
    subprocess.run(
        [sys.executable, "scripts/run_experiment_analysis.py", "--data", data, "--out", OUT, "--folds", "3"],
        cwd=CODE, check=True,
    )
    with open(f"{OUT}/run.json", "w") as f:
        json.dump({"commit": commit, "versions": versions(), "minutes": round((time.time() - start) / 60, 1)}, f, indent=2)
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
